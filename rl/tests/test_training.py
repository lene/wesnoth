"""Checks of the network and the training code. Needs PyTorch and a built Wesnoth."""
import random
import sys
import tempfile
import unittest
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train import (DISCOUNT, Learners, PORTIONS, advance, below, credit, drop_old_starts, find_starts, gradient, learn,  # noqa: E402
                   longest_first, next_level, pack, play, size_of, start_worker, starts, unpack)  # noqa: E402
from wesnoth_rl import Game  # noqa: E402
from wesnoth_rl.game import difficulty_of  # noqa: E402
from wesnoth_rl.prospects import CARRIED, LATER, Prospects, reward, success  # noqa: E402
from wesnoth_rl.encode import (FEATURE, FEATURES, GLOBALS, PLANE, PLANES, Progress, Surroundings, _add_options, cell,  # noqa: E402
                               distances, encode, errands)  # noqa: E402
from wesnoth_rl.hexes import distance, neighbours  # noqa: E402
from wesnoth_rl.recording import encoded_examples, record_game  # noqa: E402
from wesnoth_rl.learned_policy import LearnedPolicy, waiting, wasteful  # noqa: E402
from wesnoth_rl.memory import FORGET, Memory  # noqa: E402
from wesnoth_rl.network import Hexes, HexConv, Network, collate, load, save, save_average  # noqa: E402


def positions(scenario, count):
    """Some positions of a real game, played by a network that starts from nothing."""
    record, network = [], Network(16, 2)
    policy = LearnedPolicy(network, seed=1, record=record)
    with Game(*scenario.split("/")) as game:
        while len(record) < count and (request := game.next_request()) is not None:
            game.reply(policy(request, game))
    return network, record


class HexTest(unittest.TestCase):
    def test_convolution_sees_exactly_the_neighbours(self):
        conv = HexConv(1, 1)
        torch.nn.init.ones_(conv.weight)
        torch.nn.init.zeros_(conv.bias)
        for x, y in ((4, 4), (5, 4)):
            plane = torch.zeros(1, 1, 12, 8)
            plane[(0, 0, *cell(x, y))] = 1
            hexes = Hexes(torch.ones(1, 12, 8, dtype=torch.bool))
            result = conv(hexes.pick(plane), hexes).view(12, 8)
            seen = {tuple(h) for h in torch.nonzero(result > 0.5).tolist()}
            self.assertEqual(seen, {cell(*h) for h in neighbours(x, y) + [(x, y)]})

    def test_distance(self):
        self.assertTrue(all(distance(x, y, *h) == 1 for x, y in ((4, 4), (5, 4)) for h in neighbours(x, y)))
        self.assertEqual(distance(1, 1, 5, 1), 4)
        self.assertEqual(distance(3, 2, 3, 9), 7)
        goals, away = [(2, 3), (7, 9)], distances([(2, 3), (7, 9)], 14, 8)
        for x in range(1, 9):
            for y in range(1, 11):
                self.assertEqual(away[cell(x, y)], min(distance(x, y, *g) for g in goals))


class GameTest(unittest.TestCase):
    def test_neighbours_and_actions_agree_with_the_game(self):
        with Game("RL_Test", "rl_tiny") as game:
            request = game.next_request()
            encoded, actions = encode(request, game)
            hero = next(u for u in request["units"] if u["id"] == "Hero")
            near = set(neighbours(hero["x"], hero["y"]))
            self.assertLessEqual(near, {tuple(h) for h in hero["reach"]})  # all free and passable at the start
            self.assertEqual(len(actions), 2 + len(hero["reach"]) + 3 * len(request["recruit_hexes"]))
            self.assertEqual(encoded.planes[(PLANE["leader"], *cell(hero["x"], hero["y"]))], 1)
            self.assertEqual(encoded.planes[PLANE["on_board"]].sum(), game.map["w"] * game.map["h"])
            self.assertEqual(encoded.planes[PLANE["goal_defeat"]].sum(), 1)
            game.reply(("stop", hero["x"], hero["y"]))
            after = game.next_request()
            self.assertTrue(game.last_result["ok"])
            self.assertEqual([u["reach"] for u in after["units"] if u["id"] == "Hero"], [[]])
            # A refused action is not offered again.
            self.assertNotIn(actions[3], encode(request, game, {actions[3]})[1])
            self.assertGreaterEqual(Progress()(request, game), 0)


class ErrandTest(unittest.TestCase):
    """A goal like "Move Arvith to the cell" is about one unit."""

    def setUp(self):
        rows = [["Gg"] * 7 for _ in range(5)]
        for y in range(4):  # a wall with a gap at the bottom
            rows[y][3] = "Xu"
        rows[0][6] = "Door"
        self.game = Namespace(map={"w": 7, "h": 5, "terrain": rows}, unit_stats={
            n: {"move_cost": {"Gg": 1}, "max_moves": 5, "cost": 20} for n in ("Arvith", "Other")})

    def request(self, x, y, goal):
        units = [{"id": n, "x": a, "y": b, "side": 1, "enemy": False, "hp": 9, "max_hp": 9}
                 for n, a, b in (("Arvith", x, y), ("Other", 6, 1))]
        return {"side": 1, "gold": 0, "units": units, "goals": [{"win": True, "text": goal[0], "type": goal[0], **goal[1]}]}

    def test_way_goes_around_walls_to_an_impassable_goal(self):
        way = errands(self.request(1, 1, ("reach", {"units": ["Arvith"], "hexes": [[7, 1]]})), self.game)
        self.assertEqual(list(way), ["Arvith"])
        self.assertEqual(way["Arvith"][7, 1], 0)
        self.assertEqual(way["Arvith"][7, 2], 1)
        self.assertGreater(way["Arvith"][3, 1], distance(3, 1, 7, 1))

    def test_the_next_objective_is_not_a_step_back(self):
        progress = Progress()
        reach = ("reach", {"units": ["Arvith"], "hexes": [[7, 1]]})
        early = progress(self.request(1, 1, ("survive", {"turns_left": 1}) ) | {"turn": 9}, self.game)
        switched = progress(self.request(1, 1, reach), self.game)
        nearer = progress(self.request(5, 3, reach), self.game)
        self.assertLessEqual(early, switched)
        self.assertLess(switched, nearer)


class ProgressTest(unittest.TestCase):
    def progress(self, vital_hp=20, vital_at=(1, 1), other_at=(1, 1)):
        rows = [["Gg"] * 20 for _ in range(5)]
        ids = {"Arvith": (1, vital_at, vital_hp), "Other": (1, other_at, 20), "Warlord": (2, (20, 1), 20)}
        units = [{"id": i, "x": x, "y": y, "side": side, "enemy": side == 2, "hp": hp, "max_hp": 20}
                 for i, (side, (x, y), hp) in ids.items()]
        game = Namespace(map={"w": 20, "h": 5, "terrain": rows}, unit_stats={i: {"cost": 20} for i in ids})
        return Progress()({"side": 1, "gold": 0, "units": units, "goals": [
            {"win": True, "text": "a", "type": "defeat", "units": ["Warlord"]},
            {"win": False, "text": "b", "type": "keep_alive", "units": ["Arvith"]}]}, game)

    def test_units_we_must_not_lose(self):
        self.assertGreater(self.progress(other_at=(15, 1)), self.progress())
        self.assertAlmostEqual(self.progress(vital_at=(15, 1)), self.progress())  # nothing for walking ahead
        self.assertGreater(self.progress() - self.progress(vital_hp=10), 0.15)


class SurroundingsTest(unittest.TestCase):
    """A row of grass with a wall, an orc on the left and our two units on the right."""

    def look(self, orc, other, moves=2):
        rows = [["Gg"] * 9 for _ in range(5)]
        for y in range(5):
            rows[y][5] = "Xu"
        stats = {"type": "x", "move_cost": {"Gg": 1}, "alignment": "neutral", "resist": {"blade": 50}, "max_moves": moves,
                 "attacks": [{"damage": 10, "strikes": 2, "type": "blade"}, {"damage": 3, "strikes": 1, "type": "blade"}]}
        game = Namespace(map={"w": 9, "h": 5, "terrain": rows}, unit_stats=dict.fromkeys(("Orc", "Arvith", "Other"), stats))
        units = [{"id": n, "x": x, "y": y, "enemy": n == "Orc", "light": 0, "hp": 20}
                 for n, (x, y) in (("Orc", orc), ("Arvith", (9, 5)), ("Other", other))]
        return Surroundings({"units": units}, game).for_unit(units[1])

    def test_enemies_strike_as_far_as_they_can_walk(self):
        look = self.look((1, 3), (9, 1))
        self.assertEqual(look((4, 3), 0.5), (0, 0, 1, 5.0))  # 2 moves and a blow; 20 damage, halved by resistance and luck
        self.assertEqual(look((5, 3), 0.5), (0, 0, 0, 0))
        self.assertEqual(self.look((5, 3), (9, 1), 9)((8, 3), 1)[2], 0)  # not through the wall

    def test_friends_take_the_places_to_attack_from(self):
        self.assertEqual(self.look((1, 3), (2, 3), 1)((3, 3), 1)[0], 1)
        near = self.look((1, 3), (5, 3))((3, 3), 1)
        self.assertEqual(near[:3], (0, 1, 1))
        alone, side_by_side = self.look((1, 1), (9, 1), 1), self.look((1, 1), (2, 1), 1)
        self.assertEqual(alone((3, 1), 1)[2], 1)
        self.assertEqual(side_by_side((3, 1), 1)[2], 0)

    def test_a_dead_enemy_is_no_danger(self):
        look = self.look((1, 3), (9, 1))
        self.assertEqual(look((3, 3), 1, "Orc")[2:], (0, 0))

    def test_the_network_sees_the_danger_of_attacking(self):
        with Game("RL_Test", "rl_tiny") as game:
            request = game.next_request()
            hero, foe = (next(u for u in request["units"] if u["id"] == i) for i in ("Hero", "Foe"))
            foe["x"], foe["y"] = neighbours(hero["x"], hero["y"])[0]
            attacks = len(game.unit_stats["Hero"]["attacks"])
            danger = []
            for kill in (0, 0.5, 1):
                state = {**request, "attacks": [[hero["x"], hero["y"], foe["x"], foe["y"]]], "odds": [[1] + [[kill, 0, 5, 5]] * attacks]}
                position, actions = encode(state, game)
                row = next(i for i, a in enumerate(actions) if a[0] == "attack")
                danger.append(position.features[row, FEATURE["attack_threat_damage"]])
                self.assertEqual(danger[-1], position.features[row, FEATURE["attack_threat_protected"]])  # Hero must live
            self.assertGreater(danger[0], 0)
            self.assertAlmostEqual(danger[1], danger[0] / 2, places=5)
            self.assertEqual(danger[2], 0)



class ChoiceTest(unittest.TestCase):
    def test_options_are_described(self):
        network, seen = Network(16, 2), {}
        torch.nn.init.normal_(network.score[-1].weight)
        policy = LearnedPolicy(network, seed=1, record=(record := []))
        with Game("RL_Test", "rl_test") as game:
            while len(seen) < 2 and (request := game.next_request()) is not None:
                if request["t"] == "choice":
                    seen[request["kind"]] = encode(request, game), request["options"]
                    game.reply(policy(request, game))
                else:
                    foe, veteran = ({u["id"]: u for u in request["units"]}[i] for i in ("Foe", "Veteran"))
                    attack = [a for a in request["attacks"] if a[:2] == [veteran["x"], veteran["y"]]]
                    near = [h for h in veteran["reach"] if tuple(h) in neighbours(foe["x"], foe["y"])]
                    game.reply(("attack", *attack[0], 1) if attack else
                               ("move", veteran["x"], veteran["y"], *near[0]) if near else ("end",))
        self.assertEqual(len(record), len(seen))
        (story, actions), _ = seen["story"]
        self.assertEqual(actions, [("choose", 1), ("choose", 2)])
        self.assertTrue((story.features[0] != story.features[1]).any())
        (level_up, actions), options = seen["advancement"]
        self.assertEqual(len(actions), len(options))
        self.assertTrue((level_up.features[:, FEATURE["option_hp"]] > 0).all())
        self.assertEqual(level_up.planes[PLANE["own"]].flat[level_up.sources[0]], 1)

    def test_password(self):
        state = {"t": "obs", "units": [], "side": 1}
        choice = {"t": "choice", "kind": "story", "options": ["Halibut!", "Swordfish!"], "state": state}
        rows = []

        def add(_, action, source, target):
            rows.append({})
        _add_options(choice, state, Namespace(heard={"the", "password", "is", "swordfish"}), add,
                     lambda name, value: rows[-1].update({name: value}))
        self.assertEqual([r["option_heard"] for r in rows], [0, 1])


class RecordingTest(unittest.TestCase):
    def test_a_recorded_network_did_what_the_recording_says(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = LearnedPolicy(Network(16, 2), seed=1, record=(record := []))
            record_game("RL_Test/rl_test", f"{tmp}/1.jsonl.gz", policy)
            found = list(encoded_examples(f"{tmp}/1.jsonl.gz"))
        self.assertGreater(len(found), 0)
        self.assertEqual(len(found), len(record))
        for (position, numbers, _), (_, seen, index, *_) in zip(found, record):
            self.assertEqual(numbers, [index])
            np.testing.assert_array_equal(position.features, seen.features)
            np.testing.assert_array_equal(position.planes, seen.planes)


class NetworkTest(unittest.TestCase):
    def test_playing_and_learning_agree(self):
        """Batches with maps of other sizes must give the probabilities the actions had when they were played."""
        network, small = positions("RL_Test/rl_tiny", 12)
        big = positions("Two_Brothers/01_Rooting_Out_a_Mage", 4)[1]
        # not the initial, undecided network
        for p in network.parameters():
            torch.nn.init.normal_(p, 0, 0.1)
        mixed = [r[1] for r in small + big]
        with torch.no_grad():
            together, values = network(collate(mixed))
            alone = [network(collate([p])) for p in mixed]
        torch.testing.assert_close(together, torch.cat([a[0] for a in alone]), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(values, torch.cat([a[1] for a in alone]), atol=1e-4, rtol=1e-4)

    def test_network_from_before_some_inputs_existed_plays_the_same(self):
        network, record = positions("RL_Test/rl_tiny", 12)
        batch = collate([r[1] for r in record])
        torch.nn.init.normal_(network.score[-1].weight)
        torch.nn.init.normal_(network.value[-1].weight)
        # an input in the middle of each list, which has values in these positions, and the first weight of its layer
        cases = [("planes", "hp", PLANES, "stem.weight", 0), ("globals", "gold", GLOBALS, "general.weight", 0),
                 ("globals", "gold", GLOBALS, "value.0.weight", 32), ("features", "unit_cost", FEATURES, "score.0.weight", 80)]
        weights = network.state_dict()
        with torch.no_grad():
            before = network(batch)[0]
            for _, name, names, layer, first in cases:
                weights[layer][:, first + names.index(name)] = 0
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            path = f"{tmp}/old.pt"
            save(path, network)
            data = torch.load(path, weights_only=True)
            for key, name, names, layer, first in cases:
                keep = [i for i in range(data["weights"][layer].shape[1]) if i != first + names.index(name)]
                data["weights"][layer] = data["weights"][layer][:, keep]
                data[key] = [n for n in names if n != name]
            torch.save(data, path)
            old, new = load(path)[0](batch), network(batch)
            self.assertFalse(torch.equal(before, new[0]))
            self.assertTrue(torch.equal(old[0], new[0]) and torch.equal(old[1], new[1]))

    def test_probabilities_start_equal_per_unit_and_kind(self):
        _, record = positions("RL_Test/rl_tiny", 1)
        position = record[0][1]
        with torch.no_grad():
            logp, value = Network(16, 2)(collate([position]))
        self.assertAlmostEqual(float(logp.exp().sum()), 1, places=5)
        np.testing.assert_allclose(logp.exp().numpy() * position.groups, 1 / 5, rtol=1e-4)  # end, move, 3 recruits
        self.assertEqual(float(value), 0)


class LeaderTest(unittest.TestCase):
    def test_only_a_leader_who_cannot_recruit_is_waiting(self):
        game = Namespace(map={"types": {"Kh": {"keep": True}, "Gg": {}}, "terrain": [["Kh", "Gg"]]},
                         recruit_stats={"Spearman": {"cost": 14}})
        leader = {"x": 1, "y": 1, "side": 1, "leader": True, "moves": 5, "reach": [[2, 1]]}
        request = {"units": [leader], "side": 1, "gold": 13, "recruits": ["Spearman"], "recall": []}
        self.assertEqual(waiting(request, game), {("stop", 1, 1), ("end",)})
        self.assertEqual(waiting({**request, "gold": 14}, game), set())
        self.assertEqual(waiting({**request, "units": [{**leader, "x": 2}]}, game), set())  # not on a keep
        self.assertEqual(waiting({**request, "units": [{**leader, "moves": 0}]}, game), set())

    def test_wasteful_purchases(self):
        game = Namespace(recruit_stats={"Spearman": {"cost": 14}, "Footpad": {"cost": 14}})
        unit = {"side": 1, "leader": False, "type": "Footpad"}
        request = {"units": [unit] * 2, "side": 1, "gold": 20, "recruits": ["Spearman", "Footpad"], "recruit_hexes": [[1, 1]],
                   "recall": [{"id": "a", "type": "Footpad", "cost": 20}, {"id": "b", "type": "Outlaw", "cost": 20}]}
        self.assertEqual(wasteful(request, game), {("recall", "a", 1, 1)})
        self.assertEqual(wasteful({**request, "units": [unit] * 3}, game), {("recall", "a", 1, 1), ("recruit", "Footpad", 1, 1)})
        self.assertEqual(wasteful({**request, "units": [unit] * 3, "recruits": ["Footpad"]}, game), {("recall", "a", 1, 1)})
        leader = {"side": 1, "leader": True, "type": "Captain", "x": 1, "y": 1, "reach": [[2, 1]]}
        request = {**request, "units": [leader], "recall": []}
        self.assertEqual(wasteful(request, game), {("move", 1, 1, 2, 1)})
        self.assertEqual(wasteful({**request, "gold": 13}, game), set())


class LearnTest(unittest.TestCase):
    def test_several_processes_learn_the_same_as_one(self):
        old, record = positions("RL_Test/rl_tiny", 40)
        args = Namespace(clip=0.2, value_weight=0.5, entropy=0.01, passes=3, batch=16, teach=0)
        steps = [(pack(r[1]), r[2], r[3], i % 5 - 2.0, i % 3 - 1.0) for i, r in enumerate(record)]
        results = []
        with ProcessPoolExecutor(3, initializer=start_worker) as pool:
            learners = Learners(pool, tries=1)
            for used in (None, learners):
                network = Network(**old.config)
                network.load_state_dict(old.state_dict())
                random.seed(1)
                numbers = learn(network, torch.optim.SGD(network.parameters(), 0.1), steps, args, used)
                results.append((numbers, torch.nn.utils.parameters_to_vector(network.parameters())))
        self.assertIn(learners.portion, PORTIONS)  # 9 steps are enough to try all of them
        for name in ("value_error", "entropy", "drift"):
            self.assertAlmostEqual(results[0][0][name], results[1][0][name], delta=1e-3)
        torch.testing.assert_close(results[0][1], results[1][1], atol=1e-5, rtol=1e-4)
        self.assertGreater((results[0][1] - torch.nn.utils.parameters_to_vector(old.parameters())).abs().max(), 1e-3)

    def test_the_size_of_a_position_is_known_without_unpacking_it(self):
        _, record = positions("RL_Test/rl_tiny", 1)
        position = record[0][1]
        self.assertEqual(size_of(pack(position)), (position.planes[PLANE["on_board"]].sum(), len(position.kinds)))
        self.assertTrue(np.array_equal(unpack(pack(position)).planes, position.planes))

    def test_long_games_are_played_first(self):
        jobs = [("", 0, s) for s in ("short", "long", "new", "short")]
        self.assertEqual([j[2] for j in longest_first(jobs, {"short": 1, "long": 9})], ["new", "long", "short", "short"])

    def test_compares_only_the_actions_that_were_allowed(self):
        network, record = positions("RL_Test/rl_tiny", 20)
        args = Namespace(clip=0.2, value_weight=0, entropy=0, teach=0)
        steps = []
        for request, position, *_ in record:
            actions, again = [("move", i) for i in range(len(position.kinds))], []
            LearnedPolicy(network, seed=1, record=again)._pick(position, actions, request, {actions[0]})
            (_, _, index, before, _, ruled_out), = again
            self.assertEqual(ruled_out, ([0], []) if len(actions) > 1 else ())
            # Only one action was left: whatever the result says, there is nothing to learn from it.
            everything_else = [i for i in range(len(actions)) if i != index]
            steps.append(((pack(position), index, before, -1.0, 0.0, ruled_out), (pack(position), index, 0.0, -1.0, 0.0, (everything_else, []))))
        found, numbers = gradient(network, [s for s, _ in steps], args)
        self.assertAlmostEqual(numbers["drift"], 0, delta=1e-3)
        self.assertGreater(found.abs().max(), 1e-3)
        found, _ = gradient(network, [s for _, s in steps], args)
        self.assertLess(found.abs().max(), 1e-3)

    def test_moves_away_from_what_was_ruled_out(self):
        old, record = positions("RL_Test/rl_tiny", 20)
        args = Namespace(clip=0.2, value_weight=0, entropy=0, passes=3, batch=20, teach=1)
        # Nothing to learn from the result: every decision was as good as expected.
        steps = [(pack(r[1]), r[2], r[3], 0.0, 0.0, ([0], [1])) for r in record]

        def wanted(network):
            network.eval()
            with torch.inference_mode():
                return sum(float((p := network(collate([r[1]]))[0].exp())[0] / (p[0] + p[1])) for r in record)
        network = Network(**old.config)
        network.load_state_dict(old.state_dict())
        learn(network, torch.optim.SGD(network.parameters(), 0.1), steps, args)
        self.assertLess(wanted(network), wanted(old) - 0.01)


class AverageTest(unittest.TestCase):
    def test_moves_a_share_of_the_way_to_the_new_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Network(16, 2), Network(16, 2)
            save_average(f"{tmp}/average.pt", old, 0.25)
            save_average(f"{tmp}/average.pt", new, 0.25)
            mean, _ = load(f"{tmp}/average.pt")
            for a, b, m in zip(old.parameters(), new.parameters(), mean.parameters()):
                torch.testing.assert_close(m, 0.75 * a + 0.25 * b)


class StartsTest(unittest.TestCase):
    def test_a_win_makes_a_start_for_the_next_scenario(self):
        with tempfile.TemporaryDirectory() as tmp:
            network, tmp = f"{tmp}/n.pt", Path(tmp)
            save(network, Network(16, 2))
            following = ["RL_Test/rl_second"]
            for seed in range(20):  # the network knows nothing, but the enemy is weak
                row, steps = play((network, 0, "RL_Test/rl_test", seed, False, True, 0, 0, None, None, tmp, False, False, None, {}))
                if row["result"] == "victory":
                    break
            self.assertEqual(row["result"], "victory")
            self.assertEqual(len(steps), row["decisions"])
            self.assertGreaterEqual(row["gold"], 0)
            (start,) = find_starts(tmp, following)[following[0]]
            row, _ = play((network, 0, following[0], 1, False, True, 0, 0, None, start, tmp, False, False, None, {}))
            self.assertIn(row["result"], ("victory", "defeat"))
            self.assertIsNone(difficulty_of(start))
            self.assertEqual(set(row["carried"]), set(CARRIED))
            drop_old_starts(tmp, following, keep=1)
            self.assertEqual(len(find_starts(tmp, following)), 1)


class SightTest(unittest.TestCase):
    def test_abilities_and_time_of_day(self):
        with Game("Eastern_Invasion", "01_Eastern_Invasion", audit=True) as game:
            request = game.next_request()
            position, actions = encode(request, game)
            units = {u["id"]: u for u in request["units"]}

            def seen(name, unit):
                return position.planes[(PLANE[name], *cell(units[unit]["x"], units[unit]["y"]))]

            self.assertEqual([seen(n, "Dacyn") for n in ("can_heals", "can_cures", "can_leadership", "hits_sure", "loyal")],
                             [1, 1, 0, 1, 1])
            self.assertEqual([seen(n, "Gweddry") for n in ("can_heals", "can_leadership", "hits_sure")], [0, 1, 0])
            # The scenario begins at dusk.
            self.assertEqual([seen(n, "Gweddry") for n in ("light", "light_next")], [0, -1])
            first = GLOBALS.index("lawful_bonus_in_1")
            np.testing.assert_array_equal(position.globals[first:first + 5], [-1, -1, 0, 1, 1])
            # Only friends next to the healer see him as one.
            healed = {actions[i][-2:] for i in np.flatnonzero(position.features[:, FEATURE["move_healer"]])}
            dacyn = units["Dacyn"]
            self.assertTrue(healed)
            self.assertLessEqual(healed, set(neighbours(dacyn["x"], dacyn["y"])))
            self.assertEqual(request["leaked"], 0)


class MemoryTest(unittest.TestCase):
    GOALS = [{"win": True, "type": "defeat", "units": ["Boss"]}]

    def look(self, turn, enemies, fog):
        """An observation on a map of 3 x 1 hexes; `fog` has a 1 for each hex out of sight."""
        units = [{"id": i, "x": x, "y": 1, "enemy": True, "leader": i == "Boss"} for i, x in enemies.items()]
        return {"turn": turn, "units": units, "fog": [fog], "goals": self.GOALS}

    def test_enemies_out_of_sight(self):
        memory = Memory()
        self.assertEqual(memory.recall(self.look(1, {"Boss": 3, "Rat": 2}, "000")), [])
        boss, rat = memory.recall(self.look(3, {}, "001"))
        self.assertEqual([boss[k] for k in ("id", "x", "age", "gone", "leader", "goal")], ["Boss", 3, 2, False, True, True])
        self.assertEqual([rat[k] for k in ("id", "x", "age", "gone", "leader", "goal")], ["Rat", 2, 2, True, False, False])
        # Seen again, elsewhere.
        self.assertEqual([p["id"] for p in memory.recall(self.look(4, {"Rat": 1}, "001"))], ["Boss"])
        self.assertEqual([p["x"] for p in memory.recall(self.look(5, {}, "111"))], [3, 1])
        # What left its place is forgotten after a while, what may still be there is not.
        self.assertEqual([p["id"] for p in memory.recall(self.look(5 + FORGET, {}, "001"))], ["Boss"])
        memory.died("Boss")
        self.assertEqual(memory.recall(self.look(20, {}, "001")), [])

    def test_the_network_sees_what_is_remembered(self):
        with Game("RL_Test", "rl_tiny") as game:
            request = game.next_request()
            foe = next(u for u in request["units"] if u["enemy"])
            self.assertEqual(request["out_of_sight"], [])
            hidden = {**request, "turn": 2, "units": [u for u in request["units"] if not u["enemy"]],
                      "fog": ["1" * game.map["w"]] * game.map["h"]}
            hidden["out_of_sight"] = game.memory.recall(hidden)
            position, actions = encode(hidden, game)
            spot = cell(foe["x"], foe["y"])
            self.assertEqual([position.planes[(PLANE[n], *spot)] for n in ("enemy", "past_enemy", "past_gone", "past_goal")],
                             [0, 0.5, 0, 1])
            closer = position.features[:, FEATURE["move_past_closer"]]
            hero = next(u for u in request["units"] if u["id"] == "Hero")
            for value, action in zip(closer, actions):
                if action[0] == "move":
                    gain = distance(hero["x"], hero["y"], foe["x"], foe["y"]) - distance(*action[3:], foe["x"], foe["y"])
                    self.assertAlmostEqual(value, gain / 8)


class ErrandInGameTest(unittest.TestCase):
    def test_only_the_named_unit_is_shown_the_way(self):
        with Game("Secrets of the Ancients", "01_Slipping_Away", ease=100) as game:
            request = game.next_request()
            position, actions = encode(request, game)
            hexes = {(u["x"], u["y"]): u["id"] for u in request["units"]}
            closer, done = (position.features[:, FEATURE[f]] for f in ("move_errand_closer", "move_errand_done"))
            self.assertEqual({hexes[actions[i][1:3]] for i in np.flatnonzero(closer)}, {"Ardonna"})
            self.assertEqual({actions[i][3:] for i in np.flatnonzero(done)}, {(39, 2)})


class EasierTest(unittest.TestCase):
    def test_easier_starts_are_closer_to_the_goal(self):
        for ease, turns in ((0, (1, 11)), (50, (6, 11)), (100, (7, 8))):
            with Game("Eastern_Invasion", "01_Eastern_Invasion", ease=ease) as game:
                request = game.next_request()
                self.assertEqual((request["turn"], request["max_turns"]), turns)
        gaps = []
        for ease in (0, 50, 100):
            with Game("Secrets of the Ancients", "01_Slipping_Away", ease=ease) as game:
                units = game.next_request()["units"]
                own = [u for u in units if u["side"] == 1]
                self.assertEqual(len(own), 7)
                self.assertNotIn((39, 2), [(u["x"], u["y"]) for u in own])
                gaps += [distance(u["x"], u["y"], 39, 2) for u in own if u["id"] == "Ardonna"]
        self.assertGreater(gaps[0], gaps[1])
        self.assertEqual(gaps[2], 1)

    def test_more_turns(self):
        for ease, turns in ((0, 24), (50, 30), (100, 36)):
            with Game("Two_Brothers", "03_Guarded_Castle", ease=ease) as game:
                game.next_request()  # the password
                game.reply(1)
                self.assertEqual(game.next_request()["max_turns"], turns)

    def test_more_gold(self):
        gold = []
        for ease in (0, 50, 100):
            with Game("Two_Brothers", "02_The_Chase", ease=ease) as game:
                while (request := game.next_request())["t"] == "choice":
                    game.reply(1)
                gold.append(request["gold"])
        self.assertEqual([g - gold[0] for g in gold], [0, 80, 160])

    def test_levels(self):
        def rows(level, won, lost):
            return [{"ease": level, "result": r} for r in ["victory"] * won + ["defeat"] * lost]
        self.assertEqual(next_level(100, rows(100, 5, 5)), 95)
        self.assertEqual(next_level(100, rows(100, 8, 2)), 85)
        self.assertEqual(next_level(60, rows(60, 0, 10)), 63)
        self.assertEqual(next_level(60, rows(60, 3, 7)), 60)
        self.assertEqual(next_level(3, rows(3, 9, 1)), 0)
        self.assertEqual(next_level(60, rows(100, 10, 0)), 60)  # wins from easier starts do not count
        self.assertEqual(next_level(0, rows(0, 0, 10)), 0)
        self.assertEqual(starts(0, 4, random), [0] * 4)
        self.assertEqual(starts(80, 64, random).count(0), 8)


class CreditTest(unittest.TestCase):
    def test_exact_values_need_no_correction(self):
        potentials, n = [0.1, 0.3, 0.2], 3
        values = [DISCOUNT ** (n - 1 - t) - potentials[t] for t in range(n)]
        advantages, returns = credit(values, potentials, 1.0)
        np.testing.assert_allclose(advantages, 0, atol=1e-6)
        np.testing.assert_allclose(returns, values, atol=1e-6)

    def test_early_purchases_get_credit_for_the_win(self):
        advantages, returns = credit([0.0] * 100, [0.0] * 100, 1.0, [True, True] + [False] * 98)
        self.assertGreater(advantages[1], 0.5)
        self.assertLess(advantages[2], 0.01)
        np.testing.assert_allclose(returns, credit([0.0] * 100, [0.0] * 100, 1.0)[0], atol=1e-6)

    def test_a_start_from_a_lower_difficulty(self):
        self.assertTrue(below(1, 2))
        self.assertFalse(below(2, 2) or below(None, 2) or below(1, None))

    def test_games_at_a_level_add_up_over_rounds(self):
        rows = [{"scenario": "a", "ease": ease, "result": "victory"} for ease in (55, 55, 55, 55, 55, 80, 0)]
        waiting = {}
        self.assertEqual(advance({"a": 55}, waiting, rows), {"a": 55})
        self.assertEqual(len(waiting["a"]), 5)
        self.assertEqual(advance({"a": 55}, waiting, rows), {"a": 40})
        self.assertEqual(waiting, {})


class ProspectsTest(unittest.TestCase):
    def games(self, count, chance):
        rng = random.Random(1)
        for _ in range(count):
            start = {"gold": rng.randint(0, 100), "units": rng.randint(3, 9), "cost": 100, "experience": rng.randint(0, 50)}
            yield {"carried": start, "ease": rng.choice((0, 80)), "lower_difficulty": False, "buy_well": False,
                   "success": float(rng.random() < chance(start))}

    def test_finds_out_what_helps_later(self):
        prospects = Prospects({"b": list(self.games(400, lambda start: start["gold"] / 100))})
        start = {"gold": 20, "units": 6, "cost": 100, "experience": 20}
        poor, rich = (prospects.worth("b", {**start, "gold": gold}, 80) for gold in (20, 80))
        self.assertAlmostEqual(poor, 0.2, delta=0.12)
        self.assertAlmostEqual(rich, 0.8, delta=0.12)
        self.assertAlmostEqual(prospects.worth("b", {**start, "units": 9}, 80), poor, delta=0.1)

    def test_rewards_in_proportion_to_the_usual_start(self):
        prospects = Prospects({"b": list(self.games(400, lambda start: start["gold"] / 500))})
        start = {"gold": 20, "units": 6, "cost": 100, "experience": 20}
        poor, usual, rich = (prospects.ratio("b", {**start, "gold": gold}, 80) for gold in (10, 50, 90))
        self.assertAlmostEqual(usual, 1, delta=0.35)
        self.assertGreater(rich, 1.8 * poor)
        self.assertEqual(reward(100.0), reward(None))
        self.assertAlmostEqual(reward(1.0) + 1, 2 * (reward(0.0) + 1))  # half of a usual victory's count is for later
        self.assertIsNone(prospects.ratio("b", start, 80, lower_difficulty=True))

    def test_does_not_judge_from_few_games(self):
        self.assertIsNone(Prospects({"b": list(self.games(20, lambda start: 0.5))}).worth("b", {}, 0))

    def test_later_scenarios_count_less(self):
        self.assertEqual(success(False, 1.0), 0)
        self.assertEqual(success(True, None), 1)
        self.assertEqual(success(True, 0.0), 1 - LATER)
        near = success(True, 1.0) - success(True, 0.0)
        far = success(True, success(True, 1.0)) - success(True, success(True, 0.0))
        self.assertAlmostEqual(far, near * LATER)


if __name__ == "__main__":
    unittest.main()

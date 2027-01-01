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
from train import (DISCOUNT, LOST, Learners, ONWARD, PORTIONS, TRACE, all_rows, carries_over, credit, credited, drop_old_starts,  # noqa: E402
                   find_starts, first_scenarios, how_far, learn, longest_first, next_level, pack, play, recent_wins,  # noqa: E402
                   share_games, size_of, start_worker, starts, unpack, weigh_games, with_difficulty)  # noqa: E402
from wesnoth_rl import Game  # noqa: E402
from wesnoth_rl.encode import (FEATURE, FEATURES, GLOBALS, PLANE, PLANES, Progress, Surroundings, _add_options, cell,  # noqa: E402
                               distances, encode, errands)  # noqa: E402
from wesnoth_rl.game import read_stats  # noqa: E402
from wesnoth_rl.goals import current_goals  # noqa: E402
from wesnoth_rl.hexes import distance, neighbours  # noqa: E402
from wesnoth_rl.recording import encoded_examples, record_game  # noqa: E402
from wesnoth_rl.learned_policy import LearnedPolicy, straying, waiting, wasteful  # noqa: E402
from wesnoth_rl.memory import FORGET, Memory  # noqa: E402
from wesnoth_rl.notebook import Notebook, named_places  # noqa: E402
from wesnoth_rl.network import Hexes, HexConv, Network, collate, load, save  # noqa: E402
from wesnoth_rl.prospects import CARRIED, ENOUGH, LATER, MEMORY, Prospects, remember, reward, success  # noqa: E402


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

    def test_a_place_without_item_or_label_counts_once_it_is_uncovered(self):
        rows = [["Uu"] * 40 for _ in range(12)]
        rows[4][37] = ""  # still hidden
        obs = {"objectives": "Victory:\n• Move any unit to the tunnel exit", "side": 1, "units": []}
        goal, = current_goals("Eastern_Invasion/02_The_Escape_Tunnel", obs, {"terrain": rows, "w": 40, "h": 12}, {})
        self.assertEqual(goal["type"], "reach")
        self.assertNotIn([38, 5], goal["hexes"])
        self.assertIn([36, 8], goal["hexes"])

    def test_which_easier_starts_keep_the_units_of_an_earlier_win(self):
        self.assertTrue(carries_over("Eastern_Invasion/02_The_Escape_Tunnel@3", 50))
        self.assertTrue(carries_over("Two_Brothers/02_The_Chase", 50))
        self.assertTrue(carries_over("The_South_Guard/02_Proven_by_the_Sword", 50))  # fewer enemies
        self.assertFalse(carries_over("Secrets of the Ancients/01_Slipping_Away", 50))  # moves the whole side
        self.assertTrue(carries_over("Liberty/02_Civil_Disobedience", 0))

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
            network.whole_maps = True  # the way graphics cards calculate it
            whole = network(collate(mixed))
        torch.testing.assert_close(whole[0], together, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(whole[1], values, atol=1e-4, rtol=1e-4)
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
        args = Namespace(clip=0.2, value_weight=0.5, entropy=0.01, passes=3, batch=16)
        steps = [(pack(r[1]), r[2], r[3], i % 5 - 2.0, i % 3 - 1.0, i % 2 + 0.5) for i, r in enumerate(record)]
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


class HelperUnitTest(unittest.TestCase):
    def test_a_unit_that_cannot_move_anywhere(self):
        stats = read_stats({"move_cost": [], "defense": [], "max_moves": 1})
        self.assertEqual((stats["move_cost"], stats["defense"]), ({}, {}))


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
        units = [{"id": i, "x": x, "y": 1, "side": 2, "enemy": True, "leader": i == "Boss"} for i, x in enemies.items()]
        return {"turn": turn, "side": 1, "units": units, "fog": [fog], "goals": self.GOALS}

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


class NotebookTest(unittest.TestCase):
    TYPES = {"Gg": {}, "Vi": {"village": True, "healing": 8}}

    def board(self, terrain, items=(), labels=()):
        return {"w": len(terrain), "h": 1, "terrain": [terrain], "types": self.TYPES, "items": items, "labels": labels}

    def look(self, **units):
        return {"side": 1, "units": [{"id": i, "name": i, "type": "Mage", "side": 1, "x": x, "y": 1} for i, x in units.items()]}

    def test_who_has_tried_an_item(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Campaign" / "scenario@3.json"
            chest = [[2, 1, "items/chest.png"], [3, 1, "scenery/signpost.png"]]
            notes = Notebook(path)
            self.assertEqual(notes.look(self.look(Ann=1, Bob=3), self.board(["Gg", "Gg", "Vi"], chest))["items"],
                             {(2, 1): {"tried": set(), "worked": set()}})
            notes.look(self.look(Ann=2, Bob=3), self.board(["Gg", "Gg", "Vi"], chest))  # it stays there: not for Ann
            notes.look(self.look(Ann=1, Bob=2), self.board(["Gg", "Gg", "Vi"]))
            self.assertEqual(notes.look(self.look(Ann=2, Bob=1), self.board(["Gg", "Gg", "Vi"]))["items"], {})
            notes.save()
            known = Notebook(path).look(self.look(Ann=1), self.board(["Gg", "", ""]))
            self.assertEqual(known["games"], 1)
            self.assertEqual(known["terrain"], {(2, 1): "Gg", (3, 1): "Vi"})
            self.assertEqual(known["items"], {(2, 1): {"tried": {"Ann", "Bob"}, "worked": {"Bob"}}})

    def test_two_games_at_the_same_time_both_add_to_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            one, two = Notebook(Path(tmp) / "a.json"), Notebook(Path(tmp) / "a.json")
            one.look(self.look(Ann=1), self.board(["Gg", "Gg", ""]))
            two.look(self.look(Ann=1), self.board(["Gg", "", "Vi"]))
            one.save(), two.save()
            both = Notebook(Path(tmp) / "a.json")
            self.assertEqual((both.games, len(both.terrain)), (2, 3))

    def test_a_label_with_the_name_of_a_unit(self):
        labels = [[1, 1, "Ann\u2019s farm"], [3, 1, "Annville"]]
        self.assertEqual(named_places(self.look(Ann=3, Bob=3), self.board(["Gg"] * 3, (), labels)), {"Ann": [(1, 1)]})
        mace = [[2, 1, "items/mace.png"]]  # next to the label
        self.assertEqual(named_places(self.look(Ann=3), self.board(["Gg"] * 3, mace, labels)), {"Ann": [(2, 1)]})
        self.assertEqual(named_places(self.look(Ann=3), self.board(["Gg"] * 3, mace, labels), {("Ann", 2, 1)}), {})

    def test_the_way_to_the_mace(self):
        """In Liberty 2, a label leads Baldras to a mace that only he can take. The next game knows that he can."""
        def names(position, feature, actions):
            return {actions[i][1:3] for i in np.flatnonzero(position.features[:, FEATURE[feature]] > 0)}

        with tempfile.TemporaryDirectory() as tmp:
            notes = Notebook(Path(tmp) / "a.json")
            with Game("Liberty", "02_Civil_Disobedience", notebook=notes) as game:
                for _ in range(200):
                    request = game.next_request()
                    if request["t"] == "choice":
                        game.reply(1)
                        continue
                    if not request["named_places"]:
                        break
                    self.assertEqual(request["named_places"], {"Baldras": [(31, 14)]})
                    position, actions = encode(request, game)
                    closer = position.features[:, FEATURE["move_named_closer"]]
                    game.reply(actions[closer.argmax()] if closer.max() > 0 else ("end",))
                self.assertEqual(notes.items[31, 14], {"image": "items/mace.png", "tried": {"Baldras"}, "worked": {"Baldras"}})
            notes.save()
            with Game("Liberty", "02_Civil_Disobedience", notebook=Notebook(Path(tmp) / "a.json")) as game:
                while (request := game.next_request())["t"] == "choice":
                    game.reply(1)
                position, actions = encode(request, game)
                baldras = next(u for u in request["units"] if u["id"] == "Baldras")
                self.assertEqual(names(position, "move_item_worked_closer", actions), {(baldras["x"], baldras["y"])})
                self.assertEqual(position.planes[(PLANE["item_worked"], *cell(31, 14))], 1)

    def test_a_game_that_explores(self):
        """Once the money is spent, Baldras has to go towards the mace, and does not get out of it by ending the turn."""
        with Game("Liberty", "02_Civil_Disobedience", notebook=Notebook()) as game:
            while (request := game.next_request())["t"] == "choice":
                game.reply(1)
            self.assertEqual(straying(request, game, 0), set())  # there is money for recruits
            request["gold"], request["notebook"]["items"] = 0, {}  # only the label counts
            away, (position, actions) = straying(request, game, 0), encode(request, game)
            baldras = next((u["x"], u["y"]) for u in request["units"] if u["id"] == "Baldras")
            closer = position.features[:, FEATURE["move_named_closer"]]
            left = [i for i, a in enumerate(actions) if a not in away and a[1:3] == baldras]
            self.assertIn(("end",), away)
            self.assertTrue(left)
            self.assertTrue(all(closer[i] > 0 for i in left))  # not always the fastest way: enemies start at random places

    def test_the_network_sees_the_map_of_earlier_games(self):
        with Game("RL_Test", "rl_tiny") as game:
            request, whole = game.next_request(), game.map
            notes = Notebook()
            notes.look(request, whole)
            code = whole["terrain"][0][0]
            game.map = {**whole, "terrain": [["", *whole["terrain"][0][1:]], *whole["terrain"][1:]]}
            blank, _ = encode(request, game)
            known, _ = encode({**request, "notebook": notes.look(request, game.map)}, game)
            seen = [[p.planes[(PLANE[n], *cell(1, 1))] for n in ("unknown", "remembered", "castle")] for p in (blank, known)]
            self.assertEqual(seen, [[1, 0, 0], [1, 1, bool(whole["types"][code].get("castle"))]])


class ErrandInGameTest(unittest.TestCase):
    def test_only_the_named_unit_is_shown_the_way(self):
        with Game("Secrets of the Ancients", "01_Slipping_Away", ease=100) as game:
            request = game.next_request()
            position, actions = encode(request, game)
            hexes = {(u["x"], u["y"]): u["id"] for u in request["units"]}
            closer, done = (position.features[:, FEATURE[f]] for f in ("move_errand_closer", "move_errand_done"))
            self.assertEqual({hexes[actions[i][1:3]] for i in np.flatnonzero(closer)}, {"Ardonna"})
            self.assertEqual({actions[i][3:] for i in np.flatnonzero(done)}, {(39, 2)})


class StartsTest(unittest.TestCase):
    def test_difficulty_of_one_scenario(self):
        self.assertEqual(with_difficulty("A/b@1", 2), ("A/b", 1))
        self.assertEqual(with_difficulty("A/b", 2), ("A/b", 2))

    def test_a_win_makes_a_start_for_the_next_scenario(self):
        with tempfile.TemporaryDirectory() as tmp:
            network, tmp = f"{tmp}/n.pt", Path(tmp)
            save(network, Network(16, 2))
            following = ["RL_Test/rl_second"]
            for seed in range(20):  # the network knows nothing, but the enemy is weak
                row, steps = play((network, 0, "RL_Test/rl_test", seed, False, True, 0, 0, None, None, (tmp, following), False, False))
                if row["result"] == "victory":
                    break
            self.assertEqual(row["result"], "victory")
            self.assertEqual(len(steps), row["decisions"])
            (start,) = find_starts(tmp, following)[following[0]]
            row, _ = play((network, 0, following[0], 1, False, True, 0, 0, None, start, (tmp, following), False, False))
            self.assertIn(row["result"], ("victory", "defeat"))
            self.assertNotIn("carried", row)
            known = {following[0]: [{"carried": dict.fromkeys(CARRIED, n % 7), "ease": 0, "success": 0.5} for n in range(ENOUGH)]}
            for seed in range(20):
                row, better = play((network, 0, "RL_Test/rl_test", seed, False, True, 0, 0, None, None, (tmp, following), False, False,
                                    False, None, 0, False, Prospects(known, {})))
                if row["result"] == "victory":
                    break
            self.assertAlmostEqual(row["worth"], 0.5, places=2)
            self.assertAlmostEqual(better[-1][4], reward(1.0), places=2)  # what the last decision led to
            self.assertAlmostEqual(steps[-1][4], 1, places=5)
            row, _ = play((network, 0, following[0], 1, False, True, 0, 0, None, start, (tmp, following), False, False, False, None, 0,
                           False, Prospects({}, {})))
            self.assertEqual(sorted(row["carried"]), sorted(CARRIED))
            row, _ = play((network, 0, "RL_Test/rl_test@1", seed, False, True, 0, 0, None, None, (tmp, following), False, False))
            self.assertIn(row["result"], ("victory", "defeat"))  # a win leads to rl_second@1, which nobody asked for
            self.assertFalse((tmp / "RL_Test" / "rl_second@1").exists())
            drop_old_starts(tmp, following, keep=1)
            self.assertEqual(len(find_starts(tmp, following)), 1)


    def test_a_run_goes_on_with_its_own_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            network, tmp = f"{tmp}/n.pt", Path(tmp)
            save(network, Network(16, 2))
            scenarios = ["RL_Test/rl_test", "RL_Test/rl_second"]
            for seed in range(20):
                row, steps = play((network, 0, "RL_Test/rl_test", seed, False, True, 0, 0, None, None, (tmp / "starts", scenarios), False,
                                   False, False, None, 0, False, None, True))
                if row["result"] == "victory":
                    break
            (second,) = row["then"]
            self.assertEqual((row["scenario"], second["scenario"]), tuple(scenarios))
            self.assertIn(second["result"], ("victory", "defeat"))
            self.assertEqual(len(steps), row["decisions"] + second["decisions"])
            self.assertAlmostEqual(steps[-1][4], 1 if second["result"] == "victory" else -1, places=5)
            self.assertEqual(len(find_starts(tmp / "starts", scenarios)["RL_Test/rl_second"]), 1)  # for others that begin there
            self.assertEqual(how_far([(row, steps)], scenarios[:1])["RL_Test/rl_test"]["runs"], 1)
            self.assertEqual(all_rows([(row, steps)]), [row, second])

    def test_where_campaigns_begin(self):
        self.assertEqual(first_scenarios(["A/01_a@3", "A/01_a", "A/02_b@1", "B/04a_d", "B/01_c"]), ["A/01_a@3", "A/01_a", "B/01_c"])


class ProspectsTest(unittest.TestCase):
    start = {"gold": 20, "units": 6, "cost": 100, "experience": 20}

    def games(self, count, chance):
        rng = random.Random(1)
        for _ in range(count):
            start = {"gold": rng.randint(0, 100), "units": rng.randint(3, 9), "cost": 100, "experience": rng.randint(0, 50)}
            yield {"carried": start, "ease": rng.choice((0, 80)), "success": float(rng.random() < chance(start))}

    def test_finds_out_what_helps_later(self):
        prospects = Prospects({"b": list(self.games(400, lambda start: start["gold"] / 100))}, {"b": 80})
        poor, rich = (prospects.judge("b", {**self.start, "gold": gold})[0] for gold in (20, 80))
        self.assertAlmostEqual(poor, 0.2, delta=0.12)
        self.assertAlmostEqual(rich, 0.8, delta=0.12)
        self.assertAlmostEqual(prospects.judge("b", {**self.start, "units": 9})[0], poor, delta=0.1)

    def test_rewards_in_proportion_to_the_usual_start(self):
        prospects = Prospects({"b": list(self.games(400, lambda start: start["gold"] / 500))}, {"b": 80})
        poor, usual, rich = (prospects.judge("b", {**self.start, "gold": gold})[1] for gold in (10, 50, 90))
        self.assertAlmostEqual(usual, 1, delta=0.35)
        self.assertGreater(rich, 1.8 * poor)
        self.assertEqual(reward(100.0), reward(None))
        self.assertAlmostEqual(reward(1.0) + 1, 2 * (reward(0.0) + 1))  # half of a usual victory's count is for later

    def test_does_not_judge_from_few_games(self):
        self.assertEqual(Prospects({"b": list(self.games(20, lambda start: 0.5))}, {}).judge("b", {}), (None, None))

    def test_later_scenarios_count_less(self):
        self.assertEqual(success(False, 1.0), 0)
        self.assertEqual(success(True, None), 1)
        self.assertEqual(success(True, 0.0), 1 - LATER)

    def test_keeps_the_newest_games(self):
        row = {"scenario": "b", "carried": self.start, "ease": 0, "result": "victory", "worth": None}
        memory = remember({}, [row, {**row, "result": "failed"}, {k: v for k, v in row.items() if k != "carried"}])
        self.assertEqual(memory, {"b": [{"carried": self.start, "ease": 0, "success": 1.0}]})
        memory = remember(memory, [{**row, "result": "defeat"}] * MEMORY)
        self.assertEqual((len(memory["b"]), memory["b"][0]["success"]), (MEMORY, 0.0))


class EasierTest(unittest.TestCase):
    def test_weaker_enemies(self):
        health = []
        for ease in (0, 50, 100):
            with Game("Eastern_Invasion", "01_Eastern_Invasion", ease=ease) as game:
                request = game.next_request()
                self.assertEqual((request["turn"], request["max_turns"]), (1, 11))
                health.append({u["type"]: u["max_hp"] for u in request["units"] if u["side"] == 2 and u["leader"]})
        real, half, weakest = (h["Death Knight"] for h in health)
        self.assertAlmostEqual(half / real, 0.6, delta=0.02)
        self.assertAlmostEqual(weakest / real, 0.2, delta=0.02)

    def test_closer_with_fewer_enemies(self):
        gaps = []
        for ease in (0, 50, 75, 100):
            with Game("Secrets of the Ancients", "01_Slipping_Away", ease=ease) as game:
                units = game.next_request()["units"]
                own = [u for u in units if u["side"] == 1]
                self.assertEqual(len(own), 7)
                self.assertNotIn((39, 2), [(u["x"], u["y"]) for u in own])
                gaps += [distance(u["x"], u["y"], 39, 2) for u in own if u["id"] == "Ardonna"]
        self.assertEqual(gaps[0], gaps[1])  # the real start, with fewer enemies
        self.assertGreater(gaps[1], gaps[2])
        self.assertEqual(gaps[3], 1)

    def test_more_turns(self):
        for ease, turns in ((0, 24), (50, 30), (100, 36)):
            with Game("Two_Brothers", "03_Guarded_Castle", ease=ease) as game:
                game.next_request()  # the password
                game.reply(1)
                self.assertEqual(game.next_request()["max_turns"], turns)

    def test_levels(self):
        def rows(level, won, lost):
            return [{"ease": level, "result": r} for r in ["victory"] * won + ["defeat"] * lost]
        self.assertEqual(next_level(100, rows(100, 5, 5)), 97)
        self.assertEqual(next_level(100, rows(100, 8, 2)), 85)
        self.assertEqual(next_level(60, rows(60, 0, 10)), 62)
        self.assertEqual(next_level(60, rows(60, 3, 7)), 60)
        self.assertEqual(next_level(60, rows(60, 4, 6)), 57)
        self.assertEqual(next_level(3, rows(3, 9, 1)), 0)
        self.assertEqual(next_level(60, rows(100, 10, 0)), 60)  # wins from easier starts do not count
        self.assertEqual(next_level(0, rows(0, 0, 10)), 0)
        self.assertEqual(starts(0, 4, random), [0] * 4)
        self.assertEqual(starts(80, 64, random).count(0), 8)

    def test_more_games_for_what_it_loses(self):
        games = share_games(320, {"easy": 0.9, "half": 0.5, "never": 0})
        self.assertLess(games["easy"], games["half"])
        self.assertLess(games["half"], games["never"])
        self.assertGreater(games["easy"], 60)
        games = share_games(320, {"easy": 0.9, "slipping": 0.8, "never": 0}, ["slipping"])
        self.assertEqual(games["slipping"], games["never"])
        self.assertLess(games["easy"], games["slipping"])
        games = share_games(320, {"solved": 0.96, "easy": 0.9, "never": 0})
        self.assertLess(games["solved"], games["easy"] * 0.6)
        self.assertGreater(games["solved"], 0)
        rows = [{"scenario": "a", "ease": e, "result": r} for e, r in ((0, "victory"), (0, "defeat"), (50, "victory"))]
        self.assertEqual(recent_wins({"a": 0.1, "b": 0.3}, rows), {"a": 0.2, "b": 0.3})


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

    def test_credit_per_turn_does_not_depend_on_the_number_of_decisions(self):
        few, _ = credit([0.0] * 4, [0.0] * 4, 1.0, turns=[1, 2, 3, 4])
        many, _ = credit([0.0] * 40, [0.0] * 40, 1.0, turns=[1 + i // 10 for i in range(40)])
        np.testing.assert_allclose(many[::10], few, atol=1e-6)
        np.testing.assert_allclose(many[9::10], few, atol=1e-6)
        np.testing.assert_allclose(few, [(0.967 * 0.8) ** n for n in (3, 2, 1, 0)], atol=1e-6)

    def test_a_run_is_rewarded_as_a_whole(self):
        # Two decisions in each of two scenarios. The first one was won, so the run went on.
        job = [None] * 13 + [False, None, 0]
        def part(n=2, made=()):
            return [[("x", 0, 0.0, 0.0)] * n, [0.0] * n, [False] * n, [1] * n, set(made)]
        lost = credited([part(), part()], [{"reward": 1.0}, {"reward": -1.0}], job)
        won = credited([part(), part()], [{"reward": 1.0}, {"reward": 1.0}], job)
        at_once = credited([part()], [{"reward": -1.0}], job)
        self.assertEqual((len(lost), len(at_once)), (4, 2))
        self.assertAlmostEqual(lost[3][4], -1, places=5)
        fade = DISCOUNT * TRACE
        self.assertAlmostEqual(lost[1][4], 1 - ONWARD - ONWARD * fade * fade, places=5)
        run = [("x", 0, 0.0, v) for v in (0, 0, 0, DISCOUNT * 1.0)]
        exact = credited([[run[:2], *part()[1:]], [run[2:], *part()[1:]]], [{"reward": 1.0}, {"reward": 1.0}], job)
        self.assertAlmostEqual(won[3][4], 1, places=5)
        self.assertGreater(exact[1][3], won[1][3])  # a good outcome later counts for the end of the first scenario
        self.assertEqual(len(credited([part(2, [0]), part(2, [1])], [{"reward": 1.0}, {"reward": -1.0}], job)), 2)  # made to explore

    def test_every_completed_scenario_counts_the_same(self):
        job = [None] * 13 + [False, None, 0, False, None, True, True, (0.2, 0.05)]
        def first_and_last(won):  # of a run of 300 decisions per scenario, whatever the bot expected
            part = [[("x", 0, 0.0, 0.9)] * 300, [0.0] * 300, [False] * 300, [1] * 300, set()]
            rows = [{"reward": 1.0, "result": "victory", "turn": 9, "turns": 24}] * won + [{"reward": -1.0, "result": "defeat", "turn": 12, "turns": 24}]
            steps = credited([part] * (won + 1), rows, job)
            return steps[0][4], steps[-1][4]
        for won in range(6):
            first, last = first_and_last(won)
            self.assertAlmostEqual(first, LOST + 0.2 * won + 0.025, places=4)
            self.assertAlmostEqual(last, LOST + 0.025, places=4)
        part = [[("x", 0, 0.0, 0.0)] * 2, [0.0] * 2, [False] * 2, [1] * 2, set()]
        finished = credited([part, part], [{"reward": 1.0, "result": "victory"}] * 2, job)
        self.assertAlmostEqual(finished[0][4], LOST + 0.4, places=5)  # the last one counts like the others

    def test_expectations_come_first(self):
        first = [None] * 13 + [False, None, 0, False, None, True, True]
        part = [[("x", 0, 0.0, 0.9)] * 2, [0.0] * 2, [False] * 2, [1] * 2, set()]
        steps = credited([part, part], [{"reward": 1.0}, {"reward": -1.0}], first)  # whatever the bot expected, 0.9 here
        self.assertAlmostEqual(steps[2][4], -DISCOUNT, places=5)
        self.assertAlmostEqual(steps[0][4], DISCOUNT * (1 - ONWARD - ONWARD * DISCOUNT ** 2), places=5)

        old, record = positions("RL_Test/rl_tiny", 40)
        batch = collate([r[1] for r in record])
        before = [x.detach() for x in old(batch)]
        args = Namespace(clip=0.2, value_weight=0.5, entropy=0.01, passes=2, batch=16)
        steps = [(pack(r[1]), r[2], r[3], i % 5 - 2.0, -0.9) for i, r in enumerate(record)]
        optimizer = torch.optim.Adam(old.parameters(), 0.01)
        for _ in range(3):
            learn(old, optimizer, steps, args, only_expect=True)
        after = old(batch)
        self.assertTrue(torch.equal(before[0], after[0]))  # it still plays the same
        self.assertLess(after[1].mean(), before[1].mean() - 0.2)

    def test_every_game_can_count_the_same(self):
        weighed = weigh_games([[("a",)] * 30, [], [("b",)] * 10])
        self.assertEqual([len(weighed), weighed[0], weighed[-1]], [40, ("a", 20 / 30), ("b", 2.0)])


if __name__ == "__main__":
    unittest.main()

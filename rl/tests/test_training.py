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
from train import DISCOUNT, credit, learn, next_level, pack, recent_wins, share_games, start_worker, starts, with_difficulty  # noqa: E402
from wesnoth_rl import Game  # noqa: E402
from wesnoth_rl.encode import (FEATURE, FEATURES, GLOBALS, PLANE, PLANES, Progress, Surroundings, cell, distance,  # noqa: E402
                               encode, neighbours)  # noqa: E402
from wesnoth_rl.learned_policy import LearnedPolicy  # noqa: E402
from wesnoth_rl.memory import FORGET, Memory  # noqa: E402
from wesnoth_rl.network import Hexes, HexConv, Network, collate, load, save  # noqa: E402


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


class DifficultyTest(unittest.TestCase):
    def test_difficulty_of_one_scenario(self):
        self.assertEqual(with_difficulty("A/b@3"), ("A/b", 3))
        self.assertEqual(with_difficulty("A/b"), ("A/b", None))

    def test_the_game_uses_it(self):
        for difficulty, name in ((None, "NORMAL"), (3, "HARD")):
            with Game("The_South_Guard", "01_Born_to_the_Banner", difficulty=difficulty) as game:
                game.next_request()
                self.assertEqual(game.start["difficulty"], name)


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


class LearnTest(unittest.TestCase):
    def test_several_processes_learn_the_same_as_one(self):
        old, record = positions("RL_Test/rl_tiny", 40)
        args = Namespace(clip=0.2, value_weight=0.5, entropy=0.01, passes=2, batch=16, workers=3)
        steps = [(pack(r[1]), r[2], r[3], i % 5 - 2.0, i % 3 - 1.0) for i, r in enumerate(record)]
        results = []
        with ProcessPoolExecutor(3, initializer=start_worker) as pool:
            for used in (None, pool):
                network = Network(**old.config)
                network.load_state_dict(old.state_dict())
                random.seed(1)
                numbers = learn(network, torch.optim.SGD(network.parameters(), 0.1), steps, args, used)
                results.append((numbers, torch.nn.utils.parameters_to_vector(network.parameters())))
        for name in ("value_error", "entropy", "drift"):
            self.assertAlmostEqual(results[0][0][name], results[1][0][name], delta=1e-3)
        torch.testing.assert_close(results[0][1], results[1][1], atol=1e-5, rtol=1e-4)
        self.assertGreater((results[0][1] - torch.nn.utils.parameters_to_vector(old.parameters())).abs().max(), 1e-3)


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


class ErrandTest(unittest.TestCase):
    def test_only_the_named_unit_is_shown_the_way(self):
        with Game("Secrets of the Ancients", "01_Slipping_Away", ease=100) as game:
            request = game.next_request()
            position, actions = encode(request, game)
            hexes = {(u["x"], u["y"]): u["id"] for u in request["units"]}
            closer, done = (position.features[:, FEATURE[f]] for f in ("move_errand_closer", "move_errand_done"))
            self.assertEqual({hexes[actions[i][1:3]] for i in np.flatnonzero(closer)}, {"Ardonna"})
            self.assertEqual({actions[i][3:] for i in np.flatnonzero(done)}, {(39, 2)})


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

    def test_levels(self):
        def rows(level, won, lost):
            return [{"ease": level, "result": r} for r in ["victory"] * won + ["defeat"] * lost]
        self.assertEqual(next_level(100, rows(100, 5, 5)), 97)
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
        rows = [{"scenario": "a", "ease": e, "result": r} for e, r in ((0, "victory"), (0, "defeat"), (50, "victory"))]
        self.assertEqual(recent_wins({"a": 0.1, "b": 0.3}, rows), {"a": 0.2, "b": 0.3})


class CreditTest(unittest.TestCase):
    def test_exact_values_need_no_correction(self):
        potentials, n = [0.1, 0.3, 0.2], 3
        values = [DISCOUNT ** (n - 1 - t) - potentials[t] for t in range(n)]
        advantages, returns = credit(values, potentials, 1.0)
        np.testing.assert_allclose(advantages, 0, atol=1e-6)
        np.testing.assert_allclose(returns, values, atol=1e-6)


if __name__ == "__main__":
    unittest.main()

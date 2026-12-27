"""Run with: python3 -m unittest discover -s rl/tests   (needs a built Wesnoth, see rl/README.md)"""
import gzip
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_rl import Game, GameError  # noqa: E402
from wesnoth_rl.goals import objective_lines  # noqa: E402

TEST = ("RL_Test", "rl_test")


def units(request):
    return {u["id"]: u for u in request["units"]}


def finish(game, request, odds=None):
    """Attack Foe with the veteran until Foe is dead, then keep ending turns."""
    advancement = None
    while request is not None:
        if request["t"] == "choice":
            advancement = request
            game.reply(2)
        else:
            foe, veteran = units(request).get("Foe"), units(request).get("Veteran")
            near = [a for a in request["attacks"] if veteran and a[:2] == [veteran["x"], veteran["y"]]
                    and foe and a[2:] == [foe["x"], foe["y"]]]
            around = [h for h in (veteran or {}).get("reach", []) if foe and max(abs(h[0] - foe["x"]), abs(h[1] - foe["y"])) == 1]
            if near:
                if odds is not None:
                    odds.append((veteran["hp"], foe["hp"], request["odds"][request["attacks"].index(near[0])]))
                game.reply(("attack", *near[0], 1))
            elif around:
                game.reply(("move", veteran["x"], veteran["y"], *around[0]))
            else:
                game.reply(("end",))
        request = game.next_request()
    return advancement


class ConnectionTest(unittest.TestCase):
    def test_observation_choice_levelup_victory_replay(self):
        with tempfile.TemporaryDirectory() as tmp, Game(*TEST, audit=True, replay_to=Path(tmp) / "r.gz") as game:
            choice = game.next_request()
            self.assertEqual((choice["t"], choice["kind"], choice["options"]), ("choice", "story", ["Gold", "Healer"]))
            game.reply(2)
            obs = game.next_request()
            self.assertIn("Healer", units(obs))  # the choice had its effect
            self.assertNotIn("Hider", units(obs))
            self.assertEqual((obs["hidden"], obs["leaked"]), (1, 0))
            self.assertEqual(sorted(obs["recruit_hexes"]), [[2, 4], [3, 3], [3, 5], [4, 4]])

            veteran = game.unit_stats["Veteran"]
            self.assertEqual(veteran["defense"]["Gg"], 40)
            self.assertEqual(veteran["move_cost"]["Gg"], 1)
            self.assertEqual(veteran["resist"]["blade"], 0)
            self.assertEqual([a["name"] for a in veteran["attacks"]], ["spear", "javelin"])
            self.assertTrue(game.map["types"]["Kh"]["keep"])

            game.reply(("recruit", "Spearman", 3, 3))
            obs = game.next_request()
            self.assertTrue(game.last_result["ok"])
            self.assertEqual(obs["gold"], 40 - game.recruit_stats["Spearman"]["cost"])

            self.assertEqual(sorted(m[:2] for m in obs["menu"]), [[2, 3], [2, 4], [3, 5], [4, 3], [4, 4]])
            self.assertEqual({tuple(m[2:]) for m in obs["menu"]}, {("hire guard", "Hire a guard (5 Gold)")})
            gold = obs["gold"]
            game.reply(("menu", "hire guard", 4, 4))
            obs = game.next_request()
            self.assertTrue(game.last_result["ok"])
            self.assertEqual((units(obs)["Guard"]["x"], units(obs)["Guard"]["y"], obs["gold"]), (4, 4, gold - 5))
            self.assertNotIn("menu", obs)  # its condition no longer holds

            game.reply(("move", 3, 4, 90, 90))
            obs = game.next_request()
            self.assertFalse(game.last_result["ok"])  # refused, and the game goes on

            odds = []
            advancement = finish(game, obs, odds)
            for hp, foe_hp, (suggested, *weapons) in odds:
                self.assertIn(suggested, range(1, len(weapons) + 1))  # after a level-up it can have another number of weapons
                for kill, death, dealt, taken in weapons:
                    self.assertTrue(0 <= kill <= 1 and 0 <= death <= 1 and 0 < dealt <= foe_hp and 0 <= taken <= hp)
            self.assertTrue(odds)
            self.assertEqual(advancement["kind"], "advancement")
            self.assertEqual(game.result["result"], "victory")
            self.assertEqual(game.result["levelups"], 1)
            self.assertEqual([e for e in game.errors() if "E_OFF_MAP" not in e], [])
            replay = gzip.open(game.replay, "rt").read()
            self.assertIn("[recruit]", replay)
            self.assertIn("rl_bridge_menu", replay)

    def test_next_scenario_with_gold_units_and_memory(self):
        def check(game, choice):
            self.assertEqual((choice["t"], choice["options"][1]), ("choice", "Swordfish!"))
            self.assertIn("swordfish", game.heard)
            self.assertNotIn("trout", game.heard)
            game.reply(2)
            obs = game.next_request()
            recall = {u["id"]: u for u in obs["recall"]}
            self.assertEqual(sorted(recall), ["Healer", "Veteran"])
            self.assertEqual(recall["Veteran"]["level"], 2)
            self.assertGreater(obs["gold"], 12)  # 10 is what the scenario gives when nothing is carried over
            goal = obs["goals"][0]
            self.assertEqual(goal["type"], "explore")
            for x, y in goal["hexes"]:
                self.assertEqual(game.map["terrain"][y - 1][x - 1], "")
            self.assertTrue(goal["hexes"])
            game.reply(("recall", "Veteran", 3, 5))
            after = game.next_request()
            self.assertTrue(game.last_result["ok"])
            self.assertIn("Veteran", units(after))
            self.assertEqual([u["id"] for u in after["recall"]], ["Healer"])
            self.assertEqual(after["gold"], obs["gold"] - recall["Veteran"]["cost"])
            return obs["gold"]

        with tempfile.TemporaryDirectory() as tmp:
            start = Path(tmp) / "start.gz"
            with Game(*TEST) as game:
                game.next_request()
                game.reply(2)
                finish(game, game.next_request())
                self.assertEqual(game.result["result"], "victory")
                self.assertTrue(game.next_scenario())
                game.save_start(start)
                gold = check(game, game.next_request())
                self.assertEqual(game.key, "RL_Test/rl_second")
            for _ in range(2):  # a start can be used many times
                with Game("RL_Test", "rl_second", start=start) as game:
                    self.assertEqual(check(game, game.next_request()), gold)
            with Game("RL_Test", "rl_test", difficulty=1) as game:
                game.next_request()
                self.assertEqual(game.start["difficulty"], "NORMAL")
            with self.assertRaises(ValueError):
                Game("RL_Test", "rl_tiny", start=start)

    def test_record_mode(self):
        messages = []
        with Game(*TEST, mode="record", on_message=messages.append) as game:
            self.assertIsNone(game.next_request())
        kinds = [m["t"] for m in messages]
        demos = [m["action"] for m in messages if m["t"] == "demo"]
        self.assertTrue(demos)
        for i, kind in enumerate(kinds):
            if kind == "demo":
                self.assertEqual(kinds[i - 1], "obs")
                action, obs = messages[i]["action"], messages[i - 1]
                if action[0] in ("move", "attack"):
                    self.assertIn(tuple(action[1:3]), {(u["x"], u["y"]) for u in obs["units"] if u["side"] == 1})
        self.assertIsNotNone(game.result)

    def test_unknown_scenario_is_reported(self):
        with Game("RL_Test", "no_such_scenario", timeout=5) as game, self.assertRaises(GameError):
            game.next_request()


class GoalsTest(unittest.TestCase):
    def test_objective_lines(self):
        text = ("<big>Victory:</big>\n<span foreground=\"#00ff00\">&#8226; Win</span>\nAlternative objective:\n"
                "<span>&#8226; Or this</span>\n\n<big>Defeat:</big>\n<span>&#8226; Lose</span>\n\n"
                "Gold carryover:\n<span>&#8226; 40%</span>")
        self.assertEqual(objective_lines(text), [(True, "Win"), (True, "Or this"), (False, "Lose")])


if __name__ == "__main__":
    unittest.main()

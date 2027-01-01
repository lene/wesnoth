"""Checks of playing on one computer and learning on another. Needs PyTorch, a built Wesnoth, moto[server] and boto3."""
import copy
import io
import json
import os
import random
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
import zipfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

RL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RL))
import exchange  # noqa: E402
import train  # noqa: E402
from tests.test_training import positions  # noqa: E402
from wesnoth_rl import game, goals  # noqa: E402
from wesnoth_rl.network import Network  # noqa: E402

SMALL = ["--scenarios", "RL_Test/rl_tiny", "--games", "8", "--channels", "16", "--blocks", "1", "--workers", "2"]


class ExchangeTest(unittest.TestCase):
    def test_games_arrive_unchanged(self):
        steps = [(train.pack(r[1]), r[2], r[3], 0.5, -1.0) for r in positions("RL_Test/rl_tiny", 20)[1]]
        packed = exchange.pack_game(steps, train.unpack)
        self.assertLess(sum(map(len, packed)), sum(len(s[0]) for s in steps) / 2)
        after = exchange.unpack_game(packed, train.pack)
        self.assertEqual([s[1:] for s in after], [s[1:] for s in steps])
        for new, old in zip(after, steps):
            new, old = train.unpack(new[0]), train.unpack(old[0])
            for name, value in vars(old).items():
                np.testing.assert_array_equal(getattr(new, name), value)

    def test_graphics_cards_learn_the_same(self):
        old, record = positions("RL_Test/rl_tiny", 40)
        args = Namespace(clip=0.2, value_weight=0.5, entropy=0.01, passes=2, batch=16)
        steps = [(train.pack(r[1]), r[2], r[3], i % 5 - 2.0, i % 3 - 1.0) for i, r in enumerate(record)]
        results = []
        for used in (None, card := train.GraphicsCard(2, tries=2)):
            card.portion = 5
            network = Network(**old.config)
            network.load_state_dict(old.state_dict())
            random.seed(1)
            numbers = train.learn(network, torch.optim.SGD(network.parameters(), 0.1), steps, args, used)
            results.append((numbers, torch.nn.utils.parameters_to_vector(network.parameters())))
        self.assertTrue(all(card.seconds.values()))  # it tried both ways
        self.assertEqual(results[0][0].keys(), results[1][0].keys())
        torch.testing.assert_close(results[0][1], results[1][1], atol=1e-5, rtol=1e-4)

    def test_scenarios_change_while_it_goes_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            place, out = Path(tmp, "place"), Path(tmp, "out")
            store = exchange.open_store(place)
            learner = "train.py", out, *SMALL, "--rounds", 5, "--ahead", 2, "--expect-first", 1, "--play-at", place, "--starts", out / "starts"
            first = self.start(*learner)
            player = self.start("player.py", place, "--workers", 2, "--wait", 0.2)
            self.until(lambda: (out / "log.jsonl").exists())
            packed = io.BytesIO()
            with tarfile.open(fileobj=packed, mode="w") as tar:
                for name in "a.gz", "a.gz.json":  # only for a scenario that is not played here
                    tar.addfile(tarfile.TarInfo(f"starts/RL_Test/rl_test/{name}"))
            store.write("plan-starts.tar", packed.getvalue())
            rules = train.rules()
            store.write("plan.json", json.dumps({**rules, "scenarios": ["RL_Test/rl_second"], "levels": {}}).encode())
            self.until(lambda: len((out / "log.jsonl").read_text().splitlines()) >= 3)
            self.kill(first)
            self.assertEqual(self.start(*learner).wait(200), 0)  # still says rl_tiny, but the change counts
            self.assertEqual(player.wait(60), 0)
            played = [list(json.loads(line)["scenarios"]) for line in (out / "log.jsonl").read_text().splitlines()]
            self.assertEqual(len(played), 5)
            self.assertEqual((played[0], played[-1]), (["RL_Test/rl_tiny"], ["RL_Test/rl_second"]))
            self.assertFalse((out / "starts" / "RL_Test" / "rl_test").exists())

    def test_starts_come_with_the_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, starts, packed = exchange.open_store(Path(tmp, "place")), Path(tmp, "starts"), io.BytesIO()
            exchange.write_start(starts, "A/old", "own.gz", b"own", b"{}")
            with tarfile.open(fileobj=packed, mode="w") as tar:
                for name in "A/old/b.gz", "A/new/b.gz", "A/other/b.gz":
                    for file, content in (name, b"save"), (f"{name}.json", b"{}"):
                        info = tarfile.TarInfo(f"starts/{file}")
                        info.size = len(content)
                        tar.addfile(info, io.BytesIO(content))
            elsewhere = exchange.Elsewhere(store, None, starts)
            self.assertIsNone(elsewhere.new_plan())
            store.write("plan-starts.tar", packed.getvalue())
            store.write("plan.json", json.dumps({"scenarios": ["A/old", "A/new"]}).encode())
            self.assertEqual(elsewhere.new_plan(), {"scenarios": ["A/old", "A/new"]})
            self.assertIsNone(elsewhere.new_plan())
            self.assertEqual(sorted(str(p.relative_to(starts)) for p in starts.rglob("*.gz")), ["A/new/b.gz", "A/old/own.gz"])

    def test_rules_replace_those_of_this_computer(self):
        before = copy.deepcopy(train.rules())
        self.addCleanup(train.use_rules, before)
        train.use_rules({"goals": {"A/1": []}, "easier": {"A/1": {"fewer": 1}}})
        self.assertEqual((goals.ALL, game.EASIER), ({"A/1": []}, {"A/1": {"fewer": 1}}))
        train.use_rules(train.rules())  # when learner and player are one process
        self.assertEqual(goals.ALL, {"A/1": []})

    def start(self, *command):
        process = subprocess.Popen([sys.executable, *map(str, command)], cwd=RL, start_new_session=True)
        self.addCleanup(self.kill, process)
        return process

    @staticmethod
    def kill(process):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()

    def until(self, true, seconds=120):
        end = time.monotonic() + seconds
        while not true():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.05)

    @staticmethod
    def noted(store):
        """How many games the stored notebook knows."""
        data = store.read("notebooks.zip")
        return json.loads(zipfile.ZipFile(io.BytesIO(data)).read("RL_Test/rl_tiny.json"))["games"] if data else 0

    def test_both_sides_can_be_interrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            place, out = Path(tmp, "place"), Path(tmp, "out")
            store = exchange.open_store(place)
            learner = "train.py", out, *SMALL, "--rounds", 3, "--play-at", place, "--notebooks", out / "notebooks"
            player = "player.py", place, "--workers", 2, "--wait", 0.2, "--games-per-file", 2, "--note-every", 0
            first_learner, first_player = self.start(*learner), self.start(*player)
            self.until(lambda: exchange.finished_games(store, 1))
            self.until(lambda: self.noted(store))
            self.kill(first_player)
            there, noted = exchange.finished_games(store, 1), self.noted(store)
            self.assertLess(len(there), 4)
            second_player = self.start(*player)
            self.until(lambda: (out / "log.jsonl").exists())
            self.kill(first_learner)
            self.assertEqual(self.start(*learner).wait(200), 0)
            self.assertEqual(second_player.wait(60), 0)  # knows that the training has finished
            rounds = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
            self.assertEqual([r["round"] for r in rounds], [1, 2, 3])
            for r in rounds:
                self.assertEqual(r["scenarios"]["RL_Test/rl_tiny"]["games"], 8)
                games = exchange.finished_games(store, r["round"])
                self.assertEqual(sorted(i for some in games.values() for i in some), list(range(8)))  # none played twice
            # The second player went on with the notebook of the first one.
            self.assertGreaterEqual(self.noted(store), noted + 24 - sum(map(len, there.values())))
            self.assertTrue(there.keys() <= exchange.finished_games(store, 1).keys())


if __name__ == "__main__":
    unittest.main()

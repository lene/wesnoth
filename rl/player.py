#!/usr/bin/env python3
"""Plays the games that train.py --play-at orders from another computer, and hands them back (see exchange.py).

  player.py s3://bucket/runs/third --idle-minutes 20      ends when the training has finished or orders nothing for so long

It can be stopped at any time. Started again, it plays only the games that are missing."""
import argparse
import io
import os
import pickle
import tempfile
import time
import zipfile
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import exchange
import train


def play(job, rules):
    train.use_rules(rules)  # the learner can have newer ones than this computer
    row, steps = train.play(job)
    return row, exchange.pack_game(steps, train.unpack) if steps else None


class Round:
    """The games of one round that are still missing."""

    def __init__(self, store, number, directory, seconds, games_per_file):
        self.store, self.number, self.waiting, self.ready = store, number, deque(), []
        self.rules = None
        self.games_per_file = games_per_file
        order = store.read(f"jobs/{exchange.round_name(number)}")
        if not order:  # the learner is done with it
            return
        order = pickle.loads(order)
        self.rules = order.get("rules")
        there = {i for games in exchange.finished_games(store, number).values() for i in games}
        missing = [i for i in range(len(order["jobs"])) if i not in there]
        if not missing:
            return
        network = directory / f"{number}.pt"
        network.write_bytes(order["network"])
        starts = {path: exchange.write_start(directory / "starts" / str(number), Path(path).parent.name, Path(path).name, *files)
                  for path, files in order["starts"].items()}
        self.won = directory / "won" / str(number)
        jobs = {}
        for i in missing:
            job = list(order["jobs"][i])
            job[0], job[1] = str(network), number
            job[9] = job[9] and starts[job[9]]
            job[10] = job[10] and (self.won, job[10][1])
            if len(job) > 14 and job[14]:  # the games here share their notebooks, see Notebooks
                job[14] = str(directory / "notebooks"), job[14][1]
            jobs[i] = tuple(job)
        by_length = {id(job): i for i, job in jobs.items()}
        self.waiting.extend((by_length[id(job)], job) for job in train.longest_first(jobs.values(), seconds))
        self.missing = len(missing)

    def finished(self, i, row, game):
        self.ready.append((i, row, game))
        self.missing -= 1
        if len(self.ready) < self.games_per_file and self.missing:
            return
        starts = []
        if self.won.is_dir():
            for path in sorted(self.won.rglob("*.gz")):
                scenario = str(path.parent.relative_to(self.won))
                starts.append((scenario, path.name, *exchange.with_side_file(path)))
                path.unlink()
                Path(f"{path}.json").unlink()
        self.store.write(f"games/{exchange.round_name(self.number)}/" + "-".join(str(i) for i, *_ in self.ready),
                         pickle.dumps({"games": self.ready, "starts": starts}, 5))
        self.store.write("attempts-player", b"0")  # tells aws/worker.py that this machine works
        self.ready = []


class Notebooks:
    """Keeps what the bot noted about the scenarios in the store, as notebooks.zip, for the computer that plays next."""

    def __init__(self, store, directory):
        self.store, self.directory = store, directory
        directory.mkdir()
        if data := store.read("notebooks.zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as file:
                file.extractall(directory)
        self.kept = self.now()
        print(len(self.kept), "notebooks from earlier", flush=True)

    def now(self):
        """{path: when it changed}. Each file is replaced as a whole, so it can be read while games go on."""
        return {p: p.stat().st_mtime_ns for p in sorted(self.directory.rglob("*.json"))}

    def keep(self):
        if (now := self.now()) != self.kept:
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as file:
                for path in now:
                    file.write(path, path.relative_to(self.directory))
            self.store.write("notebooks.zip", data.getvalue())
            self.kept = now


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("place", help="s3://bucket/some/name or a directory")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--games-per-file", type=int, default=32, help="an interruption loses the games that are not in a file yet")
    parser.add_argument("--idle-minutes", type=float, default=20)
    parser.add_argument("--note-every", type=float, default=60, help="seconds between copies of the notebooks to the place")
    parser.add_argument("--wait", type=float, default=5, help="seconds between looks for new orders")
    args = parser.parse_args()
    store = exchange.open_store(args.place)
    seconds, known, running, rounds = {}, set(), {}, []
    active = looked = noted = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="wesnoth-ai-") as directory, \
            ProcessPoolExecutor(args.workers, initializer=train.start_worker) as pool:
        notebooks = Notebooks(store, Path(directory, "notebooks"))
        while True:
            waiting = sum(len(r.waiting) for r in rounds)
            # The next round begins while the last games of this one are still running.
            if waiting < args.workers and (not known or time.monotonic() - looked >= args.wait):
                looked = time.monotonic()
                for name in store.names("jobs/"):
                    if name not in known:
                        known.add(name)
                        found = Round(store, int(name), Path(directory), seconds, args.games_per_file)
                        if found.waiting:
                            print(f"round {int(name)}: {len(found.waiting)} games", flush=True)
                            rounds.append(found)
                if not running and not any(r.waiting for r in rounds):
                    if store.read("over"):
                        return print("the training has finished")
                    if time.monotonic() - active > 60 * args.idle_minutes:
                        return print(f"no orders for {args.idle_minutes:g} minutes")
            for r in rounds:
                while r.waiting and len(running) < args.workers + 2:
                    i, job = r.waiting.popleft()
                    running[pool.submit(play, job, r.rules)] = r, i, job[2]
            if not running:
                time.sleep(args.wait)
                continue
            for future in wait(running, args.wait, FIRST_COMPLETED).done:
                r, i, scenario = running.pop(future)
                row, game = future.result()
                active = time.monotonic()
                if "seconds" in row:
                    took = sum(r.get("seconds", 0) for r in (row, *row.get("then", ())))
                    seconds[scenario] = 0.9 * seconds.get(scenario, took) + 0.1 * took
                r.finished(i, row, game)
            if time.monotonic() - noted >= args.note_every or not running:
                notebooks.keep()
                noted = time.monotonic()
            rounds = [r for r in rounds if r.waiting or r.missing]


if __name__ == "__main__":
    main()

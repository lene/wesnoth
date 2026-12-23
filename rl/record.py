#!/usr/bin/env python3
"""Record games of the built-in AI.

  record.py out/recordings --games 1000        1,000 games on each training scenario; continues where it stopped
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from check import TRAINING
from wesnoth_rl import GameError
from wesnoth_rl.recording import record_game


def play(scenario, path):
    try:
        return scenario, record_game(scenario, path, timeout=300)["result"]
    except GameError as error:
        print("game failed:", str(error)[:300], flush=True)
        return scenario, "failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scenarios", nargs="+", default=TRAINING)
    parser.add_argument("--games", type=int, default=1000, help="games per scenario")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    wanted = []
    for number in range(args.games):
        for scenario in args.scenarios:
            path = args.directory / scenario.replace("/", "-").replace(" ", "_") / f"{number:05}.jsonl.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                wanted.append((scenario, path))
    print(f"{len(wanted)} games to record", flush=True)
    results = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        for n, job in enumerate(as_completed([pool.submit(play, *w) for w in wanted]), 1):
            results[job.result()] += 1
            if n % 100 == 0 or n == len(wanted):
                print(n, {f"{s}: {r}": c for (s, r), c in sorted(results.items())}, flush=True)


if __name__ == "__main__":
    main()

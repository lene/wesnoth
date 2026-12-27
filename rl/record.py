#!/usr/bin/env python3
"""Record games of the built-in AI, or of a trained network.

  record.py out/recordings --games 1000        1,000 games on each training scenario; continues where it stopped
  record.py ... --starts out/starts            begin with the gold and units of earlier wins, see campaign.py
  record.py ... --policy out/x/latest.pt       a network plays, for a later network that must not forget how it played
"""
import argparse
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from check import TRAINING
from wesnoth_rl import GameError
from wesnoth_rl.recording import record_game


def play(scenario, path, start, difficulty, policy):
    try:
        if policy:
            import torch
            from wesnoth_rl.learned_policy import LearnedPolicy
            torch.set_num_threads(1)
            policy = LearnedPolicy(policy)
        return scenario, record_game(scenario, path, policy, timeout=300, start=start, difficulty=difficulty)["result"]
    except GameError as error:
        print("game failed:", str(error)[:300], flush=True)
        return scenario, "failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scenarios", nargs="+", default=TRAINING)
    parser.add_argument("--games", type=int, default=1000, help="games per scenario")
    parser.add_argument("--starts", type=Path, help="scenarios that have starts here begin with a random one of them")
    parser.add_argument("--difficulty", type=int, help="from 1, the first in the campaign menu")
    parser.add_argument("--policy", metavar="FILE", help="trained network (needs PyTorch); default: the built-in AI")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    wanted, starts = [], {s: sorted((args.starts / s).glob("*.gz")) if args.starts else [] for s in args.scenarios}
    for number in range(args.games):
        for scenario in args.scenarios:
            path = args.directory / scenario.replace("/", "-").replace(" ", "_") / f"{number:05}.jsonl.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                start = random.choice(starts[scenario]) if starts[scenario] else None
                wanted.append((scenario, path, start, args.difficulty, args.policy))
    print(f"{len(wanted)} games to record", flush=True)
    results = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        for n, job in enumerate(as_completed([pool.submit(play, *w) for w in wanted]), 1):
            results[job.result()] += 1
            if n % 100 == 0 or n == len(wanted):
                print(n, {f"{s}: {r}": c for (s, r), c in sorted(results.items())}, flush=True)


if __name__ == "__main__":
    main()

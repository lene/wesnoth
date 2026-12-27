#!/usr/bin/env python3
"""Merge networks that were trained on different scenarios: one network learns to play like each of them where it is good.

  merge.py out/merged.pt --begin out/a/latest.pt --starts out/starts --games 24 \\
      --teacher out/a/latest.pt Liberty/01_The_Raid The_South_Guard/01_Born_to_the_Banner \\
      --teacher out/b/latest.pt Two_Brothers/02_The_Chase@1 Two_Brothers/03_Guarded_Castle@1

Each teacher plays its scenarios, and where it still practises with an easier start, mostly from there. The new network learns the probabilities that the teacher gave to all actions, not only the
one it took, and how good it thought its position was (Rusu et al. 2015, https://arxiv.org/abs/1511.06295).
"""
import argparse
import math
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from train import carries_over, find_starts, play, play_many, start_worker, starts, summarize, unpack
from wesnoth_rl.network import Network, collate, load, save

_teachers = {}  # each process loads them once


def compare(job):
    """For some positions of one teacher: the gradient, how far the network is from the teacher (Kullback-Leibler
    divergence), the error of the value, and how often both like the same action best."""
    config, weights, path, positions, half_precision, learn = job
    if path not in _teachers:
        _teachers[path] = load(path)[0]
        _teachers[path].half_precision = half_precision
    network = Network(**config)
    torch.nn.utils.vector_to_parameters(weights, network.parameters())
    network.half_precision = half_precision
    batch = collate([unpack(p) for p in positions])
    with torch.no_grad():
        right, worth = _teachers[path](batch)
    with torch.set_grad_enabled(learn):
        logp, value = network(batch)
        away, error = (right.exp() * (right - logp)).sum(), ((value - worth) ** 2).sum()
    if learn:
        (away + 0.5 * error).backward()
    first = same = 0
    for count in torch.bincount(batch["owner"]).tolist():
        same += int(right[first:first + count].argmax() == logp[first:first + count].argmax())
        first += count
    found = torch.cat([p.grad.flatten() for p in network.parameters()]) if learn else None
    return found, {"away": away.item(), "error": error.item(), "same": same, "positions": len(positions)}


def shares(numbers):
    return {k: round(numbers[k] / numbers["positions"], 4) for k in ("away", "error", "same")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--begin", type=Path, required=True, help="the network to begin with")
    parser.add_argument("--teacher", nargs="+", action="append", required=True, metavar=("NETWORK", "SCENARIO"))
    parser.add_argument("--games", type=int, default=24, help="games per scenario")
    parser.add_argument("--starts", type=Path, help="as for train.py")
    parser.add_argument("--passes", type=int, default=2, help="how often each position is used")
    parser.add_argument("--rate", type=float, default=3e-4, help="highest learning rate")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--workers", type=int, default=torch.get_num_threads())
    parser.add_argument("--half-precision", action="store_true", help="as for train.py")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    pool = ProcessPoolExecutor(args.workers, initializer=start_worker)
    carried = find_starts(args.starts, [s for _, *scenarios in args.teacher for s in scenarios])
    lessons, tests = [], {}
    for path, *scenarios in args.teacher:
        levels = load(path)[1].get("levels", {})
        for scenario in scenarios:
            began = time.monotonic()
            jobs = [(path, 0, scenario, random.getrandbits(48), False, True, 0, ease, None,
                     random.choice(carried[scenario]) if scenario in carried and carries_over(scenario, ease) else None, None, False, False)
                    for ease in starts(levels.get(scenario, 0), args.games, random)]
            random.shuffle(jobs)
            games = play_many(pool, jobs)
            print(summarize([row for row, _ in games]), f"{time.monotonic() - began:.0f} s", flush=True)
            kept = max(args.games // 12, 1)  # games to test with
            lessons += [(path, s[0]) for _, steps in games[kept:] for s in steps]
            tests[scenario] = (path, [s[0] for _, steps in games[:kept] for s in steps][:256])

    network, _ = load(args.begin)
    parameters = list(network.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.rate, eps=1e-5)

    def spread(path, positions, learn):
        weights = torch.nn.utils.parameters_to_vector(parameters).detach()
        return [(network.config, weights, path, positions[i:i + 32], args.half_precision, learn)
                for i in range(0, len(positions), 32)]

    def test():
        for scenario, (path, positions) in tests.items():
            numbers = Counter()
            for _, n in pool.map(compare, spread(path, positions, False)):
                numbers.update(n)
            print("  test", scenario, shares(numbers), flush=True)

    test()
    total, done, numbers, began = args.passes * len(lessons), 0, Counter(), time.monotonic()
    print(len(lessons), "positions to learn from", flush=True)
    for _ in range(args.passes):
        random.shuffle(lessons)
        for i in range(0, len(lessons), args.batch):
            part = lessons[i:i + args.batch]
            for group in optimizer.param_groups:
                group["lr"] = args.rate * (0.05 + 0.95 * (1 + math.cos(math.pi * done / total)) / 2)
            jobs = [job for path in {p for p, _ in part} for job in spread(path, [x for p, x in part if p == path], True)]
            results = list(pool.map(compare, jobs))
            whole = sum(r[0] for r in results) / len(part)
            position = 0
            for p in parameters:
                p.grad = whole[position:position + p.numel()].view_as(p).clone()
                position += p.numel()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            for _, n in results:
                numbers.update(n)
            done += len(part)
            if done // 5000 != (done - len(part)) // 5000:
                print(done, "of", total, shares(numbers), f"{time.monotonic() - began:.0f} s", flush=True)
                numbers = Counter()
                save(args.out, network, round=0, decisions=0)
        test()
    save(args.out, network, round=0, decisions=0)


if __name__ == "__main__":
    main()

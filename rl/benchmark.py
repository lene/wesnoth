#!/usr/bin/env python3
"""Measure speed with random moves, and how often the built-in AI wins.

  benchmark.py --speed-games 20 --win-games 200 --out result.json
  benchmark.py --speed-games 20 --win-games 0 --channels 64      an untrained network chooses the moves (needs PyTorch)
"""
import argparse
import json
import os
import platform
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from check import TRAINING
from wesnoth_rl import Game, GameError
from wesnoth_rl.random_policy import RandomPolicy

HELD_OUT = ["Heir_To_The_Throne/01_The_Elves_Besieged", "Dead_Water/01_Invasion", "Winds_of_Fate/01_The_Hunt"]


_networks = {}


def untrained(channels, blocks):
    """A network with random weights: as slow as a trained one of the same size."""
    if (channels, blocks) not in _networks:
        import torch
        from wesnoth_rl.network import Network
        torch.set_num_threads(1)
        _networks[channels, blocks] = Network(channels, blocks)
    return _networks[channels, blocks]


def play(job):
    scenario, number, mode, *size = job
    count, policy, thinking, started = Counter(), RandomPolicy(number), 0, time.monotonic()
    if size:
        from wesnoth_rl.learned_policy import LearnedPolicy
        policy = LearnedPolicy(untrained(*size), number)

    def on_message(message):
        count[message["t"]] += 1

    try:
        with Game(*scenario.split("/"), mode=mode, timeout=300, on_message=on_message) as game:
            while (request := game.next_request()) is not None:
                asked = time.monotonic()
                action = policy(request, game)
                thinking += time.monotonic() - asked
                game.reply(action)
            end = {k: game.result[k] for k in ("result", "turn", "lost", "killed", "levelups", "recruited")}
    except GameError as error:
        end = {"result": "failed", "error": str(error)[:300]}
    return {"scenario": scenario, "decisions": count["obs"], "seconds": time.monotonic() - started,
            "thinking": thinking, **end}


def run(jobs, workers):
    started = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(play, jobs))
    return rows, time.monotonic() - started


def speed(games, workers, size=()):
    rows, wall = run([(s, n, "policy", *size) for n in range(games) for s in TRAINING], workers)
    decisions = sum(r["decisions"] for r in rows)
    return {"workers": workers, "games": len(rows), "failed": sum(r["result"] == "failed" for r in rows),
            "decisions": decisions, "wall": round(wall, 1), "decisions_per_second": round(decisions / wall, 1),
            "share_of_time_choosing": round(sum(r["thinking"] for r in rows) / sum(r["seconds"] for r in rows), 2),
            "by_scenario": {s: round(sum(r["decisions"] for r in rows if r["scenario"] == s)
                                     / sum(r["seconds"] for r in rows if r["scenario"] == s), 1) for s in TRAINING}}


def win_rates(games, workers):
    out = {}
    rows, wall = run([(s, n, "record") for n in range(games) for s in TRAINING + HELD_OUT], workers)
    for scenario in TRAINING + HELD_OUT:
        mine = [r for r in rows if r["scenario"] == scenario]
        done = [r for r in mine if r["result"] != "failed"]
        n = max(len(done), 1)
        out[scenario] = {"games": len(done), "won": sum(r["result"] == "victory" for r in done),
                         "errors": [r["error"] for r in mine if "error" in r][:2]}
        for key in ("turn", "lost", "killed", "levelups", "recruited", "decisions", "seconds"):
            out[scenario]["mean_" + key] = round(sum(r[key] for r in done) / n, 2)
    return out, round(wall, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speed-games", type=int, default=20, help="games per scenario for each number of workers")
    parser.add_argument("--win-games", type=int, default=200, help="built-in AI games per scenario; 0 to skip")
    parser.add_argument("--channels", type=int, default=0, help="measure speed with an untrained network this wide")
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--out")
    args = parser.parse_args()

    cpus, size = os.cpu_count(), (args.channels, args.blocks) if args.channels else ()
    play((TRAINING[0], 0, "policy"))  # the first game fills caches
    result = {"machine": platform.machine(), "cpus": cpus, "network": size, "speed": []}
    for workers in (1, cpus // 2, cpus, cpus * 3 // 2):
        # one worker plays fewer games, so that it does not take all the time
        result["speed"].append(speed(max(2, args.speed_games * min(workers, cpus) // cpus), workers, size))
        print(json.dumps(result["speed"][-1]), flush=True)
    if args.win_games:
        result["built_in_ai"], result["built_in_ai_wall"] = win_rates(args.win_games, cpus)
        print(json.dumps(result["built_in_ai"], indent=1), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Play whole campaigns: each scenario starts with the gold and units left from the one before.

  campaign.py Two_Brothers/01_Rooting_Out_a_Mage --policy out/x/latest.pt --games 100
  campaign.py ... --starts out/starts           also keep the start of every scenario it reaches, for train.py --starts
  campaign.py ... --starts out/starts --from-starts    begin with starts kept earlier, if there are any for the scenario
  campaign.py ... --replays out/replays         also save a replay of every scenario, in a directory for each campaign
  campaign.py ... --built-in                    the built-in AI plays; its answers to story choices are random
  campaign.py ... --games 1 --gui --delay 300   watch it in the normal game

A campaign ends with the first defeat. Without --policy, moves are random.
"""
import argparse
import json
import random
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from train import find_starts, interval
from wesnoth_rl import Game, GameError
from wesnoth_rl.random_policy import RandomPolicy

_policies = {}  # each process loads a network once


def make_policy(path, seed, best):
    if not path:
        return RandomPolicy(seed)
    import torch
    from wesnoth_rl.learned_policy import LearnedPolicy
    from wesnoth_rl.network import load
    torch.set_num_threads(1)
    if path not in _policies:
        _policies[path] = load(path)[0]
    return LearnedPolicy(_policies[path], seed, best)


def play(job):
    """Plays one campaign. Returns a row for each scenario."""
    args, first, start, seed = job
    rows, policy = [], None if args.built_in else make_policy(args.policy, seed, args.best)
    try:
        with Game(*first.split("/"), mode="record" if args.built_in else "policy", start=start, gui=args.gui,
                  delay_ms=args.delay, difficulty=args.difficulty) as game:
            going = True
            while going and len(rows) < args.scenarios:
                began = time.monotonic()
                row = {"campaign": seed, "scenario": game.key, "decisions": 0, "actions": Counter(), "choices": []}
                rows.append(row)
                if args.replays:
                    game.replay_to = args.replays / f"campaign-{seed}" / f"{game.key.split('/')[1]}.gz"
                while (request := game.next_request()) is not None:
                    action = policy(request, game)
                    if request["t"] == "choice":
                        row["choices"].append((request["options"], request["options"][action - 1]))
                    else:
                        if not row["decisions"]:
                            row.update(gold=request["gold"], recall=len(request["recall"]))
                        row["decisions"] += 1
                        row["actions"][action[0]] += 1
                    game.reply(action)
                row.update({k: game.result[k] for k in ("result", "turn", "lost", "killed", "levelups")},
                           seconds=round(time.monotonic() - began, 1))
                going = game.result["result"] == "victory" and game.next_scenario()
                if going and args.starts:
                    game.save_start(args.starts / game.key / f"{uuid.uuid4().hex}.gz")
            rows[-1]["finished"] = not going and rows[-1]["result"] == "victory"
    except GameError as error:
        rows[-1].update(result="failed", error=str(error)[:1000])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", help="campaign id/id of the scenario to begin with")
    parser.add_argument("--policy", metavar="FILE", help="trained network (needs PyTorch)")
    parser.add_argument("--best", action="store_true", help="always take the most likely action")
    parser.add_argument("--built-in", action="store_true")
    parser.add_argument("--games", type=int, default=20, help="number of campaigns")
    parser.add_argument("--scenarios", type=int, default=100, help="stop after this many scenarios in a row")
    parser.add_argument("--difficulty", type=int, help="from 1, the first in the campaign menu; default: NORMAL")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--starts", type=Path)
    parser.add_argument("--from-starts", action="store_true")
    parser.add_argument("--replays", type=Path, metavar="DIR")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--delay", type=int, default=0, help="milliseconds to wait before each action")
    parser.add_argument("--out", type=Path, help="write a line for every scenario played to this file")
    args = parser.parse_args()

    kept = find_starts(args.starts, [args.scenario]).get(args.scenario, []) if args.from_starts else []
    jobs = [(args, args.scenario, random.Random(n).choice(kept) if kept else None, n)
            for n in range(args.seed, args.seed + args.games)]
    with ProcessPoolExecutor(1 if args.gui else args.jobs) as pool:
        campaigns = list(pool.map(play, jobs))

    rows, order = defaultdict(list), []
    for campaign in campaigns:
        for row in campaign:
            if row["scenario"] not in order:
                order.append(row["scenario"])
            rows[row["scenario"]].append(row)
            if row["result"] == "failed":
                print("FAILED", row["scenario"], row["error"], flush=True)
    if args.out:
        args.out.write_text("".join(json.dumps(r) + "\n" for c in campaigns for r in c))
    for scenario in order:
        mine = [r for r in rows[scenario] if r["result"] != "failed"]
        won = sum(r["result"] == "victory" for r in mine)
        n = max(len(mine), 1)
        print(f"{scenario}: won {won} of {len(mine)}, 95% interval {interval(won, len(mine))},",
              ", ".join(f"{k} {sum(r.get(k, 0) for r in mine) / n:.1f}" for k in
                        ("gold", "recall", "turn", "lost", "killed", "levelups", "decisions", "seconds")),
              dict(sum((r["actions"] for r in mine), Counter())))
    print(f"whole campaigns won: {sum(c[-1].get('finished', False) for c in campaigns)} of {len(campaigns)}")


if __name__ == "__main__":
    main()

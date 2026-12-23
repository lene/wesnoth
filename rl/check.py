#!/usr/bin/env python3
"""Play many games to check the connection. Every game is audited for leaks of hidden units.

  check.py --games 100 --jobs 4 --out results/        random moves on the five training scenarios
  check.py --mode record --games 20                   the built-in AI plays instead
"""
import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from wesnoth_rl import Game, GameError
from wesnoth_rl.random_policy import RandomPolicy

TRAINING = ["Two_Brothers/01_Rooting_Out_a_Mage", "The_South_Guard/01_Born_to_the_Banner",
            "Secrets of the Ancients/01_Slipping_Away", "Eastern_Invasion/01_Eastern_Invasion",
            "Descent_into_Darkness/01_Saving_Parthyn"]


def play(job):
    scenario, number, mode, out = job
    replay = Path(out) / "replays" / f"{scenario.replace('/', '-')}-{number:03}.gz" if out else None
    row = {"scenario": scenario, "game": number, "decisions": 0, "leaked": 0, "hidden": 0, "choices": Counter(),
           "actions": Counter(), "refused": Counter(), "unknown_goals": [], "failure": None}

    def on_message(message):
        if message["t"] == "obs":
            row["decisions"] += 1
            row["leaked"] += message["leaked"]
            row["hidden"] += message["hidden"]
        elif message["t"] == "res" and not message["ok"]:
            row["refused"][str(message["status"])[:200]] += 1
        elif message["t"] == "demo":
            row["actions"][message["action"][0]] += 1

    started = time.monotonic()
    policy = RandomPolicy(number)
    try:
        with Game(*scenario.split("/"), mode=mode, audit=True, replay_to=replay, on_message=on_message) as game:
            while (request := game.next_request()) is not None:
                action = policy(request, game)
                if request["t"] == "choice":
                    row["choices"][request["kind"]] += 1
                else:
                    row["actions"][action[0]] += 1
                    row["unknown_goals"] += [g["text"] for g in request["goals"]
                                             if g["type"] == "unknown" and g["text"] not in row["unknown_goals"]]
                game.reply(action)
            row.update(result=game.result, replay=game.replay, errors=game.errors()[:5])
            if replay and not game.replay:
                row["failure"] = "no replay saved"
    except GameError as error:
        row["failure"] = str(error)
    row["seconds"] = round(time.monotonic() - started, 1)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenarios", nargs="*", default=TRAINING)
    parser.add_argument("--games", type=int, default=100, help="games per scenario")
    parser.add_argument("--jobs", type=int, default=4, help="games at the same time")
    parser.add_argument("--mode", choices=["policy", "record"], default="policy")
    parser.add_argument("--out", help="directory for games.jsonl and the replays")
    args = parser.parse_args()

    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
    jobs = [(s, n, args.mode, args.out) for n in range(args.games) for s in args.scenarios]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for row in pool.map(play, jobs):
            rows.append(row)
            if args.out:
                with open(Path(args.out) / "games.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
            if row["failure"]:
                print("FAILED", row["scenario"], row["game"], row["failure"], flush=True)

    bad = 0
    for scenario in args.scenarios:
        mine = [r for r in rows if r["scenario"] == scenario]
        done = [r for r in mine if not r["failure"]]
        leaked = sum(r["leaked"] for r in mine)
        bad += len(mine) - len(done) + leaked
        decisions = sum(r["decisions"] for r in mine)
        print(f"{scenario}: {len(done)}/{len(mine)} finished,",
              f"{sum(r['result']['result'] == 'victory' for r in done)} won,",
              f"{decisions} decisions, {sum(r['seconds'] for r in mine) / max(decisions, 1) * 1000:.0f} ms each,",
              f"hidden units seen {sum(r['hidden'] for r in mine)}, leaked {leaked},",
              f"choices {dict(sum((r['choices'] for r in mine), Counter()))},",
              f"refused {dict(sum((r['refused'] for r in mine), Counter()).most_common(4))},",
              f"unknown goals {sorted({g for r in mine for g in r['unknown_goals']})},",
              f"errors {Counter(e for r in done for e in r['errors']).most_common(3)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

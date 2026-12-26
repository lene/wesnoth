#!/usr/bin/env python3
"""Play or watch one game.

  play.py Two_Brothers/01_Rooting_Out_a_Mage                      random moves, no graphics
  play.py Two_Brothers/01_Rooting_Out_a_Mage --gui --delay 300    the same in the normal game
  play.py Two_Brothers/01_Rooting_Out_a_Mage --record out.jsonl   the built-in AI plays; save what it saw and did
  play.py RL_Test/rl_tiny --policy out/tiny/latest.pt --gui       a trained network plays
  play.py --watch replay.gz                                       watch a saved replay
  play.py --watch campaign.zip more.gz                            watch many, one after the other
"""
import argparse
import json
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from wesnoth_rl import Game
from wesnoth_rl.game import watch_replay
from wesnoth_rl.random_policy import RandomPolicy


def watch(paths, **options):
    """Plays replays one after the other. A .zip counts as all replays in it, in the order of their names."""
    with tempfile.TemporaryDirectory(prefix="wesnoth-replays-") as unpacked:
        replays = []
        for n, path in enumerate(paths):
            if zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as archive:
                    archive.extractall(f"{unpacked}/{n}")
                replays += [(f"{path.name}: {p.name}", p) for p in sorted(Path(unpacked, str(n)).rglob("*.gz"))]
            else:
                replays.append((path.name, path))
        print("Close the window to skip to the next replay, press Ctrl+C here to stop.")
        for n, (name, path) in enumerate(replays, 1):
            print(f"[{n}/{len(replays)}] {name}", flush=True)
            try:
                watch_replay(path, **options)
            except KeyboardInterrupt:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", nargs="?", help="campaign id/scenario id")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--delay", type=int, default=0, help="milliseconds to wait before each action")
    parser.add_argument("--seed", type=int, help="seed of the random moves (Wesnoth's own dice stay random)")
    parser.add_argument("--policy", metavar="FILE", help="trained network (needs PyTorch); default: random moves")
    parser.add_argument("--record", metavar="FILE", help="let the built-in AI play and write all messages as JSON lines")
    parser.add_argument("--replay", metavar="FILE", help="save the Wesnoth replay here (.gz)")
    parser.add_argument("--watch", metavar="FILE", nargs="+", type=Path, help="play saved replays, or .zip files of them, in the normal game")
    parser.add_argument("--story", action="store_true",
                        help="with --watch: show story messages in windows that wait for a click, not as chat lines")
    parser.add_argument("--linger", type=float, default=5, help="with --watch: seconds to wait after each replay")
    args = parser.parse_args()
    if args.watch:
        watch(args.watch, story=args.story, linger=args.linger)
        return
    if not args.scenario:
        parser.error("name a scenario, or use --watch")

    out = open(args.record, "w") if args.record else None
    counts = Counter()

    def on_message(message):
        counts[message["t"]] += 1
        if out:
            out.write(json.dumps(message, ensure_ascii=False) + "\n")

    if args.policy:
        from wesnoth_rl.learned_policy import LearnedPolicy
        policy = LearnedPolicy(args.policy, args.seed)
    else:
        policy = RandomPolicy(args.seed)
    with Game(*args.scenario.split("/"), mode="record" if args.record else "policy", gui=args.gui,
              delay_ms=args.delay, replay_to=args.replay, on_message=on_message) as game:
        while (request := game.next_request()) is not None:
            game.reply(policy(request, game))
        print(json.dumps(game.result), dict(counts), f"replay={game.replay}")
        if args.gui:
            input("Press Enter to close Wesnoth ")


if __name__ == "__main__":
    main()

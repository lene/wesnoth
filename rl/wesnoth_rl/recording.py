"""Saves games of the built-in AI, or of a network, and turns them into examples for learning."""
import gzip
import json
import os
from types import SimpleNamespace

from .encode import encode
from .game import Game, read_stats, words
from .goals import current_goals
from .memory import Memory
from .random_policy import RandomPolicy


def record_game(scenario, path, policy=None, **options):
    """Plays one game and writes all messages to `path` (.jsonl.gz). Returns the result. Without a policy the built-in AI
    plays; choices that the story leaves to the player are then random, and not examples for learning."""
    messages, choose = [], RandomPolicy()
    with Game(*scenario.split("/"), mode="policy" if policy else "record", on_message=messages.append, **options) as game:
        messages.append({"t": "scenario", "scenario": scenario, "heard": sorted(game.heard)})
        while (request := game.next_request()) is not None:
            if policy:
                action = policy(request, game)
                messages.append({"t": "demo", "action": ["choose", action] if request["t"] == "choice" else action})
            elif request["t"] == "choice":
                action = choose(request, game)
            else:
                raise RuntimeError("a recorded game asked for an action")
            game.reply(action)
        result = game.result
    new = f"{path}.new"
    with gzip.open(new, "wt", compresslevel=5) as f:
        for message in messages:
            f.write(json.dumps(message, separators=(",", ":")) + "\n")
    os.replace(new, path)
    return result


def examples(path):
    """Yields (what the side saw, game, action) for each decision of a recorded game."""
    game, seen, scenario = SimpleNamespace(map=None, unit_stats={}, recruit_stats={}, heard=set()), None, None
    attack = None  # one that did not say which weapon; the next message does
    memory = Memory()
    with gzip.open(path, "rt") as f:
        for line in f:
            message = json.loads(line)
            kind = message["t"]
            if attack:
                yield seen, game, attack + ((message["number"],) if kind == "weapon" else ())
                attack = None
            if kind == "scenario":
                scenario = message["scenario"]
                game.heard.update(message.get("heard", ()))
            elif kind == "map":
                game.map = message
            elif kind == "stats":
                game.unit_stats[message["id"]] = read_stats(message)
            elif kind == "recruit":
                game.recruit_stats[message["type"]] = message
            elif kind == "died":
                memory.died(message["id"])
            elif kind == "heard":
                game.heard.update(words(message["message"]))
            elif kind in ("obs", "choice"):
                state = message if kind == "obs" else message["state"]
                state["goals"] = current_goals(scenario, state, game.map, game.unit_stats)
                state["out_of_sight"] = memory.recall(state)
                seen = message
            elif kind == "demo":
                action = tuple(message["action"])
                if action[0] == "attack" and len(action) == 5:
                    attack = action
                else:
                    yield seen, game, action


def outcome(path):
    with gzip.open(path, "rt") as f:
        last = None
        for line in f:
            last = line
    return json.loads(last)


def matching(action, actions):
    """Numbers of the legal actions that are this action. An attack without a weapon matches every weapon."""
    if action[0] == "attack" and len(action) == 5:
        return [i for i, a in enumerate(actions) if a[:5] == action]
    return [i for i, a in enumerate(actions) if a == action]


def encoded_examples(path):
    """Yields (position, numbers of the right actions, kind of action); the numbers are empty if the network could not
    have chosen the action."""
    for seen, game, action in examples(path):
        position, actions = encode(seen, game)
        yield position, matching(action, actions), action[0]



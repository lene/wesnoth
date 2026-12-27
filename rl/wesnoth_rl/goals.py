"""Turns the objectives a player reads on screen into goals a program can use.

Only lines currently shown are active, so goals change when the scenario changes them.
Locations come from what is visible: an item or label on the map, coordinates in the text, or
a place that the scenario uncovers for the player.
"""
import html
import json
import re
from pathlib import Path

from .hexes import neighbours

_FILE = Path(__file__).resolve().parent.parent / "goals" / "scenarios.json"
_ALL = json.loads(_FILE.read_text())
_COMMON = [{"text": "Turns run out", "type": "turn_limit"}]


def objective_lines(markup):
    """[(is_victory_condition, text)] from the objectives markup of a side."""
    out, winning = [], None
    for line in html.unescape(re.sub(r"<[^>]*>", "", markup or "")).splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("•") and winning is not None:
            out.append((winning, line.lstrip("• ").strip()))
        elif line.startswith("Victory"):
            winning = True
        elif line.startswith("Defeat:"):
            winning = False
        elif line.startswith(("Notes", "Gold carryover")):
            winning = None
    return out


def _edge_of_the_known_map(obs, game_map, unit_stats):
    """Hidden hexes next to a hex that one of our units could enter: where there is something left to discover. Once the
    whole map is known, those are the hexes under fog."""
    terrain, width, height = game_map["terrain"], game_map["w"], game_map["h"]
    everywhere = [(x, y) for y in range(1, height + 1) for x in range(1, width + 1)]
    hidden = {(x, y) for x, y in everywhere if terrain[y - 1][x - 1] == ""}
    if not hidden and obs.get("fog"):
        hidden = {(x, y) for x, y in everywhere if obs["fog"][y - 1][x - 1] == "1"}
    passable = {code for u in obs["units"] if u["side"] == obs["side"] and u["id"] in unit_stats
                for code in unit_stats[u["id"]]["move_cost"]}
    open_hexes = {(x, y) for x, y in everywhere if terrain[y - 1][x - 1] in passable} - hidden
    return [[x, y] for x, y in everywhere if (x, y) in hidden and not open_hexes.isdisjoint(neighbours(x, y))]


def current_goals(scenario, obs, game_map, unit_stats):
    """`scenario` is "Campaign/scenario id"; `game_map` is the last map message and `unit_stats` what is known about the
    units."""
    rules = _ALL.get(scenario, []) + _COMMON
    goals = []
    for win, text in objective_lines(obs["objectives"]):
        goal = {"win": win, "text": text, "type": "unknown"}
        for rule in rules:
            match = re.match(rule["text"], text)
            if not match:
                continue
            goal["type"] = rule["type"]
            if "units" in rule:
                goal["units"] = rule["units"]
            if rule.get("enemy_leaders"):
                goal["units"] = [u["id"] for u in obs["units"] if u["enemy"] and u["leader"]]
            if rule.get("all_enemies"):
                goal["units"] = [u["id"] for u in obs["units"] if u["enemy"]]
            if "item" in rule:
                goal["hexes"] = [[x, y] for x, y, image in game_map["items"] if rule["item"] in image]
            if "label" in rule:
                goal["hexes"] = [[x, y] for x, y, text in game_map["labels"] if rule["label"] in text]
            if rule["type"] == "explore":
                goal["hexes"] = _edge_of_the_known_map(obs, game_map, unit_stats)
            if "hexes" in rule:  # a place the scenario shows the player, but without an item or label
                goal["hexes"] = [h for h in rule["hexes"] if game_map["terrain"][h[1] - 1][h[0] - 1]]
            if rule.get("hex_from_text"):
                goal["hexes"] = [[int(match[1]), int(match[2])]]
            if rule["type"] in ("survive", "turn_limit"):
                goal["turns_left"] = obs["max_turns"] - obs["turn"] + 1
            if rule["type"] == "kill_count":
                goal["needed"], goal["done"] = int(match[1]), int(match[2])
            break
        goals.append(goal)
    return goals

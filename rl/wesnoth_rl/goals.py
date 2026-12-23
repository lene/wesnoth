"""Turns the objectives a player reads on screen into goals a program can use.

Only lines currently shown are active, so goals change when the scenario changes them.
Locations come from what is visible: an item or label on the map, or coordinates in the text.
"""
import html
import json
import re
from pathlib import Path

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


def current_goals(scenario, obs, game_map):
    """`scenario` is "Campaign/scenario id"; `game_map` is the last map message."""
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
            if rule.get("hex_from_text"):
                goal["hexes"] = [[int(match[1]), int(match[2])]]
            if rule["type"] in ("survive", "turn_limit"):
                goal["turns_left"] = obs["max_turns"] - obs["turn"] + 1
            if rule["type"] == "kill_count":
                goal["needed"], goal["done"] = int(match[1]), int(match[2])
            break
        goals.append(goal)
    return goals

"""What a player remembers about a scenario from earlier games: the map as far as it was uncovered, the items that lay
there, and which units have tried them. Only things that the side saw."""
import fcntl
import json
import os
import re
from pathlib import Path


def named_places(request, board, visited=()):
    """{unit id: hexes} for own units whose name is on a label of the map, such as "Baldras' farm". When an item lies at
    or next to the label, that is the place, otherwise the label itself. `visited`: (unit id, x, y) that need no second
    visit."""
    from .game import words
    lying, out = items(board), {}
    labels = [(x, y, set(words(text))) for x, y, text in board.get("labels") or ()]
    for u in request["units"] if labels else ():
        name = {w for w in words(u.get("name") or "") if len(w) > 2}
        if u["side"] != request["side"] or not name:
            continue
        for x, y, text in labels:
            if name <= text:
                near = [h for h in _around(x, y) if h in lying]
                if not near and not any((u["id"], *h) in visited for h in _around(x, y)):  # else it may have taken the item
                    near = [(x, y)]
                out.setdefault(u["id"], []).extend(h for h in near if (u["id"], *h) not in visited)
    return {name: hexes for name, hexes in out.items() if hexes}


def who(unit):
    """What the notebook calls a unit: its id for characters of the story, its type for ordinary units, whose ids are
    different in every game."""
    return unit["type"] if re.search(r"-\d+$", unit["id"]) else unit["id"]


def items(board):
    """{hex: image}, without signposts and scenery."""
    return {(x, y): image for x, y, image in board.get("items") or () if image.startswith("items/")}


def _around(x, y):
    from .hexes import neighbours
    return [(x, y), *neighbours(x, y)]


class Notebook:
    def __init__(self, path=None):
        self.path, self.games, self.terrain, self.types, self.items = path and Path(path), 0, {}, {}, {}
        self._board, self._missing = None, {}  # the map of that observation, and what it did not show
        self.taken = 0  # by our units, in this game
        self._lying = {}  # the items that the last observation showed
        if self.path and self.path.exists():
            self._add(json.loads(self.path.read_text()))

    def look(self, request, board):
        """Takes note of an observation. Returns what the notebook says that the observation does not show."""
        lying, side = items(board), request["side"]
        if board is not self._board:
            self._board = board
            now = {(x, y): code for y, row in enumerate(board["terrain"], 1) for x, code in enumerate(row, 1) if code}
            self.terrain.update(now)
            self.types.update(board["types"])
            self._missing = {h: code for h, code in self.terrain.items() if h not in now}
        for h, image in lying.items():
            self.items.setdefault(h, {"image": image, "tried": set(), "worked": set()})
        for u in request["units"]:
            h = u["x"], u["y"]
            if u["side"] == side and h in self.items and (h in lying or h in self._lying):
                self.items[h]["tried"].add(who(u))
                if h in self._lying and self._lying[h] != lying.get(h):  # taken, or an open chest instead of a closed one
                    self.items[h]["worked"].add(who(u))
                    self.taken += 1
        self._lying = lying
        return {"games": self.games, "types": self.types, "terrain": self._missing,
                "items": {h: {"tried": set(i["tried"]), "worked": set(i["worked"])} for h, i in self.items.items()
                          if h in lying or h in self._missing}}

    def save(self):
        """After a game. Several games of the same scenario can end at the same time."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(f"{self.path}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.path.exists():
                self.games = 0
                self._add(json.loads(self.path.read_text()))
            self.games += 1
            data = {"games": self.games, "types": self.types, "terrain": [[*h, c] for h, c in sorted(self.terrain.items())],
                    "items": [[*h, i["image"], sorted(i["tried"]), sorted(i["worked"])] for h, i in sorted(self.items.items())]}
            new = Path(f"{self.path}.new")
            new.write_text(json.dumps(data))
            os.replace(new, self.path)

    def _add(self, data):
        self.games += data["games"]
        self.types = {**data["types"], **self.types}
        for x, y, code in data["terrain"]:
            self.terrain.setdefault((x, y), code)
        for x, y, image, tried, worked in data["items"]:
            item = self.items.setdefault((x, y), {"image": image, "tried": set(), "worked": set()})
            item["tried"].update(tried)
            item["worked"].update(worked)

"""Remembers enemies that are out of sight, as a player would: where each was last seen, and when."""

FORGET = 5  # turns until an enemy that has left the place where it was seen says nothing about where it is now


class Memory:
    def __init__(self):
        self.seen = {}  # id: {"x", "y", "turn", "leader", "goal"}
        self.visited = set()  # (unit id, x, y) of own units, wherever one has been when we could act

    def died(self, unit):
        """The side saw this unit die."""
        self.seen.pop(unit, None)

    def recall(self, request):
        """Takes note of what an observation with its goals shows. Returns the enemies that it does not show:
        [{"id", "x", "y", "age", "gone", "leader", "goal"}]. `age` is in turns; `gone`: we can see that it is no longer there."""
        turn, fog, out = request["turn"], request.get("fog"), []
        targets = {i for g in request["goals"] if g["win"] and g["type"] == "defeat" for i in g.get("units", [])}
        for u in request["units"]:
            if u["side"] == request["side"]:
                self.visited.add((u["id"], u["x"], u["y"]))
            self.seen.pop(u["id"], None)
            if u["enemy"]:
                self.seen[u["id"]] = {"x": u["x"], "y": u["y"], "turn": turn, "leader": bool(u["leader"]),
                                      "goal": u["id"] in targets}
        shown = {u["id"] for u in request["units"]}
        for name, was in list(self.seen.items()):
            if name in shown:
                continue
            age, gone = turn - was["turn"], not (fog and fog[was["y"] - 1][was["x"] - 1] == "1")
            if gone and age > FORGET:
                del self.seen[name]
                continue
            out.append({"id": name, "x": was["x"], "y": was["y"], "age": age, "gone": gone, "leader": was["leader"],
                        "goal": was["goal"] or name in targets})
        return out

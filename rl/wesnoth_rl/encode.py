"""Turns an observation into numbers for the network.

Units and terrain are described by what they do (damage, resistances, movement costs), never by name, so that the
network can handle types it has not met.

Maps are stored in sheared ("axial") coordinates: hex (x, y) goes to column x - 1, row y - 1 + x // 2. There, the six
neighbours of every hex are at the same six offsets, which a normal convolution can use (see network.HexConv).
"""
import heapq
import re
import zlib
from dataclasses import dataclass

import numpy as np

from .game import words
from .hexes import distance, neighbours
from .notebook import who

DAMAGE_TYPES = ["blade", "pierce", "impact", "fire", "cold", "arcane"]
KINDS = ["end", "move", "attack", "recruit", "recall", "stop", "choose", "menu"]
WORD_FEATURES = 16
ABILITIES = ["heals", "cures", "regenerates", "leadership", "skirmisher", "hides", "resistance", "illuminates", "teleport"]
# What weapon specials do, by the names in data/core. Campaigns can have others, which the network does not see.
SPECIALS = {"poison": "poison", "slow": "slow", "drains": "drain", "magical": "sure", "marksman": "sure",
            "firststrike": "first", "charge": "charge", "backstab": "backstab", "berserk": "berserk",
            "petrifies": "petrify"}
EFFECTS = list(dict.fromkeys(SPECIALS.values()))
LASTING = ["poison", "slow", "petrify"]  # these matter after the fight, so the odds do not show them
IMPASSABLE = 6  # movement costs are cut off here

PLANES = (["on_board", "unknown", "fogged", "village", "castle", "keep", "healing", "village_own", "village_not_own",
           "recruit_hex", "reachable", "own_move_cost", "own_defense", "enemy_move_cost", "enemy_defense",
           "goal_reach", "goal_block", "goal_distance",
           "own", "ally", "enemy", "leader", "goal_defeat", "goal_protect", "hp", "hp_fraction", "xp_fraction", "level",
           "cost", "moves", "max_moves", "attacks_left", "light", "poisoned", "slowed", "melee", "ranged"]
          + ["deals_" + d for d in DAMAGE_TYPES] + ["resists_" + d for d in DAMAGE_TYPES]
          + ["can_" + a for a in ABILITIES] + ["hits_" + e for e in EFFECTS] + ["loyal", "light_next", "item"]
          + ["past_enemy", "past_gone", "past_leader", "past_goal", "past_cost"]
          + ["named_place", "remembered", "item_remembered", "item_worked"])
PLANE = {name: i for i, name in enumerate(PLANES)}
GLOBALS = ["turn", "turns_left", "gold", "income", "lawful_bonus", "own_units", "enemy_units", "recalls",
           "goal_defeat", "goal_reach", "goal_survive", "goal_kill_count"] + [f"lawful_bonus_in_{n}" for n in range(1, 6)] + ["enemies_past", "notebook"]
FEATURES = (["move_distance", "move_defense", "move_village", "move_enemies_near", "move_closer", "move_healing",
             "move_from_keep", "move_to_keep",
             "attack_damage", "attack_kill", "attack_received", "attack_death", "attack_on_goal", "attack_ranged",
             "attack_no_answer", "attack_suggested", "attack_kill_chance", "attack_death_chance", "attack_dealt",
             "attack_taken",
             "unit_cost", "unit_gold_left", "unit_hp", "unit_moves", "unit_level", "unit_melee", "unit_ranged"]
            + ["unit_deals_" + d for d in DAMAGE_TYPES]
            + ["option_number", "option_level_up", "option_heard", "option_hp", "option_moves", "option_level",
               "option_melee", "option_ranged"]
            + ["option_deals_" + d for d in DAMAGE_TYPES]
            + [f"option_word_{i}" for i in range(WORD_FEATURES)]
            + ["move_errand_closer", "move_errand_arrives"]
            + ["move_friends_touching", "move_friends_near", "move_threats", "move_threat_damage",
               "move_threat_protected", "attack_threat_damage", "attack_threat_protected"]
            + ["move_errand_done"]
            + ["move_healer", "move_cure", "move_leader", "move_item"] + ["attack_" + e for e in LASTING]
            + ["unit_can_" + a for a in ABILITIES] + ["unit_hits_" + e for e in EFFECTS] + ["unit_loyal", "unit_xp"]
            + ["move_past_threats", "move_past_closer"]
            + ["move_named_closer", "move_named_arrives", "move_item_new", "move_item_new_closer", "move_item_worked",
               "move_item_worked_closer"])
FEATURE = {name: i for i, name in enumerate(FEATURES)}


@dataclass
class Encoded:
    planes: np.ndarray    # planes x rows x columns
    globals: np.ndarray
    kinds: np.ndarray     # for each legal action: its number in KINDS,
    sources: np.ndarray   # the hex of the unit (for recruits: the hex to place it on) as row * columns + column,
    targets: np.ndarray   # the hex moved to or attacked,
    features: np.ndarray  # the FEATURES,
    groups: np.ndarray    # and how many actions share its unit and kind


def cell(x, y):
    return y - 1 + x // 2, x - 1


def distances(hexes, rows, columns):
    """For every cell, the hexes between it and the nearest of these hexes, as distance() would say."""
    places = np.array([cell(*h) for h in hexes], np.int32)
    down = places[:, 0, None, None] - np.arange(rows)[None, :, None]
    right = places[:, 1, None, None] - np.arange(columns)[None, None, :]
    return np.maximum(np.maximum(abs(down), abs(right)), abs(right - down)).min(0)


def time_bonus(alignment, light):
    """Percent of extra damage at this light level."""
    return {"lawful": light, "chaotic": -light, "liminal": -abs(light)}.get(alignment, 0)


def strength(attacks):
    """Most damage per fight in melee, at range, and of each damage type."""
    out = np.zeros(2 + len(DAMAGE_TYPES), np.float32)
    for a in attacks:
        total = a["damage"] * a["strikes"] / 40
        reach = int(a["range"] == "ranged")
        out[reach] = max(out[reach], total)
        if a["type"] in DAMAGE_TYPES:
            i = 2 + DAMAGE_TYPES.index(a["type"])
            out[i] = max(out[i], total)
    return out


def talents(stats):
    """What abilities and weapon specials a unit has, in the order of ABILITIES and then EFFECTS. Healing has a strength."""
    able, out = stats.get("effects") or {}, np.zeros(len(ABILITIES) + len(EFFECTS), np.float32)
    for i, a in enumerate(ABILITIES):
        out[i] = able[a] / 8 if a in ("heals", "regenerates") and a in able else a in able
    for a in stats.get("attacks", []):
        for special in effects_of(a):
            out[len(ABILITIES) + EFFECTS.index(special)] = 1
    return out


def effects_of(attack):
    return {SPECIALS[s] for s in attack.get("specials") or () if s in SPECIALS}


def expected_damage(attack, stats, light, target_stats, target_terrain):
    """Average damage of one attack, without special abilities. Players see the same numbers before attacking."""
    bonus = 1 + time_bonus(stats["alignment"], light) / 100
    resist = target_stats["resist"].get(attack["type"], 0) / 100
    hit = 1 - target_stats["defense"].get(target_terrain, 0) / 100
    return attack["damage"] * bonus * (1 - resist) * attack["strikes"] * hit


def errands(request, game):
    """{unit id: {hex: movement points from there to the goal}} for units that a goal tells to go somewhere, such as
    "Move Arvith to the cell". Other units in the way are ignored."""
    own = {u["id"] for u in request["units"] if u["side"] == request["side"]}
    board, out = game.map, {}
    for goal in request["goals"]:
        if goal["win"] and goal["type"] == "reach" and goal.get("hexes"):
            for name in own.intersection(goal.get("units", [])):
                out[name] = _way_to(goal["hexes"], game.unit_stats[name]["move_cost"], board)
    return out


def _way_to(hexes, costs, board):
    # The goal itself can be impassable, like the door of a cell. Unknown terrain counts as difficult.
    best, todo = {tuple(h): 0 for h in hexes}, [(0, tuple(h)) for h in hexes]
    while todo:
        far, here = heapq.heappop(todo)
        if far > best[here]:
            continue
        code = board["terrain"][here[1] - 1][here[0] - 1]
        enter = 2 if code == "" else costs.get(code, 1 if far == 0 else None)
        if enter is None:
            continue
        for x, y in neighbours(*here):
            if 1 <= x <= board["w"] and 1 <= y <= board["h"] and far + enter < best.get((x, y), 1e9):
                best[x, y] = far + enter
                heapq.heappush(todo, (far + enter, (x, y)))
    return best


def _enemy_moves(enemy, game):
    """The hexes a visible enemy could move to on its next turn if nobody stood in its way, as when a player asks the
    game to show enemy moves. Kept until the enemy or the known map changes."""
    known, moves = game.__dict__.setdefault("_enemy_moves", (game.map, {}))
    if known is not game.map:
        moves = {}
        game._enemy_moves = (game.map, moves)
    s, here = game.unit_stats[enemy["id"]], (enemy["x"], enemy["y"])
    key = (enemy["id"], s["type"], s["max_moves"], here)
    if key not in moves:
        board, costs = game.map, s["move_cost"]
        best, todo = {here: 0}, [(0, here)]
        while todo:
            far, hex_ = heapq.heappop(todo)
            if far > best[hex_]:
                continue
            for x, y in neighbours(*hex_):
                if 1 <= x <= board["w"] and 1 <= y <= board["h"]:
                    code = board["terrain"][y - 1][x - 1]
                    total = far + (2 if code == "" else costs.get(code, 99))  # unknown terrain counts as difficult
                    if total <= s["max_moves"] and total < best.get((x, y), 99):
                        best[x, y] = total
                        heapq.heappush(todo, (total, (x, y)))
        moves[key] = frozenset(best)
    return moves[key]


class Surroundings:
    """Who is near a hex: friends, and the visible enemies that could attack there on their next turn."""

    def __init__(self, request, game):
        self.game, self.at = game, {}
        for enemy in (u for u in request["units"] if u["enemy"]):
            for h in _enemy_moves(enemy, game):
                self.at.setdefault(h, []).append(enemy)
        self.friends = {(u["x"], u["y"]) for u in request["units"] if not u["enemy"]}
        self.friends_near = {}  # hex: friends within two hexes, not counting one on it
        for friend in self.friends:
            touching = neighbours(*friend)
            for h in set(touching).union(*(neighbours(*h) for h in touching)) - {friend}:
                self.friends_near[h] = self.friends_near.get(h, 0) + 1
        self.known = {}

    def _look(self, hex_, own):
        """For a unit that stands on `own` now: friends touching the hex, and the enemies that could attack there."""
        touching = neighbours(*hex_)
        key = (hex_, own if own in touching else None)  # its own place becomes free when it moves
        if key not in self.known:
            places = [h for h in touching if h == own or h not in self.friends]
            self.known[key] = len(touching) - len(places), {e["id"]: e for h in places for e in self.at.get(h, ())}
        return self.known[key]

    def for_unit(self, unit):
        """Returns a function: hex, chance to be hit there -> friends touching it, friends within two hexes, enemies
        that could attack there, and the average damage they would do. Friends block hexes to attack from. A third
        argument names an enemy to leave out."""
        s, stats, own = self.game.unit_stats[unit["id"]], self.game.unit_stats, (unit["x"], unit["y"])
        power = {}

        def most(name, enemy):  # damage of its best weapon if every blow hits
            if name not in power:
                es = stats[name]
                bonus = 1 + time_bonus(es["alignment"], enemy["light"]) / 100
                power[name] = max((a["damage"] * bonus * (1 - s["resist"].get(a["type"], 0) / 100) * a["strikes"]
                                   for a in es["attacks"]), default=0)
            return power[name]

        def look(hex_, hit, without=None):
            touching, threats = self._look(hex_, own)
            near = self.friends_near.get(hex_, 0) - (hex_ != own and distance(*hex_, *own) <= 2)
            blows = sorted((most(name, e) for name, e in threats.items() if name != without), reverse=True)
            return touching, near, len(blows), sum(blows[:6 - touching]) * hit
        return look


def goal_hexes(request, wins):
    """Hexes to reach, and the hexes of visible units to defeat, for goals we must fulfil (wins) or prevent."""
    units = {u["id"]: u for u in request["units"]}
    out = []
    for goal in request["goals"]:
        if goal["win"] == wins and goal["type"] in ("defeat", "reach", "explore", "block_enemies"):
            out += [tuple(h) for h in goal.get("hexes", [])]
            out += [(units[i]["x"], units[i]["y"]) for i in goal.get("units", [])
                    if goal["type"] == "defeat" and i in units]
    return out


def _terrain_averages(units, stats, codes):
    """Average movement cost and defense of these units for each terrain code."""
    known = [stats[u["id"]] for u in units if u["id"] in stats]
    out = {}
    for code in codes:
        cost = [min(s["move_cost"].get(code, IMPASSABLE), IMPASSABLE) / IMPASSABLE for s in known]
        defense = [s["defense"].get(code, 0) / 100 for s in known]
        out[code] = (sum(cost) / len(cost), sum(defense) / len(defense)) if known else (0, 0)
    return out


def encode(request, game, banned=()):
    """Returns (Encoded, actions): actions[i] is the action to send for the i-th legal action.
    `banned` holds actions the game has refused. For a choice, the legal actions are its options."""
    choice = None
    if request["t"] == "choice":
        choice, request = request, request["state"]
    board, units, side = game.map, request["units"], request["side"]
    width, height = board["w"], board["h"]
    planes = np.zeros((len(PLANES), height + width // 2, width), np.float32)
    own = [u for u in units if u["side"] == side]
    enemies = [u for u in units if u["enemy"]]
    at = {(u["x"], u["y"]): u for u in units}
    stats, types = game.unit_stats, board["types"]

    def put(name, x, y, value=1.0):
        planes[(PLANE[name], *cell(x, y))] = value

    # The map
    own_terrain, enemy_terrain = (_terrain_averages(us, stats, types) for us in (own, enemies))
    wins = goal_hexes(request, True)
    by_code = {}
    for code, info in types.items():
        column = np.zeros(len(PLANES), np.float32)
        column[PLANE["on_board"]] = 1
        for name in ("village", "castle", "keep"):
            column[PLANE[name]] = bool(info.get(name))
        column[PLANE["healing"]] = (info.get("healing") or 0) / 8
        column[PLANE["own_move_cost"]], column[PLANE["own_defense"]] = own_terrain[code]
        column[PLANE["enemy_move_cost"]], column[PLANE["enemy_defense"]] = enemy_terrain[code]
        by_code[code] = column
    away = distances(wins, *planes.shape[1:]) if wins else None  # from the nearest goal
    # The network sees what it cannot see now, but saw in an earlier game, as unknown terrain with a village etc.
    notebook = request.get("notebook") or {"games": 0, "terrain": {}, "types": {}, "items": {}}
    for code, info in notebook["types"].items():
        column = by_code[code].copy() if code in by_code else np.zeros(len(PLANES), np.float32)
        for name in ("village", "castle", "keep"):
            column[PLANE[name]] = bool(info.get(name))
        column[PLANE["healing"]] = (info.get("healing") or 0) / 8
        column[[PLANE["on_board"], PLANE["unknown"], PLANE["remembered"]]] = 1
        by_code["remembered", code] = column
    hidden = np.zeros(len(PLANES), np.float32)
    hidden[[PLANE["on_board"], PLANE["unknown"]]] = 1
    fog = request.get("fog")
    for y in range(1, height + 1):
        for x in range(1, width + 1):
            row, column = cell(x, y)
            code = board["terrain"][y - 1][x - 1] or ("remembered", notebook["terrain"].get((x, y)))
            planes[:, row, column] = by_code.get(code, hidden)
            if fog and fog[y - 1][x - 1] == "1":
                put("fogged", x, y)
            if wins:
                put("goal_distance", x, y, away[row, column] / 20)
    for x, y, owner in request["villages"]:
        put("village_own" if owner == side else "village_not_own", x, y)
    for x, y in request["recruit_hexes"]:
        put("recruit_hex", x, y)
    for u in own:
        for x, y in u["reach"]:
            put("reachable", x, y)

    lying = {(x, y) for x, y, image in board.get("items") or () if image.startswith("items/")}  # not signposts and scenery
    for x, y in lying:
        put("item", x, y)
    present = {who(u) for u in own}
    for (x, y), item in notebook["items"].items():
        put("item_remembered", x, y, (x, y) not in lying)
        put("item_worked", x, y, bool(item["worked"] & present))
    named = request.get("named_places") or {}
    for hexes in named.values():
        for x, y in hexes:
            put("named_place", x, y)

    # Goals and units
    protect, defeat = set(), set()
    for goal in request["goals"]:
        if goal["type"] in ("reach", "explore", "block_enemies"):
            for x, y in goal.get("hexes", []):
                put("goal_block" if goal["type"] == "block_enemies" else "goal_reach", x, y)
        elif goal["type"] == "keep_alive":
            protect.update(goal["units"])
        elif goal["type"] == "defeat":
            defeat.update(goal["units"])
    for u in units:
        s, x, y = stats[u["id"]], u["x"], u["y"]
        put("own" if u["side"] == side else "enemy" if u["enemy"] else "ally", x, y)
        put("leader", x, y, bool(u["leader"]))
        put("goal_defeat", x, y, u["id"] in defeat)
        put("goal_protect", x, y, u["id"] in protect)
        put("hp", x, y, u["hp"] / 50)
        put("hp_fraction", x, y, u["hp"] / max(u["max_hp"], 1))
        put("xp_fraction", x, y, u["xp"] / max(u["max_xp"], 1))
        put("level", x, y, s["level"] / 3)
        put("cost", x, y, s["cost"] / 40)
        put("moves", x, y, u.get("moves", 0) / 8)
        put("max_moves", x, y, s["max_moves"] / 8)
        put("attacks_left", x, y, u.get("attacks", 0))
        put("light", x, y, time_bonus(s["alignment"], u["light"]) / 25)
        put("poisoned", x, y, "poisoned" in u["status"])
        put("slowed", x, y, "slowed" in u["status"])
        row, column = cell(x, y)
        first = PLANE["melee"]
        power = strength(s["attacks"])
        planes[first:first + len(power), row, column] = power
        for i, d in enumerate(DAMAGE_TYPES):
            put("resists_" + d, x, y, s["resist"].get(d, 0) / 100)
        first = PLANE["can_" + ABILITIES[0]]
        able = talents(s)
        planes[first:first + len(able), row, column] = able
        put("loyal", x, y, bool(s.get("loyal")))
        put("light_next", x, y, time_bonus(s["alignment"], u.get("light_next", u["light"])) / 25)

    # Enemies out of sight, where they were seen last. The longer ago, the fainter.
    past = [(p, 1 / (1 + p["age"])) for p in request.get("out_of_sight") or ()]
    for p, fresh in past:
        spot = cell(p["x"], p["y"])
        for name, value in (("past_gone" if p["gone"] else "past_enemy", fresh), ("past_leader", p["leader"]),
                            ("past_goal", p["goal"]), ("past_cost", stats[p["id"]]["cost"] / 40)):
            planes[(PLANE[name], *spot)] = max(planes[(PLANE[name], *spot)], value)
    past_goals = [(p["x"], p["y"]) for p, _ in past if p["goal"]]

    turns_left = request["max_turns"] - request["turn"] + 1 if request["max_turns"] > 0 else 100
    goal_types = {g["type"] for g in request["goals"] if g["win"]}
    coming = [b / 25 for b in request.get("coming_bonus") or ()]
    general = np.array([request["turn"] / 20, min(turns_left, 100) / 20, request["gold"] / 100, request["income"] / 20,
                        request["lawful_bonus"] / 25, len(own) / 10, len(enemies) / 10, len(request["recall"]) / 10,
                        *("defeat" in goal_types, bool({"reach", "explore"} & goal_types), "survive" in goal_types,
                          "kill_count" in goal_types), *coming, *[0] * (5 - len(coming)),
                        len(past) / 10, min(notebook["games"], 10) / 10], np.float32)

    # Legal actions
    actions, rows, groups = [], [], []
    current = None  # features of the action being added

    def add(group, action, source, target):
        nonlocal current
        current = np.zeros(len(FEATURES), np.float32)
        if action in banned:
            return
        def index(h):
            row, column = cell(*h)
            return row * width + column
        actions.append(action)
        rows.append((KINDS.index(action[0]), index(source), index(target), current))
        groups.append(group)

    def feature(name, value):
        current[FEATURE[name]] = value

    def finished():
        sizes = {}
        for group in groups:
            sizes[group] = sizes.get(group, 0) + 1
        return Encoded(planes, general, np.array([r[0] for r in rows], np.int64),
                       np.array([r[1] for r in rows], np.int64), np.array([r[2] for r in rows], np.int64),
                       np.array([r[3] for r in rows], np.float32),
                       np.array([sizes[g] for g in groups], np.float32)), actions

    if choice:
        _add_options(choice, request, game, add, feature)
        return finished()
    add("end", ("end",), (1, 1), (1, 1))
    enemy_hexes = {(u["x"], u["y"]) for u in enemies}
    ways = errands(request, game)
    around = Surroundings(request, game)

    def surroundings(look, unit, hex_, defense):
        touching, near, threats, damage = look(hex_, 1 - defense / 100)
        danger = min(damage / max(unit["hp"], 1), 2)
        feature("move_friends_touching", touching / 3)
        feature("move_friends_near", near / 4)
        feature("move_threats", threats / 4)
        feature("move_threat_damage", danger)
        feature("move_threat_protected", danger * (unit["id"] in protect))

    def found(unit):
        """Places that could be worth a visit by this unit, by what a player knows: (feature, hexes)."""
        name = who(unit)
        new = [h for h, i in notebook["items"].items() if name not in i["tried"]]
        worked = [h for h, i in notebook["items"].items() if name in i["worked"]]
        return [(f, set(hexes)) for f, hexes in (("move_item_new", new), ("move_item_worked", worked)) if hexes]

    helpers = [(u, stats[u["id"]], stats[u["id"]].get("effects") or {}) for u in units if not u["enemy"]]
    helpers = [(u, s, able) for u, s, able in helpers if "heals" in able or "cures" in able or "leadership" in able]

    def company(unit, x, y, terrain):
        """What friends next to this hex, and what lies there, would do for the unit."""
        near = [(s, able) for u, s, able in helpers if u is not unit and distance(x, y, u["x"], u["y"]) == 1]
        feature("move_healer", max((able.get("heals", 0) for _, able in near), default=0) / 8)
        feature("move_cure", "poisoned" in unit["status"]
                and bool(terrain.get("healing") or any("cures" in able for _, able in near)))
        feature("move_leader", any("leadership" in able and s["level"] > stats[unit["id"]]["level"] for s, able in near))
        feature("move_item", (x, y) in lying)
        if past:
            feature("move_past_threats", sum(fresh for p, fresh in past if distance(x, y, p["x"], p["y"])
                                             <= stats[p["id"]]["max_moves"] + 1) / 4)
        if past_goals:
            closest = [min(distance(*h, *goal) for goal in past_goals) for h in ((unit["x"], unit["y"]), (x, y))]
            feature("move_past_closer", (closest[0] - closest[1]) / 8)

    for u in own:
        here, s = (u["x"], u["y"]), stats[u["id"]]
        here_code = board["terrain"][here[1] - 1][here[0] - 1]
        far = away[cell(*here)] if wins else 0
        useful = found(u)
        named_way = _way_to(named[u["id"]], s["move_cost"], board) if u["id"] in named else None
        look = around.for_unit(u) if u["moves"] > 0 or u["reach"] else None
        if u["moves"] > 0:
            # Staying put is one of the places a unit can choose. It keeps the unit from being offered moves again.
            on_keep = bool(u["leader"] and types.get(here_code, {}).get("keep"))
            add(("move", here), ("stop", *here), here, here)
            feature("move_defense", s["defense"].get(here_code, 0) / 100)
            feature("move_enemies_near", sum(h in enemy_hexes for h in neighbours(*here)) / 3)
            feature("move_healing", (types.get(here_code, {}).get("healing") or 0) / 8)
            surroundings(look, u, here, s["defense"].get(here_code, 0))
            company(u, *here, types.get(here_code, {}))
            feature("move_from_keep", on_keep)
            feature("move_to_keep", on_keep)
        for x, y in u["reach"]:
            if (x, y) == here:
                continue
            code = board["terrain"][y - 1][x - 1]
            info = types.get(code, {})
            add(("move", here), ("move", *here, x, y), here, (x, y))
            feature("move_distance", distance(*here, x, y) / 8)
            feature("move_defense", s["defense"].get(code, 0) / 100)
            surroundings(look, u, (x, y), s["defense"].get(code, 0))
            feature("move_village", planes[(PLANE["village_not_own"], *cell(x, y))])
            feature("move_enemies_near", sum(h in enemy_hexes for h in neighbours(x, y)) / 3)
            if wins:
                feature("move_closer", (far - away[cell(x, y)]) / 8)
            feature("move_healing", (info.get("healing") or 0) / 8)
            company(u, x, y, info)
            for name, hexes in useful:
                feature(name, (x, y) in hexes)
                closest = [min(distance(*h, *g) for g in hexes) for h in (here, (x, y))]
                feature(name + "_closer", (closest[0] - closest[1]) / 8)
            if named_way:
                gain = named_way.get(here, 999) - named_way.get((x, y), 999)
                feature("move_named_closer", max(-2, min(2, gain / max(s["max_moves"], 1))))
                feature("move_named_arrives", (x, y) in named[u["id"]])
            if u["id"] in ways:
                way = ways[u["id"]]
                gain = way.get(here, 999) - way.get((x, y), 999)
                feature("move_errand_closer", max(-2, min(2, gain / max(s["max_moves"], 1))))
                feature("move_errand_arrives", way.get((x, y), 999) <= 1)
                feature("move_errand_done", way.get((x, y), 999) == 0)
            if u["leader"]:
                feature("move_from_keep", bool(types.get(here_code, {}).get("keep")))
                feature("move_to_keep", bool(info.get("keep")))
    for (x1, y1, x2, y2), (suggested, *odds) in zip(request["attacks"], request["odds"]):
        u, enemy = at[x1, y1], at[x2, y2]
        s, es = stats[u["id"]], stats[enemy["id"]]
        code, enemy_code = board["terrain"][y1 - 1][x1 - 1], board["terrain"][y2 - 1][x2 - 1]
        look, hit = around.for_unit(u), 1 - s["defense"].get(code, 0) / 100
        threat, threat_after_kill = (look((x1, y1), hit, without)[3] for without in (None, enemy["id"]))
        for number, attack in enumerate(s["attacks"], 1):
            answers = [a for a in es["attacks"] if a["range"] == attack["range"]]
            dealt = expected_damage(attack, s, u["light"], es, enemy_code)
            received = max((expected_damage(a, es, enemy["light"], s, code) for a in answers), default=0)
            add(("attack", (x1, y1)), ("attack", x1, y1, x2, y2, number), (x1, y1), (x2, y2))
            feature("attack_damage", dealt / 20)
            feature("attack_kill", min(dealt / max(enemy["hp"], 1), 1.5))
            feature("attack_received", received / 20)
            feature("attack_death", min(received / max(u["hp"], 1), 1.5))
            feature("attack_on_goal", enemy["id"] in defeat)
            feature("attack_ranged", attack["range"] == "ranged")
            feature("attack_no_answer", not answers)
            kill, death, damage, taken = odds[number - 1]
            feature("attack_suggested", number == suggested)
            feature("attack_kill_chance", kill)
            feature("attack_death_chance", death)
            feature("attack_dealt", damage / 20)
            feature("attack_taken", taken / 20)
            # After attacking, a unit usually has to stay where it is.
            danger = min((kill * threat_after_kill + (1 - kill) * threat) / max(u["hp"] - taken, 1), 2)
            feature("attack_threat_damage", danger)
            feature("attack_threat_protected", danger * (u["id"] in protect))
            for effect in effects_of(attack).intersection(LASTING):
                feature("attack_" + effect, 1)

    def new_unit(action, s, hp, price):
        x, y = action[2:]
        add(action[:2], action, (x, y), (x, y))
        feature("unit_cost", price / 40)
        feature("unit_gold_left", (request["gold"] - price) / 100)
        feature("unit_hp", hp / 50)
        feature("unit_moves", s.get("max_moves", 0) / 8)
        feature("unit_level", s["level"] / 3)
        power = strength(s.get("attacks", []))
        current[FEATURE["unit_melee"]:FEATURE["unit_melee"] + len(power)] = power
        able, first = talents(s), FEATURE["unit_can_" + ABILITIES[0]]
        current[first:first + len(able)] = able
        feature("unit_loyal", bool(s.get("loyal")))
        feature("unit_xp", s.get("xp", 0) / max(s.get("max_xp", 1), 1))

    for x, y in request["recruit_hexes"]:
        for name in request["recruits"]:
            s = game.recruit_stats[name]
            if s["cost"] <= request["gold"]:
                new_unit(("recruit", name, x, y), s, s["max_hp"], s["cost"])
        for r in request["recall"]:
            if r["cost"] <= request["gold"]:
                new_unit(("recall", r["id"], x, y), r, r["hp"], r["cost"])

    # Right-click actions of the scenario. Their price, if any, is only in the text.
    for x, y, name, text in request.get("menu") or ():
        price = re.search(r"(\d+) gold", text, re.IGNORECASE)
        price = int(price[1]) if price else 0
        if price <= request["gold"]:
            add(("menu", name), ("menu", name, x, y), (x, y), (x, y))
            feature("unit_cost", price / 40)
            feature("unit_gold_left", (request["gold"] - price) / 100)
            _add_words(set(words(text)), feature)

    return finished()


def _add_options(choice, state, game, add, feature):
    """The options of a dialog, or the units that one of ours can become. An option is described by its words and by
    whether they came up in the story before: that is how a player knows a password."""
    unit = next((u for u in state["units"] if u["id"] == choice.get("unit")), None)
    leader = next((u for u in state["units"] if u["side"] == state["side"] and u["leader"]), None)
    speaker = unit or leader
    here = (speaker["x"], speaker["y"]) if speaker else (1, 1)
    said = [set(words(option)) for option in choice["options"]]
    for number, option in enumerate(choice["options"], 1):
        add("choose", ("choose", number), here, here)
        feature("option_number", number / 10)
        if choice["kind"] == "advancement":
            s = game.recruit_stats[option]
            feature("option_level_up", 1)
            feature("option_hp", s["max_hp"] / 50)
            feature("option_moves", s["max_moves"] / 8)
            feature("option_level", s["level"] / 3)
            for name, power in zip(["melee", "ranged"] + ["deals_" + d for d in DAMAGE_TYPES], strength(s["attacks"])):
                feature("option_" + name, power)
            continue
        own = said[number - 1] - set().union(*(s for i, s in enumerate(said, 1) if i != number))
        feature("option_heard", len(own & game.heard) / max(len(own), 1))
        _add_words(said[number - 1], feature)


def _add_words(text, feature):
    for word in sorted(text):
        value = zlib.crc32(word.encode())
        feature(f"option_word_{value % WORD_FEATURES}", 1 if value >> 16 & 1 else -1)


class Progress:
    """How far the side has come, up to about 0.7, using only what it has seen. Wounds of the units whose death loses the
    game count against it, and they earn nothing for walking up to the enemy while others can.

    Rewarding the change of such a number does not change which strategy is best
    (Ng et al. 1999, https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)."""

    def __init__(self):
        self.enemies = {}  # id: (location, share of hitpoints left, value) as last seen
        self.stage, self.reached, self.before = None, 0, 0  # objectives can change during a scenario

    def __call__(self, request, game):
        units = {u["id"]: u for u in request["units"]}
        fog = request.get("fog")
        for u in request["units"]:
            if u["enemy"]:
                self.enemies[u["id"]] = ((u["x"], u["y"]), u["hp"] / max(u["max_hp"], 1), game.unit_stats[u["id"]]["cost"])
        for name, ((x, y), _, value) in self.enemies.items():
            # Gone from a hex we can see: count it as dead until it shows up again.
            if name not in units and not (fog and fog[y - 1][x - 1] == "1"):
                self.enemies[name] = ((x, y), 0, value)

        own = [u for u in request["units"] if u["side"] == request["side"]]
        size = game.map["w"] + game.map["h"]

        def closeness(movers, hexes):
            gaps = [distance(u["x"], u["y"], *h) for u in movers for h in hexes]
            return 1 - min(1, min(gaps) / size * 2) if gaps else 0

        vital = {i for g in request["goals"] if g["type"] == "keep_alive" for i in g["units"]}
        fighters = [u for u in own if u["id"] not in vital] or own
        health = min((u["hp"] / max(u["max_hp"], 1) for u in own if u["id"] in vital), default=1)
        best = 0
        for goal in request["goals"]:
            if not goal["win"]:
                continue
            value = 0
            if goal["type"] == "defeat":
                left = [self.enemies[i] for i in goal["units"] if i in self.enemies]
                alive = [e[0] for e in left if e[1] > 0]
                if left:
                    value = 0.75 * (1 - sum(e[1] for e in left) / len(left)) + 0.25 * closeness(fighters, alive)
            elif goal["type"] == "reach":
                if "units" in goal:
                    at = {u["id"]: (u["x"], u["y"]) for u in own}
                    left = [way.get(at[i], 999) for i, way in errands(request, game).items()]
                    value = 1 - min(1, min(left) / size) if left else 0
                else:
                    value = closeness(own, goal.get("hexes", []))
            elif goal["type"] == "explore":
                terrain = [code for row in game.map["terrain"] for code in row]
                # Fog comes back, so seeing through it once is no lasting progress.
                value = 1 - terrain.count("") / len(terrain) if "" in terrain else 0
            elif goal["type"] == "survive":
                value = request["turn"] / max(request["turn"] + goal["turns_left"], 1)
            elif goal["type"] == "kill_count":
                value = goal["done"] / max(goal["needed"], 1)
            best = max(best, value)
        # When the objectives change, the new one starts where the old one ended: fulfilling a part of a scenario must not
        # look like a step back.
        stage = {re.sub(r"\d+", "", g["text"]) for g in request["goals"] if g["win"] and g["type"] != "unknown"}
        if stage != self.stage:
            self.stage, self.before = stage, self.reached
        best = self.reached = self.before + (1 - self.before) * best
        ours = request["gold"] + sum(game.unit_stats[u["id"]]["cost"] * u["hp"] / max(u["max_hp"], 1) for u in own)
        theirs = sum(share * value for _, share, value in self.enemies.values())
        return 0.4 * best + 0.3 * max(ours, 0) / max(ours + theirs, 1) - 0.3 * (1 - min(health, 1))

"""Distances and neighbours on Wesnoth's maps."""


def distance(x1, y1, x2, y2):
    """Hexes between two locations, as in Wesnoth."""
    dq, dr = x2 - x1, (y2 + x2 // 2) - (y1 + x1 // 2)
    return max(abs(dq), abs(dr), abs(dq - dr))


def neighbours(x, y):
    up = y - 1 if x % 2 else y
    return [(x, y - 1), (x, y + 1), (x - 1, up), (x - 1, up + 1), (x + 1, up), (x + 1, up + 1)]

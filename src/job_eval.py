"""Permitted movement vertices for a generated instance."""


def permitted_nodes(inst):
    if inst["region_side"] is None:
        return [tuple(p) for p in inst["pois"]]
    s = inst["region_side"]
    return [(x, y) for x in range(s) for y in range(s)]

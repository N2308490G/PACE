"""Grid instance generators and published-value normalization for the paper suites."""
import hashlib, json, math
import numpy as np

SUITES = {
    # suite: (kind, side, P list, paper instance count)
    "C8": ("connected", None, [50, 100, 200, 300, 400], 20),
    "C9": ("connected", None, [10, 20, 30, 50], 20),
    "D10a": ("disconnected", 25, [10, 50, 100, 200, 500], 50),
    "D10b": ("disconnected", 15, [10, 20, 50, 100, 200], 50),
    "D11": ("disconnected", 25, [10, 20, 30, 50], 20),
}
SUITE_OFFSET = {"C8": 0, "C9": 100000, "D10a": 200000, "D10b": 300000, "D11": 400000}
SPLIT_BASE = {"dev": 1000, "val": 20000, "holdout": 900000}


def instance_seed(split, suite, P, k):
    pidx = SUITES[suite][2].index(P)
    return SUITE_OFFSET[suite] * 10 + SPLIT_BASE[split] * 1000 + 1000 * pidx + k


def gen_connected_saw(P, seed):
    """Growth rule: start (0,0); next node = random unoccupied 4-neighbour of the last node
    (<=10000 attempts); trapped -> discard and regenerate with derived seed."""
    sub = 0
    while True:
        rng = np.random.default_rng([seed, sub])
        pts = [(0, 0)]; occ = {(0, 0)}
        ok = True
        while len(pts) < P:
            x, y = pts[-1]
            nb = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
            placed = False
            for _ in range(10000):
                c = nb[int(rng.integers(4))]
                if c not in occ:
                    pts.append(c); occ.add(c); placed = True; break
                if all(n in occ for n in nb):
                    break
            if not placed:
                ok = False; break
        if ok:
            return pts, sub
        sub += 1


def gen_disconnected(side, P, seed):
    rng = np.random.default_rng(seed)
    cells = rng.choice(side * side, size=P, replace=False)
    return [(int(c) // side, int(c) % side) for c in cells]


def make_instance(split, suite, P, k):
    kind, side, _, _ = SUITES[suite]
    seed = instance_seed(split, suite, P, k)
    if kind == "connected":
        pts, sub = gen_connected_saw(P, seed)
        region = None            # strict: permitted graph = PoI graph
    else:
        pts = gen_disconnected(side, P, seed); sub = 0
        region = side
    h = hashlib.sha256(json.dumps(sorted(pts)).encode()).hexdigest()[:16]
    return {"split": split, "suite": suite, "P": P, "k": k, "seed": seed, "regen": sub,
            "pois": pts, "region_side": region, "kind": kind, "inst_hash": h}


# ---------------- published denominators -----------------
def kapprox_nmst(pois):
    """Paper Algorithm 3 (K-Approx): Kruskal on Manhattan complete graph, L-shaped embedding.
    Used only to compute N_MST for the published Theorem-4 lower bound."""
    P = len(pois)
    edges = []
    for i in range(P):
        xi, yi = pois[i]
        for j in range(i + 1, P):
            xj, yj = pois[j]
            edges.append((abs(xi - xj) + abs(yi - yj), i, j))
    edges.sort()
    parent = list(range(P))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    V = set(map(tuple, pois))
    for w, i, j in edges:
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
            (xp, yp), (xq, yq) = pois[i], pois[j]
            for x in range(min(xp, xq), max(xp, xq) + 1):
                V.add((x, yp))
            for y in range(min(yp, yq), max(yp, yq) + 1):
                V.add((xq, y))
    return len(V) - P


def lb1(P):
    return P * (P - 1) / 2.0


def lb3(P, N):
    return P * (P - 1) / 2.0 + (P - 1) * (math.sqrt(N + 1) - 1) + N / 2.0


def lb4_printed(P, Nmst):
    return P * (P - 1) / 2.0 + (P - 1) * math.sqrt(max(0.0, (2 * Nmst - P) / 3.0)) + 2 * Nmst / 3.0


def nstar_lb(P, Nmst):
    return max(0, math.ceil((2 * Nmst - P + 1) / 3.0))


def denominator(inst):
    P = inst["P"]; s = inst["suite"]
    if s in ("C8", "C9"):
        return {"name": "LB1", "value": lb1(P)}
    nm = kapprox_nmst(inst["pois"])
    if s in ("D10a", "D11"):
        return {"name": "LB4_printed", "value": lb4_printed(P, nm), "N_MST": nm,
                "LB3_conservative": lb3(P, nstar_lb(P, nm))}
    return {"name": "LB3_conservative", "value": lb3(P, nstar_lb(P, nm)), "N_MST": nm,
            "Nstar_lb": nstar_lb(P, nm), "LB4_printed": lb4_printed(P, nm)}

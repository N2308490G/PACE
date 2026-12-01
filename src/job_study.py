"""Instance generation and anchor-search variants used by the planner."""
import hashlib, json, time
import numpy as np
from tonpp import instances as I
from tonpp.c2_aoilk import C2Planner
from tonpp.metrics import longrun_cost

GEN_IDX = {"doc": 0, "eden": 1, "round_merge": 2, "round_resample": 3}


def gen_eden(P, seed):
    """Alternative reading of the connected generator: next cell = uniformly random unoccupied
    4-neighbour of ANY placed cell (Eden growth). Does not guarantee an HP."""
    rng = np.random.default_rng(seed)
    pts = [(0, 0)]; occ = {(0, 0)}
    while len(pts) < P:
        front = sorted({(x + dx, y + dy) for x, y in pts for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))} - occ)
        c = front[int(rng.integers(len(front)))]
        pts.append(c); occ.add(c)
    return pts


def gen_round(side, P, seed, merge):
    """'Uniformly sample P positions and round to grid coordinates': continuous U[0, side-1]^2,
    rounded. merge=True keeps duplicates merged (fewer PoIs); merge=False resamples duplicates."""
    rng = np.random.default_rng(seed)
    pts = []; seen = set()
    while len(pts) < P:
        x, y = rng.uniform(0, side - 1, 2)
        c = (int(round(x)), int(round(y)))
        if c in seen:
            if merge:
                pts.append(None)   # placeholder for a merged duplicate
                continue
            continue
        seen.add(c); pts.append(c)
    return [p for p in pts if p is not None]


def make_inst(a):
    suite, P, k, gen = a["suite"], a["P"], a["k"], a.get("generator", "doc")
    kind, side, _, _ = I.SUITES[suite]
    seed = 5_000_000 + 100_000 * GEN_IDX[gen] + 1000 * P + k + 10_000_000 * (["C8", "C9", "D10a", "D10b", "D11"].index(suite))
    if kind == "connected":
        pts = I.gen_connected_saw(P, seed)[0] if gen == "doc" else gen_eden(P, seed)
        region = None
    else:
        if gen == "doc":
            pts = I.gen_disconnected(side, P, seed)
        else:
            pts = gen_round(side, P, seed, merge=(gen == "round_merge"))
        region = side
    inst = {"split": "study", "suite": suite, "P": len(pts), "P_nominal": P, "k": k, "seed": seed,
            "generator": gen, "pois": pts, "region_side": region, "kind": kind,
            "inst_hash": hashlib.sha256(json.dumps(sorted(pts)).encode()).hexdigest()[:16]}
    return inst


def permitted(inst):
    if inst["region_side"] is None:
        return [tuple(p) for p in inst["pois"]]
    s = inst["region_side"]
    return [(x, y) for x in range(s) for y in range(s)]


class Variant(C2Planner):
    def __init__(self, g, rng, full, objective="aoi", collect=True, revisits=True):
        super().__init__(g, rng, full and collect)
        self.objective, self.revisits = objective, revisits
        if full and not collect:
            # plain shortest paths: BFS parent paths (C2Planner non-full branch already set them)
            pass

    def propose(self, seq):
        s2 = super().propose(seq)
        if s2 is not None and not self.revisits and len(s2) != self.P:
            return None
        return s2

    def cost(self, seq):
        c, w = super().cost(seq)
        if w is None or self.objective == "aoi":
            return c, w
        return float(len(w)), w


def run_variant(g, full, seed, time_cap, max_evals, stall, n_starts, **vk):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    pl = Variant(g, rng, full, **vk)
    best = (float("inf"), None, None); evals = 0
    per = max_evals // n_starts
    for s in range(n_starts):
        seq = pl.init_tour(); c, w = pl.cost(seq)
        loc = (c, seq, w); since = 0; ev = 0
        dl = t0 + time_cap * (s + 1) / n_starts
        while ev < per and time.time() < dl:
            s2 = pl.propose(seq)
            if s2 is None:
                continue
            c2, w2 = pl.cost(s2); ev += 1
            if c2 < c - 1e-12:
                seq, c, w = s2, c2, w2; since = 0
                if c < loc[0]:
                    loc = (c, seq, w)
            else:
                since += 1
            if since >= stall:
                seq = pl.kick(loc[1]); c, w = pl.cost(seq); since = 0
        evals += ev
        aoi = longrun_cost(loc[2], g.is_poi)
        if aoi < best[0]:
            best = (aoi, loc[1], loc[2])
    return best[2], best[0], {"evals": evals, "wall": time.time() - t0}

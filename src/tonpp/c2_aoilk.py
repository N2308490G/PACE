"""Anchor-token local search with cyclic-age scoring and shortest-path realization."""
import math, time
from collections import deque
import numpy as np
from .metrics import longrun_cost


class C2Planner:
    def __init__(self, g, rng, full_grid):
        self.g, self.rng, self.full = g, rng, full_grid
        self.pois = list(g.poi_ids)
        self.P = len(self.pois)
        self.pc = np.array([g.coords[v] for v in self.pois])
        self.path_cache = {}
        if full_grid:
            d = np.abs(self.pc[:, None, :] - self.pc[None, :, :]).sum(-1)
        else:
            d = np.zeros((self.P, self.P), np.int64)
            self.bfs_par = []
            for i, a in enumerate(self.pois):
                dist, pe = self._bfs(a)
                d[i] = dist[self.pois]; self.bfs_par.append(pe)
        self.D = d
        K = min(10, self.P - 1)
        self.nbr = np.argsort(d, axis=1)[:, 1:K + 1]

    def _bfs(self, src):
        g = self.g
        dist = np.full(g.V, -1, np.int64); pe = np.full(g.V, -1, np.int64)
        dist[src] = 0; dq = deque([src])
        while dq:
            v = dq.popleft()
            for u, e in g.adj[v]:
                if dist[u] < 0:
                    dist[u] = dist[v] + 1; pe[u] = v; dq.append(u)
        return dist, pe

    def path(self, i, j):
        """Nodes from anchor i (inclusive) to anchor j (exclusive)."""
        key = (i, j) if i < j else (j, i)
        p = self.path_cache.get(key)
        if p is None:
            p = self._collecting_path(*key)
            self.path_cache[key] = p
        if (i, j) == key:
            return p[:-1]
        return p[::-1][:-1]

    def _collecting_path(self, i, j):
        g = self.g
        a, b = self.pois[i], self.pois[j]
        if not self.full:
            pe = self.bfs_par[i]; v = b; out = [b]
            while v != a:
                v = int(pe[v]); out.append(v)
            return out[::-1]
        (xa, ya), (xb, yb) = g.coords[a], g.coords[b]
        sx = 1 if xb >= xa else -1; sy = 1 if yb >= ya else -1
        nx, ny = abs(xb - xa) + 1, abs(yb - ya) + 1
        val = np.zeros((nx, ny), np.int64)
        for ii in range(nx):
            for jj in range(ny):
                val[ii, jj] = 1 if g.is_poi[g.id[(xa + sx * ii, ya + sy * jj)]] else 0
        best = np.zeros((nx, ny), np.int64)
        for ii in range(nx):
            for jj in range(ny):
                m = -1
                if ii > 0: m = best[ii - 1, jj]
                if jj > 0 and best[ii, jj - 1] > m: m = best[ii, jj - 1]
                best[ii, jj] = val[ii, jj] + (0 if m < 0 else m)
        ii, jj = nx - 1, ny - 1; rev = []
        while True:
            rev.append(g.id[(xa + sx * ii, ya + sy * jj)])
            if ii == 0 and jj == 0:
                break
            if ii == 0: jj -= 1
            elif jj == 0: ii -= 1
            elif best[ii - 1, jj] > best[ii, jj - 1]: ii -= 1
            elif best[ii - 1, jj] < best[ii, jj - 1]: jj -= 1
            else:
                if self.rng.random() < 0.5: ii -= 1
                else: jj -= 1
        return rev[::-1]

    def realize(self, seq):
        w = []; starts = []
        n = len(seq)
        for k in range(n):
            starts.append(len(w))
            w.extend(self.path(seq[k], seq[(k + 1) % n]))
        return w, starts

    def cost(self, seq):
        n = len(seq)
        for k in range(n):
            if seq[k] == seq[(k + 1) % n]:
                return float("inf"), None
        w, _ = self.realize(seq)
        return longrun_cost(w, self.g.is_poi), w

    def init_tour(self):
        P = self.P; D = self.D
        start = int(self.rng.integers(P))
        order = [start]; left = set(range(P)) - {start}
        while left:
            c = order[-1]; lst = list(left)
            nx_ = lst[int(np.argmin(D[c, lst]))]
            order.append(nx_); left.discard(nx_)
        improved = True; passes = 0
        while improved and passes < 30:
            improved = False; passes += 1
            pos = {c: i for i, c in enumerate(order)}
            for i in range(P):
                a, b = order[i], order[(i + 1) % P]
                for c in self.nbr[a]:
                    j = pos[int(c)]
                    if j == i or j == (i + 1) % P:
                        continue
                    d_ = order[(j + 1) % P]
                    if D[a, c] + D[b, d_] < D[a, b] + D[c, d_]:
                        i1, j1 = (i, j) if i < j else (j, i)
                        order[i1 + 1:j1 + 1] = order[i1 + 1:j1 + 1][::-1]
                        pos = {cc: k for k, cc in enumerate(order)}
                        improved = True; break
        return order

    def propose(self, seq):
        rng = self.rng; n = len(seq)
        r = rng.random()
        if n < 4:
            return None
        if r < 0.35:                                   # 2-opt on tokens (neighbour guided)
            i = int(rng.integers(n)); a = seq[i]
            c = int(self.nbr[a][int(rng.integers(len(self.nbr[a])))])
            js = [k for k, x in enumerate(seq) if x == c]
            if not js:
                return None
            j = js[int(rng.integers(len(js)))]
            if j == i:
                return None
            i1, j1 = (i, j) if i < j else (j, i)
            return seq[:i1 + 1] + seq[i1 + 1:j1 + 1][::-1] + seq[j1 + 1:]
        if r < 0.70:                                   # Or-opt: move segment of 1-3 tokens
            L = int(rng.integers(1, 4))
            i = int(rng.integers(n))
            seg = [seq[(i + k) % n] for k in range(L)]
            rest = [seq[(i + L + k) % n] for k in range(n - L)]
            a = seg[0]
            c = int(self.nbr[a][int(rng.integers(len(self.nbr[a])))])
            js = [k for k, x in enumerate(rest) if x == c]
            if not js:
                return None
            j = js[int(rng.integers(len(js)))]
            if rng.random() < 0.5:
                seg = seg[::-1]
            return rest[:j + 1] + seg + rest[j + 1:]
        if r < 0.85:                                   # phase-targeted revisit token
            counts = {}
            for x in seq:
                counts[x] = counts.get(x, 0) + 1
            singles = [x for x, c in counts.items() if c == 1]
            if not singles:
                return None
            p = singles[int(rng.integers(len(singles)))]
            w, starts = self.realize(seq)
            Lw = len(w); k0 = seq.index(p)
            target = (starts[k0] + Lw // 2) % Lw
            k = int(np.argmin([min(abs(s - target), Lw - abs(s - target)) for s in starts]))
            k = (k + int(rng.integers(-1, 2))) % n
            return seq[:k + 1] + [p] + seq[k + 1:]
        counts = {}                                    # remove a revisit token
        for x in seq:
            counts[x] = counts.get(x, 0) + 1
        dups = [k for k, x in enumerate(seq) if counts[x] > 1]
        if not dups:
            return None
        k = dups[int(rng.integers(len(dups)))]
        return seq[:k] + seq[k + 1:]

    def kick(self, seq):
        n = len(seq)
        if n < 8:
            return seq[:]
        a, b, c = sorted(self.rng.choice(np.arange(1, n), 3, replace=False))
        return seq[:a] + seq[c:] + seq[b:c] + seq[a:b]


def run_c2(g, full_grid, seed=0, time_cap=300.0, max_evals=200000, stall=4000, n_starts=2):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    pl = C2Planner(g, rng, full_grid)
    stats = {"evals": 0, "improve": 0, "kicks": 0, "starts": []}
    best_seq, best_c, best_w = None, float("inf"), None
    per_start = max_evals // n_starts
    for s in range(n_starts):
        seq = pl.init_tour()
        c, w = pl.cost(seq)
        init_c = c
        loc_best = (c, seq, w)
        since = 0; ev = 0
        deadline = t0 + time_cap * (s + 1) / n_starts
        while ev < per_start and time.time() < deadline:
            s2 = pl.propose(seq)
            if s2 is None:
                continue
            c2, w2 = pl.cost(s2); ev += 1
            if c2 < c - 1e-12:
                seq, c, w = s2, c2, w2; since = 0; stats["improve"] += 1
                if c < loc_best[0]:
                    loc_best = (c, seq, w)
            else:
                since += 1
            if since >= stall:                         # ILS: kick from the local best
                seq = pl.kick(loc_best[1]); c, w = pl.cost(seq); since = 0; stats["kicks"] += 1
        stats["evals"] += ev
        stats["starts"].append({"init": init_c, "best": loc_best[0]})
        if loc_best[0] < best_c:
            best_c, best_seq, best_w = loc_best
    stats.update({"final_cost": best_c, "L": len(best_w), "tokens": len(best_seq),
                  "revisit_tokens": len(best_seq) - pl.P, "wall": time.time() - t0,
                  "init_cost": stats["starts"][0]["init"], "sa_cost": best_c})
    return best_w, best_c, stats

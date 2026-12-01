"""Eulerian walk construction and graph-walk search (archival C1 stage)."""
import math, time
from collections import deque
import numpy as np
from .metrics import longrun_cost


class GridGraph:
    def __init__(self, permitted, pois):
        self.coords = sorted(set(map(tuple, permitted)))
        self.id = {c: i for i, c in enumerate(self.coords)}
        V = len(self.coords)
        self.V = V
        self.is_poi = np.zeros(V, bool)
        for p in pois:
            self.is_poi[self.id[tuple(p)]] = True
        self.poi_ids = [self.id[tuple(p)] for p in pois]
        self.edges = []; self.eid = {}
        self.adj = [[] for _ in range(V)]
        for (x, y), i in self.id.items():
            for c in ((x + 1, y), (x, y + 1)):
                j = self.id.get(c)
                if j is not None:
                    e = len(self.edges); self.edges.append((i, j)); self.eid[(i, j)] = e; self.eid[(j, i)] = e
                    self.adj[i].append((j, e)); self.adj[j].append((i, e))
        self.E = len(self.edges)
        self.faces = []
        for (x, y), i in self.id.items():
            c = [self.id.get(q) for q in ((x + 1, y), (x, y + 1), (x + 1, y + 1))]
            if None in c:
                continue
            a, b, d = c
            self.faces.append((self.eid[(i, a)], self.eid[(i, b)], self.eid[(a, d)], self.eid[(b, d)]))
        self.faces = np.array(self.faces, dtype=np.int64).reshape(-1, 4)
        self.eu = np.array([e[0] for e in self.edges], dtype=np.int64)
        self.ev = np.array([e[1] for e in self.edges], dtype=np.int64)


def steiner_tree(g, rng):
    """Shortest-path (nearest-terminal) heuristic; root = PoI closest to the PoI centroid."""
    P = np.array([g.coords[i] for i in g.poi_ids], float)
    cen = P.mean(0)
    root = g.poi_ids[int(np.argmin(((P - cen) ** 2).sum(1)))]
    in_tree = np.zeros(g.V, bool); in_tree[root] = True
    remaining = set(g.poi_ids); remaining.discard(root)
    tedges = set()
    while remaining:
        par = np.full(g.V, -1, np.int64); pe = np.full(g.V, -1, np.int64)
        seen = in_tree.copy()
        dq = deque(np.nonzero(in_tree)[0].tolist())
        hit = -1
        while dq and hit < 0:
            v = dq.popleft()
            nb = g.adj[v][:]
            rng.shuffle(nb)
            for u, e in nb:
                if not seen[u]:
                    seen[u] = True; par[u] = v; pe[u] = e; dq.append(u)
                    if u in remaining:
                        hit = u; break
        if hit < 0:
            raise RuntimeError("PoIs not connected in permitted graph")
        u = hit
        while not in_tree[u]:
            in_tree[u] = True; tedges.add(int(pe[u])); remaining.discard(u); u = int(par[u])
    m = np.zeros(g.E, np.int8)
    for e in tedges:
        m[e] = 2
    return m


def bfs_dist_parent(g, src):
    dist = np.full(g.V, -1, np.int64); pe = np.full(g.V, -1, np.int64)
    dist[src] = 0; dq = deque([src])
    while dq:
        v = dq.popleft()
        for u, e in g.adj[v]:
            if dist[u] < 0:
                dist[u] = dist[v] + 1; pe[u] = e; dq.append(u)
    return dist, pe


def eulerize_tjoin(g, m_tree01, rng, exact_limit=160):
    """Cycle-space construction: tree with multiplicity 1, odd-degree vertices paired by a
    minimum(-ish) shortest-path T-join; multiplicities >=3 reduced by 2 (parity-preserving)."""
    import networkx as nx
    m = m_tree01.astype(np.int64).copy()
    deg = degrees(g, m)
    odd = [int(v) for v in np.nonzero(deg % 2 == 1)[0]]
    if not odd:
        return np.clip(m, 0, 2).astype(np.int8)
    info = {v: bfs_dist_parent(g, v) for v in odd}
    pairs = []
    if len(odd) <= exact_limit:
        G = nx.Graph()
        for i, a in enumerate(odd):
            for b in odd[i + 1:]:
                G.add_edge(a, b, weight=int(info[a][0][b]))
        pairs = list(nx.min_weight_matching(G))
    else:
        cand = sorted((int(info[a][0][b]), a, b) for i, a in enumerate(odd) for b in odd[i + 1:])
        used = set()
        for d, a, b in cand:
            if a not in used and b not in used:
                used.add(a); used.add(b); pairs.append((a, b))
    for a, b in pairs:
        dist, pe = info[a]
        v = b
        while v != a:
            e = int(pe[v]); m[e] += 1
            i, j = g.edges[e]; v = i if j == v else j
    while (m >= 3).any():
        m[m >= 3] -= 2
    return m.astype(np.int8)


def tour_multigraph(g, rng, passes=50, time_budget=60.0, return_walk=False):
    """Global-order initializer: PoI cyclic order by nearest-neighbour + neighbour-list 2-opt on
    graph (BFS) distances, realized as shortest grid paths; returned as an Eulerian multigraph
    (multiplicities >=3 reduced by 2, parity preserving)."""
    t0 = time.time()
    pois = g.poi_ids
    P = len(pois)
    D = np.zeros((P, P), np.int64); PE = []
    for i, a in enumerate(pois):
        dist, pe = bfs_dist_parent(g, a)
        D[i] = dist[pois]; PE.append(pe)
    start = int(rng.integers(P))
    order = [start]; left = set(range(P)); left.discard(start)
    while left:
        cur = order[-1]
        lst = list(left)
        nxt = lst[int(np.argmin(D[cur, lst]))]
        order.append(nxt); left.discard(nxt)
    K = min(12, P - 1)
    nbrs = np.argsort(D, axis=1)[:, 1:K + 1]
    tour = order
    for _ in range(passes):
        if time.time() - t0 > time_budget:
            break
        pos = {c: i for i, c in enumerate(tour)}
        improved = False
        for i in range(P):
            a, b = tour[i], tour[(i + 1) % P]
            for c in nbrs[a]:
                j = pos[int(c)]
                if j == i or j == (i + 1) % P:
                    continue
                d_ = tour[(j + 1) % P]
                delta = D[a, c] + D[b, d_] - D[a, b] - D[c, d_]
                if delta < 0:
                    i1, j1 = (i, j) if i < j else (j, i)
                    tour[i1 + 1:j1 + 1] = tour[i1 + 1:j1 + 1][::-1]
                    pos = {cc: k for k, cc in enumerate(tour)}
                    improved = True
                    break
        if not improved:
            break
    m = np.zeros(g.E, np.int64)
    walk = []
    for k in range(P):
        ia, ib = tour[k], tour[(k + 1) % P]
        pe = PE[ia]; v = pois[ib]; a = pois[ia]
        seg = []
        while v != a:
            seg.append(v)
            e = int(pe[v]); m[e] += 1
            i, j = g.edges[e]; v = i if j == v else j
        walk.append(a); walk.extend(seg[::-1][:-1])
    while (m >= 3).any():
        m[m >= 3] -= 2
    if return_walk:
        return m.astype(np.int8), walk
    return m.astype(np.int8)


def tree_cost(g, adjT, nodes):
    """Exact long-run AoI of the Euler tour of a doubled tree (order independent):
    sum_{PoI v} sum_{components K of T-v} |K|(2|K|-1) / (2(n-1))."""
    n = len(nodes)
    if n <= 1:
        return 0.0
    root = next(iter(nodes))
    order = [root]; par = {root: -1}
    for v in order:
        for u in adjT[v]:
            if u != par[v]:
                par[u] = v; order.append(u)
    if len(order) != n:
        return float("inf")
    size = {}
    for v in reversed(order):
        size[v] = 1 + sum(size[u] for u in adjT[v] if u != par[v])
    tot = 0
    for v in order:
        if not g.is_poi[v]:
            continue
        rest = n - 1
        for u in adjT[v]:
            if u != par[v]:
                k = size[u]; tot += k * (2 * k - 1); rest -= k
        if rest > 0:
            tot += rest * (2 * rest - 1)
    return tot / (2.0 * (n - 1))


def balanced_tree_search(g, m_tree, rng, n_iter, deadline, t0=0.02, t1=1e-4):
    """AoI-balanced Steiner tree: SA over key-path exchanges (remove a tree edge, reconnect the
    two sides by a random shortest path through the region, prune non-PoI leaves), minimizing the
    exact doubled-tree AoI. Returns doubled-tree multiplicity vector."""
    adjT = {}
    for e in np.nonzero(m_tree)[0]:
        u, v = g.edges[e]
        adjT.setdefault(u, set()).add(v); adjT.setdefault(v, set()).add(u)
    nodes = set(adjT)

    def prune(adj, nds):
        leaves = [v for v in nds if len(adj[v]) <= 1 and not g.is_poi[v]]
        while leaves:
            v = leaves.pop()
            if v not in nds or g.is_poi[v] or len(adj[v]) > 1:
                continue
            for u in adj[v]:
                adj[u].discard(v)
                if len(adj[u]) <= 1 and not g.is_poi[u]:
                    leaves.append(u)
            del adj[v]; nds.discard(v)

    cur = tree_cost(g, adjT, nodes)
    best = (cur, {k: set(v) for k, v in adjT.items()})
    for it in range(n_iter):
        if time.time() > deadline:
            break
        T = t0 * (t1 / t0) ** (it / max(1, n_iter - 1))
        A = {k: set(v) for k, v in adjT.items()}
        N = set(nodes)
        tedges = [(u, v) for u in A for v in A[u] if u < v]
        u, v = tedges[int(rng.integers(len(tedges)))]
        A[u].discard(v); A[v].discard(u)
        side = {u}; st = [u]
        while st:
            x = st.pop()
            for y in A[x]:
                if y not in side:
                    side.add(y); st.append(y)
        other = N - side
        # random-tie BFS from side to other through any region node not in side
        par = {s: -1 for s in side}
        frontier = list(side); rng.shuffle(frontier)
        dq = deque(frontier); hit = -1
        while dq and hit < 0:
            x = dq.popleft()
            nb = g.adj[x][:]; rng.shuffle(nb)
            for y, _ in nb:
                if y in par:
                    continue
                par[y] = x
                if y in other:
                    hit = y; break
                dq.append(y)
        if hit < 0:
            continue
        y = hit
        while par[y] != -1:
            x = par[y]
            A.setdefault(x, set()).add(y); A.setdefault(y, set()).add(x)
            N.add(x); N.add(y); y = x
        prune(A, N)
        c = tree_cost(g, A, N)
        if c == float("inf"):
            continue
        d = (c - cur) / cur
        if d <= 0 or rng.random() < math.exp(-d / T):
            adjT, nodes, cur = A, N, c
            if c < best[0]:
                best = (c, {k: set(v) for k, v in A.items()})
    m = np.zeros(g.E, np.int8)
    for u, nb in best[1].items():
        for v in nb:
            m[g.eid[(u, v)]] = 2
    return m, best[0]


def degrees(g, m):
    d = np.zeros(g.V, np.int64)
    np.add.at(d, g.eu, m); np.add.at(d, g.ev, m)
    return d


def feasible(g, m, deg):
    if (deg[g.poi_ids] == 0).any():
        return False
    start = g.poi_ids[0]
    seen = np.zeros(g.V, bool); seen[start] = True
    stack = [start]
    while stack:
        v = stack.pop()
        for u, e in g.adj[v]:
            if m[e] > 0 and not seen[u]:
                seen[u] = True; stack.append(u)
    return bool(seen[deg > 0].all())


def euler_circuit(g, m, rng, start=None):
    adj = [[] for _ in range(g.V)]
    cid = 0
    for e in np.nonzero(m)[0]:
        u, v = g.edges[e]
        for _ in range(int(m[e])):
            adj[u].append((v, cid)); adj[v].append((u, cid)); cid += 1
    for lst in adj:
        if len(lst) > 1:
            rng.shuffle(lst)
    used = bytearray(cid)
    ptr = [0] * g.V
    s = g.poi_ids[0] if start is None else start
    stack = [s]; circ = []
    while stack:
        v = stack[-1]
        a = adj[v]; p = ptr[v]
        while p < len(a) and used[a[p][1]]:
            p += 1
        ptr[v] = p
        if p == len(a):
            circ.append(stack.pop())
        else:
            u, c = a[p]; used[c] = 1; stack.append(u)
    circ.pop()   # closed: drop repeated start
    return circ


def excursion_move(walk, v_positions, rng):
    """Permute / reverse closed sub-trails at a vertex visited k>=2 times (Kotzig-type)."""
    L = len(walk)
    pos = v_positions
    k = len(pos)
    i0 = pos[0]
    w = walk[i0:] + walk[:i0]
    rel = [p - i0 for p in pos]
    segs = [w[rel[j]:(rel[j + 1] if j + 1 < k else L)] for j in range(k)]
    op = rng.integers(3)
    if op == 0 and k >= 3:                       # swap two excursions
        a, b = rng.choice(k, 2, replace=False)
        segs[a], segs[b] = segs[b], segs[a]
    elif op == 1 or k == 2:                       # reverse one excursion
        a = int(rng.integers(k))
        s = segs[a]; segs[a] = [s[0]] + s[1:][::-1]
    else:                                         # reverse a contiguous block of excursions
        a = int(rng.integers(k)); b = int(rng.integers(a, k))
        block = [x for s in segs[a:b + 1] for x in s] + [segs[a][0]]
        rb = block[::-1][:-1]
        segs = segs[:a] + [rb] + segs[b + 1:]
    return [x for s in segs for x in s]


def walk_surgery(g, w, rng):
    """One transition-preserving cycle-space move on the closed walk w (list of node ids).
    Every move = adding a face boundary or a doubled edge in the cycle space while keeping all
    other transitions; or a Kotzig excursion move. Returns new list or None."""
    L = len(w)
    if L < 3:
        return None
    r = rng.random()
    t = int(rng.integers(L))
    a, b, c = w[t - 1], w[t], w[(t + 1) % L]
    C = g.coords
    if r < 0.30:                                   # corner flip (length-neutral face toggle)
        (ax, ay), (bx, by), (cx, cy) = C[a], C[b], C[c]
        if ax == cx or ay == cy:
            return None
        d = g.id.get((ax + cx - bx, ay + cy - by))
        if d is None:
            return None
        w2 = w[:]; w2[t] = d
        return w2
    if r < 0.45:                                   # spur removal a->b->a  =>  a
        if a != c or L <= 3:
            return None
        w2 = w[:]
        if t + 1 < L:
            del w2[t:t + 2]
        else:
            del w2[t]; del w2[0]
        return w2
    if r < 0.60:                                   # spur insertion b -> x -> b (+2)
        nb = g.adj[b]
        x = nb[int(rng.integers(len(nb)))][0]
        return w[:t + 1] + [x, b] + w[t + 1:]
    if r < 0.70:                                   # face detour on step b->c (+2)
        (bx, by), (cx, cy) = C[b], C[c]
        dx, dy = cx - bx, cy - by
        s = 1 if rng.random() < 0.5 else -1
        ox, oy = (-dy * s, dx * s)
        x = g.id.get((bx + ox, by + oy)); y = g.id.get((cx + ox, cy + oy))
        if x is None or y is None:
            return None
        return w[:t + 1] + [x, y] + w[t + 1:]
    if r < 0.80:                                   # face shortcut a->b->c->d with a~d  (-2)
        if L < 6:
            return None
        d = w[(t + 2) % L]
        (ax, ay), (dx_, dy_) = C[a], C[d]
        if abs(ax - dx_) + abs(ay - dy_) != 1:
            return None
        if t + 2 < L:
            return w[:t] + w[t + 2:]
        return None
    v = b                                          # Kotzig excursion move
    pos = [i for i, x in enumerate(w) if x == v]
    if len(pos) < 2:
        return None
    return excursion_move(w, pos, rng)


def walk_sa(g, w, c, rng, n_iter, t0, t1, deadline, stats):
    best_w, best_c = w, c
    for it in range(n_iter):
        if time.time() > deadline:
            break
        T = t0 * (t1 / t0) ** (it / max(1, n_iter - 1))
        w2 = walk_surgery(g, w, rng)
        if w2 is None:
            continue
        c2 = longrun_cost(w2, g.is_poi)
        stats["walk_eval"] += 1
        if c2 == float("inf"):
            continue
        d = (c2 - c) / c
        if d <= 0 or rng.random() < math.exp(-d / T):
            w, c = w2, c2; stats["walk_acc"] += 1
            if c < best_c:
                best_w, best_c = w, c
    return best_w, best_c


def run_cekt(g, seed=0, n_sa=4000, n_ex=3000, k_circ=2, t0=0.03, t1=3e-4, p_up=0.15,
             time_cap=600.0, log_every=0, init_mode="both", n_walk=0, wt0=0.01, wt1=1e-4,
             n_tours=1, n_starts=1, n_bts=0, bts_frac=0.3):
    rng = np.random.default_rng(seed)
    t_start = time.time()
    m2 = steiner_tree(g, rng)

    def eval_m(mm, k):
        best = None
        for _ in range(k):
            w = euler_circuit(g, mm, rng)
            c = longrun_cost(w, g.is_poi)
            if best is None or c < best[0]:
                best = (c, w)
        return best

    inits = [("doubled_tree", m2)]
    if init_mode in ("both", "all", "tjoin"):
        mt = eulerize_tjoin(g, (m2 > 0).astype(np.int8), rng)
        if feasible(g, mt, degrees(g, mt)):
            inits.append(("tjoin", mt))
    init_walks = {}
    if init_mode in ("both", "all", "tour"):
        mo, tw = tour_multigraph(g, rng, return_walk=True)
        if feasible(g, mo, degrees(g, mo)):
            inits.append(("tour", mo))
        init_walks["tour"] = (longrun_cost(tw, g.is_poi), tw)
        for r in range(1, n_tours):
            _, tw2 = tour_multigraph(g, rng, return_walk=True)
            init_walks[f"tour{r}"] = (longrun_cost(tw2, g.is_poi), tw2)
        # back-and-forth variants: open each tour at its longest PoI-to-PoI leg
        for key in [k for k in init_walks if k.startswith("tour")]:
            tw_ = init_walks[key][1]
            pp = [i for i, v in enumerate(tw_) if g.is_poi[v]]
            gaps = [((pp[(j + 1) % len(pp)] - pp[j]) % len(tw_)) for j in range(len(pp))]
            j = int(np.argmax(gaps))
            st = pp[(j + 1) % len(pp)]
            rot = tw_[st:] + tw_[:st]
            path = rot[:len(rot) - gaps[j] + 1]
            if len(path) >= 2:
                bf = path + path[-2:0:-1]
                init_walks["bf_" + key] = (longrun_cost(bf, g.is_poi), bf)
    if n_bts > 0:
        mb, cb = balanced_tree_search(g, m2, rng, n_bts, time.time() + bts_frac * time_cap)
        if feasible(g, mb, degrees(g, mb)):
            inits.append(("balanced_tree", mb))
            wb = euler_circuit(g, mb, rng)
            init_walks["balanced_tree"] = (longrun_cost(wb, g.is_poi), wb)
    scored = []
    for name, mm in inits:
        assert feasible(g, mm, degrees(g, mm)) and (degrees(g, mm) % 2 == 0).all()
        c, w = eval_m(mm, 4)
        scored.append((c, name, mm, w))
    scored.sort(key=lambda x: x[0])
    if init_mode == "tree":
        scored = [s for s in scored if s[1] == "doubled_tree"]
    cur_c, init_name, m, cur_w = scored[0]
    deg = degrees(g, m)
    init_c = cur_c
    best_c, best_w, best_m = cur_c, cur_w, m.copy()
    stats = {"sa_eval": 0, "sa_acc": 0, "sa_infeasible": 0, "ex_eval": 0, "ex_acc": 0}
    nf = len(g.faces)
    for it in range(n_sa):
        if time.time() - t_start > 0.8 * time_cap:
            break
        T = t0 * (t1 / t0) ** (it / max(1, n_sa - 1))
        mm = m.copy()
        r = rng.random()
        if r < 0.7 and nf:
            for _ in range(30):
                f = g.faces[int(rng.integers(nf))]
                if m[f].sum() > 0:
                    break
            for e in f:
                if mm[e] == 0:
                    mm[e] = 1
                elif mm[e] == 2:
                    mm[e] = 1
                else:
                    mm[e] = 2 if rng.random() < p_up else 0
        elif r < 0.85:
            act = np.nonzero(deg > 0)[0]
            v = int(act[int(rng.integers(act.size))])
            cand = [e for u, e in g.adj[v] if m[e] == 0]
            if not cand:
                continue
            mm[cand[int(rng.integers(len(cand)))]] = 2
        else:
            d2 = np.nonzero(m == 2)[0]
            if d2.size == 0:
                continue
            mm[int(d2[int(rng.integers(d2.size))])] = 0
        dd = degrees(g, mm)
        if not feasible(g, mm, dd):
            stats["sa_infeasible"] += 1
            continue
        c, w = eval_m(mm, k_circ)
        stats["sa_eval"] += 1
        d = (c - cur_c) / cur_c
        if d <= 0 or rng.random() < math.exp(-d / T):
            m, deg, cur_c, cur_w = mm, dd, c, w
            stats["sa_acc"] += 1
            if c < best_c:
                best_c, best_w, best_m = c, w, mm.copy()
    sa_c = best_c
    w = list(best_w)
    c = best_c
    stats["walk_eval"] = stats["walk_acc"] = 0
    if n_walk > 0:
        # transition-preserving walk surgery from the best few distinct starting walks
        cands = [(c, w)]
        for key, val in init_walks.items():
            cands.append(val)
        cands.sort(key=lambda x: x[0])
        cands = cands[:n_starts]
        res = []
        t_left = t_start + 0.95 * time_cap - time.time()
        for i, (c0, w0) in enumerate(cands):
            dl = time.time() + t_left / len(cands)
            res.append(walk_sa(g, list(w0), c0, rng, n_walk // len(cands), wt0, wt1, dl, stats)[::-1])
        res.sort(key=lambda x: x[0])
        c, w = res[0][0], list(res[0][1])
    walk_c = c
    for it in range(n_ex):
        if time.time() - t_start > time_cap:
            break
        L = len(w)
        v = w[int(rng.integers(L))]
        pos = [i for i, x in enumerate(w) if x == v]
        if len(pos) < 2:
            continue
        w2 = excursion_move(w, pos, rng)
        c2 = longrun_cost(w2, g.is_poi)
        stats["ex_eval"] += 1
        if c2 < c:
            w, c = w2, c2; stats["ex_acc"] += 1
    ic = {s[1]: s[0] for s in scored}
    for key, val in init_walks.items():
        ic["walk_" + key] = val[0]
    stats.update({"init_name": init_name, "init_costs": ic, "walk_cost": walk_c,
                  "init_cost": init_c, "sa_cost": sa_c, "final_cost": c, "L": len(w),
                  "wall": time.time() - t_start, "m_ones": int((best_m == 1).sum()),
                  "m_twos": int((best_m == 2).sum())})
    return w, c, stats

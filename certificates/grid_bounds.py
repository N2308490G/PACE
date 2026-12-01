"""Structural AoI certificates for four-neighbor unit-move patrols.

The numerical routines come from the archived VFC and LVFC dual implementations.
A connected strict graph permits motion only between PoIs. A full square grid
also permits non-PoI transit cells. LVFC is evaluated only on strict graphs
with at least four PoIs. The dual certificate uses floating-point arithmetic
with the original 1e-9 relative adjustment; it is not an interval enclosure.
"""
import argparse
from collections import defaultdict
import json
import math
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar


SAFETY = 1e-9


def vfc(pts, region):
    S_ = {tuple(p) for p in pts}
    s = n0 = n1 = 0
    for (x, y) in S_:
        nb = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        if region is not None:
            nb = [q for q in nb if 0 <= q[0] < region and 0 <= q[1] < region]
        if not any(q in S_ for q in nb):
            s += 1
        elif (x + y) % 2 == 0:
            n0 += 1
        else:
            n1 += 1
    P = len(S_)
    return (s + math.sqrt(n0 * n0 + n1 * n1)) ** 2 - P / 2.0, {"s": s, "n0": n0, "n1": n1}


def structure(pts):
    P = len(pts); idx = {tuple(p): i for i, p in enumerate(pts)}
    nb = [[idx[q] for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if q in idx] for (x, y) in map(tuple, pts)]
    col = [(x + y) % 2 for (x, y) in map(tuple, pts)]
    leaves = defaultdict(list)
    if P >= 4:                                   # same rule as analyze_leafvfc.py (P <= 3 handled by LB1/VFC)
        for v in range(P):
            if len(nb[v]) == 1:
                leaves[nb[v][0]].append(v)
    inleaf = {v for vs in leaves.values() for v in vs}
    plain = [p for p in range(P) if p not in leaves and p not in inleaf]
    groups = [(col[u], col[leaves[u][0]], len(leaves[u])) for u in sorted(leaves)]
    for u in leaves:
        assert all(col[v] != col[u] for v in leaves[u])
    return P, col, plain, groups


def plain_min(lam):
    """min_{0<f<=1/2} (1/f-1)/2 + lam f (closed form)."""
    if lam > 2.0:
        return math.sqrt(2.0 * lam) - 0.5
    return 0.5 + 0.5 * lam


def phi(F, lu, lv, ml):
    """Group value for fixed total leaf frequency F (vectorised over F), with f_u minimised in closed form and the leaves
    split equally (optimal for fixed F by convexity)."""
    F = np.asarray(F, dtype=float)
    S = 1.0 - 2.0 * F
    mmax = 0.5 - F
    if lu > 0:
        m = np.minimum(S / math.sqrt(2.0 * lu), mmax)
    else:
        m = mmax.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        tu = np.where(m > 0, S * S / (2.0 * np.where(m > 0, m, 1.0)), 0.0) + lu * (F + np.maximum(m, 0.0))
    leaf = (ml * ml / F - ml) / 2.0 + lv * F
    return F - S / 2.0 + tu + leaf


def phi_min_rig(lu, lv, ml):
    """Secant-envelope lower bound on the convex group minimum, evaluated in floating point."""
    r = minimize_scalar(lambda F: float(phi(F, lu, lv, ml)), bounds=(1e-12, 0.5), method="bounded",
                        options={"xatol": 1e-13})
    Fs = r.x
    g = np.unique(np.concatenate([np.geomspace(1e-12, 0.5, 400), np.linspace(1e-9, 0.5, 400),
                                  np.clip(Fs + np.linspace(-1, 1, 801) * max(1e-6, 0.05 * Fs), 1e-12, 0.5)]))
    v = phi(g, lu, lv, ml)
    best = np.inf
    n = len(g)
    # (0, g0]: the secant through (g0,g1) extended to the left lies below phi
    s0 = (v[1] - v[0]) / (g[1] - g[0])
    best = min(best, v[0] if s0 <= 0 else v[0] - s0 * g[0])
    for i in range(n - 1):
        cands = []
        lines = []
        if i >= 1:   # left secant (g[i-1], g[i]) extended right: valid on [g[i], inf)
            sa = (v[i] - v[i - 1]) / (g[i] - g[i - 1]); lines.append((sa, v[i] - sa * g[i]))
        if i + 2 < n:  # right secant (g[i+1], g[i+2]) extended left: valid on (-inf, g[i+1]]
            sb = (v[i + 2] - v[i + 1]) / (g[i + 2] - g[i + 1]); lines.append((sb, v[i + 1] - sb * g[i + 1]))
        a, b = g[i], g[i + 1]
        if not lines:
            cands.append(min(v[i], v[i + 1]))
        else:
            pts = [a, b]
            if len(lines) == 2 and lines[0][0] != lines[1][0]:
                x = (lines[1][1] - lines[0][1]) / (lines[0][0] - lines[1][0])
                if a < x < b:
                    pts.append(x)
            cands.append(min(max(s * x + c for s, c in lines) for x in pts))
        best = min(best, cands[0])
    return best, float(r.fun), float(Fs)


def dual_value(lams, P, col, plain, groups, rigorous):
    l0, l1 = lams
    val = -(l0 + l1) / 2.0
    for p in plain:
        val += plain_min(l0 if col[p] == 0 else l1)
    for cu, cv, ml in groups:
        lu = l0 if cu == 0 else l1; lv = l0 if cv == 0 else l1
        if rigorous:
            val += phi_min_rig(lu, lv, ml)[0]
        else:
            val += minimize_scalar(lambda F: float(phi(F, lu, lv, ml)), bounds=(1e-12, 0.5), method="bounded",
                                   options={"xatol": 1e-12}).fun
    return val


def lvfc_dual(pts):
    P, col, plain, groups = structure(pts)
    n0 = sum(1 for c in col if c == 0); n1 = P - n0
    x0 = np.log([2.0 * n0 * n0, 2.0 * n1 * n1])
    f = lambda z: -dual_value(np.exp(z), P, col, plain, groups, rigorous=False)
    res = minimize(f, x0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 4000})
    lam = np.exp(res.x)
    D = dual_value(lam, P, col, plain, groups, rigorous=True)
    D_safe = D - SAFETY * abs(D)
    # consistency: with groups removed the same machinery must reproduce VFC = n0^2 + n1^2 - P/2 exactly
    vf_chk = dual_value(np.array([2.0 * n0 * n0, 2.0 * n1 * n1]), P, col, list(range(P)), [], rigorous=True)
    return D_safe, {"lam0": float(lam[0]), "lam1": float(lam[1]), "dual_raw": float(D), "n_groups": len(groups),
                    "n_leaves": int(sum(g[2] for g in groups)), "vfc_by_dual": float(vf_chk),
                    "vfc_closed": float(n0 * n0 + n1 * n1 - P / 2.0)}


def compute_certificates(pois, region_side=None):
    """Compute VFC and, when applicable, the leaf-refined dual certificate.

    pois contains distinct integer (x, y) coordinates. With region_side=None,
    the allowed graph is induced by those coordinates. A positive square grid
    of side at least two allows transit through any grid cell.
    """
    if region_side is not None:
        if isinstance(region_side, bool) or not isinstance(region_side, Integral) or region_side < 2:
            raise ValueError("region_side must be null (strict graph) or an integer of at least 2")

    points = []
    for point in pois:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("each PoI must be an integer coordinate pair")
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in point):
            raise ValueError("each PoI must be an integer coordinate pair")
        x, y = map(int, point)
        if region_side is not None and not (0 <= x < region_side and 0 <= y < region_side):
            raise ValueError("a PoI lies outside the square grid")
        points.append((x, y))

    occupied = set(points)
    if not occupied or len(occupied) != len(points):
        raise ValueError("provide at least one PoI, with no duplicate coordinates")
    if region_side is None:
        if len(points) < 2:
            raise ValueError("a strict no-hover patrol needs at least two adjacent PoIs")
        seen = {points[0]}
        pending = [points[0]]
        while pending:
            x, y = pending.pop()
            for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if neighbor in occupied and neighbor not in seen:
                    seen.add(neighbor)
                    pending.append(neighbor)
        if len(seen) != len(occupied):
            raise ValueError("the strict PoI graph must be connected by unit moves")

    frequency_bound, counts = vfc(points, region_side)
    leaf_bound = None
    if region_side is None and len(points) >= 4:
        leaf_bound, _ = lvfc_dual(points)
        if not math.isfinite(leaf_bound):
            raise ArithmeticError("the LVFC solver did not produce a finite dual value")
    return {
        "pois": len(points),
        "s": counts["s"],
        "n0": counts["n0"],
        "n1": counts["n1"],
        "vfc": frequency_bound,
        "lvfc_dual": leaf_bound,
        "structural_lower_bound": frequency_bound if leaf_bound is None else max(frequency_bound, leaf_bound),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate the structural AoI lower bounds of a grid patrol.")
    parser.add_argument("instance", type=Path, help='JSON object with "pois" and an optional "region_side"')
    args = parser.parse_args()
    try:
        instance = json.loads(args.instance.read_text(encoding="utf-8"))
        if not isinstance(instance, dict) or not isinstance(instance.get("pois"), list):
            raise ValueError('the input must be an object with a "pois" array')
        if set(instance) - {"pois", "region_side"}:
            # run_pace.py embeds the input grid in its result alongside the walk and costs.
            if instance.get("algorithm") not in ("PACE", "PACE-D v1.1") or not {"walk", "region_side"} <= instance.keys():
                raise ValueError('expected a PACE result or an instance with "pois" and optional "region_side"')
        result = compute_certificates(instance["pois"], instance.get("region_side"))
    except (OSError, ValueError, ArithmeticError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

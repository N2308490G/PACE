"""PROTOCOL_v2 evaluation job: candidate C3E = C3 (C2 anchor ILS -> C1 surgery, + C1_final start)
followed by an EWR chain. Instance seeds:
  dev2    : base 8_000_000 (development checks only)
  v2val   : base 7_000_000 (v2 validation, used once for the frozen candidate)
  holdout : PROTOCOL_v1 holdout seeds via instances.make_instance('holdout', ...) (v2 holdout)
Generators are the documented ones (instances.gen_connected_saw / gen_disconnected)."""
import hashlib, json, time
from tonpp import instances as I
from tonpp.cekt import GridGraph
from tonpp.metrics import longrun_cost, longrun_by_simulation, validate_walk, finite_horizon_cost
from job_eval import permitted_nodes
import job_c5

BASE = {"dev2": 8_000_000, "v2val": 7_000_000}
SUITE_IDX = {"C8": 0, "C9": 1, "D10a": 2, "D10b": 3, "D11": 4}


def make(split, suite, P, k):
    if split == "holdout":
        return I.make_instance("holdout", suite, P, k)
    kind, side, Ps, _ = I.SUITES[suite]
    seed = BASE[split] + 100_000 * SUITE_IDX[suite] + 1000 * Ps.index(P) + k
    if kind == "connected":
        pts, sub = I.gen_connected_saw(P, seed); region = None
    else:
        pts = I.gen_disconnected(side, P, seed); sub = 0; region = side
    return {"split": split, "suite": suite, "P": P, "k": k, "seed": seed, "regen": sub, "pois": pts,
            "region_side": region, "kind": kind,
            "inst_hash": hashlib.sha256(json.dumps(sorted(pts)).encode()).hexdigest()[:16]}


def plan_on_graph(g, full_grid, p):
    """Run the archived PACE stages on an already constructed graph."""
    t0 = time.time()
    c3, w = job_c5.plan_c3(g, full_grid, p)
    t1 = time.time()
    stages = []; c = c3
    for W in p.get("W_list", [6, 8, 10]):
        w, c, log = job_c5.ewr(g, list(w), W, p.get("ewr_cap", 60))
        stages.append({"W": W, "cost": c, "log": log})
    return w, c, c3, stages, t1 - t0


def run(a):
    p = a["params"]
    inst = make(a["split"], a["suite"], a["P"], a["k"])
    allowed = permitted_nodes(inst)
    g = GridGraph(allowed, inst["pois"])
    t0 = time.time()
    w, c, c3, stages, c3_seconds = plan_on_graph(g, inst["region_side"] is not None, p)
    ok, msg = validate_walk(w, g.coords, set(allowed), inst["pois"])
    c_np = longrun_cost(w, g.is_poi); c_sim = longrun_by_simulation(w, g.poi_ids, periods=2)
    den = I.denominator(inst)
    return {"inst": {k: inst[k] for k in ("split", "suite", "P", "k", "seed", "regen", "inst_hash", "region_side")},
            "algo": "C3E", "valid": ok, "valid_msg": msg, "cost_longrun": c_np, "cost_c3_stage": c3,
            "evaluator_agree": abs(c_np - c_sim) <= 1e-6 * max(1.0, c_np) and abs(c_np - c) <= 1e-6 * max(1.0, c_np),
            "cost_T10000_A0zero": finite_horizon_cost(w, g.poi_ids, T=10000), "denominator": den,
            "ratio": c_np / den["value"], "ratio_T10000": finite_horizon_cost(w, g.poi_ids, T=10000) / den["value"],
            "stages": stages, "plan_seconds": time.time() - t0, "c3_seconds": c3_seconds, "walk_len": len(w),
            "planner_stats": {"init_cost": c3, "sa_cost": c_np}}

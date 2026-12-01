"""Plan and verify a periodic patrol on a fresh instance of a paper suite."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

# The archived modules use top-level imports under src/.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from job_eval import permitted_nodes
from job_v2 import plan_on_graph
from tonpp import instances
from tonpp.cekt import GridGraph
from tonpp.metrics import finite_horizon_cost, longrun_by_simulation, longrun_cost, validate_walk


def read_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("pace", "pace-d"), default="pace")
    parser.add_argument("--profile", choices=("demo", "paper"), default="demo",
                        help="short demonstration or full archived search settings")
    parser.add_argument("--suite", choices=tuple(instances.SUITES), default="C9")
    parser.add_argument("--points", type=int, help="number of PoIs (default: smallest size of this suite)")
    parser.add_argument("--seed", type=int, default=2026,
                        help="instance seed; the paper planner's own seed stays at zero")
    parser.add_argument("--deadline", type=float, help="planning budget in seconds for PACE-D (default: 600)")
    args = parser.parse_args()
    sizes = instances.SUITES[args.suite][2]
    if args.points is None:
        args.points = sizes[0]
    if args.points not in sizes:
        parser.error(f"--points for {args.suite} must be one of {', '.join(map(str, sizes))}")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.algorithm == "pace-d" and not hasattr(os, "fork"):
        parser.error("PACE-D requires POSIX fork and process groups")
    if args.deadline is not None:
        if args.algorithm != "pace-d":
            parser.error("--deadline is a PACE-D setting")
        if not math.isfinite(args.deadline) or args.deadline <= 0:
            parser.error("--deadline must be finite and positive")
    if not os.access(ROOT / "tools" / "ewr", os.X_OK):
        parser.error("build the exact window recombination helper with 'make' first")
    return args


def run(args):
    with (ROOT / "frozen" / "C3E_params.json").open() as stream:
        params = json.load(stream)
    if args.profile == "demo":
        params.update(c2_evals=300, c2_cap=3, n_walk=100, surg_cap=2, ewr_cap=1)
        params["c1_params"].update(n_sa=50, n_ex=40, n_walk=120, n_bts=50, time_cap=3)

    start = time.time()
    kind, side, _, _ = instances.SUITES[args.suite]
    if kind == "connected":
        pois, _ = instances.gen_connected_saw(args.points, args.seed)
    else:
        pois = instances.gen_disconnected(side, args.points, args.seed)
    allowed = permitted_nodes({"pois": pois, "region_side": side})
    graph = GridGraph(allowed, pois)
    if args.algorithm == "pace":
        walk, reported_cost, construction_cost, stages, _ = plan_on_graph(graph, side is not None, params)
        details = {"construction_cost": construction_cost,
                   "window_costs": [{"window": s["W"], "cost": s["cost"]} for s in stages]}
    else:
        from job_c3ed_v11 import plan_with_deadline

        budget = args.deadline if args.deadline is not None else 600.0
        best, checkpoints, reason, _ = plan_with_deadline(graph, side is not None, params, start, budget)
        if reason not in {"completed", "killed_at_deadline"}:
            raise RuntimeError(f"PACE-D worker stopped unexpectedly: {reason}")
        reported_cost, walk, stage = best
        details = {"deadline_s": budget, "chosen_stage": stage, "end_reason": reason,
                   "checkpoints": [{"stage": name, "elapsed_s": sec, "cost": cost}
                                   for name, sec, cost in checkpoints]}

    valid, message = validate_walk(walk, graph.coords, set(allowed), pois)
    if not valid:
        raise RuntimeError(f"Invalid periodic walk: {message}")
    cost = longrun_cost(walk, graph.is_poi)
    simulated = longrun_by_simulation(walk, graph.poi_ids, periods=2)
    if not all(math.isclose(cost, c, rel_tol=1e-6, abs_tol=1e-6) for c in (reported_cost, simulated)):
        raise RuntimeError(f"Inconsistent cyclic costs: exact={cost}, simulation={simulated}, planner={reported_cost}")
    finite_cost = finite_horizon_cost(walk, graph.poi_ids, T=10000)
    return {
        "algorithm": "PACE" if args.algorithm == "pace" else "PACE-D v1.1",
        "profile": args.profile, "suite": args.suite, "points": args.points, "region_side": side,
        "instance_seed": args.seed, "planner_seed": params["seed"],
        "pois": pois, "walk": [graph.coords[v] for v in walk], "walk_length": len(walk),
        "valid": valid, "cost_longrun": cost, "cost_T10000_A0zero": finite_cost,
        "evaluator_agree": True, "elapsed_s": time.time() - start, **details,
    }


if __name__ == "__main__":
    print(json.dumps(run(read_arguments()), indent=2, allow_nan=False))

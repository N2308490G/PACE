"""PACE-D v1.1 (archival C3E-D): retain a feasible doubled-tree fallback
and stream improving plans from a worker in its own process group. The parent
reserves max(1 s, 3% of the budget) for finalization. The worker additionally
reserves max(1 s, 4%) to report completed stages. Setup and finalization
can extend beyond the nominal budget. This planner uses POSIX fork."""
import os, signal, time
import multiprocessing as mp
import numpy as np
import job_c5
import job_study as S
from tonpp import instances as I
from tonpp.cekt import GridGraph, run_cekt, walk_sa, steiner_tree, euler_circuit
from tonpp.metrics import longrun_cost, longrun_by_simulation, validate_walk, finite_horizon_cost

VERSION = "C3E-D v1.1 (2026-11-18)"


def _child(g, full, p, d_plan, conn, margin):
    os.setpgrp()                                    # own process group: the parent can kill it with any subprocess
    rem = lambda: d_plan - margin - time.time()     # v1.1: stages must report before the kill
    seed = p.get("seed", 0)
    t = time.time
    w, c, _ = S.run_variant(g, full, seed, time_cap=min(p.get("c2_cap", 150), rem()), max_evals=p.get("c2_evals", 400000),
                            stall=p.get("stall", 4000), n_starts=p.get("c2_starts", 3),
                            objective="aoi", collect=True, revisits=True)
    conn.send(("c2", t(), c, list(w)))
    w3, c3 = walk_sa(g, list(w), c, np.random.default_rng(seed + 17), p.get("n_walk", 60000), p.get("wt0", 0.002),
                     p.get("wt1", 1e-5), time.time() + min(p.get("surg_cap", 60), rem()), {"walk_eval": 0, "walk_acc": 0})
    conn.send(("surgery", t(), c3, list(w3)))
    c1p = dict(p.get("c1_params", {})); c1p["seed"] = seed
    c1p["time_cap"] = min(c1p.get("time_cap", 600.0), rem())
    w1, c1, _ = run_cekt(g, **c1p)
    conn.send(("c1", t(), c1, list(w1)))
    cb, wb = min([(c, w), (c3, w3), (c1, w1)], key=lambda x: x[0])     # identical tie-breaking to job_c5.plan_c3
    conn.send(("c3", t(), cb, list(wb)))
    for W in p.get("W_list", [6, 8, 10]):
        tmax = min(p.get("ewr_cap", 60), rem() - 0.5)
        if tmax <= 0:
            break
        wb, cb, _ = job_c5.ewr(g, list(wb), W, tmax)
        conn.send((f"ewr{W}", t(), cb, list(wb)))
    conn.send(("done", t(), None, None))
    conn.close()


def plan_with_deadline(g, full, p, t_start, B):
    r_final = max(1.0, 0.03 * B)
    d_plan = t_start + B - r_final
    seed = p.get("seed", 0)
    rng = np.random.default_rng(seed)
    m2 = steiner_tree(g, rng)
    w0 = euler_circuit(g, m2, rng)
    best = (longrun_cost(w0, g.is_poi), list(w0), "fallback_doubled_tree")
    cps = [("fallback_doubled_tree", time.time() - t_start, best[0])]
    ctx = mp.get_context("fork")
    rd, wr = ctx.Pipe(duplex=False)
    ch = ctx.Process(target=_child, args=(g, full, p, d_plan, wr, max(1.0, 0.04 * B)), daemon=False)
    ch.start(); wr.close()
    reason = "killed_at_deadline"
    while True:
        left = d_plan - time.time()
        if left <= 0:
            break
        try:
            ready = rd.poll(min(left, 1.0))
        except (EOFError, OSError):
            reason = "child_pipe_closed"; break
        if not ready:
            if not ch.is_alive() and not rd.poll(0):
                reason = "child_exited"; break
            continue
        try:
            stage, ts, c, w = rd.recv()
        except (EOFError, OSError):
            reason = "child_pipe_closed"; break
        if stage == "done":
            reason = "completed"; break
        cps.append((stage, ts - t_start, c))
        # best-so-far = min over the fallback and every checkpoint; on ties C3E's own pipeline output (c3 / ewr*) wins,
        # so a completed run returns exactly C3E's walk unless the fallback is strictly better (then C3E-D <= C3E).
        if (stage == "c3" or stage.startswith("ewr")) and c <= best[0]:
            best = (c, w, stage)
        elif c < best[0]:
            best = (c, w, stage)
    rd.close()
    if reason == "completed":
        # After its final checkpoint the worker only closes the pipe and exits.
        ch.join(timeout=5)
    if ch.is_alive():
        try:
            os.killpg(ch.pid, signal.SIGKILL)
        except ProcessLookupError:
            # The worker may not have established its process group yet.
            ch.kill()
    ch.join(timeout=5)
    if ch.is_alive():
        raise RuntimeError("Deadline worker did not exit after cancellation")
    return best, cps, reason, d_plan


def run(a):
    t_start = time.time()
    p = a["params"]
    B = float(p.get("deadline_s", 600.0))
    inst = S.make_inst(a); allowed = S.permitted(inst)
    g = GridGraph(allowed, inst["pois"])
    (c_rep, w, stage), cps, reason, d_plan = plan_with_deadline(g, inst["region_side"] is not None, p, t_start, B)
    t_plan_end = time.time()
    ok, msg = validate_walk(w, g.coords, set(allowed), inst["pois"])
    c_np = longrun_cost(w, g.is_poi); c_sim = longrun_by_simulation(w, g.poi_ids, periods=2)
    cT = finite_horizon_cost(w, g.poi_ids, T=10000)
    den = I.denominator({"suite": inst["suite"], "P": inst["P"], "pois": inst["pois"]})
    wall = time.time() - t_start
    return {"inst": {k: inst[k] for k in ("split", "suite", "P", "P_nominal", "k", "seed", "generator", "inst_hash")},
            "algo": "C3E-D v1.1", "version": VERSION, "deadline_s": B, "valid": ok, "valid_msg": msg,
            "cost_longrun": c_np, "cost_reported": c_rep,
            "evaluator_agree": abs(c_np - c_sim) <= 1e-6 * max(1.0, c_np) and abs(c_np - c_rep) <= 1e-6 * max(1.0, c_np),
            "cost_T10000_A0zero": cT, "denominator": den, "ratio": c_np / den["value"],
            "chosen_stage": stage, "end_reason": reason, "checkpoints": cps,
            "plan_seconds": t_plan_end - t_start, "wall_total_s": wall, "overrun_s": wall - B,
            "d_plan_rel": d_plan - t_start, "walk_len": len(w)}

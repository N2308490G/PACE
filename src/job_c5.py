"""Complementary walk construction and exact window recombination for PACE."""
import os, subprocess, time
import numpy as np
import job_study as S
from tonpp.cekt import run_cekt, walk_sa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def plan_c3(g, full, p):
    seed = p.get("seed", 0)
    w, c, _ = S.run_variant(g, full, seed, time_cap=p.get("c2_cap", 150), max_evals=p.get("c2_evals", 400000),
                            stall=p.get("stall", 4000), n_starts=p.get("c2_starts", 3),
                            objective="aoi", collect=True, revisits=True)
    w3, c3 = walk_sa(g, list(w), c, np.random.default_rng(seed + 17), p.get("n_walk", 60000), p.get("wt0", 0.002),
                     p.get("wt1", 1e-5), time.time() + p.get("surg_cap", 60), {"walk_eval": 0, "walk_acc": 0})
    c1p = dict(p.get("c1_params", {})); c1p["seed"] = seed
    w1, c1, _ = run_cekt(g, **c1p)
    return min([(c, w), (c3, w3), (c1, w1)], key=lambda x: x[0])


def ewr(g, walk, W, tmax):
    s = [str(g.V)] + [f"{len(g.adj[v])} " + " ".join(str(u) for u, _ in g.adj[v]) for v in range(g.V)]
    s.append(" ".join("1" if x else "0" for x in g.is_poi))
    s.append(str(len(walk))); s.append(" ".join(map(str, walk))); s.append(f"{W} {tmax}")
    binary = os.path.join(ROOT, "tools", "ewr")
    if not os.access(binary, os.X_OK):
        raise FileNotFoundError("Build the exact window recombination helper with 'make' from the repository root.")
    r = subprocess.run([binary], input="\n".join(s) + "\n", text=True,
                       capture_output=True, timeout=tmax + 120)
    if r.returncode:
        raise RuntimeError(f"EWR exited with status {r.returncode}: {r.stderr.strip()}")
    out = r.stdout.split("\n")
    return [int(x) for x in out[1].split()], float(out[0].split()[0]), r.stderr.strip()

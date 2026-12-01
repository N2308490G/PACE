"""Recalculate the primary holdout comparisons from the adjacent run records."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
# Each tuple gives the protocol's sizes, runs per size, and published comparisons.
SUITES = {
    "C8": ((50, 100, 200, 300, 400), 20, ("AA", "TSA", "HPA-S")),
    "C9": ((10, 20, 30, 50), 20, ("TSA", "HPA-S", "BestDRL")),
    "D10a": ((10, 50, 100, 200, 500), 50, ("D-TSA-MST", "D-HPA-MST")),
}


def read_csv(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_runs():
    expected = {(s, p, k) for s, (sizes, count, _) in SUITES.items()
                for p in sizes for k in range(count)}
    runs = {}
    for row in read_csv("primary_holdout.csv"):
        suite, p, k = row["suite"], int(row["P"]), int(row["k"])
        key = (suite, p, k)
        if key in runs or row["job_id"] != f"c3e_v2holdout__holdout__{suite}_P{p}_k{k}":
            raise ValueError(f"Duplicate or inconsistent run ID: {row['job_id']}")
        if row["valid"] != "true" or row["evaluator_agree"] != "true":
            raise ValueError(f"Walk or evaluator check failed: {row['job_id']}")
        cost, denominator, ratio = (float(row[f]) for f in ("cost_longrun", "denominator_value", "ratio"))
        if not all(math.isfinite(x) and x > 0 for x in (cost, denominator, ratio)):
            raise ValueError(f"Invalid cost or normalization: {row['job_id']}")
        if not math.isclose(cost / denominator, ratio, rel_tol=1e-12):
            raise ValueError(f"Normalized cost disagrees with the stored ratio: {row['job_id']}")
        runs[key] = row
    if runs.keys() != expected:
        raise ValueError("Holdout instance IDs differ from the protocol's suite, size or index ranges")
    return runs


def check_detailed_logs(runs):
    for suite in ("C9", "D10a"):
        seen = set()
        with (ROOT / f"holdout_{suite}_P10.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                job = json.loads(line)
                result = job["result"]
                inst = result["inst"]
                k = inst["k"]
                row = runs[suite, 10, k]
                if k in seen or (inst["split"], inst["suite"], inst["P"]) != ("holdout", suite, 10):
                    raise ValueError(f"Unexpected instance in detailed log: {job['job_id']}")
                logged = (job["job_id"], inst["seed"], inst["inst_hash"], result["cost_longrun"],
                          result["denominator"]["value"], result["ratio"], result["valid"], result["evaluator_agree"])
                summary = (row["job_id"], int(row["seed"]), row["inst_hash"], float(row["cost_longrun"]),
                           float(row["denominator_value"]), float(row["ratio"]), True, True)
                if logged != summary:
                    raise ValueError(f"Detailed log disagrees with primary data: {job['job_id']}")
                seen.add(k)
        if seen != set(range(SUITES[suite][1])):
            raise ValueError(f"Incomplete detailed log for {suite} P=10")


def report(runs):
    ratios = defaultdict(list)
    reductions = []
    for (suite, p, _), row in runs.items():
        ratios[suite, p].append(float(row["ratio"]))
        if suite in ("C8", "C9"):
            hpa_s = p * (4 * p - 5) / 6
            reductions.append((hpa_s - float(row["cost_longrun"])) / hpa_s)

    cells = read_csv("primary_benchmarks.csv")
    cell_ids = [(r["suite"], int(r["P"]), r["comparator"]) for r in cells]
    expected = {(s, p, method) for s, (sizes, _, methods) in SUITES.items()
                for p in sizes for method in methods}
    if set(cell_ids) != expected or len(cell_ids) != len(expected):
        raise ValueError("Missing, duplicate or unexpected published comparison")
    strict_count = robust_count = 0
    print("suite    P comparator      n     mean   upper95  threshold  strict  robust")
    for (suite, p, method), cell in zip(cell_ids, cells):
        values = ratios[suite, p]
        mean = statistics.mean(values)
        upper = mean + 1.645 * statistics.stdev(values) / math.sqrt(len(values))
        benchmark, uncertainty = float(cell["value"]), float(cell["u"])
        if not (math.isfinite(benchmark) and 0 <= uncertainty < benchmark):
            raise ValueError(f"Invalid benchmark or uncertainty for {suite}, {p}, {method}")
        threshold = benchmark - uncertainty
        strict, robust = mean < threshold, upper < threshold
        strict_count += strict
        robust_count += robust
        print(f"{suite:5} {p:4} {method:12} {len(values):3} {mean:8.4f} {upper:8.4f} "
              f"{threshold:10.4f}  {str(strict):6}  {robust}")
    print(f"Primary comparisons ({len(runs)} runs): {strict_count}/{len(cells)} strict, "
          f"{robust_count}/{len(cells)} robust.")
    wins = sum(r > 0 for r in reductions)
    ties = reductions.count(0)
    print(f"Same-graph HPA-S ({len(reductions)} runs): {wins} wins, {ties} ties, "
          f"{len(reductions) - wins - ties} losses; mean AoI reduction {statistics.mean(reductions):.2%}.")


if __name__ == "__main__":
    records = load_runs()
    check_detailed_logs(records)
    report(records)

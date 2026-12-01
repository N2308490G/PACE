# Holdout data and run logs

These files come from the frozen PACE evaluation, release `v1.0_20261119T0408Z`. In the archive PACE is recorded as `C3E`. Run `python logs/verify_holdout.py` from the repository root to print every primary comparison, including cells that missed the threshold.

| File | Coverage |
| --- | --- |
| [primary_holdout.csv](primary_holdout.csv) | One row for each of the 430 holdout instances used in the primary comparison: 100 C8, 80 C9, and 250 D10a. Each row includes the run ID, instance seed and hash, long-run cost, normalization denominator, normalized cost, and the two validation flags. |
| [primary_benchmarks.csv](primary_benchmarks.csv) | The 37 primary comparison cells from the frozen protocol, with the comparator, reference value, and digitization tolerance `u`. Multiple comparators can share one suite–size sample. |
| [holdout_C9_P10.jsonl](holdout_C9_P10.jsonl) | All 20 logged PACE runs on connected C9 instances with 10 PoIs (`k=0…19`). |
| [holdout_D10a_P10.jsonl](holdout_D10a_P10.jsonl) | All 50 logged PACE runs on sparse D10a instances with 10 PoIs (`k=0…49`). |

The two detailed samples use the smallest evaluated size in each of these suites and include every instance at that size. Each JSON line preserves one archive job record, including the parameters, EWR stage messages and costs, finite-horizon and long-run AoI, timing, and verification flags. The field `finished_utc` records when that individual job finished. The export omits the internal machine name (`host`). Jobs are ordered by instance index. The JSON logs cover 70 of the 430 rows in the primary CSV.

For each comparison cell, average the per-instance long-run ratios (`cost_longrun / denominator_value`). A strict win requires this mean to fall below `value - u`. For the robust flag, the mean plus `1.645 × sample SD / sqrt(n)` must also fall below that threshold. The reference values and tolerances were fixed before evaluating PACE on this split. They refer to published benchmarks measured on independent instances. The original 59-cell rule and validation split are outside this extract. [Benchmark source: Luo et al., IEEE Transactions on Networking](https://doi.org/10.1109/TON.2026.3676193)

For the separate HPA-S comparison, all 180 connected holdout instances admit a Hamiltonian path. Each PACE long-run cost can therefore be compared directly with the analytical HPA-S cost `P × (4P − 5) / 6` on that graph. The percentage reduction is averaged with equal weight per graph. [Luo et al., supplementary Appendix D, equations (20)–(21)](https://doi.org/10.1109/TON.2026.3676193)

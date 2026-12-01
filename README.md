# PACE

**Periodic Age-Aware Construction and Enumeration** plans a periodic UAV patrol on a four-neighbor grid. It chooses a closed walk by scoring the intervals between successive visits to each point of interest (PoI). This is the research code for *UAV Trajectory Planning With Cyclic Age-of-Information Optimization and Structural Lower Bounds*, by Wenbiao Yang, Wenli Shang, and Zhiquan Liu.

## Run a patrol

Use Python 3.11, a C99 compiler, and Make on Linux or macOS. The paper used Python 3.11.11. From the repository root, run:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make
python run_pace.py > patrol.json
```

The default example creates a fresh, connected 10-PoI grid with seed 2026. The JSON contains the PoI coordinates, the ordered walk, and its length. The final vertex is adjacent to the first; repeating the list executes the patrol. `cost_longrun` is the steady-state sum of the time-average ages across PoIs. `cost_T10000_A0zero` is a separate 10,000-slot evaluation starting with zero ages. The runner checks coverage and adjacency and compares the exact cyclic cost with a slot-by-slot evaluation.

The default `demo` profile uses a small search budget. To run the paper's search parameters on a fresh instance or to try the deadline-controlled variant:

```sh
python run_pace.py --algorithm pace --profile paper --suite C9 --points 10 --seed 2026
python run_pace.py --algorithm pace-d --profile demo --deadline 10 --seed 2026
python run_pace.py --help
```

C8 and C9 restrict motion to the connected PoI graph. D10a, D10b and D11 allow transit through other grid cells. The instance seed controls the layout; the archived planner seed is zero. Full-budget runtime depends on the instance and machine. PACE-D v1.1 uses POSIX process groups to interrupt planning and recover a feasible walk. Its deadline controls the planning child; setup, final validation, and process scheduling also contribute to elapsed time.

## Compute structural lower bounds

Use the same layout as the patrol, or try the included seven-PoI example:

```sh
python certificates/grid_bounds.py patrol.json
python certificates/grid_bounds.py certificates/example.json
```

The certificate input takes a `pois` array of integer coordinate pairs. Set `region_side` to `null` for the connected graph induced by the PoIs, or to the grid side length to allow transit cells. The output reports the visit-frequency-capacity bound (VFC). For connected strict graphs with at least four PoIs it also reports the leaf-refined dual bound (LVFC). On the seven-PoI example, VFC is 21.5 and the numerical LVFC dual is approximately 24.8137084. The dual uses the paper's relative floating-point safety adjustment of `1e-9`.

## Verify the implementation

```sh
PYTHONPATH=src python -m unittest discover -s tests
python -m unittest certificates.test_grid_bounds
```

The implementation lives in `src/`, with the C window search in `tools/ewr.c` and the bound calculations in `certificates/grid_bounds.py`. The full search profile reads `frozen/C3E_params.json`; C3E is the archival name of PACE. These entry points plan and verify new patrols. The paper's reported comparisons use the archived evaluation splits.

## Recalculate the holdout results

```sh
python logs/verify_holdout.py
```

The command uses the Python standard library and reads the archived observations directly. It reports each of the 37 primary comparisons and the same-graph comparison with the analytical HPA-S cost. See the [holdout data and run logs](logs/) for the sample definition, denominators, and source of the benchmark values.

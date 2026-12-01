"""Regression checks for the released planner on small, independent instances."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from job_c5 import ewr
from tonpp import instances
from tonpp.cekt import GridGraph, run_cekt
from tonpp.metrics import finite_horizon_cost, longrun_by_simulation, longrun_cost, validate_walk


ROOT = Path(__file__).resolve().parents[1]


class TestAgeAndFeasibility(unittest.TestCase):
    def setUp(self):
        self.line = [(0, 0), (1, 0), (2, 0)]
        self.graph = GridGraph(self.line, self.line)

    def test_equal_counts_with_different_cyclic_gaps(self):
        # The two walks in Fig. 2 have the same visit counts.
        examples = [
            ([0, 1, 0, 1, 2, 1, 2, 1], 4.5),
            ([0, 1, 2, 1, 0, 1, 2, 1], 3.5),
        ]
        for walk, expected in examples:
            for phase in range(len(walk)):
                with self.subTest(expected=expected, phase=phase):
                    shifted = walk[phase:] + walk[:phase]
                    self.assertTrue(validate_walk(shifted, self.line, set(self.line), self.line)[0])
                    self.assertEqual(longrun_cost(shifted, self.graph.is_poi), expected)
                    self.assertEqual(longrun_by_simulation(shifted, self.graph.poi_ids), expected)

    def test_finite_horizon_includes_zero_initial_slot(self):
        # Only the two endpoints are monitored. Their age sums at t=0..4
        # are 0, 2, 2, 4, 2. The intermediate vertex is a transit node.
        graph = GridGraph(self.line, [self.line[0], self.line[2]])
        walk = [0, 1, 2, 1]
        self.assertEqual(finite_horizon_cost(walk, graph.poi_ids, T=0), 0.0)
        self.assertEqual(finite_horizon_cost(walk, graph.poi_ids, T=4), 2.0)
        self.assertEqual(longrun_cost(walk, graph.is_poi), 3.0)

    def test_rejects_open_walk_and_missing_point(self):
        self.assertFalse(validate_walk([0, 1, 2], self.line, set(self.line), self.line)[0])
        self.assertFalse(validate_walk([0, 1], self.line, set(self.line), self.line)[0])
        self.assertEqual(longrun_cost([0, 1], self.graph.is_poi), float("inf"))


class TestPlanning(unittest.TestCase):
    def test_rectangular_cycle_attains_age_bound(self):
        points = [(x, y) for x in range(2) for y in range(6)]
        graph = GridGraph(points, points)
        walk, cost, _ = run_cekt(graph, seed=1, n_sa=600, n_ex=200)
        valid, reason = validate_walk(walk, graph.coords, set(points), points)
        self.assertTrue(valid, reason)
        self.assertAlmostEqual(cost, len(points) * (len(points) - 1) / 2)

    def test_instance_generators_and_connection_count(self):
        points, _ = instances.gen_connected_saw(12, 123)
        self.assertEqual(len(set(points)), 12)
        for (x, y), (next_x, next_y) in zip(points, points[1:]):
            self.assertEqual(abs(x - next_x) + abs(y - next_y), 1)
        sparse = instances.gen_disconnected(5, 12, 42)
        self.assertEqual(len(set(sparse)), 12)
        self.assertTrue(all(0 <= x < 5 and 0 <= y < 5 for x, y in sparse))
        self.assertEqual(instances.kapprox_nmst([(0, 0), (0, 1)]), 0)
        self.assertEqual(instances.kapprox_nmst([(0, 0), (2, 2)]), 3)

    def test_window_recombination_improves_unbalanced_walk(self):
        points = [(0, 0), (1, 0), (2, 0)]
        graph = GridGraph(points, points)
        walk = [0, 1, 0, 1, 2, 1, 2, 1]
        improved, cost, _ = ewr(graph, walk, 3, 2)
        valid, reason = validate_walk(improved, graph.coords, set(points), points)
        self.assertTrue(valid, reason)
        self.assertEqual(cost, 3.5)
        self.assertEqual(cost, longrun_cost(improved, graph.is_poi))

    def test_public_demo_returns_rescorable_walk(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "run_pace.py"), "--seed", "2026"],
            capture_output=True,
            text=True,
            check=True,
            timeout=90,
        )
        record = json.loads(result.stdout)
        self.assertTrue(record["valid"])
        self.assertTrue(record["evaluator_agree"])
        points = [tuple(point) for point in record["pois"]]
        # The default C9 demo permits movement only between the given PoIs.
        graph = GridGraph(points, points)
        walk = [graph.id[tuple(point)] for point in record["walk"]]
        valid, reason = validate_walk(walk, graph.coords, set(points), points)
        self.assertTrue(valid, reason)
        self.assertAlmostEqual(record["cost_longrun"], longrun_cost(walk, graph.is_poi))
        with tempfile.TemporaryDirectory() as scratch:
            patrol = Path(scratch) / "patrol.json"
            patrol.write_text(json.dumps(record), encoding="utf-8")
            bounds = subprocess.check_output(
                [sys.executable, str(ROOT / "certificates" / "grid_bounds.py"), str(patrol)],
                text=True, timeout=30,
            )
        self.assertLessEqual(json.loads(bounds)["structural_lower_bound"], record["cost_longrun"] + 1e-8)

    @unittest.skipUnless(hasattr(os, "fork"), "PACE-D requires POSIX process groups")
    def test_deadline_returns_feasible_fallback(self):
        # With less than the finalization reserve, the search has no time.
        result = subprocess.run(
            [sys.executable, str(ROOT / "run_pace.py"),
             "--algorithm", "pace-d", "--deadline", "0.1"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        record = json.loads(result.stdout)
        self.assertEqual(record["chosen_stage"], "fallback_doubled_tree")
        self.assertEqual(record["end_reason"], "killed_at_deadline")
        self.assertTrue(record["valid"])
        self.assertTrue(record["evaluator_agree"])

"""Structural bound regression cases from the paper and the archived numerical audit."""
import unittest

from certificates.grid_bounds import compute_certificates


class CertificateTests(unittest.TestCase):
    def test_seven_vertex_audit_graph(self):
        # Development enumeration, strict seed 0, exhaustively checked to L=14.
        points = [(0, 0), (0, 1), (0, 2), (-1, 2), (-1, 1), (-2, 1), (-3, 1)]
        result = compute_certificates(points)
        self.assertAlmostEqual(result["vfc"], 21.5)
        self.assertAlmostEqual(result["lvfc_dual"], 24.813708398686572, places=7)
        self.assertLessEqual(result["structural_lower_bound"], 25.9)

    def test_leaf_free_square(self):
        result = compute_certificates([(0, 0), (1, 0), (1, 1), (0, 1)])
        self.assertAlmostEqual(result["structural_lower_bound"], 6)

    def test_full_grid_isolated_pois(self):
        result = compute_certificates([(0, 0), (2, 2)], region_side=3)
        self.assertEqual(result["s"], 2)
        self.assertEqual(result["vfc"], 3)
        self.assertIsNone(result["lvfc_dual"])

    def test_infeasible_inputs(self):
        cases = [
            ([(0, 0)], None),
            ([(0, 0), (2, 0)], None),
            ([(0, 0), (0, 0)], 2),
            ([(2, 0)], 2),
        ]
        for points, region_side in cases:
            with self.subTest(points=points, region_side=region_side), self.assertRaises(ValueError):
                compute_certificates(points, region_side=region_side)


if __name__ == "__main__":
    unittest.main()

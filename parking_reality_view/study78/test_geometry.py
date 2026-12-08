"""Regression checks for unobserved pixels and degenerate floor evidence."""
import unittest

import numpy as np

from geometry import fit_depth, geometry, normalized_pixels, summarize, top_view_transform


class ReconstructionTests(unittest.TestCase):
    def test_persistent_foreground_has_no_background_or_floor_evidence(self):
        shape = (6, 40, 60)
        masks = np.zeros(shape, np.uint8)
        masks[:, 18:25, 26:31] = 1
        source = {
            "rgb": np.full((*shape, 3), 115, dtype=np.uint8),
            "semantic": np.ones(shape, dtype=np.uint8),
            "floor_prob": np.ones(shape, dtype=np.float16),
            "vehicle_motion": masks,
            "near_v2": np.broadcast_to(np.linspace(0, 1, 60, dtype=np.float32), shape).copy(),
            "near_da3": np.broadcast_to(np.linspace(0, 1, 60, dtype=np.float32), shape).copy(),
        }
        result = summarize(source)
        self.assertFalse(result["witnessed"][21, 28])
        self.assertFalse(result["floor"][21, 28])
        self.assertEqual(result["background_source_index"][21, 28], -1)
        self.assertTrue(np.isnan(result["depths"]["near_v2"][21, 28]))
        self.assertTrue(result["floor"][21, 45])

    def test_affine_inverse_depth_recovers_a_known_plane(self):
        valid = np.ones((120, 160), bool)
        coefficients = np.array([.32, .77, .51])
        depth = normalized_pixels(valid.shape) @ coefficients
        fit = fit_depth(depth, valid, valid)
        self.assertIsNotNone(fit)
        np.testing.assert_allclose(fit.parameters, coefficients, atol=1e-6)
        self.assertEqual(fit.report["holdout_inlier_fraction"], 1.)

    def test_blank_floor_provides_no_vanishing_horizon(self):
        use = np.ones((96, 120), bool)
        blank = np.full((*use.shape, 3), 140, np.uint8)
        report, horizon = geometry(blank, blank, use, use)
        self.assertEqual(report["status"], "UNKNOWN")
        self.assertIsNone(horizon)

    def test_top_view_is_rejected_when_horizon_crosses_support(self):
        use = np.ones((120, 160), bool)
        self.assertIsNone(top_view_transform(np.array([0., 1., 0.]), use))


if __name__ == "__main__":
    unittest.main()

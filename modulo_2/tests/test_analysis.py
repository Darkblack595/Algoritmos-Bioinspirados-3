"""Pruebas de la política de alertas y de Grad-CAM. Uso: python -m unittest discover -s modulo_2/tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.alerts import alert_truth, best_threshold, sweep  # noqa: E402
from src.gradcam import grad_cam  # noqa: E402
from src.models import CustomCNN  # noqa: E402

CLASSES = ["other_activities", "safe_driving", "talking_phone", "texting_phone", "turning"]


class TestAlerts(unittest.TestCase):
    def setUp(self):
        self.truth = alert_truth(np.array([0, 1, 2, 3, 4]), CLASSES,
                                 ["other_activities", "talking_phone", "texting_phone"])
        self.score = np.array([0.9, 0.6, 0.4, 0.8, 0.1])

    def test_alert_grouping(self):
        np.testing.assert_array_equal(self.truth, [True, False, True, True, False])

    def test_counts_at_threshold(self):
        r = sweep(self.score, self.truth, np.array([0.5]), prevalence=0.1).iloc[0]
        self.assertEqual((r.tp, r.fp, r.fn, r.tn), (2, 1, 1, 1))
        self.assertAlmostEqual(r.false_alarms_per_1000_test, 200.0)
        self.assertAlmostEqual(r.missed_per_1000_test, 200.0)
        self.assertAlmostEqual(r.false_alarms_per_1000_assumed, 1000 * 0.9 * 0.5)
        self.assertAlmostEqual(r.missed_per_1000_assumed, 1000 * 0.1 * (1 / 3))

    def test_costlier_misses_lower_threshold(self):
        table = sweep(self.score, self.truth, np.round(np.arange(0.05, 1.0, 0.05), 2), 0.5)
        self.assertLessEqual(best_threshold(table, 50).threshold, best_threshold(table, 1).threshold)


class TestGradCam(unittest.TestCase):
    def test_map_shape_and_range(self):
        torch.manual_seed(0)
        cam, c = grad_cam(CustomCNN([4, 8], 0.0), torch.randn(1, 3, 64, 64))
        self.assertEqual(cam.shape, (64, 64))
        self.assertGreaterEqual(cam.min(), 0.0)
        self.assertLessEqual(cam.max(), 1.0)
        self.assertIn(c, range(5))


if __name__ == "__main__":
    unittest.main()

"""Pruebas del modelo de referencia. Uso: python -m unittest discover -s modulo_2/tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline import (build_feature_extractor, count_parameters,  # noqa: E402
                          logreg_trainable_parameters, make_logreg)
from src.utils import load_config  # noqa: E402

CFG = load_config("modulo_2/config.json")


class TestLogisticRegression(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(100, 512))
        self.y = np.arange(100) % 5

    def test_trainable_parameters(self):
        model = make_logreg(1.0, 500, seed=0).fit(self.X, self.y)
        self.assertEqual(logreg_trainable_parameters(model), 512 * 5 + 5)

    def test_probabilities_are_softmax(self):
        model = make_logreg(1.0, 500, seed=0).fit(self.X, self.y)
        proba = model.predict_proba(self.X)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        self.assertEqual(proba.shape, (100, 5))

    def test_deterministic(self):
        a = make_logreg(0.1, 500, seed=0).fit(self.X, self.y)[-1].coef_
        b = make_logreg(0.1, 500, seed=0).fit(self.X, self.y)[-1].coef_
        np.testing.assert_array_equal(a, b)


@unittest.skipUnless(Path(CFG["pretrained_weights"]).exists(), "faltan los pesos de ResNet18")
class TestFeatureExtractor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_feature_extractor(CFG["pretrained_weights"], torch.device("cpu"))

    def test_output_is_512_dimensional(self):
        with torch.no_grad():
            out = self.model(torch.zeros(2, 3, CFG["image_size"], CFG["image_size"]))
        self.assertEqual(tuple(out.shape), (2, 512))

    def test_backbone_is_frozen(self):
        self.assertEqual(count_parameters(self.model), 0)
        self.assertEqual(count_parameters(self.model, trainable_only=False), 11_176_512)
        self.assertFalse(self.model.training)


if __name__ == "__main__":
    unittest.main()

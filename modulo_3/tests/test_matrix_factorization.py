import tempfile
import unittest

from pathlib import Path

import numpy as np
import pandas as pd

from modulo_3.src.baseline_models import (
    MatrixFactorizationRecommender
)


class TestMatrixFactorization(unittest.TestCase):

    def setUp(self):

        self.train = pd.DataFrame({
            "UserID": [1, 1, 2, 2, 3, 3],
            "ItemID": [0, 1, 0, 2, 1, 2],
            "Rating": [5, 1, 4, 2, 2, 5],
            "Relevant": [1, 0, 1, 0, 0, 1]
        })

        self.catalog = pd.DataFrame({
            "ItemID": [0, 1, 2]
        })

    def build_model(self, **kwargs):

        params = {
            "n_factors": 2,
            "learning_rate": 0.01,
            "regularization": 0.01,
            "epochs": 50,
            "seed": 42
        }

        params.update(kwargs)

        return MatrixFactorizationRecommender(
            **params
        ).fit(
            self.train,
            self.catalog
        )

    def test_dimensions(self):

        model = self.build_model()

        self.assertEqual(model.P_.shape, (3, 2))
        self.assertEqual(model.Q_.shape, (3, 2))

        self.assertEqual(
            model.count_parameters(),
            18
        )

    def test_reproducibility(self):

        first = self.build_model()
        second = self.build_model()

        np.testing.assert_allclose(
            first.P_,
            second.P_
        )

        np.testing.assert_allclose(
            first.Q_,
            second.Q_
        )

    def test_convergence(self):

        model = self.build_model()

        first = model.history_[0]["TrainRMSE"]

        last = model.history_[-1]["TrainRMSE"]

        self.assertLess(last, first)

    def test_cold_fallback(self):

        model = self.build_model()

        scores = model.score(
            999,
            [0, 1, 2]
        )

        expected = model.fallback_.score(
            999,
            [0, 1, 2]
        )

        np.testing.assert_allclose(
            scores,
            expected
        )

    def test_bias_only(self):

        model = self.build_model(n_factors=0)

        self.assertEqual(
            model.P_.shape,
            (3, 0)
        )

        self.assertEqual(
            model.count_parameters(),
            6
        )

        self.assertTrue(
            np.isfinite(
                model.score(1, [0, 1, 2])
            ).all()
        )

    def test_save_load(self):

        model = self.build_model()

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "model.json"

            model.save(path)

            restored = (
                MatrixFactorizationRecommender.load(
                    path
                )
            )

            for user_id in [1, 2, 3, 999]:

                np.testing.assert_allclose(
                    model.score(user_id, [0, 1, 2]),
                    restored.score(user_id, [0, 1, 2]),
                    rtol=0,
                    atol=1e-12
                )


if __name__ == "__main__":
    unittest.main()
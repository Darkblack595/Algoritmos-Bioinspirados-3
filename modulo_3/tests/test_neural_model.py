import tempfile
import unittest

from pathlib import Path

import numpy as np
import pandas as pd

from modulo_3.src.neural_model import (
    HybridNeuralRecommender,
    NeuralFeatureEncoder,
    AdamOptimizer,
    sigmoid,
    USER_COLUMNS,
    ITEM_COLUMNS
)


class TestHybridNeuralModel(unittest.TestCase):

    def setUp(self):

        self.train = pd.DataFrame({
            "UserID": [1, 1, 2, 2, 3, 3],
            "ItemID": [0, 1, 0, 2, 1, 2],
            "Relevant": [1, 0, 0, 1, 0, 1]
        })

        self.users = pd.DataFrame(
            [
                [1, 0, 1, 0, 0, 0, 2, 0],
                [2, 0, 0, 0, 1, 0, 1, 1],
                [3, 0, 0, 0, 1, 0, 2, 1],

                # Usuario sin historial.
                [99, 0, 1, 0, 0, 0, 2, 0]
            ],
            columns=[
                "UserID", *USER_COLUMNS
            ]
        )

        self.catalog = pd.DataFrame(
            [
                [0, 0, 1, 0, 0, 0],
                [1, 0, 0, 1, 0, 0],
                [2, 0, 0, 0, 1, 0]
            ],
            columns=[
                "ItemID", *ITEM_COLUMNS
            ]
        )


    def build_model(self, **kwargs):

        settings = {
            "hidden_units": 8,
            "epochs": 100,
            "batch_size": 6,
            "learning_rate": 0.01,
            "user_mask_probability": 0.3,
            "seed": 100
        }

        settings.update(kwargs)

        return HybridNeuralRecommender(
            **settings
        ).fit(
            self.train,
            self.users,
            self.catalog
        )


    def test_sigmoid(self):

        self.assertAlmostEqual(
            float(sigmoid(0)), 0.5
        )

        self.assertTrue(
            np.isfinite(
                sigmoid([-1000, 1000])
            ).all()
        )


    def test_adam_first_step(self):

        parameters = {
            "x": np.array([1.0])
        }

        gradients = {
            "x": np.array([0.5])
        }

        optimizer = AdamOptimizer(
            learning_rate=0.01
        )

        optimizer.step(
            parameters,
            gradients
        )

        np.testing.assert_allclose(
            parameters["x"],
            [0.99],
            atol=1e-8
        )


    def test_parameter_count(self):

        model = self.build_model()

        # P: 4x2, Q: 3x2, W1: 16x8,
        # b1: 8, W2: 8x1, b2: 1.
        # Restar 2 parámetros fijos.
        self.assertEqual(
            model.count_parameters(),
            157
        )


    def test_normalization(self):

        encoder = NeuralFeatureEncoder().fit(
            self.train,
            self.users,
            self.catalog
        )

        expected_mean = np.array([
            5 / 3,
            2 / 3
        ])

        np.testing.assert_allclose(
            encoder.mean_,
            expected_mean
        )


    def test_prediction_range(self):

        model = self.build_model()

        scores = model.score(
            1, [0, 1, 2]
        )

        self.assertTrue(
            ((scores >= 0) & (scores <= 1)).all()
        )


    def test_unknown_embedding(self):

        model = self.build_model()

        np.testing.assert_array_equal(
            model.params_["P"][0],
            np.zeros(2)
        )


    def test_cold_profile(self):

        model = self.build_model()

        known_cold = model.score(
            99, [0, 1, 2]
        )

        new_profile = model.score_new(
            [0, 1, 0, 0, 0, 2, 0],
            [0, 1, 2]
        )

        np.testing.assert_allclose(
            known_cold,
            new_profile
        )


    def test_reproducibility(self):

        first = self.build_model()
        second = self.build_model()

        for name in first.params_:

            np.testing.assert_allclose(
                first.params_[name],
                second.params_[name]
            )


    def test_learning(self):

        model = self.build_model(
            user_mask_probability=0
        )

        self.assertLess(
            model.history_[-1]["TrainLoss"],
            model.history_[0]["TrainLoss"]
        )


    def test_save_load(self):

        model = self.build_model()

        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / "neural.json"

            model.save(path)

            restored = (
                HybridNeuralRecommender.load(path)
            )

            for user_id in [1, 2, 3, 99]:

                np.testing.assert_allclose(
                    model.score(
                        user_id, [0, 1, 2]
                    ),
                    restored.score(
                        user_id, [0, 1, 2]
                    ),
                    rtol=0,
                    atol=1e-12
                )


    def test_numerical_gradients(self):

        model = self.build_model(
            epochs=1,
            user_mask_probability=0
        )

        # Utilizar pesos de clase diferentes
        # para verificar también la BCE ponderada.
        model.positive_weight_ = 2.5

        u, i, uc, ic = (
            model.encoder_.transform_pairs(
                self.train
            )
        )

        y = self.train[
            "Relevant"
        ].to_numpy(dtype=float)

        _, cache = model.forward(
            u, i, uc, ic,
            training=False
        )

        _, analytical = (
            model.loss_and_gradients(
                cache, y
            )
        )

        epsilon = 1e-6

        for name, parameter in (
            model.params_.items()
        ):

            for index in np.ndindex(
                parameter.shape
            ):

                # Excluir parámetros fijos.
                if name == "P" and index[0] == 0:
                    continue

                original = parameter[index]

                parameter[index] = (
                    original + epsilon
                )

                _, plus_cache = model.forward(
                    u, i, uc, ic
                )

                plus, _ = (
                    model.loss_and_gradients(
                        plus_cache, y
                    )
                )

                parameter[index] = (
                    original - epsilon
                )

                _, minus_cache = model.forward(
                    u, i, uc, ic
                )

                minus, _ = (
                    model.loss_and_gradients(
                        minus_cache, y
                    )
                )

                parameter[index] = original

                numerical = (
                    plus - minus
                ) / (2 * epsilon)

                np.testing.assert_allclose(
                    analytical[name][index],
                    numerical,
                    rtol=1e-4,
                    atol=1e-6,
                    err_msg=(
                        f"Gradiente incorrecto: "
                        f"{name}{index}"
                    )
                )


if __name__ == "__main__":
    unittest.main()
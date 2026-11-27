import unittest

from types import SimpleNamespace

import numpy as np
import pandas as pd

from modulo_3.src.neural_training import (
    EarlyStopping,
    NDCGMonitor
)

from modulo_3.src.baseline_models import (
    PopularityRecommender
)

from modulo_3.src.evaluation import (
    evaluate_model
)


class TestNeuralTraining(unittest.TestCase):

    def test_patience(self):

        model = SimpleNamespace(
            params_={"W": np.array([1.0])}
        )

        stopper = EarlyStopping(
            patience=2,
            min_delta=0,
            min_epochs=1
        )

        self.assertFalse(
            stopper.update(model, 0.5, 1)
        )

        self.assertFalse(
            stopper.update(model, 0.6, 2)
        )

        self.assertFalse(
            stopper.update(model, 0.55, 3)
        )

        self.assertTrue(
            stopper.update(model, 0.54, 4)
        )

        self.assertEqual(
            stopper.best_epoch, 2
        )


    def test_restore_weights(self):

        model = SimpleNamespace(
            params_={"W": np.array([1.0])}
        )

        stopper = EarlyStopping()

        stopper.update(model, 0.5, 1)

        model.params_["W"][0] = 2.0

        stopper.update(model, 0.6, 2)

        model.params_["W"][0] = 3.0

        stopper.update(model, 0.4, 3)

        stopper.restore(model)

        np.testing.assert_array_equal(
            model.params_["W"],
            [2.0]
        )


    def test_minimum_epochs(self):

        model = SimpleNamespace(
            params_={"W": np.array([1.0])}
        )

        stopper = EarlyStopping(
            patience=2,
            min_epochs=5
        )

        for epoch in range(1, 5):

            self.assertFalse(
                stopper.update(
                    model, 0.5, epoch
                )
            )

        self.assertTrue(
            stopper.update(model, 0.5, 5)
        )


    def test_small_improvement(self):

        model = SimpleNamespace(
            params_={"W": np.array([1.0])}
        )

        stopper = EarlyStopping(
            patience=5,
            min_delta=0.01
        )

        stopper.update(model, 0.5, 1)

        stopper.update(model, 0.505, 2)

        self.assertEqual(
            stopper.best_epoch, 2
        )

        self.assertEqual(
            stopper.wait, 1
        )

        self.assertAlmostEqual(
            stopper.best_score, 0.505
        )


    def test_monitor_equivalence(self):

        train = pd.DataFrame({
            "UserID": [1, 2, 3],
            "ItemID": [0, 1, 1],
            "Rating": [2, 5, 4],
            "Relevant": [0, 1, 1]
        })

        validation = pd.DataFrame({
            "UserID": [1, 2],
            "ItemID": [1, 2],
            "Relevant": [1, 1]
        })

        catalog = pd.DataFrame({
            "ItemID": [0, 1, 2]
        })

        model = PopularityRecommender(
            strategy="positive_count"
        ).fit(train, catalog)

        monitor = NDCGMonitor(
            train,
            validation,
            catalog,
            k=2
        )

        summary, _, _ = evaluate_model(
            model,
            train,
            validation,
            catalog,
            [2]
        )

        expected = summary.loc[
            summary["Segment"] == "All",
            "NDCG"
        ].iloc[0]

        self.assertAlmostEqual(
            monitor.evaluate(model),
            expected,
            places=12
        )


if __name__ == "__main__":
    unittest.main()
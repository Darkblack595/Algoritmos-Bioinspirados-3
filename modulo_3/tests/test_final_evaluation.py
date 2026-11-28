import unittest

import numpy as np
import pandas as pd

from itertools import permutations

from modulo_3.src.final_evaluation import (
    expected_random_metrics,
    analyze_exposure
)

from modulo_3.src.evaluation import ranking_metrics


class TestFinalEvaluation(unittest.TestCase):

    def test_random_expectation(self):

        expected = expected_random_metrics(
            4, 1, 3
        )

        self.assertAlmostEqual(
            expected["Precision"], 0.25
        )

        self.assertAlmostEqual(
            expected["Recall"], 0.75
        )

        # Enumerar todos los rankings posibles.
        exhaustive = [
            ranking_metrics(
                ranking,
                {0},
                3
            )["NDCG"]

            for ranking in permutations(
                range(4)
            )
        ]

        self.assertAlmostEqual(
            expected["NDCG"],
            np.mean(exhaustive)
        )


    def test_random_full_catalog(self):

        result = expected_random_metrics(
            5, 2, 5
        )

        self.assertAlmostEqual(
            result["Precision"], 0.4
        )

        self.assertAlmostEqual(
            result["Recall"], 1.0
        )


    def test_exposure(self):

        catalog = pd.DataFrame({
            "ItemID": [0, 1, 2],
            "Name": ["A", "B", "C"]
        })

        train = pd.DataFrame({
            "ItemID": [0, 1, 2],
            "Rating": [5, 3, 4],
            "Relevant": [1, 0, 1]
        })

        recommendations = pd.DataFrame({
            "UserID": [1, 2, 3, 4],
            "ItemID": [0, 0, 0, 1],
            "K": [1, 1, 1, 1],
            "Position": [1, 1, 1, 1]
        })

        concentration, exposure = (
            analyze_exposure(
                recommendations,
                train,
                catalog
            )
        )

        self.assertAlmostEqual(
            exposure["ExposureShare"].sum(),
            1.0
        )

        self.assertAlmostEqual(
            concentration["Coverage"].iloc[0],
            2 / 3
        )

        self.assertAlmostEqual(
            concentration["HHI"].iloc[0],
            0.75 ** 2 + 0.25 ** 2
        )


if __name__ == "__main__":
    unittest.main()
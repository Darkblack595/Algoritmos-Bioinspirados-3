import unittest

import numpy as np
import pandas as pd

from modulo_3.src.evaluation import (
    ranking_metrics,
    build_history,
    get_candidates,
    rank_candidates
)


class TestEvaluation(unittest.TestCase):

    def test_perfect_ranking(self):

        result = ranking_metrics(
            recommended=[0, 1],
            relevant={0, 1},
            k=2
        )

        self.assertAlmostEqual(
            result["Precision"], 1.0
        )

        self.assertAlmostEqual(
            result["Recall"], 1.0
        )

        self.assertAlmostEqual(
            result["NDCG"], 1.0
        )

    def test_partial_ranking(self):

        result = ranking_metrics(
            recommended=[0, 1, 2],
            relevant={0, 2},
            k=3
        )

        self.assertAlmostEqual(
            result["Precision"], 2 / 3
        )

        self.assertAlmostEqual(
            result["Recall"], 1.0
        )

        expected_ndcg = (
            1 + 1 / np.log2(4)
        ) / (
            1 + 1 / np.log2(3)
        )

        self.assertAlmostEqual(
            result["NDCG"],
            expected_ndcg
        )

    def test_no_hits(self):

        result = ranking_metrics(
            recommended=[1, 2],
            relevant={0},
            k=2
        )

        for metric in [
            "Precision", "Recall", "NDCG"
        ]:
            self.assertEqual(
                result[metric], 0.0
            )

    def test_short_list(self):

        result = ranking_metrics(
            recommended=[0, 1],
            relevant={0},
            k=5
        )

        self.assertAlmostEqual(
            result["Precision"], 0.5
        )

        self.assertEqual(
            result["ListLength"], 2
        )

    def test_candidates(self):

        train = pd.DataFrame({
            "UserID": [1, 1, 2],
            "ItemID": [0, 2, 3]
        })

        history = build_history(train)

        candidates = get_candidates(
            1,
            [0, 1, 2, 3, 4],
            history
        )

        self.assertEqual(
            candidates,
            [1, 3, 4]
        )

    def test_cold_candidates(self):

        candidates = get_candidates(
            99,
            [0, 1, 2, 3, 4],
            {}
        )

        self.assertEqual(
            candidates,
            [0, 1, 2, 3, 4]
        )

    def test_tie_breaking(self):

        ranking = rank_candidates(
            [2, 0, 1],
            [0.5, 0.5, 0.8]
        )

        self.assertEqual(
            ranking,
            [1, 0, 2]
        )


if __name__ == "__main__":
    unittest.main()
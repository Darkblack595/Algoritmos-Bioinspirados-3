import unittest

import numpy as np
import pandas as pd

from modulo_3.src.baseline_models import (
    PopularityRecommender
)

from modulo_3.src.business_analysis import (
    PreferenceRecommender,
    simulate_route_capacity,
    simulate_campaign_conversions,
    is_recommended_month
)


class TestBusinessAnalysis(unittest.TestCase):

    def test_preference_priority(self):

        users = pd.DataFrame({
            "UserID": [1],

            "Pref_adventure": [1],
            "Pref_beach": [0],
            "Pref_city": [0],
            "Pref_historical": [0],
            "Pref_nature": [0]
        })

        catalog = pd.DataFrame({
            "ItemID": [0, 1],

            "Type_adventure": [0, 1],
            "Type_beach": [1, 0],
            "Type_city": [0, 0],
            "Type_historical": [0, 0],
            "Type_nature": [0, 0]
        })

        pop = PopularityRecommender()

        pop.scores_ = {
            0: 100.0,
            1: 1.0
        }

        model = PreferenceRecommender(
            users,
            catalog,
            pop
        )

        scores = model.score(
            1, [0, 1]
        )

        self.assertGreater(
            scores[1],
            scores[0]
        )

        # Sin preferencias debe dominar popularidad.

        scores = model.score_new(
            [0, 0, 0, 0, 0],
            [0, 1]
        )

        self.assertGreater(
            scores[0],
            scores[1]
        )


    def test_season_same_year(self):

        self.assertTrue(
            is_recommended_month("Apr-Jun", 5)
        )

        self.assertFalse(
            is_recommended_month("Apr-Jun", 11)
        )


    def test_season_cross_year(self):

        self.assertTrue(
            is_recommended_month("Nov-Feb", 12)
        )

        self.assertTrue(
            is_recommended_month("Nov-Feb", 1)
        )

        self.assertFalse(
            is_recommended_month("Nov-Feb", 6)
        )


    def test_capacity(self):

        exposure = pd.DataFrame({
            "Model": ["A"] * 4,

            "Split": [
                "test", "test",
                "cold_test", "cold_test"
            ],

            "K": [3] * 4,

            "ItemID": [0, 1, 0, 1],

            "FirstPositionShare_mean": [
                0.5, 0.5, 1.0, 0.0
            ]
        })

        catalog = pd.DataFrame({
            "ItemID": [0, 1],
            "Name": ["A", "B"]
        })

        summary, details = simulate_route_capacity(
            exposure,
            catalog,
            k=3,
            monthly_users=100,
            warm_fraction=0.5,
            conversion_rate=0.1,
            average_party_size=2,
            capacity_by_item={
                0: 10,
                1: 10
            }
        )

        np.testing.assert_allclose(
            details["ExpectedPassengers"],
            [15, 5]
        )

        self.assertAlmostEqual(
            summary["TotalExpectedBookings"].iloc[0],
            10
        )

        self.assertAlmostEqual(
            summary["TotalShortfall"].iloc[0],
            5
        )


    def test_campaign_conversions(self):

        audience = pd.DataFrame({
            "UserID": [1, 2],
            "Priority": [1, 0],
            "Scenario": ["Warm", "Cold"],
            "NumberOfAdults": [2, 1],
            "NumberOfChildren": [1, 0]
        })

        result = simulate_campaign_conversions(
            audience,
            [{
                "name": "Example",
                "contact_rate": 0.5,
                "conversion_rate": 0.2
            }]
        )

        row = result.loc[
            result["Segment"]
            == "All compatible users"
        ].iloc[0]

        self.assertAlmostEqual(
            row["ExpectedContacts"], 1.0
        )

        self.assertAlmostEqual(
            row["ExpectedBookings"], 0.2
        )

        self.assertAlmostEqual(
            row["ExpectedPassengers"], 0.4
        )


if __name__ == "__main__":
    unittest.main()
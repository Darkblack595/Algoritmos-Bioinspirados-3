import json

import numpy as np
import pandas as pd


class PopularityRecommender:

    def __init__(
        self,
        strategy="count",
        alpha=10.0
    ):

        allowed = {
            "count",
            "positive_count",
            "smoothed_rate"
        }

        if strategy not in allowed:
            raise ValueError(
                f"Estrategia desconocida: {strategy}"
            )

        if alpha < 0:
            raise ValueError(
                "Alpha no puede ser negativo."
            )

        self.strategy = strategy
        self.alpha = float(alpha)

        self.scores_ = {}
        self.statistics_ = None

    def fit(self, train, catalog):

        statistics = train.groupby(
            "ItemID"
        ).agg(
            Observations=("Rating", "count"),
            Positives=("Relevant", "sum"),
            MeanRating=("Rating", "mean")
        )

        item_ids = sorted(
            catalog["ItemID"].unique()
        )

        statistics = statistics.reindex(
            item_ids
        )

        columns = [
            "Observations",
            "Positives"
        ]

        statistics[columns] = (
            statistics[columns].fillna(0)
        )

        global_rate = train["Relevant"].mean()

        if self.strategy == "count":

            scores = statistics["Observations"]

        elif self.strategy == "positive_count":

            scores = statistics["Positives"]

        else:

            denominator = (
                statistics["Observations"]
                + self.alpha
            )

            scores = (
                statistics["Positives"]
                + self.alpha * global_rate
            ) / denominator.replace(0, np.nan)

            scores = scores.fillna(global_rate)

        self.scores_ = {
            int(item_id): float(score)
            for item_id, score in scores.items()
        }

        self.statistics_ = (
            statistics.assign(Score=scores)
            .reset_index()
        )

        return self

    def score(self, user_id, candidates):

        if not self.scores_:
            raise RuntimeError(
                "El modelo no ha sido ajustado."
            )

        return np.array([
            self.scores_[int(item_id)]
            for item_id in candidates
        ])


    def save(self, path):

        if not self.scores_:
            raise RuntimeError(
                "No hay un modelo ajustado."
            )

        payload = {
            "strategy": self.strategy,
            "alpha": self.alpha,
            "scores": self.scores_
        }

        path.write_text(
            json.dumps(payload, indent=4),
            encoding="utf-8"
        )


    @classmethod
    def load(cls, path):

        payload = json.loads(
            path.read_text(encoding="utf-8")
        )

        model = cls(
            strategy=payload["strategy"],
            alpha=payload["alpha"]
        )

        model.scores_ = {
            int(key): float(value)
            for key, value
            in payload["scores"].items()
        }

        return model
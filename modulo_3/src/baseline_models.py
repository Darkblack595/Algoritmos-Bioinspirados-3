import json

import numpy as np
import pandas as pd

#Modelo de recomendación por popularidad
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

#Modelo de recomendación por factorización de matrices
class MatrixFactorizationRecommender:

    def __init__(
        self,
        n_factors=2,
        learning_rate=0.01,
        regularization=0.1,
        epochs=80,
        seed=42
    ):

        if n_factors < 0:
            raise ValueError(
                "La dimensión no puede ser negativa."
            )

        if learning_rate <= 0:
            raise ValueError(
                "La tasa de aprendizaje debe ser positiva."
            )

        if regularization < 0:
            raise ValueError(
                "La regularización no puede ser negativa."
            )

        if epochs < 1:
            raise ValueError(
                "Debe ejecutarse al menos una época."
            )

        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.epochs = epochs
        self.seed = seed

        self.user_to_idx_ = {}
        self.item_to_idx_ = {}

        self.global_mean_ = None

        self.P_ = None
        self.Q_ = None

        self.user_bias_ = None
        self.item_bias_ = None

        self.history_ = []
        self.fallback_ = None

    def fit(self, train, catalog):

        if train.empty:
            raise ValueError(
                "El conjunto de entrenamiento está vacío."
            )

        rng = np.random.default_rng(self.seed)

        user_ids = sorted(
            train["UserID"].unique()
        )

        item_ids = sorted(
            catalog["ItemID"].unique()
        )

        self.user_to_idx_ = {
            int(user_id): index
            for index, user_id
            in enumerate(user_ids)
        }

        self.item_to_idx_ = {
            int(item_id): index
            for index, item_id
            in enumerate(item_ids)
        }

        n_users = len(user_ids)
        n_items = len(item_ids)

        self.global_mean_ = float(
            train["Rating"].mean()
        )

        # Inicialización de factores latentes.
        self.P_ = rng.normal(
            loc=0.0,
            scale=0.1,
            size=(n_users, self.n_factors)
        )

        self.Q_ = rng.normal(
            loc=0.0,
            scale=0.1,
            size=(n_items, self.n_factors)
        )

        # Inicialización de sesgos.
        self.user_bias_ = np.zeros(n_users)
        self.item_bias_ = np.zeros(n_items)

        # Convertir identificadores en índices.
        user_indices = train["UserID"].map(
            self.user_to_idx_
        ).to_numpy(dtype=int)

        item_indices = train["ItemID"].map(
            self.item_to_idx_
        ).to_numpy(dtype=int)

        ratings = train["Rating"].to_numpy(
            dtype=float
        )

        self.history_ = []

        eta = self.learning_rate
        reg = self.regularization

        # Descenso de gradiente estocástico.
        for epoch in range(self.epochs):

            order = rng.permutation(
                len(ratings)
            )

            for index in order:

                u = user_indices[index]
                i = item_indices[index]

                rating = ratings[index]

                # Conservar parámetros anteriores.
                p_old = self.P_[u].copy()
                q_old = self.Q_[i].copy()

                prediction = (
                    self.global_mean_
                    + self.user_bias_[u]
                    + self.item_bias_[i]
                    + np.dot(p_old, q_old)
                )

                error = rating - prediction

                # Actualizar sesgos.
                self.user_bias_[u] += eta * (
                    error
                    - reg * self.user_bias_[u]
                )

                self.item_bias_[i] += eta * (
                    error
                    - reg * self.item_bias_[i]
                )

                # Actualizar factores latentes.
                self.P_[u] += eta * (
                    error * q_old
                    - reg * p_old
                )

                self.Q_[i] += eta * (
                    error * p_old
                    - reg * q_old
                )

            # Evaluación de convergencia.
            predictions = (
                self.global_mean_
                + self.user_bias_[user_indices]
                + self.item_bias_[item_indices]
                + np.sum(
                    self.P_[user_indices]
                    * self.Q_[item_indices],
                    axis=1
                )
            )

            errors = ratings - predictions

            mse = np.mean(errors ** 2)

            penalty = (
                self.user_bias_[user_indices] ** 2
                + self.item_bias_[item_indices] ** 2
                + np.sum(
                    self.P_[user_indices] ** 2,
                    axis=1
                )
                + np.sum(
                    self.Q_[item_indices] ** 2,
                    axis=1
                )
            )

            objective = 0.5 * (
                mse + reg * penalty.mean()
            )

            if not np.isfinite(objective):
                raise FloatingPointError(
                    "El entrenamiento diverge."
                )

            self.history_.append({
                "Epoch": epoch + 1,
                "TrainRMSE": float(np.sqrt(mse)),
                "TrainMAE": float(
                    np.abs(errors).mean()
                ),
                "Objective": float(objective)
            })

        # Alternativa para usuarios nuevos.
        self.fallback_ = PopularityRecommender(
            strategy="positive_count",
            alpha=0
        ).fit(
            train,
            catalog
        )

        return self

    def score(self, user_id, candidates):

        if self.P_ is None:
            raise RuntimeError(
                "El modelo no ha sido entrenado."
            )

        user_id = int(user_id)

        candidates = list(candidates)

        # Usuario sin historial de entrenamiento.
        if user_id not in self.user_to_idx_:

            return self.fallback_.score(
                user_id,
                candidates
            )

        u = self.user_to_idx_[user_id]

        item_indices = np.array([
            self.item_to_idx_[int(item_id)]
            for item_id in candidates
        ], dtype=int)

        predictions = (
            self.global_mean_
            + self.user_bias_[u]
            + self.item_bias_[item_indices]
            + self.Q_[item_indices] @ self.P_[u]
        )

        return predictions


    def count_parameters(self):

        if self.P_ is None:
            raise RuntimeError(
                "El modelo no ha sido entrenado."
            )

        return int(
            self.P_.size
            + self.Q_.size
            + self.user_bias_.size
            + self.item_bias_.size
        )

    def save(self, path):

        if self.P_ is None:
            raise RuntimeError(
                "No hay un modelo entrenado."
            )

        payload = {
            "n_factors": self.n_factors,
            "learning_rate": self.learning_rate,
            "regularization": self.regularization,
            "epochs": self.epochs,
            "seed": self.seed,

            "global_mean": self.global_mean_,

            "user_to_idx": self.user_to_idx_,
            "item_to_idx": self.item_to_idx_,

            "P": self.P_.tolist(),
            "Q": self.Q_.tolist(),

            "user_bias": self.user_bias_.tolist(),
            "item_bias": self.item_bias_.tolist(),

            "history": self.history_,

            "fallback_scores": self.fallback_.scores_
        }

        path.write_text(
            json.dumps(
                payload,
                indent=2,
                allow_nan=False
            ),
            encoding="utf-8"
        )


    @classmethod
    def load(cls, path):

        payload = json.loads(
            path.read_text(encoding="utf-8")
        )

        model = cls(
            n_factors=payload["n_factors"],
            learning_rate=payload["learning_rate"],
            regularization=payload["regularization"],
            epochs=payload["epochs"],
            seed=payload["seed"]
        )

        model.global_mean_ = payload["global_mean"]

        model.user_to_idx_ = {
            int(key): int(value)
            for key, value
            in payload["user_to_idx"].items()
        }

        model.item_to_idx_ = {
            int(key): int(value)
            for key, value
            in payload["item_to_idx"].items()
        }

        model.P_ = np.array(
            payload["P"],
            dtype=float
        )

        model.Q_ = np.array(
            payload["Q"],
            dtype=float
        )

        model.user_bias_ = np.array(
            payload["user_bias"],
            dtype=float
        )

        model.item_bias_ = np.array(
            payload["item_bias"],
            dtype=float
        )

        model.history_ = payload["history"]

        model.fallback_ = PopularityRecommender(
            strategy="positive_count",
            alpha=0
        )

        model.fallback_.scores_ = {
            int(key): float(value)
            for key, value
            in payload["fallback_scores"].items()
        }

        return model
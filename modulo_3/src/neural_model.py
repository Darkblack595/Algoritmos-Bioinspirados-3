import json

import numpy as np
import pandas as pd


PREFERENCE_COLUMNS = [
    "Pref_adventure",
    "Pref_beach",
    "Pref_city",
    "Pref_historical",
    "Pref_nature"
]

USER_COLUMNS = PREFERENCE_COLUMNS + [
    "NumberOfAdults",
    "NumberOfChildren"
]

ITEM_COLUMNS = [
    "Type_adventure",
    "Type_beach",
    "Type_city",
    "Type_historical",
    "Type_nature"
]


def sigmoid(z):

    z = np.asarray(z, dtype=float)

    return np.exp(
        -np.logaddexp(0, -z)
    )


def relu(z):

    return np.maximum(0, z)

#Preparación de las características

class NeuralFeatureEncoder:

    def fit(self, train, users, catalog):

        profiles = users.set_index("UserID")

        train_user_ids = sorted(
            train["UserID"].unique()
        )

        train_profiles = profiles.loc[
            train_user_ids,
            USER_COLUMNS[-2:]
        ].to_numpy(dtype=float)

        # Ajustar la normalización exclusivamente
        # con usuarios presentes en entrenamiento.
        self.mean_ = train_profiles.mean(axis=0)

        self.scale_ = train_profiles.std(axis=0)

        self.scale_ = np.where(
            self.scale_ == 0,
            1.0,
            self.scale_
        )

        # El índice cero representa usuarios
        # desconocidos por el modelo.
        self.user_to_idx_ = {
            int(user_id): index
            for index, user_id in enumerate(
                train_user_ids,
                start=1
            )
        }

        self.item_to_idx_ = {
            int(item_id): index
            for index, item_id in enumerate(
                sorted(catalog["ItemID"].unique())
            )
        }

        self.user_features_ = {
            int(user_id): self.encode_profile(
                row[USER_COLUMNS].to_numpy(
                    dtype=float
                )
            )
            for user_id, row in profiles.iterrows()
        }

        indexed_catalog = catalog.set_index(
            "ItemID"
        )

        item_ids = list(
            self.item_to_idx_.keys()
        )

        self.item_features_ = (
            indexed_catalog.loc[
                item_ids,
                ITEM_COLUMNS
            ].to_numpy(dtype=float)
        )

        return self


    def encode_profile(self, profile):

        profile = np.asarray(
            profile,
            dtype=float
        ).copy()

        if profile.shape != (7,):
            raise ValueError(
                "El perfil debe contener 7 valores."
            )

        # Solo normalizar adultos y niños.
        profile[-2:] = (
            profile[-2:] - self.mean_
        ) / self.scale_

        return profile


    def transform_pairs(self, pairs):

        user_ids = pairs["UserID"].tolist()

        item_ids = pairs["ItemID"].tolist()

        u = np.array([
            self.user_to_idx_.get(
                int(user_id), 0
            )
            for user_id in user_ids
        ], dtype=int)

        i = np.array([
            self.item_to_idx_[int(item_id)]
            for item_id in item_ids
        ], dtype=int)

        user_content = np.stack([
            self.user_features_[int(user_id)]
            for user_id in user_ids
        ])

        item_content = self.item_features_[i]

        return u, i, user_content, item_content

#Optimizador

class AdamOptimizer:

    def __init__(
        self,
        learning_rate=0.003,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8
    ):

        self.learning_rate = learning_rate

        self.beta1 = beta1
        self.beta2 = beta2

        self.epsilon = epsilon

        self.t = 0

        self.m = {}
        self.v = {}


    def step(self, parameters, gradients):

        self.t += 1

        for name, parameter in parameters.items():

            gradient = gradients[name]

            if name not in self.m:

                self.m[name] = np.zeros_like(
                    parameter
                )

                self.v[name] = np.zeros_like(
                    parameter
                )

            self.m[name] = (
                self.beta1 * self.m[name]
                + (1 - self.beta1) * gradient
            )

            self.v[name] = (
                self.beta2 * self.v[name]
                + (1 - self.beta2) * gradient ** 2
            )

            m_hat = self.m[name] / (
                1 - self.beta1 ** self.t
            )

            v_hat = self.v[name] / (
                1 - self.beta2 ** self.t
            )

            parameter -= (
                self.learning_rate
                * m_hat
                / (
                    np.sqrt(v_hat)
                    + self.epsilon
                )
            )

#Red neuronal híbrida

class HybridNeuralRecommender:

    def __init__(
        self,
        user_embedding_dim=2,
        item_embedding_dim=2,
        hidden_units=8,
        learning_rate=0.003,
        regularization=0.001,
        batch_size=64,
        epochs=100,
        user_mask_probability=0.3,
        class_weighting=True,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        seed=100
    ):

        self.settings = dict(locals())
        self.settings.pop("self")

        if min(
            user_embedding_dim,
            item_embedding_dim,
            hidden_units,
            batch_size,
            epochs
        ) < 1:
            raise ValueError(
                "Las dimensiones deben ser positivas."
            )

        if not 0 <= user_mask_probability <= 1:
            raise ValueError(
                "Probabilidad de enmascaramiento inválida."
            )

        if learning_rate <= 0 or regularization < 0:
            raise ValueError(
                "Hiperparámetros de optimización inválidos."
            )

        self.encoder_ = None
        self.params_ = {}
        self.history_ = []

        self.positive_weight_ = 1.0

        self.rng_ = np.random.default_rng(seed)


    def initialize_parameters(self):

        settings = self.settings

        n_users = len(
            self.encoder_.user_to_idx_
        ) + 1

        n_items = len(
            self.encoder_.item_to_idx_
        )

        du = settings["user_embedding_dim"]
        di = settings["item_embedding_dim"]

        h = settings["hidden_units"]

        input_dim = du + di + 7 + 5

        self.params_ = {

            "P": self.rng_.normal(
                0, 0.1,
                size=(n_users, du)
            ),

            "Q": self.rng_.normal(
                0, 0.1,
                size=(n_items, di)
            ),

            "W1": self.rng_.normal(
                0,
                np.sqrt(2 / input_dim),
                size=(input_dim, h)
            ),

            "b1": np.zeros(h),

            "W2": self.rng_.normal(
                0,
                np.sqrt(1 / h),
                size=(h, 1)
            ),

            "b2": np.zeros(1)
        }

        # Vector reservado para usuarios nuevos.
        self.params_["P"][0] = 0.0

    def forward(
        self,
        u,
        i,
        user_content,
        item_content,
        training=False
    ):

        params = self.params_

        u = np.asarray(u, dtype=int).copy()

        i = np.asarray(i, dtype=int)

        if training:

            masked = self.rng_.random(
                len(u)
            ) < self.settings[
                "user_mask_probability"
            ]

            u[masked] = 0

        user_embeddings = params["P"][u]

        item_embeddings = params["Q"][i]

        X = np.concatenate(
            [
                user_embeddings,
                item_embeddings,
                user_content,
                item_content
            ],
            axis=1
        )

        Z1 = (
            X @ params["W1"]
            + params["b1"]
        )

        H = relu(Z1)

        logits = (
            H @ params["W2"]
            + params["b2"]
        ).reshape(-1)

        predictions = sigmoid(logits)

        cache = {
            "u": u,
            "i": i,
            "X": X,
            "Z1": Z1,
            "H": H,
            "logits": logits,
            "predictions": predictions
        }

        return predictions, cache

    def loss_and_gradients(self, cache, y):

        params = self.params_

        y = np.asarray(
            y, dtype=float
        ).reshape(-1)

        u = cache["u"]
        i = cache["i"]

        X = cache["X"]
        Z1 = cache["Z1"]
        H = cache["H"]

        logits = cache["logits"]

        predictions = cache["predictions"]

        batch_size = len(y)

        reg = self.settings["regularization"]

        weights = np.where(
            y == 1,
            self.positive_weight_,
            1.0
        )

        # BCE calculada directamente desde
        # los logits para estabilidad numérica.
        individual_loss = (
            np.logaddexp(0, logits)
            - y * logits
        )

        data_loss = np.mean(
            weights * individual_loss
        )

        regularized = [
            "P", "Q", "W1", "W2"
        ]

        penalty = 0.5 * reg * sum(
            np.sum(params[name] ** 2)
            for name in regularized
        )

        loss = data_loss + penalty

        # Gradiente respecto a los logits.
        dZ2 = (
            weights * (predictions - y)
            / batch_size
        ).reshape(-1, 1)

        gradients = {}

        # Capa de salida.
        gradients["W2"] = H.T @ dZ2

        gradients["b2"] = dZ2.sum(axis=0)

        # Propagar hacia la capa oculta.
        dH = dZ2 @ params["W2"].T

        dZ1 = dH * (Z1 > 0)

        # Gradientes de la capa oculta.
        gradients["W1"] = X.T @ dZ1

        gradients["b1"] = dZ1.sum(axis=0)

        # Gradiente respecto al vector de entrada.
        dX = dZ1 @ params["W1"].T

        du = self.settings[
            "user_embedding_dim"
        ]

        di = self.settings[
            "item_embedding_dim"
        ]

        gradients["P"] = np.zeros_like(
            params["P"]
        )

        gradients["Q"] = np.zeros_like(
            params["Q"]
        )

        # Acumular gradientes de embeddings.
        np.add.at(
            gradients["P"],
            u,
            dX[:, :du]
        )

        np.add.at(
            gradients["Q"],
            i,
            dX[:, du:du + di]
        )

        # Regularización L2.
        for name in regularized:

            gradients[name] += (
                reg * params[name]
            )

        # No entrenar el embedding desconocido.
        gradients["P"][0] = 0.0

        return float(loss), gradients

    def fit(
        self,
        train,
        users,
        catalog,
        epoch_callback=None
    ):

        if train.empty:
            raise ValueError(
                "Entrenamiento vacío."
            )

        self.rng_ = np.random.default_rng(
            self.settings["seed"]
        )

        self.encoder_ = (
            NeuralFeatureEncoder().fit(
                train,
                users,
                catalog
            )
        )

        self.initialize_parameters()

        u, i, user_content, item_content = (
            self.encoder_.transform_pairs(train)
        )

        y = train["Relevant"].to_numpy(
            dtype=float
        )

        if set(np.unique(y)) != {0, 1}:
            raise ValueError(
                "Se necesitan ejemplos de ambas clases."
            )

        if self.settings["class_weighting"]:

            self.positive_weight_ = float(
                (y == 0).sum()
                / (y == 1).sum()
            )

        else:

            self.positive_weight_ = 1.0

        optimizer = AdamOptimizer(
            learning_rate=self.settings[
                "learning_rate"
            ],
            beta1=self.settings["beta1"],
            beta2=self.settings["beta2"],
            epsilon=self.settings["epsilon"]
        )

        self.history_ = []

        batch_size = self.settings["batch_size"]

        for epoch in range(
            self.settings["epochs"]
        ):

            order = self.rng_.permutation(
                len(y)
            )

            for start in range(
                0, len(y), batch_size
            ):

                batch = order[
                    start:start + batch_size
                ]

                _, cache = self.forward(
                    u[batch],
                    i[batch],
                    user_content[batch],
                    item_content[batch],
                    training=True
                )

                _, gradients = (
                    self.loss_and_gradients(
                        cache,
                        y[batch]
                    )
                )

                optimizer.step(
                    self.params_,
                    gradients
                )

                # Mantener fijo el vector desconocido.
                self.params_["P"][0] = 0.0

            # Medir el desempeño al final de la época.
            predictions, cache = self.forward(
                u,
                i,
                user_content,
                item_content,
                training=False
            )

            loss, _ = (
                self.loss_and_gradients(
                    cache, y
                )
            )

            unweighted_bce = np.mean(
                np.logaddexp(
                    0, cache["logits"]
                ) - y * cache["logits"]
            )

            if not np.isfinite(loss):
                raise FloatingPointError(
                    "La red produjo una pérdida inválida."
                )

            record = {
                "Epoch": epoch + 1,
                "TrainLoss": loss,
                "TrainBCE": float(
                    unweighted_bce
                ),
                "MeanScore": float(
                    predictions.mean()
                )
            }

            self.history_.append(record)

            if epoch_callback is not None:

                should_stop = epoch_callback(
                    self, record
                )

                if should_stop:
                    break

        return self

    def score(
        self,
        user_id,
        candidates
    ):

        if self.encoder_ is None:
            raise RuntimeError(
                "El modelo no ha sido entrenado."
            )

        user_id = int(user_id)

        if user_id not in (
            self.encoder_.user_features_
        ):
            raise ValueError(
                "Perfil desconocido. Utiliza score_new."
            )

        user_index = (
            self.encoder_.user_to_idx_.get(
                user_id, 0
            )
        )

        profile = (
            self.encoder_.user_features_[user_id]
        )

        return self._score_profile(
            user_index,
            profile,
            candidates
        )


    def score_new(
        self,
        profile,
        candidates
    ):

        encoded_profile = (
            self.encoder_.encode_profile(profile)
        )

        return self._score_profile(
            0,
            encoded_profile,
            candidates
        )


    def _score_profile(
        self,
        user_index,
        profile,
        candidates
    ):

        candidates = list(candidates)

        if not candidates:

            return np.array([], dtype=float)

        i = np.array([
            self.encoder_.item_to_idx_[
                int(item_id)
            ]
            for item_id in candidates
        ], dtype=int)

        u = np.full(
            len(i),
            user_index,
            dtype=int
        )

        user_content = np.repeat(
            np.asarray(profile).reshape(1, -1),
            len(i),
            axis=0
        )

        item_content = (
            self.encoder_.item_features_[i]
        )

        scores, _ = self.forward(
            u,
            i,
            user_content,
            item_content,
            training=False
        )

        return scores


    def count_parameters(self):

        if not self.params_:
            raise RuntimeError(
                "No existen parámetros ajustados."
            )

        stored = sum(
            parameter.size
            for parameter in self.params_.values()
        )

        fixed = self.settings[
            "user_embedding_dim"
        ]

        return int(stored - fixed)

    def save(self, path):

        if not self.params_:
            raise RuntimeError(
                "No hay un modelo ajustado."
            )

        encoder = self.encoder_

        payload = {
            "settings": self.settings,

            "parameters": {
                name: value.tolist()
                for name, value
                in self.params_.items()
            },

            "positive_weight": (
                self.positive_weight_
            ),

            "history": self.history_,

            "encoder": {

                "mean": encoder.mean_.tolist(),

                "scale": encoder.scale_.tolist(),

                "user_to_idx": (
                    encoder.user_to_idx_
                ),

                "item_to_idx": (
                    encoder.item_to_idx_
                ),

                "user_features": {
                    str(user_id): features.tolist()
                    for user_id, features
                    in encoder.user_features_.items()
                },

                "item_features": (
                    encoder.item_features_.tolist()
                )
            }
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
            path.read_text(
                encoding="utf-8"
            )
        )

        model = cls(
            **payload["settings"]
        )

        model.params_ = {
            name: np.array(
                value,
                dtype=float
            )
            for name, value
            in payload["parameters"].items()
        }

        model.positive_weight_ = (
            payload["positive_weight"]
        )

        model.history_ = payload["history"]

        encoder = NeuralFeatureEncoder()

        saved = payload["encoder"]

        encoder.mean_ = np.array(
            saved["mean"],
            dtype=float
        )

        encoder.scale_ = np.array(
            saved["scale"],
            dtype=float
        )

        encoder.user_to_idx_ = {
            int(key): int(value)
            for key, value
            in saved["user_to_idx"].items()
        }

        encoder.item_to_idx_ = {
            int(key): int(value)
            for key, value
            in saved["item_to_idx"].items()
        }

        encoder.user_features_ = {
            int(key): np.array(
                value,
                dtype=float
            )
            for key, value
            in saved["user_features"].items()
        }

        encoder.item_features_ = np.array(
            saved["item_features"],
            dtype=float
        )

        model.encoder_ = encoder

        return model
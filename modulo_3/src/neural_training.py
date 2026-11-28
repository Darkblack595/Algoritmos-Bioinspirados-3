import numpy as np

from .evaluation import (
    build_history,
    get_candidates,
    get_ground_truth,
    rank_candidates,
    ranking_metrics
)

from .neural_model import HybridNeuralRecommender

#Monitorización eficiente de NDCG

class NDCGMonitor:

    def __init__(
        self,
        train,
        evaluation_data,
        catalog,
        k
    ):

        self.k = k

        history = build_history(train)

        truth = get_ground_truth(
            evaluation_data
        )

        catalog_ids = catalog["ItemID"].tolist()

        self.cases = []

        for user_id, relevant in sorted(
            truth.items()
        ):

            candidates = get_candidates(
                user_id,
                catalog_ids,
                history
            )

            if not relevant.issubset(candidates):

                raise ValueError(
                    "Positivos fuera del catálogo candidato."
                )

            self.cases.append(
                (user_id, candidates, relevant)
            )

        if not self.cases:

            raise ValueError(
                "No existen usuarios evaluables."
            )


    def evaluate(self, model):

        values = []

        for user_id, candidates, relevant in self.cases:

            scores = model.score(
                user_id,
                candidates
            )

            ranking = rank_candidates(
                candidates,
                scores
            )

            metrics = ranking_metrics(
                ranking,
                relevant,
                self.k
            )

            values.append(
                metrics["NDCG"]
            )

        return float(np.mean(values))

#Clase para parada temprana

class EarlyStopping:

    def __init__(
        self,
        patience=25,
        min_delta=0.0001,
        min_epochs=40
    ):

        if patience < 1 or min_epochs < 1:
            raise ValueError(
                "Patience y min_epochs deben ser positivos."
            )

        if min_delta < 0:
            raise ValueError(
                "min_delta no puede ser negativo."
            )

        self.patience = patience
        self.min_delta = min_delta
        self.min_epochs = min_epochs

        self.best_score = -np.inf
        self.reference_score = -np.inf

        self.best_epoch = None
        self.best_params = None

        self.wait = 0


    def update(self, model, score, epoch):

        if not np.isfinite(score):

            raise FloatingPointError(
                "Métrica de validación inválida."
            )

        # Guardar el máximo real observado.
        if score > self.best_score:

            self.best_score = float(score)

            self.best_epoch = int(epoch)

            self.best_params = {
                name: value.copy()
                for name, value
                in model.params_.items()
            }

        # Reiniciar la paciencia únicamente
        # ante una mejora suficiente.
        if score > (
            self.reference_score
            + self.min_delta
        ):

            self.reference_score = float(score)

            self.wait = 0

        else:

            self.wait += 1

        return (
            epoch >= self.min_epochs
            and self.wait >= self.patience
        )


    def restore(self, model):

        if self.best_params is None:

            raise RuntimeError(
                "No existe un checkpoint."
            )

        model.params_ = {
            name: value.copy()
            for name, value
            in self.best_params.items()
        }

#Entrenamiento con parada temprana
def train_with_early_stopping(
    params,
    train,
    users,
    catalog,
    warm_monitor,
    cold_monitor,
    config
):

    settings = config["neural_search"]

    stopper = EarlyStopping(
        patience=settings["patience"],
        min_delta=settings["min_delta"],
        min_epochs=settings["min_epochs"]
    )

    weight = settings["warm_weight"]

    if not 0 <= weight <= 1:
        raise ValueError(
            "warm_weight debe estar entre cero y uno."
        )

    model = HybridNeuralRecommender(
        **params
    )

    def callback(current_model, record):

        warm = warm_monitor.evaluate(
            current_model
        )

        cold = cold_monitor.evaluate(
            current_model
        )

        joint = (
            weight * warm
            + (1 - weight) * cold
        )

        record["WarmNDCG"] = warm
        record["ColdNDCG"] = cold
        record["JointNDCG"] = joint

        should_stop = stopper.update(
            current_model,
            warm,
            record["Epoch"]
        )

        record["BestWarmNDCG"] = (
            stopper.best_score
        )

        record["PatienceCounter"] = stopper.wait

        return should_stop

    model.fit(
        train,
        users,
        catalog,
        epoch_callback=callback
    )

    executed_epochs = len(model.history_)

    # Recuperar los mejores parámetros.
    stopper.restore(model)

    restored_warm = warm_monitor.evaluate(
        model
    )

    restored_cold = cold_monitor.evaluate(
        model
    )

    # Comprobar que la restauración fue correcta.
    np.testing.assert_allclose(
        restored_warm,
        stopper.best_score,
        rtol=0,
        atol=1e-12
    )

    metadata = {
        "BestEpoch": stopper.best_epoch,
        "ExecutedEpochs": executed_epochs,
        "WarmNDCG": restored_warm,
        "ColdNDCG": restored_cold,
        "JointNDCG": (
            weight * restored_warm
            + (1 - weight) * restored_cold
        ),
        "Parameters": model.count_parameters()
    }

    return model, metadata


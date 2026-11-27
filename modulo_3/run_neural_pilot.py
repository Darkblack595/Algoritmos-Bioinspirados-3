from time import perf_counter

import numpy as np
import pandas as pd

from src.data_analysis import (
    ROOT_DIR,
    load_config
)

from src.processed_data import (
    load_processed_data
)

from src.neural_model import (
    HybridNeuralRecommender
)

from src.evaluation import (
    evaluate_model
)


def main():

    start = perf_counter()

    config = load_config()

    results_dir = (
        ROOT_DIR / config["results_dir"]
    )

    models_dir = (
        ROOT_DIR / config["models_dir"]
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    models_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Cargar datos procesados.

    data = load_processed_data("train")

    train = data["train"]
    users = data["users"]
    catalog = data["catalog"]

    validation = load_processed_data(
        "validation"
    )["validation"]

    cold_validation = load_processed_data(
        "cold_validation"
    )["cold_validation"]

    # 2. Crear la arquitectura inicial.

    model = HybridNeuralRecommender(
        **config["neural_model"]
    )

    # 3. Registrar métricas por época.

    def monitor_epoch(current_model, record):

        for name, partition in [
            ("Warm", validation),
            ("Cold", cold_validation)
        ]:

            summary, _, _ = evaluate_model(
                current_model,
                train,
                partition,
                catalog,
                [config["top_k"]],
                config["few_interactions_threshold"]
            )

            selected = summary[
                summary["Segment"] == "All"
            ].iloc[0]

            record[f"{name}NDCG"] = float(
                selected["NDCG"]
            )

        if (
            record["Epoch"] == 1
            or record["Epoch"] % 10 == 0
        ):

            print(
                f"Época {record['Epoch']:3d} | "
                f"Loss: {record['TrainLoss']:.5f} | "
                f"Warm NDCG: {record['WarmNDCG']:.5f} | "
                f"Cold NDCG: {record['ColdNDCG']:.5f}"
            )

        # El experimento piloto no utiliza
        # parada temprana.
        return False

    # 4. Entrenamiento.

    fit_start = perf_counter()

    model.fit(
        train,
        users,
        catalog,
        epoch_callback=monitor_epoch
    )

    fit_time = perf_counter() - fit_start

    # 5. Guardar historial de aprendizaje.

    learning = pd.DataFrame(
        model.history_
    )

    learning.to_csv(
        results_dir /
        "aprendizaje_neuronal_piloto.csv",
        index=False
    )

    # 6. Evaluar el modelo final del piloto.

    summaries = []

    for split, partition in [
        ("validation", validation),
        ("cold_validation", cold_validation)
    ]:

        summary, details, recommendations = (
            evaluate_model(
                model,
                train,
                partition,
                catalog,
                config["evaluation_k"],
                config["few_interactions_threshold"]
            )
        )

        summary.insert(0, "Split", split)

        summary.insert(
            0, "Model", "NeuralPilot"
        )

        summaries.append(summary)

        details.to_csv(
            results_dir /
            f"neuronal_piloto_{split}_usuarios.csv",
            index=False
        )

        recommendations.to_csv(
            results_dir /
            f"neuronal_piloto_{split}_ranking.csv",
            index=False
        )

    metrics = pd.concat(
        summaries,
        ignore_index=True
    )

    metrics.to_csv(
        results_dir /
        "metricas_neuronal_piloto.csv",
        index=False
    )

    # 7. Guardar y recuperar el modelo.

    model_path = (
        models_dir / "neural_pilot.json"
    )

    model.save(model_path)

    restored = HybridNeuralRecommender.load(
        model_path
    )

    candidates = catalog["ItemID"].tolist()

    example_warm = int(
        train["UserID"].iloc[0]
    )

    example_cold = int(
        cold_validation["UserID"].iloc[0]
    )

    for user_id in [
        example_warm,
        example_cold
    ]:

        np.testing.assert_allclose(
            model.score(user_id, candidates),
            restored.score(user_id, candidates),
            rtol=0,
            atol=1e-12
        )

    # 8. Guardar información del experimento.

    metadata = pd.DataFrame([{
        "Parameters": model.count_parameters(),
        "PositiveWeight": model.positive_weight_,
        "Epochs": len(model.history_),
        "FitTimeSeconds": fit_time,
        "TotalTimeSeconds": (
            perf_counter() - start
        )
    }])

    metadata.to_csv(
        results_dir /
        "presupuesto_neuronal_piloto.csv",
        index=False
    )

    print("\nInformación del modelo:")

    print(metadata.to_string(index=False))

    print("\nResultados principales:")

    print(
        metrics[
            (metrics["K"] == config["top_k"])
            & (metrics["Segment"] == "All")
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
import argparse

from itertools import product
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

from src.baseline_models import (
    MatrixFactorizationRecommender
)

from src.evaluation import (
    evaluate_model
)


def generate_configurations(settings):

    configurations = [
        {
            **settings["bias_only"],
            "epochs": settings["epochs"]
        }
    ]

    combinations = product(
        settings["factor_dimensions"],
        settings["learning_rates"],
        settings["regularizations"]
    )

    for factors, lr, reg in combinations:

        configurations.append({
            "n_factors": factors,
            "learning_rate": lr,
            "regularization": reg,
            "epochs": settings["epochs"]
        })

    return configurations


def select_metric(summary, config):

    selected = summary.loc[
        (summary["K"] == config["top_k"])
        & (summary["Segment"] == "All")
    ].iloc[0]

    return selected

def search_configurations(
    train,
    validation,
    catalog,
    config
):

    settings = config["matrix_factorization"]

    configurations = generate_configurations(
        settings
    )

    records = []

    for number, params in enumerate(
        configurations,
        start=1
    ):

        for seed in settings["search_seeds"]:

            start = perf_counter()

            model = (
                MatrixFactorizationRecommender(
                    **params,
                    seed=seed
                ).fit(
                    train,
                    catalog
                )
            )

            fit_time = perf_counter() - start

            summary, _, _ = evaluate_model(
                model,
                train,
                validation,
                catalog,
                [config["top_k"]],
                config["few_interactions_threshold"]
            )

            selected = select_metric(
                summary,
                config
            )

            records.append({
                "Configuration": number,
                "Seed": seed,
                **params,

                "Precision": selected["Precision"],
                "Recall": selected["Recall"],
                "NDCG": selected["NDCG"],
                "Coverage": selected["Coverage"],

                "Parameters": model.count_parameters(),

                "FinalTrainRMSE": (
                    model.history_[-1]["TrainRMSE"]
                ),

                "FitTimeSeconds": fit_time,

                "TotalTimeSeconds": (
                    perf_counter() - start
                )
            })

        print(
            f"Configuración {number}/"
            f"{len(configurations)} completada."
        )

    details = pd.DataFrame(records)

    summary = details.groupby(
        [
            "Configuration",
            "n_factors",
            "learning_rate",
            "regularization",
            "epochs"
        ],
        as_index=False
    ).agg(
        Runs=("Seed", "count"),

        Precision=("Precision", "mean"),
        Recall=("Recall", "mean"),
        NDCG=("NDCG", "mean"),
        Coverage=("Coverage", "mean"),

        NDCGStd=("NDCG", "std"),
        Parameters=("Parameters", "first"),

        MeanTrainRMSE=("FinalTrainRMSE", "mean"),

        TotalFitTimeSeconds=(
            "FitTimeSeconds", "sum"
        ),

        TotalTimeSeconds=(
            "TotalTimeSeconds", "sum"
        )
    )

    summary = summary.sort_values(
        [
            config["selection_metric"],
            "Parameters",
            "Configuration"
        ],
        ascending=[False, True, True]
    ).reset_index(drop=True)

    return summary, details, configurations

def evaluate_selected_configuration(
    params,
    train,
    validation,
    cold_validation,
    catalog,
    config,
    results_dir,
    models_dir
):

    settings = config["matrix_factorization"]

    seed_settings = config["training_seeds"]

    seeds = list(range(
        seed_settings["start"],
        seed_settings["start"]
        + seed_settings["count"]
    ))

    final_seed = settings["final_model_seed"]

    if final_seed not in seeds:
        raise ValueError(
            "La semilla final debe estar incluida "
            "entre las semillas de evaluación."
        )

    all_metrics = []
    all_histories = []
    run_records = []

    for seed in seeds:

        start = perf_counter()

        model = (
            MatrixFactorizationRecommender(
                **params,
                seed=seed
            ).fit(
                train,
                catalog
            )
        )

        fit_time = perf_counter() - start

        history = pd.DataFrame(
            model.history_
        )

        history.insert(0, "Seed", seed)

        all_histories.append(history)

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

            summary.insert(0, "Seed", seed)
            summary.insert(0, "Split", split)

            summary.insert(
                0,
                "Model",
                "MatrixFactorization"
            )

            all_metrics.append(summary)

            # Resultados del modelo que se guardará.
            if seed == final_seed:

                details.to_csv(
                    results_dir /
                    f"factorizacion_{split}_usuarios.csv",
                    index=False
                )

                recommendations.to_csv(
                    results_dir /
                    f"factorizacion_{split}_ranking.csv",
                    index=False
                )

        # Guardar cada modelo para evaluación posterior.
        model_path = (
            models_dir /
            f"matrix_factorization_seed_{seed}.json"
        )

        model.save(model_path)

        if seed == final_seed:

            final_path = (
                models_dir /
                "matrix_factorization.json"
            )

            model.save(final_path)

            restored = (
                MatrixFactorizationRecommender.load(
                    final_path
                )
            )

            example_user = int(
                train["UserID"].iloc[0]
            )

            item_ids = catalog["ItemID"].tolist()

            np.testing.assert_allclose(
                model.score(
                    example_user,
                    item_ids
                ),
                restored.score(
                    example_user,
                    item_ids
                ),
                rtol=0,
                atol=1e-12
            )

        run_records.append({
            "Seed": seed,
            "Parameters": model.count_parameters(),
            "FitTimeSeconds": fit_time,
            "TotalTimeSeconds": (
                perf_counter() - start
            )
        })

        print(f"Semilla {seed} completada.")

    metrics = pd.concat(
        all_metrics,
        ignore_index=True
    )

    histories = pd.concat(
        all_histories,
        ignore_index=True
    )

    metrics.to_csv(
        results_dir /
        "metricas_factorizacion_semillas.csv",
        index=False
    )

    histories.to_csv(
        results_dir /
        "aprendizaje_factorizacion.csv",
        index=False
    )

    pd.DataFrame(run_records).to_csv(
        results_dir /
        "tiempos_factorizacion.csv",
        index=False
    )

    # Media, desviación estándar, mínimo y máximo.
    grouped = metrics.groupby(
        ["Model", "Split", "K", "Segment"]
    )

    metric_columns = [
        "Precision",
        "Recall",
        "NDCG",
        "Coverage"
    ]

    statistics = grouped[metric_columns].agg(
        ["mean", "std", "min", "max"]
    )

    statistics.columns = [
        f"{metric}_{statistic}"
        for metric, statistic
        in statistics.columns
    ]

    statistics["Runs"] = grouped.size()

    statistics = statistics.reset_index()

    statistics.to_csv(
        results_dir /
        "variabilidad_factorizacion.csv",
        index=False
    )

    # Métricas correspondientes al modelo guardado.
    representative = metrics[
        metrics["Seed"] == final_seed
    ].copy()

    representative = representative.drop(
        columns="Seed"
    )

    representative.to_csv(
        results_dir /
        "metricas_factorizacion.csv",
        index=False
    )

    return statistics

def main():

    experiment_start = perf_counter()

    parser = argparse.ArgumentParser(
        description=(
            "Experimento de factorización de matrices"
        )
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Evaluar el modelo guardado sin entrenar."
    )

    args = parser.parse_args()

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

    train_data = load_processed_data("train")

    train = train_data["train"]
    catalog = train_data["catalog"]

    validation = load_processed_data(
        "validation"
    )["validation"]

    cold_validation = load_processed_data(
        "cold_validation"
    )["cold_validation"]

    if args.demo:

        model = (
            MatrixFactorizationRecommender.load(
                models_dir /
                "matrix_factorization.json"
            )
        )

        for name, partition in [
            ("validation", validation),
            ("cold_validation", cold_validation)
        ]:

            summary, _, _ = evaluate_model(
                model,
                train,
                partition,
                catalog,
                config["evaluation_k"],
                config["few_interactions_threshold"]
            )

            print(f"\nPartición: {name}")

            print(
                summary[
                    summary["Segment"] == "All"
                ].to_string(index=False)
            )

        print(
            "\nTiempo de demostración:",
            round(
                perf_counter() - experiment_start,
                4
            ),
            "segundos"
        )

        return

    # Búsqueda de hiperparámetros.
    search, details, configurations = (
        search_configurations(
            train,
            validation,
            catalog,
            config
        )
    )

    search.to_csv(
        results_dir /
        "busqueda_factorizacion.csv",
        index=False
    )

    details.to_csv(
        results_dir /
        "busqueda_factorizacion_corridas.csv",
        index=False
    )

    best = search.iloc[0]

    best_index = int(
        best["Configuration"]
    ) - 1

    best_params = configurations[best_index]

    print("\nMejor configuración:")

    print(best.to_string())

    # Evaluación de variabilidad.
    statistics = evaluate_selected_configuration(
        best_params,
        train,
        validation,
        cold_validation,
        catalog,
        config,
        results_dir,
        models_dir
    )

    print("\nResultados de las 30 semillas:")

    print(
        statistics[
            (statistics["K"] == config["top_k"])
            & (statistics["Segment"] == "All")
        ].to_string(index=False)
    )

    total_time = (
        perf_counter() - experiment_start
    )

    pd.DataFrame([{
        "Configurations": len(configurations),
        "SearchRuns": len(details),
        "FinalRuns": config["training_seeds"]["count"],
        "ExperimentTimeSeconds": total_time
    }]).to_csv(
        results_dir /
        "presupuesto_factorizacion.csv",
        index=False
    )

    print(
        "\nTiempo total del experimento:",
        round(total_time, 4),
        "segundos"
    )


if __name__ == "__main__":
    main()
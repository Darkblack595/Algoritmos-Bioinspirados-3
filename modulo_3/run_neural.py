import argparse
import json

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

from src.neural_training import (
    NDCGMonitor,
    train_with_early_stopping
)

from src.evaluation import (
    evaluate_model
)

#Configuraciones
def generate_configurations(config):

    base = config["neural_model"].copy()

    settings = config["neural_search"]

    base.pop("seed", None)

    base["epochs"] = settings["max_epochs"]

    configurations = []

    for modification in settings["configurations"]:

        params = {
            **base,
            **modification
        }

        configurations.append(params)

    return configurations

#Búsqueda experimental
def search_configurations(
    train,
    users,
    catalog,
    warm_monitor,
    cold_monitor,
    config
):

    configurations = generate_configurations(
        config
    )

    seeds = config["neural_search"][
        "search_seeds"
    ]

    records = []

    for number, params in enumerate(
        configurations,
        start=1
    ):

        for seed in seeds:

            start = perf_counter()

            model, metadata = (
                train_with_early_stopping(
                    {**params, "seed": seed},
                    train,
                    users,
                    catalog,
                    warm_monitor,
                    cold_monitor,
                    config
                )
            )

            elapsed = perf_counter() - start

            records.append({
                "Configuration": number,
                "Seed": seed,

                **params,
                **metadata,

                "TrainLossAtBestEpoch": (
                    model.history_[
                        metadata["BestEpoch"] - 1
                    ]["TrainLoss"]
                ),

                "TrainingTimeSeconds": elapsed
            })

            print(
                f"Configuración {number}/"
                f"{len(configurations)} | "
                f"Semilla {seed} | "
                f"Warm: {metadata['WarmNDCG']:.5f} | "
                f"Cold: {metadata['ColdNDCG']:.5f} | "
                f"Mejor época: {metadata['BestEpoch']} | "
                f"Tiempo: {elapsed:.2f}s",
                flush=True
            )

    details = pd.DataFrame(records)

    summary = details.groupby(
        "Configuration",
        as_index=False
    ).agg(

        Runs=("Seed", "count"),

        WarmNDCG=("WarmNDCG", "mean"),
        WarmNDCGStd=("WarmNDCG", "std"),

        ColdNDCG=("ColdNDCG", "mean"),
        ColdNDCGStd=("ColdNDCG", "std"),

        JointNDCG=("JointNDCG", "mean"),

        MeanBestEpoch=("BestEpoch", "mean"),

        MeanExecutedEpochs=(
            "ExecutedEpochs", "mean"
        ),

        Parameters=("Parameters", "first"),

        TotalTimeSeconds=(
            "TrainingTimeSeconds", "sum"
        )
    )

    hyperparameters = pd.DataFrame([
        {
            "Configuration": number,
            **params
        }
        for number, params in enumerate(
            configurations,
            start=1
        )
    ])

    summary = summary.merge(
        hyperparameters,
        on="Configuration",
        validate="one_to_one"
    )

    # Selección principal: NDCG warm promedio.
    summary = summary.sort_values(
        [
            "WarmNDCG",
            "Parameters",
            "Configuration"
        ],
        ascending=[False, True, True]
    ).reset_index(drop=True)

    return summary, details, configurations

#Entrenamiento con 30 semillas
def evaluate_selected_configuration(
    params,
    train,
    users,
    catalog,
    validation,
    cold_validation,
    warm_monitor,
    cold_monitor,
    config,
    results_dir,
    models_dir
):

    seed_settings = config["training_seeds"]

    seeds = list(range(
        seed_settings["start"],
        seed_settings["start"]
        + seed_settings["count"]
    ))

    final_seed = config["neural_search"][
        "final_model_seed"
    ]

    if final_seed not in seeds:

        raise ValueError(
            "La semilla representativa debe "
            "pertenecer a las semillas finales."
        )

    all_metrics = []
    all_histories = []
    run_records = []

    for seed in seeds:

        start = perf_counter()

        model, metadata = (
            train_with_early_stopping(
                {**params, "seed": seed},
                train,
                users,
                catalog,
                warm_monitor,
                cold_monitor,
                config
            )
        )

        fit_time = perf_counter() - start

        history = pd.DataFrame(
            model.history_
        )

        history.insert(0, "Seed", seed)

        history["BestEpoch"] = metadata[
            "BestEpoch"
        ]

        all_histories.append(history)

        # Evaluar el checkpoint restaurado.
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
                    config[
                        "few_interactions_threshold"
                    ]
                )
            )

            summary.insert(0, "Seed", seed)
            summary.insert(0, "Split", split)

            summary.insert(
                0, "Model", "HybridNeural"
            )

            all_metrics.append(summary)

            # Conservar los rankings representativos.
            if seed == final_seed:

                details.to_csv(
                    results_dir /
                    f"neuronal_{split}_usuarios.csv",
                    index=False
                )

                recommendations.to_csv(
                    results_dir /
                    f"neuronal_{split}_ranking.csv",
                    index=False
                )

        # Guardar todas las instancias entrenadas.
        model.save(
            models_dir /
            f"hybrid_neural_seed_{seed}.json"
        )

        if seed == final_seed:

            path = (
                models_dir /
                "hybrid_neural.json"
            )

            model.save(path)

            restored = (
                HybridNeuralRecommender.load(
                    path
                )
            )

            item_ids = catalog["ItemID"].tolist()

            for user_id in [
                int(train["UserID"].iloc[0]),
                int(cold_validation["UserID"].iloc[0])
            ]:

                np.testing.assert_allclose(
                    model.score(
                        user_id, item_ids
                    ),
                    restored.score(
                        user_id, item_ids
                    ),
                    rtol=0,
                    atol=1e-12
                )

        run_records.append({
            "Seed": seed,

            **metadata,

            "FitTimeSeconds": fit_time,

            "TotalTimeSeconds": (
                perf_counter() - start
            )
        })

        print(
            f"Semilla final {seed} | "
            f"Warm: {metadata['WarmNDCG']:.5f} | "
            f"Cold: {metadata['ColdNDCG']:.5f} | "
            f"Épocas: {metadata['ExecutedEpochs']}",
            flush=True
        )

    metrics = pd.concat(
        all_metrics,
        ignore_index=True
    )

    histories = pd.concat(
        all_histories,
        ignore_index=True
    )

    runs = pd.DataFrame(run_records)

    metrics.to_csv(
        results_dir /
        "metricas_neuronal_semillas.csv",
        index=False
    )

    histories.to_csv(
        results_dir /
        "aprendizaje_neuronal.csv",
        index=False
    )

    runs.to_csv(
        results_dir /
        "tiempos_neuronal.csv",
        index=False
    )

    grouped = metrics.groupby(
        ["Model", "Split", "K", "Segment"]
    )

    statistics = grouped[
        ["Precision", "Recall", "NDCG", "Coverage"]
    ].agg(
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
        "variabilidad_neuronal.csv",
        index=False
    )

    representative = metrics.loc[
        metrics["Seed"] == final_seed
    ].drop(
        columns="Seed"
    )

    representative.to_csv(
        results_dir /
        "metricas_neuronal.csv",
        index=False
    )

    return statistics, runs

#Demostración
def run_demo(
    config,
    train,
    catalog,
    validation,
    cold_validation,
    models_dir
):

    model = HybridNeuralRecommender.load(
        models_dir / "hybrid_neural.json"
    )

    print("\nArquitectura seleccionada:")

    print(
        json.dumps(
            model.settings,
            indent=2
        )
    )

    print(
        "\nParámetros entrenables:",
        model.count_parameters()
    )

    for split, partition in [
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

        print(f"\nPartición: {split}")

        print(
            summary[
                summary["Segment"] == "All"
            ].to_string(index=False)
        )

def main():

    experiment_start = perf_counter()

    parser = argparse.ArgumentParser(
        description=(
            "Optimización del recomendador neuronal"
        )
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Evaluar el modelo sin reentrenar."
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

    if args.demo:

        run_demo(
            config,
            train,
            catalog,
            validation,
            cold_validation,
            models_dir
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

    # 1. Crear monitores reutilizables.

    warm_monitor = NDCGMonitor(
        train,
        validation,
        catalog,
        config["top_k"]
    )

    cold_monitor = NDCGMonitor(
        train,
        cold_validation,
        catalog,
        config["top_k"]
    )

    # 2. Búsqueda de hiperparámetros.

    search_start = perf_counter()

    search, details, configurations = (
        search_configurations(
            train,
            users,
            catalog,
            warm_monitor,
            cold_monitor,
            config
        )
    )

    search_time = (
        perf_counter() - search_start
    )

    search.to_csv(
        results_dir /
        "busqueda_neuronal.csv",
        index=False
    )

    details.to_csv(
        results_dir /
        "busqueda_neuronal_corridas.csv",
        index=False
    )

    best = search.iloc[0]

    best_index = int(
        best["Configuration"]
    ) - 1

    best_params = configurations[best_index]

    print("\nMejor configuración warm:")

    print(best.to_string())

    # Análisis complementario conjunto.
    best_joint = search.sort_values(
        [
            "JointNDCG",
            "Parameters",
            "Configuration"
        ],
        ascending=[False, True, True]
    ).iloc[0]

    print(
        "\nMejor configuración según "
        "el indicador conjunto:"
    )

    print(best_joint.to_string())

    # 3. Registrar la configuración ganadora.

    selected = {
        "Configuration": int(
            best["Configuration"]
        ),

        "SelectionCriterion": "WarmNDCG",

        "Parameters": best_params,

        "EarlyStopping": {
            key: config["neural_search"][key]
            for key in [
                "max_epochs",
                "min_epochs",
                "patience",
                "min_delta"
            ]
        },

        "RepresentativeSeed": config[
            "neural_search"
        ]["final_model_seed"],

        "BestJointConfiguration": int(
            best_joint["Configuration"]
        )
    }

    (
        results_dir /
        "configuracion_neuronal_seleccionada.json"
    ).write_text(
        json.dumps(
            selected,
            indent=2
        ),
        encoding="utf-8"
    )

    # 4. Evaluación de las 30 semillas.

    final_start = perf_counter()

    statistics, runs = (
        evaluate_selected_configuration(
            best_params,
            train,
            users,
            catalog,
            validation,
            cold_validation,
            warm_monitor,
            cold_monitor,
            config,
            results_dir,
            models_dir
        )
    )

    final_time = (
        perf_counter() - final_start
    )

    print("\nResultados de las semillas finales:")

    print(
        statistics[
            (statistics["K"] == config["top_k"])
            & (statistics["Segment"] == "All")
        ].to_string(index=False)
    )

    # 5. Registrar presupuesto experimental.

    budget = pd.DataFrame([{
        "Configurations": len(configurations),

        "SearchRuns": len(details),

        "FinalRuns": len(runs),

        "SearchTimeSeconds": search_time,

        "FinalTimeSeconds": final_time,

        "SearchExecutedEpochs": (
            details["ExecutedEpochs"].sum()
        ),

        "FinalExecutedEpochs": (
            runs["ExecutedEpochs"].sum()
        ),

        "ExperimentTimeSeconds": (
            perf_counter() - experiment_start
        )
    }])

    budget.to_csv(
        results_dir /
        "presupuesto_neuronal.csv",
        index=False
    )

    print("\nPresupuesto experimental:")

    print(budget.to_string(index=False))


if __name__ == "__main__":
    main()
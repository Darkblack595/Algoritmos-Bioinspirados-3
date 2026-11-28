import argparse
import hashlib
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

from src.baseline_models import (
    PopularityRecommender,
    MatrixFactorizationRecommender
)

from src.neural_model import (
    HybridNeuralRecommender
)

from src.evaluation import evaluate_model

from src.final_evaluation import (
    evaluate_random_reference,
    analyze_exposure
)


METRICS = [
    "Precision",
    "Recall",
    "NDCG",
    "Coverage"
]


def model_inventory(config, models_dir, demo):

    seed_settings = config["training_seeds"]

    seeds = list(range(
        seed_settings["start"],
        seed_settings["start"]
        + seed_settings["count"]
    ))

    inventory = [
        (
            "Popularity",
            -1,
            PopularityRecommender,
            models_dir / "popularity.json"
        )
    ]

    families = [
        (
            "MatrixFactorization",
            "matrix_factorization",
            MatrixFactorizationRecommender,
            config["matrix_factorization"][
                "final_model_seed"
            ]
        ),
        (
            "HybridNeural",
            "hybrid_neural",
            HybridNeuralRecommender,
            config["neural_search"][
                "final_model_seed"
            ]
        )
    ]

    for name, prefix, model_class, final_seed in families:

        selected_seeds = (
            [final_seed] if demo else seeds
        )

        for seed in selected_seeds:

            inventory.append((
                name,
                seed,
                model_class,
                models_dir /
                f"{prefix}_seed_{seed}.json"
            ))

    for _, _, _, path in inventory:

        if not path.is_file():
            raise FileNotFoundError(path)

    return inventory

#Función para evaluación
def evaluate_instance(
    model,
    name,
    seed,
    train,
    partition,
    split,
    catalog,
    config
):

    start = perf_counter()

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

    elapsed = perf_counter() - start

    concentration, exposure = analyze_exposure(
        recommendations,
        train,
        catalog
    )

    frames = [
        summary,
        details,
        recommendations,
        concentration,
        exposure
    ]

    for frame in frames:

        frame.insert(0, "Seed", seed)
        frame.insert(0, "Split", split)
        frame.insert(0, "Model", name)

    timing = {
        "Model": name,
        "Seed": seed,
        "Split": split,
        "EvaluationSeconds": elapsed,
        "EvaluableUsers": (
            details["UserID"].nunique()
        )
    }

    return (
        summary,
        details,
        recommendations,
        concentration,
        exposure,
        timing
    )

#Resumen de variabilidad
def summarize_runs(
    results,
    columns,
    group_columns
):

    grouped = results.groupby(
        group_columns
    )

    summary = grouped[columns].agg(
        ["mean", "std", "min", "max"]
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary["Runs"] = grouped.size()

    summary = summary.reset_index()

    # Popularidad es determinista.
    # Su variabilidad por inicialización es cero.
    deterministic = (
        summary["Model"] == "Popularity"
    )

    std_columns = [
        column
        for column in summary.columns
        if column.endswith("_std")
    ]

    summary.loc[
        deterministic,
        std_columns
    ] = 0.0

    return summary

def main():

    experiment_start = perf_counter()

    parser = argparse.ArgumentParser(
        description="Evaluación definitiva de recomendadores"
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Evaluar solamente los modelos representativos."
    )

    args = parser.parse_args()

    config = load_config()

    models_dir = ROOT_DIR / config["models_dir"]

    output_dir = (
        ROOT_DIR
        / config["results_dir"]
        / "final"
    )

    if not args.demo:

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # 1. Cargar entrenamiento.

    data = load_processed_data("train")

    train = data["train"]
    catalog = data["catalog"]

    # 2. Cargar las particiones definitivas.

    partitions = {
        split: load_processed_data(split)[split]
        for split in ["test", "cold_test"]
    }

    # 3. Comprobar el inventario de modelos.

    inventory = model_inventory(
        config,
        models_dir,
        args.demo
    )

    if not args.demo:

        assert len(inventory) == (
            1 + 2 * config["training_seeds"]["count"]
        )

    # 4. Preparar almacenamiento.

    metrics_list = []
    details_list = []
    rankings_list = []
    concentration_list = []
    exposure_list = []
    timing_list = []
    manifest = []

    representative_seeds = {
        "Popularity": -1,

        "MatrixFactorization": config[
            "matrix_factorization"
        ]["final_model_seed"],

        "HybridNeural": config[
            "neural_search"
        ]["final_model_seed"]
    }

    # 5. Evaluar los modelos almacenados.

    for name, seed, model_class, path in inventory:

        model = model_class.load(path)

        manifest.append({
            "Model": name,
            "Seed": seed,
            "File": path.name,
            "SHA256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        })

        for split, partition in partitions.items():

            (
                summary,
                details,
                rankings,
                concentration,
                exposure,
                timing
            ) = evaluate_instance(
                model,
                name,
                seed,
                train,
                partition,
                split,
                catalog,
                config
            )

            metrics_list.append(summary)
            details_list.append(details)
            rankings_list.append(rankings)

            concentration_list.append(
                concentration
            )

            exposure_list.append(exposure)
            timing_list.append(timing)

        print(
            f"{name} | Semilla {seed}: evaluado.",
            flush=True
        )

    # 6. Consolidar resultados.

    metrics = pd.concat(
        metrics_list,
        ignore_index=True
    )

    details = pd.concat(
        details_list,
        ignore_index=True
    )

    rankings = pd.concat(
        rankings_list,
        ignore_index=True
    )

    concentration = pd.concat(
        concentration_list,
        ignore_index=True
    )

    exposure = pd.concat(
        exposure_list,
        ignore_index=True
    )

    # 7. Seleccionar las instancias representativas.

    def representative(frame):

        selected = (
            frame["Seed"]
            == frame["Model"].map(
                representative_seeds
            )
        )

        return frame.loc[selected].copy()

    representative_metrics = representative(
        metrics
    )

    print("\nModelos representativos:")

    print(
        representative_metrics.loc[
            (representative_metrics["K"]
             == config["top_k"])
            & (
                representative_metrics["Segment"]
                == "All"
            )
        ].to_string(index=False)
    )

    if args.demo:

        print(
            "\nTiempo de demostración:",
            perf_counter() - experiment_start,
            "segundos"
        )

        return

    # 8. Calcular referencia aleatoria.

    random_summaries = []
    random_details = []

    for split, partition in partitions.items():

        summary, individual = (
            evaluate_random_reference(
                train,
                partition,
                catalog,
                config["evaluation_k"],
                config["few_interactions_threshold"]
            )
        )

        for frame in [summary, individual]:

            frame.insert(0, "Split", split)

            frame.insert(
                0, "Model", "RandomExpected"
            )

        random_summaries.append(summary)
        random_details.append(individual)

    random_summary = pd.concat(
        random_summaries,
        ignore_index=True
    )

    random_individual = pd.concat(
        random_details,
        ignore_index=True
    )

    # 9. Calcular variabilidad entre semillas.

    variability = summarize_runs(
        metrics,
        METRICS,
        ["Model", "Split", "K", "Segment"]
    )

    concentration_variability = summarize_runs(
        concentration,
        [
            "Coverage",
            "HHI",
            "FirstPositionHHI",
            "MaxExposureShare",
            "ARP",
            "AveragePositivePopularity"
        ],
        ["Model", "Split", "K"]
    )

    exposure_variability = summarize_runs(
        exposure,
        [
            "Recommendations",
            "FirstPositions",
            "ExposureShare",
            "FirstPositionShare"
        ],
        ["Model", "Split", "K", "ItemID", "Name"]
    )

    # 10. Guardar resultados definitivos.

    tables = {
        "metricas_prueba_semillas": metrics,

        "variabilidad_prueba": variability,

        "metricas_prueba_representativas":
            representative_metrics,

        "metricas_prueba_usuarios": details,

        "rankings_prueba": rankings,

        "concentracion_prueba": concentration,

        "variabilidad_concentracion":
            concentration_variability,

        "exposicion_destinos": exposure,

        "variabilidad_exposicion":
            exposure_variability,

        "referencia_aleatoria": random_summary,

        "referencia_aleatoria_usuarios":
            random_individual,

        "tiempos_evaluacion":
            pd.DataFrame(timing_list),

        "inventario_modelos":
            pd.DataFrame(manifest)
    }

    for name, table in tables.items():

        table.to_csv(
            output_dir / f"{name}.csv",
            index=False
        )

    # 11. Documentar el protocolo empleado.

    processed_dir = (
        ROOT_DIR / config["processed_data_dir"]
    )

    protocol = {
        "SelectionK": config["top_k"],

        "EvaluationK": config["evaluation_k"],

        "RepresentativeSeeds":
            representative_seeds,

        "RelevanceThreshold":
            config["relevance_threshold"],

        "FewInteractionsThreshold":
            config["few_interactions_threshold"],

        "SelectionCriterion": "WarmNDCG",

        "ModelsEvaluated": len(inventory),

        "Retraining": False,

        "ProcessedMetadataSHA256":
            hashlib.sha256(
                (
                    processed_dir / "metadata.json"
                ).read_bytes()
            ).hexdigest(),

        "ConfigSHA256":
            hashlib.sha256(
                (
                    ROOT_DIR / "modulo_3/config.json"
                ).read_bytes()
            ).hexdigest(),

        "TotalSeconds":
            perf_counter() - experiment_start
    }

    (
        output_dir / "protocolo_evaluacion.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8"
    )

    print("\nEvaluación definitiva completada.")

    print(
        variability.loc[
            (variability["K"]
             == config["top_k"])
            & (variability["Segment"] == "All")
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
from time import perf_counter

import pandas as pd

from src.data_analysis import (
    ROOT_DIR,
    load_config
)

from src.processed_data import (
    load_processed_data
)

from src.baseline_models import (
    PopularityRecommender
)

from src.evaluation import (
    evaluate_model
)


def main():

    experiment_start = perf_counter()

    config = load_config()

    results_dir = ROOT_DIR / config["results_dir"]
    models_dir = ROOT_DIR / config["models_dir"]

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cargar las particiones autorizadas.

    train_data = load_processed_data("train")

    train = train_data["train"]
    catalog = train_data["catalog"]

    validation = load_processed_data(
        "validation"
    )["validation"]

    cold_validation = load_processed_data(
        "cold_validation"
    )["cold_validation"]

    # 2. Configuración experimental.

    k_values = config["evaluation_k"]
    selection_k = config["top_k"]

    selection_metric = config["selection_metric"]

    search_results = []
    fitted_models = []

    # 3. Evaluar las configuraciones.

    for index, params in enumerate(
        config["popularity_search"],
        start=1
    ):

        start = perf_counter()

        model = PopularityRecommender(
            **params
        ).fit(
            train,
            catalog
        )

        fit_time = perf_counter() - start

        summary, _, _ = evaluate_model(
            model,
            train,
            validation,
            catalog,
            k_values,
            config["few_interactions_threshold"]
        )

        selected = summary.loc[
            (summary["K"] == selection_k)
            & (summary["Segment"] == "All")
        ].iloc[0]

        row = {
            "Configuration": index,
            **params,
            "Precision": selected["Precision"],
            "Recall": selected["Recall"],
            "NDCG": selected["NDCG"],
            "Coverage": selected["Coverage"],
            "FitTimeSeconds": fit_time,
            "TotalTimeSeconds": (
                perf_counter() - start
            )
        }

        search_results.append(row)
        fitted_models.append(model)

        print(
            f"Configuración {index}: "
            f"{params} | "
            f"NDCG@{selection_k} = "
            f"{selected['NDCG']:.6f}"
        )

    # 4. Seleccionar la mejor configuración.

    search = pd.DataFrame(search_results)

    search = search.sort_values(
        [selection_metric, "Configuration"],
        ascending=[False, True]
    ).reset_index(drop=True)

    best = search.iloc[0]

    best_index = int(
        best["Configuration"]
    ) - 1

    best_model = fitted_models[best_index]

    search.to_csv(
        results_dir / "busqueda_popularidad.csv",
        index=False
    )

    # 5. Evaluar la configuración seleccionada.

    summaries = []

    for split_name, partition in [
        ("validation", validation),
        ("cold_validation", cold_validation)
    ]:

        summary, details, recommendations = (
            evaluate_model(
                best_model,
                train,
                partition,
                catalog,
                k_values,
                config["few_interactions_threshold"]
            )
        )

        summary.insert(0, "Split", split_name)
        summary.insert(0, "Model", "Popularity")

        summaries.append(summary)

        details.to_csv(
            results_dir /
            f"popularidad_{split_name}_usuarios.csv",
            index=False
        )

        recommendations.to_csv(
            results_dir /
            f"popularidad_{split_name}_ranking.csv",
            index=False
        )

    validation_results = pd.concat(
        summaries,
        ignore_index=True
    )

    validation_results.to_csv(
        results_dir / "metricas_popularidad.csv",
        index=False
    )

    # 6. Guardar estadísticas y modelo.

    best_model.statistics_.merge(
        catalog[["ItemID", "Name"]],
        on="ItemID",
        validate="one_to_one"
    ).to_csv(
        results_dir /
        "puntuaciones_popularidad.csv",
        index=False
    )

    model_path = (
        models_dir / "popularity.json"
    )

    best_model.save(model_path)

    # 7. Verificar la carga del modelo.

    restored = PopularityRecommender.load(
        model_path
    )

    assert (
        restored.scores_ == best_model.scores_
    )

    print("\nConfiguración seleccionada:")

    print(best.to_string())

    print("\nResultados de validación:")

    print(
        validation_results[
            validation_results["Segment"] == "All"
        ].to_string(index=False)
    )

    print(
        "\nTiempo total del experimento:",
        round(
            perf_counter() - experiment_start,
            4
        ),
        "segundos"
    )


if __name__ == "__main__":
    main()
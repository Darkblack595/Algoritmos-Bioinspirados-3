import json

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
    PopularityRecommender,
    MatrixFactorizationRecommender
)

from src.neural_model import (
    HybridNeuralRecommender
)

from src.evaluation import evaluate_model

from src.business_analysis import (
    PreferenceRecommender,
    select_example_users,
    explain_example_users,
    simulate_route_capacity,
    build_campaign_audience,
    summarize_campaign,
    simulate_campaign_conversions
)

def compare_cold_strategies(
    models,
    train,
    catalog,
    partitions,
    config
):

    summaries = []
    individuals = []
    rankings = []

    for split, partition in partitions.items():

        for name, model in models.items():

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

            for frame in [
                summary,
                details,
                recommendations
            ]:

                frame.insert(0, "Split", split)
                frame.insert(0, "Model", name)

            summaries.append(summary)
            individuals.append(details)
            rankings.append(recommendations)

    return (
        pd.concat(summaries, ignore_index=True),
        pd.concat(individuals, ignore_index=True),
        pd.concat(rankings, ignore_index=True)
    )

def run_capacity_scenarios(
    exposure,
    catalog,
    config
):

    settings = config[
        "business_analysis"
    ]["route_capacity"]

    capacities = {
        int(key): float(value)
        for key, value
        in settings["capacity_by_item"].items()
    }

    summaries = []
    details = []

    for rate in settings["conversion_rates"]:

        summary, table = simulate_route_capacity(
            exposure=exposure,
            catalog=catalog,
            k=config["top_k"],
            monthly_users=settings["monthly_users"],
            warm_fraction=settings["warm_fraction"],
            conversion_rate=rate,
            average_party_size=settings["average_party_size"],
            capacity_by_item=capacities
        )

        for frame in [summary, table]:

            frame.insert(0, "ConversionRate", rate)

        summaries.append(summary)
        details.append(table)

    return (
        pd.concat(summaries, ignore_index=True),
        pd.concat(details, ignore_index=True)
    )

def main():

    start = perf_counter()

    config = load_config()

    settings = config["business_analysis"]

    results_dir = ROOT_DIR / config["results_dir"]

    final_dir = results_dir / "final"

    output_dir = results_dir / "business"

    models_dir = ROOT_DIR / config["models_dir"]

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Cargar datos y modelos.

    data = load_processed_data("train")

    train = data["train"]
    users = data["users"]
    catalog = data["catalog"]

    cold_validation = load_processed_data(
        "cold_validation"
    )["cold_validation"]

    cold_test = load_processed_data(
        "cold_test"
    )["cold_test"]

    popularity = PopularityRecommender.load(
        models_dir / "popularity.json"
    )

    factorization = MatrixFactorizationRecommender.load(
        models_dir / "matrix_factorization.json"
    )

    neural = HybridNeuralRecommender.load(
        models_dir / "hybrid_neural.json"
    )

    preference = PreferenceRecommender(
        users,
        catalog,
        popularity,
        epsilon=settings["preference_epsilon"]
    )

    # 2. Comparación cold start.

    cold_models = {
        "Popularity": popularity,
        "PreferenceMatch": preference,
        "HybridNeural": neural
    }

    cold_metrics, cold_details, cold_rankings = (
        compare_cold_strategies(
            cold_models,
            train,
            catalog,
            {
                "cold_validation": cold_validation,
                "cold_test": cold_test
            },
            config
        )
    )

    # 3. Perfiles representativos.

    examples = select_example_users(
        train,
        users,
        cold_validation,
        seed=settings["example_seed"]
    )

    example_history, example_recommendations = (
        explain_example_users(
            examples,
            train,
            catalog,
            {
                "Popularity": popularity,
                "MatrixFactorization": factorization,
                "HybridNeural": neural,
                "PreferenceMatch": preference
            },
            config["top_k"]
        )
    )

    # 4. Simulación de capacidad:
    # promedio entre semillas.

    exposure = pd.read_csv(
        final_dir / "variabilidad_exposicion.csv"
    )

    capacity_summary, capacity_details = (
        run_capacity_scenarios(
            exposure,
            catalog,
            config
        )
    )

    # 5. Simulación de capacidad:
    # modelos representativos.

    representative_seeds = {
        "Popularity": -1,

        "MatrixFactorization": config[
            "matrix_factorization"
        ]["final_model_seed"],

        "HybridNeural": config[
            "neural_search"
        ]["final_model_seed"]
    }

    raw_exposure = pd.read_csv(
        final_dir / "exposicion_destinos.csv"
    )

    representative_exposure = (
        raw_exposure.loc[
            raw_exposure["Seed"]
            == raw_exposure["Model"].map(
                representative_seeds
            )
        ].rename(columns={
            "FirstPositionShare":
                "FirstPositionShare_mean"
        })
    )

    rep_capacity_summary, rep_capacity_details = (
        run_capacity_scenarios(
            representative_exposure,
            catalog,
            config
        )
    )

    # 6. Selección de campaña.

    audience = build_campaign_audience(
        train,
        users,
        catalog,
        neural,
        config["top_k"]
    )

    campaign_summary, selected, selected_audience = (
        summarize_campaign(
            audience,
            catalog,
            settings["campaign_month"]
        )
    )

    campaign_conversions = simulate_campaign_conversions(
        selected_audience,
        settings["campaign_scenarios"]
    )

    # 7. Almacenar resultados.

    tables = {
        "estrategias_cold": cold_metrics,
        "estrategias_cold_usuarios": cold_details,
        "estrategias_cold_rankings": cold_rankings,

        "perfiles_ejemplo": examples,
        "historial_perfiles_ejemplo": example_history,
        "recomendaciones_perfiles_ejemplo":
            example_recommendations,

        "capacidad_promedio_resumen": capacity_summary,
        "capacidad_promedio_destinos": capacity_details,

        "capacidad_representativa_resumen":
            rep_capacity_summary,

        "capacidad_representativa_destinos":
            rep_capacity_details,

        "segmentos_campana": campaign_summary,
        "audiencia_campana": selected_audience,
        "conversiones_campana": campaign_conversions
    }

    for name, table in tables.items():

        table.to_csv(
            output_dir / f"{name}.csv",
            index=False
        )

    campaign = {
        "ItemID": int(selected["ItemID"]),
        "Destination": str(selected["Name"]),
        "Type": str(selected["Type"]),
        "Month": settings["campaign_month"],

        "CompatibleUsers": int(
            selected["CompatibleUsers"]
        ),

        "PriorityUsers": int(
            selected["PriorityUsers"]
        ),

        "WarmUsers": int(
            selected["WarmUsers"]
        ),

        "ColdUsers": int(
            selected["ColdUsers"]
        ),

        "SelectionCriterion": (
            "Season compatibility, "
            "compatible audience size, "
            "neural priority audience, item ID"
        ),

        "ConversionRatesAreHypothetical": True
    }

    (output_dir / "campana_seleccionada.json").write_text(
        json.dumps(campaign, indent=2),
        encoding="utf-8"
    )

    # 8. Mostrar resultados principales.

    print("\nESTRATEGIAS COLD START")

    print(
        cold_metrics.loc[
            (cold_metrics["K"] == config["top_k"])
            & (cold_metrics["Segment"] == "All")
        ].to_string(index=False)
    )

    print("\nCAPACIDAD: PROMEDIO ENTRE SEMILLAS")

    print(
        capacity_summary.to_string(index=False)
    )

    print("\nCAPACIDAD: MODELOS REPRESENTATIVOS")

    print(
        rep_capacity_summary.to_string(index=False)
    )

    print("\nCAMPAÑA SELECCIONADA")

    print(
        json.dumps(campaign, indent=2)
    )

    print("\nCONVERSIONES HIPOTÉTICAS")

    print(
        campaign_conversions.loc[
            campaign_conversions["Segment"]
            == "All compatible users"
        ].to_string(index=False)
    )

    print(
        "\nTiempo total:",
        round(perf_counter() - start, 4),
        "segundos"
    )


if __name__ == "__main__":
    main()
from src.data_analysis import (
    ROOT_DIR,
    load_config,
    load_data,
    validate_data,
    build_interactions,
    enrich_interactions,
    interaction_statistics,
    interaction_counts,
    plot_interaction_counts,
    concentration_analysis,
    analyze_destination_replicas
)

from src.preference_analysis import (
    add_preference_features,
    analyze_ratings,
    analyze_preference_match,
    analyze_match_satisfaction,
    analyze_popularity,
    analyze_family_preferences,
    analyze_rating_aggregation
)

import numpy as np
import seaborn as sns


def main():
    config = load_config()

    np.random.seed(config["seed"])
    sns.set_theme(style="whitegrid")

    results_dir = ROOT_DIR / config["results_dir"]
    figures_dir = ROOT_DIR / config["figures_dir"]

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Carga y validación.
    data = load_data(config)

    validation = validate_data(data)

    # 2. Construcción de interacciones.
    interactions = build_interactions(data)

    enriched = enrich_interactions(
        interactions,
        data,
        config
    )

    # 3. Estadísticas generales.
    statistics = interaction_statistics(
        interactions,
        data
    )

    # 4. Distribución de interacciones.
    user_counts, destination_counts, segments = (
        interaction_counts(
            interactions,
            data,
            config
        )
    )

    plot_interaction_counts(
        user_counts,
        destination_counts,
        figures_dir
    )

    # 5. Concentración de destinos.
    concentration = concentration_analysis(
        destination_counts,
        figures_dir
    )

    # 6. Diagnóstico de destinos replicados.
    replicas, granularity = (
        analyze_destination_replicas(
            enriched,
            data
        )
    )

        # 7. Análisis de preferencias.
    preference_data = add_preference_features(
        enriched
    )

    ratings_summary, rating_frequencies = (
        analyze_ratings(
            preference_data,
            figures_dir
        )
    )

    preference_summary, preference_types = (
        analyze_preference_match(
            preference_data,
            data,
            figures_dir
        )
    )

    satisfaction_summary, satisfaction_combined = (
        analyze_match_satisfaction(
            preference_data,
            figures_dir
        )
    )

    popularity_summary, popularity_by_name = (
        analyze_popularity(
            preference_data,
            data,
            figures_dir
        )
    )

    family_summary, family_types = (
        analyze_family_preferences(
            preference_data,
            figures_dir
        )
    )

    aggregation_summary, aggregation_strategies = (
        analyze_rating_aggregation(
            preference_data,
            config
        )
    )

        # 8. Almacenamiento de resultados.
    tables = {
        "integridad_referencial": validation,
        "estadisticas_interacciones": statistics,
        "segmentos_usuarios": segments,
        "concentracion_destinos": concentration,
        "replicas_destinos": replicas.reset_index(),
        "comparacion_granularidad": granularity,

        "resumen_calificaciones": ratings_summary,
        "frecuencia_calificaciones": rating_frequencies,

        "compatibilidad_preferencias": preference_summary,
        "preferencias_por_tipo": preference_types,

        "satisfaccion_preferencias": satisfaction_summary,
        "satisfaccion_combinada": satisfaction_combined,

        "correlacion_popularidad": popularity_summary,
        "popularidad_por_lugar": popularity_by_name,

        "resumen_grupos_familiares": family_summary,
        "preferencias_grupos_familiares": family_types,

        "diagnostico_agregacion": aggregation_summary,
        "estrategias_agregacion": aggregation_strategies
    }

    for name, table in tables.items():

        print("\n" + "=" * 70)
        print(name.upper())
        print("=" * 70)

        print(table.to_string(index=False))

        table.to_csv(
            results_dir / f"{name}.csv",
            index=False
        )

    print("\nAnálisis exploratorio completado.")
    print("Resultados:", results_dir)
    print("Figuras:", figures_dir)


if __name__ == "__main__":
    main()
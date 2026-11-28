import pandas as pd

from src.data_analysis import (
    ROOT_DIR,
    load_config
)

from src.evaluation_plots import (
    plot_ranking_metrics,
    plot_factorization_learning,
    plot_factorization_search,
    plot_baseline_variability
)


def main():

    config = load_config()

    results_dir = (
        ROOT_DIR / config["results_dir"]
    )

    figures_dir = (
        ROOT_DIR / config["figures_dir"]
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    popularity = pd.read_csv(
        results_dir / "metricas_popularidad.csv"
    )

    factorization = pd.read_csv(
        results_dir / "metricas_factorizacion.csv"
    )

    results = pd.concat(
        [popularity, factorization],
        ignore_index=True
    )

    for split in [
        "validation",
        "cold_validation"
    ]:

        plot_ranking_metrics(
            results,
            split,
            figures_dir /
            f"baselines_{split}.png"
        )

        history = pd.read_csv(
        results_dir /
        "aprendizaje_factorizacion.csv"
    )

    search = pd.read_csv(
        results_dir /
        "busqueda_factorizacion.csv"
    )

    seed_metrics = pd.read_csv(
        results_dir /
        "metricas_factorizacion_semillas.csv"
    )

    plot_factorization_learning(
        history,
        figures_dir /
        "aprendizaje_factorizacion.png"
    )

    plot_factorization_search(
        search,
        figures_dir /
        "busqueda_factorizacion.png"
    )

    plot_baseline_variability(
        popularity,
        seed_metrics,
        config["top_k"],
        figures_dir /
        "variabilidad_baselines.png"
    )

    print("Figuras generadas correctamente.")


if __name__ == "__main__":
    main()
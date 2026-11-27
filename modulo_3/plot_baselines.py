import pandas as pd

from src.data_analysis import (
    ROOT_DIR,
    load_config
)

from src.evaluation_plots import (
    plot_ranking_metrics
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

    results = pd.read_csv(
        results_dir / "metricas_popularidad.csv"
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

    print("Figuras generadas correctamente.")


if __name__ == "__main__":
    main()
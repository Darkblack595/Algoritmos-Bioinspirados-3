import matplotlib.pyplot as plt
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

    history = pd.read_csv(
        results_dir /
        "aprendizaje_neuronal_piloto.csv"
    )

    # 1. Curvas de aprendizaje.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    axes[0].plot(
        history["Epoch"],
        history["TrainLoss"],
        label="Pérdida regularizada"
    )

    axes[0].plot(
        history["Epoch"],
        history["TrainBCE"],
        label="BCE sin ponderación"
    )

    axes[0].set_title(
        "Aprendizaje neuronal"
    )

    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Pérdida")
    axes[0].legend()

    axes[1].plot(
        history["Epoch"],
        history["WarmNDCG"],
        label="Warm start"
    )

    axes[1].plot(
        history["Epoch"],
        history["ColdNDCG"],
        label="Cold start"
    )

    axes[1].set_title(
        f"NDCG@{config['top_k']} de validación"
    )

    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("NDCG")
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    fig.tight_layout()

    fig.savefig(
        figures_dir /
        "aprendizaje_neuronal_piloto.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # 2. Comparación con las referencias.

    results = pd.concat(
        [
            pd.read_csv(
                results_dir /
                "metricas_popularidad.csv"
            ),

            pd.read_csv(
                results_dir /
                "metricas_factorizacion.csv"
            ),

            pd.read_csv(
                results_dir /
                "metricas_neuronal_piloto.csv"
            )
        ],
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
            f"comparacion_piloto_{split}.png"
        )

    print(
        "Figuras del experimento piloto generadas."
    )


if __name__ == "__main__":
    main()
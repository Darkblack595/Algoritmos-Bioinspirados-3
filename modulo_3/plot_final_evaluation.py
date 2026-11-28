import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_analysis import (
    ROOT_DIR,
    load_config
)

from src.processed_data import (
    load_processed_data
)


def plot_final_metrics(
    variability,
    random_reference,
    split,
    output_path
):

    data = variability.loc[
        (variability["Split"] == split)
        & (variability["Segment"] == "All")
    ]

    random = random_reference.loc[
        (random_reference["Split"] == split)
        & (random_reference["Segment"] == "All")
    ].sort_values("K")

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 9)
    )

    metrics = [
        "Precision",
        "Recall",
        "NDCG",
        "Coverage"
    ]

    for metric, ax in zip(
        metrics, axes.flat
    ):

        for model, group in data.groupby("Model"):

            group = group.sort_values("K")

            k = group["K"].to_numpy()

            mean = group[
                f"{metric}_mean"
            ].to_numpy()

            std = group[
                f"{metric}_std"
            ].to_numpy()

            line, = ax.plot(
                k,
                mean,
                marker="o",
                label=model
            )

            if model != "Popularity":

                ax.fill_between(
                    k,
                    np.clip(mean - std, 0, 1),
                    np.clip(mean + std, 0, 1),
                    color=line.get_color(),
                    alpha=0.12
                )

        if metric in random.columns:

            ax.plot(
                random["K"],
                random[metric],
                linestyle="--",
                color="gray",
                label="Esperanza aleatoria"
            )

        ax.set_title(f"{metric}@K")
        ax.set_xlabel("K")
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1.05)

        ax.set_xticks(
            sorted(data["K"].unique())
        )

        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    fig.suptitle(
        f"Comparación definitiva — {split}"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_final_variability(
    metrics,
    random_reference,
    k,
    output_path
):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for split, ax in zip(
        ["test", "cold_test"],
        axes
    ):

        data = metrics.loc[
            (metrics["Split"] == split)
            & (metrics["Segment"] == "All")
            & (metrics["K"] == k)
        ]

        stochastic = data.loc[
            data["Model"] != "Popularity"
        ]

        sns.boxplot(
            data=stochastic,
            x="Model",
            y="NDCG",
            ax=ax
        )

        sns.stripplot(
            data=stochastic,
            x="Model",
            y="NDCG",
            jitter=False,
            alpha=0.4,
            ax=ax
        )

        popularity = data.loc[
            data["Model"] == "Popularity",
            "NDCG"
        ].iloc[0]

        random = random_reference.loc[
            (random_reference["Split"] == split)
            & (random_reference["Segment"] == "All")
            & (random_reference["K"] == k),
            "NDCG"
        ].iloc[0]

        ax.axhline(
            popularity,
            linestyle="--",
            color="gray",
            label="Popularidad"
        )

        ax.axhline(
            random,
            linestyle=":",
            color="black",
            label="Esperanza aleatoria"
        )

        ax.set_ylim(0, 1)
        ax.set_title(split)
        ax.set_xlabel("Modelo")
        ax.set_ylabel(f"NDCG@{k}")
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_concentration(
    variability,
    split,
    output_path
):

    data = variability.loc[
        variability["Split"] == split
    ]

    metrics = [
        ("Coverage", "Cobertura del catálogo"),
        ("HHI", "Concentración de exposición"),
        ("ARP", "Popularidad promedio"),
        (
            "AveragePositivePopularity",
            "Popularidad positiva promedio"
        )
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 9)
    )

    for (metric, title), ax in zip(
        metrics, axes.flat
    ):

        for model, group in data.groupby("Model"):

            group = group.sort_values("K")

            ax.plot(
                group["K"],
                group[f"{metric}_mean"],
                marker="o",
                label=model
            )

        ax.set_title(title)
        ax.set_xlabel("K")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

        if metric in ["Coverage", "HHI"]:
            ax.set_ylim(0, 1.05)

        if metric == "HHI":

            ax.axhline(
                0.2,
                linestyle=":",
                color="gray",
                label="Distribución uniforme"
            )

            ax.legend(fontsize=8)

    fig.suptitle(
        f"Cobertura y concentración — {split}"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_destination_exposure(
    exposure,
    train,
    catalog,
    k,
    output_path
):

    popularity_order = (
        train.groupby("ItemID")["Relevant"]
        .sum()
        .reindex(
            catalog["ItemID"],
            fill_value=0
        )
        .sort_values(ascending=False)
        .index
    )

    names = (
        catalog.set_index("ItemID")
        .loc[popularity_order, "Name"]
        .tolist()
    )

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 10)
    )

    for split, ax in zip(
        ["test", "cold_test"],
        axes
    ):

        data = exposure.loc[
            (exposure["Split"] == split)
            & (exposure["K"] == k)
        ]

        sns.barplot(
            data=data,
            x="Name",
            y="ExposureShare_mean",
            hue="Model",
            order=names,
            errorbar=None,
            ax=ax
        )

        ax.axhline(
            1 / len(catalog),
            linestyle=":",
            color="gray"
        )

        ax.set_title(split)

        ax.set_xlabel(
            "Destinos ordenados por positivos de entrenamiento"
        )

        ax.set_ylabel("Cuota de exposición")

        ax.set_ylim(0, 1)

        ax.tick_params(
            axis="x",
            rotation=15
        )

        ax.legend()

    fig.suptitle(
        f"Exposición por destino — K = {k}"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def main():

    config = load_config()

    results_dir = (
        ROOT_DIR
        / config["results_dir"]
        / "final"
    )

    figures_dir = (
        ROOT_DIR
        / config["figures_dir"]
        / "final"
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    variability = pd.read_csv(
        results_dir /
        "variabilidad_prueba.csv"
    )

    random = pd.read_csv(
        results_dir /
        "referencia_aleatoria.csv"
    )

    metrics = pd.read_csv(
        results_dir /
        "metricas_prueba_semillas.csv"
    )

    concentration = pd.read_csv(
        results_dir /
        "variabilidad_concentracion.csv"
    )

    exposure = pd.read_csv(
        results_dir /
        "variabilidad_exposicion.csv"
    )

    for split in ["test", "cold_test"]:

        plot_final_metrics(
            variability,
            random,
            split,
            figures_dir /
            f"metricas_finales_{split}.png"
        )

        plot_concentration(
            concentration,
            split,
            figures_dir /
            f"concentracion_final_{split}.png"
        )

    plot_final_variability(
        metrics,
        random,
        config["top_k"],
        figures_dir /
        "variabilidad_final.png"
    )

    data = load_processed_data("train")

    plot_destination_exposure(
        exposure,
        data["train"],
        data["catalog"],
        config["top_k"],
        figures_dir /
        "exposicion_final_destinos.png"
    )

    print(
        "Figuras definitivas generadas."
    )


if __name__ == "__main__":
    main()
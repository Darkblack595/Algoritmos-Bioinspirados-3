import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd

def plot_ranking_metrics(
    results,
    split,
    output_path
):

    metrics = [
        "Precision",
        "Recall",
        "NDCG",
        "Coverage"
    ]

    data = results[
        (results["Split"] == split)
        & (results["Segment"] == "All")
    ]

    if data.empty:
        raise ValueError(
            f"No hay resultados para {split}."
        )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 8)
    )

    for metric, ax in zip(
        metrics,
        axes.flat
    ):

        for model, group in data.groupby("Model"):

            group = group.sort_values("K")

            ax.plot(
                group["K"],
                group[metric],
                marker="o",
                label=model
            )

        ax.set_title(f"{metric}@K")
        ax.set_xlabel("K")
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1.05)

        ax.set_xticks(
            sorted(data["K"].unique())
        )

        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"Métricas de recomendación: {split}"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_factorization_learning(
    history,
    output_path
):

    metrics = [
        ("TrainRMSE", "RMSE de entrenamiento"),
        ("Objective", "Función objetivo regularizada")
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    for (metric, title), ax in zip(
        metrics,
        axes
    ):

        statistics = history.groupby(
            "Epoch"
        )[metric].agg(
            ["mean", "std"]
        )

        epochs = statistics.index.to_numpy()

        mean = statistics["mean"].to_numpy()
        std = statistics["std"].fillna(0).to_numpy()

        ax.plot(
            epochs,
            mean,
            label="Media de las corridas"
        )

        ax.fill_between(
            epochs,
            mean - std,
            mean + std,
            alpha=0.2,
            label="Media ± 1 desviación estándar"
        )

        ax.set_title(title)
        ax.set_xlabel("Época")
        ax.set_ylabel(metric)
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_factorization_search(
    search,
    output_path
):

    data = search.sort_values(
        "NDCG",
        ascending=True
    ).copy()

    data["Label"] = data.apply(
        lambda row: (
            f"d={int(row['n_factors'])}, "
            f"lr={row['learning_rate']}, "
            f"reg={row['regularization']}"
        ),
        axis=1
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    ax.barh(
        data["Label"],
        data["NDCG"],
        xerr=data["NDCGStd"].fillna(0),
        capsize=3
    )

    ax.set_xlabel("NDCG medio de validación")

    ax.set_title(
        "Búsqueda de hiperparámetros: factorización"
    )

    ax.set_xlim(0, 1)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_baseline_variability(
    popularity,
    factorization,
    k,
    output_path
):

    pop = popularity[
        (popularity["Split"] == "validation")
        & (popularity["Segment"] == "All")
        & (popularity["K"] == k)
    ].iloc[0]

    mf = factorization[
        (factorization["Split"] == "validation")
        & (factorization["Segment"] == "All")
        & (factorization["K"] == k)
    ].copy()

    # Popularidad es determinista.
    pop_values = pd.DataFrame({
        "Model": ["Popularity"] * len(mf),
        "NDCG": [pop["NDCG"]] * len(mf)
    })

    comparison = pd.concat(
        [
            pop_values,
            mf[["Model", "NDCG"]]
        ],
        ignore_index=True
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    sns.boxplot(
        data=comparison,
        x="Model",
        y="NDCG",
        ax=ax
    )

    sns.stripplot(
        data=comparison,
        x="Model",
        y="NDCG",
        jitter=False,
        alpha=0.4,
        ax=ax
    )

    ax.set_ylabel(f"NDCG@{k}")
    ax.set_xlabel("Modelo")

    ax.set_title(
        "Variabilidad del desempeño en validación"
    )

    ax.set_ylim(0, 1)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)
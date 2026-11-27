import matplotlib.pyplot as plt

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
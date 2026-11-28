import json

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_analysis import (
    ROOT_DIR,
    load_config
)

from src.evaluation_plots import (
    plot_ranking_metrics
)


def plot_cold_strategies(
    metrics,
    figures_dir
):

    for split in [
        "cold_validation",
        "cold_test"
    ]:

        plot_ranking_metrics(
            metrics,
            split,
            figures_dir /
            f"estrategias_{split}.png"
        )

def plot_route_capacity(
    details,
    output_path
):

    rates = sorted(
        details["ConversionRate"].unique()
    )

    fig, axes = plt.subplots(
        len(rates),
        1,
        figsize=(12, 4.5 * len(rates)),
        squeeze=False
    )

    for rate, ax in zip(
        rates,
        axes.flat
    ):

        data = details.loc[
            details["ConversionRate"] == rate
        ]

        sns.barplot(
            data=data,
            x="Name",
            y="Utilization",
            hue="Model",
            errorbar=None,
            ax=ax
        )

        ax.axhline(
            1,
            color="red",
            linestyle="--",
            label="Capacidad máxima"
        )

        ax.set_title(
            f"Conversión hipotética: {rate:.0%}"
        )

        ax.set_xlabel("Destino")

        ax.set_ylabel(
            "Demanda / capacidad disponible"
        )

        ax.tick_params(
            axis="x",
            rotation=15
        )

        ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_campaign_audience(
    summary,
    output_path
):

    data = summary.sort_values(
        "CompatibleUsers",
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    labels = [
        name if compatible
        else f"{name} (fuera de temporada)"
        for name, compatible in zip(
            data["Name"],
            data["SeasonCompatible"]
        )
    ]

    ax.barh(
        labels,
        data["CompatibleUsers"],
        label="Usuarios compatibles",
        alpha=0.4
    )

    ax.barh(
        labels,
        data["PriorityUsers"],
        label="También en Top K neuronal"
    )

    ax.set_xlabel(
        "Cantidad de clientes potenciales"
    )

    ax.set_title(
        "Segmentos elegibles por destino"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_campaign_conversions(
    conversions,
    campaign,
    output_path
):

    data = conversions.loc[
        conversions["Segment"]
        == "All compatible users"
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    for metric, title, ax in [
        (
            "ExpectedBookings",
            "Reservas esperadas",
            axes[0]
        ),
        (
            "ExpectedPassengers",
            "Pasajeros esperados",
            axes[1]
        )
    ]:

        bars = ax.bar(
            data["Scenario"],
            data[metric]
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3
        )

        ax.set_title(title)
        ax.set_xlabel("Escenario")
        ax.set_ylabel("Cantidad esperada")
        ax.margins(y=0.15)

    fig.suptitle(
        f"Campaña hipotética: "
        f"{campaign['Destination']}"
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
        / "business"
    )

    figures_dir = (
        ROOT_DIR
        / config["figures_dir"]
        / "business"
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics = pd.read_csv(
        results_dir / "estrategias_cold.csv"
    )

    plot_cold_strategies(
        metrics,
        figures_dir
    )

    for suffix in [
        "promedio",
        "representativa"
    ]:

        capacity = pd.read_csv(
            results_dir /
            f"capacidad_{suffix}_destinos.csv"
        )

        plot_route_capacity(
            capacity,
            figures_dir /
            f"capacidad_{suffix}.png"
        )

    audience = pd.read_csv(
        results_dir /
        "segmentos_campana.csv"
    )

    plot_campaign_audience(
        audience,
        figures_dir /
        "segmentos_campana.png"
    )

    conversions = pd.read_csv(
        results_dir /
        "conversiones_campana.csv"
    )

    campaign = json.loads(
        (
            results_dir /
            "campana_seleccionada.json"
        ).read_text(encoding="utf-8")
    )

    plot_campaign_conversions(
        conversions,
        campaign,
        figures_dir /
        "conversiones_campana.png"
    )

    print(
        "Figuras comerciales generadas correctamente."
    )


if __name__ == "__main__":
    main()
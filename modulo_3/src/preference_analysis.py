import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

TYPE_ALIASES = {
    "beaches": "beach"
}


def normalize_type(value):
    value = str(value).strip().casefold()

    return TYPE_ALIASES.get(value, value)


def parse_preferences(value):
    return {
        normalize_type(category)
        for category in str(value).split(",")
        if category.strip()
    }


def add_preference_features(enriched):
    df = enriched.copy()

    df["PreferenceSet"] = (
        df["Preferences"].apply(parse_preferences)
    )

    df["NormalizedType"] = (
        df["Type"].apply(normalize_type)
    )

    df["PreferenceMatch"] = [
        category in preferences
        for category, preferences in zip(
            df["NormalizedType"],
            df["PreferenceSet"]
        )
    ]

    df["HasChildren"] = (
        df["NumberOfChildren"] > 0
    )

    return df

def analyze_ratings(df, figures_dir):
    summary = df.groupby("Source").agg(
        Interactions=("Rating", "count"),
        MeanRating=("Rating", "mean"),
        StdRating=("Rating", "std"),
        MedianRating=("Rating", "median"),
        RelevantRate=("Relevant", "mean")
    )

    frequencies = pd.crosstab(
        df["Rating"],
        df["Source"]
    ).reindex(
        [1, 2, 3, 4, 5],
        fill_value=0
    )

    proportions = frequencies.div(
        frequencies.sum(axis=0),
        axis=1
    ) * 100

    fig, ax = plt.subplots(figsize=(9, 5))

    proportions.plot(
        kind="bar",
        ax=ax,
        rot=0
    )

    ax.set_title("Distribución de calificaciones por fuente")
    ax.set_xlabel("Calificación")
    ax.set_ylabel("Porcentaje de interacciones")

    fig.tight_layout()

    fig.savefig(
        figures_dir / "distribucion_calificaciones.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return (
        summary.reset_index(),
        frequencies.reset_index()
    )

#Análisis de la hipótesis H1
def analyze_preference_match(df, data, figures_dir):

    catalog = (
        data["destinations"][["Name", "Type"]]
        .drop_duplicates()
        .copy()
    )

    catalog["NormalizedType"] = (
        catalog["Type"].apply(normalize_type)
    )

    catalog_types = catalog["NormalizedType"]

    # Probabilidad de coincidencia al elegir
    # uniformemente un lugar del catálogo.
    df = df.copy()

    df["RandomMatchProbability"] = [
        catalog_types.isin(preferences).mean()
        for preferences in df["PreferenceSet"]
    ]

    summary = df.groupby("Source").agg(
        Interactions=("Rating", "count"),
        ObservedMatch=("PreferenceMatch", "mean"),
        ExpectedRandomMatch=(
            "RandomMatchProbability", "mean"
        )
    )

    summary["DifferencePP"] = (
        summary["ObservedMatch"]
        - summary["ExpectedRandomMatch"]
    ) * 100

    summary["Lift"] = (
        summary["ObservedMatch"]
        / summary["ExpectedRandomMatch"].replace(
            0, np.nan
        )
    )

    preference_table = pd.crosstab(
        df["Preferences"],
        df["Type"],
        normalize="index"
    ) * 100

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.heatmap(
        preference_table,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        ax=ax
    )

    ax.set_title(
        "Preferencias declaradas y tipos de destinos"
    )

    ax.set_xlabel("Tipo de destino")
    ax.set_ylabel("Preferencias declaradas")

    fig.tight_layout()

    fig.savefig(
        figures_dir / "preferencias_tipo_destino.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return (
        summary.reset_index(),
        preference_table.reset_index()
    )

#Evaluación de la hipótesis H2
def analyze_match_satisfaction(df, figures_dir):

    summary = df.groupby(
        ["Source", "PreferenceMatch"]
    ).agg(
        Interactions=("Rating", "count"),
        MeanRating=("Rating", "mean"),
        StdRating=("Rating", "std"),
        MedianRating=("Rating", "median"),
        RelevantRate=("Relevant", "mean")
    ).reset_index()

    combined = df.groupby("PreferenceMatch").agg(
        Interactions=("Rating", "count"),
        MeanRating=("Rating", "mean"),
        RelevantRate=("Relevant", "mean")
    ).reset_index()

    plot_data = summary.copy()

    plot_data["Compatibility"] = (
        plot_data["PreferenceMatch"].map({
            True: "Compatible",
            False: "No compatible"
        })
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=plot_data,
        x="Source",
        y="MeanRating",
        hue="Compatibility",
        errorbar=None,
        ax=ax
    )

    ax.set_ylim(0, 5)
    ax.set_xlabel("Fuente de interacción")
    ax.set_ylabel("Calificación media")

    ax.set_title(
        "Calificación según compatibilidad de preferencias"
    )

    fig.tight_layout()

    fig.savefig(
        figures_dir / "satisfaccion_preferencias.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return summary, combined

#Evaluación de la Hipótesis H3
def analyze_popularity(df, data, figures_dir):

    destination_stats = (
        df.groupby("DestinationID")
        .agg(
            InteractionCount=("Rating", "count"),
            MeanRating=("Rating", "mean")
        )
        .reset_index()
    )

    catalog = data["destinations"].merge(
        destination_stats,
        on="DestinationID",
        how="left",
        validate="one_to_one"
    )

    catalog["InteractionCount"] = (
        catalog["InteractionCount"]
        .fillna(0)
        .astype(int)
    )

    id_level = catalog[
        ["Popularity", "InteractionCount"]
    ]

    name_level = catalog.groupby("Name").agg(
        MeanPopularity=("Popularity", "mean"),
        InteractionCount=("InteractionCount", "sum")
    )

    summary = pd.DataFrame([
        {
            "Granularity": "DestinationID",
            "Observations": len(catalog),
            "Pearson": id_level.corr(
                method="pearson"
            ).iloc[0, 1],
            "Spearman": id_level.corr(
                method="spearman"
            ).iloc[0, 1]
        },
        {
            "Granularity": "DestinationName",
            "Observations": len(name_level),
            "Pearson": name_level.corr(
                method="pearson"
            ).iloc[0, 1],
            "Spearman": name_level.corr(
                method="spearman"
            ).iloc[0, 1]
        }
    ])

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.scatterplot(
        data=catalog,
        x="Popularity",
        y="InteractionCount",
        alpha=0.4,
        ax=ax
    )

    ax.set_xlabel("Puntuación Popularity")
    ax.set_ylabel("Número de interacciones")

    ax.set_title(
        "Popularidad registrada y frecuencia de interacción"
    )

    fig.tight_layout()

    fig.savefig(
        figures_dir / "popularidad_interacciones.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return summary, name_level.reset_index()

#Evaluación de la Hipótesis H5
def analyze_family_preferences(df, figures_dir):

    table = pd.crosstab(
        df["HasChildren"],
        df["Type"],
        normalize="index"
    ) * 100

    summary = df.groupby("HasChildren").agg(
        Interactions=("Rating", "count"),
        ActiveUsers=("UserID", "nunique"),
        MeanRating=("Rating", "mean"),
        RelevantRate=("Relevant", "mean"),
        PreferenceMatchRate=(
            "PreferenceMatch", "mean"
        )
    ).reset_index()

    plot_table = table.rename(
        index={
            True: "Con niños",
            False: "Sin niños"
        }
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    plot_table.plot(
        kind="bar",
        stacked=True,
        rot=0,
        ax=ax
    )

    ax.set_xlabel("Composición del grupo")
    ax.set_ylabel("Porcentaje de interacciones")
    ax.set_title("Tipos de destinos según presencia de niños")

    ax.legend(
        title="Tipo de destino",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    fig.tight_layout()

    fig.savefig(
        figures_dir / "preferencias_grupo_familiar.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return summary, table.reset_index()

def analyze_rating_aggregation(df, config):

    threshold = config["relevance_threshold"]

    grouped = df.groupby(
        ["UserID", "DestinationName"]
    ).agg(
        EventCount=("Rating", "count"),
        MeanRating=("Rating", "mean"),
        MedianRating=("Rating", "median"),
        MinRating=("Rating", "min"),
        MaxRating=("Rating", "max")
    ).reset_index()

    grouped["RatingRange"] = (
        grouped["MaxRating"]
        - grouped["MinRating"]
    )

    grouped["ConflictingRelevance"] = (
        (grouped["MinRating"] < threshold)
        & (grouped["MaxRating"] >= threshold)
    )

    repeated = grouped[
        grouped["EventCount"] > 1
    ]

    summary = pd.DataFrame([{
        "UniquePairs": len(grouped),
        "RepeatedPairs": len(repeated),
        "ConflictingPairs": (
            grouped["ConflictingRelevance"].sum()
        ),
        "MeanRatingRangeRepeated": (
            repeated["RatingRange"].mean()
        ),
        "MaximumEventsPerPair": (
            grouped["EventCount"].max()
        )
    }])

    strategies = []

    for column in [
        "MeanRating",
        "MedianRating",
        "MinRating",
        "MaxRating"
    ]:
        relevant = grouped[column] >= threshold

        strategies.append({
            "Strategy": column,
            "RelevantPairs": relevant.sum(),
            "NonRelevantPairs": (~relevant).sum(),
            "RelevantPercentage": (
                relevant.mean() * 100
            ),
            "RelevantUsers": (
                grouped.loc[relevant, "UserID"].nunique()
            )
        })

    return summary, pd.DataFrame(strategies)
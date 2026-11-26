from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT_DIR / "modulo_3" / "config.json"


def load_config():
    with CONFIG_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def load_data(config):
    raw_dir = ROOT_DIR / config["raw_data_dir"]

    filenames = {
        "destinations": "Expanded_Destinations.csv",
        "reviews": "Final_Updated_Expanded_Reviews.csv",
        "history": "Final_Updated_Expanded_UserHistory.csv",
        "users": "Final_Updated_Expanded_Users.csv"
    }

    return {
        name: pd.read_csv(raw_dir / filename)
        for name, filename in filenames.items()
    }

def validate_data(data):
    users = data["users"]
    destinations = data["destinations"]

    assert users["UserID"].notna().all()
    assert destinations["DestinationID"].notna().all()

    assert users["UserID"].is_unique, (
        "Existen identificadores de usuario repetidos."
    )

    assert destinations["DestinationID"].is_unique, (
        "Existen identificadores de destino repetidos."
    )

    valid_users = set(users["UserID"])
    valid_destinations = set(
        destinations["DestinationID"]
    )

    results = []

    for source, rating_column in [
        ("reviews", "Rating"),
        ("history", "ExperienceRating")
    ]:
        df = data[source]

        invalid_users = (
            ~df["UserID"].isin(valid_users)
        ).sum()

        invalid_destinations = (
            ~df["DestinationID"].isin(
                valid_destinations
            )
        ).sum()

        invalid_ratings = (
            ~df[rating_column].isin([1, 2, 3, 4, 5])
        ).sum()

        repeated_pairs = df.duplicated(
            subset=["UserID", "DestinationID"]
        ).sum()

        results.append({
            "Source": source,
            "InvalidUsers": int(invalid_users),
            "InvalidDestinations": int(invalid_destinations),
            "InvalidRatings": int(invalid_ratings),
            "RepeatedPairs": int(repeated_pairs)
        })

    report = pd.DataFrame(results)

    error_columns = [
        "InvalidUsers",
        "InvalidDestinations",
        "InvalidRatings"
    ]

    if report[error_columns].to_numpy().sum() > 0:
        raise ValueError(
            "Se encontraron inconsistencias:\n"
            + report.to_string(index=False)
        )

    return report

def build_interactions(data):
    reviews = data["reviews"][
        ["UserID", "DestinationID", "Rating"]
    ].copy()

    reviews["Source"] = "Review"
    reviews["VisitDate"] = pd.NaT

    history = data["history"][
        [
            "UserID",
            "DestinationID",
            "ExperienceRating",
            "VisitDate"
        ]
    ].copy()

    history = history.rename(
        columns={"ExperienceRating": "Rating"}
    )

    history["Source"] = "History"

    history["VisitDate"] = pd.to_datetime(
        history["VisitDate"],
        errors="raise"
    )

    interactions = pd.concat(
        [reviews, history],
        ignore_index=True
    )

    interactions.insert(
        0,
        "EventID",
        np.arange(1, len(interactions) + 1)
    )

    return interactions

def enrich_interactions(interactions, data, config):
    users = data["users"][
        [
            "UserID",
            "Preferences",
            "NumberOfAdults",
            "NumberOfChildren"
        ]
    ].copy()

    destinations = data["destinations"].rename(
        columns={"Name": "DestinationName"}
    )

    enriched = interactions.merge(
        users,
        on="UserID",
        how="left",
        validate="many_to_one"
    )

    enriched = enriched.merge(
        destinations,
        on="DestinationID",
        how="left",
        validate="many_to_one"
    )

    enriched["Relevant"] = (
        enriched["Rating"]
        >= config["relevance_threshold"]
    ).astype(int)

    return enriched

def interaction_statistics(interactions, data):
    n_users = data["users"]["UserID"].nunique()

    n_destinations = data["destinations"][
        "DestinationID"
    ].nunique()

    summaries = []

    groups = {
        "Reviews": interactions[
            interactions["Source"] == "Review"
        ],
        "History": interactions[
            interactions["Source"] == "History"
        ],
        "Combined": interactions
    }

    for source, df in groups.items():

        unique_pairs = df[
            ["UserID", "DestinationID"]
        ].drop_duplicates()

        n_pairs = len(unique_pairs)

        possible_pairs = n_users * n_destinations

        density = n_pairs / possible_pairs

        summaries.append({
            "Source": source,
            "TotalUsers": n_users,
            "TotalDestinations": n_destinations,
            "EventRecords": len(df),
            "UniquePairs": n_pairs,
            "ActiveUsers": df["UserID"].nunique(),
            "ActiveDestinations": (
                df["DestinationID"].nunique()
            ),
            "Density": density,
            "DensityPercent": density * 100,
            "SparsityPercent": (1 - density) * 100,
            "MinRating": df["Rating"].min(),
            "MaxRating": df["Rating"].max()
        })

    return pd.DataFrame(summaries)

def interaction_counts(interactions, data, config):
    pairs = interactions.drop_duplicates(
        subset=["UserID", "DestinationID"]
    )

    user_counts = pairs.groupby("UserID").size()

    user_counts = user_counts.reindex(
        data["users"]["UserID"],
        fill_value=0
    )

    destination_counts = pairs.groupby(
        "DestinationID"
    ).size()

    destination_counts = destination_counts.reindex(
        data["destinations"]["DestinationID"],
        fill_value=0
    )

    threshold = config["few_interactions_threshold"]

    inactive = user_counts == 0

    few = (
        (user_counts > 0)
        & (user_counts <= threshold)
    )

    many = user_counts > threshold

    segments = pd.DataFrame({
        "Segment": [
            "Without history",
            "Few interactions",
            "Many interactions"
        ],
        "Users": [
            inactive.sum(),
            few.sum(),
            many.sum()
        ]
    })

    segments["Percentage"] = (
        segments["Users"] / len(user_counts) * 100
    )

    return user_counts, destination_counts, segments

def plot_interaction_counts(
    user_counts,
    destination_counts,
    figures_dir
):
    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    distributions = [
        (
            user_counts,
            "usuario",
            "usuarios",
            "interacciones_por_usuario.png"
        ),
        (
            destination_counts,
            "destino",
            "destinos",
            "interacciones_por_destino.png"
        )
    ]

    for counts, entity, plural, filename in distributions:

        frequencies = (
            counts.value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.barplot(
            x=frequencies.index,
            y=frequencies.values,
            ax=ax,
            color="steelblue"
        )

        ax.set_title(
            f"Distribución de interacciones por {entity}"
        )

        ax.set_xlabel(
            f"Número de interacciones únicas por {entity}"
        )

        ax.set_ylabel(
            f"Número de {plural}"
        )

        fig.tight_layout()

        fig.savefig(
            figures_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

def concentration_analysis(
    destination_counts,
    figures_dir
):
    ordered = destination_counts.sort_values(
        ascending=False
    ).to_numpy()

    n_destinations = len(ordered)
    total = ordered.sum()

    if total == 0:
        raise ValueError("No hay interacciones.")

    cumulative = np.concatenate([
        [0],
        np.cumsum(ordered) / total
    ])

    catalog_fraction = (
        np.arange(n_destinations + 1)
        / n_destinations
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        catalog_fraction * 100,
        cumulative * 100,
        label="Concentración observada"
    )

    ax.plot(
        [0, 100],
        [0, 100],
        linestyle="--",
        color="gray",
        label="Distribución uniforme"
    )

    ax.set_xlabel(
        "Porcentaje acumulado del catálogo"
    )

    ax.set_ylabel(
        "Porcentaje acumulado de interacciones"
    )

    ax.set_title(
        "Concentración de interacciones por destino"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        figures_dir / "concentracion_destinos.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    summary = []

    for fraction in [0.01, 0.05, 0.10, 0.20, 0.50]:

        n_top = max(
            1,
            int(np.ceil(n_destinations * fraction))
        )

        share = ordered[:n_top].sum() / total

        summary.append({
            "TopCatalogPercent": fraction * 100,
            "NumberOfDestinations": n_top,
            "InteractionSharePercent": share * 100
        })

    return pd.DataFrame(summary)

def analyze_destination_replicas(
    enriched,
    data
):
    destinations = data["destinations"]

    catalog_summary = destinations.groupby(
        "Name"
    ).agg(
        NumberOfIDs=("DestinationID", "nunique"),
        NumberOfStates=("State", "nunique"),
        NumberOfTypes=("Type", "nunique"),
        NumberOfSeasons=("BestTimeToVisit", "nunique"),
        MeanPopularity=("Popularity", "mean"),
        StdPopularity=("Popularity", "std"),
        MinPopularity=("Popularity", "min"),
        MaxPopularity=("Popularity", "max")
    )

    interaction_summary = enriched.groupby(
        "DestinationName"
    ).agg(
        EventRecords=("EventID", "count"),
        ActiveUsers=("UserID", "nunique"),
        ActiveIDs=("DestinationID", "nunique"),
        MeanRating=("Rating", "mean"),
        RelevantRate=("Relevant", "mean")
    )

    summary = catalog_summary.join(
        interaction_summary
    )

    id_pairs = enriched[
        ["UserID", "DestinationID"]
    ].drop_duplicates()

    name_pairs = enriched[
        ["UserID", "DestinationName"]
    ].drop_duplicates()

    n_users = data["users"]["UserID"].nunique()
    n_ids = destinations["DestinationID"].nunique()
    n_names = destinations["Name"].nunique()

    comparison = pd.DataFrame([
        {
            "Granularity": "DestinationID",
            "CatalogSize": n_ids,
            "UniquePairs": len(id_pairs),
            "DensityPercent": (
                len(id_pairs)
                / (n_users * n_ids)
                * 100
            )
        },
        {
            "Granularity": "DestinationName",
            "CatalogSize": n_names,
            "UniquePairs": len(name_pairs),
            "DensityPercent": (
                len(name_pairs)
                / (n_users * n_names)
                * 100
            )
        }
    ])

    return summary, comparison


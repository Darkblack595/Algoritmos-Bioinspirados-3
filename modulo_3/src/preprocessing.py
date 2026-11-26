import numpy as np
import pandas as pd

from .preference_analysis import (
    normalize_type,
    parse_preferences
)

def build_catalog(data):

    original = data["destinations"].copy()

    columns = [
        "Name",
        "State",
        "Type",
        "BestTimeToVisit"
    ]

    catalog = (
        original[columns]
        .drop_duplicates()
        .sort_values("Name")
        .reset_index(drop=True)
    )

    if not catalog["Name"].is_unique:
        raise ValueError(
            "Un mismo lugar tiene atributos "
            "descriptivos diferentes."
        )

    catalog.insert(
        0,
        "ItemID",
        np.arange(len(catalog))
    )

    catalog["NormalizedType"] = (
        catalog["Type"].apply(normalize_type)
    )

    mapping = original[
        ["DestinationID", "Name"]
    ].merge(
        catalog[["Name", "ItemID"]],
        on="Name",
        how="left",
        validate="many_to_one"
    )

    if mapping["ItemID"].isna().any():
        raise ValueError(
            "No se pudieron asociar todos los destinos."
        )

    return catalog, mapping

def build_users(data, catalog):

    users = data["users"][
        [
            "UserID",
            "Preferences",
            "NumberOfAdults",
            "NumberOfChildren"
        ]
    ].copy()

    categories = sorted(
        catalog["NormalizedType"].unique()
    )

    preference_sets = (
        users["Preferences"].apply(parse_preferences)
    )

    declared_categories = set().union(
        *preference_sets
    )

    unknown_categories = (
        declared_categories - set(categories)
    )

    if unknown_categories:
        raise ValueError(
            "Categorías desconocidas: "
            f"{unknown_categories}"
        )

    for category in categories:

        users[f"Pref_{category}"] = (
            preference_sets.apply(
                lambda preferences:
                int(category in preferences)
            )
        )

    users = (
        users.sort_values("UserID")
        .reset_index(drop=True)
    )

    return users

def encode_catalog(catalog):

    catalog = catalog.copy()

    categories = sorted(
        catalog["NormalizedType"].unique()
    )

    for category in categories:

        catalog[f"Type_{category}"] = (
            catalog["NormalizedType"] == category
        ).astype(int)

    return catalog

def aggregate_interactions(
    interactions,
    mapping,
    config
):

    df = interactions.merge(
        mapping[["DestinationID", "ItemID"]],
        on="DestinationID",
        how="left",
        validate="many_to_one"
    )

    if df["ItemID"].isna().any():
        raise ValueError(
            "Existen interacciones sin ItemID."
        )

    grouped = df.groupby(
        ["UserID", "ItemID"],
        as_index=False
    ).agg(
        Rating=("Rating", config["rating_aggregation"]),
        EventCount=("Rating", "count"),
        MinRating=("Rating", "min"),
        MaxRating=("Rating", "max")
    )

    grouped["Relevant"] = (
        grouped["Rating"]
        >= config["relevance_threshold"]
    ).astype(int)

    grouped = grouped.sort_values(
        ["UserID", "ItemID"]
    ).reset_index(drop=True)

    return grouped


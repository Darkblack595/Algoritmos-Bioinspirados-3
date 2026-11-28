import numpy as np
import pandas as pd

from .evaluation import (
    build_history,
    get_candidates,
    get_ground_truth,
    rank_candidates
)


def expected_random_metrics(
    n_candidates,
    n_relevant,
    k
):

    if not 1 <= n_relevant <= n_candidates:
        raise ValueError(
            "Cantidad inválida de relevantes."
        )

    if k < 1:
        raise ValueError("K debe ser positivo.")

    length = min(k, n_candidates)

    precision = (
        n_relevant / n_candidates
    )

    recall = (
        length / n_candidates
    )

    discounts = np.log2(
        np.arange(2, length + 2)
    )

    expected_dcg = (
        precision
        * np.sum(1 / discounts)
    )

    ideal_length = min(
        k, n_relevant
    )

    idcg = np.sum(
        1 / np.log2(
            np.arange(2, ideal_length + 2)
        )
    )

    return {
        "Precision": precision,
        "Recall": recall,
        "NDCG": expected_dcg / idcg,
        "ListLength": length
    }


def evaluate_random_reference(
    train,
    evaluation_data,
    catalog,
    k_values,
    few_threshold
):

    history = build_history(train)

    truth = get_ground_truth(
        evaluation_data
    )

    catalog_ids = catalog["ItemID"].tolist()

    rows = []

    for user_id, relevant in sorted(
        truth.items()
    ):

        candidates = get_candidates(
            user_id,
            catalog_ids,
            history
        )

        if not relevant.issubset(candidates):
            raise ValueError(
                "Positivos fuera de candidatos."
            )

        n_history = len(
            history.get(user_id, set())
        )

        if n_history == 0:
            segment = "Without history"

        elif n_history <= few_threshold:
            segment = "Few interactions"

        else:
            segment = "Many interactions"

        for k in k_values:

            rows.append({
                "UserID": user_id,
                "K": k,
                "Segment": segment,

                **expected_random_metrics(
                    len(candidates),
                    len(relevant),
                    k
                )
            })

    details = pd.DataFrame(rows)

    # Promedio macro global y por segmentos.
    overall = details.assign(
        Segment="All"
    )

    combined = pd.concat(
        [overall, details],
        ignore_index=True
    )

    summary = combined.groupby(
        ["K", "Segment"],
        as_index=False
    ).agg(
        Users=("UserID", "nunique"),
        Precision=("Precision", "mean"),
        Recall=("Recall", "mean"),
        NDCG=("NDCG", "mean"),
        MeanListLength=("ListLength", "mean")
    )

    return summary, details

#Implementación
def analyze_exposure(
    recommendations,
    train,
    catalog
):

    item_ids = sorted(
        catalog["ItemID"].unique()
    )

    popularity = train.groupby(
        "ItemID"
    ).agg(
        TrainObservations=("Rating", "count"),
        TrainPositives=("Relevant", "sum")
    ).reindex(
        item_ids,
        fill_value=0
    )

    exposure_tables = []
    concentration_rows = []

    for k, group in recommendations.groupby("K"):

        counts = group["ItemID"].value_counts()

        first_counts = group.loc[
            group["Position"] == 1,
            "ItemID"
        ].value_counts()

        table = popularity.copy()

        table["Recommendations"] = (
            counts.reindex(
                item_ids,
                fill_value=0
            )
        )

        table["FirstPositions"] = (
            first_counts.reindex(
                item_ids,
                fill_value=0
            )
        )

        table["ExposureShare"] = (
            table["Recommendations"]
            / table["Recommendations"].sum()
        )

        table["FirstPositionShare"] = (
            table["FirstPositions"]
            / table["FirstPositions"].sum()
        )

        concentration_rows.append({
            "K": int(k),

            "Users": group["UserID"].nunique(),

            "Coverage": (
                (table["Recommendations"] > 0).mean()
            ),

            "HHI": (
                table["ExposureShare"] ** 2
            ).sum(),

            "FirstPositionHHI": (
                table["FirstPositionShare"] ** 2
            ).sum(),

            "MaxExposureShare": (
                table["ExposureShare"].max()
            ),

            "ARP": (
                table["ExposureShare"]
                * table["TrainObservations"]
            ).sum(),

            "AveragePositivePopularity": (
                table["ExposureShare"]
                * table["TrainPositives"]
            ).sum()
        })

        table = table.reset_index()

        table.insert(0, "K", int(k))

        exposure_tables.append(table)

    exposure = pd.concat(
        exposure_tables,
        ignore_index=True
    )

    concentration = pd.DataFrame(
        concentration_rows
    )

    exposure = exposure.merge(
        catalog[["ItemID", "Name"]],
        on="ItemID",
        validate="many_to_one"
    )

    return concentration, exposure
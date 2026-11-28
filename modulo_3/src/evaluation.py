#Implementación de las métricas individuales

import numpy as np
import pandas as pd

def ranking_metrics(recommended, relevant, k):

    if k < 1:
        raise ValueError("K debe ser positivo.")

    ranked = list(recommended)[:k]
    relevant = set(relevant)

    if len(ranked) != len(set(ranked)):
        raise ValueError(
            "La lista contiene recomendaciones repetidas."
        )

    if not relevant:
        raise ValueError(
            "El usuario no tiene positivos evaluables."
        )

    hits = np.array([
        int(item in relevant)
        for item in ranked
    ])

    n_hits = int(hits.sum())

    precision = (
        n_hits / len(ranked)
        if ranked else 0.0
    )

    recall = n_hits / len(relevant)

    discounts = np.log2(
        np.arange(2, len(ranked) + 2)
    )

    dcg = np.sum(hits / discounts)

    ideal_length = min(k, len(relevant))

    idcg = np.sum(
        1 / np.log2(
            np.arange(2, ideal_length + 2)
        )
    )

    ndcg = dcg / idcg

    return {
        "Precision": float(precision),
        "Recall": float(recall),
        "NDCG": float(ndcg),
        "Hits": n_hits,
        "ListLength": len(ranked)
    }

#Construir historial

def build_history(train):

    return {
        int(user_id): set(group["ItemID"])
        for user_id, group
        in train.groupby("UserID")
    }


def get_candidates(
    user_id,
    catalog_ids,
    history
):

    observed = history.get(
        int(user_id),
        set()
    )

    return sorted(
        set(catalog_ids) - observed
    )


def get_ground_truth(evaluation_data):

    positives = evaluation_data[
        evaluation_data["Relevant"] == 1
    ]

    return {
        int(user_id): set(group["ItemID"])
        for user_id, group
        in positives.groupby("UserID")
    }

#Ordenar las predicciones

def rank_candidates(candidates, scores):

    candidates = np.asarray(
        candidates,
        dtype=int
    )

    scores = np.asarray(
        scores,
        dtype=float
    )

    if candidates.ndim != 1 or scores.ndim != 1:
        raise ValueError(
            "Se esperaban arreglos unidimensionales."
        )

    if len(candidates) != len(scores):
        raise ValueError(
            "Cantidad incorrecta de puntuaciones."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Se encontraron puntuaciones inválidas."
        )

    order = np.lexsort((
        candidates,
        -scores
    ))

    return candidates[order].tolist()

#Resumen global y por eventos
def summarize_metrics(
    details,
    recommendations,
    catalog_size
):

    records = []

    for k, group in details.groupby("K"):

        segments = {
            "All": group
        }

        segments.update({
            segment: subset
            for segment, subset
            in group.groupby("Segment")
        })

        for segment, subset in segments.items():

            user_ids = subset["UserID"]

            selected = recommendations[
                (recommendations["K"] == k)
                & recommendations["UserID"].isin(
                    user_ids
                )
            ]

            coverage = (
                selected["ItemID"].nunique()
                / catalog_size
            )

            records.append({
                "K": int(k),
                "Segment": segment,
                "Users": subset["UserID"].nunique(),
                "Precision": subset["Precision"].mean(),
                "Recall": subset["Recall"].mean(),
                "NDCG": subset["NDCG"].mean(),
                "Coverage": coverage,
                "MeanListLength": (
                    subset["ListLength"].mean()
                ),
                "MeanCandidates": (
                    subset["Candidates"].mean()
                )
            })

    return pd.DataFrame(records)

#Evaluación de un modelo

def evaluate_model(
    model,
    train,
    evaluation_data,
    catalog,
    k_values,
    few_threshold=2
):

    history = build_history(train)

    truth = get_ground_truth(
        evaluation_data
    )

    catalog_ids = sorted(
        catalog["ItemID"].unique()
    )

    records = []
    recommendation_records = []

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
                f"Positivos no disponibles para "
                f"el usuario {user_id}."
            )

        scores = model.score(
            user_id,
            candidates
        )

        ranking = rank_candidates(
            candidates,
            scores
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

            metrics = ranking_metrics(
                ranking,
                relevant,
                k
            )

            records.append({
                "UserID": user_id,
                "K": k,
                "Segment": segment,
                "TrainInteractions": n_history,
                "Candidates": len(candidates),
                **metrics
            })

            for position, item_id in enumerate(
                ranking[:k],
                start=1
            ):

                recommendation_records.append({
                    "UserID": user_id,
                    "K": k,
                    "Segment": segment,
                    "Position": position,
                    "ItemID": item_id
                })

    if not records:
        raise ValueError(
            "No existen usuarios evaluables."
        )

    details = pd.DataFrame(records)

    recommendations = pd.DataFrame(
        recommendation_records
    )

    summary = summarize_metrics(
        details,
        recommendations,
        len(catalog_ids)
    )

    return summary, details, recommendations
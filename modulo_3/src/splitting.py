import numpy as np
import pandas as pd


def select_cold_users(interactions, config):

    rng = np.random.default_rng(
        config["seed"]
    )

    activity = (
        interactions.groupby("UserID")["Relevant"]
        .max()
        .sort_index()
    )

    cold_validation = []
    cold_test = []

    val_fraction = config["cold_validation_fraction"]
    test_fraction = config["cold_test_fraction"]

    if (
        val_fraction < 0
        or test_fraction < 0
        or val_fraction + test_fraction >= 1
    ):
        raise ValueError(
            "Fracciones cold start inválidas."
        )

    # Estratificar según existencia de positivos.
    for _, group in activity.groupby(activity):

        user_ids = rng.permutation(
            group.index.to_numpy()
        )

        n_users = len(user_ids)

        n_val = int(round(
            n_users * val_fraction
        ))

        n_test = int(round(
            n_users * test_fraction
        ))

        cold_validation.extend(
            user_ids[:n_val].tolist()
        )

        cold_test.extend(
            user_ids[n_val:n_val + n_test].tolist()
        )

    return set(cold_validation), set(cold_test)

def split_interactions(interactions, config):

    rng = np.random.default_rng(
        config["seed"] + 1
    )

    df = (
        interactions.sort_values(
            ["UserID", "ItemID"]
        )
        .reset_index(drop=True)
        .copy()
    )

    cold_validation, cold_test = (
        select_cold_users(df, config)
    )

    df["Split"] = "train"

    df.loc[
        df["UserID"].isin(cold_validation),
        "Split"
    ] = "cold_validation"

    df.loc[
        df["UserID"].isin(cold_test),
        "Split"
    ] = "cold_test"

    warm = df[df["Split"] == "train"]

    single_holdouts = []

    for user_id, group in warm.groupby("UserID"):

        if len(group) < 2:
            continue

        positive_indices = (
            group.index[
                group["Relevant"] == 1
            ].to_numpy()
        )

        if len(positive_indices) == 0:
            continue

        positive_indices = rng.permutation(
            positive_indices
        )

        # Dos positivos retenidos si queda
        # al menos una interacción para entrenar.
        if (
            len(group) >= 3
            and len(positive_indices) >= 2
        ):

            df.loc[
                positive_indices[0], "Split"
            ] = "validation"

            df.loc[
                positive_indices[1], "Split"
            ] = "test"

        else:

            single_holdouts.append(
                int(positive_indices[0])
            )

    # Distribuir los positivos restantes
    # equilibradamente entre validación y prueba.
    single_holdouts = rng.permutation(
        single_holdouts
    )

    for position, index in enumerate(single_holdouts):

        split = (
            "validation"
            if position % 2 == 0
            else "test"
        )

        df.loc[index, "Split"] = split

    return df

def validate_splits(df):

    expected_splits = {
        "train",
        "validation",
        "test",
        "cold_validation",
        "cold_test"
    }

    assert set(df["Split"].unique()) == expected_splits, (
        "Falta alguna partición."
    )

    # No puede existir el mismo par dos veces.
    assert not df.duplicated(
        ["UserID", "ItemID"]
    ).any(), (
        "Se encontraron pares repetidos."
    )

    partitions = {
        name: df[df["Split"] == name]
        for name in expected_splits
    }

    train_users = set(
        partitions["train"]["UserID"]
    )

    validation_users = set(
        partitions["validation"]["UserID"]
    )

    test_users = set(
        partitions["test"]["UserID"]
    )

    cold_val_users = set(
        partitions["cold_validation"]["UserID"]
    )

    cold_test_users = set(
        partitions["cold_test"]["UserID"]
    )

    # Todos los usuarios warm deben existir
    # en entrenamiento.
    assert validation_users <= train_users
    assert test_users <= train_users

    warm_users = (
        train_users
        | validation_users
        | test_users
    )

    # Los usuarios cold deben ser desconocidos
    # para el modelo colaborativo.
    assert warm_users.isdisjoint(cold_val_users)
    assert warm_users.isdisjoint(cold_test_users)

    # Validación y prueba cold no pueden compartir
    # usuarios.
    assert cold_val_users.isdisjoint(
        cold_test_users
    )

    # Los pares retenidos para ranking warm
    # deben ser positivos.
    assert partitions["validation"][
        "Relevant"
    ].eq(1).all()

    assert partitions["test"][
        "Relevant"
    ].eq(1).all()

    # Comprobar que el entrenamiento contiene
    # ejemplos de las dos clases.
    assert set(
        partitions["train"]["Relevant"].unique()
    ) == {0, 1}

    # Comprobar que todos los destinos evaluados
    # aparecen en entrenamiento.
    train_items = set(
        partitions["train"]["ItemID"]
    )

    assert set(df["ItemID"]) <= train_items

    print("Todas las verificaciones superadas.")

    return partitions

def summarize_splits(partitions, config):

    rows = []

    total_pairs = sum(
        len(df) for df in partitions.values()
    )

    for name, df in partitions.items():

        positives = df[df["Relevant"] == 1]

        rows.append({
            "Split": name,
            "Pairs": len(df),
            "PairPercentage": (
                len(df) / total_pairs * 100
            ),
            "Users": df["UserID"].nunique(),
            "Items": df["ItemID"].nunique(),
            "RelevantPairs": len(positives),
            "NonRelevantPairs": (
                len(df) - len(positives)
            ),
            "RelevantRate": df["Relevant"].mean(),
            "EvaluableUsers": (
                positives["UserID"].nunique()
            )
        })

    return pd.DataFrame(rows)

def build_user_segments(
    users,
    partitions,
    config
):

    train = partitions["train"]

    counts = train.groupby("UserID").size()

    segments = users[["UserID"]].copy()

    segments["TrainInteractions"] = (
        segments["UserID"]
        .map(counts)
        .fillna(0)
        .astype(int)
    )

    threshold = (
        config["few_interactions_threshold"]
    )

    segments["ActivitySegment"] = np.select(
        [
            segments["TrainInteractions"] == 0,
            segments["TrainInteractions"] <= threshold
        ],
        [
            "Without history",
            "Few interactions"
        ],
        default="Many interactions"
    )

    return segments


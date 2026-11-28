import numpy as np
import pandas as pd

from .neural_model import (
    USER_COLUMNS,
    PREFERENCE_COLUMNS,
    ITEM_COLUMNS
)

from .evaluation import (
    build_history,
    get_candidates,
    rank_candidates
)


class PreferenceRecommender:

    def __init__(
        self,
        users,
        catalog,
        popularity_model,
        epsilon=0.01
    ):

        if not 0 < epsilon < 1:
            raise ValueError(
                "Epsilon debe estar entre cero y uno."
            )

        self.epsilon = epsilon

        self.profiles = users.set_index(
            "UserID"
        )[PREFERENCE_COLUMNS]

        self.item_features = catalog.set_index(
            "ItemID"
        )[ITEM_COLUMNS]

        self.popularity = popularity_model

        self.max_popularity = max(
            popularity_model.scores_.values()
        )

        if self.max_popularity <= 0:
            self.max_popularity = 1.0


    def score(self, user_id, candidates):

        profile = self.profiles.loc[
            user_id
        ].to_numpy(dtype=float)

        return self.score_new(
            profile,
            candidates
        )


    def score_new(self, preferences, candidates):

        preferences = np.asarray(
            preferences,
            dtype=float
        )

        if preferences.shape != (5,):
            raise ValueError(
                "Se requieren cinco preferencias."
            )

        if not np.isin(preferences, [0, 1]).all():
            raise ValueError(
                "Las preferencias deben ser binarias."
            )

        candidates = list(candidates)

        if not candidates:
            return np.array([], dtype=float)

        features = self.item_features.loc[
            candidates
        ].to_numpy(dtype=float)

        compatibility = features @ preferences

        popularity = self.popularity.score(
            0,
            candidates
        ) / self.max_popularity

        return (
            compatibility
            + self.epsilon * popularity
        )

def select_example_users(
    train,
    users,
    cold_validation,
    seed=42
):

    profiles = users.copy()

    counts = train.groupby(
        "UserID"
    )["ItemID"].nunique()

    profiles["TrainInteractions"] = (
        profiles["UserID"]
        .map(counts)
        .fillna(0)
        .astype(int)
    )

    profiles = profiles.sort_values(
        "UserID"
    )

    rng = np.random.default_rng(seed)

    cold_ids = set(
        cold_validation["UserID"]
    )

    conditions = [
        (
            "Beach and history - low activity",
            (profiles["Pref_beach"] == 1)
            & (profiles["Pref_historical"] == 1)
            & (profiles["TrainInteractions"] == 1)
        ),
        (
            "Nature and adventure - low activity",
            (profiles["Pref_nature"] == 1)
            & (profiles["Pref_adventure"] == 1)
            & profiles["TrainInteractions"].between(1, 2)
        ),
        (
            "City and history - high activity",
            (profiles["Pref_city"] == 1)
            & (profiles["Pref_historical"] == 1)
            & (profiles["TrainInteractions"] >= 3)
        ),
        (
            "Family with children",
            (profiles["NumberOfChildren"] > 0)
            & (profiles["TrainInteractions"] > 0)
        ),
        (
            "New user",
            (profiles["TrainInteractions"] == 0)
            & profiles["UserID"].isin(cold_ids)
        )
    ]

    selected = []
    used = set()

    for label, mask in conditions:

        candidates = profiles.loc[
            mask
            & ~profiles["UserID"].isin(used)
        ]

        if candidates.empty:
            raise ValueError(
                f"No hay usuarios para: {label}"
            )

        user_id = int(
            rng.choice(
                candidates["UserID"].to_numpy()
            )
        )

        used.add(user_id)

        selected.append({
            "Profile": label,
            "UserID": user_id
        })

    result = pd.DataFrame(selected)

    return result.merge(
        profiles,
        on="UserID",
        validate="one_to_one"
    )

def explain_example_users(
    selected_users,
    train,
    catalog,
    models,
    k
):

    history = build_history(train)

    catalog_ids = catalog["ItemID"].tolist()

    indexed_catalog = catalog.set_index(
        "ItemID"
    )

    history_rows = []
    recommendation_rows = []

    for _, profile in selected_users.iterrows():

        user_id = int(profile["UserID"])

        observed = train.loc[
            train["UserID"] == user_id
        ]

        for _, event in observed.iterrows():

            item_id = int(event["ItemID"])

            history_rows.append({
                "UserID": user_id,
                "ItemID": item_id,

                "Name": indexed_catalog.loc[
                    item_id, "Name"
                ],

                "Rating": event["Rating"],

                "Relevant": event["Relevant"]
            })

        candidates = get_candidates(
            user_id,
            catalog_ids,
            history
        )

        preferences = profile[
            PREFERENCE_COLUMNS
        ].to_numpy(dtype=float)

        for name, model in models.items():

            scores = model.score(
                user_id,
                candidates
            )

            score_map = dict(
                zip(candidates, scores)
            )

            ranking = rank_candidates(
                candidates,
                scores
            )[:k]

            for position, item_id in enumerate(
                ranking,
                start=1
            ):

                destination = indexed_catalog.loc[
                    item_id
                ]

                features = destination[
                    ITEM_COLUMNS
                ].to_numpy(dtype=float)

                compatible = bool(
                    features @ preferences
                )

                recommendation_rows.append({
                    "UserID": user_id,

                    "Profile": profile["Profile"],

                    "Model": name,

                    "Position": position,

                    "ItemID": item_id,

                    "Name": destination["Name"],

                    "Type": destination["Type"],

                    "Score": score_map[item_id],

                    "PreferenceMatch": compatible,

                    "TrainInteractions": profile[
                        "TrainInteractions"
                    ]
                })

    return (
        pd.DataFrame(history_rows),
        pd.DataFrame(recommendation_rows)
    )

def simulate_route_capacity(
    exposure,
    catalog,
    k,
    monthly_users,
    warm_fraction,
    conversion_rate,
    average_party_size,
    capacity_by_item
):

    if not 0 <= warm_fraction <= 1:
        raise ValueError("Proporción warm inválida.")

    if not 0 <= conversion_rate <= 1:
        raise ValueError("Conversión inválida.")

    if monthly_users < 0 or average_party_size <= 0:
        raise ValueError("Parámetros de demanda inválidos.")

    data = exposure.loc[
        exposure["K"] == k
    ]

    warm = data.loc[
        data["Split"] == "test",
        ["Model", "ItemID", "FirstPositionShare_mean"]
    ].rename(columns={
        "FirstPositionShare_mean": "WarmShare"
    })

    cold = data.loc[
        data["Split"] == "cold_test",
        ["Model", "ItemID", "FirstPositionShare_mean"]
    ].rename(columns={
        "FirstPositionShare_mean": "ColdShare"
    })

    table = warm.merge(
        cold,
        on=["Model", "ItemID"],
        validate="one_to_one"
    )

    table["CombinedShare"] = (
        warm_fraction * table["WarmShare"]
        + (1 - warm_fraction) * table["ColdShare"]
    )

    table["ExpectedBookings"] = (
        monthly_users
        * conversion_rate
        * table["CombinedShare"]
    )

    table["ExpectedPassengers"] = (
        table["ExpectedBookings"]
        * average_party_size
    )

    table["Capacity"] = table["ItemID"].map(
        capacity_by_item
    )

    if (
        table["Capacity"].isna().any()
        or (table["Capacity"] <= 0).any()
    ):
        raise ValueError(
            "Todas las rutas deben tener capacidad positiva."
        )

    table["Utilization"] = (
        table["ExpectedPassengers"]
        / table["Capacity"]
    )

    table["CapacityShortfall"] = (
        table["ExpectedPassengers"]
        - table["Capacity"]
    ).clip(lower=0)

    table["UnusedCapacity"] = (
        table["Capacity"]
        - table["ExpectedPassengers"]
    ).clip(lower=0)

    table = table.merge(
        catalog[["ItemID", "Name"]],
        on="ItemID",
        validate="many_to_one"
    )

    summary = table.groupby(
        "Model",
        as_index=False
    ).agg(
        TotalExpectedBookings=("ExpectedBookings", "sum"),
        TotalExpectedPassengers=("ExpectedPassengers", "sum"),
        TotalShortfall=("CapacityShortfall", "sum"),
        TotalUnusedCapacity=("UnusedCapacity", "sum"),
        MaximumUtilization=("Utilization", "max")
    )

    return summary, table

def build_campaign_audience(
    train,
    users,
    catalog,
    neural_model,
    k
):

    history = build_history(train)

    catalog_ids = catalog["ItemID"].tolist()

    indexed_catalog = catalog.set_index(
        "ItemID"
    )

    rows = []

    for _, profile in users.iterrows():

        user_id = int(profile["UserID"])

        candidates = get_candidates(
            user_id,
            catalog_ids,
            history
        )

        if not candidates:
            continue

        preferences = profile[
            PREFERENCE_COLUMNS
        ].to_numpy(dtype=float)

        scores = neural_model.score(
            user_id,
            candidates
        )

        ranking = rank_candidates(
            candidates,
            scores
        )

        positions = {
            item_id: position
            for position, item_id in enumerate(
                ranking,
                start=1
            )
        }

        score_map = dict(
            zip(candidates, scores)
        )

        for item_id in candidates:

            item = indexed_catalog.loc[
                item_id
            ]

            item_features = item[
                ITEM_COLUMNS
            ].to_numpy(dtype=float)

            compatible = bool(
                preferences @ item_features
            )

            if not compatible:
                continue

            n_history = len(
                history.get(user_id, set())
            )

            rows.append({
                "UserID": user_id,

                "ItemID": item_id,

                "Name": item["Name"],

                "Type": item["Type"],

                "TrainInteractions": n_history,

                "Scenario": (
                    "Cold" if n_history == 0
                    else "Warm"
                ),

                "NumberOfAdults": int(
                    profile["NumberOfAdults"]
                ),

                "NumberOfChildren": int(
                    profile["NumberOfChildren"]
                ),

                "NeuralScore": float(
                    score_map[item_id]
                ),

                "NeuralPosition": positions[
                    item_id
                ],

                "Priority": int(
                    positions[item_id] <= k
                )
            })

    audience = pd.DataFrame(rows)

    if audience.empty:
        raise ValueError(
            "No existen usuarios compatibles."
        )

    return audience

MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12
}


def is_recommended_month(season, month):

    if month not in range(1, 13):
        raise ValueError("Mes inválido.")

    season = str(season).strip().lower()

    season = (
        season.replace("–", "-")
        .replace("—", "-")
        .replace(" to ", "-")
    )

    parts = season.split("-")

    if len(parts) != 2:
        raise ValueError(
            f"Temporada no reconocida: {season}"
        )

    start = MONTHS[parts[0].strip()[:3]]
    end = MONTHS[parts[1].strip()[:3]]

    if start <= end:
        return start <= month <= end

    return month >= start or month <= end


def summarize_campaign(
    audience,
    catalog,
    campaign_month
):

    summary = audience.groupby(
        ["ItemID", "Name", "Type"],
        as_index=False
    ).agg(
        CompatibleUsers=("UserID", "nunique"),

        PriorityUsers=("Priority", "sum"),

        MeanNeuralScore=("NeuralScore", "mean")
    )

    # Contar usuarios nuevos por destino.
    cold_counts = audience.loc[
        audience["Scenario"] == "Cold"
    ].groupby(
        "ItemID"
    )["UserID"].nunique()

    summary["ColdUsers"] = (
        summary["ItemID"]
        .map(cold_counts)
        .fillna(0)
        .astype(int)
    )

    summary["WarmUsers"] = (
        summary["CompatibleUsers"]
        - summary["ColdUsers"]
    )

    summary["PriorityRate"] = (
        summary["PriorityUsers"]
        / summary["CompatibleUsers"]
    )

    summary = summary.merge(
        catalog[["ItemID", "BestTimeToVisit"]],
        on="ItemID",
        validate="one_to_one"
    )

    summary["SeasonCompatible"] = (
        summary["BestTimeToVisit"].apply(
            lambda season: is_recommended_month(
                season,
                campaign_month
            )
        )
    )

    summary = summary.sort_values(
        [
            "SeasonCompatible",
            "CompatibleUsers",
            "PriorityUsers",
            "ItemID"
        ],
        ascending=[False, False, False, True]
    ).reset_index(drop=True)

    eligible = summary.loc[
        summary["SeasonCompatible"]
    ]

    if eligible.empty:
        raise ValueError(
            "No hay destinos compatibles con el mes."
        )

    selected = eligible.iloc[0]

    selected_audience = audience.loc[
        audience["ItemID"] == selected["ItemID"]
    ].copy()

    selected_audience = (
        selected_audience.sort_values(
            ["Priority", "UserID"],
            ascending=[False, True]
        )
    )

    return summary, selected, selected_audience

def simulate_campaign_conversions(
    audience,
    scenarios
):

    audience = audience.drop_duplicates(
        "UserID"
    )

    rows = []

    segments = {
        "All compatible users": audience,

        "Neural priority users": audience.loc[
            audience["Priority"] == 1
        ],

        "Warm users": audience.loc[
            audience["Scenario"] == "Warm"
        ],

        "Cold users": audience.loc[
            audience["Scenario"] == "Cold"
        ]
    }

    for segment_name, group in segments.items():

        total = len(group)

        party_sizes = (
            group["NumberOfAdults"]
            + group["NumberOfChildren"]
        )

        for scenario in scenarios:

            contact = scenario["contact_rate"]

            conversion = scenario["conversion_rate"]

            if not (
                0 <= contact <= 1
                and 0 <= conversion <= 1
            ):
                raise ValueError(
                    "Tasas fuera del intervalo válido."
                )

            rows.append({
                "Segment": segment_name,

                "Scenario": scenario["name"],

                "AudienceSize": total,

                "ContactRate": contact,

                "ConversionRate": conversion,

                "ExpectedContacts": (
                    total * contact
                ),

                "ExpectedBookings": (
                    total * contact * conversion
                ),

                "ExpectedPassengers": (
                    party_sizes.sum()
                    * contact
                    * conversion
                )
            })

    return pd.DataFrame(rows)
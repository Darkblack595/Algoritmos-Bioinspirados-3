import json
import hashlib

import pandas as pd

from .data_analysis import ROOT_DIR, load_config


def load_processed_data(split="train"):

    allowed_splits = {
        "train",
        "validation",
        "test",
        "cold_validation",
        "cold_test"
    }

    if split not in allowed_splits:
        raise ValueError(
            f"Partición desconocida: {split}"
        )

    config = load_config()

    directory = (
        ROOT_DIR / config["processed_data_dir"]
    )

    metadata = json.loads(
        (directory / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    # Detectar cambios en parámetros que
    # requieren regenerar las particiones.
    expected = {
        "partition_seed": config["seed"],
        "relevance_threshold": (
            config["relevance_threshold"]
        ),
        "rating_aggregation": (
            config["rating_aggregation"]
        ),
        "cold_validation_fraction": (
            config["cold_validation_fraction"]
        ),
        "cold_test_fraction": (
            config["cold_test_fraction"]
        )
    }

    for key, value in expected.items():

        if metadata[key] != value:
            raise ValueError(
                f"Configuración modificada: {key}. "
                "Regenera los datos procesados."
            )

    tables = {}

    for name in ["users", "catalog", split]:

        path = directory / f"{name}.csv"

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        expected_hash = metadata["sha256"][
            path.name
        ]

        if actual_hash != expected_hash:
            raise ValueError(
                f"Archivo modificado: {path.name}"
            )

        tables[name] = pd.read_csv(path)

    return tables


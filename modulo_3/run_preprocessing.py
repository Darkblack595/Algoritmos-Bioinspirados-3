import json
import hashlib

import pandas as pd

from src.data_analysis import (
    ROOT_DIR,
    load_config,
    load_data,
    validate_data,
    build_interactions
)

from src.preprocessing import (
    build_catalog,
    build_users,
    encode_catalog,
    aggregate_interactions
)

from src.splitting import (
    split_interactions,
    validate_splits,
    summarize_splits,
    build_user_segments
)


def main():

    config = load_config()

    processed_dir = (
        ROOT_DIR / config["processed_data_dir"]
    )

    results_dir = (
        ROOT_DIR / config["results_dir"]
    )

    processed_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Cargar y validar datos originales.
    data = load_data(config)
    validate_data(data)

    # 2. Construir entidades procesadas.
    catalog, mapping = build_catalog(data)

    users = build_users(data, catalog)

    catalog = encode_catalog(catalog)

    # 3. Agregar las interacciones.
    events = build_interactions(data)

    interactions = aggregate_interactions(
        events,
        mapping,
        config
    )

    # 4. Generar las particiones.
    assigned = split_interactions(
        interactions,
        config
    )

    partitions = validate_splits(assigned)

    # 5. Generar estadísticas.
    summary = summarize_splits(
        partitions,
        config
    )

    segments = build_user_segments(
        users,
        partitions,
        config
    )

    # 6. Construir inventario de tablas.
    tables = {
        "users": users,
        "catalog": catalog,
        "destination_mapping": mapping,
        "interactions": interactions,
        "user_segments": segments
    }

    tables.update(partitions)

    # 7. Guardar archivos y verificar integridad.
    hashes = {}

    for name, table in tables.items():

        path = processed_dir / f"{name}.csv"

        table.to_csv(
            path,
            index=False,
            encoding="utf-8",
            lineterminator="\n"
        )

        hashes[path.name] = (
            hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        )

        print(
            f"Guardado: {path.name} "
            f"({len(table)} registros)"
        )

    # 8. Guardar metadatos.
    metadata = {
        "dataset": (
            "amanmehra23/"
            "travelrecommendation-dataset"
        ),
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
        ),
        "catalog_size": len(catalog),
        "total_users": len(users),
        "total_pairs": len(interactions),
        "sha256": hashes
    }

    metadata_path = (
        processed_dir / "metadata.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # 9. Guardar resumen de particiones.
    summary.to_csv(
        results_dir / "resumen_particiones.csv",
        index=False
    )

    print("\nResumen de particiones:")
    print(summary.to_string(index=False))

    print(
        "\nPreprocesamiento completado."
    )


if __name__ == "__main__":
    main()
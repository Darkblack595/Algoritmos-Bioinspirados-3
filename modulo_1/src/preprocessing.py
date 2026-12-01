"""Construcción de la serie diaria, calendario y particiones temporales."""
import json
from datetime import date, datetime, timezone

import holidays
import numpy as np
import pandas as pd
from dateutil.easter import easter

from .data_analysis import resolve_path, sha256_file


NUMERIC_COLUMNS = ("pasajeros", "despachos", "registros")


def _to_date(value: str | pd.Timestamp | date) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


def filter_periods(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Filtra el periodo de análisis y elimina los periodos excluidos."""
    data = frame.copy()
    data["fecha"] = pd.to_datetime(data["fecha_despacho"], errors="coerce").dt.normalize()

    start = _to_date(config["split"]["train_start"])
    end = _to_date(config["split"]["test_end"])
    data = data[(data["fecha"] >= start) & (data["fecha"] <= end)]

    for excluded_start, excluded_end in config.get("excluded_periods", []):
        excluded_start = _to_date(excluded_start)
        excluded_end = _to_date(excluded_end)
        data = data[
            ~(
                (data["fecha"] >= excluded_start)
                & (data["fecha"] <= excluded_end)
            )
        ]

    data = data.dropna(subset=["fecha"])
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)

    data = data[data["pasajeros"] >= 0]
    data = data[data["despachos"] >= 0]

    grouped = (
        data.groupby(
            [
                "fecha",
                "municipio_origen_ruta",
                "municipio_destino_ruta",
            ],
            as_index=False,
        )[list(NUMERIC_COLUMNS)]
        .sum()
    )
    grouped["route_id"] = (
        grouped["municipio_origen_ruta"].astype(str).str.zfill(5)
        + "->"
        + grouped["municipio_destino_ruta"].astype(str).str.zfill(5)
    )
    return grouped


def build_calendar(start: str, end: str) -> pd.DataFrame:
    """Calendario diario con festivos colombianos y temporadas."""
    dates = pd.date_range(start=start, end=end, freq="D")
    years = range(dates.min().year, dates.max().year + 1)
    colombia = holidays.country_holidays("CO", years=years, language="es")
    holiday_names = {pd.Timestamp(day): name for day, name in colombia.items()}

    easter_dates = set()
    for year in years:
        sunday = pd.Timestamp(easter(year))
        for offset in range(-7, 1):
            easter_dates.add(sunday + pd.Timedelta(days=offset))

    rows = []
    for day in dates:
        is_holiday = day in holiday_names
        is_bridge = is_holiday and day.day_of_week in (0, 4)
        high_season = (
            (day.month == 12 and day.day >= 15)
            or (day.month == 1 and day.day <= 15)
            or (day.month == 6 and day.day >= 15)
            or (day.month == 7 and day.day <= 15)
            or day in easter_dates
        )
        rows.append(
            {
                "fecha": day,
                "dia_semana": day.day_of_week,
                "dia_mes": day.day,
                "mes": day.month,
                "semana_iso": int(day.isocalendar().week),
                "es_fin_semana": day.day_of_week >= 5,
                "festivo": is_holiday,
                "nombre_festivo": holiday_names.get(day, ""),
                "es_puente": is_bridge,
                "temporada_alta": high_season,
            }
        )

    return pd.DataFrame(rows)


def assign_split(dates: pd.Series, config: dict) -> pd.Series:
    """Asigna train, validation o test según los cortes temporales."""
    split = pd.Series("excluded", index=dates.index, dtype="object")
    ranges = config["split"]
    for name in ("train", "validation", "test"):
        start = _to_date(ranges[f"{name}_start"])
        end = _to_date(ranges[f"{name}_end"])
        mask = (dates >= start) & (dates <= end)
        split.loc[mask] = name
    return split


def complete_series(
    frame: pd.DataFrame,
    calendar: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """Completa el calendario por ruta y marca los días sin registro."""
    allowed_dates = calendar["fecha"]
    rows = []

    for route_id, group in frame.groupby("route_id", sort=True):
        route = group.set_index("fecha").reindex(allowed_dates)
        route["route_id"] = route_id
        route["observado"] = route["pasajeros"].notna()
        for column in NUMERIC_COLUMNS:
            route[column] = route[column].fillna(0)
        route = route.reset_index().rename(columns={"index": "fecha"})
        rows.append(route)

    if not rows:
        raise RuntimeError("No hay rutas para completar.")

    result = pd.concat(rows, ignore_index=True)
    result = result.merge(calendar, on="fecha", how="left")
    result["split"] = assign_split(result["fecha"], config)
    result["bloque"] = result["split"]
    result = result[
        [
            "route_id",
            "fecha",
            "pasajeros",
            "despachos",
            "registros",
            "observado",
            "split",
            "bloque",
            "dia_semana",
            "dia_mes",
            "mes",
            "semana_iso",
            "es_fin_semana",
            "festivo",
            "nombre_festivo",
            "es_puente",
            "temporada_alta",
        ]
    ].sort_values(["route_id", "fecha"]).reset_index(drop=True)
    return result


def build_routes_table(config: dict) -> pd.DataFrame:
    """Copia la selección de rutas y agrega una etiqueta legible."""
    path = resolve_path(config["raw_data_dir"]) / "routes_selected.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Ejecuta primero run_download.py."
        )
    routes = pd.read_csv(path, dtype={"municipio_origen_ruta": str, "municipio_destino_ruta": str})
    routes["municipio_origen_ruta"] = routes["municipio_origen_ruta"].str.zfill(5)
    routes["municipio_destino_ruta"] = routes["municipio_destino_ruta"].str.zfill(5)
    routes["route_id"] = (
        routes["municipio_origen_ruta"]
        + "->"
        + routes["municipio_destino_ruta"]
    )
    return routes


def save_processed(
    daily: pd.DataFrame,
    calendar: pd.DataFrame,
    routes: pd.DataFrame,
    config: dict,
) -> dict:
    """Guarda las tablas procesadas y sus hashes."""
    processed_dir = resolve_path(config["processed_data_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "daily_series": processed_dir / "daily_series.csv",
        "calendar": processed_dir / "calendar.csv",
        "routes": processed_dir / "routes.csv",
    }
    daily.to_csv(paths["daily_series"], index=False)
    calendar.to_csv(paths["calendar"], index=False)
    routes.to_csv(paths["routes"], index=False)

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": config["dataset"]["id"],
        "dataset_url": config["dataset"]["url"],
        "periods": config["split"],
        "excluded_periods": config.get("excluded_periods", []),
        "horizon": config["horizon"],
        "quantiles": config["quantiles"],
        "routes": routes["route_id"].tolist(),
        "n_rows": int(len(daily)),
        "n_routes": int(daily["route_id"].nunique()),
        "sha256": {
            name: sha256_file(path) for name, path in paths.items()
        },
    }
    metadata_path = processed_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata


def main(config: dict) -> dict:
    from .data_analysis import load_config  # import local para evitar ciclos
    from .eda import load_daily

    if config is None:
        config = load_config()

    raw = load_daily(config)
    filtered = filter_periods(raw, config)
    calendar = build_calendar(
        config["split"]["train_start"],
        config["split"]["test_end"],
    )

    # Se eliminan todos los periodos excluidos del calendario.
    for excluded_start, excluded_end in config.get("excluded_periods", []):
        calendar = calendar[
            ~calendar["fecha"].between(
                _to_date(excluded_start),
                _to_date(excluded_end),
            )
        ]

    calendar = calendar.reset_index(drop=True)
    daily = complete_series(filtered, calendar, config)
    routes = build_routes_table(config)
    metadata = save_processed(daily, calendar, routes, config)

    print(f"Serie diaria: {len(daily)} filas, {daily['route_id'].nunique()} rutas")
    print(daily.groupby("split").agg(
        filas=("route_id", "size"),
        rutas=("route_id", "nunique"),
        fecha_min=("fecha", "min"),
        fecha_max=("fecha", "max"),
    ).to_string())
    print(f"Metadatos: {resolve_path(config['processed_data_dir']) / 'metadata.json'}")
    return metadata

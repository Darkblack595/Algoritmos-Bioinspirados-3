"""Adquisición de datos del módulo 1 desde la API de Socrata.

El conjunto tiene ~49 millones de filas y una consulta agregada de todo un año
puede expirar. Por eso se consulta por ruta y por año, se cachea cada respuesta
y se construye una serie diaria agregada.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from .data_analysis import ensure_directories, load_config, resolve_path, sha256_file


DATE_FIELDS = {
    "pasajeros": "pasajeros",
    "despachos": "despachos",
    "registros": "registros",
}

DAILY_COLUMNS = [
    "fecha_despacho",
    "municipio_origen_ruta",
    "municipio_destino_ruta",
    "pasajeros",
    "despachos",
    "registros",
]


class SocrataClient:
    """Cliente mínimo con reintentos para la API de datos.gov.co."""

    def __init__(
        self,
        url: str,
        timeout: int = 120,
        max_retries: int = 5,
        backoff_seconds: float = 2.0,
        sleep_seconds: float = 1.0,
    ) -> None:
        self.url = url
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.sleep_seconds = sleep_seconds
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Algoritmos-Bioinspirados-3/1.0 "
                    "(trabajo academico; datos.gov.co)"
                )
            }
        )

    def get(self, params: dict) -> list[dict]:
        """Ejecuta una consulta SoQL y devuelve una lista de registros."""
        last_error = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.session.get(
                    self.url,
                    params=params,
                    timeout=self.timeout,
                )

                if response.status_code == 200:
                    payload = response.json()
                    if not isinstance(payload, list):
                        raise RuntimeError(
                            "La API devolvió una respuesta que no es una lista."
                        )
                    time.sleep(self.sleep_seconds)
                    return payload

                if response.status_code in (429, 500, 502, 503, 504):
                    last_error = (
                        f"HTTP {response.status_code}: "
                        f"{response.text[:200]}"
                    )
                else:
                    response.raise_for_status()

            except requests.RequestException as error:
                last_error = str(error)

            wait = self.backoff_seconds ** attempt
            print(
                f"  Reintento {attempt}/{self.max_retries} "
                f"en {wait:.1f}s ({last_error})"
            )
            time.sleep(wait)

        raise RuntimeError(
            f"No se pudo completar la consulta: {last_error}"
        )


def _date_range(start: str, end: str) -> str:
    return (
        f"fecha_despacho >= '{start}T00:00:00' AND "
        f"fecha_despacho < '{end}T00:00:00'"
    )


def fetch_top_routes(
    client: SocrataClient,
    start: str,
    end: str,
    limit: int,
) -> pd.DataFrame:
    """Devuelve las rutas con más pasajeros en un periodo de referencia."""
    params = {
        "$select": (
            "municipio_origen_ruta, municipio_destino_ruta, "
            "sum(pasajeros) as pasajeros, "
            "sum(despachos) as despachos, "
            "count(*) as registros"
        ),
        "$where": _date_range(start, end),
        "$group": "municipio_origen_ruta, municipio_destino_ruta",
        "$order": "pasajeros DESC",
        "$limit": str(limit),
    }
    print(
        f"Consultando rutas candidatas entre {start} y {end} "
        f"(top {limit})..."
    )
    rows = client.get(params)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "municipio_origen_ruta",
                "municipio_destino_ruta",
                "pasajeros",
                "despachos",
                "registros",
            ]
        )

    for column in ("pasajeros", "despachos", "registros"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0)

    for column in ("municipio_origen_ruta", "municipio_destino_ruta"):
        frame[column] = frame[column].astype(str).str.zfill(5)

    return frame


def select_routes(
    candidates: pd.DataFrame,
    max_routes: int,
    include_reverse: bool,
    exclude_route_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Selecciona pares origen-destino y, si se pide, sus sentidos de regreso."""
    selected = []
    seen = set()
    excluded = set(exclude_route_ids or [])

    known = {
        (
            str(row.municipio_origen_ruta).zfill(5),
            str(row.municipio_destino_ruta).zfill(5),
        ): (int(row.pasajeros), int(row.despachos))
        for row in candidates.itertuples(index=False)
    }

    for row in candidates.itertuples(index=False):
        origin = str(row.municipio_origen_ruta).zfill(5)
        destination = str(row.municipio_destino_ruta).zfill(5)
        if origin == destination:
            continue

        pairs = [(origin, destination)]
        if include_reverse:
            pairs.append((destination, origin))

        for pair_origin, pair_destination in pairs:
            route_id = f"{pair_origin}->{pair_destination}"
            if route_id in seen or route_id in excluded:
                continue
            seen.add(route_id)
            reference_passengers, reference_dispatches = known.get(
                (pair_origin, pair_destination),
                (None, None),
            )
            selected.append(
                {
                    "route_id": route_id,
                    "municipio_origen_ruta": pair_origin,
                    "municipio_destino_ruta": pair_destination,
                    "reference_passengers": reference_passengers,
                    "reference_dispatches": reference_dispatches,
                }
            )
            if len(selected) >= max_routes:
                return pd.DataFrame(selected)

    return pd.DataFrame(selected)


def fetch_route_daily(
    client: SocrataClient,
    origin: str,
    destination: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Descarga la serie diaria agregada de una ruta en un rango de fechas."""
    where = (
        f"{_date_range(start, end)} AND "
        f"municipio_origen_ruta='{origin}' AND "
        f"municipio_destino_ruta='{destination}'"
    )
    params = {
        "$select": (
            "fecha_despacho, municipio_origen_ruta, municipio_destino_ruta, "
            "sum(pasajeros) as pasajeros, "
            "sum(despachos) as despachos, "
            "count(*) as registros"
        ),
        "$where": where,
        "$group": (
            "fecha_despacho, municipio_origen_ruta, municipio_destino_ruta"
        ),
        "$order": "fecha_despacho",
        "$limit": "50000",
    }
    rows = client.get(params)
    frame = pd.DataFrame(rows, columns=DAILY_COLUMNS)
    if frame.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)

    frame["fecha_despacho"] = pd.to_datetime(
        frame["fecha_despacho"],
        errors="coerce",
    )
    for column in ("pasajeros", "despachos", "registros"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0)

    frame["municipio_origen_ruta"] = str(origin).zfill(5)
    frame["municipio_destino_ruta"] = str(destination).zfill(5)
    return frame.dropna(subset=["fecha_despacho"]).reset_index(drop=True)


def _year_chunks(start: str, end: str) -> list[tuple[str, str]]:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    chunks = []
    for year in range(start_ts.year, end_ts.year + 1):
        chunk_start = max(start_ts, pd.Timestamp(year=year, month=1, day=1))
        chunk_end = min(end_ts, pd.Timestamp(year=year + 1, month=1, day=1))
        if chunk_start < chunk_end:
            chunks.append(
                (
                    chunk_start.strftime("%Y-%m-%d"),
                    chunk_end.strftime("%Y-%m-%d"),
                )
            )
    return chunks


def download_routes(config: dict, force: bool = False) -> pd.DataFrame:
    """Descarga las rutas configuradas y devuelve la serie diaria combinada."""
    directories = ensure_directories(config)
    raw_dir = directories["raw_data_dir"]
    daily_dir = raw_dir / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)

    download_config = config["download"]
    client = SocrataClient(
        url=config["dataset"]["url"],
        timeout=download_config["request_timeout"],
        max_retries=download_config["max_retries"],
        backoff_seconds=download_config["backoff_seconds"],
        sleep_seconds=download_config["sleep_seconds"],
    )

    candidates_path = raw_dir / "routes_candidates.csv"
    if candidates_path.exists() and not force:
        candidates = pd.read_csv(candidates_path, dtype=str)
        for column in ("pasajeros", "despachos", "registros"):
            if column in candidates:
                candidates[column] = pd.to_numeric(
                    candidates[column],
                    errors="coerce",
                ).fillna(0)
        print(f"Rutas candidatas en caché: {candidates_path}")
    else:
        selection = config["route_selection"]
        candidates = fetch_top_routes(
            client,
            selection["reference_start"],
            selection["reference_end"],
            selection["candidate_limit"],
        )
        candidates.to_csv(candidates_path, index=False)
        print(f"Rutas candidatas guardadas en {candidates_path}")

    selection = config["route_selection"]
    routes = select_routes(
        candidates,
        max_routes=selection["max_routes"],
        include_reverse=selection["include_reverse"],
        exclude_route_ids=selection.get("exclude_route_ids", []),
    )
    if routes.empty:
        raise RuntimeError("No se seleccionó ninguna ruta.")
    routes.to_csv(raw_dir / "routes_selected.csv", index=False)
    print(f"Rutas seleccionadas: {len(routes)}")
    print(routes[["route_id", "reference_passengers"]].to_string(index=False))

    frames = []
    log = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": config["dataset"]["id"],
        "dataset_url": config["dataset"]["url"],
        "download": download_config,
        "routes": routes.to_dict(orient="records"),
        "files": [],
    }

    for route in routes.itertuples(index=False):
        origin = str(route.municipio_origen_ruta).zfill(5)
        destination = str(route.municipio_destino_ruta).zfill(5)
        route_id = f"{origin}->{destination}"
        route_frames = []

        for start, end in _year_chunks(
            download_config["start_date"],
            download_config["end_date"],
        ):
            cache_path = daily_dir / f"{origin}_{destination}_{start[:4]}.csv"
            if cache_path.exists() and not force:
                frame = pd.read_csv(
                    cache_path,
                    parse_dates=["fecha_despacho"],
                    dtype={
                        "municipio_origen_ruta": str,
                        "municipio_destino_ruta": str,
                    },
                )
                print(f"  {route_id} {start[:4]}: caché ({len(frame)} filas)")
            else:
                print(f"  {route_id} {start[:4]}: descargando...")
                frame = fetch_route_daily(
                    client,
                    origin,
                    destination,
                    start,
                    end,
                )
                frame.to_csv(cache_path, index=False)
                print(f"  {route_id} {start[:4]}: {len(frame)} filas")

            route_frames.append(frame)
            log["files"].append(
                {
                    "route_id": route_id,
                    "year": int(start[:4]),
                    "path": str(cache_path.relative_to(resolve_path("."))),
                    "rows": int(len(frame)),
                    "sha256": (
                        sha256_file(cache_path) if cache_path.exists() else None
                    ),
                }
            )

        if route_frames:
            route_frame = pd.concat(route_frames, ignore_index=True)
            frames.append(route_frame)

    if not frames:
        raise RuntimeError("No se descargaron datos.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(
        subset=[
            "fecha_despacho",
            "municipio_origen_ruta",
            "municipio_destino_ruta",
        ]
    ).sort_values(
        ["municipio_origen_ruta", "municipio_destino_ruta", "fecha_despacho"]
    )
    combined_path = raw_dir / "daily_raw.csv"
    combined.to_csv(combined_path, index=False)

    log["combined"] = {
        "path": str(combined_path.relative_to(resolve_path("."))),
        "rows": int(len(combined)),
        "sha256": sha256_file(combined_path),
    }
    log_path = raw_dir / "download_log.json"
    log_path.write_text(
        json.dumps(log, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSerie diaria combinada: {combined_path} ({len(combined)} filas)")
    print(f"Log: {log_path}")
    return combined


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Descarga las rutas del módulo 1 desde datos.gov.co."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Ruta al config.json (por defecto modulo_1/config.json).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignora la caché y vuelve a descargar.",
    )
    parser.add_argument(
        "--candidates-only",
        action="store_true",
        help="Solo consulta y guarda las rutas candidatas.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    directories = ensure_directories(config)
    raw_dir = directories["raw_data_dir"]

    if args.candidates_only:
        selection = config["route_selection"]
        client = SocrataClient(
            url=config["dataset"]["url"],
            timeout=config["download"]["request_timeout"],
            max_retries=config["download"]["max_retries"],
            backoff_seconds=config["download"]["backoff_seconds"],
            sleep_seconds=config["download"]["sleep_seconds"],
        )
        candidates = fetch_top_routes(
            client,
            selection["reference_start"],
            selection["reference_end"],
            selection["candidate_limit"],
        )
        path = raw_dir / "routes_candidates.csv"
        candidates.to_csv(path, index=False)
        print(candidates.to_string(index=False))
        print(f"\nGuardado en {path}")
        return

    download_routes(config, force=args.force)


if __name__ == "__main__":
    main()

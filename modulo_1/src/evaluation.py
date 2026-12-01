"""Evaluación con origen rodante y métricas de pronóstico."""
import numpy as np
import pandas as pd

from .baselines import baseline_predictions
from .features import (
    build_route_series,
    build_windows,
    load_processed,
    window_split,
)
from .models_nn import (
    build_pooled_dataset,
    predict_neural,
    train_neural,
)


BASELINES = ("naive_semanal", "naive_anual", "ridge", "ar")
NEURAL = ("mlp", "lstm", "gru")


def make_route_onehot(route_ids: list[str]) -> dict[str, np.ndarray]:
    """Codificación one-hot estable de las rutas."""
    matrix = np.eye(len(route_ids), dtype=np.float32)
    return {route_id: matrix[index] for index, route_id in enumerate(route_ids)}


def window_target(
    series,
    origin: pd.Timestamp,
    horizon: int,
) -> tuple[int, pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Índice de referencia, fechas y valores reales de una ventana."""
    ref_idx = series.reference_index(origin)
    dates = series.dates[ref_idx + 1 : ref_idx + 1 + horizon]
    values = series.y[ref_idx + 1 : ref_idx + 1 + horizon]
    observed = series.observed[ref_idx + 1 : ref_idx + 1 + horizon]
    return ref_idx, dates, values, observed


def collect_window(
    series_map: dict,
    route_ids: list[str],
    window: dict,
    model_names: list[str],
    config: dict,
    seeds: list[int],
    route_onehot: dict[str, np.ndarray],
) -> list[dict]:
    """Genera los pronósticos de una ventana para todos los modelos."""
    origin = window["origin"]
    horizon = int(config["horizon"])
    window_size = int(config["neural"]["window"])
    alpha = float(config["evaluation"]["ridge_alpha"])
    split = window["split"]
    records: list[dict] = []

    targets = {
        route_id: window_target(series_map[route_id], origin, horizon)
        for route_id in route_ids
    }

    for model_name in model_names:
        if model_name in BASELINES:
            predictions = baseline_predictions(
                model_name,
                series_map,
                route_ids,
                origin,
                window_size,
                horizon,
                alpha,
                route_onehot,
            )
            for route_id in route_ids:
                _, dates, values, observed = targets[route_id]
                for step, (date, value, is_observed) in enumerate(
                    zip(dates, values, observed),
                    start=1,
                ):
                    if not is_observed:
                        continue
                    records.append(
                        {
                            "model": model_name,
                            "route_id": route_id,
                            "origin": origin,
                            "fecha": date,
                            "horizon": step,
                            "split": split,
                            "seed": -1,
                            "y_true": float(value),
                            "y_pred": float(predictions[route_id][step - 1]),
                            "q90": np.nan,
                        }
                    )
        elif model_name in NEURAL:
            data = build_pooled_dataset(
                series_map,
                route_ids,
                origin,
                window_size,
                horizon,
                route_onehot,
            )
            for seed in seeds:
                model, standardizer = train_neural(
                    model_name,
                    data,
                    horizon,
                    window_size,
                    config,
                    seed,
                )
                predictions = predict_neural(
                    model,
                    standardizer,
                    series_map,
                    route_ids,
                    origin,
                    window_size,
                    horizon,
                    route_onehot,
                )
                for route_id in route_ids:
                    _, dates, values, observed = targets[route_id]
                    mean, upper = predictions[route_id]
                    for step, (date, value, is_observed) in enumerate(
                        zip(dates, values, observed),
                        start=1,
                    ):
                        if not is_observed:
                            continue
                        records.append(
                            {
                                "model": model_name,
                                "route_id": route_id,
                                "origin": origin,
                                "fecha": date,
                                "horizon": step,
                                "split": split,
                                "seed": int(seed),
                                "y_true": float(value),
                                "y_pred": float(mean[step - 1]),
                                "q90": float(upper[step - 1]),
                            }
                        )
        else:
            raise ValueError(f"Modelo desconocido: {model_name}")

    return records


def finalize_forecasts(forecasts: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Promedia semillas y calibra el P90 de los modelos de referencia."""
    quantile = float(max(config["quantiles"]))
    keys = ["model", "route_id", "origin", "fecha", "horizon", "split"]

    aggregated = (
        forecasts.groupby(keys, as_index=False)
        .agg(
            y_true=("y_true", "first"),
            y_pred=("y_pred", "mean"),
            q90=("q90", "mean"),
            n_seeds=("seed", "nunique"),
        )
    )

    # El P90 crudo es el aprendido por la red o, para los baselines, el punto.
    aggregated["q90_raw"] = aggregated["q90"].fillna(aggregated["y_pred"])

    validation = aggregated[aggregated["split"] == "validation"].copy()
    validation["residual"] = validation["y_true"] - validation["q90_raw"]
    offsets = (
        validation.groupby(["model", "route_id"])["residual"]
        .quantile(quantile)
        .rename("offset")
        .reset_index()
    )

    calibrated = aggregated.merge(
        offsets,
        on=["model", "route_id"],
        how="left",
    )
    aggregated["q90"] = np.clip(
        calibrated["q90_raw"] + calibrated["offset"].fillna(0.0),
        0,
        None,
    )
    return aggregated.drop(columns=["q90_raw"])


def _pinball(y_true: np.ndarray, prediction: np.ndarray, q: float) -> np.ndarray:
    difference = y_true - prediction
    return np.maximum(q * difference, (q - 1.0) * difference)


def add_error_columns(frame: pd.DataFrame, series_map: dict, config: dict) -> pd.DataFrame:
    """Agrega columnas de error y pérdidas por fila."""
    data = frame.copy()
    q90 = float(max(config["quantiles"]))
    q50 = float(min(config["quantiles"]))
    data["mase_denom"] = data["route_id"].map(
        {route_id: series.mase_denom for route_id, series in series_map.items()}
    )
    data["error"] = data["y_pred"] - data["y_true"]
    data["abs_error"] = data["error"].abs()
    data["sq_error"] = data["error"] ** 2
    data["mase_component"] = data["abs_error"] / data["mase_denom"]
    data["covered_90"] = (data["y_true"] <= data["q90"]).astype(float)
    data["pinball_90"] = _pinball(
        data["y_true"].to_numpy(),
        data["q90"].to_numpy(),
        q90,
    )
    data["pinball_50"] = _pinball(
        data["y_true"].to_numpy(),
        data["y_pred"].to_numpy(),
        q50,
    )
    return data


def summarize(
    frame: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    """Resume métricas para un conjunto de columnas de agrupación."""
    summary = (
        frame.groupby(group_columns, as_index=False)
        .agg(
            n=("abs_error", "size"),
            mae=("abs_error", "mean"),
            rmse=("sq_error", lambda values: float(np.sqrt(np.mean(values)))),
            mase=("mase_component", "mean"),
            sesgo=("error", "mean"),
            cobertura_90=("covered_90", "mean"),
            pinball_90=("pinball_90", "mean"),
            pinball_50=("pinball_50", "mean"),
        )
        .sort_values(group_columns)
        .reset_index(drop=True)
    )
    return summary


def horizon_bands(frame: pd.DataFrame) -> pd.DataFrame:
    """Bandas de error por horizonte: media y percentiles del error absoluto."""
    rows = []
    for (model, split, horizon), group in frame.groupby(
        ["model", "split", "horizon"]
    ):
        errors = group["abs_error"].to_numpy()
        rows.append(
            {
                "model": model,
                "split": split,
                "horizon": horizon,
                "mae": float(np.mean(errors)),
                "rmse": float(np.sqrt(np.mean(group["sq_error"]))),
                "p10": float(np.quantile(errors, 0.10)),
                "p50": float(np.quantile(errors, 0.50)),
                "p90": float(np.quantile(errors, 0.90)),
                "cobertura_90": float(group["covered_90"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["model", "split", "horizon"]
    ).reset_index(drop=True)


def seed_stability(raw_forecasts: pd.DataFrame, config: dict) -> pd.DataFrame:
    """MAE por semilla para los modelos neuronales: media y desviación."""
    neural = raw_forecasts[raw_forecasts["seed"] >= 0].copy()
    if neural.empty:
        return pd.DataFrame()
    neural["abs_error"] = (neural["y_pred"] - neural["y_true"]).abs()
    by_seed = (
        neural.groupby(["model", "split", "seed"], as_index=False)
        .agg(mae=("abs_error", "mean"))
    )
    summary = (
        by_seed.groupby(["model", "split"], as_index=False)
        .agg(
            semillas=("seed", "nunique"),
            mae_media=("mae", "mean"),
            mae_std=("mae", lambda values: float(np.std(values, ddof=0))),
            mae_min=("mae", "min"),
            mae_max=("mae", "max"),
        )
        .sort_values(["model", "split"])
        .reset_index(drop=True)
    )
    return summary


def run_experiments(config: dict, mode: str = "demo") -> dict:
    """Ejecuta todo el pipeline de evaluación y devuelve los artefactos."""
    from .data_analysis import ensure_directories

    directories = ensure_directories(config)
    if mode == "demo":
        # La demo no debe sobrescribir los resultados del experimento final.
        directories["results_dir"] = directories["results_dir"] / "demo"
        directories["figures_dir"] = directories["figures_dir"] / "demo"
        directories["results_dir"].mkdir(parents=True, exist_ok=True)
        directories["figures_dir"].mkdir(parents=True, exist_ok=True)

    daily = load_processed(config)
    series_map = build_route_series(daily, config)

    route_ids = sorted(series_map)
    demo = config["demo"]
    if mode == "demo":
        route_ids = route_ids[: int(demo["routes"])]
    elif mode == "medium":
        route_ids = route_ids[: int(config["evaluation"].get("medium_routes", len(route_ids)))]

    route_onehot = make_route_onehot(route_ids)
    windows = build_windows(config)
    if mode == "demo":
        windows = windows[: int(demo["window_limit"])]

    models = list(config["evaluation"]["models"])
    if mode == "demo":
        models = list(demo["models"])

    seeds_key = "final" if mode == "full" else mode
    seeds = list(range(int(config["seeds"][seeds_key])))

    print(f"Modo: {mode} | rutas: {len(route_ids)} | ventanas: {len(windows)}")
    print(f"Modelos: {models}")
    print(f"Semillas neuronales: {seeds}")

    records: list[dict] = []
    for index, window in enumerate(windows, start=1):
        window["split"] = window_split(window["dates"], config)
        print(
            f"  Ventana {index}/{len(windows)}: origen {window['origin'].date()} "
            f"({window['split']})"
        )
        records.extend(
            collect_window(
                series_map,
                route_ids,
                window,
                models,
                config,
                seeds,
                route_onehot,
            )
        )

    raw = pd.DataFrame.from_records(records)
    finalized = finalize_forecasts(raw, config)
    enriched = add_error_columns(finalized, series_map, config)

    global_metrics = summarize(enriched, ["model", "split"])
    route_metrics = summarize(enriched, ["model", "split", "route_id"])
    bands = horizon_bands(enriched)
    stability = seed_stability(raw, config)

    results_dir = directories["results_dir"]
    raw_path = results_dir / "forecasts_raw.csv"
    final_path = results_dir / "forecasts.csv"
    # Para no guardar archivos gigantes se descartan las semillas individuales.
    final_columns = [
        "model",
        "route_id",
        "origin",
        "fecha",
        "horizon",
        "split",
        "y_true",
        "y_pred",
        "q90",
        "n_seeds",
    ]
    finalized[final_columns].to_csv(final_path, index=False)
    enriched.to_csv(raw_path, index=False)
    global_metrics.to_csv(results_dir / "metrics_global.csv", index=False)
    route_metrics.to_csv(results_dir / "metrics_por_ruta.csv", index=False)
    bands.to_csv(results_dir / "metrics_por_horizonte.csv", index=False)
    if not stability.empty:
        stability.to_csv(results_dir / "metrics_por_semilla.csv", index=False)

    return {
        "forecasts": finalized,
        "enriched": enriched,
        "metrics_global": global_metrics,
        "metrics_por_ruta": route_metrics,
        "bands": bands,
        "stability": stability,
        "series_map": series_map,
        "route_ids": route_ids,
        "windows": windows,
        "directories": directories,
    }

"""Evaluación con origen rodante y métricas de pronóstico."""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .baselines import baseline_n_parameters, baseline_params, baseline_predictions
from .features import build_route_series, build_windows, load_processed, window_split
from .models_nn import build_pooled_dataset, neural_params, predict_neural, train_neural


BASELINES = ("naive_semanal", "naive_anual", "ridge", "ar")
NEURAL = ("mlp", "lstm", "gru")
HORIZON_GROUPS = ((1, 7, "1-7"), (8, 14, "8-14"), (15, 30, "15-30"))


def make_route_onehot(route_ids: list[str]) -> dict[str, np.ndarray]:
    """Codificación one-hot estable de las rutas."""
    matrix = np.eye(len(route_ids), dtype=np.float32)
    return {route_id: matrix[index] for index, route_id in enumerate(route_ids)}


def window_target(series, origin: pd.Timestamp, horizon: int):
    """Índice de referencia, fechas y valores reales de una ventana."""
    ref_idx = series.reference_index(origin)
    dates = series.dates[ref_idx + 1 : ref_idx + 1 + horizon]
    values = series.y[ref_idx + 1 : ref_idx + 1 + horizon]
    # Los días anómalos (imputados) no se usan para medir el error.
    observed = series.observed[ref_idx + 1 : ref_idx + 1 + horizon] & ~series.anomalous[ref_idx + 1 : ref_idx + 1 + horizon]
    return ref_idx, dates, values, observed


def _records(model, route_ids, targets, origin, split, seed, predictions) -> list[dict]:
    rows = []
    for route_id in route_ids:
        _, dates, values, observed = targets[route_id]
        prediction = predictions[route_id]
        mean, upper = prediction if isinstance(prediction, tuple) else (prediction, None)
        for step, (date, value, is_observed) in enumerate(zip(dates, values, observed), start=1):
            if not is_observed:
                continue
            rows.append(
                {
                    "model": model,
                    "route_id": route_id,
                    "origin": origin,
                    "fecha": date,
                    "horizon": step,
                    "split": split,
                    "seed": int(seed),
                    "y_true": float(value),
                    "y_pred": float(mean[step - 1]),
                    "q90": float(upper[step - 1]) if upper is not None else np.nan,
                }
            )
    return rows


def collect_window(
    series_map: dict,
    route_ids: list[str],
    window: dict,
    model_names: list[str],
    config: dict,
    seeds: list[int],
    route_onehot: dict[str, np.ndarray],
    log: dict,
    max_epochs: int | None = None,
) -> list[dict]:
    """Genera los pronósticos de una ventana para todos los modelos."""
    origin = window["origin"]
    horizon = int(config["horizon"])
    history = int(config["history_days"])
    split = window["split"]
    records: list[dict] = []
    bparams = baseline_params(config)
    targets = {r: window_target(series_map[r], origin, horizon) for r in route_ids}

    for model_name in model_names:
        if model_name in BASELINES:
            start = time.perf_counter()
            predictions = baseline_predictions(
                model_name, series_map, route_ids, origin, history, horizon, bparams, route_onehot
            )
            log["timing"].append(
                {"model": model_name, "origin": origin, "seed": -1, "seconds": time.perf_counter() - start}
            )
            records.extend(_records(model_name, route_ids, targets, origin, split, -1, predictions))
        elif model_name in NEURAL:
            data = build_pooled_dataset(series_map, route_ids, origin, history, horizon, route_onehot)
            params = neural_params(model_name, config)
            for net in train_many(model_name, data, horizon, config, seeds, params, max_epochs):
                seed = net.seed
                predictions = predict_neural(
                    net, series_map, route_ids, origin, history, horizon, route_onehot
                )
                log["timing"].append(
                    {"model": model_name, "origin": origin, "seed": seed, "seconds": net.seconds}
                )
                log["params"][model_name] = net.n_parameters
                for row in net.history:
                    log["curves"].append(
                        {
                            "model": model_name,
                            "origin": origin,
                            "seed": seed,
                            "best_epoch": net.best_epoch,
                            **row,
                        }
                    )
                records.extend(_records(model_name, route_ids, targets, origin, split, seed, predictions))
        else:
            raise ValueError(f"Modelo desconocido: {model_name}")

    return records


def _train_one(args):
    arch, data, horizon, config, seed, params, max_epochs = args
    return train_neural(arch, data, horizon, config, seed, params, max_epochs)


def train_many(arch, data, horizon, config, seeds, params, max_epochs=None):
    """Entrena varias semillas; en paralelo si ``config['workers'] > 1``."""
    workers = int(config.get("workers", 1))
    jobs = [(arch, data, horizon, config, seed, params, max_epochs) for seed in seeds]
    if workers <= 1 or len(seeds) <= 1:
        return [_train_one(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_train_one, jobs))


def calibrate_q90(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Calibra el P90 con los residuales de validación de cada modelo y ruta.

    Para los modelos de referencia el P90 crudo es el pronóstico puntual; para
    las redes es el cuantil aprendido. En ambos casos se suma el cuantil 0.9 de
    los residuales de validación, de modo que la cobertura en validación sea
    cercana al 90 %.
    """
    quantile = float(max(config["quantiles"]))
    data = frame.copy()
    data["q90_raw"] = data["q90"].fillna(data["y_pred"])
    validation = data[data["split"] == "validation"].copy()
    validation["residual"] = validation["y_true"] - validation["q90_raw"]
    offsets = (
        validation.groupby(["model", "route_id"])["residual"]
        .quantile(quantile)
        .rename("offset")
        .reset_index()
    )
    data = data.merge(offsets, on=["model", "route_id"], how="left")
    data["q90"] = np.clip(data["q90_raw"] + data["offset"].fillna(0.0), 0, None)
    return data.drop(columns=["q90_raw"])


def finalize_forecasts(forecasts: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Promedia las semillas (ensamble) y calibra el P90."""
    keys = ["model", "route_id", "origin", "fecha", "horizon", "split"]
    aggregated = forecasts.groupby(keys, as_index=False).agg(
        y_true=("y_true", "first"),
        y_pred=("y_pred", "mean"),
        q90=("q90", "mean"),
        n_seeds=("seed", "nunique"),
    )
    calibrated = calibrate_q90(aggregated, config)
    return calibrated.drop(columns=["offset"])


def _pinball(y_true: np.ndarray, prediction: np.ndarray, q: float) -> np.ndarray:
    difference = y_true - prediction
    return np.maximum(q * difference, (q - 1.0) * difference)


def add_error_columns(frame: pd.DataFrame, series_map: dict, config: dict) -> pd.DataFrame:
    """Agrega columnas de error y pérdidas por fila."""
    data = frame.copy()
    q90 = float(max(config["quantiles"]))
    q50 = float(min(config["quantiles"]))
    data["mase_denom"] = data["route_id"].map({r: s.mase_denom for r, s in series_map.items()})
    data["error"] = data["y_pred"] - data["y_true"]
    data["abs_error"] = data["error"].abs()
    data["sq_error"] = data["error"] ** 2
    data["mase_component"] = data["abs_error"] / data["mase_denom"]
    data["covered_90"] = (data["y_true"] <= data["q90"]).astype(float)
    data["pinball_90"] = _pinball(data["y_true"].to_numpy(), data["q90"].to_numpy(), q90)
    data["pinball_50"] = _pinball(data["y_true"].to_numpy(), data["y_pred"].to_numpy(), q50)
    groups = pd.Series("", index=data.index)
    for low, high, label in HORIZON_GROUPS:
        groups[(data["horizon"] >= low) & (data["horizon"] <= high)] = label
    data["horizon_group"] = groups
    return data


def summarize(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    """Resume métricas para un conjunto de columnas de agrupación."""
    return (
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


def horizon_bands(frame: pd.DataFrame) -> pd.DataFrame:
    """Error por día del horizonte: media y percentiles del error absoluto."""
    rows = []
    for (model, split, horizon), group in frame.groupby(["model", "split", "horizon"]):
        errors = group["abs_error"].to_numpy()
        rows.append(
            {
                "model": model,
                "split": split,
                "horizon": horizon,
                "mae": float(np.mean(errors)),
                "rmse": float(np.sqrt(np.mean(group["sq_error"]))),
                "mase": float(group["mase_component"].mean()),
                "p10": float(np.quantile(errors, 0.10)),
                "p50": float(np.quantile(errors, 0.50)),
                "p90": float(np.quantile(errors, 0.90)),
                "cobertura_90": float(group["covered_90"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "split", "horizon"]).reset_index(drop=True)


def per_seed_metrics(raw: pd.DataFrame, series_map: dict, config: dict) -> pd.DataFrame:
    """Métricas de cada semilla individual (los baselines aparecen con semilla -1).

    El P90 de cada semilla se calibra igual que el del ensamble, para que la
    cobertura por semilla sea comparable.
    """
    calibrated = calibrate_q90(raw, config).drop(columns=["offset"])
    enriched = add_error_columns(calibrated, series_map, config)
    return summarize(enriched, ["model", "split", "seed"])


def seed_summary(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Media, desviación, mejor y peor valor por modelo (requisito de 30 semillas)."""
    rows = []
    for (model, split), group in per_seed.groupby(["model", "split"]):
        row = {"model": model, "split": split, "semillas": int(group["seed"].nunique())}
        for metric in ("mae", "rmse", "mase", "cobertura_90", "pinball_90"):
            values = group[metric].to_numpy()
            row[f"{metric}_media"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_mejor"] = float(np.max(values) if metric == "cobertura_90" else np.min(values))
            row[f"{metric}_peor"] = float(np.min(values) if metric == "cobertura_90" else np.max(values))
        rows.append(row)
    return pd.DataFrame(rows)


def complexity_table(log: dict, config: dict, route_ids: list[str]) -> pd.DataFrame:
    """Parámetros entrenables y tiempo de cómputo de cada modelo."""
    timing = pd.DataFrame(log["timing"])
    horizon = int(config["horizon"])
    bparams = baseline_params(config)
    from .features import static_size

    # Variables del ridge: rezagos + 7 despachos + variables estáticas + one-hot de rutas.
    n_ridge_features = int(config["history_days"]) + 7 + static_size(horizon) + len(route_ids)
    rows = []
    for model, group in timing.groupby("model"):
        if model in BASELINES:
            n_params = baseline_n_parameters(model, bparams, n_ridge_features, horizon)
            if model == "ar":
                n_params *= len(route_ids)
        else:
            n_params = log["params"].get(model, np.nan)
        rows.append(
            {
                "model": model,
                "parametros_entrenables": n_params,
                "ajustes": int(len(group)),
                "segundos_totales": float(group["seconds"].sum()),
                "segundos_por_ajuste": float(group["seconds"].mean()),
            }
        )
    return pd.DataFrame(rows)


def run_experiments(config: dict, mode: str = "demo") -> dict:
    """Ejecuta la evaluación con origen rodante y guarda los artefactos."""
    from .data_analysis import ensure_directories

    directories = ensure_directories(config)
    if mode == "demo":
        # La demo no sobrescribe los resultados del experimento final.
        for key in ("results_dir", "figures_dir"):
            directories[key] = directories[key] / "demo"
            directories[key].mkdir(parents=True, exist_ok=True)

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
        # Una ventana de validación y las primeras de prueba.
        validation = [w for w in windows if w["split"] == "validation"][:1]
        test = [w for w in windows if w["split"] == "test"][: max(1, int(demo["window_limit"]) - 1)]
        windows = validation + test

    models = list(demo["models"]) if mode == "demo" else list(config["evaluation"]["models"])
    seeds = list(range(int(config["seeds"][mode])))
    max_epochs = int(demo["max_epochs"]) if mode == "demo" else None

    print(f"Modo: {mode} | rutas: {len(route_ids)} | ventanas: {len(windows)}")
    print(f"Modelos: {models}")
    print(f"Semillas neuronales: {len(seeds)}")
    for arch in [m for m in models if m in NEURAL]:
        print(f"Hiperparámetros {arch}: {neural_params(arch, config)}")
    print(f"Hiperparámetros de referencia: {baseline_params(config)}")

    log = {"timing": [], "curves": [], "params": {}}
    records: list[dict] = []
    started = time.perf_counter()
    # Caché por ventana: si el proceso se interrumpe, se retoma sin repetir ventanas.
    signature = json.dumps(
        {
            "models": models,
            "seeds": len(seeds),
            "routes": route_ids,
            "neural": {m: neural_params(m, config) for m in models if m in NEURAL},
            "baselines": baseline_params(config),
            "training": {k: config["neural"][k] for k in ("max_epochs", "patience", "quantile_weight", "validation_fraction")},
            "max_epochs": max_epochs,
            "history": config["history_days"],
            "anomalias": config.get("anomalias"),
        },
        sort_keys=True,
    )
    cache_dir = directories["results_dir"] / "cache" / hashlib.sha1(signature.encode()).hexdigest()[:12]
    cache_dir.mkdir(parents=True, exist_ok=True)
    for index, window in enumerate(windows, start=1):
        window["split"] = window_split(window["dates"], config)
        cache_file = cache_dir / f"ventana_{window['origin'].date()}.pkl"
        print(
            f"  Ventana {index}/{len(windows)}: origen {window['origin'].date()} ({window['split']})"
            f" · {time.perf_counter() - started:.0f} s",
            flush=True,
        )
        if cache_file.exists() and mode != "demo":
            cached = pickle.loads(cache_file.read_bytes())
            print("    (recuperada de la caché)")
        else:
            window_log = {"timing": [], "curves": [], "params": {}}
            window_records = collect_window(
                series_map, route_ids, window, models, config, seeds, route_onehot, window_log, max_epochs
            )
            cached = {"records": window_records, "log": window_log}
            cache_file.write_bytes(pickle.dumps(cached))
        records.extend(cached["records"])
        log["timing"].extend(cached["log"]["timing"])
        log["curves"].extend(cached["log"]["curves"])
        log["params"].update(cached["log"]["params"])

    raw = pd.DataFrame.from_records(records)
    finalized = finalize_forecasts(raw, config)
    enriched = add_error_columns(finalized, series_map, config)

    global_metrics = summarize(enriched, ["model", "split"])
    route_metrics = summarize(enriched, ["model", "split", "route_id"])
    group_metrics = summarize(enriched, ["model", "split", "horizon_group"])
    bands = horizon_bands(enriched)
    per_seed = per_seed_metrics(raw, series_map, config)
    seeds_table = seed_summary(per_seed[per_seed["seed"] >= 0])
    complexity = complexity_table(log, config, route_ids)
    curves = pd.DataFrame(log["curves"])

    results_dir = directories["results_dir"]
    final_columns = ["model", "route_id", "origin", "fecha", "horizon", "split", "y_true", "y_pred", "q90", "n_seeds"]
    finalized[final_columns].to_csv(results_dir / "forecasts.csv", index=False)
    enriched.to_csv(results_dir / "forecasts_raw.csv", index=False)
    global_metrics.to_csv(results_dir / "metrics_global.csv", index=False)
    route_metrics.to_csv(results_dir / "metrics_por_ruta.csv", index=False)
    group_metrics.to_csv(results_dir / "metrics_por_grupo_horizonte.csv", index=False)
    bands.to_csv(results_dir / "metrics_por_horizonte.csv", index=False)
    per_seed.to_csv(results_dir / "metrics_cada_semilla.csv", index=False)
    seeds_table.to_csv(results_dir / "metrics_por_semilla.csv", index=False)
    complexity.to_csv(results_dir / "complejidad_modelos.csv", index=False)
    if not curves.empty:
        curves.to_csv(results_dir / "curvas_aprendizaje.csv", index=False)

    print(f"Tiempo total: {time.perf_counter() - started:.0f} s")
    return {
        "forecasts": finalized,
        "enriched": enriched,
        "metrics_global": global_metrics,
        "metrics_por_ruta": route_metrics,
        "metrics_grupo": group_metrics,
        "bands": bands,
        "per_seed": per_seed,
        "stability": seeds_table,
        "complexity": complexity,
        "curves": curves,
        "series_map": series_map,
        "route_ids": route_ids,
        "windows": windows,
        "directories": directories,
        "mode": mode,
    }

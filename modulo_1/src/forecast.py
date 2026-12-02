"""Modelos finales, persistencia y pronóstico de los próximos 30 días.

``train_and_save`` entrena con toda la historia observada (hasta el último día
de prueba), guarda los modelos en ``modulo_1/models`` y escribe el pronóstico.
``predict_saved`` carga los modelos guardados y reconstruye el pronóstico sin
reentrenar: es lo que usan la aplicación web y las figuras.

Calibración del P90 futuro: se suma el cuantil 0.9 de los residuales de la
partición de prueba (los errores fuera de muestra más recientes) de cada modelo
y ruta, tomados de ``results/forecasts.csv``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import baseline_params, fit_ridge
from .data_analysis import ensure_directories, resolve_path
from .evaluation import make_route_onehot
from .features import build_route_series, load_processed
from .models_nn import build_pooled_dataset, load_net, neural_params, predict_neural, save_net
from .preprocessing import build_calendar


def future_calendar(config: dict) -> pd.DataFrame:
    """Calendario de los ``horizon`` días posteriores al último día observado."""
    start = pd.Timestamp(config["split"]["test_end"]) + pd.Timedelta(days=1)
    end = start + pd.Timedelta(days=int(config["horizon"]) - 1)
    calendar = build_calendar(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    path = resolve_path(config["processed_data_dir"]) / "calendar_futuro.csv"
    calendar.to_csv(path, index=False)
    return calendar


def _series_with_future(config: dict) -> tuple[dict, list[str], pd.Timestamp]:
    calendar = future_calendar(config)
    base = build_route_series(load_processed(config), config)
    series_map = {route_id: series.with_future(calendar) for route_id, series in base.items()}
    origin = pd.Timestamp(config["split"]["test_end"])
    return series_map, sorted(series_map), origin


def q90_offsets(config: dict) -> pd.DataFrame:
    """Cuantil 0.9 de los residuales de prueba por modelo y ruta."""
    path = resolve_path(config["results_dir"]) / "forecasts.csv"
    if not path.exists():
        return pd.DataFrame(columns=["model", "route_id", "offset"])
    forecasts = pd.read_csv(path)
    test = forecasts[forecasts["split"] == "test"].copy()
    # El q90 guardado ya incluye el ajuste de validación; se recalibra sobre prueba
    # partiendo del pronóstico puntual (baselines) o del q90 guardado (redes).
    test["base"] = np.where(test["model"].isin(["mlp", "lstm", "gru"]), test["q90"], test["y_pred"])
    test["residual"] = test["y_true"] - test["base"]
    return (
        test.groupby(["model", "route_id"])["residual"].quantile(float(max(config["quantiles"])))
        .rename("offset")
        .reset_index()
    )


def _frame(model: str, route_ids: list[str], dates: pd.DatetimeIndex, predictions: dict) -> pd.DataFrame:
    rows = []
    for route_id in route_ids:
        prediction = predictions[route_id]
        mean, upper = prediction if isinstance(prediction, tuple) else (prediction, prediction)
        for step, date in enumerate(dates, start=1):
            rows.append(
                {
                    "model": model,
                    "route_id": route_id,
                    "fecha": date,
                    "horizon": step,
                    "y_pred": float(mean[step - 1]),
                    "q90_raw": float(upper[step - 1]),
                }
            )
    return pd.DataFrame(rows)


def _finish(frames: list[pd.DataFrame], config: dict) -> pd.DataFrame:
    forecast = pd.concat(frames, ignore_index=True)
    forecast = forecast.groupby(["model", "route_id", "fecha", "horizon"], as_index=False).agg(
        y_pred=("y_pred", "mean"), q90_raw=("q90_raw", "mean"), n_seeds=("y_pred", "size")
    )
    offsets = q90_offsets(config)
    forecast = forecast.merge(offsets, on=["model", "route_id"], how="left")
    forecast["offset"] = forecast["offset"].fillna(0.0)
    forecast["q90"] = np.clip(forecast["q90_raw"] + forecast["offset"], forecast["y_pred"], None)
    return forecast


def train_and_save(config: dict, seeds: int | None = None, models: list[str] | None = None) -> pd.DataFrame:
    """Entrena los modelos finales con toda la historia, los guarda y pronostica."""
    directories = ensure_directories(config)
    models_dir = directories["models_dir"]
    horizon = int(config["horizon"])
    history = int(config["history_days"])
    series_map, route_ids, origin = _series_with_future(config)
    onehot = make_route_onehot(route_ids)
    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon, freq="D")
    models = models or list(config["future"]["models"])
    n_seeds = int(seeds or config["future"]["seeds"])
    frames = []
    manifest = {"origin": str(origin.date()), "route_ids": route_ids, "history_days": history, "horizon": horizon, "models": {}}

    if "ridge" in models:
        alpha = baseline_params(config)["ridge_alpha"]
        predictions, ridge = fit_ridge(series_map, route_ids, origin, history, horizon, alpha, onehot, return_model=True)
        ridge_dir = models_dir / "ridge"
        ridge_dir.mkdir(parents=True, exist_ok=True)
        (ridge_dir / "ridge.json").write_text(
            json.dumps(
                {"alpha": alpha, "coef": ridge.coef_.tolist(), "intercept": ridge.intercept_.tolist(), "route_ids": route_ids},
            ),
            encoding="utf-8",
        )
        manifest["models"]["ridge"] = {"files": ["ridge/ridge.json"], "alpha": alpha}
        frames.append(_frame("ridge", route_ids, dates, predictions))

    data = None
    for arch in [m for m in models if m in ("mlp", "lstm", "gru")]:
        if data is None:
            data = build_pooled_dataset(series_map, route_ids, origin, history, horizon, onehot)
        params = neural_params(arch, config)
        files = []
        from .evaluation import train_many

        for net in train_many(arch, data, horizon, config, list(range(n_seeds)), params):
            seed = net.seed
            path = save_net(net, models_dir / arch, route_ids, {"origin": str(origin.date()), "history_days": history})
            files.append(str(path.relative_to(models_dir)).replace("\\", "/"))
            predictions = predict_neural(net, series_map, route_ids, origin, history, horizon, onehot)
            frames.append(_frame(arch, route_ids, dates, predictions))
            print(
                f"  {arch} semilla {seed}: mejor época {net.best_epoch}/{net.epochs_run} · "
                f"{net.n_parameters} parámetros · {net.seconds:.1f} s",
                flush=True,
            )
        manifest["models"][arch] = {"files": files, "params": params}

    (models_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    forecast = _finish(frames, config)
    forecast.to_csv(directories["results_dir"] / "pronostico_futuro.csv", index=False)
    return forecast


def predict_saved(config: dict, models: list[str] | None = None) -> pd.DataFrame:
    """Reconstruye el pronóstico futuro desde los modelos guardados, sin reentrenar."""
    models_dir = resolve_path(config["models_dir"])
    manifest = json.loads((models_dir / "manifest.json").read_text(encoding="utf-8"))
    horizon = int(manifest["horizon"])
    history = int(manifest["history_days"])
    series_map, route_ids, origin = _series_with_future(config)
    if route_ids != manifest["route_ids"]:
        raise ValueError("Las rutas de los datos no coinciden con las de los modelos guardados.")
    onehot = make_route_onehot(route_ids)
    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon, freq="D")
    frames = []
    for model, info in manifest["models"].items():
        if models and model not in models:
            continue
        if model == "ridge":
            payload = json.loads((models_dir / info["files"][0]).read_text(encoding="utf-8"))
            coef = np.asarray(payload["coef"])
            intercept = np.asarray(payload["intercept"])
            from .baselines import _ridge_row

            predictions = {}
            for route_id in route_ids:
                series = series_map[route_id]
                sample = series.sample(series.reference_index(origin), horizon, history)
                row = _ridge_row(sample, series.scale, onehot[route_id])
                predictions[route_id] = np.clip((row @ coef.T + intercept) * series.scale, 0, None)
            frames.append(_frame("ridge", route_ids, dates, predictions))
        else:
            for file in info["files"]:
                net, _ = load_net(models_dir / file, horizon)
                predictions = predict_neural(net, series_map, route_ids, origin, history, horizon, onehot)
                frames.append(_frame(model, route_ids, dates, predictions))
    return _finish(frames, config)


def load_histories(config: dict, arch: str) -> pd.DataFrame:
    """Curvas de aprendizaje de los modelos finales guardados."""
    rows = []
    for meta_path in sorted((resolve_path(config["models_dir"]) / arch).glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for row in meta["history"]:
            rows.append({"arch": arch, "seed": meta["seed"], "best_epoch": meta["best_epoch"], **row})
    return pd.DataFrame(rows)


def saved_parameters(config: dict) -> dict:
    """Número de parámetros entrenables de cada red guardada."""
    result = {}
    for arch in ("mlp", "lstm", "gru"):
        files = sorted((resolve_path(config["models_dir"]) / arch).glob("*.json"))
        if files:
            meta = json.loads(files[0].read_text(encoding="utf-8"))
            result[arch] = {"n_parameters": meta["n_parameters"], "params": meta["params"], "static_dim": meta["static_dim"]}
    return result


def models_exist(config: dict) -> bool:
    return (resolve_path(config["models_dir"]) / "manifest.json").exists()


__all__ = ["train_and_save", "predict_saved", "load_histories", "saved_parameters", "models_exist", "Path"]

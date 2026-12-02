"""Modelos de referencia del módulo 1.

Incluye dos variantes de naive estacional, una regresión ridge con
características de rezago y calendario, y un modelo autorregresivo sobre el
bloque contiguo más reciente.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .features import RouteSeries


def naive_weekly(series: RouteSeries, ref_idx: int, horizon: int) -> np.ndarray:
    """Repite el último valor observado de cada día de la semana.

    Al anclar por día de la semana funciona aunque existan huecos, como el de
    2024, y no desplaza la estacionalidad semanal.
    """
    last_by_weekday: dict[int, float] = {}
    for index in range(ref_idx, -1, -1):
        if not series.observed[index]:
            continue
        weekday = int(series.dates[index].day_of_week)
        if weekday not in last_by_weekday:
            last_by_weekday[weekday] = float(series.y[index])
        if len(last_by_weekday) == 7:
            break

    fallback = float(series.y[ref_idx])
    predictions = []
    for step in range(1, horizon + 1):
        target = series.dates[ref_idx + step]
        predictions.append(last_by_weekday.get(int(target.day_of_week), fallback))
    return np.clip(np.asarray(predictions, dtype=float), 0, None)


def naive_yearly(
    series: RouteSeries,
    ref_idx: int,
    horizon: int,
    lags: tuple[int, ...] = (364, 728, 1092),
) -> np.ndarray:
    """Usa el valor del mismo periodo en el año anterior disponible."""
    observed = series.observed
    lookup = pd.Series(
        series.y[observed],
        index=series.dates[observed],
    ).sort_index()
    lookup = lookup[~lookup.index.duplicated(keep="last")]

    weekly = naive_weekly(series, ref_idx, horizon)
    predictions = []
    for step in range(1, horizon + 1):
        target = series.dates[ref_idx + step]
        value = None
        for lag in lags:
            candidate = target - pd.Timedelta(days=lag)
            if candidate in lookup.index:
                value = float(lookup.loc[candidate])
                break
        if value is None:
            value = float(weekly[step - 1])
        predictions.append(value)
    return np.clip(np.asarray(predictions, dtype=float), 0, None)


def _ridge_row(sample: dict, scale: float, onehot: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            sample["past_y"],
            sample["past_d"][-7:],
            sample["static"],
            onehot,
        ]
    ).astype(np.float64)


def baseline_params(config: dict) -> dict:
    """Hiperparámetros de los modelos de referencia (config o resultado de la búsqueda)."""
    params = {
        "ridge_alpha": float(config["baselines"]["ridge_alpha"]),
        "ar_lags": int(config["baselines"]["ar_lags"]),
    }
    if config["neural"].get("use_search_results", False):
        import json

        from .data_analysis import resolve_path

        path = resolve_path(config["results_dir"]) / "busqueda" / "mejores_configuraciones.json"
        if path.exists():
            best = json.loads(path.read_text(encoding="utf-8"))
            if "ridge" in best:
                params["ridge_alpha"] = float(best["ridge"]["ridge_alpha"])
            if "ar" in best:
                params["ar_lags"] = int(best["ar"]["ar_lags"])
    return params


def fit_ridge(
    series_map: dict[str, RouteSeries],
    route_ids: list[str],
    reference: pd.Timestamp,
    window: int,
    horizon: int,
    alpha: float,
    route_onehot: dict[str, np.ndarray],
    return_model: bool = False,
):
    """Ajusta un ridge multi-salida con todas las rutas y predice el horizonte."""
    features = []
    targets = []

    for route_id in route_ids:
        series = series_map[route_id]
        onehot = route_onehot[route_id]
        for sample in series.training_samples(reference, horizon, window):
            features.append(_ridge_row(sample, series.scale, onehot))
            targets.append(sample["target_y"] / series.scale)

    if not features:
        raise RuntimeError("No hay muestras de entrenamiento para el ridge.")

    model = Ridge(alpha=alpha, random_state=0)
    model.fit(np.vstack(features), np.vstack(targets))

    predictions = {}
    for route_id in route_ids:
        series = series_map[route_id]
        ref_idx = series.reference_index(reference)
        sample = series.sample(ref_idx, horizon, window)
        row = _ridge_row(sample, series.scale, route_onehot[route_id])
        prediction = model.predict(row.reshape(1, -1))[0] * series.scale
        predictions[route_id] = np.clip(prediction, 0, None)
    if return_model:
        return predictions, model
    return predictions


def _contiguous_block(series: RouteSeries, ref_idx: int) -> np.ndarray:
    """Valores del bloque contiguo y observado que termina en ``ref_idx``."""
    values = [float(series.y[ref_idx])]
    index = ref_idx
    while index - 1 >= 0:
        if not series.observed[index - 1]:
            break
        if series.dates[index] - series.dates[index - 1] != pd.Timedelta(days=1):
            break
        values.append(float(series.y[index - 1]))
        index -= 1
    return np.asarray(values[::-1], dtype=float)


def fit_ar(
    series: RouteSeries,
    ref_idx: int,
    horizon: int,
    history_days: int = 240,
    lags: int = 21,
) -> np.ndarray:
    """Modelo autorregresivo sobre el bloque contiguo más reciente.

    Se usa ``statsmodels.tsa.ar_model.AutoReg`` porque implementa un AR(p) por
    mínimos cuadrados sin depender de las extensiones compiladas del estado
    espacio. Si el ajuste falla, se usa el naive semanal.
    """
    fallback = naive_weekly(series, ref_idx, horizon)
    block = _contiguous_block(series, ref_idx)
    if len(block) < max(2 * lags, 60):
        return fallback
    block = block[-history_days:]

    try:
        from statsmodels.tsa.ar_model import AutoReg

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = AutoReg(block, lags=lags, trend="c").fit()
            forecast = np.asarray(model.forecast(steps=horizon), dtype=float)
        if len(forecast) != horizon or not np.all(np.isfinite(forecast)):
            return fallback
        return np.clip(forecast, 0, None)
    except Exception:
        return fallback


def baseline_predictions(
    model_name: str,
    series_map: dict[str, RouteSeries],
    route_ids: list[str],
    origin: pd.Timestamp,
    history: int,
    horizon: int,
    params: dict,
    route_onehot: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Despacha el modelo de referencia solicitado."""
    predictions: dict[str, np.ndarray] = {}

    if model_name in ("naive_semanal", "naive_anual"):
        for route_id in route_ids:
            series = series_map[route_id]
            ref_idx = series.reference_index(origin)
            if model_name == "naive_semanal":
                predictions[route_id] = naive_weekly(series, ref_idx, horizon)
            else:
                predictions[route_id] = naive_yearly(series, ref_idx, horizon)
        return predictions

    if model_name == "ridge":
        return fit_ridge(
            series_map,
            route_ids,
            origin,
            history,
            horizon,
            float(params["ridge_alpha"]),
            route_onehot,
        )

    if model_name == "ar":
        for route_id in route_ids:
            series = series_map[route_id]
            ref_idx = series.reference_index(origin)
            predictions[route_id] = fit_ar(series, ref_idx, horizon, lags=int(params["ar_lags"]))
        return predictions

    raise ValueError(f"Modelo de referencia desconocido: {model_name}")


def baseline_n_parameters(model_name: str, params: dict, n_features: int, horizon: int) -> int:
    """Parámetros ajustados por cada modelo de referencia (para la tabla de complejidad)."""
    if model_name in ("naive_semanal", "naive_anual"):
        return 0
    if model_name == "ridge":
        return int((n_features + 1) * horizon)
    if model_name == "ar":
        return int(params["ar_lags"]) + 1
    raise ValueError(model_name)

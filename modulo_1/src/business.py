"""Preguntas de negocio del módulo 1 (P1 a P4).

Todo se calcula a partir de resultados guardados (``forecasts.csv``,
``metrics_global.csv`` y ``pronostico_futuro.csv``); no se reentrena nada.
La selección de modelos usa el MASE de **validación**, nunca el de prueba.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dateutil.easter import easter

from .data_analysis import ensure_directories, pair_key, resolve_path
from .sizing import (
    demand_sensitivity,
    drivers_needed,
    pair_frames,
    parameter_sensitivity,
    size_forecast,
    size_pair,
    totals,
)

NEURAL = ("mlp", "lstm", "gru")


def select_models(metrics: pd.DataFrame) -> dict:
    validation = metrics[metrics["split"] == "validation"].set_index("model")["mase"]
    neural = validation[validation.index.isin(NEURAL)]
    baselines = validation[~validation.index.isin(NEURAL)]
    return {
        "mejor_red": str(neural.idxmin()) if len(neural) else None,
        "mejor_referencia": str(baselines.idxmin()),
        "mejor_global": str(validation.idxmin()),
    }


# ---------------------------------------------------------------------------
# P1 y P2: flota y conductores para los próximos 30 días
# ---------------------------------------------------------------------------
def future_sizing(future: pd.DataFrame, model: str, basis: str, config: dict) -> dict:
    op = config["operacion"]
    forecast = future[future["model"] == model]
    daily, summary = size_forecast(forecast, basis, op, config)
    by_day = (
        daily.groupby("fecha", as_index=False)
        .agg(vehiculos_operacion=("vehiculos_operacion", "sum"), horas_conduccion=("horas_conduccion", "sum"),
             conductores_turno=("conductores_turno", "sum"), despachos=("despachos_ida", "sum"))
    )
    by_day["despachos"] += daily.groupby("fecha")["despachos_regreso"].sum().to_numpy()
    return {
        "daily": daily,
        "by_day": by_day,
        "summary": summary,
        "demand": demand_sensitivity(forecast, basis, op, config),
        "parameters": parameter_sensitivity(forecast, basis, op, config),
    }


# ---------------------------------------------------------------------------
# P3: valor del pronóstico en el periodo de prueba
# ---------------------------------------------------------------------------
def _operation_outcome(test: pd.DataFrame, basis: str, config: dict) -> dict:
    """Pasajeros sin atender y vehículos-día sobrantes si se planea con ``basis``."""
    op = config["operacion"]
    capacity = float(op["capacidad_vehiculo"])
    plan_daily, plan_summary = size_forecast(test, basis, op, config)
    real_daily, _ = size_forecast(test, "y_true", op, config)
    real_frames = pair_frames(test, "y_true")

    unattended = 0.0
    for pair, real in real_frames.items():
        plan = plan_daily[plan_daily["par"] == pair].set_index("fecha")
        real = real.set_index("fecha")
        seats_out = plan["despachos_ida"] * capacity
        seats_in = plan["despachos_regreso"] * capacity
        unattended += float((real["demanda_ida"] - seats_out).clip(lower=0).sum())
        unattended += float((real["demanda_regreso"] - seats_in).clip(lower=0).sum())

    merged = plan_daily.merge(
        real_daily[["par", "fecha", "vehiculos_operacion"]], on=["par", "fecha"], suffixes=("_plan", "_real")
    )
    surplus = float((merged["vehiculos_operacion_plan"] - merged["vehiculos_operacion_real"]).clip(lower=0).sum())
    shortage = float((merged["vehiculos_operacion_real"] - merged["vehiculos_operacion_plan"]).clip(lower=0).sum())
    total_demand = float(test.groupby(["route_id", "fecha"])["y_true"].first().sum())
    return {
        "pasajeros_sin_atender": unattended,
        "pct_sin_atender": unattended / total_demand,
        "vehiculos_dia_sobrantes": surplus,
        "vehiculos_dia_faltantes": shortage,
        "vehiculos_dia_planeados": float(merged["vehiculos_operacion_plan"].sum()),
        "flota_planeada": totals(plan_summary)["flota"],
    }


def forecast_value(forecasts: pd.DataFrame, models: dict, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    costs = config["operacion"]["costos"]
    test = forecasts[forecasts["split"] == "test"]
    rows = []
    for role in ("mejor_red", "mejor_referencia"):
        model = models[role]
        if model is None:
            continue
        for basis, label in (("y_pred", "Puntual"), ("q90", "P90")):
            outcome = _operation_outcome(test[test["model"] == model], basis, config)
            outcome.update({"rol": role, "modelo": model, "base": label})
            outcome["costo_total_cop"] = (
                outcome["pasajeros_sin_atender"] * float(costs["pasajero_no_atendido"])
                + outcome["vehiculos_dia_sobrantes"] * float(costs["vehiculo_dia_sobrante"])
            )
            rows.append(outcome)
    table = pd.DataFrame(rows)

    # Costo según la razón r = costo de un pasajero sin atender / costo de un vehículo-día sobrante.
    curve = []
    for ratio in costs["ratios_corto_sobra"]:
        for _, row in table.iterrows():
            curve.append(
                {
                    "razon_costo": float(ratio),
                    "opcion": f"{row['modelo']} · {row['base']}",
                    "costo_en_vehiculos_dia": row["pasajeros_sin_atender"] * float(ratio) + row["vehiculos_dia_sobrantes"],
                }
            )
    curve = pd.DataFrame(curve)
    curve["es_mejor"] = curve.groupby("razon_costo")["costo_en_vehiculos_dia"].transform("min") == curve["costo_en_vehiculos_dia"]
    return table, curve


# ---------------------------------------------------------------------------
# P4: temporada alta
# ---------------------------------------------------------------------------
def _calendar(config: dict) -> pd.DataFrame:
    path = resolve_path(config["processed_data_dir"]) / "calendar.csv"
    calendar = pd.read_csv(path, parse_dates=["fecha"])
    future = resolve_path(config["processed_data_dir"]) / "calendar_futuro.csv"
    if future.exists():
        calendar = pd.concat([calendar, pd.read_csv(future, parse_dates=["fecha"])], ignore_index=True)
    return calendar


def _period_need(test: pd.DataFrame, basis: str, dates: pd.DatetimeIndex, config: dict) -> dict:
    op = config["operacion"]
    subset = test[test["fecha"].isin(dates)]
    vehicles, drivers = 0, 0
    for pair, frame in pair_frames(subset, basis).items():
        table = size_pair(frame, pair, op)
        vehicles += int(np.ceil(table["vehiculos_operacion"].max() * (1 + float(op["reserva_flota"]))))
        drivers += drivers_needed(table, op)
    return {"vehiculos": vehicles, "conductores": drivers}


def _normal_weeks(dates: pd.Series, calendar: pd.DataFrame) -> list[pd.DatetimeIndex]:
    special = calendar.loc[calendar["festivo"] | calendar["temporada_alta"], "fecha"]
    special = set(pd.to_datetime(special))
    weeks = []
    start = dates.min() + pd.Timedelta(days=(7 - dates.min().day_of_week) % 7)
    while start + pd.Timedelta(days=6) <= dates.max():
        week = pd.date_range(start, periods=7, freq="D")
        if not any(day in special for day in week):
            weeks.append(week)
        start += pd.Timedelta(days=7)
    return weeks


def high_season(forecasts: pd.DataFrame, future: pd.DataFrame, models: dict, config: dict) -> pd.DataFrame:
    """Vehículos y conductores adicionales en temporada alta frente a una semana normal."""
    calendar = _calendar(config)
    model = models["mejor_global"]
    rows = []

    test = forecasts[(forecasts["split"] == "test") & (forecasts["model"] == model)].copy()
    test["fecha"] = pd.to_datetime(test["fecha"])
    sunday = pd.Timestamp(easter(2025))
    holy_week = pd.date_range(sunday - pd.Timedelta(days=7), sunday, freq="D")
    normal = _normal_weeks(test["fecha"], calendar)
    for basis, label in (("q90", "Plan con P90"), ("y_true", "Demanda real")):
        holy = _period_need(test, basis, holy_week, config)
        normal_needs = [_period_need(test, basis, week, config) for week in normal]
        typical = {k: float(np.median([n[k] for n in normal_needs])) for k in ("vehiculos", "conductores")}
        rows.append(
            {
                "temporada": "Semana Santa 2025 (13-20 abr, en prueba)",
                "base": label,
                "modelo": model,
                "vehiculos_temporada": holy["vehiculos"],
                "vehiculos_semana_normal": typical["vehiculos"],
                "vehiculos_adicionales": holy["vehiculos"] - typical["vehiculos"],
                "conductores_temporada": holy["conductores"],
                "conductores_semana_normal": typical["conductores"],
                "conductores_adicionales": holy["conductores"] - typical["conductores"],
                "semanas_normales_usadas": len(normal),
            }
        )

    fut = future[future["model"] == model].copy()
    if not fut.empty:
        fut["fecha"] = pd.to_datetime(fut["fecha"])
        year_end = pd.date_range("2025-12-19", "2025-12-30", freq="D")
        first_week = pd.date_range("2025-12-01", "2025-12-07", freq="D")
        peak = _period_need(fut, "q90", year_end, config)
        base = _period_need(fut, "q90", first_week, config)
        rows.append(
            {
                "temporada": "Fin de año 2025 (19-30 dic, pronóstico)",
                "base": "Plan con P90",
                "modelo": model,
                "vehiculos_temporada": peak["vehiculos"],
                "vehiculos_semana_normal": base["vehiculos"],
                "vehiculos_adicionales": peak["vehiculos"] - base["vehiculos"],
                "conductores_temporada": peak["conductores"],
                "conductores_semana_normal": base["conductores"],
                "conductores_adicionales": peak["conductores"] - base["conductores"],
                "semanas_normales_usadas": 1,
            }
        )
    return pd.DataFrame(rows)


def fleet_strategy(calendar: pd.DataFrame, config: dict) -> dict:
    """Punto de equilibrio entre flota propia y arrendada para la flota de temporada."""
    costs = config["operacion"]["costos"]
    breakeven = float(costs["propio_costo_fijo_anual"]) / (
        float(costs["arrendado_costo_dia"]) - float(costs["propio_costo_operacion_dia"])
    )
    year = calendar[calendar["fecha"].dt.year == 2023]
    peak_days = int((year["temporada_alta"] | year["festivo"] | year["es_puente"]).sum())
    return {
        "dias_equilibrio": breakeven,
        "dias_temporada_por_anio": peak_days,
        "recomendacion": "arrendar o convenios" if peak_days < breakeven else "flota propia",
    }


# ---------------------------------------------------------------------------
def run_business(config: dict, mode: str = "full") -> dict:
    directories = ensure_directories(config)
    results_dir = directories["results_dir"] / ("demo" if mode == "demo" else "")
    metrics = pd.read_csv(results_dir / "metrics_global.csv")
    forecasts = pd.read_csv(results_dir / "forecasts.csv", parse_dates=["fecha", "origin"])
    future_path = directories["results_dir"] / "pronostico_futuro.csv"
    future = pd.read_csv(future_path, parse_dates=["fecha"]) if future_path.exists() else pd.DataFrame()
    models = select_models(metrics)
    basis = config["operacion"].get("base_dimensionamiento", "q90")
    out = {"models": models}

    if not future.empty and models["mejor_global"] in set(future["model"]):
        out["future"] = future_sizing(future, models["mejor_global"], basis, config)
        out["future"]["daily"].to_csv(results_dir / "dimensionamiento_diario.csv", index=False)
        out["future"]["by_day"].to_csv(results_dir / "dimensionamiento_por_dia.csv", index=False)
        out["future"]["summary"].to_csv(results_dir / "dimensionamiento_resumen.csv", index=False)
        out["future"]["demand"].to_csv(results_dir / "sensibilidad_demanda.csv", index=False)
        out["future"]["parameters"].to_csv(results_dir / "sensibilidad_parametros.csv", index=False)

    out["value"], out["curve"] = forecast_value(forecasts, models, config)
    out["value"].to_csv(results_dir / "valor_pronostico.csv", index=False)
    out["curve"].to_csv(results_dir / "valor_pronostico_costos.csv", index=False)

    if mode != "demo":
        out["season"] = high_season(forecasts, future, models, config)
        out["season"].to_csv(results_dir / "temporada_alta.csv", index=False)
        out["strategy"] = fleet_strategy(_calendar(config), config)
    return out


__all__ = ["run_business", "select_models", "pair_key"]

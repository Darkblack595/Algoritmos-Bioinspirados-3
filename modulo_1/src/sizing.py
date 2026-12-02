"""Dimensionamiento de flota y conductores a partir de un pronóstico diario.

Notación (por par de rutas p = {A→B, B→A} y día t):

* ŷ: pasajeros pronosticados (puntual o P90) en cada sentido.
* C: capacidad del vehículo (sillas); ρ: ocupación objetivo.
* T_v: duración de un viaje en un sentido (h); T_a: alistamiento en terminal (h).
* T_c = 2 (T_v + T_a): tiempo de ciclo ida y regreso (h).
* H_op: horas de operación al día.

1. Despachos por sentido:           D = ceil(ŷ / (C ρ)).
2. Vueltas por vehículo y día:       k = H_op / T_c.
3. Vehículos en operación:           V_t = ceil(max(D_ida, D_reg) / k).
   Cada ciclo cubre un despacho de ida y uno de regreso, por eso el sentido
   más cargado define la flota y los dos sentidos comparten vehículos.
4. Flota del par:                    F = ceil(max_t V_t · (1 + reserva)).
5. Horas de conducción:              H_t = (D_ida + D_reg) · T_v.
6. Conductores en nómina:
       N = ceil( max( max_semana Σ H_t / H_sem ,  max_t H_t / H_dia · 7 / d ) / (1 − a) )
   con H_sem = 42 h (CST art. 161, Ley 2101 de 2021), H_dia = 9 h, d = 6 días
   trabajados por semana y a = ausentismo.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd

from .data_analysis import pair_key, route_name


def _ceil(value: float) -> int:
    return int(math.ceil(round(float(value), 9)))


def pair_parameters(pair: str, op: dict) -> dict:
    route = op["rutas"].get(pair)
    if route is None:
        raise KeyError(f"Falta el tiempo de viaje del par {pair} en config['operacion']['rutas'].")
    viaje = float(route["duracion_viaje_h"])
    alistamiento = float(route["alistamiento_h"])
    return {"duracion_viaje_h": viaje, "ciclo_h": 2 * (viaje + alistamiento)}


def size_pair(daily: pd.DataFrame, pair: str, op: dict) -> pd.DataFrame:
    """Despachos, vehículos y horas de conducción por día para un par.

    ``daily`` tiene columnas ``fecha``, ``demanda_ida`` y ``demanda_regreso``.
    """
    params = pair_parameters(pair, op)
    effective = float(op["capacidad_vehiculo"]) * float(op["ocupacion_objetivo"])
    loops = float(op["horas_operacion_dia"]) / params["ciclo_h"]

    table = daily.copy()
    table["despachos_ida"] = np.ceil(table["demanda_ida"].clip(lower=0) / effective - 1e-9)
    table["despachos_regreso"] = np.ceil(table["demanda_regreso"].clip(lower=0) / effective - 1e-9)
    busiest = table[["despachos_ida", "despachos_regreso"]].max(axis=1)
    table["vehiculos_operacion"] = np.ceil(busiest / loops - 1e-9)
    table["horas_conduccion"] = (table["despachos_ida"] + table["despachos_regreso"]) * params["duracion_viaje_h"]
    table["conductores_turno"] = np.ceil(table["horas_conduccion"] / float(op["jornada"]["horas_dia_max"]) - 1e-9)
    table["par"] = pair
    return table


def drivers_needed(table: pd.DataFrame, op: dict) -> int:
    """Conductores en nómina para cubrir las horas de conducción de un periodo."""
    jornada = op["jornada"]
    hours = table.set_index("fecha")["horas_conduccion"].sort_index()
    weekly_peak = hours.rolling(7, min_periods=1).sum().max()
    by_week = weekly_peak / float(jornada["horas_semana_max"])
    by_day = hours.max() / float(jornada["horas_dia_max"]) * 7 / float(jornada["dias_trabajo_semana"])
    return _ceil(max(by_week, by_day) / (1 - float(op["ausentismo"])))


def pair_frames(forecast: pd.DataFrame, column: str, factor: float = 1.0) -> dict[str, pd.DataFrame]:
    """Arma, por par de rutas, la tabla diaria de demanda de ida y de regreso."""
    data = forecast.copy()
    data["par"] = data["route_id"].map(pair_key)
    frames = {}
    for pair, group in data.groupby("par"):
        directions = sorted(group["route_id"].unique())
        outbound = next((r for r in directions if r.startswith("11001->")), directions[0])
        wide = group.pivot_table(index="fecha", columns="route_id", values=column, aggfunc="mean")
        result = pd.DataFrame({"fecha": wide.index})
        result["ruta_ida"] = outbound
        result["demanda_ida"] = wide[outbound].to_numpy() * factor
        inbound = [r for r in directions if r != outbound]
        result["ruta_regreso"] = inbound[0] if inbound else ""
        result["demanda_regreso"] = wide[inbound[0]].to_numpy() * factor if inbound else 0.0
        result["demanda_regreso"] = result["demanda_regreso"].fillna(0.0)
        result["demanda_ida"] = result["demanda_ida"].fillna(0.0)
        frames[pair] = result.reset_index(drop=True)
    return frames


def size_forecast(
    forecast: pd.DataFrame,
    column: str,
    op: dict,
    config: dict,
    factor: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dimensiona todos los pares. Devuelve (tabla diaria, resumen por par)."""
    daily_tables, summary = [], []
    for pair, frame in pair_frames(forecast, column, factor).items():
        table = size_pair(frame, pair, op)
        fleet = _ceil(table["vehiculos_operacion"].max() * (1 + float(op["reserva_flota"])))
        drivers = drivers_needed(table, op)
        daily_tables.append(table)
        summary.append(
            {
                "par": pair,
                "ruta": route_name(frame["ruta_ida"].iloc[0], config),
                "ciclo_h": pair_parameters(pair, op)["ciclo_h"],
                "demanda_pico_ida": float(frame["demanda_ida"].max()),
                "demanda_pico_regreso": float(frame["demanda_regreso"].max()),
                "despachos_pico": int(table[["despachos_ida", "despachos_regreso"]].max(axis=1).max()),
                "vehiculos_operacion_pico": int(table["vehiculos_operacion"].max()),
                "flota_con_reserva": fleet,
                "conductores_nomina": drivers,
            }
        )
    return pd.concat(daily_tables, ignore_index=True), pd.DataFrame(summary)


def totals(summary: pd.DataFrame) -> dict:
    return {
        "flota": int(summary["flota_con_reserva"].sum()),
        "conductores": int(summary["conductores_nomina"].sum()),
    }


def demand_sensitivity(forecast: pd.DataFrame, column: str, op: dict, config: dict) -> pd.DataFrame:
    """Flota y conductores si la demanda real es un X % mayor o menor que el pronóstico."""
    rows = []
    for factor in op["sensibilidad_demanda"]:
        _, summary = size_forecast(forecast, column, op, config, factor=1 + float(factor))
        rows.append({"variacion_demanda": float(factor), **totals(summary)})
    return pd.DataFrame(rows)


PARAMETERS = {
    "capacidad_vehiculo": ("capacidad_vehiculo",),
    "ocupacion_objetivo": ("ocupacion_objetivo",),
    "horas_operacion_dia": ("horas_operacion_dia",),
    "duracion_viaje_h": ("rutas", "*", "duracion_viaje_h"),
    "reserva_flota": ("reserva_flota",),
    "ausentismo": ("ausentismo",),
    "horas_semana_max": ("jornada", "horas_semana_max"),
}


def _scaled(op: dict, path: tuple, factor: float) -> dict:
    new = copy.deepcopy(op)
    if path[0] == "rutas":
        for route in new["rutas"].values():
            route[path[2]] = route[path[2]] * factor
    elif len(path) == 2:
        new[path[0]][path[1]] = new[path[0]][path[1]] * factor
    else:
        value = new[path[0]] * factor
        if path[0] == "ocupacion_objetivo":
            value = min(value, 1.0)
        new[path[0]] = value
    return new


def parameter_sensitivity(forecast: pd.DataFrame, column: str, op: dict, config: dict) -> pd.DataFrame:
    """Cambio de la flota total al mover cada parámetro ±delta (gráfico de tornado)."""
    delta = float(op["sensibilidad_parametros"])
    _, base_summary = size_forecast(forecast, column, op, config)
    base = totals(base_summary)
    rows = []
    for name, path in PARAMETERS.items():
        for sign in (-1, 1):
            _, summary = size_forecast(forecast, column, _scaled(op, path, 1 + sign * delta), config)
            result = totals(summary)
            rows.append(
                {
                    "parametro": name,
                    "cambio": sign * delta,
                    "flota": result["flota"],
                    "conductores": result["conductores"],
                    "delta_flota": result["flota"] - base["flota"],
                    "delta_conductores": result["conductores"] - base["conductores"],
                }
            )
    table = pd.DataFrame(rows)
    table["flota_base"] = base["flota"]
    table["conductores_base"] = base["conductores"]
    return table

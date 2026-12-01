"""Dimensionamiento de flota y conductores a partir del P90 pronosticado."""
import math

import numpy as np
import pandas as pd


def _ceil(value: float) -> int:
    if not np.isfinite(value) or value <= 0:
        return 0
    return int(math.ceil(value))


def _fleet_for_trips(
    dispatches_peak: float,
    trips: float,
    reserve: float,
) -> int:
    vehicles = _ceil(dispatches_peak / max(trips, 1.0))
    return _ceil(vehicles * (1.0 + reserve))


def size_fleet(forecasts: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Calcula vehículos y conductores por ruta con el P90 de prueba.

    Supuestos:
    - Cada ruta-direction se opera con flota dedicada.
    - Capacidad efectiva por viaje: ``capacidad * factor_de_ocupación``.
    - Despachos diarios necesarios: ``ceil(P90 / capacidad_efectiva)``.
    - Cada vehículo hace ``trips_per_vehicle_per_day`` viajes al día.
    - La flota cubre el pico de todos los horizontes más una reserva.
    - Los conductores cubren turnos, descansos y ausentismo.
    """
    sizing = config["sizing"]
    capacity = float(sizing["vehicle_capacity"])
    load_factor = float(sizing["target_load_factor"])
    trips = float(sizing["trips_per_vehicle_per_day"])
    reserve = float(sizing["reserve_fleet_fraction"])
    drivers_per_vehicle = float(sizing["drivers_per_vehicle"])
    operating_days = float(sizing["operating_days_per_week"])
    days_off = float(sizing["driver_days_off_per_week"])

    capacity_eff = capacity * load_factor

    test = forecasts[forecasts["split"] == "test"].copy()
    if test.empty:
        test = forecasts.copy()

    test["despachos_dia"] = np.ceil(test["q90"] / capacity_eff).clip(lower=0)
    test["vehiculos_dia"] = np.ceil(
        test["despachos_dia"] / max(trips, 1.0)
    ).clip(lower=0)

    shift_factor = operating_days / max(operating_days - days_off, 1.0)

    rows = []
    for route_id, group in test.groupby("route_id"):
        by_window = group.groupby("origin").agg(
            p90_pico=("q90", "max"),
            p90_medio=("q90", "mean"),
            despachos_pico=("despachos_dia", "max"),
            vehiculos_medio=("vehiculos_dia", "mean"),
        )
        dispatches_peak = float(by_window["despachos_pico"].max())
        vehicles_peak = _ceil(dispatches_peak / max(trips, 1.0))
        fleet = _fleet_for_trips(dispatches_peak, trips, reserve)
        drivers = _ceil(fleet * drivers_per_vehicle * shift_factor)
        rows.append(
            {
                "route_id": route_id,
                "p90_pico": float(group["q90"].max()),
                "p90_medio": float(group["q90"].mean()),
                "despachos_pico": int(dispatches_peak),
                "vehiculos_pico": int(vehicles_peak),
                "vehiculos_medio": float(by_window["vehiculos_medio"].mean()),
                "flota_con_reserva": int(fleet),
                "conductores": int(drivers),
            }
        )

    result = pd.DataFrame(rows).sort_values("route_id").reset_index(drop=True)
    result["pasajeros_p90_mes"] = result["p90_medio"] * 30.0
    return result


def fleet_sensitivity(forecasts: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Sensibilidad de la flota a los viajes por vehículo y por día."""
    sizing = config["sizing"]
    capacity = float(sizing["vehicle_capacity"])
    load_factor = float(sizing["target_load_factor"])
    reserve = float(sizing["reserve_fleet_fraction"])
    trips_options = list(sizing.get("sensitivity_trips", [2, 4, 6]))

    capacity_eff = capacity * load_factor

    test = forecasts[forecasts["split"] == "test"].copy()
    if test.empty:
        test = forecasts.copy()

    peak_dispatches = (
        test.assign(despachos=np.ceil(test["q90"] / capacity_eff))
        .groupby("route_id")["despachos"]
        .max()
    )

    rows = []
    for route_id, dispatches in peak_dispatches.items():
        row = {"route_id": route_id, "despachos_pico": int(dispatches)}
        for trips in trips_options:
            row[f"flota_{trips}_viajes"] = _fleet_for_trips(
                float(dispatches), float(trips), reserve
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("route_id").reset_index(drop=True)


def fleet_summary(sizing: pd.DataFrame) -> pd.DataFrame:
    """Totales de flota y conductores."""
    if sizing.empty:
        return pd.DataFrame(
            [
                {
                    "rutas": 0,
                    "flota_total": 0,
                    "conductores_total": 0,
                    "vehiculos_pico_total": 0,
                    "despachos_pico_total": 0,
                }
            ]
        )
    return pd.DataFrame(
        [
            {
                "rutas": len(sizing),
                "vehiculos_pico_total": int(sizing["vehiculos_pico"].sum()),
                "despachos_pico_total": int(sizing["despachos_pico"].sum()),
                "flota_total": int(sizing["flota_con_reserva"].sum()),
                "conductores_total": int(sizing["conductores"].sum()),
                "p90_pico_promedio": float(sizing["p90_pico"].mean()),
            }
        ]
    )


def select_sizing_model(artifacts: dict, config: dict) -> str:
    """Modelo usado para dimensionar: config, o mejor MASE en prueba."""
    sizing = config["sizing"]
    explicit = sizing.get("model")
    if explicit:
        return explicit

    metrics = artifacts.get("metrics_global")
    if metrics is not None and not metrics.empty:
        test = metrics[metrics["split"] == "test"]
        if not test.empty:
            return str(test.sort_values("mase").iloc[0]["model"])

    forecasts = artifacts["forecasts"]
    return str(forecasts["model"].iloc[0])


def run_sizing(artifacts: dict, config: dict) -> dict:
    """Calcula, guarda y devuelve el dimensionamiento."""
    forecasts = artifacts["forecasts"]
    model = select_sizing_model(artifacts, config)

    # Se dimensiona con un solo modelo para no mezclar P90 entre modelos.
    sizing_forecasts = forecasts[forecasts["model"] == model].copy()
    if sizing_forecasts.empty:
        sizing_forecasts = forecasts.copy()

    sizing = size_fleet(sizing_forecasts, config)
    summary = fleet_summary(sizing)
    sensitivity = fleet_sensitivity(sizing_forecasts, config)

    results_dir = artifacts["directories"]["results_dir"]
    sizing.to_csv(results_dir / "dimensionamiento_flota.csv", index=False)
    summary.to_csv(results_dir / "dimensionamiento_resumen.csv", index=False)
    sensitivity.to_csv(results_dir / "dimensionamiento_sensibilidad.csv", index=False)

    print(f"\nModelo usado para dimensionar: {model}")
    print("Dimensionamiento de flota (P90 de prueba):")
    print(
        sizing[
            [
                "route_id",
                "p90_pico",
                "despachos_pico",
                "vehiculos_pico",
                "flota_con_reserva",
                "conductores",
            ]
        ].to_string(index=False)
    )
    print("\nTotales:")
    print(summary.to_string(index=False))
    return {
        "sizing": sizing,
        "summary": summary,
        "sensitivity": sensitivity,
        "model": model,
    }

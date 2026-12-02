"""Reporte en Markdown con resultados y respuestas a las preguntas de negocio."""
from __future__ import annotations

import json

import pandas as pd

from .data_analysis import resolve_path, route_name
from .reporting import _label


def _table(frame: pd.DataFrame, floatfmt: str = "{:,.3f}") -> str:
    def fmt(value):
        if isinstance(value, float):
            return floatfmt.format(value)
        return str(value)

    header = "| " + " | ".join(frame.columns) + " |"
    sep = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def _fmt_int(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def write_report(config: dict, business: dict, mode: str = "full") -> str:
    results = resolve_path(config["results_dir"]) / ("demo" if mode == "demo" else "")
    op = config["operacion"]
    models = business["models"]
    metrics = pd.read_csv(results / "metrics_global.csv")
    lines: list[str] = ["# Módulo 1: resultados y respuestas de negocio", ""]
    lines += [
        "Generado automáticamente por `run_business.py` a partir de los resultados guardados.",
        "La selección de modelos usa el MASE de **validación** (enero-marzo de 2025); la prueba",
        "(abril-noviembre de 2025) solo se usa para reportar.",
        "",
        f"- Mejor red neuronal (validación): **{_label(models['mejor_red'])}**",
        f"- Mejor modelo de referencia (validación): **{_label(models['mejor_referencia'])}**",
        f"- Modelo usado para dimensionar: **{_label(models['mejor_global'])}**",
        "",
        "## Métricas globales",
        "",
    ]
    show = metrics[["model", "split", "mae", "rmse", "mase", "sesgo", "cobertura_90", "pinball_90"]].copy()
    show["model"] = show["model"].map(_label)
    lines += [_table(show.sort_values(["split", "mase"])), ""]

    groups = results / "metrics_por_grupo_horizonte.csv"
    if groups.exists():
        table = pd.read_csv(groups)
        table = table[table["split"] == "test"].pivot(index="model", columns="horizon_group", values="mase")
        table = table[["1-7", "8-14", "15-30"]].reset_index()
        table["model"] = table["model"].map(_label)
        lines += ["### MASE por tramo del horizonte (prueba)", "", _table(table), ""]

    seeds = results / "metrics_por_semilla.csv"
    if seeds.exists():
        table = pd.read_csv(seeds)
        cols = ["model", "split", "semillas", "mase_media", "mase_std", "mase_mejor", "mase_peor", "mae_media", "mae_std", "cobertura_90_media"]
        table = table[cols].copy()
        table["model"] = table["model"].map(_label)
        lines += ["### Variabilidad entre semillas (cada semilla por separado)", "", _table(table), ""]

    complexity = results / "complejidad_modelos.csv"
    if complexity.exists():
        table = pd.read_csv(complexity)
        table["model"] = table["model"].map(_label)
        lines += ["### Complejidad y costo de cómputo de la evaluación", "", _table(table, "{:,.2f}"), ""]

    budget = resolve_path(config["results_dir"]) / "busqueda" / "presupuesto_busqueda.csv"
    if budget.exists() and mode != "demo":
        lines += ["### Presupuesto de la búsqueda de hiperparámetros", "", _table(pd.read_csv(budget), "{:,.3f}"), ""]
        best = json.loads((budget.parent / "mejores_configuraciones.json").read_text(encoding="utf-8"))
        lines += ["Configuraciones elegidas:", "", "```json", json.dumps(best, indent=2), "```", ""]

    anomalies = resolve_path(config["results_dir"]) / "anomalias.csv"
    if anomalies.exists() and mode != "demo":
        table = pd.read_csv(anomalies)
        lines += [
            "## Datos anómalos",
            "",
            f"Criterio: {config['anomalias']['criterio']}. Se detectaron {len(table)} días "
            f"({(table['split'] == 'train').sum()} en entrenamiento y {(table['split'] == 'test').sum()} en prueba). "
            "Se imputan para usarlos como rezagos y se excluyen de las métricas. Detalle en `anomalias.csv`.",
            "",
        ]
    hypotheses = resolve_path(config["results_dir"]) / "hipotesis.csv"
    if hypotheses.exists() and mode != "demo":
        table = pd.read_csv(hypotheses)[["codigo", "hipotesis", "grupo_a", "grupo_b", "p_valor", "resultado", "nota"]]
        lines += ["## Hipótesis sobre la demanda", "", _table(table, "{:.3g}"), ""]

    # P1 y P2 ------------------------------------------------------------------
    lines += ["## P1. Dimensionamiento de flota (1-30 de diciembre de 2025)", ""]
    lines += [
        "Fórmulas (todos los parámetros están en `config.json`, sección `operacion`):",
        "",
        "- Despachos por sentido: `D = ceil(ŷ_P90 / (C · ρ))`, con C = "
        f"{op['capacidad_vehiculo']} sillas y ρ = {op['ocupacion_objetivo']}.",
        "- Tiempo de ciclo: `T_c = 2 · (T_viaje + T_alistamiento)`; vueltas por vehículo y día: "
        f"`k = H_op / T_c` con H_op = {op['horas_operacion_dia']} h.",
        "- Vehículos en operación: `V = ceil(max(D_ida, D_regreso) / k)` (ida y regreso comparten vehículos).",
        f"- Flota: `F = ceil(max_t V_t · (1 + reserva))`, reserva = {op['reserva_flota']:.0%}.",
        "",
    ]
    if "future" in business:
        summary = business["future"]["summary"].copy()
        lines += [_table(summary, "{:,.1f}"), ""]
        total = summary[["flota_con_reserva", "conductores_nomina"]].sum()
        demand = business["future"]["demand"]
        params = business["future"]["parameters"]
        top = params.assign(rango=params["delta_flota"].abs()).sort_values("rango", ascending=False).iloc[0]
        lines += [
            f"**Total: {int(total['flota_con_reserva'])} vehículos y {int(total['conductores_nomina'])} conductores.**",
            "",
            "Si la demanda real difiere del pronóstico:",
            "",
            _table(demand, "{:+.0%}"),
            "",
            f"El parámetro que más mueve la flota es **{top['parametro']}**: al cambiarlo {top['cambio']:+.0%} la flota "
            f"cambia en {int(top['delta_flota']):+d} vehículos (ver `sensibilidad_flota.png`).",
            "",
        ]
    lines += [
        "## P2. Conductores",
        "",
        f"Norma: {op['jornada']['fuente']}",
        "",
        "- Horas de conducción del día: `H_t = (D_ida + D_regreso) · T_viaje`.",
        "- Conductores en nómina: `N = ceil( max( max_semana ΣH_t / "
        f"{op['jornada']['horas_semana_max']} , max_t H_t / {op['jornada']['horas_dia_max']} · 7 / "
        f"{op['jornada']['dias_trabajo_semana']} ) / (1 − {op['ausentismo']}) )`.",
        "- El primer término respeta el tope semanal; el segundo, el tope diario con un día de descanso.",
        "",
    ]

    # P3 ------------------------------------------------------------------------
    value = business["value"].copy()
    lines += ["## P3. Valor del pronóstico (periodo de prueba)", ""]
    show = value[["modelo", "base", "pasajeros_sin_atender", "pct_sin_atender", "vehiculos_dia_sobrantes", "vehiculos_dia_faltantes", "flota_planeada", "costo_total_cop"]].copy()
    show["modelo"] = show["modelo"].map(_label)
    lines += [_table(show, "{:,.3f}"), ""]
    curve = business["curve"]
    winners = curve[curve["es_mejor"]].groupby("razon_costo")["opcion"].first().reset_index()
    costs = op["costos"]
    ratio = float(costs["pasajero_no_atendido"]) / float(costs["vehiculo_dia_sobrante"])
    lines += [
        "Opción de menor costo según la razón r = costo de un pasajero sin atender / costo de un vehículo-día sobrante:",
        "",
        _table(winners, "{:.3f}"),
        "",
        f"Con los costos ilustrativos de `config.json` (r = {ratio:.3f}) la opción más barata es "
        f"**{curve[(curve['razon_costo'] == min(curve['razon_costo'], key=lambda x: abs(x - ratio))) & curve['es_mejor']]['opcion'].iloc[0]}**.",
        "",
    ]

    # P4 ------------------------------------------------------------------------
    if "season" in business:
        lines += ["## P4. Temporada alta", "", _table(business["season"], "{:,.1f}"), ""]
        strategy = business["strategy"]
        lines += [
            f"Punto de equilibrio flota propia vs. arrendada: {strategy['dias_equilibrio']:.0f} días de uso al año "
            f"(costo fijo anual / (arriendo diario − costo de operación diario)). Días de temporada alta, festivos y "
            f"puentes en 2023: {strategy['dias_temporada_por_anio']}. Recomendación para la flota adicional de temporada: "
            f"**{strategy['recomendacion']}**; la flota base, que se usa todo el año, conviene que sea propia.",
            "",
        ]

    lines += [
        "## Limitaciones",
        "",
        "- Los datos registran a quien aborda en la terminal de origen, no a quien sube en la vía: la demanda real de la ruta es mayor.",
        "- Ida y regreso son series distintas; el dimensionamiento las combina por par y el sentido más cargado define la flota.",
        "- La demanda observada está censurada por la oferta: si no hubo sillas, el pasajero no aparece. Los picos reales pueden ser mayores.",
        "- 2024 no tiene datos: los modelos no ven la transición 2023-2025 y la demanda de 2025 es mayor (hipótesis H6b), lo que produce sesgo negativo.",
        "- Diciembre de 2025 no está en los datos, así que el pronóstico de fin de año no se puede validar todavía.",
        "- Los costos y los tiempos de viaje son supuestos ilustrativos documentados en `config.json`.",
        "",
    ]
    text = "\n".join(lines)
    (results / "respuestas_negocio.md").write_text(text, encoding="utf-8")
    print(f"Reporte: {results / 'respuestas_negocio.md'}")
    return text


__all__ = ["write_report", "route_name"]

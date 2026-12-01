"""Figuras y reporte de negocio del módulo 1."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_LABELS = {
    "naive_semanal": "Naive semanal",
    "naive_anual": "Naive anual",
    "ridge": "Ridge",
    "ar": "AR(21)",
    "mlp": "MLP",
    "lstm": "LSTM",
    "gru": "GRU",
}


def _label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def plot_model_comparison(
    metrics: pd.DataFrame,
    output_path,
) -> None:
    test = metrics[metrics["split"] == "test"].sort_values("mae")
    if test.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = [_label(model) for model in test["model"]]

    axes[0].barh(labels, test["mae"], color="#3b6ea5")
    axes[0].set_xlabel("MAE (pasajeros/día)")
    axes[0].set_title("Error absoluto medio en prueba")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(labels, test["mase"], color="#c46a3a")
    axes[1].axvline(1.0, color="black", linestyle="--", linewidth=1, label="Naive = 1")
    axes[1].set_xlabel("MASE")
    axes[1].set_title("MASE en prueba")
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_coverage(metrics: pd.DataFrame, output_path) -> None:
    test = metrics[metrics["split"] == "test"].sort_values("cobertura_90")
    if test.empty:
        return

    fig, axis = plt.subplots(figsize=(8, 4.5))
    labels = [_label(model) for model in test["model"]]
    axis.bar(labels, test["cobertura_90"], color="#4f8f6a")
    axis.axhline(0.9, color="black", linestyle="--", linewidth=1, label="Objetivo 90%")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Cobertura del P90")
    axis.set_title("Cobertura empírica del cuantil 0.9 en prueba")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_horizon_bands(
    bands: pd.DataFrame,
    output_path,
) -> None:
    test = bands[bands["split"] == "test"]
    if test.empty:
        return

    fig, axis = plt.subplots(figsize=(10, 5))
    for model, group in test.groupby("model"):
        group = group.sort_values("horizon")
        axis.plot(
            group["horizon"],
            group["mae"],
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=_label(model),
        )

    best_model = (
        test.groupby("model")["mae"].mean().sort_values().index[0]
    )
    best = test[test["model"] == best_model].sort_values("horizon")
    axis.fill_between(
        best["horizon"],
        best["p10"],
        best["p90"],
        color="gray",
        alpha=0.18,
        label=f"P10-P90 error ({_label(best_model)})",
    )
    axis.set_xlabel("Horizonte (días)")
    axis.set_ylabel("Error absoluto (pasajeros/día)")
    axis.set_title("Error por horizonte en prueba")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_forecast_example(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    output_path,
) -> None:
    test = forecasts[forecasts["split"] == "test"].copy()
    if test.empty:
        return

    test_metrics = metrics[metrics["split"] == "test"]
    if test_metrics.empty:
        return
    best_model = test_metrics.sort_values("mase").iloc[0]["model"]

    # Ruta con más pasajeros reales y ventana con más modelos disponibles.
    route = (
        test.groupby("route_id")["y_true"].sum().sort_values().index[-1]
    )
    subset = test[test["route_id"] == route]
    origins = (
        subset.groupby("origin")["model"].nunique().sort_values()
    )
    origin = origins.index[-1]
    subset = subset[subset["origin"] == origin]

    fig, axis = plt.subplots(figsize=(12, 5))
    actual = subset.drop_duplicates("fecha").sort_values("fecha")
    axis.plot(
        actual["fecha"],
        actual["y_true"],
        color="black",
        linewidth=2.2,
        label="Real",
    )

    for model, group in subset.groupby("model"):
        group = group.sort_values("fecha")
        axis.plot(
            group["fecha"],
            group["y_pred"],
            linewidth=1.2,
            alpha=0.85,
            label=_label(model),
        )

    best = subset[subset["model"] == best_model].sort_values("fecha")
    if not best.empty:
        axis.fill_between(
            best["fecha"],
            best["y_pred"],
            best["q90"],
            color="tab:blue",
            alpha=0.15,
            label=f"P90 ({_label(best_model)})",
        )

    axis.set_title(f"Pronóstico de 30 días: ruta {route}, origen {origin.date()}")
    axis.set_ylabel("Pasajeros por día")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_fleet(sizing: pd.DataFrame, output_path) -> None:
    if sizing.empty:
        return
    ordered = sizing.sort_values("flota_con_reserva", ascending=True)
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.barh(ordered["route_id"], ordered["flota_con_reserva"], color="#6b5b95")
    axis.set_xlabel("Vehículos (flota con reserva)")
    axis.set_title("Flota requerida por ruta con el P90 de prueba")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _format_table(frame: pd.DataFrame) -> str:
    columns = [
        ("model", "Modelo"),
        ("mae", "MAE"),
        ("rmse", "RMSE"),
        ("mase", "MASE"),
        ("cobertura_90", "Cobertura P90"),
        ("pinball_90", "Pinball P90"),
    ]
    available = [(key, title) for key, title in columns if key in frame.columns]

    lines = [
        "| " + " | ".join(title for _, title in available) + " |",
        "|" + "|".join("---" for _ in available) + "|",
    ]
    for row in frame.itertuples(index=False):
        values = []
        for key, _ in available:
            value = getattr(row, key)
            if key == "model":
                values.append(_label(value))
            elif key in ("mae", "rmse", "pinball_90"):
                values.append(f"{value:.1f}")
            elif key in ("mase", "cobertura_90"):
                values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_business_report(
    artifacts: dict,
    config: dict,
    sizing_artifacts: dict | None,
    output_path,
) -> str:
    metrics = artifacts["metrics_global"]
    test = metrics[metrics["split"] == "test"].sort_values("mase")
    validation = metrics[metrics["split"] == "validation"].sort_values("mase")
    forecasts = artifacts["forecasts"]
    test_forecasts = forecasts[forecasts["split"] == "test"].copy()

    lines = ["# Módulo 1: resultados y respuestas de negocio", ""]
    lines.append(
        "Pronóstico diario de pasajeros por ruta con evaluación de origen "
        "rodante a 30 días. Entrenamiento 2022-2023, validación enero-marzo "
        "de 2025 y prueba abril-noviembre de 2025."
    )
    lines.append("")

    if not test.empty:
        best = test.iloc[0]
        lines.append("## Modelo recomendado")
        lines.append("")
        lines.append(
            f"El mejor modelo por MASE en prueba es **{_label(best['model'])}**, "
            f"con MAE de {best['mae']:.0f} pasajeros/día, RMSE de "
            f"{best['rmse']:.0f}, MASE de {best['mase']:.3f} y cobertura del "
            f"P90 de {best['cobertura_90']:.1%}."
        )
        lines.append("")
        lines.append("### Métricas en prueba")
        lines.append("")
        lines.append(_format_table(test))
        lines.append("")
        if not validation.empty:
            lines.append("### Métricas en validación")
            lines.append("")
            lines.append(_format_table(validation))
            lines.append("")

    if sizing_artifacts is not None:
        summary = sizing_artifacts["summary"].iloc[0]
        sizing = sizing_artifacts["sizing"]
        lines.append("## Dimensionamiento de flota y conductores")
        lines.append("")
        sizing_model = sizing_artifacts.get("model", "ridge")
        capacity_eff = (
            config["sizing"]["vehicle_capacity"]
            * config["sizing"]["target_load_factor"]
        )
        lines.append(
            f"Con capacidad de {config['sizing']['vehicle_capacity']} pasajeros, "
            f"factor de ocupación objetivo de "
            f"{config['sizing']['target_load_factor']:.0%} "
            f"(capacidad efectiva {capacity_eff:.0f}), "
            f"{config['sizing']['trips_per_vehicle_per_day']:.0f} viajes por "
            f"vehículo y día y una reserva de "
            f"{config['sizing']['reserve_fleet_fraction']:.0%}, se requieren "
            f"**{int(summary['flota_total'])} vehículos** y "
            f"**{int(summary['conductores_total'])} conductores** para las "
            f"{int(summary['rutas'])} rutas evaluadas. "
            f"El dimensionamiento usa el modelo **{sizing_model}**."
        )
        lines.append("")
        lines.append(
            "| Ruta | P90 pico | Vehículos pico | Flota con reserva | Conductores |"
        )
        lines.append("|---|---:|---:|---:|---:|")
        for row in sizing.itertuples(index=False):
            lines.append(
                f"| {row.route_id} | {row.p90_pico:.0f} | {row.vehiculos_pico} | "
                f"{row.flota_con_reserva} | {row.conductores} |"
            )
        lines.append("")

    if not test_forecasts.empty:
        monthly = (
            test_forecasts.assign(mes=test_forecasts["fecha"].dt.to_period("M"))
            .groupby("mes")["y_true"]
            .mean()
            .sort_index()
        )
        peaks = (
            test_forecasts.groupby("route_id")["y_true"].mean().sort_values()
        )
        lines.append("## Respuestas a las preguntas de negocio")
        lines.append("")
        lines.append("### 1. ¿Dónde se concentra la demanda?")
        lines.append("")
        top = peaks.tail(3)
        lines.append(
            "Las rutas con mayor demanda media en prueba son "
            + ", ".join(f"`{route}` ({value:.0f} pasajeros/día)" for route, value in top.items())
            + ". La demanda mensual promedio se movió entre "
            f"{monthly.min():.0f} y {monthly.max():.0f} pasajeros/día por ruta, "
            "con los picos asociados a Semana Santa y temporada de mitad de año."
        )
        lines.append("")
        lines.append("### 2. ¿Cuántos vehículos y conductores se necesitan?")
        lines.append("")
        lines.append(
            "El dimensionamiento usa el P90 del pronóstico, no la media: así se "
            "cubre el 90% de los días con demanda alta. La flota incluye una "
            "reserva y los conductores cubren turnos, descansos y ausentismo. "
            "El detalle por ruta está en la tabla anterior y en "
            "`results/dimensionamiento_flota.csv`."
        )
        lines.append("")
        lines.append("### 3. ¿Qué tan confiable es el P90?")
        lines.append("")
        if not test.empty:
            coverage = test.set_index("model")["cobertura_90"]
            lines.append(
                "La cobertura empírica del P90 en prueba va de "
                f"{coverage.min():.1%} a {coverage.max():.1%}. "
                "Una cobertura menor al 90% indica subestimación del cuantil y "
                "riesgo de quedarse corto en flota; una cobertura mayor indica "
                "un P90 conservador y sobrecosto. El intervalo se calibra con "
                "los residuales de validación para los modelos de referencia y "
                "se aprende con pérdida pinball en las redes."
            )
        lines.append("")
        lines.append("### 4. ¿Cómo cambia la operación entre temporada alta y baja?")
        lines.append("")
        if not monthly.empty:
            lines.append(
                f"El mes de prueba con mayor demanda media fue "
                f"{monthly.idxmax()} con {monthly.max():.0f} pasajeros/día, y el "
                f"de menor demanda fue {monthly.idxmin()} con {monthly.min():.0f}. "
                "La diferencia justifica ajustar la flota por temporada en lugar "
                "de dimensionar con el promedio anual."
            )
        lines.append("")
        lines.append("### 5. ¿Qué modelo conviene usar?")
        lines.append("")
        if not test.empty:
            best = test.iloc[0]
            naive = test[test["model"] == "naive_semanal"]
            comparison = ""
            if not naive.empty:
                improvement = (
                    1.0 - best["mase"] / naive.iloc[0]["mase"]
                )
                comparison = (
                    f" Frente al naive semanal, el MASE mejora "
                    f"{improvement:.1%}."
                )
            lines.append(
                f"Se recomienda **{_label(best['model'])}** porque obtiene el "
                f"menor MASE ({best['mase']:.3f}) y un MAE competitivo."
                + comparison
                + " Para producción conviene reentrenar con ventana móvil y "
                "monitorear la cobertura del P90."
            )
        lines.append("")

    lines.append("## Limitaciones")
    lines.append("")
    lines.append(
        "- 2024 no tiene registros utilizables, por lo que el entrenamiento usa "
        "2022-2023 y la evaluación 2025. El modelo no aprende la transición "
        "entre ambos años."
    )
    lines.append(
        "- Diciembre de 2025 se excluyó por cobertura incompleta. La temporada "
        "de fin de año no se evalúa."
    )
    lines.append(
        "- Las rutas se eligieron por volumen en enero de 2025, antes de mirar "
        "resultados, para evitar sesgo de selección."
    )
    lines.append(
        "- El dimensionamiento supone flota dedicada por ruta y no comparte "
        "vehículos entre sentidos ni rutas."
    )
    lines.append("")

    text = "\n".join(lines)
    output_path.write_text(text, encoding="utf-8")
    return text


def generate_report(
    artifacts: dict,
    config: dict,
    sizing_artifacts: dict | None = None,
) -> None:
    """Genera todas las figuras y el reporte de negocio."""
    directories = artifacts["directories"]
    figures_dir = directories["figures_dir"]
    results_dir = directories["results_dir"]

    metrics = artifacts["metrics_global"]
    plot_model_comparison(metrics, figures_dir / "comparacion_modelos.png")
    plot_coverage(metrics, figures_dir / "cobertura_p90.png")
    plot_horizon_bands(
        artifacts["bands"],
        figures_dir / "error_por_horizonte.png",
    )
    plot_forecast_example(
        artifacts["forecasts"],
        metrics,
        figures_dir / "pronostico_ejemplo.png",
    )
    if sizing_artifacts is not None:
        plot_fleet(
            sizing_artifacts["sizing"],
            figures_dir / "flota_por_ruta.png",
        )

    report = write_business_report(
        artifacts,
        config,
        sizing_artifacts,
        results_dir / "respuestas_negocio.md",
    )
    print(f"\nReporte de negocio: {results_dir / 'respuestas_negocio.md'}")
    print(f"Figuras: {figures_dir}")
    return report

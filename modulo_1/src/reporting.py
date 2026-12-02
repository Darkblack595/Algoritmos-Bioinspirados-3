"""Figuras del módulo 1, regenerables desde los resultados guardados (sin reentrenar)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from dateutil.easter import easter  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from .data_analysis import resolve_path, route_name  # noqa: E402

MODEL_LABELS = {
    "naive_semanal": "Naive semanal",
    "naive_anual": "Naive anual",
    "ridge": "Ridge",
    "ar": "AR",
    "mlp": "MLP",
    "lstm": "LSTM",
    "gru": "GRU",
}
COLORS = {
    "naive_semanal": "#9e9e9e",
    "naive_anual": "#bdbdbd",
    "ridge": "#2b6cb0",
    "ar": "#6b8fb3",
    "mlp": "#d9822b",
    "lstm": "#c0392b",
    "gru": "#8e44ad",
}
NEURAL = ("mlp", "lstm", "gru")


def _label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def _save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  figura: {path.name}")


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def plot_series(daily: pd.DataFrame, config: dict, path) -> None:
    routes = sorted(daily["route_id"].unique())
    fig, axes = plt.subplots(int(np.ceil(len(routes) / 3)), 3, figsize=(16, 2.8 * np.ceil(len(routes) / 3)), sharex=True)
    for axis, route_id in zip(np.ravel(axes), routes):
        group = daily[(daily["route_id"] == route_id) & daily["observado"]].sort_values("fecha").copy()
        group["segmento"] = (group["fecha"].diff().dt.days.fillna(1) > 1).cumsum()
        for _, segment in group.groupby("segmento"):
            axis.plot(segment["fecha"], segment["pasajeros"], color="#2b6cb0", linewidth=0.6, alpha=0.5)
            axis.plot(segment["fecha"], segment["pasajeros"].rolling(7, min_periods=1).mean(), color="#d9822b", linewidth=1.3)
        axis.set_title(route_name(route_id, config), fontsize=9)
        axis.grid(alpha=0.25)
        axis.tick_params(labelsize=7)
    fig.suptitle("Pasajeros por día y media móvil de 7 días (2024 sin datos)", fontsize=13)
    _save(fig, path)


def plot_decomposition(parts: pd.DataFrame, route_id: str, config: dict, path) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(13, 10), sharex=True)
    series = [
        ("observado", "Serie observada"),
        ("tendencia", "Tendencia"),
        ("estacional_semanal", "Estacionalidad semanal (STL, periodo 7)"),
        ("estacional_anual", "Estacionalidad anual (regresión armónica)"),
        ("residuo", "Residuo"),
    ]
    for axis, (column, title) in zip(axes, series):
        axis.plot(parts["fecha"], parts[column], linewidth=0.8, color="#2b6cb0")
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.25)
    fig.suptitle(f"Descomposición de la demanda 2022-2023: {route_name(route_id, config)}", fontsize=13)
    _save(fig, path)


def plot_hypotheses(table: pd.DataFrame, path) -> None:
    data = table[table["codigo"] != "H6"].copy()
    data = data[~data["codigo"].str.startswith("H6")]
    fig, axis = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(data))
    axis.bar(x - 0.2, data["grupo_a"], 0.4, label="Condición de la hipótesis", color="#d9822b")
    axis.bar(x + 0.2, data["grupo_b"], 0.4, label="Grupo de comparación", color="#2b6cb0")
    axis.axhline(1, color="black", linewidth=0.8, linestyle="--")
    axis.set_xticks(x, [f"{c}\n{r}" for c, r in zip(data["codigo"], data["resultado"])], fontsize=8)
    axis.set_ylabel("Índice de demanda (1 = media anual de la ruta)")
    axis.set_title("Hipótesis sobre los determinantes de la demanda")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    _save(fig, path)


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------
def plot_model_comparison(metrics: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, metric, title in zip(axes, ("mase", "mae", "cobertura_90"), ("MASE", "MAE (pasajeros/día)", "Cobertura del P90")):
        pivot = metrics.pivot(index="model", columns="split", values=metric).sort_values("test")
        y = np.arange(len(pivot))
        axis.barh(y - 0.2, pivot["validation"], 0.4, label="Validación", color="#9ec1e6")
        axis.barh(y + 0.2, pivot["test"], 0.4, label="Prueba", color="#2b6cb0")
        axis.set_yticks(y, [_label(m) for m in pivot.index])
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.25)
        if metric == "mase":
            axis.axvline(1, color="black", linestyle="--", linewidth=0.8)
        if metric == "cobertura_90":
            axis.axvline(0.9, color="black", linestyle="--", linewidth=0.8)
            axis.set_xlim(0.5, 1)
    axes[0].legend()
    _save(fig, path)


def plot_horizon(bands: pd.DataFrame, path) -> None:
    test = bands[bands["split"] == "test"]
    fig, axis = plt.subplots(figsize=(12, 5))
    for low, high, color in ((1, 7, "#f3f3f3"), (8, 14, "#e6e6e6"), (15, 30, "#f3f3f3")):
        axis.axvspan(low - 0.5, high + 0.5, color=color, zorder=0)
        axis.text((low + high) / 2, 1.0, f"días {low}-{high}", transform=axis.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    for model, group in test.groupby("model"):
        axis.plot(group["horizon"], group["mase"], marker="o", markersize=3, label=_label(model), color=COLORS.get(model))
    axis.set_xlabel("Día del horizonte")
    axis.set_ylabel("MASE")
    axis.set_title("Error según el horizonte de pronóstico (prueba)", pad=18)
    axis.grid(alpha=0.25)
    axis.legend(ncol=3)
    _save(fig, path)


def plot_forecast_vs_real(forecasts: pd.DataFrame, models: dict, config: dict, path) -> None:
    test = forecasts[forecasts["split"] == "test"]
    routes = sorted(test["route_id"].unique())
    sunday = pd.Timestamp(easter(2025))
    fig, axes = plt.subplots(int(np.ceil(len(routes) / 2)), 2, figsize=(16, 2.6 * np.ceil(len(routes) / 2)), sharex=True)
    for axis, route_id in zip(np.ravel(axes), routes):
        best = test[(test["model"] == models["mejor_red"]) & (test["route_id"] == route_id)].sort_values("fecha")
        base = test[(test["model"] == models["mejor_referencia"]) & (test["route_id"] == route_id)].sort_values("fecha")
        axis.axvspan(sunday - pd.Timedelta(days=7), sunday, color="#ffe8cc", label="Semana Santa")
        axis.fill_between(best["fecha"], best["y_pred"], best["q90"], color=COLORS[models["mejor_red"]], alpha=0.18, label="Banda hasta P90")
        axis.plot(best["fecha"], best["y_true"], color="black", linewidth=0.9, label="Real")
        axis.plot(best["fecha"], best["y_pred"], color=COLORS[models["mejor_red"]], linewidth=1, label=_label(models["mejor_red"]))
        axis.plot(base["fecha"], base["y_pred"], color=COLORS[models["mejor_referencia"]], linewidth=0.9, linestyle="--", label=_label(models["mejor_referencia"]))
        axis.set_title(route_name(route_id, config), fontsize=9)
        axis.tick_params(labelsize=7)
        axis.grid(alpha=0.25)
    handles, labels = np.ravel(axes)[0].get_legend_handles_labels()
    fig.suptitle("Pronóstico frente a demanda real en prueba (abril-noviembre de 2025)", y=0.998)
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.985))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  figura: {path.name}")


def plot_coverage_by_route(route_metrics: pd.DataFrame, models: dict, config: dict, path) -> None:
    test = route_metrics[(route_metrics["split"] == "test") & route_metrics["model"].isin([models["mejor_red"], models["mejor_referencia"]])]
    pivot = test.pivot(index="route_id", columns="model", values="cobertura_90")
    fig, axis = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(pivot))
    for offset, model in zip((-0.2, 0.2), pivot.columns):
        axis.bar(x + offset, pivot[model], 0.4, label=_label(model), color=COLORS.get(model))
    axis.axhline(0.9, color="black", linestyle="--", linewidth=0.8)
    axis.set_xticks(x, [route_name(r, config) for r in pivot.index], rotation=60, ha="right", fontsize=7)
    axis.set_ylim(0.5, 1)
    axis.set_ylabel("Cobertura del P90")
    axis.set_title("Cobertura del P90 por ruta en prueba (meta 0,90)")
    axis.legend()
    _save(fig, path)


def plot_seed_boxes(per_seed: pd.DataFrame, path) -> None:
    test = per_seed[per_seed["split"] == "test"]
    neural = test[test["model"].isin(NEURAL)]
    baselines = test[~test["model"].isin(NEURAL)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for axis, metric, title in ((axes[0], "mase", "MASE en prueba"), (axes[1], "cobertura_90", "Cobertura del P90 en prueba")):
        models = sorted(neural["model"].unique())
        data = [neural.loc[neural["model"] == m, metric] for m in models]
        axis.boxplot(data, tick_labels=[f"{_label(m)}\n({len(d)} semillas)" for m, d in zip(models, data)], widths=0.5)
        for i, values in enumerate(data, start=1):
            axis.scatter(np.random.default_rng(0).normal(i, 0.04, len(values)), values, s=10, alpha=0.6, color=COLORS.get(models[i - 1]))
        for model, row in baselines.set_index("model").iterrows():
            axis.axhline(row[metric], linestyle=":", linewidth=1, color=COLORS.get(model))
            axis.text(len(models) + 0.55, row[metric], _label(model), fontsize=7, va="center")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Variabilidad entre semillas de las redes; líneas punteadas: modelos de referencia (determinísticos)")
    _save(fig, path)


def plot_search(search_dir, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for axis, family in zip(axes[:2], ("mlp", "lstm")):
        file = search_dir / f"resultados_{family}.csv"
        if not file.exists():
            axis.set_visible(False)
            continue
        table = pd.read_csv(file).sort_values("trial")
        best = table["mase_validacion_interna"].idxmin()
        scatter = axis.scatter(
            table["parametros_entrenables"], table["mase_validacion_interna"],
            c=table["seq_window"], cmap="viridis", s=40,
        )
        axis.scatter(table.loc[best, "parametros_entrenables"], table.loc[best, "mase_validacion_interna"], s=160, facecolors="none", edgecolors="red", label="Elegida")
        axis.set_xscale("log")
        axis.set_xlabel("Parámetros entrenables (escala log)")
        axis.set_ylabel("MASE validación interna (2023)")
        axis.set_title(f"{_label(family)}: {len(table)} configuraciones (búsqueda aleatoria)")
        axis.grid(alpha=0.25)
        axis.legend()
        fig.colorbar(scatter, ax=axis, label="Ventana de entrada (días)")
    axis = axes[2]
    for family, key, color in (("ridge", "ridge_alpha", "#2b6cb0"), ("ar", "ar_lags", "#6b8fb3")):
        file = search_dir / f"resultados_{family}.csv"
        if file.exists():
            table = pd.read_csv(file).sort_values(key)
            axis.plot(range(len(table)), table["mase_validacion_interna"], marker="o", color=color, label=f"{_label(family)} ({key})")
            for i, value in enumerate(table[key]):
                axis.annotate(f"{value:g}", (i, table["mase_validacion_interna"].iloc[i]), fontsize=7, textcoords="offset points", xytext=(0, 5))
    axis.set_title("Modelos de referencia: búsqueda en malla")
    axis.set_xlabel("Valor probado (orden creciente)")
    axis.grid(alpha=0.25)
    axis.legend()
    _save(fig, path)


def plot_learning_curves(histories: dict[str, pd.DataFrame], path) -> None:
    archs = [a for a, h in histories.items() if not h.empty]
    if not archs:
        return
    fig, axes = plt.subplots(1, len(archs), figsize=(7 * len(archs), 4.5), squeeze=False)
    for axis, arch in zip(axes[0], archs):
        history = histories[arch]
        for seed, group in history.groupby("seed"):
            axis.plot(group["epoch"], group["train_loss"], color="#2b6cb0", alpha=0.15, linewidth=0.8)
            axis.plot(group["epoch"], group["val_loss"], color="#c0392b", alpha=0.15, linewidth=0.8)
            best = group["best_epoch"].iloc[0]
            axis.scatter(best, group.loc[group["epoch"] == best, "val_loss"], color="black", s=8, zorder=3)
        mean = history.groupby("epoch")[["train_loss", "val_loss"]].mean()
        axis.plot(mean.index, mean["train_loss"], color="#2b6cb0", linewidth=2, label="Entrenamiento (media)")
        axis.plot(mean.index, mean["val_loss"], color="#c0392b", linewidth=2, label="Validación interna (media)")
        median_best = history.groupby("seed")["best_epoch"].first().median()
        axis.axvline(median_best, color="black", linestyle="--", linewidth=1, label=f"Parada temprana (mediana: época {median_best:.0f})")
        axis.set_xlabel("Época")
        axis.set_ylabel("Pérdida Poisson + 0,5 × pinball")
        axis.set_title(f"{_label(arch)}: {history['seed'].nunique()} semillas, modelo final")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    _save(fig, path)


def plot_architecture(arch: str, info: dict, horizon: int, path) -> None:
    params = info["params"]
    static_dim = info["static_dim"]
    window = params["seq_window"]
    hidden = params["hidden"]
    layers = params["layers"]
    blocks = []
    if arch == "mlp":
        input_dim = 2 * window + static_dim
        blocks.append((f"Entrada\n{window} pasajeros + {window} despachos\n+ {static_dim} variables (calendario, rezagos, ruta)\ndim = {input_dim}", "#e8f0fa"))
        size = input_dim
        for i in range(layers):
            blocks.append((f"Densa {i + 1}: {size} → {hidden}\nReLU + Dropout({params['dropout']})\n{size * hidden + hidden:,} parámetros", "#fdebd3"))
            size = hidden
    else:
        rnn = 4 * hidden * (2 + hidden + 2)
        rnn_more = 4 * hidden * (hidden + hidden + 2) * (layers - 1)
        blocks.append((f"Entrada secuencial\n{window} días × 2 (pasajeros, despachos)", "#e8f0fa"))
        blocks.append((f"LSTM: {layers} capa(s) × {hidden} unidades\nsalida: último estado oculto ({hidden})\n{rnn + rnn_more:,} parámetros", "#f9d6d5"))
        blocks.append((f"Concatenación con {static_dim} variables estáticas\nDensa {hidden + static_dim} → {hidden}, ReLU + Dropout({params['dropout']})\n{(hidden + static_dim) * hidden + hidden:,} parámetros", "#fdebd3"))
    blocks.append((f"Dos cabezas lineales {hidden} → {horizon}\nlog λ (Poisson): exp → pronóstico puntual\nq90: softplus → cuantil 0,9\n{2 * (hidden * horizon + horizon):,} parámetros", "#e3f4e1"))

    fig, axis = plt.subplots(figsize=(8, 1.7 * len(blocks) + 0.8))
    axis.axis("off")
    height = 1.0 / len(blocks)
    for i, (text, color) in enumerate(blocks):
        y = 1 - (i + 1) * height + 0.15 * height
        axis.add_patch(FancyBboxPatch((0.08, y), 0.84, height * 0.7, boxstyle="round,pad=0.01", facecolor=color, edgecolor="#555"))
        axis.text(0.5, y + height * 0.35, text, ha="center", va="center", fontsize=9)
        if i < len(blocks) - 1:
            axis.annotate("", xy=(0.5, y - 0.12 * height), xytext=(0.5, y + 0.02 * height), arrowprops=dict(arrowstyle="->"))
    axis.set_title(f"{_label(arch)}: {info['n_parameters']:,} parámetros entrenables", fontsize=12)
    _save(fig, path)


# ---------------------------------------------------------------------------
# Negocio
# ---------------------------------------------------------------------------
def plot_fleet_by_day(daily: pd.DataFrame, config: dict, path) -> None:
    pivot = daily.pivot_table(index="fecha", columns="par", values="vehiculos_operacion", aggfunc="sum").fillna(0)
    drivers = daily.groupby("fecha")["conductores_turno"].sum()
    fig, axis = plt.subplots(figsize=(14, 5))
    bottom = np.zeros(len(pivot))
    cmap = plt.get_cmap("tab10")
    for i, pair in enumerate(pivot.columns):
        origin, destination = pair.split("-")
        label = route_name(f"{origin}->{destination}", config).replace(" → ", " ↔ ")
        axis.bar(pivot.index, pivot[pair], bottom=bottom, color=cmap(i), label=label)
        bottom += pivot[pair].to_numpy()
    axis.set_ylabel("Vehículos en operación")
    twin = axis.twinx()
    twin.plot(drivers.index, drivers.to_numpy(), color="black", marker="o", markersize=3, label="Conductores en turno")
    twin.set_ylabel("Conductores en turno")
    axis.set_title("Flota y conductores requeridos por día, 1-30 de diciembre de 2025 (plan con P90)")
    handles, labels = axis.get_legend_handles_labels()
    h2, l2 = twin.get_legend_handles_labels()
    axis.legend(handles + h2, labels + l2, fontsize=7, ncol=4, loc="upper left")
    axis.grid(axis="y", alpha=0.25)
    _save(fig, path)


def plot_sensitivity(demand: pd.DataFrame, parameters: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    labels = [f"{v:+.0%}" for v in demand["variacion_demanda"]]
    axes[0].bar(labels, demand["flota"], color="#2b6cb0")
    for i, value in enumerate(demand["flota"]):
        axes[0].text(i, value, f"{value}", ha="center", va="bottom")
    axes[0].set_title("Flota total si la demanda real difiere del pronóstico")
    axes[0].set_ylabel("Vehículos (con reserva)")
    axes[0].grid(axis="y", alpha=0.25)

    pivot = parameters.pivot(index="parametro", columns="cambio", values="delta_flota")
    pivot["rango"] = pivot.abs().max(axis=1)
    pivot = pivot.sort_values("rango")
    y = np.arange(len(pivot))
    low, high = sorted(c for c in pivot.columns if c != "rango")
    axes[1].barh(y, pivot[low], color="#c0392b", label=f"Parámetro {low:+.0%}")
    axes[1].barh(y, pivot[high], color="#2b6cb0", label=f"Parámetro {high:+.0%}")
    axes[1].set_yticks(y, pivot.index)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Cambio en la flota total (vehículos)")
    axes[1].set_title(f"Sensibilidad a cada parámetro (base: {int(parameters['flota_base'].iloc[0])} vehículos)")
    axes[1].legend()
    axes[1].grid(axis="x", alpha=0.25)
    _save(fig, path)


def plot_forecast_value(curve: pd.DataFrame, chosen_ratio: float, path) -> None:
    fig, axis = plt.subplots(figsize=(10, 4.8))
    for option, group in curve.groupby("opcion"):
        dashed = "P90" not in option
        axis.plot(group["razon_costo"], group["costo_en_vehiculos_dia"], marker="o", linestyle="--" if dashed else "-", label=option)
    axis.axvline(chosen_ratio, color="black", linestyle=":", label=f"Razón de config.json ({chosen_ratio:.3f})")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Costo de un pasajero sin atender / costo de un vehículo-día sobrante")
    axis.set_ylabel("Costo total en vehículos-día equivalentes")
    axis.set_title("Valor del pronóstico en prueba: ¿dimensionar con el puntual o con el P90?")
    axis.grid(alpha=0.25, which="both")
    axis.legend(fontsize=8)
    _save(fig, path)


def generate_figures(config: dict, mode: str = "full") -> None:
    """Regenera todas las figuras desde los archivos de resultados."""
    from .business import select_models
    from .features import load_processed
    from .forecast import load_histories, saved_parameters
    from .hypotheses import decompose

    results = resolve_path(config["results_dir"])
    figures = resolve_path(config["figures_dir"])
    if mode == "demo":
        results, figures = results / "demo", figures / "demo"
    figures.mkdir(parents=True, exist_ok=True)

    daily = load_processed(config)
    metrics = pd.read_csv(results / "metrics_global.csv")
    models = select_models(metrics)
    forecasts = pd.read_csv(results / "forecasts.csv", parse_dates=["fecha", "origin"])

    if mode != "demo":
        plot_series(daily, config, figures / "series_rutas.png")
        route = config.get("figuras", {}).get("ruta_descomposicion", sorted(daily["route_id"].unique())[0])
        plot_decomposition(decompose(daily, route), route, config, figures / "descomposicion.png")
        hypotheses_path = resolve_path(config["results_dir"]) / "hipotesis.csv"
        if hypotheses_path.exists():
            plot_hypotheses(pd.read_csv(hypotheses_path), figures / "hipotesis.png")

    plot_model_comparison(metrics, figures / "comparacion_modelos.png")
    plot_horizon(pd.read_csv(results / "metrics_por_horizonte.csv"), figures / "error_por_horizonte.png")
    if models["mejor_red"]:
        plot_forecast_vs_real(forecasts, models, config, figures / "pronostico_vs_real.png")
        plot_coverage_by_route(pd.read_csv(results / "metrics_por_ruta.csv"), models, config, figures / "cobertura_p90_por_ruta.png")
    per_seed = results / "metrics_cada_semilla.csv"
    if per_seed.exists():
        plot_seed_boxes(pd.read_csv(per_seed), figures / "cajas_semillas.png")

    if mode != "demo":
        search_dir = results / "busqueda"
        if search_dir.exists():
            plot_search(search_dir, figures / "busqueda_hiperparametros.png")
        histories = {arch: load_histories(config, arch) for arch in ("mlp", "lstm")}
        plot_learning_curves(histories, figures / "curvas_aprendizaje.png")
        for arch, info in saved_parameters(config).items():
            plot_architecture(arch, info, int(config["horizon"]), figures / f"arquitectura_{arch}.png")

    if (results / "dimensionamiento_diario.csv").exists():
        plot_fleet_by_day(pd.read_csv(results / "dimensionamiento_diario.csv", parse_dates=["fecha"]), config, figures / "flota_conductores_por_dia.png")
        plot_sensitivity(
            pd.read_csv(results / "sensibilidad_demanda.csv"),
            pd.read_csv(results / "sensibilidad_parametros.csv"),
            figures / "sensibilidad_flota.png",
        )
    if (results / "valor_pronostico_costos.csv").exists():
        costs = config["operacion"]["costos"]
        ratio = float(costs["pasajero_no_atendido"]) / float(costs["vehiculo_dia_sobrante"])
        plot_forecast_value(pd.read_csv(results / "valor_pronostico_costos.csv"), ratio, figures / "valor_pronostico.png")


__all__ = ["generate_figures", "json"]

"""Perfilado y análisis descriptivo del módulo 1."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_analysis import load_config, resolve_path


def load_daily(config: dict, path: str | Path | None = None) -> pd.DataFrame:
    """Carga la serie diaria cruda y normaliza tipos."""
    daily_path = (
        Path(path)
        if path is not None
        else resolve_path(config["raw_data_dir"]) / "daily_raw.csv"
    )
    if not daily_path.exists():
        raise FileNotFoundError(
            f"No existe {daily_path}. Ejecuta primero run_download.py."
        )

    frame = pd.read_csv(daily_path)
    required = {
        "fecha_despacho",
        "municipio_origen_ruta",
        "municipio_destino_ruta",
        "pasajeros",
        "despachos",
        "registros",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas: {sorted(missing)}")

    frame["fecha_despacho"] = pd.to_datetime(
        frame["fecha_despacho"],
        errors="coerce",
    )
    for column in ("pasajeros", "despachos", "registros"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in ("municipio_origen_ruta", "municipio_destino_ruta"):
        frame[column] = (
            frame[column]
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
            .str.zfill(5)
        )

    frame["route_id"] = (
        frame["municipio_origen_ruta"]
        + "->"
        + frame["municipio_destino_ruta"]
    )
    return frame


def quality_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Resume problemas de calidad y cobertura del archivo crudo."""
    dates = frame["fecha_despacho"]
    metrics = {
        "registros": len(frame),
        "rutas": frame["route_id"].nunique(),
        "fecha_min": dates.min(),
        "fecha_max": dates.max(),
        "fechas_nulas": int(dates.isna().sum()),
        "fechas_posteriores_2030": int(
            (dates > pd.Timestamp("2030-01-01")).sum()
        ),
        "pasajeros_nulos": int(frame["pasajeros"].isna().sum()),
        "despachos_nulos": int(frame["despachos"].isna().sum()),
        "pasajeros_negativos": int((frame["pasajeros"] < 0).sum()),
        "despachos_negativos": int((frame["despachos"] < 0).sum()),
        "pasajeros_cero": int((frame["pasajeros"] == 0).sum()),
        "despachos_cero": int((frame["despachos"] == 0).sum()),
        "duplicados_clave": int(
            frame.duplicated(
                subset=[
                    "fecha_despacho",
                    "municipio_origen_ruta",
                    "municipio_destino_ruta",
                ]
            ).sum()
        ),
        "pasajeros_por_despacho_max": float(
            (frame["pasajeros"] / frame["despachos"].replace(0, np.nan)).max()
        ),
    }
    return pd.DataFrame(
        [{"metrica": key, "valor": value} for key, value in metrics.items()]
    )


def route_summary(
    frame: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Resumen por ruta, incluyendo cobertura sobre el calendario completo."""
    expected_days = (end - start).days + 1
    rows = []

    for route_id, group in frame.groupby("route_id", sort=True):
        observed = group.dropna(subset=["fecha_despacho"]).copy()
        observed_days = observed["fecha_despacho"].nunique()
        passengers = observed["pasajeros"].dropna()
        dispatches = observed["despachos"].dropna()
        rows.append(
            {
                "route_id": route_id,
                "fecha_min": observed["fecha_despacho"].min(),
                "fecha_max": observed["fecha_despacho"].max(),
                "dias_esperados": expected_days,
                "dias_observados": int(observed_days),
                "dias_faltantes": int(expected_days - observed_days),
                "cobertura": observed_days / expected_days,
                "registros": int(len(observed)),
                "pasajeros_total": float(passengers.sum()),
                "pasajeros_medio": float(passengers.mean()),
                "pasajeros_mediana": float(passengers.median()),
                "pasajeros_std": float(passengers.std()),
                "pasajeros_p90": float(passengers.quantile(0.90)),
                "pasajeros_max": float(passengers.max()),
                "dias_pasajeros_cero": int((passengers == 0).sum()),
                "proporcion_ceros": float((passengers == 0).mean()),
                "despachos_medio": float(dispatches.mean()),
                "pasajeros_por_despacho": float(
                    passengers.sum() / dispatches.sum()
                )
                if dispatches.sum() > 0
                else np.nan,
            }
        )

    return pd.DataFrame(rows).sort_values("route_id").reset_index(drop=True)


def monthly_coverage(
    frame: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Días observados por ruta y mes, para detectar huecos de reporte."""
    observed = frame.dropna(subset=["fecha_despacho"]).copy()
    observed["mes"] = observed["fecha_despacho"].dt.to_period("M").astype(str)
    counts = (
        observed.groupby(["route_id", "mes"])["fecha_despacho"]
        .nunique()
        .reset_index(name="dias_observados")
    )

    calendar = pd.DataFrame(
        {"mes": pd.period_range(start, end, freq="M").astype(str)}
    )
    calendar["dias_del_mes"] = pd.PeriodIndex(
        calendar["mes"], freq="M"
    ).days_in_month

    rows = []
    for route_id in sorted(observed["route_id"].unique()):
        route_counts = counts[counts["route_id"] == route_id]
        merged = calendar.merge(
            route_counts,
            on="mes",
            how="left",
        )
        merged["route_id"] = route_id
        merged["dias_observados"] = merged["dias_observados"].fillna(0)
        merged["cobertura"] = (
            merged["dias_observados"] / merged["dias_del_mes"]
        )
        rows.append(merged)

    return pd.concat(rows, ignore_index=True)


def plot_route_series(
    frame: pd.DataFrame,
    output_path: str | Path,
    rolling: int = 7,
) -> None:
    """Dibuja la serie diaria y su media móvil para cada ruta."""
    routes = sorted(frame["route_id"].unique())
    ncols = 3
    nrows = int(np.ceil(len(routes) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(16, 3.2 * nrows),
        sharex=True,
    )
    axes = np.atleast_1d(axes).ravel()

    for axis, route_id in zip(axes, routes):
        group = (
            frame[frame["route_id"] == route_id]
            .sort_values("fecha_despacho")
            .copy()
        )
        # Se corta la línea cuando hay un hueco temporal (por ejemplo, 2024).
        group["segmento"] = (
            group["fecha_despacho"].diff().dt.days.fillna(0) > 1
        ).cumsum()

        for index, segment in group.groupby("segmento"):
            axis.plot(
                segment["fecha_despacho"],
                segment["pasajeros"],
                color="tab:blue",
                linewidth=0.8,
                alpha=0.45,
                label="diario" if index == 0 else None,
            )
            axis.plot(
                segment["fecha_despacho"],
                segment["pasajeros"].rolling(rolling, min_periods=1).mean(),
                color="tab:orange",
                linewidth=1.6,
                label=f"media móvil {rolling}d" if index == 0 else None,
            )
        axis.set_title(route_id, fontsize=10)
        axis.grid(alpha=0.25)
        axis.tick_params(axis="both", labelsize=7)

    for axis in axes[len(routes):]:
        axis.set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.suptitle("Demanda diaria de pasajeros por ruta", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_distribution(
    frame: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Distribución de pasajeros diarios por ruta."""
    routes = sorted(frame["route_id"].unique())
    data = [
        frame.loc[frame["route_id"] == route_id, "pasajeros"].dropna()
        for route_id in routes
    ]
    fig, axis = plt.subplots(figsize=(14, 5))
    axis.boxplot(data, tick_labels=routes, showfliers=False)
    axis.set_ylabel("Pasajeros por día")
    axis.set_title("Distribución de la demanda diaria por ruta")
    axis.tick_params(axis="x", rotation=70, labelsize=8)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_weekday_profile(
    frame: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Perfil medio por día de la semana y ruta."""
    data = frame.dropna(subset=["fecha_despacho"]).copy()
    data["dia_semana"] = data["fecha_despacho"].dt.day_of_week
    profile = (
        data.groupby(["route_id", "dia_semana"])["pasajeros"]
        .mean()
        .unstack()
        .reindex(columns=range(7))
    )
    profile.columns = [
        "lun",
        "mar",
        "mié",
        "jue",
        "vie",
        "sáb",
        "dom",
    ]

    fig, axis = plt.subplots(figsize=(14, 6))
    for route_id, row in profile.iterrows():
        axis.plot(row.index, row.values, marker="o", linewidth=1.2, label=route_id)
    axis.set_ylabel("Pasajeros medios")
    axis.set_title("Perfil semanal de demanda por ruta")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_coverage_heatmap(
    coverage: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Mapa de calor de cobertura mensual por ruta."""
    pivot = coverage.pivot(
        index="route_id",
        columns="mes",
        values="cobertura",
    )
    fig, axis = plt.subplots(figsize=(16, 5))
    image = axis.imshow(pivot.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    axis.set_yticks(range(len(pivot.index)))
    axis.set_yticklabels(pivot.index, fontsize=8)
    axis.set_xticks(range(len(pivot.columns)))
    axis.set_xticklabels(pivot.columns, rotation=70, fontsize=7)
    axis.set_title("Cobertura mensual: días observados / días del mes")
    fig.colorbar(image, ax=axis, label="Cobertura")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

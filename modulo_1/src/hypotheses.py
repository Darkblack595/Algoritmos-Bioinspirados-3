"""Contraste de las hipótesis sobre los determinantes de la demanda.

Para comparar rutas de tamaños distintos se usa un índice de demanda: pasajeros
del día divididos por la media de la misma ruta en el mismo año. Las pruebas son
no paramétricas (Mann-Whitney y Kruskal-Wallis) porque la demanda diaria es
asimétrica y tiene colas pesadas. Se usan solo días observados.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dateutil.easter import easter
from scipy import stats

ALPHA = 0.05


def demand_index(daily: pd.DataFrame) -> pd.DataFrame:
    data = daily[daily["observado"]].copy()
    data["anio"] = data["fecha"].dt.year
    data["indice"] = data["pasajeros"] / data.groupby(["route_id", "anio"])["pasajeros"].transform("mean")
    data["sale_de_bogota"] = data["route_id"].str.startswith("11001->")
    return data


def _compare(group_a: pd.Series, group_b: pd.Series, alternative: str = "greater") -> tuple[float, float, float]:
    statistic = stats.mannwhitneyu(group_a, group_b, alternative=alternative)
    return float(group_a.mean()), float(group_b.mean()), float(statistic.pvalue)


def _holy_week(dates: pd.Series) -> pd.Series:
    flags = pd.Series(False, index=dates.index)
    for year in dates.dt.year.unique():
        sunday = pd.Timestamp(easter(int(year)))
        flags |= dates.between(sunday - pd.Timedelta(days=7), sunday)
    return flags


def _weeks_before_holy_week(dates: pd.Series) -> pd.Series:
    flags = pd.Series(False, index=dates.index)
    for year in dates.dt.year.unique():
        sunday = pd.Timestamp(easter(int(year)))
        flags |= dates.between(sunday - pd.Timedelta(days=21), sunday - pd.Timedelta(days=8))
    return flags


def _bridge_days(data: pd.DataFrame) -> pd.Series:
    """Viernes a lunes de los fines de semana con lunes festivo (puente)."""
    holidays = set(data.loc[data["festivo"] & (data["dia_semana"] == 0), "fecha"])
    flags = pd.Series(False, index=data.index)
    for monday in holidays:
        flags |= data["fecha"].between(monday - pd.Timedelta(days=3), monday)
    return flags


def test_hypotheses(daily: pd.DataFrame) -> pd.DataFrame:
    data = demand_index(daily)
    rows = []

    def add(code, hypothesis, metric, value_a, value_b, p_value, note=""):
        rows.append(
            {
                "codigo": code,
                "hipotesis": hypothesis,
                "medida": metric,
                "grupo_a": round(value_a, 3),
                "grupo_b": round(value_b, 3),
                "p_valor": p_value,
                "resultado": "Confirmada" if p_value < ALPHA else "No confirmada",
                "nota": note,
            }
        )

    # H1. Día de la semana.
    groups = [g["indice"].to_numpy() for _, g in data.groupby("dia_semana")]
    kruskal = stats.kruskal(*groups)
    weekday_mean = data.groupby("dia_semana")["indice"].mean()
    peak_day = int(weekday_mean.idxmax())
    low_day = int(weekday_mean.idxmin())
    names = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
    add(
        "H1",
        "La demanda cambia según el día de la semana",
        f"Índice medio del día más alto ({names[peak_day]}) vs. el más bajo ({names[low_day]}); Kruskal-Wallis",
        float(weekday_mean.max()),
        float(weekday_mean.min()),
        float(kruskal.pvalue),
    )

    # H2. Puentes festivos: salida de Bogotá el viernes, regreso el lunes.
    bridge = _bridge_days(data)
    weekend = data["dia_semana"].isin([0, 4, 5, 6]) & ~bridge
    friday_out = data["sale_de_bogota"] & (data["dia_semana"] == 4)
    a, b, p = _compare(data.loc[bridge & friday_out, "indice"], data.loc[weekend & friday_out, "indice"])
    add("H2a", "En los puentes sube la salida de Bogotá el viernes", "Índice viernes de puente vs. viernes normal (salida de Bogotá)", a, b, p)
    monday_in = ~data["sale_de_bogota"] & (data["dia_semana"] == 0)
    a, b, p = _compare(data.loc[bridge & monday_in, "indice"], data.loc[weekend & monday_in, "indice"])
    add("H2b", "En los puentes sube el regreso a Bogotá el lunes festivo", "Índice lunes festivo vs. lunes normal (llegada a Bogotá)", a, b, p)

    # H3. Vacaciones escolares de mitad de año (calendario A: mediados de junio a mediados de julio).
    mid_year = ((data["mes"] == 6) & (data["dia_mes"] >= 15)) | ((data["mes"] == 7) & (data["dia_mes"] <= 15))
    control = data["mes"].isin([5, 8]) & ~data["festivo"]
    a, b, p = _compare(data.loc[mid_year, "indice"], data.loc[control, "indice"])
    add("H3", "Las vacaciones escolares de mitad de año aumentan la demanda", "Índice 15-jun a 15-jul vs. mayo y agosto", a, b, p)

    # H4. Semana Santa.
    holy = _holy_week(data["fecha"])
    before = _weeks_before_holy_week(data["fecha"])
    a, b, p = _compare(data.loc[holy, "indice"], data.loc[before, "indice"])
    add("H4", "La Semana Santa aumenta la demanda", "Índice en Semana Santa vs. las dos semanas anteriores", a, b, p)

    # H5. Fin de año.
    year_end = ((data["mes"] == 12) & (data["dia_mes"] >= 15)) | ((data["mes"] == 1) & (data["dia_mes"] <= 15))
    november = data["mes"] == 11
    a, b, p = _compare(data.loc[year_end, "indice"], data.loc[november, "indice"])
    add(
        "H5",
        "La temporada de fin de año aumenta la demanda",
        "Índice 15-dic a 15-ene vs. noviembre",
        a,
        b,
        p,
        "Solo con 2022-2023 y enero de 2025: diciembre de 2025 está excluido.",
    )

    # H6. Recuperación posterior a la pandemia: demanda total mensual año contra año.
    observed = daily[daily["observado"]].copy()
    observed["anio"] = observed["fecha"].dt.year
    observed["mes"] = observed["fecha"].dt.month
    monthly = observed.groupby(["route_id", "anio", "mes"])["pasajeros"].mean().unstack("anio")
    if {2022, 2023}.issubset(monthly.columns):
        pairs = monthly[[2022, 2023]].dropna()
        growth = (pairs[2023] / pairs[2022] - 1).mean()
        wilcoxon = stats.wilcoxon(pairs[2023], pairs[2022], alternative="greater")
        add(
            "H6",
            "La demanda siguió recuperándose después de la pandemia (2023 > 2022)",
            "Media diaria por ruta y mes: 2023 vs. 2022 (Wilcoxon pareado)",
            float(pairs[2023].mean()),
            float(pairs[2022].mean()),
            float(wilcoxon.pvalue),
            f"Crecimiento medio año contra año: {growth:+.1%}",
        )
    if {2023, 2025}.issubset(monthly.columns):
        pairs = monthly[[2023, 2025]].dropna()
        growth = (pairs[2025] / pairs[2023] - 1).mean()
        wilcoxon = stats.wilcoxon(pairs[2025], pairs[2023], alternative="two-sided")
        add(
            "H6b",
            "El nivel de 2025 es distinto al de 2023",
            "Media diaria por ruta y mes: 2025 vs. 2023 (Wilcoxon pareado, dos colas)",
            float(pairs[2025].mean()),
            float(pairs[2023].mean()),
            float(wilcoxon.pvalue),
            f"Cambio medio: {growth:+.1%}. Explica por qué los modelos entrenados en 2022-2023 tienen sesgo en 2025.",
        )

    return pd.DataFrame(rows)


def decompose(daily: pd.DataFrame, route_id: str, harmonics: int = 6) -> pd.DataFrame:
    """Tendencia, estacionalidad semanal y anual de una ruta en 2022-2023.

    Con solo dos años contiguos, MSTL no puede estimar un periodo de 365 días
    (exige que el periodo sea menor que la mitad de la serie). Por eso:

    1. STL robusta con periodo 7 (Cleveland et al., 1990) da la estacionalidad semanal.
    2. La serie desestacionalizada se ajusta por mínimos cuadrados a una tendencia
       lineal más ``harmonics`` pares seno/coseno de periodo 365.25 días
       (regresión armónica); los términos armónicos son la estacionalidad anual.
    """
    from statsmodels.tsa.seasonal import STL

    series = (
        daily[(daily["route_id"] == route_id) & (daily["fecha"] <= "2023-12-31")]
        .set_index("fecha")["pasajeros"]
        .asfreq("D")
        .interpolate(limit_direction="both")
    )
    weekly = STL(series, period=7, robust=True).fit()
    adjusted = series - weekly.seasonal
    t = np.arange(len(series), dtype=float)
    doy = series.index.day_of_year.to_numpy(dtype=float)
    columns = [np.ones_like(t), t]
    for k in range(1, harmonics + 1):
        columns += [np.sin(2 * np.pi * k * doy / 365.25), np.cos(2 * np.pi * k * doy / 365.25)]
    design = np.column_stack(columns)
    coef, *_ = np.linalg.lstsq(design, adjusted.to_numpy(), rcond=None)
    trend = design[:, :2] @ coef[:2]
    annual = design[:, 2:] @ coef[2:]
    return pd.DataFrame(
        {
            "fecha": series.index,
            "observado": series.to_numpy(),
            "tendencia": trend,
            "estacional_semanal": weekly.seasonal.to_numpy(),
            "estacional_anual": annual,
            "residuo": series.to_numpy() - trend - weekly.seasonal.to_numpy() - annual,
        }
    )


def seasonal_strength(daily: pd.DataFrame) -> pd.DataFrame:
    """Fuerza de la tendencia y de cada estacionalidad por ruta (Wang, Smith y Hyndman, 2006)."""
    rows = []
    for route_id in sorted(daily["route_id"].unique()):
        try:
            parts = decompose(daily, route_id)
        except Exception as error:  # noqa: BLE001
            rows.append({"route_id": route_id, "error": str(error)})
            continue
        resid = parts["residuo"].var()
        rows.append(
            {
                "route_id": route_id,
                "fuerza_tendencia": max(0.0, 1 - resid / (parts["tendencia"] + parts["residuo"]).var()),
                "fuerza_semanal": max(0.0, 1 - resid / (parts["estacional_semanal"] + parts["residuo"]).var()),
                "fuerza_anual": max(0.0, 1 - resid / (parts["estacional_anual"] + parts["residuo"]).var()),
                "cambio_tendencia_2022_2023": float(
                    parts.loc[parts["fecha"].dt.year == 2023, "tendencia"].mean()
                    / parts.loc[parts["fecha"].dt.year == 2022, "tendencia"].mean()
                    - 1
                ),
            }
        )
    return pd.DataFrame(rows)


__all__ = ["test_hypotheses", "decompose", "seasonal_strength", "demand_index", "np"]

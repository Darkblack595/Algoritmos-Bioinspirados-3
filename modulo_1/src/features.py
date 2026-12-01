"""Ingeniería de características y ventanas de evaluación del módulo 1.

El pronóstico es directo: con la historia disponible hasta un día de origen se
predicen los siguientes ``horizon`` días. Las características combinan rezagos,
estadísticos móviles y calendario.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data_analysis import resolve_path


LAGS = (1, 2, 3, 7, 14, 28)
ROLLINGS = (7, 14, 28)

STATIC_NAMES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "lag_14",
    "lag_28",
    "mean_7",
    "mean_14",
    "mean_28",
    "std_28",
    "desp_lag_1",
    "desp_mean_7",
    "origin_doy_sin",
    "origin_doy_cos",
    "target_mid_doy_sin",
    "target_mid_doy_cos",
    "target_holiday_frac",
    "target_high_frac",
    "target_weekend_frac",
    "log_scale",
]


def load_processed(config: dict) -> pd.DataFrame:
    """Carga la serie diaria procesada."""
    path = resolve_path(config["processed_data_dir"]) / "daily_series.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Ejecuta primero run_preprocessing.py."
        )
    frame = pd.read_csv(path, parse_dates=["fecha"])
    for column in ("observado", "es_fin_semana", "festivo", "es_puente", "temporada_alta"):
        frame[column] = frame[column].astype(bool)
    for column in ("pasajeros", "despachos", "registros"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    return frame


def build_windows(config: dict) -> list[dict]:
    """Ventanas de origen rodante de ``horizon`` días.

    La primera ventana empieza el primer día de validación y la última termina a
    más tardar el último día de prueba.
    """
    split = config["split"]
    horizon = int(config["horizon"])
    step = int(config["evaluation"]["step_days"])

    eval_start = pd.Timestamp(split["validation_start"])
    eval_end = pd.Timestamp(split["test_end"])

    windows = []
    origin = eval_start - pd.Timedelta(days=1)
    while origin + pd.Timedelta(days=horizon) <= eval_end:
        dates = pd.date_range(
            origin + pd.Timedelta(days=1),
            periods=horizon,
            freq="D",
        )
        windows.append(
            {
                "origin": origin,
                "dates": dates,
                "split": window_split(dates, config),
            }
        )
        origin += pd.Timedelta(days=step)
    return windows


def window_split(dates: pd.DatetimeIndex, config: dict) -> str:
    """Etiqueta una ventana como validación, prueba o mixta."""
    split = config["split"]
    val_start = pd.Timestamp(split["validation_start"])
    val_end = pd.Timestamp(split["validation_end"])
    test_start = pd.Timestamp(split["test_start"])
    test_end = pd.Timestamp(split["test_end"])

    if dates.min() >= val_start and dates.max() <= val_end:
        return "validation"
    if dates.min() >= test_start and dates.max() <= test_end:
        return "test"
    return "mixed"


def training_scale(frame: pd.DataFrame) -> tuple[float, float]:
    """Escala de pasajeros y despachos con el periodo de entrenamiento."""
    train = frame[frame["split"] == "train"]
    passengers = train.loc[train["observado"], "pasajeros"]
    dispatches = train.loc[train["observado"], "despachos"]
    scale = float(passengers.mean()) if len(passengers) else 1.0
    dscale = float(dispatches.mean()) if len(dispatches) else 1.0
    return max(scale, 1.0), max(dscale, 1.0)


def mase_denominator(frame: pd.DataFrame, period: int = 7) -> float:
    """Error absoluto medio del naive estacional en entrenamiento."""
    train = frame[frame["split"] == "train"].sort_values("fecha")
    values = train["pasajeros"].to_numpy(dtype=float)
    observed = train["observado"].to_numpy(dtype=bool)
    differences = []
    for index in range(period, len(values)):
        if observed[index] and observed[index - period]:
            differences.append(abs(values[index] - values[index - period]))
    return float(np.mean(differences)) if differences else 1.0


@dataclass
class RouteSeries:
    """Serie diaria completa de una ruta con acceso posicional."""

    route_id: str
    frame: pd.DataFrame
    scale: float
    dscale: float
    mase_denom: float
    y: np.ndarray = field(init=False)
    d: np.ndarray = field(init=False)
    observed: np.ndarray = field(init=False)
    festivo: np.ndarray = field(init=False)
    high: np.ndarray = field(init=False)
    weekend: np.ndarray = field(init=False)
    doy: np.ndarray = field(init=False)
    dates: pd.DatetimeIndex = field(init=False)

    def __post_init__(self) -> None:
        frame = self.frame.sort_values("fecha").reset_index(drop=True)
        self.frame = frame
        self.y = frame["pasajeros"].to_numpy(dtype=float)
        self.d = frame["despachos"].to_numpy(dtype=float)
        self.observed = frame["observado"].to_numpy(dtype=bool)
        self.festivo = frame["festivo"].to_numpy(dtype=bool)
        self.high = frame["temporada_alta"].to_numpy(dtype=bool)
        self.weekend = frame["es_fin_semana"].to_numpy(dtype=bool)
        self.doy = frame["fecha"].dt.day_of_year.to_numpy(dtype=float)
        self.dates = pd.DatetimeIndex(frame["fecha"])

    def reference_index(self, origin: pd.Timestamp) -> int:
        """Último día observado anterior o igual al origen."""
        valid = np.flatnonzero((self.dates <= origin) & self.observed)
        if len(valid) == 0:
            raise ValueError(f"Sin historia observada antes de {origin.date()}")
        return int(valid[-1])

    def sample(self, ref_idx: int, horizon: int, window: int) -> dict | None:
        """Construye una muestra directa a partir de un índice de referencia."""
        if ref_idx - window + 1 < 0 or ref_idx + horizon >= len(self.y):
            return None
        past_slice = slice(ref_idx - window + 1, ref_idx + 1)
        target_slice = slice(ref_idx + 1, ref_idx + 1 + horizon)

        past_y = self.y[past_slice]
        past_d = self.d[past_slice]
        past_obs = self.observed[past_slice]

        target_y = self.y[target_slice]
        target_obs = self.observed[target_slice]
        target_dates = self.dates[target_slice]

        past_y_scaled = past_y / self.scale
        past_d_scaled = past_d / self.dscale

        if len(past_y) < window:
            return None

        lags = {
            f"lag_{lag}": past_y[-lag] / self.scale if lag <= len(past_y) else np.nan
            for lag in LAGS
        }
        means = {
            f"mean_{w}": float(np.mean(past_y[-w:])) / self.scale
            for w in ROLLINGS
        }
        std_28 = float(np.std(past_y[-28:])) / self.scale
        desp_lag = past_d[-1] / self.dscale
        desp_mean = float(np.mean(past_d[-7:])) / self.dscale

        origin_doy = self.doy[ref_idx]
        mid_idx = ref_idx + 1 + horizon // 2
        mid_doy = self.doy[min(mid_idx, len(self.doy) - 1)]

        static = np.array(
            [
                lags["lag_1"],
                lags["lag_2"],
                lags["lag_3"],
                lags["lag_7"],
                lags["lag_14"],
                lags["lag_28"],
                means["mean_7"],
                means["mean_14"],
                means["mean_28"],
                std_28,
                desp_lag,
                desp_mean,
                np.sin(2 * np.pi * origin_doy / 365.25),
                np.cos(2 * np.pi * origin_doy / 365.25),
                np.sin(2 * np.pi * mid_doy / 365.25),
                np.cos(2 * np.pi * mid_doy / 365.25),
                float(np.mean(self.festivo[target_slice])),
                float(np.mean(self.high[target_slice])),
                float(np.mean(self.weekend[target_slice])),
                float(np.log(self.scale)) / 10.0,
            ],
            dtype=np.float64,
        )
        static = np.nan_to_num(static, nan=0.0, posinf=0.0, neginf=0.0)

        return {
            "past_y": past_y_scaled.astype(np.float32),
            "past_d": past_d_scaled.astype(np.float32),
            "past_observed": past_obs,
            "static": static.astype(np.float32),
            "target_y": target_y.astype(np.float32),
            "target_observed": target_obs,
            "target_dates": target_dates,
            "origin": self.dates[ref_idx],
        }

    def training_samples(
        self,
        reference: pd.Timestamp,
        horizon: int,
        window: int,
    ) -> list[dict]:
        """Muestras completas (pasado y futuro observados) hasta la referencia."""
        samples = []
        last = int(np.searchsorted(self.dates.values, np.datetime64(reference), side="right"))
        one_day = pd.Timedelta(days=1)
        for ref_idx in range(window - 1, last):
            past = self.observed[ref_idx - window + 1 : ref_idx + 1]
            future = self.observed[ref_idx + 1 : ref_idx + 1 + horizon]
            if len(past) < window or len(future) < horizon:
                continue
            if not past.all() or not future.all():
                continue
            # Se exige continuidad de calendario: así se descartan las muestras
            # que cruzan el hueco de 2024.
            if self.dates[ref_idx] - self.dates[ref_idx - window + 1] != (
                window - 1
            ) * one_day:
                continue
            if ref_idx + horizon >= len(self.dates):
                continue
            if self.dates[ref_idx + 1] - self.dates[ref_idx] != one_day:
                continue
            if self.dates[ref_idx + horizon] - self.dates[ref_idx + 1] != (
                horizon - 1
            ) * one_day:
                continue
            sample = self.sample(ref_idx, horizon, window)
            if sample is not None:
                samples.append(sample)
        return samples


def build_route_series(daily: pd.DataFrame, config: dict) -> dict[str, RouteSeries]:
    """Crea un ``RouteSeries`` por ruta."""
    result = {}
    for route_id, group in daily.groupby("route_id", sort=True):
        scale, dscale = training_scale(group)
        result[route_id] = RouteSeries(
            route_id=route_id,
            frame=group.copy(),
            scale=scale,
            dscale=dscale,
            mase_denom=mase_denominator(group),
        )
    return result

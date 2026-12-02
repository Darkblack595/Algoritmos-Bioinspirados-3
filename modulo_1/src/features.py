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


def static_size(horizon: int) -> int:
    """Número de variables estáticas de una muestra."""
    return len(STATIC_NAMES) + 7 + 2 * horizon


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
    return treat_anomalies(frame, config)


def treat_anomalies(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Detecta e imputa días anómalos con información solo del pasado.

    Un día observado es anómalo si sus pasajeros son menores que
    ``anomalias.umbral`` × la mediana de los ``anomalias.ventana`` días observados
    anteriores (por ejemplo, cero pasajeros con cientos de despachos, o un día
    reportado a medias). Se imputa con la media del mismo día de la semana en las
    4 semanas previas. Los días anómalos se marcan en ``anomalo`` y se excluyen
    de las métricas de evaluación; ``pasajeros_original`` conserva el dato.
    """
    params = config.get("anomalias", {"umbral": 0.25, "ventana": 28})
    data = frame.sort_values(["route_id", "fecha"]).copy()
    data["pasajeros_original"] = data["pasajeros"]
    data["anomalo"] = False
    if not params.get("activar", True):
        return data
    parts = []
    for _, group in data.groupby("route_id", sort=False):
        group = group.copy()
        observed = group["observado"].to_numpy()
        values = group["pasajeros"].to_numpy(dtype=float).copy()
        flags = np.zeros(len(group), dtype=bool)
        history: list[float] = []
        dates = group["fecha"].to_numpy()
        for i in range(len(group)):
            if not observed[i]:
                continue
            window = history[-int(params["ventana"]):]
            if len(window) >= 7 and values[i] < float(params["umbral"]) * float(np.median(window)):
                flags[i] = True
                same_day = [
                    values[j]
                    for j in range(i - 1, -1, -1)
                    if observed[j] and not flags[j]
                    and (dates[i] - dates[j]).astype("timedelta64[D]").astype(int) % 7 == 0
                    and (dates[i] - dates[j]).astype("timedelta64[D]").astype(int) <= 28
                ]
                values[i] = float(np.mean(same_day)) if same_day else float(np.median(window))
            history.append(values[i])
        group["pasajeros"] = values
        group["anomalo"] = flags
        parts.append(group)
    return pd.concat(parts).sort_values(["route_id", "fecha"]).reset_index(drop=True)


def build_windows(config: dict) -> list[dict]:
    """Ventanas de origen rodante de ``horizon`` días.

    Validación: el primer origen es el primer día con ``history_days`` días
    observados en 2025. Así ninguna ventana usa como rezago la historia de 2023
    (el año 2024 no tiene datos). Prueba: el primer origen es el día anterior al
    inicio de la prueba. En ambos casos las ventanas avanzan ``step_days`` y
    terminan a más tardar el último día de su partición.
    """
    split = config["split"]
    horizon = int(config["horizon"])
    step = int(config["evaluation"]["step_days"])
    history = int(config.get("history_days", 28))
    one_day = pd.Timedelta(days=1)

    blocks = [
        (
            pd.Timestamp(split["validation_start"]) + (history - 1) * one_day,
            pd.Timestamp(split["validation_end"]),
        ),
        (
            pd.Timestamp(split["test_start"]) - one_day,
            pd.Timestamp(split["test_end"]),
        ),
    ]

    windows = []
    for origin, block_end in blocks:
        while origin + pd.Timedelta(days=horizon) <= block_end:
            dates = pd.date_range(origin + one_day, periods=horizon, freq="D")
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
    anomalous: np.ndarray = field(init=False)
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
        self.anomalous = (
            frame["anomalo"].fillna(False).to_numpy(dtype=bool)
            if "anomalo" in frame
            else np.zeros(len(frame), dtype=bool)
        )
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
        # Calendario día a día del horizonte (conocido con anticipación) y día de la
        # semana del origen: permiten ubicar festivos, puentes y Semana Santa en el
        # día exacto, no solo como proporción de la ventana.
        weekday = np.zeros(7)
        weekday[int(self.dates[ref_idx].day_of_week)] = 1.0
        target_holiday = self.festivo[target_slice].astype(float)
        target_high = self.high[target_slice].astype(float)
        static = np.concatenate([static, weekday, target_holiday, target_high])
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
        """Muestras completas (pasado y futuro observados) disponibles en ``reference``.

        Una muestra solo es válida si **todo** su objetivo termina a más tardar en
        la fecha de referencia: en el momento de pronosticar no se conocen los
        valores posteriores al origen. (La versión anterior aceptaba muestras
        cuyo objetivo caía dentro de la ventana evaluada, lo que era una fuga de
        información.)
        """
        samples = []
        reference = pd.Timestamp(reference)
        one_day = pd.Timedelta(days=1)
        for ref_idx in range(window - 1, len(self.dates) - horizon):
            if self.dates[ref_idx + horizon] > reference:
                break
            past = self.observed[ref_idx - window + 1 : ref_idx + 1]
            future = self.observed[ref_idx + 1 : ref_idx + 1 + horizon]
            if len(past) < window or len(future) < horizon:
                continue
            if not past.all() or not future.all():
                continue
            # Continuidad de calendario: se descartan las muestras que cruzan el
            # hueco de 2024.
            if self.dates[ref_idx] - self.dates[ref_idx - window + 1] != (window - 1) * one_day:
                continue
            if self.dates[ref_idx + horizon] - self.dates[ref_idx] != horizon * one_day:
                continue
            sample = self.sample(ref_idx, horizon, window)
            if sample is not None:
                samples.append(sample)
        return samples

    def with_future(self, calendar: pd.DataFrame) -> "RouteSeries":
        """Copia de la serie extendida con días futuros sin observar.

        ``calendar`` debe tener las columnas del calendario procesado. Los días
        nuevos quedan con ``observado = False`` y pasajeros en cero; solo se usan
        sus variables de calendario, que se conocen con anticipación.
        """
        future = calendar[calendar["fecha"] > self.dates.max()].copy()
        future["route_id"] = self.route_id
        future["pasajeros"] = 0.0
        future["despachos"] = 0.0
        future["registros"] = 0.0
        future["observado"] = False
        future["anomalo"] = False
        future["pasajeros_original"] = 0.0
        future["split"] = "future"
        future["bloque"] = "future"
        frame = pd.concat([self.frame, future[self.frame.columns]], ignore_index=True)
        return RouteSeries(
            route_id=self.route_id,
            frame=frame,
            scale=self.scale,
            dscale=self.dscale,
            mase_denom=self.mase_denom,
        )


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

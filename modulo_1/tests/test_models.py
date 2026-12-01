import unittest

import numpy as np
import pandas as pd

from modulo_1.src.baselines import naive_weekly, naive_yearly
from modulo_1.src.evaluation import finalize_forecasts
from modulo_1.src.features import (
    RouteSeries,
    build_windows,
    mase_denominator,
    window_split,
)
from modulo_1.src.models_nn import MLPForecaster, RNNForecaster
from modulo_1.src.sizing import size_fleet


def make_frame(dates: pd.DatetimeIndex, values: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "route_id": "11001->76001",
            "fecha": dates,
            "pasajeros": values,
            "despachos": np.maximum(values / 10.0, 1.0),
            "registros": np.maximum(values / 10.0, 1.0),
            "observado": True,
            "split": "train",
            "bloque": "train",
            "dia_semana": dates.day_of_week,
            "dia_mes": dates.day,
            "mes": dates.month,
            "semana_iso": dates.isocalendar().week.astype(int),
            "es_fin_semana": dates.day_of_week >= 5,
            "festivo": False,
            "nombre_festivo": "",
            "es_puente": False,
            "temporada_alta": False,
        }
    )
    return frame


def make_series(dates: pd.DatetimeIndex, values: np.ndarray) -> RouteSeries:
    frame = make_frame(dates, values)
    return RouteSeries(
        route_id="11001->76001",
        frame=frame,
        scale=float(np.mean(values)),
        dscale=float(np.mean(values / 10.0)),
        mase_denom=mase_denominator(frame),
    )


class TestWindows(unittest.TestCase):
    def test_count_and_split(self):
        config = {
            "horizon": 30,
            "evaluation": {"step_days": 30},
            "split": {
                "validation_start": "2025-01-01",
                "validation_end": "2025-03-31",
                "test_start": "2025-04-01",
                "test_end": "2025-11-30",
            },
        }
        windows = build_windows(config)
        self.assertEqual(len(windows), 11)
        self.assertEqual(windows[0]["split"], "validation")
        self.assertEqual(windows[-1]["split"], "test")
        self.assertEqual(windows[0]["dates"][0], pd.Timestamp("2025-01-01"))
        self.assertEqual(windows[-1]["dates"][-1], pd.Timestamp("2025-11-26"))

    def test_mixed_window(self):
        config = {
            "split": {
                "validation_start": "2025-01-01",
                "validation_end": "2025-01-15",
                "test_start": "2025-01-16",
                "test_end": "2025-02-28",
            }
        }
        dates = pd.date_range("2025-01-10", periods=10)
        self.assertEqual(window_split(dates, config), "mixed")


class TestNaive(unittest.TestCase):
    def test_weekly_uses_same_weekday(self):
        dates = pd.date_range("2022-01-03", periods=28)
        values = np.arange(28, dtype=float) + 100
        series = make_series(dates, values)
        ref_idx = 20
        prediction = naive_weekly(series, ref_idx, 7)
        for step in range(1, 8):
            target = series.dates[ref_idx + step]
            candidates = np.flatnonzero(
                (series.dates.day_of_week == target.day_of_week)
                & (np.arange(len(series.dates)) <= ref_idx)
            )
            expected = series.y[candidates[-1]]
            self.assertAlmostEqual(prediction[step - 1], expected)

    def test_yearly_falls_back_when_missing(self):
        dates = pd.date_range("2022-01-01", "2022-12-31")
        values = np.arange(len(dates), dtype=float)
        series = make_series(dates, values)
        prediction = naive_yearly(series, len(dates) - 6, 5)
        self.assertEqual(len(prediction), 5)
        self.assertTrue(np.all(prediction >= 0))


class TestTrainingSamples(unittest.TestCase):
    def test_skips_samples_crossing_gap(self):
        first = pd.date_range("2022-01-01", "2022-03-31")
        second = pd.date_range("2022-06-01", "2022-08-31")
        dates = first.append(second)
        values = np.linspace(100, 200, len(dates))
        series = make_series(dates, values)

        samples = series.training_samples(
            reference=pd.Timestamp("2022-08-31"),
            horizon=30,
            window=10,
        )
        self.assertGreater(len(samples), 0)
        for sample in samples:
            target_dates = pd.DatetimeIndex(sample["target_dates"])
            gaps = np.diff(target_dates.values).astype("timedelta64[D]")
            self.assertTrue(np.all(gaps == np.timedelta64(1, "D")))


class TestNeuralShapes(unittest.TestCase):
    def test_mlp_outputs(self):
        model = MLPForecaster(input_dim=13, horizon=30, hidden=8)
        import torch

        seq_y = torch.zeros(4, 5)
        seq_d = torch.zeros(4, 5)
        static = torch.zeros(4, 3)
        log_rate, q90 = model(seq_y, seq_d, static)
        self.assertEqual(tuple(log_rate.shape), (4, 30))
        self.assertEqual(tuple(q90.shape), (4, 30))
        self.assertTrue(bool((q90 >= 0).all()))

    def test_rnn_outputs(self):
        model = RNNForecaster(static_dim=3, horizon=30, hidden=8, cell="gru")
        import torch

        seq_y = torch.zeros(4, 5)
        seq_d = torch.zeros(4, 5)
        static = torch.zeros(4, 3)
        log_rate, q90 = model(seq_y, seq_d, static)
        self.assertEqual(tuple(log_rate.shape), (4, 30))


class TestCalibration(unittest.TestCase):
    def test_validation_coverage_reaches_ninety(self):
        rows = []
        for split, origin in (("validation", "2025-01-31"), ("test", "2025-02-28")):
            for day in range(1, 31):
                rows.append(
                    {
                        "model": "naive_semanal",
                        "route_id": "11001->76001",
                        "origin": pd.Timestamp(origin),
                        "fecha": pd.Timestamp(origin) + pd.Timedelta(days=day),
                        "horizon": day,
                        "split": split,
                        "seed": -1,
                        "y_true": 100.0 + day,
                        "y_pred": 100.0,
                        "q90": np.nan,
                    }
                )
        raw = pd.DataFrame(rows)
        config = {"quantiles": [0.5, 0.9]}
        finalized = finalize_forecasts(raw, config)

        validation = finalized[finalized["split"] == "validation"]
        coverage = (validation["y_true"] <= validation["q90"]).mean()
        self.assertAlmostEqual(coverage, 0.9, places=2)


class TestSizing(unittest.TestCase):
    def test_fleet_math(self):
        config = {
            "sizing": {
                "vehicle_capacity": 40,
                "target_load_factor": 1.0,
                "trips_per_vehicle_per_day": 4,
                "reserve_fleet_fraction": 0.0,
                "drivers_per_vehicle": 1.0,
                "operating_days_per_week": 7,
                "driver_days_off_per_week": 0,
            }
        }
        forecasts = pd.DataFrame(
            {
                "route_id": ["r1", "r1"],
                "split": ["test", "test"],
                "origin": [pd.Timestamp("2025-04-30")] * 2,
                "fecha": [pd.Timestamp("2025-05-01"), pd.Timestamp("2025-05-02")],
                "q90": [160.0, 1600.0],
            }
        )
        sizing = size_fleet(forecasts, config)
        row = sizing.iloc[0]
        self.assertEqual(row["despachos_pico"], 40)
        self.assertEqual(row["vehiculos_pico"], 10)
        self.assertEqual(row["flota_con_reserva"], 10)
        self.assertEqual(row["conductores"], 10)


if __name__ == "__main__":
    unittest.main()

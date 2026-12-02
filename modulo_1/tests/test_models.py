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
from modulo_1.src.data_analysis import apply_override
from modulo_1.src.sizing import drivers_needed, size_forecast, size_pair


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
            "history_days": 28,
            "evaluation": {"step_days": 30},
            "split": {
                "validation_start": "2025-01-01",
                "validation_end": "2025-03-31",
                "test_start": "2025-04-01",
                "test_end": "2025-11-30",
            },
        }
        windows = build_windows(config)
        splits = [w["split"] for w in windows]
        self.assertEqual(splits.count("validation"), 2)
        self.assertEqual(splits.count("test"), 8)
        self.assertNotIn("mixed", splits)
        # El primer origen deja 28 días observados de 2025 como historia.
        self.assertEqual(windows[0]["origin"], pd.Timestamp("2025-01-28"))
        self.assertEqual(windows[2]["dates"][0], pd.Timestamp("2025-04-01"))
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


class TestNoLeakage(unittest.TestCase):
    def test_targets_end_before_reference(self):
        dates = pd.date_range("2022-01-01", "2022-12-31")
        series = make_series(dates, np.linspace(100, 300, len(dates)))
        reference = pd.Timestamp("2022-09-30")
        samples = series.training_samples(reference, horizon=30, window=28)
        self.assertGreater(len(samples), 0)
        last_target = max(pd.Timestamp(s["target_dates"][-1]) for s in samples)
        self.assertLessEqual(last_target, reference)
        self.assertEqual(last_target, reference)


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


def _operation(**changes):
    op = {
        "capacidad_vehiculo": 40,
        "ocupacion_objetivo": 1.0,
        "horas_operacion_dia": 20,
        "reserva_flota": 0.0,
        "ausentismo": 0.0,
        "rutas": {"11001-76001": {"duracion_viaje_h": 4.0, "alistamiento_h": 1.0}},
        "jornada": {"horas_semana_max": 42, "horas_dia_max": 9, "dias_trabajo_semana": 6},
    }
    op.update(changes)
    return op


class TestSizing(unittest.TestCase):
    def test_pair_shares_vehicles(self):
        # Ciclo = 2 * (4 + 1) = 10 h; 20 h de operación -> 2 vueltas por vehículo.
        daily = pd.DataFrame(
            {"fecha": [pd.Timestamp("2025-12-01")], "demanda_ida": [400.0], "demanda_regreso": [160.0]}
        )
        table = size_pair(daily, "11001-76001", _operation())
        row = table.iloc[0]
        self.assertEqual(row["despachos_ida"], 10)
        self.assertEqual(row["despachos_regreso"], 4)
        # El sentido más cargado manda: 10 despachos / 2 vueltas = 5 vehículos.
        self.assertEqual(row["vehiculos_operacion"], 5)
        # (10 + 4) despachos * 4 h = 56 horas de conducción.
        self.assertEqual(row["horas_conduccion"], 56)

    def test_drivers_respect_daily_and_weekly_limits(self):
        dates = pd.date_range("2025-12-01", periods=7)
        table = pd.DataFrame({"fecha": dates, "horas_conduccion": [90.0] * 7})
        # Semana: 630 h / 42 = 15; día: 90 / 9 * 7 / 6 = 11.67 -> manda la semana.
        self.assertEqual(drivers_needed(table, _operation()), 15)
        self.assertEqual(drivers_needed(table, _operation(ausentismo=0.25)), 20)

    def test_size_forecast_with_both_directions(self):
        rows = []
        for route_id, value in (("11001->76001", 400.0), ("76001->11001", 160.0)):
            rows.append({"route_id": route_id, "fecha": pd.Timestamp("2025-12-01"), "q90": value})
        _, summary = size_forecast(pd.DataFrame(rows), "q90", _operation(), {"divipola": {}})
        self.assertEqual(int(summary["flota_con_reserva"].iloc[0]), 5)


class TestAnomalies(unittest.TestCase):
    def test_zero_day_is_flagged_and_imputed(self):
        from modulo_1.src.features import treat_anomalies

        dates = pd.date_range("2025-01-01", periods=40)
        values = np.full(40, 1000.0)
        values[35] = 5.0
        frame = make_frame(dates, values)
        treated = treat_anomalies(frame, {"anomalias": {"umbral": 0.25, "ventana": 28}})
        self.assertTrue(bool(treated.loc[35, "anomalo"]))
        self.assertEqual(int(treated["anomalo"].sum()), 1)
        self.assertAlmostEqual(treated.loc[35, "pasajeros"], 1000.0)
        self.assertEqual(treated.loc[35, "pasajeros_original"], 5.0)


class TestOverrides(unittest.TestCase):
    def test_set_nested_value(self):
        config = {"neural": {"mlp": {"hidden": 64}}}
        apply_override(config, "neural.mlp.hidden=128")
        self.assertEqual(config["neural"]["mlp"]["hidden"], 128)

    def test_unknown_key_fails(self):
        with self.assertRaises(KeyError):
            apply_override({"neural": {}}, "neural.mlpp.hidden=3")


if __name__ == "__main__":
    unittest.main()

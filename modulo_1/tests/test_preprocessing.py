import unittest

import pandas as pd

from modulo_1.src.preprocessing import (
    assign_split,
    build_calendar,
    complete_series,
    filter_periods,
)


def base_config():
    return {
        "split": {
            "train_start": "2022-01-01",
            "train_end": "2023-12-31",
            "validation_start": "2025-01-01",
            "validation_end": "2025-03-31",
            "test_start": "2025-04-01",
            "test_end": "2025-11-30",
        },
        "excluded_periods": [["2024-01-01", "2024-12-31"]],
    }


class TestFilterPeriods(unittest.TestCase):
    def test_excludes_2024_and_aggregates_duplicates(self):
        frame = pd.DataFrame(
            {
                "fecha_despacho": pd.to_datetime(
                    ["2022-01-01", "2022-01-01", "2024-06-01"]
                ),
                "municipio_origen_ruta": ["11001", "11001", "11001"],
                "municipio_destino_ruta": ["76001", "76001", "76001"],
                "pasajeros": [10, 20, 30],
                "despachos": [1, 2, 3],
                "registros": [1, 2, 3],
            }
        )

        result = filter_periods(frame, base_config())

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["pasajeros"], 30)
        self.assertEqual(result.iloc[0]["route_id"], "11001->76001")


class TestCalendar(unittest.TestCase):
    def test_marks_colombian_holidays(self):
        calendar = build_calendar("2025-01-01", "2025-01-10")

        new_year = calendar[calendar["fecha"] == "2025-01-01"].iloc[0]
        self.assertTrue(bool(new_year["festivo"]))
        self.assertIn("Año Nuevo", new_year["nombre_festivo"])


class TestAssignSplit(unittest.TestCase):
    def test_boundaries(self):
        dates = pd.Series(
            pd.to_datetime(
                [
                    "2023-12-31",
                    "2025-01-01",
                    "2025-03-31",
                    "2025-04-01",
                    "2025-11-30",
                ]
            )
        )

        split = assign_split(dates, base_config())

        self.assertEqual(
            split.tolist(),
            ["train", "validation", "validation", "test", "test"],
        )


class TestCompleteSeries(unittest.TestCase):
    def test_fills_missing_dates(self):
        frame = pd.DataFrame(
            {
                "fecha": pd.to_datetime(["2022-01-01", "2022-01-03"]),
                "municipio_origen_ruta": ["11001", "11001"],
                "municipio_destino_ruta": ["76001", "76001"],
                "pasajeros": [10, 30],
                "despachos": [1, 3],
                "registros": [1, 3],
                "route_id": ["11001->76001", "11001->76001"],
            }
        )
        calendar = build_calendar("2022-01-01", "2022-01-03")

        result = complete_series(frame, calendar, base_config())

        self.assertEqual(len(result), 3)
        missing = result[result["fecha"] == "2022-01-02"].iloc[0]
        self.assertFalse(bool(missing["observado"]))
        self.assertEqual(missing["pasajeros"], 0)


if __name__ == "__main__":
    unittest.main()

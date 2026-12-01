import unittest

import pandas as pd

from modulo_1.src.data_acquisition import _year_chunks, select_routes
from modulo_1.src.eda import quality_report, route_summary


class TestRouteSelection(unittest.TestCase):
    def test_includes_reverse_and_avoids_duplicates(self):
        candidates = pd.DataFrame(
            [
                {
                    "municipio_origen_ruta": "76001",
                    "municipio_destino_ruta": "11001",
                    "pasajeros": 100,
                    "despachos": 10,
                    "registros": 10,
                },
                {
                    "municipio_origen_ruta": "11001",
                    "municipio_destino_ruta": "76001",
                    "pasajeros": 90,
                    "despachos": 9,
                    "registros": 9,
                },
            ]
        )

        routes = select_routes(candidates, max_routes=2, include_reverse=True)

        self.assertEqual(
            routes["route_id"].tolist(),
            ["76001->11001", "11001->76001"],
        )
        self.assertEqual(routes.iloc[0]["reference_passengers"], 100)
        self.assertEqual(routes.iloc[1]["reference_passengers"], 90)

    def test_reverse_without_reference_gets_missing_values(self):
        candidates = pd.DataFrame(
            [
                {
                    "municipio_origen_ruta": "76001",
                    "municipio_destino_ruta": "11001",
                    "pasajeros": 100,
                    "despachos": 10,
                    "registros": 10,
                }
            ]
        )

        routes = select_routes(candidates, max_routes=2, include_reverse=True)

        reverse = routes[routes["route_id"] == "11001->76001"].iloc[0]
        self.assertTrue(pd.isna(reverse["reference_passengers"]))


class TestYearChunks(unittest.TestCase):
    def test_single_year(self):
        self.assertEqual(
            _year_chunks("2022-01-01", "2023-01-01"),
            [("2022-01-01", "2023-01-01")],
        )

    def test_multiple_years(self):
        self.assertEqual(
            _year_chunks("2022-06-01", "2024-02-01"),
            [
                ("2022-06-01", "2023-01-01"),
                ("2023-01-01", "2024-01-01"),
                ("2024-01-01", "2024-02-01"),
            ],
        )


class TestQualityReport(unittest.TestCase):
    def test_detects_invalid_dates_and_zeros(self):
        frame = pd.DataFrame(
            {
                "fecha_despacho": pd.to_datetime(
                    ["2025-01-01", "2025-01-02", "6202-04-13"]
                ),
                "municipio_origen_ruta": ["11001", "11001", "11001"],
                "municipio_destino_ruta": ["76001", "76001", "76001"],
                "pasajeros": [10, 0, 5],
                "despachos": [1, 0, 1],
                "registros": [1, 1, 1],
                "route_id": ["11001->76001"] * 3,
            }
        )

        report = quality_report(frame).set_index("metrica")["valor"]

        self.assertEqual(report["registros"], 3)
        self.assertEqual(report["fechas_posteriores_2030"], 1)
        self.assertEqual(report["pasajeros_cero"], 1)


class TestRouteSummary(unittest.TestCase):
    def test_coverage_uses_full_calendar(self):
        frame = pd.DataFrame(
            {
                "fecha_despacho": pd.to_datetime(
                    ["2025-01-01", "2025-01-03"]
                ),
                "municipio_origen_ruta": ["11001", "11001"],
                "municipio_destino_ruta": ["76001", "76001"],
                "pasajeros": [10, 20],
                "despachos": [1, 2],
                "registros": [1, 1],
                "route_id": ["11001->76001", "11001->76001"],
            }
        )

        summary = route_summary(
            frame,
            pd.Timestamp("2025-01-01"),
            pd.Timestamp("2025-01-03"),
        ).iloc[0]

        self.assertEqual(summary["dias_esperados"], 3)
        self.assertEqual(summary["dias_observados"], 2)
        self.assertEqual(summary["dias_faltantes"], 1)
        self.assertAlmostEqual(summary["cobertura"], 2 / 3)


if __name__ == "__main__":
    unittest.main()

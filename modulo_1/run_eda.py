"""Análisis descriptivo del módulo 1.

Uso desde la raíz del repositorio:

    python modulo_1/run_eda.py
"""
import argparse
from pathlib import Path

import pandas as pd

from src.data_analysis import ensure_directories, load_config, resolve_path
from src.eda import (
    load_daily,
    monthly_coverage,
    plot_coverage_heatmap,
    plot_distribution,
    plot_route_series,
    plot_weekday_profile,
    quality_report,
    route_summary,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Perfilado inicial del módulo 1."
    )
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    directories = ensure_directories(config)
    results_dir = directories["results_dir"]
    figures_dir = directories["figures_dir"]

    frame = load_daily(config)
    start = pd.Timestamp(config["download"]["start_date"])
    end = pd.Timestamp(config["download"]["end_date"]) - pd.Timedelta(days=1)

    quality = quality_report(frame)
    summary = route_summary(frame, start, end)
    coverage = monthly_coverage(frame, start, end)

    quality.to_csv(results_dir / "eda_calidad.csv", index=False)
    summary.to_csv(results_dir / "eda_resumen_rutas.csv", index=False)
    coverage.to_csv(results_dir / "eda_cobertura_mensual.csv", index=False)

    plot_route_series(frame, figures_dir / "series_rutas.png")
    plot_distribution(frame, figures_dir / "distribucion_pasajeros.png")
    plot_weekday_profile(frame, figures_dir / "perfil_semanal.png")
    plot_coverage_heatmap(coverage, figures_dir / "cobertura_mensual.png")

    print("Calidad de datos:")
    print(quality.to_string(index=False))
    print("\nResumen por ruta:")
    print(
        summary[
            [
                "route_id",
                "dias_observados",
                "dias_faltantes",
                "cobertura",
                "pasajeros_medio",
                "pasajeros_p90",
                "proporcion_ceros",
            ]
        ].to_string(index=False)
    )
    print(f"\nResultados en {results_dir}")
    print(f"Figuras en {figures_dir}")


if __name__ == "__main__":
    main()

"""Ejecuta la evaluación completa del módulo 1.

Ejemplos desde la raíz del repositorio:

    python modulo_1/run_experiments.py --mode demo
    python modulo_1/run_experiments.py --mode medium
    python modulo_1/run_experiments.py --mode full
"""
import argparse

from src.data_analysis import load_config
from src.evaluation import run_experiments
from src.reporting import generate_report
from src.sizing import run_sizing


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrena y evalúa los modelos del módulo 1."
    )
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--mode",
        choices=("demo", "medium", "full"),
        default="medium",
        help="demo: rápido; medium: todas las rutas con pocas semillas; full: 30 semillas.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Omite figuras y reporte de negocio.",
    )
    parser.add_argument(
        "--no-sizing",
        action="store_true",
        help="Omite el dimensionamiento de flota.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    artifacts = run_experiments(config, mode=args.mode)

    sizing = None
    if not args.no_sizing:
        sizing = run_sizing(artifacts, config)

    if not args.no_figures:
        generate_report(artifacts, config, sizing)

    print("\nMétricas globales:")
    print(
        artifacts["metrics_global"]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

"""Demostración rápida del módulo 1 (menos de 2 minutos).

Uso desde la raíz del repositorio:

    python modulo_1/run_demo.py
"""
from src.data_analysis import load_config
from src.evaluation import run_experiments
from src.reporting import generate_report
from src.sizing import run_sizing


def main() -> None:
    config = load_config()
    artifacts = run_experiments(config, mode="demo")
    sizing = run_sizing(artifacts, config)
    generate_report(artifacts, config, sizing)

    print("\nDemostración terminada.")
    print(
        artifacts["metrics_global"]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

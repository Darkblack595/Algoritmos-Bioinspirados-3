"""Demostración del módulo 1 en menos de dos minutos, con un solo comando.

    python modulo_1/run_demo.py
    python modulo_1/run_demo.py --set neural.mlp.hidden=128
    python modulo_1/run_demo.py --set operacion.ocupacion_objetivo=0.95

3 rutas, 1 ventana de validación y 2 de prueba, naive semanal, ridge y MLP con
1 semilla. Escribe en modulo_1/results/demo y modulo_1/figures/demo sin tocar
los resultados del experimento completo.
"""
import argparse
import time

from src.business import run_business
from src.data_analysis import add_common_arguments, load_config
from src.evaluation import run_experiments
from src.report import write_report
from src.reporting import generate_figures


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    args = parser.parse_args()
    started = time.perf_counter()
    config = load_config(args.config, args.overrides)
    artifacts = run_experiments(config, mode="demo")
    business = run_business(config, "demo")
    write_report(config, business, "demo")
    generate_figures(config, "demo")
    print("\nMétricas globales:")
    print(artifacts["metrics_global"][["model", "split", "mae", "mase", "cobertura_90"]].round(3).to_string(index=False))
    print(f"\nDemostración terminada en {time.perf_counter() - started:.0f} s.")


if __name__ == "__main__":
    main()

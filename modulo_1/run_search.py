"""Búsqueda de hiperparámetros del módulo 1 (MLP, LSTM, ridge y AR).

Uso desde la raíz del repositorio:

    python modulo_1/run_search.py                    # todas las familias
    python modulo_1/run_search.py --families mlp     # una sola familia
    python modulo_1/run_search.py --quick            # versión corta para la demo
    python modulo_1/run_search.py --set search.trials_per_family=10

Escribe modulo_1/results/busqueda/: resultados por familia, presupuesto
(configuraciones, ajustes y segundos) y mejores_configuraciones.json, que usan
después run_experiments.py y run_forecast.py.
"""
import argparse

from src.data_analysis import add_common_arguments, load_config
from src.search import run_search


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    parser.add_argument("--families", nargs="+", choices=["ridge", "ar", "mlp", "lstm"], default=None)
    parser.add_argument("--quick", action="store_true", help="3 rutas, 2 orígenes y 3 configuraciones.")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    run_search(config, args.families, quick=args.quick)


if __name__ == "__main__":
    main()

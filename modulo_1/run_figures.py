"""Regenera todas las figuras del módulo 1 desde los resultados guardados.

Uso desde la raíz del repositorio:

    python modulo_1/run_figures.py
    python modulo_1/run_figures.py --mode demo
"""
import argparse

from src.data_analysis import add_common_arguments, load_config
from src.reporting import generate_figures


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    parser.add_argument("--mode", choices=("demo", "full"), default="full")
    args = parser.parse_args()
    generate_figures(load_config(args.config, args.overrides), args.mode)


if __name__ == "__main__":
    main()

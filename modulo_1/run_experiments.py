"""Evaluación con origen rodante de todos los modelos del módulo 1.

Uso desde la raíz del repositorio:

    python modulo_1/run_experiments.py --mode demo     # < 2 minutos
    python modulo_1/run_experiments.py --mode medium   # 12 rutas, 3 semillas
    python modulo_1/run_experiments.py --mode full     # 12 rutas, 30 semillas
    python modulo_1/run_experiments.py --mode full --set workers=4
    python modulo_1/run_experiments.py --mode medium --set neural.mlp.hidden=128

Los hiperparámetros salen de results/busqueda/mejores_configuraciones.json si
existe (ver run_search.py) o, si no, de config.json.
"""
import argparse

from src.data_analysis import add_common_arguments, load_config
from src.evaluation import run_experiments


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    parser.add_argument("--mode", choices=("demo", "medium", "full"), default="medium")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    artifacts = run_experiments(config, mode=args.mode)
    print("\nMétricas globales:")
    print(artifacts["metrics_global"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

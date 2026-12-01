"""Construye la serie diaria procesada, el calendario y las particiones.

Uso desde la raíz del repositorio:

    python modulo_1/run_preprocessing.py
"""
import argparse

from src.data_analysis import load_config
from src.preprocessing import main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocesa la serie diaria del módulo 1."
    )
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    main(load_config(args.config))

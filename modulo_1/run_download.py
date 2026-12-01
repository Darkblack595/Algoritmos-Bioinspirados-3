"""Descarga y cachea la serie diaria del módulo 1.

Uso desde la raíz del repositorio:

    python modulo_1/run_download.py --candidates-only
    python modulo_1/run_download.py
"""
from src.data_acquisition import main


if __name__ == "__main__":
    main()

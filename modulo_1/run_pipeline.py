"""Pipeline completo del módulo 1 en un solo comando.

Si faltan los datos procesados, descarga y preprocesa. Luego ejecuta el
experimento solicitado.

Uso desde la raíz del repositorio:

    python modulo_1/run_pipeline.py --mode medium
"""
import argparse
import subprocess
import sys
from pathlib import Path

from src.data_analysis import load_config, resolve_path


def _run(script: str, *args: str) -> None:
    command = [sys.executable, str(Path("modulo_1") / script), *args]
    print(f"\n$ {' '.join(command)}")
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline completo del módulo 1."
    )
    parser.add_argument(
        "--mode",
        choices=("demo", "medium", "full"),
        default="medium",
    )
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Vuelve a descargar aunque existan los datos procesados.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    processed = resolve_path(config["processed_data_dir"]) / "daily_series.csv"

    extra = ["--config", args.config] if args.config else []

    if args.force_download or not processed.exists():
        _run("run_download.py", *extra)
        _run("run_eda.py", *extra)
        _run("run_preprocessing.py", *extra)

    _run("run_experiments.py", "--mode", args.mode, *extra)


if __name__ == "__main__":
    main()

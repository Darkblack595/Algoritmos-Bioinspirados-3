"""Pipeline completo del módulo 1 en un solo comando.

    python modulo_1/run_pipeline.py                 # búsqueda + evaluación full + modelos finales + negocio + figuras
    python modulo_1/run_pipeline.py --skip-search   # reutiliza results/busqueda
    python modulo_1/run_pipeline.py --mode medium --set workers=2

Si faltan los datos procesados, primero descarga y preprocesa (requiere internet).
"""
import argparse
import subprocess
import sys
from pathlib import Path

from src.data_analysis import add_common_arguments, load_config, resolve_path

HERE = Path(__file__).resolve().parent


def _run(script: str, *args: str) -> None:
    command = [sys.executable, str(HERE / script), *args]
    print(f"\n$ {' '.join(command)}", flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    parser.add_argument("--mode", choices=("medium", "full"), default="full")
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    extra = (["--config", args.config] if args.config else []) + [f"--set={o}" for o in args.overrides]

    if args.force_download or not (resolve_path(config["processed_data_dir"]) / "daily_series.csv").exists():
        _run("run_download.py")
        _run("run_eda.py")
        _run("run_preprocessing.py")
    if not args.skip_search:
        _run("run_search.py", *extra)
    _run("run_experiments.py", "--mode", args.mode, *extra)
    _run("run_forecast.py", *extra)
    _run("run_business.py", *extra)
    _run("run_figures.py", *extra)


if __name__ == "__main__":
    main()

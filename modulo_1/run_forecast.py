"""Modelos finales y pronóstico de los próximos 30 días (1-30 de diciembre de 2025).

Uso desde la raíz del repositorio:

    python modulo_1/run_forecast.py             # entrena con toda la historia y guarda en modulo_1/models
    python modulo_1/run_forecast.py --load      # usa los modelos guardados, sin reentrenar
    python modulo_1/run_forecast.py --seeds 5   # menos semillas (más rápido)

Escribe modulo_1/results/pronostico_futuro.csv.
"""
import argparse

from src.data_analysis import add_common_arguments, load_config
from src.forecast import predict_saved, train_and_save


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    parser.add_argument("--load", action="store_true", help="No reentrena: carga modulo_1/models.")
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    if args.load:
        forecast = predict_saved(config, args.models)
        forecast.to_csv(f"{config['results_dir']}/pronostico_futuro.csv", index=False)
    else:
        forecast = train_and_save(config, args.seeds, args.models)
    summary = forecast.groupby("model")[["y_pred", "q90"]].sum().round(0)
    print("\nPasajeros totales pronosticados en los 30 días (todas las rutas):")
    print(summary.to_string())


if __name__ == "__main__":
    main()

"""Hipótesis de demanda, dimensionamiento y preguntas de negocio P1-P4.

Uso desde la raíz del repositorio:

    python modulo_1/run_business.py
    python modulo_1/run_business.py --set operacion.ocupacion_objetivo=0.9
    python modulo_1/run_business.py --set operacion.capacidad_vehiculo=30

No reentrena: usa forecasts.csv, metrics_global.csv y pronostico_futuro.csv.
"""
import argparse

from src.business import run_business
from src.data_analysis import add_common_arguments, load_config, resolve_path
from src.features import load_processed
from src.hypotheses import seasonal_strength, test_hypotheses
from src.report import write_report


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    parser.add_argument("--mode", choices=("demo", "full"), default="full")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    if args.mode != "demo":
        daily = load_processed(config)
        results = resolve_path(config["results_dir"])
        hypotheses = test_hypotheses(daily)
        hypotheses.to_csv(results / "hipotesis.csv", index=False)
        seasonal_strength(daily).to_csv(results / "estacionalidad_por_ruta.csv", index=False)
        anomalies = daily[daily["anomalo"]][["route_id", "fecha", "split", "pasajeros_original", "pasajeros", "despachos"]]
        anomalies.rename(columns={"pasajeros": "pasajeros_imputados"}).to_csv(results / "anomalias.csv", index=False)
        print(f"Días anómalos detectados e imputados: {len(anomalies)}")
        print(hypotheses[["codigo", "resultado", "p_valor"]].to_string(index=False))
    business = run_business(config, args.mode)
    write_report(config, business, args.mode)
    if "future" in business:
        print("\nDimensionamiento 1-30 de diciembre de 2025:")
        print(business["future"]["summary"][["ruta", "flota_con_reserva", "conductores_nomina"]].to_string(index=False))
    print("\nValor del pronóstico (prueba):")
    print(business["value"][["modelo", "base", "pasajeros_sin_atender", "vehiculos_dia_sobrantes"]].round(0).to_string(index=False))


if __name__ == "__main__":
    main()

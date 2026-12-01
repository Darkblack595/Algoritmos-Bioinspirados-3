"""Ejecuta el EDA. Lanzar desde la raíz del repo: python modulo_2/run_eda.py"""
import argparse
from pathlib import Path

from src.data_analysis import (build_inventory, list_images, plot_brightness,
                               plot_class_distribution, plot_examples, summarize)
from src.utils import load_config, setup_seed_and_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="modulo_2/config.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_seed_and_device(cfg["seed"])
    results, figures = Path(cfg["results_dir"]), Path(cfg["figures_dir"])
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    df = list_images(cfg["dataset_dir"])
    print(f"{len(df)} imágenes en {df['class'].nunique()} clases")
    inv, corrupt = build_inventory(df)
    print(f"Imágenes válidas: {len(inv)} | ilegibles: {len(corrupt)}")
    if len(corrupt) > 0:
        corrupt.to_csv(results / "imagenes_ilegibles.csv", index=False)
        print(corrupt[["path", "size_kb"]].to_string(index=False))
    tables = summarize(inv)

    inv.to_csv(results / "inventario_imagenes.csv", index=False)
    tables["counts"].to_csv(results / "resumen_clases.csv")
    tables["resolutions"].to_csv(results / "resumen_resolucion.csv", index=False)
    tables["brightness"].to_csv(results / "resumen_brillo.csv")

    plot_class_distribution(tables["counts"], str(figures / "distribucion_clases.png"))
    plot_examples(inv, str(figures / "ejemplos_por_clase.png"), seed=cfg["seed"])
    plot_brightness(inv, str(figures / "brillo_por_clase.png"))

    print("\nConteo por clase:\n", tables["counts"])
    print("\nResoluciones más frecuentes:\n", tables["resolutions"].head(10))
    print("\nBrillo por clase:\n", tables["brightness"])


if __name__ == "__main__":
    main()
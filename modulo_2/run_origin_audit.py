"""Auditoría del origen de las imágenes. Uso: python modulo_2/run_origin_audit.py

Requiere las imágenes originales (data/raw) y results/inventario_imagenes.csv (run_eda.py).
Salidas: results/origen_imagenes.csv (por imagen), origen_resumen.csv (origen x clase)
y origen_por_particion.csv (origen x partición).
"""
import argparse
from pathlib import Path

import pandas as pd

from src.origin_audit import audit_origin
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="modulo_2/config.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    results = Path(cfg["results_dir"])

    df = audit_origin(pd.read_csv(results / "inventario_imagenes.csv"))
    df.to_csv(results / "origen_imagenes.csv", index=False)

    by_class = pd.crosstab(df["origin"], df["class"], margins=True, margins_name="TOTAL")
    by_class.to_csv(results / "origen_resumen.csv")
    print("Origen por clase:\n", by_class.to_string(), "\n")
    print("Patrón de nombre x resolución (más frecuentes):\n",
          df.groupby(["pattern", "resolution"]).size().sort_values(ascending=False).head(8)
          .to_string(), "\n")
    print("Cámara y mes EXIF:\n", df.groupby(["camera", "exif_month"]).size().to_string(), "\n")
    n = df.loc[df["pattern"].eq("img_<n>.jpg"), "path"].str.extract(r"img_(\d+)")[0].astype(int)
    print(f"img_<n>.jpg: {len(n)} archivos, n entre {n.min()} y {n.max()}\n")

    parts = pd.concat([pd.read_csv(Path(cfg["processed_data_dir"]) / f"{s}.csv").assign(split=s)
                       for s in ("train", "val", "test")])
    parts = parts.merge(df[["path", "origin"]], on="path", how="left")
    by_split = pd.crosstab(parts["origin"], parts["split"])[["train", "val", "test"]]
    by_split.to_csv(results / "origen_por_particion.csv")
    print("Origen por partición:\n", by_split.to_string())


if __name__ == "__main__":
    main()

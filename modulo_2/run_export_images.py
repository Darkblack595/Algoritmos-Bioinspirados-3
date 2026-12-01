"""Exporta la caché de imágenes reducidas. Uso: python modulo_2/run_export_images.py

Lee las tres particiones, guarda cada imagen con el lado corto reducido a
`cache_short_side` (JPEG, calidad `cache_jpeg_quality`) en `cache_dir` y deja un
manifiesto con la correspondencia original -> caché. Así el entrenamiento no depende
de las fotos originales de 12 MP ni de descargar el dataset.
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from src.dataset import SPLITS, export_image_cache
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="modulo_2/config.json")
    parser.add_argument("--overwrite", action="store_true", help="regenera las copias existentes")
    args = parser.parse_args()
    cfg = load_config(args.config)

    paths = pd.concat([pd.read_csv(Path(cfg["processed_data_dir"]) / f"{s}.csv")
                       for s in SPLITS])["path"].tolist()
    t0 = time.perf_counter()
    manifest = export_image_cache(paths, cfg, overwrite=args.overwrite)
    elapsed = time.perf_counter() - t0

    out = Path(cfg["cache_dir"]) / "manifest.csv"
    manifest.to_csv(out, index=False)
    total_mb = manifest["size_kb"].sum() / 1024
    print(f"{len(manifest)} imágenes en {cfg['cache_dir']} | {total_mb:.1f} MB | {elapsed:.0f} s")
    print("Tamaños más frecuentes:\n",
          (manifest["width"].astype(str) + "x" + manifest["height"].astype(str))
          .value_counts().head(5).to_string())


if __name__ == "__main__":
    main()

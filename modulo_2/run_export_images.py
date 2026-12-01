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

from src.dataset import SPLITS, cache_path, eval_transform, export_image_cache, load_rgb
from src.utils import load_config


def benchmark(cfg: dict, n: int = 150, seed: int = 0) -> pd.DataFrame:
    """Milisegundos por imagen para leer y transformar desde el original y desde la caché.

    Compara una muestra de imágenes de 640x480 y otra de fotos de celular (EXIF), y estima
    el tiempo de lectura de una época completa con un solo proceso.
    """
    origin = pd.read_csv(Path(cfg["results_dir"]) / "origen_imagenes.csv")
    tf = eval_transform(cfg)
    samples = {"640x480": origin[origin["resolution"] == "640x480"],
               "foto de celular": origin[origin["origin"] == "celular con EXIF"]}
    rows = []
    for kind, df in samples.items():
        paths = df["path"].sample(min(n, len(df)), random_state=seed).tolist()
        for source in ("original", "cache"):
            files = paths if source == "original" else [cache_path(p, cfg) for p in paths]
            t0 = time.perf_counter()
            for f in files:
                tf(load_rgb(f))
            rows.append({"tipo": kind, "lectura": source,
                         "ms_por_imagen": 1000 * (time.perf_counter() - t0) / len(files)})
    table = pd.DataFrame(rows).pivot(index="tipo", columns="lectura", values="ms_por_imagen")
    n640 = int((origin["resolution"] == "640x480").sum())
    n_rest = len(origin) - n640
    table.loc["época estimada (s)"] = [
        (n640 * table.loc["640x480", c] + n_rest * table.loc["foto de celular", c]) / 1000
        for c in table.columns]
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="modulo_2/config.json")
    parser.add_argument("--overwrite", action="store_true", help="regenera las copias existentes")
    parser.add_argument("--benchmark", action="store_true",
                        help="solo mide la lectura desde originales frente a la caché")
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.benchmark:
        table = benchmark(cfg)
        table.round(1).to_csv(Path(cfg["results_dir"]) / "cache_benchmark.csv")
        print(table.round(1).to_string())
        return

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

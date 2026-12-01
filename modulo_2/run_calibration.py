"""Calibra el umbral de pHash. Uso: python modulo_2/run_calibration.py"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.leakage import compute_phashes, group_duplicates, hamming_matrix
from src.utils import load_config

BINS = [(0, 0), (1, 2), (3, 5), (6, 8), (9, 12)]


def load_thumb(path, size=256):
    with Image.open(path) as img:
        img.draft("RGB", (size * 2, size * 2))
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((size, size))
        return img.copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="modulo_2/config.json")
    parser.add_argument("--max-threshold", type=int, default=8)
    args = parser.parse_args()
    cfg = load_config(args.config)
    results, figures = Path(cfg["results_dir"]), Path(cfg["figures_dir"]) / "calibracion"
    processed = Path(cfg["processed_data_dir"])
    figures.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results / "inventario_imagenes.csv", usecols=["path", "class"])
    df["path"] = df["path"].str.replace("\\", "/", regex=False)
    df = df.sort_values("path").reset_index(drop=True)

    cache = processed / f"phash_{cfg['hash_size']}.npy"
    if cache.exists() and len(np.load(cache)) == len(df):
        bits = np.load(cache)
    else:
        bits = compute_phashes(df["path"].tolist(), cfg["hash_size"])
        np.save(cache, bits)
    dist = hamming_matrix(bits)

    # 1. Distancia al vecino más cercano de cada imagen
    d = dist.astype(np.int32)
    np.fill_diagonal(d, 9999)
    nn = d.min(axis=1)
    del d
    plt.figure(figsize=(7, 4))
    plt.hist(nn, bins=np.arange(0, nn.max() + 2) - 0.5, color="steelblue")
    plt.xlabel("Distancia de Hamming al vecino más cercano")
    plt.ylabel("Número de imágenes")
    plt.title("Distancia al vecino más cercano (pHash)")
    plt.tight_layout()
    plt.savefig(figures / "vecino_mas_cercano.png", dpi=150)
    plt.close()
    for t in (0, 1, 2, 3, 5, 8):
        print(f"Imágenes con vecino a distancia <= {t}: {100 * (nn <= t).mean():.1f}%")

    # 2. Estructura de grupos según el umbral
    rows = []
    for t in range(0, args.max_threshold + 1):
        g = group_duplicates(dist, t)
        sizes = pd.Series(g).value_counts()
        rows.append({"threshold": t, "n_groups": len(sizes), "singletons": int((sizes == 1).sum()),
                     "largest_group": int(sizes.max()),
                     "largest_pct": round(100 * sizes.max() / len(df), 2)})
    table = pd.DataFrame(rows)
    table.to_csv(results / "calibracion_umbral.csv", index=False)
    print("\n", table.to_string(index=False))

    # 3. Hojas de contacto: pares al azar por rango de distancia
    rng = np.random.default_rng(cfg["seed"])
    for lo, hi in BINS:
        pairs = np.argwhere(np.triu((dist >= lo) & (dist <= hi), k=1))
        if len(pairs) == 0:
            continue
        pick = pairs[rng.choice(len(pairs), size=min(6, len(pairs)), replace=False)]
        fig, axes = plt.subplots(3, 4, figsize=(12, 9))
        for ax in axes.ravel():
            ax.axis("off")
        for k, (i, j) in enumerate(pick):
            r, c = divmod(k, 2)
            for off, idx in enumerate((i, j)):
                ax = axes[r, c * 2 + off]
                ax.imshow(load_thumb(df.loc[idx, "path"]))
                ax.set_title(f"{df.loc[idx, 'class']}\nd={dist[i, j]}", fontsize=8)
        fig.suptitle(f"Pares con distancia entre {lo} y {hi} ({len(pairs)} pares en total)")
        fig.tight_layout()
        fig.savefig(figures / f"pares_dist_{lo}-{hi}.png", dpi=110)
        plt.close(fig)
    print(f"\nFiguras en {figures}")


if __name__ == "__main__":
    main()
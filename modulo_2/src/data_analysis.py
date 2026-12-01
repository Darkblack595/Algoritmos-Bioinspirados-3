"""Análisis descriptivo del dataset: balance, resolución, iluminación y ejemplos."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(dataset_dir: str) -> pd.DataFrame:
    """Recorre las carpetas de clase y devuelve un DataFrame (path, clase)."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"No existe: {root}")
    rows = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(class_dir.rglob("*")):
            if f.suffix.lower() in IMG_EXTS:
                rows.append({"path": str(f), "class": class_dir.name})
    return pd.DataFrame(rows)


def build_inventory(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Agrega ancho, alto, modo, tamaño en KB y brillo medio por imagen.

    Devuelve (inventario válido, imágenes ilegibles). Las ilegibles se excluyen
    para que no rompan el resto del pipeline.
    """
    records, corrupt = [], []
    for path, cls in zip(df["path"], df["class"]):
        try:
            with Image.open(path) as img:
                img.load()  # fuerza la lectura completa: detecta archivos truncados
                gray = np.asarray(img.convert("L").resize((64, 64)), dtype=np.float32)
                records.append({
                    "path": path, "class": cls,
                    "width": img.width, "height": img.height, "mode": img.mode,
                    "size_kb": Path(path).stat().st_size / 1024,
                    "brightness": float(gray.mean()),
                })
        except Exception as e:  # UnidentifiedImageError, OSError, etc.
            corrupt.append({"path": path, "class": cls,
                            "size_kb": Path(path).stat().st_size / 1024,
                            "error": f"{type(e).__name__}: {e}"})
    return pd.DataFrame(records), pd.DataFrame(corrupt)


def summarize(inv: pd.DataFrame) -> dict:
    """Tablas resumen: conteo por clase, resoluciones y brillo por clase."""
    counts = inv["class"].value_counts().sort_index().rename("n_images").to_frame()
    counts["percent"] = (100 * counts["n_images"] / counts["n_images"].sum()).round(2)
    counts["imbalance_ratio_vs_max"] = (counts["n_images"].max() / counts["n_images"]).round(2)

    inv = inv.assign(resolution=inv["width"].astype(str) + "x" + inv["height"].astype(str))
    resolutions = (inv.groupby(["class", "resolution"]).size()
                   .rename("n_images").reset_index()
                   .sort_values(["class", "n_images"], ascending=[True, False]))
    bright = inv.groupby("class")["brightness"].agg(["mean", "std", "min", "max"]).round(2)
    return {"counts": counts, "resolutions": resolutions, "brightness": bright}


def plot_class_distribution(counts: pd.DataFrame, path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts["n_images"], color="steelblue")
    ax.bar_label(bars)
    ax.set_ylabel("Número de imágenes")
    ax.set_title("Distribución de imágenes por clase")
    plt.setp(ax.get_xticklabels(), rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(inv: pd.DataFrame, path: str, per_class: int = 4, seed: int = 1983) -> None:
    classes = sorted(inv["class"].unique())
    fig, axes = plt.subplots(len(classes), per_class, figsize=(3 * per_class, 2.6 * len(classes)))
    for i, c in enumerate(classes):
        sample = inv[inv["class"] == c].sample(per_class, random_state=seed)
        for j, p in enumerate(sample["path"]):
            ax = axes[i, j]
            ax.imshow(Image.open(p).convert("RGB"))
            ax.axis("off")
            if j == 0:
                ax.set_title(c, loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_brightness(inv: pd.DataFrame, path: str) -> None:
    classes = sorted(inv["class"].unique())
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot([inv.loc[inv["class"] == c, "brightness"] for c in classes], tick_labels=classes)
    ax.set_ylabel("Brillo medio (0-255)")
    ax.set_title("Variabilidad de iluminación por clase")
    plt.setp(ax.get_xticklabels(), rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
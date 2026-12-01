"""Particiones train/val/test: aleatoria estratificada (referencia) y por grupos."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def random_stratified_split(df: pd.DataFrame, ratios: dict, seed: int) -> np.ndarray:
    """Split aleatorio estratificado por clase (puede filtrar casi-duplicados)."""
    idx = np.arange(len(df))
    rest_frac = ratios["val"] + ratios["test"]
    train_idx, rest_idx = train_test_split(
        idx, test_size=rest_frac, stratify=df["class"], random_state=seed)
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=ratios["test"] / rest_frac,
        stratify=df["class"].iloc[rest_idx], random_state=seed)
    split = np.empty(len(df), dtype=object)
    split[train_idx], split[val_idx], split[test_idx] = "train", "val", "test"
    return split


def group_stratified_split(df: pd.DataFrame, ratios: dict, seed: int, n_folds: int = 20) -> np.ndarray:
    """Split estratificado por clase donde cada grupo de casi-duplicados cae en UNA partición."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df["class"], groups=df["group"])):
        fold[idx] = k
    n_test = round(ratios["test"] * n_folds)
    n_val = round(ratios["val"] * n_folds)
    return np.where(fold < n_test, "test", np.where(fold < n_test + n_val, "val", "train"))


def plot_partition_distribution(df: pd.DataFrame, path: str) -> None:
    table = pd.crosstab(df["class"], df["split"])[["train", "val", "test"]]
    ax = table.plot(kind="bar", figsize=(8, 4.5))
    ax.set_ylabel("Número de imágenes")
    ax.set_title("Distribución de imágenes por clase y partición")
    plt.setp(ax.get_xticklabels(), rotation=20)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
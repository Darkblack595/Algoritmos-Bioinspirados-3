"""Modelo de referencia: regresión logística multinomial sobre características de ResNet18 congelada.

1. ResNet18 preentrenada en ImageNet, sin su capa final (fc = Identity), en modo eval:
   cada imagen se convierte en un vector de 512 dimensiones (salida del average pooling).
   La red no se entrena; solo extrae características.
2. Regresión logística multinomial (softmax) sobre esos vectores, estandarizados con media
   y desviación de train. Se busca la regularización C en validación.

Parámetros entrenables: solo los de la logística, 512 × 5 + 5 = 2565. El backbone congelado
no cuenta como entrenable, pero sí se reporta su tamaño.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from src.dataset import SPLITS, ImageCSVDataset, eval_transform, load_split, subsample_per_class
from src.evaluation import classification_metrics


# ------------------------------------------------------------------ extractor congelado

def load_resnet18_imagenet(weights_path: str) -> torch.nn.Module:
    """ResNet18 con pesos de ImageNet (IMAGENET1K_V1), leída de disco si ya está guardada.

    La primera vez descarga los pesos (requiere internet) y guarda el state_dict en
    `weights_path`, para que el repositorio funcione después sin conexión.
    """
    path = Path(weights_path)
    model = resnet18(weights=None)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    else:
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
    return model


def build_feature_extractor(weights_path: str, device: torch.device) -> torch.nn.Module:
    """ResNet18 sin la capa de clasificación, congelada y en modo evaluación."""
    model = load_resnet18_imagenet(weights_path)
    model.fc = torch.nn.Identity()
    for p in model.parameters():
        p.requires_grad = False
    return model.eval().to(device)


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """Número de parámetros (solo entrenables, por defecto)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


@torch.no_grad()
def extract_embeddings(model: torch.nn.Module, df: pd.DataFrame, cfg: dict,
                       device: torch.device) -> np.ndarray:
    """Vectores de 512 dimensiones de cada imagen, en el mismo orden que `df`.

    Siempre con la transformación de evaluación (sin aumento de datos) y sin barajar.
    """
    ds = ImageCSVDataset(df, eval_transform(cfg))
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=cfg.get("num_workers", 0),
                        pin_memory=device.type == "cuda")
    feats = [model(x.to(device, non_blocking=True)).float().cpu().numpy() for x, _ in loader]
    return np.concatenate(feats)


def compute_or_load_embeddings(cfg: dict, device: torch.device, recompute: bool = False,
                               per_class: int | None = None,
                               seed: int = 0) -> tuple[dict, float, bool]:
    """Embeddings de train, val y test, con caché en disco.

    Devuelve ({split: {"X", "y", "path"}}, segundos de extracción, si vienen de la caché).
    La caché guarda las rutas, la transformación usada y el tiempo que tomó la extracción,
    para que el presupuesto de cómputo sea el mismo aunque los embeddings se lean de disco.
    Si las rutas o la transformación no coinciden con las actuales, se recalcula. En modo
    demostración (`per_class`) se toma un subconjunto por clase.
    """
    bcfg = cfg["baseline"]
    cache = Path(bcfg["embeddings_file"])
    dfs = {s: load_split(s, cfg) for s in SPLITS}
    stamp = f"{cfg['image_size']}|{cfg.get('resize_mode', 'stretch')}|resnet18-IMAGENET1K_V1"

    data, elapsed = None, 0.0
    if cache.exists() and not recompute:
        z = np.load(cache, allow_pickle=False)
        ok = str(z["stamp"]) == stamp and all(
            np.array_equal(z[f"path_{s}"], dfs[s]["path"].to_numpy(dtype=str)) for s in SPLITS)
        if ok:
            data = {s: {"X": z[f"X_{s}"], "y": z[f"y_{s}"], "path": z[f"path_{s}"]} for s in SPLITS}
            elapsed = float(z["extract_seconds"]) if "extract_seconds" in z else float("nan")
    from_cache = data is not None
    if data is None:
        model = build_feature_extractor(cfg["pretrained_weights"], device)
        t0 = time.perf_counter()
        if per_class:  # demostración: se extrae solo el subconjunto, sin tocar la caché
            dfs = {s: subsample_per_class(d, per_class, seed) for s, d in dfs.items()}
        data = {s: {"X": extract_embeddings(model, d, cfg, device),
                    "y": d["label"].to_numpy(), "path": d["path"].to_numpy(dtype=str)}
                for s, d in dfs.items()}
        elapsed = time.perf_counter() - t0
        if not per_class:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, stamp=stamp, extract_seconds=elapsed, **{
                f"{k}_{s}": data[s][k] for s in SPLITS for k in ("X", "y", "path")})
    elif per_class:
        for s in SPLITS:
            idx = subsample_per_class(dfs[s].reset_index(drop=True), per_class, seed).index
            data[s] = {k: v[idx] for k, v in data[s].items()}
    return data, elapsed, from_cache


# ------------------------------------------------------------------ regresión logística

def make_logreg(C: float, max_iter: int, seed: int):
    """Estandarización (ajustada solo con train) + regresión logística multinomial.

    Con varias clases y el solver lbfgs, scikit-learn ajusta la versión multinomial
    (softmax con entropía cruzada) y penalización L2 de intensidad 1/C.
    """
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter,
                                            random_state=seed))


def search_C(data: dict, C_grid: list[float], max_iter: int, seed: int) -> pd.DataFrame:
    """Ajusta una logística por cada C en train y la evalúa en validación.

    Devuelve una fila por configuración (presupuesto de búsqueda explícito).
    """
    rows = []
    for C in C_grid:
        model = make_logreg(C, max_iter, seed)
        t0 = time.perf_counter()
        model.fit(data["train"]["X"], data["train"]["y"])
        fit_s = time.perf_counter() - t0
        m_tr = classification_metrics(data["train"]["y"], model.predict(data["train"]["X"]))
        m_va = classification_metrics(data["val"]["y"], model.predict(data["val"]["X"]))
        rows.append({"C": C, "train_accuracy": m_tr["accuracy"], "train_f1_macro": m_tr["f1_macro"],
                     "val_accuracy": m_va["accuracy"], "val_f1_macro": m_va["f1_macro"],
                     "n_iter": int(model[-1].n_iter_.max()), "fit_seconds": fit_s})
    return pd.DataFrame(rows)


def logreg_trainable_parameters(model) -> int:
    """Coeficientes + interceptos de la logística (la estandarización no se entrena por gradiente)."""
    clf = model[-1]
    return int(clf.coef_.size + clf.intercept_.size)

"""Detección de duplicados / casi duplicados y verificación de fuga de información.

Se usa hash perceptual (pHash): imágenes visualmente casi idénticas (recortes
leves, cambios de brillo, recompresión) producen hashes con distancia de
Hamming pequeña. No es robusto a rotaciones o flips fuertes; por eso más
adelante se complementa con similitud de embeddings de la ResNet.
"""
import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

def compute_phashes(paths, hash_size: int = 8) -> np.ndarray:
    """Devuelve una matriz booleana (N, hash_size**2) con el pHash de cada imagen."""
    bits = []
    for p in tqdm(paths, desc="pHash"):
        with Image.open(p) as img:
            img.draft("RGB", (512, 512))          # decodificación rápida de JPEG grandes
            img = ImageOps.exif_transpose(img)    # normaliza la orientación del celular
            h = imagehash.phash(img.convert("RGB"), hash_size=hash_size)
        bits.append(h.hash.flatten())
    return np.array(bits, dtype=bool)


def hamming_matrix(bits: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """Matriz (N, N) de distancias de Hamming entre todos los pares de hashes."""
    n = len(bits)
    b = bits.astype(np.float32)
    nb = 1.0 - b
    dist = np.empty((n, n), dtype=np.uint16)
    for i in range(0, n, chunk):
        # posiciones donde difieren = a·(1-b) + (1-a)·b
        dist[i:i + chunk] = (b[i:i + chunk] @ nb.T + nb[i:i + chunk] @ b.T).astype(np.uint16)
    return dist


def group_duplicates(dist: np.ndarray, threshold: int) -> np.ndarray:
    """Agrupa imágenes con distancia <= threshold (componentes conexas, union-find)."""
    n = len(dist)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rows, cols = np.where(np.triu(dist <= threshold, k=1))
    for i, j in zip(rows, cols):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    roots = np.array([find(i) for i in range(n)])
    _, group_id = np.unique(roots, return_inverse=True)
    return group_id


def check_data_leakage(dist: np.ndarray, split: np.ndarray, thresholds, strategy: str) -> pd.DataFrame:
    """Cuenta casi-duplicados entre particiones distintas para varios umbrales.

    Para cada umbral t reporta: pares (a, b) en particiones distintas con
    distancia <= t, y el % de imágenes de val/test que tienen al menos un
    vecino en train con distancia <= t.
    """
    split = np.asarray(split)
    cross = split[:, None] != split[None, :]
    dist_cross = np.where(cross, dist, np.iinfo(np.uint16).max)
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    min_val = dist[np.ix_(idx["val"], idx["train"])].min(axis=1)
    min_test = dist[np.ix_(idx["test"], idx["train"])].min(axis=1)
    rows = []
    for t in thresholds:
        rows.append({
            "strategy": strategy,
            "threshold": t,
            "cross_pairs": int((dist_cross <= t).sum() // 2),
            "pct_val_with_train_neighbor": round(100 * float((min_val <= t).mean()), 2),
            "pct_test_with_train_neighbor": round(100 * float((min_test <= t).mean()), 2),
            "min_dist_test_train": int(min_test.min()),
        })
    return pd.DataFrame(rows)

def complete_linkage(dist: np.ndarray) -> np.ndarray:
    """Clustering jerárquico de enlace completo sobre la matriz de distancias."""
    condensed = squareform(dist.astype(np.float32), checks=False)
    return linkage(condensed, method="complete")


def cut_groups(Z: np.ndarray, threshold: int) -> np.ndarray:
    """Corta el dendrograma: todos los pares dentro de un grupo tienen distancia <= threshold."""
    return fcluster(Z, t=threshold, criterion="distance") - 1

def hybrid_groups(dist: np.ndarray, Z: np.ndarray, t_complete: int, t_single: int) -> np.ndarray:
    """Grupos de enlace completo (t_complete), unidos si algún par está a <= t_single.

    Garantiza: (1) todo par dentro de un grupo de enlace completo comparte partición;
    (2) ningún par con distancia <= t_single queda en particiones distintas.
    """
    labels = cut_groups(Z, t_complete)
    parent = np.arange(labels.max() + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rows, cols = np.where(np.triu(dist <= t_single, k=1))
    for i, j in zip(rows, cols):
        a, b = find(labels[i]), find(labels[j])
        if a != b:
            parent[b] = a
    roots = np.array([find(l) for l in labels])
    _, group_id = np.unique(roots, return_inverse=True)
    return group_id
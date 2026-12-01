"""Partición sin fuga de información. Uso: python modulo_2/run_preprocessing.py"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.leakage import (check_data_leakage, complete_linkage, compute_phashes,
                         hamming_matrix, hybrid_groups)
from src.splitting import group_stratified_split, plot_partition_distribution, random_stratified_split
from src.utils import load_config, setup_seed_and_device


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="modulo_2/config.json")
    parser.add_argument("--recompute", action="store_true", help="recalcula los hashes")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_seed_and_device(cfg["seed"])
    results, figures = Path(cfg["results_dir"]), Path(cfg["figures_dir"])
    processed = Path(cfg["processed_data_dir"])
    for d in (results, figures, processed):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Imágenes válidas (el EDA ya excluyó las ilegibles)
    df = pd.read_csv(results / "inventario_imagenes.csv", usecols=["path", "class"])
    df["path"] = df["path"].str.replace("\\", "/", regex=False)
    df = df.sort_values("path").reset_index(drop=True)
    classes = sorted(df["class"].unique())
    df["label"] = df["class"].map({c: i for i, c in enumerate(classes)})
    print(f"{len(df)} imágenes válidas, clases: {classes}")

    # 2. Hashes perceptuales (con caché)
    cache = processed / f"phash_{cfg['hash_size']}.npy"
    if cache.exists() and not args.recompute and len(np.load(cache)) == len(df):
        bits = np.load(cache)
    else:
        bits = compute_phashes(df["path"].tolist(), cfg["hash_size"])
        np.save(cache, bits)
    dist = hamming_matrix(bits)

    # 3. Grupos de casi-duplicados (enlace completo + enlace simple de seguridad)
    t_c, t_s = cfg["t_complete"], cfg["t_single"]
    df["group"] = hybrid_groups(dist, complete_linkage(dist), t_c, t_s)
    sizes = df["group"].value_counts()
    print(f"\nAgrupación híbrida: enlace completo t={t_c} + enlace simple t={t_s}")
    print(f"Grupos: {len(sizes)} | singletons: {(sizes == 1).sum()} | "
          f"imágenes en grupos con >1: {int(sizes[sizes > 1].sum())} | "
          f"grupo más grande: {sizes.max()} ({100 * sizes.max() / len(df):.1f}% del total)")
    in_dup = df[df["group"].map(sizes) > 1].sort_values("group")
    in_dup.to_csv(results / "grupos_duplicados.csv", index=False)
    mixed = in_dup.groupby("group")["class"].nunique()
    print(f"Grupos con imágenes de clases distintas (posible ruido de etiquetas): {(mixed > 1).sum()}")

    # 4. Dos particiones: aleatoria (referencia) y por grupos (la que se usa)
    ratios = cfg["split"]
    split_random = random_stratified_split(df, ratios, cfg["seed"])
    split_group = group_stratified_split(df, ratios, cfg["seed"], cfg["split_folds"])

    # 5. Verificación de fuga a varios umbrales
    report = pd.concat([
        check_data_leakage(dist, split_random, cfg["verify_thresholds"], "aleatoria"),
        check_data_leakage(dist, split_group, cfg["verify_thresholds"], "por_grupos"),
    ], ignore_index=True)
    report.to_csv(results / "reporte_fuga.csv", index=False)
    print("\nReporte de fuga entre particiones:\n", report.to_string(index=False))

    # 6. Guardar la partición por grupos
    df["split"] = split_group
    cols = ["path", "class", "label", "group"]
    for s in ("train", "val", "test"):
        # Fin de línea LF fijo: en Windows pandas escribiría CRLF y el SHA-256 de
        # metadata.json dependería del sistema operativo (ver .gitattributes).
        df[df["split"] == s][cols].to_csv(processed / f"{s}.csv", index=False, lineterminator="\n")
    summary = pd.crosstab(df["class"], df["split"])[["train", "val", "test"]]
    summary.loc["TOTAL"] = summary.sum()
    summary.to_csv(results / "resumen_particiones.csv")
    print("\nImágenes por clase y partición:\n", summary)
    plot_partition_distribution(df, str(figures / "distribucion_particiones.png"))

    # 7. Metadatos
    meta = {
        "seed": cfg["seed"], "split": ratios, "split_folds": cfg["split_folds"],
        "hash": "pHash", "hash_size": cfg["hash_size"],
        "grouping": "complete linkage + single linkage",
        "t_complete": t_c, "t_single": t_s,
        "classes": classes, "n_images": len(df),
        "sha256": {f"{s}.csv": sha256(processed / f"{s}.csv") for s in ("train", "val", "test")},
    }
    (processed / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8",
                                             newline="\n")


if __name__ == "__main__":
    main()
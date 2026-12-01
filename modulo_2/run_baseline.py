"""Modelo de referencia: ResNet18 congelada + regresión logística multinomial.

Uso (desde la raíz del repositorio):
    python modulo_2/run_baseline.py                 # experimento completo
    python modulo_2/run_baseline.py --demo          # demostración (< 2 min)
    python modulo_2/run_baseline.py --C 0.01 0.1 1  # otra malla de regularización

Pasos: (1) embeddings de 512 dimensiones con ResNet18 congelada (caché en
data/processed/modulo_2/embeddings_resnet18.npz); (2) búsqueda de C en validación;
(3) modelo final con el mejor C, evaluado una vez en validación y en prueba.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from src.baseline import (build_feature_extractor, compute_or_load_embeddings, count_parameters,
                          logreg_trainable_parameters, make_logreg, search_C)
from src.evaluation import (classification_metrics, confusion, metrics_by_group, per_class_metrics,
                            predictions_frame)
from src.utils import load_config, setup_seed_and_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="modulo_2/config.json")
    parser.add_argument("--demo", action="store_true",
                        help="subconjunto de demo_per_class imágenes por clase; salidas en results/demo")
    parser.add_argument("--C", type=float, nargs="+", help="malla de C (sobrescribe config.json)")
    parser.add_argument("--recompute", action="store_true", help="recalcula los embeddings")
    args = parser.parse_args()

    cfg = load_config(args.config)
    bcfg = cfg["baseline"]
    seed = cfg["seed"]
    device = setup_seed_and_device(seed)
    C_grid = args.C or bcfg["C_grid"]
    per_class = cfg["demo_per_class"] if args.demo else None
    results = Path(cfg["results_dir"]) / ("demo" if args.demo else "")
    models = Path(cfg["models_dir"])
    results.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    classes = json.loads((Path(cfg["processed_data_dir"]) / "metadata.json")
                         .read_text(encoding="utf-8"))["classes"]

    # 1. Características de la red congelada
    data, extract_s, from_cache = compute_or_load_embeddings(cfg, device, args.recompute,
                                                             per_class, seed)
    print("Embeddings: " + ", ".join(f"{s} {d['X'].shape}" for s, d in data.items())
          + (" | leídos de la caché" if from_cache else "")
          + f" | extracción: {extract_s:.1f} s")
    t_model = time.perf_counter()

    # 2. Búsqueda de C en validación (presupuesto explícito)
    search = search_C(data, C_grid, bcfg["max_iter"], seed)
    search.to_csv(results / "baseline_busqueda.csv", index=False)
    print("\nBúsqueda de C (selección por F1 macro en validación):\n",
          search.round(4).to_string(index=False))
    best_C = float(search.loc[search["val_f1_macro"].idxmax(), "C"])

    # 3. Modelo final: mejor C, ajustado solo con train
    model = make_logreg(best_C, bcfg["max_iter"], seed).fit(data["train"]["X"], data["train"]["y"])
    rows, per_class_rows = [], []
    for split in ("val", "test"):
        X, y = data[split]["X"], data[split]["y"]
        proba = model.predict_proba(X)
        m = classification_metrics(y, proba.argmax(axis=1))
        rows.append({"model": "resnet18_frozen_logreg", "split": split, "C": best_C, **m})
        pcm = per_class_metrics(y, proba.argmax(axis=1), classes).assign(split=split)
        per_class_rows.append(pcm)
        df = pd.DataFrame({"path": data[split]["path"], "label": y})
        df["class"] = [classes[i] for i in y]
        pred = predictions_frame(df, proba, classes)
        pred.to_csv(results / f"baseline_predicciones_{split}.csv", index=False)
        origin_file = Path(cfg["results_dir"]) / "origen_imagenes.csv"
        if split == "test" and origin_file.exists():  # desempeño según el origen de la imagen
            origin = pd.read_csv(origin_file).set_index("path")["origin"]
            metrics_by_group(pred, origin).to_csv(
                results / "baseline_metricas_por_origen.csv", index=False)
        confusion(y, proba.argmax(axis=1), classes).to_csv(results / f"baseline_confusion_{split}.csv")
    # Presupuesto: extracción (medida cuando se calcularon los embeddings) + búsqueda + modelo final
    total_s = extract_s + time.perf_counter() - t_model

    metrics = pd.DataFrame(rows)
    metrics.to_csv(results / "baseline_metricas.csv", index=False)
    pd.concat(per_class_rows).to_csv(results / "baseline_metricas_por_clase.csv", index=False)

    backbone = build_feature_extractor(cfg["pretrained_weights"], device)
    budget = pd.DataFrame([{
        "family": "resnet18_frozen_logreg", "configurations": len(C_grid),
        "C_grid": " ".join(str(c) for c in C_grid), "best_C": best_C,
        "trainable_parameters": logreg_trainable_parameters(model),
        "frozen_backbone_parameters": count_parameters(backbone, trainable_only=False),
        "embedding_seconds": round(extract_s, 1),
        "search_seconds": round(search["fit_seconds"].sum(), 1),
        "total_seconds": round(total_s, 1), "device": str(device),
        "embeddings_from_cache": from_cache,
    }])
    budget.to_csv(results / "baseline_presupuesto.csv", index=False)
    if not args.demo:
        joblib.dump({"model": model, "classes": classes, "C": best_C},
                    models / "baseline_logreg.joblib")

    print(f"\nMejor C = {best_C}")
    print(metrics.round(4).to_string(index=False))
    print("\nPor clase (prueba):\n", per_class_rows[1].drop(columns="split").round(3).to_string(index=False))
    print("\nPresupuesto:\n", budget.T.to_string(header=False))


if __name__ == "__main__":
    main()

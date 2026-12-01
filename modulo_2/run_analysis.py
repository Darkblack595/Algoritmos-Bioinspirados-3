"""Análisis del mejor modelo en prueba: errores, Grad-CAM y política de alertas.

Uso (desde la raíz del repositorio):
    python modulo_2/run_analysis.py                       # mejor familia según F1 de validación
    python modulo_2/run_analysis.py --family cnn          # otra red
    python modulo_2/run_analysis.py --cost-ratio 10 --prevalence 0.05   # otros supuestos de negocio

El mejor modelo y el umbral de alerta se eligen con validación (para el modelo, la media
entre semillas si ya existe la evaluación final; si no, la búsqueda); prueba solo se reporta. Usa el modelo guardado de la semilla representativa, sin
reentrenar. Salidas con prefijo «analisis_» en results/ y figures/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.alerts import alert_truth, best_threshold, sweep
from src.dataset import denormalize, get_dataloaders, load_split
from src.evaluation import (classification_metrics, confusion, metrics_by_group, per_class_metrics,
                            predictions_frame)
from src.gradcam import grad_cam, overlay
from src.inference import CLASSES, alert_score, load_model
from src.plots import plot_alerts, plot_confusion, plot_gallery
from src.search import TITLES
from src.training import predict
from src.utils import load_config, setup_seed_and_device


def choose_family(cfg: dict) -> tuple[str, str]:
    """Familia con mayor F1 macro de validación (media entre semillas, o la búsqueda)."""
    res = Path(cfg["results_dir"])
    finals = sorted(res.glob("final_metricas_semillas_*.csv"))
    if finals:
        d = pd.concat([pd.read_csv(f) for f in finals])
        val = d[d["split"] == "val"].groupby("family")["f1_macro"].mean()
        if len(val) == 2:
            return val.idxmax(), "F1 macro medio de validación entre semillas"
    f1 = {f: json.loads((res / f"{f}_seleccion.json").read_text(encoding="utf-8"))["val_f1_macro"]
          for f in ("cnn", "finetune")}
    return max(f1, key=f1.get), "F1 macro de validación en la búsqueda"


def pick(pred: pd.DataFrame, correct: bool, n_per_class: int, total: int) -> pd.DataFrame:
    """Aciertos de mayor confianza o errores de mayor confianza en la clase equivocada, por clase real.

    Se toma como máximo una imagen por grupo de casi duplicados, para no mostrar dos veces
    la misma escena.
    """
    d = pred[pred["correct"] == correct].copy()
    d["confidence"] = d[[f"p_{c}" for c in CLASSES]].max(axis=1)
    d = d.sort_values("confidence", ascending=False).drop_duplicates("group")
    chosen = d.sort_values("confidence", ascending=False).groupby("label").head(n_per_class)
    if len(chosen) < total:  # completar con los siguientes más confiados
        rest = d.drop(chosen.index).sort_values("confidence", ascending=False)
        chosen = pd.concat([chosen, rest.head(total - len(chosen))])
    return chosen.sort_values(["label", "confidence"], ascending=[True, False]).head(total)


def gallery_items(model, rows: pd.DataFrame, cfg: dict, device) -> list[dict]:
    from src.dataset import eval_transform, load_rgb, resolve_path
    tf, items = eval_transform(cfg), []
    for _, r in rows.iterrows():
        x = tf(load_rgb(resolve_path(r["path"], cfg))).unsqueeze(0).to(device)
        cam, _ = grad_cam(model, x, int(r["pred"]))   # mapa de la clase predicha
        img = denormalize(x[0])
        items.append({"image": img, "cam_overlay": overlay(img, cam),
                      "caption": f"real: {r['class']}\npred: {r['pred_class']} ({r['confidence']:.2f})"})
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="modulo_2/config.json")
    parser.add_argument("--family", choices=["cnn", "finetune"])
    parser.add_argument("--weights", help="ruta de un modelo guardado (por defecto, la semilla representativa)")
    parser.add_argument("--cost-ratio", dest="cost_ratio", type=float)
    parser.add_argument("--prevalence", type=float)
    args = parser.parse_args()

    cfg = load_config(args.config)
    acfg = cfg["alerts"]
    ratio = args.cost_ratio or acfg["cost_ratio"]
    prevalence = args.prevalence or acfg["assumed_prevalence"]
    family, why = (args.family, "elegida por el usuario") if args.family else choose_family(cfg)
    device = setup_seed_and_device(cfg["seed"])
    model, _ = load_model(family, args.weights, args.config)
    model.to(device)
    results, figures = Path(cfg["results_dir"]), Path(cfg["figures_dir"])
    print(f"Modelo: {TITLES[family]} ({why})")

    # 1. Predicciones en prueba
    loaders = get_dataloaders(cfg, cfg["seed"], splits=("val", "test"))
    proba_val, y_val, _ = predict(model, loaders["val"], device, cfg["amp"])  # para elegir el umbral
    proba, y, _ = predict(model, loaders["test"], device, cfg["amp"])
    test = load_split("test", cfg)
    pred = predictions_frame(test, proba, CLASSES)
    pred["group"] = test["group"].to_numpy()
    pred.to_csv(results / "analisis_predicciones_test.csv", index=False)
    m = classification_metrics(y, pred["pred"])
    per_class_metrics(y, pred["pred"], CLASSES).to_csv(results / "analisis_metricas_por_clase.csv", index=False)
    cm = confusion(y, pred["pred"], CLASSES)
    cm.to_csv(results / "analisis_confusion.csv")
    plot_confusion(cm, f"{TITLES[family]}: matriz de confusión en prueba "
                       f"(exactitud {m['accuracy']:.3f}, F1 macro {m['f1_macro']:.3f})",
                   str(figures / "analisis_confusion.png"))
    origin_file = results / "origen_imagenes.csv"
    if origin_file.exists():
        origin = pd.read_csv(origin_file).set_index("path")["origin"]
        metrics_by_group(pred, origin).to_csv(results / "analisis_metricas_por_origen.csv", index=False)
    print(f"Prueba: exactitud {m['accuracy']:.4f} | F1 macro {m['f1_macro']:.4f}")
    print(cm.to_string())

    # 2. Galerías de aciertos y errores con Grad-CAM
    for correct, name, title in ((True, "aciertos", "Aciertos de mayor confianza"),
                                 (False, "errores", "Errores de mayor confianza")):
        rows = pick(pred, correct, n_per_class=2, total=10)
        rows.drop(columns=[f"p_{c}" for c in CLASSES]).to_csv(results / f"analisis_{name}.csv", index=False)
        plot_gallery(gallery_items(model, rows, cfg, device),
                     f"{TITLES[family]}: {title.lower()} en prueba (arriba: imagen; abajo: Grad-CAM de la clase predicha)",
                     str(figures / f"analisis_{name}.png"))

    # 3. Política de alertas: el umbral se elige en validación y se reporta en prueba
    thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2)
    table_val = sweep(alert_score(proba_val, cfg), alert_truth(y_val, CLASSES, acfg["alert_classes"]),
                      thresholds, prevalence)
    truth = alert_truth(y, CLASSES, acfg["alert_classes"])
    table = sweep(alert_score(proba, cfg), truth, thresholds, prevalence)
    table_val.to_csv(results / "analisis_alertas_umbral_validacion.csv", index=False)
    table.to_csv(results / "analisis_alertas_umbral.csv", index=False)

    def chosen_on_val(r: float) -> pd.Series:
        """Umbral de menor costo en validación y su desempeño en prueba."""
        best_val = best_threshold(table_val, r)
        row = table[table["threshold"] == best_val["threshold"]].iloc[0].copy()
        row["cost_ratio"] = r
        row["expected_cost_per_1000_val"] = best_val["expected_cost_per_1000"]
        row["expected_cost_per_1000"] = (r * row["missed_per_1000_assumed"]
                                         + row["false_alarms_per_1000_assumed"])
        return row

    best = pd.DataFrame([chosen_on_val(r) for r in acfg["cost_ratios"]])
    best.to_csv(results / "analisis_alertas_costo.csv", index=False)
    chosen = chosen_on_val(ratio)
    plot_alerts(table[table["threshold"].isin(np.round(np.arange(0.05, 0.96, 0.05), 2))],
                float(chosen["threshold"]), prevalence, str(figures / "analisis_alertas.png"))
    print(f"\nAlertas: {truth.mean():.1%} de la prueba son distracciones | prevalencia supuesta {prevalence:.0%}")
    print("Umbral elegido en validación para cada razón de costos; métricas en prueba:")
    print(best[["cost_ratio", "threshold", "alert_recall", "alert_precision",
                "false_alarms_per_1000_assumed", "missed_per_1000_assumed"]].round(3).to_string(index=False))
    print(f"Umbral elegido (razón de costos {ratio:g}): {chosen['threshold']:.2f}")

if __name__ == "__main__":
    main()

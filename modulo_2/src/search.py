"""Búsqueda aleatoria de hiperparámetros, común a la CNN desde cero y al ajuste fino.

Cada configuración se entrena con la misma semilla (misma inicialización de la cabeza y
mismo orden de lotes), con parada temprana sobre la pérdida de validación, y se
selecciona la de mayor F1 macro en validación. El conjunto de prueba no se usa aquí.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.dataset import get_dataloaders
from src.models import build_model, count_parameters, layer_summary
from src.plots import plot_architecture, plot_learning_curves, plot_search
from src.training import fit
from src.utils import load_config, setup_seed_and_device

TITLES = {"cnn": "CNN desde cero", "finetune": "ResNet18 con ajuste fino"}
OVERRIDES = ("channels", "dropout", "lr", "weight_decay", "augment", "batch_size",
             "backbone_lr_factor", "freeze_epochs")


def sample_trials(space: dict, n: int, seed: int) -> list[dict]:
    """Búsqueda aleatoria: n configuraciones distintas muestreadas uniformemente del espacio."""
    rng = np.random.default_rng(seed)
    trials, seen = [], set()
    total = int(np.prod([len(v) for v in space.values()]))
    while len(trials) < min(n, total):
        t = {k: v[rng.integers(len(v))] for k, v in space.items()}
        key = json.dumps(t, sort_keys=True)
        if key not in seen:
            seen.add(key)
            trials.append(t)
    return trials


def describe(family: str, t: dict) -> str:
    """Etiqueta corta de una configuración para tablas y figuras."""
    aug = "aum" if t["augment"] else "sin aum"
    common = f"drop {t['dropout']}, lr {t['lr']}, wd {t['weight_decay']}, {aug}, lote {t['batch_size']}"
    if family == "cnn":
        return f"{len(t['channels'])} bloques ({t['channels'][-1]}), {common}"
    return (f"backbone ×{t['backbone_lr_factor']}, congelado {t['freeze_epochs']} ép., {common}")


def train_trial(family: str, t: dict, cfg: dict, device, seed: int, epochs: int, patience: int,
                per_class: int | None, splits=("train", "val"), verbose: bool = True):
    """Entrena una configuración. Devuelve (modelo con los pesos de la mejor época, resultado de fit, loaders)."""
    setup_seed_and_device(seed)
    loaders = get_dataloaders(cfg, seed, augment={"enabled": t["augment"]},
                              batch_size=t["batch_size"], per_class=per_class, splits=splits)
    model = build_model(family, t, weights_path=cfg.get("pretrained_weights"))
    extra = {}
    if family == "finetune":
        extra = {"param_groups": model.param_groups(t["lr"], t["backbone_lr_factor"]),
                 "freeze_epochs": t["freeze_epochs"]}
    r = fit(model, loaders, device, t["lr"], t["weight_decay"], epochs, patience,
            amp=cfg["amp"], verbose=verbose, **extra)
    return model, r, loaders


def save_architecture(family: str, params: dict, cfg: dict, figures: Path) -> None:
    """Diagrama de la arquitectura de la configuración seleccionada (formas y parámetros reales)."""
    model = build_model(family, params, weights_path=cfg.get("pretrained_weights"))
    plot_architecture(layer_summary(model, cfg["image_size"]),
                      f"{TITLES[family]} (configuración seleccionada)",
                      str(figures / f"{family}_arquitectura.png"))


def parse_args(family: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Búsqueda de hiperparámetros: {TITLES[family]}")
    parser.add_argument("--config", default="modulo_2/config.json")
    parser.add_argument("--demo", action="store_true", help="2 configuraciones, 3 épocas, 50 imágenes por clase")
    parser.add_argument("--trials", type=int, help="número de configuraciones de la búsqueda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", dest="weight_decay", type=float)
    parser.add_argument("--augment", type=lambda s: s.lower() in ("1", "true", "si", "sí"))
    parser.add_argument("--batch-size", dest="batch_size", type=int)
    if family == "cnn":
        parser.add_argument("--channels", type=int, nargs="+")
    else:
        parser.add_argument("--backbone-lr-factor", dest="backbone_lr_factor", type=float)
        parser.add_argument("--freeze-epochs", dest="freeze_epochs", type=int)
    return parser.parse_args()


def run_search(family: str) -> None:
    args = parse_args(family)
    cfg = load_config(args.config)
    fcfg = cfg[family]
    seed = fcfg["search_seed"]
    device = setup_seed_and_device(seed)
    epochs = args.epochs or (3 if args.demo else cfg["epochs"])
    patience = args.patience or cfg["patience"]
    per_class = cfg["demo_per_class"] if args.demo else None
    if args.demo:
        cfg["num_workers"] = 0
    manual = {k: getattr(args, k) for k in OVERRIDES if getattr(args, k, None) is not None}
    sub = "demo" if args.demo else ("manual" if manual else "")
    results, figures = Path(cfg["results_dir"]) / sub, Path(cfg["figures_dir"]) / sub
    models = Path(cfg["models_dir"])
    for d in (results, figures, models):
        d.mkdir(parents=True, exist_ok=True)

    if manual:  # una sola configuración: la seleccionada (o la primera del espacio) con cambios
        base = fcfg.get("selected") or {k: v[0] for k, v in fcfg["space"].items()}
        trials = [{**base, **manual}]
    else:
        n = args.trials or (2 if args.demo else fcfg["n_trials"])
        trials = sample_trials(fcfg["space"], n, fcfg["sampler_seed"])

    rows, histories, best = [], [], None
    t0 = time.perf_counter()
    for i, t in enumerate(trials, 1):
        name = f"{family}_t{i:02d}"
        print(f"\n[{name}] {describe(family, t)}", flush=True)
        model, r, _ = train_trial(family, t, cfg, device, seed, epochs, patience, per_class)
        h = pd.DataFrame(r["history"]).assign(trial=name)
        histories.append(h)
        at_best = h[h["epoch"] == r["best_epoch"]].iloc[0]
        rows.append({"trial": name, "description": describe(family, t),
                     **{k: str(v) for k, v in t.items()},
                     "trainable_parameters": count_parameters(model),
                     "epochs_run": len(h), "best_epoch": r["best_epoch"],
                     "early_stopped": r["early_stopped"], "val_loss": at_best["val_loss"],
                     "val_accuracy": at_best["val_accuracy"],
                     "val_f1_macro": at_best["val_f1_macro"], "seconds": r["seconds"]})
        if best is None or at_best["val_f1_macro"] > best["f1"]:
            best = {"f1": float(at_best["val_f1_macro"]), "name": name, "params": t,
                    "state": {k: v.cpu() for k, v in model.state_dict().items()},
                    "best_epoch": int(r["best_epoch"])}
        del model
        torch.cuda.empty_cache()
    total_s = time.perf_counter() - t0

    search = pd.DataFrame(rows)
    search["selected"] = search["trial"] == best["name"]
    search.to_csv(results / f"{family}_busqueda.csv", index=False)
    hist = pd.concat(histories)
    hist.to_csv(results / f"{family}_historial.csv", index=False)
    selection = {"selected_trial": best["name"], "params": best["params"],
                 "val_f1_macro": best["f1"], "best_epoch": best["best_epoch"],
                 "search_seed": seed, "sampler_seed": fcfg["sampler_seed"],
                 "configurations": len(trials), "epochs_max": epochs, "patience": patience,
                 "total_seconds": round(total_s, 1), "device": str(device),
                 "trainable_parameters": int(search.loc[search["selected"], "trainable_parameters"].iloc[0])}
    (results / f"{family}_seleccion.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    if not args.demo:
        tag = f"{family}_manual" if manual else f"{family}_seleccionada"
        torch.save(best["state"], models / f"{tag}_seed{seed}.pt")

    plot_search(search, "description", f"{TITLES[family]}: búsqueda aleatoria",
                str(figures / f"{family}_busqueda.png"))
    save_architecture(family, best["params"], cfg, figures)
    plot_learning_curves(hist[hist["trial"] == best["name"]], best["best_epoch"],
                         f"{TITLES[family]} ({best['name']}): curvas de aprendizaje",
                         str(figures / f"{family}_curvas_aprendizaje.png"))

    print("\nResultados (selección por F1 macro en validación):")
    print(search[["trial", "description", "trainable_parameters", "epochs_run", "best_epoch",
                  "val_f1_macro", "seconds"]].round(4).to_string(index=False))
    print(f"\nSeleccionada: {best['name']} | F1 val {best['f1']:.4f} | "
          f"{len(trials)} configuraciones en {total_s / 60:.1f} min")

"""Evaluación final: cada red seleccionada se entrena con 30 semillas y se evalúa en prueba.

Uso (desde la raíz del repositorio):
    python modulo_2/run_final_evaluation.py                        # CNN y ajuste fino, 30 semillas
    python modulo_2/run_final_evaluation.py --families cnn         # solo una familia
    python modulo_2/run_final_evaluation.py --seeds 5              # menos semillas
    python modulo_2/run_final_evaluation.py --demo                 # demostración (< 2 min)

Para cada semilla se entrena la configuración seleccionada en la búsqueda (cfg[familia].selected)
con parada temprana sobre validación, y se evalúa una sola vez en prueba. Cada semilla se
guarda al terminar; si la corrida se interrumpe, al relanzarla continúa con las que faltan.
La regresión logística es determinista: se reporta su única corrida (results/baseline_metricas.csv).

Salidas en results/: final_metricas_semillas_<familia>.csv, final_metricas_por_clase_semillas_<familia>.csv,
final_resumen.csv, final_predicciones_test_<familia>.csv (semilla representativa: la primera)
y figures/final_f1_semillas.png. Modelos: models/<familia>_final_seed<semilla>.pt (solo la
semilla representativa).
"""
import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.evaluation import classification_metrics, per_class_metrics, predictions_frame
from src.models import count_parameters
from src.search import TITLES, train_trial
from src.training import predict
from src.utils import load_config, setup_seed_and_device


def summarize(per_seed: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Media, desviación estándar, mínimo y máximo de cada métrica de prueba por modelo."""
    test = per_seed[per_seed["split"] == "test"]
    rows = []
    for fam, d in test.groupby("family"):
        for m in ("accuracy", "f1_macro"):
            rows.append({"model": fam, "metric": m, "n_seeds": len(d), "mean": d[m].mean(),
                         "std": d[m].std(ddof=1), "min": d[m].min(), "max": d[m].max()})
    b = baseline[baseline["split"] == "test"].iloc[0]
    for m in ("accuracy", "f1_macro"):
        rows.append({"model": "baseline", "metric": m, "n_seeds": 1, "mean": b[m], "std": 0.0,
                     "min": b[m], "max": b[m]})
    return pd.DataFrame(rows)


def plot_seeds(per_seed: pd.DataFrame, baseline_f1: float, path: str) -> None:
    """Diagrama de caja del F1 macro de prueba por semilla, con el modelo de referencia."""
    test = per_seed[per_seed["split"] == "test"]
    fams = [f for f in ("cnn", "finetune") if f in set(test["family"])]
    data = [test.loc[test["family"] == f, "f1_macro"] for f in fams]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(fams) + 1), [f"{TITLES[f]}\n({len(d)} semillas)" for f, d in zip(fams, data)])
    for i, d in enumerate(data, 1):
        ax.scatter([i] * len(d), d, alpha=0.4, s=12, color="tab:blue", zorder=3)
    ax.axhline(baseline_f1, color="tab:red", linestyle="--",
               label=f"Regresión logística (determinista): {baseline_f1:.3f}")
    ax.set_ylabel("F1 macro en prueba")
    ax.set_title("F1 macro de prueba entre semillas")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="modulo_2/config.json")
    parser.add_argument("--families", nargs="+", default=["cnn", "finetune"], choices=["cnn", "finetune"])
    parser.add_argument("--seeds", type=int, help="número de semillas (por defecto training_seeds.count)")
    parser.add_argument("--demo", action="store_true", help="2 semillas, 3 épocas, 50 imágenes por clase")
    parser.add_argument("--workers", type=int, help="procesos de carga de entrenamiento (sobrescribe num_workers)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.workers is not None:
        cfg["num_workers"] = args.workers
    seeds_cfg = cfg["training_seeds"]
    n_seeds = args.seeds or (2 if args.demo else seeds_cfg["count"])
    seeds = list(range(seeds_cfg["start"], seeds_cfg["start"] + n_seeds))
    epochs = 3 if args.demo else cfg["epochs"]
    per_class = cfg["demo_per_class"] if args.demo else None
    if args.demo:
        cfg["num_workers"] = 0
    results = Path(cfg["results_dir"]) / ("demo" if args.demo else "")
    figures = Path(cfg["figures_dir"]) / ("demo" if args.demo else "")
    models = Path(cfg["models_dir"])
    for d in (results, figures, models):
        d.mkdir(parents=True, exist_ok=True)
    classes = ["other_activities", "safe_driving", "talking_phone", "texting_phone", "turning"]
    for fam in args.families:
        # Un archivo por red: las dos redes pueden evaluarse en procesos paralelos sin pisarse
        f_seeds = results / f"final_metricas_semillas_{fam}.csv"
        f_class = results / f"final_metricas_por_clase_semillas_{fam}.csv"
        done = pd.read_csv(f_seeds) if f_seeds.exists() else pd.DataFrame(columns=["family", "seed"])
        params = cfg[fam]["selected"]
        if params is None:
            raise SystemExit(f"Falta {fam}.selected en config.json: corre primero la búsqueda.")
        for seed in seeds:
            if ((done["family"] == fam) & (done["seed"] == seed)).any():
                continue
            print(f"\n[{fam}] semilla {seed}", flush=True)
            device = setup_seed_and_device(seed)
            model, r, loaders = train_trial(fam, params, cfg, device, seed, epochs, cfg["patience"],
                                            per_class, splits=("train", "val", "test"), verbose=False)
            rows, class_rows = [], []
            for split in ("val", "test"):
                proba, y, _ = predict(model, loaders[split], device, cfg["amp"])
                m = classification_metrics(y, proba.argmax(axis=1))
                rows.append({"family": fam, "seed": seed, "split": split, **m,
                             "best_epoch": r["best_epoch"], "epochs_run": len(r["history"]),
                             "train_seconds": round(r["seconds"], 1),
                             "trainable_parameters": count_parameters(model)})
                class_rows.append(per_class_metrics(y, proba.argmax(axis=1), classes)
                                  .assign(family=fam, seed=seed, split=split))
                if split == "test" and seed == seeds[0]:  # semilla representativa
                    pred_df = pd.DataFrame({"path": loaders["test"].dataset.paths, "label": y})
                    pred_df["class"] = [classes[i] for i in y]
                    predictions_frame(pred_df, proba, classes).to_csv(
                        results / f"final_predicciones_test_{fam}.csv", index=False)
                    if not args.demo:
                        torch.save({k: v.cpu() for k, v in model.state_dict().items()},
                                   models / f"{fam}_final_seed{seed}.pt")
            print(f"  épocas {len(r['history'])} (mejor {r['best_epoch']}) | {r['seconds']:.0f} s | "
                  f"F1 val {rows[0]['f1_macro']:.4f} | F1 prueba {rows[1]['f1_macro']:.4f}", flush=True)
            new = pd.DataFrame(rows)
            done = pd.concat([done, new], ignore_index=True) if len(done) else new
            done.to_csv(f_seeds, index=False)
            pd.concat(class_rows).to_csv(f_class, mode="a", header=not f_class.exists(), index=False)
            del model, loaders
            torch.cuda.empty_cache()

    # Resumen con todas las redes evaluadas hasta ahora (también las de otros procesos)
    done = pd.concat([pd.read_csv(f) for f in sorted(results.glob("final_metricas_semillas_*.csv"))],
                     ignore_index=True)
    baseline = pd.read_csv(Path(cfg["results_dir"]) / "baseline_metricas.csv")
    summary = summarize(done, baseline)
    summary.to_csv(results / "final_resumen.csv", index=False)
    plot_seeds(done, float(baseline.loc[baseline["split"] == "test", "f1_macro"].iloc[0]),
               str(figures / "final_f1_semillas.png"))
    print("\nResumen en prueba:\n", summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

"""Figuras de entrenamiento comunes a las redes del Módulo 2."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_learning_curves(history: pd.DataFrame, best_epoch: int, title: str, path: str) -> None:
    """Pérdida de entrenamiento y validación por época, con la época restaurada por la parada temprana."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["epoch"], history["train_loss"], marker="o", label="Entrenamiento")
    ax.plot(history["epoch"], history["val_loss"], marker="o", label="Validación")
    ax.axvline(best_epoch, color="gray", linestyle="--",
               label=f"Mejor época ({best_epoch}), pesos restaurados")
    ax.set_xlabel("Época")
    ax.set_ylabel("Entropía cruzada")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_architecture(rows: list[dict], title: str, path: str) -> None:
    """Diagrama de bloques: una caja por etapa con su forma de salida y sus parámetros entrenables."""
    n = len(rows)
    fig, ax = plt.subplots(figsize=(8, 0.9 * n + 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, n - 0.3)
    ax.axis("off")
    for k, r in enumerate(rows):
        y = n - 1 - k
        shape = "×".join(str(d) for d in r["output"])
        text = f"{r['stage']}\nsalida {shape}   ·   {r['params']:,} parámetros".replace(",", ".")
        ax.text(0.5, y, text, ha="center", va="center", fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.4", "fc": "#e8f0fa" if k else "#f2f2f2", "ec": "#4a6fa5"})
        if k < n - 1:
            ax.annotate("", xy=(0.5, y - 0.62), xytext=(0.5, y - 0.38),
                        arrowprops={"arrowstyle": "->", "color": "#4a6fa5"})
    total = sum(r["params"] for r in rows)
    ax.set_title(f"{title}\nTotal: {total:,} parámetros entrenables".replace(",", "."), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_search(search: pd.DataFrame, label_col: str, title: str, path: str) -> None:
    """F1 macro de validación de cada configuración probada, ordenadas de mayor a menor."""
    df = search.sort_values("val_f1_macro")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(df) + 1.5))
    colors = ["tab:orange" if s else "tab:blue" for s in df["selected"]]
    ax.barh(df[label_col], df["val_f1_macro"], color=colors)
    for y, v in enumerate(df["val_f1_macro"]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("F1 macro en validación")
    ax.set_xlim(0, min(1, df["val_f1_macro"].max() + 0.1))
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

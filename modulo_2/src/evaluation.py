"""Métricas de clasificación comunes a todos los modelos del Módulo 2.

Una sola implementación para la regresión logística, la CNN y el ajuste fino: así las
cifras son comparables (regla de comparación justa).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def classification_metrics(y_true, y_pred) -> dict:
    """Exactitud y F1 macro (métrica principal: el desbalance es moderado, razón 1,42)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }


def per_class_metrics(y_true, y_pred, classes: list[str]) -> pd.DataFrame:
    """Precisión, sensibilidad (recall), F1 y soporte por clase."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(classes)),
                                                 zero_division=0)
    return pd.DataFrame({"class": classes, "precision": p, "recall": r, "f1": f, "support": s})


def confusion(y_true, y_pred, classes: list[str]) -> pd.DataFrame:
    """Matriz de confusión con filas = clase real y columnas = clase predicha."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    return pd.DataFrame(cm, index=pd.Index(classes, name="real"),
                        columns=pd.Index(classes, name="predicha"))


def metrics_by_group(pred: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
    """Exactitud y F1 macro por subgrupo (por ejemplo, el origen de la imagen).

    `pred` es la salida de predictions_frame; `group` se alinea por la columna path.
    """
    df = pred[["path", "label", "pred"]].merge(group.rename("_subgroup").reset_index(),
                                               on="path", how="left")
    rows = [{"group": g, "n": len(d), **classification_metrics(d["label"], d["pred"])}
            for g, d in df.groupby("_subgroup")]
    return pd.DataFrame(rows)


def predictions_frame(df: pd.DataFrame, proba: np.ndarray, classes: list[str]) -> pd.DataFrame:
    """Una fila por imagen: ruta, etiqueta real, predicha y las probabilidades de cada clase.

    Es la base de la política de alertas y de la galería de errores, sin recalcular.
    """
    out = df[["path", "class", "label"]].reset_index(drop=True).copy()
    out["pred"] = proba.argmax(axis=1)
    out["pred_class"] = [classes[i] for i in out["pred"]]
    out["correct"] = out["pred"] == out["label"]
    for i, c in enumerate(classes):
        out[f"p_{c}"] = proba[:, i]
    return out

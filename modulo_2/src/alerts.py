"""Política de alertas: de las probabilidades por clase a la decisión «alerta / sin alerta».

Puntaje de alerta s = suma de las probabilidades de las clases con alerta; se emite alerta
si s >= umbral. Para cada umbral se cuentan, por cada 1.000 imágenes:
  - falsas alarmas: conductor sin distracción y alerta emitida;
  - distracciones no detectadas: conductor distraído y sin alerta.
La proporción de distracciones del conjunto de prueba (~60 %) viene de cómo se armó el
dataset; por eso también se recalcula con una prevalencia supuesta pi:
  falsas alarmas = (1 - pi) · TFP · 1000,   no detectadas = pi · (1 - sensibilidad) · 1000.
El umbral se elige minimizando el costo esperado c_omision · no_detectadas + c_falsa · falsas.
"""
import numpy as np
import pandas as pd


def alert_truth(labels: np.ndarray, classes: list[str], alert_classes: list[str]) -> np.ndarray:
    """True si la clase real de la imagen debe disparar alerta."""
    alert_idx = {classes.index(c) for c in alert_classes}
    return np.isin(labels, list(alert_idx))


def sweep(score: np.ndarray, truth: np.ndarray, thresholds: np.ndarray, prevalence: float) -> pd.DataFrame:
    """Errores de la alerta para cada umbral, con la prevalencia de prueba y con la supuesta."""
    n, pos, neg = len(truth), truth.sum(), (~truth).sum()
    rows = []
    for t in thresholds:
        alert = score >= t
        tp, fp = int((alert & truth).sum()), int((alert & ~truth).sum())
        fn, tn = int((~alert & truth).sum()), int((~alert & ~truth).sum())
        recall, fpr = tp / pos, fp / neg
        rows.append({"threshold": round(float(t), 3), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "alert_recall": recall, "alert_precision": tp / (tp + fp) if tp + fp else np.nan,
                     "false_positive_rate": fpr,
                     "false_alarms_per_1000_test": 1000 * fp / n, "missed_per_1000_test": 1000 * fn / n,
                     "false_alarms_per_1000_assumed": 1000 * (1 - prevalence) * fpr,
                     "missed_per_1000_assumed": 1000 * prevalence * (1 - recall)})
    return pd.DataFrame(rows)


def best_threshold(table: pd.DataFrame, cost_ratio: float, scenario: str = "assumed") -> pd.Series:
    """Umbral de menor costo esperado; cost_ratio = costo de una omisión / costo de una falsa alarma."""
    cost = (cost_ratio * table[f"missed_per_1000_{scenario}"]
            + table[f"false_alarms_per_1000_{scenario}"])
    row = table.loc[cost.idxmin()].copy()
    row["expected_cost_per_1000"] = cost.min()
    row["cost_ratio"] = cost_ratio
    return row

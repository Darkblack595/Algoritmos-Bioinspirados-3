"""Bucle de entrenamiento común a las redes del Módulo 2 (CNN desde cero y ajuste fino).

- Pérdida: entropía cruzada sobre los logits (nn.CrossEntropyLoss aplica log-softmax
  internamente; el softmax explícito solo se usa para obtener probabilidades).
- Optimizador: AdamW (decaimiento de pesos desacoplado).
- Parada temprana: vigila la pérdida de validación; al terminar se restauran los pesos
  de la mejor época.
- Precisión mixta (float16) en GPU para acelerar el entrenamiento.
"""
import copy
import time

import numpy as np
import torch
from torch import nn

from src.evaluation import classification_metrics


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=enabled and device.type == "cuda")


def train_epoch(model, loader, criterion, optimizer, scaler, device, amp: bool) -> float:
    """Una pasada por el conjunto de entrenamiento. Devuelve la pérdida media."""
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()   # retropropagación (escalada para float16)
        scaler.step(optimizer)          # actualización de AdamW
        scaler.update()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


@torch.no_grad()
def predict(model, loader, device, amp: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    """Probabilidades softmax, etiquetas reales y pérdida media de entropía cruzada."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    probs, labels, total = [], [], 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = model(x)
        logits = logits.float()
        total += criterion(logits, y).item()
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels.append(y.cpu().numpy())
    y_true = np.concatenate(labels)
    return np.concatenate(probs), y_true, total / len(y_true)


def fit(model, loaders: dict, device, lr: float, weight_decay: float, epochs: int,
        patience: int, amp: bool = True, verbose: bool = True,
        param_groups: list[dict] | None = None, freeze_epochs: int = 0) -> dict:
    """Entrena con AdamW y parada temprana sobre la pérdida de validación.

    `param_groups` permite tasas de aprendizaje distintas por grupo de parámetros (ajuste
    fino); `freeze_epochs` > 0 congela el backbone (model.set_backbone_trainable) durante
    esas primeras épocas. Devuelve el historial por época, la mejor época (1-indexada), si
    actuó la parada temprana y el tiempo total. Al terminar, el modelo queda con los pesos
    de la mejor época.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(param_groups or model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=amp and device.type == "cuda")
    best_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0
    history, t0 = [], time.perf_counter()
    if freeze_epochs > 0:
        model.set_backbone_trainable(False)
    for epoch in range(1, epochs + 1):
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            model.set_backbone_trainable(True)
        t_ep = time.perf_counter()
        train_loss = train_epoch(model, loaders["train"], criterion, optimizer, scaler, device, amp)
        proba, y_val, val_loss = predict(model, loaders["val"], device, amp)
        m = classification_metrics(y_val, proba.argmax(axis=1))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_accuracy": m["accuracy"], "val_f1_macro": m["f1_macro"],
                        "backbone_frozen": epoch <= freeze_epochs,
                        "seconds": time.perf_counter() - t_ep})
        if verbose:
            print(f"  época {epoch:2d} | pérdida train {train_loss:.4f} | val {val_loss:.4f} | "
                  f"F1 val {m['f1_macro']:.4f} | {history[-1]['seconds']:.1f} s", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    if freeze_epochs > 0:
        model.set_backbone_trainable(True)
    return {"history": history, "best_epoch": best_epoch,
            "early_stopped": len(history) < epochs, "seconds": time.perf_counter() - t0}

"""Inferencia con un modelo guardado, sin reentrenar (la usa la aplicación web).

    from src.inference import load_model, predict_image
    model, cfg = load_model("finetune")
    r = predict_image(Image.open("foto.jpg"), model, cfg, threshold=0.5)
    r["class"], r["probabilities"], r["alert"], r["alert_score"], r["gradcam"]
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from src.dataset import denormalize, eval_transform
from src.gradcam import grad_cam, overlay
from src.models import build_model

MODULE_DIR = Path(__file__).resolve().parents[1]
CLASSES = ["other_activities", "safe_driving", "talking_phone", "texting_phone", "turning"]


def _resolve(path: str) -> str:
    """Las rutas del config son relativas a la raíz del repositorio."""
    p = Path(path)
    return str(p if p.is_absolute() or p.exists() else MODULE_DIR.parent / p)


def load_model(family: str, weights: str | None = None, config: str | None = None):
    """Carga la red de una familia ('cnn' o 'finetune') con su configuración seleccionada."""
    cfg = json.loads(Path(config or MODULE_DIR / "config.json").read_text(encoding="utf-8"))
    params = cfg[family]["selected"]
    model = build_model(family, params, weights_path=_resolve(cfg["pretrained_weights"]))
    if weights is None:
        models = MODULE_DIR / "models"
        final = models / f"{family}_final_seed{cfg['training_seeds']['start']}.pt"
        weights = final if final.exists() else models / f"{family}_seleccionada_seed{cfg[family]['search_seed']}.pt"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval(), cfg


def alert_score(proba: np.ndarray, cfg: dict) -> np.ndarray:
    """Puntaje de alerta: suma de las probabilidades de las clases que disparan alerta."""
    idx = [CLASSES.index(c) for c in cfg["alerts"]["alert_classes"]]
    return proba[..., idx].sum(axis=-1)


def predict_image(image: Image.Image, model, cfg: dict, threshold: float | None = None,
                  with_gradcam: bool = True) -> dict:
    """Clase asignada, probabilidad de cada clase, decisión de alerta y mapa Grad-CAM."""
    device = next(model.parameters()).device
    img = ImageOps.exif_transpose(image).convert("RGB")
    x = eval_transform(cfg)(img).unsqueeze(0).to(device)
    with torch.no_grad():
        proba = torch.softmax(model(x).float(), dim=1)[0].cpu().numpy()
    score = float(alert_score(proba, cfg))
    thr = cfg["alerts"]["threshold"] if threshold is None else threshold
    out = {"class": CLASSES[int(proba.argmax())],
           "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, proba)},
           "alert_score": score, "threshold": thr, "alert": score >= thr}
    if with_gradcam:
        cam, _ = grad_cam(model, x)
        out["gradcam"] = overlay(denormalize(x[0]), cam)   # imagen RGB en [0, 1]
    return out

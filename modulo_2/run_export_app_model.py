"""Exporta ResNet18 con ajuste fino al formato que carga la aplicación web (app/app.py).

La aplicación espera el state_dict de una ResNet18 de torchvision con `fc` = Linear(512, 5)
y un JSON con las clases, las clases con alerta y la normalización. Nuestro modelo guarda el
cuerpo en `backbone.*` y la cabeza en `head.*` (Dropout + Linear); en evaluación el dropout
no actúa, así que basta renombrar las claves: el modelo exportado da las mismas probabilidades.

    python modulo_2/run_export_app_model.py
"""
import json
from pathlib import Path

import torch

from src.inference import CLASSES, load_model

MODELS = Path(__file__).resolve().parent / "models"


def main() -> None:
    model, cfg = load_model("finetune")
    state = {}
    for key, value in model.state_dict().items():
        if key.startswith("backbone."):
            state[key.removeprefix("backbone.")] = value
        elif key.startswith("head.1."):
            state["fc." + key.removeprefix("head.1.")] = value
        else:
            raise KeyError(f"Clave inesperada: {key}")

    from torchvision.models import resnet18
    check = resnet18(weights=None)
    check.fc = torch.nn.Linear(check.fc.in_features, len(CLASSES))
    check.load_state_dict(state)  # falla si falta o sobra alguna clave
    x = torch.randn(2, 3, cfg["image_size"], cfg["image_size"])
    with torch.no_grad():
        diff = (check.eval()(x) - model(x)).abs().max().item()
    assert diff < 1e-4, f"El modelo exportado no reproduce las salidas (diferencia {diff})"

    torch.save(state, MODELS / "best_model.pt")
    meta = {"architecture": "resnet18", "classes": CLASSES,
            "alert_classes": cfg["alerts"]["alert_classes"],
            "image_size": cfg["image_size"],
            "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
            "target_layer": "layer4"}
    (MODELS / "best_model.json").write_text(json.dumps(meta, indent=2) + "\n",
                                            encoding="utf-8", newline="\n")
    print(f"Exportado a {MODELS / 'best_model.pt'} (diferencia máxima de salidas: {diff:.2e})")


if __name__ == "__main__":
    main()

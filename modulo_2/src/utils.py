"""Utilidades generales: semilla, dispositivo y configuración."""
import json
import random

import numpy as np
import torch


def load_config(path: str = "config.json") -> dict:
    """Lee el archivo de configuración para no editar el código al cambiar parámetros."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_seed_and_device(seed: int = 1983) -> torch.device:
    """Fija semillas globales (reproducibilidad) y devuelve el dispositivo disponible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Determinismo en cuDNN: algo más lento, pero resultados repetibles
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Semilla: {seed} | Dispositivo: {device}")
    return device


if __name__ == "__main__":
    cfg = load_config()
    setup_seed_and_device(cfg["seed"])
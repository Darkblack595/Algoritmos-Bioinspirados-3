"""Grad-CAM (Selvaraju et al., 2017): regiones de la imagen en que se apoya la predicción.

Para la clase c y los mapas A_k de la última etapa convolucional:
    alpha_k = promedio espacial de dY_c / dA_k        (importancia de cada mapa)
    L_c     = ReLU(sum_k alpha_k A_k)                 (mapa de activación de clase)
El mapa se interpola al tamaño de la imagen y se normaliza a [0, 1]. Y_c es el logit
de la clase (antes de softmax), como en el artículo original.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.models import CustomCNN, TransferResNet18


def target_layer(model: nn.Module) -> nn.Module:
    """Última etapa convolucional: mapas de 7×7 en ambas redes con entrada de 224×224."""
    if isinstance(model, TransferResNet18):
        return model.backbone.layer4
    if isinstance(model, CustomCNN):
        return model.features[-1]
    raise ValueError("Modelo sin capa objetivo para Grad-CAM")


def grad_cam(model: nn.Module, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
    """Mapa Grad-CAM (H×W en [0, 1]) de una imagen normalizada x (1×3×H×W) y la clase usada.

    Si class_idx es None se usa la clase predicha. Requiere gradientes: no usar torch.no_grad().
    """
    model.eval()
    store = {}
    layer = target_layer(model)

    def fwd_hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    h = layer.register_forward_hook(fwd_hook)
    try:
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = model(x)
            c = int(logits.argmax(dim=1)) if class_idx is None else class_idx
            model.zero_grad(set_to_none=True)
            logits[0, c].backward()
    finally:
        h.remove()
    act, grad = store["act"].detach()[0], store["grad"].detach()[0]   # (K, h, w)
    weights = grad.mean(dim=(1, 2))                                    # alpha_k
    cam = F.relu((weights[:, None, None] * act).sum(dim=0))
    cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam.cpu().numpy(), c


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Superpone el mapa (colormap jet) sobre la imagen RGB en [0, 1]."""
    import matplotlib.cm as cm
    heat = cm.jet(cam)[..., :3]
    return np.clip((1 - alpha) * image + alpha * heat, 0, 1)

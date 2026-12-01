"""Redes neuronales del Módulo 2: CNN diseñada desde cero.

Cada bloque convolucional es Conv2d 3×3 (padding 1, sin sesgo) → BatchNorm2d → ReLU →
MaxPool2d 2×2: la convolución extrae patrones locales, la normalización por lotes
estabiliza el entrenamiento, ReLU introduce no linealidad y el pooling reduce a la mitad
la resolución espacial. Tras el último bloque, el promedio espacial global resume cada
mapa en un número, y una capa lineal con dropout produce los 5 logits de clase.
"""
import torch
from torch import nn


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2 (la resolución espacial se reduce a la mitad)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),  # BN ya tiene sesgo
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    """CNN desde cero: len(channels) bloques convolucionales + promedio global + lineal."""

    def __init__(self, channels: list[int], dropout: float, num_classes: int = 5):
        super().__init__()
        layers, c_in = [], 3
        for c_out in channels:
            layers.append(conv_block(c_in, c_out))
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(c_in, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


class TransferResNet18(nn.Module):
    """ResNet18 preentrenada en ImageNet con una cabeza nueva (dropout + lineal de 512 a 5).

    El ajuste fino entrena todos los pesos; el backbone puede usar una tasa de aprendizaje
    menor que la cabeza (`param_groups`) y puede congelarse durante las primeras épocas
    para que la cabeza, inicializada al azar, no dañe con gradientes grandes los filtros
    aprendidos en ImageNet (`set_backbone_trainable`).
    """

    def __init__(self, weights_path: str, dropout: float, num_classes: int = 5):
        super().__init__()
        from torchvision.models import resnet18
        self.backbone = resnet18(weights=None)
        self.backbone.load_state_dict(torch.load(weights_path, map_location="cpu",
                                                 weights_only=True))
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = trainable

    def param_groups(self, lr: float, backbone_lr_factor: float) -> list[dict]:
        """Tasa de aprendizaje diferencial: backbone con lr·factor y cabeza con lr."""
        return [{"params": self.backbone.parameters(), "lr": lr * backbone_lr_factor},
                {"params": self.head.parameters(), "lr": lr}]


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Número de parámetros (solo los entrenables, por defecto)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def architecture_stages(model: nn.Module) -> list[tuple[str, nn.Module, list[nn.Module]]]:
    """Etapas del modelo: (descripción, módulo cuya salida se mide, módulos con sus parámetros)."""
    if isinstance(model, CustomCNN):
        stages = [(f"Bloque {i}: Conv 3×3 ({b[0].out_channels} filtros) + BatchNorm + ReLU + MaxPool 2×2", b, [b])
                  for i, b in enumerate(model.features, 1)]
        return stages + [("Promedio espacial global", model.pool, [model.pool]),
                         (f"Dropout (p = {model.classifier[1].p}) + Lineal → 5 logits; softmax",
                          model.classifier, [model.classifier])]
    if isinstance(model, TransferResNet18):
        r = model.backbone
        return [("Conv 7×7 (64 filtros, paso 2) + BatchNorm + ReLU + MaxPool 3×3", r.maxpool, [r.conv1, r.bn1]),
                ("layer1: 2 bloques residuales (64 filtros)", r.layer1, [r.layer1]),
                ("layer2: 2 bloques residuales (128 filtros, paso 2)", r.layer2, [r.layer2]),
                ("layer3: 2 bloques residuales (256 filtros, paso 2)", r.layer3, [r.layer3]),
                ("layer4: 2 bloques residuales (512 filtros, paso 2)", r.layer4, [r.layer4]),
                ("Promedio espacial global", r.avgpool, [r.avgpool]),
                (f"Dropout (p = {model.head[0].p}) + Lineal → 5 logits; softmax", model.head, [model.head])]
    raise ValueError("Modelo sin diagrama definido")


@torch.no_grad()
def layer_summary(model: nn.Module, image_size: int = 224) -> list[dict]:
    """Forma de salida y parámetros entrenables de cada etapa, con una entrada de prueba."""
    stages, shapes = architecture_stages(model), {}
    model.eval()
    hooks = [hook_mod.register_forward_hook(
                 lambda mod, i, o, n=name: shapes.__setitem__(n, tuple(o.shape[1:])))
             for name, hook_mod, _ in stages]
    model(torch.zeros(1, 3, image_size, image_size))
    for h in hooks:
        h.remove()
    rows = [{"stage": "Entrada: imagen RGB normalizada", "output": (3, image_size, image_size), "params": 0}]
    for name, _, mods in stages:
        rows.append({"stage": name, "output": shapes[name],
                     "params": sum(count_parameters(m) for m in mods)})
    return rows


def build_model(name: str, params: dict, num_classes: int = 5,
                weights_path: str | None = None) -> nn.Module:
    """Construye un modelo a partir de su nombre y de sus hiperparámetros de arquitectura."""
    if name == "cnn":
        return CustomCNN(params["channels"], params["dropout"], num_classes)
    if name == "finetune":
        return TransferResNet18(weights_path, params["dropout"], num_classes)
    raise ValueError(f"Modelo desconocido: {name}")

"""Dataset, transformaciones y dataloaders del Módulo 2.

Todos los modelos (regresión logística, CNN desde cero y ajuste fino) leen las mismas
particiones (train.csv, val.csv, test.csv) con las mismas transformaciones de evaluación,
como exige la regla de comparación justa. El aumento de datos solo se aplica en train.

Caché de imágenes: las fotos originales llegan a 12 MP y leerlas en cada época es lento.
`export_image_cache` guarda una copia JPEG con el lado corto reducido a `cache_short_side`
(se conserva la proporción, así que Resize y CenterCrop siguen siendo opciones válidas).
Las rutas de la caché se derivan de la ruta original, de modo que los CSV de partición no
cambian y sus SHA-256 en metadata.json siguen siendo válidos.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Media y desviación de ImageNet: necesarias para los pesos preentrenados. Se usan también
# en la CNN desde cero para que todos los modelos vean exactamente la misma entrada.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------- lectura

def load_rgb(path: str | Path) -> Image.Image:
    """Abre una imagen respetando la orientación EXIF (los celulares la guardan ahí)."""
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def cache_path(raw_path: str, cfg: dict) -> Path:
    """Ruta de la copia en caché: <cache_dir>/<clase>/<nombre>.jpg."""
    p = Path(raw_path)
    return Path(cfg["cache_dir"]) / p.parent.name / f"{p.stem}.jpg"


def resolve_path(raw_path: str, cfg: dict) -> Path:
    """Usa la caché si existe; si no, la imagen original."""
    cached = cache_path(raw_path, cfg)
    return cached if cached.exists() else Path(raw_path)


def load_split(split: str, cfg: dict) -> pd.DataFrame:
    """Lee una partición (path, class, label, group) y agrega la ruta efectiva de lectura."""
    df = pd.read_csv(Path(cfg["processed_data_dir"]) / f"{split}.csv")
    df["file"] = [resolve_path(p, cfg).as_posix() for p in df["path"]]
    return df


def export_image_cache(paths: list[str], cfg: dict, overwrite: bool = False) -> pd.DataFrame:
    """Guarda copias reducidas (lado corto = cache_short_side) en JPEG.

    Devuelve una tabla con la ruta original, la de caché y los tamaños, para documentar
    cómo se obtuvieron los datos procesados.
    """
    short = cfg["cache_short_side"]
    rows = []
    for raw in paths:
        dst = cache_path(raw, cfg)
        if overwrite or not dst.exists():
            img = load_rgb(raw)
            w, h = img.size
            scale = short / min(w, h)
            if scale < 1:  # nunca se amplía
                img = img.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
            dst.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst, "JPEG", quality=cfg["cache_jpeg_quality"])
        with Image.open(dst) as im:
            cw, ch = im.size
        rows.append({"path": raw, "cache_path": dst.as_posix(), "width": cw, "height": ch,
                     "size_kb": round(dst.stat().st_size / 1024, 1)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- transformaciones

def _resize(cfg: dict) -> list:
    """Redimensionado común. 'stretch' deforma a size×size; 'center_crop' recorta al centro.

    Por defecto 'stretch': recortar al centro puede cortar manos o teléfono en fotos 4:3.
    """
    size = cfg["image_size"]
    if cfg.get("resize_mode", "stretch") == "center_crop":
        return [transforms.Resize(size), transforms.CenterCrop(size)]
    return [transforms.Resize((size, size))]


def eval_transform(cfg: dict) -> transforms.Compose:
    """Transformación de validación, prueba, extracción de embeddings e inferencia."""
    return transforms.Compose(_resize(cfg) + [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(cfg: dict, augment: dict | None = None) -> transforms.Compose:
    """Transformación de entrenamiento con aumento de datos (solo para train).

    `augment` sobrescribe cfg['augmentation'] y permite tratarlo como hiperparámetro.
    Con augment={'enabled': False} equivale a eval_transform.
    """
    aug = {**cfg["augmentation"], **(augment or {})}
    if not aug.get("enabled", True):
        return eval_transform(cfg)
    size = cfg["image_size"]
    ops = [transforms.RandomResizedCrop((size, size), scale=(aug["crop_scale_min"], 1.0),
                                        ratio=(3 / 4, 4 / 3))]
    if aug.get("hflip", False):
        ops.append(transforms.RandomHorizontalFlip())
    if aug.get("rotation", 0) > 0:
        ops.append(transforms.RandomRotation(aug["rotation"]))
    if aug.get("brightness", 0) > 0 or aug.get("contrast", 0) > 0:
        ops.append(transforms.ColorJitter(brightness=aug.get("brightness", 0),
                                          contrast=aug.get("contrast", 0)))
    return transforms.Compose(ops + [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def denormalize(x: torch.Tensor) -> np.ndarray:
    """Tensor normalizado (3, H, W) -> imagen (H, W, 3) en [0, 1] para graficar."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x.detach().cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


# ------------------------------------------------------------------------------ dataset

class ImageCSVDataset(Dataset):
    """Imágenes de una partición. Devuelve (tensor, etiqueta)."""

    def __init__(self, df: pd.DataFrame, transform):
        self.files = df["file"].tolist()
        self.paths = df["path"].tolist()  # ruta original: identifica la imagen en los resultados
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        return self.transform(load_rgb(self.files[i])), self.labels[i]


def subsample_per_class(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Toma n imágenes por clase (modo demostración). n=None deja la partición completa."""
    if not n:
        return df
    n = min(n, int(df["label"].value_counts().min()))
    return df.groupby("label").sample(n=n, random_state=seed).sort_index()


def _seed_worker(worker_id: int) -> None:
    """Semilla de cada proceso del DataLoader derivada de la semilla de torch."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    import random
    random.seed(s)


def get_dataloaders(cfg: dict, seed: int, augment: dict | None = None,
                    batch_size: int | None = None, per_class: int | None = None,
                    splits=SPLITS) -> dict[str, DataLoader]:
    """DataLoaders de train (barajado y con aumento), val y test (en orden, sin aumento).

    El generador sembrado hace reproducible el orden de los lotes y el aumento aleatorio.
    `per_class` reduce cada partición a n imágenes por clase (modo --demo).
    """
    bs = batch_size or cfg["batch_size"]
    loaders = {}
    for split in splits:
        df = subsample_per_class(load_split(split, cfg), per_class, seed)
        is_train = split == "train"
        # Solo entrenamiento usa procesos auxiliares: validación y prueba son pequeñas, no se
        # barajan ni se aumentan, y cada proceso auxiliar reserva varios GB de memoria al
        # cargar PyTorch y CUDA. El resultado es idéntico con o sin procesos auxiliares.
        workers = cfg.get("num_workers", 0) if is_train else 0
        ds = ImageCSVDataset(df, train_transform(cfg, augment) if is_train else eval_transform(cfg))
        g = torch.Generator()
        g.manual_seed(seed)
        loaders[split] = DataLoader(
            ds, batch_size=bs, shuffle=is_train, num_workers=workers,
            pin_memory=torch.cuda.is_available(), worker_init_fn=_seed_worker, generator=g,
            persistent_workers=workers > 0,
        )
    return loaders

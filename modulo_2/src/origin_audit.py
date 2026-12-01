"""Auditoría del origen de las imágenes: patrón de nombre, resolución y metadatos EXIF.

El artículo (Afridi et al., 2025) afirma que todas las fotos se tomaron en octubre de
2024 con un iPhone 11 y un Moto Edge 50 Fusion. Esta auditoría contrasta esa afirmación
con lo que traen los archivos: los celulares guardan marca, modelo y fecha en EXIF.
"""
import re

import pandas as pd
from PIL import Image
from PIL.ExifTags import TAGS

PATTERNS = [
    (r"img_\d+\.jpg", "img_<n>.jpg"),
    (r"\d{4}-\d{2}-\d{4}-\d{2}-\d{2}\.png", "AAAA-MM-DDhh-mm-ss.png"),
    (r"Screenshot_.*", "Screenshot_*"),
    (r"IMG_.*", "IMG_* (celular)"),
    (r"photo_.*", "photo_* (celular)"),
]


def name_pattern(name: str) -> str:
    """Clasifica el nombre del archivo en un patrón reconocible."""
    for regex, label in PATTERNS:
        if re.fullmatch(regex, name):
            return label
    return "otro"


def read_exif(path: str) -> dict:
    """Marca, modelo y fecha (AAAA-MM) del EXIF; vacío si la imagen no trae EXIF."""
    with Image.open(path) as im:
        exif = {TAGS.get(k, k): v for k, v in im.getexif().items()}
    camera = f"{str(exif.get('Make', '')).strip()} {str(exif.get('Model', '')).strip()}".strip()
    date = str(exif.get("DateTime", ""))[:7].replace(":", "-")
    return {"camera": camera or "(sin EXIF)", "exif_month": date or "-"}


def audit_origin(inventory: pd.DataFrame) -> pd.DataFrame:
    """Agrega patrón de nombre, resolución, cámara y mes EXIF a cada imagen del inventario."""
    df = inventory[["path", "class", "width", "height"]].copy()
    df["path"] = df["path"].str.replace("\\", "/", regex=False)
    df["resolution"] = df["width"].astype(str) + "x" + df["height"].astype(str)
    df["pattern"] = df["path"].str.rsplit("/", n=1).str[-1].map(name_pattern)
    exif = pd.DataFrame([read_exif(p) for p in df["path"]], index=df.index)
    df = pd.concat([df, exif], axis=1)
    df["origin"] = "otro"
    df.loc[df["pattern"].eq("img_<n>.jpg") & df["resolution"].eq("640x480"),
           "origin"] = "640x480 img_<n> sin EXIF"
    df.loc[df["camera"].ne("(sin EXIF)"), "origin"] = "celular con EXIF"
    df.loc[df["pattern"].eq("AAAA-MM-DDhh-mm-ss.png"), "origin"] = "683x384 fechadas 2019"
    return df

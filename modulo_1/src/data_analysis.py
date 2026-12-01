"""Utilidades comunes del módulo 1: rutas, configuración y hashes."""
import hashlib
import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "modulo_1" / "config.json"


def load_config(path: str | Path | None = None) -> dict:
    """Lee la configuración del módulo sin depender del directorio actual."""
    config_path = Path(path) if path is not None else CONFIG_PATH
    if not config_path.is_absolute():
        config_path = ROOT_DIR / config_path
    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def resolve_path(value: str | Path) -> Path:
    """Convierte una ruta relativa al repositorio en una ruta absoluta."""
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path


def ensure_directories(config: dict) -> dict[str, Path]:
    """Crea y devuelve los directorios de trabajo declarados en la configuración."""
    keys = (
        "raw_data_dir",
        "processed_data_dir",
        "results_dir",
        "figures_dir",
        "models_dir",
    )
    directories = {}
    for key in keys:
        directory = resolve_path(config[key])
        directory.mkdir(parents=True, exist_ok=True)
        directories[key] = directory
    return directories


def sha256_file(path: str | Path) -> str:
    """Calcula el SHA-256 de un archivo."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

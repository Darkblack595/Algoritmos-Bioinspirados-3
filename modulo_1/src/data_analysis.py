"""Utilidades comunes del módulo 1: rutas, configuración y hashes."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "modulo_1" / "config.json"


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    """Lee la configuración del módulo sin depender del directorio actual.

    ``overrides`` acepta cadenas ``clave.subclave=valor`` (por ejemplo
    ``neural.mlp.hidden=128``) para cambiar parámetros desde la línea de
    comandos sin editar archivos. El valor se interpreta como JSON cuando es
    posible (números, listas, true/false) y como texto en otro caso.
    """
    config_path = Path(path) if path is not None else CONFIG_PATH
    if not config_path.is_absolute():
        config_path = ROOT_DIR / config_path
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    for item in overrides or []:
        apply_override(config, item)
    return config


def apply_override(config: dict, item: str) -> None:
    """Aplica una asignación ``a.b.c=valor`` sobre el diccionario de configuración."""
    if "=" not in item:
        raise ValueError(f"Formato inválido para --set: {item!r}. Usa clave=valor.")
    key, raw_value = item.split("=", 1)
    try:
        value = json.loads(raw_value)
    except json.JSONDecodeError:
        value = raw_value
    parts = key.strip().split(".")
    node = config
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            raise KeyError(f"La clave {key!r} no existe en la configuración.")
        node = node[part]
    if parts[-1] not in node:
        raise KeyError(f"La clave {key!r} no existe en la configuración.")
    node[parts[-1]] = value
    print(f"[config] {key} = {value!r}")


def add_common_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Argumentos compartidos por todos los scripts del módulo."""
    parser.add_argument("--config", default=None, help="Ruta a un config.json alternativo.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="CLAVE=VALOR",
        help="Cambia un parámetro sin editar archivos, p. ej. --set neural.mlp.hidden=128",
    )
    return parser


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


def route_name(route_id: str, config: dict) -> str:
    """Nombre legible de una ruta a partir de los códigos DIVIPOLA."""
    names = config.get("divipola", {}).get("municipios", {})
    origin, destination = route_id.split("->")
    return f"{names.get(origin, origin)} → {names.get(destination, destination)}"


def pair_key(route_id: str) -> str:
    """Clave del par de rutas (ida y regreso comparten la misma clave)."""
    return "-".join(sorted(route_id.split("->")))

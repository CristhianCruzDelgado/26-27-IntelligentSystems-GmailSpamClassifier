"""
Rutas del proyecto y convención de ficheros por cuenta de Gmail, comunes a todos los módulos.

Entrada: ninguna (se calculan a partir de la ubicación del repositorio).
Salida: directorios de datos, resultados y secretos; las rutas de los ficheros de cada cuenta
(token, correos, etiquetas y resultados) y el validador del nombre de cuenta de --account.
"""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
SECRETS_DIR = ROOT / "secrets"
GMAIL_DIR = ROOT / "data" / "gmail"
PREDICTIONS_DIR = RESULTS_DIR / "gmail"


def account_name(value: str) -> str:
    """argparse type of --account: a local label used in file names."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise argparse.ArgumentTypeError("use only letters, digits, '_' or '-'")
    return value


def token_path(account: str) -> Path:
    return SECRETS_DIR / f"token_{account}.json"


def emails_path(account: str) -> Path:
    return GMAIL_DIR / f"{account}.jsonl"


def labels_path(account: str) -> Path:
    return GMAIL_DIR / f"labels_{account}.csv"


def predictions_path(account: str) -> Path:
    return PREDICTIONS_DIR / f"{account}.jsonl"

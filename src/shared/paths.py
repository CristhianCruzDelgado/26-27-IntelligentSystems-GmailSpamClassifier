"""
Rutas del proyecto y convención de ficheros por cuenta de Gmail, comunes a todos los módulos.

Entrada: ninguna (se calculan a partir de la ubicación del repositorio).
Salida: directorios de datos, resultados (de los corpus y de Gmail) y secretos; las rutas de los ficheros de cada cuenta
(token, correos, etiquetas, resultados y etiquetas aplicadas en Gmail) y la validación del nombre de cuenta.
"""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset"
RESULTS_DIR = ROOT / "results"
# Results on the corpora of dataset/ (modeling) and on the real Gmail emails of data/ (retraining, classification)
DATASET_RESULTS_DIR = RESULTS_DIR / "dataset"
MODELS_DIR = DATASET_RESULTS_DIR / "models"
DATA_RESULTS_DIR = RESULTS_DIR / "data"
RETRAINED_MODELS_DIR = DATA_RESULTS_DIR / "models"
PREDICTIONS_DIR = DATA_RESULTS_DIR / "predictions"
SECRETS_DIR = ROOT / "secrets"
GMAIL_DIR = ROOT / "data" / "gmail"


def valid_account(value: str) -> bool:
    """An account name is a local label used in file names."""
    return re.fullmatch(r"[A-Za-z0-9_-]+", value) is not None


def account_name(value: str) -> str:
    """argparse type of --account."""
    if not valid_account(value):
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


def applied_path(account: str) -> Path:
    """Classes already applied as Gmail labels."""
    return PREDICTIONS_DIR / f"applied_{account}.jsonl"

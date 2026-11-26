"""
Lectura y escritura de los datos locales de cada cuenta de Gmail y modelos usados.

Entrada: data/gmail/<cuenta>.jsonl (correos del conector) y data/gmail/labels_<cuenta>.csv
(etiquetas revisadas a mano, columnas id,label con label Spam, Finanzas, Trabajo, Soporte u Otros).
Salida: listas de cuentas, correos, etiquetas y resultados (results/gmail/<cuenta>.jsonl), y las
rutas de los modelos bilingües de las dos etapas (spam y categoría), originales o reentrenados.
"""

import csv
import json
from pathlib import Path

from src.modeling.categories import CATEGORIES
from src.shared.paths import GMAIL_DIR, MODELS_DIR, labels_path

LABELS = ("Spam", *CATEGORIES)
SPAM_MODEL = MODELS_DIR / "both_logistic_regression.joblib"
RETRAIN_RECORD = MODELS_DIR / "both_retrain_gmail.json"


def model_paths(retrained: bool = False) -> tuple[Path, Path]:
    """Spam and category models of the bilingual scenario; retrained ones end in _gmail."""
    suffix = "_gmail" if retrained else ""
    paths = (MODELS_DIR / f"{SPAM_MODEL.stem}{suffix}.joblib",
             next(MODELS_DIR.glob(f"both_*_category{suffix}.joblib"), None))
    if not all(p and p.exists() for p in paths):
        raise SystemExit("Models not found: run " + ("src.classification.retrain" if retrained
                                                    else "src.modeling.run and src.modeling.categories") + " first.")
    return paths


def accounts() -> list[str]:
    """Accounts with downloaded emails."""
    return sorted(p.stem for p in GMAIL_DIR.glob("*.jsonl"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def read_labels(account: str) -> dict[str, str]:
    """Manually reviewed labels of an account: message id -> class (Spam or a ham category)."""
    path = labels_path(account)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {row["id"]: row["label"] for row in csv.DictReader(f) if row["label"] in LABELS}

"""
Lectura y escritura de los datos locales de cada cuenta de Gmail y modelos usados.

Entrada: data/gmail/<cuenta>.jsonl (correos del conector) y data/gmail/labels_<cuenta>.csv
(etiquetas revisadas a mano, columnas id,label con label Spam, Finanzas, Trabajo, Soporte u Otros).
Salida: listas de cuentas, correos, etiquetas y resultados (results/data/predictions/<cuenta>.jsonl),
los correos clasificados con su clase final y su estado de revisión (reviewed si tienen etiqueta manual),
el umbral de revisión por defecto, la fecha y las cuentas del último reentrenamiento,
y las rutas de los modelos bilingües de las dos etapas (spam y categoría): los originales de
results/dataset/models/ o los reentrenados de results/data/models/.
"""

import csv
import json
from datetime import datetime
from pathlib import Path

from src.modeling.categories import CATEGORIES
from src.shared.paths import GMAIL_DIR, MODELS_DIR, RETRAINED_MODELS_DIR, emails_path, labels_path, predictions_path

LABELS = ("Spam", *CATEGORIES)
REVIEW_THRESHOLD = 0.5   # below this confidence an email is not labelled automatically
SPAM_MODEL = MODELS_DIR / "both_logistic_regression.joblib"
RETRAINED_SPAM_MODEL = RETRAINED_MODELS_DIR / "spam.joblib"
RETRAINED_CATEGORY_MODEL = RETRAINED_MODELS_DIR / "category.joblib"
RETRAIN_RECORD = RETRAINED_MODELS_DIR / "retrain.json"


def model_paths(retrained: bool = False) -> tuple[Path, Path]:
    """Spam and category models of the bilingual scenario: the originals or the ones retrained with Gmail."""
    if retrained:
        paths = (RETRAINED_SPAM_MODEL, RETRAINED_CATEGORY_MODEL)
    else:
        paths = (SPAM_MODEL, next(MODELS_DIR.glob("both_*_category.joblib"), None))
    if not all(p and p.exists() for p in paths):
        raise SystemExit("Models not found: run " + ("src.classification.retrain" if retrained
                                                    else "src.modeling.run and src.modeling.categories") + " first.")
    return paths


def has_retrained_models() -> bool:
    return RETRAINED_SPAM_MODEL.exists() and RETRAINED_CATEGORY_MODEL.exists()


def retrain_info() -> dict | None:
    """Date of the retrained models and the accounts whose labels they used, if they exist."""
    if not (has_retrained_models() and RETRAIN_RECORD.exists()):
        return None
    return {"date": datetime.fromtimestamp(RETRAIN_RECORD.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
            "accounts": json.loads(RETRAIN_RECORD.read_text(encoding="utf-8"))["accounts"]}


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


def classified_emails(account: str) -> list[dict]:
    """Downloaded emails of `account` that already have a result, newest first, each with its result fields.
    `class` is the user's label if the email was reviewed, otherwise the predicted category; `status` is
    then `reviewed`, or the stored `auto` / `pending`."""
    results, labels = {r["id"]: r for r in read_jsonl(predictions_path(account))}, read_labels(account)
    emails = [{**e, **results[e["id"]]} for e in read_jsonl(emails_path(account)) if e["id"] in results]
    for e in emails:
        e["class"] = labels.get(e["id"], e["category"])
        e["status"] = "reviewed" if e["id"] in labels else e["status"]
    return sorted(emails, key=lambda e: e["date"], reverse=True)

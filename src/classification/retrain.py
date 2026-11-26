"""
Reentrenamiento de los dos modelos bilingües (spam y categoría) con correos de Gmail etiquetados a mano.

Uso: python -m src.classification.retrain
Entrada: dataset/splits/both/{train,test}.csv, los modelos originales de results/models/ (algoritmo,
hiperparámetros y umbral elegidos en la fase de modelado) y, de cada cuenta,
data/gmail/<cuenta>.jsonl con data/gmail/labels_<cuenta>.csv. Solo se usan etiquetas revisadas
a mano; las etiquetas de Gmail se ignoran.
Proceso: asigna cada correo etiquetado a prueba (20 %) o entrenamiento con un hash de su id,
de modo que nunca cambia de conjunto al añadir datos. Etapa de spam: entrena con el train del
corpus más el train de Gmail, igual que run.py. Etapa de categoría: lo mismo solo con correos
ham, igual que categories.py. No repite la búsqueda de hiperparámetros. Evalúa los modelos
originales y los reentrenados en la prueba del corpus y en la prueba de Gmail.
Salida: results/models/both_*_gmail.joblib (uno por etapa) y both_retrain_gmail.json con las
cuentas, el número de correos usados y las métricas (todo ignorado por git). Los modelos
originales no se modifican.
"""

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.modeling import categories
from src.modeling.categories import CategoryModel, evaluate_categories, ham_split
from src.modeling.common import SpamModel, evaluate, fit_vectorizer, load_split
from src.modeling.models import MODELS
from src.shared.paths import emails_path
from src.shared.text_cleaning import email_text

from .mailbox import RETRAIN_RECORD, accounts, model_paths, read_jsonl, read_labels

SCENARIO = "both"
TEST_PERCENT = 20


def in_test(message_id: str) -> bool:
    """Stable assignment: depends only on the message id."""
    return int(hashlib.sha256(message_id.encode()).hexdigest(), 16) % 100 < TEST_PERCENT


def labelled_gmail() -> pd.DataFrame:
    rows = []
    for account in accounts():
        labels = read_labels(account)
        rows += [{"account": account, "text": email_text(e["subject"], e["body"]), "label": labels[e["id"]],
                  "test": in_test(e["id"])} for e in read_jsonl(emails_path(account)) if e["id"] in labels]
    return pd.DataFrame(rows, columns=["account", "text", "label", "test"])


def retrain_spam(base: SpamModel, corpus: pd.DataFrame, gmail: pd.DataFrame) -> SpamModel:
    texts = pd.concat([corpus["text"], gmail["text"]], ignore_index=True)
    y = np.concatenate([corpus["y"].to_numpy(), (gmail["label"] == "Spam").astype(int).to_numpy()])
    return type(base)(fit_vectorizer(SCENARIO, texts), base.params, base.threshold).train(texts, y)


def retrain_category(base: CategoryModel, corpus: pd.DataFrame, gmail: pd.DataFrame) -> CategoryModel:
    gmail = gmail[gmail["label"] != "Spam"]
    algorithm = next(a for a in MODELS if a.name == base.name)
    return categories.train(algorithm, base.params, SCENARIO, pd.concat([corpus["text"], gmail["text"]]),
                            np.concatenate([corpus["y"].to_numpy(), gmail["label"].to_numpy()]))


def main() -> None:
    gmail = labelled_gmail()
    if gmail.empty:
        raise SystemExit("No labelled Gmail emails yet: label some with src.classification.label first.")
    gmail_train, gmail_test = gmail[~gmail["test"]], gmail[gmail["test"]]
    gmail_test_ham = gmail_test[gmail_test["label"] != "Spam"]
    spam_path, category_path = model_paths()
    base_spam, base_category = SpamModel.load(spam_path), CategoryModel.load(category_path)

    spam = retrain_spam(base_spam, load_split(SCENARIO, "train"), gmail_train)
    category = retrain_category(base_category, ham_split(SCENARIO, "train"), gmail_train)
    spam.save(spam_path.with_name(f"{spam_path.stem}_gmail.joblib"))
    category.save(category_path.with_name(f"{category_path.stem}_gmail.joblib"))

    corpus_test, corpus_test_ham = load_split(SCENARIO, "test"), ham_split(SCENARIO, "test")
    gmail_y = (gmail_test["label"] == "Spam").astype(int).to_numpy()
    metrics = {}
    for name, s, c in (("original", base_spam, base_category), ("retrained", spam, category)):
        metrics[name] = {"spam": {"corpus_test": evaluate(corpus_test["y"].to_numpy(), s.predict(corpus_test["text"]))},
                         "category": {"corpus_test": evaluate_categories(corpus_test_ham["y"].to_numpy(),
                                                                         c.predict(corpus_test_ham["text"]))}}
        if len(gmail_test):
            metrics[name]["spam"]["gmail_test"] = evaluate(gmail_y, s.predict(gmail_test["text"]))
        if len(gmail_test_ham):
            metrics[name]["category"]["gmail_test"] = evaluate_categories(gmail_test_ham["label"].to_numpy(),
                                                                          c.predict(gmail_test_ham["text"]))
    record = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "test_percent": TEST_PERCENT,
              "spam_model": {"file": spam_path.name, "params": base_spam.params, "threshold": base_spam.threshold},
              "category_model": {"file": category_path.name, "params": base_category.params},
              "accounts": sorted(gmail["account"].unique()),
              "gmail_train": gmail_train["label"].value_counts().to_dict(),
              "gmail_test": gmail_test["label"].value_counts().to_dict(), "metrics": metrics}
    RETRAIN_RECORD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    print(f"Accounts: {len(record['accounts'])}; Gmail emails: {len(gmail_train)} train, {len(gmail_test)} test.")
    for name, stages in metrics.items():
        for test, m in stages["spam"].items():
            print(f"{name:9} spam     on {test:11}: accuracy={m['accuracy']:.3f} precision={m['precision']:.3f} "
                  f"recall={m['recall']:.3f} f1={m['f1']:.3f}")
        for test, m in stages["category"].items():
            print(f"{name:9} category on {test:11}: accuracy={m['accuracy']:.3f} macro_f1={m['macro_f1']:.3f}")
    print(f"Saved the retrained models (*_gmail.joblib) and {RETRAIN_RECORD.name}")


if __name__ == "__main__":
    main()

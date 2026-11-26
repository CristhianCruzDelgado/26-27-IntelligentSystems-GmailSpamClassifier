"""
Clasificación de los correos descargados por el conector de Gmail en dos etapas.

Uso: python -m src.classification.classify [--account <nombre> [--id <id>]] [--retrained]
Entrada: data/gmail/<cuenta>.jsonl de una cuenta (--account) o de todas las que haya, y los
modelos bilingües de results/models/: el de spam y el de categoría (o los reentrenados).
Proceso: une asunto y cuerpo, aplica la misma limpieza y vectorización que en el entrenamiento,
decide spam o ham y, si es ham, asigna Finanzas, Trabajo, Soporte u Otros. Solo clasifica los
correos que aún no tienen resultado (incremental). No modifica Gmail.
Salida: results/gmail/<cuenta>.jsonl, una línea por correo con id, label (spam/ham),
spam_probability, category y model; sin asunto ni cuerpo. Con --id muestra ese correo.
"""

import argparse
import time
from collections import Counter

from src.modeling.categories import CategoryModel
from src.modeling.common import SpamModel, decide
from src.shared.paths import account_name, emails_path, predictions_path
from src.shared.text_cleaning import email_text

from .mailbox import accounts, append_jsonl, model_paths, read_jsonl


def classify(spam_model: SpamModel, category_model: CategoryModel, model_name: str, emails: list[dict]) -> list[dict]:
    """spam_probability is the spam model's estimated probability of spam; the email is spam when it
    reaches the threshold chosen in cross-validation. Ham emails then get a category."""
    texts = [email_text(e["subject"], e["body"]) for e in emails]
    scores = spam_model.score(texts)
    is_spam = decide(scores, spam_model.threshold)
    ham = [t for t, spam in zip(texts, is_spam) if not spam]
    categories = iter(category_model.predict(ham) if ham else [])
    return [{"id": e["id"], "label": "spam" if spam else "ham", "spam_probability": round(float(s), 4),
             "category": "Spam" if spam else str(next(categories)), "model": model_name}
            for e, s, spam in zip(emails, scores, is_spam)]


def classify_account(models: tuple, model_name: str, account: str, message_id: str | None) -> None:
    emails = read_jsonl(emails_path(account))
    if message_id:
        emails = [e for e in emails if e["id"] == message_id]
        if not emails:
            raise SystemExit(f"Message {message_id} not found in {emails_path(account).name}.")
    output = predictions_path(account)
    done = {r["id"]: r for r in read_jsonl(output)}
    pending = [e for e in emails if e["id"] not in done]
    start = time.perf_counter()
    rows = classify(*models, model_name, pending) if pending else []
    append_jsonl(output, rows)
    if message_id:
        r = rows[0] if rows else done[message_id]
        print(f"{r['id']}: {r['category']} (spam probability {r['spam_probability']:.3f}, {r['model']} models)")
    else:
        counts = ", ".join(f"{c} {n}" for c, n in Counter(r["category"] for r in rows).most_common())
        print(f"{account}: {len(rows)} new emails classified in {time.perf_counter() - start:.2f} s "
              f"({counts or 'none'}); {len(done)} already classified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify downloaded Gmail emails: spam or a ham category.")
    parser.add_argument("--account", type=account_name, help="account to classify (default: every account)")
    parser.add_argument("--id", help="classify only this message id (requires --account)")
    parser.add_argument("--retrained", action="store_true", help="use the models retrained with Gmail emails")
    args = parser.parse_args()
    if args.id and not args.account:
        parser.error("--id requires --account")

    spam_path, category_path = model_paths(args.retrained)
    models = (SpamModel.load(spam_path), CategoryModel.load(category_path))
    names = [args.account] if args.account else accounts()
    if not names:
        raise SystemExit("No downloaded emails found in data/gmail/.")
    for account in names:
        classify_account(models, "retrained" if args.retrained else "original", account, args.id)


if __name__ == "__main__":
    main()

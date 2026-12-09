"""
Clasificación de los correos descargados por el conector de Gmail en dos etapas.

Uso: python -m src.classification.classify [--account <nombre> [--id <id>]] [--retrained] [--show]
     [--review-threshold P] [--reclassify]
Entrada: data/gmail/<cuenta>.jsonl de una cuenta (--account) o de todas las que haya, y los
modelos bilingües de results/dataset/models/: el de spam y el de categoría (o los
reentrenados de results/data/models/).
Proceso: une asunto y cuerpo, aplica la misma limpieza y vectorización que en el entrenamiento,
decide spam o ham y, si es ham, asigna Finanzas, Trabajo, Soporte u Otros. La confianza es la
probabilidad estimada de la clase asignada; por debajo del umbral de revisión el correo queda
pendiente (pending) y no se etiqueta en Gmail. Solo clasifica los correos que aún no tienen resultado
(incremental); con --reclassify descarta antes los resultados de la cuenta y vuelve a clasificar todos
sus correos (por ejemplo tras reentrenar), sin tocar las etiquetas manuales. No modifica Gmail.
Salida: results/data/predictions/<cuenta>.jsonl, una línea por correo con id, classified_at (fecha),
label (spam/ham), spam_probability, category, confidence, status (auto o pending) y model; sin asunto ni
cuerpo. Con --id muestra ese correo; con --show
muestra en la terminal, sin guardarlo, la clase de cada correo de la cuenta junto a su remitente y
asunto, para revisar a ojo si acierta.
"""

import argparse
import time
from collections import Counter
from datetime import datetime, timezone

from src.modeling.common import CategoryModel, SpamModel, decide
from src.shared.paths import account_name, emails_path, predictions_path
from src.shared.text_cleaning import email_text

from .mailbox import REVIEW_THRESHOLD, accounts, append_jsonl, classified_emails, model_paths, read_jsonl


def classify(spam_model: SpamModel, category_model: CategoryModel, model_name: str, emails: list[dict],
             review_threshold: float = REVIEW_THRESHOLD) -> list[dict]:
    """spam_probability is the spam model's estimated probability of spam; the email is spam when it
    reaches the threshold chosen in cross-validation. Ham emails then get a category. confidence is the
    probability of the assigned class: P(spam), or P(ham) x P(category) for ham emails."""
    texts = [email_text(e["subject"], e["body"]) for e in emails]
    scores = spam_model.score(texts)
    is_spam = decide(scores, spam_model.threshold)
    ham = [t for t, spam in zip(texts, is_spam) if not spam]
    categories = zip(*category_model.predict_proba(ham)) if ham else iter([])
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for e, s, spam in zip(emails, scores, is_spam):
        if spam:
            category, confidence = "Spam", s
        else:
            category, p = next(categories)
            category, confidence = str(category), (1 - s) * p
        rows.append({"id": e["id"], "classified_at": now, "label": "spam" if spam else "ham",
                     "spam_probability": round(float(s), 4), "category": category,
                     "confidence": round(float(confidence), 4),
                     "status": "auto" if confidence >= review_threshold else "pending", "model": model_name})
    return rows


def load_models(retrained: bool) -> tuple[SpamModel, CategoryModel, str]:
    """Spam model, category model and the name stored with each result."""
    spam_path, category_path = model_paths(retrained)
    return SpamModel.load(spam_path), CategoryModel.load(category_path), "retrained" if retrained else "original"


def classify_new(models: tuple, account: str, emails: list[dict],
                 review_threshold: float = REVIEW_THRESHOLD) -> tuple[dict, list[dict]]:
    """Classifies and saves the emails without a result; returns the previous results by id and the new ones."""
    output = predictions_path(account)
    done = {r["id"]: r for r in read_jsonl(output)}
    pending = [e for e in emails if e["id"] not in done]
    rows = classify(*models, pending, review_threshold) if pending else []
    append_jsonl(output, rows)
    return done, rows


def reclassify(models: tuple, account: str, review_threshold: float = REVIEW_THRESHOLD) -> list[dict]:
    """Discards the account's results and classifies all its emails again; manual labels are kept."""
    predictions_path(account).unlink(missing_ok=True)
    return classify_new(models, account, read_jsonl(emails_path(account)), review_threshold)[1]


def classify_account(models: tuple, account: str, message_id: str | None, show: bool = False,
                     review_threshold: float = REVIEW_THRESHOLD, again: bool = False) -> None:
    if again and not message_id:
        predictions_path(account).unlink(missing_ok=True)
    emails = read_jsonl(emails_path(account))
    if message_id:
        emails = [e for e in emails if e["id"] == message_id]
        if not emails:
            raise SystemExit(f"Message {message_id} not found in {emails_path(account).name}.")
    start = time.perf_counter()
    done, rows = classify_new(models, account, emails, review_threshold)
    if show and not message_id:
        for e in classified_emails(account):
            print(f"{e['class']:8} {e['confidence']:.2f} {e['status']:8} | {e['from'][:30]:30} | {e['subject'][:70]}")
    if message_id:
        r = rows[0] if rows else done[message_id]
        print(f"{r['id']}: {r['category']} (confidence {r['confidence']:.3f}, {r['status']}; "
              f"spam probability {r['spam_probability']:.3f}, {r['model']} models)")
    else:
        counts = ", ".join(f"{c} {n}" for c, n in Counter(r["category"] for r in rows).most_common())
        pending = sum(r["status"] == "pending" for r in rows)
        print(f"{account}: {len(rows)} new emails classified in {time.perf_counter() - start:.2f} s "
              f"({counts or 'none'}; {pending} pending review); {len(done)} already classified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify downloaded Gmail emails: spam or a ham category.")
    parser.add_argument("--account", type=account_name, help="account to classify (default: every account)")
    parser.add_argument("--id", help="classify only this message id (requires --account)")
    parser.add_argument("--retrained", action="store_true", help="use the models retrained with Gmail emails")
    parser.add_argument("--show", action="store_true",
                        help="print each email's class with its sender and subject (terminal only, not saved)")
    parser.add_argument("--review-threshold", type=float, default=REVIEW_THRESHOLD,
                        help=f"below this confidence an email stays pending review (default {REVIEW_THRESHOLD})")
    parser.add_argument("--reclassify", action="store_true",
                        help="discard the previous results and classify every email again (manual labels are kept)")
    args = parser.parse_args()
    if args.id and not args.account:
        parser.error("--id requires --account")

    models = load_models(args.retrained)
    names = [args.account] if args.account else accounts()
    if not names:
        raise SystemExit("No downloaded emails found in data/gmail/.")
    for account in names:
        classify_account(models, account, args.id, args.show, args.review_threshold, args.reclassify)


if __name__ == "__main__":
    main()

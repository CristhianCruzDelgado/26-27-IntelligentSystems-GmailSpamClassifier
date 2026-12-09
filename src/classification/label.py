"""
Etiquetado manual de los correos descargados de una cuenta (Spam o categoría), para reentrenar.

Uso: python -m src.classification.label --account <nombre> [--limit N]
Entrada: data/gmail/<cuenta>.jsonl y, si existe, data/gmail/labels_<cuenta>.csv.
Proceso: muestra en la terminal remitente, asunto y comienzo del cuerpo de cada correo aún sin
etiquetar y pide su clase: Spam, Finanzas, Trabajo, Soporte u Otros. No muestra la predicción del modelo para no sesgar la revisión
ni usa las etiquetas de Gmail. Los correos se presentan en un orden pseudoaleatorio fijo (hash de
su id, independiente del reparto entrenamiento/prueba de retrain.py), de modo que cualquier prefijo
revisado es una muestra aleatoria del buzón y no solo los más recientes. Con --limit N se detiene
tras etiquetar N correos en esta sesión (los saltados no cuentan). Se puede interrumpir y reanudar
en cualquier momento: la siguiente sesión continúa la misma muestra.
Salida: data/gmail/labels_<cuenta>.csv (columnas id,label), una fila por correo revisado.
"""

import argparse
import csv
import hashlib

from src.shared.paths import account_name, emails_path, labels_path

from .mailbox import read_jsonl, read_labels

PREVIEW_CHARS = 600
ANSWERS = {"s": "Spam", "f": "Finanzas", "t": "Trabajo", "p": "Soporte", "o": "Otros"}
PROMPT = " / ".join(f"{k} = {v}" for k, v in ANSWERS.items()) + " / k = skip for now / q = quit"


def review_order(message_id: str) -> str:
    """Fixed pseudo-random position; salted so it is unrelated to retrain's train/test split."""
    return hashlib.sha256(f"label-order:{message_id}".encode()).hexdigest()


def pending_emails(account: str) -> list[dict]:
    """Emails of `account` without a label, in review order."""
    labelled = read_labels(account)
    return sorted((e for e in read_jsonl(emails_path(account)) if e["id"] not in labelled),
                  key=lambda e: review_order(e["id"]))


def save_label(account: str, message_id: str, label: str) -> None:
    path = labels_path(account)
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["id", "label"])
        writer.writerow([message_id, label])


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Manually label downloaded emails (Spam or a ham category).")
    parser.add_argument("--account", required=True, type=account_name)
    parser.add_argument("--limit", type=positive_int,
                        help="stop after labelling this many emails in this session (default: all pending)")
    args = parser.parse_args()
    account, limit = args.account, args.limit

    pending = pending_emails(account)
    goal = len(pending) if limit is None else min(limit, len(pending))
    print(f"{len(pending)} emails pending ({len(read_labels(account))} already labelled); labelling up to {goal} now. "
          f"Answers: {PROMPT}")
    done = 0
    for email in pending:
        if done == goal:
            break
        print(f"\n[{done + 1}/{goal}] From: {email['from']}\nSubject: {email['subject']}\n\n"
              f"{email['body'][:PREVIEW_CHARS]}")
        answer = ""
        while answer not in (*ANSWERS, "k", "q"):
            answer = input(f"{'/'.join(ANSWERS)}/k/q> ").strip().lower()
        if answer == "q":
            break
        if answer in ANSWERS:
            save_label(account, email["id"], ANSWERS[answer])
            done += 1
    print(f"{done} labelled in this session; labels saved to {labels_path(account).name}")


if __name__ == "__main__":
    main()

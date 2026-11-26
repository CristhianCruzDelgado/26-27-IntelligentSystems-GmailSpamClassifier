"""
Etiquetado manual de los correos descargados de una cuenta (Spam o categoría), para reentrenar.

Uso: python -m src.classification.label --account <nombre>
Entrada: data/gmail/<cuenta>.jsonl y, si existe, data/gmail/labels_<cuenta>.csv.
Proceso: muestra en la terminal remitente, asunto y comienzo del cuerpo de cada correo aún sin
etiquetar y pide su clase: Spam, Finanzas, Trabajo, Soporte u Otros. No muestra la predicción del modelo para no sesgar la revisión
ni usa las etiquetas de Gmail. Se puede interrumpir y reanudar en cualquier momento.
Salida: data/gmail/labels_<cuenta>.csv (columnas id,label), una fila por correo revisado.
"""

import argparse
import csv

from src.shared.paths import account_name, emails_path, labels_path

from .mailbox import read_jsonl, read_labels

PREVIEW_CHARS = 600
ANSWERS = {"s": "Spam", "f": "Finanzas", "t": "Trabajo", "p": "Soporte", "o": "Otros"}
PROMPT = " / ".join(f"{k} = {v}" for k, v in ANSWERS.items()) + " / k = skip for now / q = quit"


def main() -> None:
    parser = argparse.ArgumentParser(description="Manually label downloaded emails (Spam or a ham category).")
    parser.add_argument("--account", required=True, type=account_name)
    account = parser.parse_args().account

    labelled = read_labels(account)
    pending = [e for e in read_jsonl(emails_path(account)) if e["id"] not in labelled]
    print(f"{len(pending)} emails to review ({len(labelled)} already labelled). Answers: {PROMPT}")
    path = labels_path(account)
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["id", "label"])
        for n, email in enumerate(pending, 1):
            print(f"\n[{n}/{len(pending)}] From: {email['from']}\nSubject: {email['subject']}\n\n"
                  f"{email['body'][:PREVIEW_CHARS]}")
            answer = ""
            while answer not in (*ANSWERS, "k", "q"):
                answer = input(f"{'/'.join(ANSWERS)}/k/q> ").strip().lower()
            if answer == "q":
                break
            if answer in ANSWERS:
                writer.writerow([email["id"], ANSWERS[answer]])
                f.flush()
    print(f"Labels saved to {path.name}")


if __name__ == "__main__":
    main()

"""
Aplicación en Gmail de la clase de cada correo clasificado, como etiqueta "Mail sorter/<clase>".

Uso: python -m src.classification.apply --account <nombre>
Entrada: los correos clasificados de la cuenta (resultados y etiquetas manuales) y el registro local de
lo ya aplicado.
Proceso: para cada correo que no está pendiente de revisión y cuya clase aún no está aplicada, pone la
etiqueta de su clase y quita las demás del clasificador en una sola llamada, de modo que repetir o
interrumpir no duplica etiquetas; un reetiquetado manual sustituye la etiqueta anterior. La etiqueta es
la marca de procesado: no se marca como leído ni se mueve ni se borra nada. Los correos que ya no existen
en Gmail se saltan.
relabel guarda la clase elegida por el usuario (data/gmail/labels_<cuenta>.csv) y, si el correo ya
estaba etiquetado en Gmail, sustituye allí la etiqueta.
Salida: etiquetas en Gmail y results/data/predictions/applied_<cuenta>.jsonl (id y clase aplicada).
"""

import argparse

from googleapiclient.errors import HttpError

from src.gmail.auth import get_credentials
from src.gmail.client import GmailClient
from src.shared.paths import account_name, applied_path

from .label import save_label
from .mailbox import append_jsonl, classified_emails, read_jsonl

GMAIL_LABELS = {"Spam": "Mail sorter/Spam", "Finanzas": "Mail sorter/Finance", "Trabajo": "Mail sorter/Work",
                "Soporte": "Mail sorter/Support", "Otros": "Mail sorter/Other"}


def applied(account: str) -> dict[str, str]:
    """Class currently applied in Gmail to each message id (the last record wins)."""
    return {r["id"]: r["class"] for r in read_jsonl(applied_path(account))}


def apply(account: str, only: set[str] | None = None, client: GmailClient | None = None, report=print) -> int:
    """Applies the class of every email not pending review (or only of the ids in `only`) whose label is
    missing or outdated in Gmail; returns how many emails were labelled."""
    done = applied(account)
    todo = [e for e in classified_emails(account) if e["status"] != "pending" and done.get(e["id"]) != e["class"]
            and (only is None or e["id"] in only)]
    if not todo:
        return 0
    client = client or GmailClient(get_credentials(account))
    label_ids = {c: client.ensure_label(name) for c, name in GMAIL_LABELS.items()}
    labelled = 0
    for n, email in enumerate(todo, 1):
        try:
            client.set_label(email["id"], label_ids[email["class"]],
                             [i for c, i in label_ids.items() if c != email["class"]])
        except HttpError as error:
            if error.resp.status != 404:
                raise
            report(f"[{n}/{len(todo)}] {email['id']} no longer exists in Gmail; skipped")
            continue
        append_jsonl(applied_path(account), [{"id": email["id"], "class": email["class"]}])
        labelled += 1
        report(f"[{n}/{len(todo)}] {email['id']} → {GMAIL_LABELS[email['class']]}")
    return labelled


def relabel(account: str, message_id: str, label: str, report=print) -> None:
    """Saves the user's class for an email and, if its class was already applied in Gmail, replaces it there."""
    save_label(account, message_id, label)
    if message_id in applied(account):
        apply(account, {message_id}, report=report)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply each classified email's class as a Gmail label.")
    parser.add_argument("--account", required=True, type=account_name)
    account = parser.parse_args().account
    print(f"{account}: {apply(account)} emails labelled in Gmail; emails pending review were left out.")


if __name__ == "__main__":
    main()

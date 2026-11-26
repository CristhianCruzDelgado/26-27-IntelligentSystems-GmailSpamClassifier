"""
Descarga de los correos no leídos de una cuenta de Gmail a un fichero JSONL local.

Uso (desde la raíz del repositorio): python -m src.gmail.fetch_unread --account <nombre>
Entrada: el nombre local de la cuenta (letras, números, _ o -), su autorización (auth.py) y,
si existe, data/gmail/<nombre>.jsonl de una ejecución anterior.
Proceso: lista los no leídos, salta los ids ya guardados y descarga y normaliza el resto.
Cada correo se añade al fichero en cuanto se descarga, así que una ejecución interrumpida
se reanuda sin duplicar. No marca nada como leído ni modifica el buzón.
Salida: data/gmail/<nombre>.jsonl, un correo por línea con los campos de extract.normalize.
"""

import argparse
import json
from pathlib import Path

from src.shared.paths import GMAIL_DIR, ROOT, account_name, emails_path

from .auth import get_credentials
from .client import GmailClient
from .extract import normalize


def stored_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download unread Gmail emails to data/gmail/<account>.jsonl.")
    parser.add_argument("--account", required=True, type=account_name,
                        help="local name of the Gmail account; selects its token and output file")
    account = parser.parse_args().account
    output = emails_path(account)

    client = GmailClient(get_credentials(account))
    done = stored_ids(output)
    pending = [i for i in client.list_unread_ids() if i not in done]
    print(f"{len(pending)} new unread messages to download ({len(done)} already stored).")
    GMAIL_DIR.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as f:
        for n, message_id in enumerate(pending, 1):
            f.write(json.dumps(normalize(client.get_message(message_id)), ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{n}/{len(pending)}] {message_id}")
    print(f"Saved to {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

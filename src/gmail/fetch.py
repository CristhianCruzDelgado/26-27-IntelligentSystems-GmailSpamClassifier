"""
Descarga de los correos de una cuenta de Gmail (no leídos, o todos) a un fichero JSONL local.

Uso (desde la raíz del repositorio): python -m src.gmail.fetch --account <nombre> [--all] [--limit N]
Entrada: el nombre local de la cuenta (letras, números, _ o -), su autorización (auth.py) y,
si existe, data/gmail/<nombre>.jsonl de una ejecución anterior.
Proceso: lista los no leídos o, con --all, todos los recibidos (leídos o no; sin enviados ni
borradores; Spam y Papelera quedan fuera, como hace la API por defecto). Salta los ids ya
guardados y los ordena de forma pseudoaleatoria fija (hash del id), así que con --limit N descarga
una muestra aleatoria de N correos nuevos del buzón en lugar de solo los más recientes; una
ejecución posterior añade los N siguientes de la misma muestra. Cada correo se añade al fichero
en cuanto se descarga, así que una ejecución interrumpida se reanuda sin duplicar. No marca nada
como leído ni modifica el buzón.
Salida: data/gmail/<nombre>.jsonl, un correo por línea con los campos de extract.normalize.
"""

import argparse
import hashlib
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


def download_order(message_id: str) -> str:
    """Fixed pseudo-random position, so a limited download is a random sample of the mailbox."""
    return hashlib.sha256(f"fetch-order:{message_id}".encode()).hexdigest()


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def fetch(account: str, everything: bool = False, limit: int | None = None, report=print) -> int:
    """Downloads the new unread (or, with everything, received) emails of `account`; returns how many."""
    output = emails_path(account)
    client = GmailClient(get_credentials(account))
    done = stored_ids(output)
    listed = client.list_received_ids() if everything else client.list_unread_ids()
    pending = sorted((i for i in listed if i not in done), key=download_order)
    selected = pending[:limit]
    report(f"{len(listed)} {'received' if everything else 'unread'} messages listed, {len(done)} already stored; "
           f"downloading {len(selected)} of {len(pending)} new.")
    GMAIL_DIR.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as f:
        for n, message_id in enumerate(selected, 1):
            f.write(json.dumps(normalize(client.get_message(message_id)), ensure_ascii=False) + "\n")
            f.flush()
            report(f"[{n}/{len(selected)}] {message_id}")
    return len(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Gmail emails to data/gmail/<account>.jsonl.")
    parser.add_argument("--account", required=True, type=account_name,
                        help="local name of the Gmail account; selects its token and output file")
    parser.add_argument("--all", action="store_true",
                        help="every received email, read or unread (default: only unread)")
    parser.add_argument("--limit", type=positive_int,
                        help="download at most this many new emails, a random sample (default: all new)")
    args = parser.parse_args()
    fetch(args.account, args.all, args.limit)
    print(f"Saved to {emails_path(args.account).relative_to(ROOT)}")


if __name__ == "__main__":
    main()

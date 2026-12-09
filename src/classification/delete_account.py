"""
Borrado de todos los datos locales de una cuenta de Gmail (a petición de su propietario).

Uso: python -m src.classification.delete_account --account <nombre>
Entrada: el nombre local de la cuenta.
Proceso: localiza su token, sus correos, sus etiquetas, sus resultados y el registro de lo aplicado en Gmail y, si el reentrenamiento
usó sus correos, también los modelos reentrenados (contienen vocabulario de sus correos), su
registro y sus métricas de results/data/metrics/. Pide confirmación escribiendo el nombre de la cuenta.
Salida: los ficheros borrados, listados en la consola. El acceso concedido en Google lo
revoca el propietario en https://myaccount.google.com/connections.
"""

import argparse
import json
from pathlib import Path

from src.shared.paths import (DATA_RESULTS_DIR, RETRAINED_MODELS_DIR, ROOT, account_name, applied_path, emails_path,
                              labels_path, predictions_path, token_path)

from .mailbox import RETRAIN_RECORD


def account_files(account: str) -> list[Path]:
    """Every local file of `account`, plus the retrained models and their metrics if they used its emails."""
    files = [token_path(account), emails_path(account), labels_path(account), predictions_path(account),
             applied_path(account)]
    if RETRAIN_RECORD.exists() and account in json.loads(RETRAIN_RECORD.read_text())["accounts"]:
        files += [*RETRAINED_MODELS_DIR.glob("*"), *(DATA_RESULTS_DIR / "metrics").glob("*.csv")]
    return [f for f in files if f.exists()]


def delete_account(account: str) -> int:
    files = account_files(account)
    for f in files:
        f.unlink()
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete every local file of a Gmail account.")
    parser.add_argument("--account", required=True, type=account_name)
    account = parser.parse_args().account

    files = account_files(account)
    if not files:
        raise SystemExit(f"No local data found for '{account}'.")
    print("\n".join(str(f.relative_to(ROOT)) for f in files))
    if input(f"Type '{account}' to delete these files: ").strip() != account:
        raise SystemExit("Cancelled; nothing deleted.")
    print(f"Deleted {delete_account(account)} files. The owner can revoke Google access at "
          "https://myaccount.google.com/connections")


if __name__ == "__main__":
    main()

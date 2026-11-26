"""
Borrado de todos los datos locales de una cuenta de Gmail (a petición de su propietario).

Uso: python -m src.classification.delete_account --account <nombre>
Entrada: el nombre local de la cuenta.
Proceso: localiza su token, sus correos, sus etiquetas y sus resultados y, si los modelos
reentrenados usaron sus correos, también esos modelos y su registro (contienen
vocabulario de sus correos). Pide confirmación escribiendo el nombre de la cuenta.
Salida: los ficheros borrados, listados en la consola. El acceso concedido en Google lo
revoca el propietario en https://myaccount.google.com/connections.
"""

import argparse
import json

from src.shared.paths import MODELS_DIR, ROOT, account_name, emails_path, labels_path, predictions_path, token_path

from .mailbox import RETRAIN_RECORD


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete every local file of a Gmail account.")
    parser.add_argument("--account", required=True, type=account_name)
    account = parser.parse_args().account

    files = [token_path(account), emails_path(account), labels_path(account), predictions_path(account)]
    if RETRAIN_RECORD.exists() and account in json.loads(RETRAIN_RECORD.read_text())["accounts"]:
        files += [*MODELS_DIR.glob("*_gmail.joblib"), RETRAIN_RECORD]
    files = [f for f in files if f.exists()]
    if not files:
        raise SystemExit(f"No local data found for '{account}'.")
    print("\n".join(str(f.relative_to(ROOT)) for f in files))
    if input(f"Type '{account}' to delete these files: ").strip() != account:
        raise SystemExit("Cancelled; nothing deleted.")
    for f in files:
        f.unlink()
    print(f"Deleted {len(files)} files. The owner can revoke Google access at "
          "https://myaccount.google.com/connections")


if __name__ == "__main__":
    main()

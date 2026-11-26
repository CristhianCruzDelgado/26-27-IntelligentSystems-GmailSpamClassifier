"""
Autenticación OAuth 2.0 con Gmail (flujo de aplicación instalada con servidor local).

Entrada: el nombre local de la cuenta, secrets/credentials.json (cliente OAuth descargado de
Google Cloud, común a todas las cuentas) y, si existe, secrets/token_<cuenta>.json (token de
esa cuenta de una ejecución anterior).
Proceso: carga el token; si ha caducado lo refresca y, si no hay token o el refresco
falla (revocado o caducado), abre el navegador para que el usuario conceda acceso.
Salida: credenciales válidas y secrets/token_<cuenta>.json actualizado (permisos 600).
Los scopes de toda la aplicación se definen solo aquí.
"""

import os

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from src.shared.paths import ROOT, SECRETS_DIR, token_path

CREDENTIALS_PATH = SECRETS_DIR / "credentials.json"

# gmail.modify is the narrowest scope that allows messages.modify (adding labels and removing
# UNREAD). It would also allow sending and trashing, so client.py exposes only the calls we need.
SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]


def _save(creds: Credentials, path) -> None:
    SECRETS_DIR.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(creds.to_json())


def get_credentials(account: str) -> Credentials:
    """Valid credentials of `account`, refreshing or re-authorizing as needed."""
    path = token_path(account)
    creds = Credentials.from_authorized_user_file(path, SCOPES) if path.exists() else None
    if creds and creds.valid:
        return creds
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            _save(creds, path)
            return creds
        except RefreshError:
            print("Stored token was revoked or expired; authorization is required again.")
    if not CREDENTIALS_PATH.exists():
        raise SystemExit(f"Missing OAuth client file: {CREDENTIALS_PATH.relative_to(ROOT)} (see README).")
    print(f"Sign in with the Google account of '{account}' in the browser window.")
    creds = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_PATH, SCOPES).run_local_server(port=0)
    _save(creds, path)
    return creds

"""
Utilidades comunes de las pruebas: una carpeta de datos temporal y correos de ejemplo inventados.

Entrada: ninguna; las pruebas nunca leen correos reales, credenciales ni la red.
Salida: fixtures de pytest (project, emails, write_emails).
"""

import json

import pytest

import src.classification.mailbox as mailbox
import src.shared.paths as paths

EMAILS = [
    {"id": "m1", "date": "2026-01-03T10:00:00+00:00", "from": "bank@example.com", "subject": "Your invoice",
     "body": "Your monthly invoice and payment are ready. Check your bank account balance."},
    {"id": "m2", "date": "2026-01-02T10:00:00+00:00", "from": "boss@example.com", "subject": "Meeting tomorrow",
     "body": "Team meeting tomorrow to review the project schedule and the report for the client."},
    {"id": "m3", "date": "2026-01-01T10:00:00+00:00", "from": "win@example.com", "subject": "WIN a FREE prize",
     "body": "Congratulations! Click here now to claim your free prize money, limited offer, buy now!!!"},
]


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Redirects every per-account folder to a temporary directory."""
    for module in (paths, mailbox):
        monkeypatch.setattr(module, "GMAIL_DIR", tmp_path / "gmail", raising=False)
    monkeypatch.setattr(paths, "PREDICTIONS_DIR", tmp_path / "predictions")
    monkeypatch.setattr(paths, "SECRETS_DIR", tmp_path / "secrets")
    (tmp_path / "gmail").mkdir()
    return tmp_path


@pytest.fixture
def write_emails(project):
    def write(account: str = "test", emails: list[dict] = EMAILS) -> str:
        with paths.emails_path(account).open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(e) + "\n" for e in emails)
        return account
    return write

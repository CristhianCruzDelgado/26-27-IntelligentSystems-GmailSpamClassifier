"""
Limpieza de texto común al entrenamiento y a la clasificación de correos reales.

Entrada: texto en bruto (cuerpo de un correo del corpus, o asunto y cuerpo de un correo de Gmail).
Proceso: elimina la firma (todo lo que sigue al delimitador estándar "-- " y las líneas "Sent from my…" /
"Enviado desde mi…"), bloques de reenvío, cabeceras, números y símbolos y pasa a minúsculas
(clean_text); email_text une asunto y cuerpo igual que los correos en bruto de run.py.
Salida: texto limpio, el que SpamModel vectoriza tanto al entrenar como al predecir.
"""

import re

_SIGNATURE = re.compile(r"^--[ \t]*$.*", re.MULTILINE | re.DOTALL)   # standard delimiter: the rest is the signature
_SENT_FROM = re.compile(r"^[ \t]*(?:sent from my|enviado desde mi)\b.*$", re.IGNORECASE | re.MULTILINE)
_FWD_BLOCK = re.compile(r"[-_\s]{3,}(?:original message|forwarded by)[-_\s]{3,}", re.IGNORECASE)
_HEADERS = re.compile(r"\b(?:subject|from|to|sent|cc|bcc)\s*:\s*[^.!\n]{0,80}", re.IGNORECASE)
_NUMBERS = re.compile(r"\b\d+(?:\s*[:/.-]\s*\d+)*\b")
_NON_ALPHA = re.compile(r"[^a-záéíóúüñA-ZÁÉÍÓÚÜÑ\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Remove signature, forward blocks, headers, numbers and symbols; lowercase. Also applied by SpamModel to raw emails."""
    text = _SIGNATURE.sub(" ", text)
    text = _SENT_FROM.sub(" ", text)
    text = _FWD_BLOCK.sub(" ", text)
    text = _HEADERS.sub(" ", text)
    text = _NUMBERS.sub(" ", text)
    text = _NON_ALPHA.sub(" ", text)
    return _SPACES.sub(" ", text).strip().lower()


def email_text(subject: str, body: str) -> str:
    """Raw text of an email as the models receive it: subject, blank line, body."""
    return f"{subject}\n\n{body}"

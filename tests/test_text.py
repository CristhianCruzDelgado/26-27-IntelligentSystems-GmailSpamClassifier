"""
Pruebas de la limpieza de texto y de la extracción del cuerpo de los mensajes de Gmail.

Entrada: textos y mensajes MIME inventados.
Salida: resultado de pytest.
"""

import base64

from src.gmail.extract import extract_body, html_to_text, normalize
from src.shared.text_cleaning import clean_text, email_text


def encode(text: str, charset: str = "utf-8") -> str:
    return base64.urlsafe_b64encode(text.encode(charset)).decode().rstrip("=")


def test_clean_text_removes_noise_and_lowercases():
    text = "Subject: hello\nPrice: 1.500 € on 12/03!!! VISIT Now\n-----Original Message-----\nold"
    cleaned = clean_text(text)
    assert cleaned == cleaned.lower()
    assert not any(ch.isdigit() for ch in cleaned) and "€" not in cleaned and "!" not in cleaned
    assert "visit now" in cleaned


def test_clean_text_removes_signatures():
    assert clean_text("See you on Monday\n-- \nAna Pérez\nSales manager") == "see you on monday"
    assert clean_text("Moved to 5pm\nSent from my iPhone") == "moved to pm"
    assert clean_text("Vale\nEnviado desde mi móvil") == "vale"
    assert "keep" in clean_text("--- not a delimiter ---\nkeep")


def test_email_text_joins_subject_and_body():
    assert email_text("Hi", "Body") == "Hi\n\nBody"


def test_html_to_text_skips_hidden_parts():
    text = html_to_text("<html><head><style>p{}</style></head><body><p>Hello</p><script>x()</script>"
                        "<p>World</p></body></html>")
    assert text.split() == ["Hello", "World"]


def test_extract_body_prefers_plain_text_and_ignores_attachments():
    payload = {"mimeType": "multipart/mixed", "parts": [
        {"mimeType": "text/html", "body": {"data": encode("<p>html</p>")}},
        {"mimeType": "text/plain", "body": {"data": encode("plain")}},
        {"mimeType": "text/plain", "filename": "notes.txt", "body": {"data": encode("attachment")}},
    ]}
    assert extract_body(payload) == "plain"


def test_extract_body_respects_charset():
    part = {"mimeType": "text/plain", "headers": [{"name": "Content-Type", "value": "text/plain; charset=iso-8859-1"}],
            "body": {"data": encode("Año próximo", "iso-8859-1")}}
    assert extract_body(part) == "Año próximo"


def test_normalize_keeps_only_the_needed_fields():
    message = {"id": "a", "threadId": "t", "internalDate": "0", "labelIds": ["UNREAD"],
               "payload": {"mimeType": "text/plain", "headers": [{"name": "Subject", "value": "Hi"},
                                                                 {"name": "From", "value": "x@example.com"}],
                           "body": {"data": encode("Body")}}}
    email = normalize(message)
    assert set(email) == {"id", "thread_id", "date", "from", "to", "cc", "subject", "labels", "body"}
    assert (email["subject"], email["from"], email["body"], email["date"]) == ("Hi", "x@example.com", "Body",
                                                                              "1970-01-01T00:00:00+00:00")

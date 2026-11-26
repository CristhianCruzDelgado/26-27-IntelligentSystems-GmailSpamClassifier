"""
Normalización de mensajes de Gmail a un registro de campos fijos (solo biblioteca estándar).

Entrada: un mensaje de messages.get con format="full" (dict de la API).
Proceso: lee las cabeceras y recorre las partes MIME, decodifica base64url respetando el
charset de cada parte, prioriza text/plain y, si solo hay text/html, lo convierte a texto.
Los adjuntos (partes con nombre de fichero) se ignoran.
Salida: dict con id, thread_id, date (ISO 8601 UTC), from, to, cc, subject, labels y body.
"""

import base64
import re
from datetime import datetime, timezone
from email.message import Message
from html.parser import HTMLParser


class _HTMLText(HTMLParser):
    """Visible text of an HTML document; block tags become line breaks."""
    BLOCKS = {"br", "p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "blockquote"}
    HIDDEN = {"script", "style", "head", "title"}

    def __init__(self):
        super().__init__()
        self.chunks, self.hidden = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.HIDDEN:
            self.hidden += 1
        if tag in self.BLOCKS:
            self.chunks.append("\n")

    def handle_endtag(self, tag):
        if tag in self.HIDDEN and self.hidden:
            self.hidden -= 1
        if tag in self.BLOCKS:
            self.chunks.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.chunks.append(data)


def html_to_text(html: str) -> str:
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    lines = (re.sub(r"[ \t\xa0]+", " ", line).strip() for line in "".join(parser.chunks).splitlines())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _headers(part: dict) -> dict:
    return {h["name"].lower(): h["value"] for h in part.get("headers", [])}


def _decode(part: dict) -> str:
    data = base64.urlsafe_b64decode(part["body"]["data"] + "=" * (-len(part["body"]["data"]) % 4))
    content_type = Message()
    content_type["Content-Type"] = _headers(part).get("content-type", "text/plain")
    charset = content_type.get_content_charset("utf-8")
    try:
        return data.decode(charset, errors="replace")
    except LookupError:   # unknown charset name
        return data.decode("utf-8", errors="replace")


def _walk(part: dict):
    yield part
    for child in part.get("parts", []):
        yield from _walk(child)


def extract_body(payload: dict) -> str:
    """Plain-text body: text/plain parts if any, otherwise text/html converted to text."""
    texts = {"text/plain": [], "text/html": []}
    for part in _walk(payload):
        mime = part.get("mimeType", "").lower()
        if mime in texts and part.get("body", {}).get("data") and not part.get("filename"):
            texts[mime].append(_decode(part))
    if texts["text/plain"]:
        return "\n\n".join(t.strip() for t in texts["text/plain"]).strip()
    return html_to_text("\n".join(texts["text/html"]))


def normalize(message: dict) -> dict:
    headers = _headers(message["payload"])
    date = datetime.fromtimestamp(int(message["internalDate"]) / 1000, timezone.utc)
    return {"id": message["id"],
            "thread_id": message["threadId"],
            "date": date.isoformat(timespec="seconds"),
            "from": headers.get("from", ""),
            "to": headers.get("to", ""),
            "cc": headers.get("cc", ""),
            "subject": headers.get("subject", ""),
            "labels": message.get("labelIds", []),
            "body": extract_body(message["payload"])}

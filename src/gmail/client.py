"""
Cliente restringido de la API de Gmail: único punto del proyecto que llama a la API.

Entrada: credenciales OAuth de una cuenta (auth.get_credentials).
Proceso: expone solo messages.list, messages.get, messages.modify, labels.list y labels.create
(listar no leídos o todos los recibidos, leer un mensaje, crear/aplicar etiquetas y quitar UNREAD). No hay ningún
método para enviar, mover a la papelera ni borrar. Cada llamada se reintenta con espera
exponencial ante 429, 5xx, límites de cuota y errores de red; el token se refresca solo.
Salida: diccionarios tal y como los devuelve la API.
"""

from googleapiclient.discovery import build

# googleapiclient waits random(0, 1) * 2^attempt seconds before each retry. 10 retries make the
# total wait almost surely exceed one minute, the window of the per-user quota.
RETRIES = 10


class GmailClient:
    def __init__(self, credentials):
        users = build("gmail", "v1", credentials=credentials, cache_discovery=False).users()
        self._messages = users.messages()
        self._labels = users.labels()

    def list_unread_ids(self) -> list[str]:
        """Ids of all unread messages (Spam and Trash excluded, as the API does by default)."""
        return self._list_ids(labelIds=["UNREAD"])

    def list_received_ids(self) -> list[str]:
        """Ids of all received messages, read or unread: sent mail, drafts and chats are left out
        (they are not incoming email), and so are Spam and Trash, as the API does by default."""
        return self._list_ids(q="-in:sent -in:draft -in:chats")

    def _list_ids(self, **query) -> list[str]:
        ids, token = [], None
        while True:
            page = self._messages.list(userId="me", maxResults=500, pageToken=token,
                                       fields="messages/id,nextPageToken", **query).execute(num_retries=RETRIES)
            ids += [m["id"] for m in page.get("messages", [])]
            token = page.get("nextPageToken")
            if not token:
                return ids

    def get_message(self, message_id: str) -> dict:
        return self._messages.get(userId="me", id=message_id, format="full").execute(num_retries=RETRIES)

    def ensure_label(self, name: str) -> str:
        """Id of the user label `name`, created only if it does not exist yet."""
        labels = self._labels.list(userId="me").execute(num_retries=RETRIES).get("labels", [])
        for label in labels:
            if label["name"] == name:
                return label["id"]
        return self._labels.create(userId="me", body={"name": name}).execute(num_retries=RETRIES)["id"]

    def set_label(self, message_id: str, label_id: str, remove_ids: list[str]) -> None:
        """Adds `label_id` and removes `remove_ids` in one call; repeating it leaves the message unchanged."""
        self._modify(message_id, {"addLabelIds": [label_id], "removeLabelIds": remove_ids})

    def mark_read(self, message_id: str) -> None:
        self._modify(message_id, {"removeLabelIds": ["UNREAD"]})

    def _modify(self, message_id: str, body: dict) -> None:
        self._messages.modify(userId="me", id=message_id, body=body).execute(num_retries=RETRIES)

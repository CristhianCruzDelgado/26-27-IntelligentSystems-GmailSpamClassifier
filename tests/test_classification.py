"""
Pruebas de la clasificación, las etiquetas manuales, la aplicación en Gmail y el borrado de una cuenta.

Entrada: correos inventados (conftest.py), los modelos versionados de results/dataset/models/ y un
cliente de Gmail falso; nada sale a la red.
Salida: resultado de pytest.
"""

from types import SimpleNamespace

import pytest
from googleapiclient.errors import HttpError

from src.classification.apply import GMAIL_LABELS, apply, relabel
from src.classification.classify import classify, classify_new, load_models, reclassify
from src.classification.delete_account import account_files, delete_account
from src.classification.label import pending_emails, save_label
from src.classification.mailbox import LABELS, classified_emails, read_labels
from src.classification.retrain import in_test
from src.shared.paths import valid_account

from tests.conftest import EMAILS


@pytest.fixture(scope="module")
def models():
    return load_models(retrained=False)


class FakeGmail:
    """Records the labels each message ends with; `missing` ids answer 404 like deleted messages."""

    def __init__(self, missing=()):
        self.ids, self.labels, self.missing = {}, {}, set(missing)

    def ensure_label(self, name):
        return self.ids.setdefault(name, f"Label_{len(self.ids)}")

    def set_label(self, message_id, label_id, remove_ids):
        if message_id in self.missing:
            raise HttpError(SimpleNamespace(status=404, reason="Not Found"), b"")
        self.labels[message_id] = (self.labels.get(message_id, set()) - set(remove_ids)) | {label_id}


def test_account_names():
    assert valid_account("ana_2-b") and not valid_account("../ana") and not valid_account("ana pérez")


def test_classify_gives_a_class_confidence_and_status(models):
    rows = classify(*models, EMAILS)
    assert [r["id"] for r in rows] == ["m1", "m2", "m3"]
    for r in rows:
        assert r["category"] in LABELS and (r["category"] == "Spam") == (r["label"] == "spam")
        assert 0 <= r["confidence"] <= 1 and r["status"] in ("auto", "pending") and r["classified_at"]
        assert "subject" not in r and "body" not in r
    assert {r["status"] for r in classify(*models, EMAILS, review_threshold=0)} == {"auto"}
    assert {r["status"] for r in classify(*models, EMAILS, review_threshold=1.01)} == {"pending"}


def test_classification_is_incremental(models, write_emails):
    account = write_emails()
    _, first = classify_new(models, account, EMAILS)
    done, second = classify_new(models, account, EMAILS)
    assert len(first) == 3 and second == [] and set(done) == {"m1", "m2", "m3"}


def test_reclassify_redoes_every_result_and_keeps_manual_labels(models, write_emails):
    account = write_emails()
    classify_new(models, account, EMAILS, review_threshold=1.01)
    save_label(account, "m1", "Finanzas")
    rows = reclassify(models, account, review_threshold=0)
    assert len(rows) == 3 and {r["status"] for r in rows} == {"auto"}
    by_id = {e["id"]: e for e in classified_emails(account)}
    assert len(by_id) == 3 and by_id["m1"]["status"] == "reviewed" and by_id["m1"]["class"] == "Finanzas"


def test_manual_labels_override_the_prediction(models, write_emails):
    account = write_emails()
    classify_new(models, account, EMAILS, review_threshold=1.01)
    save_label(account, "m2", "Trabajo")
    assert read_labels(account) == {"m2": "Trabajo"}
    assert {e["id"] for e in pending_emails(account)} == {"m1", "m3"}
    by_id = {e["id"]: e for e in classified_emails(account)}
    assert by_id["m2"]["class"] == "Trabajo" and by_id["m2"]["status"] == "reviewed"
    assert by_id["m1"]["status"] == "pending"
    assert [e["id"] for e in classified_emails(account)] == ["m1", "m2", "m3"]   # newest first


def test_apply_labels_once_and_relabel_replaces(models, write_emails, monkeypatch):
    account = write_emails()
    classify_new(models, account, EMAILS, review_threshold=0)
    gmail = FakeGmail(missing={"m3"})
    assert apply(account, client=gmail, report=print) == 2          # m3 no longer exists in Gmail
    assert apply(account, client=gmail, report=print) == 0          # nothing new: no duplicated calls
    assert all(len(labels) == 1 for labels in gmail.labels.values())

    monkeypatch.setattr("src.classification.apply.GmailClient", lambda _: gmail)
    monkeypatch.setattr("src.classification.apply.get_credentials", lambda _: None)
    relabel(account, "m1", "Otros", report=print)
    assert gmail.labels["m1"] == {gmail.ids[GMAIL_LABELS["Otros"]]}


def test_apply_skips_emails_pending_review(models, write_emails):
    account = write_emails()
    classify_new(models, account, EMAILS, review_threshold=1.01)
    gmail = FakeGmail()
    assert apply(account, client=gmail, report=print) == 0
    save_label(account, "m1", "Finanzas")
    assert apply(account, client=gmail, report=print) == 1 and list(gmail.labels) == ["m1"]


def test_delete_account_removes_only_that_account(models, write_emails):
    ana, bob = write_emails("ana"), write_emails("bob")
    classify_new(models, ana, EMAILS)
    save_label(ana, "m1", "Spam")
    assert len(account_files(ana)) == 3
    assert delete_account(ana) == 3 and account_files(ana) == [] and len(account_files(bob)) == 1


def test_test_split_is_stable():
    ids = [f"{i:016x}" for i in range(2000)]
    share = sum(map(in_test, ids)) / len(ids)
    assert [in_test(i) for i in ids] == [in_test(i) for i in ids] and 0.17 < share < 0.23

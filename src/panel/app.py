"""
Panel web para usar el clasificador sin la terminal: conectar una cuenta, revisar el correo nuevo y su
historial, corregir la clase de un correo, aplicar las clases como etiquetas en Gmail, enseñar al modelo
y borrar los datos de una cuenta.

Uso (desde la raíz del repositorio): python -m streamlit run src/panel/app.py
Entrada: las cuentas y correos locales de data/gmail/ y los modelos de results/.
Proceso: solo llama a las funciones de src.gmail y src.classification (descarga, clasificación,
etiquetado, aplicación en Gmail, reentrenamiento y borrado); no contiene lógica propia. Solo cambia
Gmail cuando el usuario pulsa "Apply labels in Gmail" o corrige un correo ya etiquetado allí.
Salida: los mismos ficheros que los comandos equivalentes del README.
"""

import altair as alt
import streamlit as st

from src.classification import retrain
from src.classification.apply import applied, apply, relabel
from src.classification.classify import classify_new, load_models
from src.classification.delete_account import delete_account
from src.classification.label import pending_emails
from src.classification.mailbox import (LABELS, accounts, classified_emails, has_retrained_models, read_jsonl,
                                        read_labels)
from src.gmail.fetch import fetch
from src.shared.paths import emails_path, valid_account

NAMES = dict(zip(LABELS, ("Spam", "Finance", "Work", "Support", "Other")))
ICONS = dict(zip(LABELS, ("🚫", "💰", "💼", "🛠️", "📁")))
STATUS = {"auto": "✅ Sorted", "pending": "⚠️ Needs review", "reviewed": "👤 Checked by you"}
NEW = "➕ Add an account"
BAR = "#257de0"   # one hue: every bar is already named on its axis


def group(label: str) -> str:
    return f"{ICONS[label]} {NAMES[label]}"


def quiet(message: str) -> None:
    """Module functions report progress; the panel shows a spinner instead."""


@st.cache_resource
def models():
    return load_models(has_retrained_models())


def run(action, *args):
    """Runs a module function; its error messages are shown instead of stopping the page."""
    try:
        return action(*args)
    except SystemExit as error:
        st.error(str(error))
        st.stop()


def notify(message: str) -> None:
    """Shows a short notice now, or after the rerun that an action triggers."""
    st.session_state.notice = message


def move(account: str, email: dict, label: str) -> None:
    run(relabel, account, email["id"], label, quiet)
    notify(f"Moved to {group(label)}")
    st.session_state.table_version = st.session_state.get("table_version", 0) + 1  # clears the selection
    st.rerun()


# ---------- pieces ----------

def email_card(email: dict) -> None:
    with st.container(border=True):
        st.markdown(f"**{email['subject'] or '(no subject)'}**  \n{email['from']} · {email['date'][:10]}")
        with st.expander("Show text"):
            st.text(email["body"][:1500] or "(empty)")


def group_buttons(key: str, highlight: str | None = None, skip: bool = False) -> str | None:
    """One button per group (plus Skip); returns the label clicked, "skip", or None."""
    options = [*LABELS, "skip"] if skip else list(LABELS)
    for column, label in zip(st.columns(len(options)), options):
        text = "Skip" if label == "skip" else group(label)
        kind = "primary" if label == highlight else "secondary"
        if column.button(text, key=f"{key}-{label}", type=kind, width="stretch"):
            return label
    return None


def distribution(emails: list[dict]) -> None:
    data = [{"Group": group(label), "Emails": sum(e["class"] == label for e in emails)} for label in LABELS]
    base = alt.Chart(alt.Data(values=data)).encode(
        y=alt.Y("Group:N", sort=[d["Group"] for d in data], title=None, axis=alt.Axis(ticks=False, domain=False)),
        x=alt.X("Emails:Q", title=None, axis=None),
        tooltip=["Group:N", "Emails:Q"])
    bars = base.mark_bar(color=BAR, cornerRadiusEnd=4, height=16)
    values = base.mark_text(align="left", dx=6).encode(text="Emails:Q")
    st.altair_chart((bars + values).properties(height=190), width="stretch")


# ---------- screens ----------

def add_account() -> None:
    st.title("📬 Welcome to Mail sorter")
    st.write("It reads your new Gmail and sorts it into **Spam, Finance, Work, Support and Other**, "
             "right here on this computer.")
    with st.container(border=True):
        name = st.text_input("Give this account a short name", placeholder="e.g. ana",
                             help="Letters, numbers, - or _. Only used on this computer.")
        if st.button("Connect with Google", type="primary", disabled=not name):
            if not valid_account(name):
                st.error("Use only letters, numbers, - or _.")
                return
            with st.spinner("A Google window opens in your browser: sign in and allow access…"):
                run(fetch, name, False, None, quiet)
            st.session_state.next_account = name
            notify(f"Connected: {name}")
            st.rerun()


def all_email(account: str, emails: list[dict]) -> None:
    shown_col, search_col = st.columns([3, 2])
    shown = shown_col.pills("Groups", LABELS, format_func=group, selection_mode="multi", default=list(LABELS),
                            label_visibility="collapsed")
    search = search_col.text_input("Search", placeholder="🔍 Search sender or subject",
                                   label_visibility="collapsed").lower()
    rows = [e for e in emails if e["class"] in shown
            and (not search or search in e["from"].lower() or search in e["subject"].lower())]
    table = st.dataframe(
        [{"Received": e["date"][:10], "Group": group(e["class"]), "From": e["from"], "Subject": e["subject"],
          "Sure": e["confidence"], "Status": STATUS[e["status"]], "Sorted on": e["classified_at"][:10]}
         for e in rows],
        column_config={"Sure": st.column_config.ProgressColumn("Sure", format="percent", min_value=0, max_value=1),
                       "From": st.column_config.TextColumn(width="medium"),
                       "Subject": st.column_config.TextColumn(width="large")},
        hide_index=True, width="stretch", height=420, on_select="rerun", selection_mode="single-row",
        key=f"table-{st.session_state.get('table_version', 0)}")
    if not table.selection.rows:
        st.caption(f"{len(rows)} emails. Click one to read it or move it to another group.")
        return
    email = rows[table.selection.rows[0]]
    email_card(email)
    st.write("Move it to:")
    if label := group_buttons("move", highlight=email["class"]):
        move(account, email, label)


def needs_review(account: str, emails: list[dict]) -> None:
    pending = sorted((e for e in emails if e["status"] == "pending"), key=lambda e: e["confidence"])
    if not pending:
        st.success("Nothing to review. 🎉")
        return
    skipped = st.session_state.setdefault("skipped_review", set())
    queue = [e for e in pending if e["id"] not in skipped] or pending
    email = queue[0]
    st.caption(f"{len(pending)} emails were not clear enough to sort on their own. Where does this one belong?")
    email_card(email)
    st.write(f"Best guess: **{group(email['category'])}** ({email['confidence']:.0%} sure)")
    label = group_buttons("review", highlight=email["category"], skip=True)
    if label == "skip":
        skipped.add(email["id"])
        st.rerun()
    elif label:
        move(account, email, label)


def teach(account: str) -> None:
    answered = len(read_labels(account))
    st.caption("Show it where some emails belong; it learns from your answers when you update it. "
               f"You have answered {answered} so far.")
    skipped = st.session_state.setdefault("skipped", set())
    email = next((e for e in pending_emails(account) if e["id"] not in skipped), None)
    if email is None:
        st.success("No emails left to teach with. 🎉")
    else:
        email_card(email)
        label = group_buttons("answer", skip=True)
        if label == "skip":
            skipped.add(email["id"])
            st.rerun()
        elif label:
            run(relabel, account, email["id"], label, quiet)
            notify(f"Saved as {group(label)}")
            st.rerun()
    st.divider()
    if st.button("🎓 Update the model with my answers", help="Takes a few minutes."):
        with st.spinner("Updating the model. This takes a few minutes…"):
            run(retrain.main)
        models.clear()
        st.toast("Model updated. New email will be sorted with it.", icon="🎓")


def delete(account: str) -> None:
    st.caption(f"Deletes everything stored on this computer for **{account}**: emails, answers and results. "
               "Labels already in Gmail stay there.")
    typed = st.text_input(f"Type {account} to confirm", key="confirm-delete")
    if st.button("Delete everything", disabled=typed != account, width="stretch"):
        removed = run(delete_account, account)
        models.clear()
        st.session_state.next_account = NEW
        notify(f"Deleted {removed} files. To remove the app's access to Google too, visit "
               "myaccount.google.com/connections")
        st.rerun()


def dashboard(account: str) -> None:
    st.title(f"📥 {account}")
    check, label, _ = st.columns([1, 1, 2])
    if check.button("Check for new email", type="primary", width="stretch"):
        with st.spinner("Downloading and sorting your new email…"):
            run(fetch, account, False, None, quiet)
            _, new = run(classify_new, models(), account, read_jsonl(emails_path(account)))
        st.toast(f"{len(new)} new emails sorted." if new else "No new email.", icon="📬")
    if label.button("Apply labels in Gmail", width="stretch",
                    help="Puts each email under a 'Mail sorter' label in Gmail. Emails that need review wait. "
                         "Nothing is deleted, moved or marked as read."):
        with st.spinner("Labelling your email in Gmail…"):
            labelled = run(apply, account, None, None, quiet)
        st.toast(f"{labelled} emails labelled in Gmail." if labelled else "Gmail is already up to date.", icon="🏷️")

    emails = classified_emails(account)
    if not emails:
        st.info("No email sorted yet. Press **Check for new email**.")
        return
    pending = sum(e["status"] == "pending" for e in emails)
    checked = [e for e in emails if e["status"] == "reviewed"]
    cards = st.columns(4)
    cards[0].metric("📬 Emails sorted", len(emails), border=True)
    cards[1].metric("⚠️ Need your review", pending, border=True)
    cards[2].metric("🎯 Right on emails you checked",
                    f"{sum(e['category'] == e['class'] for e in checked) / len(checked):.0%}" if checked else "—",
                    border=True, help=f"Out of {len(checked)} emails you checked.")
    cards[3].metric("🏷️ Labelled in Gmail", len(applied(account)), border=True)
    with st.container(border=True):
        st.markdown("**Your email by group**")
        distribution(emails)

    tabs = st.tabs(["📥 All email", f"⚠️ Needs review ({pending})", "🎓 Teach the model"])
    with tabs[0]:
        all_email(account, emails)
    with tabs[1]:
        needs_review(account, emails)
    with tabs[2]:
        teach(account)


st.set_page_config(page_title="Mail sorter", page_icon="📬", layout="wide")
if notice := st.session_state.pop("notice", None):
    st.toast(notice, icon="✅")
names = accounts()
if "next_account" in st.session_state:  # a widget value can only be changed before it is drawn
    st.session_state.account = st.session_state.pop("next_account")
with st.sidebar:
    st.header("📬 Mail sorter")
    st.caption("Sorts your Gmail on this computer. Nothing is sent anywhere else.")
    account = st.selectbox("Account", [*names, NEW], key="account") if names else NEW
    if account != NEW:
        with st.expander("🗑️ Delete my data"):
            delete(account)
if account == NEW:
    add_account()
else:
    dashboard(account)

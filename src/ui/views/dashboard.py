"""
Vista del Dashboard: KPIs, distribución por categorías, disparadores de
clasificación e historial reciente.
"""

import pandas as pd
import streamlit as st

from src.classification.classify import classify
from src.classification.mailbox import LABELS, append_jsonl, read_jsonl, read_labels
from src.shared.paths import emails_path, predictions_path
from src.ui.state import load_models


def render_dashboard(selected_account: str | None, use_retrained: bool) -> None:
    """Dibuja el panel principal de la cuenta activa.

    Secciones:
      1. Botones para clasificar solo los correos nuevos o reclasificar todo.
      2. Cuatro KPIs: descargados, clasificados, etiquetados a mano y
         porcentaje de acuerdo entre la IA y las etiquetas manuales.
      3. Gráfico de distribución por categoría y tabla con las últimas 50
         clasificaciones.

    Args:
        selected_account: cuenta activa (None si no hay ninguna descargada).
        use_retrained: si True, se usan los modelos reentrenados con Gmail.
    """
    if not selected_account:
        st.info("Connect or download an account in the **Accounts & Ingestion** tab to get started.")
        return

    # Datos de la cuenta, leídos del disco en cada ejecución.
    emails = read_jsonl(emails_path(selected_account))
    preds = read_jsonl(predictions_path(selected_account))
    manual_labels = read_labels(selected_account)

    # Índice de predicciones por id de mensaje y número de correos aún sin clasificar.
    pred_map = {p["id"]: p for p in preds}
    pending_count = sum(1 for e in emails if e["id"] not in pred_map)

    col_act1, col_act2, _ = st.columns([2, 2, 3])
    with col_act1:
        # Clasifica únicamente los correos que todavía no tienen predicción
        # y añade los resultados al final del archivo de predicciones.
        if st.button("🚀 Classify new emails", type="primary", use_container_width=True):
            if pending_count == 0:
                st.toast("All downloaded emails are already classified.")
            else:
                with st.spinner(f"Classifying {pending_count} emails locally..."):
                    spam_m, cat_m = load_models(use_retrained)
                    pending_emails = [e for e in emails if e["id"] not in pred_map]
                    # Etiqueta que se guarda en cada predicción para saber qué modelo la generó.
                    model_tag = "retrained" if use_retrained else "original"
                    new_rows = classify(spam_m, cat_m, model_tag, pending_emails)
                    append_jsonl(predictions_path(selected_account), new_rows)
                st.success(f"Classified {len(new_rows)} new emails.")
                st.rerun()

    with col_act2:
        # Borra todas las predicciones anteriores y reclasifica el buzón completo
        # (útil tras reentrenar o al cambiar entre modelos originales y reentrenados).
        if st.button("🔄 Reclassify all from scratch", use_container_width=True):
            if not emails:
                st.warning("No downloaded emails found.")
            else:
                with st.spinner("Reclassifying entire local mailbox..."):
                    p_file = predictions_path(selected_account)
                    if p_file.exists():
                        p_file.unlink()
                    spam_m, cat_m = load_models(use_retrained)
                    model_tag = "retrained" if use_retrained else "original"
                    new_rows = classify(spam_m, cat_m, model_tag, emails)
                    append_jsonl(p_file, new_rows)
                st.success(f"Mailbox reclassified ({len(new_rows)} emails).")
                st.rerun()

    st.divider()

    # --- KPIs ---
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Downloaded emails", len(emails))
    k2.metric(
        "Classified emails",
        len(preds),
        delta=f"-{pending_count} pending" if pending_count else "Up to date",
    )
    k3.metric("Manually labelled", len(manual_labels))

    # Acuerdo IA vs. humano: solo se calcula sobre correos que tienen a la vez
    # etiqueta manual y predicción, comparando la etiqueta con la categoría predicha.
    if manual_labels and pred_map:
        both_ids = [mid for mid in manual_labels if mid in pred_map]
        if both_ids:
            hits = sum(1 for mid in both_ids if manual_labels[mid] == pred_map[mid]["category"])
            acc_real = (hits / len(both_ids)) * 100
            k4.metric(
                "Agreement on reviewed",
                f"{acc_real:.1f}%",
                help=f"{hits} out of {len(both_ids)} match",
            )
        else:
            k4.metric("Agreement on reviewed", "N/A")
    else:
        k4.metric("Agreement on reviewed", "N/A")

    # --- Gráfico y tabla (solo si hay predicciones) ---
    if preds:
        df_preds = pd.DataFrame(preds)
        c_chart, c_table = st.columns([1, 2])

        with c_chart:
            st.subheader("Category distribution")
            # `reindex(LABELS)` fuerza a mostrar todas las categorías, incluso las que tienen 0.
            counts = df_preds["category"].value_counts().reindex(LABELS, fill_value=0)
            st.bar_chart(counts)

        with c_table:
            st.subheader("Recent classification history")
            email_lookup = {e["id"]: e for e in emails}
            history_rows = []
            # Las 50 últimas predicciones, de la más reciente a la más antigua.
            for p in reversed(preds[-50:]):
                em = email_lookup.get(p["id"], {})
                history_rows.append(
                    {
                        "Date": em.get("date", "")[:16],
                        "Sender": em.get("sender", "Unknown")[:35],
                        "Subject": em.get("subject", "(No subject)")[:50],
                        "AI Category": p["category"],
                        "Spam Prob.": p["spam_probability"],
                        "Manual": manual_labels.get(p["id"], "—"),
                        "Model": p["model"],
                    }
                )
            st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No predictions yet for this account. Click **Classify new emails**.")
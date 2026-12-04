"""
Vista de Revisión y Reetiquetado: filtra predicciones inciertas y permite
asignar etiquetas manuales (verdad fundamental) para el reentrenamiento.
"""

import streamlit as st

from src.classification.mailbox import LABELS, read_jsonl, read_labels
from src.shared.paths import emails_path, predictions_path
from src.ui.state import load_models, save_label


def render_review(
    selected_account: str | None,
    use_retrained: bool,
    uncertainty_margin: float,
) -> None:
    """Dibuja la pestaña de revisión manual de correos.

    Flujo:
      1. Se cargan correos, predicciones y etiquetas manuales de la cuenta.
      2. El usuario elige filtros (modo, categoría predicha, búsqueda de texto).
      3. Se muestran hasta 25 correos como desplegables con su cuerpo y un
         botón por categoría; al pulsar uno, la etiqueta se guarda en CSV.

    Args:
        selected_account: cuenta activa (None si no hay ninguna).
        use_retrained: si True, el umbral de spam se toma del modelo reentrenado.
        uncertainty_margin: semiancho de la zona incierta alrededor del umbral
            de spam (viene del control deslizante de la barra lateral).
    """
    if not selected_account:
        st.info("Select an account in the sidebar.")
        return

    emails = read_jsonl(emails_path(selected_account))
    # Predicciones indexadas por id de mensaje para búsquedas rápidas.
    preds = {p["id"]: p for p in read_jsonl(predictions_path(selected_account))}
    manual_labels = read_labels(selected_account)

    st.subheader("Manual review & prediction correction")
    st.caption(
        "Labels saved here are stored in `data/gmail/labels_<account>.csv` "
        "and used for local model retraining."
    )

    # --- Controles de filtrado ---
    f1, f2, f3 = st.columns(3)
    with f1:
        filter_mode = st.selectbox(
            "Filter emails",
            [
                "Pending manual label",
                "Low confidence (uncertain zone)",
                "Discrepancies (AI ≠ Manual)",
                "All emails",
            ],
        )
    with f2:
        cat_filter = st.selectbox("Filter by AI prediction", ["All", *LABELS])
    with f3:
        search_q = st.text_input("Search subject or sender", "")

    # Umbral de decisión del modelo de spam, necesario para el filtro de baja confianza.
    # Si la carga de modelos falla con SystemExit (p. ej. faltan los archivos),
    # se usa 0.4 como valor de reserva en lugar de romper la vista.
    try:
        spam_model_obj, _ = load_models(use_retrained)
        threshold = spam_model_obj.threshold
    except SystemExit:
        threshold = 0.4

    # --- Aplicación de filtros ---
    filtered_emails = []
    for e in emails:
        mid = e["id"]
        pred = preds.get(mid)
        m_lbl = manual_labels.get(mid)

        if filter_mode == "Pending manual label" and m_lbl is not None:
            # Solo interesan los correos que aún no tienen etiqueta manual.
            continue
        elif filter_mode == "Low confidence (uncertain zone)":
            # Probabilidad de spam cercana al umbral: |prob - umbral| <= margen.
            if not pred or abs(pred["spam_probability"] - threshold) > uncertainty_margin:
                continue
        elif filter_mode == "Discrepancies (AI ≠ Manual)":
            # Correos donde la etiqueta humana contradice la predicción de la IA.
            if not pred or not m_lbl or pred["category"] == m_lbl:
                continue

        # Filtro por categoría predicha por la IA.
        if cat_filter != "All":
            if not pred or pred["category"] != cat_filter:
                continue

        # Búsqueda de texto (sin distinguir mayúsculas) en asunto o remitente.
        if search_q.strip():
            q = search_q.lower()
            if q not in e.get("subject", "").lower() and q not in e.get("sender", "").lower():
                continue

        filtered_emails.append(e)

    st.write(f"Showing **{len(filtered_emails)}** emails (displaying the first 25 per page).")

    # --- Lista de correos (máximo 25 para mantener la interfaz ágil) ---
    for e in filtered_emails[:25]:
        mid = e["id"]
        pred = preds.get(mid)
        current_manual = manual_labels.get(mid)

        # Resumen que aparece en la cabecera del desplegable.
        pred_badge = (
            f"AI: **{pred['category']}** (spam prob: `{pred['spam_probability']:.2f}`)"
            if pred
            else "Unclassified"
        )
        manual_badge = f" | ✅ Manual: **{current_manual}**" if current_manual else ""

        with st.expander(f"✉️ {e.get('subject') or '(No subject)'} — {pred_badge}{manual_badge}"):
            st.markdown(
                f"**From:** `{e.get('sender', '')}` | **Date:** `{e.get('date', '')}` | **ID:** `{mid}`"
            )
            # Cuerpo del mensaje en modo solo lectura; la key única evita colisiones entre widgets.
            st.text_area(
                "Message body",
                value=e.get("body", "(Empty body)"),
                height=150,
                disabled=True,
                key=f"body_{mid}",
            )

            # Un botón por categoría; el actualmente elegido se resalta y lleva ✓.
            btn_cols = st.columns(len(LABELS))
            for idx, lbl in enumerate(LABELS):
                is_selected = current_manual == lbl
                btn_type = "primary" if is_selected else "secondary"
                if btn_cols[idx].button(
                    f"{'✓ ' if is_selected else ''}{lbl}",
                    key=f"btn_{mid}_{lbl}",
                    type=btn_type,
                    use_container_width=True,
                ):
                    save_label(selected_account, mid, lbl)
                    st.toast(f"Saved as {lbl}")
                    # Recarga para que el filtro y las insignias reflejen la nueva etiqueta.
                    st.rerun()
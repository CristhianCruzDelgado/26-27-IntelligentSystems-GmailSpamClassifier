"""
Vista de Reentrenamiento y Métricas: reentrena los modelos bilingües bajo demanda
y compara su rendimiento con el de los modelos originales.
"""

import json

import pandas as pd
import streamlit as st

from src.classification.mailbox import RETRAIN_RECORD, read_labels
from src.shared.paths import RESULTS_DIR
from src.ui.state import load_models, run_module_command


def render_retrain(available_accounts: list[str]) -> None:
    """Dibuja la pestaña de reentrenamiento y la tabla comparativa de métricas.

    Tiene dos bloques:
      1. Botón para lanzar el reentrenamiento (módulo src.classification.retrain),
         habilitado solo si hay al menos un correo etiquetado manualmente.
      2. Tabla "Original vs. Reentrenado" leída del registro JSON que genera el
         reentrenamiento (RETRAIN_RECORD), más un informe opcional RESULTS.md.

    Args:
        available_accounts: todas las cuentas locales disponibles; se usan para
            contar el total de etiquetas manuales (el reentrenamiento las usa todas).
    """
    st.subheader("On-demand retraining with real emails")
    st.write(
        "Combines the bilingual base corpus with manually labelled emails across all accounts "
        "(reserving a fixed 20% split by message ID hash for evaluation)."
    )

    # Total de etiquetas manuales sumando todas las cuentas.
    total_labelled = sum(len(read_labels(acc)) for acc in available_accounts)
    st.info(f"Total manually labelled emails available across all accounts: **{total_labelled}**")

    # Sin etiquetas no hay nada con lo que reentrenar, por eso el botón se deshabilita.
    if st.button("🧠 Run retraining now", type="primary", disabled=total_labelled == 0):
        with st.spinner("Retraining Spam and Category models..."):
            ok, out = run_module_command(["src.classification.retrain"])
        if ok:
            # Invalida la caché para que la próxima clasificación cargue los modelos nuevos.
            load_models.clear()
            st.success("Retraining completed successfully!")
            st.code(out)
        else:
            st.error("Error during retraining:")
            st.code(out)

    st.divider()
    st.subheader("Performance comparison: Original vs. Retrained")

    if RETRAIN_RECORD.exists():
        record = json.loads(RETRAIN_RECORD.read_text(encoding="utf-8"))
        st.caption(
            f"Last retrained: `{record['created']}` | Accounts included: `{', '.join(record['accounts'])}`"
        )

        # Métricas de los modelos antes (original) y después (retrained) del reentrenamiento.
        m_orig = record["metrics"]["original"]
        m_retr = record["metrics"]["retrained"]

        # Filas fijas: evaluación sobre el conjunto de test del corpus base.
        # Etapa 1 (spam, binaria) usa F1; etapa 2 (categorías, multiclase) usa macro-F1.
        rows_comp = [
            {
                "Stage": "Stage 1: Spam (Corpus Test)",
                "Original Accuracy": round(m_orig["spam"]["corpus_test"]["accuracy"], 3),
                "Retrained Accuracy": round(m_retr["spam"]["corpus_test"]["accuracy"], 3),
                "Original F1": round(m_orig["spam"]["corpus_test"]["f1"], 3),
                "Retrained F1": round(m_retr["spam"]["corpus_test"]["f1"], 3),
            },
            {
                "Stage": "Stage 2: Categories (Corpus Test)",
                "Original Accuracy": round(m_orig["category"]["corpus_test"]["accuracy"], 3),
                "Retrained Accuracy": round(m_retr["category"]["corpus_test"]["accuracy"], 3),
                "Original F1": round(m_orig["category"]["corpus_test"]["macro_f1"], 3),
                "Retrained F1": round(m_retr["category"]["corpus_test"]["macro_f1"], 3),
            },
        ]

        # Las filas "Real Gmail Test" solo existen si había suficientes correos
        # etiquetados como para reservar el 20 % de evaluación.
        if "gmail_test" in m_orig["spam"]:
            rows_comp.append(
                {
                    "Stage": "Stage 1: Spam (Real Gmail Test)",
                    "Original Accuracy": round(m_orig["spam"]["gmail_test"]["accuracy"], 3),
                    "Retrained Accuracy": round(m_retr["spam"]["gmail_test"]["accuracy"], 3),
                    "Original F1": round(m_orig["spam"]["gmail_test"]["f1"], 3),
                    "Retrained F1": round(m_retr["spam"]["gmail_test"]["f1"], 3),
                }
            )
        if "gmail_test" in m_orig["category"]:
            rows_comp.append(
                {
                    "Stage": "Stage 2: Categories (Real Gmail Test)",
                    "Original Accuracy": round(m_orig["category"]["gmail_test"]["accuracy"], 3),
                    "Retrained Accuracy": round(m_retr["category"]["gmail_test"]["accuracy"], 3),
                    "Original F1": round(m_orig["category"]["gmail_test"]["macro_f1"], 3),
                    "Retrained F1": round(m_retr["category"]["gmail_test"]["macro_f1"], 3),
                }
            )

        st.dataframe(pd.DataFrame(rows_comp), use_container_width=True, hide_index=True)
    else:
        st.write("No retraining has been executed yet. Showing base modeling metrics below if available.")

    # Informe de la evaluación inicial de los modelos base (si existe).
    results_md = RESULTS_DIR / "RESULTS.md"
    if results_md.exists():
        with st.expander("📄 View initial modeling evaluation report (RESULTS.md)"):
            st.markdown(results_md.read_text(encoding="utf-8"))
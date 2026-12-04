"""
Punto de entrada del panel web (Streamlit) de Gmail Spam Classifier (C.S.G.).

Ejecutar desde la raíz del repositorio:
    streamlit run src/ui/app.py

Estructura de la interfaz:
  - Barra lateral: selector de cuenta activa y ajustes del motor
    (modelos reentrenados y margen de incertidumbre).
  - Cuatro pestañas principales, cada una delegada en una vista de src/ui/views/:
    Dashboard, Revisión y reetiquetado, Reentrenamiento y métricas, Cuentas e ingesta.

Streamlit vuelve a ejecutar este script completo en cada interacción del
usuario, por eso todo el estado persistente vive en disco o en cachés.
"""

import sys
from pathlib import Path

import streamlit as st

# Raíz del repositorio (este archivo está en src/ui/).
ROOT = Path(__file__).resolve().parents[2]
# Permite importar `src...` al lanzarse con `streamlit run`.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification.mailbox import accounts
from src.ui.state import retrained_exists
from src.ui.views.accounts import render_accounts
from src.ui.views.dashboard import render_dashboard
from src.ui.views.retrain import render_retrain
from src.ui.views.review import render_review

# Configuración de la página: debe ser la primera llamada a Streamlit del script.
st.set_page_config(
    page_title="C.S.G. — Gmail Spam Classifier",
    page_icon="📧",
    layout="wide",
)

# --- Barra lateral ---
st.sidebar.title("📧 C.S.G. Panel")
st.sidebar.caption("Local & private Gmail classification")

# Cuentas con correos ya descargados en data/gmail/.
available_accounts = accounts()

if not available_accounts:
    st.sidebar.warning("No accounts downloaded in `data/gmail/`.")
    selected_account = None
else:
    selected_account = st.sidebar.selectbox("Active account", available_accounts)

st.sidebar.divider()
st.sidebar.subheader("⚙️ Engine Settings")

# El interruptor solo se puede activar si ya existen modelos reentrenados;
# por defecto se activa automáticamente cuando existen.
has_retrained = retrained_exists()
use_retrained = st.sidebar.toggle(
    "Use retrained models",
    value=has_retrained,
    disabled=not has_retrained,
    help="Use models fine-tuned on real Gmail emails (both_*_gmail.joblib)."
    if has_retrained
    else "No retrained models found yet. Label emails and run retraining first.",
)

# Ancho de la "zona incierta" alrededor del umbral del modelo de spam.
# Se usa en la pestaña de revisión para priorizar correos de baja confianza.
uncertainty_margin = st.sidebar.slider(
    "Uncertainty margin (low confidence)",
    min_value=0.05,
    max_value=0.45,
    value=0.20,
    step=0.05,
    help="Emails whose spam probability falls within (threshold ± margin) are flagged for priority review.",
)

# --- Pestañas principales ---
st.title("Gmail Spam & Category Classifier (C.S.G.)")

tab_dashboard, tab_review, tab_retrain, tab_accounts = st.tabs(
    [
        "📊 Dashboard",
        "🏷️ Review & Relabel",
        "🧠 Retraining & Metrics",
        "👤 Accounts & Ingestion",
    ]
)

# Cada pestaña delega su contenido en una función render_* de su vista.
with tab_dashboard:
    render_dashboard(selected_account, use_retrained)

with tab_review:
    render_review(selected_account, use_retrained, uncertainty_margin)

with tab_retrain:
    # El reentrenamiento usa las etiquetas de todas las cuentas, no solo la activa.
    render_retrain(available_accounts)

with tab_accounts:
    render_accounts(selected_account)
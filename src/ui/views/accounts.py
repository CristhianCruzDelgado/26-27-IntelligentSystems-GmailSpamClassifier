"""
Vista de Cuentas e Ingesta: descarga correos mediante OAuth 2.0 y elimina los
datos locales de una cuenta.
"""

import streamlit as st

from src.shared.paths import account_name
from src.ui.state import delete_account_data, load_models, run_module_command


def render_accounts(selected_account: str | None) -> None:
    """Dibuja la pestaña de cuentas: formulario de descarga y borrado de datos.

    Args:
        selected_account: cuenta activa en la barra lateral (o None si no hay
            ninguna). Se usa como valor por defecto del formulario y como
            objetivo del borrado.
    """
    st.subheader("Download emails from Gmail (OAuth 2.0)")
    st.write(
        "Enter the local identifier for an existing or new account. "
        "On first connection, a browser window will open to authorize OAuth access."
    )

    # `st.form` agrupa los controles: la app solo se re-ejecuta al pulsar el botón de envío.
    with st.form("fetch_form"):
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            acc_input = st.text_input(
                "Local account name (e.g., `isaac`, `test`)",
                value=selected_account or "",
            )
        with c2:
            fetch_all = st.checkbox("Include read emails (`--all`)", value=False)
        with c3:
            fetch_limit = st.number_input(
                "Limit (`--limit`)",
                min_value=10,
                max_value=5000,
                value=100,
                step=50,
            )

        submitted_fetch = st.form_submit_button("📥 Download emails", type="primary")
        if submitted_fetch:
            try:
                # Valida/normaliza el nombre (lanza excepción si no es válido,
                # lo que evita rutas de archivo peligrosas).
                valid_acc = account_name(acc_input.strip())
                cmd = ["src.gmail.fetch", "--account", valid_acc]
                # El límite solo se envía junto con --all; sin --all se descargan
                # los correos según el comportamiento por defecto de fetch.
                if fetch_all:
                    cmd += ["--all", "--limit", str(int(fetch_limit))]
                with st.spinner(f"Connecting to Gmail for '{valid_acc}'..."):
                    ok, out = run_module_command(cmd)
                if ok:
                    st.success("Download completed.")
                    st.code(out)
                    # Refresca la app para que la nueva cuenta aparezca en el selector.
                    st.rerun()
                else:
                    st.error("Failed to connect to Gmail:")
                    st.code(out)
            except Exception as exc:
                st.error(f"Invalid account name: {exc}")

    st.divider()
    st.subheader("🗑️ Delete local account data (Right to be forgotten)")
    if selected_account:
        st.warning(
            f"This action will permanently delete the OAuth token, downloaded emails, manual labels, "
            f"and predictions for **{selected_account}** (plus retrained models if they included this account)."
        )
        # Confirmación explícita: hay que escribir el nombre exacto de la cuenta.
        confirm_del = st.text_input(f"Type `{selected_account}` to confirm deletion:")
        if st.button(
            "Delete account data",
            disabled=(confirm_del.strip() != selected_account),
        ):
            deleted_files = delete_account_data(selected_account)
            # Los modelos reentrenados pueden haberse borrado: se limpia la caché.
            load_models.clear()
            st.success(f"Deleted {len(deleted_files)} local files.")
            st.rerun()
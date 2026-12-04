"""
Estado compartido, cargadores de modelos con caché y utilidades de E/S local
para la interfaz Streamlit.

Este módulo es la "capa de servicios" de la UI: las vistas (dashboard, review,
retrain, accounts) importan de aquí todo lo que necesitan para hablar con el
disco, con los modelos y con los módulos de backend, de modo que ninguna vista
tenga que tocar rutas de archivos ni lanzar procesos directamente.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import streamlit as st

# Raíz del repositorio: este archivo está en src/ui/, así que subimos dos niveles.
ROOT = Path(__file__).resolve().parents[2]
# Garantiza que `import src...` funcione aunque Streamlit se lance desde otro directorio.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Las importaciones del proyecto van después de ajustar sys.path (de ahí que no estén arriba).
from src.classification.mailbox import RETRAIN_RECORD, model_paths, read_labels
from src.modeling.common import CategoryModel, SpamModel
from src.shared.paths import (
    MODELS_DIR,
    emails_path,
    labels_path,
    predictions_path,
    token_path,
)


@st.cache_resource
def load_models(use_retrained: bool) -> tuple[SpamModel, CategoryModel]:
    """Carga y cachea en memoria las dos etapas de clasificación.

    Args:
        use_retrained: True para usar los modelos reentrenados con correos reales
            de Gmail; False para usar los modelos originales (corpus base).

    Returns:
        Tupla (modelo de spam, modelo de categorías).

    Nota:
        `st.cache_resource` mantiene los modelos en memoria entre ejecuciones de
        la app (una entrada de caché por valor de `use_retrained`). Para forzar
        una recarga, p. ej. tras reentrenar, se llama a `load_models.clear()`.
    """
    spam_p, cat_p = model_paths(retrained=use_retrained)
    return SpamModel.load(spam_p), CategoryModel.load(cat_p)


def retrained_exists() -> bool:
    """Comprueba si existen los modelos reentrenados y su registro de evaluación.

    Devuelve True solo si existen a la vez el archivo de registro del
    reentrenamiento (RETRAIN_RECORD) y el modelo de regresión logística
    reentrenado con Gmail. Se usa para habilitar/deshabilitar el interruptor
    "Use retrained models" de la barra lateral.
    """
    return RETRAIN_RECORD.exists() and (MODELS_DIR / "both_logistic_regression_gmail.joblib").exists()


def save_label(account: str, message_id: str, new_label: str) -> None:
    """Guarda o actualiza una etiqueta manual en data/gmail/labels_<cuenta>.csv.

    Lee todas las etiquetas existentes de la cuenta, modifica (o añade) la del
    mensaje indicado y reescribe el CSV completo con las columnas `id,label`.

    Args:
        account: nombre local de la cuenta.
        message_id: identificador del mensaje de Gmail.
        new_label: categoría asignada manualmente (verdad fundamental).
    """
    current = read_labels(account)
    current[message_id] = new_label
    path = labels_path(account)
    # Crea la carpeta data/gmail/ si todavía no existe.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label"])
        for msg_id, lbl in current.items():
            writer.writerow([msg_id, lbl])


def run_module_command(args: list[str]) -> tuple[bool, str]:
    """Ejecuta un módulo Python del backend dentro del entorno virtual activo.

    Equivale a lanzar `python -m <args...>` desde la raíz del proyecto, usando
    el mismo intérprete (`sys.executable`) con el que corre Streamlit.

    Args:
        args: argumentos tras `-m`, p. ej. ["src.gmail.fetch", "--account", "isaac"].

    Returns:
        Tupla (éxito, salida): `éxito` es True si el código de retorno fue 0;
        `salida` es stdout y stderr concatenados, sin espacios sobrantes.
    """
    proc = subprocess.run(
        [sys.executable, "-m", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode == 0, output.strip()


def delete_account_data(account: str) -> list[str]:
    """Borra todos los archivos locales asociados a una cuenta ("derecho al olvido").

    Replica el comportamiento del script delete_account.py. Elimina:
      - el token OAuth,
      - los correos descargados,
      - las etiquetas manuales,
      - las predicciones.
    Además, si el último reentrenamiento incluyó esta cuenta, borra también los
    modelos `*_gmail.joblib` y el registro del reentrenamiento, porque esos
    modelos fueron entrenados con datos de la cuenta eliminada.

    Args:
        account: nombre local de la cuenta a eliminar.

    Returns:
        Lista de rutas (relativas a la raíz del proyecto) de los archivos
        que realmente existían y se han borrado.
    """
    files = [
        token_path(account),
        emails_path(account),
        labels_path(account),
        predictions_path(account),
    ]
    # Si los modelos reentrenados usaron datos de esta cuenta, también se eliminan.
    if RETRAIN_RECORD.exists():
        record = json.loads(RETRAIN_RECORD.read_text(encoding="utf-8"))
        if account in record.get("accounts", []):
            files += [*MODELS_DIR.glob("*_gmail.joblib"), RETRAIN_RECORD]
    deleted = []
    for f in files:
        if f.exists():
            f.unlink()
            deleted.append(str(f.relative_to(ROOT)))
    return deleted
"""
Pruebas de la interfaz común de los algoritmos: cualquiera del registro se entrena y clasifica igual.

Entrada: un vectorizador TF-IDF y unos pocos textos inventados.
Salida: resultado de pytest.
"""

import numpy as np
import pytest

from src.modeling.models import MODELS
from src.modeling.vectorize_tfidf import build_scenario_vectorizer

TEXTS = ["free prize money click now", "win cash offer now", "meeting about the project report",
         "invoice payment for the account", "cheap pills free offer", "team schedule for monday"]
SPAM = np.array([1, 1, 0, 0, 1, 0])


def test_registry_has_four_algorithms():
    assert len(MODELS) >= 4 and len({m.name for m in MODELS}) == len(MODELS)


@pytest.mark.parametrize("algorithm", MODELS, ids=lambda m: m.name)
def test_every_algorithm_follows_the_interface(algorithm):
    params = {k: v[0] for k, v in algorithm.grid.items()}
    model = algorithm(build_scenario_vectorizer("both").fit(TEXTS), params, threshold=None).train(TEXTS, SPAM)
    assert set(model.predict(["free money now", "project meeting"])) <= {0, 1}
    assert model.score(TEXTS).shape == (len(TEXTS),)

"""
Registro de modelos: lista MODELS que run.py compara y evalúa.

Para añadir un modelo, crea src/modeling/models/<nombre>.py con una subclase de common.SpamModel
(name, grid, build) e inclúyela en esta lista.
"""

from .linear_svm import LinearSVM
from .logistic_regression import LogisticRegression
from .naive_bayes import NaiveBayes
from .random_forest import RandomForest

MODELS = [NaiveBayes, LogisticRegression, LinearSVM, RandomForest]

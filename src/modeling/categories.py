"""
Segunda etapa: categoría de los correos legítimos (Finanzas, Trabajo, Soporte u Otros).

Uso: python -m src.modeling.categories
Entrada: dataset/splits/<escenario>/*.csv (solo ham y sin Personal, que no existe en español), la
configuración TF-IDF del escenario y los algoritmos y rejillas de src/modeling/models/.
Proceso, por escenario: validación cruzada estratificada de 5 particiones sobre
entrenamiento+validación de los 4 algoritmos (uno contra el resto por categoría). Se elige el de
mejor F1 macro cuyo tiempo, sumado al de la etapa de spam (de results/metrics/), cumple los
objetivos de 100 correos en menos de 60 s y un correo en menos de 2 s; se entrena solo con
entrenamiento y se evalúa una vez en prueba.
Salida: results/metrics_category/<modelo>/<escenario>.csv y
results/models/<escenario>_<modelo>_category.joblib. La etapa de spam (run.py) no cambia.
"""

import csv
import json
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier

from src.shared.paths import MODELS_DIR, RESULTS_DIR
from src.shared.text_cleaning import clean_text

from .common import SCENARIOS, cv_folds, fit_vectorizer, load_split
from .models import MODELS
from .run import measure_time, raw_emails, write_csv

CATEGORIES = ["Finanzas", "Trabajo", "Soporte", "Otros"]
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
COLUMNS = ["scenario", "model", "evaluation", "params", *(c for m in METRICS for c in (m, f"{m}_std")),
           *(f"f1_{c}" for c in CATEGORIES), "confusion", "batch_100_seconds", "single_email_seconds"]
TIME_LIMITS = {"batch_100_seconds": 60.0, "single_email_seconds": 2.0}   # both stages together


class CategoryModel:
    """Vectorizer + one-vs-rest estimator; predicts the category of raw ham emails."""

    def __init__(self, vectorizer, estimator, name: str, params: dict):
        self.vectorizer, self.estimator, self.name, self.params = vectorizer, estimator, name, params

    def predict(self, texts) -> np.ndarray:
        return self.estimator.predict(self.vectorizer.transform([clean_text(str(t)) for t in texts]))

    def save(self, path) -> None:
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> "CategoryModel":
        return joblib.load(path)


def build(algorithm, params: dict):
    return OneVsRestClassifier(algorithm().build(**params))


def train(algorithm, params: dict, scenario: str, texts, y) -> CategoryModel:
    """Same procedure as the spam stage: vectorizer fitted on the training texts, then the estimator."""
    vectorizer = fit_vectorizer(scenario, texts)
    estimator = build(algorithm, params).fit(vectorizer.transform([clean_text(str(t)) for t in texts]), y)
    return CategoryModel(vectorizer, estimator, algorithm.name, params)


def ham_split(scenario: str, split: str) -> pd.DataFrame:
    df = load_split(scenario, split)
    df = df[df["label"].isin(CATEGORIES)].reset_index(drop=True)
    df["y"] = df["label"]
    return df


def evaluate_categories(y, pred) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=CATEGORIES, average="macro",
                                                               zero_division=0)
    per_class = f1_score(y, pred, labels=CATEGORIES, average=None, zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "macro_precision": float(precision),
            "macro_recall": float(recall), "macro_f1": float(f1),
            **{f"f1_{c}": float(v) for c, v in zip(CATEGORIES, per_class)},
            "confusion": json.dumps(confusion_matrix(y, pred, labels=CATEGORIES).tolist())}


def cross_validate(algorithm, folds: list[tuple]) -> dict:
    """Best configuration of the grid by mean macro F1, with mean and standard deviation per metric."""
    candidates = []
    for values in product(*algorithm.grid.values()):
        params = dict(zip(algorithm.grid, values))
        scores = [evaluate_categories(y_va, build(algorithm, params).fit(x_tr, y_tr).predict(x_va))
                  for x_tr, y_tr, x_va, y_va in folds]
        summary = {"params": params}
        for m in METRICS:
            values_m = np.array([s[m] for s in scores])
            summary[m], summary[f"{m}_std"] = float(values_m.mean()), float(values_m.std(ddof=1))
        candidates.append(summary)
    return max(candidates, key=lambda c: c["macro_f1"])


def spam_stage_seconds(scenario: str) -> dict:
    """Timings of the selected spam model, from its test row in results/metrics/."""
    for path in (RESULTS_DIR / "metrics").glob(f"*/{scenario}.csv"):
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["evaluation"] == "test":
                    return {k: float(row[k]) for k in TIME_LIMITS}
    raise SystemExit(f"No spam model results for {scenario}: run src.modeling.run first.")


def run_scenario(scenario: str) -> None:
    train_df, val_df, test_df = (ham_split(scenario, s) for s in ("train", "val", "test"))
    folds = cv_folds(pd.concat([train_df, val_df], ignore_index=True), fit_vectorizer(scenario, train_df["text"]))
    cv = {}
    for algorithm in MODELS:
        cv[algorithm.name] = cross_validate(algorithm, folds)
        print(f"[{scenario}] cv {algorithm.name}: " + " ".join(f"{m}={cv[algorithm.name][m]:.3f}" for m in METRICS))

    spent = spam_stage_seconds(scenario)
    budget = {k: TIME_LIMITS[k] - spent[k] for k in TIME_LIMITS}
    for best in sorted(cv, key=lambda name: cv[name]["macro_f1"], reverse=True):
        algorithm = next(a for a in MODELS if a.name == best)
        model = train(algorithm, cv[best]["params"], scenario, train_df["text"], train_df["y"].to_numpy())
        path = MODELS_DIR / f"{scenario}_{best}_category.joblib"
        model.save(path)
        timing = measure_time(path, raw_emails(scenario))
        if all(timing[k] < budget[k] for k in TIME_LIMITS):
            break
        path.unlink()
        print(f"[{scenario}] {best} discarded: {timing['single_email_seconds']:.2f} s per email exceeds the "
              f"{budget['single_email_seconds']:.2f} s left by the spam stage")
    else:
        raise SystemExit(f"No category model meets the time limits for {scenario}.")
    test_row = {**evaluate_categories(test_df["y"].to_numpy(), model.predict(test_df["text"])), **timing}
    print(f"[{scenario}] test {best}: " + " ".join(f"{m}={test_row[m]:.3f}" for m in METRICS))

    for name, row in cv.items():
        common = {"scenario": scenario, "model": name, "params": json.dumps(row["params"])}
        rows = [{**{c: row[c] for c in COLUMNS if c in row}, **common, "evaluation": "cv"}]
        if name == best:
            rows.append({**common, "evaluation": "test", **test_row})
        write_csv(rows, RESULTS_DIR / "metrics_category" / name / f"{scenario}.csv", COLUMNS)


def main() -> None:
    for scenario in SCENARIOS:
        run_scenario(scenario)


if __name__ == "__main__":
    main()

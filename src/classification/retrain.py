"""
Reentrenamiento de los dos modelos bilingües (spam y categoría) con los correos de Gmail etiquetados
a mano, buscando la variante que mejor funciona con correos reales.

Uso: python -m src.classification.retrain
Entrada: dataset/splits/both/{train,test}.csv, los modelos originales de results/dataset/models/
(algoritmo, hiperparámetros y umbral elegidos en la fase de modelado) y, de cada cuenta,
data/gmail/<cuenta>.jsonl con data/gmail/labels_<cuenta>.csv. Solo se usan etiquetas revisadas a
mano; las etiquetas de Gmail se ignoran.
Proceso:
- Junta las etiquetas de todas las cuentas antes de entrenar: cada buzón está dominado por clases
  distintas (uno por correo académico, otro por publicidad) y juntos equilibran mejor las cinco.
  Cada correo va a prueba (20 %) o a entrenamiento según un hash de su id, de modo que nunca cambia
  de conjunto al añadir datos.
- El algoritmo no cambia: es el que se eligió con los corpus en la fase de modelado (regresión
  logística en las dos etapas), que era el propósito de esa fase. Variantes por etapa: datos de
  entrenamiento (corpus + Gmail; corpus + Gmail con cada correo de Gmail contando 3 veces; solo
  Gmail) x la rejilla de hiperparámetros de ese algoritmo, que incluye equilibrar las clases
  (class_weight balanced) y, en spam, el umbral.
- Validación cruzada de 5 particiones sobre el entrenamiento de Gmail, estratificada por clase y
  cuenta: cada partición entrena con los datos de la variante y valida solo con correos de Gmail.
  También se valida así el modelo original y la referencia (corpus + Gmail con los hiperparámetros
  originales, lo que hacía este script antes de buscar variantes). Cada variante, entrenada con todo
  el entrenamiento, se mide además en la validación del corpus (dataset/splits/both/val.csv), que no
  se usa para nada más: las cuentas nuevas no se parecerán a estas, así que no debe olvidar el resto
  del correo.
- Selección: entre las variantes que en la validación del corpus mantienen la precisión de spam
  >= 0.85 (objetivo 0.80 más margen) o, en categoría, pierden como mucho 0.05 de F1 macro respecto al
  modelo original, la de mejor F1 (spam, con precisión media >= 0.85) o F1 macro (categoría) en la
  validación cruzada de Gmail. Solo sustituye a la referencia si la supera en más de una desviación
  típica de la referencia; si no, la diferencia no se distingue del azar y se queda la referencia.
- El original, la referencia y la variante elegida se evalúan una sola vez en la prueba de Gmail
  (cada etapa y el sistema completo de cinco clases) y en la del corpus; se cronometra la elegida.
Salida: results/data/metrics/{labels,spam_cv,category_cv,test}.csv (solo cifras agregadas, sin
textos ni identificadores de correo), results/data/models/{spam,category}.joblib (los modelos
elegidos) y retrain.json (las cuentas usadas, para que borrar una cuenta borre también estos modelos).
Los modelos originales no se modifican. test_results() devuelve las filas de test.csv para el panel.
"""

import csv
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from src.modeling import categories
from src.modeling.categories import evaluate_categories, ham_split
from src.modeling.common import (CV_FOLDS, METRICS, SEED, CategoryModel, SpamModel, cross_validate, evaluate,
                                 fit_vectorizer, load_split, select, spam_score, decide)
from src.modeling.models import MODELS
from src.modeling.run import measure_time, write_csv
from src.modeling.vectorize_tfidf import build_scenario_vectorizer
from src.shared.paths import DATA_RESULTS_DIR, emails_path
from src.shared.text_cleaning import clean_text, email_text

from .mailbox import (LABELS, RETRAIN_RECORD, RETRAINED_CATEGORY_MODEL, RETRAINED_SPAM_MODEL, accounts,
                      model_paths, read_jsonl, read_labels)

SCENARIO = "both"
TEST_PERCENT = 20
GMAIL_WEIGHT = 3
# name -> (train with the corpus as well, times each Gmail email counts)
DATA_VARIANTS = {"corpus+gmail": (True, 1), f"corpus+gmail_x{GMAIL_WEIGHT}": (True, GMAIL_WEIGHT),
                 "gmail": (False, 1)}
BASELINE_DATA = "corpus+gmail"
CATEGORY_METRICS = categories.METRICS
METRICS_DIR = DATA_RESULTS_DIR / "metrics"
MIN_CORPUS_PRECISION = 0.85     # spam precision target (0.80) plus the modeling margin
MAX_CORPUS_DROP = 0.05          # category: macro F1 that may be lost on the corpus validation set
# Only what the selection rule and results/data/RESULTS.md use; everything else is reproducible
SPAM_CV_COLUMNS = ["data", "params", "threshold", "precision", "precision_std", "recall", "recall_std", "f1",
                   "f1_std", "corpus_val_precision", "selected"]
CATEGORY_CV_COLUMNS = ["data", "params", "accuracy", "accuracy_std", "macro_f1", "macro_f1_std",
                       "corpus_val_macro_f1", "selected"]
TEST_COLUMNS = ["stage", "version", "test_set", "emails", "accuracy", "precision", "recall", "f1", "tn", "fp",
                "fn", "tp", "macro_f1", *(f"f1_{c}" for c in LABELS), "confusion", "batch_100_seconds",
                "single_email_seconds"]


def test_results() -> list[dict]:
    """Rows of the last retraining's test.csv (original, baseline and selected; Gmail and corpus test sets)."""
    path = METRICS_DIR / "test.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_table(rows: list[dict], path, columns: list[str]) -> None:
    """CSV with only `columns`, numbers rounded to 4 decimals."""
    write_csv([{c: round(r[c], 4) if isinstance(r.get(c), float) else r.get(c, "") for c in columns}
               for r in rows], path, columns)


def in_test(message_id: str) -> bool:
    """Stable assignment: depends only on the message id."""
    return int(hashlib.sha256(message_id.encode()).hexdigest(), 16) % 100 < TEST_PERCENT


def labelled_gmail() -> pd.DataFrame:
    """Labelled emails of every account together, with the cleaned text the models see."""
    rows = []
    for account in accounts():
        labels = read_labels(account)
        rows += [{"account": account, "raw": email_text(e["subject"], e["body"]), "label": labels[e["id"]],
                  "test": in_test(e["id"])} for e in read_jsonl(emails_path(account)) if e["id"] in labels]
    df = pd.DataFrame(rows, columns=["account", "raw", "label", "test"])
    df["text"] = [clean_text(t) for t in df["raw"]]
    return df


# ---------- training data of a variant ----------

def assemble(corpus: pd.DataFrame, gmail: pd.DataFrame, data: str) -> tuple[list, list, np.ndarray]:
    """Texts to fit the vectorizer (each email once) and texts + targets to fit the estimator (Gmail
    emails repeated `weight` times, which equals a sample weight for these linear models)."""
    use_corpus, weight = DATA_VARIANTS[data]
    parts = [corpus] if use_corpus else []
    unique = pd.concat([*parts, gmail], ignore_index=True)
    repeated = pd.concat([*parts, *[gmail] * weight], ignore_index=True)
    return unique["text"].tolist(), repeated["text"].tolist(), repeated["y"].to_numpy()


class _MemoTokenizer:
    """Caches the (slow, stemming) tokenizer during cross-validation; the saved models use the plain one."""

    def __init__(self, tokenizer):
        self.tokenizer, self.cache = tokenizer, {}

    def __call__(self, text: str) -> list[str]:
        if text not in self.cache:
            self.cache[text] = self.tokenizer(text)
        return self.cache[text]


def gmail_folds(gmail_train: pd.DataFrame, corpus: pd.DataFrame, data: str, memo: _MemoTokenizer) -> list[tuple]:
    """5 folds of the Gmail training emails (stratified by class and account). Each fold trains on the
    variant's data with that fold's Gmail part and validates on Gmail emails only."""
    skf = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
    folds = []
    for tr, va in skf.split(gmail_train["text"], gmail_train["label"] + gmail_train["account"]):
        unique, texts, y = assemble(corpus, gmail_train.iloc[tr], data)
        vectorizer = build_scenario_vectorizer(SCENARIO).set_params(tokenizer=memo).fit(unique)
        validation = gmail_train.iloc[va]
        folds.append((vectorizer.transform(texts), y, vectorizer.transform(validation["text"]),
                      validation["y"].to_numpy(), validation["text"].tolist()))
    return folds


def summarize(scores: list[dict], metrics) -> dict:
    out = {}
    for m in metrics:
        values = np.array([s[m] for s in scores])
        out[m], out[f"{m}_std"] = float(values.mean()), float(values.std(ddof=1))
    return out


# ---------- stage 1: spam ----------

def spam_cv(gmail_train: pd.DataFrame, corpus: pd.DataFrame, base: SpamModel) -> list[dict]:
    """One row per data variant x algorithm (its best hyperparameters and threshold), plus the original
    model and the baseline retraining validated on the same Gmail folds."""
    memo, rows = _MemoTokenizer(build_scenario_vectorizer(SCENARIO).tokenizer), []
    original = [evaluate(y_va, base.predict(texts)) for *_, y_va, texts in
                gmail_folds(gmail_train, corpus, BASELINE_DATA, memo)]
    rows.append({"data": "none (original)", "model": base.name, "params": base.params,
                 "threshold": base.threshold, **summarize(original, METRICS)})
    for data in DATA_VARIANTS:
        folds = gmail_folds(gmail_train, corpus, data, memo)
        four = [f[:4] for f in folds]
        if data == BASELINE_DATA:
            scores = [evaluate(y_va, decide(spam_score(base.build(**base.params).fit(x_tr, y_tr), x_va),
                                            base.threshold)) for x_tr, y_tr, x_va, y_va in four]
            rows.append({"data": f"{data} (baseline)", "model": base.name, "params": base.params,
                         "threshold": base.threshold, **summarize(scores, METRICS)})
        for algorithm in (a for a in MODELS if a.name == base.name):
            rows.append({"data": data, "model": algorithm.name, **cross_validate(algorithm(), four)})
            print(f"spam cv {data:16} {algorithm.name:19}: " + " ".join(f"{m}={rows[-1][m]:.3f}" for m in METRICS))
    return rows


def train_spam(model: str, params: dict, threshold, data: str, corpus: pd.DataFrame, gmail: pd.DataFrame) -> SpamModel:
    algorithm = next(a for a in MODELS if a.name == model)
    unique, texts, y = assemble(corpus, gmail, data)
    return algorithm(fit_vectorizer(SCENARIO, unique), params, threshold).train(texts, y)


# ---------- stage 2: category ----------

def category_cv(gmail_train: pd.DataFrame, corpus: pd.DataFrame, base: CategoryModel) -> list[dict]:
    memo, rows = _MemoTokenizer(build_scenario_vectorizer(SCENARIO).tokenizer), []
    original = [evaluate_categories(y_va, base.predict(texts)) for *_, y_va, texts in
                gmail_folds(gmail_train, corpus, BASELINE_DATA, memo)]
    rows.append({"data": "none (original)", "model": base.name, "params": base.params,
                 **summarize(original, CATEGORY_METRICS)})
    for data in DATA_VARIANTS:
        folds = [f[:4] for f in gmail_folds(gmail_train, corpus, data, memo)]
        if data == BASELINE_DATA:
            algorithm = next(a for a in MODELS if a.name == base.name)
            scores = [evaluate_categories(y_va, categories.build(algorithm, base.params).fit(x_tr, y_tr).predict(x_va))
                      for x_tr, y_tr, x_va, y_va in folds]
            rows.append({"data": f"{data} (baseline)", "model": base.name, "params": base.params,
                         **summarize(scores, CATEGORY_METRICS)})
        for algorithm in (a for a in MODELS if a.name == base.name):
            rows.append({"data": data, "model": algorithm.name, **categories.cross_validate(algorithm, folds)})
            print(f"category cv {data:16} {algorithm.name:19}: " +
                  " ".join(f"{m}={rows[-1][m]:.3f}" for m in CATEGORY_METRICS))
    return rows


def train_category(model: str, params: dict, data: str, corpus: pd.DataFrame, gmail: pd.DataFrame) -> CategoryModel:
    algorithm = next(a for a in MODELS if a.name == model)
    unique, texts, y = assemble(corpus, gmail, data)
    vectorizer = fit_vectorizer(SCENARIO, unique)
    estimator = categories.build(algorithm, params).fit(vectorizer.transform(texts), y)
    return CategoryModel(vectorizer, estimator, model, params)


# ---------- evaluation and reports ----------

def evaluate_pipeline(labels, spam: SpamModel, category: CategoryModel, texts: list[str]) -> dict:
    """Both stages together on the five classes: Spam, or the category of an email taken for ham."""
    is_spam = spam.predict(texts)
    ham = [t for t, s in zip(texts, is_spam) if not s]
    guesses = iter(category.predict(ham) if ham else [])
    pred = ["Spam" if s else str(next(guesses)) for s in is_spam]
    precision, recall, f1, _ = precision_recall_fscore_support(labels, pred, labels=list(LABELS), average="macro",
                                                               zero_division=0)
    per_class = f1_score(labels, pred, labels=list(LABELS), average=None, zero_division=0)
    return {"accuracy": float(accuracy_score(labels, pred)), "macro_precision": float(precision),
            "macro_recall": float(recall), "macro_f1": float(f1),
            **{f"f1_{c}": float(v) for c, v in zip(LABELS, per_class)},
            "confusion": json.dumps(confusion_matrix(labels, pred, labels=list(LABELS)).tolist())}


def label_counts(gmail: pd.DataFrame) -> list[dict]:
    """Emails per class: training and test, and per account under an anonymous name."""
    names = {a: f"account_{i}" for i, a in enumerate(sorted(gmail["account"].unique()), 1)}
    rows = []
    for label in [*LABELS, "Total"]:
        part = gmail if label == "Total" else gmail[gmail["label"] == label]
        rows.append({"class": label, "train": int((~part["test"]).sum()), "test": int(part["test"].sum()),
                     "total": len(part), **{n: int((part["account"] == a).sum()) for a, n in names.items()}})
    return rows


def choose(rows: list[dict], allowed, score: str, best_of) -> dict:
    """Best allowed variant; it replaces the baseline only if it beats it by more than one standard deviation."""
    baseline = next(r for r in rows if r["data"].endswith("(baseline)"))
    candidates = [r for r in rows if r["data"] in DATA_VARIANTS and allowed(r)]
    best = best_of(candidates) if candidates else baseline
    return best if best[score] > baseline[score] + baseline[f"{score}_std"] else baseline


def main() -> None:
    gmail = labelled_gmail()
    if gmail.empty:
        raise SystemExit("No labelled Gmail emails yet: label some with src.classification.label first.")
    gmail["y"] = (gmail["label"] == "Spam").astype(int)
    train, test = gmail[~gmail["test"]].reset_index(drop=True), gmail[gmail["test"]].reset_index(drop=True)
    spam_path, category_path = model_paths()
    base_spam, base_category = SpamModel.load(spam_path), CategoryModel.load(category_path)
    corpus, corpus_ham = load_split(SCENARIO, "train"), ham_split(SCENARIO, "train")
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    counts = label_counts(gmail)
    write_csv(counts, METRICS_DIR / "labels.csv", list(counts[0]))
    print(f"Accounts: {gmail['account'].nunique()}; Gmail emails: {len(train)} train, {len(test)} test.")

    # Stage 1: cross-validation of every variant, then the selected one
    corpus_val, corpus_val_ham = load_split(SCENARIO, "val"), ham_split(SCENARIO, "val")
    spam_rows = spam_cv(train, corpus, base_spam)
    for r in spam_rows:
        model = base_spam if r["data"] == "none (original)" else train_spam(
            r["model"], r["params"], r["threshold"], r["data"].removesuffix(" (baseline)"), corpus, train)
        r.update({f"corpus_val_{m}": v for m, v in evaluate(corpus_val["y"].to_numpy(), model.predict(corpus_val["text"])).items()
                  if m in METRICS})
    best_spam = choose(spam_rows, lambda r: r["corpus_val_precision"] >= MIN_CORPUS_PRECISION, "f1", select)
    # Stage 2: same, only with ham emails
    train_ham = train[train["label"] != "Spam"].assign(y=lambda d: d["label"]).reset_index(drop=True)
    category_rows = category_cv(train_ham, corpus_ham, base_category)
    for r in category_rows:
        model = base_category if r["data"] == "none (original)" else train_category(
            r["model"], r["params"], r["data"].removesuffix(" (baseline)"), corpus_ham, train_ham)
        r.update({f"corpus_val_{m}": v for m, v in evaluate_categories(
            corpus_val_ham["y"].to_numpy(), model.predict(corpus_val_ham["text"])).items() if m in CATEGORY_METRICS})
    floor = category_rows[0]["corpus_val_macro_f1"] - MAX_CORPUS_DROP
    best_cat = choose(category_rows, lambda r: r["corpus_val_macro_f1"] >= floor, "macro_f1",
                      lambda rows: max(rows, key=lambda r: r["macro_f1"]))
    for rows, best, path, columns in ((spam_rows, best_spam, "spam_cv.csv", SPAM_CV_COLUMNS),
                                      (category_rows, best_cat, "category_cv.csv", CATEGORY_CV_COLUMNS)):
        write_table([{**r, "params": json.dumps(r["params"]), "selected": r is best} for r in rows],
                  METRICS_DIR / path, columns)

    versions = {
        "original": ("none (original)", base_spam, base_category),
        "baseline": (BASELINE_DATA, train_spam(base_spam.name, base_spam.params, base_spam.threshold, BASELINE_DATA,
                                               corpus, train),
                     train_category(base_category.name, base_category.params, BASELINE_DATA, corpus_ham, train_ham)),
        "selected": (f"spam: {best_spam['data']}; category: {best_cat['data']}",
                     train_spam(best_spam["model"], best_spam["params"], best_spam["threshold"],
                                best_spam["data"].removesuffix(" (baseline)"), corpus, train),
                     train_category(best_cat["model"], best_cat["params"], best_cat["data"].removesuffix(" (baseline)"),
                                    corpus_ham, train_ham)),
    }
    _, spam, category = versions["selected"]
    RETRAINED_SPAM_MODEL.parent.mkdir(parents=True, exist_ok=True)
    spam.save(RETRAINED_SPAM_MODEL)
    category.save(RETRAINED_CATEGORY_MODEL)
    sample = test["raw"].sample(min(100, len(test)), random_state=SEED).tolist()
    timing = {"spam": measure_time(RETRAINED_SPAM_MODEL, sample),
              "category": measure_time(RETRAINED_CATEGORY_MODEL, sample)}

    test_ham = test[test["label"] != "Spam"]
    corpus_test, corpus_test_ham = load_split(SCENARIO, "test"), ham_split(SCENARIO, "test")
    rows = []
    for version, (data, s, c) in versions.items():
        common = {"version": version, "data": data}
        spam_info = {**common, "stage": "spam", "model": s.name, "params": json.dumps(s.params), "threshold": s.threshold}
        cat_info = {**common, "stage": "category", "model": c.name, "params": json.dumps(c.params)}
        extra = timing if version == "selected" else {}
        rows += [{**spam_info, "test_set": "gmail", "emails": len(test), **extra.get("spam", {}),
                  **evaluate(test["y"].to_numpy(), s.predict(test["text"]))},
                 {**spam_info, "test_set": "corpus", "emails": len(corpus_test),
                  **evaluate(corpus_test["y"].to_numpy(), s.predict(corpus_test["text"]))},
                 {**cat_info, "test_set": "gmail", "emails": len(test_ham), **extra.get("category", {}),
                  **evaluate_categories(test_ham["label"].to_numpy(), c.predict(test_ham["text"]))},
                 {**cat_info, "test_set": "corpus", "emails": len(corpus_test_ham),
                  **evaluate_categories(corpus_test_ham["y"].to_numpy(), c.predict(corpus_test_ham["text"]))},
                 {**common, "stage": "both", "model": f"{s.name} + {c.name}", "test_set": "gmail",
                  "emails": len(test), **evaluate_pipeline(test["label"].tolist(), s, c, test["text"].tolist())}]
    write_table(rows, METRICS_DIR / "test.csv", TEST_COLUMNS)

    # Which accounts the committed models learned from, so that deleting an account also deletes them
    record = {"accounts": sorted(gmail["account"].unique())}
    RETRAIN_RECORD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    for r in rows:
        if r["stage"] == "spam":
            detail = f"precision={r['precision']:.3f} recall={r['recall']:.3f} f1={r['f1']:.3f}"
        else:
            detail = f"macro_f1={r['macro_f1']:.3f}"
        print(f"test {r['version']:8} {r['stage']:8} on {r['test_set']:6}: accuracy={r['accuracy']:.3f} {detail}")
    print(f"Selected spam: {best_spam['data']}, {best_spam['model']} {best_spam['params']} "
          f"threshold {best_spam['threshold']}; category: {best_cat['data']}, {best_cat['model']} {best_cat['params']}")
    print(f"Saved {METRICS_DIR.relative_to(DATA_RESULTS_DIR.parent.parent)}/*.csv and the selected models in "
          f"{RETRAINED_SPAM_MODEL.parent.relative_to(DATA_RESULTS_DIR.parent.parent)}/")


if __name__ == "__main__":
    main()

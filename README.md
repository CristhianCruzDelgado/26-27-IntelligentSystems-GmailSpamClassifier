# Gmail Spam Classifier

Spam detector and email categorizer for Gmail in English and Spanish. What it does and why: [PRODUCT.md](PRODUCT.md).
How well it works: [results/RESULTS.md](results/RESULTS.md). This file only explains how to run it.

## Installation

Requires Python 3.12. Every command below is run from the repository root.

```bash
git clone https://github.com/CristhianCruzDelgado/26-27-IntelligentSystems-GmailSpamClassifier.git
cd 26-27-IntelligentSystems-GmailSpamClassifier
sudo apt update && sudo apt install python3 python3-pip python3-venv
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Structure

```
src/
  shared/            used by several modules
    paths.py           project folders, per-account file names, --account validation
    text_cleaning.py   text cleaning applied in training and in classification
  modeling/          corpora → trained models
    preprocess_enron.py, preprocess_spanish.py, vectorize_tfidf.py
    run.py             stage 1: spam vs ham
    categories.py      stage 2: category of ham emails (Finanzas, Trabajo, Soporte, Otros)
    common.py          data loading, metrics, cross-validation, SpamModel interface
    models/            one module per algorithm + MODELS registry
  gmail/             Gmail connector: OAuth and download (README.md, GOOGLE_CLOUD.md)
  classification/    downloaded emails → Spam or category; manual labels; retraining; account deletion
  ui/                Streamlit web dashboard
    __init__.py        package marker
    app.py             entry point, sidebar configuration, and tabbed navigation
    state.py           cached model loaders and local I/O helpers
    views/
      __init__.py      package marker
      dashboard.py     tab 1: KPIs, category distribution, classification triggers, and history
      review.py        tab 2: manual review and one-click relabelling
      retrain.py       tab 3: on-demand retraining and original vs. retrained metrics
      accounts.py      tab 4: OAuth 2.0 download and local account deletion

dataset/             corpora and splits/<scenario>/{train,val,test}.csv
results/
  metrics/<model>/<scenario>.csv            stage 1: cross-validation and test metrics
  metrics_category/<model>/<scenario>.csv   stage 2: cross-validation and test metrics
  models/<scenario>_<model>.joblib          stage 1: selected model per scenario
  models/<scenario>_<model>_category.joblib stage 2: selected model per scenario
  RESULTS.md                         results explained
secrets/             git-ignored: credentials.json and token_<account>.json
data/gmail/          git-ignored: <account>.jsonl (emails) and labels_<account>.csv
results/gmail/       git-ignored: <account>.jsonl (classification results)
results/models/*_gmail.*   git-ignored: retrained models + record
```

## 1. Modeling (optional: the trained models are already in `results/`)

About 12 minutes. Each step only needs the outputs of the previous ones.

```bash
python -m src.modeling.preprocess_enron     # → dataset/enron_multiclass_balanced.csv
python -m src.modeling.preprocess_spanish   # → dataset/spanish_multiclass_balanced.csv
python -m src.modeling.vectorize_tfidf      # → dataset/splits/<scenario>/
python -m src.modeling.run                  # → results/metrics/, results/models/
python -m src.modeling.categories           # → results/metrics_category/, results/models/*_category.joblib
```

**Adding an algorithm**: create `src/modeling/models/<name>.py` with a subclass of `SpamModel` that
sets `name`, `grid` (hyperparameter values to search) and `build(**params)` (returns a scikit-learn
estimator), then add it to `MODELS` in `src/modeling/models/__init__.py`. `run.py` and
`categories.py` pick it up.

## 2. Gmail: download emails

Needs a one-time Google Cloud setup: see [src/gmail/README.md](src/gmail/README.md).

```bash
python -m src.gmail.fetch --account <name>                     # unread emails → data/gmail/<name>.jsonl
python -m src.gmail.fetch --account <name> --all --limit 2000  # random sample of all received emails
```

By default only unread emails are downloaded. Unread mail in a personal account is mostly
promotional, so to label a varied set for retraining use `--all` (read and unread received emails)
with `--limit N`, which downloads a random sample of N new emails; repeat it to add more. See
[src/gmail/README.md](src/gmail/README.md#run).

## 3. Classify

```bash
python -m src.classification.classify                                 # every account in data/gmail/
python -m src.classification.classify --account <name>                # one account
python -m src.classification.classify --account <name> --id <message-id>   # one email (printed)
```

Results go to `results/gmail/<name>.jsonl`, one line per email: `id`, `label` (`spam` or `ham`),
`spam_probability` (the spam model's estimated probability that the email is spam; it is labelled
spam from 0.4, the threshold chosen in cross-validation), `category` (`Spam`, or for ham emails
`Finanzas`, `Trabajo`, `Soporte` or `Otros`) and `model` (`original` or `retrained`). No subject or
body is copied. Only emails without a result are classified, so the command can be repeated after
every download. Add `--retrained` to use the models retrained with Gmail emails; to reclassify an
account from scratch, delete its results file first. Nothing is changed in Gmail.

## 4. Label and retrain (optional)

```bash
python -m src.classification.label --account <name> --limit 200   # manual review → data/gmail/labels_<name>.csv
python -m src.classification.retrain                  # → results/models/*_gmail.joblib + both_retrain_gmail.json
```

`label` shows each unlabelled email in the terminal and asks its class: `s` (Spam), `f` (Finanzas),
`t` (Trabajo), `p` (Soporte), `o` (Otros), `k` (skip) or `q` (quit); it resumes where it stopped.
Emails come in a fixed pseudo-random order, so any number reviewed is a random sample of the mailbox
rather than just the newest; `--limit N` stops after labelling N emails in that session (omit it to go
through all of them), and running it again continues the same sample. The
labels file can also be written by hand (columns `id,label`, label being one of those five classes).
`retrain` retrains both stages with every account's labels; it prints and saves (`.json`) which
accounts and how many emails were used and the metrics of the original and retrained models.

## 5. Web dashboard (Streamlit)

All the steps above (downloading emails, classifying, reviewing uncertain predictions, retraining,
and deleting account data) can also be run from the local web interface:

```bash
streamlit run src/ui/app.py

```

The app opens in your browser (`http://localhost:8501`) and reads/writes the exact same local files under `data/gmail/` and `results/`.

## Adding a new account

Read [GOOGLE_CLOUD.md](src/gmail/GOOGLE_CLOUD.md) if Google Cloud is new to you, then follow
[Adding another person's account](src/gmail/README.md#adding-another-persons-account) (consent, test
user, sign-in). The full sequence:

```bash
python -m src.gmail.fetch --account ana             # sign in as ana, download
python -m src.classification.classify --account ana
python -m src.classification.label --account ana    # optional
python -m src.classification.retrain                # optional
```

## Deleting an account

```bash
python -m src.classification.delete_account --account <name>
```

Deletes the account's token, emails, labels and results, and the retrained models if they used that
account (retrain again afterwards). It lists the files and asks to type the name to confirm. The
owner revokes Google's access at <https://myaccount.google.com/connections>.

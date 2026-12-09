# Gmail Spam Classifier

Spam detector and email categorizer for Gmail in English and Spanish. What it does and why: [PRODUCT.md](PRODUCT.md).
How well it works: on the corpora, [results/dataset/RESULTS.md](results/dataset/RESULTS.md); on real
Gmail emails after retraining, [results/data/RESULTS.md](results/data/RESULTS.md). This file only explains how to run it.

## Installation

Requires Python 3.12 and runs on Linux, macOS and Windows. Every command below is run from the
repository root, with the virtual environment active.

```bash
git clone https://github.com/CristhianCruzDelgado/26-27-IntelligentSystems-GmailSpamClassifier.git
cd 26-27-IntelligentSystems-GmailSpamClassifier
```

| System | Install Python 3.12 | Create and activate the environment |
|---|---|---|
| Linux (Debian/Ubuntu) | `sudo apt update && sudo apt install python3 python3-pip python3-venv` | `python3 -m venv venv && source venv/bin/activate` |
| macOS | from [python.org](https://www.python.org/downloads/) or `brew install python@3.12` | `python3 -m venv venv && source venv/bin/activate` |
| Windows (PowerShell) | from [python.org](https://www.python.org/downloads/) (tick *Add python.exe to PATH*) | `py -3.12 -m venv venv; venv\Scripts\Activate.ps1` |

```bash
pip install -r requirements.txt
```

Once the environment is active, `python` is the same command on every system.

## Structure

```
src/
  shared/            used by several modules
  modeling/          preprocess; vectorize; models
  gmail/             Gmail connector: OAuth and download (README.md, GOOGLE_CLOUD.md)
  classification/    downloaded emails; manual labels; labels in Gmail; retraining; account deletion
  panel/             web panel over the modules above and its user guide (GUIDE.md)
tests/               automated tests (pytest)
dataset/             corpora and splits/<scenario>/{train,val,test}.csv
results/
  dataset/           results on the corpora of dataset/ (modeling)
    metrics/<model>/<scenario>.csv            stage 1: cross-validation and test metrics
    metrics_category/<model>/<scenario>.csv   stage 2: cross-validation and test metrics
    models/<scenario>_<model>.joblib          stage 1: selected model per scenario
    models/<scenario>_<model>_category.joblib stage 2: selected model per scenario
    RESULTS.md                                results explained
  data/              results on the real Gmail emails of data/ (retraining)
    metrics/labels.csv                        labelled emails per class, split and (anonymous) account
    metrics/{spam,category}_cv.csv            cross-validation of every retraining variant
    metrics/test.csv                          original vs retrained models on the test emails
    RESULTS.md                                results explained
    models/          git-ignored: accounts used, spam.joblib, category.joblib, retrain.json (retrained models)
    predictions/     git-ignored: <account>.jsonl (classification results), applied_<account>.jsonl
                     (classes already applied as Gmail labels)
secrets/             git-ignored: credentials.json and token_<account>.json
data/gmail/          git-ignored: <account>.jsonl (emails) and labels_<account>.csv
```

## Panel

```bash
python -m streamlit run src/panel/app.py
```

A web page for the everyday use, without the terminal. It calls the same functions as the commands
below:

- **Main page**: check new email (download + classify), apply the classes as Gmail labels, sort every
  email again; cards with emails sorted (and not sorted yet), pending review, checked by the user,
  accuracy on those and labelled in Gmail; a chart of the emails per class.
- **All email**: the history of every classification, filtered by class, by status (pending review,
  checked by the user, or where the model was wrong) and by sender or subject; optionally the model's
  own guess, spam probability and model. Clicking an email shows it and moves it to another class.
- **Needs review**: the emails below the review threshold, least sure first, with the model's guess.
- **Teach**: unlabelled emails in the labelling order of step 4.2, without the model's guess.
- **Model**: labels of every account, retraining, its date and accounts, the original vs. retrained
  figures of `results/data/metrics/test.csv` and both `RESULTS.md` reports.
- **Sidebar**: account, settings (retrained or original models, the review threshold, and downloading
  read emails too with a limit, like `fetch --all --limit`), and account deletion.

By default it uses the retrained models when they exist and the review threshold of 0.5. What each part does, for the end user:
[src/panel/GUIDE.md](src/panel/GUIDE.md).

## 1. Modeling (optional: the trained models are already in `results/dataset/`)

About 12 minutes. Each step only needs the outputs of the previous ones.

```bash
python -m src.modeling.preprocess_enron     # → dataset/enron_multiclass_balanced.csv
python -m src.modeling.preprocess_spanish   # → dataset/spanish_multiclass_balanced.csv
python -m src.modeling.vectorize_tfidf      # → dataset/splits/<scenario>/
python -m src.modeling.run                  # → results/dataset/metrics/, results/dataset/models/
python -m src.modeling.categories           # → results/dataset/metrics_category/, results/dataset/models/*_category.joblib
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
python -m src.classification.classify                                      # every account in data/gmail/
python -m src.classification.classify --account <name>                     # one account
python -m src.classification.classify --account <name> --id <message-id>   # one email
python -m src.classification.classify --account <name> --retrained --show  # recommended: see below
```

Results go to `results/data/predictions/<name>.jsonl`, one line per email:

| Field | Content |
|---|---|
| `id` | Gmail message id |
| `classified_at` | date and time of the classification (UTC) |
| `label` | `spam` or `ham` |
| `spam_probability` | the spam model's estimated probability that the email is spam; it is spam from the threshold chosen in cross-validation (0.3 in both the original and the retrained model) |
| `category` | `Spam`, or for ham emails `Finanzas`, `Trabajo`, `Soporte` or `Otros` |
| `confidence` | estimated probability of that class: the spam probability, or for ham emails the probability of not being spam times that of the category |
| `status` | `auto`, or `pending` when the confidence is below the review threshold (0.5; change it with `--review-threshold`): those emails are not labelled in Gmail until the user chooses their class |
| `model` | `original` or `retrained` |

No subject or body is copied. Only emails without a result are classified, so the command can be
repeated after every download. Nothing is changed in Gmail: that is step 3.1.

- `--retrained` uses the models retrained with labelled Gmail emails (`results/data/models/`). Use it:
  on real mail the original models put fewer than 1 in 4 emails in the right class, the retrained ones
  more than 9 in 10 (see [results/data/RESULTS.md](results/data/RESULTS.md)).
- `--show` prints, for every email of the account, its class, confidence and status (`reviewed` if the
  user chose its class) next to its sender and subject, to check by eye whether it is right. It only prints to the terminal; the results
  file still stores no subject or sender. The command always prints how many emails went to each class.
- An email already classified is not classified again, even with other models. To classify every
  email of an account again (for example after retraining or after a first run without `--retrained`),
  add `--reclassify`: it discards the account's previous results first; manual labels are kept.

### 3.1 Apply the classes in Gmail (optional)

```bash
python -m src.classification.apply --account <name>
```

Adds to each classified email the Gmail label of its class: `Mail sorter/Spam`, `Mail sorter/Finance`,
`Mail sorter/Work`, `Mail sorter/Support` or `Mail sorter/Other`. The label is the mark that the email was
processed. Emails pending review are left out until the user chooses their class (step 4.2 or the panel).
Each email gets one label of the classifier: applying again, after an interruption or after a manual
correction replaces the previous one instead of adding another, and what was applied is recorded in
`results/data/predictions/applied_<name>.jsonl`. Nothing is deleted, moved, sent or marked as read. A manual
correction made in the panel on an email already labelled in Gmail is applied there at once.

## 4. Label and retrain (optional)

This is how `results/data/` was produced; following these steps with the same labels gives the same
figures (only the times change from one machine to another).

### 4.1 Download a sample of each account

```bash
python -m src.gmail.fetch --account <name> --all --limit 2000    # repeat for each account
```

`--all` takes read and unread received emails, so the sample is not only promotions. `results/data/`
used two accounts with 2,000 downloaded emails each, of which the first 800 in labelling order (4.2) were
labelled.

### 4.2 Label them by hand

```bash
python -m src.classification.label --account <name> --limit 800  # → data/gmail/labels_<name>.csv
```

`label` shows each unlabelled email in the terminal and asks its class: `s` (Spam), `f` (Finanzas),
`t` (Trabajo), `p` (Soporte), `o` (Otros), `k` (skip) or `q` (quit); it resumes where it stopped.
Emails come in a fixed pseudo-random order, so any number reviewed is a random sample of the mailbox
rather than just the newest; `--limit N` stops after labelling N emails in that session (omit it to go
through all of them), and running it again continues the same sample. The labels file can also be
written by hand (columns `id,label`, label being one of those five classes). Only these labels are used:
Gmail's own labels are not. The criteria followed for each class are in
[results/data/RESULTS.md](results/data/RESULTS.md#labelled-emails).

### 4.3 Retrain

```bash
python -m src.classification.retrain      # about 4 minutes → results/data/metrics/ + results/data/models/
```

What it does, step by step:

1. **Joins every account.** It reads the labels of every account in `data/gmail/` (accounts without a
   labels file add nothing) and puts them together before anything else. There is no other balancing
   of the data: each mailbox is dominated by different classes (one by university mail, another by
   advertising), so joining them is what gives every class real examples. Balanced class weights are
   also tried as a hyperparameter (step 3).
2. **Reserves 20 % for testing.** Each email goes to test or training from a hash of its message id, so
   it never changes group when more emails or accounts are added. The test emails are used only in step 5.
3. **Tries variants of each stage**, always with logistic regression, the algorithm chosen on the
   corpora in step 1 of this guide:

   | Variant | Values |
   |---|---|
   | Training data | `corpus+gmail`: corpus training split (`dataset/splits/both/train.csv`) + Gmail training emails; `corpus+gmail_x3`: the same with each Gmail email counted 3 times; `gmail`: Gmail training emails only |
   | `C` | 1, 10, 100, 1000 |
   | `class_weight` | none or balanced |
   | Spam threshold (stage 1 only) | 0.10 to 0.90 in steps of 0.05 |

   The category stage uses only legitimate emails (Gmail emails labelled Spam are left out). The TF-IDF
   vocabulary is refitted on each variant's training data.
4. **Chooses with cross-validation on Gmail.** The Gmail training emails are split into 5 folds,
   stratified by class and account; each fold trains on the variant's data and validates only on Gmail
   emails. The original models and a *baseline* (`corpus+gmail` with the original settings) are
   validated the same way. The chosen variant is:
   - the best mean F1 among those with mean spam precision ≥ 0.85 (spam), or the best mean macro F1
     (categories),
   - among those that keep the corpus: spam precision ≥ 0.85, or category macro F1 at most 0.05 below
     the original model, on the corpus validation split (`dataset/splits/both/val.csv`),
   - and only if it beats the baseline by more than one standard deviation of the baseline; if not,
     the baseline is kept.
5. **Tests once.** The original models, the baseline and the chosen variant (trained on all the training
   emails) are evaluated on the Gmail test emails (each stage, and both together on the five classes) and
   on the corpus test split, and the chosen models are timed on 100 test emails.

Outputs (no email text, sender or id; accounts appear as `account_1`, `account_2`…):

| File | Content |
|---|---|
| `results/data/metrics/labels.csv` | labelled emails per class: training, test, and per account |
| `results/data/metrics/spam_cv.csv` | stage 1 cross-validation: each training data with its best settings, the original and the baseline; `selected` marks the chosen one |
| `results/data/metrics/category_cv.csv` | the same for stage 2 |
| `results/data/metrics/test.csv` | original, baseline and selected on the Gmail and corpus test sets, with confusion matrices and times |
| `results/data/models/spam.joblib`, `category.joblib` | the chosen models, used by `classify --retrained` |
| `results/data/models/retrain.json` | which accounts were used, so that deleting one of them also deletes these models |

The figures are explained in [results/data/RESULTS.md](results/data/RESULTS.md), which is written by
hand: update it after retraining with new labels.

## Adding a new account

Read [GOOGLE_CLOUD.md](src/gmail/GOOGLE_CLOUD.md) if Google Cloud is new to you, then follow
[Adding another person's account](src/gmail/README.md#adding-another-persons-account) (consent, test
user, sign-in). The full sequence:

```bash
python -m src.gmail.fetch --account ana                          # sign in as ana, download unread emails
python -m src.classification.classify --account ana --retrained --show
python -m src.classification.apply --account ana                 # optional: labels in Gmail
python -m src.classification.label --account ana                 # optional
python -m src.classification.retrain                             # optional
```

The second command classifies ana's emails with the retrained models and lists each one with its class
(results in `results/data/predictions/ana.jsonl`). Applying the labels in Gmail, labelling and
retraining are optional, and note that
`retrain` uses every labelled account: once ana's emails are labelled, 80 % of them become training data
and the figures in `results/data/metrics/` are recalculated for all accounts together.

## Deleting an account

```bash
python -m src.classification.delete_account --account <name>
```

Deletes the account's token, emails, labels, results and record of the labels applied in Gmail, and the
retrained models if they used that account (retrain again afterwards). The labels already applied in
Gmail stay there; the owner can remove them in Gmail. It lists the files and asks to type the name to confirm. The
owner revokes Google's access at <https://myaccount.google.com/connections>.

## Tests

```bash
python -m pytest
```

They use invented emails, the trained models of `results/dataset/models/` and a fake Gmail client, so
they need no credentials, no network and no downloaded emails, and they never change the project's data.

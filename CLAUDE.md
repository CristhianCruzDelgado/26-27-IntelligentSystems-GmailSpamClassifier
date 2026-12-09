# CLAUDE.md

Bilingual (English/Spanish) Gmail spam detector and email categorizer, run locally. What it does and
why: `PRODUCT.md`; how to run it: `README.md`; figures: `results/dataset/RESULTS.md` (corpora) and
`results/data/RESULTS.md` (real Gmail). This file lists the requirements in force and the working
conventions.

## Requirements

### Gmail access
- Sign in with the owner's Google account through OAuth 2.0 (installed-app flow), one token per
  account. Only the narrowest scope that covers what the system does is requested.
- Only `src/gmail/client.py` calls the Gmail API, and it exposes only list, read, label and mark-read
  calls: nothing can send, trash or delete messages.
- Download unread emails by default; `--all --limit N` takes a fixed pseudo-random sample of all
  received emails (for building a labelled set). Downloads are incremental and resumable without
  duplicates.
- Each email is stored with only the needed fields: ids, date, sender, recipients, subject, Gmail
  labels and plain-text body (HTML converted to text).
- Quota limits, network errors and expired or revoked tokens are handled with retries and
  re-authorization, without losing state or duplicating work.
- Several accounts are supported: every file of an account carries its local name, accounts never
  mix, and one command deletes everything stored for an account, including retrained models that
  used it.
- Applying the class as a Gmail label (`Mail sorter/Spam|Finance|Work|Support|Other`) is an explicit,
  optional action of the user (never automatic), only for emails not pending review. The label itself
  is the "processed" mark: emails are never marked as read. A manual relabel replaces the label in
  Gmail; each email has at most one classifier label.

### Text processing and classification
- Subject and body are joined and cleaned by one shared function (`src/shared/text_cleaning.py`):
  HTML, signatures (standard `-- ` delimiter and "Sent from my…/Enviado desde mi…" lines; cutting at
  sign-offs such as "Regards" was rejected because it removes too much), special characters and stop
  words in both languages. The same cleaning and TF-IDF
  vectorization are used in training and classification.
- Two stages: stage 1 decides spam or ham and gives a spam probability; stage 2 gives ham emails one
  of four categories shared by both corpora: Finanzas, Trabajo, Soporte, Otros. The English-only
  category Personal was dropped. The category set is fixed; the system does not create new ones.
- The bilingual scenario (both corpora) is the one used on Gmail; both stages use logistic
  regression (random forest was rejected for categories because it was too slow).
- Classification is incremental (only emails without a result) and runs entirely locally.
- Each result stores message id, spam/ham, spam probability, category and model used; never subject,
  sender or body.
- Every prediction has a confidence: the probability of its class (P(spam), or P(ham) × P(category)).
  Emails below the review threshold (0.5 by default, `--review-threshold`) are not labelled
  automatically and stay pending review.
- A result is never recomputed automatically when the model changes: only emails without a result are
  classified, unless the user asks to classify everything again (`classify --reclassify`, or "Sort
  everything again" in the panel); manual labels are always kept.
- Every classification is logged with date, class, confidence and review state.

### Models and evaluation
- At least four algorithms compared with 5-fold stratified cross-validation (Naive Bayes, logistic
  regression, linear SVM, random forest), in three scenarios: English, Spanish and both.
- 70/15/15 split stratified by label and language, documented; the test set is used once, at the end,
  never for training or tuning.
- Targets on the corpus test set (stage 1): accuracy ≥ 0.85 and spam precision ≥ 0.80. Settings that
  raise too many false alarms are discarded even if they catch more spam.
- 100 emails classified in under a minute; under 2 seconds per email end to end (library loading at
  start-up is a known extra cost).
- Reproducible from scratch: fixed seeds (42) and pinned dependencies in `requirements.txt`.
- New algorithms plug in through the `SpamModel` interface and the `MODELS` registry; the classifier
  can be replaced without touching the rest.

### Manual labels and retraining
- Labels come only from emails reviewed by a person (Spam or one of the four categories), stored in
  `data/gmail/labels_<account>.csv` (`id,label`); Gmail's own labels are never used as truth.
- Retraining on demand pools every labelled account, reserves 20 % for testing from a hash of each
  message id (an email never changes group), keeps logistic regression, tries training-data,
  hyperparameter, class-weight and threshold variants, and keeps a variant only if it does not forget
  the corpus and beats the baseline by more than one standard deviation. The original models are never
  modified.
- Retraining metrics are aggregate only: no email text, sender or id, and accounts appear as
  `account_1`, `account_2`…

### Panel
- Streamlit page in `src/panel/` usable without technical knowledge and without reading anything:
  few screens, few buttons, short texts; labelling takes one click per email.
- It shows the class distribution and the classified emails; it lets the user check new email, label
  emails, retrain and delete an account.
- It only calls functions of the existing modules; any missing logic goes into the relevant module.
- `src/panel/GUIDE.md` is the end-user guide: only what the panel does, in plain words.
- It also shows the accuracy rate (on the emails the user has reviewed), the classification history
  (filterable by class, status, discrepancies with the user and text), and lets the user relabel an
  already classified email in a few clicks.
- Settings in the sidebar: original or retrained models, review threshold, and downloading read emails
  too with a limit. A Model tab shows the labels of all accounts, retrains, and compares the original and
  retrained models on the test sets.

### Security, privacy and data
- Credentials, tokens, downloaded emails, labels and per-account results are never committed
  (`secrets/`, `data/`, `results/data/predictions/` are git-ignored).
- Email content stays between Gmail and this machine; the results files and retraining outputs hold
  no email content. Sole, closed exception: the 1,600 Gmail labels used for retraining were proposed by
  an AI assistant and approved by the owner of both accounts; the code never sends email content out.
- `results/data/models/retrain.json` (real account names) is git-ignored.
- An account is connected only with its owner present and consenting; the owner signs in personally
  and can revoke access at <https://myaccount.google.com/connections>.
- The corpora in `dataset/` are not modified by hand; they are regenerated by the preprocessing scripts.

### Engineering
- Python 3.12, git, runs on Linux, macOS and Windows (installation documented for each).
- Automated tests (`python -m pytest`, `tests/`; no network, credentials or real emails) covering the
  core functions.
- Code split by module (`shared`, `modeling`, `gmail`, `classification`, `panel`), simple and
  compact; each command's logic lives in functions its `main()` and the panel can both call.

## Conventions

- Code, identifiers, comments, docstrings, interface texts and documentation in English, except the
  header docstring of each source file, which is in Spanish (description, Uso, Entrada, Proceso,
  Salida).
- Never write requirement codes or identifiers anywhere in the project; refer to a requirement by
  its description.
- Commands run from the repository root as `python -m src.<module>`.
- Ask before changing code; do not reorganize existing structure without approval.
- Never modify the original corpora or the downloaded real emails; test on a copy.
- `results/*/RESULTS.md` are written by hand: update them whenever a figure changes.
- Keep the project clean: no temporary files or intermediate outputs that are not part of the result.

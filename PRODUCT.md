# Product

## Problem

Spam wastes time and carries phishing and fraud, and a busy inbox mixes very different kinds of
legitimate mail. Gmail filters most spam, but some still reaches the inbox, especially in mixed
English and Spanish mailboxes. This project builds a classifier that runs entirely on the user's
machine, reads Gmail emails (unread by default) with the owner's permission and assigns each one a class:
**Spam**, or, for legitimate emails, **Finanzas** (money, payments), **Trabajo** (work), **Soporte**
(technical support) or **Otros** (anything else).

## How it works

```
Gmail ──download──▶ local emails ──clean + vectorize──▶ stage 1: spam? ──yes──▶ Spam
                         │                                    │ no
                         │                                    ▼
                         │                         stage 2: Finanzas / Trabajo / Soporte / Otros
                         │                                    ▲
                         └──── manual labels ──── retrain ────┘ (both stages)
```

1. **Download**: the unread emails (or, for building a labelled set, a random sample of all received emails) of each connected account are saved locally with only the fields
   needed (sender, recipients, date, subject, plain-text body and ids).
2. **Preprocessing**: subject and body are joined and cleaned exactly as the training corpora were
   (one shared function), then turned into word statistics (TF-IDF).
3. **Classification, in two stages**: the first model decides whether the email is spam and gives a
   spam probability; if it is not spam, a second model assigns its category. Results are stored per
   account, without copying the email text.
4. **Retraining**: a person can review emails by hand and give each its class; those emails are
   added to the training data of both stages to adapt them to real mail.

## Modules

| Module | What it does |
|---|---|
| Modeling | Prepares an English corpus (Enron) and a Spanish corpus and, for each stage, compares four algorithms (Naive Bayes, logistic regression, linear SVM, random forest) and keeps the best per scenario: English, Spanish and both. |
| Gmail connector | Signs in with Google (OAuth 2.0) and downloads unread emails, or a random sample of all received ones. |
| Classification | Classifies downloaded emails, supports manual labelling and retraining, and deletes an account's data on request. |
| Shared | Text cleaning and file locations used by more than one module. |

## Several accounts

Each Gmail account gets a local name chosen by the operator. Every file of an account (access token,
emails, labels, results) carries that name, so accounts never mix, new accounts can be added at any
time, and only what is new is downloaded or classified. One command deletes everything stored for
an account.

## Design decisions

- **Two stages instead of one five-class model**: spam is the costly mistake, so it keeps its own
  model tuned to raise few false alarms; the categories only matter for legitimate mail and are
  learned separately. Each stage can be evaluated and improved on its own.
- **Models**: both stages use logistic regression trained on both corpora. For spam it obtained the
  best cross-validated F1 in every scenario (tied with linear SVM in Spanish). For categories, random
  forest scored marginally higher but was too slow to classify one email in under 2 seconds together
  with the spam stage, so the next best, logistic regression, was chosen (see
  [RESULTS.md](results/RESULTS.md)). The bilingual scenario is used because real mailboxes mix languages.
- **Personal is not a category**: it only exists in the English corpus, so a Spanish email could
  never receive it; the category stage uses the four classes both corpora share.
- **Privacy**: everything runs locally; email content only travels between Gmail and this machine.
  Credentials, tokens, emails, labels, results and the retrained models (whose vocabulary comes from
  real emails) are excluded from the repository. Results keep only the message id and the verdict.
- **Least privilege**: Gmail grants permissions in broad blocks; the narrowest one that allows
  labelling also allows sending or deleting to the trash, so a single small component talks to Gmail
  and offers only listing, reading, labelling and marking as read. The current flow does not change
  the mailbox at all.
- **Consent**: an account is only connected with its owner present, after explaining what is stored
  and why. The owner signs in personally (the password is never shared) and can revoke access in
  their Google account; local data is deleted on request.
- **Reliable labels**: Gmail's own labels are not used as truth for retraining; only emails reviewed
  by a person are. A fixed share of them (20 %) is reserved for testing, chosen from each email's id
  so that an email never moves between training and test as more data arrives. With few accounts the
  split is per email; once several accounts are labelled, reserving whole accounts for testing would
  better show how the models do on people they have never seen.
- **Retraining reuses the chosen settings**: algorithms, hyperparameters and the spam threshold come
  from the modeling phase; the original models are kept unchanged next to the retrained ones.

## Known limitations

- The training corpora differ from today's mail: the English one is corporate email from the early
  2000s and the Spanish one has only 290 short messages, so accuracy on real mail can be lower than in
  [RESULTS.md](results/RESULTS.md) until enough real emails are labelled.
- The English corpus only says spam or ham: its categories were assigned automatically by counting
  keywords, so the category stage partly learns those rules, and some English emails are in the
  wrong category from the start.
- Categories are much less reliable than the spam decision: about two of every three legitimate
  emails get the right category.
- Gmail's Spam folder is not downloaded, so real spam examples for retraining are scarce.
- Starting the program takes about 2-3 seconds (loading the machine-learning libraries) on top of the
  classification time; classifying many emails in one run avoids paying it per email.
- While the Google app is in testing mode, at most 100 accounts can connect and each must sign in
  again every 7 days.
- Verdicts are not yet applied in Gmail (for example as a label).

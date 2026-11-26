# Product

## Problem

Spam wastes time and carries phishing and fraud. Gmail filters most of it, but some still reaches
the inbox, especially in mixed English and Spanish mailboxes. This project builds a spam detector
that runs entirely on the user's machine, reads unread Gmail emails with the owner's permission and
decides for each one whether it is spam or legitimate (ham).

## How it works

```
Gmail ──download──▶ local emails ──clean + vectorize──▶ model ──▶ spam / ham per email
                         │                                ▲
                         └── manual labels ──retrain──────┘
```

1. **Download**: the unread emails of each connected account are saved locally with only the fields
   needed (sender, recipients, date, subject, plain-text body and ids).
2. **Preprocessing**: subject and body are joined and cleaned exactly as the training corpora were
   (one shared function), then turned into word statistics (TF-IDF).
3. **Classification**: the model gives each email a spam probability and a spam/ham label. Results
   are stored per account, without copying the email text.
4. **Retraining**: a person can review emails by hand and mark them spam or ham; those emails are
   added to the training data to adapt the model to real mail.

## Modules

| Module | What it does |
|---|---|
| Modeling | Prepares an English corpus (Enron) and a Spanish corpus, compares four algorithms (Naive Bayes, logistic regression, linear SVM, random forest) and keeps the best per scenario: English, Spanish and both. |
| Gmail connector | Signs in with Google (OAuth 2.0) and downloads unread emails. |
| Classification | Classifies downloaded emails, supports manual labelling and retraining, and deletes an account's data on request. |
| Shared | Text cleaning and file locations used by more than one module. |

## Several accounts

Each Gmail account gets a local name chosen by the operator. Every file of an account (access token,
emails, labels, results) carries that name, so accounts never mix, new accounts can be added at any
time, and only what is new is downloaded or classified. One command deletes everything stored for
an account.

## Design decisions

- **Model**: logistic regression trained on both corpora. It obtained the best cross-validated F1 in
  every scenario, tied with linear SVM in Spanish (see [RESULTS.md](results/RESULTS.md)). The bilingual scenario is used because real mailboxes
  mix languages, and its test results meet every goal.
- **Privacy**: everything runs locally; email content only travels between Gmail and this machine.
  Credentials, tokens, emails, labels, results and the retrained model (whose vocabulary comes from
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
  better show how the model does on people it has never seen.
- **Retraining reuses the chosen settings**: the algorithm, its hyperparameters and decision threshold
  come from the modeling phase; the original model is kept unchanged next to the retrained one.

## Known limitations

- The training corpora differ from today's mail: the English one is corporate email from the early
  2000s and the Spanish one has only 290 short messages, so accuracy on real mail can be lower than in
  [RESULTS.md](results/RESULTS.md) until enough real emails are labelled.
- Gmail's Spam folder is not downloaded, so real spam examples for retraining are scarce.
- Starting the program takes about 2-3 seconds (loading the machine-learning libraries) on top of the
  classification time; classifying many emails in one run avoids paying it per email.
- While the Google app is in testing mode, at most 100 accounts can connect and each must sign in
  again every 7 days.
- Verdicts are not yet applied in Gmail (for example as a label).

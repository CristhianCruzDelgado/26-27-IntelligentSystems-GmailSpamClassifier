# Results on real Gmail emails

These are the results on real emails downloaded from Gmail (`data/`), before and after retraining;
the results on the training corpora (`dataset/`) are in [../dataset/RESULTS.md](../dataset/RESULTS.md).
All figures come from `results/data/metrics/` and are produced by `python -m src.classification.retrain`:
`labels.csv` (labelled emails), `spam_cv.csv` and `category_cv.csv` (every variant tried) and
`test.csv` (final test). Blocks marked **Detail** are for readers who want the formal metrics; the rest
of the text can be read without them. Figures are given only in aggregate: no email text, sender or id
appears here, and the accounts are not named.

As on the corpora, every email goes through two stages: the first decides whether it is **spam**; if it
is not, the second gives it a **category**: Finanzas, Trabajo, Soporte or Otros.

## In short

On 324 real emails the system had never seen:

- **Before retraining**, the models trained only on the corpora do poorly on today's mail: they get the
  spam decision right for 253 emails (about 78 of every 100), but catch only about **3 in 5** spam emails
  and wrongly flag about **1 in 6** legitimate ones; and they give the right category to only **48 of 254**
  legitimate emails (about 19 of every 100), putting most of them in Soporte.
- **After retraining** with labelled Gmail emails:
  - **Spam**: right for **316** emails, about **98 of every 100**. When it says "spam" it is right
    **64 times out of 66**, it catches about **9 of every 10** spam emails, and it wrongly flags only
    **2 of 254** legitimate emails.
  - **Categories**: **242 of 254** legitimate emails get the right category, about **95 of every 100**.
  - **Both stages together**: **304 of 324** emails end in the right one of the five classes (Spam or a
    category), about **94 of every 100**, against 81 before retraining.
  - **Speed**: both stages together take about a fifth of a second for one email and half a second for
    100; in the panel, where the models are already loaded, a few milliseconds per email.
  - **Review**: 13 of the 324 emails (4 %) fall below the review threshold and are left for the user;
    the system is right for only 6 of those 13, against 298 of the other 311.
- **What was tried to improve it**: keeping logistic regression, the algorithm chosen on the corpora,
  other training data, hyperparameters, balanced class weights and spam thresholds. For spam no variant
  was clearly better than retraining with the settings chosen on the corpora; for categories, counting
  each Gmail email 3 times with balanced class weights was slightly better and was kept.

## Labelled emails

Two accounts were connected, a random sample of 2,000 received emails was downloaded from each, and
the first 800 of each in the labelling tool's fixed random order were labelled: 1,600 emails. The labels were first proposed by an AI assistant from each email's sender,
subject and beginning of the body and then reviewed and approved by the account owner; Gmail's own labels
were not used.

Each mailbox on its own is very unbalanced, and in opposite directions: one is mostly university mail
(Trabajo) with almost no spam, the other mostly advertising (Spam and Otros) with almost no Trabajo.
That is why the labels of **both accounts are joined before retraining**: together every class has
real examples, spam is 22 % of the emails (close to the 17 % of the corpus) and the largest class is 8
times the smallest, instead of 35 and 13 times in each account alone. 20 % of the emails were kept aside
for the final test, chosen from each email's id so that an email never changes group when more are added.

> **Detail: emails per class** (`labels.csv`)
>
> | Class | Training | Test | Total | Account 1 | Account 2 |
> |---|---|---|---|---|---|
> | Spam | 286 | 70 | 356 | 14 | 342 |
> | Finanzas | 48 | 16 | 64 | 14 | 50 |
> | Trabajo | 408 | 109 | 517 | 490 | 27 |
> | Soporte | 117 | 31 | 148 | 75 | 73 |
> | Otros | 417 | 98 | 515 | 207 | 308 |
> | **Total** | 1,276 | 324 | 1,600 | 800 | 800 |

The labelling followed these criteria: **Spam** is unrequested advertising and marketing newsletters
(no fraud was found); **Trabajo** is coursework and university subjects, group projects and job offers;
**Soporte** is security alerts, verification codes, password changes, failed automatic builds, service
maintenance and bounced emails; **Finanzas** is purchases, receipts, banks, grants and financial aid;
**Otros** is institutional announcements, social network notifications, language classes, sport,
travel bookings and anything else.

## How it was measured

The test emails were used only once, at the end. Every choice was made on the 1,276 training emails
with 5-fold cross-validation, stratified by class and account: each run trains on four fifths of the
Gmail training emails (plus, depending on the variant, the corpus) and validates on the remaining fifth,
which only contains Gmail emails.

Three versions are compared on the test emails:

- **Original**: the models of [../dataset/RESULTS.md](../dataset/RESULTS.md), trained only on the corpora.
- **Baseline retraining**: the same algorithm, hyperparameters and threshold, retrained on the corpus
  plus the Gmail training emails.
- **Selected**: the best variant found by cross-validation (below). It is the one saved in
  `results/data/models/` and used by `classify --retrained`.

Each is also tested on the corpus test set, to check that learning real mail did not make it forget the
rest: new accounts will not look like these two.

## What was tried to improve the results

For each stage, every combination of:

- **Training data**: corpus + Gmail; corpus + Gmail with each Gmail email counting 3 times (so that
  today's mail weighs more than the old corpus); or Gmail only.
- **Hyperparameters** of logistic regression: regularisation `C` (1, 10, 100, 1000) and **balanced class
  weights**, which make rare classes such as Finanzas count as much as frequent ones.
- **Spam threshold**: from 0.10 to 0.90.

The algorithm itself is not compared again: logistic regression was chosen for both stages on the corpora
(see [../dataset/RESULTS.md](../dataset/RESULTS.md)), which was the purpose of that phase; retraining only
adapts it to real mail.

**Selection rule**, the same as on the corpora plus two safeguards:

1. Spam: best mean F1 among variants with mean spam precision ≥ 0.85; categories: best mean macro F1.
2. The variant must not forget the corpus: on the corpus validation set (never used for anything else)
   spam precision must stay ≥ 0.85, and category macro F1 may drop at most 0.05 below the original model.
3. It replaces the baseline only if it beats it by more than one standard deviation of the baseline
   across the five runs; a smaller difference cannot be told apart from chance.

### Stage 1: spam

Every retrained variant is far better than the original on real mail (F1 0.91-0.94 against 0.54), but
they are all within the run-to-run variation of each other. The best variant that keeps the corpus
(corpus + Gmail ×3, balanced class weights, threshold 0.7) gains 0.023 over the baseline, less than its
±0.029; the highest score, trained on Gmail only, also stops recognising the corpus spam (precision 0.25
on the corpus validation set): it would fail on mailboxes unlike these two. So the **baseline is kept**:
`C = 100`, threshold 0.3, trained on corpus + Gmail. Its precision on the corpus validation set (0.838)
is slightly below the 0.85 that a variant must reach, as is the original model's (0.833); on the corpus
test set it reaches 0.950.

> **Detail: cross-validation on Gmail training emails, mean ± standard deviation over 5 runs** (`spam_cv.csv`;
> logistic regression, best hyperparameters and threshold for each training data; last column: precision
> on the corpus validation set)
>
> | Training data | Settings | Spam precision | Spam recall | F1 | Corpus precision |
> |---|---|---|---|---|---|
> | none (original) | C 100, threshold 0.3 | 0.459 ± 0.028 | 0.647 ± 0.027 | 0.537 ± 0.026 | 0.833 |
> | **corpus + Gmail (baseline)** | **C 100, threshold 0.3** | **0.903 ± 0.048** | **0.920 ± 0.026** | **0.910 ± 0.029** | **0.838** |
> | corpus + Gmail | C 1000, balanced, threshold 0.7 | 0.956 ± 0.033 | 0.906 ± 0.040 | 0.930 ± 0.034 | 0.879 |
> | corpus + Gmail ×3 | C 100, balanced, threshold 0.7 | 0.963 ± 0.013 | 0.906 ± 0.040 | 0.933 ± 0.026 | 0.929 |
> | Gmail only | C 1000, balanced, threshold 0.75 | 0.963 ± 0.013 | 0.909 ± 0.038 | 0.935 ± 0.024 | 0.250 |

> **Detail: test set** (`test.csv`)
>
> | Version | Test emails | Accuracy | Spam precision | Spam recall | F1 | TN / FP / FN / TP |
> |---|---|---|---|---|---|---|
> | Original, Gmail | 324 (70 spam) | 0.781 | 0.494 | 0.629 | 0.554 | 209 / 45 / 26 / 44 |
> | **Retrained (baseline = selected), Gmail** | 324 (70 spam) | **0.975** | **0.970** | **0.914** | **0.941** | 252 / 2 / 6 / 64 |
> | Original, corpus | 268 (46 spam) | 0.951 | 0.902 | 0.804 | 0.851 | 218 / 4 / 9 / 37 |
> | Retrained, corpus | 268 (46 spam) | 0.963 | 0.950 | 0.826 | 0.884 | 220 / 2 / 8 / 38 |

Retraining with real mail also improved the spam decision slightly on the corpus test set: 1 more spam
email caught and 2 fewer false alarms.

### Stage 2: categories of legitimate emails

The original category model fails on real mail: it sends 173 of the 254 test emails to Soporte. Every
retrained variant reaches a macro F1 of about 0.89-0.90 on Gmail. **Counting each Gmail email 3 times with
balanced class weights** (`C = 10`) beats the baseline by more than one standard deviation (0.899 against
0.886 ± 0.010) while keeping the corpus (macro F1 0.693, within 0.05 of the original 0.728), so it is
**kept**. Balanced class weights without counting Gmail more scored 0.893; training on Gmail only forgets
the corpus almost completely (macro F1 0.18).

> **Detail: cross-validation on Gmail training emails (legitimate only), mean ± standard deviation over 5 runs**
> (`category_cv.csv`; logistic regression, best hyperparameters for each training data; last column: macro
> F1 on the corpus validation set, which may not fall below 0.678)
>
> | Training data | Settings | Accuracy | Macro F1 | Corpus macro F1 |
> |---|---|---|---|---|
> | none (original) | C 10 | 0.200 ± 0.034 | 0.223 ± 0.032 | 0.728 |
> | corpus + Gmail (baseline) | C 10 | 0.933 ± 0.009 | 0.886 ± 0.010 | 0.712 |
> | corpus + Gmail | C 10, balanced | 0.934 ± 0.006 | 0.893 ± 0.014 | 0.699 |
> | **corpus + Gmail ×3** | **C 10, balanced** | **0.937 ± 0.008** | **0.899 ± 0.025** | **0.693** |
> | Gmail only | C 1000 | 0.936 ± 0.015 | 0.892 ± 0.041 | 0.182 |

By category, on the 254 legitimate test emails, the selected model gets right:

- **Finanzas**: 15 of 16;
- **Trabajo**: 103 of 109; 5 of the rest were taken for Otros;
- **Soporte**: 29 of 31;
- **Otros**: 95 of 98; the other 3 were taken for Trabajo.

> **Detail: test set** (`test.csv`)
>
> | Version | Test emails | Accuracy | Macro F1 | F1 Finanzas | F1 Trabajo | F1 Soporte | F1 Otros |
> |---|---|---|---|---|---|---|---|
> | Original, Gmail | 254 | 0.189 | 0.203 | 0.235 | 0.217 | 0.147 | 0.212 |
> | Baseline retraining, Gmail | 254 | 0.941 | 0.937 | 0.903 | 0.949 | 0.967 | 0.931 |
> | **Selected, Gmail** | 254 | **0.953** | **0.946** | 0.909 | 0.958 | 0.967 | 0.950 |
> | Original, corpus | 184 | 0.647 | 0.647 | 0.742 | 0.615 | 0.646 | 0.587 |
> | Selected, corpus | 184 | 0.641 | 0.639 | 0.742 | 0.581 | 0.660 | 0.571 |
>
> Confusion matrix of the selected model on Gmail (rows: true category, columns: prediction):
>
> | | Finanzas | Trabajo | Soporte | Otros |
> |---|---|---|---|---|
> | **Finanzas** (16) | 15 | 0 | 0 | 1 |
> | **Trabajo** (109) | 1 | 103 | 0 | 5 |
> | **Soporte** (31) | 1 | 0 | 29 | 1 |
> | **Otros** (98) | 0 | 3 | 0 | 95 |
>
> On the corpus test set the selected category model gets 118 of 184 right, 1 fewer than the original:
> learning today's mail costs a little on the old corpus.

## Both stages together

In use, an email that stage 1 wrongly takes for spam never gets a category, and a spam email that slips
through gets one. Counting that, on the 324 test emails:

> **Detail: five classes, Gmail test set** (`test.csv`, stage `both`)
>
> | Version | Accuracy | Macro F1 | F1 Spam | F1 Finanzas | F1 Trabajo | F1 Soporte | F1 Otros |
> |---|---|---|---|---|---|---|---|
> | Original | 0.250 | 0.246 | 0.553 | 0.229 | 0.196 | 0.122 | 0.129 |
> | Baseline retraining | 0.929 | 0.928 | 0.941 | 0.903 | 0.944 | 0.951 | 0.903 |
> | **Selected** | **0.938** | **0.935** | 0.941 | 0.909 | 0.953 | 0.951 | 0.922 |
>
> Confusion matrix of the selected version (rows: true class, columns: prediction):
>
> | | Spam | Finanzas | Trabajo | Soporte | Otros |
> |---|---|---|---|---|---|
> | **Spam** (70) | 64 | 0 | 0 | 1 | 5 |
> | **Finanzas** (16) | 0 | 15 | 0 | 0 | 1 |
> | **Trabajo** (109) | 1 | 1 | 102 | 0 | 5 |
> | **Soporte** (31) | 0 | 1 | 0 | 29 | 1 |
> | **Otros** (98) | 1 | 0 | 3 | 0 | 94 |

The selected version gets 3 more emails right than the baseline (304 against 301 of 324), a small
difference; the category variant was chosen by the rule above, not by these test figures.

## Review threshold

Each result has a confidence: the estimated probability of the class it was given (the spam probability,
or for legitimate emails the probability of not being spam times that of the category). Below the review
threshold, 0.5 by default (`classify --review-threshold`), the email is not labelled in Gmail and waits for
the user to choose its class. On the 324 test emails, with the selected models:

| | Emails | Right class |
|---|---|---|
| Confidence ≥ 0.5 (labelled automatically) | 311 (96 %) | 298 (95.8 %) |
| Confidence < 0.5 (pending review) | 13 (4 %) | 6 (46 %) |

The threshold sends to the user mostly the emails the system would get wrong: 7 of the 20 errors are among
the 13 pending emails.

## Goals

| Goal | Target | Result (retrained, Gmail test) | Met |
|---|---|---|---|
| Accuracy (spam decision) | ≥ 0.85 | 0.975 | ✅ |
| Spam precision | ≥ 0.80 | 0.970 | ✅ |
| 100 emails classified, both stages (load models + clean + vectorize + predict) | < 60 s | 0.272 + 0.222 = 0.49 s | ✅ |
| One email classified, both stages | < 2 s | 0.108 + 0.109 = 0.22 s | ✅ |

Before retraining, the original models missed both quality goals on real mail (accuracy 0.781, spam
precision 0.494).

### Speed

Times were measured with 100 real test emails, which are longer than the corpus emails. They do not
include starting Python and importing the libraries:

- **From the terminal**, `classify` for a single email takes 3-5 s in total (it varies between runs), almost
  all of it starting up (the classification itself, 0.7 s including loading the models); it is meant to classify
  every pending email in one run, where that cost is paid once.
- **In the panel**, start-up and loading the models (about 2.5 s) happen once, when it opens. After that,
  classifying an email takes 4 ms (median of the 324 test emails; the slowest, 17 ms), well under 2 s.
  Downloading each email from Gmail adds the network time, which depends on the connection and was not
  measured.

## Limitations

- **Only two accounts, both of the same person.** Training and test emails come from the same two
  mailboxes, so these figures say how well the system does on mail like this owner's; on a new person's
  mailbox it will probably do worse. With more accounts, testing on whole accounts never used for
  training would measure that.
- **Repeated templates.** Many emails are near copies (notifications from the same platforms, newsletters
  from the same senders), and copies of the same template can fall in training and test, which makes the
  test look easier than truly new mail.
- **The labels were proposed by an AI assistant** and approved by the owner rather than written one by
  one, so they follow the criteria above and may share some of its mistakes. Showing the sender, subject
  and beginning of each email to that assistant was a one-off exception to the rule that email content is
  not sent to other AI services, agreed by the owner of both accounts because labelling 1,600 emails by hand
  was not feasible; the classifier and the panel never send email content anywhere.
- **Small classes.** Finanzas has 16 test emails and Soporte 31, so their figures can move a lot with a
  few emails; the spam test has 70 spam emails.
- **The safeguards were added after a first run.** Without them, cross-validation chose a Gmail-only spam
  model; on the test set it was slightly worse on Gmail (F1 0.931) and recognised no spam at all in the
  corpus test set. Seeing that is what made the rule demand that a variant keep the corpus and clearly beat the
  baseline, so the test set was not entirely unused in designing the rule.
- **Gmail's Spam folder was not downloaded.** The spam here is unwanted advertising that reached the inbox,
  not the fraud and phishing that Gmail already filters, so this does not show how the system does on those.
- **Retraining has a cost on the corpus**: 1 fewer category right on its test set (118 of 184 instead
  of 119), though spam detection on the corpus improved (1 more spam caught, 2 fewer false alarms).

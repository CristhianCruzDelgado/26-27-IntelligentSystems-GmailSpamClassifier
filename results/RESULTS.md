# Results

All figures come from `results/metrics/<model>/<scenario>.csv`.
Blocks marked **Detail** are for readers who want the formal metrics; the rest of the text can be
read without them.

## In short

The system uses one model for English and Spanish email. On 268 emails it had never seen (46 spam,
222 legitimate):

- it classified **254 correctly**: about **95 of every 100** emails;
- it flagged 36 emails as spam and **34 really were spam**: when it says "spam", it is right about
  **17 times out of 18**;
- it caught **34 of the 46 spam emails**: about **3 of every 4**; the rest would reach the inbox;
- it wrongly flagged **2 of the 222 legitimate emails**: about **1 in 111**.

It was tuned to be cautious: wrongly hiding a legitimate email is worse than letting some spam
through, so settings that raised too many false alarms were discarded even if they caught more spam.

> **Detail: selected model on the test set** (`both`, logistic regression, `C = 1000`, threshold 0.4)
>
> | Accuracy | Spam precision | Spam recall | F1 |
> |---|---|---|---|
> | 0.948 | 0.944 | 0.739 | 0.829 |
>
> Confusion matrix (rows: true class, columns: prediction):
>
> | | Predicted ham | Predicted spam |
> |---|---|---|
> | **Ham** (222) | 220 (TN) | 2 (FP) |
> | **Spam** (46) | 12 (FN) | 34 (TP) |

## How it was measured

The emails were split once into three groups: 70 % to train the model, 15 % to tune it and 15 % kept
aside for the final test above. The test group was used only once, at the end, so the figures above
are not flattered by tuning. To compare algorithms, the training and tuning emails were also split
five times in different ways (cross-validation); averaging the five runs shows both how good each
option is and how much the result varies.

Three scenarios were studied: English only (Enron corpus, 1,245 emails), Spanish only (290 short
messages) and both together (1,784 emails), which is the one used for Gmail.

## Comparing the four algorithms

In all three scenarios **logistic regression** obtained the best balance between catching spam and not
raising false alarms (F1), tied with linear SVM in Spanish. Naive Bayes came very close; linear SVM
and random forest followed.

> **Detail: cross-validation, mean ± standard deviation over 5 folds**
>
> | Scenario | Model | Accuracy | Spam precision | Spam recall | F1 |
> |---|---|---|---|---|---|
> | english | naive_bayes | 0.970 ± 0.014 | 0.917 ± 0.043 | 0.934 ± 0.025 | 0.925 ± 0.033 |
> | english | **logistic_regression** | 0.970 ± 0.011 | 0.897 ± 0.046 | 0.962 ± 0.013 | 0.928 ± 0.024 |
> | english | linear_svm | 0.961 ± 0.018 | 0.895 ± 0.050 | 0.915 ± 0.042 | 0.904 ± 0.043 |
> | english | random_forest | 0.949 ± 0.012 | 0.854 ± 0.056 | 0.905 ± 0.065 | 0.876 ± 0.027 |
> | spanish | naive_bayes | 0.911 ± 0.036 | 0.851 ± 0.156 | 0.698 ± 0.155 | 0.753 ± 0.108 |
> | spanish | **logistic_regression** | 0.919 ± 0.020 | 0.879 ± 0.125 | 0.718 ± 0.145 | 0.774 ± 0.072 |
> | spanish | linear_svm | 0.919 ± 0.020 | 0.879 ± 0.125 | 0.718 ± 0.145 | 0.774 ± 0.072 |
> | spanish | random_forest | 0.882 ± 0.027 | 0.900 ± 0.137 | 0.473 ± 0.136 | 0.608 ± 0.112 |
> | both | naive_bayes | 0.931 ± 0.014 | 0.860 ± 0.043 | 0.720 ± 0.068 | 0.782 ± 0.049 |
> | both | **logistic_regression** | 0.943 ± 0.008 | 0.850 ± 0.037 | 0.816 ± 0.039 | 0.832 ± 0.023 |
> | both | linear_svm | 0.935 ± 0.013 | 0.874 ± 0.051 | 0.732 ± 0.065 | 0.795 ± 0.046 |
> | both | random_forest | 0.920 ± 0.011 | 0.851 ± 0.070 | 0.655 ± 0.050 | 0.738 ± 0.037 |
>
> Selection rule: best mean F1 among configurations with mean spam precision ≥ 0.85 (target 0.80 plus
> margin). Hyperparameters and thresholds per model are in the CSV files.

### Why logistic regression, and why the bilingual model

In the bilingual scenario logistic regression catches clearly more spam than linear SVM (recall
0.816 vs 0.732 in cross-validation) and has the highest F1 (0.832 vs 0.795), with the smallest
variation between runs. Linear SVM is slightly more precise (0.874 vs 0.850) but misses more spam.
Logistic regression also gives a probability for each email, which is easier to interpret than an
SVM margin. The bilingual model is used for Gmail because real mailboxes mix both languages.

## Goals

| Goal | Target | Result (`both`, test) | Met |
|---|---|---|---|
| Accuracy | ≥ 0.85 | 0.948 | ✅ |
| Spam precision | ≥ 0.80 | 0.944 | ✅ |
| 100 emails classified | < 60 s | 0.130 s | ✅ |
| One email classified (load model + clean + vectorize + predict) | < 2 s | 0.093 s | ✅ |

The English and Spanish models meet the same four goals (see the detail below). Times do not include
starting Python (about 2-3 s, mostly loading the libraries); the classifier therefore processes all
pending emails of a run at once.

> **Detail: selected models on the test set**
>
> | Scenario | Test emails (spam) | Accuracy | Spam precision | Spam recall | F1 | TN / FP / FN / TP | 100 emails (s) | One email (s) |
> |---|---|---|---|---|---|---|---|---|
> | english | 187 (38) | 0.973 | 0.923 | 0.947 | 0.935 | 146 / 3 / 2 / 36 | 0.133 | 0.083 |
> | spanish | 44 (9) | 0.886 | 0.833 | 0.556 | 0.667 | 34 / 1 / 4 / 5 | 0.029 | 0.020 |
> | both | 268 (46) | 0.948 | 0.944 | 0.739 | 0.829 | 220 / 2 / 12 / 34 | 0.130 | 0.093 |

## Real Gmail emails

There are no results on real emails yet: measuring quality needs emails reviewed by hand, and none
have been labelled so far, while more accounts are still to be connected. When they exist, the
retraining step records, for all accounts together, how many accounts and emails were used and the
metrics of the original and retrained models on reserved real emails. They will be reported here
only in aggregate, never per account or with example emails.

## Limitations

- **Corpora are not today's mail.** The English emails are corporate messages from the early 2000s
  and the Spanish ones are 290 short sentences, so results on real Gmail may be lower until real
  emails are labelled and used for retraining.
- **Spanish is small.** Its test set has only 9 spam messages (5 caught), so its figures can change a
  lot with a few emails, as the large ± values in cross-validation show.
- **About a quarter of spam gets through** in the bilingual test (12 of 46), the price of keeping
  false alarms very low.

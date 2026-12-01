# Results

All figures come from `results/metrics/<model>/<scenario>.csv` (stage 1, spam) and
`results/metrics_category/<model>/<scenario>.csv` (stage 2, categories). Blocks marked **Detail**
are for readers who want the formal metrics; the rest of the text can be read without them.

Every email goes through two stages: the first decides whether it is **spam**; if it is not, the
second gives it a **category**: Finanzas, Trabajo, Soporte or Otros.

## In short

On emails the system had never seen, in English and Spanish:

- **Spam**: of 268 emails (46 spam), it decided correctly for **254**, about **95 of every 100**.
  When it says "spam" it is right about **17 times out of 18**, it catches about **3 of every 4**
  spam emails, and it wrongly flags only **1 in 111** legitimate emails.
- **Categories**: of 184 legitimate emails, it gave **119** the right category, about **65 of every
  100**. Finanzas and Soporte are recognised best; Otros is the most often confused, usually with
  Trabajo.
- **Speed**: both stages together take about a fifth of a second for one email and a quarter of a
  second for 100.

## How it was measured

The emails were split once into three groups: 70 % to train the models, 15 % to tune them and 15 %
kept aside for the final test. The test group was used only once, at the end, so the test figures are
not flattered by tuning. To compare algorithms, the training and tuning emails were also split five
times in different ways (cross-validation); averaging the five runs shows both how good each option
is and how much the result varies.

Three scenarios were studied: English only (Enron corpus, 1,245 emails), Spanish only (290 short
messages) and both together (1,784 emails), which is the one used for Gmail. The category stage uses
only the legitimate emails of each scenario and the four categories both languages share (the
English-only category Personal is left out).

## Stage 1: spam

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

### Comparing the four algorithms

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

> **Detail: selected spam models on the test set**
>
> | Scenario | Test emails (spam) | Accuracy | Spam precision | Spam recall | F1 | TN / FP / FN / TP | 100 emails (s) | One email (s) |
> |---|---|---|---|---|---|---|---|---|
> | english | 187 (38) | 0.973 | 0.923 | 0.947 | 0.935 | 146 / 3 / 2 / 36 | 0.133 | 0.083 |
> | spanish | 44 (9) | 0.886 | 0.833 | 0.556 | 0.667 | 34 / 1 / 4 / 5 | 0.029 | 0.020 |
> | both | 268 (46) | 0.948 | 0.944 | 0.739 | 0.829 | 220 / 2 / 12 / 34 | 0.130 | 0.093 |

## Stage 2: categories of legitimate emails

Telling categories apart is much harder than spotting spam: a work email often talks about money or
a technical problem, and "Otros" collects everything that does not fit. The bilingual model gets
about two of every three categories right. By category, on the 184 test emails:

- **Finanzas**: 35 of 45 right;
- **Soporte**: 33 of 46 right;
- **Trabajo**: 29 of 46 right;
- **Otros**: 22 of 47 right; 14 of the rest were taken for Trabajo.

> **Detail: selected model on the test set** (`both`, logistic regression, one classifier per category)
>
> | Accuracy | Macro precision | Macro recall | Macro F1 | F1 Finanzas | F1 Trabajo | F1 Soporte | F1 Otros |
> |---|---|---|---|---|---|---|---|
> | 0.647 | 0.647 | 0.648 | 0.644 | 0.745 | 0.592 | 0.702 | 0.537 |
>
> Confusion matrix (rows: true category, columns: prediction):
>
> | | Finanzas | Trabajo | Soporte | Otros |
> |---|---|---|---|---|
> | **Finanzas** (45) | 35 | 5 | 4 | 1 |
> | **Trabajo** (46) | 4 | 29 | 7 | 6 |
> | **Soporte** (46) | 3 | 4 | 33 | 6 |
> | **Otros** (47) | 7 | 14 | 4 | 22 |
>
> These figures assume stage 1 was right; in use, a spam email that slips through also gets a category,
> and a legitimate email flagged as spam gets none.

### Comparing the four algorithms

Random forest scored highest in cross-validation in English and in both languages, with logistic
regression and linear SVM less than one point behind; Naive Bayes was clearly worse there, but best
in Spanish. Random forest was not chosen: it combines hundreds of decision trees per category, and loading it
and classifying a single email took too long to stay reliably under 2 s together with the spam stage.
The next best, logistic regression, is a small fraction of its size and time.

> **Detail: cross-validation, mean ± standard deviation over 5 folds**
>
> | Scenario | Model | Accuracy | Macro precision | Macro recall | Macro F1 |
> |---|---|---|---|---|---|
> | english | naive_bayes | 0.623 ± 0.024 | 0.672 ± 0.027 | 0.623 ± 0.024 | 0.612 ± 0.023 |
> | english | **logistic_regression** | 0.721 ± 0.024 | 0.724 ± 0.022 | 0.721 ± 0.024 | 0.721 ± 0.023 |
> | english | linear_svm | 0.717 ± 0.022 | 0.718 ± 0.020 | 0.717 ± 0.022 | 0.716 ± 0.021 |
> | english | random_forest | 0.734 ± 0.030 | 0.743 ± 0.034 | 0.734 ± 0.030 | 0.733 ± 0.030 |
> | spanish | **naive_bayes** | 0.715 ± 0.072 | 0.720 ± 0.075 | 0.716 ± 0.072 | 0.714 ± 0.072 |
> | spanish | logistic_regression | 0.695 ± 0.069 | 0.700 ± 0.069 | 0.696 ± 0.069 | 0.690 ± 0.067 |
> | spanish | linear_svm | 0.695 ± 0.066 | 0.696 ± 0.068 | 0.696 ± 0.066 | 0.689 ± 0.066 |
> | spanish | random_forest | 0.685 ± 0.056 | 0.696 ± 0.070 | 0.686 ± 0.055 | 0.679 ± 0.062 |
> | both | naive_bayes | 0.602 ± 0.031 | 0.635 ± 0.035 | 0.601 ± 0.032 | 0.589 ± 0.031 |
> | both | **logistic_regression** | 0.724 ± 0.029 | 0.724 ± 0.030 | 0.724 ± 0.029 | 0.723 ± 0.029 |
> | both | linear_svm | 0.717 ± 0.028 | 0.718 ± 0.030 | 0.717 ± 0.028 | 0.717 ± 0.028 |
> | both | random_forest | 0.732 ± 0.031 | 0.732 ± 0.033 | 0.731 ± 0.032 | 0.729 ± 0.032 |
>
> Selection rule: best mean macro F1 among algorithms that use at most half of the time the spam stage
> leaves within the speed goals (measured times vary up to twofold between runs).

> **Detail: selected category models on the test set**
>
> | Scenario | Model | Test emails | Accuracy | Macro F1 | 100 emails (s) | One email (s) |
> |---|---|---|---|---|---|---|
> | english | logistic_regression | 149 | 0.664 | 0.662 | 0.113 | 0.071 |
> | spanish | naive_bayes | 35 | 0.629 | 0.596 | 0.050 | 0.050 |
> | both | logistic_regression | 184 | 0.647 | 0.644 | 0.122 | 0.098 |

## Goals

| Goal | Target | Result (`both`, test) | Met |
|---|---|---|---|
| Accuracy (spam decision) | ≥ 0.85 | 0.948 | ✅ |
| Spam precision | ≥ 0.80 | 0.944 | ✅ |
| 100 emails classified, both stages (load models + clean + vectorize + predict) | < 60 s | 0.130 + 0.122 = 0.252 s | ✅ |
| One email classified, both stages | < 2 s | 0.093 + 0.098 = 0.191 s | ✅ |

The English and Spanish models also meet all four goals. Times do not include starting Python (about
2-3 s, mostly loading the libraries); the classifier therefore processes all pending emails of a run
at once.

## Real Gmail emails

There are no results on real emails yet: measuring quality needs emails reviewed by hand, and none
have been labelled so far, while more accounts are still to be connected. When they exist, the
retraining step records, for all accounts together, how many accounts and emails were used and the
metrics of the original and retrained models of both stages on reserved real emails. They will be
reported here only in aggregate, never per account or with example emails.

## Limitations

- **Corpora are not today's mail.** The English emails are corporate messages from the early 2000s
  and the Spanish ones are 290 short sentences, so results on real Gmail may be lower until real
  emails are labelled and used for retraining.
- **English categories were assigned automatically.** The English corpus only says spam or ham; its
  categories come from counting keywords, so the category stage partly learns those rules and its
  English figures measure agreement with them, not with a person's judgement.
- **Spanish is small.** Its spam test set has only 9 spam messages (5 caught) and its category test set
  35 emails, so its figures can change a lot with a few emails, as the large ± values show.
- **About a quarter of spam gets through** in the bilingual test (12 of 46), the price of keeping
  false alarms very low.

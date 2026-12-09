# Results

These are the results on the corpora of `dataset/`; the results on real Gmail emails after
retraining are in [../data/RESULTS.md](../data/RESULTS.md). All figures come from
`results/dataset/metrics/<model>/<scenario>.csv` (stage 1, spam) and
`results/dataset/metrics_category/<model>/<scenario>.csv` (stage 2, categories). Blocks marked **Detail**
are for readers who want the formal metrics; the rest of the text can be read without them.

Every email goes through two stages: the first decides whether it is **spam**; if it is not, the
second gives it a **category**: Finanzas, Trabajo, Soporte or Otros.

## In short

On emails the system had never seen, in English and Spanish:

- **Spam**: of 268 emails (46 spam), it decided correctly for **255**, about **95 of every 100**.
  When it says "spam" it is right about **9 times out of 10**, it catches about **4 of every 5**
  spam emails, and it wrongly flags only **1 in 56** legitimate emails.
- **Categories**: of 184 legitimate emails, it gave **119** the right category, about **65 of every
  100**. Finanzas and Soporte are recognised best; Otros is the most often confused, usually with
  Soporte.
- **Speed**: both stages together take about a fifth of a second for one email and just over a
  quarter of a second for 100.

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

> **Detail: selected model on the test set** (`both`, logistic regression, `C = 100`, threshold 0.3)
>
> | Accuracy | Spam precision | Spam recall | F1 |
> |---|---|---|---|
> | 0.951 | 0.902 | 0.804 | 0.851 |
>
> Confusion matrix (rows: true class, columns: prediction):
>
> | | Predicted ham | Predicted spam |
> |---|---|---|
> | **Ham** (222) | 218 (TN) | 4 (FP) |
> | **Spam** (46) | 9 (FN) | 37 (TP) |

### Comparing the four algorithms

In all three scenarios **logistic regression** obtained the best balance between catching spam and not
raising false alarms (F1), tied with linear SVM in Spanish. Naive Bayes came very close in English;
in both languages together linear SVM came second, and random forest was last everywhere.

> **Detail: cross-validation, mean ± standard deviation over 5 folds**
>
> | Scenario | Model | Accuracy | Spam precision | Spam recall | F1 |
> |---|---|---|---|---|---|
> | english | naive_bayes | 0.971 ± 0.011 | 0.921 ± 0.030 | 0.934 ± 0.035 | 0.927 ± 0.029 |
> | english | **logistic_regression** | 0.971 ± 0.007 | 0.899 ± 0.027 | 0.962 ± 0.027 | 0.929 ± 0.017 |
> | english | linear_svm | 0.967 ± 0.018 | 0.940 ± 0.045 | 0.891 ± 0.050 | 0.915 ± 0.046 |
> | english | random_forest | 0.951 ± 0.018 | 0.875 ± 0.070 | 0.887 ± 0.065 | 0.878 ± 0.044 |
> | spanish | naive_bayes | 0.911 ± 0.036 | 0.851 ± 0.156 | 0.698 ± 0.155 | 0.753 ± 0.108 |
> | spanish | **logistic_regression** | 0.919 ± 0.020 | 0.879 ± 0.125 | 0.718 ± 0.145 | 0.774 ± 0.072 |
> | spanish | linear_svm | 0.919 ± 0.020 | 0.879 ± 0.125 | 0.718 ± 0.145 | 0.774 ± 0.072 |
> | spanish | random_forest | 0.882 ± 0.027 | 0.900 ± 0.137 | 0.473 ± 0.136 | 0.608 ± 0.112 |
> | both | naive_bayes | 0.934 ± 0.016 | 0.869 ± 0.069 | 0.732 ± 0.062 | 0.792 ± 0.050 |
> | both | **logistic_regression** | 0.946 ± 0.009 | 0.851 ± 0.017 | 0.832 ± 0.066 | 0.840 ± 0.034 |
> | both | linear_svm | 0.942 ± 0.011 | 0.859 ± 0.027 | 0.793 ± 0.065 | 0.824 ± 0.039 |
> | both | random_forest | 0.931 ± 0.014 | 0.853 ± 0.086 | 0.736 ± 0.081 | 0.785 ± 0.044 |
>
> Selection rule: best mean F1 among configurations with mean spam precision ≥ 0.85 (target 0.80 plus
> margin). Hyperparameters and thresholds per model are in the CSV files.

### Why logistic regression, and why the bilingual model

In the bilingual scenario logistic regression catches more spam than linear SVM (recall 0.832 vs
0.793 in cross-validation) and has the highest F1 (0.840 vs 0.824), with the smallest variation
between runs. Linear SVM is slightly more precise (0.859 vs 0.851) but misses more spam.
Logistic regression also gives a probability for each email, which is easier to interpret than an
SVM margin. The bilingual model is used for Gmail because real mailboxes mix both languages.

> **Detail: selected spam models on the test set**
>
> | Scenario | Test emails (spam) | Accuracy | Spam precision | Spam recall | F1 | TN / FP / FN / TP | 100 emails (s) | One email (s) |
> |---|---|---|---|---|---|---|---|---|
> | english | 187 (38) | 0.968 | 0.944 | 0.895 | 0.919 | 147 / 2 / 4 / 34 | 0.199 | 0.148 |
> | spanish | 44 (9) | 0.886 | 0.833 | 0.556 | 0.667 | 34 / 1 / 4 / 5 | 0.033 | 0.022 |
> | both | 268 (46) | 0.951 | 0.902 | 0.804 | 0.851 | 218 / 4 / 9 / 37 | 0.138 | 0.098 |

## Stage 2: categories of legitimate emails

Telling categories apart is much harder than spotting spam: a work email often talks about money or
a technical problem, and "Otros" collects everything that does not fit. The bilingual model gets
about two of every three categories right. By category, on the 184 test emails:

- **Finanzas**: 33 of 45 right;
- **Soporte**: 31 of 46 right;
- **Trabajo**: 28 of 46 right;
- **Otros**: 27 of 47 right; 9 of the rest were taken for Soporte and 7 for Trabajo.

> **Detail: selected model on the test set** (`both`, logistic regression, one classifier per category)
>
> | Accuracy | Macro precision | Macro recall | Macro F1 | F1 Finanzas | F1 Trabajo | F1 Soporte | F1 Otros |
> |---|---|---|---|---|---|---|---|
> | 0.647 | 0.648 | 0.648 | 0.647 | 0.742 | 0.615 | 0.646 | 0.587 |
>
> Confusion matrix (rows: true category, columns: prediction):
>
> | | Finanzas | Trabajo | Soporte | Otros |
> |---|---|---|---|---|
> | **Finanzas** (45) | 33 | 6 | 3 | 3 |
> | **Trabajo** (46) | 4 | 28 | 7 | 7 |
> | **Soporte** (46) | 3 | 4 | 31 | 8 |
> | **Otros** (47) | 4 | 7 | 9 | 27 |
>
> These figures assume stage 1 was right; in use, a spam email that slips through also gets a category,
> and a legitimate email flagged as spam gets none.

### Comparing the four algorithms

Random forest scored highest in cross-validation in English and in both languages, with logistic
regression and linear SVM close behind (under one point in both languages, under three in English); Naive Bayes was clearly worse there, but best
in Spanish. Random forest was not chosen: it combines hundreds of decision trees per category, and loading it
and classifying a single email took too long to stay reliably under 2 s together with the spam stage.
The next best, logistic regression, is a small fraction of its size and time.

> **Detail: cross-validation, mean ± standard deviation over 5 folds**
>
> | Scenario | Model | Accuracy | Macro precision | Macro recall | Macro F1 |
> |---|---|---|---|---|---|
> | english | naive_bayes | 0.614 ± 0.015 | 0.642 ± 0.017 | 0.614 ± 0.017 | 0.606 ± 0.019 |
> | english | **logistic_regression** | 0.713 ± 0.025 | 0.715 ± 0.022 | 0.713 ± 0.025 | 0.712 ± 0.025 |
> | english | linear_svm | 0.710 ± 0.029 | 0.712 ± 0.026 | 0.710 ± 0.029 | 0.708 ± 0.029 |
> | english | random_forest | 0.740 ± 0.030 | 0.747 ± 0.031 | 0.740 ± 0.030 | 0.738 ± 0.030 |
> | spanish | **naive_bayes** | 0.715 ± 0.072 | 0.720 ± 0.075 | 0.716 ± 0.072 | 0.714 ± 0.072 |
> | spanish | logistic_regression | 0.695 ± 0.069 | 0.700 ± 0.069 | 0.696 ± 0.069 | 0.690 ± 0.067 |
> | spanish | linear_svm | 0.695 ± 0.066 | 0.696 ± 0.068 | 0.696 ± 0.066 | 0.689 ± 0.066 |
> | spanish | random_forest | 0.685 ± 0.056 | 0.696 ± 0.070 | 0.686 ± 0.055 | 0.679 ± 0.062 |
> | both | naive_bayes | 0.603 ± 0.049 | 0.623 ± 0.056 | 0.603 ± 0.049 | 0.596 ± 0.048 |
> | both | **logistic_regression** | 0.723 ± 0.035 | 0.724 ± 0.037 | 0.723 ± 0.036 | 0.722 ± 0.036 |
> | both | linear_svm | 0.715 ± 0.032 | 0.717 ± 0.033 | 0.715 ± 0.032 | 0.714 ± 0.033 |
> | both | random_forest | 0.732 ± 0.027 | 0.733 ± 0.027 | 0.732 ± 0.027 | 0.729 ± 0.027 |
>
> Selection rule: best mean macro F1 among algorithms that use at most half of the time the spam stage
> leaves within the speed goals (measured times vary up to twofold between runs).

> **Detail: selected category models on the test set**
>
> | Scenario | Model | Test emails | Accuracy | Macro F1 | 100 emails (s) | One email (s) |
> |---|---|---|---|---|---|---|
> | english | logistic_regression | 149 | 0.671 | 0.670 | 0.123 | 0.076 |
> | spanish | naive_bayes | 35 | 0.629 | 0.596 | 0.036 | 0.027 |
> | both | logistic_regression | 184 | 0.647 | 0.647 | 0.143 | 0.115 |

## Goals

| Goal | Target | Result (`both`, test) | Met |
|---|---|---|---|
| Accuracy (spam decision) | ≥ 0.85 | 0.951 | ✅ |
| Spam precision | ≥ 0.80 | 0.902 | ✅ |
| 100 emails classified, both stages (load models + clean + vectorize + predict) | < 60 s | 0.138 + 0.143 = 0.281 s | ✅ |
| One email classified, both stages | < 2 s | 0.098 + 0.115 = 0.213 s | ✅ |

The English and Spanish models also meet all four goals. Times do not include starting Python and
loading the libraries (about 3-5 s from the terminal); the classifier therefore processes all pending
emails of a run at once, and the panel loads the models only once (see
[../data/RESULTS.md](../data/RESULTS.md#speed)).

## Real Gmail emails

The models above lose most of their quality on real mail (spam F1 0.55, right category for fewer
than 1 in 5 legitimate emails), and retraining with labelled Gmail emails brings them back above
0.93: see [../data/RESULTS.md](../data/RESULTS.md).

## Limitations

- **Corpora are not today's mail.** The English emails are corporate messages from the early 2000s
  and the Spanish ones are 290 short sentences, so results on real Gmail may be lower until real
  emails are labelled and used for retraining (they are: see [../data/RESULTS.md](../data/RESULTS.md)).
- **English categories were assigned automatically.** The English corpus only says spam or ham; its
  categories come from counting keywords, so the category stage partly learns those rules and its
  English figures measure agreement with them, not with a person's judgement.
- **Spanish is small.** Its spam test set has only 9 spam messages (5 caught) and its category test set
  35 emails, so its figures can change a lot with a few emails, as the large ± values show.
- **About one in five spam emails gets through** in the bilingual test (9 of 46), the price of keeping
  false alarms low.

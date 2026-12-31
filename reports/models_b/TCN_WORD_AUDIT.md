# B04 — TCN01/02 controlled Word TF-IDF audit

Preferred tasks in spec; identical tuned C/weight and context OFF, independent grouped Train CV and frozen outer Validation. Existing matching CV trials reused; missing trials only. No Test or provisional selection changes. Team agreement/review pending.

| Model | Task | Val F1 OFF | Val F1 ON | Delta |
|---|---|---:|---:|---:|
| logistic_regression | post_sentiment | 0.4081 | 0.4024 | -0.0057 |
| svm | post_sentiment | 0.3523 | 0.3488 | -0.0035 |
| logistic_regression | comment_role | 0.6560 | 0.6358 | -0.0202 |
| svm | comment_role | 0.6275 | 0.6228 | -0.0046 |

The detailed row-level audit and examples are local review material. The aggregate table above is the public summary. Changes after normalization are prediction differences, and need context review before changing dictionary rules.

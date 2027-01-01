# UTE Insight: six models on V6 (2027-01-01)

All 36 selected model/task pairs evaluated on the same real V6 Validation cohort (266 posts; 1,205 comments). These are Validation metrics, not final Test metrics. Test was not used for fitting, hyperparameter selection, or scoring in these runs.

## Validation Macro F1 (%)

| Task | NB | KNN | LR | SVM | DT | RF |
|---|---:|---:|---:|---:|---:|---:|
| post_topic | 62.86 | 67.28 | 54.39 | 57.03 | 44.01 | 56.50 |
| post_sentiment | 52.18 | 43.42 | 48.27 | 47.34 | 48.06 | 47.10 |
| post_spam | 95.28 | 93.31 | 96.69 | 94.55 | 83.71 | 95.99 |
| comment_role | 74.22 | 71.10 | 76.88 | 75.84 | 68.62 | 72.91 |
| comment_sentiment | 59.14 | 52.15 | 62.13 | 56.13 | 54.77 | 58.00 |
| comment_spam | 80.41 | 78.41 | 81.05 | 81.38 | 73.98 | 79.00 |

## Validation Accuracy (%)

| Task | NB | KNN | LR | SVM | DT | RF |
|---|---:|---:|---:|---:|---:|---:|
| post_topic | 77.07 | 77.44 | 73.68 | 76.32 | 57.52 | 74.44 |
| post_sentiment | 87.22 | 85.34 | 83.46 | 82.71 | 82.71 | 79.32 |
| post_spam | 97.37 | 96.24 | 98.12 | 96.99 | 90.60 | 97.74 |
| comment_role | 73.20 | 69.79 | 73.61 | 72.86 | 66.80 | 70.71 |
| comment_sentiment | 80.50 | 78.59 | 82.57 | 81.66 | 83.32 | 77.76 |
| comment_spam | 92.95 | 93.28 | 93.28 | 93.44 | 91.12 | 92.95 |

## Protocol

- Dataset: `v6-bc07ac9143f6`. Real Train: 1,241 posts and 5,624 comments. Real Validation: 266 and 1,205. Post groups remain isolated. Held-out Test kept locked for scoring.
- Candidates selected by grouped Train cross-validation, not by Validation results. A post-sentiment tuning uses mean over fixed and alternate grouped schemes (3 folds each); all other selected configurations use the same three fixed folds.
- Sentiment eligibility gates apply to fitting rows only; all real held fold and Validation rows are evaluated. Synthetic rows, when selected, are fit-only, distinct from real samples and capped per source group. Synthetic candidate generation was rubric-based; historical duplicate screening touched held-out text (documented separately).
- Each saved primary pipeline was hash-checked; saved inference replay passed. Actual dictionary checked against the independent seed; `text_variant` reports whether teencode normalization was enabled for each pipeline. No Validation/Test text was used to fit vocabulary in these runs.
- The local demo verified 36/36 successful predictions across post and comment inputs (with parent context), plus six model-assisted search rankings. Search uses a shared TF-IDF candidate pool and topic-model re-ranking, not a measured retrieval benchmark.
- Validation labels changed between V5 and V6, so raw comparisons to old reported metrics do not isolate algorithm improvements. Class imbalance remains pronounced; see per-class supports. NB and KNN both missed all seven real Validation Positive posts.
- This directory publishes aggregate results only. Private V6 training material and locally fitted pipelines are not included. Public V5 artifacts remain a separate portable release.

## Files

- `validation_metrics.csv`: full-precision metrics, feature/variant/context, fit counts, model hashes and source runs.
- `validation_per_class.csv`: per-class precision, recall, F1, support and true positives.

# Owner A - Naive Bayes & KNN baselines

## Reproduce

From the repository root, with the authorized raw CSVs and prepared snapshot (see root README):

```powershell
python -m unittest discover -s tests -v
python -m ml.training.baseline_a
```

This runs all 12 model-task pairs using the existing shared runner. Each invocation creates new local run directories and overwrites only these aggregate baseline reports after all 12 artifact audits pass. Do not use previous baseline reports to select from Test.

- `baseline_summary.csv`: 12 Validation rows, metrics and run IDs.
- `baseline_report.json`: actual configurations, all per-class metrics, confusion matrices, source checksums and artifact checksums.
- `baseline_leakage.json`: input integrity, Train-only vocabulary/IDF refits, estimator training state and reload consistency for every run.
- `artifacts/models/<model_id>/<task_id>/<run_id>/`: local pipeline, metadata, metrics and individual predictions. These files are intentionally Git-ignored, particularly KNN's stored Train vectors and vocabulary. Share only aggregate reports unless the recipient is authorized to access the underlying data.

## Baseline protocol

Word TF-IDF from `text_basic` (teencode OFF), no context, LS01 (all eligible records), seed 42. NB: alpha 1.0, empirical prior. KNN: K=5, uniform voting, cosine distance, sparse brute force, one worker. These parameters were fixed before baseline execution, not selected by Test or tuning. Post Train/Validation: 667/141; Comment: 2300/475. Test metrics remain null. CV, feature comparisons, class imbalance treatments, TCN/context ablations and final model selection are subsequent experiments.

## Validation findings

KNN obtains higher Macro F1 than NB on all six tasks in this baseline, but not higher Accuracy in every task. NB predicts no spam on either task (spam recall 0); KNN retrieves 13/20 spam posts and 7/34 spam comments. Both miss the only positive-sentiment post in Validation, so drawing conclusions from that class is especially unreliable. Improve minority-class checks in the next phase; do not change the locked split to improve results.

The leakage checks establish that the saved models' vocabulary/IDF and fitted estimator state match Train alone, every prediction is from Validation, and the reviewed duplicate groups and source files remain intact. Three benign normalized duplicate exceptions are already documented in the preprocessing report; these checks do not prove all semantic paraphrases have been identified.

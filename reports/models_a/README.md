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

## Hyperparameter tuning (after baseline)

Run `python -m ml.training.tuning_a` from the repository root. The immutable baseline report is required for comparison. The 3-fold task-specific group CV grid stays entirely within outer Train. NB tests eight alpha/prior combinations crossed with either no balancing or balanced per-row sample weights, for 16 candidates per task. KNN tests sixteen K/metric/vote combinations crossed with either no balancing or capped random oversampling, for 32 candidates per task. This gives 288 candidates and 864 fold fits; the maximum per model-task is 32. No feature variant, teencode or context is tuned in this experiment.

All feature fits and imbalance adjustments are fold-local. The same prepared matrix is reused within a fold only, independently audited against Train-only vocabulary and document frequency. Candidate selection is by mean Macro F1 (lower std, no balancing, candidate ID for ties), not by Validation or Test results. The selection snapshot is saved before 12 winner evaluations on outer Validation. This is not the final Test freeze.

- `tuning_trials.csv`: every candidate, fold scores, effective training counts and selection flag.
- `tuning_summary.csv`: baseline vs tuned CV/Validation comparisons and selected parameters.
- `tuning_report.json`: detailed winners, best candidate per balance policy, per-class metrics, run provenance and artifact hashes.
- `tuning_leakage.json`: 18 fold feature audits, 864 estimator state audits, 12 Validation artifact reload audits.

Validation Macro F1 increases for 11 of 12 model-task pairs. The KNN post-spam result decreases from 0.8662 to 0.8532, despite a higher mean Train CV score; it is retained as an honest out-of-CV result. NB spam recall improves from 0 on both tasks to 0.85 (post) and approximately 0.618 (comment). Both models still miss the only positive-sentiment post in Validation. These are interim results; don't treat them as final Test performance or retune just to improve held-out results.

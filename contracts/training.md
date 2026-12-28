# Training interface v1

## Start here (all three owners)

One owner per module/config. Implement only your two model adapters; do not edit the shared runner or another owner's model. All model and task IDs and label orders are fixed in `configs/models.yaml` and `configs/tasks.yaml`.

| Owner | Module IDs |
|---|---|
| A | `naive_bayes`, `knn` |
| B | `logistic_regression`, `svm` |
| C | `decision_tree`, `random_forest` |

For each model create `ml/models/<model_id>.py`:

```python
MODEL_ID = "your_registered_id"

def build_estimator(params: dict, seed: int):
    # Return an unfitted sklearn-compatible classifier; factory reads no data.
    # Apply random_state=seed for stochastic estimators when supported.
    ...
```

Create `configs/models/<model_id>.yaml`:

```yaml
model_id: your_registered_id
baseline_params: {}
search_space: {}
```

The adapter receives CSR sparse nonnegative feature matrices and **string labels** (spam `"0"`, `"1"`). Support `fit`, `predict`, `classes_`, and the score method declared in `configs/models.yaml` (`predict_proba` or `decision_function`). Do not encode labels, densify large matrices without a measured reason, alter the split, fit a transformer, or read CSV in the factory. Write adapter tests on synthetic sparse features; model-specific validation belongs to the owner. `configs/models/` is reserved for these owner configs.

## Commands

From the repository root, install `requirements-data.txt` in a compatible Python environment. Pull the shared snapshot (two raw CSVs, two processed CSVs, and locked manifests/configs) once its commits are available on the remote, as described in README. The runner verifies SHA-256, manifests, group membership, and dataset version. Do not regenerate the locked split independently or change the snapshots. Existing processed CSVs are sufficient alongside originals and committed manifests/configs; prebuilt sparse files are not used by this runner.

After the relevant owner supplies adapter and baseline YAML:

```powershell
python -m ml.training --model logistic_regression --task post_topic
python -m ml.training --model logistic_regression --task post_topic --mode cv
python -m ml.training --model decision_tree --task comment_role --context --variant teencode --feature tfidf_hybrid
```

Default is LS01, basic/teencode OFF + word TF-IDF, seed 42, fit Train and evaluate Validation. `--mode cv` uses the task's three locked group folds within Train; all learned transforms are newly fit in each fold, corpus-reviewed teencode rules excluded. For context, post text is assigned using comment group/fold and processed with the same dictionary, never gold post labels. `--params-json` accepts one explicit candidate; omit to use owner baseline. The 32-trial CV budget proposal in config must be agreed by all owners; this CLI runs one candidate at a time, not a search scheduler. Test evaluation is deliberately disabled until group freeze. No LS02 filtering in this version.

## Train-only imbalance extension (Owner A)

The runner now accepts `--imbalance none` (default for all models), `--imbalance balanced_sample_weight` (Naive Bayes), or `--imbalance capped_random_oversample` (KNN). Unsupported model/policy combinations are rejected. Class weights and resample indices are computed separately from each fit partition, **after** fitting features on the original fold Train. Held-out data is not modified. The KNN policy samples with replacement only from original Train rows, up to three times the original count for each minority class, capped at the majority count. The resulting votes/probabilities remain uncalibrated.

`prepare_partitions` may be reused only across candidates sharing the exact same fold and feature protocol; never share fitted features across folds. `evaluate_prepared` performs one candidate fit and evaluation on that prepared partition. `metadata.json` includes `imbalance_policy`, and metrics include original/effective training counts and class weight sums. Existing callers without imbalance arguments retain default behavior.

Owner A's batch experiment: `python -m ml.training.tuning_a` uses 16 NB and 32 KNN candidates per task, selects by mean 3-fold Macro F1, records the selections before evaluating each winner on outer Validation, and never evaluates Test. Other owners can use the same shared functions for their own tuning implementation.

## Result contract

Local artifacts `artifacts/models/<model_id>/<task_id>/<run_id>/` (ignored by Git):

- `metadata.json`: schema v1, identity/owner, versions and checksums, fit mode, labels, parameters, score type, metrics, artifact filename/hash. Completed marker written last. Paths relative to the run directory; no public raw records.
- `metrics.json`: `validation`, `cv`, `test` keys; unavailable sections are null. Fixed label order, confusion matrices, per-class support, macro/weighted metrics, spam AUC/AP where possible, fit time and batch evaluation time. CV reports each fold and Macro F1 mean/std. Batch timing is not p50/p95 inference benchmark.
- `predictions.csv`: one row per held-out record (CV exactly one per Train ID), IDs, actual/predicted labels, score type/value, split and optional fold; interim format, not final Parquet contract yet.
- `pipeline.joblib`: only Validation runs, fitted sparse feature transformer and estimator plus dictionary and labels; CV does not publish a final model. Trusted local files only. Full raw-text inference wrapper and registry aggregation come in later A work.

`probability_uncalibrated` is not calibrated confidence. `decision_score` is a signed margin toward the predicted class, not a percentage. No model or metric is fabricated for unimplemented adapters. B can work against this result contract without waiting for completed artifacts; C can use explicitly marked mock fixtures.

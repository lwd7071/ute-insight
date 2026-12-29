# Local Registry & Inference Core — Validation-only v1

Python provider for the FastAPI workstream (B) and the Model Lab/Playground (C). This is not the final Test/release registry. No training, Test evaluation, raw dataset access, or user-supplied artifact loading happens during registry/inference operations.

## Build and inspect registry

```powershell
python -m ml.registry
```

The builder scans `artifacts/models/<model_id>/<task_id>/<run_id>/metadata.json` (all owners). It validates directory identity, schema, owner, task labels, score type, dataset/locked split, mode, metrics consistency, and local Validation artifact SHA-256. Duplicate IDs, corrupt/missing pipelines, Test-bearing metadata, and bad paths are excluded and reported as safe issues; valid runs remain available. CV-only and valid incomplete metadata are inventory entries, not serving pipelines. The generated `artifacts/registry/index.json` is an atomic aggregate, not a source of truth or a file to edit; it is ignored by Git. The registry never rewrites any experiment run.

```python
from ml.registry import ModelRegistry

registry = ModelRegistry()           # scan and verify a snapshot
registry.publish()                  # optional: generate the local index
registry.index()                    # status, coverage, all runs, issues
registry.coverage()                 # all 36 model/task pairs, including missing
registry.list_runs(model_id="knn", task_id="comment_role")
registry.metadata("<run_id>")       # safe aggregate metadata, no local paths
registry.selected("knn", "comment_role")  # explicit provisional run or None
```

Selections are discovered from `reports/models_*/provisional_config_*.json` (or a trusted local `selection_files` list provided by the integrator). Owner A's existing `provisional_config_a.json` is verified against `combined_report.json` and each selected artifact. The document must use `status: provisional_pending_team_freeze`, `test_enabled: false`, the run provenance fields, and `configurations[]` with `model_id`, `task_id`, `run_id`, `artifact_sha256`, `feature_id`, `params`, `imbalance`, `variant`, `context`, `validation_macro_f1`, `fallback_validation_run_id` (or null), and `test: null`. When `combined_report_sha256` is present, the report's `provisional_selection` must exactly match. Owners B/C can publish their own independent selection documents with this schema; no modification to A's selection is needed. Merely having a Validation run in the inventory does not automatically nominate it for serving. No implicit winner is chosen by latest timestamp or Test. A missing or invalid choice is unavailable.

Coverage states: `provisional` (explicit verified selection), `unselected` (valid Validation inventory but no selection), `missing` (no valid Validation run). Registry stage is `validation_only`, even if `metadata.status` is `completed`; completed indicates an experiment run, not final group freeze. The 24 unavailable B/C pairs are not represented by fake metrics.

## Prediction provider

Build one registry snapshot/provider per backend process; to reload after offline artifact changes, construct a new registry and provider. The provider caches only successfully verified and loaded fitted pipelines in memory. `clear_cache()` forces fresh load/verification. Joblib is inherently executable; checksum verification detects corruption/substitution relative to the trusted local metadata, not a signature/authentication of arbitrary files. Never expose a web upload or user-controlled path to this loader.

```python
from ml.inference import InferenceCore, InferenceError

provider = InferenceCore(registry)

post = provider.predict_post(
    "Cho mình hỏi lịch đăng ký học kỳ hè?",
    model_ids=["naive_bayes", "knn"],
    selection="compare",
)
comment = provider.predict_comment(
    "Cảm ơn bạn nha!",
    post_text="Lịch đăng ký học kỳ hè",
    model_ids=["knn"],
    task_ids=["comment_role"],
)
thread = provider.predict_thread(
    "Lịch đăng ký học kỳ hè",
    ["Cảm ơn bạn", "Mình cũng muốn hỏi"],
    model_ids=["naive_bayes", "knn"],
    selection="best_per_task",
)
```

`model_ids=None` means all six registered model families; `task_ids=None` means all three tasks of the entity. `compare` returns a row per model/task, including explicit error rows for missing models. `best_per_task` ranks available selected artifacts by Validation Macro F1, then model ID and run ID for exact ties (never Test). If context is absent and the primary requires it, only a declared compatible comment-only run can be used; best-per-task compares the actual runnable fallback's Validation metric. When no artifact is runnable, error rows are returned rather than a fabricated winner. Runtime artifact errors are not silently rerouted to a different model.

Entity output: `request_id`, `entity_type`, `selection`, `stage`, `source`, `predictions[]`, `agreement_by_task`, `errors[]`. Each prediction includes `model_id`, `task_id`, `run_id`, `model_version`, `label`, `score_type`, `score_value`, `latency_ms`, `context_used`, `fallback_used`, `status`; a successful row includes `selected_run_id` and `selection_status: provisional`. `run_id` identifies the actual pipeline used. On error, label and score value are null. Thread output has `post`, ordered `comments[]`, and flattened errors with entity/zero-based comment index. Agreement considers only successful predictions; tied modes are explicitly listed, and no successful votes means null ratio. It is not a ground-truth label or confidence.

Input error `InferenceError` has `code`, safe message and `as_error()`. Empty/invalid text, unknown/duplicate model or task, invalid selection, thread bounds and explanation flag are checked. v1 operational defaults (not a spec-imposed model threshold): 20,000 characters per text, 100 comments and 200,000 total thread characters. Empty comment list is allowed. Latency measures preprocessing/transform/prediction/score only, excluding model load. Performance benchmark p50/p95 is separate.

### Optional model explanations (A11)

Pass `include_explanation=True` to any prediction method. For NB/KNN successful predictions, `explanation_status: ok`, `explanation` contains a model-specific object, and `explanation_latency_ms` measures additional work. Other families return `not_available` and null; an explanation failure returns `explanation_failed` and null without changing the prediction or exposing exception details. The default prediction response is unchanged. Explanations use the actual effective artifact (`run_id`), including fallback when applicable.

- `nb_log_odds`: predicted vs runner-up class; log odds margin = class log-prior difference + all active feature contributions `x_j * (log P(f_j|winner) - log P(f_j|runner-up))`. The payload includes class probabilities, prior, margin, up to eight supporting and eight opposing active feature contributions, remaining contribution, and total contribution by fitted feature block. Positive values support the predicted class relative to its runner-up; negative values oppose it. Feature indices are specific to the artifact, not comparable across runs. Only allowlisted metadata feature names are returned; vocabulary and character n-grams are deliberately omitted to avoid disclosing source text. The numbers are model evidence, not causal explanations.
- `knn_neighbor_vote`: actual K, metric, weighting, per-neighbor rank/label/distance/normalized vote share, and class vote shares. Exact zero-distance matches suppress other votes under distance weighting. The reconstructed vote shares are checked against `predict_proba`. Neighbors refer to effective fitted Train samples; oversampling can duplicate original records, so ranks do not imply unique people or source rows. No training row index, entity ID, text, or vocabulary is returned. Encoded fitted labels use sklearn's internal `_y` layout and rely on the registry's installed-version check. Distance values are not probabilities and are not comparable between different metrics/feature spaces.

`python -m ml.inference.error_analysis_a` verifies stored predictions and true labels against the locked Validation manifest, reloads existing NB/KNN artifacts, checks prediction/score/metric parity and publishes aggregate error analysis only. It does not train or change run selections. See `reports/models_a/ERROR_ANALYSIS.md`.

Raw-text features reuse training's `anonymize`, `normalize`, and `features`, including original-text row-local metadata. The saved dictionary is used (not the latest global dictionary); text fields and post fields are masked; no post labels, IDs or fit operations enter inference. Scores preserve the original contract: `probability_uncalibrated` is not calibrated confidence, `decision_score` is a signed predicted-class margin, `not_available` has null score. No individual raw or processed text is returned by the provider.

## Test and audit commands

```powershell
python -m unittest discover -s tests -q
python -m ml.registry
python -m ml.inference.audit
```

Unit tests use isolated synthetic fixtures (all six estimator families) and negative cases for missing/corrupt/duplicate runs, path traversal, Test-bearing metadata, invalid context, selection and input, score semantics and no-fit inference. The separate audit uses actual selected Validation artifacts and their fallback(s), checks saved predictions against raw-text inference for each locked Validation record, reloads independently and checks both labels and scores. It verifies raw/manifest hashes unchanged and emits `reports/models_a/inference_integration_audit.json` (aggregate only). The audit does not score Test or calculate any new Test metrics. It does not replace whole-team integration or final Test freeze.

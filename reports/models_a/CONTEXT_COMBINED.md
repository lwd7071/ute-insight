# Owner A — context and combined configurations

This document is separate from the Teencode README change so the pending Teencode commit can be staged independently. No Test access or final group freeze is implied.

## Context experiment (CTX01/CTX02)

Run `python -m ml.training.context_experiments_a` from the repository root. The existing feature winners are used with identical tuned hyperparameters, balancing, seed 42, LS01 and teencode OFF. NB Comment Sentiment uses Word TF-IDF; the other five comment pairs use Hybrid+Metadata. Context appends separate post text feature blocks, with no post gold labels or parent metadata. The post field follows the comment task's locked CV fold; the post task's folds are irrelevant.

All 12 candidates (six paired comparisons, three folds each) are fitted on fold Train; both branches are then evaluated on outer Validation. The CV choices are saved before Validation. Context's independently audited Comment-only control matches the previous feature winner fold scores and outer Validation Macro F1. CV seed-only text normalization is independently checked even though teencode is OFF. The learner's vocabulary/IDF/scaler and state after imbalance adjustment are verified, as are reloaded Validation artifacts. Only aggregate metrics and hashes are published; the local pipelines and record-level predictions remain ignored by Git.

| Model | Task | CV OFF | CV ON | Val OFF | Val ON |
|---|---|---:|---:|---:|---:|
| NB | Comment Role | 0.5511 | 0.5388 | 0.5433 | 0.5410 |
| KNN | Comment Role | 0.5327 | 0.5137 | 0.4966 | 0.5173 |
| NB | Comment Sentiment | 0.4763 | 0.4580 | 0.5413 | 0.4644 |
| KNN | Comment Sentiment | 0.4999 | 0.4854 | 0.4682 | 0.4529 |
| NB | Comment Spam | 0.7476 | 0.7296 | 0.8190 | 0.8195 |
| KNN | Comment Spam | 0.6594 | 0.6387 | 0.7310 | 0.6869 |

Comment-only wins all six CV comparisons; the outcome is specific to this fixed feature representation and tuning, not a general claim that context never helps. On Validation, context helps KNN role and slightly improves NB spam but reduces the other four scores. Separate post feature blocks can dominate short comments; this is a limitation of the representation, not a reason to retune against the held-out scores after the fact.

- `context_trials.csv`: 12 candidates, fold metrics and CV selection.
- `context_summary.csv`: six paired comparisons with CV/Validation deltas and run IDs.
- `context_report.json`: detailed per-class metrics, paired prediction changes, provenance and pre-Validation selection.
- `context_leakage.json`: all 36 fold audits and 12 Validation artifact reload audits; no Test evaluation.

## Bounded combined experiment

Run `python -m ml.training.combined_experiments_a` after the context study. The predeclared matrix is two TCN choices for the six post pairs and four TCN/context combinations for the six comment pairs. Feature winners, hyperparameters, balancing, LS01 and seed remain fixed. Previously audited exact controls are reused (18 candidates, 54 CV fits and 18 Validation runs); the other 18 TCN-ON candidates are newly fitted. The full matrix represents 108 CV fits and 36 Validation artifacts, but only 54 CV and 18 Validation fits are new.

The candidate list is recorded before the new fits. A provisional selection uses Validation Macro F1 as the primary criterion under PROJECT_SPEC, then CV mean, CV variability and simpler settings for exact ties. The earlier CV-only context and teencode ablation choices remain unchanged; the joint final candidates can differ. This is a bounded comparison, not an exhaustive interaction search across all features. Multiple comparisons on Validation may produce optimistic estimates. The CV seed-only TCN dictionary differs from the full Train-reviewed dictionary used for Validation.

Outputs: `combined_trials.csv`, `combined_summary.csv`, `combined_report.json`, `combined_leakage.json`, and `provisional_config_a.json`. A context-dependent selection has a declared comment-only Validation fallback. The provisional config is **not** a team freeze; B/C review and lock all 36 pairs before any Test evaluation. The original shared runner's Test guard remains unchanged.

### Executed results

All 54 new CV fits and 36 Validation artifact audits passed (18 newly fitted, 18 reloaded from prior studies). Combined report and provisional configuration hashes were verified. Five of the 12 provisional candidates improve outer Validation Macro F1 relative to the earlier feature winners; the remaining seven tie or retain the prior candidate. This is an in-development selection result, not an unbiased estimate of generalization.

| Model | Task | TCN | Context | Validation Macro F1 |
|---|---|---|---|---:|
| NB | Post Topic | OFF | N/A | 0.6949 |
| KNN | Post Topic | ON | N/A | 0.6262 |
| NB | Post Sentiment | ON | N/A | 0.4210 |
| KNN | Post Sentiment | OFF | N/A | 0.4458 |
| NB | Post Spam | ON | N/A | 0.8881 |
| KNN | Post Spam | OFF | N/A | 0.8726 |
| NB | Comment Role | OFF | OFF | 0.5433 |
| KNN | Comment Role | OFF | ON | 0.5173 |
| NB | Comment Sentiment | ON | OFF | 0.5489 |
| KNN | Comment Sentiment | ON | OFF | 0.4741 |
| NB | Comment Spam | ON | OFF | 0.8284 |
| KNN | Comment Spam | OFF | OFF | 0.7310 |

KNN Comment Role's provisional context choice is based on outer Validation, not the earlier CV-only context ablation; its CV score with context is lower. The no-context fallback is explicitly identified by run ID in `provisional_config_a.json`. All Test entries remain null. The team should review this discrepancy before freezing.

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

## Controlled feature comparison (after hyperparameter tuning)

Run `python -m ml.training.feature_experiments_a`. The committed tuning report fixes each model-task's hyperparameters and imbalance policy. Compare BoW, Word TF-IDF, Character TF-IDF, Hybrid (Word+Char), and Hybrid+Metadata, always on basic text, LS01, no post context. This is a controlled comparison, not a joint feature/hyperparameter search.

All 60 candidates are scored in the same 3-fold group CV within outer Train (180 fits). Each of the 90 task/feature/fold bundles is independently refitted for auditing; both model families reuse only the exact same fold bundle. For Hybrid+Metadata, the 18 allowlisted features are row-local; the fitted MaxAbsScaler is checked against original fold Train only. Class weighting/oversampling is applied after feature fit and only to fold Train. Word TF-IDF control fold scores must match the prior tuning report.

Select the largest mean CV Macro F1 for each model-task; ties favor lower std then declared feature order. Lock the 12 feature choices before outer Validation; evaluate only the CV-selected winners. Test remains locked and no final inference configuration is frozen yet.

- `feature_trials.csv`: 60 comparisons, three fold scores, mean/std, feature dimensions and selection flag.
- `feature_summary.csv`: 12 CV-selected feature winners, comparison to previous Word-TFIDF validation scores, artifact sizes and batch timings.
- `feature_experiment_report.json`: detailed per-fold and winner Validation metrics, parameters, hashes, selection snapshot.
- `feature_experiment_leakage.json`: raw metadata correspondence, 90 independent feature audits, 180 estimator state audits, 12 reloaded Validation artifact audits.

Results: 5 winners use Hybrid+Metadata, 4 Word TF-IDF, 3 Hybrid. Seven Validation Macro F1 scores improve versus tuned Word TF-IDF; four are unchanged because Word TF-IDF remains selected; KNN comment sentiment decreases from 0.4846 to 0.4682. This decline is retained, not used to re-select the feature. Metadata improves both comment-spam outcomes, but is not universally beneficial. BoW and Char TF-IDF alone win no model-task in this specific fixed-parameter comparison.

## Teencode ON/OFF (TCN01/TCN02)

Run `python -m ml.training.teencode_experiments_a`. All 12 model-task pairs compare the two predeclared TCN variants on Word TF-IDF with identical tuned hyperparameters, imbalance policy, LS01 and no context, as specified in PROJECT_SPEC. This isolates the text normalization effect and does not overwrite the separate feature comparison.

- CV uses the task-specific 3-fold locked group manifest. ON is regenerated from `text_basic` using an independent seed dictionary; 11 corpus-reviewed safe mappings and 31 contextual rules are excluded. The two predeclared elongated aliases are retained. OFF uses basic text. The seed dictionary hash, row-level reconstruction checks, vocabulary/IDF and estimator state audits are recorded per fold.
- The existing dictionary-review token count evidence is independently recounted on locked Train only. Historical manual choice of rules is not independently reconstructable.
- The 12 CV selections (mean Macro F1, then lower std, then OFF) are written before evaluating both predeclared variants on outer Validation. Outer Validation ON uses the full Train-reviewed dictionary, so its normalization policy is broader than the seed-only CV ON. Results remain separate; do not apply a CV Word-TFIDF choice to another feature without joint verification.
- `teencode_trials.csv`: 24 CV candidate rows with fold scores and selection. `teencode_summary.csv`: paired CV/Validation Macro F1, delta and both run IDs. `teencode_report.json`: detailed per-class metrics, paired prediction changes, grouped rule-match/no-match metrics (same ON-defined groups for both variants), selection hashes. `teencode_leakage.json`: 36 feature/dictionary audits, 72 CV estimator audits, 24 reloaded Validation artifacts and input integrity.

Results: ON wins 7 of 12 pairs on Train CV; OFF wins 5. Full-dictionary ON improves 4, ties 2, and decreases 6 of 12 outer Validation results compared with OFF. In particular, NB comment spam improves from 0.7655 to 0.7855; KNN comment spam improves from 0.6573 to 0.6802 on outer Validation despite its seed-only CV OFF preference. These differences are retained rather than re-selecting after observing Validation; the two dictionary regimes and small-class variability limit conclusions. Rule-match subgroup counts are 218/667 posts and 349/2300 comments on CV, 52/141 posts and 87/475 comments on outer Validation. Paired prediction corrections/regressions are reported without exposing individual texts. They are not proof of a specific incorrect semantic mapping; manual semantic error review remains pending. Test is still locked.

## A11 — Explainability and Error Analysis

See [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) for the Validation-only findings, `error_analysis.json` for aggregate slice/confusion/paired metrics and `error_analysis_summary.csv` for the 12 selected runs and one fallback. Regenerate with `python -m ml.inference.error_analysis_a`. The inference provider exposes optional NB log-odds and KNN neighbor-vote explanations; see `contracts/inference.md`. No retraining, model re-selection or Test evaluation is performed. LS02 is a separate optional experiment.

## A12 - Consolidated Machine Learning report

See [ML_REPORT_A.md](ML_REPORT_A.md) for the Vietnamese report, four charts in `a12_figures/`, methodology, all experiment stages, provisional configs, per-class/confusion tables, error analysis, architecture and leakage evidence. Regenerate with `python -m ml.evaluation.report_a`; the builder consumes aggregate reports only and verifies the Test lock, source/selection consistency and manifest hashes. Test metrics remain pending team freeze.

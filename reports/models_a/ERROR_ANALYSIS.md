# A11 — NB/KNN explainability and Validation error analysis

## Scope and reproducibility

Run from the repository root:

```sh
python -m unittest discover -s tests -q
python -m ml.inference.error_analysis_a
python -m ml.inference.audit
```

The analysis uses the 12 provisional NB/KNN selections and the declared KNN comment-role fallback (13 artifacts, 4,171 Validation predictions). It independently checks each saved record against the locked Validation ID, parent and true label; reloads the checksum-verified fitted pipeline; verifies labels, scores, accuracy, Macro F1, confusion and per-class metrics; and checks one correct and one incorrect explanation per run. The loader does not retain Test text/targets. No fitting, resampling, threshold adjustment, re-selection, dataset edits or Test evaluation is performed. Locked inputs, selected configuration, predictions and pipelines are checked for unchanged bytes. The analysis is descriptive, not a new model selection experiment.

- `error_analysis.json`: aggregate confusion errors, per-class metrics, correct/incorrect score and diagnostic means, low-signal/length/score slices and paired model errors, provenance and explanation checks.
- `error_analysis_summary.csv`: one summary row per verified run, including the separately marked fallback.
- `ml/inference/explain.py`: optional NB log-odds and KNN neighbor-vote explanations, via `include_explanation=True` (see `contracts/inference.md`). No text, vocabulary terms, entity IDs or training sample indices are published. Metadata feature names and local feature indices are available for visualization; indices are artifact-specific. KNN distances refer to the fitted Train feature space and may include oversampled duplicates.

## Selected Validation results

Counts below are errors divided by held-out support, not Macro F1. The fallback is not substituted into the selected-model comparison.

| Task | NB errors | KNN errors | Both wrong | NB Macro F1 | KNN Macro F1 |
|---|---:|---:|---:|---:|---:|
| Post topic | 28/141 | 38/141 | 24 | 69.49% | 62.62% |
| Post sentiment | 18/141 | 16/141 | 12 | 42.10% | 44.58% |
| Post spam | 8/141 | 8/141 | 4 | 88.81% | 87.26% |
| Comment role | 230/475 | 208/475 | 156 | 54.33% | 51.73% |
| Comment sentiment | 102/475 | 69/475 | 45 | 54.89% | 47.41% |
| Comment spam | 24/475 | 25/475 | 10 | 82.84% | 73.10% |

### Findings and limitations

- Comment role has the most shared errors: 156/475. NB misclassifies `other_opinion` as `answer` 134 times, and KNN 84 times; the reverse confusion occurs 43 and 67 times respectively. Investigate overlapping role semantics in a separate Train-only review; aggregate counts do not themselves establish label errors. KNN has fewer total errors than NB but lower Macro F1, demonstrating why accuracy alone is insufficient.
- Comment sentiment shows different failure modes. NB predicts `positive` for 37 true neutral comments and `negative` for another 33, whereas KNN predicts `neutral` for 27 positive and 26 negative comments. Class-level support and recall should accompany overall accuracy. Post sentiment has just one positive Validation record; it cannot justify sweeping conclusions about that class.
- For post spam, both have eight errors, but NB has three false negatives and five false positives, versus six and two for KNN. For comment spam, NB has eight false negatives and KNN has 22; the models trade different false-positive/false-negative costs. No operating threshold was changed.
- There are 50 flagged low-signal Validation comments and no flagged Validation posts. Both selected sentiment models classify all 50 correctly, but role errors remain (NB 21/50, KNN 9/50). Thus removing all low-signal content cannot be justified from this evidence. LS02 Train-only filtering/reweighting is an optional distinct ablation, not performed here.
- KNN comment-role fallback (comment-only) has 201/475 errors and Macro F1 50.25%, versus 208/475 and 51.73% for the selected context pipeline. This is reported separately and does not alter the original selection. Model comparisons must distinguish context availability and the effective run.
- NB log-odds margin and KNN neighbor distances/vote shares help diagnose model behavior. Scores are uncalibrated predicted-class probabilities, not reliable confidence. Score bins are [0,.5), [.5,.8), [.8,1]. Diagnostic means are descriptive within an artifact; distances across feature spaces/metrics are not comparable. Empty slices are omitted, and unsupported classes have null error rates.
- The report deliberately contains no individual error examples or vocabulary strings. Manual semantic review and global feature term visualization would require an approved local privacy-aware workflow. Test remains locked pending group freeze.

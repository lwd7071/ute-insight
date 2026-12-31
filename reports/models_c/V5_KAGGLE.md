# Owner C: V5 tuning on Kaggle (CPU)

The project uses sparse scikit-learn DecisionTreeClassifier and RandomForestClassifier. Neither trains on a GPU in this stack. Set Kaggle **Accelerator: None** and Internet on for cloning/installing. The runner detects the CPU quota with joblib.cpu_count(); it parallelizes CV folds/candidates and uses RF tree-level parallelism when available. BLAS/OpenMP threads are limited to prevent nested oversubscription. No change to the shared locked Test protocol.

## 1. Notebook cells

Clone only code/config and the public Train/Validation release, **not raw community data and not the separate V5 Test release**. The GitHub branch contains the new code; if repository access is private, use approved Kaggle Secrets / Git authentication without printing a token. Keep the notebook and artifacts private.

```python
!git clone --filter=blob:none --sparse --branch feat/c-v5-kaggle-training-registry https://github.com/lwd7071/ute-insight.git /kaggle/working/ute-insight
%cd /kaggle/working/ute-insight
!git sparse-checkout set ml configs contracts data/releases/v5-public-20261231
!python -m pip install -r requirements-data.txt
!python -c "import joblib, sklearn; print('CPU workers:', joblib.cpu_count(), 'sklearn:', sklearn.__version__)"
```

Quick smoke (two model/task pairs, two candidates per pair; NOT the final selection):

```python
!python -u -m ml.training.v5_tree_forest --models decision_tree random_forest --tasks post_spam --trials 2 --jobs 0 --output artifacts/smoke_c
```

Project protocol default budget of 32 candidates per model-task, for 12 x 32 x 3 = 1,152 CV fits, plus Validation fits and optional context fallbacks:

```python
!python -u -m ml.training.v5_tree_forest --jobs 0 --trials 32 --output artifacts/v5_registry
```

If the team agrees to a larger exploratory budget, run a **new output** (96 candidates x 12 tasks x 3 folds = 3,456 CV fits; time depends on CPU and sparse features). No promise of a specific Accuracy. Higher budget can still overfit CV selection; do not use Validation to keep retuning.

```python
!python -u -m ml.training.v5_tree_forest --jobs 0 --trials 96 --output artifacts/v5_registry_96
```

Resume the *same* plan, same release, dependencies, code and budget by appending `--resume`:

```python
!python -u -m ml.training.v5_tree_forest --jobs 0 --trials 32 --output artifacts/v5_registry --resume
```

The script writes CV fold checkpoints, then freezes the winner before outer Validation. Each completed pair is registered immediately. Save the Kaggle notebook outputs before a session expires. For a later session, attach your previous **private** output and copy the complete output directory back to the working repo before resuming. Changing the trial budget or code requires a new output directory. `--models decision_tree` or `--tasks post_topic comment_role` can run a subset in the same output with resume. Do not run concurrent processes against the same output directory.

## 2. Data and objective

| Split | Real posts | Real comments |
|---|---:|---:|
| Training | 1,241 | 5,624 |
| Validation | 266 | 1,205 |
| Separate locked Test (not loaded, not fit, not scored) | 266 | 1,206 |

PublicV5 validates the release checksums and group/parent/split manifest. The grouped three-fold CV is entirely within Train; feature fitting and class weights are fold-local. Augmentation doses 0/25/50/100% use the release's capped fit-only pools; synthetic groups matching held-out groups are excluded. The 273 synthetic posts and 2,650 synthetic comments are never treated as real evaluation examples. No corpus-derived teencode mapping, data reshuffling, Test tuning or fit on outer Validation.

Candidates cover BOW, word/char/hybrid TF-IDF, and hybrid plus row metadata re-derived from public projected text; basic/seed-only teencode; parent text for comment tasks; class weights; depth, split/leaf constraints, pruning, RF trees, feature/sample subsampling, and fixed-seed randomized search. Primary selection is mean **Macro F1** (the project protocol, especially important for minority positive sentiment); mean Accuracy breaks ties, then CV variance and a lower synthetic dose. Highest CV Accuracy candidate is recorded separately, not promoted by outer Validation. The final run fits only Train and scores the real Validation once per selected configuration. A context model gets a separately CV-selected non-context fallback if needed.

## 3. Output and trusted registry import

Each completed model/task writes `cv/<family>/<task>/` (plan, fold checkpoint and CV selection), `models/<family>/<task>/<run_id>/` (metadata, metrics, pipeline.joblib, Validation predictions with public pseudonymous IDs), `summary.csv` and `provisional_config_c.json`. Test metrics remain null. Do **not** commit joblib artifacts, predictions, or corpus into new Git changes. Bundle files are trusted executable serialization; only share with authorized teammates.

```python
!python -m ml.registry.v5 --bundle artifacts/v5_registry --predict "cho em hỏi đăng ký học phần"
!tar -czf /kaggle/working/ute-v5-c.tar.gz -C artifacts/v5_registry .
```

Download the private archive via Kaggle outputs. Extract into a separate local directory, then import from the repo:

```bash
python -m ml.registry.v5 --import-bundle /path/to/extracted/ute-v5-c
python -m ml.registry.v5 --predict "cho em hỏi đăng ký học phần"
python -m ml.registry.v5 --entity comment --parent-text "khi nào đăng ký học phần" --predict "tuần sau nha"
```

Use the exact same dependency versions locally as in Kaggle. The V5 registry checks manifest, immutable artifact digest, metadata, model identity, owner, and selected configuration. A valid C bundle gives 12/36 selected; A/B's artifacts are intentionally absent from Git and must be supplied by their owners. The old registry stays separate to avoid comparing V1 metrics with V5. Existing FastAPI corpus still uses the older snapshot; use the V5 Python inference core / CLI until the team migrates the API and Search corpus together.

### Owner A/B standard adapter results

A and B can run the existing public V5 CLI with their own parameters, CV first and one Validation run only for the CV-selected config. Then create a local JSON list of directories (one entry per selected pair):

```json
[
  {"cv_dir": "artifacts/public_v5/chosen_cv_run", "validation_dir": "artifacts/public_v5/chosen_val_run"}
]
```

Pack and import that owner's trusted outputs (the converter checks matching config/release, 3 CV folds, held-out predictions and reload metrics):

```bash
python -m ml.registry.v5 --pack-owner B --selected selected_b.json --bundle artifacts/owner_b_v5
python -m ml.registry.v5 --import-bundle artifacts/owner_b_v5
```

Do the same for A (use `--pack-owner A`). Owners must select configurations using grouped CV; the packer does not choose from competing runs. The bridge supports standard shared `SparseFeatures` adapters from `ml.training.public_v5`, not A's separate experimental FocusModel or private/internal V5 artifacts. Those need an explicit compatible owner export or retraining. Existing owner selection replacement requires `--replace-owner-selection`; immutable run collisions are rejected. Missing pairs remain unavailable, not mock.

No classification Test evaluation command is added. After all 36 have been verified and frozen by the team, use the agreed separate Test-only protocol, distinguish previous Train exposure, and report an untouched new cohort where available.

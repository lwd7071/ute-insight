# UTE Insight — FastAPI G1 (Owner B)

From repository root (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-data.txt -r backend/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

- Base URL: http://127.0.0.1:8000/api/v1
- Swagger: http://127.0.0.1:8000/docs
- OpenAPI snapshot: contracts/openapi.json. Generate it with `python -m backend.app.export_openapi`.
- CORS: localhost/127.0.0.1 ports 5173 and 3000.

## G1 scope
- GET /health: reads version from the loaded processed snapshot; no fake health if dataset cannot load.
- GET /posts: entity, q, split, limit, offset. Only Train/Validation; returns allowlisted fields, no raw CSV, and applies the project anonymizer plus conservative student-ID redaction. Natural-language personal names can still require manual review before public deployment. Keep the demo local.
- POST /search: word TF-IDF cosine over allowed Train/Validation text; fit vocabulary/IDF on Train only and transform the searchable corpus. Normalized query, mode, gold labels, topic of parent post, hide spam, answer boost (1.15), top-K unique threads. Score is not probability. Predicted label snapshot is not available in G1: empty results with explicit error, never substituted gold labels. Ranking weights are initial, not tuned or scored on held-out retrieval queries yet.
- POST /predict: delegates to the shared ModelRegistry and InferenceCore, serving only explicitly selected, verified local Validation artifacts. Compares model/task pairs or chooses best by Validation Macro-F1 among eligible selections. Optional `parent_text` enables context; declared fallback is exposed via `fallback_used` and `selected_run_id`. `include_explanation` returns model-specific NB/KNN explanation payloads with separate status. Other families may return no explanation. No training on request, no Test access, no fake results. Missing artifacts/context produce unavailable rows; invalid/mismatched or failed predictions produce errors. Only trusted local joblib artifacts are allowed. Restart the backend after changing local artifact selections.

Run tests from root:
```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m backend.app.export_openapi
```

The checked-in contract includes the additional PredictionItem properties; regenerate from FastAPI and run the API suite before accepting the G1 integration. No Test evaluation or team freeze is implied.


## B07 - Dataset and thread APIs

All endpoints below use the same read-only, anonymized processed corpus as G1.
They serve Train/Validation only; Test content, labels, IDs and examples remain
unavailable. Saved split-audit metadata provides only aggregate locked Test
counts; it is explicitly marked as saved evidence, not a new Test evaluation.

| Method/path (base /api/v1) | Purpose |
| --- | --- |
| GET /datasets | Available dataset version, visible record counts and split counts, test_locked |
| GET /datasets/{version}/stats | Visible split and gold-label counts, low-signal counts, group-overlap check, safe saved audit aggregates |
| GET /posts | Existing G1 response; optional post_id, topic, comment_role, sentiment, is_spam in addition to entity/split/q/limit/offset |
| GET /posts/{post_id} | Anonymized post detail and total associated comments |
| GET /posts/{post_id}/comments | Paginated comment details, q/comment_role/sentiment/is_spam filters |
| GET /comments/{comment_id} | Anonymized individual comment detail (for Dataset Explorer) |

List topic and comment_role filter the corresponding entity label; use
post_id to group a thread. Limit 1–200; offsets start at zero. Unknown or
held-out IDs return the same generic 404. No raw text, raw paths, user IDs
from source systems, or raw audit examples are returned. Detail responses
use safe text_display/text_basic/text_clean and allowlisted processed
metadata (including group IDs, dictionary/preprocess version and rule IDs).
Do not treat regex masking as proof that every personal name or identifying
context is removed; manual privacy review is required before public release.

Local verification:
    python -m backend.app.export_openapi
    python -m pytest tests/test_api_b07.py tests/test_api_g1.py -q

The API schema is generated from FastAPI. Frontend changes are not included;
Owner C can use the new endpoints without changing the existing G1 paths.

## B08–B12 — Search, registry, prediction and export

All endpoints use the same Validation-only registry. To enable predicted labels
locally from verified selected artifacts, run:

    python -m backend.app.search_labels --model logistic_regression
    python -m backend.app.search_labels --model svm
    python -m backend.app.search_labels
    python -m backend.app.export_openapi

Restart FastAPI after refreshing artifacts. Missing selections/snapshots yield
explicit unavailable, never gold fallback. No training or Test on request.

| Method/path (base /api/v1) | Purpose |
| --- | --- |
| GET /models | 36 model-task coverage, selected run IDs, registry issues |
| GET /models/{run_id} | Verified metadata and metrics |
| GET /experiments | Paginated runs, model/task/mode and selected_only filters |
| GET /evaluation | Validation metrics, model/task/run, selected_only |
| GET /evaluation/{run_id}/errors | Validation-only anonymized errors |
| GET /analytics | Gold/predicted label counts, dataset/run provenance |
| POST /predict/post, /predict/comment | Explicit entity adapters; optional parent text for comment |
| POST /predict/thread | Post with up to 100 comments, shared inference, per-entity outputs |
| POST /predict/batch | Up to 50 same-entity texts with partial failures |
| GET /exports/evaluation | Validation CSV or JSON; dataset version, model/task/run, metrics |

The existing G1 endpoints remain compatible. Health reports registry and index
readiness; score semantics remain probability_uncalibrated vs decision_score.
Use the shared API contract for UI; local fallback is not the same ranker.
B09 independent retrieval evaluation instructions: reports/retrieval/README.md.
B12: python -m backend.app.benchmark_b. The measured six-family request does
not imply all six families are available.

## Public V5 model APIs (Playground, Model Lab, Evaluation)

The V5 model endpoints are deliberately separate from the legacy corpus/search routes:

- `GET /api/v1/v5/models`: 36 model/task slots, verified provisional selections,
  exact release/split/CV pins and Validation/Train/CV metrics for each selected run.
- `POST /api/v1/v5/predict`: same request body as `POST /api/v1/predict`.
  Compare 1–6 algorithms for the selected entity; each successful row includes
  the exact effective run's Validation metrics (including a comment-only fallback).
  Missing/incompatible artifacts are unavailable/errors, never legacy or mock predictions.

Import **trusted** Kaggle outputs using the V5 bundle CLI from the repository root:

    python -m ml.registry.v5 --import-bundle /path/to/ute-v5-c

Restart the backend after import. A missing bundle shows 0/36, while the frontend
can still request all six families and see explicit unavailable rows.
The API never trains models or accesses Test. All selected models share the
public V5 release and real Train/Validation split, but may use different feature
sets, hyperparameters and fit-only synthetic doses. Accuracy/Macro F1 measure
the entire real Validation task, not whether the current unlabeled input is correct.
Latency measures preprocessing + prediction, excluding artifact load and explanation.

Run the frontend from `frontend` with `npm run dev`; open
`http://localhost:5173/playground`. Model Lab and Evaluation present V5 API metrics
first, with older snapshot views explicitly labeled legacy.

### Rebuild Owner B from Trí's frozen Public V5 report

After merging `feat/b-v5-logistic-svm`, the Git branch includes results and
frozen recipes, not executable model files. Refit only the selected recipes
and comment-only fallbacks, rerun the fixed CV and Validation, and import:

    python -m ml.training.v5_replay_b --output artifacts/v5_b_replay_20270101
    python -m ml.registry.v5 --import-bundle artifacts/v5_b_replay_20270101

The local replay has its own environment and run IDs. Look at reproduction.json
for the comparison with Trí's original metrics; never reuse the old artifact hash.
No Test or retuning is performed.

For a separate demo bundle that contains baseline A/C models, run the API
with `UTE_V5_BUNDLE_DIR=artifacts/v5_playground_demo`. The API and frontend
explicitly label baseline-demo runs and the demo profile. Do not import these
baseline selections into the official `artifacts/v5_registry`.

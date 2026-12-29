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

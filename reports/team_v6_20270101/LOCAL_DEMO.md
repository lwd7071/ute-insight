# Local V6 demo (all six classifiers)

The public repository includes the web app, aggregate V6 metrics and a redacted V6 dataset. Private pipelines and source texts remain local, because their vocabularies may contain original user content. A fresh public checkout defaults to the portable Public V5 registry and reports that version accurately. On the existing demo machine, point the public checkout at the verified private V6 training workspace.

Run these in separate terminals using the same Python environment used for V6 training (Python 3.12, matching scikit-learn version):

```powershell
$env:UTE_V6_SOURCE_ROOT = '<path to existing private ML workspace>'
$env:UTE_V6_WORKER_PORT = '8004'
python ml/inference/local_v6_worker.py
```

```powershell
$env:UTE_V6_SOURCE_ROOT = '<same private workspace>'
$env:UTE_V6_WORKER_URL = 'http://127.0.0.1:8004'
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Then start the frontend (`cd frontend; npm install; npm run dev -- --port 5173`). The catalog requires all 36 verified V6 pairs, and Dataset, Search, Analytics, Evaluation and Playground use their matching V6 real Train/Validation corpus. Test is locked. Private input paths/hashes and inference artifacts must be present; the adapter fails instead of mislabeling V5 as V6.

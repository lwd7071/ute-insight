"""Serve trusted local validation artifacts; never train in an API request."""
from pathlib import Path
import hashlib
import json
import math
import time
from uuid import uuid4

import joblib
import numpy as np
from ml.preprocessing.text import anonymize, features, normalize
from ml.training.config import registries
from .schemas import ApiError, PredictRequest, PredictionItem, PredictResponse

class PredictionService:
    def __init__(self, root: Path, dataset_version: str):
        self.root = root
        self.dataset_version = dataset_version
        self.tasks, self.models, _ = registries(root)
        self.cache = {}

    def candidates(self, model_id, task_id):
        folder = self.root / "artifacts/models" / model_id / task_id
        runs = []
        if not folder.is_dir():
            return runs
        for path in folder.glob("*/metadata.json"):
            try:
                m = json.loads(path.read_text(encoding="utf-8"))
                val = m["metrics"]["validation"]["macro_f1"]
                if (
                    m["run_id"] == path.parent.name and m["model_id"] == model_id and
                    m["task_id"] == task_id and m["dataset_version"] == self.dataset_version and
                    m["mode"] == "validation" and m["status"] == "completed" and
                    m["artifact_path"] == "pipeline.joblib" and
                    (path.parent / "pipeline.joblib").is_file() and
                    isinstance(val, (int, float)) and math.isfinite(val)
                ):
                    runs.append((float(val), m, path.parent / "pipeline.joblib"))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(runs, key=lambda run: (-run[0], run[1]["run_id"]))

    def load(self, meta, path):
        # Ignore symlinks escaping the locally generated artifact directory.
        if not path.resolve().is_relative_to((self.root / "artifacts/models").resolve()):
            raise ValueError("Invalid artifact location")
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if checksum != meta["artifact_sha256"]:
            raise ValueError("Artifact checksum mismatch")
        key = (str(path.resolve()), checksum)
        if key not in self.cache:
            # Local artifacts must originate from the trusted project training runner.
            bundle = joblib.load(path)
            if bundle["model_id"] != meta["model_id"] or bundle["task_id"] != meta["task_id"]:
                raise ValueError("Artifact identity mismatch")
            if bundle["score_type"] != self.models[meta["model_id"]]["score_type"]:
                raise ValueError("Score type mismatch")
            self.cache[key] = bundle
        return self.cache[key]

    @staticmethod
    def _row(text, dictionary, enabled):
        basic = anonymize(text)
        clean, rules = normalize(text, dictionary, enabled)
        return {"text_basic": basic, "text_clean": clean, **features(text, clean, rules)}

    def infer(self, req, model_id, task_id, candidate):
        if candidate is None:
            return PredictionItem(model_id=model_id, task_id=task_id, status="unavailable"), ApiError(
                code="artifact_unavailable", message="No completed local validation artifact.",
                model_id=model_id, task_id=task_id)
        _, meta, path = candidate
        base = dict(model_id=model_id, task_id=task_id, run_id=meta["run_id"],
                    model_version=meta.get("model_version"))
        if meta.get("context_required") and not req.parent_text:
            return PredictionItem(**base, status="unavailable"), ApiError(
                code="context_required", message="This model requires parent text.", model_id=model_id, task_id=task_id)
        start = time.perf_counter()
        try:
            b = self.load(meta, path)
            row = self._row(req.text, b["dictionary"], bool(meta["teencode_enabled"]))
            context = bool(meta.get("context_required"))
            if context:
                parent = self._row(req.parent_text, b["dictionary"], bool(meta["teencode_enabled"]))
                row.update(post_text_basic=parent["text_basic"], post_text_clean=parent["text_clean"])
            x = b["features"].transform([row])
            model = b["estimator"]
            label = str(model.predict(x)[0])
            if label not in self.tasks[task_id]["labels"]:
                raise ValueError("Invalid predicted label")
            classes = [str(c) for c in model.classes_]
            score_type = b["score_type"]
            if score_type == "probability_uncalibrated":
                score = float(model.predict_proba(x)[0, classes.index(label)])
            elif score_type == "decision_score":
                margin = np.asarray(model.decision_function(x))
                if len(classes) == 2 and margin.size == 1:
                    score = float(margin.reshape(-1)[0]) * (1 if label == classes[1] else -1)
                else:
                    score = float(margin[0, classes.index(label)])
            else:
                raise ValueError("Unsupported score type")
            if not math.isfinite(score):
                raise ValueError("Non-finite model score")
            return PredictionItem(**base, label=label, score_type=score_type, score_value=score,
                                  latency_ms=round((time.perf_counter() - start) * 1000, 3),
                                  context_used=context, status="ok"), None
        except Exception:
            # Never return raw request text, stack traces or local paths to the client.
            return PredictionItem(**base, status="error"), ApiError(
                code="inference_failed", message="Artifact failed validation or inference.",
                model_id=model_id, task_id=task_id)

    def predict(self, req: PredictRequest):
        out = PredictResponse(request_id=uuid4().hex, entity_type=req.entity_type, predictions=[])
        model_ids = list(dict.fromkeys(req.model_ids))
        for task_id in dict.fromkeys(req.task_ids):
            if self.tasks[task_id]["entity"] != req.entity_type:
                for model_id in model_ids:
                    out.predictions.append(PredictionItem(model_id=model_id, task_id=task_id, status="error"))
                    out.errors.append(ApiError(code="entity_task_mismatch", message="Task does not apply to entity.",
                                               model_id=model_id, task_id=task_id))
                continue
            pairs = [(mid, next(iter(self.candidates(mid, task_id)), None)) for mid in model_ids]
            if req.selection == "best":
                qualified = [(mid, candidate) for mid, candidate in pairs if candidate is not None]
                pairs = sorted(qualified, key=lambda p: (-p[1][0], p[0]))[:1] if qualified else pairs[:1]
            for model_id, candidate in pairs:
                item, error = self.infer(req, model_id, task_id, candidate)
                out.predictions.append(item)
                if error:
                    out.errors.append(error)
        if req.include_explanation:
            out.errors.append(ApiError(code="explanation_unavailable", message="G1 only exposes predictions and scores."))
        return out

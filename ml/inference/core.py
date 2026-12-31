"""Predict using fitted, trusted pipelines; no training or dataset access."""
from __future__ import annotations

from collections import Counter, defaultdict
from threading import RLock
from time import perf_counter
from uuid import uuid4
import math

from ml.preprocessing.text import anonymize, features, normalize
from ml.registry import ModelRegistry, RegistryError
from ml.training.runner import evaluate_scores
from .explain import SUPPORTED, explain_prediction

MAX_TEXT_CHARS = 20_000
MAX_THREAD_COMMENTS = 100
MAX_THREAD_CHARS = 200_000


class InferenceError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code

    def as_error(self):
        return {"code": self.code, "message": str(self)}


def validate_text(text):
    if not isinstance(text, str):
        raise InferenceError("invalid_text", "Text must be a string")
    if len(text) > MAX_TEXT_CHARS:
        raise InferenceError("text_too_long", f"Text exceeds {MAX_TEXT_CHARS} characters")
    if not anonymize(text):
        raise InferenceError("empty_text", "Text cannot be empty")
    return text


def prepare_row(text, bundle, *, post_text=None):
    """Training parity: row-local metadata from original raw input, masked text blocks."""
    tr = bundle["features"]
    dictionary = bundle["dictionary"]
    from ml.preprocessing.public_v5_a import VERSION, public_text
    if bundle.get("dataset_version") == VERSION:
        # Public V5 models must receive the same projection as their Train input.
        text = public_text(text)[0]
        if post_text is not None:
            post_text = public_text(post_text)[0]
    text_basic = anonymize(text)
    text_clean, rules = normalize(text, dictionary, enabled=tr.variant == "teencode")
    row = {"text_basic": text_basic, "text_clean": text_clean, **features(text, text_clean, rules)}
    if tr.context:
        if post_text is None:
            raise InferenceError("context_required", "This model requires post text")
        row["post_text_basic"] = anonymize(post_text)
        row["post_text_clean"] = normalize(post_text, dictionary, enabled=tr.variant == "teencode")[0]
    return row


def predict_rows(bundle, texts, post_texts=None):
    """Batch transformation used by provider and the held-out parity audit."""
    texts = list(texts)
    posts = [None] * len(texts) if post_texts is None else list(post_texts)
    if not texts or len(posts) != len(texts):
        raise InferenceError("invalid_batch", "Text/context batch lengths differ or are empty")
    for text, post in zip(texts, posts):
        validate_text(text)
        if post is not None:
            validate_text(post)
    rows = [prepare_row(t, bundle, post_text=p) for t, p in zip(texts, posts)]
    matrix = bundle["features"].transform(rows)
    estimator = bundle["estimator"]
    labels = estimator.predict(matrix)
    scores, _ = evaluate_scores(estimator, matrix, labels, bundle["score_type"])
    results = []
    for label, value in zip(labels, scores):
        label = str(label)
        if label not in bundle["labels"] or (value is not None and not math.isfinite(value)):
            raise InferenceError("invalid_prediction", "Estimator returned an invalid output")
        if bundle["score_type"] == "probability_uncalibrated" and (value is None or not 0 <= value <= 1):
            raise InferenceError("invalid_prediction", "Estimator returned an invalid probability score")
        results.append({"label": label, "score_value": value})
    return results


def agreement(predictions):
    groups = defaultdict(list)
    for p in predictions:
        if p["status"] == "ok":
            groups[p["task_id"]].append(p)
    tasks = dict.fromkeys(p["task_id"] for p in predictions)
    result = {}
    for task in tasks:
        votes = groups[task]
        counts = Counter(p["label"] for p in votes)
        maximum = max(counts.values(), default=0)
        modes = sorted(label for label, count in counts.items() if count == maximum)
        result[task] = {"successful_models": len(votes), "mode_labels": modes, "agreement_ratio": maximum / len(votes) if votes else None, "distinct_labels": len(counts), "groups": {label: [p["model_id"] for p in votes if p["label"] == label] for label in sorted(counts)}, "tie": len(modes) > 1}
    return result


class InferenceCore:
    def __init__(self, registry=None):
        self.registry = registry if registry is not None else ModelRegistry()
        self._cache = {}
        self._lock = RLock()

    def clear_cache(self):
        with self._lock:
            self._cache.clear()

    def _bundle(self, run_id):
        with self._lock:
            if run_id not in self._cache:
                self._cache[run_id] = self.registry.load_pipeline(run_id)
            return self._cache[run_id]

    def _choices(self, entity, model_ids, task_ids, selection):
        if selection not in ("compare", "best_per_task"):
            raise InferenceError("invalid_selection", "Selection must be compare or best_per_task")
        models = list(self.registry.models) if model_ids is None else model_ids
        available_tasks = [t for t, spec in self.registry.tasks.items() if spec["entity"] == entity]
        tasks = available_tasks if task_ids is None else task_ids
        for values, allowed, code in ((models, self.registry.models, "invalid_model"), (tasks, available_tasks, "invalid_task")):
            if not isinstance(values, (list, tuple)) or not values or any(not isinstance(x, str) or x not in allowed for x in values) or len(values) != len(set(values)):
                raise InferenceError(code, "Unknown, duplicate or empty model/task selection")
        return list(models), list(tasks)

    def _effective(self, model, task, has_context):
        primary = self.registry.selected(model, task)
        if primary is None:
            return None, None, "model_unavailable"
        if primary["context_required"] and not has_context:
            fb = primary.get("fallback_run_id")
            if fb:
                return self.registry.metadata(fb), primary, None
            return None, primary, "context_required"
        return primary, primary, None

    @staticmethod
    def _error_prediction(model, task, code, primary=None):
        return {"model_id": model, "task_id": task, "run_id": primary["run_id"] if primary else None, "model_version": primary["model_version"] if primary else None, "label": None, "score_type": primary["score_type"] if primary else "not_available", "score_value": None, "latency_ms": None, "context_used": False, "fallback_used": False, "status": code}

    def _predict(self, model, task, text, post_text, effective, primary, error, include_explanation):
        if error:
            return self._error_prediction(model, task, error, primary)
        try:
            bundle = self._bundle(effective["run_id"])
            start = perf_counter()
            value = predict_rows(bundle, [text], [post_text])[0]
            elapsed = (perf_counter() - start) * 1000
            result = {"model_id": model, "task_id": task, "run_id": effective["run_id"], "model_version": effective["model_version"], **value, "score_type": effective["score_type"], "latency_ms": elapsed, "context_used": effective["context_required"], "fallback_used": effective["run_id"] != primary["run_id"], "selected_run_id": primary["run_id"], "selection_status": "provisional", "status": "ok"}
            if include_explanation:
                result.update(explanation=None, explanation_status="not_available")
                if model in SUPPORTED:
                    # Explanation failures must never discard an otherwise valid prediction.
                    try:
                        explanation_start = perf_counter()
                        matrix = bundle["features"].transform([prepare_row(text, bundle, post_text=post_text)])
                        result["explanation"] = explain_prediction(bundle, matrix, value["label"])
                        result["explanation_status"] = "ok"
                        result["explanation_latency_ms"] = (perf_counter() - explanation_start) * 1000
                    except Exception:
                        result["explanation_status"] = "explanation_failed"
            return result
        except (RegistryError, InferenceError) as exc:
            return self._error_prediction(model, task, exc.code, effective)
        except Exception:
            return self._error_prediction(model, task, "prediction_failed", effective)

    def _entity(self, entity, text, *, post_text=None, model_ids=None, task_ids=None, selection="compare", include_explanation=False):
        validate_text(text)
        if post_text is not None:
            validate_text(post_text)
        if type(include_explanation) is not bool:
            raise InferenceError("invalid_explanation", "include_explanation must be boolean")
        models, tasks = self._choices(entity, model_ids, task_ids, selection)
        predictions = []
        if selection == "compare":
            for model in models:
                for task in tasks:
                    resolved = self._effective(model, task, post_text is not None)
                    predictions.append(self._predict(model, task, text, post_text, *resolved, include_explanation))
        else:
            for task in tasks:
                resolved = [(model, *self._effective(model, task, post_text is not None)) for model in models]
                viable = [x for x in resolved if x[3] is None]
                if viable:
                    # Rank actual runnable artifacts, including declared fallback, by Validation only.
                    model, effective, primary, error = min(viable, key=lambda x: (-x[1]["metrics"]["validation"]["macro_f1"], x[0], x[1]["run_id"]))
                    predictions.append(self._predict(model, task, text, post_text, effective, primary, error, include_explanation))
                else:
                    # No fabricated model winner. Preserve each unavailable candidate as an error.
                    predictions.extend(self._error_prediction(model, task, error, primary) for model, _, primary, error in resolved)
        errors = [{"code": p["status"], "message": "Prediction unavailable for the requested model/task", "model_id": p["model_id"], "task_id": p["task_id"]} for p in predictions if p["status"] != "ok"]
        return {"request_id": uuid4().hex, "entity_type": entity, "selection": selection, "stage": "validation_only", "source": "actual_local_artifact", "predictions": predictions, "agreement_by_task": agreement(predictions), "errors": errors}

    def predict_post(self, text, *, model_ids=None, task_ids=None, selection="compare", include_explanation=False):
        return self._entity("post", text, model_ids=model_ids, task_ids=task_ids, selection=selection, include_explanation=include_explanation)

    def predict_comment(self, text, *, post_text=None, model_ids=None, task_ids=None, selection="compare", include_explanation=False):
        return self._entity("comment", text, post_text=post_text, model_ids=model_ids, task_ids=task_ids, selection=selection, include_explanation=include_explanation)

    def predict_thread(self, post_text, comments, *, model_ids=None, selection="compare", include_explanation=False):
        validate_text(post_text)
        if not isinstance(comments, (list, tuple)) or len(comments) > MAX_THREAD_COMMENTS:
            raise InferenceError("invalid_thread", f"Thread supports up to {MAX_THREAD_COMMENTS} comments")
        for comment in comments:
            validate_text(comment)
        if len(post_text) + sum(map(len, comments)) > MAX_THREAD_CHARS:
            raise InferenceError("thread_too_long", "Thread exceeds total character limit")
        options = {"model_ids": model_ids, "selection": selection, "include_explanation": include_explanation}
        post = self.predict_post(post_text, **options)
        output = [self.predict_comment(comment, post_text=post_text, **options) for comment in comments]
        return {"request_id": uuid4().hex, "entity_type": "thread", "stage": "validation_only", "post": post, "comments": output, "errors": [{**e, "entity_type": "post"} for e in post["errors"]] + [{**e, "entity_type": "comment", "comment_index": i} for i, c in enumerate(output) for e in c["errors"]]}

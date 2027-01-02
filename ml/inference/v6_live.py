"""Local V6 inference. Launch from the project root with python -m ml.inference.v6_live."""

import argparse
import logging
from threading import RLock
from time import perf_counter

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import Field
from threadpoolctl import threadpool_limits

from backend.app.schemas import ModelId, PredictRequest, RequestModel
from ml.inference.core import prepare_row, validate_text
from ml.inference.v6_live_catalog import checked_catalog
from ml.inference.v6_live_features import Encoders
from ml.inference.v6_release_check import (
    PIN,
    SPECS,
    evidence,
    load_recipes,
    predict_rows,
    sem,
)


class TopicRequest(RequestModel):
    model_id: ModelId
    query: str = Field(min_length=1, max_length=20000)
    texts: list[str] = Field(default_factory=list, max_length=200)


def classify(recipe, rows, text, parent):
    if recipe.context and not parent:
        raise ValueError("context_required")
    pipe = recipe.objects.get("pipeline.joblib")
    if pipe is not None:
        return dict(
            **predict_rows(pipe, [text], [parent])[0], score_type=pipe["score_type"]
        )
    pred = recipe.predict(rows, [text], [parent] if parent else None)
    assert len(pred) == 1 and str(pred[0]) in SPECS[recipe.task]["labels"]
    return dict(label=str(pred[0]), score_type="not_available", score_value=None)


def profiles(rec, texts, enc):
    pipe = rec.objects.get("pipeline.joblib")
    if pipe is not None:
        estimator = pipe["estimator"]
        X = pipe["features"].transform([prepare_row(text, pipe) for text in texts])
    else:
        assert rec.source == "v6sem"
        reader, clf = rec.objects["bundle.joblib"]
        (estimator,) = clf.models
        fn = evidence if rec.mode.startswith("class") else sem
        X = fn(reader.transform(enc.rows(texts, topic_only=True)), rec.model, rec.mode)
    scores = np.asarray(
        estimator.predict_proba(X)
        if hasattr(estimator, "predict_proba")
        else estimator.decision_function(X),
        dtype=float,
    )
    low = scores.min(axis=1, keepdims=True)
    span = scores.max(axis=1, keepdims=True) - low
    weights = np.divide(
        scores - low, span, out=np.full(scores.shape, 0.5), where=span > 0
    )
    assert np.isfinite(weights).all() and set(estimator.classes_) == set(
        SPECS["post_topic"]["labels"]
    )
    return [
        dict(zip(map(str, estimator.classes_), map(float, row), strict=True))
        for row in weights
    ]


def create():
    app = FastAPI(
        title="UTE Insight V6 retained · local only", docs_url=None, redoc_url=None
    )
    lock = RLock()
    recipes = load_recipes()
    catalog_data = checked_catalog(recipes)
    perf = {
        v["task_id"] + "/" + v["model_id"]: v["selected"] for v in catalog_data["items"]
    }
    encoder = Encoders()
    print("READY", PIN, flush=True)

    @app.get("/models")
    def models():
        return catalog_data

    @app.post("/predict")
    def predict(payload: PredictRequest):
        body = payload.model_dump()
        text = body.get("text")
        entity = body.get("entity_type")
        parent = (
            (body.get("parent_text") or "").strip() or None
            if entity == "comment"
            else None
        )
        try:
            validate_text(text)
            if parent:
                validate_text(parent)
            keys = [t + "/" + m for t in body["task_ids"] for m in body["model_ids"]]
            if (
                payload.implementation != "optimized"
                or payload.selection != "compare"
                or len(set(keys)) != len(keys)
                or not all(k in recipes for k in keys)
            ):
                raise ValueError()
        except (TypeError, KeyError, ValueError):
            raise HTTPException(422, "Invalid request") from None
        result = dict(predictions=[], errors=[])
        with lock:
            rows = None
            for key in keys:
                rec = recipes[key]
                run = perf[key]
                p = dict(
                    model_id=rec.model,
                    task_id=rec.task,
                    validation=run,
                    run_id=run["run_id"],
                    selected_run_id=run["run_id"],
                    selection_status="provisional",
                    fallback_used=False,
                    score_type="not_available",
                    model_version=run["model_version"],
                )
                try:
                    if SPECS[rec.task]["entity"] != entity:
                        raise ValueError("entity_task_mismatch")
                    start = perf_counter()
                    if rows is None and "pipeline.joblib" not in rec.objects:
                        rows = encoder.rows(
                            [text], [parent] if entity == "comment" else None
                        )
                    pred = classify(rec, rows, text, parent)
                    p.update(
                        pred,
                        status="ok",
                        latency_ms=(perf_counter() - start) * 1000,
                        context_used=bool(rec.context),
                        explanation_status="not_available"
                        if body.get("include_explanation")
                        else None,
                    )
                except Exception as exc:
                    code = (
                        str(exc)
                        if str(exc) in ("context_required", "entity_task_mismatch")
                        else "inference_failed"
                    )
                    if code == "inference_failed":
                        logging.error("Failed inference %s %s", key, type(exc).__name__)
                    p.update(
                        status="unavailable" if code == "context_required" else "error"
                    )
                    msg = (
                        "Cần nội dung bài viết gốc."
                        if code == "context_required"
                        else "Không thể dự đoán cho dữ liệu này."
                    )
                    result["errors"].append(
                        dict(
                            model_id=rec.model, task_id=rec.task, code=code, message=msg
                        )
                    )
                result["predictions"].append(p)
        return result

    @app.post("/topic-affinity")
    def topic(payload: TopicRequest):
        body = payload.model_dump()
        key = "post_topic/" + body["model_id"]
        texts = [body["query"], *body.get("texts", [])]
        if (
            key not in recipes
            or len(texts) > 201
            or any(not isinstance(s, str) or len(s) > 20000 for s in texts)
        ):
            raise HTTPException(422, "Invalid topic request")
        with lock:
            ps = profiles(recipes[key], texts, encoder)
        return dict(
            affinity=ps[0],
            profiles=ps[1:],
            model_version=perf[key]["model_version"],
            run_id=perf[key]["run_id"],
        )

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8014)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose an unprivileged worker port")
    with threadpool_limits(limits=1):
        uvicorn.run(create(), host="127.0.0.1", port=args.port, access_log=False)

"""Public V5 model endpoints, isolated from the legacy corpus and search."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ml.registry import ModelRegistry
from ml.registry.registry import finite_metric
from .prediction import PredictionService
from .schemas import ModelId, TaskId, PredictRequest, PredictResponse, PredictionItem


class RunPerformance(BaseModel):
    run_id: str
    model_version: str | None = None
    feature_id: str
    context_required: bool
    accuracy: float | None = None
    macro_f1: float | None = None
    weighted_f1: float | None = None
    cv_macro_f1: float | None = None
    cv_accuracy: float | None = None
    evaluation_count: int | None = None
    train_count: int | None = None
    synthetic_percent: int | None = None


def performance(metadata):
    val = metadata["metrics"]["validation"]
    cv = metadata.get("selection_cv", {})
    return RunPerformance(
        run_id=metadata["run_id"], model_version=metadata.get("model_version"), feature_id=metadata["feature_id"],
        context_required=metadata["context_required"],
        **{key: val[key] for key in ("accuracy", "macro_f1", "weighted_f1")
           if finite_metric(val.get(key))},
        **{key: cv[key] for key in ("cv_macro_f1", "cv_accuracy")
           if finite_metric(cv.get(key))},
        **{key: val[key] for key in ("evaluation_count", "train_count")
           if type(val.get(key)) is int and val[key] >= 0},
        synthetic_percent=metadata.get("synthetic_percent"),
    )


class CoverageRow(BaseModel):
    model_id: ModelId
    task_id: TaskId
    owner: str
    status: Literal["provisional", "unselected", "missing"]
    selected: RunPerformance | None = None
    fallback: RunPerformance | None = None


class V5ModelsResponse(BaseModel):
    dataset_version: str
    release_sha256: str
    registry_profile: Literal["provisional", "demo_baseline"] = "provisional"
    split_version: str
    cv_version: str
    test_locked: Literal[True] = True
    selected_count: int
    items: list[CoverageRow]


class V5PredictionItem(PredictionItem):
    validation: RunPerformance | None = None


class V5PredictResponse(PredictResponse):
    release_sha256: str
    registry_profile: Literal["provisional", "demo_baseline"] = "provisional"
    split_version: str
    cv_version: str
    test_locked: Literal[True] = True
    predictions: list[V5PredictionItem] = Field(default_factory=list)


def identity(registry):
    p = registry.public_provenance
    profile = "demo_baseline" if any(m["model_version"].startswith("public-v5-baseline-demo") for m in registry.list_runs() if m.get("model_version")) else "provisional"
    return dict(dataset_version=p["dataset_version"], release_sha256=p["dataset_release_sha256"], registry_profile=profile,
                split_version=p["split_version"], cv_version=p["cv_version"])


def create_router(root: Path, bundle_dir: Path | None = None):
    router = APIRouter(prefix="/api/v1/v5", tags=["Public V5 models"])

    @lru_cache(maxsize=1)
    def service():
        try:
            r = ModelRegistry(root, dataset="public-v5", bundle_dir=bundle_dir)
            return PredictionService(root, r.protocol["dataset_version"], registry=r)
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(503, "Public V5 registry unavailable.")

    @router.get("/models", response_model=V5ModelsResponse)
    def models():
        r = service().registry
        rows = []
        for row in r.coverage():
            selected = r.selected(row["model_id"], row["task_id"])
            fallback = r.metadata(selected["fallback_run_id"]) if selected and selected["fallback_run_id"] else None
            rows.append(CoverageRow(**row, selected=performance(selected) if selected else None,
                                    fallback=performance(fallback) if fallback else None))
        return V5ModelsResponse(**identity(r), selected_count=sum(row.selected is not None for row in rows), items=rows)

    @router.post("/predict", response_model=V5PredictResponse)
    def predict(body: PredictRequest):
        s = service()
        result = s.predict_payload(body)
        # Every metric belongs to the effective run, including context fallbacks.
        for item in result["predictions"]:
            if item["status"] == "ok":
                item["validation"] = performance(s.registry.metadata(item["run_id"]))
        return V5PredictResponse(**{**result, **identity(s.registry)})

    return router

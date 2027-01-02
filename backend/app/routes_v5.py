"""Public V5 model endpoints, isolated from the legacy corpus and search."""
from functools import lru_cache
from uuid import uuid4
import httpx
from urllib.parse import urlparse
from ml.inference.core import agreement
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ml.registry import ModelRegistry
from ml.registry.registry import finite_metric
from .prediction import PredictionService
from .schemas import ModelId, TaskId, PredictRequest, PredictResponse, PredictionItem, Implementation
from .paired_inference import PairedInference


class RunPerformance(BaseModel):
    run_id: str
    model_version: str | None = None
    dataset_version: str | None = None
    macro_precision: float | None = None
    macro_recall: float | None = None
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
    labels: list[str] | None = None
    per_class: dict[str, dict[str, float | int]] | None = None
    confusion_matrix: list[list[int]] | None = None


def performance(metadata):
    val = metadata["metrics"]["validation"]
    cv = metadata.get("selection_cv", {})
    return RunPerformance(
        run_id=metadata["run_id"], model_version=metadata.get("model_version"), feature_id=metadata["feature_id"],
        context_required=metadata["context_required"], dataset_version=metadata.get("dataset_version"),
        **{key: val[key] for key in ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall")
           if finite_metric(val.get(key))},
        **{key: cv[key] for key in ("cv_macro_f1", "cv_accuracy")
           if finite_metric(cv.get(key))},
        **{key: val[key] for key in ("evaluation_count", "train_count")
           if type(val.get(key)) is int and val[key] >= 0},
        synthetic_percent=metadata.get("synthetic_percent"),
        labels=val.get("labels"), per_class=val.get("per_class"), confusion_matrix=val.get("confusion_matrix"),
    )


class CoverageRow(BaseModel):
    model_id: ModelId
    task_id: TaskId
    owner: str
    status: Literal["provisional", "unselected", "missing"]
    selected: RunPerformance | None = None
    fallback: RunPerformance | None = None


class V5ModelsResponse(BaseModel):
    implementation: Implementation = "optimized"
    roster_sha256: str | None = None
    dataset_version: str
    release_sha256: str
    registry_profile: Literal["provisional", "demo_baseline", "v6_local", "v6_paired"] = "provisional"
    split_version: str
    cv_version: str
    test_locked: Literal[True] = True
    selected_count: int
    items: list[CoverageRow]


class V5PredictionItem(PredictionItem):
    validation: RunPerformance | None = None


class V5PredictResponse(PredictResponse):
    release_sha256: str
    registry_profile: Literal["provisional", "demo_baseline", "v6_local", "v6_paired"] = "provisional"
    split_version: str
    cv_version: str
    test_locked: Literal[True] = True
    predictions: list[V5PredictionItem] = Field(default_factory=list)


def identity(registry):
    p = registry.public_provenance
    profile = "demo_baseline" if any(m["model_version"].startswith("public-v5-baseline-demo") for m in registry.list_runs() if m.get("model_version")) else "provisional"
    return dict(dataset_version=p["dataset_version"], release_sha256=p["dataset_release_sha256"], registry_profile=profile,
                split_version=p["split_version"], cv_version=p["cv_version"])


def v6_client(worker_url):
    if worker_url:
        url = urlparse(worker_url)
        if url.scheme != "http" or url.hostname != "127.0.0.1" or url.username or url.password or url.path not in ("", "/") or url.query or url.fragment or not url.port:
            raise ValueError("V6 worker must be an explicit loopback HTTP port")
        worker_url = worker_url.rstrip("/")

    def local_v6(path, body=None):
        try:
            with httpx.Client(timeout=90, trust_env=False) as client:
                response = client.get(worker_url+path) if body is None else client.post(worker_url+path,json=body)
                response.raise_for_status()
                return response.json()
        except (httpx.HTTPError, ValueError):
            raise HTTPException(503,"Local V6 worker unavailable.")

    def verified_catalog():
        from ml.inference.v6_live_catalog import catalog
        data = local_v6("/models")
        if data != catalog():
            raise HTTPException(503, "Unexpected V6 worker roster or metrics.")
        return data.copy()

    return local_v6, verified_catalog


def create_router(root: Path, bundle_dir: Path | None = None, *, worker_url: str | None = None, paired: PairedInference | None = None):
    paired = paired or PairedInference(root, None)
    local_v6, verified_catalog = v6_client(worker_url)
    router = APIRouter(prefix="/api/v1/v5", tags=["V6 models" if worker_url else "Public V5 models"])

    @lru_cache(maxsize=1)
    def service():
        try:
            r = ModelRegistry(root, dataset="public-v5", bundle_dir=bundle_dir)
            return PredictionService(root, r.protocol["dataset_version"], registry=r)
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(503, "Public V5 registry unavailable.")

    @router.get("/models", response_model=V5ModelsResponse)
    def models(implementation: Implementation = "optimized"):
        if implementation != "optimized":
            return V5ModelsResponse(**paired.catalog(implementation))
        if worker_url:
            catalog=verified_catalog()
            rows=[CoverageRow(**row) for row in catalog.pop("items")]
            if len(rows)!=36 or any(row.selected is None or row.selected.dataset_version!=catalog["dataset_version"] for row in rows):
                raise HTTPException(503,"Incomplete V6 registry.")
            return V5ModelsResponse(**catalog, selected_count=len(rows),items=rows)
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
        if body.implementation != "optimized":
            if body.selection != "compare" or len(set(body.task_ids)) != len(body.task_ids) or len(set(body.model_ids)) != len(body.model_ids):
                raise HTTPException(422, "Use compare with unique models and tasks for paired V6 inference.")
            return V5PredictResponse(**paired.predict_payload(body))
        if worker_url:
            if body.selection!="compare":
                raise HTTPException(422,"Use compare for this local V6 demo.")
            catalog=verified_catalog(); catalog.pop("items")
            result=local_v6("/predict",body.model_dump(mode="json", exclude={"implementation"}))
            from ml.inference.v6_live_catalog import verify_runs
            try:
                verify_runs(result, body)
            except (KeyError, TypeError, ValueError):
                raise HTTPException(503, "Unexpected V6 prediction batch.") from None
            result.update(request_id=uuid4().hex,entity_type=body.entity_type,agreement_by_task=agreement(result["predictions"]))
            return V5PredictResponse(**{**result,**catalog})
        s = service()
        result = s.predict_payload(body)
        # Every metric belongs to the effective run, including context fallbacks.
        for item in result["predictions"]:
            if item["status"] == "ok":
                item["validation"] = performance(s.registry.metadata(item["run_id"]))
        return V5PredictResponse(**{**result, **identity(s.registry)})

    return router

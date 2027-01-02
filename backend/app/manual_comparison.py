"""Serve only aggregate results of the matched library/scratch Validation experiment."""
import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field, ValidationError, model_validator

from .schemas import ModelId, TaskId


class ClassMetric(BaseModel):
    label: str
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    support: int = Field(ge=0)


class ComparisonRow(BaseModel):
    task: TaskId
    model: ModelId
    implementation: Literal["library", "manual"]
    macro_f1: float = Field(ge=0, le=1)
    accuracy: float = Field(ge=0, le=1)
    precision_macro: float = Field(ge=0, le=1)
    recall_macro: float = Field(ge=0, le=1)
    fit_seconds: float = Field(ge=0, allow_inf_nan=False)
    predict_seconds: float = Field(ge=0, allow_inf_nan=False)
    train_count: int = Field(gt=0)
    validation_count: int = Field(gt=0)
    feature_count: int | None = Field(default=None, gt=0)
    pair_label_agreement: float | None = Field(default=None, ge=0, le=1)
    labels: list[str]
    confusion_matrix: list[list[int]]
    per_class: list[ClassMetric] = Field(default_factory=list)
    config: dict[str, str | float | int | bool | None | list[str | float | int | bool | None]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def matrix_matches_cohort(self):
        count = len(self.labels)
        if (not count or len(set(self.labels)) != count
                or len(self.confusion_matrix) != count
                or any(len(row) != count or any(value < 0 for value in row)
                       for row in self.confusion_matrix)
                or sum(map(sum, self.confusion_matrix)) != self.validation_count):
            raise ValueError("Invalid Validation confusion matrix")
        return self


class ComparisonResponse(BaseModel):
    status: Literal["ready", "unavailable"] = "unavailable"
    version: str | None = None
    protocol_summary: str | None = None
    protocol_feature: str | None = None
    split: Literal["validation"] = "validation"
    test_locked: Literal[True] = True
    rows: list[ComparisonRow] = Field(default_factory=list)


def load_comparison(root: Path) -> ComparisonResponse:
    path = root / "reports" / "team_v6_manual" / "results.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = [ComparisonRow.model_validate(row) for row in data["rows"]]
        pairs = {(row.model, row.task, row.implementation) for row in rows}
        if len(rows) != 72 or len(pairs) != 72:
            return ComparisonResponse()
        # Cohort matching is checked per model-task pair, not by comparing global counts.
        indexed = {(r.model, r.task, r.implementation): r for r in rows}
        for row in rows:
            peer = indexed[(row.model, row.task, "manual" if row.implementation == "library" else "library")]
            if (row.train_count, row.validation_count, row.labels) != (peer.train_count, peer.validation_count, peer.labels):
                return ComparisonResponse()
        protocol = data.get("protocol", {})
        summary = protocol if isinstance(protocol, str) else protocol.get("summary")
        return ComparisonResponse(status="ready", version=data["version"],
                                  protocol_summary=summary, protocol_feature=protocol.get('feature') if isinstance(protocol, dict) else None, rows=rows)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ValidationError):
        return ComparisonResponse()


def create_router(root: Path) -> APIRouter:
    router = APIRouter()

    @router.get("/api/v1/evaluation/manual-comparison", response_model=ComparisonResponse)
    def manual_comparison():
        return load_comparison(root)

    return router

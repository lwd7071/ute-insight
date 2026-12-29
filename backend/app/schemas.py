"""The G1 request/response contract (see frontend/lib/apiClient.ts)."""
from typing import Any, Literal
from pydantic import BaseModel, Field, ConfigDict

Entity = Literal["post", "comment"]
ModelId = Literal["naive_bayes", "knn", "logistic_regression", "svm", "decision_tree", "random_forest"]
TaskId = Literal["post_topic", "post_sentiment", "post_spam", "comment_role", "comment_sentiment", "comment_spam"]
Topic = Literal["academic_affairs", "study", "buying_selling", "daily_life", "events", "other"]
ScoreType = Literal["probability_uncalibrated", "decision_score", "not_available"]

class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class ValidationIssue(BaseModel):
    loc: list[str | int]
    type: str

class ValidationErrorResponse(BaseModel):
    code: Literal["invalid_request"] = "invalid_request"
    message: str
    details: list[ValidationIssue]

class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    dataset_version: str

class ApiError(BaseModel):
    code: str
    message: str
    model_id: ModelId | None = None
    task_id: TaskId | None = None

class SearchFilters(RequestModel):
    hide_spam: bool = True
    prefer_answers: bool = True
    topic: Topic | None = None

class SearchRequest(RequestModel):
    query: str = Field(max_length=2000)
    top_k: int = Field(default=10, ge=1, le=50)
    mode: Literal["post_and_comment", "post_only", "comment_only"] = "post_and_comment"
    filters: SearchFilters = Field(default_factory=SearchFilters)
    label_source: Literal["gold", "predicted"] = "gold"

class SearchHit(BaseModel):
    doc_id: str
    post_id: str
    doc_type: Entity
    text: str
    parent_text: str | None = None
    relevance_score: float = Field(ge=0, le=1)
    label_source: Literal["gold", "predicted"]

class SearchResponse(BaseModel):
    query: str
    results: list[SearchHit]
    total: int
    errors: list[ApiError] = Field(default_factory=list)

class PredictRequest(RequestModel):
    text: str = Field(min_length=1, max_length=10000)
    entity_type: Entity = "post"
    model_ids: list[ModelId] = Field(min_length=1, max_length=6)
    task_ids: list[TaskId] = Field(min_length=1, max_length=6)
    selection: Literal["compare", "best"] = "compare"
    include_explanation: bool = False
    parent_text: str | None = Field(default=None, max_length=10000)

class PredictionItem(BaseModel):
    model_id: ModelId
    task_id: TaskId
    run_id: str | None = None
    model_version: str | None = None
    label: str | None = None
    score_type: ScoreType = "not_available"
    score_value: float | None = None
    latency_ms: float | None = None
    context_used: bool = False
    fallback_used: bool = False
    selected_run_id: str | None = None
    selection_status: Literal["provisional"] | None = None
    explanation: dict[str, Any] | None = None
    explanation_status: Literal["ok", "not_available", "explanation_failed"] | None = None
    explanation_latency_ms: float | None = None
    status: Literal["ok", "planned", "unavailable", "error"]

class PredictResponse(BaseModel):
    request_id: str
    entity_type: Entity
    predictions: list[PredictionItem]
    errors: list[ApiError] = Field(default_factory=list)

class PostListItem(BaseModel):
    id: str
    entity: Entity
    post_id: str
    split: Literal["train", "validation"]
    text_basic: str
    text_clean: str
    topic: Topic | None = None
    comment_role: Literal["answer", "follow_up_question", "other_opinion", "thank_you"] | None = None
    sentiment: Literal["negative", "neutral", "positive"]
    is_spam: Literal["0", "1"]

class PostsResponse(BaseModel):
    items: list[PostListItem]
    total: int

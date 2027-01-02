"""The G1 request/response contract (see frontend/lib/apiClient.ts)."""
from typing import Any, Literal
from pydantic import BaseModel, Field, ConfigDict

Entity = Literal["post", "comment"]
ModelId = Literal["naive_bayes", "knn", "logistic_regression", "svm", "decision_tree", "random_forest"]
TaskId = Literal["post_topic", "post_sentiment", "post_spam", "comment_role", "comment_sentiment", "comment_spam"]
Topic = Literal["academic_affairs", "study", "buying_selling", "daily_life", "events", "other"]
Implementation = Literal["optimized", "library", "manual"]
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

    registry_runs: int = 0
    selected_runs: int = 0
    search_ready: bool = False
    test_locked: Literal[True] = True

class ApiError(BaseModel):
    code: str
    message: str
    model_id: ModelId | None = None
    task_id: TaskId | None = None

class SearchFilters(RequestModel):
    hide_spam: bool = True
    prefer_answers: bool = True
    topic: Topic | None = None
    sentiment: Literal["negative", "neutral", "positive"] | None = None

class SearchRequest(RequestModel):
    query: str = Field(max_length=2000)
    top_k: int = Field(default=10, ge=1, le=50)
    mode: Literal["post_and_comment", "post_only", "comment_only"] = "post_and_comment"
    filters: SearchFilters = Field(default_factory=SearchFilters)
    label_source: Literal["gold", "predicted"] = "gold"
    prediction_model_id: ModelId | None = None
    offset: int = Field(default=0, ge=0, le=100000)

class SearchLabelRun(BaseModel):
    model_id: ModelId
    run_id: str
    model_version: str

class SearchLabels(BaseModel):
    topic: Topic | None = None
    comment_role: Literal["answer", "follow_up_question", "other_opinion", "thank_you"] | None = None
    sentiment: Literal["negative", "neutral", "positive"]
    is_spam: Literal["0", "1"]

class SearchMatchedComment(BaseModel):
    doc_id: str
    text: str
    created_at: str | None = None
    cosine_score: float = Field(ge=0, le=1)
    relevance_score: float = Field(ge=0, le=1)
    labels: SearchLabels

class SearchHit(BaseModel):
    doc_id: str
    post_id: str
    doc_type: Entity
    text: str
    parent_text: str | None = None
    relevance_score: float = Field(ge=0, le=1)
    label_source: Literal["gold", "predicted"]
    labels: SearchLabels | None = None
    post_labels: SearchLabels | None = None
    created_at: str | None = None
    post_created_at: str | None = None
    post_cosine: float = Field(default=0, ge=0, le=1)
    comment_score: float = Field(default=0, ge=0, le=1)
    matched_comments: list[SearchMatchedComment] = Field(default_factory=list)
    matched_comment_count: int = Field(default=0, ge=0)
    comment_count: int = Field(default=0, ge=0)

class SearchRanking(BaseModel):
    version: str
    post_weight: float
    comment_weight: float
    answer_boost: float
    selection_status: Literal["provisional_untuned"] = "provisional_untuned"

class SearchResponse(BaseModel):
    query: str
    results: list[SearchHit]
    total: int
    offset: int = 0
    top_k: int = 10
    dataset_version: str | None = None
    dictionary_version: str | None = None
    label_policy: str | None = None
    label_runs: dict[TaskId, SearchLabelRun] = Field(default_factory=dict)
    ranking: SearchRanking | None = None
    errors: list[ApiError] = Field(default_factory=list)

class PredictRequest(RequestModel):
    implementation: Implementation = "optimized"
    text: str = Field(min_length=1, max_length=10000)
    entity_type: Entity = "post"
    model_ids: list[ModelId] = Field(min_length=1, max_length=6)
    task_ids: list[TaskId] = Field(min_length=1, max_length=6)
    selection: Literal["compare", "best"] = "compare"
    include_explanation: bool = False
    parent_text: str | None = Field(default=None, max_length=10000)

class PredictionItem(BaseModel):
    implementation: Implementation = "optimized"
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
    implementation: Implementation = "optimized"
    request_id: str
    entity_type: Entity
    predictions: list[PredictionItem]
    agreement_by_task: dict[TaskId, dict[str, Any]] = Field(default_factory=dict)
    dataset_version: str | None = None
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


# B07: keep the G1 list item unchanged; details expose only allowlisted
# processed fields. Test rows are never eligible for these responses.
Split = Literal["train", "validation"]
CommentRole = Literal["answer", "follow_up_question", "other_opinion", "thank_you"]
Sentiment = Literal["negative", "neutral", "positive"]
Spam = Literal["0", "1"]

class RecordDetail(PostListItem):
    text_display: str
    split_group_id: str
    duplicate_group_id: str | None = None
    preprocess_version: str
    dictionary_version: str
    normalization_rule_ids: list[str]
    teencode_match_count: int = Field(ge=0)
    is_low_signal: bool

class PostDetailResponse(BaseModel):
    dataset_version: str
    post: RecordDetail
    comment_count: int = Field(ge=0)

class CommentsResponse(BaseModel):
    dataset_version: str
    post_id: str
    items: list[RecordDetail]
    total: int = Field(ge=0)
    limit: int
    offset: int

class EntityCounts(BaseModel):
    post: int = Field(ge=0)
    comment: int = Field(ge=0)

class VisibleSplitCounts(BaseModel):
    train: EntityCounts
    validation: EntityCounts

class DatasetInfo(BaseModel):
    dataset_version: str
    visible_counts: EntityCounts
    visible_splits: VisibleSplitCounts
    test_locked: Literal[True] = True
    label_source: Literal["gold"] = "gold"

class DatasetsResponse(BaseModel):
    items: list[DatasetInfo]

class DatasetSplitStats(BaseModel):
    records: EntityCounts
    unique_posts: int = Field(ge=0)
    split_groups: int = Field(ge=0)
    labels: dict[TaskId, dict[str, int]]
    low_signal: EntityCounts

class SplitIntegrity(BaseModel):
    visible_post_overlap: int = Field(ge=0)
    visible_group_overlap: int = Field(ge=0)

class SnapshotAudit(BaseModel):
    source: Literal["saved_snapshot_audit"] = "saved_snapshot_audit"
    locked_test_counts: EntityCounts
    post_group_overlap: int = Field(ge=0)
    split_group_overlap: int = Field(ge=0)
    accepted_duplicate_edge_cross_split: int = Field(ge=0)
    accepted_duplicate_edges: int = Field(ge=0)
    rejected_duplicate_links: int = Field(ge=0)
    normalized_cross_split_exception_count: int = Field(ge=0)

class DatasetStatsResponse(BaseModel):
    dataset: DatasetInfo
    splits: dict[Split, DatasetSplitStats]
    split_integrity: SplitIntegrity
    saved_snapshot_audit: SnapshotAudit | None = None
    issues: list[ApiError] = Field(default_factory=list)

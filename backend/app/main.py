"""Local G1 FastAPI server. Start from repo root: python -m uvicorn backend.app.main:app."""
from contextlib import asynccontextmanager
from pathlib import Path
import os
from typing import Literal

from fastapi import FastAPI, Query, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from .corpus import Corpus
from .prediction import PredictionService
from .routes_b import router as b_router
from .routes_v5 import create_router as v5_router
from .model_search import create_router as model_search_router
from .manual_comparison import create_router as manual_comparison_router
from .paired_inference import PairedInference
from .search import SearchService
from .schemas import (HealthResponse, PostsResponse, PredictRequest, PredictResponse, SearchRequest, SearchResponse, ValidationErrorResponse)

from .schemas import (DatasetsResponse, DatasetStatsResponse, PostDetailResponse, CommentsResponse,
                      RecordDetail, Topic, CommentRole, Sentiment, Spam)

ROOT = Path(__file__).resolve().parents[2]
BASE = "/api/v1"

def create_app(root: Path = ROOT, *, v5_bundle_dir: Path | None = None):
    worker_url = os.environ.get("UTE_V6_WORKER_URL")
    source = os.environ.get("UTE_V6_SOURCE_ROOT")
    if bool(worker_url) != bool(source):
        raise ValueError("Set both UTE_V6_WORKER_URL and UTE_V6_SOURCE_ROOT, or neither")
    team = bool(source and (Path(source) / "runtime.json").is_file())
    manual_root = os.environ.get("UTE_V6_MANUAL_ROOT")
    paired = PairedInference(root, (Path(manual_root) if manual_root else Path(source) / "artifacts/v6_manual") if source and worker_url else None)

    @asynccontextmanager
    async def lifespan(app):
        if team:
            # The legacy corpus is a combined snapshot. Do not open it in team mode.
            yield
            return
        corpus = Corpus(root)
        app.state.corpus = corpus
        app.state.prediction = PredictionService(root, corpus.version)
        app.state.search = SearchService(corpus, root, app.state.prediction.registry)
        yield

    app = FastAPI(title="UTE Insight", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware,
                       allow_origins=["http://localhost:5173", "http://localhost:3000",
                                      "http://127.0.0.1:5173", "http://127.0.0.1:3000"],
                       allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["Content-Type"])

    app.include_router(manual_comparison_router(root))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Pydantic may include user text as 'input'; only return safe locations/types.
        return JSONResponse(status_code=422, content={"code": "invalid_request", "message": "Invalid request.",
            "details": [{"loc": ["<extra>" if e["type"] == "extra_forbidden" and i == len(e["loc"])-1 else loc for i, loc in enumerate(e["loc"])], "type": e["type"]} for e in exc.errors()]})

    @app.exception_handler(HTTPException)
    async def safe_http_error(request: Request, exc: HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"code": "not_found" if exc.status_code == 404 else "invalid_request", "message": str(exc.detail), "details": []})

    if team:
        from ml.inference.v6_release_check import private_root
        from ml.team_v6 import team_manifest
        from .routes_v5 import v6_client
        _, verified_catalog = v6_client(worker_url)
        team_manifest(private_root())
        app.include_router(v5_router(root, worker_url=worker_url, paired=paired))
        app.include_router(model_search_router(
            root, public_v6=True, private_topic_url=worker_url.rstrip("/") + "/topic-affinity", paired=paired
        ))

        @app.get(BASE + "/health", response_model=HealthResponse)
        def team_health():
            data = verified_catalog()
            count = len(data["items"])
            return HealthResponse(dataset_version=data["dataset_version"], registry_runs=count,
                                  selected_runs=count, search_ready=True)

        return app

    @app.get(BASE + "/health", response_model=HealthResponse)
    def health(request: Request):
        index = request.app.state.prediction.registry.index()
        return HealthResponse(dataset_version=request.app.state.corpus.version, registry_runs=index["run_count"], selected_runs=index["selected_count"], search_ready=True)

    @app.get(BASE + "/posts", response_model=PostsResponse, response_model_exclude_none=True, responses={422: {"model": ValidationErrorResponse}})
    def posts(request: Request, entity: Literal["all", "post", "comment"] = "all",
              split: Literal["all", "train", "validation"] = "all",
              limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
              q: str = Query("", max_length=2000), post_id: str | None = Query(None, max_length=64),
              topic: Topic | None = None, comment_role: CommentRole | None = None,
              sentiment: Sentiment | None = None, is_spam: Spam | None = None):
        items, total = request.app.state.corpus.list(entity=entity, split=split, limit=limit, offset=offset, q=q,
                                                   post_id=post_id, topic=topic, comment_role=comment_role,
                                                   sentiment=sentiment, is_spam=is_spam)
        return PostsResponse(items=items, total=total)

    @app.get(BASE + "/datasets", response_model=DatasetsResponse)
    def datasets(request: Request):
        return DatasetsResponse(items=[request.app.state.corpus.dataset_info()])

    @app.get(BASE + "/datasets/{version}/stats", response_model=DatasetStatsResponse)
    def dataset_stats(version: str, request: Request):
        corpus = request.app.state.corpus
        if version != corpus.version:
            raise HTTPException(status_code=404, detail="Dataset version not found.")
        return corpus.stats()

    @app.get(BASE + "/posts/{post_id}", response_model=PostDetailResponse,
             response_model_exclude_none=True)
    def post_detail(post_id: str, request: Request):
        corpus = request.app.state.corpus
        post = corpus.post_detail(post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="Post not found.")
        return PostDetailResponse(dataset_version=corpus.version, post=post,
                                  comment_count=len(corpus.comments_by_post.get(post_id, [])))

    @app.get(BASE + "/posts/{post_id}/comments", response_model=CommentsResponse,
             response_model_exclude_none=True, responses={422: {"model": ValidationErrorResponse}})
    def post_comments(post_id: str, request: Request,
                      limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
                      q: str = Query("", max_length=2000), comment_role: CommentRole | None = None,
                      sentiment: Sentiment | None = None, is_spam: Spam | None = None):
        corpus = request.app.state.corpus
        if corpus.post_detail(post_id) is None:
            raise HTTPException(status_code=404, detail="Post not found.")
        items, total = corpus.comments(post_id, limit=limit, offset=offset, q=q,
                                       comment_role=comment_role, sentiment=sentiment, is_spam=is_spam)
        return CommentsResponse(dataset_version=corpus.version, post_id=post_id, items=items,
                                total=total, limit=limit, offset=offset)

    @app.get(BASE + "/comments/{comment_id}", response_model=RecordDetail, response_model_exclude_none=True)
    def comment_detail(comment_id: str, request: Request):
        row = request.app.state.corpus.details.get(("comment", comment_id))
        if row is None:
            raise HTTPException(status_code=404, detail="Comment not found.")
        return row

    @app.post(BASE + "/search", response_model=SearchResponse, responses={422: {"model": ValidationErrorResponse}})
    def search(body: SearchRequest, request: Request):
        return request.app.state.search.search(body)

    @app.post(BASE + "/predict", response_model=PredictResponse, responses={422: {"model": ValidationErrorResponse}})
    def predict(body: PredictRequest, request: Request):
        if body.implementation != "optimized":
            raise HTTPException(422, "Use /api/v1/v5/predict for paired V6 inference.")
        return request.app.state.prediction.predict(body)

    app.include_router(b_router)
    configured = os.environ.get("UTE_V5_BUNDLE_DIR")
    if v5_bundle_dir is None and configured:
        v5_bundle_dir = root / configured
    app.include_router(v5_router(root, v5_bundle_dir, worker_url=worker_url, paired=paired))
    if source:
        from ml.inference.v6_release_check import private_root
        private = private_root()
        run = "1a2a9b056bd74156b28c102bb922f09b"
        app.include_router(model_search_router(root, v5_bundle_dir,
            private_dir=private / "artifacts/raw_v6" / run,
            verification=private / "reports/models_a/raw_v6" / run / "verification.json",
            private_topic_url=worker_url.rstrip("/")+"/topic-affinity", paired=paired))
    else:
        app.include_router(model_search_router(root, v5_bundle_dir, paired=paired))
    return app

app = create_app()

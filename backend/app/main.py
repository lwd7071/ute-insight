"""Local G1 FastAPI server. Start from repo root: python -m uvicorn backend.app.main:app."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from .corpus import Corpus
from .prediction import PredictionService
from .search import SearchService
from .schemas import (HealthResponse, PostsResponse, PredictRequest, PredictResponse, SearchRequest, SearchResponse, ValidationErrorResponse)

ROOT = Path(__file__).resolve().parents[2]
BASE = "/api/v1"

def create_app(root: Path = ROOT):
    @asynccontextmanager
    async def lifespan(app):
        corpus = Corpus(root)
        app.state.corpus = corpus
        app.state.search = SearchService(corpus, root)
        app.state.prediction = PredictionService(root, corpus.version)
        yield

    app = FastAPI(title="UTE Insight", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware,
                       allow_origins=["http://localhost:5173", "http://localhost:3000",
                                      "http://127.0.0.1:5173", "http://127.0.0.1:3000"],
                       allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["Content-Type"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Pydantic may include user text as 'input'; only return safe locations/types.
        return JSONResponse(status_code=422, content={"code": "invalid_request", "message": "Invalid request.",
            "details": [{"loc": ["<extra>" if e["type"] == "extra_forbidden" and i == len(e["loc"])-1 else loc for i, loc in enumerate(e["loc"])], "type": e["type"]} for e in exc.errors()]})

    @app.get(BASE + "/health", response_model=HealthResponse)
    def health(request: Request):
        return HealthResponse(dataset_version=request.app.state.corpus.version)

    @app.get(BASE + "/posts", response_model=PostsResponse, response_model_exclude_none=True, responses={422: {"model": ValidationErrorResponse}})
    def posts(request: Request, entity: Literal["all", "post", "comment"] = "all",
              split: Literal["all", "train", "validation"] = "all",
              limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
              q: str = Query("", max_length=2000)):
        items, total = request.app.state.corpus.list(entity=entity, split=split, limit=limit, offset=offset, q=q)
        return PostsResponse(items=items, total=total)

    @app.post(BASE + "/search", response_model=SearchResponse, responses={422: {"model": ValidationErrorResponse}})
    def search(body: SearchRequest, request: Request):
        return request.app.state.search.search(body)

    @app.post(BASE + "/predict", response_model=PredictResponse, responses={422: {"model": ValidationErrorResponse}})
    def predict(body: PredictRequest, request: Request):
        return request.app.state.prediction.predict(body)

    return app

app = create_app()

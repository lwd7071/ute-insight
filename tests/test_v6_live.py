"""Offline API contract checks. Fixtures stand in for every private model."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.routes_v5 import create_router
from ml.inference.v6_live import classify
from ml.inference.v6_live_catalog import catalog, checked_catalog
from ml.inference.v6_release_check import load_recipes
from ml.preprocessing.data import ROOT


@pytest.fixture
def worker():
    app = FastAPI()
    app.include_router(create_router(ROOT, worker_url="http://127.0.0.1:8014"))
    with (
        TestClient(app) as client,
        patch("backend.app.routes_v5.httpx.Client") as transport,
    ):
        mock = transport.return_value.__enter__.return_value
        mock.get.return_value.json.return_value = deepcopy(catalog())
        yield client, mock


def test_public_defaults_and_closed_worker(monkeypatch):
    monkeypatch.delenv("UTE_V6_SOURCE_ROOT", raising=False)
    with pytest.raises(ValueError):
        load_recipes()
    monkeypatch.setenv("UTE_V6_SOURCE_ROOT", "relative")
    with pytest.raises(ValueError):
        load_recipes()
    with pytest.raises(ValueError):
        create_router(ROOT, worker_url="http://example.invalid:8004")
    with pytest.raises(ValueError):
        checked_catalog({})


def test_no_load_on_bad_pin(tmp_path, monkeypatch):
    monkeypatch.setenv("UTE_V6_SOURCE_ROOT", str(tmp_path))
    path = tmp_path / "artifacts/v6os36/retained.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    with (
        patch("ml.inference.v6_release_check.joblib.load") as loader,
        pytest.raises(ValueError),
    ):
        load_recipes()
    loader.assert_not_called()


def test_catalog_matches_every_run(worker):
    client, remote = worker
    res = client.get("/api/v1/v5/models").json()
    assert res["registry_profile"] == "v6_local" and res["test_locked"]
    assert res["selected_count"] == len(res["items"]) == 36
    data = remote.get.return_value.json.return_value
    data["items"][0]["selected"]["macro_f1"] = 0
    assert client.get("/api/v1/v5/models").status_code == 503
    remote.get.return_value.json.return_value = deepcopy(catalog())
    remote.get.return_value.json.return_value.pop("roster_sha256")
    assert client.get("/api/v1/v5/models").status_code == 503
    remote.get.side_effect = httpx.ConnectError("worker unavailable")
    assert client.get("/api/v1/v5/models").status_code == 503


def test_check_effective_predictions(worker):
    client, remote = worker
    row = catalog()["items"][0]
    run = row["selected"]
    payload = dict(
        text="Em vừa qua môn!",
        entity_type="post",
        model_ids=[row["model_id"]],
        task_ids=[row["task_id"]],
    )
    pred = dict(
        task_id=row["task_id"],
        model_id=row["model_id"],
        status="ok",
        label=run["labels"][0],
        validation=run,
        run_id=run["run_id"],
        selected_run_id=run["run_id"],
        model_version=run["model_version"],
        fallback_used=False,
        context_used=False,
    )
    data = dict(predictions=[pred], errors=[])
    remote.post.return_value.json.return_value = data
    url = "/api/v1/v5/predict"
    assert client.post(url, json=payload).status_code == 200
    for edit in (
        {"run_id": "wrong"},
        {"label": "other"},
        {"validation": {}},
        {"fallback_used": True},
        {"context_used": True},
    ):
        data["predictions"] = [{**pred, **edit}]
        assert client.post(url, json=payload).status_code == 503
    data["predictions"] = []
    assert client.post(url, json=payload).status_code == 503


def test_context_is_required_before_prediction():
    with pytest.raises(ValueError, match="context_required"):
        classify(SimpleNamespace(context=True), [], "Tốt bạn", None)

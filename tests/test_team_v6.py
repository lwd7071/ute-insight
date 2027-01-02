"""Team installer and launcher tests. No network or fitted release required."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

import run_local
from ml import team_v6 as team
from ml.inference.v6_live_catalog import catalog
from ml.inference.v6_lookup import TermIndex
from ml.inference.v6_pack import GroupEvidence, project
from ml.inference.v6_release_check import load_recipes


@pytest.mark.parametrize("cls", [CountVectorizer, TfidfVectorizer])
def test_lookup_keeps_known_and_unknown_features(cls):
    vector = cls(ngram_range=(1, 2)).fit(["một hai ba", "ba bốn"])
    docs = ["một bốn", "hai ba", "chưa gặp", ""]
    before = vector.transform(docs).toarray()
    project(vector)
    assert isinstance(vector.vocabulary_, TermIndex)
    assert all(
        isinstance(key, bytes) and len(key) == 32 for key in vector.vocabulary_.columns
    )
    np.testing.assert_array_equal(before, vector.transform(docs).toarray())


def test_group_projection_keeps_equalities_only():
    evidence = GroupEvidence.__new__(GroupEvidence)
    evidence.groups = np.array(["first", "second", "first"])
    evidence.bank = [(evidence.groups[:2], None), (evidence.groups[2:], None)]
    project(evidence)
    assert not hasattr(evidence, "groups")
    a, b = np.concatenate([r[0] for r in evidence.bank])[:2]
    assert (
        a != b
        and a == evidence.bank[1][0][0]
        and {a, b}.isdisjoint({"first", "second"})
    )


def test_tamper_blocked_before_extraction_or_unpickling(tmp_path, monkeypatch):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"wrong")
    with patch("ml.team_v6.zipfile.ZipFile") as unzip, pytest.raises(ValueError):
        team.unpack(bad, tmp_path)
    unzip.assert_not_called()
    monkeypatch.setenv("UTE_V6_SOURCE_ROOT", str(tmp_path))
    (tmp_path / "runtime.json").write_text("{}")
    with (
        patch("ml.inference.v6_release_check.joblib.load") as loader,
        pytest.raises(ValueError),
    ):
        load_recipes()
    loader.assert_not_called()


def test_disallow_extra_members_even_in_verified_archive(tmp_path, monkeypatch):
    f = tmp_path / "fake.zip"
    pairs = {str(i): {"models": {str(i): "a"}} for i in range(36)}
    pairs["0"]["models"].update({str(i): "a" for i in range(36, 39)})
    data = json.dumps(dict(pairs=pairs)).encode()
    with ZipFile(f, "w") as z:
        z.writestr("runtime.json", data)
        for i in range(39):
            z.writestr(str(i), b"x")
        z.writestr(team.ANCHOR, b"x")
        z.writestr("private.csv", b"x")
    monkeypatch.setattr(team, "ARCHIVE_SHA", team.sha(f))
    monkeypatch.setattr(team, "MANIFEST_SHA", sha256(data).hexdigest())
    with pytest.raises(ValueError, match="Unexpected"):
        team.unpack(f, tmp_path)
    assert not (tmp_path / "private.csv").exists()


def test_failed_install_is_atomic_and_needs_no_login(tmp_path):
    root = tmp_path / "runtime"
    with (
        patch("ml.team_v6.download", side_effect=OSError) as download,
        pytest.raises(OSError),
    ):
        team.install(root=root)
    assert download.call_args.args[0] == team.RELEASE_URL
    assert team.RELEASE_URL.startswith(
        "https://github.com/lwd7071/ute-insight/releases/download/"
    )
    assert not root.exists()


def test_encoder_sources_and_verified_reuse(tmp_path):
    from ml.inference.v6_live_features import PINS

    urls = [team.encoder_url(path) for path in PINS if path != Path(team.ANCHOR)]
    assert len(set(urls)) == 7 and all(
        u.startswith("https://huggingface.co/") for u in urls
    )
    with patch("ml.team_v6.verify") as verify, patch("ml.team_v6.download") as d:
        team.install(root=tmp_path)
    verify.assert_called_once_with(tmp_path)
    d.assert_not_called()


def test_catalog_must_match_all_effective_runs():
    data = deepcopy(catalog())
    run_local.check_catalog(data, worker=True)
    data.update(selected_count=36)
    run_local.check_catalog(data)
    for key, bad in (
        ("test_locked", False),
        ("roster_sha256", "wrong"),
        ("registry_profile", "demo_baseline"),
        ("items", data["items"][:-1]),
    ):
        with pytest.raises(RuntimeError):
            run_local.check_catalog({**data, key: bad})
    data["items"][0]["selected"]["run_id"] = "stale"
    with pytest.raises(RuntimeError):
        run_local.check_catalog(data)


@pytest.mark.parametrize("legacy", [False, True])
def test_v5_requires_explicit_opt_in(legacy, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["run_local.py", "--setup-only"] + (["--v5"] if legacy else [])
    )
    monkeypatch.setenv("UTE_V5_BUNDLE_DIR", "stale")
    assert "UTE_V5_BUNDLE_DIR" not in run_local.environment()
    with patch("run_local.setup") as setup, patch("run_local.start") as start:
        run_local.main()
    setup.assert_called_once_with(v5=legacy, archive=None)
    start.assert_not_called()


def test_team_only_opens_public_visible_corpus(tmp_path, monkeypatch):
    from backend.app.main import create_app

    monkeypatch.setenv("UTE_V6_SOURCE_ROOT", str(tmp_path))
    monkeypatch.setenv("UTE_V6_WORKER_URL", "http://127.0.0.1:8014")
    (tmp_path / "runtime.json").write_text("{}")
    with (
        patch("ml.team_v6.team_manifest"),
        patch("backend.app.main.Corpus", side_effect=AssertionError),
        TestClient(create_app()) as c,
    ):
        stats = c.get("/api/v1/v5/search-stats").json()
        assert stats["test_locked"] and stats["group_overlap"] == 0
        assert stats["corpus_version"] == "ute-insight-v6-public-20270101"
        assert stats["visible_counts"] == {"post": 1507, "comment": 6829}
        assert c.get("/api/v1/v5/dataset-records?split=test").status_code == 422
        assert c.get("/api/v1/posts").status_code == 404

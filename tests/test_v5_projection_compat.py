"""Regression for the public B/C selections after adding the V6 loader."""

from ml.registry import ModelRegistry
from ml.registry.v5 import (
    ROOT,
    V5_ORIGINAL_PROJECTION,
    V5_SHARED_PROJECTION,
    matches_provenance,
    provenance,
)


def test_only_the_known_public_v5_compatibility_pair():
    current = provenance()
    assert current["preprocessing_config_sha256"] == V5_SHARED_PROJECTION
    old = dict(current, owner="B", preprocessing_config_sha256=V5_ORIGINAL_PROJECTION)
    assert matches_provenance(current, current)
    assert matches_provenance(old, current)
    assert matches_provenance(dict(old, owner="C"), current)
    assert not matches_provenance(dict(old, owner="A"), current)
    assert not matches_provenance(
        old, dict(current, preprocessing_config_sha256="0" * 64)
    )
    for field in current:
        assert not matches_provenance({**old, field: "0" * 64}, current)


def test_read_official_v5_without_refit_or_private_artifacts():
    registry = ModelRegistry(ROOT, dataset="public-v5")
    assert not registry.index()["issues"]
    for model in ("decision_tree", "random_forest", "logistic_regression", "svm"):
        for task in registry.tasks:
            run = registry.selected(model, task)
            assert (
                run
                and run["dataset_version"]
                == registry.public_provenance["dataset_version"]
            )
            assert run["metrics"]["test"] is None

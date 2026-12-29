"""B04 unit checks for fixed grid and deterministic CV selection."""
import pytest
from ml.training.tuning_b import MODELS, grid, choose, candidate_key, rank
from ml.training.config import registries, default_params, estimator_factory
from ml.preprocessing.data import ROOT


@pytest.mark.parametrize("model", MODELS)
def test_grid_matches_locked_budget_and_contains_baseline(model):
    _, models, protocol = registries()
    rows = list(grid(model))
    assert len(rows) == 8
    assert default_params(ROOT, model) in rows
    assert len(rows) <= protocol["cv"]["max_trials_per_model_task"]
    assert {p["C"] for p in rows} == {0.01, 0.1, 1.0, 10.0}
    assert {p["class_weight"] for p in rows} == {None, "balanced"}
    for p in rows:
        estimator_factory(model, models)(p, protocol["seed"])


def trial(i, f1, std=0.02, weight=None, context=False, converged=True):
    return {"candidate_id": i, "cv_macro_f1_mean": f1, "cv_macro_f1_std": std,
            "params": {"C": 1.0, "class_weight": weight}, "feature_id": "tfidf_word",
            "variant": "basic", "context": context, "converged": converged}


def test_select_by_cv_not_accuracy_or_test():
    a, b = trial("a", .8), trial("b", .7)
    a["validation_macro_f1"] = .1
    b["validation_macro_f1"] = .99
    assert choose([b, a]) is a


def test_tie_and_convergence():
    a = trial("a", .8, weight=None)
    b = trial("b", .8, weight="balanced")
    c = trial("c", .9, converged=False)
    assert choose([c, b, a]) is a
    assert choose([trial("x", .8, std=.1), trial("y", .8, std=.01)])["candidate_id"] == "y"
    with pytest.raises(ValueError, match="converged"):
        choose([c])


def test_cache_identity_includes_feature_variant_context_and_params():
    p = {"C": 1.0, "class_weight": None}
    keys = {
        candidate_key(p, "tfidf_word", "basic", False),
        candidate_key(p, "tfidf_char", "basic", False),
        candidate_key(p, "tfidf_word", "teencode", False),
        candidate_key(p, "tfidf_word", "basic", True),
        candidate_key({"C": .1, "class_weight": None}, "tfidf_word", "basic", False)
    }
    assert len(keys) == 5

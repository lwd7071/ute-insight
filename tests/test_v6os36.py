"""Verify paired arms, the retained slate, and actual V6 prediction identities."""

import numpy as np
import pytest

from ml.training.v6os36_models import Neighbors, duplicate_indices, eligible, inputs
from ml.training.v6os36_roster import (
    POST,
    SPECS,
    TASKS,
    aligned,
)
from ml.training.v6os36_run import cohort, divide


def test_guard_before_read():
    with pytest.raises(ValueError):
        cohort("test")
    for t in TASKS:
        assert eligible(t, dict(eligible=False)) == (SPECS[t]["target"] != "sentiment")
    with pytest.raises(AssertionError):
        divide(POST, [dict(role="added_validation", fold=1)], 0)


def test_overlap_before_fit():
    rows = [
        dict(
            id=str(i),
            post=i,
            fold=i,
            role="development",
            group=i,
            component="same",
            eligible=True,
        )
        for i in range(3)
    ]
    with pytest.raises(AssertionError):
        divide(POST, rows, 0)


def test_extra_indices():
    y = np.array([0, 1, 1, 1, 1, 2, 2])
    ix = duplicate_indices(POST, y)
    assert list(ix) == list(range(7)) + [5, 6]
    ix = duplicate_indices("comment_sentiment", y)
    assert list(ix) == list(range(7)) + [0, 5, 6]
    y = np.array([0] * 9 + [1] * 7)
    ix = duplicate_indices("comment_spam", y)
    assert len(ix) == 18 and np.bincount(ix).max() == 2
    np.testing.assert_array_equal(ix, duplicate_indices("comment_spam", y))


def test_no_gold_features():
    row = {
        k: None
        for k in (
            "text parent_text cue fixed e par top sem logit parent_logits vi eligible sentiment post_id is_spam topic role post_sentiment group id comment_role"
        ).split()
    }
    assert set(inputs([row])[0]) == set(
        "text parent_text cue fixed e par top sem logit parent_logits vi".split()
    )


def test_prediction_id_and_label_guards():
    z = [dict(id="a", p="0"), dict(id="b", p="1")]
    for bad in [
        z[:1],
        z + z,
        [z[0], z[0]],
        [z[0], dict(id="b", p="2")],
        [z[0], dict(id="b", p="1", true_label="0")],
    ]:
        with pytest.raises(AssertionError):
            aligned(bad, ["a", "b"], ["0", "1"], ["0", "1"], "id", "p")
    assert list(aligned(z[::-1], ["a", "b"], ["0", "1"], ["0", "1"], "id", "p")) == [
        "0",
        "1",
    ]


def test_neighbor_multiplicity():
    y = np.array([0, 0, 0, 1, 1])
    s = np.ones((1, 5))
    for ix, goal in [(np.arange(5), 0), (np.array([0, 1, 2, 3, 4, 3, 4]), 1)]:
        n = Neighbors().fit(None, ix, y, dict(power=0.0, param=1))
        assert n.vote(s)[0] == goal


def test_reject_held_out_paths_before_io():
    from ml.training.v6regroup_split import verify_inputs
    from ml.training.v6sem_core import data
    from ml.training.v6sem_encode import rows

    with pytest.raises(ValueError):
        data("test")
    with pytest.raises(ValueError):
        rows("test", "post")
    for name in (
        "artifacts/test/sample.csv",
        "reports/test_locked/private.csv",
        "artifacts/../private.csv",
    ):
        with pytest.raises(ValueError):
            verify_inputs({name: "invalid"})


def test_one_group_deletion_matches_hand_counts():
    from ml.training.v6_stability import deletion

    y = np.array(["a", "b", "a", "b"])
    pred = np.array(["a", "a", "a", "b"])
    groups, f1, sizes = deletion(y, pred, ["a", "b"], ["x", "x", "y", "y"])
    assert list(groups) == ["x", "y"]
    np.testing.assert_allclose(f1, [1, 1 / 3])
    assert list(sizes) == [2, 2]

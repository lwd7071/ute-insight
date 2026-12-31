import math
import pytest
from ml.search.evaluate_b import score_rank
def test_metrics_hand_computed():
    metrics=score_rank(["a","b","c"],{"a":2,"b":0,"c":1,"d":2},k=3)
    assert metrics["precision_at_k"]==pytest.approx(2/3)
    assert metrics["mrr_at_k"]==1
    assert metrics["ndcg_at_k"]==pytest.approx((3+1/2)/(3+3/math.log2(3)+1/2))
def test_no_fabricated_missing_judgments():
    with pytest.raises(ValueError):score_rank(["a","unjudged"],{"a":2})
    with pytest.raises(ValueError):score_rank(["a","a"],{"a":2})
    assert score_rank([],{"a":0},3)=={"precision_at_k":0,"mrr_at_k":0,"ndcg_at_k":0}

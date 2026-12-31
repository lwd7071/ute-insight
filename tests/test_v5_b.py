"""Member B V5 guards; never read separate Test payload."""
from ml.training.v5_logistic_svm_b import Experiment, MODELS, V1, config, rank
from ml.preprocessing.data import ROOT
from ml.preprocessing.text import independent_seed, load_dictionary
from ml.training.config import registries, default_params
from ml.training.public_v5 import PublicV5
import json

def test_v1_provisional_has_all_b_pairs():
    tasks, _, protocol=registries()
    previous=json.loads(V1.read_text(encoding="utf-8-sig"))
    assert {(r["model_id"],r["task_id"]) for r in previous["configurations"]} == {
        (m,t) for m in MODELS for t in tasks}
    assert not protocol["test"]["enabled"]

def test_rank_uses_cv_not_validation_and_prefers_no_synthetic_on_tie():
    c=config({"C":1},synthetic_percent=0)
    t={"candidate":c,"candidate_id":"a","converged":True,"cv_macro_f1":0.6,"cv_std":0.02}
    other={**t,"candidate":{**c,"synthetic_percent":25},"candidate_id":"b","validation_macro_f1":0.99}
    assert rank(t)<rank(other)
    assert rank({**other,"cv_macro_f1":0.61})<rank(t)

def test_v5_b_synthetic_eligibility_and_group_cv():
    data=PublicV5()
    tasks,models,protocol=registries()
    dictionary=independent_seed(load_dictionary(ROOT/"configs/teencode.json"))
    tid="comment_sentiment"
    ex=Experiment(data,dictionary,tid,tasks[tid],models,protocol,ROOT/"artifacts")
    c=config(default_params(ROOT,"svm"),synthetic_percent=100)
    _,counts,fit,held=ex.prepare(c,0)
    assert all(r["is_synthetic"]=="0" for r in held)
    assert all(r["split"]=="cv_validation" for r in held)
    assert all(r["is_synthetic"]=="0" or r["entity_id"] in ex.synthetic_eligible for r in fit)
    assert counts["synthetic_held"]==0 and counts["synthetic_ineligible_excluded"]>0
    assert not {r["split_group_id"] for r in fit}&{r["split_group_id"] for r in held}

"""B04 controlled TCN01/02 on preferred tasks; no selection changes or Test."""
import json
import warnings
from sklearn.exceptions import ConvergenceWarning
from ml.preprocessing.data import ROOT, write_json
from ml.training.config import registries, estimator_factory
from ml.training.data import LockedDataset
from ml.training.tuning_b import CVTask, MODELS, convergence
from ml.training.runner import prepare_partitions, evaluate_prepared
from ml.evaluation.metrics import classification_metrics

def main():
    tasks, models, protocol = registries()
    assert protocol["test"]["enabled"] is False
    out=ROOT/"reports/models_b"
    prior=json.loads((out/"tuning_ablation_report.json").read_text(encoding="utf-8"))
    dataset=LockedDataset(ROOT,dataset_version=protocol["dataset_version"])
    results=[]
    for tid in ("post_sentiment","comment_role"):
        task=tasks[tid]
        cv=CVTask(dataset,tid,task,models,protocol)
        fit,held,_=dataset.partitions(tid,task,context=False)
        assert all(r["split"]=="validation" for r in held)
        for model in MODELS:
            selected=next(s for s in prior["selections"] if s["task_id"]==tid and s["model_id"]==model)
            params=selected["tuning"]["params"]
            compared=[]
            for variant in ("basic","teencode"):
                existing=next((x for x in prior["trials"] if x["task_id"]==tid and x["model_id"]==model and x["feature_id"]=="tfidf_word" and x["params"]==params and x["variant"]==variant and not x["context"]),None)
                cv_result=existing or cv.trial(model,params,feature="tfidf_word",variant=variant,context=False,stage="TCN_control")
                prepared=prepare_partitions(fit,held,feature_id="tfidf_word",variant=variant,context=False)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always",ConvergenceWarning)
                    _,est,metrics,pred=evaluate_prepared(estimator_factory(model,models),params,protocol["seed"],task,prepared,score_type=models[model]["score_type"])
                converged,iterations,_=convergence(est,caught)
                subgroup={}
                for name,flag in [("with_teencode",True),("without_teencode",False)]:
                    matches=[i for i,r in enumerate(held) if (int(r["teencode_match_count"])>0)==flag]
                    subgroup[name]={"count":len(matches),"metrics":classification_metrics([pred[i]["true_label"] for i in matches],[pred[i]["predicted_label"] for i in matches],task["labels"]) if matches else None}
                compared.append({"variant":variant,"cv_reused":existing is not None,"cv":cv_result["cv_macro_f1_mean"],"cv_fold_metrics":cv_result["fold_metrics"],"validation":metrics,
                                 "subgroups":subgroup,"converged":converged,"iterations":iterations,"predictions":pred})
            a,b=compared
            # Report anonymized entity IDs and label changes only; no raw text or Test.
            candidates=[{"entity_id":r["entity_id"],"true_label":u["true_label"],"off":u["predicted_label"],"on":v["predicted_label"]}
                        for r,u,v in zip(held,a.pop("predictions"),b.pop("predictions"))
                        if r["text_basic"]!=r["text_clean"] and u["predicted_label"]==u["true_label"] and v["predicted_label"]!=v["true_label"]][:5]
            results.append({"task_id":tid,"model_id":model,"params":params,"feature_id":"tfidf_word","context":False,"off":a,"on":b,
                            "delta_validation_macro_f1":b["validation"]["macro_f1"]-a["validation"]["macro_f1"],
                            "per_class_f1_delta":{k:(b["validation"]["per_class"][k]["f1"]-a["validation"]["per_class"][k]["f1"]) for k in task["labels"]},
                            "normalization_error_review_candidates":candidates})
            print(model,tid,"Val OFF/ON",round(a["validation"]["macro_f1"],4),round(b["validation"]["macro_f1"],4),flush=True)
    write_json(out/"TCN_WORD_AUDIT.json",{"dataset_version":dataset.version,"test_evaluated":False,"selection_changed":False,
        "task_choice":"spec_preferred_post_sentiment_and_comment_role; team review pending","results":results})
    lines=["# B04 — TCN01/02 controlled Word TF-IDF audit","","Preferred tasks in spec; identical tuned C/weight and context OFF, independent grouped Train CV and frozen outer Validation. Existing matching CV trials reused; missing trials only. No Test or provisional selection changes. Team agreement/review pending.","",
           "| Model | Task | Val F1 OFF | Val F1 ON | Delta |","|---|---|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['model_id']} | {r['task_id']} | {r['off']['validation']['macro_f1']:.4f} | {r['on']['validation']['macro_f1']:.4f} | {r['delta_validation_macro_f1']:+.4f} |")
    lines.extend(["","Full per-class metrics/deltas and teencode matched/unmatched subgroup sizes/metrics in TCN_WORD_AUDIT.json. Candidate errors are examples for manual normalization review, not proven causal errors."])
    (out/"TCN_WORD_AUDIT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
if __name__=="__main__":
    main()

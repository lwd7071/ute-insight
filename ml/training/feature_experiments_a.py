"""Owner A controlled feature comparison; selection on grouped Train CV only."""
from collections import Counter
from datetime import datetime, timezone
from uuid import uuid4
import json
import joblib
import numpy as np
from ml.preprocessing.data import ROOT, read_csv, write_csv, write_json, digest, raw_hashes
from ml.preprocessing.verify import ORIGINAL_HASHES
from ml.preprocessing.text import anonymize, features
from ml.preprocessing.feature_pipeline import META, metadata
from ml.training.config import registries, estimator_factory, read_yaml
from ml.training.data import LockedDataset, require
from ml.training.runner import prepare_partitions, evaluate_prepared, evaluate_scores, run
from ml.training.baseline_a import audit_inputs
from ml.training.tuning_a import audit_estimator
from ml.training.feature_audit import FEATURE_ORDER, audit_feature_bundle
from ml.evaluation.metrics import classification_metrics

MODELS = ("naive_bayes","knn")
RULE = "maximum mean 3-fold Macro F1; ties by lower std then declared feature order"


def rank(t):
    return (-t["cv_macro_f1_mean"],t["cv_macro_f1_std"],FEATURE_ORDER.index(t["feature_id"]))


def audit_metadata_sources(dataset):
    """Static row-local features reconstructed from raw text, no target/ID input."""
    forbidden=set(read_yaml(ROOT/"configs/features.yaml")["exclude_from_features"])
    require(len(set(META))==len(META) and not forbidden.intersection(META),"Forbidden metadata feature")
    counts=Counter()
    for kind, name in (("post","post - Sheet1.csv"),("comment","comment - Sheet1.csv")):
        expected, processed = [], []
        for raw in read_csv(ROOT/"data/raw"/name):
            key=(kind,raw[f"{kind}_id"])
            if dataset.manifest[key]["split"]=="test": continue
            text=anonymize(raw["text"])
            expected.append({**features(raw["text"],text,[]),"text_basic":text})
            processed.append(dataset.rows[key]); counts[kind]+=1
        np.testing.assert_allclose((metadata(expected,"basic")-metadata(processed,"basic")).data,0,atol=1e-12)
    return {"metadata_columns":list(META),"raw_row_local_metadata_verified":dict(counts),"forbidden_columns_in_metadata":0,"teencode_feature_disabled":True}


def summarize(model_id,task_id,feature_id,metrics,setting):
    scores=[m["macro_f1"] for m in metrics]
    return {"model_id":model_id,"task_id":task_id,"feature_id":feature_id,"params":setting["params"],"imbalance":setting["imbalance"],"cv_macro_f1_mean":float(np.mean(scores)),"cv_macro_f1_std":float(np.std(scores)),"cv_accuracy_mean":float(np.mean([m["accuracy"] for m in metrics])),"cv_feature_dim_mean":float(np.mean([m["feature_dimension"] for m in metrics])),"fold_metrics":metrics}


def compare_cv(dataset,tasks,models,protocol,tuned):
    trials, audits = [], []
    seed=protocol["seed"]
    for task_id,task in tasks.items():
        folds=[]; coverage=[]
        outer_train={eid for (kind,eid),r in dataset.manifest.items() if kind==task["entity"] and r["split"]=="train"}
        for fold in range(3):
            fit,held,_=dataset.partitions(task_id,task,fold=fold)
            a,b=({r["entity_id"] for r in rs} for rs in (fit,held))
            require(a|b==outer_train and not a&b and all(r["split"]=="cv_validation" for r in held),"CV partition outside Train")
            coverage.extend(b); folds.append((fit,held))
        require(len(coverage)==len(outer_train) and set(coverage)==outer_train,"CV fold coverage mismatch")
        for feature_id in FEATURE_ORDER:
            metrics={m:[] for m in MODELS}
            for fold,(fit,held) in enumerate(folds):
                prepared=prepare_partitions(fit,held,feature_id=feature_id,variant="basic",context=False)
                audit=audit_feature_bundle(prepared,fit,held,feature_id=feature_id)
                for model_id in MODELS:
                    setting=tuned[model_id,task_id]["winner"]
                    _,estimator,m,pred=evaluate_prepared(estimator_factory(model_id,models),setting["params"],seed,task,prepared,score_type=models[model_id]["score_type"],imbalance=setting["imbalance"])
                    audit_estimator(model_id,estimator,prepared,setting["imbalance"],seed,m["imbalance_adjustment"])
                    require([r["entity_id"] for r in pred]==[r["entity_id"] for r in held] and all(r["split"]=="cv_validation" for r in pred),"Prediction outside CV fold")
                    metrics[model_id].append(m)
                audits.append({"task_id":task_id,"fold":fold,**audit,"estimator_state_audits":2,"outer_validation_or_test_ids":0})
            for model_id in MODELS:
                source=tuned[model_id,task_id]["winner"]
                trial=summarize(model_id,task_id,feature_id,metrics[model_id],source)
                if feature_id=="tfidf_word":
                    np.testing.assert_allclose([m["macro_f1"] for m in trial["fold_metrics"]],[m["macro_f1"] for m in source["fold_metrics"]],atol=1e-12)
                trials.append(trial)
            print(f"CV {task_id:20} {feature_id:14}: NB={trials[-2]['cv_macro_f1_mean']:.4f} KNN={trials[-1]['cv_macro_f1_mean']:.4f} audit PASS",flush=True)
    return trials,audits


def audit_winner(path,meta,task,dataset,winner):
    fit,held,_=dataset.partitions(meta["task_id"],task)
    require(meta["feature_id"]==winner["feature_id"] and meta["hyperparameters"]==winner["params"] and meta["imbalance_policy"]==winner["imbalance"] and meta["metrics"]["test"] is None and not meta["context_required"] and not meta["teencode_enabled"],"Winner mismatch")
    require(all(meta[k]==v for k,v in dataset.provenance.items()) and digest(path/"pipeline.joblib")==meta["artifact_sha256"],"Provenance or bundle hash mismatch")
    bundle=joblib.load(path/"pipeline.joblib"); tr,clf=bundle["features"],bundle["estimator"]
    prepared={"transformer":tr,"X_train":tr.transform(fit),"X_held":tr.transform(held),"y_train":np.asarray([r["label"] for r in fit])}
    audit=audit_feature_bundle(prepared,fit,held,feature_id=winner["feature_id"])
    audit_estimator(meta["model_id"],clf,prepared,winner["imbalance"],meta["seed"],meta["metrics"]["validation"]["imbalance_adjustment"])
    pred=clf.predict(prepared["X_held"]); scores,spam=evaluate_scores(clf,prepared["X_held"],pred,meta["score_type"])
    saved=read_csv(path/"predictions.csv")
    require([r["entity_id"] for r in saved]==[r["entity_id"] for r in held] and all(r["split"]=="validation" for r in saved),"Saved predictions not Validation-only")
    require(all(a["true_label"]==b["label"] for a,b in zip(saved,held)),"Saved true labels mismatch")
    np.testing.assert_array_equal([r["predicted_label"] for r in saved],pred); np.testing.assert_allclose([float(r["score_value"]) for r in saved],scores)
    metrics=classification_metrics([r["label"] for r in held],pred,task["labels"],spam_scores=spam)
    require(all(meta["metrics"]["validation"][k]==v for k,v in metrics.items()),"Saved metrics mismatch")
    return {"model_id":meta["model_id"],"task_id":meta["task_id"],"run_id":meta["run_id"],**audit,"estimator_state_match":True,"reload_metrics_match":True,"test_ids":0}


def main():
    tasks,models,protocol=registries(); dataset=LockedDataset(dataset_version=protocol["dataset_version"])
    require(protocol["cv"]["folds"]==3 and protocol["baseline"]=={"variant":"basic","feature_id":"tfidf_word","context":False,"low_signal":"LS01"},"Protocol changed")
    inputs=audit_inputs(dataset); metadata_audit=audit_metadata_sources(dataset); provenance=dataset.provenance.copy()
    report_dir=ROOT/"reports/models_a"; prior_path=report_dir/"tuning_report.json"
    prior=json.loads(prior_path.read_text(encoding="utf-8")); prior_hash=digest(prior_path)
    require(all(prior[k]==v for k,v in provenance.items()),"Tuning dataset differs")
    tuned={(r["model_id"],r["task_id"]):r for r in prior["results"]}; require(len(tuned)==12,"Missing tuned settings")
    trials,fold_audits=compare_cv(dataset,tasks,models,protocol,tuned)
    require(len(trials)==60 and len(fold_audits)==90,"Incomplete feature matrix")
    winners=[min((t for t in trials if (t["model_id"],t["task_id"])==key),key=rank) for key in tuned]
    batch_id=uuid4().hex
    snapshot={"batch_id":batch_id,"created_at":datetime.now(timezone.utc).isoformat(),"selection_rule":RULE,"tuning_report_sha256":prior_hash,"winners":[{k:t[k] for k in ("model_id","task_id","feature_id","params","imbalance","cv_macro_f1_mean","cv_macro_f1_std")} for t in winners]}
    selection_path=ROOT/"artifacts/feature_a"/batch_id/"cv_selection.json"; write_json(selection_path,snapshot); selection_hash=digest(selection_path)
    results,validation_audits,summaries=[],[],[]
    for winner in winners:
        model_id,task_id=winner["model_id"],winner["task_id"]
        previous=tuned[model_id,task_id]
        path,meta=run(model_id,task_id,params=winner["params"],imbalance=winner["imbalance"],feature_id=winner["feature_id"])
        validation_audits.append(audit_winner(path,meta,tasks[task_id],dataset,winner))
        val=meta["metrics"]["validation"]; old=previous["validation"]
        if winner["feature_id"]=="tfidf_word": np.testing.assert_allclose(val["macro_f1"],old["macro_f1"],atol=1e-12)
        result={"winner":winner,"model_id":model_id,"task_id":task_id,"run_id":meta["run_id"],"word_tuned_run_id":previous["run_id"],"word_tuned_validation":old,"validation":val,"artifact_sha256":meta["artifact_sha256"],"test":None}
        results.append(result)
        summaries.append({"model_id":model_id,"task_id":task_id,"run_id":meta["run_id"],"dataset_version":dataset.version,"selected_feature":winner["feature_id"],"word_cv_macro_f1":previous["winner"]["cv_macro_f1_mean"],"selected_cv_macro_f1":winner["cv_macro_f1_mean"],"cv_std":winner["cv_macro_f1_std"],"word_validation_macro_f1":old["macro_f1"],"selected_validation_macro_f1":val["macro_f1"],"validation_delta":val["macro_f1"]-old["macro_f1"],"validation_accuracy":val["accuracy"],"feature_dimension":val["feature_dimension"],"pipeline_size_bytes":val["pipeline_size_bytes"],"fit_time_ms":val["fit_time_ms"],"evaluation_batch_ms":val["evaluation_batch_ms"]})
        print(f"VAL {task_id:20} {model_id:12} {winner['feature_id']:14} {old['macro_f1']:.4f} -> {val['macro_f1']:.4f} audit PASS",flush=True)
    require(raw_hashes()==ORIGINAL_HASHES and LockedDataset(dataset_version=dataset.version).provenance==provenance and digest(selection_path)==selection_hash and digest(prior_path)==prior_hash,"Inputs changed during experiment")
    selected={(w["model_id"],w["task_id"],w["feature_id"]) for w in winners}
    trial_csv=[{k:t[k] for k in ("model_id","task_id","feature_id","imbalance","cv_macro_f1_mean","cv_macro_f1_std","cv_accuracy_mean","cv_feature_dim_mean")} | {"params":json.dumps(t["params"],sort_keys=True),**{f"fold_{i}_macro_f1":m["macro_f1"] for i,m in enumerate(t["fold_metrics"])},"selected":(t["model_id"],t["task_id"],t["feature_id"]) in selected} for t in trials]
    write_csv(report_dir/"feature_trials.csv",trial_csv); write_csv(report_dir/"feature_summary.csv",summaries)
    sources=["ml/training/feature_experiments_a.py","ml/training/feature_audit.py","ml/training/features.py","ml/training/runner.py","ml/training/imbalance.py","ml/preprocessing/feature_pipeline.py","ml/training/tuning_a.py","configs/features.yaml","configs/experiments.yaml"]
    write_json(report_dir/"feature_experiment_report.json",{"batch_id":batch_id,**provenance,"source_sha256":{p:digest(ROOT/p) for p in sources},"tuning_report_sha256":prior_hash,"feature_order":list(FEATURE_ORDER),"selection":snapshot,"selection_sha256":selection_hash,"trial_count":len(trials),"cv_fit_count":len(trials)*3,"trials":trials,"results":results,"limitations":["Controlled comparison holds Word-TFIDF-tuned hyperparameters and imbalance policy constant, not separately optimized per feature.","Only CV-selected winners are evaluated on outer Validation; other feature scores are CV only.","TF-IDF hybrid blocks are concatenated without additional weights; MaxAbs metadata scaled on fold Train only.","Rare post positive sentiment and small classes remain uncertain; Test not evaluated."]})
    write_json(report_dir/"feature_experiment_leakage.json",{"status":"pass","batch_id":batch_id,**inputs,**metadata_audit,**provenance,"raw_unchanged":True,"inputs_unchanged":True,"test_evaluated":False,"selection_frozen_before_validation":True,"word_cv_control_matches_tuning":True,"cv_feature_audits":fold_audits,"cv_estimator_state_audits_passed":sum(x["estimator_state_audits"] for x in fold_audits),"validation_artifact_audits":validation_audits,"known_duplicate_limitation":"Reviewed duplicates stay grouped; semantic paraphrases cannot be ruled out."})
    print("60 feature comparisons, 180 CV fits, 90 feature audits, 12 winner Validation runs; PASS",flush=True)


if __name__=="__main__":main()

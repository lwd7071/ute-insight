"""Paired TCN01/TCN02 study for Owner A: fixed Word TF-IDF, 3 grouped folds."""
from collections import Counter
from datetime import datetime, timezone
from uuid import uuid4
import hashlib
import json
import re
import joblib
import numpy as np
from ml.preprocessing.data import ROOT, read_csv, write_csv, write_json, digest, raw_hashes
from ml.preprocessing.text import normalize, TOKEN, MARKER
from ml.preprocessing.verify import ORIGINAL_HASHES
from ml.training.config import registries, estimator_factory
from ml.training.data import LockedDataset, require
from ml.training.runner import prepare_partitions, evaluate_prepared, evaluate_scores, run
from ml.training.baseline_a import audit_inputs
from ml.training.tuning_a import audit_estimator
from ml.training.feature_audit import audit_feature_bundle
from ml.evaluation.metrics import classification_metrics

VARIANTS = ("basic", "teencode")
MODELS = ("naive_bayes", "knn")
SELECTION = "maximum mean 3-fold Macro F1; ties by lower std, then OFF"


def dict_hash(dictionary):
    return hashlib.sha256(json.dumps(dictionary,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def audit_seed_dictionary(full, seed):
    """Independently verify that all effective corpus-reviewed rules are absent."""
    reviewed=set(full["corpus_reviewed_safe_keys"])
    reviewed_context={r["id"] for r in full["contextual_rules"] if r.get("origin")=="train_review"}
    expected_safe={k:v for k,v in full["safe_mappings"].items() if k not in reviewed}
    expected_context=[r for r in full["contextual_rules"] if r.get("origin")!="train_review"]
    require(reviewed <= set(full["safe_mappings"]),"Missing corpus-reviewed mapping provenance")
    require(seed["safe_mappings"]==expected_safe and seed["contextual_rules"]==expected_context,"Seed dictionary contains unexpected rules")
    require(not reviewed.intersection(seed["safe_mappings"]) and not reviewed_context.intersection(r["id"] for r in seed["contextual_rules"]),"Corpus-reviewed rule leaked into CV")
    require(seed["elongated_aliases"]==full["elongated_aliases"] and not reviewed.intersection(seed["elongated_aliases"]),"Unexpected elongated aliases")
    require(seed["dictionary_version"]==full["dictionary_version"]+"-seed-only","Incorrect dictionary version")
    return {"dictionary_version":seed["dictionary_version"],"effective_dictionary_sha256":dict_hash(seed),"seed_safe_mapping_count":len(expected_safe),"seed_context_rule_count":len(expected_context),"seed_elongated_alias_count":len(seed["elongated_aliases"]),"corpus_safe_rules_removed":len(reviewed),"corpus_context_rules_removed":len(reviewed_context),"corpus_reviewed_rules_effective":0}


def audit_review_evidence(dataset):
    """Recount the existing dictionary-review evidence using locked Train only."""
    terms=Counter()
    for row in dataset.rows.values():
        if row["split"]=="train": terms.update(w.casefold() for w in TOKEN.findall(row["text_basic"]))
    evidence=read_csv(ROOT/"reports/train_teencode_candidates.csv")
    require(all(int(r["train_count"])==terms[r["token"]] for r in evidence),"Review candidate counts differ from Train-only recomputation")
    return {"review_evidence_sha256":digest(ROOT/"reports/train_teencode_candidates.csv"),"candidate_token_counts_verified":len(evidence),"review_source_policy":"documented Train-only review; counts recomputed, historical manual rule selection provenance not independently reconstructable"}


def audit_normalized_rows(dataset, task, rows, dictionary, *, cv):
    """Reconstruct ON text from basic text; prove CV never consumes full-Train text_clean."""
    matched=changed=0
    full_review=set(dataset.dictionary["corpus_reviewed_safe_keys"])
    blocked={"token:"+k for k in full_review}|{r["id"] for r in dataset.dictionary["contextual_rules"] if r.get("origin")=="train_review"}
    for row in rows:
        source=dataset.rows[(task["entity"],row["entity_id"])]
        require(row["text_basic"]==source["text_basic"] and row["label"]==source[task["target"]],"Basic source or target changed")
        clean,rules=normalize(row["text_basic"],dictionary)
        require(clean==row["text_clean"] and len(rules)==int(row["teencode_match_count"]),"Normalization differs from declared dictionary")
        require(int(row["negation_count"])==len(re.findall(r"\b(?:không|chưa|chẳng|đừng)\b",clean,re.I)),"Negation metadata differs")
        require([m.group() for m in MARKER.finditer(row["text_basic"])]==[m.group() for m in MARKER.finditer(clean)],"Marker changed during normalization")
        if cv: require(not blocked.intersection(rules),"Corpus-reviewed rule used inside CV")
        matched+=bool(rules); changed+=clean!=row["text_basic"]
    return {"rows_verified":len(rows),"rule_matched_rows":matched,"text_changed_rows":changed,"normalization_source":"text_basic","cv_full_train_text_clean_used":False if cv else None}


def group_metrics(rows, predictions, labels):
    """Group both variants by the same ON rule-match flag; no text exported."""
    require([r["entity_id"] for r in rows]==[p["entity_id"] for p in predictions],"Subgroup order mismatch")
    result={}
    for name, matched in (("rule_matched",True),("no_rule_match",False)):
        group=[p for r,p in zip(rows,predictions) if bool(int(r["teencode_match_count"]))==matched]
        if not group:
            result[name]={"count":0,"metrics":None}; continue
        result[name]={"count":len(group),"metrics":classification_metrics([p["true_label"] for p in group],[p["predicted_label"] for p in group],labels)}
    return result


def transitions(rows,off,on):
    require([p["entity_id"] for p in off]==[p["entity_id"] for p in on]==[r["entity_id"] for r in rows],"Paired comparisons differ in IDs")
    counts={"corrected":0,"regressed":0,"both_correct":0,"both_wrong":0,"changed_prediction":0}
    for a,b in zip(off,on):
        require(a["true_label"]==b["true_label"],"Paired true labels differ")
        x=a["predicted_label"]==a["true_label"]; y=b["predicted_label"]==b["true_label"]
        counts["both_correct" if x and y else "corrected" if y else "regressed" if x else "both_wrong"]+=1
        counts["changed_prediction"]+=a["predicted_label"]!=b["predicted_label"]
    return counts


def choose(trial):
    return (-trial["cv_macro_f1_mean"],trial["cv_macro_f1_std"],VARIANTS.index(trial["variant"]))


def cv_pairs(dataset,tasks,models,protocol,tuned):
    trials=[]; selected=[]; audits=[]; seed=protocol["seed"]
    for task_id,task in tasks.items():
        metrics={(m,v):[] for m in MODELS for v in VARIANTS}; predictions={(m,v):[] for m in MODELS for v in VARIANTS}; oof=[]
        outer_train={eid for (kind,eid),r in dataset.manifest.items() if kind==task["entity"] and r["split"]=="train"}
        for fold in range(3):
            fit,held,dictionary=dataset.partitions(task_id,task,fold=fold)
            a,b=({r["entity_id"] for r in rows} for rows in (fit,held))
            require(a|b==outer_train and not a&b and all(r["split"]=="cv_validation" for r in held),"CV fold outside locked Train")
            seed_audit=audit_seed_dictionary(dataset.dictionary,dictionary)
            row_audits={"fit":audit_normalized_rows(dataset,task,fit,dictionary,cv=True),"held":audit_normalized_rows(dataset,task,held,dictionary,cv=True)}
            oof.extend(held)
            for variant in VARIANTS:
                prepared=prepare_partitions(fit,held,feature_id="tfidf_word",variant=variant,context=False)
                feat_audit=audit_feature_bundle(prepared,fit,held,feature_id="tfidf_word",variant=variant)
                for model_id in MODELS:
                    setting=tuned[model_id,task_id]["winner"]
                    _,estimator,m,pred=evaluate_prepared(estimator_factory(model_id,models),setting["params"],seed,task,prepared,score_type=models[model_id]["score_type"],imbalance=setting["imbalance"])
                    audit_estimator(model_id,estimator,prepared,setting["imbalance"],seed,m["imbalance_adjustment"])
                    require([p["entity_id"] for p in pred]==[r["entity_id"] for r in held] and all(p["split"]=="cv_validation" for p in pred),"CV predictions outside held fold")
                    metrics[model_id,variant].append(m); predictions[model_id,variant].extend(pred)
                audits.append({"task_id":task_id,"fold":fold,"variant":variant,**feat_audit,"dictionary":seed_audit,"normalization":row_audits,"estimator_state_audits":2,"outer_validation_or_test_ids":0})
        require(len(oof)==len(outer_train) and {r["entity_id"] for r in oof}==outer_train,"OOF coverage mismatch")
        for model_id in MODELS:
            setting=tuned[model_id,task_id]["winner"]; pair=[]
            for variant in VARIANTS:
                m=metrics[model_id,variant]; pred=predictions[model_id,variant]; scores=[x["macro_f1"] for x in m]
                if variant=="basic": np.testing.assert_allclose(scores,[x["macro_f1"] for x in setting["fold_metrics"]],atol=1e-12)
                t={"model_id":model_id,"task_id":task_id,"variant":variant,"experiment_id":"TCN01" if variant=="basic" else "TCN02","params":setting["params"],"imbalance":setting["imbalance"],"cv_macro_f1_mean":float(np.mean(scores)),"cv_macro_f1_std":float(np.std(scores)),"fold_metrics":m,"oof_subgroups":group_metrics(oof,pred,task["labels"])}
                pair.append(t); trials.append(t)
            winner=min(pair,key=choose)
            select={"model_id":model_id,"task_id":task_id,"selected_variant":winner["variant"],"off_cv":pair[0],"on_cv":pair[1],"cv_paired_transitions":transitions(oof,predictions[model_id,"basic"],predictions[model_id,"teencode"])}
            selected.append(select)
            print(f"CV {task_id:20} {model_id:12}: OFF={pair[0]['cv_macro_f1_mean']:.4f} ON={pair[1]['cv_macro_f1_mean']:.4f} select={winner['variant']} audit PASS",flush=True)
    return trials,selected,audits


def audit_saved(path,meta,task,dataset,variant):
    fit,held,dictionary=dataset.partitions(meta["task_id"],task)
    require(meta["feature_id"]=="tfidf_word" and meta["teencode_enabled"]==(variant=="teencode") and not meta["context_required"] and meta["metrics"]["test"] is None,"Validation protocol mismatch")
    require(all(meta[k]==v for k,v in dataset.provenance.items()) and digest(path/"pipeline.joblib")==meta["artifact_sha256"],"Artifact provenance mismatch")
    bundle=joblib.load(path/"pipeline.joblib"); tr,clf=bundle["features"],bundle["estimator"]
    require(bundle["dictionary"]==dictionary,"Saved dictionary differs from locked full Train reviewed dictionary")
    prepared={"transformer":tr,"X_train":tr.transform(fit),"X_held":tr.transform(held),"y_train":np.asarray([r["label"] for r in fit])}
    audit=audit_feature_bundle(prepared,fit,held,feature_id="tfidf_word",variant=variant)
    audit_estimator(meta["model_id"],clf,prepared,meta["imbalance_policy"],meta["seed"],meta["metrics"]["validation"]["imbalance_adjustment"])
    pred=clf.predict(prepared["X_held"]); scores,spam=evaluate_scores(clf,prepared["X_held"],pred,meta["score_type"])
    saved=read_csv(path/"predictions.csv")
    require([r["entity_id"] for r in saved]==[r["entity_id"] for r in held] and all(r["split"]=="validation" and r["true_label"]==h["label"] for r,h in zip(saved,held)),"Invalid saved predictions")
    np.testing.assert_array_equal([r["predicted_label"] for r in saved],pred); np.testing.assert_allclose([float(r["score_value"]) for r in saved],scores)
    m=classification_metrics([r["label"] for r in held],pred,task["labels"],spam_scores=spam)
    require(all(meta["metrics"]["validation"][k]==v for k,v in m.items()),"Reload metrics mismatch")
    return {"run_id":meta["run_id"],"model_id":meta["model_id"],"task_id":meta["task_id"],"variant":variant,**audit,"dictionary_sha256":dict_hash(dictionary),"normalization_fit":audit_normalized_rows(dataset,task,fit,dictionary,cv=False),"normalization_held":audit_normalized_rows(dataset,task,held,dictionary,cv=False),"estimator_state_match":True,"reload_metrics_match":True,"test_ids":0},held,saved


def main():
    tasks,models,protocol=registries(); dataset=LockedDataset(dataset_version=protocol["dataset_version"])
    require(protocol["cv"]["folds"]==3 and protocol["baseline"]=={"variant":"basic","feature_id":"tfidf_word","context":False,"low_signal":"LS01"},"Protocol changed")
    inputs=audit_inputs(dataset); review=audit_review_evidence(dataset); provenance=dataset.provenance.copy()
    report_dir=ROOT/"reports/models_a"; prior_path=report_dir/"tuning_report.json"; feature_path=report_dir/"feature_experiment_report.json"
    prior=json.loads(prior_path.read_text(encoding="utf-8")); prior_hash=digest(prior_path); feature_hash=digest(feature_path)
    require(all(prior[k]==v for k,v in provenance.items()),"Tuning snapshot differs")
    tuned={(r["model_id"],r["task_id"]):r for r in prior["results"]}; require(len(tuned)==12,"Missing tuned configurations")
    trials,selections,audits=cv_pairs(dataset,tasks,models,protocol,tuned)
    require(len(trials)==24 and len(selections)==12 and len(audits)==36,"Incomplete TCN matrix")
    batch_id=uuid4().hex; snapshot={"batch_id":batch_id,"created_at":datetime.now(timezone.utc).isoformat(),"selection_rule":SELECTION,"feature_id":"tfidf_word","cv_dictionary_policy":"independent_seed","outer_validation_dictionary_policy":"full_train_reviewed","winners":[{k:s[k] for k in ("model_id","task_id","selected_variant")} for s in selections]}
    snapshot_path=ROOT/"artifacts/teencode_a"/batch_id/"cv_selection.json"; write_json(snapshot_path,snapshot); snapshot_hash=digest(snapshot_path)
    results=[]; summaries=[]; val_audits=[]
    for s in selections:
        model_id,task_id=s["model_id"],s["task_id"]; task=tasks[task_id]; setting=tuned[model_id,task_id]["winner"]
        val_pair={}; preds={}
        # Both predeclared variants are evaluated, not used to alter CV selection.
        for variant in VARIANTS:
            path,meta=run(model_id,task_id,params=setting["params"],imbalance=setting["imbalance"],feature_id="tfidf_word",variant=variant)
            audit,held,pred=audit_saved(path,meta,task,dataset,variant); val_audits.append(audit); preds[variant]=pred
            m=meta["metrics"]["validation"]
            if variant=="basic": np.testing.assert_allclose(m["macro_f1"],tuned[model_id,task_id]["validation"]["macro_f1"],atol=1e-12)
            val_pair[variant]={"run_id":meta["run_id"],"artifact_sha256":meta["artifact_sha256"],"metrics":m,"subgroups":group_metrics(held,pred,task["labels"]),"test":None}
        off=s["off_cv"]["cv_macro_f1_mean"]; on=s["on_cv"]["cv_macro_f1_mean"]; off_val=val_pair["basic"]["metrics"]["macro_f1"]; on_val=val_pair["teencode"]["metrics"]["macro_f1"]
        results.append({**s,"validation":val_pair,"validation_paired_transitions":transitions(held,preds["basic"],preds["teencode"])})
        summaries.append({"model_id":model_id,"task_id":task_id,"dataset_version":dataset.version,"feature_id":"tfidf_word","cv_off_macro_f1":off,"cv_on_macro_f1":on,"cv_delta":on-off,"selected_variant":s["selected_variant"],"validation_off_macro_f1":off_val,"validation_on_macro_f1":on_val,"validation_delta":on_val-off_val,"validation_off_run_id":val_pair["basic"]["run_id"],"validation_on_run_id":val_pair["teencode"]["run_id"],"cv_rule_matched_count":s["on_cv"]["oof_subgroups"]["rule_matched"]["count"],"validation_rule_matched_count":val_pair["teencode"]["subgroups"]["rule_matched"]["count"]})
        print(f"VAL {task_id:20} {model_id:12}: OFF={off_val:.4f} ON={on_val:.4f} audit PASS",flush=True)
    require(raw_hashes()==ORIGINAL_HASHES and LockedDataset(dataset_version=dataset.version).provenance==provenance and digest(snapshot_path)==snapshot_hash and digest(prior_path)==prior_hash and digest(feature_path)==feature_hash,"Input changed during experiment")
    selected={(s["model_id"],s["task_id"],s["selected_variant"]) for s in selections}
    trial_csv=[{k:t[k] for k in ("model_id","task_id","variant","experiment_id","imbalance","cv_macro_f1_mean","cv_macro_f1_std")} | {"params":json.dumps(t["params"],sort_keys=True),**{f"fold_{i}_macro_f1":m["macro_f1"] for i,m in enumerate(t["fold_metrics"])},"selected":(t["model_id"],t["task_id"],t["variant"]) in selected} for t in trials]
    write_csv(report_dir/"teencode_trials.csv",trial_csv); write_csv(report_dir/"teencode_summary.csv",summaries)
    sources=["ml/training/teencode_experiments_a.py","ml/training/data.py","ml/training/runner.py","ml/training/feature_audit.py","ml/training/imbalance.py","ml/preprocessing/text.py","ml/preprocessing/feature_pipeline.py","configs/teencode.json","configs/features.yaml","configs/experiments.yaml"]
    write_json(report_dir/"teencode_report.json",{"batch_id":batch_id,**provenance,"source_sha256":{p:digest(ROOT/p) for p in sources},"tuning_report_sha256":prior_hash,"feature_report_sha256":feature_hash,"selection":snapshot,"selection_sha256":snapshot_hash,"trial_count":24,"cv_fit_count":72,"validation_fit_count":24,"results":results,"limitations":["Controlled Word TF-IDF TCN01/TCN02, not a joint feature/teencode search; prior feature winner remains separate.","CV ON uses independent seed-only rules; outer Validation ON uses full Train reviewed rules, so the two effects are not strictly identical.","Subgroups are defined by ON rule matches for both variants; fixed-label macro metrics include zero for missing support and are not stable for tiny groups.","Paired errors are observed prediction changes, not proof a specific normalization is wrong. Manual semantic error review remains separate.","Test remains locked; no final model freeze."]})
    write_json(report_dir/"teencode_leakage.json",{"status":"pass","batch_id":batch_id,**inputs,**review,**provenance,"raw_unchanged":True,"inputs_unchanged":True,"test_evaluated":False,"selection_frozen_before_validation":True,"word_off_cv_control_matches_tuning":True,"cv_feature_dictionary_audits":audits,"cv_estimator_state_audits_passed":sum(a["estimator_state_audits"] for a in audits),"validation_artifact_audits":val_audits,"known_duplicate_limitation":"Reviewed duplicates stay grouped; semantic paraphrases cannot be ruled out."})
    print("24 TCN variants, 72 CV fits, 36 dictionary/feature audits, 24 Validation runs; PASS",flush=True)


if __name__=="__main__":main()

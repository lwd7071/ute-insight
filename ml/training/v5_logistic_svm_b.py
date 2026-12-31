"""Member B: V5 public LR/LinearSVM, grouped CV then frozen Validation.
Only PublicV5 Train/Validation, no Test input. Separate outputs preserve V1.
"""
import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import warnings
from itertools import product

import joblib
import numpy as np
import sklearn
import scipy
from threadpoolctl import threadpool_limits
from sklearn.exceptions import ConvergenceWarning

from ml.preprocessing.data import ROOT, digest, read_csv, write_csv, write_json
from ml.preprocessing.text import features, independent_seed, load_dictionary, normalize
from ml.training.config import default_params, estimator_factory, registries, read_yaml
from ml.training.data import require
from ml.training.public_v5 import PublicV5, PUBLIC_V5
from ml.training.runner import prepare_partitions, evaluate_prepared
from ml.training.feature_audit import FEATURE_ORDER, audit_feature_bundle
from ml.evaluation.metrics import classification_metrics

MODELS = ("logistic_regression", "svm")
RULE = "Converged; highest mean grouped Train CV Macro F1; lower SD; lower synthetic dose; simpler features; stable ID"
V1 = ROOT / "reports/models_b/provisional_config_b.json"

def stable(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]

def config(params, feature="tfidf_word", variant="basic", context=False, synthetic_percent=0):
    return dict(params=dict(params), feature=feature, variant=variant, context=bool(context),
                synthetic_percent=synthetic_percent, imbalance="none")

def rank(t):
    c=t["candidate"]
    return (not t["converged"], -t["cv_macro_f1"], t["cv_std"], c["synthetic_percent"],
            FEATURE_ORDER.index(c["feature"]), c["context"], c["variant"]!="basic", t["candidate_id"])

def choose(trials):
    winner=min(trials,key=rank)
    require(winner["converged"], "No converged candidate")
    return winner

def atomic(path, value):
    temp=path.with_suffix(".tmp")
    write_json(temp,value)
    temp.replace(path)

def stamp():
    return datetime.now(timezone.utc).isoformat()

class Experiment:
    def __init__(self, data, dictionary, task_id, task, models, protocol, output):
        self.data, self.dictionary, self.task_id, self.task = data, dictionary, task_id, task
        self.models,self.protocol,self.output=models,protocol,output
        self.cache=OrderedDict()
        self.trials={m:{} for m in MODELS}
        self.synthetic_eligible={eid for rows in data.synthetic.values() for eid,r in rows.items()
                                 if r["sentiment_eligible"]=="1"}

    def prepare(self,c,fold):
        key=(c["feature"],c["variant"],c["context"],c["synthetic_percent"],fold)
        if key not in self.cache:
            fit,held,count=self.data.partitions(self.task_id,self.task,context=c["context"],dictionary=self.dictionary,
                                               fold=fold,synthetic_percent=c["synthetic_percent"])
            # Preserve the fixed dose ordering/cap. Drop ineligible sentiment synthetic rows
            # after selecting the prefix, without replacing them with later samples.
            n_before=len(fit)
            if self.task_id.endswith("_sentiment"):
                fit=[r for r in fit if r["is_synthetic"]=="0" or r["entity_id"] in self.synthetic_eligible]
            count={**count,"synthetic_fit":sum(r["is_synthetic"]=="1" for r in fit),
                   "synthetic_ineligible_excluded":n_before-len(fit)}
            require(all(r["split"]=="train" for r in fit) and
                    all(r["is_synthetic"]=="0" for r in held) and
                    not ({r["split_group_id"] for r in fit}&{r["split_group_id"] for r in held}),
                    "Invalid fold boundary")
            if c["feature"]=="tfidf_meta":
                for r in fit+held:
                    _,rules=normalize(r["text_basic"],self.dictionary,enabled=c["variant"]=="teencode")
                    r.update(features(r["text_basic"],r["text_clean"],rules))
            p=prepare_partitions(fit,held,feature_id=c["feature"],variant=c["variant"],context=c["context"])
            self.cache[key]=(p,count,fit,held)
            while len(self.cache)>3:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def evaluate(self,m,c,fold,*,audit=False):
        p,count,fit,held=self.prepare(c,fold)
        if audit:
            verified=audit_feature_bundle(p,fit,held,feature_id=c["feature"],variant=c["variant"],context=c["context"])
        else:
            verified=None
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always",ConvergenceWarning)
            tr,est,metrics,preds=evaluate_prepared(estimator_factory(m,self.models),c["params"],self.protocol["seed"],
                    self.task,p,score_type=self.models[m]["score_type"],imbalance=c["imbalance"])
        n=np.asarray(est.n_iter_).reshape(-1)
        converged=not any(issubclass(w.category,ConvergenceWarning) for w in notes) and bool(np.all(n<est.max_iter))
        require(np.isfinite(est.coef_).all() and np.isfinite(est.intercept_).all(),"Nonfinite coefficients")
        require(set(est.classes_)==set(self.task["labels"]),"Missing fitted class")
        require(all(r["split"]==("validation" if fold is None else "cv_validation") for r in preds),
                "Invalid scored split")
        result={"fold":fold,"metrics":metrics,**count,"converged":converged,"iterations":n.tolist(),
                "convergence_warnings":[str(w.message) for w in notes if issubclass(w.category,ConvergenceWarning)]}
        if verified:
            result["feature_audit"]=verified
        return result,tr,est,preds

    def trial(self,m,c,stage):
        cid=stable(c)
        trials=self.trials[m]
        if cid not in trials:
            require(len(trials)<self.protocol["cv"]["max_trials_per_model_task"],"CV budget exceeded")
            runs=[self.evaluate(m,c,f)[0] for f in range(3)]
            scores=[r["metrics"]["macro_f1"] for r in runs]
            trials[cid]={"candidate_id":cid,"candidate":c,"stages":[],"cv_macro_f1":float(np.mean(scores)),
                         "cv_std":float(np.std(scores)),"cv_accuracy":float(np.mean([r["metrics"]["accuracy"] for r in runs])),
                         "converged":all(r["converged"] for r in runs),"runs":runs}
            print(f"  {m}/{self.task_id} {len(trials):02d} {stage}: {trials[cid]['cv_macro_f1']:.4f}",flush=True)
        t=trials[cid]
        if stage not in t["stages"]:
            t["stages"].append(stage)
        return t

    def search(self,m,old):
        prev=config(old["params"],old["feature_id"],old["variant"],old["context"])
        fixed=self.trial(m,prev,"v1_fixed")
        base=default_params(ROOT,m)
        grid=read_yaml(ROOT/"configs/models"/f"{m}.yaml")["search_space"]
        hyper=choose([self.trial(m,config({**base,"C":C,"class_weight":w}),"hyperparameter")
                      for C,w in product(grid["C"],grid["class_weight"])])
        params=hyper["candidate"]["params"]
        feature_winner=choose([self.trial(m,config(params,f),"feature_ablation") for f in FEATURE_ORDER])
        # TCN01 and TCN02: identical Word TF-IDF/params/context; only seed normalization varies.
        for variant in ("basic","teencode"):
            self.trial(m,config(params,"tfidf_word",variant),"tcn_word_control")
        f=feature_winner["candidate"]["feature"]
        variant_winner=choose([self.trial(m,config(params,f,v),"teencode_ablation") for v in ("basic","teencode")])
        if self.task["entity"]=="comment":
            v=variant_winner["candidate"]["variant"]
            for ctx in (False,True):
                self.trial(m,config(params,f,v,ctx),"context_ablation")
        real=choose([t for t in self.trials[m].values() if t["candidate"]["synthetic_percent"]==0])
        rc=real["candidate"]
        aug=choose([self.trial(m,{**rc,"synthetic_percent":dose},"synthetic_dose") for dose in (25,50,100)])
        final=choose([real,aug])
        fallback=None
        if final["candidate"]["context"]:
            # Controlled context-off fit with the same selected configuration.
            fallback=self.trial(m,{**final["candidate"],"context":False},"context_fallback")
        return {"model_id":m,"task_id":self.task_id,"v1_fixed":fixed["candidate_id"],
                "real":real["candidate_id"],"augmented":aug["candidate_id"],"selected":final["candidate_id"],
                "context_fallback":fallback["candidate_id"] if fallback and fallback["converged"] else None,
                "trials":list(self.trials[m].values())}

    def outer(self,m,t,release_sha,local):
        c=t["candidate"]; target=local/m/self.task_id/t["candidate_id"]
        result,tr,est,preds=self.evaluate(m,c,None,audit=True)
        require(result["converged"],"Frozen configuration did not converge on Validation")
        target.mkdir(parents=True,exist_ok=False)
        art=target/"pipeline.joblib"
        joblib.dump({"features":tr,"estimator":est,"dictionary":self.dictionary,"model_id":m,
                     "task_id":self.task_id,"labels":self.task["labels"],"score_type":self.models[m]["score_type"]},art,compress=3)
        # Verify trusted local serialization and complete heldout prediction replay.
        p,_,_,held=self.prepare(c,None)
        restored=joblib.load(art)
        predicted=restored["estimator"].predict(restored["features"].transform(held))
        np.testing.assert_array_equal(predicted,[r["predicted_label"] for r in preds])
        result["metrics"]["pipeline_size_bytes"]=art.stat().st_size
        common={"dataset_version":self.data.manifest["dataset_version"],"test_evaluated":False,
                "model_id":m,"task_id":self.task_id,**c,"dataset_release_sha256":release_sha}
        write_csv(target/"predictions.csv",preds)
        val={**common,"mode":"validation","runs":[result],"macro_f1":result["metrics"]["macro_f1"],
             "artifact_sha256":digest(art)}
        write_json(target/"metrics.json",val)
        cvdir=target/"cv"
        write_json(cvdir/"metrics.json",{**common,"mode":"cv","runs":t["runs"],"macro_f1":t["cv_macro_f1"]})
        return {"candidate_id":t["candidate_id"],"config":c,"cv_macro_f1":t["cv_macro_f1"],
                "cv_std":t["cv_std"],"validation":result,"artifact_sha256":val["artifact_sha256"],
                "artifact_dir":target.relative_to(ROOT).as_posix(),"reloaded_prediction_match":True}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"artifacts/public_v5_b/run_20270101")
    parser.add_argument("--report",type=Path,default=ROOT/"reports/models_b/v5_public")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    out,report=args.output.resolve(),args.report.resolve()
    require(out.is_relative_to(ROOT/"artifacts") and report.is_relative_to(ROOT/"reports/models_b"),"Wrong owner output")
    require(not (report/"summary.csv").exists(),"Report already complete; use a new output and report")
    out.mkdir(parents=True,exist_ok=args.resume);report.mkdir(parents=True,exist_ok=True)
    tasks,models,protocol=registries()
    require(not protocol["test"]["enabled"],"Test lock disabled")
    data=PublicV5()
    dictionary=independent_seed(load_dictionary(ROOT/"configs/teencode.json"))
    release_sha=digest(PUBLIC_V5/"release.json")
    old=json.loads(V1.read_text(encoding="utf-8-sig"))
    prior={(r["model_id"],r["task_id"]):r for r in old["configurations"]}
    require(set(prior)==set(product(MODELS,tasks)),"Incomplete V1 configs")
    pin_paths=[Path(__file__),V1,ROOT/"configs/experiments.yaml",ROOT/"configs/teencode.json",
               ROOT/"configs/features.yaml",ROOT/"configs/tasks.yaml",ROOT/"ml/training/public_v5.py",
               ROOT/"ml/training/runner.py",ROOT/"ml/training/features.py"]+[
               ROOT/"ml/models"/f"{m}.py" for m in MODELS]+[ROOT/"configs/models"/f"{m}.yaml" for m in MODELS]
    plan={"dataset_version":data.manifest["dataset_version"],"release_sha256":release_sha,
          "release_csv_sha256":data.manifest["csv_sha256"],"counts":data.manifest["counts"],
          "source_hashes":{str(p.relative_to(ROOT)):digest(p) for p in pin_paths},
          "environment":{"python":platform.python_version(),"sklearn":sklearn.__version__,"numpy":np.__version__,
                         "scipy":scipy.__version__,"joblib":joblib.__version__},
          "selection_rule":RULE,"seed":protocol["seed"],"folds":3,"max_trials_per_pair":protocol["cv"]["max_trials_per_model_task"],
          "test_evaluated":False,"synthetic_policy":"fixed capped dose; eligible sentiment samples only; heldout always real",
          "meta_policy":"derive metadata only from V5 public row text; cannot restore private V1 metadata"}
    if (out/"plan.json").exists():
        require(args.resume and json.loads((out/"plan.json").read_text(encoding="utf-8"))==plan,"Plan changed")
    else:
        atomic(out/"plan.json",plan)
    print("V5 release checked; Test locked; grouped CV only",flush=True)
    decisions=[]; outputs=[]
    with threadpool_limits(limits=1):
        for task_id,task in tasks.items():
            ex=Experiment(data,dictionary,task_id,task,models,protocol,out)
            for model_id in MODELS:
                ck=out/f"cv_{model_id}_{task_id}.json"
                if ck.exists():
                    d=json.loads(ck.read_text(encoding="utf-8"))
                else:
                    d=ex.search(model_id,prior[model_id,task_id])
                    atomic(ck,d)
                decisions.append(d)
                print(f"CV FREEZE {model_id}/{task_id}: {len(d['trials'])} trials; selected {d['selected']}",flush=True)
        # No outer Validation until every pair's CV selection has been written.
        freeze={"plan":plan,"decisions":[{k:v for k,v in d.items() if k!="trials"} for d in decisions]}
        atomic(out/"freeze.json",freeze)
        print("ALL 12 CONFIGURATIONS FROZEN FOR PROVISIONAL VALIDATION",flush=True)
        for d in decisions:
            m,tid=d["model_id"],d["task_id"]
            ck=out/f"validation_{m}_{tid}.json"
            if ck.exists():
                outputs.append(json.loads(ck.read_text(encoding="utf-8")))
                continue
            ex=Experiment(data,dictionary,tid,tasks[tid],models,protocol,out)
            lookup={t["candidate_id"]:t for t in d["trials"]}
            ids=list(dict.fromkeys(d[k] for k in ("v1_fixed","real","augmented","selected","context_fallback") if d[k]))
            outer={}
            for cid in ids:
                outer[cid]=ex.outer(m,lookup[cid],release_sha,out/"runs")
            result={"model_id":m,"task_id":tid,**{k:outer[d[k]] if d[k] else None for k in
                    ("v1_fixed","real","augmented","selected","context_fallback")}}
            atomic(ck,result);outputs.append(result)
            print(f"VALIDATION {m}/{tid}: fixed {result['v1_fixed']['validation']['metrics']['macro_f1']:.4f}, real {result['real']['validation']['metrics']['macro_f1']:.4f}, augmented {result['augmented']['validation']['metrics']['macro_f1']:.4f}, selected {result['selected']['validation']['metrics']['macro_f1']:.4f}",flush=True)
    rows=[];class_rows=[];trials=[]
    for d,res in zip(decisions,outputs):
        m,tid=d["model_id"],d["task_id"]
        selected=res["selected"];c=selected["config"];metric=selected["validation"]["metrics"]
        row={"model_id":m,"task_id":tid,"v1_config_v5_val_f1":res["v1_fixed"]["validation"]["metrics"]["macro_f1"],
             "v5_real_cv_f1":res["real"]["cv_macro_f1"],"v5_real_val_f1":res["real"]["validation"]["metrics"]["macro_f1"],
             "v5_aug_cv_f1":res["augmented"]["cv_macro_f1"],"v5_aug_val_f1":res["augmented"]["validation"]["metrics"]["macro_f1"],
             "selected_cv_f1":selected["cv_macro_f1"],"selected_val_f1":metric["macro_f1"],
             "selected_accuracy":metric["accuracy"],"selected_weighted_f1":metric["weighted_f1"],
             "feature":c["feature"],"variant":c["variant"],"context":c["context"],"C":c["params"]["C"],
             "class_weight":c["params"]["class_weight"],"synthetic_percent":c["synthetic_percent"],
             "synthetic_fit":selected["validation"]["synthetic_fit"],"trials":len(d["trials"]),"test_evaluated":False}
        rows.append(row)
        for t in d["trials"]:
            trials.append({"model_id":m,"task_id":tid,"candidate_id":t["candidate_id"],"stages":";".join(t["stages"]),
                           "cv_macro_f1":t["cv_macro_f1"],"cv_std":t["cv_std"],"cv_accuracy":t["cv_accuracy"],
                           **{k:v for k,v in t["candidate"].items() if k!="params"},"params":json.dumps(t["candidate"]["params"],sort_keys=True),
                           "converged":t["converged"]})
    write_csv(report/"summary.csv",rows)
    write_csv(report/"cv_trials.csv",trials)
    write_json(report/"cv_selections.json",freeze)
    write_json(report/"validation_report.json",{"plan":plan,"results":outputs})
    write_json(out/"selected_paths_b.json",[{"cv_dir":r["selected"]["artifact_dir"]+"/cv",
                  "validation_dir":r["selected"]["artifact_dir"]} for r in outputs])
    print(f"COMPLETE {len(rows)} pairs, {len(trials)} CV configs, {len(trials)*3} fits; Test untouched",flush=True)

if __name__=="__main__":
    main()

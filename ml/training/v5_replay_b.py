"""Refit Owner B's frozen Public V5 selections and context fallback, no Test or tuning."""
import argparse
import json
from pathlib import Path
from statistics import mean, pstdev
from threadpoolctl import threadpool_limits
from ml.preprocessing.data import ROOT
from ml.preprocessing.text import independent_seed, load_dictionary
from ml.registry.v5 import provenance, write_run, write_selection, json_atomic
from ml.registry.registry import report_digest_matches
from ml.training.config import registries
from ml.training.public_v5 import PublicV5, PUBLIC_V5
from ml.training.v5_logistic_svm_b import Experiment, stable
from ml.training.data import require

REPORTED=ROOT/"reports/models_b/v5_public/validation_report.json"
SELECTION=ROOT/"reports/models_b/v5_public/provisional_config_b_v5.json"

def replay(output):
    output=Path(output).resolve()
    require(output.is_relative_to(ROOT/"artifacts") and not output.exists(),"Use a new local artifacts directory")
    report=json.loads(REPORTED.read_text(encoding="utf-8-sig"))
    choice=json.loads(SELECTION.read_text(encoding="utf-8-sig"))
    dataset=PublicV5(); pins=provenance()
    tasks,models,protocol=registries()
    require(protocol["test"]["enabled"] is False and choice["test_enabled"] is False
            and report["plan"]["test_evaluated"] is False,"Test locked")
    require(report["plan"]["release_csv_sha256"]==dataset.manifest["csv_sha256"] and
            report_digest_matches((PUBLIC_V5/"release.json").read_bytes(),report["plan"]["release_sha256"]),
            "Owner B report differs from pinned V5 release")
    config={(r["model_id"],r["task_id"]):r for r in choice["configurations"]}
    require(set(config)=={(m,t) for m in ("logistic_regression","svm") for t in tasks},"Incomplete B selection")
    dictionary=independent_seed(load_dictionary(ROOT/"configs/teencode.json"))
    output.mkdir(parents=True)
    rows=[]; selected=[]
    with threadpool_limits(limits=1):
        for item in report["results"]:
            m,t=item["model_id"],item["task_id"]; frozen=config[m,t]
            ex=Experiment(dataset,dictionary,t,tasks[t],models,protocol,output)
            def refit(source,fallback):
                c=source["config"]
                require(stable(c)==source["candidate_id"],"Candidate digest mismatch")
                if not fallback:
                    require(source["candidate_id"]==frozen["candidate_id"] and
                            all(c[k]==frozen[k] for k in ("params","feature","variant","context","synthetic_percent","imbalance")),
                            "Selection differs from frozen report")
                folds=[ex.evaluate(m,c,f)[0] for f in range(3)]
                v,tr,est,preds=ex.evaluate(m,c,None,audit=True)
                require(all(x["converged"] for x in [*folds,v]),"Frozen model did not converge")
                cv={"cv_macro_f1":mean(q["metrics"]["macro_f1"] for q in folds),
                    "cv_accuracy":mean(q["metrics"]["accuracy"] for q in folds),
                    "cv_std":pstdev(q["metrics"]["macro_f1"] for q in folds)}
                metric={**v["metrics"],**{k:v[k] for k in ("real_fit","synthetic_fit","synthetic_held","synthetic_ineligible_excluded")}}
                require(v["synthetic_fit"]==source["validation"]["synthetic_fit"],
                        "Synthetic eligibility/count mismatch")
                cfg,meta=write_run(output,model_id=m,task_id=t,candidate=c,transformer=tr,
                    estimator=est,metrics=metric,predictions=preds,dictionary=dictionary,pins=pins,
                    seed=protocol["seed"],cv=cv,fallback=fallback)
                evidence={"model_id":m,"task_id":t,"fallback":fallback,
                    "candidate_id":source["candidate_id"],"run_id":cfg["run_id"],
                    "reported_cv_macro_f1":source["cv_macro_f1"],"local_cv_macro_f1":cv["cv_macro_f1"],
                    "reported_validation_macro_f1":source["validation"]["metrics"]["macro_f1"],
                    "local_validation_macro_f1":metric["macro_f1"],
                    "reported_validation_accuracy":source["validation"]["metrics"]["accuracy"],
                    "local_validation_accuracy":metric["accuracy"],"synthetic_fit":v["synthetic_fit"]}
                rows.append(evidence)
                print(m,t,"fallback" if fallback else "selected",f"CV {cv['cv_macro_f1']:.6f}; Val F1 {metric['macro_f1']:.6f}",flush=True)
                return cfg
            c=refit(item["selected"],False)
            if item["context_fallback"]:
                c["fallback_validation_run_id"]=refit(item["context_fallback"],True)["run_id"]
            selected.append(c)
    require(len(selected)==12,"Incomplete B artifact replay")
    write_selection(output,"B",pins,selected)
    json_atomic(output/"reproduction.json",{"test_evaluated":False,"source":"Owner B frozen report, refit in local environment","records":rows})
    return output

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    replay(p.parse_args().output)

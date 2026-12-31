"""Prepare a runnable, Validation-only local registry after a clean Git checkout.

Use compatible team selections when present. Reproduce B's frozen V5 recipes
if absent, and fill only missing pairs with explicitly labelled demo baselines.
No Test files are used, no data or binaries are uploaded, no selection is retuned.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from statistics import mean, pstdev
from uuid import uuid4

from threadpoolctl import threadpool_limits
from ml.preprocessing.data import ROOT
from ml.preprocessing.text import independent_seed, load_dictionary
from ml.registry import ModelRegistry
from ml.registry.v5 import BUNDLE, provenance, write_run, write_selection, sync_bundle, json_atomic
from ml.training.config import registries, default_params, estimator_factory
from ml.training.data import require
from ml.training.public_v5 import PublicV5
from ml.training.runner import prepare_partitions, evaluate_prepared


def checked_registry(path):
    return ModelRegistry(ROOT, dataset="public-v5", bundle_dir=path)


def selections(r):
    return {(m,t):r.selected(m,t) for m in r.models for t in r.tasks if r.selected(m,t)}


def compatible_demo(demo, official):
    """Only reuse a full demo that contains all current team-selected run IDs."""
    selected=selections(demo)
    return (len(selected)==36 and not demo.index()["issues"] and
            all(key in selected and selected[key]["run_id"]==meta["run_id"]
                and selected[key]["artifact_sha256"]==meta["artifact_sha256"]
                for key,meta in selections(official).items()))


def validate_loaded(r):
    """Fail closed on actual deserialization/estimator incompatibility."""
    require(r.index()["selected_count"]==36 and not r.index()["issues"],
            "Registry does not contain 36 verified model-task pairs")
    for m in selections(r).values():
        r.load_pipeline(m["run_id"])
        if m["fallback_run_id"]:
            r.load_pipeline(m["fallback_run_id"])


def copy_team_runs(official, destination):
    choices={owner:[] for owner in ("A","B","C")}
    for (m,t),meta in selections(official).items():
        # Reconstruct the already verified selection; never promote an unselected run.
        primary={"model_id":m,"task_id":t,"run_id":meta["run_id"],
                 "artifact_sha256":meta["artifact_sha256"],"feature_id":meta["feature_id"],
                 "variant":"teencode" if meta["teencode_enabled"] else "basic",
                 "context":meta["context_required"],"params":meta["hyperparameters"],
                 "imbalance":meta["imbalance_policy"],"validation_macro_f1":meta["metrics"]["validation"]["macro_f1"],
                 "fallback_validation_run_id":meta["fallback_run_id"],"test":None}
        for run in (primary["run_id"],primary["fallback_validation_run_id"]):
            if run is None:continue
            rel=Path(m)/t/run
            src=official.model_root/rel
            dst=destination/"models"/rel
            dst.mkdir(parents=True)
            # Prediction rows are not necessary to serve or verify a selected local run.
            for filename in ("pipeline.joblib","metadata.json","metrics.json"):
                shutil.copy2(src/filename,dst/filename)
        choices[meta["owner"]].append(primary)
    return choices


def build_demo(official, destination):
    tasks,models,protocol=registries()
    pins=provenance(); data=PublicV5()
    dictionary=independent_seed(load_dictionary(ROOT/"configs/teencode.json"))
    require(not destination.exists(),"Demo destination already exists")
    destination.mkdir(parents=True)
    choices=copy_team_runs(official,destination)
    selected=selections(official)
    with threadpool_limits(limits=1):
        for task_id,task in tasks.items():
            missing=[m for m in models if (m,task_id) not in selected]
            if not missing:continue
            scores={m:[] for m in missing}
            for fold in (0,1,2,None):
                fit,held,counts=data.partitions(task_id,task,context=False,dictionary=dictionary,
                                                 fold=fold,synthetic_percent=0)
                prepared=prepare_partitions(fit,held,feature_id="tfidf_word",variant="basic",context=False)
                for m in missing:
                    params=default_params(ROOT,m)
                    if m=="random_forest":params={**params,"n_jobs":2}
                    tr,est,metrics,predictions=evaluate_prepared(estimator_factory(m,models),params,protocol["seed"],
                        task,prepared,score_type=models[m]["score_type"],imbalance="none")
                    if fold is not None:
                        scores[m].append((metrics["macro_f1"],metrics["accuracy"]))
                        continue
                    cv={"cv_macro_f1":mean(x[0] for x in scores[m]),
                        "cv_accuracy":mean(x[1] for x in scores[m]),"cv_std":pstdev(x[0] for x in scores[m])}
                    c,meta=write_run(destination,model_id=m,task_id=task_id,
                        candidate={"feature":"tfidf_word","variant":"basic","context":False,
                                   "params":params,"imbalance":"none","synthetic_percent":0},
                        transformer=tr,estimator=est,metrics={**metrics,**counts},predictions=predictions,
                        dictionary=dictionary,pins=pins,seed=protocol["seed"],cv=cv)
                    meta["model_version"]="public-v5-baseline-demo-1.0.0"
                    json_atomic(destination/"models"/m/task_id/c["run_id"]/"metadata.json",meta)
                    choices[models[m]["owner"]].append(c)
                    print(f"DEMO baseline {m}/{task_id} Validation F1={metrics['macro_f1']:.4f}",flush=True)
    for owner,rows in choices.items():
        write_selection(destination,owner,pins,rows)
    validate_loaded(checked_registry(destination))
    return destination


def ensure_registry():
    official_path=ROOT/BUNDLE
    official=checked_registry(official_path)
    if not any(m["owner"]=="B" for m in selections(official).values()):
        # Never overwrite a partial or broken team selection.
        require(not (official_path/"provisional_config_b.json").exists(),
                "Owner B selection exists but cannot be verified; repair/import its trusted bundle")
        from ml.training.v5_replay_b import replay
        source=ROOT/"artifacts"/f"v5_b_bootstrap_{uuid4().hex[:8]}"
        print("Owner B assets absent; reproducing frozen public V5 configurations.",flush=True)
        replay(source)
        official=sync_bundle(source,root=ROOT)
    if len(selections(official))==36:
        validate_loaded(official)
        return official_path
    default=ROOT/"artifacts/v5_playground_demo"
    if default.exists():
        existing=checked_registry(default)
        if compatible_demo(existing,official):
            validate_loaded(existing)
            return default
    # Do not overwrite existing demos or an active server's registry.
    destination=default if not default.exists() else ROOT/"artifacts"/f"v5_playground_demo_{uuid4().hex[:8]}"
    return build_demo(official,destination)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result",type=Path,default=ROOT/"artifacts/local_runtime.json")
    args=p.parse_args()
    path=ensure_registry()
    result={"bundle_dir":path.relative_to(ROOT).as_posix(),"selected_count":36,"test_locked":True}
    json_atomic(args.result,result)
    print("Ready:",result,flush=True)


if __name__=="__main__":
    main()

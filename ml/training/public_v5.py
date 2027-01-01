"""Load public V5 and run the shared project adapters on its prescribed splits."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np

from ml.preprocessing.data import LABELS, ROOT, digest, read_csv, write_csv, write_json
from ml.preprocessing.public_v5_a import STEMS, VERSION
from ml.preprocessing.text import independent_seed, load_dictionary, normalize
from ml.training.config import default_params, estimator_factory, registries
from ml.training.data import index_unique, require
from ml.training.imbalance import SUPPORTED
from ml.training.runner import fit_evaluate

PUBLIC_V5=ROOT/"data/releases/v5-public-20261231"
PUBLIC_V6=ROOT/"data/releases/v6-public-20270101"
VERSION_V6="ute-insight-v6-public-20270101"
FEATURES=("tfidf_word","tfidf_char","tfidf_hybrid")


class PublicV5:
    def __init__(self, directory=PUBLIC_V5):
        self.directory=directory
        self.manifest=json.loads((directory/"release.json").read_text(encoding="utf-8"))
        self.version=self.manifest["dataset_version"]
        require(self.version in {VERSION, VERSION_V6} and self.manifest.get("test_exported") is False,
                "Wrong public dataset or Test present")
        allowed={"posts.csv","comments.csv","synthetic_posts_train.csv","synthetic_comments_train.csv",
                 "split_manifest.csv","cv_manifest.csv","synthetic_fit_manifest.csv","synthetic_dose_order.csv"}
        pins=self.manifest["csv_sha256"]
        require(set(pins)==allowed and all(digest(directory/name)==sha for name,sha in pins.items()),"Public V5 digest mismatch")
        self.real={k:index_unique(read_csv(directory/f"{s}.csv"),lambda r:r["entity_id"]) for k,s in STEMS.items()}
        self.synthetic={k:index_unique(read_csv(directory/f"synthetic_{s}_train.csv"),lambda r:r["entity_id"]) for k,s in STEMS.items()}
        self.validate_metadata()
        self.cv=defaultdict(dict)
        for r in read_csv(directory/"cv_manifest.csv"):
            require(r["entity_id"] not in self.cv[r["task_id"]],"Duplicate CV entry")
            self.cv[r["task_id"]][r["entity_id"]]=r
        tasks,_,_=registries()
        require(set(self.cv)==set(tasks),"Unexpected task CV entries")
        for tid,task in tasks.items():
            kind=task["entity"]
            train={eid:r for eid,r in self.real[kind].items() if r["split"]=="train"}
            entries=self.cv[tid]
            require(set(entries)==set(train),"CV coverage differs from real Train")
            group_folds={}
            for eid,r in entries.items():
                g=r["split_group_id"]
                f=r["cv_validation_fold"]
                require(r["entity_type"]==kind and g==train[eid]["split_group_id"] and f in {"0","1","2"}
                        and group_folds.setdefault(g,f)==f,"Invalid group CV entry")
        self.dose=defaultdict(list)
        for r in read_csv(directory/"synthetic_dose_order.csv"):
            kind=r["entity_type"]
            require(int(r["rank"])==len(self.dose[kind])+1,"Invalid synthetic dose rank")
            self.dose[kind].append(self.synthetic[kind][r["entity_id"]])
        for kind in STEMS:
            counts=defaultdict(int)
            require(len({r["entity_id"] for r in self.dose[kind]})==len(self.dose[kind]),"Duplicate synthetic dose row")
            for r in self.dose[kind]:
                group=r["split_group_id"]
                counts[group]+=1
                require(counts[group]<=self.manifest["synthetic_group_caps"][kind],"Synthetic group cap exceeded")

    def validate_metadata(self):
        group_split={}
        for synthetic,source,path in ((False,self.real,"split_manifest.csv"),
                                      (True,self.synthetic,"synthetic_fit_manifest.csv")):
            entries=index_unique(read_csv(self.directory/path),lambda r:(r["entity_type"],r["entity_id"]))
            require(set(entries)=={(k,eid) for k,rows in source.items() for eid in rows},"Manifest coverage differs")
            for kind,rows in source.items():
                for eid,r in rows.items():
                    m=entries[kind,eid]
                    group=r["split_group_id"]
                    parent=source["post"][r["post_id"]]
                    require(r["dataset_version"]==self.version and all(r[f]==m[f] for f in ("post_id","split","split_group_id","is_synthetic"))
                            and parent["split"]==r["split"] and parent["split_group_id"]==group
                            and all(r[k] in vals for k,vals in LABELS[kind].items()),"Invalid public V5 row")
                    if self.version==VERSION_V6:
                        require(r.get("sentiment_eligible") in {"0","1"},"Invalid V6 eligibility")
                    if synthetic:
                        require(r["split"]=="train_augmentation_only" and r["is_synthetic"]=="1"
                                and m["eligible_for_heldout_evaluation"]=="0"
                                and group_split.get(group,"train")=="train","Synthetic row crossed a holdout")
                    else:
                        require(r["split"] in {"train","validation"} and r["is_synthetic"]=="0"
                                and group_split.setdefault(group,r["split"])==r["split"],"Real group crosses holdout")

    def partitions(self, task_id, task, *, context, dictionary, fold, synthetic_percent):
        kind=task["entity"]

        def item(r, sources, split):
            out={"entity_id":r["entity_id"],"post_id":r["post_id"],"split_group_id":r["split_group_id"],
                 "split":split,"label":r[task["target"]],"text_basic":r["text_basic"],"is_synthetic":r["is_synthetic"]}
            out["text_clean"]=normalize(out["text_basic"],dictionary)[0]
            if context:
                parent=sources["post"][r["post_id"]]
                out["post_text_basic"]=parent["text_basic"]
                out["post_text_clean"]=normalize(parent["text_basic"],dictionary)[0]
            return out

        fit,held=[],[]
        for r in self.real[kind].values():
            if fold is None:
                held_out=r["split"]=="validation"
            else:
                if r["split"]!="train":
                    continue
                held_out=int(self.cv[task_id][r["entity_id"]]["cv_validation_fold"])==fold
            if held_out:
                held.append(item(r,self.real,"validation" if fold is None else "cv_validation"))
            elif self.version != VERSION_V6 or task["target"] != "sentiment" or r["sentiment_eligible"]=="1":
                fit.append(item(r,self.real,"train"))
        blocked={r["split_group_id"] for r in held}
        count=round(len(self.dose[kind])*synthetic_percent/100)
        added=[item(r,self.synthetic,"train") for r in self.dose[kind][:count] if r["split_group_id"] not in blocked
               and (self.version != VERSION_V6 or task["target"] != "sentiment" or r["sentiment_eligible"]=="1")]
        require(fit and held and not ({r["post_id"] for r in fit+added}&{r["post_id"] for r in held})
                and not ({r["split_group_id"] for r in fit+added}&blocked),"Public fit overlaps holdout")
        require(all(r["is_synthetic"]=="0" for r in held),"Synthetic in held-out scoring")
        return fit+added,held,{"real_fit":len(fit),"synthetic_fit":len(added),"synthetic_held":0}


def main():
    tasks,models,protocol=registries()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PUBLIC_V5)
    parser.add_argument("--model",required=True,choices=models)
    parser.add_argument("--task",required=True,choices=tasks)
    parser.add_argument("--mode",choices=("cv","validation"),default="cv")
    parser.add_argument("--variant",choices=("basic","teencode"),default="basic")
    parser.add_argument("--feature",choices=FEATURES,default="tfidf_word")
    parser.add_argument("--context",action="store_true")
    parser.add_argument("--params-json")
    parser.add_argument("--imbalance",default="none")
    parser.add_argument("--synthetic-percent",type=int,choices=(0,25,50,100),default=0)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    task,model=tasks[args.task],models[args.model]
    require(not protocol["test"]["enabled"] and (not args.context or task["entity"]=="comment"),"Invalid context or Test lock")
    require(args.imbalance in SUPPORTED.get(args.model,{"none"}),"Unsupported imbalance policy for this adapter")
    params=default_params(ROOT,args.model) if args.params_json is None else json.loads(args.params_json)
    require(isinstance(params,dict),"Expected JSON parameter object")
    dataset=PublicV5(args.dataset)
    dictionary=independent_seed(load_dictionary(ROOT/"configs/teencode.json"))
    factory=estimator_factory(args.model,models)
    folds=range(3) if args.mode=="cv" else [None]
    results=[]
    for fold in folds:
        fit,held,counts=dataset.partitions(args.task,task,context=args.context,dictionary=dictionary,
                                           fold=fold,synthetic_percent=args.synthetic_percent)
        transformer,estimator,metrics,predictions=fit_evaluate(
            factory,params,protocol["seed"],task,fit,held, feature_id=args.feature,variant=args.variant,
            context=args.context,score_type=model["score_type"],imbalance=args.imbalance)
        results.append({"fold":fold,"metrics":metrics,**counts})
    output=args.output or ROOT/"artifacts"/("public_v6" if dataset.version==VERSION_V6 else "public_v5")/uuid4().hex
    output.mkdir(parents=True,exist_ok=False)
    if args.mode=="validation":
        path=output/"pipeline.joblib"
        joblib.dump({"features":transformer,"estimator":estimator,"dictionary":dictionary,
                     "model_id":args.model,"task_id":args.task,"labels":task["labels"],"score_type":model["score_type"]},
                    path,compress=3)
        write_csv(output/"predictions.csv",predictions)
    report={"dataset_version":dataset.version,"test_evaluated":False,"model_id":args.model,"task_id":args.task,
            "mode":args.mode,"variant":args.variant,"feature":args.feature,"context":args.context,
            "params":params,"imbalance":args.imbalance,"synthetic_percent":args.synthetic_percent,
            "dataset_release_sha256":digest(args.dataset/"release.json"),"runs":results,
            "macro_f1":float(np.mean([r["metrics"]["macro_f1"] for r in results]))}
    if args.mode=="validation":
        report["artifact_sha256"]=digest(output/"pipeline.joblib")
    write_json(output/"metrics.json",report)
    print(f"{args.mode}: macro F1={report['macro_f1']:.4f}; {output}",flush=True)


if __name__=="__main__":
    main()

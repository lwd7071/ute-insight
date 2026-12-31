"""Export only authorized V5 Test records through the public redaction policy.

The Train/Validation loader does not use this module or the Test release.
"""
import argparse
from collections import Counter
from pathlib import Path

from ml.preprocessing.data import LABELS, ROOT, digest, read_csv, write_json
from ml.preprocessing.public_v3_a import write_csv
from ml.preprocessing.public_v5_a import STEMS, VERSION, public_alias, public_text
from ml.preprocessing.text import anonymize, load_dictionary, normalize
from ml.training.data import index_unique, require
from ml.training.public_v5 import PublicV5

TEST_VERSION = VERSION + "-test-gold"


def export(sealed_v5, split_audit, reviewed_bundle, public_visible, output, secret):
    require(len(secret)>=32,"Supply the same local key used for public V5")
    if output.exists():
        raise FileExistsError(output)
    import json
    audit=json.loads(split_audit.read_text(encoding="utf-8"))
    source=json.loads((reviewed_bundle/"source_manifest.json").read_text(encoding="utf-8"))
    require(audit["test_evaluated"] is False,"Expected an unevaluated V5 Test split")
    visible=PublicV5(public_visible)
    mapping={}
    for name in ("original_test_metadata.csv","v5_test_metadata.csv"):
        path=sealed_v5/"sealed_manifests"/name
        require(digest(path)==audit["sealed_manifest_sha256"][name],"Sealed Test metadata changed")
        mapping[name]=index_unique(read_csv(path),lambda r:(r["entity_type"],r["entity_id"]))
    metadata=mapping["v5_test_metadata.csv"]
    original=mapping["original_test_metadata.csv"]
    require(set(original)=={k for k,r in metadata.items() if r["source_partition"]=="test_locked_original"},
            "Original Test membership differs")
    require(all(all(metadata[k][f]==r[f] for f in ("entity_id","post_id","split_group_id","split"))
                for k,r in original.items()),"Original locked split was modified")
    source_rows={}
    moved_rows={}
    for kind,stem in STEMS.items():
        name=f"test_{stem}_relabelled_v4.csv"
        path=reviewed_bundle/"test_locked"/name
        sha=next(entry["sha256"] for key,entry in source["files"].items() if Path(key).name==name)
        require(digest(path)==sha,"Reviewed Test input changed")
        source_rows[kind]=index_unique(read_csv(path),lambda r:r[kind+"_id"])
        path=sealed_v5/"sealed_prior_train_test"/f"{stem}.csv"
        require(digest(path)==audit["sealed_prior_train_test_sha256"][path.name],"Moved Test input changed")
        moved_rows[kind]=index_unique(read_csv(path),lambda r:r[kind+"_id"])
        require(set(source_rows[kind])=={eid for k,eid in original if k==kind}
                and set(moved_rows[kind])=={eid for k,eid in metadata if k==kind and (k,eid) not in original},
                "Test sources do not match sealed IDs")

    dictionary=load_dictionary(ROOT/"configs/teencode.json")
    visible_groups={r["split_group_id"] for group in (visible.real,visible.synthetic) for rows in group.values() for r in rows.values()}
    visible_ids={r["entity_id"] for group in (visible.real,visible.synthetic) for rows in group.values() for r in rows.values()}
    public, manifest, stats, provenance = {}, [], Counter(), Counter()
    for kind,stem in STEMS.items():
        public[kind]=[]
        for (entity,eid),m in metadata.items():
            if entity!=kind:
                continue
            parent=metadata["post",m["post_id"]]
            require(m["split"]==parent["split"]=="test" and m["is_synthetic"]=="0"
                    and m["split_group_id"]==parent["split_group_id"],"Unexpected Test parent or group")
            from_train=(kind,eid) not in original
            r=(moved_rows if from_train else source_rows)[kind][eid]
            require(r["post_id"]==m["post_id"] and all(r[k] in v for k,v in LABELS[kind].items()),"Reviewed gold or parent is invalid")
            if from_train:
                require(r["split"]=="test" and r["split_group_id"]==m["split_group_id"],"Moved Test row changed")
                text={"text_basic":r["text_basic"],"text_clean":r["text_clean"]}
            else:
                if kind=="comment":
                    require(r["parent_text"]==source_rows["post"][r["post_id"]]["text"],"Reviewed parent text differs")
                text={"text_basic":anonymize(r["text"]),"text_clean":normalize(r["text"],dictionary)[0]}
            public_id=public_alias(secret,kind,eid)
            group=public_alias(secret,"group",m["split_group_id"])
            require(group not in visible_groups and public_id not in visible_ids,"Test overlaps released Train/Validation")
            row={"entity_id":public_id,"post_id":public_alias(secret,"post",m["post_id"]),
                 "split_group_id":group,"split":"test","dataset_version":TEST_VERSION,
                 "is_synthetic":0,"prior_train_exposure":int(from_train), **{key:r[key] for key in LABELS[kind]}}
            for field,value in text.items():
                row[field],reason=public_text(value)
                stats[kind,field,reason]+=1
            public[kind].append(row)
            manifest.append({"entity_type":kind,**{k:row[k] for k in
                            ("entity_id","post_id","split_group_id","split","is_synthetic","prior_train_exposure")}})
            provenance[kind,"prior_train_exposure" if from_train else "original_test_reviewed"]+=1
    require({k:len(v) for k,v in public.items()}=={"post":266,"comment":1206},"Unexpected Test count")
    for kind,stem in STEMS.items():
        write_csv(output/f"test_{stem}.csv",public[kind])
    write_csv(output/"test_manifest.csv",manifest)
    write_json(output/"release.json",{
        "dataset_version":TEST_VERSION,"companion_train_validation_release":VERSION,
        "purpose":"Evaluation only after model freeze. Never fit preprocessing or models, select configurations, or tune thresholds here.",
        "test_evaluated":False,"counts":{k:len(v) for k,v in public.items()},
        "cohort_provenance":{k:{name:provenance[k,name] for name in ("original_test_reviewed","prior_train_exposure")} for k in STEMS},
        "note":"A subset was used in prior training. Synthetic inputs were historically screened against real held-out text. This release is not an independent final benchmark.",
        "text_policy_by_field":[{"entity":k,"field":f,"outcome":o,"count":n} for (k,f,o),n in sorted(stats.items())],
        "csv_sha256":{p.name:digest(p) for p in sorted(output.glob("*.csv"))}})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed-v5",required=True,type=Path)
    parser.add_argument("--split-audit",required=True,type=Path)
    parser.add_argument("--reviewed-test-bundle",required=True,type=Path)
    parser.add_argument("--public-visible",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--local-key-file",required=True,type=Path)
    args=parser.parse_args()
    export(args.sealed_v5,args.split_audit,args.reviewed_test_bundle,args.public_visible,args.output,
           args.local_key_file.read_bytes())


if __name__=="__main__":
    main()

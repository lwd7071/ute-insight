"""Export the V5 Train/Validation corpus through the public controlled vocabulary."""
import argparse
from collections import Counter, defaultdict
import hashlib
import hmac
import re
from pathlib import Path

from ml.preprocessing.data import LABELS, digest, entity_id, read_csv, write_json
from ml.preprocessing.public_v3_a import released_text, write_csv
from ml.training.data import index_unique, require

VERSION = "ute-insight-v5-public-20261231"
STEMS = {"post": "posts", "comment": "comments"}
SYNTHETIC_SOURCE = "synthetic_llm_clustered_20261231"
PRIVATE = re.compile(
    r"(?i)\b(?:địa\s*chỉ|hẻm|hộ\s*khẩu|phường|quận|huyện|số\s*nhà|"
    r"ngày\s*sinh|tên\s*tài\s*khoản|tài\s*khoản\s*(?:facebook|zalo)|"
    r"bệnh\s*án|mã\s*(?:sinh\s*viên|bảo\s*hiểm)|nhà\s*riêng)\b"
)


def public_alias(secret,kind,value):
    prefix={"post":"p","comment":"c","synth_post":"sp","synth_comment":"sc","group":"g"}[kind]
    token=hmac.new(secret,f"{VERSION}/{kind}/{value}".encode(),hashlib.sha256).hexdigest()[:24]
    return f"{prefix}_{token}"


def public_text(value):
    if PRIVATE.search(value):
        return "[redacted]", "extra_sensitive_context"
    return released_text(value)


def export(source, output, secret):
    require(len(secret)>=32,"Supply a separate random key file of at least 32 bytes")
    if output.exists():
        raise FileExistsError(output)

    def alias(kind,value):
        return public_alias(secret,kind,value)

    # Open only these visible V5 inputs. No enumeration of sealed directories.
    orig_manifest=index_unique(read_csv(source/"manifest_train_validation.csv"),
                               lambda r:(r["entity_type"],r["entity_id"]))
    synthetic_manifest=index_unique(read_csv(source/"synthetic_fit_manifest.csv"),
                                    lambda r:(r["entity_type"],r["entity_id"]))
    private_real_cv=read_csv(source/"cv_manifest.csv")
    real,synthetic={},{}
    privacy=Counter()
    safe_manifest,safe_synth_manifest=[],[]
    group_splits=defaultdict(set)
    flags={
        "real":{(kind,entity_id(kind,row)):row for kind,stem in STEMS.items()
                for row in read_csv(source/"processed"/f"{stem}.csv")},
        "synthetic":{(kind,entity_id(kind,row)):row for kind,stem in STEMS.items()
                for row in read_csv(source/"synthetic_fit_pool"/f"{stem}.csv")},
    }
    require(set(flags["real"])==set(orig_manifest) and set(flags["synthetic"])==set(synthetic_manifest),
            "Manifest or row coverage differs")
    require(not (set(flags["real"])&set(flags["synthetic"])),"Source ID collision")

    def translate(kind,key,row,is_synthetic):
        table=flags["synthetic"] if is_synthetic else flags["real"]
        group=row["split_group_id"]
        parent=table["post",row["post_id"]]
        require(row["split"]==parent["split"] and group==parent["split_group_id"],"Orphaned or cross-group parent")
        key_token=lambda k,val:alias(("synth_" if is_synthetic else "")+k,val)
        split="train_augmentation_only" if is_synthetic else row["split"]
        if is_synthetic:
            require(row["split"]=="train_augmentation_only","Unexpected synthetic placement")
        else:
            require(split in {"train","validation"},"Unexpected real placement")
        record={"entity_id":key_token(kind,key),"post_id":key_token("post",row["post_id"]),
                "split_group_id":alias("group",group),"split":split,"is_synthetic":int(is_synthetic),
                "dataset_version":VERSION, **{label:row[label] for label in LABELS[kind]}}
        require(all(row[k] in allowed for k,allowed in LABELS[kind].items()),"Unexpected label")
        for field in ("text_basic","text_clean"):
            value,outcome=public_text(row[field])
            privacy[("synthetic" if is_synthetic else "real",kind,split,field,outcome)]+=1
            record[field]=value
        if is_synthetic:
            require(row["sentiment_eligible"] in {"0","1"},"Bad synthetic eligibility")
            record["sentiment_eligible"]=row["sentiment_eligible"]
        return record

    for kind in STEMS:
        real[kind],synthetic[kind]=[],[]
        for (k,eid),r in flags["real"].items():
            if k!=kind:
                continue
            meta=orig_manifest[k,eid]
            require(all(meta[c]==r[c] for c in ("post_id","split","split_group_id")) and meta["is_synthetic"]=="0",
                    "Real manifest mismatch")
            pub=translate(k,eid,r,False)
            real[kind].append(pub)
            group_splits[pub["split_group_id"]].add(pub["split"])
            safe_manifest.append({"entity_type":kind,**{c:pub[c] for c in ("entity_id","post_id","split_group_id","split","is_synthetic")}})
        for (k,eid),r in flags["synthetic"].items():
            if k!=kind:
                continue
            meta=synthetic_manifest[k,eid]
            require(meta["eligible_for_heldout_evaluation"]=="0" and meta["source"]==SYNTHETIC_SOURCE
                    and meta["split_group_id"]==r["split_group_id"] and meta["post_id"]==r["post_id"],"Synthetic provenance differs")
            pub=translate(k,eid,r,True)
            synthetic[kind].append(pub)
            safe_synth_manifest.append({"entity_type":kind,**{c:pub[c] for c in
                                        ("entity_id","post_id","split_group_id","split","is_synthetic")},
                                       "source":"MuseAI clustered synthetic batch",
                                       "real_group_link":int(meta["real_group_link_v5"]),
                                       "eligible_for_heldout_evaluation":0})
    require(all(len(v)==1 for v in group_splits.values()),"Real group crosses split")
    require(all(group_splits.get(r["split_group_id"],{"train"})=={"train"} for r in safe_synth_manifest),
            "Synthetic group crosses real held split")
    real_cv=[]
    for r in private_real_cv:
        kind=r["entity_type"]
        source_row=flags["real"][kind,r["entity_id"]]
        require(source_row["split"]=="train" and source_row["split_group_id"]==r["split_group_id"]
                and r["cv_validation_fold"] in {"0","1","2"},"CV contains a non-Train or mismatched source row")
        real_cv.append({**r,"entity_id":alias(kind,r["entity_id"]),"split_group_id":alias("group",r["split_group_id"])})
    for kind,stem in STEMS.items():
        write_csv(output/f"{stem}.csv",real[kind])
        write_csv(output/f"synthetic_{stem}_train.csv",synthetic[kind])
    write_csv(output/"split_manifest.csv",safe_manifest)
    write_csv(output/"cv_manifest.csv",real_cv)
    write_csv(output/"synthetic_fit_manifest.csv",safe_synth_manifest)
    dose_order=[]
    def order(value):
        return hashlib.sha256(("v5-dose-42/"+value).encode()).hexdigest()
    for kind in STEMS:
        cap=1 if kind=="post" else 4
        grouped=defaultdict(list)
        for (entity,eid),row in flags["synthetic"].items():
            if entity==kind:
                grouped[row["split_group_id"]].append(eid)
        limited={g:sorted(eids,key=order)[:cap] for g,eids in grouped.items()}
        ordered=[limited[g][i] for i in range(cap) for g in sorted(limited,key=order) if i<len(limited[g])]
        dose_order.extend({"entity_type":kind,"rank":i,"entity_id":alias("synth_"+kind,eid)}
                          for i,eid in enumerate(ordered,1))
    write_csv(output/"synthetic_dose_order.csv",dose_order)
    write_json(output/"release.json",{
        "dataset_version":VERSION,"test_exported":False,"matches_private_model_features":False,
        "split_seed":42,"cv_folds":3,"synthetic_group_caps":{"post":1,"comment":4},
        "synthetic_doses_percent":[0,25,50,100],
        "counts":{k:{**dict(Counter(r["split"] for r in real[k])),"synthetic_train_pool":len(synthetic[k])} for k in STEMS},
        "label_counts":{kind:{split:{label:dict(Counter(r[label] for r in rows if r["split"]==split)) for label in LABELS[kind]}
                       for split,rows in (("train",real[kind]),("validation",real[kind]),("train_augmentation_only",synthetic[kind]))}
                       for kind in STEMS},
        "text_policy_by_field":[{"source":src,"entity":kind,"split":split,"field":field,"outcome":outcome,"count":n}
                                for (src,kind,split,field,outcome),n in sorted(privacy.items())],
        "csv_sha256":{p.name:digest(p) for p in sorted(output.glob("*.csv"))}})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visible-v5",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--local-key-file",required=True,type=Path)
    args=parser.parse_args()
    export(args.visible_v5,args.output,args.local_key_file.read_bytes())


if __name__=="__main__":
    main()

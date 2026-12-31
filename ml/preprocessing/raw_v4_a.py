"""Curate a Train-only V4 label review and preprocess it with locked V3 holdouts."""
from collections import Counter, defaultdict
import re
from uuid import uuid4

from ml.preprocessing.data import ROOT, LABELS, SCHEMAS, digest, discover, entity_id, read_csv, write_csv, write_json
from ml.preprocessing.pipeline import cfg, process_row
from ml.preprocessing.raw_v3_a import features, fold_features, summarize
from ml.preprocessing.text import basic, load_dictionary
from ml.training.config import registries
from ml.training.data import index_unique, require
from ml.training.raw_v2_data_a import assert_no_crossing, date_is_valid, fingerprint, label_coverage, read_json

STEM = {"post":"posts","comment":"comments"}
RAW = ROOT/"data/raw/v4"
SOURCE = ROOT/"reports/models_a/raw_v3/dab4d1cf98434a079a3b73205a5f9117/experiment.json"
LOCAL = ROOT/"artifacts/raw_v4"
REPORT = ROOT/"reports/models_a/raw_v4"
RELATIVE_DATE = re.compile(r"\d+ tuần trước \(quan sát (\d{4}-\d{2}-\d{2})\)")


def valid_capture_time(value):
    relative = RELATIVE_DATE.fullmatch(value)
    return date_is_valid(value) or bool(relative and date_is_valid(relative[1]))


def snapshots():
    origin = read_json(SOURCE)
    v3 = ROOT / origin["local_artifacts"]
    checks = {v3 / name: sha for name,sha in origin["artifact_sha256"].items()}
    manifest = RAW/"source_manifest.json"
    checks.update({RAW/name:sha for name,sha in read_json(manifest)["files_sha256"].items()})
    checks[manifest] = digest(manifest)
    for p in ("configs/preprocessing.yaml","configs/teencode.json","configs/tasks.yaml","configs/experiments.yaml",
              "data/splits/split_manifest.csv","configs/features.yaml"):
        path = ROOT/p
        sha = origin["input_sha256"].get(p,digest(path))
        checks[path] = sha
    require(all(digest(path)==sha for path,sha in checks.items()),"V3 or V4 snapshot drift")
    require(not registries()[2]["test"]["enabled"],"Test lock changed")
    return origin,v3,checks


def raw_shape(rows, kind):
    expected = [*SCHEMAS[kind],"sentiment_eligible","sentiment_eligible_reason","sentiment_review_flag","dedup_flag","source_scope"]
    require(rows and list(rows[0])==expected,"Unexpected V4 raw columns")
    return index_unique(rows,lambda r:entity_id(kind,r))


def reprocess_train(kind, old, raw, train_log, manifest, config, dictionary, exceptions):
    eid = entity_id(kind,old)
    raw_fields = {k:raw[k] for k in SCHEMAS[kind]}
    if (raw["post_id"] != old["post_id"] or raw["created_at"] != old["created_at"]
            or raw["source_scope"] not in {"v3_train_changed","unchanged_unknown_split"}):
        exceptions.append({"entity_type":kind,"entity_id":eid,"field":"identity","issue":"Keep V3 row: parent/date/scope mismatch"})
        return old.copy(), {}
    reproduced = process_row(raw_fields,manifest,dictionary,config["text_preprocessing"],config["version"])
    if any(str(reproduced[k])!=old[k] for k in old if k not in LABELS[kind]):
        exceptions.append({"entity_type":kind,"entity_id":eid,"field":"text","issue":"Keep V3 row: preprocessing differs beyond labels"})
        return old.copy(), {}
    changed = {}
    for field, allowed in LABELS[kind].items():
        previous, proposed = old[field],raw[field]
        logged = train_log.get((kind,eid,field))
        if previous == proposed and logged is None:
            continue
        valid = (raw["source_scope"] == "v3_train_changed" and proposed in allowed and bool(logged)
                 and logged["old_value"]==previous and logged["new_value"]==proposed and logged["post_id"]==old["post_id"])
        if not valid or previous==proposed:
            reproduced[field] = previous
            exceptions.append({"entity_type":kind,"entity_id":eid,"field":field,"issue":"Keep V3 label: V4/log mismatch"})
        else:
            changed[field]=1
    return reproduced, changed


def new_records(raw, manifest, locked, v3, settings, dictionary, logs, dedup, allowed, version):
    all_old = locked | manifest
    dedup_block = {}
    for flag in dedup:
        entity, eid = flag["sheet"],flag["new_id"]
        other_parent = all_old.get(("post",flag["matched_post_id"]))
        if other_parent and other_parent["split"] in {"test","validation"}:
            dedup_block[entity,eid] = "dedup_edge_to_locked_test" if other_parent["split"]=="test" else "dedup_edge_to_validation"
        elif flag["flag"] != "identical_short_different_parent_keep":
            dedup_block.setdefault((entity,eid),"handoff_exact_or_near_duplicate")
    candidates,new, disposition = {},{},{}
    for kind in STEM:
        new[kind] = [r for r in raw[kind].values() if r["source_scope"]=="new_20261231"]
        candidates[kind]=[]
        for row in new[kind]:
            eid = entity_id(kind,row)
            key = kind,eid
            parent = all_old.get(("post",row["post_id"]))
            if key in all_old:
                disposition[key] = "new_flag_overlaps_existing_id"
            elif parent and parent["split"]!="train":
                disposition[key] = "parent_heldout"
            elif key in dedup_block:
                disposition[key] = dedup_block[key]
            elif (not basic(row["text"]) or not valid_capture_time(row["created_at"])
                  or any(row[label] not in values or not (entry:=logs.get((kind,eid,label)))
                         or entry["old_value"]!="" or entry["new_value"]!=row[label] or entry["post_id"]!=row["post_id"]
                         for label,values in LABELS[kind].items())):
                disposition[key] = "bad_fields_or_log"
            else:
                candidates[kind].append({k:row[k] for k in SCHEMAS[kind]})
    dc=settings["duplicate_detection"]
    candidate_ids={(kind,entity_id(kind,r)) for kind, rows in candidates.items() for r in rows}
    joins = []
    for e in discover({kind:allowed[kind] + candidates[kind] for kind in STEM},
                      dc["near_duplicate_similarity"],dc["min_comment_chars"],dc["min_comment_tokens"],
                      dc["common_text_review_min_distinct_posts"]):
        kind=e["entity_type"]
        hits = candidate_ids & {(kind,e["entity_a"]),(kind,e["entity_b"])}
        if hits:
            joins.append(e)
            for key in hits:
                disposition[key] = "detected_exact_or_near_cross_parent"
    added, new_manifest = {kind:[] for kind in STEM}, {}
    for kind in STEM:
        examine = allowed[kind] + candidates[kind]
        same_parent = Counter((x["post_id"],basic(x["text"]).casefold()) for x in examine)
        # Retain generic short comments under different Train parents, as V3 policy permits.
        long_keys = Counter()
        for x in examine:
            t = basic(x["text"]).casefold()
            if kind=="post" or (len(t)>=dc["min_comment_chars"] and len(t.split())>=dc["min_comment_tokens"]):
                long_keys[t] += 1
        for row in candidates[kind]:
            eid = entity_id(kind,row)
            key = kind,eid
            if key in disposition:
                continue
            canon = basic(row["text"]).casefold()
            if same_parent[row["post_id"],canon]>1 or long_keys[canon]>1:
                disposition[key] = "exact_same_parent_or_long"
                continue
            if kind=="post":
                parent = {"split":"train","duplicate_group_id":"","split_group_id":"G_"+eid}
            else:
                parent = manifest.get(("post",row["post_id"])) or new_manifest.get(("post",row["post_id"]))
                if not parent or parent["split"]!="train":
                    disposition[key] = "parent_not_admitted"
                    continue
            entry = {"entity_type":kind,"entity_id":eid,"post_id":row["post_id"],"dataset_version":version,
                     **{k:parent[k] for k in ("split","duplicate_group_id","split_group_id")}}
            added[kind].append(process_row(row,entry,dictionary,settings["text_preprocessing"],settings["version"]))
            new_manifest[key] = entry
            disposition[key] = "accepted"
    require(len(disposition)==sum(map(len,new.values())),"Some new rows were unaccounted for")
    return new,added,new_manifest,disposition,joins


def main():
    origin,v3,checks=snapshots()
    config=cfg()
    dictionary=load_dictionary(ROOT/config["text_preprocessing"]["dictionary_path"])
    locked=index_unique(read_csv(ROOT/"data/splits/split_manifest.csv"),lambda r:(r["entity_type"],r["entity_id"]))
    manifest=index_unique(read_csv(v3/"manifest_train_validation.csv"),lambda r:(r["entity_type"],r["entity_id"]))
    raw={k:raw_shape(read_csv(RAW/f"v4_{stem}.csv"),k) for k,stem in STEM.items()}
    calls=read_csv(RAW/"v4_change_log.csv")
    log=index_unique(calls,lambda r:(r["sheet"],r["id"],r["field"]))
    require(all(r["sheet"] in LABELS and r["field"] in LABELS[r["sheet"]] and
                r["scope"] in {"v3_train","new_unlabeled_pending_dedup"} for r in calls),"Unexpected log scope")
    train_log={k:r for k,r in log.items() if r["scope"]=="v3_train"}
    fresh_log={k:r for k,r in log.items() if r["scope"]=="new_unlabeled_pending_dedup"}
    exceptions=[]
    for (kind,eid,field),r in train_log.items():
        if manifest.get((kind,eid),{}).get("split")!="train":
            exceptions.append({"entity_type":kind,"entity_id":eid,"field":field,"issue":"Ignored non-Train log row"})
    allowed={}
    old={k:read_csv(v3/"processed"/f"{s}.csv") for k,s in STEM.items()}
    revised={}
    accepted_cells=Counter()
    frozen={}
    for kind in STEM:
        allowed[kind]=[{k:raw[kind][entity_id(kind,r)][k] for k in SCHEMAS[kind]} for r in old[kind]]
        revised[kind]=[]
        frozen[kind]=[r for r in old[kind] if r["split"]=="validation"]
        for row in old[kind]:
            eid=entity_id(kind,row)
            if row["split"]=="validation":
                revised[kind].append(row)
                continue
            updated,changed=reprocess_train(kind,row,raw[kind][eid],train_log,manifest[kind,eid],config,dictionary,exceptions)
            accepted_cells.update({(kind,field):count for field,count in changed.items()})
            revised[kind].append(updated)
    version="raw-v4-"+fingerprint(read_json(RAW/"source_manifest.json")["files_sha256"])[:12]
    output=LOCAL/uuid4().hex
    report=REPORT/output.name
    print("Checking near duplicates and group lineage",flush=True)
    new,added,additions,disposition,near=new_records(raw,manifest,locked,v3,config,dictionary,fresh_log,
                                                   read_csv(RAW/"v4_dedup_report.csv"),allowed,version)
    combined={k:revised[k]+added[k] for k in STEM}
    assert_no_crossing([*locked.values(),*manifest.values(),*additions.values()])
    merged=manifest | additions
    require(all(merged["post",r["post_id"]]["split_group_id"]==r["split_group_id"]
                and merged["post",r["post_id"]]["split"]==r["split"] for r in merged.values()),"Parent mismatch")
    write_csv(output/"manifest_train_validation.csv",merged.values())
    write_csv(output/"new_disposition.csv",[{"entity_type":k,"id":eid,"decision":why} for (k,eid),why in disposition.items()])
    write_csv(output/"detected_duplicate_edges.csv",near,list(near[0]) if near else ["candidate_id"])
    write_csv(output/"review_exceptions.csv",exceptions,["entity_type","entity_id","field","issue"])
    eligibility=[]; reductions={}; stats={}
    for kind,stem in STEM.items():
        write_csv(output/"processed"/f"{stem}.csv",combined[kind])
        for row in combined[kind]:
            if row["split"]!="train":
                continue
            eid=entity_id(kind,row)
            entry=raw[kind][eid]
            value,reason=entry["sentiment_eligible"],entry["sentiment_eligible_reason"]
            require(value in {"0","1"} and bool(reason) and entry["sentiment_review_flag"] in {"0","1"},
                    "Sentiment eligibility invalid")
            eligibility.append({"entity_type":kind,"entity_id":eid,"sentiment_eligible":value,"reason":reason,
                                "review_flag":entry["sentiment_review_flag"],"ls02_eligible":
                                int(row["low_signal_reason"] not in {"punctuation_only","bump_only"})})
        require([r for r in combined[kind] if r["split"]=="validation"]==frozen[kind],"Validation rows changed")
        reductions[kind]=features(combined[kind],output/f"{kind}_reductions.npz")
        stats[kind]={
            "v3_train":summarize([r for r in old[kind] if r["split"]=="train"],kind),
            "v4_train":summarize([r for r in combined[kind] if r["split"]=="train"],kind),
            "validation_sha256":fingerprint(frozen[kind]),"validation_count":len(frozen[kind]),
            "new_label_coverage":label_coverage(new[kind],kind),
            "new_disposition":dict(Counter(why for (k,_),why in disposition.items() if k==kind)),
            "accepted_label_edits":{f:n for (k,f),n in accepted_cells.items() if k==kind},
            "eligibility_counts":dict(Counter(row["sentiment_eligible"] for row in eligibility if row["entity_type"]==kind)),
            "new_retained_relative_timestamps":sum(bool(RELATIVE_DATE.fullmatch(r["created_at"])) for r in added[kind]),
        }
        print(kind,"Train",stats[kind]["v4_train"]["rows"],"Validation",len(frozen[kind]),flush=True)
    write_csv(output/"sentiment_eligibility.csv",eligibility)
    prior=defaultdict(dict)
    for row in read_csv(v3/"cv_manifest.csv"):
        prior[row["task_id"]][row["entity_id"]]=row
    cv=fold_features(combined,prior,output)
    tky = read_csv(RAW/"v4_thankyou_review.csv")
    require(len({r["id"] for r in tky})==len(tky),"Duplicate thank-you review IDs")
    tky_by_split=Counter(merged.get(("comment",r["id"]),locked.get(("comment",r["id"]),{})).get("split","not_admitted")
                         for r in tky)
    require(all(digest(p)==sha for p,sha in checks.items()),"Input changed mid-run")
    write_json(report/"experiment.json",{"dataset_version":version,"local_artifacts":output.relative_to(ROOT).as_posix(),
               "input_sha256":{p.relative_to(ROOT).as_posix():sha for p,sha in checks.items()},
               "artifact_sha256":{p.relative_to(output).as_posix():digest(p) for p in output.rglob("*") if p.is_file()},
               "test_evaluated":False,"synthetic_fit":0,"v4_source_scope":{k:dict(Counter(r["source_scope"] for r in data.values())) for k,data in raw.items()},
               "log_rows_by_scope":dict(Counter(row["scope"] for row in calls)),"review_exception_count":len(exceptions),
               "thankyou_review_by_split":dict(tky_by_split),"detected_new_duplicate_edges":len(near),
               "entities":stats,"reductions":reductions,"fold_features":cv})
    print(report.relative_to(ROOT),flush=True)


if __name__=="__main__":
    main()

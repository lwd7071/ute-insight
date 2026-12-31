"""Build a blinded, Train-only annotation packet from Raw V2 confirmation errors."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

from ml.preprocessing.data import ROOT, digest, entity_id, read_csv, write_csv, write_json
from ml.training.config import registries
from ml.training.data import index_unique, require
from ml.training.raw_v2_data_a import LOCAL, read_json
from ml.training.raw_v2_tuning_a import read_partition, snapshot_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-report", required=True, type=Path)
    feature_path = parser.parse_args().feature_report.resolve()
    feature = read_json(feature_path)
    tuning = read_json(ROOT / feature["tuning_report"])
    baseline = read_json(ROOT / tuning["v2_baseline_report"])
    tasks, _, protocol = registries()
    require(not protocol["test"]["enabled"] and not feature["test_evaluated"], "Test must remain locked")
    source = (ROOT / baseline["local_artifact_dir"]).resolve()
    output = (ROOT / feature["local_artifact_dir"]).resolve()
    require(source.is_relative_to(LOCAL.resolve()) and output.is_relative_to(LOCAL.resolve()), "Expected local V2 files")
    digests = snapshot_inputs(baseline, source)
    manifest = index_unique(read_csv(source / "split_manifest_train_validation.csv"),
                            lambda row: (row["entity_type"], row["entity_id"]))
    train = read_partition(source, manifest, "train")
    posts = index_unique(train["post"], lambda row: row["post_id"])
    oof = index_unique(read_csv(output / "train_review_queue.csv"), lambda row: (row["task_id"], row["entity_id"]))
    selection, key, summary = [], [], {}
    for task_id, task in tasks.items():
        kind, target = task["entity"], task["target"]
        rows = train[kind]
        index = index_unique(rows, lambda row: entity_id(kind, row))
        by_text = defaultdict(list)
        for eid, row in index.items():
            by_text[row["text_basic"]].append(eid)
        collision = {eid for ids in by_text.values() if len({index[eid][target] for eid in ids}) > 1 for eid in ids}
        flags = defaultdict(set)
        for eid in collision:
            flags[eid].add("same_text_multiple_labels")
        if task_id == "post_sentiment":
            for eid, row in index.items():
                if row[target] == "positive":
                    flags[eid].add("rare_positive")
        used_groups = {index[eid]["split_group_id"] for eid in flags}
        class_counts = Counter(row[target] for row in rows)
        hard = [eid for tid, eid in oof if tid == task_id]
        require(all(eid in index for eid in hard), "Review candidate outside Train")
        hard.sort(key=lambda eid: (class_counts[index[eid][target]], eid))
        added_hard = 0
        for eid in hard:
            group = index[eid]["split_group_id"]
            if group in used_groups:
                continue
            flags[eid].add("both_models_wrong_out_of_fold")
            used_groups.add(group)
            added_hard += 1
            if added_hard == 16:
                break
        for eid, reasons in flags.items():
            row = index[eid]
            case = hashlib.sha256(f"{output.name}/{task_id}/{eid}".encode()).hexdigest()[:12]
            prediction = oof.get((task_id, eid), {})
            selection.append({
                "case_id": case, "task_id": task_id, "allowed_labels": "|".join(task["labels"]),
                "text": row["text_display"], "parent_post_text": posts[row["post_id"]]["text_display"]
                if kind == "comment" else "",
                "reviewed_label": "", "review_notes": "",
            })
            key.append({
                "case_id": case, "task_id": task_id, "entity_id": eid, "split_group_id": row["split_group_id"],
                "current_label": row[target], "reasons": "|".join(sorted(reasons)),
                "nb_oof_label": prediction.get("nb_oof_label", ""), "knn_oof_label": prediction.get("knn_oof_label", ""),
            })
        summary[task_id] = {
            "review_rows": len(flags), "same_text_multiple_labels_rows": len(collision),
            "rows_by_reason": dict(Counter(reason for reasons in flags.values() for reason in reasons)),
        }
    require(len({row["case_id"] for row in selection}) == len(selection), "Review case collision")
    require(all(digest(path) == sha for path, sha in digests.items()), "Dataset changed during review preparation")
    blind = output / "blind_review"
    write_csv(blind / "annotation.csv", sorted(selection, key=lambda row: row["case_id"]))
    write_csv(blind / "private_key.csv", sorted(key, key=lambda row: row["case_id"]))
    write_json(blind / "summary.json", {"total_review_rows": len(selection), "tasks": summary})
    print(f"Prepared {len(selection)} Train-only review cases in {blind.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

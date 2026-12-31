"""Prepare and audit local V3 data without consuming the locked Test payload."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import math
from pathlib import Path
from uuid import uuid4

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler

from ml.preprocessing.data import ROOT, LABELS, SCHEMAS, digest, discover, entity_id, read_csv, write_csv, write_json
from ml.preprocessing.feature_pipeline import META, metadata, vectorizers
from ml.preprocessing.pipeline import cfg, process_row
from ml.preprocessing.text import basic, anonymize, load_dictionary
from ml.training.config import registries
from ml.training.data import index_unique, require
from ml.training.raw_v2_a import extend_folds
from ml.training.raw_v2_data_a import date_is_valid, fingerprint, label_coverage, read_json, text_keys

BASE = ROOT / "artifacts/raw_v2/567a88fd625c467e979ad4334d698abc"
BASE_REPORT = ROOT / "reports/models_a/raw_v2/567a88fd625c467e979ad4334d698abc/experiment.json"
RAW = {k: ROOT / f"data/raw/{k}.csv" for k in LABELS}
STEM = {"post": "posts", "comment": "comments"}
LOCAL = ROOT / "artifacts/raw_v3"
REPORT = ROOT / "reports/models_a/raw_v3"


def load_inputs():
    reference = read_json(BASE_REPORT)
    wanted = {BASE / k: val for k, val in reference["v2_file_sha256"].items()
              if k.startswith(("raw/", "processed/")) or k in {"split_manifest_train_validation.csv", "cv_manifest.csv"}}
    wanted[ROOT / "data/splits/split_manifest.csv"] = reference["source_sha256"]["data/splits/split_manifest.csv"]
    require(len(wanted) == 7 and all(digest(p) == sha for p, sha in wanted.items()), "V2 or locked manifest changed")
    wanted.update({p: digest(p) for p in RAW.values()})
    for name in ("preprocessing.yaml", "teencode.json", "features.yaml", "experiments.yaml", "tasks.yaml"):
        path = ROOT / "configs" / name
        wanted[path] = digest(path)
    locked = index_unique(read_csv(ROOT / "data/splits/split_manifest.csv"),
                          lambda r: (r["entity_type"], r["entity_id"]))
    v2 = index_unique(read_csv(BASE / "split_manifest_train_validation.csv"),
                      lambda r: (r["entity_type"], r["entity_id"]))
    require({key: r for key, r in v2.items() if key in locked}
            == {key: r for key, r in locked.items() if r["split"] != "test"}, "V2 changed locked records")
    return reference, wanted, locked, v2


def collect(locked, v2):
    real, old_raw, old, stats = {}, {}, {}, {}
    for kind, stem in STEM.items():
        v2raw = index_unique(read_csv(BASE / "raw" / (stem + ".csv")), lambda r: entity_id(kind, r))
        rows = read_csv(RAW[kind])
        require(rows and list(rows[0]) == SCHEMAS[kind], "Unexpected current raw schema")
        ids = Counter(entity_id(kind, r) for r in rows)
        old[kind] = read_csv(BASE / "processed" / (stem + ".csv"))
        old_raw[kind] = [v2raw[entity_id(kind, r)] for r in old[kind]]
        reasons, changed, candidates = Counter(), Counter(), []
        for row in rows:
            eid = entity_id(kind, row)
            key = kind, eid
            if key in locked and locked[key]["split"] == "test":
                reasons["locked_test_id_skipped"] += 1
            elif key in v2 or eid in v2raw:
                reasons["existing_v2_raw_id"] += 1
                source = v2raw[eid]
                changed.update(field for field in SCHEMAS[kind] if source[field] != row[field])
            elif not eid or ids[eid] != 1:
                reasons["duplicate_or_blank_id"] += 1
            elif eid.startswith("SYN_"):
                reasons["synthetic_reserved_id"] += 1
            else:
                parent = locked.get(("post", row["post_id"])) or v2.get(("post", row["post_id"]))
                if parent and parent["split"] in {"test", "validation"}:
                    reasons[f"new_id_parent_{parent['split']}"] += 1
                else:
                    candidates.append(row)
        real[kind] = candidates
        stats[kind] = {"raw_rows": len(rows), "new_candidates": len(candidates), "exclusions": dict(reasons),
                       "matched_changed_fields": dict(changed), "candidate_labels": label_coverage(candidates, kind)}
    return real, old_raw, old, stats


def curate(real, old_raw, old, v2, locked, version, config, dictionary, output):
    statuses, valid = {}, {kind: [] for kind in real}
    for kind, rows in real.items():
        for row in rows:
            eid = entity_id(kind, row)
            if not basic(row["text"]) or not row["post_id"] or not date_is_valid(row["created_at"]):
                statuses[kind, eid] = "invalid_metadata_or_text"
            elif any(row[col] not in labels for col, labels in LABELS[kind].items()):
                statuses[kind, eid] = "missing_or_invalid_label"
            else:
                valid[kind].append(row)
    dc = config["duplicate_detection"]
    near = []
    novel = {(kind, entity_id(kind, row)) for kind in valid for row in valid[kind]}
    print("Checking V3 candidate exact/near duplicates", flush=True)
    for edge in discover({kind: old_raw[kind] + valid[kind] for kind in real},
                         dc["near_duplicate_similarity"], dc["min_comment_chars"], dc["min_comment_tokens"],
                         dc["common_text_review_min_distinct_posts"]):
        kind = edge["entity_type"]
        related = novel & {(kind, edge["entity_a"]), (kind, edge["entity_b"])}
        if edge["match_type"] == "near" and related:
            near.append(edge)
            for key in related:
                statuses[key] = "near_duplicate_pending_review"
    admitted = {kind: [] for kind in real}
    added_manifest = {}
    used_groups = {r["split_group_id"] for r in (*locked.values(), *v2.values())}
    for kind in real:
        existing = {index for raw, processed in zip(old_raw[kind], old[kind]) for index in text_keys(raw, processed)}
        prepared, targets = [], defaultdict(set)
        for raw in valid[kind]:
            eid = entity_id(kind, raw)
            identifier = kind, eid
            if identifier in statuses:
                continue
            if kind == "post":
                group = "G_" + eid
                require(group not in used_groups, "V3 generated group collides")
                parent = {"split": "train", "split_group_id": group, "duplicate_group_id": ""}
            else:
                parent_key = "post", raw["post_id"]
                parent = v2.get(parent_key) or added_manifest.get(parent_key)
                if not parent or parent["split"] != "train":
                    statuses[identifier] = "parent_not_eligible_or_missing"
                    continue
            entry = {"entity_type": kind, "entity_id": eid, "post_id": raw["post_id"], "dataset_version": version,
                     **{k: parent[k] for k in ("split", "split_group_id", "duplicate_group_id")}}
            row = process_row(raw, entry, dictionary, config["text_preprocessing"], config["version"])
            keys = text_keys(raw, row)
            if any(index in existing for index in keys):
                statuses[identifier] = "exact_text_matches_v2"
                continue
            for index in keys:
                targets[index].add(tuple(raw[col] for col in LABELS[kind]))
            prepared.append((identifier, row, entry, keys))
        novel_keys = set()
        for identifier, row, entry, keys in prepared:
            if any(len(targets[index]) > 1 for index in keys):
                statuses[identifier] = "exact_new_text_conflicting_labels"
            elif novel_keys.intersection(keys):
                statuses[identifier] = "exact_new_text_repeated"
            else:
                statuses[identifier] = "accepted"
                novel_keys.update(keys)
                added_manifest[identifier] = entry
                admitted[kind].append(row)
    write_csv(output / "real_intake_disposition.csv",
              [{"entity_type": kind, "entity_id": eid, "status": status} for (kind, eid), status in statuses.items()])
    write_csv(output / "near_duplicate_review.csv", near,
              list(near[0]) if near else ["candidate_id", "entity_type", "entity_a", "entity_b"])
    return admitted, added_manifest, Counter((kind, status) for (kind, _), status in statuses.items()), len(near)


def summarize(rows, kind):
    lengths = np.array([int(r["char_count"]) for r in rows])
    tokens = np.array([int(r["word_count"]) for r in rows])
    by_text = Counter(r["text_basic"] for r in rows)
    def quantiles(values):
        return dict(zip(("min", "p25", "median", "p75", "p95", "max"),
                        np.percentile(values, [0, 25, 50, 75, 95, 100]).tolist()))
    return {"rows": len(rows), "groups": len({r["split_group_id"] for r in rows}),
            "labels": label_coverage(rows, kind), "chars": quantiles(lengths), "tokens": quantiles(tokens),
            "exact_masked_duplicate_groups": sum(count > 1 for count in by_text.values()),
            "exact_masked_duplicate_extra_rows": sum(count - 1 for count in by_text.values()),
            "low_signal": dict(Counter(r["low_signal_reason"] or "normal" for r in rows)),
            "normalized_rows": sum(bool(r["normalization_rule_ids"]) for r in rows),
            "privacy_markers": {k: sum(int(r[k]) for r in rows) for k in ("has_phone", "has_email", "has_url", "tag_count")},
            "basic_vs_clean_rows_different": sum(r["text_basic"] != r["text_clean"] for r in rows)}


def features(rows, path):
    fit = [r for r in rows if r["split"] == "train"]
    held = [r for r in rows if r["split"] == "validation"]
    models = vectorizers()
    text = [r["text_basic"] for r in fit]
    val_text = [r["text_basic"] for r in held]
    shapes = {}
    for name, vectorizer in models.items():
        matrix = vectorizer.fit_transform(text).tocsr()
        val = vectorizer.transform(val_text)
        shapes[name] = {"train": list(matrix.shape), "validation": list(val.shape), "train_nnz": matrix.nnz}
        if name == "tfidf_word":
            svd = TruncatedSVD(n_components=50, random_state=42)
            train_svd = svd.fit_transform(matrix)
            val_svd = svd.transform(val)
    scaler = StandardScaler()
    train_meta = scaler.fit_transform(metadata(fit, "basic").toarray())
    val_meta = scaler.transform(metadata(held, "basic").toarray())
    pca = PCA(n_components=len(META), svd_solver="full")
    train_pca = pca.fit_transform(train_meta)
    val_pca = pca.transform(val_meta)
    require(all(np.isfinite(x).all() for x in (train_pca, val_pca, train_svd, val_svd)), "Nonfinite reduction")
    np.savez_compressed(path, pca_train=train_pca, pca_validation=val_pca, svd_train=train_svd,
                        svd_validation=val_svd, metadata_columns=np.array(META))
    return {"train_count": len(fit), "validation_count": len(held), "sparse_shapes": shapes,
            "pca_ratio": pca.explained_variance_ratio_.tolist(), "svd_ratio": svd.explained_variance_ratio_.tolist()}


def fold_features(data, previous, output):
    tasks, _, protocol = registries()
    require(not protocol["test"]["enabled"], "Test must remain locked")
    assignments, summaries = [], {}
    for task_id, task in tasks.items():
        kind = task["entity"]
        items = [{"entity_id": entity_id(kind, r), "split_group_id": r["split_group_id"],
                  "post_id": r["post_id"], "label": r[task["target"]], "text_basic": r["text_basic"]}
                 for r in data[kind] if r["split"] == "train"]
        original = [r for r in items if r["entity_id"] in previous[task_id]]
        extra = [r for r in items if r["entity_id"] not in previous[task_id]]
        _, folds = extend_folds(task, original, extra, previous[task_id], protocol["cv"]["folds"])
        for row in items:
            assignments.append({"task_id": task_id, "entity_id": row["entity_id"], "entity_type": kind,
                                "split_group_id": row["split_group_id"], "cv_validation_fold": folds[row["entity_id"]]})
        summaries[task_id] = []
        for fold in range(protocol["cv"]["folds"]):
            fit, held = ([row for row in items if (folds[row["entity_id"]] == fold) == same] for same in (False, True))
            for key in ("entity_id", "post_id", "split_group_id"):
                require(not ({r[key] for r in fit} & {r[key] for r in held}), "Fold overlap")
            detail = {"fold": fold, "fit_count": len(fit), "held_count": len(held),
                      "fit_labels": dict(Counter(r["label"] for r in fit)),
                      "held_labels": dict(Counter(r["label"] for r in held))}
            for name, model in vectorizers().items():
                if name == "tfidf_char":
                    continue
                first = model.fit_transform([r["text_basic"] for r in fit]).tocsr()
                second = model.transform([r["text_basic"] for r in held])
                if name == "tfidf_word":
                    np.testing.assert_allclose(model.idf_, np.log((1 + len(fit)) / (1 + first.getnnz(axis=0))) + 1)
                detail[name] = {"fit_shape": list(first.shape), "held_shape": list(second.shape)}
            summaries[task_id].append(detail)
    write_csv(output / "cv_manifest.csv", assignments)
    return summaries


def main():
    reference, inputs, locked, v2 = load_inputs()
    real, old_raw, old, intake = collect(locked, v2)
    version = "raw-v3-real-" + fingerprint({kind: inputs[path] for kind, path in RAW.items()})[:12]
    batch = uuid4().hex
    local, report = LOCAL / batch, REPORT / batch
    local.mkdir(parents=True)
    config = cfg()
    dictionary = load_dictionary(ROOT / config["text_preprocessing"]["dictionary_path"])
    additions, manifest, counts, near_count = curate(real, old_raw, old, v2, locked, version, config, dictionary, local)
    previous = defaultdict(dict)
    for row in read_csv(BASE / "cv_manifest.csv"):
        previous[row["task_id"]][row["entity_id"]] = row
    combined = {kind: old[kind] + additions[kind] for kind in REAL_KINDS}
    lineages = []
    groups, posts = defaultdict(set), defaultdict(set)
    all_manifest = locked | v2 | manifest
    for key, entry in all_manifest.items():
        parent = all_manifest["post", entry["post_id"]]
        require(entry["split"] == parent["split"] and entry["split_group_id"] == parent["split_group_id"],
                "A post belongs to multiple groups or splits")
        groups[entry["split_group_id"]].add(entry["split"])
        posts[entry["post_id"]].add(entry["split"])
        if entry["split"] != "test":
            lineages.append({**entry, "is_synthetic": 0, "source_entity_id": key[1],
                             "source_dataset": "raw_v3_real" if key in manifest else "raw_v2"})
    require(all(len(v) == 1 for v in (*groups.values(), *posts.values())), "Split or group crossing")
    write_csv(local / "manifest_train_validation.csv", lineages)
    for kind, stem in STEM.items():
        write_csv(local / "processed" / f"{stem}.csv", combined[kind])
    eda, reductions = {}, {}
    for kind in REAL_KINDS:
        before = [r for r in old[kind] if r["split"] == "train"]
        validation = [r for r in combined[kind] if r["split"] == "validation"]
        require(fingerprint(validation) == reference["tasks"][f"{kind}_sentiment"]["validation_rows_sha256"],
                "Validation changed")
        eda[kind] = {"intake": intake[kind], "statuses": {status: n for (k, status), n in counts.items() if kind == k},
                     "v2_real_train": summarize(before, kind), "v3_real_added": summarize(additions[kind], kind),
                     "v3_real_train": summarize(before + additions[kind], kind),
                     "v3_validation": summarize(validation, kind)}
        print(f"{kind}: Train {len(before)} -> {len(before)+len(additions[kind])}, Validation {len(validation)}", flush=True)
        reductions[kind] = features(combined[kind], local / f"{kind}_reductions.npz")
    cv = fold_features(combined, previous, local)
    require(all(digest(path) == sha for path, sha in inputs.items()), "V3 input changed during run")
    write_json(report / "experiment.json", {
        "dataset_version": version, "local_artifacts": local.relative_to(ROOT).as_posix(),
        "input_sha256": {p.relative_to(ROOT).as_posix(): sha for p, sha in inputs.items()},
        "artifact_sha256": {p.relative_to(local).as_posix(): digest(p) for p in local.rglob("*") if p.is_file()},
        "entities": eda, "new_near_duplicate_edges": near_count, "dimensionality_reduction": reductions,
        "fold_features": cv, "synthetic_included": 0, "test_evaluated": False,
    })
    print(report.relative_to(ROOT), flush=True)


REAL_KINDS = tuple(RAW)

if __name__ == "__main__":
    main()

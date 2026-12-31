"""Curate the two labeled Sheet1 exports as a local, Test-locked Raw V2 overlay."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
from uuid import uuid4

from ml.preprocessing.data import FILES, LABELS, ROOT, SCHEMAS, digest, discover, entity_id, read_csv, write_csv
from ml.preprocessing.pipeline import cfg, process_row
from ml.preprocessing.text import basic, load_dictionary
from ml.training.data import index_unique, require

REPORT = ROOT / "reports/models_a/raw_v2"
LOCAL = ROOT / "artifacts/raw_v2"
BASELINE = ROOT / "reports/models_a/baseline_report.json"
SPLIT = ROOT / "data/splits/split_manifest.csv"
CV = ROOT / "data/splits/cv_manifest.csv"
PROCESSED = {
    "post": ROOT / "data/processed/posts_processed.csv",
    "comment": ROOT / "data/processed/comments_processed.csv",
}
EXPORTS = {kind: path.with_stem(path.stem + " (1)") for kind, path in FILES.items()}


def fingerprint(rows):
    content = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_rows(path, kind):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == SCHEMAS[kind], f"Unexpected CSV schema: {path.name}")
        for row in reader:
            require(None not in row and None not in row.values(), f"Malformed CSV record: {path.name}")
            if any(value.strip() for value in row.values()):
                yield row


def select_processed(path, kind, allowed):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream) if (kind, entity_id(kind, row)) in allowed]


def audit_inputs(baseline):
    expected = {
        **{path: baseline["raw_sha256"][path.name] for path in FILES.values()},
        **{path: baseline["processed_sha256"][kind] for kind, path in PROCESSED.items()},
        SPLIT: baseline["split_version"],
        CV: baseline["cv_version"],
        ROOT / "configs/preprocessing.yaml": baseline["preprocessing_config_sha256"],
        ROOT / "configs/teencode.json": baseline["dictionary_sha256"],
    }
    manifest = index_unique(read_csv(SPLIT), lambda row: (row["entity_type"], row["entity_id"]))
    for key, row in manifest.items():
        parent = manifest["post", row["post_id"]]
        require(key[0] in FILES and row["split"] in {"train", "validation", "test"}
                and row["dataset_version"] == baseline["dataset_version"], "Invalid V1 manifest row")
        require(all(row[col] == parent[col] for col in ("split", "split_group_id", "duplicate_group_id")),
                "V1 parent/group mismatch")
        require(key[0] != "post" or key[1] == row["post_id"], "V1 post ID mismatch")
    assert_no_crossing(manifest.values())
    require(all(digest(path) == sha for path, sha in expected.items()), "V1 provenance differs from baseline")
    return manifest, expected


def assert_no_crossing(rows):
    groups = defaultdict(set)
    posts = defaultdict(set)
    for row in rows:
        groups[row["split_group_id"]].add(row["split"])
        posts[row["post_id"]].add(row["split"])
    require(all(len(v) == 1 for v in (*posts.values(), *groups.values())), "Post or group crosses splits")


def label_coverage(rows, kind):
    return {
        field: {
            "valid": sum(count for value, count in counts.items() if value in vocabulary),
            "missing": counts[""],
            "invalid": sum(count for value, count in counts.items() if value and value not in vocabulary),
            "classes": {value: counts[value] for value in sorted(vocabulary)},
        }
        for field, vocabulary in LABELS[kind].items()
        for counts in [Counter(row[field] for row in rows)]
    }


def date_is_valid(value):
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def collect(kind, manifest, allowed):
    old = index_unique(
        (row for row in source_rows(FILES[kind], kind) if (kind, entity_id(kind, row)) in allowed),
        lambda row: entity_id(kind, row),
    )
    changes = Counter()
    seen = set()
    new = []
    stats = Counter()
    for row in source_rows(EXPORTS[kind], kind):
        eid = entity_id(kind, row)
        stats["export_rows"] += 1
        if not eid:
            stats["missing_id"] += 1
            continue
        if eid in seen:
            stats["duplicate_id_rows"] += 1
        seen.add(eid)
        if (kind, eid) in manifest:
            stats["existing_id_rows"] += 1
            if eid in old:
                stats["matched_train_validation_rows"] += 1
                for field in SCHEMAS[kind]:
                    changes[field] += row[field] != old[eid][field]
            continue
        if manifest.get(("post", row["post_id"]), {}).get("split") == "test":
            stats["new_id_with_locked_parent"] += 1
            continue
        new.append(row)
    repetitions = Counter(entity_id(kind, row) for row in new)
    summary = dict(stats) | {
        "missing_train_validation_ids_in_export": len(set(old) - seen),
        "changed_fields_on_matched_ids": dict(changes),
        "new_rows_reviewed": len(new),
        "new_label_coverage": label_coverage(new, kind),
        "export_sha256": digest(EXPORTS[kind]),
        "export_modified_utc": datetime.fromtimestamp(EXPORTS[kind].stat().st_mtime, timezone.utc).isoformat(),
    }
    return list(old.values()), new, repetitions, summary


def curate(manifest, run_dir):
    allowed = {key: row for key, row in manifest.items() if row["split"] != "test"}
    old, new, repeats, comparison = {}, {}, {}, {}
    for kind in FILES:
        old[kind], new[kind], repeats[kind], comparison[kind] = collect(kind, manifest, allowed)
    configuration = cfg()
    settings = configuration["text_preprocessing"]
    dictionary = load_dictionary(ROOT / settings["dictionary_path"])
    version = "raw-v2-" + fingerprint({k: comparison[k]["export_sha256"] for k in FILES})[:12]
    statuses = {}
    candidates = {kind: [] for kind in FILES}
    old_rows = {
        kind: select_processed(PROCESSED[kind], kind, allowed) for kind in FILES
    }
    for kind in FILES:
        ids = [entity_id(kind, row) for row in old_rows[kind]]
        require(ids == [entity_id(kind, row) for row in old[kind]], "V1 processed/raw ID order mismatch")
        for raw, processed in zip(old[kind], old_rows[kind]):
            entry = allowed[kind, entity_id(kind, raw)]
            require(raw["post_id"] == entry["post_id"], "V1 raw parent mismatch")
            check = process_row(raw, entry, dictionary, settings, configuration["version"])
            require({key: str(value) for key, value in check.items()} == processed,
                    "V1 processed row fails deterministic replay")
        for raw in new[kind]:
            eid = entity_id(kind, raw)
            key = (kind, eid)
            if repeats[kind][eid] != 1:
                statuses[key] = "ambiguous_duplicate_id"
            elif not raw["post_id"] or not basic(raw["text"]) or not date_is_valid(raw["created_at"]):
                statuses[key] = "invalid_metadata_or_text"
            else:
                candidates[kind].append(raw)

    dc = configuration["duplicate_detection"]
    edges = discover(
        {kind: old[kind] + candidates[kind] for kind in FILES},
        dc["near_duplicate_similarity"], dc["min_comment_chars"], dc["min_comment_tokens"],
        dc["common_text_review_min_distinct_posts"],
    )
    novel_keys = {(kind, entity_id(kind, row)) for kind in FILES for row in candidates[kind]}
    near = []
    for edge in edges:
        keys = {(edge["entity_type"], edge[field]) for field in ("entity_a", "entity_b")}
        if edge["match_type"] == "near" and keys & novel_keys:
            near.append(edge)
            for key in keys & novel_keys:
                statuses[key] = "near_duplicate_pending_review"

    additions = {kind: [] for kind in FILES}
    accepted_posts = {}
    accepted_manifest = []
    for kind in FILES:
        occupied = defaultdict(set)
        for raw, processed in zip(old[kind], old_rows[kind]):
            for field, value in text_keys(raw, processed):
                occupied[field, value].add(processed["split"])
        options = []
        for raw in candidates[kind]:
            eid = entity_id(kind, raw)
            key = kind, eid
            if key in statuses:
                continue
            if kind == "post":
                parent = {"split_group_id": "G_" + eid, "duplicate_group_id": "", "split": "train"}
            else:
                parent = allowed.get(("post", raw["post_id"])) or accepted_posts.get(raw["post_id"])
                if parent is None or parent["split"] != "train":
                    statuses[key] = "parent_not_eligible_for_train"
                    continue
            entry = {
                "entity_type": kind, "entity_id": eid, "post_id": raw["post_id"], "dataset_version": version,
                **{col: parent[col] for col in ("split", "split_group_id", "duplicate_group_id")},
            }
            processed = process_row(raw, entry, dictionary, settings, configuration["version"])
            keys = text_keys(raw, processed)
            matched_splits = set().union(*(occupied.get(index, set()) for index in keys))
            if matched_splits:
                statuses[key] = "exact_text_matches_v1_" + "_and_".join(sorted(matched_splits))
            elif not any(raw[field] in valid for field, valid in LABELS[kind].items()):
                statuses[key] = "no_valid_task_label"
            else:
                options.append((raw, processed, entry, keys))

        labels_by_text = defaultdict(set)
        for raw, _, _, keys in options:
            for key in keys:
                labels_by_text[key].add(tuple(raw[field] for field in LABELS[kind]))
        admitted_keys = set()
        # The first row in export order represents identical, consistently labeled text.
        for raw, processed, entry, keys in options:
            key = kind, entry["entity_id"]
            if any(len(labels_by_text[index]) > 1 for index in keys):
                statuses[key] = "exact_new_text_conflicting_labels"
            elif admitted_keys.intersection(keys):
                statuses[key] = "exact_new_text_repeated"
            else:
                statuses[key] = "accepted"
                admitted_keys.update(keys)
                additions[kind].append(processed)
                accepted_manifest.append(entry)
                if kind == "post":
                    accepted_posts[entry["post_id"]] = entry

    assert_no_crossing([*manifest.values(), *accepted_manifest])
    groups = {row["split_group_id"] for row in allowed.values()}
    require(all(row["split_group_id"] not in groups or ("post", row["post_id"]) in allowed
                for row in accepted_manifest), "New post group collides with V1")
    delta = []
    for kind in FILES:
        for raw in new[kind]:
            eid = entity_id(kind, raw)
            delta.append({
                "entity_type": kind, "entity_id": eid, "post_id": raw["post_id"],
                "disposition": statuses[kind, eid],
            })
        comparison[kind]["dispositions"] = dict(Counter(r["disposition"] for r in delta if r["entity_type"] == kind))
        comparison[kind]["accepted_label_coverage"] = label_coverage(additions[kind], kind)
        comparison[kind]["new_raw_sha256"] = fingerprint(new[kind])

    for kind, stem in (("post", "posts"), ("comment", "comments")):
        write_csv(run_dir / "raw" / (stem + ".csv"), old[kind] + new[kind])
        write_csv(run_dir / "processed" / (stem + ".csv"), old_rows[kind] + additions[kind])
    write_csv(run_dir / "split_manifest_train_validation.csv", [*allowed.values(), *accepted_manifest])
    write_csv(run_dir / "intake_disposition.csv", delta, ["entity_type", "entity_id", "post_id", "disposition"])
    write_csv(run_dir / "near_duplicate_review.csv", near,
              ["candidate_id", "entity_type", "entity_a", "entity_b", "post_a", "post_b", "match_type",
               "similarity", "common_template_flag", "short_post_flag"])
    return version, old_rows, additions, comparison, len(near)


def text_keys(raw, processed):
    # Matching includes the raw NFC form and both project model-input representations.
    return {("raw_basic", basic(raw["text"])), ("text_basic", processed["text_basic"]),
            ("text_clean", processed["text_clean"])}


def local_run_dir():
    path = LOCAL / uuid4().hex
    path.mkdir(parents=True)
    return path

"""Validate and append exactly 300 local synthetic variants with auditable V3 lineage."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import io
import os
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np

from ml.preprocessing.data import ROOT, SCHEMAS, digest, read_csv, trigrams, write_csv, write_json
from ml.preprocessing.feature_pipeline import vectorizers
from ml.preprocessing.pipeline import cfg, process_row
from ml.preprocessing.raw_v3_a import BASE, BASE_REPORT, LOCAL, RAW, REPORT, features, summarize
from ml.preprocessing.text import anonymize, basic, load_dictionary
from ml.training.config import registries
from ml.training.data import index_unique, require
from ml.training.raw_v2_data_a import fingerprint, read_json


def draft_rows(path, comments, existing_ids, now):
    source = {row["comment_id"]: row for row in read_csv(BASE / "processed/comments.csv")
              if row["split"] == "train" and row["sentiment"] == "positive"}
    reference = read_json(BASE_REPORT)
    drafts = [line.split("|") for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    require(len(drafts) == 150 and len({fields[0] for fields in drafts}) == 150
            and all(len(fields) == 3 for fields in drafts), "Need 150 unique provenanced sources with two variants each")
    real_text = defaultdict(set)
    for row in comments:
        form = basic(row["text_basic"]).casefold()
        grams = frozenset(trigrams(form))
        real_text[len(grams)].add((form, grams))
    generated, lineage, checked = [], [], []
    group_counts = Counter()
    for eid, *variants in drafts:
        origin = source[eid]
        require(eid in existing_ids and len(origin["text_basic"]) >= 8, "Draft origin missing or too short")
        group_counts[origin["split_group_id"]] += len(variants)
        for text in variants:
            require(len(text) >= 18 and anonymize(text) == text, "Synthetic text invalid or contains a maskable identifier")
            form = basic(text).casefold()
            grams = set(trigrams(form))
            lower, upper = int(0.9 * len(grams)), int(len(grams) / 0.9) + 1
            max_score = 0.0
            for length in range(lower, upper + 1):
                for other, their_grams in real_text[length]:
                    require(form != other, "Exact synthetic duplicate")
                    overlap = len(grams & their_grams)
                    max_score = max(max_score, overlap / (len(grams) + length - overlap))
            original_grams = set(trigrams(origin["text_basic"].casefold()))
            source_score = len(grams & original_grams) / len(grams | original_grams)
            require(max_score < 0.90 and source_score < 0.75,
                    f"Synthetic text too close to an earlier row, source={eid}")
            real_text[len(grams)].add((form, frozenset(grams)))
            identifier = f"SYN_C{len(generated)+1:04d}"
            require(identifier not in existing_ids, "Synthetic ID already present")
            generated.append({"comment_id": identifier, "post_id": origin["post_id"], "text": text, "created_at": now,
                              "sentiment": "positive", "is_spam": origin["is_spam"], "comment_role": origin["comment_role"]})
            lineage.append({"synthetic_id": identifier, "source_entity_id": eid, "post_id": origin["post_id"],
                            "split_group_id": origin["split_group_id"], "source_dataset": reference["dataset_version"],
                            "augmentation_method": "assistant_authored_contextual_paraphrase",
                            "is_synthetic": 1, "generated_at": now})
            checked.append({"synthetic_id": identifier, "source_entity_id": eid,
                            "max_prior_masked_trigram_similarity": round(max_score, 6),
                            "source_trigram_similarity": round(source_score, 6), "human_reviewed": False})
    require(len(generated) == 300 and max(group_counts.values()) <= 18, "Synthetic count or source-group cap mismatch")
    return generated, lineage, checked, group_counts


def build_folds(real_rows, additions, lineage, source, output):
    task_ids = ("comment_role", "comment_sentiment", "comment_spam")
    old_cv = read_csv(source / "cv_manifest.csv")
    links = {r["synthetic_id"]: r for r in lineage}
    original = {r["comment_id"]: r for r in real_rows if r["split"] == "train"}
    extra = {r["comment_id"]: r for r in additions}
    summary, synth_folds = {}, []
    for task_id in task_ids:
        cv = index_unique((r for r in old_cv if r["task_id"] == task_id), lambda r: r["entity_id"])
        require(set(cv) == set(original), "Incomplete real CV")
        for identifier, link in links.items():
            origin = cv[link["source_entity_id"]]
            require(origin["split_group_id"] == link["split_group_id"], "Synthetic source group mismatch")
            synth_folds.append({**origin, "entity_id": identifier, "source_entity_id": link["source_entity_id"],
                                "is_synthetic": 1, "eligible_for_cv_evaluation": 0})
        summary[task_id] = []
        for fold in ("0", "1", "2"):
            held = [r for eid, r in original.items() if cv[eid]["cv_validation_fold"] == fold]
            fit = [r for eid, r in original.items() if cv[eid]["cv_validation_fold"] != fold]
            added = [row for eid, row in extra.items() if cv[links[eid]["source_entity_id"]]["cv_validation_fold"] != fold]
            require(not ({r["split_group_id"] for r in fit + added} & {r["split_group_id"] for r in held})
                    and not ({r["post_id"] for r in fit + added} & {r["post_id"] for r in held}),
                    "Synthetic relatives crossed fold")
            detail = {"fold": int(fold), "real_fit": len(fit), "synthetic_fit": len(added),
                      "synthetic_excluded": len(extra)-len(added), "real_held": len(held), "synthetic_held": 0}
            for name, transformer in vectorizers().items():
                if name == "tfidf_char":
                    continue
                matrix = transformer.fit_transform([r["text_basic"] for r in fit + added]).tocsr()
                other = transformer.transform([r["text_basic"] for r in held])
                if name == "tfidf_word":
                    np.testing.assert_allclose(transformer.idf_, np.log((1 + matrix.shape[0]) / (1 + matrix.getnnz(axis=0))) + 1)
                detail[name] = {"train": list(matrix.shape), "held": list(other.shape)}
            summary[task_id].append(detail)
    write_csv(output / "synthetic_cv_assignment.csv", synth_folds)
    return summary


def append_atomic(path, original, generated, expected_sha, output):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=SCHEMAS["comment"], lineterminator="\r\n")
    writer.writerows(generated)
    append = buffer.getvalue().encode("utf-8")
    separator = b"" if original.endswith((b"\r", b"\n")) else b"\r\n"
    backup = output / "backup_comment_before_append.csv"
    if not backup.exists():
        with backup.open("xb") as stream:
            stream.write(original)
    require(digest(backup) == expected_sha, "Backup digest mismatch")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".v3-comment-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(original)
            stream.write(separator + append)
            stream.flush()
            os.fsync(stream.fileno())
        rows = read_csv(temporary)
        real = read_csv(backup)
        require(rows == real + generated and temporary.read_bytes().startswith(original), "Append changed original CSV records")
        after = digest(temporary)
        require(digest(path) == expected_sha, "Raw comment changed during V3 preparation")
        os.replace(temporary, path)
        require(digest(path) == after and len(rows) == len(real) + 300, "Post-append verification failed")
        return {"before_rows": len(real), "after_rows": len(rows), "sha256_before": expected_sha, "sha256_after": after,
                "backup_path": backup.relative_to(ROOT).as_posix(), "source_bytes_preserved_as_prefix": True}
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def commit_staged(report_path):
    report = read_json(report_path)
    require(not report["raw_append_completed"] and not registries()[2]["test"]["enabled"], "Expected staged V3 with Test locked")
    output = (ROOT / report["local_artifacts"]).resolve()
    require(output.is_relative_to(LOCAL.resolve())
            and all(digest(output / p) == sha for p, sha in report["artifact_sha256"].items()),
            "Staged V3 artifacts changed")
    real = read_json(ROOT / report["real_report"])
    require(all(digest(ROOT / p) == sha for p, sha in real["input_sha256"].items()), "Raw or config changed before commit")
    path = RAW["comment"]
    generated = read_csv(output / "synthetic_raw.csv")
    require(len(generated) == 300, "Staged synthetic row count changed")
    report["raw_append"] = append_atomic(path, path.read_bytes(), generated,
                                       report["raw_append"]["sha256_before"], output)
    report["raw_append_completed"] = True
    write_json(report_path, report)
    print("Appended 300 staged synthetic rows. Raw CSV and report verified.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-report", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--commit-staged", type=Path)
    args = parser.parse_args()
    if args.commit_staged:
        require(not args.real_report and not args.draft, "Use a staged report by itself")
        commit_staged(args.commit_staged.resolve())
        return
    require(args.real_report and args.draft, "Supply --real-report and --draft")
    real_path = args.real_report.resolve()
    real = read_json(real_path)
    source = (ROOT / real["local_artifacts"]).resolve()
    require(source.is_relative_to(LOCAL.resolve()), "Expected local V3 real artifacts")
    input_digests = {ROOT / p: sha for p, sha in real["input_sha256"].items()}
    require(all(digest(p) == sha for p, sha in input_digests.items())
            and all(digest(source / p) == sha for p, sha in real["artifact_sha256"].items()), "Real V3 snapshot changed")
    require(not registries()[2]["test"]["enabled"] and not real["test_evaluated"], "Test lock changed")
    draft_sha = digest(args.draft)
    now = datetime.now(timezone.utc).isoformat()
    version = "raw-v3-" + fingerprint([real["dataset_version"], draft_sha])[:12]
    comments = read_csv(source / "processed/comments.csv")
    raw_path = RAW["comment"]
    raw_before = raw_path.read_bytes()
    existing_ids = {row["comment_id"] for row in read_csv(raw_path)}
    generated, lineage, checks, group_counts = draft_rows(args.draft, comments, existing_ids, now)
    batch = uuid4().hex
    output, report = LOCAL / batch, REPORT / batch
    manifest_rows = read_csv(source / "manifest_train_validation.csv")
    real_manifest = {(r["entity_type"], r["entity_id"]): r for r in manifest_rows}
    settings = cfg()
    dictionary = load_dictionary(ROOT / settings["text_preprocessing"]["dictionary_path"])
    additions, synthetic_manifest = [], []
    for row, link in zip(generated, lineage):
        parent = real_manifest["post", row["post_id"]]
        origin = real_manifest["comment", link["source_entity_id"]]
        require(all(r["split"] == "train" and r["split_group_id"] == link["split_group_id"] for r in (parent, origin))
                and origin["post_id"] == row["post_id"], "Synthetic source and parent differ from V3 real Train")
        entry = {"entity_type": "comment", "entity_id": row["comment_id"], "post_id": row["post_id"], "split": "train",
                 "split_group_id": parent["split_group_id"], "duplicate_group_id": parent["duplicate_group_id"],
                 "dataset_version": version, "is_synthetic": 1, "source_entity_id": link["source_entity_id"],
                 "source_dataset": link["source_dataset"]}
        additions.append(process_row(row, entry, dictionary, settings["text_preprocessing"], settings["version"]))
        synthetic_manifest.append(entry)
    write_csv(output / "synthetic_lineage.csv", lineage)
    write_csv(output / "synthetic_checks.csv", checks)
    write_csv(output / "synthetic_raw.csv", generated, SCHEMAS["comment"])
    write_csv(output / "manifest_train_validation.csv", manifest_rows + synthetic_manifest)
    write_csv(output / "processed/comments.csv", [dict(r, is_synthetic=0) for r in comments]
              + [dict(r, is_synthetic=1) for r in additions])
    posts = read_csv(source / "processed/posts.csv")
    write_csv(output / "processed/posts.csv", [dict(r, is_synthetic=0) for r in posts])
    synthetic_cv = build_folds(comments, additions, lineage, source, output)
    augmented = features(comments + additions, output / "comment_augmented_reductions.npz")
    require(digest(args.draft) == draft_sha and all(digest(p) == sha for p, sha in input_digests.items()),
            "Input changed during staging")
    preflight = {"status": "verified_before_raw_append", "after_expected": len(existing_ids) + 300, "version": version}
    write_json(output / "preflight.json", preflight)
    failure = None
    try:
        raw_audit = append_atomic(raw_path, raw_before, generated, input_digests[raw_path], output)
    except PermissionError as error:
        require(digest(raw_path) == input_digests[raw_path], "Raw changed while trying to append")
        failure = error
        raw_audit = {
            "status": "staged_pending_atomic_append", "before_rows": len(existing_ids),
            "after_rows": len(existing_ids), "planned_rows": len(existing_ids) + len(generated),
            "sha256_before": input_digests[raw_path], "sha256_after": digest(raw_path),
            "backup_path": (output / "backup_comment_before_append.csv").relative_to(ROOT).as_posix(),
            "windows_error": error.winerror,
        }
    report_dir = report
    write_json(report_dir / "experiment.json", {
        "dataset_version": version, "real_report": real_path.relative_to(ROOT).as_posix(),
        "local_artifacts": output.relative_to(ROOT).as_posix(), "test_evaluated": False,
        "raw_append_completed": failure is None,
        "raw_append": raw_audit, "generated_at": now, "created_at_definition": "UTC synthesis time; not Facebook event time",
        "human_reviewed": False, "draft_sha256": draft_sha,
        "source_group_count": len(group_counts), "max_group_synthetic_count": max(group_counts.values()),
        "source_id_count": len({row["source_entity_id"] for row in lineage}),
        "synthetic_train": summarize(additions, "comment"),
        "combined_comment_train": summarize([r for r in comments if r["split"] == "train"] + additions, "comment"),
        "synthetic_cv": synthetic_cv, "augmented_comment_dimensionality_reduction": augmented,
        "artifact_sha256": {p.relative_to(output).as_posix(): digest(p) for p in output.rglob("*") if p.is_file()},
    })
    if failure is not None:
        print(f"300 synthetic rows staged. Windows denied atomic replacement. Report: {report_dir.relative_to(ROOT)}",
              flush=True)
        return
    print(f"Appended 300 synthetic rows. Report: {report_dir.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()

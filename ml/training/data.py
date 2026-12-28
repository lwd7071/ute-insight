"""Load locked splits by entity ID; never expose Test rows to the trainer."""
from collections import defaultdict
from ml.preprocessing.data import ROOT, read_csv, digest
from ml.preprocessing.verify import ORIGINAL_HASHES
from ml.preprocessing.feature_pipeline import META
from ml.preprocessing.text import load_dictionary, independent_seed, normalize
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index_unique(rows, key):
    result = {}
    for row in rows:
        value = key(row)
        require(value not in result, f"Duplicate key: {value}")
        result[value] = row
    return result


class LockedDataset:
    def __init__(self, root=ROOT, *, dataset_version):
        self.root = root
        self.version = dataset_version
        files = {kind: root / f"data/processed/{stem}_processed.csv" for kind, stem in (("post", "posts"), ("comment", "comments"))}
        split_path = root / "data/splits/split_manifest.csv"
        cv_path = root / "data/splits/cv_manifest.csv"
        require(all(p.is_file() for p in (*files.values(), split_path, cv_path)), "Run data preparation first (see README.md)")
        raw = {name: root / "data/raw" / name for name in ORIGINAL_HASHES}
        require(all(p.is_file() and digest(p) == ORIGINAL_HASHES[name] for name, p in raw.items()), "Raw snapshot missing or SHA-256 mismatch; obtain authorized original CSVs")
        self.provenance = {"dataset_version": dataset_version, "raw_sha256": ORIGINAL_HASHES.copy(), "processed_sha256": {kind: digest(p) for kind, p in files.items()}, "split_version": digest(split_path), "cv_version": digest(cv_path), "preprocessing_config_sha256": digest(root / "configs/preprocessing.yaml"), "dictionary_sha256": digest(root / "configs/teencode.json")}
        self.dictionary = load_dictionary(root / "configs/teencode.json")
        self.manifest = index_unique(read_csv(split_path), lambda r: (r["entity_type"], r["entity_id"]))
        groups = defaultdict(set)
        for (kind, entity_id), row in self.manifest.items():
            require(kind in files and row["dataset_version"] == dataset_version and row["split"] in {"train", "validation", "test"}, "Invalid split manifest")
            groups[row["split_group_id"]].add(row["split"])
            parent = self.manifest.get(("post", row["post_id"]))
            require(parent is not None and parent["split"] == row["split"] and parent["split_group_id"] == row["split_group_id"], "Parent/group leakage")
            require(kind != "post" or entity_id == row["post_id"], "Post ID mismatch")
        require(all(len(s) == 1 for s in groups.values()), "Group crosses locked split")
        self.rows = {}
        seen = set()
        versions = set()
        for kind, path in files.items():
            id_column = f"{kind}_id"
            for row in read_csv(path):
                key = (kind, row[id_column])
                locked = self.manifest.get(key)
                require(key not in seen and locked is not None, "Duplicate or unknown processed ID")
                seen.add(key)
                require(all(row[col] == locked[col] for col in ("post_id", "split_group_id", "split", "dataset_version")), "Processed row differs from split manifest")
                if row["split"] == "test":
                    continue  # No Test text/target is retained or passed to fitting/scoring.
                versions.add(row["preprocess_version"])
                require(row["dictionary_version"] == self.dictionary["dictionary_version"], "Dictionary version mismatch")
                self.rows[key] = row
        require(seen == set(self.manifest) and len(versions) == 1, "Incomplete dataset or mixed preprocess versions")
        self.provenance["preprocess_version"] = versions.pop()
        self.provenance["dictionary_version"] = self.dictionary["dictionary_version"]
        self.cv = index_unique(read_csv(cv_path), lambda r: (r["task_id"], r["entity_id"]))

    def partitions(self, task_id, task, *, fold=None, context=False):
        entity, target, labels = task["entity"], task["target"], set(task["labels"])
        require(not context or entity == "comment", "Context only applies to comments")
        if fold is not None:
            require(fold in (0, 1, 2), "Invalid CV fold")
            expected = {eid for (kind, eid), row in self.rows.items() if kind == entity and row["split"] == "train"}
            entries = {eid: row for (tid, eid), row in self.cv.items() if tid == task_id}
            require(set(entries) == expected, "CV manifest does not exactly cover Train")
            group_folds = defaultdict(set)
            for eid, entry in entries.items():
                source = self.rows[(entity, eid)]
                require(entry["entity_type"] == entity and entry["split_group_id"] == source["split_group_id"] and entry["cv_validation_fold"] in {"0", "1", "2"}, "Invalid CV manifest row")
                group_folds[source["split_group_id"]].add(entry["cv_validation_fold"])
            require(all(len(v) == 1 for v in group_folds.values()), "Group crosses CV folds")
        dictionary = self.dictionary if fold is None else independent_seed(self.dictionary)
        fit, held = [], []
        for (kind, eid), source in self.rows.items():
            if kind != entity or (fold is not None and source["split"] != "train"):
                continue
            row = source.copy()
            if fold is not None:
                row["split"] = "cv_validation" if int(entries[eid]["cv_validation_fold"]) == fold else "train"
                row["text_clean"], rules = normalize(row["text_basic"], dictionary)
                row["teencode_match_count"] = len(rules)
                row["negation_count"] = len(re.findall(r"\b(?:không|chưa|chẳng|đừng)\b", row["text_clean"], re.I))
                row["dictionary_version"] = dictionary["dictionary_version"]
            if context:
                parent = self.rows[("post", row["post_id"])]
                row["post_text_basic"] = parent["text_basic"]
                row["post_text_clean"] = parent["text_clean"] if fold is None else normalize(parent["text_basic"], dictionary)[0]
            require(row[target] in labels, "Unknown target label")
            # Only text and explicitly allowlisted metadata become features.
            safe = {key: row[key] for key in (*META, "split", "split_group_id", "text_basic", "text_clean")}
            if context:
                safe.update({key: row[key] for key in ("post_text_basic", "post_text_clean")})
            item = {"entity_id": eid, "post_id": row["post_id"], "label": row[target], **safe}
            (fit if row["split"] == "train" else held).append(item)
        require(fit and held, "Empty partition")
        require(not ({r["split_group_id"] for r in fit} & {r["split_group_id"] for r in held}), "Fit/holdout group overlap")
        require({r["label"] for r in fit} == labels and {r["label"] for r in held} == labels, "Missing class in partition")
        return fit, held, dictionary

"""Read only the anonymized processed snapshot; never expose raw or held-out Test."""
from pathlib import Path
import csv
import re

import yaml
from ml.preprocessing.text import anonymize
from .schemas import PostListItem

# Additional conservative redaction for common 8-digit student identifiers.
STUDENT_ID = re.compile(r"(?i)(?<!\w)(?:2\d{7}|(?:mssv|mã\s+sinh\s+viên)\s*[:=]?\s*\d{8})(?!\w)")

def safe_text(text: str) -> str:
    return STUDENT_ID.sub("[USER]", anonymize(text))

class Corpus:
    def __init__(self, root: Path):
        config = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8"))
        self.version = config["dataset_version"]
        self.records: list[PostListItem] = []
        for entity, stem in (("post", "posts"), ("comment", "comments")):
            path = root / "data/processed" / f"{stem}_processed.csv"
            with path.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    if row["dataset_version"] != self.version:
                        raise ValueError("Dataset version mismatch")
                    if row["split"] == "test":
                        continue
                    self.records.append(PostListItem(
                        id=row[f"{entity}_id"], entity=entity, post_id=row["post_id"],
                        split=row["split"], text_basic=safe_text(row["text_basic"]),
                        text_clean=safe_text(row["text_clean"]), topic=row.get("topic") or None,
                        comment_role=row.get("comment_role") or None,
                        sentiment=row["sentiment"], is_spam=row["is_spam"],
                    ))
        self.posts = {r.post_id: r for r in self.records if r.entity == "post"}
        if not self.posts or any(r.post_id not in self.posts for r in self.records):
            raise ValueError("Incomplete processed corpus")
        if len({(r.entity, r.id) for r in self.records}) != len(self.records):
            raise ValueError("Duplicate corpus IDs")

    def list(self, *, entity, split, q, limit, offset):
        query = safe_text(q).casefold()
        rows = [r for r in self.records
                if (entity == "all" or r.entity == entity)
                and (split == "all" or r.split == split)
                and (not query or query in r.text_basic.casefold() or query in r.text_clean.casefold())]
        return rows[offset:offset + limit], len(rows)

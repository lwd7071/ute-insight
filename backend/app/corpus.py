"""Read only the anonymized processed snapshot; never expose raw or held-out Test."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import re
from datetime import datetime

import yaml
from ml.preprocessing.text import anonymize
from .schemas import (PostListItem, RecordDetail, DatasetInfo, DatasetStatsResponse,
                      DatasetSplitStats, EntityCounts, VisibleSplitCounts, SplitIntegrity, SnapshotAudit)

# Additional conservative redaction for common 8-digit student identifiers.
STUDENT_ID = re.compile(r"(?i)(?<!\w)(?:2\d{7}|(?:mssv|mã\s+sinh\s+viên)\s*[:=]?\s*\d{8})(?!\w)")

def safe_text(text: str) -> str:
    return STUDENT_ID.sub("[USER]", anonymize(text))

class Corpus:
    def __init__(self, root: Path):
        config = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8"))
        self.root = root
        self.version = config["dataset_version"]
        self.records: list[PostListItem] = []
        self.details: dict[tuple[str, str], RecordDetail] = {}
        self.search_timestamps = {}
        for entity, stem in (("post", "posts"), ("comment", "comments")):
            path = root / "data/processed" / f"{stem}_processed.csv"
            with path.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    if row["dataset_version"] != self.version:
                        raise ValueError("Dataset version mismatch")
                    if row["split"] == "test":
                        continue
                    # Safe canonical timestamp from processed metadata.
                    try:
                        timestamp = datetime.fromisoformat(row["created_at"]).isoformat()
                    except (KeyError, ValueError):
                        timestamp = None
                    self.search_timestamps[(entity, row[f"{entity}_id"])] = timestamp
                    item = PostListItem(
                        id=row[f"{entity}_id"], entity=entity, post_id=row["post_id"],
                        split=row["split"], text_basic=safe_text(row["text_basic"]),
                        text_clean=safe_text(row["text_clean"]), topic=row.get("topic") or None,
                        comment_role=row.get("comment_role") or None,
                        sentiment=row["sentiment"], is_spam=row["is_spam"],
                    )
                    self.records.append(item)
                    self.details[(entity, item.id)] = RecordDetail(
                        **item.model_dump(),
                        text_display=safe_text(row["text_display"]),
                        split_group_id=row["split_group_id"],
                        duplicate_group_id=row.get("duplicate_group_id") or None,
                        preprocess_version=row["preprocess_version"],
                        dictionary_version=row["dictionary_version"],
                        normalization_rule_ids=[safe_text(rule) for rule in
                                                row["normalization_rule_ids"].split(";") if rule],
                        teencode_match_count=int(row["teencode_match_count"]),
                        is_low_signal=row["is_low_signal"] == "1",
                    )
        self.posts = {r.post_id: r for r in self.records if r.entity == "post"}
        if not self.posts or any(r.post_id not in self.posts for r in self.records):
            raise ValueError("Incomplete processed corpus")
        if len({(r.entity, r.id) for r in self.records}) != len(self.records):
            raise ValueError("Duplicate corpus IDs")

        self.comments_by_post: dict[str, list[RecordDetail]] = defaultdict(list)
        for row in self.records:
            if row.entity == "comment":
                parent = self.posts[row.post_id]
                detail = self.details[("comment", row.id)]
                parent_detail = self.details[("post", parent.id)]
                if row.split != parent.split or detail.split_group_id != parent_detail.split_group_id:
                    raise ValueError("Post/comment split mismatch")
                self.comments_by_post[row.post_id].append(detail)

    def list(self, *, entity, split, q, limit, offset, post_id=None,
             topic=None, comment_role=None, sentiment=None, is_spam=None):
        query = safe_text(q).casefold()
        rows = [r for r in self.records
                if (entity == "all" or r.entity == entity)
                and (split == "all" or r.split == split)
                and (post_id is None or r.post_id == post_id)
                and (topic is None or r.topic == topic)
                and (comment_role is None or r.comment_role == comment_role)
                and (sentiment is None or r.sentiment == sentiment)
                and (is_spam is None or r.is_spam == is_spam)
                and (not query or query in r.text_basic.casefold() or query in r.text_clean.casefold())]
        return rows[offset:offset + limit], len(rows)


    def post_detail(self, post_id):
        post = self.posts.get(post_id)
        if post is None:
            return None
        return self.details[("post", post.id)]

    def comments(self, post_id, *, limit, offset, q="", comment_role=None,
                 sentiment=None, is_spam=None):
        query = safe_text(q).casefold()
        rows = [r for r in self.comments_by_post.get(post_id, [])
                if (comment_role is None or r.comment_role == comment_role)
                and (sentiment is None or r.sentiment == sentiment)
                and (is_spam is None or r.is_spam == is_spam)
                and (not query or query in r.text_basic.casefold() or query in r.text_clean.casefold())]
        return rows[offset:offset+limit], len(rows)

    @staticmethod
    def _counts(rows):
        counts = Counter(row.entity for row in rows)
        return EntityCounts(post=counts["post"], comment=counts["comment"])

    def dataset_info(self):
        return DatasetInfo(
            dataset_version=self.version,
            visible_counts=self._counts(self.records),
            visible_splits=VisibleSplitCounts(
                train=self._counts([r for r in self.records if r.split == "train"]),
                validation=self._counts([r for r in self.records if r.split == "validation"]),
            ),
        )

    def _snapshot_audit(self, visible_splits):
        # Pre-existing reports: only aggregate counts, never IDs or Test labels.
        try:
            split = json.loads((self.root / "reports/split_report.json").read_text(encoding="utf-8"))
            leakage = json.loads((self.root / "reports/leakage_report.json").read_text(encoding="utf-8"))
            for name in ("train", "validation"):
                for entity in ("post", "comment"):
                    if split["counts"][name][f"{entity}:__size__:"] != getattr(getattr(visible_splits, name), entity):
                        return None
            counts = split["counts"]["test"]
            return SnapshotAudit(
                locked_test_counts=EntityCounts(post=counts["post:__size__:"], comment=counts["comment:__size__:"]),
                post_group_overlap=leakage["post_group_overlap"],
                split_group_overlap=leakage["split_group_overlap"],
                accepted_duplicate_edge_cross_split=leakage["accepted_duplicate_edge_cross_split"],
                accepted_duplicate_edges=leakage["accepted_duplicate_edges"],
                rejected_duplicate_links=leakage["rejected_duplicate_links"],
                normalized_cross_split_exception_count=len(leakage["normalized_long_text_cross_split_exceptions"]),
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def stats(self):
        # Aggregate only records already admitted by the visible corpus.
        stats, posts, groups = {}, {}, {}
        label_columns = {
            "post": {"post_topic": "topic", "post_sentiment": "sentiment", "post_spam": "is_spam"},
            "comment": {"comment_role": "comment_role", "comment_sentiment": "sentiment", "comment_spam": "is_spam"},
        }
        from .schemas import Topic, CommentRole, Sentiment, Spam
        from typing import get_args
        domains = {"post_topic": Topic, "comment_role": CommentRole,
                   "post_sentiment": Sentiment, "comment_sentiment": Sentiment,
                   "post_spam": Spam, "comment_spam": Spam}
        for split in ("train", "validation"):
            rows = [r for r in self.details.values() if r.split == split]
            posts[split] = {r.post_id for r in rows}
            groups[split] = {r.split_group_id for r in rows}
            labels = {task: dict.fromkeys(get_args(domain), 0) for task, domain in domains.items()}
            for row in rows:
                for task, column in label_columns[row.entity].items():
                    labels[task][getattr(row, column)] += 1
            stats[split] = DatasetSplitStats(
                records=self._counts(rows), unique_posts=len(posts[split]),
                split_groups=len(groups[split]), labels=labels,
                low_signal=self._counts([r for r in rows if r.is_low_signal]),
            )
        integrity = SplitIntegrity(
            visible_post_overlap=len(posts["train"] & posts["validation"]),
            visible_group_overlap=len(groups["train"] & groups["validation"]),
        )
        issues = []
        if integrity.visible_post_overlap or integrity.visible_group_overlap:
            issues.append({"code": "visible_split_overlap", "message": "Visible split groups overlap."})
        dataset = self.dataset_info()
        audit = self._snapshot_audit(dataset.visible_splits)
        if audit is None:
            issues.append({"code": "snapshot_audit_unavailable", "message": "Saved snapshot audit unavailable or inconsistent."})
        elif audit.post_group_overlap or audit.split_group_overlap or audit.accepted_duplicate_edge_cross_split:
            issues.append({"code": "snapshot_split_overlap", "message": "Saved snapshot audit reports overlap."})
        return DatasetStatsResponse(dataset=dataset, splits=stats, split_integrity=integrity,
                                    saved_snapshot_audit=audit, issues=issues)

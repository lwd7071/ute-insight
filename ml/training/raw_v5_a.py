"""Dependencies of the retained V6 classifiers and paired experiments."""

import hashlib
from collections import defaultdict

from ml.preprocessing.raw_v5_a import SEED


def cap_pool(rows, cap):
    groups = defaultdict(list)
    for r in rows:
        groups[r["split_group_id"]].append(r)

    def order(value):
        return hashlib.sha256(f"v5-dose-{SEED}/{value}".encode()).hexdigest()

    for group, data in groups.items():
        groups[group] = sorted(
            data, key=lambda r: order(r.get("comment_id", r["post_id"]))
        )[:cap]
    return [
        groups[group][i]
        for i in range(cap)
        for group in sorted(groups, key=order)
        if i < len(groups[group])
    ]

"""Frozen local affect on short, overlapping spans. No training, classification or label input."""

import re
from pathlib import Path

from ml.training.v6affect_encode import HASHES as HASHES
from ml.training.v6affect_encode import check
from ml.training.v6affect_encode import text_hash as text_hash
from ml.training.v6sem_encode import digest as digest
from ml.training.v6sem_encode import rows

D = Path("artifacts/v6tri")
P = Path("reports/models_a/v6tri")


def spans(txt):
    parts = re.split(
        r"[;:!?…\n.]+|,\s+|\s+(?=nhưng |tuy nhiên |dù vậy |mặc dù |vậy mà )",
        txt,
        flags=re.I,
    )
    pieces = []
    for s in parts:
        w = s.split()
        if len(w) < 3:
            continue
        for j in range(0, len(w), 15):
            if j > 0 and len(w) - j < 6:
                break
            pieces.append(" ".join(w[j : j + 22]))
            if j + 22 >= len(w):
                break
    if len(pieces) > 20:
        pieces = pieces[:10] + pieces[-10:]
    return list(dict.fromkeys(pieces)) or [txt]


def guard(part):
    check(part)
    if part == "validation":
        assert (
            digest(D / "selection.json") == (D / "selection.sha256").read_text().strip()
        )


def input_text(part):
    guard(part)
    raw = rows(part, "post")
    texts = [r["text_basic"] for r in raw]
    units = [spans(t) for t in texts]
    return texts, [s for u in units for s in u], [len(u) for u in units]


# Historical encoder source hash in the sealed cache, not this read-only adapter.
CACHE_WRITER_SHA = "b4f4095129fe1a068fab2fc27694156fbabf59e310ab29f0a62cea9aed63d47b"

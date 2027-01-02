"""Local frozen sentiment encoder. Inputs limited to real V6 Train and sealed-selection Validation."""

import hashlib
import json
import re
from pathlib import Path

from ml.training.config import registries
from ml.training.v6sem_encode import digest as digest

D = Path("artifacts/v6affect")
P = Path("reports/models_a/v6affect")
MODEL = D / "visobert"
HASHES = {
    "model.safetensors": "2d4ffc61ec021f6a366a84c8f5eea93b55047a24fcdae8b9763fd16bd0a3f24b",
    "config.json": "04499fbdf5bb3ff5c93abf63c845670387485fdd16e9472847f1168a5dda102b",
    "tokenizer.json": "aec0ca8948acb11682e26487719297f9ea011756fd24d5564b8f51cf01ea7c8a",
    "tokenizer_config.json": "501416f1ad045eb23ac90401dcf14f6b64fc1317372e23714991f3e45e3186eb",
    "special_tokens_map.json": "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
}
REV = "d7738b85200272f10ba8b048d80236c8c582b581"


def check(part):
    if (
        part not in ("train", "validation")
        or not __debug__
        or registries()[2]["test"]["enabled"]
    ):
        raise ValueError("locked split or unsafe runtime")
    if part == "validation":
        assert (
            digest(D / "selection.json") == (D / "selection.sha256").read_text().strip()
        )


def text_hash(texts):
    return hashlib.sha256(json.dumps(texts).encode()).hexdigest()


def pieces(t):
    # Separate courtesy closings from a request, keeping short standalone expressions.
    w = re.sub(
        r"(?i)(?<=.{24})\s+(?:e|em|mình|tui|m|tớ|mình xin|em xin)?\s*(?:c[áả]m ?[ơo]n|thanks?|tks|c[ảa]m ?ơn|cơn|cam on|cơn ạ|cám ơn)\b.{0,40}$",
        "",
        t,
    )
    w = w.strip() or t
    parts = [
        p.strip() for p in re.split(r"(?<=[.!?…])\s+|\n+", w) if len(p.strip()) >= 8
    ]
    if len(parts) > 6:
        parts = parts[:3] + parts[-3:]
    return [w] + (parts if len(parts) > 1 else [])


# Historical encoder source hash in the sealed cache, not this read-only adapter.
CACHE_WRITER_SHA = "717bc09b203de909de6332c0d3002aa69a922a0c622050ff0da4d8d4e36dbb3b"

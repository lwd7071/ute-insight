"""Dependencies of the retained V6 classifiers and paired experiments."""

import re
import unicodedata

import numpy as np

PHRASES = (
    (
        "question",
        r"\b(?:sao|tai sao|the nao|bao nhieu|o dau|khi nao|ai biet|cho hoi|duoc khong|phai khong|khong a|ko a)\b",
    ),
    ("thanks", r"\b(?:cam on|thanks|thank you|tks|cmon|camon)\b"),
    (
        "answer",
        r"\b(?:ban vao|ban co the|ban nen|theo minh|theo em|cu vao|lien he|lam nhu|co the)\b",
    ),
    ("negation", r"\b(?:khong|ko|kh|chua|chang|dung|deo|chả)\b"),
    (
        "positive",
        r"\b(?:tuyet voi|rat tot|hai long|yeu thich|vui qua|chuc mung|may man|ung ho|cam on|qua tot|xinh qua)\b",
    ),
    (
        "negative",
        r"\b(?:that vong|chan qua|te qua|buon|buc minh|uc che|qua te|khong tot|khong hai long|lo lang|lua dao|qua kho)\b",
    ),
    (
        "promotion",
        r"\b(?:inbox|ib|sale|giam gia|khuyen mai|tuyen dung|dang ky ngay|chot don|gia re|kiem tien)\b",
    ),
    ("politeness", r"\b(?:a|da|nha|nhe|voi a|giup em|giup minh)\b"),
)

SIGNALS = tuple(n for n, _ in PHRASES) + (
    "question_mark",
    "exclamation",
    "positive_emoji",
    "negative_emoji",
    "short",
    "repeat_punct",
    "link_or_phone",
    "negated_positive",
)


def fold_text(text):
    return "".join(
        c
        for c in unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
        if unicodedata.category(c) != "Mn"
    )


def cues(rows):
    values = []
    for row in rows:
        raw = row["text_basic"]
        text = fold_text(raw)
        matches = [bool(re.search(pattern, text)) for _, pattern in PHRASES]
        negated = bool(
            re.search(
                r"\b(?:khong|ko|chua|chang)\s+(?:rat\s+)?(?:tot|vui|hai long|thich|hay)\b",
                text,
            )
        )
        values.append(
            matches
            + [
                "?" in raw,
                "!" in raw,
                any(c in raw for c in "😊😍🥰❤️❤👍😂"),
                any(c in raw for c in "😢😭😡😞💔"),
                len(text.split()) <= 3,
                bool(re.search(r"[!?]{2,}", raw)),
                bool(re.search(r"(?:https?://|\b(?:url|phone|link)\b|\d{8,})", text)),
                negated,
            ]
        )
    return np.asarray(values, dtype=float).reshape(len(rows), len(SIGNALS))

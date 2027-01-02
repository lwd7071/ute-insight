"""Dependencies of the retained V6 classifiers and paired experiments."""

import re

import numpy as np
from scipy import sparse

from ml.training.raw_v3_deep_features_a import CueFeatures

POS = r"(?:cảm ơn|cám ơn|tuyệt vời|rất tốt|hài lòng|thích quá|rất thích|vui quá|chúc mừng|thương quá|may quá|nhẹ nhõm|ưng ý|ủng hộ|biết ơn|quá hay|quá đẹp|xịn quá|đỉnh|mê quá|tự hào|yên tâm|dễ chịu|đáng khen)"

NEG = r"(?:thất vọng|bực mình|khó chịu|bức xúc|chán quá|quá tệ|rất tệ|lo quá|lo lắng|mệt mỏi|vô lý|lừa đảo|ức chế|buồn quá|nản quá|quá khó|không ổn|tệ thật|ức quá|khổ quá|ghét|vô trách nhiệm)"

NEGATOR = r"(?:không|ko|khum|chưa|chẳng|đâu có)"

INTENSIFIER = r"(?:rất|quá|thật|cực kỳ|hơi|khá|lắm)"

POS_RE = re.compile(r"\b" + POS + r"\b", re.I)

NEG_RE = re.compile(r"\b" + NEG + r"\b", re.I)

DENIED_POS_RE = re.compile(
    r"\b"
    + NEGATOR
    + r"(?:\s+"
    + INTENSIFIER
    + r")?\s+(?:tốt|vui|thích|hài lòng|hay|đẹp|yên tâm)\b",
    re.I,
)

DENIED_NEG_RE = re.compile(
    r"\b"
    + NEGATOR
    + r"(?:\s+"
    + INTENSIFIER
    + r")?\s+(?:tệ|khó|chán|buồn|lo|khó chịu)\b",
    re.I,
)

CONTRAST_RE = re.compile(r"\b(?:nhưng|tuy nhiên|mặc dù|cơ mà|thế mà)\b", re.I)

POS_EMOJI = frozenset("😊🥰😍❤💖💕💯👏🙌✨👍😄😁")

NEG_EMOJI = frozenset("😞😠😡😔😤💔😢😭")


def emotional_signals(rows):
    vectors = []
    for row in rows:
        text = row["text_basic"]
        positive = bool(POS_RE.search(text))
        negative = bool(NEG_RE.search(text))
        denied_pos = bool(DENIED_POS_RE.search(text))
        denied_neg = bool(DENIED_NEG_RE.search(text))
        contrast = CONTRAST_RE.split(text)
        tail = contrast[-1]
        vectors.append(
            [
                positive,
                negative,
                denied_pos,
                denied_neg,
                positive and not denied_pos,
                negative and not denied_neg,
                any(c in POS_EMOJI for c in text),
                any(c in NEG_EMOJI for c in text),
                len(contrast) > 1 and bool(POS_RE.search(tail)),
                len(contrast) > 1 and bool(NEG_RE.search(tail)),
                "!" in text and (positive or negative),
                "?" in text and not (positive or negative),
            ]
        )
    return np.asarray(vectors, dtype=float).reshape(len(rows), 12)


class SentimentFeatures(CueFeatures):
    def __init__(self, base, use_cues, select, signal_weight):
        super().__init__(base, use_cues, select)
        self.signal_weight = signal_weight

    def assemble(self, X, rows):
        lexical = super().assemble(X, rows)
        if not self.signal_weight:
            return lexical
        side = sparse.csr_matrix(emotional_signals(rows) * self.signal_weight)
        return sparse.hstack([lexical, side], format="csr")

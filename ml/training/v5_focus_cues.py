"""Hand-written Vietnamese text cues for the public V5 refinement adapters."""

import re
import unicodedata

import numpy as np

# Fixed Vietnamese sentiment expressions, kept independent of all Validation text.
POS = r"(?:cảm ơn|cám ơn|tuyệt vời|rất tốt|hài lòng|thích quá|rất thích|vui quá|chúc mừng|thương quá|may quá|nhẹ nhõm|ưng ý|ủng hộ|biết ơn|quá hay|quá đẹp|xịn quá|đỉnh|mê quá|tự hào|yên tâm|dễ chịu|đáng khen)"
NEG = r"(?:thất vọng|bực mình|khó chịu|bức xúc|chán quá|quá tệ|rất tệ|lo quá|lo lắng|mệt mỏi|vô lý|lừa đảo|ức chế|buồn quá|nản quá|quá khó|không ổn|tệ thật|ức quá|khổ quá|ghét|vô trách nhiệm)"
NEGATOR = r"(?:không|ko|khum|chưa|chẳng|đâu có)"
INTENSIFIER = r"(?:rất|quá|thật|cực kỳ|hơi|khá|lắm)"
POS_RE = re.compile(r"\b" + POS + r"\b", re.I)
NEG_RE = re.compile(r"\b" + NEG + r"\b", re.I)
DENIED_POS_RE = re.compile(r"\b" + NEGATOR + r"(?:\s+" + INTENSIFIER + r")?\s+(?:tốt|vui|thích|hài lòng|hay|đẹp|yên tâm)\b", re.I)
DENIED_NEG_RE = re.compile(r"\b" + NEGATOR + r"(?:\s+" + INTENSIFIER + r")?\s+(?:tệ|khó|chán|buồn|lo|khó chịu)\b", re.I)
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
        vectors.append([
            positive, negative, denied_pos, denied_neg,
            positive and not denied_pos, negative and not denied_neg,
            any(c in POS_EMOJI for c in text), any(c in NEG_EMOJI for c in text),
            len(contrast) > 1 and bool(POS_RE.search(tail)),
            len(contrast) > 1 and bool(NEG_RE.search(tail)),
            "!" in text and (positive or negative), "?" in text and not (positive or negative),
        ])
    return np.asarray(vectors, dtype=float).reshape(len(rows),12)


# Hand-authored Vietnamese cues, not mined from Validation. Accent-folded cues
# support informal writing; ambiguity is handled by the model, not relabeling.
PHRASES = (
    ("question", r"\b(?:sao|tai sao|the nao|bao nhieu|o dau|khi nao|ai biet|cho hoi|duoc khong|phai khong|khong a|ko a)\b"),
    ("thanks", r"\b(?:cam on|thanks|thank you|tks|cmon|camon)\b"),
    ("answer", r"\b(?:ban vao|ban co the|ban nen|theo minh|theo em|cu vao|lien he|lam nhu|co the)\b"),
    ("negation", r"\b(?:khong|ko|kh|chua|chang|dung|deo|chả)\b"),
    ("positive", r"\b(?:tuyet voi|rat tot|hai long|yeu thich|vui qua|chuc mung|may man|ung ho|cam on|qua tot|xinh qua)\b"),
    ("negative", r"\b(?:that vong|chan qua|te qua|buon|buc minh|uc che|qua te|khong tot|khong hai long|lo lang|lua dao|qua kho)\b"),
    ("promotion", r"\b(?:inbox|ib|sale|giam gia|khuyen mai|tuyen dung|dang ky ngay|chot don|gia re|kiem tien)\b"),
    ("politeness", r"\b(?:a|da|nha|nhe|voi a|giup em|giup minh)\b"),
)
SIGNALS = tuple(n for n, _ in PHRASES) + ("question_mark", "exclamation", "positive_emoji", "negative_emoji", "short", "repeat_punct", "link_or_phone", "negated_positive")


def fold_text(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.lower().replace("đ", "d")) if unicodedata.category(c) != "Mn")


def cues(rows):
    values = []
    for row in rows:
        raw = row["text_basic"]
        text = fold_text(raw)
        matches = [bool(re.search(pattern, text)) for _, pattern in PHRASES]
        negated = bool(re.search(r"\b(?:khong|ko|chua|chang)\s+(?:rat\s+)?(?:tot|vui|hai long|thich|hay)\b", text))
        values.append(matches + ["?" in raw, "!" in raw,
            any(c in raw for c in "😊😍🥰❤️❤👍😂"), any(c in raw for c in "😢😭😡😞💔"),
            len(text.split()) <= 3, bool(re.search(r"[!?]{2,}", raw)),
            bool(re.search(r"(?:https?://|\b(?:url|phone|link)\b|\d{8,})", text)), negated])
    return np.asarray(values, dtype=float).reshape(len(rows), len(SIGNALS))

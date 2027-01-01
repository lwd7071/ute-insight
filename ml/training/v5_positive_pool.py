"""Select a deterministic, group-capped positive-only augmentation pool."""

from collections import Counter
import hashlib

from ml.preprocessing.text import TOKEN, anonymize
from ml.training.data import require


def canonical(text):
    return " ".join(TOKEN.findall(anonymize(text).casefold()))


def trigrams(text):
    return {text[i:i + 3] for i in range(len(text) - 2)}


def near_duplicate(query, others):
    if not query:
        return False
    for reference in others:
        if min(len(query), len(reference)) < .92 * max(len(query), len(reference)):
            continue
        overlap = len(query & reference)
        if overlap >= .92 * (len(query) + len(reference) - overlap):
            return True
    return False


def ordered_positive_pool(synthetic, real_fit, blocked_groups):
    """Return fit-only records and aggregate exclusion counts for one partition."""
    require(all(r["split"] == "train" and r.get("is_synthetic", "0") == "0" for r in real_fit),
            "Positive pool dedup must receive real Train rows only")
    require(all(r["split"] == "train_augmentation_only" and r["is_synthetic"] == "1" for r in synthetic),
            "Unexpected synthetic split")
    real_text = {canonical(r["text_basic"]) for r in real_fit}
    real_grams = [trigrams(text) for text in sorted(real_text) if len(text) >= 36]
    conflicts = {canonical(r["text_basic"]) for r in synthetic if r["sentiment"] != "positive"}
    cases = [r for r in synthetic if r["sentiment"] == "positive"]
    cases.sort(key=lambda r: hashlib.sha256(f"v5-positive-42/{r['post_id']}".encode()).hexdigest())
    seen_text, seen_groups, kept_grams = set(), set(), []
    counts = Counter()
    selected = []
    for r in cases:
        key = canonical(r["text_basic"])
        group = r["split_group_id"]
        grams = trigrams(key) if len(key) >= 36 else set()
        if r["sentiment_eligible"] != "1":
            reason = "ineligible"
        elif group in blocked_groups:
            reason = "held_group"
        elif group in seen_groups:
            reason = "group_cap"
        elif len(key.split()) < 3 or key == "redacted":
            reason = "low_signal"
        elif key in conflicts:
            reason = "synthetic_label_conflict"
        elif key in real_text or near_duplicate(grams, real_grams):
            reason = "real_fit_duplicate"
        elif key in seen_text or near_duplicate(grams, kept_grams):
            reason = "synthetic_duplicate"
        else:
            selected.append(r)
            seen_text.add(key)
            seen_groups.add(group)
            if grams:
                kept_grams.append(grams)
            reason = "kept"
        counts[reason] += 1
    return selected, {"input_positive": len(cases), **counts}


def positive_dose(pool, source_count, percent):
    require(percent in (0, 25, 50, 75, 100), "Invalid positive dose")
    return pool[:round(source_count * percent / 100)]

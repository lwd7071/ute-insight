"""Post segmentation for the frozen encoder."""

import re


def pieces(text):
    parts = re.split(
        r"(?<=[.?!…;])\s+|\n+|,\s+(?=(?:nhưng|vì|dù|mà|tuy|chứ|thật|mình|em|tôi)\b)",
        text,
        flags=re.I,
    )
    parts = [
        s.strip() for s in parts if len(s.strip()) >= 7 and s.strip() != text.strip()
    ]
    return parts if len(parts) <= 10 else parts[:4] + parts[-6:]

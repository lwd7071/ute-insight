"""Dependencies of the retained V6 classifiers and paired experiments."""

import re

import numpy as np
from scipy import sparse

CONCEPTS = [
    r"cảm ơn|cám ơn|thank|tks|cảm kích|biết ơn|đa tạ",
    r"chúc mừng|chúc.*thành công|cố lên|cố gắng lên|ủng hộ|tự hào",
    r"vui|hạnh phúc|mừng|phấn khởi|háo hức|hào hứng|thích|yêu|thương|mê|sướng",
    r"hay|tốt|đẹp|tuyệt|xịn|đỉnh|giỏi|xuất sắc|chất lượng|hài lòng|ưng|dễ thương",
    r"may quá|nhẹ nhõm|yên tâm|được rồi|ổn rồi|tìm được|lấy lại được",
    r"buồn|khóc|chán|nản|mệt|sợ|lo lắng|lo quá|căng thẳng|áp lực|thất vọng",
    r"bực|tức|ức chế|bức xúc|khó chịu|vô lý|bất công|ghét|tệ|khổ|đau|lừa",
    r"không|chưa|chẳng|chả|ko|không có|đâu có|khum",
    r"xin hỏi|cho hỏi|ai biết|cho em hỏi|có ai|làm sao|thế nào|ở đâu|bao nhiêu|được không",
    r"xin|nhờ|giúp|cần|tìm|mong|liên hệ|ib|inbox",
    r"rất|quá|lắm|cực|siêu|thật|thực sự|nhiều",
    r"nhưng|tuy nhiên|mặc dù|mà|cơ mà",
]


def concepts(rows, parent=False):
    result = []
    for r in rows:
        s = r.get("post_text_basic", "") if parent else r["text_basic"]
        row = [min(3, len(re.findall(p, s, re.I))) for p in CONCEPTS]
        row += [min(3, s.count(c)) for c in ("!", "?", "😂", "😭", "❤", "👍")]
        result.append(row)
    return sparse.csr_matrix(np.asarray(result, dtype=float))

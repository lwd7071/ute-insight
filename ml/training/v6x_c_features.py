"""Text features for the V6 tree experiments."""

import re

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import SelectKBest, chi2

from ml.training.raw_v4_sentiment_features_a import emotional_signals

# Fixed Vietnamese phrases based on the annotation rubric. The feature block
# contains lexical cues; the fitted tree decides their effect by task.
SENTIMENT = (
    "cảm ơn|cám ơn|thanks|thank you|thank|tks|biết ơn|đa tạ",
    "cảm ơn nhiều|cảm ơn lắm|cám ơn nhiều|cảm ơn rất nhiều|cảm ơn mọi người|cảm ơn nhiều lắm",
    "chúc mừng|mừng quá|tin vui|thành công|đạt được|đậu rồi|qua môn rồi|tự hào|thành tích|được giải",
    "hay quá|đẹp quá|tốt quá|xịn quá|đỉnh quá|tuyệt vời|đỉnh|uy tín|rất tốt|rất hay|xịn|đáng khen|chất lượng",
    "thích|mê|yêu|hài lòng|vui|hạnh phúc|thương|cưng|bổ ích|dễ thương|tích cực|ưng|hào hứng",
    "may quá|may mắn|yên tâm|nhẹ nhõm|đỡ lo|tìm được|hết lo|may thật|ổn rồi|được rồi",
    "cố lên|ủng hộ|động lực|giỏi quá|quá giỏi|giỏi thật|nể|ngưỡng mộ|xin vía",
    "chúc|mong|hi vọng|hy vọng|kính chúc|thành công nhé",
    "lo|lo lắng|sợ|hoang mang|áp lực|stress|bất an|hồi hộp|căng thẳng|sợ quá",
    "mệt|đuối|khổ|chán|buồn|nản|khóc|tuyệt vọng|bế tắc|tội|thương quá|chia buồn",
    "bức xúc|bực mình|bực|cay|ức chế|vô lý|vô trách nhiệm|phẫn nộ|ghét|khó chịu|lừa đảo|chửi",
    "thất vọng|quá tệ|tệ thật|rất tệ|kém|dở|chán quá|thất bại|xui|đen đủi|toang|bỏ cuộc|chán nản",
    "không được|không thể|không có|chưa được|không xong|không ổn|bị mất|quên mất|không thấy|hỏng|lỗi",
    "cho hỏi|xin hỏi|hỏi chút|cho mình hỏi|mọi người ơi|ai biết|giúp mình|giúp em|xin phép|cho em hỏi|tư vấn",
    "bao nhiêu|ở đâu|khi nào|mấy giờ|như thế nào|làm sao|phải không|đúng không|được không|không ạ|đúng chưa",
    "xin|nhờ|ạ|với|hỏi|cần|tìm|ai có|có ai",
    "không|chẳng|chưa|ko|khum|hông|chả|k|đâu có",
    "quá|rất|cực kỳ|thật sự|thật|lắm|siêu|ghê|kinh khủng|vô cùng",
    "nhưng|tuy nhiên|mặc dù|cơ mà|vậy mà|thế mà",
)
TOPIC = (
    "môn|môn học|học phần|chuyên đề|giảng dạy|giảng viên|thầy|cô|lớp học|trên lớp",
    "đề thi|ôn thi|ôn tập|giải đề|kiểm tra|giữa kỳ|đề cương|bài thi|bài tập|đồ án|báo cáo|tài liệu|giáo trình",
    "lịch thi|ca thi|phòng thi|ngày thi|thi lại|phúc khảo|lịch học|thời khóa biểu|thời khoá biểu",
    "tín chỉ|đăng ký môn|đăng kí môn|đăng ký học phần|đăng kí học phần|học phí|bảo lưu|hoãn học|điểm rèn luyện",
    "phòng đào tạo|phòng công tác sinh viên|chuyển ngành|quy chế|tốt nghiệp|hồ sơ|thủ tục|giấy xác nhận|học bổng",
    "giấy tờ|chứng chỉ|ngoại ngữ|đầu ra|ngoại khóa|thực tập|xét tốt nghiệp|hạn nộp|bảng điểm|mssv",
    "bán|thanh lý|mua|giá|thuê|pass|ship|cọc|chuyển nhượng|đặt hàng|tuyển dụng|tuyển nhân viên|báo giá",
    "dịch vụ|kiếm việc|tìm việc|phòng trọ|lương|ca làm|làm thêm|nhận làm|bao phí|bao ship|inbox|ib",
    "nhặt được|bị mất|rơi|bỏ quên|thất lạc|rớt|đánh rơi|tìm đồ|nhặt|để quên|xin lại|tìm người",
    "ăn|uống|bãi xe|ký túc xá|kí túc xá|xe buýt|giữ xe|kẹt xe|đi đường|đồ ăn|căn tin|căng tin|cơm|quán",
    "câu lạc bộ|clb|đội nhóm|tình nguyện|tham gia|hội thảo|sự kiện|seminar|workshop|vòng thi|cuộc thi|cuộc họp",
    "chương trình|chiến dịch|giải đấu|đêm nhạc|đại hội|hiến máu|giao lưu|ban tổ chức|lễ hội|đăng ký tham gia",
)


def compile_patterns(phrases):
    return tuple(
        re.compile(
            r"(?<!\w)(?:"
            + "|".join(re.escape(s) for s in group.split("|"))
            + r")(?!\w)"
        )
        for group in phrases
    )


SENTIMENT_PATTERNS = compile_patterns(SENTIMENT)
TOPIC_PATTERNS = compile_patterns(TOPIC)


def concept_counts(rows, field, patterns):
    return np.asarray(
        [
            [min(4, len(pattern.findall(row[field].lower()))) for pattern in patterns]
            for row in rows
        ],
        dtype=np.float32,
    )


class TreeFeatures:
    """Fold-local lexical selection or projection with fixed concept features."""

    def __init__(self, base, mode, dimension, task_id, signal_weight, seed):
        self.base = base
        self.variant = base.variant
        self.context = base.context
        self.mode = mode
        self.dimension = dimension
        self.task_id = task_id
        self.signal_weight = signal_weight
        self.seed = seed
        self.reduction = None

    def fit_matrix(self, matrix, rows, labels):
        if self.mode == "selected":
            self.reduction = SelectKBest(
                chi2, k=min(self.dimension, matrix.shape[1])
            ).fit(matrix, labels)
        if self.mode == "svd":
            width = min(self.dimension, matrix.shape[1] - 1, matrix.shape[0] - 1)
            self.reduction = TruncatedSVD(
                n_components=width, random_state=self.seed, n_iter=5
            ).fit(matrix)
        return self.assemble(matrix, rows)

    def assemble(self, matrix, rows):
        if self.reduction is not None:
            matrix = self.reduction.transform(matrix)
        if self.mode == "legacy":
            return sparse.hstack(
                [
                    matrix,
                    sparse.csr_matrix(emotional_signals(rows) * self.signal_weight),
                ],
                format="csr",
            )

        sentiment = self.task_id.endswith("sentiment")
        patterns = SENTIMENT_PATTERNS if sentiment else TOPIC_PATTERNS
        field = self.base.field
        text_meta = np.asarray(
            [
                [
                    len(row[field]),
                    len(row[field].split()),
                    row[field].count("?"),
                    row[field].count("!"),
                    row[field].count("."),
                    sum(char.isdigit() for char in row[field]),
                    row[field].count("<") + row[field].count("["),
                ]
                for row in rows
            ],
            dtype=np.float32,
        )
        blocks = [concept_counts(rows, field, patterns), text_meta]
        if sentiment:
            blocks.append(emotional_signals(rows))
        if self.context:
            blocks.append(concept_counts(rows, "post_" + field, patterns))
        if self.mode in {"concepts", "svd"}:
            return np.hstack(
                blocks if self.mode == "concepts" else [matrix] + blocks
            ).astype(np.float32)
        return sparse.hstack(
            [matrix] + [sparse.csr_matrix(block) for block in blocks], format="csr"
        )

    def transform(self, rows):
        return self.assemble(self.base.transform(rows), rows)

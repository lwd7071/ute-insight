"""Fixed Vietnamese concept features and fold-local sparse transforms for V6."""

import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2

from ml.preprocessing.feature_pipeline import WORD_PATTERN
from ml.training.features import SparseFeatures
from ml.training.raw_v4_sentiment_features_a import emotional_signals

SENTIMENT_PATTERNS = (
    r"chúc mừng|chúc các bạn thành công|cố lên|ráng lên|cố gắng lên|làm được mà|cố gắng nhé",
    r"đậu rồi|qua môn rồi|đỗ rồi|đã đậu|được nhận rồi|đạt được|giành giải|đạt giải|nhận được học bổng",
    r"tuyệt vời|xuất sắc|đỉnh quá|đỉnh thật|giỏi quá|xịn quá|quá xịn|quá đỉnh|quá tuyệt|quá chất|hay lắm|hay quá",
    r"quá đẹp|đẹp quá|dễ thương quá|dễ thương ghê|cưng quá|ấn tượng|rất đáng|đáng khen|ngưỡng mộ",
    r"tự hào|vui mừng|niềm vui|hạnh phúc|vui ghê|vui quá|vui lắm|mừng quá|mừng ghê|sướng quá",
    r"may quá|hên quá|nhẹ nhõm|thở phào|yên tâm rồi|đỡ lo|cuối cùng cũng|vượt qua rồi|tìm lại được",
    r"cảm ơn nhiều|cám ơn nhiều|cảm ơn rất nhiều|cảm ơn lắm|biết ơn|đa tạ|iu quá|trân trọng cảm ơn",
    r"cảm ơn|cám ơn|thank you|thanks|tks|thank|tri ân",
    r"hài lòng|ưng ý|ưng quá|quá thích|rất thích|yêu quá|thích ghê|mê quá|mê thật|vừa ý|thích lắm",
    r"nhiệt tình|tận tâm|dễ hiểu|rất tốt|quá tốt|rất có tâm|có tâm ghê|rất hữu ích|đáng đồng tiền",
    r"thất vọng|chán nản|nản quá|chán quá|buồn quá|buồn ghê|buồn lắm|tuyệt vọng|bất lực",
    r"quá tệ|tệ quá|tệ thật|rất tệ|kém quá|tồi tệ|không ổn|chẳng ổn|không hài lòng|không chấp nhận",
    r"bức xúc|bực mình|bực quá|khó chịu|cực kỳ bực|ức chế|ức quá|tức quá|cay quá|điên mất|vô lý",
    r"lo lắng|lo quá|sợ quá|lo ghê|hoang mang|hoảng quá|áp lực|mệt mỏi|mệt quá|khổ quá|stress",
    r"trượt rồi|rớt rồi|rớt môn|bị lừa|lừa đảo|không qua nổi|mất hết|chia buồn|tiếc quá|tiếc thật",
    r"không công bằng|làm ăn kiểu gì|kiểu gì vậy|tại sao lại|vô trách nhiệm|thái độ tệ|quá đáng|tệ bạc",
    r"không thích|không vui|không yên tâm|chẳng vui|chả vui|không tốt|thấy ghét|rất ghét",
    r"đừng lo|không sao đâu|không tệ|không khó|ổn áp|ổn rồi|không đến nỗi",
    r"cho em hỏi|cho mình hỏi|mọi người cho hỏi|xin hỏi|ai biết|bạn nào biết|ai có|ở đâu",
    r"xin phép|nhờ mọi người|cần tìm|tìm giúp|bạn nào thấy|nhặt được|ai nhặt được|ai làm rơi",
    r"thông báo|lịch học|lịch thi|xin liên hệ|mọi người lưu ý|có ai|bao nhiêu|mấy giờ",
)
TOPIC_PATTERNS = (
    r"phòng đào tạo|phòng công tác|phòng tuyển sinh|cổng thông tin|trang sinh viên|website trường",
    r"đăng ký học phần|đăng ký môn|đăng kí môn|đăng ký tín chỉ|hủy học phần|rút môn|mở lớp|xếp lớp",
    r"học phí|miễn giảm|hoàn phí|đóng tiền|nợ học phí|học bổng|điểm rèn luyện|điểm danh",
    r"giấy xác nhận|giấy chứng nhận|thẻ sinh viên|hồ sơ|nhập học|tuyển sinh|chuyển ngành|bảo lưu|nghỉ học|xin nghỉ",
    r"lịch thi|lịch học|lịch nghỉ|phòng thi|ca thi|thời khóa biểu|học kỳ|lịch nghỉ lễ",
    r"tốt nghiệp|thực tập|kiến tập|đồ án tốt nghiệp|chuẩn đầu ra|chứng chỉ|học vụ",
    r"bài tập|đồ án|bài giảng|ôn tập|ôn thi|đề thi|đề cương|giáo trình|tài liệu|đáp án|trắc nghiệm",
    r"học môn|môn học|môn gì|môn nào|môn này|thầy nào|cô nào|giảng viên|giáo viên|thầy cô",
    r"học online|điểm giữa kỳ|điểm cuối kỳ|toán|vật lý|tiếng anh|lập trình|học lại|thi lại",
    r"tìm lớp học|gia sư|học nhóm|học thêm|ôn luyện|cách học|kinh nghiệm học|kèm học",
    r"pass lại|pass đồ|thanh lý|cần bán|bán lại|bán rẻ|sang nhượng|cho thuê|mua lại|cần mua",
    r"nhượng lại|nhận làm|đặt hàng|mua ở đâu|giá cả|giảm giá|mua bán|bảng giá|ship|còn hàng",
    r"phòng trọ|ký túc xá|kí túc xá|tiền phòng|tìm trọ|ghép trọ|tìm phòng|ở ghép",
    r"gửi xe|bãi xe|xe buýt|kẹt xe|đi lại|đường đi|căn tin|quán ăn|đồ ăn|đồ uống",
    r"mất đồ|rơi đồ|nhặt được|bỏ quên|thất lạc|ví tiền|nhặt giúp|làm rơi|ai thấy",
    r"bạn bè|tâm sự|gia đình|người yêu|thú cưng|chó mèo|đi chơi|sinh hoạt|giao lưu",
    r"câu lạc bộ|đội nhóm|tuyển thành viên|tuyển cộng tác viên|ra mắt|chào tân sinh viên",
    r"hội thảo|tọa đàm|workshop|seminar|diễn giả|chương trình|sự kiện|đêm nhạc|lễ hội",
    r"cuộc thi|hội thi|giải đấu|đăng ký tham gia|thể thao|giải thưởng|gian hàng|buổi giao lưu",
    r"hiến máu|tình nguyện|thiện nguyện|gây quỹ|quyên góp|chiến dịch|hoạt động xã hội",
)
POS_EMOJI = frozenset("😊🥰😍❤💖💕💯👏🙌✨👍😄😁🤩🏆🎉🥳")
NEG_EMOJI = frozenset("😞😠😡😔😤💔😢😭😥😣")
NEGATOR_RE = re.compile(
    r"\b(?:không|ko|khum|chưa|chẳng|chả|đâu có)\s+(?:(?:rất|quá)\s+)?(?:thích|vui|tốt|tệ|chán|lo)\b"
)
HEADER_RE = re.compile(r"\s*\[[^\]]{3,48}\]")
CONTRAST_RE = re.compile(r"\b(?:nhưng|tuy nhiên|mặc dù|cơ mà|thế mà)\b")
TOPIC_RE = tuple(re.compile(r"\b(?:" + phrase + r")\b") for phrase in TOPIC_PATTERNS)
SENTIMENT_RE = tuple(
    re.compile(r"\b(?:" + phrase + r")\b") for phrase in SENTIMENT_PATTERNS
)
SENTIMENT_SECTIONS = ((0, 6), (6, 8), (8, 10), (10, 17), (17, 18), (18, 21))
TOPIC_SECTIONS = ((0, 6), (6, 10), (10, 12), (12, 16), (16, 20))


def indicators(text, patterns):
    return np.fromiter(
        (bool(pattern.search(text)) for pattern in patterns), dtype=np.float64
    )


def topic_signals(text):
    matched = indicators(text, TOPIC_RE)
    heading = HEADER_RE.match(text)
    opening = indicators(heading.group() if heading else text[:110], TOPIC_RE)
    sections = [float(matched[first:last].any()) for first, last in TOPIC_SECTIONS]
    return np.r_[matched, opening, sections, bool(heading)]


def sentiment_signals(text):
    matched = indicators(text, SENTIMENT_RE)
    sections = [float(matched[first:last].any()) for first, last in SENTIMENT_SECTIONS]
    contrast = CONTRAST_RE.split(text)
    tail = (
        indicators(contrast[-1], SENTIMENT_RE)
        if len(contrast) > 1
        else np.zeros_like(matched)
    )
    return np.r_[
        matched,
        sections,
        bool(NEGATOR_RE.search(text)),
        any(char in text for char in POS_EMOJI),
        any(char in text for char in NEG_EMOJI),
        "?" in text,
        "!" in text,
        sections[1] and sections[5],
        sections[0] and "!" in text,
        tail[:10].any(),
        tail[10:17].any(),
        min(1.0, len(text.split()) / 50),
    ]


class LinearFeatures(SparseFeatures):
    """Combine self text and downweighted parent text with fixed rubric cues."""

    def __init__(self, feature_id, variant, context, spec):
        super().__init__(feature_id, variant, context)
        self.spec = spec
        self.selector = None

    def fit(self, rows):
        super().fit(rows)
        if self.spec["lexical"] == "syllable":
            for index, (field, vec) in enumerate(self.blocks):
                if vec.analyzer == "word":
                    vec = TfidfVectorizer(
                        token_pattern=WORD_PATTERN,
                        ngram_range=(1, 3),
                        binary=True,
                        min_df=2,
                        max_features=32000,
                    )
                    self.blocks[index] = field, vec.fit([row[field] for row in rows])
        limit = self.spec["select"]
        if limit:
            matrix = self.matrix(rows)
            self.selector = SelectKBest(chi2, k=min(limit, matrix.shape[1]))
            self.selector.fit(matrix, [row["label"] for row in rows])
        return self

    def matrix(self, rows):
        blocks = [
            vectorizer.transform([row[field] for row in rows])
            * (self.spec["parent_weight"] if field.startswith("post_") else 1.0)
            for field, vectorizer in self.blocks
        ]
        return sparse.hstack(blocks, format="csr")

    def transform(self, rows):
        matrix = self.matrix(rows)
        if self.selector is not None:
            matrix = self.selector.transform(matrix)
        blocks = [matrix]
        if self.spec["signal_weight"]:
            blocks.append(
                sparse.csr_matrix(self.spec["signal_weight"] * emotional_signals(rows))
            )
        cue = self.spec["concept"]
        if cue:
            signal = sentiment_signals if cue == "sentiment" else topic_signals
            blocks.append(
                sparse.csr_matrix(
                    self.spec["cue_weight"]
                    * np.vstack([signal(row[self.field].casefold()) for row in rows])
                )
            )
            if self.context:
                parent = f"post_{self.field}"
                blocks.append(
                    sparse.csr_matrix(
                        self.spec["cue_weight"]
                        * self.spec["parent_weight"]
                        * np.vstack([signal(row[parent].casefold()) for row in rows])
                    )
                )
        return sparse.hstack(blocks, format="csr")

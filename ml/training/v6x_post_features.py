"""Nonnegative Vietnamese affect blocks for the private V6 experiment."""

import re
import unicodedata

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

PATS = [
    r"vui|zui|mừng|hân hoan|hạnh phúc|sung sướng|phấn khích|háo hức|hào hứng|vui mừng|vui vẻ|tự hào|mãn nguyện|hài lòng|nhẹ nhõm|thở phào|yên tâm rồi|hết lo|may quá|may mà|may mắn quá|tuyệt vời|tuyệt quá|mừng quá|thật tuyệt|thành công rồi",
    r"dễ thương|dễ mến|cute|xinh xắn|đáng yêu|đáng quý|ngưỡng mộ|đỉnh cao|đỉnh thật|quá đỉnh|xuất sắc|tuyệt đỉnh|xịn sò|xịn xò|hết nước chấm|quá đã|quá hay|chất lượng quá|đáng tiền|rất tốt|rất hay|siêu xịn|quá tốt|quá đẹp|siêu đẹp|rất thích|mê thật|quá mê|ưng ý|yêu trường|kính yêu|yêu quá|yêu mọi người|yêu đời|yêu ute|iu|tận tâm|nhiệt huyết|nhiệt tình quá|tốt bụng|dễ chịu quá|dễ hiểu lắm|ý nghĩa|ngon|bá cháy|tuyệt|thần tượng",
    r"(?:ngon|hay|mê|ham|vui|đỉnh|yêu|đẹp|xinh|xịn|chất|giỏi|thích|đã|dễ thương|chuyên nghiệp|thú vị|thương|ấm áp|tốt|giỏi|cuốn|hạnh phúc|phê) (?:quá|ghê|dữ|vậy|nhất|lắm|thiệt|thật|luôn|vãi)|tri ân|biết ơn|cảm kích|cảm động|xin gửi lời cảm ơn|cảm ơn (?:thầy|cô|vì|người|rất nhiều)|chân thành cảm ơn|cám ơn (?:thầy|cô|vì)|kính trọng|trân trọng cảm ơn|thương lắm|ấm lòng",
    r"chúc mừng|congratulations|cố lên|cố gắng lên|đã qua môn|qua môn rồi|đậu rồi|đỗ rồi|qua rồi|thoát nạn|thi xong rồi|đã tìm được|tìm thấy rồi|đã nhận lại|nhận được học bổng|được học bổng rồi|nhận học bổng|(?:tiền|học bổng|hbkkht|hb|điểm|lương) (?:đã |vừa )?(?:về|nổ|có) rồi|đạt giải|giành giải|chiến thắng|tốt nghiệp rồi|hoàn thành rồi|tin vui|đón chào|vạn sự như ý|năm mới vui vẻ|thành công trong",
    r"lo lắng|hoang mang|lo quá|rất lo|đang lo|hơi lo|sợ|sợ quá|sợ rằng|lo sợ|lo ngại|lo âu|rén|ngại quá|căng thẳng|hồi hộp|hoảng|hoảng loạn|hoang mang quá|bất an|áp lực|stress quá|bế tắc|cứu em|cứu tui|cứu với|cứu mình|cầu cứu|sos|chết mất|chết rồi|tiêu rồi|toang|xong đời|hết cứu|bất lực|bối rối|khủng hoảng|tuyệt vọng|không biết làm sao|không kịp|trễ hạn rồi|không xoay|không ổn|tiêu mất|tạch|trượt rồi|rớt rồi|quá hạn|mất ngủ",
    r"buồn|chán|đau lòng|mệt|mệt mỏi|kiệt sức|cô đơn|chán nản|thất vọng|hụt hẫng|tủi thân|tổn thương|tệ|khóc|khổ|đau khổ|thảm|hối hận|tiếc quá|bất công|quá đáng|đau quá|tụt mood|nản|muốn bỏ|ngột ngạt|không chịu nổi|thất tình|thất bại|thất thần|tiêu cực|tổn thất|chán đời|bị lừa|trầm cảm|đói quá|khó khăn quá|vất vả|bất tiện|đáng tiếc",
    r"ức chế|bực|bực mình|tức|ức|giận|phẫn nộ|bức xúc|vô lý|chán thật|ý thức|vô duyên|mất dạy|thiếu văn hóa|kém|tệ hại|tồi|vô trách nhiệm|khó chịu|cay|ghét|kinh khủng|hành hạ|quá tệ|phiền quá|đéo|đm|dm|định làm gì|cạn lời|bó tay|thua luôn|chịu luôn|không hiểu nổi|vô cùng thất vọng|bất mãn|thất đức|chán ghê|như trò đùa|xàm|trời ơi|kỳ vậy|kì vậy|quá tải|vô tâm|ngán|ngán ngẩm|kêu trời|chỉ trích|hết nói nổi",
    r"(?:khó|lâu|trễ|đuối|nhiều|đắt|rối|rắc rối|cao|ít|xa|nặng|xui|mắc|gấp|ồn|lạnh|kẹt|chậm|khổ|ác|đau|căng|ngộ|rầu|nhức đầu) (?:quá|ghê|thế|vậy|kinh|thật|luôn|lắm|vãi)|khó hiểu|sao lại|sao mà|sao cứ|sao mãi|sao hoài|mà vẫn chưa|mà không được|mãi không|cứ bị|bị lỗi|lỗi hoài|không vào được|không vô được|bị mất tiền|chưa thấy gì|mãi chưa|giờ sao|phải làm sao|sao giờ|giờ phải làm gì|không đủ tiền|bị hủy|bị huỷ|lỡ mất|chẳng lẽ|không thể nào",
    r"cần tìm|tìm người|xin hỏi|cho (?:em|mình|tớ|tui|con) hỏi|có ai|ai biết|có bạn nào|xin phép|tìm bạn|ai có|nhờ mọi người|hỏi chút|nhặt được|để quên|tìm đồ|tuyển|cho thuê|pass|cần mua|tìm mua|cần bán|cần pass|hỏi về|cho hỏi|ai nhặt|cần thuê|xin review|xin tài liệu|mất ví|đánh rơi|thất lạc|tìm lại",
]
RX = [re.compile(r"(?<!\w)(?:" + x + r")(?!\w)") for x in PATS]


def signals(t):
    s = unicodedata.normalize("NFC", t).casefold()
    s = re.sub(r"([a-zà-ỹ])\1{2,}", r"\1", s)
    s = re.sub(r"\b(?:ko|khum|k|hong|kh|hông)\b", "không", s)
    s = re.sub(r"\s+", " ", s)
    praise = re.sub(
        r"\b(?:không|chẳng|chưa|hết) (?:hề |có |được )?(?:vui|tốt|thích|ngon|hay|hài lòng|đẹp|tuyệt|ý nghĩa|xịn|đáng yêu|dễ thương)\b",
        " thất vọng ",
        s,
    )
    flags = [bool(p.search(praise)) for p in RX]
    joy = bool(re.search(r"[🥰😍😘💕💖💗💓💞💝💘🤩🥳🎉👏🤗😻😁😄😊😆❤💙💚🫶🔥🌹]", s))
    sad = bool(
        re.search(
            r"[😭🥲😢😞😔☹😟😰😥😓😩😫💔😡😠🤬😨😱😤😖😪😿😣😦💨]|[:=]-?\(+|\b(?:h[ưuụù]+h[ưuụù]+|hic+|hix+|huhu|hu hu|t_t|tt_t|help me)\b",
            s,
        )
    )
    neg = any(flags[4:8]) or sad
    pos = any(flags[:4]) or joy
    weak = bool(
        re.search(
            r"[🤣😂☺😅😃😎👍💯]|\b(?:haha|hehe|hihi|meme|hay quá|đỉnh|thích|mê|cute|tuyệt|xịn|xinh|đẹp|dễ thương|tốt đẹp|vui vẻ|yêu|chúc|khen)\b",
            s,
        )
    )
    negweak = bool(
        re.search(
            r"[🥺😶🙂🙃😐🥹🤡😵🤦]|\b(?:bị|lỡ|vẫn chưa|quá|mãi|hoài|sao vậy|mất|rớt|không được|không biết|ủa|lại còn)\b",
            s,
        )
    )
    return np.array(
        [
            *flags,
            joy,
            sad,
            weak,
            negweak,
            flags[8] or "?" in s,
            pos,
            neg,
            not (pos or neg),
            pos and not neg,
            neg and not pos,
            weak and not neg and not flags[8],
            negweak and not pos,
            pos and (weak or joy),
            neg and (sad or negweak),
            len(s) < 65,
            len(s) > 300,
        ],
        float,
    )


class Feature:
    def __init__(self, variant, weight, mode):
        self.variant, self.weight, self.mode = variant, weight, mode
        self.vec = []
        if variant != "char":
            self.vec.append(
                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
            )
        if variant != "word":
            self.vec.append(
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True
                )
            )

    def fit(self, x):
        for v in self.vec:
            v.fit(x)
        return self

    def blocks(self, x):
        return normalize(hstack([v.transform(x) for v in self.vec])), np.stack(
            [signals(t) for t in x]
        )

    def combine(self, words, f):
        z = f.copy()
        if self.mode == "compact":
            z = z[:, 14:23]
        elif self.mode == "broad":
            z[:, 14] = np.maximum(z[:, 14], z[:, 19])
            z[:, 16] = 1 - np.maximum(z[:, 14], z[:, 15])
            z[:, 17] = z[:, 14] * (1 - z[:, 15])
        elif self.mode == "strong":
            z[:, [11, 12, 19, 20, 23, 24]] = 0
        return normalize(hstack([words, normalize(csr_matrix(z)) * self.weight]))

    def transform(self, x):
        return self.combine(*self.blocks(x))

"""Train OOF follow-up: scope ambiguity, informational requests, independent of old cue bit."""

import re

import numpy as np
from scipy.special import softmax

from ml.training.v6tri_core import (
    FAMILIES,
    Binary,
    Family,
    combine,
    configs,
    features,
    labels,
)
from ml.training.v6tri_cues import clean, has


def discourse(r):
    t = clean(r["text"])
    z = r["scope"]
    (
        pos,
        neg,
        ad,
        ask,
        personal,
        problem,
        heart,
        light,
        exclaim,
        thanks,
        feel,
        achievement,
        praise,
        intense,
        opinion,
        sad,
        fear,
        problematic,
        rev,
        contact,
        price,
        market,
        promo,
        no_prose,
    ) = z[:24]
    # Robust to emphasis formatting, calls to subscribe and sales language.
    s = re.sub(r"[*_#~]+", "", t)
    institutional = has(
        s,
        r"chúng tôi|đội ngũ|chúng mình|trung tâm|lộ trình|học viên|tư vấn|giảng viên|feedback|sĩ số|bên mình|trợ giảng|đối tác|đầu ra|cơ sở|giáo trình|giảm học phí|tặng kèm|học thử|học phí ưu đãi|trải nghiệm miễn phí|đăng kí ngay|combo|quyền lợi|ưu tiên|tuyển thành viên|cộng tác viên",
    )
    pitch = has(
        s,
        r"chốt|đăng ký|đăng kí|nhận ngay|khám phá|giảm ngay|nhanh tay|giữ chỗ|đừng bỏ lỡ|đồng hành cùng|lớp học|hành trình|đừng ngần ngại|sẵn sàng|không bỏ lỡ|đăng kí liền|ghi danh|thi thử|lịch học|sự kiện|tham gia ngay|ưu đãi|hoàn toàn miễn phí|cùng nhau|học cùng|đảm bảo|mục tiêu|đột phá|bứt phá|trải nghiệm|cùng bạn",
    )
    brand = has(
        s,
        r"toeic|ielts|khóa|khoá|trung tâm|đào tạo|cam kết|tuyển sinh|chứng chỉ|học viên|đăng ký|luyện thi|đạt mục tiêu|giảng viên",
    )
    proxy = has(
        s,
        r"(?:ai |có ai |còn ai )?nhận (?:đi |chạy |quẹt |đi xe |đăng ký )?(?:bus|ctxh|multigo|hộ|dùm|điểm danh|học|làm)|đi (?:xe )?bus (?:hộ|dùm|giùm)|pass (?:\d+|vé|xe|trọ|hợp đồng)",
    )
    banner = (
        bool(re.search(r"[✨🌟🎯🎉🔥📢🎁✅📞💸🌈📣💯🎓🚀🤝💥🔔📚🏅]", s)) or "**" in t
    )
    sales = (
        proxy
        or (brand and (banner or pitch or institutional) and not ask)
        or (banner and (pitch or institutional or promo))
        or (institutional and (contact or pitch or price))
    )
    adlike = bool(ad or sales)
    request = has(
        s,
        r"xin (?:đề|tài liệu|lịch|file|ý kiến|review|thông tin|tư vấn)|chỉ (?:mình|em|e|tui)|giúp (?:em|mình|e|tui)|cho (?:e|em|mình|con|tui) (?:xin|hỏi)|ai (?:có|biết)|có ai|cho hỏi|nào (?:có|biết)|nhặt được|làm rơi|bỏ quên|để quên|mất (?:thẻ|ví|đồ|giấy tờ)|đánh rơi|anh chị (?:có|nào)|xin lại|gần trường|thông tin liên hệ",
    )
    factual = has(
        s,
        r"có được|bao nhiêu|như nào|nào (?:được|dễ|ổn|tốt)|được không|có cần|ở đâu|là sao|có phải|thời gian|ngày mấy|đăng kí|xin phép|giải đáp|thắc mắc|mấy giờ|khi nào|học ai|học thầy|học cô|nên chọn|tầm nào|dạy tốt|chọn ai|làm cách nào|kiểu gì|nào ạ|từng|học phí|học kì|học kỳ|điểm rèn luyện",
    )
    uncertain = has(
        s,
        r"không biết|lỡ|không kịp|bị gì|có sao|không thể|lo|dính|không biết sao|tại sao|giờ phải|sắp|quá|suýt|chết|hoang mang|gặp vấn đề|bị gì|làm sao|không nổi|không ổn|căng thẳng|kịp không|mãi|hết cứu",
    )
    unresolved = has(
        s,
        r"cứu (?:em|tui|e|mình|với)|lo quá|sợ|toang|rén|hoang mang|mệt|bực|bất lực|áp lực|buồn|tức|thật sự|thất vọng|bức xúc|khó chịu|bị lừa|khóc|quá đáng|ghét|không kịp|sắp chết|bất công|kiệt sức|nản|bó tay|khủng hoảng",
    )
    lost = has(
        s,
        r"mất (?:thẻ|ví|đồ|giấy tờ)|nhặt được|làm rơi|bỏ quên|để quên|đánh rơi|thất lạc|xin lại|ai nhặt|tìm lại",
    )
    generic = has(
        s,
        r"cảm ơn (?:vì )?(?:đã )?(?:đọc|xem|duyệt|quan tâm|giải đáp|mn|mọi người|các bạn|anh chị)|nào tốt|học ai|dạy tốt|xin (?:đề|tài liệu|review)|chân thành cảm ơn (?:mọi người|mn)|quán .{0,12} ngon (?:không|ở đâu|mà)|ai .{0,16}nhất|(?:dễ|đẹp|tốt|ngon|ổn) (?:không|nhất|vậy) (?:ạ|mn|mọi người)",
    )
    positive_tone = has(
        s,
        r"tích cực|tình yêu|tình cảm|đầy ý nghĩa|trân trọng|trân quý|đáng nhớ|yêu thương|kỷ niệm|kỉ niệm|ngọt ngào|khoảnh khắc|yêu thích|thương yêu|tiếp sức|tấm lòng|ấm áp|gửi tặng|thân thương|niềm tin|lòng tốt|đặc biệt|hy vọng|tin tưởng|ủng hộ|thành tựu|tuyệt|rất mong|thật đẹp|thật vui|chia sẻ niềm vui|bất ngờ|trải lòng|kết quả tốt|dễ mến|tốt tính|chu đáo|tươi đẹp|rực rỡ|nhớ mãi|gửi lời|cảm ơn tất cả|cảm ơn bạn|thật nhiều|nhờ có|nhờ sự|nhờ bạn|chúc|xin được|đáng yêu|yêu mến|thật lòng|tận đáy lòng|ý nghĩa|đong đầy|xúc động|tự hào|thành công|cảm thấy|truyền động lực|dễ chịu|an tâm|yên tâm|rất thích|chất lượng|ngưỡng mộ|happy|congrats|love|tuyệt vời|thật tốt|ấn tượng|đã tìm lại|sẵn lòng|quý mến|dễ thương|đáng trân trọng",
    )
    # Short expressive fragments and longer, first-person appraisals without a canonical cue.
    playful = bool(re.search(r"[😆☺😄😎😂🤣🥰🤗🥳😘😍🤩]|[=:)][)D]{2,}", s))
    voice = has(
        s,
        r"mình thấy|em thấy|nhận ra|nhớ|mình đã|em đã|mình vừa|được gặp|tình cờ|sau khi|lần đầu|cảm nhận|trải qua|vừa rồi|được biết|rất là|đã từng|thật sự|đúng là|quá trời|thật là|thiệt sự|cảm ơn|thay mặt|hôm nay|xin gửi|gửi đến|nhắn gửi|muốn chia sẻ|xin chia sẻ|muốn gửi|xin chúc|chia vui",
    )
    express = has(
        s,
        r"hay|đẹp|giỏi|đỉnh|xuất sắc|dễ mến|bá khí|bá đạo|tuyệt|chất|ngon|thích|sướng|xịn|trời ơi|vui|zui|đã quá|okela|đáng yêu|thật tuyệt|đến rồi|về rồi|nổ rồi",
    )
    anecdote = (
        not ask
        and not request
        and (
            playful
            or (express and len(s) < 62)
            or (positive_tone and (voice or heart or exclaim))
        )
    )
    praise_report = positive_tone and (personal or voice) and not (generic or request)
    feeling = thanks or feel or intense or praise or opinion or achievement
    claimed = pos >= 2 or (feeling and not generic) or anecdote or praise_report
    conditional = (
        generic
        or lost
        or (request and not (opinion or intense or feel or praise or achievement))
    )
    joy = (
        0.0
        if adlike or no_prose
        else (0.96 if claimed else 0.49 if pos or positive_tone or playful else 0.0)
    )
    if joy and conditional and not (intense or feel or (praise and voice)):
        joy *= 0.32
    if (
        joy
        and (problematic or fear or sad)
        and not (thanks or feel or intense or praise)
    ):
        joy *= 0.33
    upset = 0.0 if adlike and not unresolved else float(neg) / 3
    if (
        lost
        or (request and factual)
        or (sad and not fear and not problematic and not uncertain)
    ) and not unresolved:
        upset *= 0.44
    if unresolved and not sales:
        upset = max(upset, 0.89)
    return [
        joy,
        upset,
        adlike,
        request,
        factual,
        uncertain,
        lost,
        unresolved,
        personal,
        anecdote,
        voice,
        positive_tone,
        conditional,
        playful,
        ask,
    ]


def enrich(rs):
    for r in rs:
        r["pragmatics"] = np.array(discourse(r), float)


def robust(rs, axes, base=None):
    b = features(rs, axes) if base is None else base
    disc = np.stack([r["pragmatics"] for r in rs])
    raw = softmax(np.stack([r["logit"] for r in rs])[:, [0, 2, 1]] / 2, axis=1)
    for target in (2, 0):
        pos = target == 2
        i = 0 if pos else 1
        main = disc[:, i]
        prob = raw[:, target]
        d = np.column_stack(
            [
                main,
                0.53 * disc[:, 1 - i],
                0.60 * prob,
                0.57 * disc[:, 2],
                0.36 * disc[:, 3],
                0.28 * disc[:, 14],
            ]
        )
        aux = disc[:, [8, 9, 10, 11, 12, 13] if pos else [4, 5, 6, 7, 8]] * 0.29
        out = b[target]
        segments = out["local"][:, 6:]
        out["pragmatic"] = d
        out["texture"] = np.column_stack([d, aux, segments])
        if axes is not None:
            out["hybrid"] = np.column_stack([d, segments, out["transfer"][:, -3:]])
    return b


def grid(m):
    basic = list(configs(m))
    return basic + [
        dict(c, view=v)
        for v in ("pragmatic", "texture", "hybrid")
        for c in basic
        if c["view"] == "scope"
    ]


class Standalone(Family):
    def fit(self, model, chosen, rs, axes):
        assert all(r["eligible"] for r in rs)
        self.model = model
        self.axes = (
            axes
            if {chosen["positive"]["view"], chosen["negative"]["view"]}.intersection(
                {"transfer", "hybrid"}
            )
            else None
        )
        b = robust(rs, self.axes)
        self.heads = {}
        for target, name in [(2, "positive"), (0, "negative")]:
            cfg = chosen[name]
            self.heads[target] = Binary(model, cfg).fit(
                b[target][cfg["view"]], (labels(rs) == target).astype(int)
            )
        return self

    def predict(self, rs):
        assert self.model in FAMILIES and all(
            type(h) is Binary and h.model == self.model for h in self.heads.values()
        )
        b = robust(rs, self.axes)
        pred = {t: h.predict(b[t][h.cfg["view"]]) for t, h in self.heads.items()}
        return combine(pred[2], pred[0])

"""Unsupervised, fixed Vietnamese discourse features. No labels, entity IDs, model outputs or decisions."""

import re
import unicodedata
from functools import lru_cache

import numpy as np

from ml.training.v6x_post_features import signals


@lru_cache(None)
def rx(pattern):
    return re.compile(r"(?<!\w)(?:" + pattern + r")(?!\w)")


def has(s, pattern):
    return bool(rx(pattern).search(s))


def clean(text):
    s = unicodedata.normalize("NFC", text).lower()
    s = re.sub(r"([a-zà-ỹ])\1{2,}", r"\1", s)
    s = re.sub(r"\b(?:ko|khum|hông|hong|kh|k|khong)\b", "không", s)
    s = re.sub(r"\b(?:đc|dc)\b", "được", s)
    s = re.sub(r"\b(?:qa|quáa+|quae|qá|quaa+)\b", "quá", s)
    s = re.sub(r"\b(?:cammon|c[áaả]m ?[oơ]n+|cmon|cảm mơn)\b", "cảm ơn", s)
    return " ".join(s.split())


THANKS = r"biết ơn|cảm kích|tri ân|cảm động|đội ơn|mang ơn|xin gửi lời|xin gởi lời|từ tận đáy lòng|chân thành (?:cảm ơn|nhất)|cảm ơn (?:vì|đã|người|thầy|cô|anh đã|chị đã|bạn đã)|cảm ơn .{0,32}\b(?:đã|vì|giúp đỡ|nhờ)|trân quý|biết bao|trân trọng (?:những|sự|tình|công)|kính yêu|thương mến"
FEEL = r"vui|zui|sướng|hạnh phúc|tự hào|tự tin hẳn|khoái|sung sướng|hân hoan|mừng|phấn khởi|háo hức|hào hứng|vỡ òa|ấm lòng|ấm áp|hài lòng|thỏa mãn|mãn nguyện|yêu đời|yêu (?:trường|mọi người|các bạn|quá|ghê|lắm)|rung động|cảm tình|mong chờ|thích thú|thật may|may quá|may mắn|may mà|nhẹ (?:cả |hết )?người|nhẹ nhõm|thở phào|yên tâm rồi|hết lo|thoát nạn|cứu tinh|cứu cánh|tin tốt|tin vui|thành quả|xứng đáng|đáng giá|đáng nhớ|hạnh phúc|đầy năng lượng|truyền cảm hứng|động lực lớn|đáng tự hào"
GOOD = r"ngon|giỏi|xịn|xinh|tuyệt|đỉnh|mê|yêu|iu|thương|hay|đẹp|thích|ưng|đáng yêu|hữu ích|bổ ích|tốt|đáng quý|ấn tượng|ý nghĩa|hấp dẫn|thú vị|khỏe|thích thú|chất lượng|đáng|dễ hiểu|hay ho|thân thiện|tốt bụng|hài|chất|đáng tiền|nể|đã|ham|nôn|chuyên nghiệp|cuốn|ổn|thơm|phê|hợp lý|dễ chịu"
PRAISE = r"tuyệt vời|xuất sắc|đỉnh cao|quá đã|đỉnh chóp|dễ mến|siêu phẩm|dễ thương|kute|cute|đáng yêu|ngưỡng mộ|đáng nể|bá cháy|bá đạo|hết nước chấm|xịn sò|xịn xò|chất lừ|tuyệt đỉnh|tuyệt hảo|tận tụy|tận tình|tận tâm|tốt đẹp|nhiệt huyết|tài năng|giàu tình cảm|chu đáo|có tâm|tử tế|tốt bụng|đáng trân trọng|vượt mong đợi|hết mình|khâm phục|đáng ngưỡng mộ|khen|best|amazing|perfect|đáng tiền|ngon|iu|xịn"
RESULT = r"chúc mừng|xin chúc|kính chúc|chúc .{0,30}(?:thành công|may mắn|hạnh phúc|vui vẻ|mạnh khỏe)|cố (?:gắng )?lên|bạn làm được|tin (?:bạn|em|mọi người) (?:sẽ|làm)|đừng (?:buồn|nản|bỏ cuộc)|niềm vui|giành (?:được )?giải|đạt (?:được )?(?:giải|thành tích|kết quả tốt)|đã vượt qua|vượt qua được|thành công rồi|đã (?:qua môn|đậu|đỗ|nhận được|tìm lại|tìm được|làm được)|(?:đậu|qua môn|đỗ|tốt nghiệp|làm được|tìm được|lấy lại|nhận lại|xong|đến|tới) rồi|(?:tiền|lương|điểm|hb|hbkkht|học bổng) (?:đã |vừa )?(?:nổ|về|có) rồi|nhận (?:được )?học bổng"
TROUBLE = r"buộc thôi học|bị (?:đuổi|kỷ luật|kỉ luật|cảnh cáo|đình chỉ|huỷ|hủy|cấm thi|trừ điểm|đánh rớt|lừa)|dính (?:kỉ|kỷ|cảnh cáo)|trễ (?:hạn|lịch)|quá (?:hạn|muộn|trễ)|(?:trễ|muộn|thấp|đuối|ít|khó|tệ|kẹt|gấp|mệt|chậm|xa|ồn|lâu|nặng|rối|khổ|xui|căng|cao|hụt|gắt|đau|đói|rét|bất cập|lag|lan man|tốn|sai|đắt|khó khăn|nhiều|ngộ|bất tiện) (?:dữ|quá|ghê|lắm|thế|vậy|vãi)|không (?:đủ|thể|hiểu gì|kịp|nổi|ổn|khả thi|xoay|chịu|dám)|(?:thi|học|làm) không nổi|vô viện|nhập viện|mất gốc|nguy cơ|sắp (?:chết|trễ|rớt|hết hạn)|rớt (?:rồi|r|mất|[1-9] môn)|còn cứu|cứu (?:được|với)|còn thở|hết đường|sao (?:cứ|mãi|hoài|lại|mà|ngày nào)|lâu .{0,24} quá|vẫn (?:bị|chưa|không)|mãi (?:không|chưa)|mất bình tĩnh|mông lung|bế tắc|mất phương hướng|hụt hẫng|hụt hẫn|khủng hoảng|ồn ào|rất ồn|rất khó|rất phiền|ảo vậy|bịp|lộn xộn|chia tay|đau đớn|nóng lạnh|hết nhiệt|hết hồn|còn phải|chết rồi|toi rồi|thôi luôn|lừa đảo|làm gì sai|thiếu tôn trọng|ăn cứt|vô học|thằng nào|bớt (?:nói|ồn)|làm ơn đừng"
WORRY = r"lo (?:quá|lắm|lắng|sợ|mất|bị|rồi|cho|thật)|(?:đang|hơi|rất|cũng|em|mình) lo|sợ|chán|tuyệt vọng|buồn|thất vọng|hoang mang|mệt|áp lực|hết cứu|sos|khổ|toang|bất lực|bức xúc|ức chế|bực|cay|hối hận|khóc|vô lý|căng thẳng|stress|bất công|đau lòng|làm ăn|chẳng hiểu|kiệt sức|muốn bỏ|tức|ái ngại|chán nản|điên mất|trầm cảm|rén|tức giận|tức quá|ngán|đáng sợ|hoảng|chán đời|bất mãn|bất an|thất tình|tủi|xót|tệ hại|lỡ (?:đăng|mất|quên|bị|đóng)|không biết (?:phải )?(?:làm sao|làm gì|có bị)"
AD = r"thuê (?:trọ|phòng|xe|nhà)|cho thuê|chính chủ|tiền cọc|cần (?:pass|bán|sang|nhượng|tuyển)|pass (?:lại|phòng|đồ|vé|giá|gấp)|giá (?:chỉ|rẻ|tốt|yêu|sinh viên|pass)|ưu đãi|sale|đặt hàng|freeship|chốt đơn|giảm giá|miễn phí vận chuyển|học thử|đăng ký ngay|ứng tuyển|tuyển (?:dụng|gấp|nhân viên|ctv|sinh viên)|nhân viên (?:bán|phục vụ)|thu nhập|lương (?:cơ bản|từ|theo)|cam kết (?:đầu ra|hoàn)|khóa học|khoá học|khai giảng|inbox ngay|hỗ trợ (?:làm|đăng ký|học phí)|nhận (?:làm|dạy|học hộ|học dùm|đi hộ|thi hộ|chụp)|điểm danh (?:hộ|dùm|thuê)|dịch vụ|bên (?:em|mình) (?:có|nhận)|liên hệ ngay|liên hệ (?:zalo|sđt)|học phí chỉ|chỉ từ"
ASK = r"cho (?:em|e|tui|mình|tớ|con|xin|hỏi)|có (?:ai|bạn nào|anh chị nào)|nhờ (?:mọi người|các bạn)|giúp (?:mình|em|e|tui)|cần (?:tìm|mua|hỏi)|xin (?:hỏi|phép|thông tin|tài liệu|review|ý kiến|lịch|đề|tư vấn|tips?)|nhặt được|đánh rơi|để quên|có thể|ai (?:biết|có|nhặt được)|tìm (?:người|bạn|đồ)|được không|như nào|thế nào|không ạ"


def cues(text):
    s = clean(text)
    base = signals(s)
    ask = has(s, ASK) or "?" in s
    contact = (
        has(
            s,
            r"zalo|sđt|liên hệ|hotline|ib|inbox|nhắn tin|đăng ký|đăng kí|địa chỉ|phí|học phí",
        )
        or "[phone]" in s
    )
    price = bool(re.search(r"\d+([.,]\d+)? ?(?:triệu|tr\b|k\b|đ\b|vnd|vnđ|/h|đồng)", s))
    market = has(
        s,
        r"bán|pass|tuyển|thuê|phòng trọ|cửa hàng|tiệm|giá|shop|ship|tặng kèm|việc làm|ca làm|khoá|khóa học|toeic|ielts|học viên|đơn hàng|sản phẩm|chỉ còn|chuyển nhượng|giá cả|học hộ|bus hộ",
    )
    promo = len(re.findall(r"[📞📣📢💸👉✅🔴⭐💰☎🔥📌💥📍🎯🛒💵💯💢📩]", s)) >= 2
    sale = (
        has(s, AD)
        or (market and (contact or price or promo))
        or (promo and contact)
        or (price and contact)
    )
    personal = has(s, r"mình|tui|tôi|tớ|em|e|con|tao|t|bọn mình|chúng em|tụi mình")
    # Suppress short negated assessments locally, not the rest of the message.
    negated = (
        r"(?:chẳng|chả|không|chưa|hết) (?:còn |có |hề |được |thấy |thực sự )?(?:"
        + GOOD
        + "|"
        + PRAISE
        + r"|vui|hài lòng|hạnh phúc|ý nghĩa|cứu được)"
    )
    rev = has(s, negated)
    w = rx(negated).sub(" ", s)
    w = re.sub(
        r"\b(?:không có gì|không cần|không phải) (?:phải )?(?:lo|sợ|buồn)\b", " ", w
    )
    w = re.sub(
        r"\b(?:có ý nghĩa gì|ý nghĩa gì|hay không|đã (?:có|được)|thích hợp|cảm ơn (?:rất )?nhiều|cảm ơn mọi người|chúc một ngày tốt lành|vui lòng)\b",
        " ",
        w,
    )
    # "hay" as a conjunction, grade names, academic awards and graduation ceremonies.
    w = rx(
        r"chào mừng|người yêu|tìm người yêu|sở thích|khen thưởng|xếp loại xuất sắc|sinh viên xuất sắc|hb xuất sắc|học bổng xuất sắc|xuất sắc toàn diện|lễ tốt nghiệp|sắp tốt nghiệp|được tốt nghiệp|yêu cầu|quá hạn|quá đáng|hay là|hay không|hay biết|hay nhặt|hay cho|hay đi|hay làm|được hay|vừa hay|cứ hay|hay bị|tốt không|tốt nghiệp chưa"
    ).sub(" ", w)
    w = rx(
        r"(?:xin )?(?:chân thành )?cảm ơn (?:vì )?(?:.{0,22} )?đã (?:đọc|xem|duyệt|quan tâm)|chân thành cảm ơn(?: mọi người| mn| các bạn)?(?: ạ)?[.!]*$"
    ).sub(" ", w)
    thanks = has(w, THANKS)
    affect = has(w, FEEL)
    result = has(w, RESULT)
    praise = has(w, PRAISE)
    intensified = has(
        w,
        r"(?:"
        + GOOD
        + r") (?:quá|ghê|thật|thiệt|vậy|dữ|lắm|cực|vãi|vcl|luôn|nhất|phết|đấy|thế)|(?:siêu|cực|thật|rất|hơi bị|thực sự|quá|cực kỳ|vô cùng) (?:"
        + GOOD
        + r")",
    )
    appraisal = has(
        w,
        r"(?:thấy|thật sự|cảm thấy|nhìn|nghe|rất|khá|cảm nhận|được|vừa|người|là|thật|tuy|gặp|cũng|đúng là|giải|thầy|cô) (?:rất |khá |thật |cũng |vô cùng |thực sự |siêu |quá )?(?:đẹp|tốt|dễ hiểu|hài|hữu ích|ý nghĩa|nhẹ nhàng|thân thiện|nhiệt tình|hấp dẫn|thú vị|đáng|thích|giỏi|hay|thương|xinh|mến|thương|mê|yêu)|(?:mình|em|tôi|tui|tớ) (?:rất |cực |thực sự |cũng |thật sự )?(?:yêu|mê|thích|thương|quý|tự hào|ấn tượng|hâm mộ)|ý nghĩa|ân nhân|đáng yêu|niềm tự hào|vô cùng biết ơn|hết lòng|vô cùng cảm ơn|bày tỏ|hết sức cảm ơn",
    )
    cheerful = bool(
        re.search(r"[❤♥🥰😍😘💘💝💕💓💗💖💞🤩🥳👏🎉🎊😻🫶🤗😄💙💚🌹😊🔥]", w)
    )
    mild = bool(re.search(r"[😀😆😅🤭☺😁😎💪😂🤣🥹🙌🥇🏆]|(?:[:=]\)+)", w)) or has(
        w,
        r"haha|hihi|hehe|meme|kỉ niệm|kỷ niệm|món quà|gửi tặng|chúc|dễ tính|động viên|đáng yêu|thật tuyệt|thích|chuyên nghiệp|thần tượng|tích cực|đẹp|yêu|chất lượng|tình yêu|trân trọng|hưởng ứng|xin chia sẻ|chia vui|khoe|hài hước|ủng hộ|thành công|cảm ơn rất nhiều",
    )
    emotional = (
        has(
            w,
            r"(?:quá|lắm|ghê|đỉnh|yêu|luôn|ấy|rồi|thật|tuyệt|tốt|hay|sướng|thích|ơ[yi]+|vui|mừng|xịn|đẹp|xinh|giỏi)(?:\s+(?:ạ|á|trời|nha|nhé|luôn|nè|ghê|vậy|mn|anh em|đó|thiệt|ơi|quá|rồi|tuyệt|thế))*[!]*$",
        )
        or "!" in w
    )
    sad = bool(base[10]) or bool(
        re.search(
            r"[🥀🫩😥😰🥺🥹😵😫😟😬😓😖😩😞😿😡🤬☹🙁😤]|[:=]\(+|\bh[ưụùúu]+[ .]*h[ưụùúu]+\b",
            s,
        )
    )
    worry = has(w, WORRY)
    struggle = has(w, TROUBLE)
    neg = has(
        w,
        r"bị|quá|mất|khó|rớt|chưa|vẫn|nhưng|giờ sao|giờ phải|giờ em|lỡ|mà giờ|không được|dính|hủy|không thấy|sai|lỗi|cứ|không thể|gấp|sao vậy|không biết|ủa|nguy hiểm",
    )
    # When praise, outcome or gratitude is hypothetical or a request, retain
    # the lexical feature, attenuate only the scope-sensitive strength.
    hypothetical = has(
        w,
        r"ai .{0,20}(?:nhất|ổn|ngon|xịn|dễ)|chưa|nào .{0,16}(?:tốt|xịn|ngon|dễ|hay)|nếu .{0,30}(?:được|thành công)|(?:năm|kỳ|kì|đợt) (?:trước|rồi)|đánh rơi|để quên|thất lạc|xin (?:file|đề|tài liệu)|nhờ .{0,20}giúp",
    )
    specific = thanks or affect or intensified or appraisal or praise or result
    evocative = cheerful or (mild and (emotional or personal or not ask))
    caution = sad or worry or struggle or rev or bool(base[15])
    evidence = thanks + affect + result + intensified + appraisal + praise
    genuine = not sale and (specific or evocative)
    strong = (
        not sale
        and (specific or (cheerful and not ask))
        and not (
            hypothetical and not (affect or intensified or appraisal or evidence > 1)
        )
    )
    pain = not sale and caution
    # Coarse grades preserve ordinal relationships when a subtype has only one example.
    plus = (
        int(genuine)
        + int(strong)
        + int(strong and (evidence >= 2 or not caution or thanks))
    )
    minus = (
        int(pain)
        + int(pain and (worry or struggle or sad or rev))
        + int(pain and (worry or (struggle and neg) or (sad and neg)))
    )
    advert = int(sale) + int(promo or (contact and price))
    no_prose = not re.search(r"[a-zà-ỹ]{2,}", re.sub(r"\[.*?\]", "", s))
    return np.array(
        [
            plus,
            minus,
            advert,
            ask,
            personal,
            neg,
            cheerful,
            mild,
            emotional,
            thanks,
            affect,
            result,
            praise,
            intensified,
            appraisal,
            sad,
            worry,
            struggle,
            rev,
            contact,
            price,
            market,
            promo,
            no_prose,
            base[14],
            base[15],
            base[11],
            base[12],
            has(w, r"cảm ơn|thank|thanks|tks"),
            len(s) > 150,
        ],
        dtype=np.float32,
    )

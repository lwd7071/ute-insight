"""Build the public, text-reduced V3 mirror from approved local V3 artifacts."""
import argparse
from collections import Counter
import csv
import hashlib
import hmac
import re
from pathlib import Path

from ml.preprocessing.data import digest, read_csv, write_json
from ml.preprocessing.text import anonymize, basic

VERSION = "ute-insight-v3-public-20261231"
# Deliberately fixed, context-neutral domain vocabulary. Unlisted text is never emitted.
WORDS = frozenset("""
ai bài bàn bạn ban bảng bao bắt báo bảo bên bị biết bình bỏ bộ bổ bọn bữa bước buổi buýt bút
cả các cái cách cần câu cảm cám cận cao cảm cập cha chạy chấm chậm chào chất chắc chỗ chỉ chị chiều chọn chưa
chúc chung chương chuyên chuyển chuẩn chữ có cô coi còn con công cộng course cơ cỡ cũ cùng cũng cuộc cuối cười cửa cứ
dạ danh dành dạng dạy dễ dịch dù dùng dừng dự dựa dữ đây đấy đến để đề đợt đi điểm điện điều định
được đúng đủ đưa đùa đứng đường đừng đăng đọc đóng đồ đổi đồng động đầu đậu đỡ đó đôi
em gấp gặp gần gửi ghi giờ gì gợi giải giảng giáo giữ giúp giỏi gọi gồm group gộp góp giá giấy giảm gian
hả hai hay hiểu hiện hết hệ hiệu học hỏi hồi hồ hợp hình hướng hưởng hẹn hỗ hết hạn hàng
ít in kèm kể kết kiếm kiểm kiến kiểu kinh kỳ kịp khó không khóa khi kho khá khỏi khớp khoa khuyên khác
là làm lấy lại lần lớp lịch lỡ lúc luyện luận luôn lắm lên lệ lời lộ lựa lý lí liên liệu lượng lỗi loại lọc
mai mà mấy mẫu mau may mạng máy mang mất mặc mềm miễn mình môn mốc mới mọi mỗi một muộn muốn mục mức mở mời mua mạnh
nào nay này năm năng nắm nộp nữa nọ nên nếu ngay ngày ngại nghe nghĩ ngành nguồn người nghĩa ngữ nhất
nhắc nhắn nhanh nhầm nhận nhờ nhóm nhỉ nhường nhiều như nhé nhiệt nhỏ nhộn nhịp
ok oke ổn ôn ô hỏi ơi ở ạ á ỵ
phải phần phản phát phép phí phòng phục phân phiên phía phím phrasing phỏng phổ phủ phụ phương
qua quá quả quan quá quen quý quỹ quá trình
ra rồi rất ráng rõ rớt rảnh rủ
sáng sau sao sách sạch sai sắp sớm số sinh sự suốt sẵn sâu sơ song suất sân soạn sơ sài sắc
tác tài tải tạo tập tạp tận tạm tặng tăng tách thấy thầy thi thiện thiếu thì thích thích thú thử thế theo thêm
thành thảo thao thay thật thắc thấp thắng thẳng thân thông thống thời thôi thói thuốc trình trọng trúng trường
trước trực trong trông trở trợ trò trao tránh trả trải trang trễ trung trừ tuyển tuyệt tuỳ tùy tuần toán toàn tóm
từ từng tự tử tức tập tới tối tốt tổng tồn tổ tốt tích tiếp tiện tiến tiễn tiết tiền tìm tin tình tỉnh thí thích tốc
tuy tuyên tụi tui tôi term test train topic token
ủa ứng ủng upload
và vài vẫn vậy vật vấn việc viết viên vi vừa vì vĩ vi mô ví xảy với vô vui vẫn vọng vững về vẽ vắng vòng vời vào
xác xin xem xử xong xuất xuống xếp xài xài học yếu yêu ý yên
academic study lab python java knn svm robot robotics campus pca svd tfidf word comment post neutral positive negative
inbox mail online deadline feedback workshop open day project class code coding game combat team link ib sale free
ko k hok khum dc đc mn mng nha nghen nhen kk kkk bro bữa xíu chút phết dữ ghê lận thiệt chứ nè nà nhen
""".split()) - {
    "mai", "hiếu", "bình", "may", "trung", "thanh", "sáng", "mail", "link", "inbox", "ib", "thuốc",
    "tử", "tỉnh", "hưởng", "kho", "nọ", "yên", "ỵ", "ồ",
}
TOKEN = re.compile(r"[^\W_]+|[!?]+|\[[^\]]*\]", re.UNICODE)
RISK = re.compile(
    r"(?i)\b(?:căn\s*cước|cmnd|cccd|mssv|mã\s+sinh\s+viên|số\s+(?:nhà|tài khoản|điện thoại)|"
    r"địa\s*chỉ|tài\s*khoản\s*ngân\s*hàng|mật\s*khẩu|bệnh\s*án|chẩn\s*đoán|"
    r"trầm\s*cảm|tự\s*tử|bạo\s*hành|quấy\s*rối)\b"
)
SOURCE_ID = re.compile(r"\b(?:SYN_C\d+|[PC]\d{4,}|G_[PC]\d+)\b", re.I)
SECRET = re.compile(r"(?:https?://|www\.|[\w.+-]+@[\w.-]+\.\w+|\d{7,}|ghp_[A-Za-z0-9]+)", re.I)
LABELS = {"post": ("sentiment", "is_spam", "topic"), "comment": ("sentiment", "is_spam", "comment_role")}


def released_text(text):
    normalized = basic(text)
    if RISK.search(normalized):
        return "[redacted]", "sensitive_record_text"
    masked = SOURCE_ID.sub("[redacted]", anonymize(normalized))
    output = []
    for match in TOKEN.finditer(masked):
        token = match.group()
        folded = token.casefold()
        # Suppress proper-case/uppercase tokens as well as unlisted text and numbers.
        if token == folded and folded in WORDS:
            output.append(folded)
        elif token[0] in "!?":
            output.append(token[0])
        elif not output or output[-1] != "[redacted]":
            output.append("[redacted]")
        if len(output) == 48:
            break
    if not any(token in WORDS for token in output):
        return "[redacted]", "no_retained_words"
    text = " ".join(output)
    if SECRET.search(text) or RISK.search(text):
        return "[redacted]", "residual_pattern"
    return text, "retained_vocabulary"



def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def export(real, augmented, output, key):
    if len(key) < 32:
        raise ValueError("Supply at least 32 random bytes from a local-only key file")
    if output.exists():
        raise FileExistsError(output)
    def alias(kind, value):
        prefix = {"post": "p", "comment": "c", "synthetic": "s", "group": "g"}[kind]
        return prefix + "_" + hmac.new(key, f"{kind}/{value}".encode(), hashlib.sha256).hexdigest()[:24]
    mappings, rows, manifest, privacy = {}, {}, [], Counter()
    for kind, stem in (("post", "posts"), ("comment", "comments")):
        rows[kind] = []
        for src in read_csv(real / "processed" / f"{stem}.csv"):
            if src["split"] not in {"train", "validation"}:
                raise ValueError("Only visible placements are accepted")
            eid = src[kind + "_id"]
            mappings[kind, eid] = alias(kind, eid)
            rows[kind].append((src, eid))
    real_cv = read_csv(real / "cv_manifest.csv")
    held = {(row["entity_type"], row["entity_id"]): row["split"]
            for row in read_csv(real / "manifest_train_validation.csv")}
    def convert(src, kind, eid, synthetic):
        ident = alias("synthetic", eid) if synthetic else mappings[kind, eid]
        a, flag_a = released_text(src["text_basic"])
        b, flag_b = released_text(src["text_clean"])
        for field, flag in (("text_basic", flag_a), ("text_clean", flag_b)):
            slice_name = "synthetic" if synthetic else kind
            privacy[slice_name,src["split"],field,flag] += 1
        return {"entity_id": ident, "post_id": mappings["post", src["post_id"]],
                "split_group_id": alias("group", src["split_group_id"]), "split": src["split"],
                "dataset_version": VERSION, "is_synthetic": int(synthetic),
                **{k: src[k] for k in LABELS[kind]}, "text_basic": a, "text_clean": b}
    public = {}
    for kind, source in rows.items():
        public[kind] = []
        for row, eid in source:
            if held[kind, eid] != row["split"]:
                raise ValueError("Source manifest placement changed")
            safe = convert(row, kind, eid, False)
            public[kind].append(safe)
            manifest.append({"entity_type": kind, **{k: safe[k] for k in
                            ("entity_id","post_id","split_group_id","split","is_synthetic")}})
    lineage = {r["synthetic_id"]: r for r in read_csv(augmented / "synthetic_lineage.csv")}
    synthetics, public_links = [], []
    for row in read_csv(augmented / "processed/comments.csv"):
        eid = row["comment_id"]
        if row["is_synthetic"] != "1":
            continue
        link = lineage[eid]
        origin = link["source_entity_id"]
        if held["comment", origin] != "train" or row["split"] != "train":
            raise ValueError("Synthetic source outside Train")
        safe = convert(row, "comment", eid, True)
        synthetics.append(safe)
        public_links.append({
            "synthetic_id": safe["entity_id"], "source_entity_id": mappings["comment",origin],
            "post_id": safe["post_id"], "split_group_id": safe["split_group_id"],
            "is_synthetic": 1, "source_dataset": "V2 Train (public identifiers remapped)",
            "augmentation_method": "assistant_authored_contextual_paraphrase", "human_reviewed": 0,
        })
    cv = [{**row, "entity_id": mappings[row["entity_type"],row["entity_id"]],
           "split_group_id": alias("group",row["split_group_id"])} for row in real_cv]
    cv_synthetic = [{"task_id": row["task_id"], "synthetic_id": alias("synthetic",row["entity_id"]),
                     "source_entity_id": mappings["comment",row["source_entity_id"]],
                     "source_holdout_fold": row["cv_validation_fold"], "is_synthetic": 1,
                     "eligible_for_cv_evaluation": 0}
                    for row in read_csv(augmented / "synthetic_cv_assignment.csv")
                    if row["task_id"] == "comment_sentiment"]
    if len(lineage) != len(synthetics) or len(cv_synthetic) != len(synthetics):
        raise ValueError("Incomplete synthetic export")
    write_csv(output / "posts.csv", public["post"])
    write_csv(output / "comments.csv", public["comment"])
    write_csv(output / "split_manifest.csv", manifest)
    write_csv(output / "cv_manifest.csv", cv)
    write_csv(output / "synthetic_comments_train.csv", synthetics)
    write_csv(output / "synthetic_lineage.csv", public_links)
    write_csv(output / "synthetic_cv_manifest.csv", cv_synthetic)
    write_json(output / "release.json", {
        "dataset_version": VERSION, "compatible_with_local_feature_metrics": False,
        "test_exported": False, "counts": {
            **{k:dict(Counter(r["split"] for r in data)) for k,data in public.items()},
            "synthetic_comment_train": len(synthetics)},
        "text_policy_by_field": [{"entity": kind, "split": split, "field": field,
                                   "outcome": outcome, "count": count}
                                  for (kind,split,field,outcome),count in sorted(privacy.items())],
        "csv_sha256": {p.name:digest(p) for p in sorted(output.glob("*.csv"))},
    })


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--real", required=True, type=Path)
    cli.add_argument("--augmented", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--local-key-file", required=True, type=Path)
    args = cli.parse_args()
    export(args.real,args.augmented,args.output,args.local_key_file.read_bytes())


if __name__ == "__main__":
    main()

# B09 — Search evaluation

## Trạng thái
- 12 câu hỏi độc lập (6 dev, 6 retrieval holdout), nhóm ý định khác nhau; không liên quan classification Test.
- Pool dev top 10 theo 5 cấu hình ranking (post-only; post+comment không boost/lọc; 3 tỷ trọng 0.25/0.50/0.75 với boost/lọc). 353 tài liệu post/comment cần đánh giá; không có nhãn giả.
- Mỗi dòng judgments_dev.csv gồm query, loại tài liệu, ID, thread ID, văn bản đã ẩn danh (và bài cha với comment). File sắp theo ID để không lộ ranking; pool_dev.json lưu provenance. Chỉ chia sẻ nội bộ nhóm theo quy tắc dữ liệu.
- Người đánh giá gán relevance: 0 không liên quan; 1 liên quan một phần hoặc có thông tin phụ; 2 trả lời trực tiếp hoặc có thông tin thiết thực cho câu hỏi. Không đánh giá theo cảm xúc, predicted label hay chỉ vì từ khóa trùng. Với bình luận, đọc cả context bài cha. Ghi reviewer và ghi chú nếu không chắc; Đông/Thái review bất đồng trước khi freeze.
- Thước đo thread-level: max relevance của post/bình luận đã được pool; Precision@5 nhị phân relevance >= 1 (mẫu số K), MRR@5, nDCG@5 dùng gain 2^rel - 1. Không công bố Recall nếu pool không vét cạn ground truth.
- Chỉ sau khi bộ dev được gán nhãn đầy đủ, chọn cấu hình boost/lọc tốt nhất theo nDCG, MRR, Precision (tie-break cố định), ghi freeze_dev.json; mới chạy retrieval holdout. Không mở classification Test.

## Lệnh (từ repo root)
    python -m ml.search.evaluate_b pool-dev
    # pool-dev đã chạy; không chạy lại đè phiếu.
    # Sau khi reviewer điền relevance 0/1/2 và reviewer:
    python -m ml.search.evaluate_b evaluate-dev
    python -m ml.search.evaluate_b freeze-dev
    python -m ml.search.evaluate_b pool-test
    # Sau khi gán relevance holdout:
    python -m ml.search.evaluate_b evaluate-test

Cờ chặn thiếu nhãn và thay đổi query/config sau pool. Trọng số backend hiện provisional; chỉ cập nhật sau freeze dev được duyệt, không dùng holdout để chỉnh. Chưa có metric thực đến khi review xong.

## Git sharing
The judgments CSV includes anonymized text and reviewer notes, so keep it local (gitignored). The pool and query JSON files are retained with authorized local evaluation inputs. The public integration tree includes this summary and the evaluation code. Reviewers need the authorized evaluation inputs and processed snapshot before running pool-dev. Do not commit contact details or raw text. Share final judgments as IDs + relevance (no text) or by an approved internal channel.

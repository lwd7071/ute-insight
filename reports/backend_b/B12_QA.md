# B12 — Kiểm thử & benchmark tích hợp (31/12/2026)

## Kiểm chứng backend và model
- 12/12 provisional runs LR/SVM đã đăng ký checksum hợp lệ; build ba snapshot dự đoán (LR, SVM, best per task), mỗi snapshot 3.583 bản ghi Train/Validation. Không fit lại, không dùng classification Test.
- FastAPI /predict/post, /predict/comment, /predict/thread, /predict/batch, /models, /experiments, /evaluation, /evaluation/{run_id}/errors, /analytics, /exports/evaluation đều triển khai trên core chung. Đối chiếu lỗi Validation cho đủ 12 run thành công; analytics predicted LR/SVM 808 posts + 2.775 comments, provenance 6 run mỗi family. Contract OpenAPI 20 routes khớp live app.
- HTTP benchmark: 3 warm-up, 30 lượt đo mỗi suite; B12_BENCHMARK.json. Search gold P95 41.02ms, predicted LR 46.76ms; post request sáu family P95 42.06ms, comment 42.32ms. Chỉ LR/SVM trả status ok, bốn family khác unavailable; chưa kết luận latency đủ 6 family.
- TypeScript typecheck + production Vite build đều đạt. Browser mở đủ 8 màn hình (Overview, Search, Playground, Analytics, Datasets, Model Lab, Model Detail LR, Evaluation). Search thật top 5 khớp ID và điểm API; Playground post và comment có context đều trả đủ 6/6 dòng LR/SVM status ok và đúng score_type.
- Khóa fallback local chỉ 3.583 Train/Validation, Train-only IDF, ẩn danh bổ sung, một hit/post_id, parent spam filter, score [0,1], không thay predicted bằng gold. Nhãn giao diện Search đổi từ RRF sai thành Điểm/TF-IDF + Cosine, không thêm thuật toán ngoài phạm vi; kiểm tra bằng Node trên corpus thật và fixture PII.
- Vẫn thuộc phần C: Model Lab đang dùng run có Validation F1 cao nhất từ local-data (ví dụ SVM post_topic 0.7046) thay vì run provisional được chọn từ grouped CV (0.6746). Cần Thái sử dụng /models và /evaluation?selected_only=true, đồng bộ toàn bộ 8 UI và kiểm thử mobile/light-dark/error/empty. Không thay các model hay UI của C ngoài bảo vệ privacy và điểm Search. Không claim nghiệm thu AC12/13/17 đầy đủ.
- Test classification vẫn khóa. Chưa push, chưa PR. B13 tùy chọn chờ P0; B09 chờ review relevance độc lập.

- Kiểm tra cuối: 145/145 pytest + 6 subtests đạt; một cảnh báo deprecation Starlette/httpx không ảnh hưởng kết quả. Typecheck lại sau defense-in-depth PII cũng đạt.

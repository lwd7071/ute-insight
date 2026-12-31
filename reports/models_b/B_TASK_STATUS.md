# Owner B — Checklist nghiệm thu (31/12/2026)

Nhánh local feat/b-dataset-thread-api; gộp 21 file B từ feat/b-logistic-svm vào B07/B08, phát triển API và report. Nhánh riêng được phép push theo yêu cầu của Trí; không thay đổi main, không tạo PR.

| ID | Trạng thái | Bằng chứng / phần còn lại |
|---|---|---|
| B01 | Đạt | Adapter Logistic Regression, config, tests |
| B02 | Đạt | Adapter LinearSVC, config, tests |
| B03 | Đạt | Baseline 12 cặp, BASELINE_PROCESS.md |
| B04 | Đạt phần thực nghiệm, chờ nhóm review | Tuning/context, TCN01/02 chính xác trên post_sentiment và comment_role, TCN_WORD_AUDIT.md |
| B05 | Chờ gate nhóm | 12 provisional run IDs/artifact verified; chưa freeze 36 cặp, chưa evaluate classification Test |
| B06 | Đạt | FastAPI health, schemas, CORS, OpenAPI |
| B07 | Đạt | Dataset/Thread API, privacy, tests |
| B08 | Đạt triển khai | Search TF-IDF/Cosine, 3 modes, unique thread, filters/boost, real predicted snapshots; ranking weights provisional chờ B09 |
| B09 | Chờ reviewer | 12 queries, pool dev 353 judgments chưa gán, code metric và gate đã test; chưa có số retrieval thực |
| B10 | Đạt backend | Models, experiments, evaluation errors, analytics/provenance; C cần nối các màn hình vào API |
| B11 | Đạt backend | Post/comment/thread/batch, CSV/JSON export, 12 LR/SVM run thật |
| B12 | Đạt kiểm thử phần B, chờ tích hợp nhóm | 145 test + 6 subtests, UI smoke 8/8, benchmark local; còn chạy đủ 6 families khi có artifacts A/C, C nghiệm thu UI |
| B13 | Hoãn P1 | Không thực hiện trước khi P0 pass (B05/B09 còn chờ nhóm) |
| B14 | Báo cáo Validation sẵn | B14_REPORT.md; bổ sung Test/retrieval metrics khi có dữ liệu thật |

## Việc cần nhóm thực hiện
1. Review TCN/context và 36 provisional configs, freeze đúng quy trình trước Test.
2. Reviewer điền phiếu reports/retrieval/judgments_dev.csv; sau đó chạy evaluate-dev, freeze-dev, pool-test và đánh giá holdout thật. Không sử dụng classification Test.
3. C nối Model Lab/Evaluation/Analytics theo API mới, tránh chọn run bằng điểm outer Validation cao nhất thay cho cấu hình provisional; phối hợp benchmark đủ 6 families.

Sau khi đủ 3 điều kiện, hoàn thiện B05/B09/B12/B14. Hiện không có lỗi bộ test; không báo 100% P0 khi còn gate.

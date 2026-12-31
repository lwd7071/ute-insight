"""Create the B14 report from actual frozen-prefix evidence; never open Test."""
import csv,json
from pathlib import Path
from ml.preprocessing.data import ROOT
from ml.registry import ModelRegistry

def main():
    b=ROOT/"reports/models_b"
    summary=list(csv.DictReader((b/"tuning_ablation_summary.csv").open(encoding="utf-8-sig",newline="")))
    tcn=json.loads((b/"TCN_WORD_AUDIT.json").read_text(encoding="utf-8"))
    bench=json.loads((ROOT/"reports/backend_b/B12_BENCHMARK.json").read_text(encoding="utf-8"))
    registry=ModelRegistry(ROOT)
    covered=[r for r in registry.coverage() if r["owner"]=="B" and r["status"]=="provisional"]
    assert len(summary)==len(covered)==12 and registry.protocol["test"]["enabled"] is False
    f=lambda n:f"{float(n)*100:.2f}%"
    lines=[
        "# B14 — Báo cáo phần Nguyễn Minh Trí (Owner B)",
        "",
        "## 1. Phạm vi và trạng thái",
        "UTE Insight: LR và Linear SVM cho sáu nhiệm vụ phân loại post/comment, tổng cộng 12 cặp; FastAPI, tìm kiếm TF-IDF + cosine và đánh giá retrieval. Dataset csv-77e7dc2e929b cố định. Chỉ Train/Validation, không mở classification Test trước khi nhóm freeze 36 cấu hình.",
        "",
        "## 2. Lý thuyết và cách huấn luyện",
        "- Logistic Regression: dự đoán xác suất lớp từ sigmoid (nhị phân) hoặc softmax (đa lớp); tối ưu log-loss có regularization L2, C kiểm soát mức phạt. Score xác suất chưa được hiệu chỉnh calibration.",
        "- Linear SVM (LinearSVC): tối ưu biên phân cách tuyến tính với squared hinge loss và regularization. C điều chỉnh đánh đổi giữa biên và sai số. Score là decision margin, không phải xác suất; không mô tả LinearSVC như danh sách support vectors.",
        "- Đặc trưng: văn bản ẩn danh, Word TF-IDF/BoW/Char/hybrid, teencode OFF/ON và context của comment khi cần. Sparse, không densify hay fit scaler lên toàn bộ dữ liệu. Fit vectorizer và estimator trên Train hoặc từng fold Train; nhóm split không giao nhau. Seed 42, CV 3 fold.",
        "- Tuning thử C 0.01/0.1/1/10 và class_weight none/balanced, so sánh biểu diễn, normalization và context. Chọn bằng Macro F1 trên grouped CV Train; kiểm chứng trên outer Validation. Lưu pipeline, metadata, checksum và run ID. B01–B04 baseline/tuning đã được báo cáo chi tiết.",
        "",
        "## 3. Kết quả 12 cặp (Validation, không phải Test)",
        "| Model | Task | Baseline Macro F1 | Tuned Macro F1 | C | Weight | Feature | Context | Run ID |",
        "|---|---|---:|---:|---:|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['model_id']} | {r['task_id']} | {f(r['baseline_val_macro_f1'])} | {f(r['tuned_val_macro_f1'])} | {r['C']} | {r['class_weight']} | {r['feature_id']} | {r['context']} | {r['run_id']} |")
    bmean=sum(float(r["baseline_val_macro_f1"]) for r in summary)/12;tmean=sum(float(r["tuned_val_macro_f1"]) for r in summary)/12
    lines.extend(["",f"Macro F1 trung bình 12 cặp: {f(bmean)} → {f(tmean)}. Điều kiện lựa chọn bằng CV không bảo đảm tăng ở mọi task. Post sentiment là bài khó do lệch lớp; không suy diễn độ chính xác thực tế từ Validation.",
        "",
        "## 4. Ablation TCN01/02 (Word TF-IDF, context OFF, cùng C/weight)",
        "| Model | Task | OFF F1 | ON F1 | Delta |","|---|---|---:|---:|---:|"])
    for r in tcn["results"]:
        lines.append(f"| {r['model_id']} | {r['task_id']} | {f(r['off']['validation']['macro_f1'])} | {f(r['on']['validation']['macro_f1'])} | {float(r['delta_validation_macro_f1'])*100:+.2f} điểm % |")
    lines.extend(["","Per-class, subgroup matched/unmatched teencode và ID lỗi cần review: TCN_WORD_AUDIT.json. Kết quả ON có thể giảm; không tự đổi provisional selections. Đối chứng ưu tiên post sentiment/comment role theo spec, chờ nhóm xác nhận/review.",
        "Context ablation: xem ABLATION_DETAILS.md và tuning_ablation_report.json; so sánh trên cùng grouped split, giữ feature/config tương ứng, fallback no-context đã được kiểm chứng.",
        "",
        "## 5. Retrieval và đánh giá",
        "B08 xây chỉ mục TF-IDF độc lập post/comment với vocabulary IDF fit Train. Kết hợp 0.5 post cosine + 0.5 max comment cosine, boost answer 1.15, lọc spam/topic/sentiment, một kết quả mỗi thread, điểm trong [0,1]. Gold labels từ corpus; predicted từ pipeline được registry xác minh, không giả nhãn. Trọng số hiện provisional.",
        "B09: 6 dev và 6 holdout queries độc lập theo intent; pool dev từ post-only, combined, filtered/boost ở ba trọng số. 353 dòng post/comment cần relevance 0/1/2 và reviewer; metric Precision@5, MRR@5, nDCG@5 được unit-test. Chưa tính số thực vì chưa có đánh giá độc lập. Không tính Recall nếu ground truth không đầy đủ. Holdout chỉ được pool sau freeze dev.",
        "",
        "## 6. Kiến trúc/API",
        "Frontend vinext → FastAPI/Pydantic/OpenAPI → Corpus/SearchService và ModelRegistry/InferenceCore chung. B06–B08 health, datasets/stats, posts/detail/comments, search, predict. B10 models, experiments, evaluation/errors, analytics. B11 post/comment/thread/batch và CSV/JSON export truy nguyên registry, Validation-only. Missing artifacts trả unavailable theo từng model/task. CORS localhost, query/pagination/input limits, không trả raw text hoặc Test. 12/12 lựa chọn B hiện verified; snapshot LR/SVM/best-per-task trên 3.583 bản ghi visible.",
        "",
        "## 7. B12 Benchmark HTTP (máy Windows, localhost)",
        "3 warm-up + 30 requests mỗi loại. p95 dưới 1s Search và 3s prediction mục tiêu, nhưng chỉ LR/SVM có model thật trên local; 4 family khác unavailable nên chưa kết luận hiệu suất đủ sáu family.",
        "| Suite | P50 ms | P95 ms | Max ms |","|---|---:|---:|---:|"])
    for name,r in bench["suites"].items():
        lines.append(f"| {name} | {r['p50_ms']} | {r['p95_ms']} | {r['max_ms']} |")
    lines.extend(["","145 bài test dự án + 6 subtests đạt tại thời điểm audit; typecheck và production build frontend đạt. Đã smoke đủ 8 màn hình, Search khớp API và 12/12 dòng LR/SVM post/comment status ok. Cần Thái nối Model Lab theo selected run và kiểm thử UI đầy đủ, thử với model A/C sau integration. Fallback đã khóa classification Test; không tương đương ranking FastAPI. Chi tiết B08_SEARCH_ENGINE.md, B12_BENCHMARK.json.",
        "",
        "## 8. Hạn chế và việc chờ nhóm",
        "- B05: 12 provisional configs/run IDs đã có, nhưng chỉ freeze toàn bộ nhóm và mở Test khi 36 cặp đủ, theo quy tắc nhóm. Không có Test metrics trong báo cáo.",
        "- B09: cần Đông/Thái hoặc người đánh giá độc lập gán relevance và review; chạy evaluate-dev, freeze-dev, pool-test và evaluate-test theo thứ tự. Không tự tạo số liệu.",
        "- B12: đo lại sáu families thật sau khi nhận artifacts; C chịu trách nhiệm nghiệm thu toàn bộ UI và nối các API mới.",
        "- B13 P1: không thêm BM25/explainability ngoài P0 khi B05/B09 chưa nghiệm thu. B14 đang là báo cáo Validation/provisional, cập nhật kết quả cuối sau gate. Không push/PR khi chưa được duyệt.",
        "",
        "## Tài liệu tái lập",
        "- reports/models_b/BASELINE_PROCESS.md, TUNING_ABLATION.md, ABLATION_DETAILS.md, TCN_WORD_AUDIT.md và các JSON/CSV.",
        "- reports/backend_b/B07_DATASET_THREAD.md, B08_SEARCH_ENGINE.md, B12_BENCHMARK.json.",
        "- reports/retrieval/queries.json, judgments_dev.csv, pool_dev.json; ml/search/evaluate_b.py; contracts/openapi.json."
    ])
    (b/"B14_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
if __name__=="__main__":main()

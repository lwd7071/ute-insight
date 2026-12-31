# B14 — Báo cáo phần Nguyễn Minh Trí (Owner B)

## 1. Phạm vi và trạng thái
UTE Insight: LR và Linear SVM cho sáu nhiệm vụ phân loại post/comment, tổng cộng 12 cặp; FastAPI, tìm kiếm TF-IDF + cosine và đánh giá retrieval. Dataset csv-77e7dc2e929b cố định. Chỉ Train/Validation, không mở classification Test trước khi nhóm freeze 36 cấu hình.

## 2. Lý thuyết và cách huấn luyện
- Logistic Regression: dự đoán xác suất lớp từ sigmoid (nhị phân) hoặc softmax (đa lớp); tối ưu log-loss có regularization L2, C kiểm soát mức phạt. Score xác suất chưa được hiệu chỉnh calibration.
- Linear SVM (LinearSVC): tối ưu biên phân cách tuyến tính với squared hinge loss và regularization. C điều chỉnh đánh đổi giữa biên và sai số. Score là decision margin, không phải xác suất; không mô tả LinearSVC như danh sách support vectors.
- Đặc trưng: văn bản ẩn danh, Word TF-IDF/BoW/Char/hybrid, teencode OFF/ON và context của comment khi cần. Sparse, không densify hay fit scaler lên toàn bộ dữ liệu. Fit vectorizer và estimator trên Train hoặc từng fold Train; nhóm split không giao nhau. Seed 42, CV 3 fold.
- Tuning thử C 0.01/0.1/1/10 và class_weight none/balanced, so sánh biểu diễn, normalization và context. Chọn bằng Macro F1 trên grouped CV Train; kiểm chứng trên outer Validation. Lưu pipeline, metadata, checksum và run ID. B01–B04 baseline/tuning đã được báo cáo chi tiết.

## 3. Kết quả 12 cặp (Validation, không phải Test)
| Model | Task | Baseline Macro F1 | Tuned Macro F1 | C | Weight | Feature | Context | Run ID |
|---|---|---:|---:|---:|---|---|---|---|
| logistic_regression | post_topic | 46.23% | 66.99% | 0.01 | balanced | tfidf_hybrid | False | f5b5e5d687d6402b82a087f4f7f5b0fb |
| svm | post_topic | 59.43% | 67.46% | 0.1 | balanced | tfidf_hybrid | False | 58d46c542dfa4eaf865578dee099a108 |
| logistic_regression | post_sentiment | 31.33% | 40.81% | 0.01 | balanced | tfidf_hybrid | False | defefdfbf2064bb09635d290c78bf722 |
| svm | post_sentiment | 31.33% | 45.28% | 10.0 | none | bow | False | 3ceacbcc5bc6460fbf73fc738d26faf6 |
| logistic_regression | post_spam | 46.18% | 94.17% | 10.0 | balanced | tfidf_word | False | 2fbe75de6f7f4984bb838985005d3399 |
| svm | post_spam | 90.45% | 89.11% | 10.0 | none | tfidf_word | False | 1d88eda753ad4d2391d9d01f5ca4db61 |
| logistic_regression | comment_role | 52.74% | 65.12% | 1.0 | balanced | tfidf_meta | True | 5491fcf9c0554a6b8505afa91b4da07c |
| svm | comment_role | 62.26% | 65.29% | 0.1 | balanced | tfidf_word | True | 20f5573af7444ea0af7f5544b18dd3bc |
| logistic_regression | comment_sentiment | 38.92% | 50.10% | 0.1 | balanced | tfidf_word | False | 66f0f5d7f7ef466bbb5694c3e14a06bb |
| svm | comment_sentiment | 47.86% | 53.25% | 10.0 | balanced | tfidf_word | False | 9c35c65731b74b61bd27575efb554a80 |
| logistic_regression | comment_spam | 64.68% | 84.58% | 10.0 | balanced | tfidf_word | False | 8acb46a85f2a4588bce51a581a343d34 |
| svm | comment_spam | 64.25% | 83.59% | 1.0 | balanced | tfidf_word | False | 72fe5abb96bb4d28928d61dd221dc80d |

Macro F1 trung bình 12 cặp: 52.97% → 67.15%. Điều kiện lựa chọn bằng CV không bảo đảm tăng ở mọi task. Post sentiment là bài khó do lệch lớp; không suy diễn độ chính xác thực tế từ Validation.

## 4. Ablation TCN01/02 (Word TF-IDF, context OFF, cùng C/weight)
| Model | Task | OFF F1 | ON F1 | Delta |
|---|---|---:|---:|---:|
| logistic_regression | post_sentiment | 40.81% | 40.24% | -0.57 điểm % |
| svm | post_sentiment | 35.23% | 34.88% | -0.35 điểm % |
| logistic_regression | comment_role | 65.60% | 63.58% | -2.02 điểm % |
| svm | comment_role | 62.75% | 62.28% | -0.46 điểm % |

Per-class, subgroup matched/unmatched teencode và ID lỗi cần review: TCN_WORD_AUDIT.json. Kết quả ON có thể giảm; không tự đổi provisional selections. Đối chứng ưu tiên post sentiment/comment role theo spec, chờ nhóm xác nhận/review.
Context ablation: xem ABLATION_DETAILS.md và tuning_ablation_report.json; so sánh trên cùng grouped split, giữ feature/config tương ứng, fallback no-context đã được kiểm chứng.

## 5. Retrieval và đánh giá
B08 xây chỉ mục TF-IDF độc lập post/comment với vocabulary IDF fit Train. Kết hợp 0.5 post cosine + 0.5 max comment cosine, boost answer 1.15, lọc spam/topic/sentiment, một kết quả mỗi thread, điểm trong [0,1]. Gold labels từ corpus; predicted từ pipeline được registry xác minh, không giả nhãn. Trọng số hiện provisional.
B09: 6 dev và 6 holdout queries độc lập theo intent; pool dev từ post-only, combined, filtered/boost ở ba trọng số. 353 dòng post/comment cần relevance 0/1/2 và reviewer; metric Precision@5, MRR@5, nDCG@5 được unit-test. Chưa tính số thực vì chưa có đánh giá độc lập. Không tính Recall nếu ground truth không đầy đủ. Holdout chỉ được pool sau freeze dev.

## 6. Kiến trúc/API
Frontend vinext → FastAPI/Pydantic/OpenAPI → Corpus/SearchService và ModelRegistry/InferenceCore chung. B06–B08 health, datasets/stats, posts/detail/comments, search, predict. B10 models, experiments, evaluation/errors, analytics. B11 post/comment/thread/batch và CSV/JSON export truy nguyên registry, Validation-only. Missing artifacts trả unavailable theo từng model/task. CORS localhost, query/pagination/input limits, không trả raw text hoặc Test. 12/12 lựa chọn B hiện verified; snapshot LR/SVM/best-per-task trên 3.583 bản ghi visible.

## 7. B12 Benchmark HTTP (máy Windows, localhost)
3 warm-up + 30 requests mỗi loại. p95 dưới 1s Search và 3s prediction mục tiêu, nhưng chỉ LR/SVM có model thật trên local; 4 family khác unavailable nên chưa kết luận hiệu suất đủ sáu family.
| Suite | P50 ms | P95 ms | Max ms |
|---|---:|---:|---:|
| search_gold | 30.42 | 41.02 | 47.58 |
| search_predicted_lr | 31.01 | 46.76 | 71.7 |
| post_six_families | 31.38 | 42.06 | 49.18 |
| comment_six_families | 29.66 | 42.32 | 44.8 |

145 bài test dự án + 6 subtests đạt tại thời điểm audit; typecheck và production build frontend đạt. Đã smoke đủ 8 màn hình, Search khớp API và 12/12 dòng LR/SVM post/comment status ok. Cần Thái nối Model Lab theo selected run và kiểm thử UI đầy đủ, thử với model A/C sau integration. Fallback đã khóa classification Test; không tương đương ranking FastAPI. Chi tiết B08_SEARCH_ENGINE.md, B12_BENCHMARK.json.

## 8. Hạn chế và việc chờ nhóm
- B05: 12 provisional configs/run IDs đã có, nhưng chỉ freeze toàn bộ nhóm và mở Test khi 36 cặp đủ, theo quy tắc nhóm. Không có Test metrics trong báo cáo.
- B09: cần Đông/Thái hoặc người đánh giá độc lập gán relevance và review; chạy evaluate-dev, freeze-dev, pool-test và evaluate-test theo thứ tự. Không tự tạo số liệu.
- B12: đo lại sáu families thật sau khi nhận artifacts; C chịu trách nhiệm nghiệm thu toàn bộ UI và nối các API mới.
- B13 P1: không thêm BM25/explainability ngoài P0 khi B05/B09 chưa nghiệm thu. B14 đang là báo cáo Validation/provisional, cập nhật kết quả cuối sau gate. Không push/PR khi chưa được duyệt.

## Tài liệu tái lập
- reports/models_b/BASELINE_PROCESS.md, TUNING_ABLATION.md, ABLATION_DETAILS.md, TCN_WORD_AUDIT.md và các JSON/CSV.
- reports/backend_b/B07_DATASET_THREAD.md, B08_SEARCH_ENGINE.md, B12_BENCHMARK.json.
- reports/retrieval/queries.json, judgments_dev.csv, pool_dev.json; ml/search/evaluate_b.py; contracts/openapi.json.

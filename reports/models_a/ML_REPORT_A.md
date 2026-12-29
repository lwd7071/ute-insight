# UTE Insight — Báo cáo Machine Learning thành viên A (A12)

**Lương Viết Vĩ Đông (A)** — Naive Bayes, K-Nearest Neighbors; Shared Training Engine, Model Registry và Inference Core.

**Phiên bản:** Validation-only, phục vụ review G2. Không phải báo cáo kết quả Test cuối cùng. Các cấu hình còn ở trạng thái provisional; chưa có xác nhận freeze của A/B/C.

## 1. Mục tiêu và phạm vi

Nghiên cứu phân loại nội dung cộng đồng UTE trên hai đối tượng Post và Comment. Mỗi thuật toán được huấn luyện độc lập cho sáu nhiệm vụ (`post_topic`, `post_sentiment`, `post_spam`, `comment_role`, `comment_sentiment`, `comment_spam`), tổng cộng 12 cặp. Đây không phải multi-task learning dùng chung hàm loss. Mục tiêu là so sánh chất lượng mô hình, chi phí tính toán và khả năng giải thích trên cùng dữ liệu, đồng thời tạo hạ tầng dùng chung cho cả nhóm.

## 2. Dữ liệu và thiết kế thực nghiệm

Snapshot `csv-77e7dc2e929b`, seed 42. 4.187 bản ghi (953 bài viết, 3.234 bình luận), 934 split groups. Bảng dưới chỉ nêu số lượng theo manifest, không đọc nội dung Test.

| Đối tượng | Train | Validation | Test khóa | Tổng |
|---|---:|---:|---:|---:|
| Post | 667 | 141 | 145 | 953 |
| Comment | 2.300 | 475 | 459 | 3.234 |
| Tổng | 2.967 | 616 | 604 | 4.187 |

Các bản ghi được chuẩn hóa NFC, che thông tin định danh bằng regex, xử lý teencode có kiểm soát, gom nhóm trùng lặp và liên kết Post–Comment trước khi phân chia. Không xóa bản ghi để tối ưu điểm. CV 3-fold riêng theo task trong Train, dùng `split_group_id` để tránh trùng nhóm giữa fold fit và holdout. LS01 giữ những bản ghi hợp lệ; LS02 chỉ là ablation tùy chọn, chưa huấn luyện.

Metric chính: Macro F1 = trung bình F1 từng lớp, với F1 = 2PR/(P+R). Accuracy đo tỷ lệ đúng; Weighted F1 lấy trung bình theo support. Macro F1 phù hợp hơn để quan sát lớp thiểu số. Precision, Recall, support và confusion matrix giúp phát hiện sai lệch theo từng lớp. Xác suất đầu ra chưa calibration, không được diễn giải là độ tin cậy chắc chắn.

## 3. Lý thuyết và triển khai

### 3.1 Multinomial Naive Bayes (NB)

Với vector đặc trưng không âm x, dự đoán lớp c tối đa hóa `log P(c) + Σ x_j log P(f_j | c)`. Laplace/Lidstone smoothing: `P(f_j|c) = (N_cj + α)/(Σ N_ck + αd)`, trong đó d là số feature. α điều chỉnh độ trơn; `fit_prior` quyết định dùng prior theo dữ liệu hoặc prior đều. Giả định độc lập có điều kiện giúp tính toán nhanh, nhưng Word/Char n-gram tương quan và TF-IDF không phải count thuần, nên đây là cách dùng thực nghiệm của MultinomialNB, không phải mô hình sinh văn bản chính xác. Balanced sample weight là `n/(C n_c)`, chỉ áp dụng trên mẫu Train sau bước fit feature, làm tăng ảnh hưởng của lớp ít mẫu.

### 3.2 K-Nearest Neighbors (KNN)

KNN lưu vector Train và dự đoán theo k mẫu gần nhất. Euclidean: `sqrt(Σ (x_j-y_j)^2)`; cosine distance: `1 - (x·y)/(||x|| ||y||)`. Uniform vote cho mỗi láng giềng trọng số bằng nhau; distance vote tỷ lệ nghịch khoảng cách (nếu có khoảng cách bằng 0, các láng giềng khác bị loại khỏi phiếu theo sklearn). Brute-force sparse giữ tính tương thích TF-IDF, không chuyển toàn bộ ma trận sang dense. K thấp nhạy với nhiễu; k cao có thể lấn át lớp ít mẫu. Capped random oversampling bổ sung mẫu lớp ít trong Train đến tối đa `min(largest_class_count, 3*class_count)`, không làm thay đổi IDF. KNN tốn bộ nhớ và truy vấn hơn NB vì giữ mẫu fit; khoảng cách chỉ có ý nghĩa trong không gian feature của chính artifact.

### 3.3 Pipeline đặc trưng

BoW unigram; Word TF-IDF (1–2 gram); Char TF-IDF (2–5 gram); Hybrid Word+Char; Hybrid+Meta (18 cột metadata row-local, MaxAbsScaler). TF-IDF giảm ảnh hưởng token phổ biến; vocabulary, IDF và scaler chỉ fit trên Train/fold Train. Context nối các block văn bản Post riêng, không sử dụng nhãn bài viết. Teencode ON dùng dictionary seed độc lập khi CV; Outer Validation dùng dictionary đã review từ Train. Khác biệt dictionary cần được ghi rõ khi so sánh.

## 4. Ngân sách thử nghiệm và trình tự lựa chọn

| Giai đoạn | Cấu hình | CV fit | Validation fit | Quy tắc |
|---|---:|---:|---:|---|
| Baseline | 12 | 0 | 12 | Word TF-IDF, basic, không context, không balancing |
| Tuning | 288 | 864 | 12 | Chọn theo mean Macro F1 CV; lower std, no balancing, ID khi hòa |
| Feature | 60 | 180 | 12 | Cố định params/balance; CV chọn feature |
| Teencode | 24 | 72 | 24 | Word TF-IDF, ON/OFF; CV chọn nhánh |
| Context | 12 | 36 | 12 | Feature winner comment; basic; CV chọn nhánh |
| Combined | 36 | 108 (54 mới + 54 dùng lại) | 36 (18 mới + 18 dùng lại) | Provisional theo Validation Macro F1, rồi CV và độ đơn giản |

Tổng thực thi (không cộng lặp evidence tái sử dụng, không tính lần refit phục vụ audit): **1.206 CV fits và 90 Validation fits**. NB grid: α ∈ {0.1, 0.5, 1, 2}, fit_prior ∈ {true,false}, 2 chính sách balancing → 16 candidates/task. KNN grid: k ∈ {3,5,7,11}, 2 metric, 2 weights, 2 balancing → 32 candidates/task. Baseline NB α=1, fit_prior=true; KNN k=5, uniform, cosine, brute, n_jobs=1.

Các vòng ablation đầu chọn theo Train CV, đánh giá trên outer Validation. Combined chỉ kiểm chứng trên feature/params đã chọn, không tìm kiếm toàn bộ tích Descartes. Vì có chọn bằng Validation ở giai đoạn provisional, số điểm có thể lạc quan; Test chưa được dùng để chọn cấu hình.

## 5. Kết quả Baseline → Tuning → Feature → Provisional

Mọi điểm trong bảng là **Validation Macro F1**, không phải CV hoặc Test.

| Model / Task | Baseline | Tuning | Feature | Provisional | Δ từ baseline (đpt) |
| --- | --- | --- | --- | --- | --- |
| NB / Post Topic | 37.96% | 68.79% | 69.49% | 69.49% | +31.53 |
| KNN / Post Topic | 57.47% | 59.97% | 61.82% | 62.62% | +5.15 |
| NB / Post Sentiment | 31.33% | 42.10% | 42.10% | 42.10% | +10.77 |
| KNN / Post Sentiment | 38.84% | 44.58% | 44.58% | 44.58% | +5.74 |
| NB / Post Spam | 46.18% | 88.81% | 88.81% | 88.81% | +42.63 |
| KNN / Post Spam | 86.62% | 85.32% | 87.26% | 87.26% | +0.64 |
| NB / Comment Role | 35.04% | 53.26% | 54.33% | 54.33% | +19.29 |
| KNN / Comment Role | 48.75% | 48.99% | 49.66% | 51.73% | +2.99 |
| NB / Comment Sentiment | 36.25% | 54.13% | 54.13% | 54.89% | +18.64 |
| KNN / Comment Sentiment | 48.23% | 48.46% | 46.82% | 47.41% | -0.82 |
| NB / Comment Spam | 48.14% | 76.55% | 81.90% | 82.84% | +34.69 |
| KNN / Comment Spam | 64.25% | 65.73% | 73.10% | 73.10% | +8.85 |

![Tiến trình Macro F1](a12_figures/validation_progress.svg)

Tuning tăng Macro F1 ở 11/12 cặp; KNN Post Spam giảm so với baseline dù CV tăng. NB spam recall tăng từ 0 ở baseline lên 85% (Post) và khoảng 61,8% (Comment) sau tuning. Feature winner: Hybrid+Meta 5, Word TF-IDF 4, Hybrid 3. Bảy cặp tăng điểm so với tuned Word; KNN Comment Sentiment giảm trong bước này. Combined tăng điểm năm cặp so với feature winner, bảy cặp còn lại giữ điểm hoặc cấu hình. Không suy diễn rằng mọi kết quả sẽ tăng trên Test.

### 5.1 Đối chứng balancing trong Train CV

| Model / Task | Không balance | Balance | Chính sách được chọn |
| --- | --- | --- | --- |
| NB / Post Topic | 52.50% | 65.44% | balanced_sample_weight |
| KNN / Post Topic | 63.89% | 60.77% | none |
| NB / Post Sentiment | 38.56% | 43.11% | balanced_sample_weight |
| KNN / Post Sentiment | 38.42% | 43.03% | capped_random_oversample |
| NB / Post Spam | 86.99% | 84.92% | none |
| KNN / Post Spam | 82.79% | 82.47% | none |
| NB / Comment Role | 54.67% | 48.62% | none |
| KNN / Comment Role | 52.15% | 42.98% | none |
| NB / Comment Sentiment | 47.58% | 47.63% | balanced_sample_weight |
| KNN / Comment Sentiment | 48.54% | 46.24% | none |
| NB / Comment Spam | 74.03% | 71.06% | none |
| KNN / Comment Spam | 65.60% | 60.73% | none |

Giá trị trên là ứng viên tốt nhất trong mỗi chính sách, do đó không phải thử nghiệm chỉ thay đổi cân bằng tại đúng một bộ params. Chi tiết mọi trial: `tuning_trials.csv`.

### 5.2 So sánh feature trong Train CV

| Model / Task | bow | tfidf_word | tfidf_char | tfidf_hybrid | tfidf_meta | Winner |
| --- | --- | --- | --- | --- | --- | --- |
| NB / Post Topic | 60.56% | 65.44% | 64.40% | 65.64% | 63.21% | tfidf_hybrid |
| KNN / Post Topic | 57.14% | 63.89% | 64.45% | 66.15% | 52.64% | tfidf_hybrid |
| NB / Post Sentiment | 40.07% | 43.11% | 41.71% | 42.81% | 42.51% | tfidf_word |
| KNN / Post Sentiment | 40.08% | 43.03% | 39.71% | 42.65% | 42.58% | tfidf_word |
| NB / Post Spam | 83.92% | 86.99% | 81.74% | 85.46% | 86.51% | tfidf_word |
| KNN / Post Spam | 83.47% | 82.79% | 85.10% | 86.26% | 82.42% | tfidf_hybrid |
| NB / Comment Role | 37.58% | 54.67% | 52.44% | 53.77% | 55.11% | tfidf_meta |
| KNN / Comment Role | 51.06% | 52.15% | 50.60% | 51.77% | 53.27% | tfidf_meta |
| NB / Comment Sentiment | 44.16% | 47.63% | 45.32% | 46.85% | 45.24% | tfidf_word |
| KNN / Comment Sentiment | 48.02% | 48.54% | 46.49% | 49.77% | 49.99% | tfidf_meta |
| NB / Comment Spam | 69.64% | 74.03% | 72.37% | 73.98% | 74.76% | tfidf_meta |
| KNN / Comment Spam | 64.54% | 65.60% | 65.10% | 65.05% | 65.94% | tfidf_meta |

## 6. Ablation Teencode và Context

### 6.1 Teencode (Word TF-IDF) — ON/OFF

| Model / Task | CV OFF | CV ON | Val OFF | Val ON | CV chọn |
| --- | --- | --- | --- | --- | --- |
| NB / Post Topic | 65.44% | 65.85% | 68.79% | 68.69% | teencode |
| KNN / Post Topic | 63.89% | 63.82% | 59.97% | 59.02% | basic |
| NB / Post Sentiment | 43.11% | 44.23% | 42.10% | 42.10% | teencode |
| KNN / Post Sentiment | 43.03% | 44.78% | 44.58% | 43.93% | teencode |
| NB / Post Spam | 86.99% | 87.25% | 88.81% | 88.81% | teencode |
| KNN / Post Spam | 82.79% | 83.54% | 85.32% | 83.28% | teencode |
| NB / Comment Role | 54.67% | 54.58% | 53.26% | 53.29% | basic |
| KNN / Comment Role | 52.15% | 53.16% | 48.99% | 47.51% | teencode |
| NB / Comment Sentiment | 47.63% | 47.45% | 54.13% | 54.89% | basic |
| KNN / Comment Sentiment | 48.54% | 48.09% | 48.46% | 46.30% | basic |
| NB / Comment Spam | 74.03% | 74.88% | 76.55% | 78.55% | teencode |
| KNN / Comment Spam | 65.60% | 63.14% | 65.73% | 68.02% | basic |

![Teencode Delta](a12_figures/teencode_delta.svg)

ON thắng 7/12 theo CV; Outer Validation tăng 4, hòa 2, giảm 6. Không đồng nhất kết quả này với phiên bản Hybrid/Meta ở bước Combined. Khác biệt nguồn dictionary CV/Validation là hạn chế chủ chốt.

### 6.2 Context (các comment task, feature winner, TCN OFF)

| Model / Task | CV OFF | CV ON | Val OFF | Val ON | CV chọn |
| --- | --- | --- | --- | --- | --- |
| NB / Comment Role | 55.11% | 53.88% | 54.33% | 54.10% | False |
| KNN / Comment Role | 53.27% | 51.37% | 49.66% | 51.73% | False |
| NB / Comment Sentiment | 47.63% | 45.80% | 54.13% | 46.44% | False |
| KNN / Comment Sentiment | 49.99% | 48.54% | 46.82% | 45.29% | False |
| NB / Comment Spam | 74.76% | 72.96% | 81.90% | 81.95% | False |
| KNN / Comment Spam | 65.94% | 63.87% | 73.10% | 68.69% | False |

![Context Delta](a12_figures/context_delta.svg)

Comment-only thắng 6/6 theo CV. Validation context giúp KNN Role và tăng rất nhẹ NB Spam, nhưng giảm bốn cặp khác. Văn bản Post có thể lấn át comment ngắn; đây là giả thuyết về representation, không phải bằng chứng nhân quả.

## 7. Cấu hình provisional và kết quả chi tiết

Chưa freeze; nhóm phải review toàn bộ 36 cặp trước Test. Bảng cấu hình ghi chính xác run theo `provisional_config_a.json`.

| Model / Task | Feature | Params | Balance | TCN | Context | CV mean ± std | Run ID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NB / Post Topic | tfidf_hybrid | `{"alpha":0.5,"fit_prior":true}` | balanced_sample_weight | basic | False | 65.64% ± 6.24% | `69a1ea7478a943b89a96ae7ad2077538` |
| KNN / Post Topic | tfidf_hybrid | `{"n_neighbors":3,"weights":"distance","metric":"cosine","algorithm":"brute","n_jobs":1}` | none | teencode | False | 63.01% ± 9.80% | `a99697e009384bb59b9e61edd6662f01` |
| NB / Post Sentiment | tfidf_word | `{"alpha":0.1,"fit_prior":true}` | balanced_sample_weight | teencode | False | 44.23% ± 2.82% | `50b94000abec4a4ca499cc8e4e88c809` |
| KNN / Post Sentiment | tfidf_word | `{"n_neighbors":11,"weights":"uniform","metric":"cosine","algorithm":"brute","n_jobs":1}` | capped_random_oversample | basic | False | 43.03% ± 3.56% | `ffa53a1d5dea41f695c673ebcb47b4c7` |
| NB / Post Spam | tfidf_word | `{"alpha":0.1,"fit_prior":false}` | none | teencode | False | 87.25% ± 1.90% | `3a174cea70804c47b9343d919d582619` |
| KNN / Post Spam | tfidf_hybrid | `{"n_neighbors":3,"weights":"uniform","metric":"cosine","algorithm":"brute","n_jobs":1}` | none | basic | False | 86.26% ± 2.73% | `f7aa86e0ab6d4edb89103e58925a71ee` |
| NB / Comment Role | tfidf_meta | `{"alpha":0.1,"fit_prior":false}` | none | basic | False | 55.11% ± 3.42% | `182c686f47f549a7b39470e47148a33c` |
| KNN / Comment Role | tfidf_meta | `{"n_neighbors":5,"weights":"distance","metric":"cosine","algorithm":"brute","n_jobs":1}` | none | basic | True | 51.37% ± 3.10% | `3ce2815d3acc4e29a92d46242aeefa39` |
| NB / Comment Sentiment | tfidf_word | `{"alpha":0.1,"fit_prior":true}` | balanced_sample_weight | teencode | False | 47.45% ± 5.05% | `dcc31ab766ba41dfa408f82dddfc09ea` |
| KNN / Comment Sentiment | tfidf_meta | `{"n_neighbors":3,"weights":"distance","metric":"cosine","algorithm":"brute","n_jobs":1}` | none | teencode | False | 49.17% ± 2.17% | `2eb7dc885e7e4b199402387ae70ecd62` |
| NB / Comment Spam | tfidf_meta | `{"alpha":0.1,"fit_prior":false}` | none | teencode | False | 74.94% ± 2.70% | `26764a323bca46f2925f55b9810255e8` |
| KNN / Comment Spam | tfidf_meta | `{"n_neighbors":7,"weights":"distance","metric":"cosine","algorithm":"brute","n_jobs":1}` | none | basic | False | 65.94% ± 0.40% | `76e48a2287f847d4b05b303e9c306003` |

KNN Comment Role dùng context trong cấu hình provisional mặc dù CV context thấp hơn; lựa chọn theo outer Validation cần review trước freeze. Fallback comment-only `a253cd2b6b8d4bc493286c1a1b35f6dc` (không tự thay thế vào bảng model chính).

| Model / Task | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Support |
| --- | --- | --- | --- | --- | --- | --- |
| NB / Post Topic | 80.14% | 71.62% | 68.73% | 69.49% | 79.50% | 141 |
| KNN / Post Topic | 73.05% | 64.67% | 63.15% | 62.62% | 72.33% | 141 |
| NB / Post Sentiment | 87.23% | 45.09% | 40.62% | 42.10% | 85.97% | 141 |
| KNN / Post Sentiment | 88.65% | 47.20% | 43.11% | 44.58% | 87.37% | 141 |
| NB / Post Spam | 94.33% | 87.38% | 90.43% | 88.81% | 94.44% | 141 |
| KNN / Post Spam | 94.33% | 91.35% | 84.17% | 87.26% | 94.06% | 141 |
| NB / Comment Role | 51.58% | 57.28% | 55.95% | 54.33% | 52.28% | 475 |
| KNN / Comment Role | 56.21% | 52.11% | 54.98% | 51.73% | 55.62% | 475 |
| NB / Comment Sentiment | 78.53% | 51.54% | 61.45% | 54.89% | 80.57% | 475 |
| KNN / Comment Sentiment | 85.47% | 63.72% | 44.10% | 47.41% | 82.84% | 475 |
| NB / Comment Spam | 94.95% | 80.03% | 86.42% | 82.84% | 95.19% | 475 |
| KNN / Comment Spam | 94.74% | 87.61% | 67.31% | 73.10% | 93.77% | 475 |

### 7.1 Chi phí tính toán trên môi trường thực nghiệm

Fit time gồm fit/transform feature và estimator theo runner. Batch inference time là thời gian đánh giá toàn bộ Validation đã transform, không phải latency API; kích thước pipeline là file joblib nén. Không dùng các số này như benchmark sản xuất.

| Model / Task | Feature dim | Fit (ms) | Eval batch (ms) | Pipeline (KiB) | Train hiệu dụng |
| --- | --- | --- | --- | --- | --- |
| NB / Post Topic | 43531 | 674.2 | 54.2 | 1249.9 | 667 |
| KNN / Post Topic | 43382 | 756.4 | 87.9 | 1911.3 | 667 |
| NB / Post Sentiment | 13382 | 98.8 | 10.4 | 253.5 | 667 |
| KNN / Post Sentiment | 13531 | 55.0 | 12.5 | 374.7 | 787 |
| NB / Post Spam | 13382 | 114.0 | 10.4 | 257.4 | 667 |
| KNN / Post Spam | 43531 | 443.9 | 61.8 | 1870.5 | 667 |
| NB / Comment Role | 47276 | 1121.9 | 63.3 | 1305.6 | 2300 |
| KNN / Comment Role | 84686 | 2416.6 | 489.4 | 3902.9 | 2300 |
| NB / Comment Sentiment | 17117 | 127.4 | 13.3 | 353.4 | 2300 |
| KNN / Comment Sentiment | 47135 | 781.5 | 214.0 | 2515.4 | 2300 |
| NB / Comment Spam | 47135 | 823.4 | 76.6 | 996.5 | 2300 |
| KNN / Comment Spam | 47276 | 750.6 | 155.6 | 2449.6 | 2300 |

### 7.2 Spam metrics theo lớp dương

| Model / Task | Precision | Recall | F1 | ROC AUC | AP |
| --- | --- | --- | --- | --- | --- |
| NB / Post Spam | 77.27% | 85.00% | 80.95% | 96.69% | 82.71% |
| KNN / Post Spam | 87.50% | 70.00% | 77.78% | 92.98% | 77.79% |
| NB / Comment Spam | 61.90% | 76.47% | 68.42% | 93.97% | 59.29% |
| KNN / Comment Spam | 80.00% | 35.29% | 48.98% | 91.71% | 64.86% |

## 8. Error analysis và Explainability (A11)

13 artifacts gồm 12 provisional + fallback; 4.171 predictions xác minh trên Validation. Không công bố text hoặc entity ID. Biểu đồ tỷ lệ sai là Accuracy bổ sung, không thay thế Macro F1.

![Tỷ lệ sai](a12_figures/validation_errors.svg)

| Task | Cả đúng | NB đúng riêng | KNN đúng riêng | Cả sai |
| --- | --- | --- | --- | --- |
| Post Topic | 99 | 14 | 4 | 24 |
| Post Sentiment | 119 | 4 | 6 | 12 |
| Post Spam | 129 | 4 | 4 | 4 |
| Comment Role | 193 | 52 | 74 | 156 |
| Comment Sentiment | 349 | 24 | 57 | 45 |
| Comment Spam | 436 | 15 | 14 | 10 |

| Model / Task | Sai/tổng | Lỗi nhầm nhiều nhất | Số lần |
| --- | --- | --- | --- |
| NB / Post Topic | 28/141 | academic_affairs → study | 4 |
| KNN / Post Topic | 38/141 | buying_selling → study | 5 |
| NB / Post Sentiment | 18/141 | negative → neutral | 11 |
| KNN / Post Sentiment | 16/141 | negative → neutral | 10 |
| NB / Post Spam | 8/141 | 0 → 1 | 5 |
| KNN / Post Spam | 8/141 | 1 → 0 | 6 |
| NB / Comment Role | 230/475 | other_opinion → answer | 134 |
| KNN / Comment Role | 208/475 | other_opinion → answer | 84 |
| NB / Comment Sentiment | 102/475 | neutral → positive | 37 |
| KNN / Comment Sentiment | 69/475 | positive → neutral | 27 |
| NB / Comment Spam | 24/475 | 0 → 1 | 16 |
| KNN / Comment Spam | 25/475 | 1 → 0 | 22 |

Comment Role: 156/475 mẫu cả hai cùng sai. NB nhầm `other_opinion` → `answer` 134 lần, KNN 84 lần; hướng ngược lại 43/67. Comment Sentiment: NB nhầm neutral sang positive 37 và negative 33 mẫu, KNN nhầm positive/negative sang neutral 27/26 mẫu. Comment Spam: NB bỏ sót 8, KNN 22; Post Spam cả hai sai 8 nhưng NB FN=3, FP=5; KNN FN=6, FP=2. Post Sentiment chỉ có một positive Validation nên không suy diễn khả năng tổng quát. 50 low-signal comment: cả hai đúng 50/50 sentiment, nhưng role NB sai 21, KNN sai 9. Không đủ căn cứ loại bỏ toàn bộ low-signal. Chi tiết slice và điểm số nằm trong `ERROR_ANALYSIS.md`, `error_analysis.json`.

NB giải thích bằng phân rã log-odds giữa lớp chọn và runner-up, gồm prior + đóng góp feature + phần còn lại. KNN trả rank, distance, label và normalized vote share theo đúng pipeline đã fit; mẫu oversampling có thể lặp. `include_explanation=True` cho model A, không tiết lộ vocabulary/ID/text huấn luyện. Giải thích là evidence mô hình, không phải nguyên nhân thực tế. Registry xác minh checksum trước load; fallback được công bố rõ; score không calibration.

## 9. Kiến trúc Training Engine, Registry và Inference

```mermaid
flowchart TD
  A[Locked snapshot + task config] --> B[Split manifest / task CV]
  B --> C[Train or fold Train]
  C --> D[Fit sparse feature transformer]
  D --> E[Train-only balancing]
  E --> F[NB / KNN estimator fit]
  B --> G[Validation or CV holdout]
  D --> H[Transform only]
  G --> H
  F --> I[Predict and evaluate]
  H --> I
  I --> J[Immutable run metadata / trusted artifact]
  J --> K[Registry validation + provisional run]
  K --> L[Inference Core + explanation]
  L --> M[Backend and Frontend]
  X[Test locked until team freeze]
```

Shared engine gồm `ml/training/{data,features,imbalance,runner,config}.py`, metrics chung `ml/evaluation/metrics.py`. `ml/registry` aggregate run metadata từ mọi owner (36 pair slots), xác minh run ID, provenance, labels, score semantics, checksum, version và path; chỉ phục vụ lựa chọn đã được khai báo. `ml/inference` thực hiện post/comment/thread, compare hoặc best-per-task theo Validation; transform bằng fitted bundle/dictionary, không fit và không đọc dataset. Cung cấp interface Python cho B/C; hiện chưa xác nhận end-to-end backend/frontend hoặc toàn bộ artifacts B/C. Joblib tin cậy local, không nhận upload tùy ý.

## 10. Leakage prevention và bằng chứng

| Rủi ro | Biện pháp | Evidence |
| --- | --- | --- |
| Trùng nhóm | Grouped split; chung post/child và duplicate groups | 0 overlap, 0 reviewed-edge crossing |
| Fit trên held-out | Fit vocabulary/IDF/scaler trên Train hoặc fold Train; holdout transform only | feature_experiment_leakage.json |
| Imbalance | Weight/oversample sau fit feature; chỉ fold Train | tuning_leakage.json |
| Teencode | Seed độc lập trong CV; dictionary full-Train review cho Val | teencode_leakage.json |
| Context | Chỉ post text; comment task CV fold; không post labels | context_leakage.json |
| Selection leakage | CV selection trước outer Val; provisional dùng Val, không Test | combined_leakage.json |
| Artifact / provenance | Checksum + reload parity, safe path, version; null Test | inference_integration_audit.json |

| Audit | Status | Test giữ lại | Group overlap | Cross duplicate edge |
| --- | --- | --- | --- | --- |
| baseline | pass | 0 | 0 | 0 |
| tuning | pass | 0 | 0 | 0 |
| feature_experiment | pass | 0 | 0 | 0 |
| teencode | pass | 0 | 0 | 0 |
| context | pass | 0 | 0 | 0 |
| combined | pass | 0 | 0 | 0 |

Các audit ghi nhận raw không đổi, thống nhất split/CV hash, giữ 31 reviewed duplicate edges; 3 ngoại lệ normalized duplicate benign đã được ghi tài liệu. Không bảo đảm phát hiện mọi paraphrase. Từ điển: token count được kiểm tra lại trên Train, lịch sử quyết định thủ công không thể tái dựng hoàn toàn. Validation được dùng nhiều lần nên có nguy cơ optimism; chỉ Test sau freeze mới cung cấp kiểm tra độc lập.

Registry audit: 90 runs, 12/36 provisional pairs trên máy, 13 artifacts, 4171 predictions, 0 registry issues. Explainability: 26 mẫu Validation và 30 smoke predictions đã xác minh. Test evaluated=false.

## 11. Kết luận, giới hạn và công việc còn lại

NB có Macro F1 cao hơn KNN trên 5/6 task provisional; KNN vẫn có ưu thế ở Post Sentiment. Chọn dựa trên Macro F1 và per-class/error/chi phí, không xếp hạng thử nghiệm Test. Với Comment Role, nhầm vai trò cần nghiên cứu thêm; corpus nhỏ, imbalance, sự tương quan n-gram, context và low-signal là giới hạn. Bounded combined không đảm bảo optimum; LS02, manual semantic review và calibration chưa thực hiện. Tất cả kết luận chỉ phản ánh Validation snapshot.

**A08/G2–G3 chưa hoàn tất**: nhóm review và freeze 36 cấu hình/run IDs; sau đó mỗi owner đánh giá Test theo protocol đúng một lần, không điều chỉnh params theo Test. Registry final, backend/frontend smoke, benchmark API/UI và review nhóm vẫn cần hoàn thiện. A12 là báo cáo ML hiện tại, phần kết quả Test để trống đúng yêu cầu.

| Task | NB Test Macro F1 | KNN Test Macro F1 |
| --- | --- | --- |
| Post Topic | Chưa đánh giá | Chưa đánh giá |
| Post Sentiment | Chưa đánh giá | Chưa đánh giá |
| Post Spam | Chưa đánh giá | Chưa đánh giá |
| Comment Role | Chưa đánh giá | Chưa đánh giá |
| Comment Sentiment | Chưa đánh giá | Chưa đánh giá |
| Comment Spam | Chưa đánh giá | Chưa đánh giá |

## Phụ lục A. Per-class Precision / Recall / F1 và support (Validation)

### NB / Post Topic

| Label | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| academic_affairs | 80.00% | 86.49% | 83.12% | 37 |
| study | 80.85% | 86.36% | 83.52% | 44 |
| buying_selling | 80.00% | 88.89% | 84.21% | 27 |
| daily_life | 88.89% | 64.00% | 74.42% | 25 |
| events | 33.33% | 20.00% | 25.00% | 5 |
| other | 66.67% | 66.67% | 66.67% | 3 |

Confusion matrix (hàng true, cột predicted):

| True / Pred | academic_affairs | study | buying_selling | daily_life | events | other |
| --- | --- | --- | --- | --- | --- | --- |
| academic_affairs | 32 | 4 | 0 | 1 | 0 | 0 |
| study | 3 | 38 | 1 | 1 | 0 | 1 |
| buying_selling | 0 | 3 | 24 | 0 | 0 | 0 |
| daily_life | 3 | 1 | 3 | 16 | 2 | 0 |
| events | 2 | 1 | 1 | 0 | 1 | 0 |
| other | 0 | 0 | 1 | 0 | 0 | 2 |

### KNN / Post Topic

| Label | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| academic_affairs | 72.50% | 78.38% | 75.32% | 37 |
| study | 75.51% | 84.09% | 79.57% | 44 |
| buying_selling | 70.00% | 77.78% | 73.68% | 27 |
| daily_life | 86.67% | 52.00% | 65.00% | 25 |
| events | 33.33% | 20.00% | 25.00% | 5 |
| other | 50.00% | 66.67% | 57.14% | 3 |

Confusion matrix (hàng true, cột predicted):

| True / Pred | academic_affairs | study | buying_selling | daily_life | events | other |
| --- | --- | --- | --- | --- | --- | --- |
| academic_affairs | 29 | 3 | 3 | 1 | 0 | 1 |
| study | 5 | 37 | 0 | 1 | 0 | 1 |
| buying_selling | 1 | 5 | 21 | 0 | 0 | 0 |
| daily_life | 2 | 3 | 5 | 13 | 2 | 0 |
| events | 3 | 1 | 0 | 0 | 1 | 0 |
| other | 0 | 0 | 1 | 0 | 0 | 2 |

### NB / Post Sentiment

| Label | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| negative | 44.44% | 26.67% | 33.33% | 15 |
| neutral | 90.84% | 95.20% | 92.97% | 125 |
| positive | 0.00% | 0.00% | 0.00% | 1 |

Confusion matrix (hàng true, cột predicted):

| True / Pred | negative | neutral | positive |
| --- | --- | --- | --- |
| negative | 4 | 11 | 0 |
| neutral | 5 | 119 | 1 |
| positive | 0 | 1 | 0 |

### KNN / Post Sentiment

| Label | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| negative | 50.00% | 33.33% | 40.00% | 15 |
| neutral | 91.60% | 96.00% | 93.75% | 125 |
| positive | 0.00% | 0.00% | 0.00% | 1 |

Confusion matrix (hàng true, cột predicted):

| True / Pred | negative | neutral | positive |
| --- | --- | --- | --- |
| negative | 5 | 10 | 0 |
| neutral | 5 | 120 | 0 |
| positive | 0 | 1 | 0 |

### NB / Post Spam

| Label | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| 0 | 97.48% | 95.87% | 96.67% | 121 |
| 1 | 77.27% | 85.00% | 80.95% | 20 |

Confusion matrix (hàng true, cột predicted):

| True / Pred | 0 | 1 |
| --- | --- | --- |
| 0 | 116 | 5 |
| 1 | 3 | 17 |

### KNN / Post Spam

| Label | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| 0 | 95.20% | 98.35% | 96.75% | 121 |
| 1 | 87.50% | 70.00% | 77.78% | 20 |

Confusion matrix (hàng true, cột predicted):

| True / Pred | 0 | 1 |
| --- | --- | --- |
| 0 | 119 | 2 |
| 1 | 6 | 14 |

### NB / Comment Role

| Label | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| answer | 34.96% | 61.24% | 44.51% | 129 |
| follow_up_question | 48.00% | 24.00% | 32.00% | 50 |
| other_opinion | 68.37% | 51.04% | 58.45% | 288 |
| thank_you | 77.78% | 87.50% | 82.35% | 8 |

Confusion matrix (hàng true, cột predicted):

| True / Pred | answer | follow_up_question | other_opinion | thank_you |
| --- | --- | --- | --- | --- |
| answer | 79 | 6 | 43 | 1 |
| follow_up_question | 13 | 12 | 24 | 1 |
| other_opinion | 134 | 7 | 147 | 0 |
| thank_you | 0 | 0 | 1 | 7 |

### KNN / Comment Role

| Label | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| answer | 38.62% | 43.41% | 40.88% | 129 |
| follow_up_question | 45.83% | 22.00% | 29.73% | 50 |
| other_opinion | 65.65% | 67.01% | 66.32% | 288 |
| thank_you | 58.33% | 87.50% | 70.00% | 8 |

Confusion matrix (hàng true, cột predicted):

| True / Pred | answer | follow_up_question | other_opinion | thank_you |
| --- | --- | --- | --- | --- |
| answer | 56 | 4 | 67 | 2 |
| follow_up_question | 5 | 11 | 33 | 1 |
| other_opinion | 84 | 9 | 193 | 2 |
| thank_you | 0 | 0 | 1 | 7 |

### NB / Comment Sentiment

| Label | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| negative | 30.00% | 50.00% | 37.50% | 30 |
| neutral | 91.89% | 82.93% | 87.18% | 410 |
| positive | 32.73% | 51.43% | 40.00% | 35 |

Confusion matrix (hàng true, cột predicted):

| True / Pred | negative | neutral | positive |
| --- | --- | --- | --- |
| negative | 15 | 15 | 0 |
| neutral | 33 | 340 | 37 |
| positive | 2 | 15 | 18 |

### KNN / Comment Sentiment

| Label | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| negative | 66.67% | 13.33% | 22.22% | 30 |
| neutral | 88.14% | 96.10% | 91.95% | 410 |
| positive | 36.36% | 22.86% | 28.07% | 35 |

Confusion matrix (hàng true, cột predicted):

| True / Pred | negative | neutral | positive |
| --- | --- | --- | --- |
| negative | 4 | 26 | 0 |
| neutral | 2 | 394 | 14 |
| positive | 0 | 27 | 8 |

### NB / Comment Spam

| Label | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| 0 | 98.15% | 96.37% | 97.25% | 441 |
| 1 | 61.90% | 76.47% | 68.42% | 34 |

Confusion matrix (hàng true, cột predicted):

| True / Pred | 0 | 1 |
| --- | --- | --- |
| 0 | 425 | 16 |
| 1 | 8 | 26 |

### KNN / Comment Spam

| Label | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| 0 | 95.22% | 99.32% | 97.23% | 441 |
| 1 | 80.00% | 35.29% | 48.98% | 34 |

Confusion matrix (hàng true, cột predicted):

| True / Pred | 0 | 1 |
| --- | --- | --- |
| 0 | 438 | 3 |
| 1 | 22 | 12 |

## Phụ lục B. Tái tạo báo cáo và nguồn bằng chứng

Chạy tại root: `python -m ml.evaluation.report_a`. Chỉ đọc các báo cáo aggregate, config và checksum manifest; không đọc raw/processed records, predictions cấp cá nhân, model binary, không train, không mở Test. Các lệnh `python -m ml.training.baseline_a`, `tuning_a`, `feature_experiments_a`, `teencode_experiments_a`, `context_experiments_a`, `combined_experiments_a` (cùng namespace `ml.training`) là các bước tái lập thực nghiệm riêng, không được chạy khi chỉ muốn tái tạo báo cáo. QA: `python -m unittest discover -s tests -q`; audit: `python -m ml.inference.audit`; error analysis: `python -m ml.inference.error_analysis_a`. Các nguồn đầy đủ chứa trial/fold, per-class, run IDs và provenance:

| Nguồn | SHA-256 |
| --- | --- |
| [baseline_leakage.json](baseline_leakage.json) | `ce7e235edaca420edd085b8ffc769c6f6fef2e7f1cb3f2d1ed11ded016092105` |
| [baseline_summary.csv](baseline_summary.csv) | `b38cdfd0f53e2654ba5c81c135edfa8f2db98b1cd7640c5f40b0bc83e039acff` |
| [combined_leakage.json](combined_leakage.json) | `6c37494e2b42db36f0c58f0f22601145b4a40d1aa9da1c3c713ad829ab982159` |
| [combined_report.json](combined_report.json) | `43b0c20e3c5db64886e3274d681dafce1ac0c8365f0b4b88784e738165b01eff` |
| [combined_summary.csv](combined_summary.csv) | `3040311ab7a57b843a9e8198bfde875c8d79ff07747f01d1efc3787ea6c3f792` |
| [combined_trials.csv](combined_trials.csv) | `8a607deda857c4fd4a6c7d8a88945068930c0c7ffc6536a5bc1bc15850167a7a` |
| [context_leakage.json](context_leakage.json) | `c7b21dbc62486b6ae2c3d905717c2ef9c1cba17ceeccc13f07d42e44a5c5378b` |
| [context_summary.csv](context_summary.csv) | `cbd30f6e3d5e58a276423e7e85db54f8769bfaa11aa7e2340f917765f417d627` |
| [context_trials.csv](context_trials.csv) | `4e64ea87e5d624f8d07ac4d81716bf3e93122b3f54a620a6cf53ac9ca600c299` |
| [error_analysis.json](error_analysis.json) | `70d31da88effad4e7aea90fdcfb0cb2e9034afa5c6487f8266a349be3d35a908` |
| [feature_experiment_leakage.json](feature_experiment_leakage.json) | `8ce67d093178f894f39dad3403c903ada5474737617f6d9a7af6f98973c618e8` |
| [feature_summary.csv](feature_summary.csv) | `7a567eee8c8aa48e22985368381df09cfcb94e19c62b47d73f79c607e13eb06a` |
| [feature_trials.csv](feature_trials.csv) | `48f3d226890c04599a91240be1958b640e45b5f94385761be069437ed12c52dc` |
| [inference_integration_audit.json](inference_integration_audit.json) | `52d2285cb15ff0d98893d641ddf8c709ad58f540078ac5e8f5a7d62b86846f71` |
| [provisional_config_a.json](provisional_config_a.json) | `e6feceae00561703949a4abf5ec02cfff66f870a30791764b0c034ffbb507c93` |
| [teencode_leakage.json](teencode_leakage.json) | `ddfa33ae36eeb0a119a026ead063598ae525f1ffba53d779ec9eb793cff9f117` |
| [teencode_summary.csv](teencode_summary.csv) | `621dd8d3c8572829d69e6ce45cc52f9861ab64e7539721fe64fe6b8b34805053` |
| [teencode_trials.csv](teencode_trials.csv) | `7675dc0523e76fb487516350bf7394eeb674d4d1d8b95c0ab9a21acf9c537ae5` |
| [tuning_leakage.json](tuning_leakage.json) | `494bb57458d3f199c0dfbce0cb8aaefc2813071b00297b2a9d1777b1179545cf` |
| [tuning_report.json](tuning_report.json) | `8ed545e87dd75eb183ec49f8bb3b8f4123db2a4927ad079f5b7824a8762a69e6` |
| [tuning_summary.csv](tuning_summary.csv) | `8ee5cd4c82a07bd7bf91c3b7ba554ea6fe1f17b1d6e90fb1c8c978fbd9ac7f19` |
| [tuning_trials.csv](tuning_trials.csv) | `3b1e19d081cead5669990f9f7018e53966a1cdc6d2dcb4436f6e699ed9261a8f` |

Split SHA-256: `c735a38fdb6e253952cb38f5d7667f806e8df0f8b6462680ac72cc508e7c3a1b`

CV SHA-256: `4f5020a62be90ec9f4f4e2e72c95b9637741b910bba23bfdb8bdd4c40d708b17`

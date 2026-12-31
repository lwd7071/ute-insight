# Member B — Logistic Regression và Linear SVM trên V5 công khai

## 1. Phạm vi và quy tắc

12 cặp = 2 model × 6 nhiệm vụ. Dùng duy nhất release công khai V5: Train thật 1.241 post/5.624 comment, Validation thật 266 post/1.205 comment; pool synthetic 273 post/2.650 comment, sau giới hạn nhóm còn 272/1.088. Không mở, fit, tuning hoặc chấm tập Test. Không sửa dữ liệu, nhãn, split, fold hay cấu hình V1.

V5 có văn bản rút gọn, split/Validation khác V1–V3 và một phần Validation từng thuộc Train trong các phiên bản trước. Vì vậy không lấy chênh lệch V1→V5 để khẳng định hiệu quả bổ sung dữ liệu. So sánh trong báo cáo dùng cùng V5 công khai; kết quả của Đông trên V5 nội bộ không phải benchmark trực tiếp. Synthetic chỉ dùng phía fit, nguồn được kiểm soát theo manifest nhưng chưa phải dữ liệu thu thập thật.

- Release SHA-256: `917df52c056bf1be737dfb74b189a3f61a614ab57f1d98e983a000ae6f2c0fff`.
- Seed 42, 3 fold Train nhóm theo manifest, giới hạn 32 cấu hình/cặp.
- Mỗi fold fit vocabulary, IDF và scaler chỉ trên Train của fold. Context chỉ thêm text bài cha; không dùng nhãn cha, ID, split hoặc target làm đặc trưng.
- Chỉ seed teencode độc lập. Với tfidf_meta, trích metadata từ text V5 đã rút gọn; không khôi phục thông tin riêng tư đã bỏ.
- Mô hình LR dùng L2 và lbfgs, SVM dùng LinearSVC (l2/squared_hinge); class_weight tính trong fold fit. Xử lý sparse CSR.
- Synthetic dose 0/25/50/100% theo thứ tự công bố, giới hạn theo group, bỏ nhóm heldout. Riêng sentiment loại các synthetic không đủ điều kiện; không thay bằng mẫu tiếp theo. Validation chỉ dữ liệu thật.
- Môi trường thực tế: Python 3.11.9, sklearn 1.9.1, NumPy 2.4.6, SciPy 1.17.1, joblib 1.6.0. Phiên bản môi trường này được ghi rõ để tái lập, không mạo nhận khớp mọi dependency pin.

## 2. Quá trình huấn luyện

1. Đọc cấu hình V1 đã chọn, refit từ đầu trên V5. Không dùng lại trọng số hoặc vocabulary V1. Đây là đối chứng cấu hình cũ trên V5, không phải kết quả V1.
2. Grid C ∈ {0,01; 0,1; 1; 10}, class_weight none/balanced trên Word TF-IDF. Chọn theo grouped CV Macro F1.
3. Giữ tham số để so sánh BoW, Word TF-IDF, Char TF-IDF, Hybrid, Hybrid+Meta; TCN01/TCN02 Word TF-IDF cùng tham số (basic/teencode), so sánh teencode trên feature đã chọn.
4. Với comment, đối chứng thêm/bỏ ngữ cảnh bài cha với cùng tham số. Chọn ứng viên Train thật tốt nhất rồi thử các liều synthetic đã công bố.
5. Freeze đủ 12 lựa chọn dựa trên CV, lưu freeze.json trước mọi lượt outer Validation. Fallback không-context (nếu có) là đối chứng riêng, không thay ứng viên đã chọn. Sau đó fit lại và chấm các đối chứng/cấu hình đã khóa; không tuning lại từ điểm Validation.
6. Kiểm tra hội tụ, hệ số hữu hạn, nhóm không giao nhau; kiểm tra độc lập vocabulary/IDF/scaler và reload artifact so sánh tất cả dự đoán Validation.

**Thực chạy:** 216 cấu hình CV duy nhất × 3 = 648 fit, 36 lượt outer Validation duy nhất. Thời gian từ ghi kế hoạch đến xuất báo cáo tổng hợp: 11.69 phút.

## 3. Kết quả Macro F1

| Model | Task | V1 config refit V5 | V5 real CV | V5 real Val | V5 aug CV | V5 aug Val | Selected CV | Selected Val | Accuracy Val | Dose |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic_regression | post_topic | 48.76% | 52.79% | 52.49% | 54.19% | 50.34% | 54.19% | 50.34% | 65.79% | 50% |
| svm | post_topic | 48.27% | 53.51% | 48.27% | 54.76% | 50.34% | 54.76% | 50.34% | 67.29% | 100% |
| logistic_regression | post_sentiment | 38.82% | 50.85% | 41.55% | 50.61% | 46.47% | 50.85% | 41.55% | 71.43% | 0% |
| svm | post_sentiment | 40.37% | 50.48% | 40.37% | 47.84% | 41.31% | 50.48% | 40.37% | 76.32% | 0% |
| logistic_regression | post_spam | 87.41% | 82.88% | 90.64% | 83.39% | 88.92% | 83.39% | 88.92% | 93.61% | 25% |
| svm | post_spam | 85.58% | 84.68% | 88.85% | 84.57% | 87.72% | 84.68% | 88.85% | 94.36% | 0% |
| logistic_regression | comment_role | 71.81% | 67.46% | 68.91% | 65.77% | 67.23% | 67.46% | 68.91% | 67.22% | 0% |
| svm | comment_role | 71.91% | 69.26% | 70.73% | 68.96% | 71.12% | 69.26% | 70.73% | 69.71% | 0% |
| logistic_regression | comment_sentiment | 49.07% | 49.62% | 48.94% | 51.39% | 48.88% | 51.39% | 48.88% | 73.20% | 100% |
| svm | comment_sentiment | 45.00% | 49.78% | 45.41% | 51.13% | 48.60% | 51.13% | 48.60% | 77.84% | 100% |
| logistic_regression | comment_spam | 72.06% | 80.58% | 78.31% | 81.36% | 77.50% | 81.36% | 77.50% | 90.87% | 25% |
| svm | comment_spam | 71.33% | 80.67% | 79.28% | 81.91% | 77.51% | 81.91% | 77.51% | 90.71% | 100% |

Trung bình Macro F1 trên cùng Validation V5: cấu hình V1 refit **60.87%**, tuning Train thật **62.81%**, cấu hình được chọn theo CV **62.71%**. 8/12 cặp tăng so với V1 refit. Đối chứng thêm synthetic tăng Validation ở 5, giảm ở 7 và giữ nguyên ở 0 cặp. CV chọn synthetic ở 7/12 cặp.

Không thay đổi lựa chọn dựa vào Validation. Macro F1 là trung bình F1 từng lớp, cần xem cả support/recall, nhất là lớp positive của sentiment.

## 4. Cấu hình dự kiến (chưa freeze nhóm)

| Model | Task | C | Weight | Feature | Variant | Context | Synthetic % |
|---|---|---:|---|---|---|---|---:|
| logistic_regression | post_topic | 1.0 | balanced | tfidf_word | basic | False | 50 |
| svm | post_topic | 0.1 | balanced | tfidf_hybrid | teencode | False | 100 |
| logistic_regression | post_sentiment | 0.1 | balanced | tfidf_char | basic | False | 0 |
| svm | post_sentiment | 10.0 | none | bow | teencode | False | 0 |
| logistic_regression | post_spam | 10.0 | balanced | tfidf_meta | teencode | False | 25 |
| svm | post_spam | 1.0 | none | tfidf_meta | basic | False | 0 |
| logistic_regression | comment_role | 1.0 | balanced | tfidf_word | teencode | False | 0 |
| svm | comment_role | 0.01 | balanced | tfidf_hybrid | basic | False | 0 |
| logistic_regression | comment_sentiment | 1.0 | balanced | tfidf_word | basic | False | 100 |
| svm | comment_sentiment | 1.0 | balanced | tfidf_char | teencode | False | 100 |
| logistic_regression | comment_spam | 1.0 | balanced | tfidf_word | basic | True | 25 |
| svm | comment_spam | 0.1 | balanced | tfidf_word | basic | True | 100 |

## 5. Chi tiết lớp yếu và giới hạn

| Model | Task | Lớp positive support | Recall | F1 |
|---|---|---:|---:|---:|
| logistic_regression | post_sentiment | 6 | 0.00% | 0.00% |
| svm | post_sentiment | 6 | 0.00% | 0.00% |
| logistic_regression | comment_sentiment | 106 | 29.25% | 30.39% |
| svm | comment_sentiment | 106 | 22.64% | 27.91% |

Điểm LR là xác suất chưa hiệu chuẩn; điểm SVM là margin, không phải % confidence. Không sử dụng Test làm cơ sở tinh chỉnh. V5 có cohort từng được train ở phiên bản trước: cần đánh giá độc lập trên dữ liệu mới sau khi nhóm freeze. Không tuyên bố kết quả cuối hoặc tự thay phiên bản corpus/backend.

## 6. Tái lập và bàn giao

Chạy từ repository đã đồng bộ main V5:

```powershell
python -m ml.training.v5_logistic_svm_b
python -m ml.training.v5_report_b
```

Runner lưu checkpoint CV từng cặp. Nếu dừng giữa CV, dùng cùng kế hoạch và `--resume`. Không ghi đè report đã hoàn tất; chọn output/report mới cho thử nghiệm mới.

- [summary.csv](summary.csv): báo cáo so sánh cùng Validation V5.
- [cv_trials.csv](cv_trials.csv) và [cv_fold_metrics.csv](cv_fold_metrics.csv): toàn bộ cấu hình và điểm từng fold.
- [ablation.csv](ablation.csv): feature, TCN, context, synthetic đối chứng.
- [validation_per_class.csv](validation_per_class.csv), [validation_report.json](validation_report.json): class metrics, confusion matrices, độ trễ, kích thước/sha, kiểm chứng reload.
- [provisional_config_b_v5.json](provisional_config_b_v5.json): 12 cấu hình/run candidate, chưa phải team freeze.

Artifact .joblib, predictions và checkpoint chứa ID không được commit. Chỉ lưu local. Registry V1 giữ nguyên. Khi tích hợp V5 registry của nhóm, cần hỗ trợ metadata derived từ text công khai và lọc synthetic sentiment tương ứng; không nhập nhầm model V5 vào registry V1.

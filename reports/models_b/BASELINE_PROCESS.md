# B01–B03: Quá trình huấn luyện baseline của Nguyễn Minh Trí

## 1. Mục tiêu
Huấn luyện hai thuật toán phân loại Logistic Regression và Linear SVM trên sáu nhiệm vụ chung của UTE Insight. Mỗi thuật toán được train riêng cho từng nhiệm vụ, tổng cộng 12 model. Đây là baseline trước tuning, không phải kết quả cuối.

## 2. Dữ liệu và chia tập
Snapshot: `csv-77e7dc2e929b`, seed 42. Dùng manifest khóa chung của nhóm.

| Đối tượng | Train | Validation | Test khóa | Tổng |
|---|---:|---:|---:|---:|
| Post | 667 | 141 | 145 | 953 |
| Comment | 2300 | 475 | 459 | 3234 |
| Tổng | 2967 | 616 | 604 | 4187 |

Giữ nguyên nhóm post–comment, không chia lại dữ liệu. Các số lượng Test lấy từ kế hoạch manifest, không đánh giá hay dùng để chọn model.

## 3. Quá trình xử lý và huấn luyện
1. Đọc dữ liệu processed và kiểm tra hash, phiên bản, manifest thông qua LockedDataset.
2. Sử dụng text_basic (tiền xử lý cơ bản, đã che thông tin nhận diện theo pipeline chung), không teencode, không context.
3. Fit Word TF-IDF (unigram + bigram) chỉ trên Train; dùng cùng vocabulary và IDF để transform Validation. IDF dạng log((1+n)/(1+df))+1; vector TF-IDF được chuẩn hóa L2. Giữ CSR sparse, không thêm StandardScaler.
4. Với mỗi task, X là ma trận TF-IDF, y là nhãn tương ứng: topic/sentiment/is_spam cho post và comment_role/sentiment/is_spam cho comment.
5. Khởi tạo model từ config cố định, gọi fit trên Train. Dùng predict trên Validation để tính Accuracy, Precision, Recall, Macro F1, Weighted F1 và confusion matrix.
6. Lưu pipeline.joblib (transformer + estimator), metadata.json, metrics.json và predictions.csv vào thư mục artifact cục bộ. Không commit dữ liệu/predictions hoặc file model nhị phân.

## 4. Cấu hình ban đầu
| Thuật toán | C | Class weight | Max iterations | Phương pháp |
|---|---:|---|---:|---|
| Logistic Regression | 1 | None | 2000 | lbfgs, L2 |
| Linear SVM | 1 | None | 5000 | LinearSVC, L2 penalty, squared hinge |

LR học trọng số để giảm lỗi log-loss cùng điều khoản L2; bài toán đa lớp sử dụng xác suất dự đoán các lớp. SVM học ranh giới tuyến tính với margin và lỗi squared hinge; C kiểm soát đánh đổi giữa lỗi và độ lớn trọng số. LinearSVC cung cấp decision score, không phải xác suất hoặc danh sách support vectors.

## 5. Kết quả Validation trước tuning
| Model | Task | Accuracy | Macro F1 | Weighted F1 | Số vòng lặp tối đa |
|---|---|---:|---:|---:|---:|
| logistic_regression | post_topic | 0.7234 | 0.4623 | 0.6800 | 25 |
| logistic_regression | post_sentiment | 0.8865 | 0.3133 | 0.8332 | 19 |
| logistic_regression | post_spam | 0.8582 | 0.4618 | 0.7926 | 12 |
| logistic_regression | comment_role | 0.5916 | 0.5274 | 0.5718 | 35 |
| logistic_regression | comment_sentiment | 0.8695 | 0.3892 | 0.8197 | 30 |
| logistic_regression | comment_spam | 0.9389 | 0.6468 | 0.9220 | 17 |
| svm | post_topic | 0.7589 | 0.5943 | 0.7409 | 34 |
| svm | post_sentiment | 0.8865 | 0.3133 | 0.8332 | 31 |
| svm | post_spam | 0.9574 | 0.9045 | 0.9554 | 33 |
| svm | comment_role | 0.5811 | 0.6226 | 0.5843 | 45 |
| svm | comment_sentiment | 0.8779 | 0.4786 | 0.8412 | 43 |
| svm | comment_spam | 0.9368 | 0.6425 | 0.9205 | 47 |

**Phân tích:** Accuracy cao không đồng nghĩa các lớp đều được học tốt. Ví dụ Post Sentiment ở cả hai model đạt 88.65% Accuracy nhưng Macro F1 chỉ 31.33%; cả hai dự đoán mọi mẫu là neutral.

| Nhãn Post Sentiment | Support Train | Support Validation | Recall LR | Recall SVM |
|---|---:|---:|---:|---:|
| negative | 55 | 15 | 0.0000 | 0.0000 |
| neutral | 607 | 125 | 1.0000 | 1.0000 |
| positive | 5 | 1 | 0.0000 | 0.0000 |

Do đó Macro F1 và Recall lớp thiểu số là tiêu chí cần chú ý khi tuning. Không tăng hay giả định kết quả Test.

## 6. Kiểm chứng
- 16 unit test adapter pass, dùng dữ liệu synthetic sparse cho binary và multiclass.
- Cả 12 baseline hội tụ; đã độc lập refit vocabulary/IDF chỉ từ Train và tái tạo dự đoán Validation từ artifact; checksum và metrics khớp.
- Dự đoán thử qua FastAPI cho đủ 12 model-task đều trả status ok sau khi đăng ký lựa chọn baseline tạm thời local.

## 7. Tái lập và bàn giao
Chạy từ repo root: `python -m ml.training.baseline_b`. Kết quả gốc: `baseline_summary.csv`, `baseline_report.json` (bao gồm run ID, per-class metrics, confusion matrix, coefficient shape, intercept và số vòng lặp).
Artifact sinh cục bộ dưới `artifacts/models/<model_id>/<task_id>/<run_id>/`. Sau B04, báo cáo này vẫn lưu nguyên baseline để đối chứng. B05 chỉ thực hiện sau khi cả nhóm freeze.

# Owner B: Kết quả baseline LR và Linear SVM

Dataset: `csv-77e7dc2e929b`. Seed 42. TF-IDF word, text_basic, không teencode/context; chỉ fit Train và đánh giá Validation. Chưa tuning, chưa đánh giá Test.

| Thuật toán | Task | Train | Val | Accuracy | Macro F1 | Weighted F1 | Hội tụ |
|---|---|---:|---:|---:|---:|---:|---|
| logistic_regression | post_topic | 667 | 141 | 0.7234 | 0.4623 | 0.6800 | Có |
| logistic_regression | post_sentiment | 667 | 141 | 0.8865 | 0.3133 | 0.8332 | Có |
| logistic_regression | post_spam | 667 | 141 | 0.8582 | 0.4618 | 0.7926 | Có |
| logistic_regression | comment_role | 2300 | 475 | 0.5916 | 0.5274 | 0.5718 | Có |
| logistic_regression | comment_sentiment | 2300 | 475 | 0.8695 | 0.3892 | 0.8197 | Có |
| logistic_regression | comment_spam | 2300 | 475 | 0.9389 | 0.6468 | 0.9220 | Có |
| svm | post_topic | 667 | 141 | 0.7589 | 0.5943 | 0.7409 | Có |
| svm | post_sentiment | 667 | 141 | 0.8865 | 0.3133 | 0.8332 | Có |
| svm | post_spam | 667 | 141 | 0.9574 | 0.9045 | 0.9554 | Có |
| svm | comment_role | 2300 | 475 | 0.5811 | 0.6226 | 0.5843 | Có |
| svm | comment_sentiment | 2300 | 475 | 0.8779 | 0.4786 | 0.8412 | Có |
| svm | comment_spam | 2300 | 475 | 0.9368 | 0.6425 | 0.9205 | Có |

Xem baseline_report.json để biết confusion matrix, từng lớp, hệ số tổng hợp, run ID và kiểm tra pipeline. Artifacts/predictions chỉ lưu cục bộ, không commit. Các lớp ít mẫu cần thận trọng; không chọn model chỉ dựa vào Accuracy. Chưa phải kết quả báo cáo cuối.

Chạy lại từ root: `python -m ml.training.baseline_b`.

## Demo API local
`python -m ml.training.provisional_baseline_b` tạo `provisional_config_b.json` theo contract registry, lựa chọn tạm thời 12 baseline để demo. Không phải kết quả tuning hoặc freeze. Không ghi đè file lựa chọn đã có; B04/B05 sẽ thay thế sau review. Backend cần restart để đọc registry và artifact mới. Các máy khác cần tự train hoặc có bản artifact nội bộ được nhóm cho phép (không push file joblib lên GitHub).
# B04 — Tuning và Ablation của LR/SVM

Chỉ dùng Train 3-fold group CV để chọn cấu hình. Outer Validation chỉ đánh giá các cấu hình đã chọn; Test khóa.

162 cấu hình CV duy nhất (486 lần fit), 25 lượt Validation.
Tuning thử C 0.01/0.1/1/10 và class_weight none/balanced. Feature so sánh BoW, word TF-IDF, char TF-IDF, hybrid và hybrid+metadata. Teencode ON/OFF và context ON/OFF với comment, cố định các yếu tố đã chọn ở bước trước.

| Model | Task | C | Weight | Feature | Text | Context | F1 CV | F1 Val baseline | F1 Val tuned |
|---|---|---:|---|---|---|---|---:|---:|---:|
| logistic_regression | post_topic | 0.01 | balanced | tfidf_hybrid | basic | False | 0.6438 | 0.4623 | 0.6699 |
| svm | post_topic | 0.1 | balanced | tfidf_hybrid | teencode | False | 0.6379 | 0.5943 | 0.6746 |
| logistic_regression | post_sentiment | 0.01 | balanced | tfidf_hybrid | basic | False | 0.4280 | 0.3133 | 0.4081 |
| svm | post_sentiment | 10.0 | none | bow | teencode | False | 0.3816 | 0.3133 | 0.4528 |
| logistic_regression | post_spam | 10.0 | balanced | tfidf_word | basic | False | 0.8981 | 0.4618 | 0.9417 |
| svm | post_spam | 10.0 | none | tfidf_word | teencode | False | 0.9027 | 0.9045 | 0.8911 |
| logistic_regression | comment_role | 1.0 | balanced | tfidf_meta | basic | True | 0.6792 | 0.5274 | 0.6512 |
| svm | comment_role | 0.1 | balanced | tfidf_word | basic | True | 0.6677 | 0.6226 | 0.6529 |
| logistic_regression | comment_sentiment | 0.1 | balanced | tfidf_word | basic | False | 0.5390 | 0.3892 | 0.5010 |
| svm | comment_sentiment | 10.0 | balanced | tfidf_word | teencode | False | 0.5052 | 0.4786 | 0.5325 |
| logistic_regression | comment_spam | 10.0 | balanced | tfidf_word | teencode | False | 0.7655 | 0.6468 | 0.8458 |
| svm | comment_spam | 1.0 | balanced | tfidf_word | teencode | False | 0.7720 | 0.6425 | 0.8359 |

Kết quả tốt nhất trên CV không đảm bảo Validation tăng ở mọi task. Đặc biệt post_sentiment có ít mẫu positive; Macro F1 và recall từng lớp cần được xem cùng support.
Lựa chọn vẫn là provisional, không phải Test hoặc team freeze. Model context có fallback comment-only được chọn bằng CV.
Artifacts và dự đoán cá nhân chỉ ở máy local; báo cáo chứa aggregate metrics và run ID.

Chạy: python -m ml.training.tuning_b

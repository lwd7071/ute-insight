# B04 — TCN01/02 controlled Word TF-IDF audit

Preferred tasks in spec; identical tuned C/weight and context OFF, independent grouped Train CV and frozen outer Validation. Existing matching CV trials reused; missing trials only. No Test or provisional selection changes. Team agreement/review pending.

| Model | Task | Val F1 OFF | Val F1 ON | Delta |
|---|---|---:|---:|---:|
| logistic_regression | post_sentiment | 0.4081 | 0.4024 | -0.0057 |
| svm | post_sentiment | 0.3523 | 0.3488 | -0.0035 |
| logistic_regression | comment_role | 0.6560 | 0.6358 | -0.0202 |
| svm | comment_role | 0.6275 | 0.6228 | -0.0046 |

Full per-class metrics/deltas and teencode matched/unmatched subgroup sizes/metrics in TCN_WORD_AUDIT.json. Candidate errors are examples for manual normalization review, not proven causal errors.

### Ví dụ lỗi đã kiểm tra (Validation)
- P0382 (LR post_sentiment): “ko” → “không”, OFF neutral đúng, ON negative sai. Mapping hợp lý; thay biểu diễn khiến mô hình đổi nhãn, không chứng minh từ điển sai.
- C1821 (LR và SVM comment_role): “rep” → “trả lời”, OFF other_opinion đúng, ON answer sai; từ “trả lời” không tự đồng nghĩa với một bình luận thực sự trả lời câu hỏi.
- C0015 (SVM comment_role): “Mn” → “mọi người”, “đc k” → “được không”, OFF answer đúng, ON follow_up_question sai; cần reviewer đọc context hoàn chỉnh để kết luận lỗi do normalize sai nghĩa hay do mô hình.
Không có bằng chứng kết luận ba mapping trên sai ngữ nghĩa; báo cáo phân biệt lỗi dự đoán sau chuẩn hóa với lỗi từ điển được xác nhận.

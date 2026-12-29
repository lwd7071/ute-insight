# B04 – Chi tiết quy trình tuning và ablation của Nguyễn Minh Trí

## 1. Tuning siêu tham số
Các giá trị C: 0.01, 0.1, 1, 10; class_weight: none/balanced. Mỗi cặp model–task có 8 cấu hình, mỗi cấu hình fit trong 3 fold thuộc Train. C kiểm soát mức regularization; class_weight=balanced làm tăng trọng số lớp ít mẫu dựa trên nhãn Train. Chọn bằng Macro F1 trung bình 3 fold, ưu tiên độ lệch chuẩn nhỏ hơn nếu bằng nhau; cấu hình không hội tụ bị loại.

| Model | Task | C chọn | Class weight | CV baseline | CV tuning |
|---|---|---:|---|---:|---:|
| logistic_regression | post_topic | 0.01 | balanced | 0.4426 | 0.6403 |
| svm | post_topic | 0.1 | balanced | 0.5263 | 0.6077 |
| logistic_regression | post_sentiment | 0.01 | balanced | 0.3176 | 0.4186 |
| svm | post_sentiment | 10.0 | none | 0.3174 | 0.3618 |
| logistic_regression | post_spam | 10.0 | balanced | 0.4643 | 0.8981 |
| svm | post_spam | 10.0 | none | 0.8382 | 0.9017 |
| logistic_regression | comment_role | 1.0 | balanced | 0.5078 | 0.6616 |
| svm | comment_role | 0.1 | balanced | 0.6393 | 0.6600 |
| logistic_regression | comment_sentiment | 0.1 | balanced | 0.4312 | 0.5390 |
| svm | comment_sentiment | 10.0 | balanced | 0.4827 | 0.5036 |
| logistic_regression | comment_spam | 10.0 | balanced | 0.5013 | 0.7600 |
| svm | comment_spam | 1.0 | balanced | 0.6801 | 0.7677 |

## 2. Ablation đặc trưng
Giữ nguyên C và class_weight đã chọn từ tuning; so sánh 5 bộ đặc trưng với cùng fold, không context, text_basic. Word TF-IDF, Char TF-IDF, Word+Char, Word+Char+Meta (metadata allowlist, MaxAbsScaler fit trên Train) và BoW.

| Model | Task | BoW | Word | Char | Hybrid | Hybrid+Meta | Feature chọn |
|---|---|---:|---:|---:|---:|---:|---|
| logistic_regression | post_topic | 0.5099 | 0.6403 | 0.6343 | 0.6438 | 0.3709 | tfidf_hybrid |
| svm | post_topic | 0.6168 | 0.6077 | 0.6170 | 0.6280 | 0.5948 | tfidf_hybrid |
| logistic_regression | post_sentiment | 0.4270 | 0.4186 | 0.4268 | 0.4280 | 0.4053 | tfidf_hybrid |
| svm | post_sentiment | 0.3778 | 0.3618 | 0.3520 | 0.3618 | 0.3618 | bow |
| logistic_regression | post_spam | 0.8587 | 0.8981 | 0.8966 | 0.8914 | 0.8745 | tfidf_word |
| svm | post_spam | 0.8510 | 0.9017 | 0.8847 | 0.8976 | 0.8534 | tfidf_word |
| logistic_regression | comment_role | 0.6373 | 0.6616 | 0.6563 | 0.6616 | 0.6646 | tfidf_meta |
| svm | comment_role | 0.6417 | 0.6600 | 0.6480 | 0.6564 | 0.6548 | tfidf_word |
| logistic_regression | comment_sentiment | 0.5157 | 0.5390 | 0.4835 | 0.5210 | 0.5216 | tfidf_word |
| svm | comment_sentiment | 0.4969 | 0.5036 | 0.4826 | 0.5011 | 0.5007 | tfidf_word |
| logistic_regression | comment_spam | 0.7362 | 0.7600 | 0.7381 | 0.7597 | 0.7495 | tfidf_word |
| svm | comment_spam | 0.7260 | 0.7677 | 0.7350 | 0.7471 | 0.7380 | tfidf_word |

## 3. Ablation teencode và context
Teencode: giữ nguyên feature winner và thông số tuning, so sánh text_basic với text_clean qua dictionary seed-only trong CV. Context: chỉ cho comment, giữ nguyên cấu hình trước đó, so sánh dùng riêng comment với thêm text bài viết cha; không dùng nhãn của bài cha.

| Model | Task | TCN off | TCN on | Context off | Context on |
|---|---|---:|---:|---:|---:|
| logistic_regression | post_topic | 0.6438 | 0.6406 | — | — |
| svm | post_topic | 0.6280 | 0.6379 | — | — |
| logistic_regression | post_sentiment | 0.4280 | 0.4186 | — | — |
| svm | post_sentiment | 0.3778 | 0.3816 | — | — |
| logistic_regression | post_spam | 0.8981 | 0.8926 | — | — |
| svm | post_spam | 0.9017 | 0.9027 | — | — |
| logistic_regression | comment_role | 0.6646 | 0.6635 | 0.6646 | 0.6792 |
| svm | comment_role | 0.6600 | 0.6560 | 0.6600 | 0.6677 |
| logistic_regression | comment_sentiment | 0.5390 | 0.5390 | 0.5390 | 0.4679 |
| svm | comment_sentiment | 0.5036 | 0.5052 | 0.5052 | 0.4811 |
| logistic_regression | comment_spam | 0.7600 | 0.7655 | 0.7655 | 0.7267 |
| svm | comment_spam | 0.7677 | 0.7720 | 0.7720 | 0.7184 |

## 4. Đánh giá Validation sau chọn cấu hình
Đã lưu 12 lựa chọn bằng CV trước khi đánh giá outer Validation. 162 cấu hình CV duy nhất, 486 lượt fit trong CV, 25 lần fit/đánh giá Validation cho các cấu hình chọn trước. Ngân sách tối đa thực tế 14 cấu hình/cặp, không vượt giới hạn 32.
Macro F1 bình quân (trung bình đơn giản 12 cặp) từ 0.5297 lên 0.6715; 11/12 cặp cải thiện. SVM Post Spam giảm nhẹ ở outer Validation dù CV tốt hơn, nên giữ nguyên lựa chọn CV và báo cáo trung thực, không sửa tham số dựa trên Validation rồi gọi đó là kết quả kiểm tra cuối.
Post Sentiment vẫn khó do số mẫu positive rất thấp. Với Comment Role, cả LR và SVM chọn context, nên registry có fallback không context để chạy khi người dùng chỉ nhập bình luận.

## 5. Kiểm tra và tái lập
- 21/21 unit test B pass; kiểm tra grid, thứ tự chọn, tính hợp lệ của tham số và score.
- Mỗi feature/fold được audit vocabulary, IDF, scaler và matrix refit từ đúng Train fold; không giao post/group giữa fit và holdout.
- Registry đã nhận đủ 12 provisional configs. API thử dự đoán post/comment (có và không có context): cả 18 dòng thành công; hai model comment role dùng context khi có, dùng fallback khi không có.
- Test chưa được đánh giá. `provisional_config_b.json` chỉ là lựa chọn tạm, không phải freeze; chờ G2 của cả nhóm.

Kết quả chi tiết: tuning_ablation_trials.csv, tuning_ablation_summary.csv, tuning_ablation_report.json, cv_selected_configs.json. Báo cáo baseline lần đầu: BASELINE_PROCESS.md, baseline_summary.csv, baseline_report.json. Model binaries/predictions cục bộ trong artifacts/.

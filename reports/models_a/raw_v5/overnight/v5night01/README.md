# V5 · Kiểm tra các hướng cải thiện NB/KNN

Lượt này ưu tiên Post Sentiment, Comment Sentiment, Post Topic và Comment Role. Post Spam và Comment Spam dùng lại các mô hình đã chốt trong V5 vì cả bốn cặp đã vượt 70% Macro F1 trên Validation. SHA-256 mô hình và ID tập chấm được đối chiếu với manifest.

Train gồm 1.241 post và 5.624 comment thật. Validation cố định gồm 266 post và 1.205 comment thật. Trong đó, 125 post và 730 comment từng thuộc Train ở các lượt trước V5, nên điểm Validation mang tính thăm dò. Test được giữ ngoài quy trình.

## Quy trình

1. So khớp baseline tốt nhất đã chốt bằng CV với các ứng viên mới trên ba fold Train V5 theo nhóm. Mỗi fold chỉ chấm mẫu thật.
2. Thử tăng trọng số đặc trưng bằng chênh lệch tần suất theo lớp, đối chiếu từ/ký tự có dấu và bỏ dấu, thêm dấu hiệu phủ định và emoji cho sentiment, thêm dấu hiệu câu hỏi/câu trả lời/cảm ơn cho Comment Role. Các nhánh có ngữ cảnh dùng chữ bài cha hoặc độ trùng từ giữa bài và comment.
3. Thử NB phân cấp theo sentiment, nhóm chủ đề hoặc nhóm comment role. Với KNN, thử cân bằng lớp, trọng số theo độ gần và giới hạn láng giềng theo nhóm. Các liều synthetic dùng nhóm nguồn đủ điều kiện, chỉ được đưa vào fit.
4. Thử hiệu chỉnh điểm lớp trên dự đoán ngoài fold trong phần Train của từng fold ngoài. Ứng viên dẫn đầu chỉ thay incumbent nếu Macro F1 tăng trên cả fold V5 và ba fold xác nhận theo nhóm khác. Fold xác nhận vẫn thuộc cùng Train, nên đây là kiểm tra độ ổn định khi đổi cách chia nhóm.
5. Sau khi khóa cấu hình, fit lại và chấm các challenger được chọn. Kết quả của cấu hình giữ lại được lấy từ lượt chấm V5 tương ứng và xác minh hash trên cùng tập ID.

## Kết quả

Thử 764 cấu hình trong khoảng 8 phút 28 giây với một luồng tính toán. Giữ lại sáu mô hình của lượt focus trước và bốn mô hình spam V5. Hai mô hình Comment Role vượt kiểm tra CV và được fit lại trên 5.624 comment thật.

| Nhiệm vụ | Model | Nguồn | CV Macro F1 | SD CV | Validation Macro F1 | Validation Accuracy |
|---|---|---|---:|---:|---:|---:|
| Post Sentiment | NB | V5 Focus | 72,35% | 5,76 | 49,96% | 86,09% |
| Post Sentiment | KNN | V5 Focus | 65,92% | 5,47 | 49,37% | 87,59% |
| Comment Sentiment | NB | V5 Focus | 62,87% | 1,93 | 62,90% | 82,99% |
| Comment Sentiment | KNN | V5 Focus | 59,49% | 3,09 | 60,60% | 83,90% |
| Post Topic | NB | V5 Focus | 67,85% | 1,22 | 63,35% | 73,31% |
| Post Topic | KNN | V5 Focus | 67,10% | 1,26 | 54,97% | 69,92% |
| Comment Role | NB | Lượt này | 73,98% | 1,13 | **75,31%** | 73,36% |
| Comment Role | KNN | Lượt này | 72,15% | 0,82 | **73,64%** | 70,46% |
| Post Spam | NB | V5 | 91,99% | 0,52 | 95,92% | 97,74% |
| Post Spam | KNN | V5 | 92,08% | 0,35 | 92,58% | 95,86% |
| Comment Spam | NB | V5 | 82,78% | 3,98 | 80,09% | 92,78% |
| Comment Spam | KNN | V5 | 83,17% | 3,93 | 78,07% | 93,11% |

### Comment Role

| Model | CV V5 → mới | CV xác nhận V5 → mới | Validation Macro F1 V5 → mới | Validation Accuracy V5 → mới |
|---|---:|---:|---:|---:|
| NB | 73,59% → 73,98% | 73,29% → 73,91% | 73,86% → **75,31%** | 73,53% → 73,36% |
| KNN | 71,12% → 72,15% | 70,91% → 71,65% | 71,08% → **73,64%** | 70,87% → 70,46% |

NB dùng Multinomial alpha 0,06, từ 1–2, cue hành vi giao tiếp và mô hình phân cấp. Nhánh phân cấp tách nhóm câu hỏi/câu trả lời khỏi nhóm ý kiến/cảm ơn, sau đó phân loại chi tiết và hiệu chỉnh điểm trên inner CV. KNN dùng từ 1–2, ký tự 3–5, chữ bài cha, trọng số đặc trưng học trong fold và bảy láng giềng thuộc các nhóm khác nhau. Cả hai dùng liều synthetic bằng 0.

Macro F1 tăng trong khi accuracy giảm nhẹ. Với KNN, F1 của follow_up_question tăng từ 59,90% lên 67,49% và thank_you tăng từ 83,87% lên 90,32%. Với NB, lớp thank_you tăng từ 81,36% lên 88,52%. Hai mô hình vẫn có nhược điểm ở lớp answer.

### Mục tiêu 70%

6/12 cặp đạt 70% Macro F1 trên Validation. Sáu cặp sentiment và topic còn thiếu. Những cấu hình mới tốt nhất ở ba tác vụ này đều thấp hơn incumbent trên CV gốc.

| Nhiệm vụ | CV NB · incumbent → tốt nhất lượt mới | CV KNN · incumbent → tốt nhất lượt mới |
|---|---:|---:|
| Post Sentiment | 72,35% → 68,93% | 65,92% → 63,83% |
| Comment Sentiment | 62,87% → 61,40% | 59,49% → 58,54% |
| Post Topic | 67,85% → 66,73% | 67,10% → 62,15% |

Post Sentiment có 25 post positive thật thuộc 25 nhóm trong Train và sáu post positive trong Validation. Cả hai mô hình giữ lại bắt đúng 0/6. Với F1 lớp positive bằng 0, Macro F1 ba lớp tối đa là 66,67%. Dữ liệu có giá trị nhất để kiểm tra hướng tiếp theo là post positive thật đã rà nhãn từ nhiều nhóm độc lập, gồm cả lời khen, vui mừng và biết ơn trong ngữ cảnh khác nhau. Một tập đánh giá mới có vài chục nhóm positive độc lập sẽ cho ước lượng recall ổn định hơn sáu ca hiện tại.

## Tệp kết quả

- [CV, Validation, độ lệch chuẩn và số dòng fit của 12 mô hình](validation_comparison.csv)
- [Precision, recall, F1, support và TP/FP/FN từng lớp](validation_per_class.csv)
- [Cấu hình và điểm từng fold cho 764 lượt thử](cv_trials.csv)
- [Manifest kết quả nội bộ và SHA-256](experiment.json)

Đã kiểm tra 12 artifact theo SHA-256 và ID Validation. Hai artifact mới được tải lại để xác minh dự đoán khớp. Bốn unit test của lượt này, năm test focus và sáu test adapter NB/KNN đều đạt. Các artifact và checkpoint cá nhân nằm trong workspace nội bộ.

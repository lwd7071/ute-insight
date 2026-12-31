# V5 · Huấn luyện lại Post Sentiment, Comment Sentiment và Post Topic

Lượt này tập trung vào sáu cặp nhiệm vụ × NB/KNN của Member A. Baseline V5 được fit lại trên snapshot cố định và đối chiếu với ma trận nhầm lẫn, thứ tự ID fit và thứ tự ID chấm của lượt V5 đã lưu.

- **Train thật:** 1.241 post và 5.624 comment. Giữ nguyên ba fold V5 theo nhóm. Vocabulary, IDF, chi-square và SVD được fit riêng từ phần fit của mỗi fold.
- **Validation thật:** 266 post và 1.205 comment. Có 125 post và 730 comment từng thuộc Train ở lượt trước V5. Điểm trên cohort này mang tính thăm dò.
- **Synthetic:** 273 post và 2.650 comment trong pool fit-only. Khi thử, giới hạn một post hoặc bốn comment mỗi nhóm, chặn các nhóm đang ở phần chấm và lọc cờ eligibility cho sentiment. Liều rare chỉ gồm các lớp có support Train thật dưới một nửa lớp lớn nhất. Phần chấm đều dùng dữ liệu thật.

Lượt đầu sàng lọc Multinomial, Complement, Bernoulli NB và phương án sentiment phân cấp. KNN thử cosine/Euclidean, số láng giềng, trọng số phiếu, cân bằng lớp và giới hạn một láng giềng mỗi nhóm. Hai họ cùng thử tổ hợp n-gram từ/ký tự, cue tiếng Việt, chuẩn hóa teencode seed-only, chi-square và các liều synthetic. SVD dành cho KNN. Lượt hai bổ sung tokenizer V5 giữ dấu câu và emoji cho sentiment, cùng các biến thể trọng số quanh NB V5. Các lượt dùng văn bản của chính mẫu.

Ứng viên được xếp bằng Macro F1 trung bình trên ba fold Train, sau đó ưu tiên baseline V5, liều synthetic thấp hơn và SD thấp hơn khi hòa. Chốt cấu hình và SHA-256 trước khi fit lại trên toàn Train để chấm Validation. Điểm CV dùng để chọn cấu hình, nên có thể lạc quan sau nhiều lượt thử. Test không được đọc văn bản hoặc nhãn và không được chấm.

## Cấu hình được chốt bằng CV

| Nhiệm vụ | Model | Cấu hình | Synthetic khi fit cuối |
|---|---|---|---:|
| Post Sentiment | NB | Multinomial, alpha 0,10, TF-IDF từ 1–2, tokenizer/cue V5, cân bằng lớp 0,90 và trọng số nhóm 0,50 | 0 |
| Post Sentiment | KNN | TF-IDF từ 1–3, chuẩn hóa seed-only, cue sentiment, cosine 11 láng giềng khác nhóm, trọng số phiếu theo khoảng cách và lớp | 0 |
| Comment Sentiment | NB | Complement, alpha 0,70, từ 1–2 và ký tự 2–5, cue sentiment, trọng số synthetic 0,45 | 544 |
| Comment Sentiment | KNN | TF-IDF từ 1–2, tokenizer/cue V5, cosine 15 láng giềng, phiếu nghịch đảo khoảng cách có đệm và cân bằng lớp | 0 |
| Post Topic | NB | Complement, alpha 0,15, từ 1–2 và cue chủ đề, cân bằng lớp, liều rare 100% | 132 |
| Post Topic | KNN | Từ 1–2 và ký tự 3–5, cue chủ đề, cosine 25 láng giềng khác nhóm, trọng số synthetic 0,45 | 136 |

3.130 ID cấu hình sau khi gộp hai lượt. Mọi cấu hình chung có kết quả theo fold khớp giữa hai lượt. Thử nghiệm CV dùng một luồng tính toán, khoảng 19 phút cho hai lượt tìm kiếm.

## Kết quả chung

Mỗi ô so sánh baseline được chọn trong V5 với cấu hình mới được chọn bằng CV. Đơn vị là % cho điểm và điểm phần trăm cho độ lệch chuẩn (SD).

| Nhiệm vụ | Model | CV Macro F1 | SD CV | Validation Macro F1 | Validation Accuracy |
|---|---|---:|---:|---:|---:|
| Post Sentiment | NB | 69,95 → 72,35 | 4,34 → 5,76 | 48,11 → **49,96** | 83,08 → 86,09 |
| Post Sentiment | KNN | 58,33 → 65,92 | 5,51 → 5,47 | 36,02 → **49,37** | 74,81 → 87,59 |
| Comment Sentiment | NB | 60,36 → 62,87 | 1,83 → 1,93 | 61,21 → **62,90** | 80,66 → 82,99 |
| Comment Sentiment | KNN | 55,72 → 59,49 | 1,78 → 3,09 | 56,58 → **60,60** | 83,40 → 83,90 |
| Post Topic | NB | 66,94 → 67,85 | 1,13 → 1,22 | 59,49 → **63,35** | 72,18 → 73,31 |
| Post Topic | KNN | 61,88 → 67,10 | 0,55 → 1,26 | 58,07 → **54,97** | 71,05 → 69,92 |

Năm cặp tăng Macro F1 trên Validation. KNN Post Sentiment tăng nhiều nhất (+13,35 điểm phần trăm), với số post negative nhận đúng tăng từ 8 lên 15 trên 32 ca. KNN Post Topic tăng trên cả ba fold CV rồi giảm 3,10 điểm phần trăm trên Validation. Lớp events giảm từ 3/9 xuống 1/9 ca đúng. NB Post Topic tăng trên hai trong ba fold và nhận đúng thêm hai ca events lẫn hai ca other trên Validation. Diễn biến này cho thấy mức tăng CV của KNN Post Topic chưa chuyển sang cohort Validation.

### Lớp positive trong sentiment

| Nhiệm vụ | Model | Support | TP / FP / FN · V5 → mới |
|---|---|---:|---:|
| Post Sentiment | NB | 6 | 0 / 6 / 6 → 0 / 5 / 6 |
| Post Sentiment | KNN | 6 | 0 / 9 / 6 → 0 / 5 / 6 |
| Comment Sentiment | NB | 106 | 50 / 43 / 56 → 47 / 49 / 59 |
| Comment Sentiment | KNN | 106 | 35 / 27 / 71 → 49 / 36 / 57 |

Trong CV, KNN mới có ít nhất một láng giềng positive với độ tương tự cosine dương ở 18/25 post positive, tăng từ 14/25. Trên Validation vẫn bỏ sót cả sáu post positive. KNN Comment Sentiment nhận đúng thêm 14 comment positive, còn NB Comment Sentiment chủ yếu cải thiện lớp negative và neutral. Train có 25 post positive thuộc 25 nhóm, mỗi fold chấm 8–9 ca. Cue biểu thức tích cực xuất hiện ở 6/25 post positive và 202/1.067 post neutral trong Train.

## Đối chiếu và tái lập

- [So sánh CV, Validation và số dòng fit](validation_comparison.csv), gồm baseline V5 được chọn và baseline V5 chỉ dùng Train thật.
- [Precision, recall, F1, support và TP/FP/FN trên Validation](validation_per_class.csv) và [chỉ số từng lớp theo fold CV](cv_per_class.csv).
- [Coverage láng giềng theo lớp và fold](cv_knn_neighbor_coverage.csv) và [chẩn đoán Train của baseline](train_diagnosis.json).
- [Toàn bộ cấu hình CV sau khi gộp hai lượt](cv_trials_combined.csv) và [manifest kết quả, checksum cùng đường dẫn sáu mô hình](experiment.json).

Đã xác minh checksum đầu vào, cấu hình đóng băng, ID cohort và toàn bộ sáu artifact. Dự đoán của mỗi artifact sau khi tải lại khớp toàn bộ Validation. Các mô hình là artifact thử nghiệm nội bộ và nhận danh sách văn bản qua `predict`. Năm unit test của lượt này và sáu unit test của adapter NB/KNN đều đạt.

# UTE Insight V6 · NB và KNN

Phiên chạy `1a2a9b056bd74156b28c102bb922f09b`, snapshot `v6-bc07ac9143f6`.

Đã rà đủ 11.425 dòng thật theo ngữ cảnh bài cha. Có 1.070 dòng đổi ít nhất một trường, 414 trường hợp giữ nguyên và gắn cờ mơ hồ, 2 đề xuất trùng giá trị gốc. Giữ nguyên các nhóm và split V5. Trong 1.617 dòng ngoài split có 10 post mới được giữ riêng làm ứng viên, chưa đưa vào Train.

Train gồm 1.241 post và 5.624 comment thật. Validation giữ đúng 266 post và 1.205 comment. Đối chiếu đủ ID và khóa bài cha, 0 mẫu Validation bị loại khỏi đánh giá. Các trường ngoài nhãn và eligibility của bản tiền xử lý khớp V5, gồm văn bản, tính năng định lượng, mốc thời gian và vị trí split. Test đã được rà ngữ nghĩa độc lập sau khi đóng băng quyết định Train. Phiên tiền xử lý và huấn luyện chỉ truy cập payload Train và Validation.

## So sánh Validation

Số trong bảng tính theo %, trừ số dòng đổi nhãn. V5 cũ và V5 trên nhãn V6 dùng đúng cùng dự đoán đã lưu của đối chứng real-only V5 `d65062d57ec840fa9b680afe866a60e1`. Chênh lệch giữa hai cột này đến từ đổi nhãn. Cột V6 chốt dùng cấu hình và liều đã chọn trên macro F1 của ba fold Train theo nhóm. Chênh lệch giữa V5 và V6 trên nhãn mới phản ánh tổng hợp các thay đổi Train, eligibility, tuning và augmentation.

| Nhiệm vụ | Model | V5 cũ F1 | V5 trên nhãn V6 F1 | V6 thật F1 | V6 + synthetic F1 | V6 chốt F1 | CV chốt F1 | Accuracy | Macro P | Macro R | Đổi nhãn Val |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Post Topic | NB | 59.87 | 61.33 | 62.10 | 62.86 | 62.86 | 70.20 | 77.07 | 66.46 | 61.01 | 15 |
| Post Topic | KNN | 55.36 | 55.83 | 63.78 | 67.28 | 67.28 | 63.87 | 77.44 | 69.54 | 65.88 | 15 |
| Post Sentiment | NB | 48.11 | 48.03 | 49.78 | 52.14 | 49.78 | 66.37 | 84.59 | 49.56 | 50.04 | 1 |
| Post Sentiment | KNN | 36.02 | 40.25 | 35.08 | 36.97 | 35.08 | 53.95 | 73.68 | 35.29 | 35.04 | 1 |
| Post Spam | NB | 95.92 | 95.28 | 95.28 | 95.28 | 95.28 | 91.99 | 97.37 | 95.69 | 94.88 | 1 |
| Post Spam | KNN | 92.58 | 93.31 | 93.31 | 91.83 | 93.31 | 92.08 | 96.24 | 93.31 | 93.31 | 1 |
| Comment Role | NB | 74.55 | 75.47 | 74.18 | 74.22 | 74.22 | 74.65 | 73.20 | 74.48 | 74.12 | 26 |
| Comment Role | KNN | 71.29 | 72.09 | 71.70 | 71.10 | 71.10 | 71.84 | 69.79 | 70.48 | 71.97 | 26 |
| Comment Sentiment | NB | 61.21 | 58.50 | 54.66 | 59.14 | 59.14 | 55.73 | 80.50 | 60.05 | 58.31 | 29 |
| Comment Sentiment | KNN | 56.58 | 52.52 | 52.17 | 52.15 | 52.15 | 49.13 | 78.59 | 55.36 | 50.11 | 29 |
| Comment Spam | NB | 80.71 | 81.03 | 81.03 | 80.41 | 80.41 | 82.78 | 92.95 | 79.86 | 80.98 | 2 |
| Comment Spam | KNN | 77.93 | 77.73 | 77.73 | 78.41 | 78.41 | 83.17 | 93.28 | 83.13 | 75.12 | 2 |

## Lớp Positive

| Nhiệm vụ | Model | Support Validation | V5 trên nhãn V6 TP / FP / FN | V6 chốt TP / FP / FN |
|---|---|---:|---:|---:|
| Post Sentiment | NB | 7 | 0 / 6 / 7 | 0 / 10 / 7 |
| Post Sentiment | KNN | 7 | 1 / 8 / 6 | 0 / 12 / 7 |
| Comment Sentiment | NB | 104 | 41 / 52 / 63 | 37 / 58 / 67 |
| Comment Sentiment | KNN | 104 | 27 / 35 / 77 | 33 / 46 / 71 |

So với V5 trên cùng nhãn V6, 5 cặp tăng, 5 giảm và 2 ngang. Post Topic KNN tăng 11,45 điểm phần trăm. Hai model Post Sentiment đều bỏ sót cả 7 Positive Validation. Với Comment Sentiment NB, synthetic đưa Macro F1 từ 54,66% lên 59,14% cùng cấu hình, nhưng Positive đúng giảm từ 41 dự đoán đúng của V5 xuống 37.

## Quy trình và kiểm tra

- `sentiment_eligible` chỉ áp dụng cho Sentiment ở phía fit trước vectorizer. Train thật dùng 1.021 post (26 Positive) và 4.316 comment (420 Positive) cho hai nhiệm vụ Sentiment. CV held-out và Validation chấm đủ mẫu thật của split.
- Tuning 84 lượt cấu hình hoặc liều. Với từng cấu hình thắng real-only, đối chứng ba liều synthetic trên pool V5 giới hạn 1 post hoặc 4 comment mỗi nhóm. Synthetic ở phía fit, số mẫu trong CV held-out và Validation bằng 0. MuseAI từng đối chiếu văn bản held-out để lọc trùng ở bước tạo pool V5.
- EDA và các phép giảm chiều fit trên Train thật. SVD 50 giữ 15,71% phương sai từ TF-IDF post và 12,15% từ TF-IDF comment. Mô hình dùng các đặc trưng được fit riêng trong từng fold, không dùng PCA/SVD của EDA.
- Xác minh 27 digest đầu vào, 18 fold, 24 model bundle, dự đoán replay và khóa payload Test khi nạp dữ liệu. Có 28 kiểm thử cũ chạy đạt. 3 kiểm thử tích hợp cũ phụ thuộc hai file raw Sheet1 V1 đang thiếu trong checkout hiện tại.
- Phiên chạy lưu local và không đổi model registry. Test không được dùng để fit, tuning hay chấm điểm.

[Kết quả CSV](validation_comparison.csv) · [Chỉ số từng lớp](validation_per_class.csv) · [CV và liều](cv_comparison.csv)

Bản công khai gồm các bảng tổng hợp. Dữ liệu V6, dự đoán từng mẫu và model bundle được lưu nội bộ. Điểm trong báo cáo sử dụng bản V6 nội bộ.

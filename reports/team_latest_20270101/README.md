# UTE Insight: kết quả Validation mới nhất của ba thành viên

Ngày 01/01/2027. Bảng ghi đúng kết quả của các pipeline đang dùng thử trên máy demo, không phải số đo Test. **Các cột A và B/C sử dụng hai phiên bản dữ liệu khác nhau**. Không dùng bảng này để kết luận thuật toán nào tốt nhất trên cùng bộ kiểm định.

- A: NB/KNN, bản V6 nhãn ngữ cảnh `v6-bc07ac9143f6`. Post Sentiment là hiệu chỉnh mới nhất (NB 52,18%, KNN 43,42%); các task khác lấy cấu hình đã chọn V6.
- B: LR/SVM, C: DT/RF. Dùng các pipeline Public V5 đã công bố trên main, được kiểm tra checksum bởi ModelRegistry.
- Test không dùng để fit, chọn cấu hình hay chấm điểm trong báo cáo. Accuracy và Macro F1 tính trên Validation của từng run. Các giá trị macro trong CSV là số thập phân 0–1. CV Post Sentiment V6 mới là trung bình hai sơ đồ grouped CV, các task khác là số CV lưu từ run.

## Macro F1 (%)

| Task | NB (V6) | KNN (V6) | LR (V5) | SVM (V5) | DT (V5) | RF (V5) |
|---|---:|---:|---:|---:|---:|---:|
| post_topic | 62.86 | 67.28 | 50.34 | 50.34 | 39.19 | 45.96 |
| post_sentiment | 52.18 | 43.42 | 41.55 | 40.37 | 35.75 | 48.53 |
| post_spam | 95.28 | 93.31 | 88.92 | 88.85 | 76.90 | 86.66 |
| comment_role | 74.22 | 71.10 | 68.91 | 70.73 | 61.71 | 68.92 |
| comment_sentiment | 59.14 | 52.15 | 48.88 | 48.53 | 45.00 | 48.58 |
| comment_spam | 80.41 | 78.41 | 77.50 | 77.51 | 66.22 | 78.67 |

## Accuracy (%)

| Task | NB (V6) | KNN (V6) | LR (V5) | SVM (V5) | DT (V5) | RF (V5) |
|---|---:|---:|---:|---:|---:|---:|
| post_topic | 77.07 | 77.44 | 65.79 | 67.29 | 54.51 | 62.41 |
| post_sentiment | 87.22 | 85.34 | 71.43 | 76.32 | 82.33 | 82.33 |
| post_spam | 97.37 | 96.24 | 93.61 | 94.36 | 87.59 | 91.73 |
| comment_role | 73.20 | 69.79 | 67.22 | 69.71 | 63.24 | 68.05 |
| comment_sentiment | 80.50 | 78.59 | 73.20 | 77.76 | 81.49 | 73.36 |
| comment_spam | 92.95 | 93.28 | 90.87 | 90.71 | 87.88 | 92.86 |

## Nguồn và phạm vi

- [A: kết quả V6](https://github.com/lwd7071/ute-insight/commit/e6436e039796b7683c4bc521ba878aac6784648f)
- [A: Post Sentiment tuning](https://github.com/lwd7071/ute-insight/commit/915ef3b22664c3c100b2c95ff464c19ba79eb9de)
- [B/C: 24 pipeline chính và 4 fallback](https://github.com/lwd7071/ute-insight/commit/db57d41)
- [CSV với 36 dòng, phiên bản, chỉ số và run ID](latest_validation_metrics.csv).
- Demo local: 18/18 dự đoán post và 18/18 dự đoán comment có ngữ cảnh thành công với ví dụ mới. Đây là smoke test chức năng, không phải đánh giá độ chính xác. Các pipeline V6 riêng tư không được đưa vào repo công khai.

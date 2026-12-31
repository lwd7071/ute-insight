# V5 · Thử nghiệm kết hợp NB và KNN

So sánh bộ kết hợp thử nghiệm với NB và KNN đã chốt của V5 Focus cho ba tác vụ dưới 70% Macro F1 Validation. Hai mô hình chính giữ nguyên.

Với từng fold ngoài của Train V5, hai mô hình cơ sở tạo vector xác suất trên ba fold trong theo nhóm. Logistic regression có regularization học từ log xác suất ngoài fold của hai mô hình, với trọng số lớp theo support của Train trong. Sau đó fit lại hai mô hình cơ sở trên phần fit của fold ngoài và chấm bộ kết hợp trên phần giữ lại thật. Synthetic của mô hình cơ sở vẫn chỉ nằm ở phía fit và vẫn qua giới hạn nhóm.

| Nhiệm vụ | CV NB | CV KNN | CV bộ kết hợp | SD bộ kết hợp |
|---|---:|---:|---:|---:|
| Post Sentiment | 72,35% | 65,92% | 62,38% | 3,37 |
| Comment Sentiment | 62,87% | 59,49% | 61,17% | 2,31 |
| Post Topic | 67,85% | 67,10% | 66,24% | 0,30 |

Không tác vụ nào vượt mô hình đơn tốt nhất trên CV gốc. Theo điều kiện đặt trước, cả ba dừng tại bước này, trước CV xác nhận và trước Validation. Test nằm ngoài quy trình. Kết quả chưa cho thấy bộ kết hợp bù được lỗi một cách ổn định trên ba tác vụ này.

- [So sánh Macro F1 trên Train CV](cv_comparison.csv)
- [Cấu hình, số dòng fit, dấu kiểm fold trong/ngoài và checksum](experiment.json)

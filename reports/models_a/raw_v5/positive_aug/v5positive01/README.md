# V5 · Bổ sung synthetic Positive cho Post Sentiment

Giữ nguyên 1.241 post Train thật và 266 post Validation thật. Train có 25 post Positive thật và Validation có 6. Cả 135 post Positive trong pool synthetic V5 có cờ eligibility và thuộc 135 nhóm khác nhau. Sau khi so trùng văn bản đã chuẩn hóa, kiểm tra xung đột nhãn, chặn nhóm giữ lại và giới hạn một mẫu mỗi nhóm, pool fit cuối vẫn có 135 mẫu. Dùng lại nguồn synthetic V5 và không tạo thêm mẫu.

Pool đã tiền xử lý lưu cục bộ ở `artifacts/raw_v5/positive_aug/v5positive01/processed_positive_fit_pool.csv`. Mỗi dòng giữ cờ synthetic, nhãn Positive, nguồn và vị trí train-only. Dedup với dữ liệu thật chỉ dùng văn bản phần fit của fold. Phần chấm CV và Validation có 0 synthetic.

## Đối chứng liều

Fit mới 95 cấu hình trên ba fold nhóm V5. Thử các trọng số synthetic 0,25/0,55/1,00, cân bằng lớp và tham số NB/KNN. Với ứng viên nổi bật ở các nhánh có và không có synthetic, thử thêm hiệu chỉnh một độ lệch điểm Positive từ inner group CV. Chốt cấu hình và SHA-256 trước khi chấm Validation. Số mẫu dưới đây là số fit thực tế trong mỗi fold CV gốc.

| Liều trên pool 135 | Synthetic Positive fit | NB Macro F1 CV tốt nhất | KNN Macro F1 CV tốt nhất |
|---|---:|---:|---:|
| 0% | 0 | 72,35% | 66,48% |
| 25% | 34 | 71,15% | 66,38% |
| 50% | 68 | 69,64% | 66,75% |
| 75% | 101 | 69,50% | 64,74% |
| 100% | 135 | 69,53% | 64,38% |

## Fit cuối và kết quả

Hai baseline Focus02 được huấn luyện lại và cho ma trận nhầm lẫn khớp ở cả ba fold CV và Validation. Hai ứng viên Positive-only được chọn bằng CV. Chỉ thay baseline khi ứng viên thắng trên cả CV gốc và ba fold xác nhận theo nhóm chia khác trên cùng Train.

| Model | Nhánh | Positive thật + synthetic khi fit cuối | Macro F1 CV gốc | Macro F1 CV xác nhận | Macro F1 Validation | Accuracy Validation |
|---|---|---:|---:|---:|---:|---:|
| NB | Focus02 | 25 + 0 | 72,35% | 67,34% | 49,96% | 86,09% |
| NB | 25%, trọng số 0,25 | 25 + 34 | 71,15% | 67,87% | 50,03% | 86,09% |
| KNN | Focus02 | 25 + 0 | 65,92% | 62,58% | 49,37% | 87,59% |
| KNN | 50%, trọng số 0,25 | 25 + 68 | 66,75% | 58,74% | 47,54% | 87,59% |

NB dùng Multinomial alpha 0,10, cách biểu diễn và cân bằng lớp của Focus02. KNN liều 50% dùng cosine, bảy láng giềng khác nhóm, phiếu theo khoảng cách và số mũ cân bằng lớp 0,30. Không ứng viên nào thắng cả hai bộ fold. KNN có tăng 0,83 điểm trên CV gốc nhưng giảm 3,84 điểm trên CV xác nhận. Hai cấu hình Focus02 được giữ lại trước khi chấm Validation.

| Model | Positive TP/FP/FN · Focus02 → tăng cường | Positive precision / recall / F1 sau tăng cường |
|---|---|---:|
| NB | 0 / 5 / 6 → 0 / 6 / 6 | 0% / 0% / 0% |
| KNN | 0 / 5 / 6 → 0 / 5 / 6 | 0% / 0% / 0% |

Với sáu ca Positive và một phần Validation từng thuộc Train ở lượt trước V5, các điểm Validation mang tính thăm dò. Tăng số lượng synthetic Positive theo cách này chưa cải thiện recall trên post thật. Test nằm ngoài quy trình.

## Tệp đối chiếu

- [CV từng cấu hình và số mẫu fit](cv_trials.csv)
- [So sánh toàn bộ nhánh chấm Validation](validation_comparison.csv)
- [Precision, recall, F1 và TP/FP/FN theo lớp](validation_per_class.csv)
- [Manifest, audit pool, fold và checksum](experiment.json)

Cả bốn artifact được tải lại và dự đoán khớp toàn bộ Validation. Public V5 cung cấp cùng phép lọc và lấy liều trên văn bản rút gọn qua `--positive-percent`, vì vậy điểm Public V5 được báo riêng.

# UTE Insight V6 · 36 cặp đã chốt

**36/36 cặp vượt 60% Macro F1 trên Validation gốc**. Trung bình không trọng số là 73,39%. Điểm thấp nhất là 60,69% của Decision Tree phân loại chủ đề bài viết. Các điểm này thuộc bộ V6 nội bộ. Lệnh `python run_local.py` mặc định vẫn sử dụng registry V5 công khai.

## Macro F1 trên cùng Validation (%)

| Nhiệm vụ | Naive Bayes | KNN | Logistic Regression | SVM | Decision Tree | Random Forest |
|---|---:|---:|---:|---:|---:|---:|
| Post Sentiment | 61,75 | 62,00 | 67,18 | 63,03 | 61,74 | 70,02 |
| Comment Sentiment | 63,68 | 67,07 | 62,13 | 61,11 | 66,30 | 63,86 |
| Post Topic | 62,86 | 67,28 | 68,28 | 70,72 | 60,69 | 69,03 |
| Comment Role | 74,22 | 71,10 | 76,88 | 75,84 | 68,62 | 72,91 |
| Post Spam | 95,28 | 93,31 | 96,69 | 94,55 | 83,71 | 95,99 |
| Comment Spam | 80,41 | 78,41 | 81,05 | 81,38 | 73,98 | 79,00 |

So sánh dùng 266 bài viết và 1.205 bình luận thật, gồm cả dòng không đủ điều kiện học cảm xúc. Chỉ có 7 bài Positive. Đã xem Validation nhiều lần trong quá trình phát triển nên đây là kết quả hồi cứu. Test vẫn khóa. Nguồn tạo dữ liệu tổng hợp từng đối chiếu văn bản toàn kho để lọc trùng. Cần một đợt thu thập độc lập để xác nhận khả năng tổng quát hóa.

- [Điểm và khoảng bootstrap theo nhóm](retained.csv), [support, TP, FP, FN và F1 từng lớp](retained_classes.csv), [ma trận nhầm lẫn](retained_confusion.csv). Dùng ngưỡng nghiêm ngặt trên số chưa làm tròn. Có 21/36 cận dưới 95% vượt 60%. [Lần lượt bỏ một nhóm](leave_one_group_out.csv) cho thấy 31/36 cặp vẫn vượt 60% ở mọi lần bỏ.
- [Cấu hình phục vụ, điểm CV và số dòng fit](live.csv) ghi riêng dữ liệu thật, tổng hợp và số lượt lặp thêm. Các mô hình dùng chung Validation nhưng có thể khác tập học, đặc trưng và quy trình CV. Riêng Post Sentiment, KNN và SVM dùng oversampling sau khi chia lại nhóm Train. Bốn mô hình còn lại giữ các cấu hình riêng. Không dùng Random Forest để hỗ trợ các mô hình khác.
- [So sánh cặp](paired.csv) và [72 lượt đối chứng](experiments.csv) dùng chung cấu hình giữa hai nhánh trong từng cặp. Trong 34 cặp ngoài KNN và SVM Post Sentiment, lặp mẫu cải thiện 14, làm giảm 19 và giữ nguyên 1. Không thay mô hình theo kết quả đối chứng.
- Với mã nhóm lịch sử, phát lại khớp 26.478/26.478 dự đoán. Khi người dùng nhập văn bản mới, hệ thống băm văn bản để chọn nhóm cho các đặc trưng phụ thuộc nhóm. [Phát lại bài viết với cách này](web_posts.csv) thay đổi 8/4.788 dự đoán. Macro F1 Post Sentiment của LR, DT và RF lần lượt thành 63,48%, 62,48% và 69,28%. Bảng trên giữ cách tính lịch sử.

## Đối chứng riêng cho Comment Sentiment

| Thuật toán | CV cũ | CV ứng viên | Validation cũ | Validation ứng viên |
|---|---:|---:|---:|---:|
| LR | 51,49 ± 1,93 | 63,36 ± 2,18 | 62,13 | 70,18 |
| SVM | 54,30 ± 3,93 | 61,84 ± 2,27 | 61,11 | 68,34 |

Các số là % Macro F1. [CV trung bình và độ lệch chuẩn](repeat_summary.csv) lấy từ 4 lần chia 3 fold theo 484 cụm cha và trùng lặp của 4.259 bình luận Train, seed 20270121–20270124. Ba fold tham chiếu được kiểm tra riêng. Tổng cộng 120 lần fit với 2 thuật toán và 4 cấu hình. Chỉ fit trên bình luận đủ điều kiện cảm xúc. Chỉ chấm dòng thật của fold giữ lại.

LR mới không lặp và SVM mới có lặp đều [thắng 12/12 fold](repeat_contrasts.csv) so với công thức cũ. Độ lệch chuẩn giảm với SVM, tăng nhẹ với LR. [Validation ứng viên](repeat_validation.csv) chỉ để đối chiếu. Bộ đã chốt vẫn giữ cả hai phiên bản cũ.

[Hướng dẫn bật worker V6 nội bộ và kiểm tra API](INFERENCE.md)

## Kiểm tra và phạm vi tái lập

Từ thư mục gốc, dùng Python 3.12 và cài `requirements-data.txt` cùng `backend/requirements.txt`. Lệnh sau xác minh các phép tính từ ma trận nhầm lẫn và kiểm tra điều kiện chia nhóm mà không cần dữ liệu riêng.

```powershell
python -m pytest -q tests/test_v6os36.py tests/test_v6_aggregates.py
```

Mã nguồn đi kèm hỗ trợ đọc bộ tham số đã huấn luyện và chạy lại thí nghiệm đối chứng. GitHub không chứa dữ liệu riêng, mô hình V6, mã nhóm từng dòng, dự đoán từng dòng hoặc bộ nhớ đệm encoder. Chỉ với bản công khai thì chưa thể tái tạo mô hình đã chốt. Không thay dữ liệu bằng V5 để tuyên bố tái lập V6.

Bộ đã chốt có SHA-256 `94e63928687d39f0bf1286f1eb3075ee60f69a3ec37d343c5913f5d779624f37`. Trong môi trường nội bộ độc lập cần có kho Train/Validation đã xác minh, manifest nhóm, các tệp lựa chọn và dự đoán gốc, vector đã đóng băng cùng các báo cáo lịch sử tương ứng dưới `artifacts/` và `reports/`. Giữ kiểm tra assert của Python. Các bước sau chỉ dành cho người có đủ đầu vào tin cậy, ở bản sao nội bộ mới và không ghi đè bộ cũ.

```powershell
python -m ml.training.v6os36_run select
python -m ml.training.v6os36_run predict
python -m ml.training.v6os36_run replay
python -m ml.training.v6_comment_repeat fit
python -m ml.training.v6_comment_report
python -m ml.training.v6_stability
```

Bước select bao gồm fit và yêu cầu thư mục đầu ra mới. Kết quả riêng nằm trong `artifacts/v6_paired_refit/`. Bản mã rút gọn kiểm tra dấu vân tay của dữ liệu lịch sử và ghi hash riêng cho lần chạy mới. Các hash mã nguồn trong báo cáo cũ thuộc phiên bản thí nghiệm gốc. Không tải các đầu ra riêng lên GitHub.

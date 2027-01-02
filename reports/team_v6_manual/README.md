# V6: đối chiếu tự cài đặt và thư viện

Đây là thực nghiệm kiểm soát dành cho đối chiếu cách cài đặt thuật toán theo cấu trúc BTVN các buổi 7, 8, 9, 11, 12 và 13 (bản thủ công và bản sklearn). Không thay thế 36 mô hình đã tinh chỉnh trong `reports/team_v6_retained`. Không lựa chọn mô hình trên Test.

## Giao thức

- Dữ liệu thật V6 cố định theo nhóm bài gốc: Train 1.241 post, 5.624 comment, Validation 266 post, 1.205 comment. Đọc và kiểm SHA256 của đúng bốn CSV thuộc Train/Validation. Không mở Test, không thêm synthetic, không chuyển nhóm.
- Sentiment chỉ fit 1.021 post và 4.316 comment đủ tín hiệu, nhưng chấm toàn bộ Validation 266 và 1.205 mẫu. Các nhiệm vụ khác dùng toàn bộ Train tương ứng.
- Chung hai bản: `text_clean`, không sử dụng nhãn bài cha hay ngữ cảnh bài cha. TF-IDF từ vựng word 1–2 gram 2.500 đặc trưng tối đa, char 3–5 gram 2.500 tối đa, min_df=2, sublinear TF, L2. Ghép hai khối và L2 lần nữa. Riêng DT/RF dùng chung 256 đặc trưng có chi-square cao nhất, chỉ fit bộ chọn trên Train.
- Siêu tham số cố định seed 42, không tìm cấu hình tốt nhất trên Validation. sklearn chỉ dùng để dựng đặc trưng, tính chỉ số và fit/predict bản thư viện. Bản thủ công trong `ml/training/manual_classifiers.py` không gọi bất kỳ sklearn estimator nào.
- Các nhãn được mã hóa số theo thứ tự alphabet trong fit/predict rồi giải mã lại; bảng luôn dùng nhãn gốc.
- Macro Precision/Recall/F1 tính trên tất cả lớp với zero_division=0. Accuracy bằng tỷ lệ đúng. Ma trận hàng thực tế, cột dự đoán. Thời gian đo theo đồng hồ thực, chỉ fit/predict classifier (không tính thời gian dựng đặc trưng), cùng máy và cùng chạy đơn tiến trình. KNN/RF bản thư viện dùng n_jobs=1.

## Cài đặt

| Thuật toán | Bản thủ công | Bản thư viện, cấu hình chung |
|---|---|---|
| NB | Đếm hiện diện và vắng mặt, làm trơn Laplace, tính hậu nghiệm log | BernoulliNB, alpha=1, prior đều, binarize=0. Biến thể này theo BTVN buổi 9, khác ví dụ Multinomial NB chạy tay. |
| KNN | L2, khoảng cách cosine, sắp xếp ổn định, chọn k gần nhất và bỏ phiếu theo nghịch đảo khoảng cách | KNeighborsClassifier, k=7, cosine, distance. Nếu có khoảng cách gần 0, bản thủ công chỉ bỏ phiếu các điểm đó. |
| LR | Tự viết logistic/softmax, cross-entropy, L2 và gradient, tối ưu L-BFGS bằng SciPy | LogisticRegression, C=4, balanced, solver lbfgs, max_iter=300, tol=1e-7; binary logistic/multiclass softmax. |
| SVM | Tự viết one-vs-rest, squared hinge, L2 và gradient, tối ưu L-BFGS bằng SciPy | LinearSVC, tuyến tính, squared_hinge, C=1, dual=False, max_iter=300, tol=1e-7; dùng trọng số từng mẫu giống bản thủ công trong mọi OvR head. Khác SVM dual trong BTVN, phù hợp vector văn bản nhiều chiều. |
| DT | Tự duyệt ngưỡng giữa các giá trị liên tiếp đã sắp xếp, giảm Gini, đệ quy, xác suất lớp tại lá | DecisionTreeClassifier, Gini, depth=12, min_leaf=3, balanced, seed=42. |
| RF | Tự lấy mẫu bootstrap, cây Gini, sqrt đặc trưng mỗi nút, trung bình xác suất lá | RandomForestClassifier, 20 cây, depth=12, min_leaf=3, balanced, max_features=sqrt, bootstrap, seed=42. |

LR/SVM dùng thư viện tối ưu số tổng quát SciPy, nhưng hàm mục tiêu, gradient và quyết định phân lớp do nhóm tự viết. Không gọi hàm học máy làm sẵn trong nhánh thủ công. TF-IDF, phép chọn chi-square, đọc dữ liệu và các chỉ số là phần dùng chung, không phải thuật toán phân lớp thủ công.

## Kết quả

File `results.json` chứa 72 bản ghi (6 nhiệm vụ × 6 thuật toán × 2 cách cài đặt) có chỉ số, ma trận nhầm lẫn, chỉ số từng lớp, cấu hình, thời gian và tỷ lệ trùng nhãn từng cặp. `results.csv` là bản gọn thuận tiện xử lý bảng.

| Trung bình trên 36 cặp nhiệm vụ/thuật toán | Thủ công | Thư viện |
|---|---:|---:|
| Macro F1 | 62,92% | 62,72% |
| Accuracy | 78,87% | 78,24% |
| Tổng thời gian fit classifier | 38,99 s | 8,15 s |
| Tổng thời gian predict classifier | 2,14 s | 0,76 s |

NB, LR và SVM cho nhãn giống hệt nhau ở cả sáu nhiệm vụ. Cả sáu LR và 18 SVM OvR head thủ công hội tụ trước giới hạn 300 bước. KNN trùng nhãn trung bình 98,02% theo sáu nhiệm vụ: 143 dự đoán khác nhau đều có khoảng cách láng giềng thứ 7 và 8 bằng nhau, trong đó 140 vector rỗng. Không quy chênh lệch đó cho chất lượng học tốt hơn. DT trùng 99,03%, RF trùng 90,38%: thứ tự giải hòa, bộ sinh số ngẫu nhiên và cách lấy mẫu bootstrap khác nhau. RF thủ công biểu diễn mẫu bootstrap bằng các dòng lặp; sklearn biểu diễn số lần được chọn bằng trọng số trên hàng gốc, dẫn tới cách đếm mẫu tối thiểu ở lá có thể khác nhau.

Bản thư viện có ưu thế thời gian ở cây và rừng do xử lý được tối ưu ở cấp thấp. Không dùng trung bình này để kết luận thứ hạng thống kê hay so sánh thắng thua với bộ 36 mô hình đã tinh chỉnh: đây là một cấu hình đối chứng riêng, không thêm augmentation hoặc encoder ngữ nghĩa.

## Chạy lại

Trong checkout chứa code này, cần nguồn V6 riêng đã xác minh (checkpoint `artifacts/raw_v6/1a2a9b056bd74156b28c102bb922f09b`, và báo cáo verification cùng ID).

```powershell
python -m ml.training.manual_benchmark --source-root D:\ML\mlproject
python -m pytest tests/test_manual_classifiers.py tests/test_manual_results.py -q
```

Có thể thêm `--model-dir` trỏ vào thư mục lưu artifact riêng để lưu hai nhánh đã fit. Không commit artifact đó: KNN mang theo vector các mẫu Train. Bộ nạp local sử dụng `word`, `char`, `selector`, `model` và `labels`: normalize(hstack(word.transform(text_clean), char.transform(text_clean))), nếu có selector thì transform rồi chuyển dense float32, gọi model.predict và giải mã bằng labels. Chỉ có bảng tổng hợp an toàn được đưa vào báo cáo/web.

## Chọn cách cài đặt khi demo

Playground và Smart Search có ba lựa chọn: `optimized` (mặc định, roster tối ưu), `library` và `manual` (hai nhánh đối chứng cố định). API nhận `implementation` trong request `POST /api/v1/v5/predict`, `POST /api/v1/v5/model-search`, và query của `GET /api/v1/v5/models`. Kết quả luôn ghi nhánh đang chạy và run ID riêng. Không sử dụng mô hình tối ưu thay thế khi nhánh đối chứng thiếu artifact. Bản đối chứng comment-only nên không yêu cầu nội dung post cha. Điểm lớp là xác suất chưa hiệu chuẩn từ NB/KNN/LR/DT/RF hoặc margin từ SVM, không phải độ chính xác.

Smart Search dùng cùng ứng viên TF-IDF của V6 Train/Validation và cùng công thức rerank cho cả ba nhánh. Mỗi thuật toán thực sự dùng bộ phân lớp Topic của nhánh hiện tại để tạo hồ sơ điểm lớp cho truy vấn và bài cha ứng viên; hồ sơ được min-max theo từng văn bản, chỉ có ý nghĩa ưu tiên tương đối. Nhãn vàng đã lưu để lọc/hiển thị và tạo độ tương hợp topic như trước, không đưa nhãn vàng vào hàm dự đoán. Không đọc Test.

Máy demo V6 đã cấu hình phải có 72 file private `<task>/<model>/<manual|library>/pipeline.joblib`. Backend lấy từ thư mục `UTE_V6_MANUAL_ROOT` tuyệt đối do quản trị máy chỉ định, mặc định `artifacts/v6_manual` dưới `UTE_V6_SOURCE_ROOT`. Không đổi launcher V6 tối ưu. Ví dụ trên máy có sẵn bundle riêng:

```powershell
$env:UTE_V6_MANUAL_ROOT = 'D:\ML\mlproject\artifacts\v6_manual'
# Giữ nguyên UTE_V6_SOURCE_ROOT và UTE_V6_WORKER_URL của demo V6.
```

Mô hình sẽ chỉ được giải tuần tự sau kiểm SHA256 theo `artifact_checksums.json`, manifest liên kết đúng báo cáo và dictionary tiền xử lý. File aggregate và các checksum được lưu Git, còn file mô hình chứa vector Train ở máy được phép, không nằm Git. Máy chưa có private paired archive vẫn xem được bảng Evaluation, nhưng trạng thái dự đoán/tìm kiếm của hai nhánh sẽ là unavailable; khả năng suy luận tối ưu hiện tại giữ nguyên. Không dùng ZIP roster tối ưu để giả định có đủ 72 artifact đối chứng. Trình chạy mặc định public V5 cũng không phép ghép mô hình V6 với corpus V5.

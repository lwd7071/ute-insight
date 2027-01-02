# Chạy V6 nội bộ trên máy đã có bộ mô hình

Bản công khai dùng `python run_local.py` với cả hai biến `UTE_V6_*` bên dưới để trống. Phiên bản này có sẵn 24 cặp V5 của B và C. Nếu thiếu 12 cặp NB/KNN, launcher sẽ huấn luyện các baseline demo V5 trên máy. Chạy trực tiếp API sẽ chỉ nạp các cặp đã có. Mã kiểm tra chấp nhận đúng hai hash của bộ đọc V5 trước và sau khi thêm nhánh V6 cho các tệp B/C cũ. Các bước đọc Train, Validation và ba fold của V5 giữ nguyên.

Để dùng V6, mở ba cửa sổ PowerShell tại gốc mã nguồn, trong môi trường Python 3.12 có các gói từ `requirements-data.txt` và `backend/requirements.txt`. Chỉ dùng tệp từ kho nội bộ tin cậy. Joblib có thể thực thi mã khi nạp.

## Điều kiện

- Worker cần ONNX Runtime 1.32.0, PyTorch 2.9.1 CPU, Transformers 4.57.6, Tokenizers 0.22.2 và các phụ thuộc tương thích. Không cần tải encoder từ mạng.
- Thư mục gốc kho riêng phải có `artifacts/v6os36/retained.json`, đủ 39 tệp joblib được liệt kê, các cấu hình theo `SEALS` trong [bộ nạp](../../ml/inference/v6_release_check.py) và các tệp encoder theo `PINS` trong [mã tạo đặc trưng](../../ml/inference/v6_live_features.py). Mã kiểm tra SHA-256 trước khi dùng. Không chạy Python với tùy chọn bỏ assert.
- Smart Search cần đúng bốn CSV thật của Train và Validation trong snapshot V6 cùng tệp `verification.json` tương ứng. API kiểm tra hash trước khi lập chỉ mục. Không cần tệp Test hoặc báo cáo rà nhãn.
- Chỉ lắng nghe trên loopback, không đưa dịch vụ riêng ra Internet. Thay đường dẫn minh họa bằng đường dẫn tuyệt đối tới kho riêng. Ví dụ dùng các cổng trống 8014, 8015 và 3000.

## Cửa sổ chạy worker

```powershell
$env:UTE_V6_SOURCE_ROOT = (Resolve-Path '<private-archive>').Path
python -m ml.inference.v6_live --port 8014
```

## Cửa sổ chạy API

```powershell
$env:UTE_V6_SOURCE_ROOT = (Resolve-Path '<private-archive>').Path
$env:UTE_V6_WORKER_URL = 'http://127.0.0.1:8014'
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8015
```

## Kiểm tra và chạy giao diện trong cửa sổ thứ ba

```powershell
$models = Invoke-RestMethod http://127.0.0.1:8015/api/v1/v5/models
$models | Select-Object registry_profile, dataset_version, selected_count, test_locked
$env:NEXT_PUBLIC_API_BASE_URL = 'http://127.0.0.1:8015/api/v1'
Set-Location frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 3000 --strictPort
```

Kiểm tra các giá trị `v6_local`, `v6-bc07ac9143f6`, `36`, `True` trước khi mở [Playground](http://127.0.0.1:3000/playground). Đường dẫn API giữ tên v5 để tương thích giao diện. Nếu thiếu tệp, sai hash hoặc dùng worker cũ, hãy kiểm tra lại phiên bản. Không thay thế mô hình trong danh sách. Mở phiên mới không đặt hai biến V6 để trở lại V5.

Bài kiểm tra nhanh ở máy phát hành với nội dung tự tạo nhận 18 dự đoán cho bài viết và 18 cho bình luận có ngữ cảnh. Khi bỏ bài cha, 8 cặp báo cần ngữ cảnh. Cả 6 thuật toán xếp hạng trả kết quả thành công cho truy vấn học phí và xử lý được truy vấn rỗng kết quả. Các kiểm tra này xác nhận luồng sử dụng, không đo độ chính xác trên dữ liệu độc lập.

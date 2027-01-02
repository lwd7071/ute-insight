# Chạy 36 cặp V6 trên máy thành viên

Cài Git, Python 3.12 và Node.js 22.12+ LTS kèm npm (khuyến nghị Node 24). Dùng một thư mục mới nếu bản cũ có thay đổi chưa lưu. Trong thư mục cha, chạy

```powershell
git clone https://github.com/lwd7071/ute-insight.git
cd ute-insight
python run_local.py
```

Trên Windows có thể dùng `py -3.12 run_local.py`. Trên Linux có thể dùng `python3.12 run_local.py`. Nếu có sẵn uv, launcher có thể nhờ uv tạo môi trường Python 3.12. Cần mạng ở lần cài đầu và đủ dung lượng cho thư viện Python, Node, giải nén và bộ mô hình. Máy thử nghiệm dùng Windows, Python 3.12 và Node 24.

Mở [Playground](http://127.0.0.1:5173/playground) khi Vite sẵn sàng. Launcher chạy worker CPU trên cổng 8014, API trên 8000 và web trên 5173. Ctrl+C dừng các tiến trình do launcher mở. Trong PowerShell, kiểm tra khi web đang chạy bằng lệnh

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/v5/models |
  Select-Object registry_profile,dataset_version,selected_count,test_locked,roster_sha256
```

Kết quả cần có `v6_local`, `v6-bc07ac9143f6`, `36`, `True` và mã bộ mô hình bắt đầu bằng `94e63928`. Tên đường dẫn `/api/v1/v5` và tiền tố `private-` trong mã phiên bản lịch sử được giữ để tương thích. Launcher đối chiếu từng mã lần chạy ở worker và API với [danh sách đã chốt](live.csv). API của launcher V6 chỉ phục vụ các đường dẫn web hiện hành và health. Chạy uvicorn riêng không tự cài V6.

## Tài nguyên được tải

- [GitHub Release v6-94e63928](https://github.com/lwd7071/ute-insight/releases/tag/v6-94e63928) có một ZIP 247.473.125 byte với 39 tệp joblib cho 36 cặp, một mảng đặc trưng cố định và manifest. SHA-256 của ZIP là `5d7fd95f2f3323d9d6004bc0ef8f8a312eb80419f57e546b9320fd16b8d85920`.
- [E5](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) và [ViSoBERT](https://huggingface.co/5CD-AI/Vietnamese-Sentiment-visobert/tree/d7738b85200272f10ba8b048d80236c8c582b581) tải từ nguồn công khai theo phiên bản cố định, khoảng 879 MB. Tổng tải mô hình khoảng 1,13 GB chưa tính thư viện. Không cần đăng nhập hay tự sao chép tệp.
- [Bộ cài](../../ml/team_v6.py) kiểm tra SHA-256 trước khi giải nén và nạp. Thư mục `artifacts/runtime-v6-94e63928/` chỉ được tạo sau khi kiểm tra xong. Lần sau launcher kiểm tra rồi tái sử dụng các tệp. Không cần huấn luyện lại. Nếu tệp hỏng, dừng launcher, đổi tên thư mục cache này để giữ bản cũ rồi chạy lại. Không bỏ qua checksum hoặc dùng Python với `-O`. Chỉ dùng joblib đáng tin vì định dạng này có thể thực thi mã khi nạp.
- `python run_local.py --setup-only` chuẩn bị môi trường và tài nguyên. `--v6-bundle <path>` dùng tệp ZIP đã tải thay cho bước tải GitHub. Hai encoder vẫn cần mạng khi chưa cài. Nếu cổng bị chiếm, thử `python run_local.py --api-port 8015 --worker-port 8016 --frontend-port 3000`. Chỉ `--v5` mới gọi demo cũ, có thể huấn luyện baseline V5.
- Gói suy luận giữ nguyên tham số đã học. Từ điển đặc trưng dùng khóa băm, mã nhóm được thay bằng mã cục bộ giữ quan hệ cùng nhóm. Không kèm dữ liệu thô hay dự đoán theo từng dòng. Người khác vẫn có thể đoán từ qua bảng băm. Các mô hình như KNN giữ vector của mẫu huấn luyện. Gói này không bảo đảm ẩn danh tuyệt đối.

## Phạm vi kiểm tra

Playground dùng 6 thuật toán cho 3 nhiệm vụ mỗi loại văn bản. Khi thử bình luận, điền bình luận vào ô đầu và bài cha vào ô thứ hai để nhận đủ 18 dự đoán. Đối chiếu 4 bài viết và 5 bình luận tự tạo với worker trên máy gốc cho 154 kết quả khớp nhãn và điểm số khi có điểm. 8 lượt còn lại đều yêu cầu bài cha trên cả hai bản. Cả 6 mô hình chủ đề khớp khi tính độ liên quan cho các câu thử. Đây là kiểm tra chức năng.

Smart Search và trang dữ liệu dùng [bản V6 công khai](../../data/releases/v6-public-20270101/) gồm 1.507 bài và 6.829 bình luận thật của Train và Validation. Văn bản đã che thông tin có thể làm thay đổi thứ tự tìm kiếm. Chỉ mục TF-IDF tìm kiếm học từ Train. Test vẫn khóa.

[Điểm Validation](README.md) giữ nguyên từ lần đánh giá gốc. Bộ suy luận nhận văn bản mới, dùng mã nhóm tạo từ văn bản. Không dùng bộ công khai để tái lập kết quả ngoại tuyến theo mã nhóm gốc. Các thử nghiệm cũ ghi nhận 8 dự đoán bài viết khác nhau khi đổi cách xác định nhóm. Việc xuất bản không tính lại điểm, không huấn luyện và không đánh giá Test.

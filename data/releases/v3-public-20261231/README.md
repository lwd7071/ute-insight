# V3 công khai · 2026-12-31

Bản công khai có 1.464 post và 7.030 comment thật trong Train, 141 post và 475 comment thật trong Validation. Một tệp riêng có 300 comment synthetic positive từ 150 mẫu Train V2 thuộc 72 nhóm. Synthetic chưa được rà độc lập. Test không có trong bản phát hành. Bản dữ liệu hiện hành V1 của ứng dụng giữ nguyên.

## Văn bản và quyền riêng tư

- `text_basic` và `text_clean` trong bản này là **chuỗi từ tiếng Việt đã rút gọn**. Chỉ cho phép từ trong danh sách cố định, hướng vào ngữ cảnh học tập, cùng dấu hỏi/chấm than. Chuỗi tối đa 48 token. Các từ ngoài danh sách, số, tên viết hoa, URL và định danh được che hoặc bỏ. Những dòng khớp mẫu nội dung nhạy cảm hoặc không còn từ hợp lệ dùng `[redacted]`. Mỗi cột được xử lý riêng.
- Giữ nhãn, split và quan hệ cha–con qua mã ngẫu danh nội bộ. Mã nguồn và khóa đối chiếu không đi kèm. Loại `text_display`, thời điểm cụ thể, raw, thông tin liên hệ, tên tài khoản, số sinh viên, địa chỉ nhận diện và nhãn Test. Xem `release.json` cho số dòng theo từng loại xử lý và SHA-256.
- Đây là dữ liệu chữ rút gọn để huấn luyện NLP. Câu có thể mất ngữ cảnh khi nhiều token bị che. Kết quả thực nghiệm V3 cục bộ dùng biểu diễn khác, nên không áp dụng trực tiếp cho bản công khai. Repository này cung cấp bản đã rút gọn; các tệp raw, mô hình đã fit và dữ liệu nguồn dùng để tái lập thí nghiệm được quản lý riêng.

## Cách dùng

| Tệp | Nội dung |
|---|---|
| `posts.csv`, `comments.csv` | Dữ liệu thật, Train và Validation tách bằng cột `split` |
| `split_manifest.csv` | ID công khai, nhóm, bài cha và split của mẫu thật |
| `cv_manifest.csv` | Fold giữ lại theo nhiệm vụ, chỉ có mẫu thật Train |
| `synthetic_comments_train.csv`, `synthetic_lineage.csv` | Dữ liệu sinh và quan hệ nguồn được ngẫu danh |
| `synthetic_cv_manifest.csv` | Comment Sentiment, chỉ fit synthetic khi fold khác fold nguồn và không chấm synthetic |
| `release.json` | Phiên bản, số lượng và digest |

Nếu huấn luyện đối chứng, chọn từ vựng hoặc fit TF-IDF trên phần Train riêng của từng fold. Chỉ dùng nhánh synthetic làm đối chứng cho Comment Sentiment. Khóa cấu hình trước khi chấm Validation. Xây lại bản rút gọn trên dữ liệu được phép bằng `python -m ml.preprocessing.public_v3_a --help`. Khóa ngẫu danh phải được lưu riêng.

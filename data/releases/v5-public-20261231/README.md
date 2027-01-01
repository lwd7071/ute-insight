# UTE Insight V5 công khai

Tập V5 này cung cấp đúng split V5 để các thành viên fit lại mô hình trên bản văn bản đã rút gọn. Giữ nhãn, nhóm, quan hệ bài cha và 3 fold theo nhóm. ID được ngẫu danh riêng cho bản V5.

| Phạm vi | Post | Comment |
|---|---:|---:|
| Train thật | 1.241 | 5.624 |
| Validation thật | 266 | 1.205 |
| Pool synthetic riêng cho phía fit | 273 | 2.650 |

## Tệp và lược đồ

- `posts.csv`, `comments.csv` chứa `entity_id`, `post_id`, `split_group_id`, `split`, `dataset_version`, `is_synthetic`, nhãn và hai cột văn bản đã rút gọn `text_basic`, `text_clean`. Cả hai cột văn bản đều dùng từ vựng kiểm soát, che tên, liên hệ, địa chỉ, số định danh và URL. Bản phát hành bỏ thời gian cụ thể và văn bản hiển thị nguyên câu. Một số dòng bị che toàn bộ thành `[redacted]`.
- `split_manifest.csv` khoá vị trí Train/Validation; `cv_manifest.csv` có `cv_validation_fold` theo nhiệm vụ, gồm 3 fold trên riêng Train thật. Chỉ những dòng thuộc fold đang giữ lại được chấm trong CV.
- `synthetic_posts_train.csv`, `synthetic_comments_train.csv` lưu pool riêng và cờ eligibility gốc. `synthetic_fit_manifest.csv` giữ nguồn MuseAI, nhóm, bài cha và cờ không chấm. Sinh từ mô tả chung theo xác nhận người dùng; phía tạo file từng dùng văn bản held-out để lọc trùng sau khi sinh. Không coi đây là nguồn Facebook thật.
- `synthetic_dose_order.csv` khoá thứ tự đã xác định bằng seed 42 và giới hạn một post hoặc bốn comment mỗi nhóm. Các liều 0/25/50/100% tính trên pool đã giới hạn gồm 272 post và 1.088 comment. Nếu nhóm synthetic trùng nhóm đang giữ lại, dòng synthetic bị bỏ khỏi phần fit.
- `release.json` ghi SHA-256 của CSV, phân bố nhãn, seed chia nhóm và số văn bản bị che. Gói này chỉ gồm Train/Validation. [Gói Test V5 đã rút gọn và có nhãn](../v5-public-20261231-test/README.md) được công bố riêng, chỉ dùng để đánh giá sau khi chốt mô hình. Lệnh huấn luyện và CV không nạp gói Test. Có mẫu Validation V5 từng nằm trong Train của thử nghiệm trước. Báo cáo V5 nội bộ không phải điểm của bản văn bản rút gọn này.

## Huấn luyện với cùng split

Chạy từ thư mục repo sau khi clone hoặc pull `main`, dùng Python 3.12 và môi trường riêng. Chọn model và task trong registry dùng chung, rồi chạy CV trên Train để chọn cấu hình. Sau khi chốt cấu hình mới đổi `--mode cv` thành `--mode validation`. Mặc định chỉ dùng dữ liệu thật.

```powershell
python -m pip install -r requirements-data.txt
python -m ml.training.public_v5 --model logistic_regression --task comment_sentiment --mode cv
python -m ml.training.public_v5 --model random_forest --task post_topic --mode cv
```

Các cờ thường dùng là `--feature tfidf_word|tfidf_char|tfidf_hybrid`, `--variant basic|teencode`, `--context` cho comment, `--params-json` cho siêu tham số, và `--synthetic-percent 0|25|50|100` cho đối chứng. Variant teencode dùng từ điển seed riêng trên `text_basic`. Khi có ngữ cảnh, loader chỉ ghép chữ bài cha.

```powershell
python -m ml.training.public_v5 --model naive_bayes --task comment_sentiment --mode cv --synthetic-percent 25
python -m ml.training.public_v5 --model naive_bayes --task comment_sentiment --mode validation
```

Lệnh kiểm tra digest và split trước khi fit. TF-IDF được fit riêng trên phần fit của mỗi fold. Kết quả lưu cục bộ dưới `artifacts/public_v5/`, hoặc đường dẫn `--output` mới. Nếu tích hợp vào runner riêng, dùng `ml.training.public_v5.PublicV5` để lấy đúng phần fit và phần chấm. Script `python -m ml.preprocessing.public_v5_a --help` dùng để dựng lại bản rút gọn khi có quyền truy cập V5 nội bộ và khóa ngẫu danh được quản lý riêng.

### Thử cấu hình NB/KNN mở rộng

Các cấu hình cho Post Sentiment, Comment Sentiment, Post Topic và Comment Role dùng chung loader `PublicV5`. Chạy CV trước. Sau khi chốt cấu hình mới chạy `--mode validation`.

```powershell
python -m ml.training.v5_focus_public --task post_sentiment --model naive_bayes --mode cv
python -m ml.training.v5_focus_public --task comment_role --model knn --mode cv
python -m ml.training.v5_focus_public --task comment_role --model naive_bayes --mode cv --calibrate
```

Mặc định fit trên dữ liệu thật. `--synthetic-percent` dùng thứ tự pool của Public V5. `--calibrate` cho NB Comment Role học độ lệch điểm lớp từ dự đoán ngoài fold trong phần Train, với liều synthetic bằng 0. Lệnh ghi duy nhất `metrics.json` tổng hợp. Runner nội bộ dùng văn bản với cách che khác và có các thử nghiệm liều theo lớp, nên điểm từ lệnh công khai này được báo riêng.

Để kiểm tra augmentation chỉ lớp Positive cho Post Sentiment, chọn `--positive-percent 0|25|50|75|100` và tùy chọn `--positive-weight`. Liều tính theo số mẫu Positive đầu vào, giới hạn theo số mẫu còn lại sau lọc trùng và nhóm cho từng fold. Dữ liệu thật, fold và nhãn chấm giữ nguyên.

```powershell
python -m ml.training.v5_focus_public --task post_sentiment --model naive_bayes --mode cv --positive-percent 25 --positive-weight 0.55
```

[Báo cáo Member A dạng tổng hợp trên bản V5 nội bộ](../../../reports/models_a/v5_local_aggregate/README.md)

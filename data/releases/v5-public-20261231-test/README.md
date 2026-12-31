# UTE Insight V5 Test · Đánh giá sau khi chốt mô hình

Đây là gói **Test công khai có nhãn**, đã khử định danh và phát hành riêng. Gói gồm 266 post và 1.206 comment thật. Không có synthetic. Lượt phát hành này chưa chấm Test.

| Thành phần | Post | Comment |
|---|---:|---:|
| Test gốc, dùng bộ nhãn đã rà | 145 | 459 |
| Chuyển từ Train trước đây | 121 | 747 |
| Tổng | 266 | 1.206 |

## Dùng đúng phạm vi

- Chỉ dùng Test khi đã chốt mô hình, đặc trưng, từ vựng, siêu tham số và ngưỡng. Không dùng văn bản hoặc nhãn Test để fit bộ tiền xử lý, huấn luyện, CV, chọn cấu hình hay tuning.
- [Gói Train/Validation công khai](../v5-public-20261231/README.md) có loader và lệnh huấn luyện riêng. Loader kiểm tra allowlist, checksum, nhóm và split. Nó không nhận gói Test làm đầu vào.
- Trường `prior_train_exposure=1` đánh dấu dòng từng thuộc Train. Các dòng này tạo thành phần thử nghiệm thăm dò, vì mô hình trước đây từng tiếp xúc với chúng. Nguồn synthetic cũng từng được đối chiếu văn bản held-out để lọc trùng. Một kết luận cuối về khả năng tổng quát hóa cần cohort thật mới, chưa dùng trong thu thập đặc trưng, huấn luyện, chọn mô hình hoặc lọc dữ liệu.
- `test_posts.csv`, `test_comments.csv` gồm ID ngẫu danh, nhóm, bài cha, nhãn gold và hai cột chữ đã rút gọn. Bỏ văn bản hiển thị nguyên bản, thời gian cụ thể, định danh nguồn và ghi chú rà nhãn. `test_manifest.csv` lưu vị trí, nhóm và cờ đã tiếp xúc Train. `release.json` ghi checksum và số lượng. ID/nhóm dùng cùng quy tắc ánh xạ với V5 công khai để kiểm tra ranh giới giữa ba tập.

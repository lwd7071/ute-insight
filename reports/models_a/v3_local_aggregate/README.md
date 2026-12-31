# Member A · Kết quả tổng hợp V3 cục bộ

Các bảng là kết quả NB/KNN trên biểu diễn nội bộ V3 đã tiền xử lý, cùng Validation thật 141 post và 475 comment. Test khóa. Bản V3 công khai có thêm bước rút gọn văn bản, nên các chỉ số dưới đây không phải điểm của bản công khai.

- [V3 fit bằng cấu hình V2](v3_fixed_validation.csv)
- [V3 chọn lại từ đầu trên Train](v3_retune_validation.csv)
- [V3 hiệu chỉnh chuyên sâu](v3_deep_validation.csv)
- [Support và TP/FP/FN theo lớp](v3_deep_class_counts.csv)

Hai nhiệm vụ có ít nhất một mô hình đạt 80% Macro F1 ở lượt hiệu chỉnh chuyên sâu là Post Spam và Comment Spam. Các thử nghiệm synthetic chỉ xét Comment Sentiment.

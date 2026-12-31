# V5 · Báo cáo tổng hợp Member A trên dữ liệu nội bộ

NB và KNN được fit mới cho sáu nhiệm vụ. Mỗi cặp có một lượt Train thật và một đối chứng thêm synthetic, với cấu hình và liều chọn bằng CV trên các nhóm Train. Cả hai nhánh dùng chung Validation thật gồm 266 post và 1.205 comment. Test khóa.

CV chọn synthetic ở 7/12 cặp, nhưng chọn 0 ở cả bốn cặp sentiment. Trên Validation, đối chứng synthetic khác 0 tốt nhất theo CV tăng điểm ở 4 cặp, giảm ở 7 và giữ nguyên ở 1.

Những số liệu này thuộc biểu diễn nội bộ V5. [Bản công khai](../../../data/releases/v5-public-20261231/README.md) giữ split và nhãn với văn bản được rút gọn, nên cần fit và đo lại trên chính bản công khai.

- [Macro F1, Accuracy, Macro Precision/Recall](validation_comparison.csv)
- [Support và TP/FP/FN từng lớp](validation_per_class.csv)
- [Lựa chọn cấu hình và liều bằng CV](cv_comparison.csv)

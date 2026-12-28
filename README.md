# UTE Insight — Data preparation

Đặc tả: `PROJECT_SPEC.md`. Giai đoạn này thực hiện data audit, duplicate review, locked grouped split, teencode normalization, safe text views, metadata, và sparse feature extraction. **Chưa huấn luyện sáu thuật toán phân loại.**

## Chạy lại

Từ `D:\ML\mlproject`, Python 3.12; các thư viện đã dùng: NumPy, SciPy, scikit-learn, Joblib, PyYAML. Xem `requirements-data.txt`.

```powershell
python -m ml.preprocessing.pipeline audit
# Kiểm tra reports/duplicate_candidates.csv và configs/duplicate_decisions.csv trước khi split.
python -m ml.preprocessing.pipeline split
# Kiểm tra reports/train_teencode_candidates.csv; dictionary đã duyệt lưu tại configs/teencode.json.
python -m ml.preprocessing.pipeline process
python -m ml.preprocessing.feature_pipeline
python -m ml.preprocessing.verify
python -m unittest discover -s tests -v
python -m ml.preprocessing.report
```

Raw CSV nguyên bản, checksum được xác nhận trong `reports/leakage_report.json`. Không ghi đè raw. Nếu thay đổi dữ liệu nguồn, phải tạo snapshot/version mới, audit và review duplicate lại; các decisions/schema/checksum hiện tại được khóa cho snapshot này.

GitHub chỉ lưu mã nguồn, cấu hình, tài liệu, manifest ID và báo cáo tổng hợp. Hai CSV nguồn, dữ liệu đã xử lý, liên kết nguồn riêng tư và vectorizer artifacts được giữ cục bộ. Để tái lập trên máy khác, người có quyền phải cung cấp đúng hai CSV raw theo tên và checksum đã ghi; không đưa dữ liệu riêng tư vào Git.

## Outputs

- `data/processed/posts_processed.csv`, `comments_processed.csv`: 953 post, 3.234 comment, nhãn gốc, text_display/basic/clean, nhóm và split, flags + metadata.
- `data/splits/split_manifest.csv`: split chính dùng chung; `cv_manifest.csv`: 3 folds riêng từng task, chỉ chứa Train; `train_eligibility.csv`: LS01 toàn bộ, LS02 chỉ thử lọc punctuation/bump trong Train cho sentiment/topic/role, không loại spam, không lọc heldout.
- `configs/duplicate_decisions.csv`: tất cả candidates đã review, 31 accept, 2 reject.
- `artifacts/features/`: 4 bundle vectorizers (post/comment × basic/teencode), 60 sparse matrices, row order manifests. Fit Train, transform heldout; không dùng bundles này làm CV fit. Để chạy CV, refit vectorizers/scaler theo fold train, và sử dụng seed dictionary độc lập hoặc xây rule corpus-derived trong fold train.
- Helper `ml.preprocessing.feature_pipeline.cv_fold_rows(entity, task_id, fold)` tạo fold-local text từ `text_basic` với dictionary seed độc lập, gắn `cv_validation` cho holdout fold để fit guard từ chối. `join_comment_context` nối text post và kiểm tra group/split, không thêm nhãn post.
- `reports/`: audit, duplicate candidates/report, split, normalization, feature, leakage, HTML summary. `reports/train_teencode_candidates.csv` thống kê token Train.
- `notebooks/`: notebook tài liệu/thực hành tái lập, dùng code module thay vì copy toàn bộ logic.

## Cảnh báo học thuật và privacy

- Post sentiment positive chỉ 8 mẫu (Train/Validation/Test: 5/1/2), thiếu độ ổn định; không công bố macro-F1 hoặc khả năng phân loại positive là đáng tin cậy khi chưa có thêm dữ liệu và đánh giá. Comment role có 4 lớp, gồm `thank_you`.
- Không xóa comment ngắn, không xóa post trùng chỉ dựa text; các substantive duplicates được group cùng split. Ba normalized exact strings xuyên split là template chung/marker sau masking, được ghi exception. Không cam kết mọi dạng paraphrase đều được phát hiện.
- PII detection sử dụng regex bảo thủ trên phone/email/link/@tag, không bảo đảm bắt hết tên riêng hoặc ngữ cảnh nhận diện. Dữ liệu processed/vocab chỉ dùng cục bộ; review privacy thủ công trước publication. Không upload raw, processed hoặc vectorizer vocabulary ra công khai.
- Tokenizer mặc định là Unicode-aware word/marker/emoji, không phải từ tách ngữ nghĩa chuyên sâu Underthesea. Character TF-IDF giúp với dấu/teencode; không tự suy diễn ý nghĩa. Underthesea là feature experiment tùy chọn.

## Shared training (G0)

See [training interface v1](contracts/training.md) for model adapter/config ownership, CLI, grouped CV and artifacts. Six model adapters are implemented independently by their owners. Test evaluation remains disabled pending group freeze.

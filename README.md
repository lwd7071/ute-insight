# UTE Insight — Data preparation

Đặc tả: `PROJECT_SPEC.md`. Data preparation đã hoàn thành; nhóm đang triển khai huấn luyện sáu thuật toán phân loại theo phân công trong `TASKS.md`. Đánh giá cuối cùng trên Test chỉ thực hiện sau khi cả nhóm freeze cấu hình.

[Kết quả V6 của cả nhóm và hướng dẫn kiểm tra 36 cặp](reports/team_v6_retained/README.md). Mặc định web vẫn chạy V5 công khai. Test vẫn khóa.

## Bắt đầu trên máy thành viên

Clone repository hoặc chạy `git pull origin main` trong bản clone hiện có, sau đó cài dependencies:

```powershell
python -m pip install -r requirements-data.txt
```

Snapshot dữ liệu dùng chung được theo dõi trong Git gồm đúng bốn CSV:

- `data/raw/post - Sheet1.csv`
- `data/raw/comment - Sheet1.csv`
- `data/processed/posts_processed.csv`
- `data/processed/comments_processed.csv`

Sau khi các commit snapshot có trên remote, thành viên chỉ cần pull để có cả raw, processed, manifest split/CV và cấu hình đã khóa; không cần nhận CSV riêng hay tự chia lại dữ liệu. Shared training runner kiểm tra SHA-256 của raw và tính nhất quán của manifest khi nạp dữ liệu. `.gitattributes` giữ nguyên byte của các CSV giữa các hệ điều hành. Xem `contracts/training.md` để chạy huấn luyện theo model/task được giao.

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

Git theo dõi mã nguồn, cấu hình, tài liệu, manifest ID, báo cáo tổng hợp và bốn CSV snapshot nêu trên. `.gitignore` vẫn loại các file khác trong `data/raw/` và `data/processed/`, `data/interim/`, artifacts cục bộ, các file `.joblib` ngoài ngoại lệ bundle inference V5, môi trường ảo và cache; `data/raw/SOURCES.local.md` tiếp tục chỉ lưu cục bộ.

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
- PII detection sử dụng regex bảo thủ trên phone/email/link/@tag, không bảo đảm bắt hết tên riêng hoặc ngữ cảnh nhận diện. Snapshot thu thập từ cộng đồng công khai được version-control để tái lập huấn luyện; raw vẫn có thể chứa thông tin nhận diện, vì vậy cần rà soát quyền truy cập và privacy trước khi chia sẻ repository công khai. Website/API/export chỉ sử dụng nội dung đã xử lý, không hiển thị PII gốc; không đưa vectorizer hoặc artifacts chưa được phê duyệt quyền chia sẻ vào Git.
- Tokenizer mặc định là Unicode-aware word/marker/emoji, không phải từ tách ngữ nghĩa chuyên sâu Underthesea. Character TF-IDF giúp với dấu/teencode; không tự suy diễn ý nghĩa. Underthesea là feature experiment tùy chọn.

## Shared training (G0)

See [training interface v1](contracts/training.md) for model adapter/config ownership, CLI, grouped CV and artifacts. Six model adapters are implemented independently by their owners. Test evaluation remains disabled pending group freeze.

## Shared Registry & Inference (Validation-only)

See [inference interface v1](contracts/inference.md) for the local Python provider used by Backend and Frontend integration. Run `python -m ml.registry` to build the generated local registry, then `python -m ml.inference.audit` to verify selected Validation pipelines against their saved predictions. The registry never promotes Test results or unselected experiments; missing families return explicit unavailable states. This is provisional until team freeze.

## Chạy Backend và Frontend

### 1. Frontend (`frontend/` — vinext + Tailwind v4)

Yêu cầu Node.js 22+ (khuyến nghị Node 24). Từ thư mục gốc của repository:

```bash
cd frontend
npm install

# Chế độ phát triển (Vite + vinext hot-reload)
npm run dev

# Hoặc chạy bản production bằng vinext start
npm run build
npm run start
```

Mặc định Frontend đọc biến môi trường `NEXT_PUBLIC_API_BASE_URL` (mặc định `http://127.0.0.1:8000/api/v1`, xem `frontend/.env.example`) theo thứ tự ưu tiên:
1. **FastAPI Backend (`source: api`)**: gọi trực tiếp `/api/v1/health`, `/api/v1/search`, `/api/v1/predict`, `/api/v1/posts` khi backend đang chạy.
2. **Dữ liệu cục bộ (`source: local-data`)**: khi backend chưa chạy, tự động đọc trực tiếp `data/processed/`, `reports/` và `artifacts/models/` qua các route nội bộ `/api/local/{overview,posts,search}` (ẩn tập Test và chỉ hiển thị nội dung đã ẩn danh).
3. **Mock fallback (`source: mock`)**: chỉ dùng khi không có cả backend lẫn dữ liệu cục bộ.

### 2. Backend (`backend/` — FastAPI, Thành viên B)

> **Trạng thái:** Thư mục `backend/` và `contracts/openapi.json` đang được triển khai ở workstream Thành viên B (`feat/b-backend-search`) theo `PROJECT_SPEC.md` mục 9.

Sau khi `backend/` được merge vào `main`, chạy song song với Frontend trong một terminal riêng từ thư mục gốc:

```bash
# Kích hoạt virtualenv đã cài dependencies backend (FastAPI + Uvicorn)
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Khi server FastAPI chạy tại `http://127.0.0.1:8000` (bật CORS cho `http://localhost:5173` và `http://localhost:3000`), bấm nút làm mới ở góc dưới sidebar Frontend để tự động chuyển sang chế độ `source: api`.

## Huấn luyện trên V5 công khai

Dữ liệu V5 gồm Train và Validation thật, kèm pool synthetic tách riêng. Xem [cấu trúc dữ liệu, kiểm tra checksum và lệnh huấn luyện A/B/C](data/releases/v5-public-20261231/README.md). [Test V5 có nhãn](data/releases/v5-public-20261231-test/README.md) nằm ở gói đánh giá riêng và chưa được chấm.

### Thành viên C · Kaggle DT/RF trên V5

[Hướng dẫn CPU Kaggle, grouped CV, checkpoint, artifact và registry V5](reports/models_c/V5_KAGGLE.md).
Chạy đủ 12 cặp bằng `python -m ml.training.v5_tree_forest --jobs 0 --trials 32 --output artifacts/v5_registry`.
Không fit/tune/evaluate Test; kết quả chọn theo CV Macro F1 và báo Accuracy. Registry V5 tách khỏi snapshot cũ; nhập bundle A/B/C của cùng bản public V5 bằng `python -m ml.registry.v5 --import-bundle <directory>`.

## Chạy UTE Insight từ một bản clone mới (V5, cả 6 thuật toán)

Yêu cầu Python 3.12 (hoặc có uv để tự tạo môi trường) và Node.js 22.12+ / khuyến nghị Node 24.
Từ thư mục gốc, chạy một lệnh:

```bash
python run_local.py
```

Trên Linux có thể dùng `python3 run_local.py`; trên Windows có thể dùng `py -3.12 run_local.py`.
Script tự tạo/cập nhật `.venv` theo requirements đã pin, cài frontend theo
`package-lock.json`, xác minh registry Public V5, chạy backend và frontend trên
loopback. Mở http://localhost:5173/playground; Swagger http://localhost:8000/docs.
Ctrl+C dừng hai server do script khởi tạo. Nếu cổng đang được dùng, dừng ứng dụng
đang chạy hoặc dùng `--api-port 8001 --frontend-port 3000`. Chỉ chuẩn bị môi
trường/artifact mà không bật server: `python run_local.py --setup-only`.

**Model đã train và trạng thái chính thức:** `artifacts/v5_registry/` là registry
các cấu hình được chọn provisional của nhóm. Nếu có đủ 36 cặp hợp lệ, script
dùng trực tiếp registry này. Nếu thiếu, script tái lập lựa chọn LR/SVM đã chốt
của Trí khi chưa có B, và tạo/bổ sung **baseline demo** cho cặp còn thiếu trên
Train/CV/Validation Public V5. Demo được lưu riêng tại `artifacts/v5_playground_demo/`
(hoặc thư mục mới nếu cần cập nhật), giao diện có nhãn DEMO. Không mở Test,
không tuning thay nhóm, không ghi đè registry chính thức. Lần đầu chưa có bundle
cần thời gian refit; những lần sau tái sử dụng artifact đã kiểm tra.

Bundle inference cần `pipeline.joblib`, `metadata.json`, `metrics.json` theo
run và `provisional_config_*.json` tương ứng. Chúng có thể được phân phối qua
kênh riêng của nhóm sau khi xác minh quyền truy cập; `predictions.csv` không cần
cho inference và vẫn bị Git ignore. Không load joblib không tin cậy.
Các mô hình baseline demo không phải kết quả tuning chính thức.

## Smart Search: model-assisted retrieval

`POST /api/v1/v5/model-search` compares selected post-topic pipelines on one real Train/Validation corpus, with a TF-IDF cosine baseline. The lexical index is fit on real Train only. Each model independently predicts relative topic profiles for the query and the parent posts of the same top 100 lexical candidates per entity; the ranking multiplies lexical similarity (with optional answer boost) by `0.65 + 0.35 * topic_affinity`. Topic affinity averages query preference for the parent's gold topic and cosine similarity between the model's query/parent topic profiles. SVM margins are normalized within each profile, not treated as calibrated probabilities. Zero lexical matches are never fabricated. Results show original dataset labels, not classifier predictions. Top K is per entity; Test and synthetic rows are not searched. Public checkout uses the public V5 release and available verified registry pipelines. The local demo may inject private V6 visible data and locally verified topic pipelines without publishing them. Mixed dataset versions are identified per model; these are classifier-assisted rankings, not six independently trained retrieval models. Manual relevance judgments are query-specific and do not establish an independent relevance benchmark.

`GET /api/v1/v5/search-stats` summarizes the same searchable real corpus, per-split counts and visible gold label distributions. Test counts are null unless an aggregate audit is supplied; no Test payload is opened.

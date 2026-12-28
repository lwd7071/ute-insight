# UTE Insight — Project Specification

> **Đề tài:** Hệ thống tìm kiếm và phân tích nội dung cộng đồng sinh viên HCMUTE bằng Machine Learning đa nhiệm vụ và đa mô hình.
>
> **Phiên bản:** 1.3.1 · **Trạng thái:** Data preparation đã triển khai; huấn luyện đang triển khai theo phân công; chưa đánh giá cuối trên Test
> **Ngày:** 28/12/2026 · **Workspace:** `D:\ML\mlproject`

Tài liệu này là nguồn đặc tả thống nhất cho thiết kế dữ liệu, thực nghiệm Machine Learning, backend, frontend, kiểm thử và báo cáo cuối kỳ. Các thay đổi phạm vi cần được cập nhật tại đây trước khi triển khai. Không tự ý bổ sung thuật toán ngoài danh sách đã chốt.

**Changelog v1.1.0:** Đồng bộ P0/P1 với tiêu chí nghiệm thu; chuẩn hóa cơ bản trước khi phát hiện duplicate; bổ sung chính sách chống duplicate chaining, kiểm định nhóm và group-aware cross-validation.

**Changelog v1.1.1:** Bỏ thời gian dự kiến khỏi kế hoạch thực hiện; giữ nguyên các giai đoạn, công việc và kết quả nghiệm thu.

**Changelog v1.2.0:** Đặc tả chuẩn hóa teencode, từ viết tắt và biến thể tiếng Việt theo ngữ cảnh; bổ sung quy tắc bảo toàn tín hiệu, từ điển versioned, unit tests, thực nghiệm đối chứng và yêu cầu tái sử dụng khi inference/search.

**Changelog v1.3.0:** Chốt và triển khai plan tiền xử lý dựa trên hai CSV raw thực tế; duplicate review, chia tập theo nhóm, dictionary Train-only, xử lý marker/low signal, đặc trưng phụ, feature artifacts và kiểm định leakage. Không thay đổi sáu model families hoặc 36 model–task.

**Changelog v1.3.1:** Tách liên kết nguồn dữ liệu raw khỏi tài liệu đưa lên GitHub để tránh công bố đường dẫn đến dữ liệu có thể chứa thông tin cá nhân. Nội dung kỹ thuật không thay đổi.

**Cập nhật chính sách chia sẻ snapshot (28/12/2026):** Theo dõi bốn CSV raw/processed trong Git để ba thành viên dùng chung dữ liệu đã khóa; bổ sung `.gitattributes` để bảo toàn SHA-256 qua checkout. Không thay đổi dữ liệu, split, giao thức huấn luyện hoặc phạm vi kỹ thuật v1.3.1.

## 1. Mục tiêu và phạm vi

### 1.1. Bài toán

Sinh viên thường hỏi đáp, tìm tài liệu, trao đổi thông tin đào tạo và sinh hoạt trong các cộng đồng trực tuyến. Nội dung có thể phân tán, trùng lặp, chứa quảng cáo hoặc nhiều bình luận không trực tiếp trả lời câu hỏi. UTE Insight giúp người dùng:

1. Tìm bài viết và bình luận phù hợp với câu hỏi bằng truy hồi văn bản.
2. Phân loại bài viết và bình luận mới theo nhiều nhiệm vụ.
3. So sánh dự đoán của các thuật toán Machine Learning trên cùng đầu vào.
4. Khai thác thống kê về chủ đề, cảm xúc, spam và vai trò bình luận.
5. Trực quan hóa toàn bộ quá trình thực nghiệm để phục vụ báo cáo và bảo vệ đồ án.

### 1.2. Phạm vi đã chốt

| Hạng mục | Phạm vi |
|---|---|
| Dữ liệu | Hai bảng Post và Comment do nhóm chuẩn bị |
| Nhiệm vụ phân loại | 6 nhiệm vụ được mô tả tại mục 3 |
| Thuật toán | Naive Bayes, Logistic Regression, SVM, KNN, Decision Tree, Random Forest |
| Cấu hình đối chứng | 6 thuật toán × 6 nhiệm vụ = 36 cặp model–task chính |
| Tìm kiếm | TF-IDF + Cosine Similarity; BM25 là đối chứng tùy thời gian |
| Sản phẩm | Web ứng dụng + phòng thí nghiệm thực nghiệm ML |
| Ngôn ngữ dữ liệu | Tiếng Việt; hỗ trợ teencode, emoji và văn bản ngắn |
| Đối tượng | Sinh viên, nhóm thực hiện, giảng viên xem demo |

### 1.3. Định nghĩa Multi-Task và Multi-Model

- **Multi-Task Classification System:** hệ thống giải quyết sáu nhiệm vụ và trả về ba nhãn cho mỗi bài viết hoặc bình luận. Có thể dùng chung bước tiền xử lý và đặc trưng, nhưng các bộ phân loại vẫn được fit riêng theo nhãn đích.
- **Multi-Model:** mỗi nhiệm vụ được giải bằng cùng sáu họ thuật toán, cho phép đối chiếu kết quả trên cùng tập dữ liệu, cùng bộ chia và cấu hình đặc trưng tương đương.
- **Multi-Model Multi-Task Inference:** một request có thể chạy nhiều họ thuật toán trên ba nhiệm vụ phù hợp với loại nội dung. Full thread inference gồm cả Post và các Comment.

**Giới hạn thuật ngữ nghiên cứu:** thiết kế này không triển khai Multi-Task Learning theo nghĩa một mô hình có shared trainable parameters và tối ưu joint loss. Không tuyên bố đã chứng minh lợi ích của joint MTL. Trong báo cáo dùng thuật ngữ `hệ thống phân loại đa nhiệm vụ, đa mô hình`, hoặc `multi-task classification system`. Không thêm MLP, PhoBERT hoặc neural network nếu chưa có yêu cầu mới. Random Forest là một trong sáu thuật toán, không đồng nghĩa hệ thống có cơ chế voting giữa cả sáu họ mô hình.

### 1.4. Ngoài phạm vi phiên bản 1

- Chatbot tạo sinh, RAG, sinh câu trả lời mới hoặc xác minh tính đúng đắn của câu trả lời cộng đồng.
- Deep learning, mô hình ngôn ngữ lớn, học đa nhiệm dùng joint loss.
- Tự động crawl mạng xã hội, huấn luyện lại trực tuyến từ trình duyệt, hệ thống tài khoản phức tạp.
- Khôi phục cây reply lồng nhau nếu dữ liệu nguồn không có ID bình luận cha.
- Công bố dữ liệu thô chứa thông tin cá nhân lên website công khai.

## 2. Đặc tả dữ liệu

### 2.1. Nguồn dữ liệu

- Post dataset: `data/raw/post - Sheet1.csv` (Google Sheets export)
- Comment dataset: `data/raw/comment - Sheet1.csv` (Google Sheets export)

Liên kết nguồn gốc được lưu cục bộ tại `data/raw/SOURCES.local.md`, không đưa lên GitHub. Snapshot thu thập từ cộng đồng công khai được theo dõi trong Git theo quyết định của nhóm, gồm đúng hai CSV raw nêu trên và hai CSV processed: `data/processed/posts_processed.csv`, `data/processed/comments_processed.csv`.

Sau khi snapshot được đưa lên remote, các thành viên clone/pull cùng phiên bản dữ liệu, manifest và cấu hình, không tự chia lại tập hoặc chỉnh sửa nhãn. `.gitignore` chỉ mở ngoại lệ cho bốn CSV này trong hai thư mục raw/processed, tiếp tục loại dữ liệu trung gian, ghi chú nguồn và artifacts. `.gitattributes` đặt `-text` cho các CSV raw/processed nhằm giữ nguyên byte khi checkout trên các hệ điều hành. Raw và processed có thể chứa thông tin nhận diện còn sót, nên cần rà soát privacy và quyền truy cập trước khi chia sẻ repository công khai.

Snapshot hiện tại đã được kiểm định từ `data/raw/post - Sheet1.csv` (953 dòng) và `data/raw/comment - Sheet1.csv` (3.234 dòng). Không có ô trống, ID trùng, comment mồ côi, nhãn ngoài schema hoặc ngày giờ không parse được. Số liệu kiểm định thực lưu trong `reports/data_audit.json`; không có metric huấn luyện mô hình ở giai đoạn này. Hai file raw giữ nguyên, được khóa SHA-256 trong `reports/leakage_report.json`.

### 2.2. Post dataset

| Field | Kiểu | Ràng buộc / ý nghĩa |
|---|---|---|
| `post_id` | string | Khóa chính, duy nhất, không rỗng |
| `text` | string | Văn bản bài viết gốc |
| `created_at` | datetime | Thời gian đăng; parse theo định dạng nguồn, giữ giá trị gốc khi không chắc chắn |
| `sentiment` | category | `positive`, `neutral`, `negative` dự kiến |
| `is_spam` | integer | 0: non-spam, 1: spam |
| `topic` | category | Nhãn chủ đề |

Các chủ đề đã thấy: `academic_affairs`, `study`, `buying_selling`, `daily_life`, `events`, `other`. Danh sách chính xác phải được xác nhận từ snapshot dữ liệu và hướng dẫn gán nhãn trong Phase 1.

### 2.3. Comment dataset

| Field | Kiểu | Ràng buộc / ý nghĩa |
|---|---|---|
| `comment_id` | string | Khóa chính, duy nhất, không rỗng |
| `post_id` | string | Khóa ngoại đến Post; không tự tạo liên kết khi không có dữ liệu |
| `text` | string | Văn bản bình luận gốc |
| `created_at` | datetime | Thời gian đăng bình luận |
| `sentiment` | category | `positive`, `neutral`, `negative` dự kiến |
| `is_spam` | integer | 0: non-spam, 1: spam |
| `comment_role` | category | Vai trò bình luận: ví dụ trả lời, hỏi thêm, ý kiến khác |

Snapshot đã xác nhận bốn giá trị `comment_role`: `answer` (1.002), `follow_up_question` (280), `other_opinion` (1.892), `thank_you` (60). Chỉ dùng `parent_comment_id` nếu dữ liệu thực sự có trường đó hoặc nhóm cung cấp quan hệ reply được xác minh; snapshot hiện tại không có trường này.

### 2.4. Quan hệ dữ liệu

```mermaid
erDiagram
    POST ||--o{ COMMENT : contains
    POST {
        string post_id PK
        string text
        datetime created_at
        string topic
        string sentiment
        int is_spam
    }
    COMMENT {
        string comment_id PK
        string post_id FK
        string text
        datetime created_at
        string comment_role
        string sentiment
        int is_spam
    }
```

### 2.5. Data snapshot và kiểm định

**D-01.** Xuất CSV UTF-8 của cả hai bảng vào `data/raw/`. Không sửa file raw. Lưu checksum SHA-256, thời điểm xuất, nguồn và mã phiên bản `dataset_version`.

**D-02.** Sinh báo cáo kiểm định: số mẫu, số ID duy nhất, trùng ID, trùng nội dung sau chuẩn hóa cơ bản, nhóm nội dung gần trùng, văn bản rỗng, thời gian lỗi, nhãn thiếu, nhãn ngoài schema, comment mồ côi, số bình luận trên mỗi post và phân bố từng nhãn. Báo cáo thêm thống kê candidate/accepted duplicate links, comment ngắn/boilerplate bị loại khỏi việc tạo liên kết, phân bố kích thước duplicate clusters, nhóm lớn được rà soát và các quyết định giữ/loại/gom nhóm (mục 4.2.1).

**D-03.** Rà soát quy ước gán nhãn, đặc biệt:

- Mua bán hợp lệ không nhất thiết là spam; cần định nghĩa phân biệt quảng cáo, spam lặp hoặc không liên quan.
- Sentiment phản ánh sắc thái văn bản, không suy diễn trạng thái tâm lý cá nhân.
- `answer` phản ánh vai trò trả lời, không phải chứng nhận thông tin đúng.
- Nhãn gốc được lưu nguyên trạng; các chỉnh sửa nhãn được ghi trong phiên bản dữ liệu mới có lý do.

**D-04.** Ẩn danh các thông tin nhận diện như số điện thoại, email, định danh người dùng; giữ token loại đặc trưng (`[PHONE]`, `[EMAIL]`, `[URL]`) khi phù hợp. Snapshot raw được version-control theo mục 2.1 để tái lập thực nghiệm trong nhóm; việc chia sẻ repository phải cân nhắc thông tin cá nhân còn sót. Website sử dụng dữ liệu đã xử lý, không hiển thị thông tin cá nhân gốc.

**D-05.** Lưu manifest mapping `entity_id`, `post_id`, `duplicate_group_id` (nullable), `split_group_id`, `split`, `dataset_version`. Lưu duplicate policy version, edge decisions và lý do rà soát nội bộ; không công bố PII trong report. Report riêng các dòng bị loại, lý do loại, và số mẫu dùng được theo từng task. Không xóa hoặc điền nhãn bằng dự đoán mà không ghi rõ provenance.

## 3. Đặc tả nhiệm vụ và mô hình

### 3.1. Task registry

| Task ID | Tên | Entity | Target | Loại |
|---|---|---|---|---|
| `post_topic` | Post Topic Classification | Post | `topic` | Multiclass |
| `post_sentiment` | Post Sentiment Analysis | Post | `sentiment` | Multiclass |
| `post_spam` | Post Spam Detection | Post | `is_spam` | Binary |
| `comment_role` | Comment Role Classification | Comment | `comment_role` | Multiclass |
| `comment_sentiment` | Comment Sentiment Analysis | Comment | `sentiment` | Multiclass |
| `comment_spam` | Comment Spam Detection | Comment | `is_spam` | Binary |

Một nội dung có ba nhãn độc lập. Đây không phải bài toán multi-label trên một label space duy nhất. Các bộ phân loại phải dùng đúng label mapping được lưu trong artifact.

### 3.2. Sáu thuật toán đã chốt

| Model ID | Thuật toán / triển khai | Hyperparameter khảo sát | Thông số học được để trực quan hóa |
|---|---|---|---|
| `naive_bayes` | MultinomialNB | `alpha`, `fit_prior` | Class prior, feature log-probabilities, số lớp |
| `logistic_regression` | LogisticRegression | `C`, `class_weight`, `max_iter` | Coefficients, intercept, số vòng lặp |
| `svm` | LinearSVC | `C`, `class_weight`, `max_iter` | Vector trọng số, intercept, decision score |
| `knn` | KNeighborsClassifier | `n_neighbors`, `weights`, `metric` | K, khoảng cách, top-K hàng xóm từ Train |
| `decision_tree` | DecisionTreeClassifier | `criterion`, `max_depth`, `min_samples_leaf`, `class_weight` | Cấu trúc cây, độ sâu, số node/lá, feature importance |
| `random_forest` | RandomForestClassifier | `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`, `class_weight` | Số cây, độ sâu, feature importance tổng hợp |

**Lưu ý:** MultinomialNB nhận các đặc trưng không âm. Linear SVM phù hợp vector văn bản thưa; không gọi `coef_` là số support vector. KNN ưu tiên cosine hoặc Euclidean trong các cấu hình phù hợp dữ liệu thưa, dùng brute-force khi cần. Không ép mọi thuật toán có cùng dạng thông số nội bộ; trường không khả dụng trả `null` hoặc `not_applicable`.

### 3.3. Ma trận huấn luyện bắt buộc

| Model | Post Topic | Post Sentiment | Post Spam | Comment Role | Comment Sentiment | Comment Spam |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Naive Bayes | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Logistic Regression | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| SVM | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| KNN | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Decision Tree | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Random Forest | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

Mục tiêu là 36 cặp model–task có kết quả cuối cùng. Feature variants và tuning sinh thêm experiment runs, nhưng không làm thay đổi sáu họ thuật toán. Nếu một task thiếu lớp hoặc không khả thi sau audit, đánh dấu blocked và ghi lý do; không tạo metric giả.

### 3.4. Thiết kế các chế độ inference

- **Single Model:** người dùng chọn một model family và chạy ba task tương ứng của entity.
- **Multi-Model:** chọn hai đến sáu model families; cùng đầu vào trả kết quả theo model và task.
- **Best per Task:** chọn artifact thắng trên Validation cho từng task theo Macro F1, tie-break theo metric phụ đã chốt trước khi xem Test. Hiển thị model thực tế cho từng nhãn.
- **Thread Analysis:** phân loại một post cùng nhiều comments; cung cấp post text làm context nếu artifact yêu cầu.
- **Agreement:** tỷ lệ model cùng chọn nhãn mode, số nhãn khác nhau và nhóm mô hình không đồng thuận. Đây là thống kê dự đoán, không phải xác suất đúng hoặc ground truth.

Không ensemble/voting tự động để tạo nhãn cuối nếu chưa định nghĩa và đánh giá riêng. Nhãn dự đoán không được ghi đè ground truth.

## 4. Pipeline Machine Learning

### 4.1. Preprocessing, feature engineering

```mermaid
flowchart LR
    A[Raw snapshot] --> V[Schema validation and audit]
    V --> N[Basic normalization: NFC and whitespace]
    N --> B[Exact and near-duplicate detection]
    B --> C[Group split by post and accepted duplicate links]
    C --> D[NLP preprocessing and anonymization]
    D --> E[Feature pipeline fit on Train]
    E --> F[Train six model families]
    F --> G[Validate and tune]
    G --> H[Freeze selected configurations]
    H --> I[Evaluate locked Test]
    I --> J[Model registry and report artifacts]
```

Tiền xử lý tách làm hai giai đoạn, có cấu hình versioned:

- **Trước dedup/split:** kiểm tra schema/ID, tạo `match_text` bằng Unicode NFC, chuẩn hóa khoảng trắng/xuống dòng và ký tự lỗi theo quy tắc cố định; không thay đổi raw, không bỏ dấu tiếng Việt. Xử lý deterministic trên snapshot nhằm phát hiện những bản trùng do biến thể mã hóa/định dạng, không fit tham số hay dùng nhãn để chọn ngưỡng. Dùng `match_text` nội bộ, không xuất văn bản chứa thông tin cá nhân. Không chuẩn hóa quá mức đến mức gộp nội dung khác nghĩa hoặc chỉ trùng token ẩn danh.
- **Sau split:** NLP preprocessing cho training/inference, gồm ẩn danh, teencode, tokenizer và trích xuất đặc trưng. Có thể tái sử dụng hàm chuẩn hóa cơ bản; mọi phép biến đổi có học tham số phải fit trên train/fold train, rồi transform Validation/Test/inference.

Chi tiết pipeline dùng chung cho training và inference:

1. Chuẩn hóa Unicode NFC, khoảng trắng, ký tự lỗi và xuống dòng; không phá dấu tiếng Việt.
2. Ẩn danh URL/số điện thoại/email bằng token phù hợp; giữ raw nội bộ theo policy.
3. Chuẩn hóa teencode/viết tắt theo policy mục 4.1.1; dùng từ điển cố định hoặc xây từ Train, quy tắc ngữ cảnh, protected tokens và audit metadata. Không tự động mở rộng từ mơ hồ theo cách làm đổi nghĩa.
4. So sánh tách từ tiếng Việt và tokenizer đơn giản khi cần. Giữ từ phủ định, dấu hỏi, emoji và đặc trưng hữu ích.
5. Không dùng `post_id`, `comment_id`, ground-truth labels hoặc dữ liệu tương lai làm input model.
6. Toàn bộ transform có học tham số (vectorizer, scaling, chọn đặc trưng...) phải fit riêng trên train/fold train.

| Feature ID | Phương pháp | Mục đích |
|---|---|---|
| `bow` | CountVectorizer unigram | Baseline biểu diễn |
| `tfidf_word` | TF-IDF word n-gram 1–2 | Đặc trưng nội dung |
| `tfidf_char` | TF-IDF character n-gram 2–5 | Teencode, lỗi gõ, biến thể từ |
| `tfidf_hybrid` | Word + character TF-IDF | Kết hợp tín hiệu |
| `tfidf_meta` | Hybrid + đặc trưng văn bản không âm | Ablation: số từ/ký tự, token URL, dấu hỏi, emoji |
| `context` | Post context + comment feature | Thực nghiệm bình luận có ngữ cảnh |

Các n-gram là cấu hình khởi điểm, có thể thay đổi bằng Validation. Giới hạn số chiều, `min_df`, `max_df`, bộ nhớ và training budget. Không densify toàn bộ sparse matrix khi không cần thiết. Với đặc trưng meta, sử dụng phép biến đổi không tạo giá trị âm nếu chạy Naive Bayes.

#### 4.1.1. Vietnamese Social Text Normalization — teencode và chữ viết tắt

**Mục tiêu:** giảm phân mảnh từ vựng do cách viết trên mạng xã hội trong khi bảo toàn ý nghĩa, dấu hiệu cảm xúc, dấu hiệu spam và vai trò bình luận. Không biến tiền xử lý thành một hệ thống tự đoán nghĩa hoặc tự sửa mọi câu. Chỉ dùng các quy tắc deterministic, từ điển và đặc trưng ký tự; không bổ sung LLM hay mô hình thứ bảy.

**Phạm vi P0:** pipeline chuẩn hóa dùng chung cho post/comment, từ điển teencode tối thiểu đã duyệt, chính sách giữ từ mơ hồ, protected tokens, masking PII, unit tests, lưu version và một thực nghiệm so sánh bật/tắt teencode có kiểm soát. Từ điển mở rộng, contextual rules phức tạp và các feature ablation mở rộng là P1.

##### A. Các biểu diễn văn bản cần phân biệt

| Trường | Mục đích | Quyền sử dụng |
|---|---|---|
| `text` | Văn bản nguồn, không ghi đè | Raw nội bộ có kiểm soát |
| `match_text` | NFC + whitespace, dùng phát hiện duplicate trước split | Nội bộ; không dùng từ điển teencode hoặc thay tên bằng token trước khi so khớp |
| `text_display` | Văn bản đã ẩn danh, giữ cách viết gốc để đọc và đối chiếu | Website/API nếu an toàn |
| `text_basic` | NFC, whitespace, masking và các biến đổi cơ bản an toàn | Baseline huấn luyện; không mở rộng teencode |
| `text_clean` | `text_basic` + chuẩn hóa teencode đã duyệt theo cấu hình | Đầu vào Word/Char TF-IDF hoặc thống nhất với artifact |
| `normalization_features` | Tín hiệu số lần emoji, câu hỏi, viết hoa, kéo dài, URL/phone/tag, số rule match | Feature set tùy chọn; dạng số không âm, không chứa PII hay nhãn đích |

Hai file processed lưu `text_display`, `text_basic`, `text_clean` (theo policy hiện hành), các ID, nhãn nguồn, `created_at`, `split_group_id`, `split`, `preprocess_version`, `dictionary_version` và feature metadata cần thiết. Không xuất cột raw hoặc raw URL/phone/email ra dashboard. Với CV, nếu từ điển được xây từ dữ liệu, `text_clean` cho từng fold phải tạo lại bằng dictionary fold-local chứ không dùng sẵn cột đã chuẩn hóa bằng toàn bộ Train. Các artifact có thể lấy `text_basic` và chạy normalizer bên trong pipeline.

##### B. Thứ tự xử lý sau khi đã chia tập

```mermaid
flowchart TD
    A[Basic normalized text] --> B[Identify and protect spans; count style signals]
    B --> C[Mask PII and URLs / tags]
    C --> D[Apply audited context phrases]
    D --> E[Apply safe whole-token mappings]
    E --> F[Handle approved elongated variants]
    F --> G[Leave unknown and ambiguous tokens unchanged]
    G --> H[Finalize whitespace; preserve negations and emojis]
    H --> I[Tokenizer / word and character feature pipelines]
```

1. Chuẩn hóa NFC, whitespace và newline; không xóa dấu tiếng Việt hoặc dấu câu vô điều kiện. Tính tín hiệu viết hoa, ký tự lặp, emoji và dấu câu trên dạng văn bản cơ bản trước khi bị chuẩn hóa; không lưu PII gốc vào feature metadata.
2. Nhận diện và bảo vệ span: URL, email, phone/định danh được xác minh, tag, placeholder đã có, số tiền, mã học phần/ký hiệu kỹ thuật/đoạn code. Mask thông tin nhận diện trước khi áp dụng từ điển; không biến số tiền thành phone hoặc mở rộng substring trong mã môn. URL/tag/PII được thay bằng token loại thông tin; mã học phần không phải PII được giữ nguyên.
3. Áp dụng các quy tắc theo cụm từ đã kiểm chứng theo thứ tự ưu tiên, khớp cụm dài nhất trước. Context rule phải mô tả điều kiện đủ rõ, tránh giải nghĩa dựa vào một từ khóa mơ hồ ở xa. Nếu hai quy tắc xung đột hoặc không chắc nghĩa, giữ nguyên.
4. Áp dụng từ điển một-một trên token/cụm từ đầy đủ (Unicode-aware, không phân biệt hoa thường khi tra cứu). Không dùng `str.replace()` toàn chuỗi, không thay thế một phần của từ, mã môn, link, email hoặc token được bảo vệ. Các đích được xuất ở dạng canonical; từ không khớp giữ nguyên. Không tự động lặp rule trên chính kết quả vừa sinh; thiết kế ánh xạ để chuẩn hóa lần hai không thay đổi văn bản thêm.
5. Giảm kéo dài ký tự **chỉ** khi biến thể ánh xạ được vào từ whitelist/alias đã duyệt hoặc quy tắc cố định an toàn. Không tự động rút toàn bộ chữ đôi/lặp vì có thể làm sai tên riêng, mã, biểu cảm hoặc từ tiếng Anh.
6. Giữ nguyên token lạ và các trường hợp chưa kết luận. Giữ emoji, phủ định, dấu hỏi/chấm than, tiếng lóng, code-switching; tokenizer và feature extractor có thể giữ thêm unigram emoji/dấu câu hoặc đếm tín hiệu tương ứng. Lowercase (nếu dùng) thực hiện trong feature pipeline sau khi lưu tín hiệu viết hoa.
7. Chuẩn hóa khoảng trắng cuối, validate đầu ra không rỗng ngoài trường hợp đầu vào rỗng thực sự. Không xóa bình luận chỉ có emoji, `ké`, `chấm`, `ib` hoặc tag: chúng có thể là mẫu hợp lệ cho comment role/spam/sentiment.

##### C. Từ điển một-một (safe mappings)

Các ví dụ sau là danh sách seed dự kiến cho ngữ cảnh sinh viên, cần duyệt khi audit vào Train. Chỉ những biến thể có nghĩa ổn định trong domain mới được đưa vào `safe_mappings`; từ mơ hồ sang nhóm D hoặc giữ nguyên.

| Nhóm | Biến thể ví dụ | Canonical | Điều kiện |
|---|---|---|---|
| Phủ định | `ko`, `hok`, `khum`, `k0` | không | Khớp token đầy đủ; không suy diễn `k` thành không mọi nơi |
| Gọi cộng đồng | `mn`, `mng` | mọi người | Khớp token độc lập, không thay trong mã/tên |
| Xưng hô | `ae` | anh em | Sau khi xác nhận cách dùng domain; không thay trong mã/ký hiệu |
| Giao tiếp | `ib`, `inbox` | nhắn tin | Token độc lập; giữ tín hiệu `has_contact_term` nếu feature set hỗ trợ |
| Phản hồi | `rep` | trả lời | Sau khi xác nhận cách dùng giao tiếp; không xử lý span kỹ thuật |
| Học tập | `sv`, `gv` | sinh viên, giảng viên | Ánh xạ riêng từng token, không thay chữ bên trong mã |
| Đào tạo | `pđt`, `ctdt`, `cđr` | phòng đào tạo, chương trình đào tạo, chuẩn đầu ra | Duyệt danh sách alias và domain trước khi khóa dictionary |

Không đưa những cụm đã đúng chính tả như `học kỳ` vào dictionary nếu không cần chuyển dạng. Cần bổ sung biến thể không dấu (`pdt`, `cdr`...) chỉ khi kiểm tra ngữ cảnh Train cho thấy đủ an toàn; không tự bỏ toàn bộ dấu rồi mapping vì gây nhập nhằng.

##### D. Từ viết tắt đa nghĩa — context-aware rules

| Token | Các nghĩa có thể gặp | Quy tắc phiên bản 1 |
|---|---|---|
| `hp` | học phần / học phí | `đăng ký hp`, `rút hp` → học phần; `đóng hp`, `nộp hp` → học phí; ngoài cụm rõ nghĩa giữ nguyên |
| `đk` | đăng ký / điều kiện | `đk học phần`, `đk môn` → đăng ký; `đk tiên quyết` → điều kiện; standalone giữ nguyên |
| `đc`, `dc` | được / địa chỉ / ký hiệu | `có đc không`, `có đc ko` → có được không; `xin đc quán` chỉ mở rộng khi rule được duyệt là địa chỉ; chưa chắc giữ nguyên |
| `k` | không / nghìn / ký hiệu | Giữ `100k`, `k=5`, `KNN`; chỉ mở rộng trong cụm phủ định rõ nghĩa đã duyệt, không map toàn cục |
| `kt` | kiểm tra / kinh tế / kỹ thuật | Giữ nguyên nếu thiếu ngữ cảnh rõ nghĩa, bổ sung rule cụm từ sau khi audit |
| `ck` | cuối kỳ / chuyển khoản | `thi ck` → thi cuối kỳ; `chuyển ck` không tự sửa nếu chưa có rule chắc chắn; standalone giữ nguyên |
| `nch` | nói chuyện / nói chung | Giữ nguyên nếu mơ hồ; chỉ mapping theo cụm đủ rõ |
| `e` | em / tên biến, ký hiệu | Giữ nguyên mặc định; không thay trong `e=2.71`, email, code |
| `hông` | không theo cách nói / bộ phận cơ thể | Giữ nguyên mặc định; chỉ mở rộng trong cụm phủ định đã kiểm chứng |

Ví dụ `mn cho e hỏi khi nào đk hp được ko ạ?` có thể chuẩn hóa thành `mọi người cho e hỏi khi nào đăng ký học phần được không ạ?` **chỉ khi** rule cụm `đk hp → đăng ký học phần` đã duyệt; `e` được giữ vì mơ hồ. Không dùng nhãn topic/sentiment/role để quyết định nghĩa từ viết tắt.

##### E. Các trường hợp khác và chính sách bảo toàn tín hiệu

| Trường hợp | Ví dụ đầu vào | Hành vi mong muốn |
|---|---|---|
| Viết kéo dài | `kooooo`, `quáaaaa` | Ánh xạ `kooooo → không`, `quáaaaa → quá` nếu alias/rule whitelist được duyệt; giữ số lần kéo dài/độ dài trước chuẩn hóa |
| Viết hoa | `ĐỈNH QUÁ!!!` | Giữ từ nguyên nghĩa; lưu uppercase count/ratio và dấu than trước khi vectorizer lowercase |
| Cảm xúc & biểu cảm | `huhu 😭`, `haha :)))`, `❤️` | Giữ emoji/emoticon/tiếng cảm thán; không tự gán sentiment từ rule |
| Phủ định | `không vui`, `ko thích`, `chưa được` | Giữ từ phủ định và word n-gram; không dùng stopword list làm mất phủ định |
| Tiếng lóng & comment ngắn | `chấm`, `ké`, `hóng`, `flop`, `ib` | Giữ nội dung; `ib` có thể mở rộng theo safe mapping; không loại chỉ vì ngắn hoặc không có dấu |
| Lỗi gõ/văn bản không dấu | `hoc phi`, `dki`, lỗi chính tả chưa biết | Không tự phục hồi dấu/sửa chính tả nếu không chắc nghĩa; chỉ alias đã duyệt, còn lại Character TF-IDF |
| Code-switching | `deadline`, `pass`, `feedback`, `Python` | Giữ nguyên từ ngữ chuyên môn/tiếng Anh; không dịch tự động |
| Mã/ký hiệu | `CS101`, `KNN`, `C++`, `e=2.71` | Bảo vệ span kỹ thuật và mã; không thay substring teencode |
| Giá tiền/số | `100k`, `2tr`, `3.5 triệu`, `HK2` | Giữ nghĩa định lượng và ký hiệu; không biến `k` thành không, không nhầm giá tiền/mã học kỳ thành phone |
| URL | `https://example.com` | Thay `[URL]`, có thể giữ count/has_url, không lưu URL gốc trong processed/display/explanation |
| Số điện thoại/email | Phone/email mẫu giả lập | Thay `[PHONE]`/`[EMAIL]`; xác minh pattern và ưu tiên privacy, không log giá trị thật |
| Tag/định danh | `@someone`, `[TAG]`, tên định danh đã xác minh | Mask thành `[TAG]` hoặc `[USER]` theo loại; bảo vệ placeholder khỏi dictionary/token rewrite |
| Dấu câu & lặp punctuation | `???`, `!!!`, `...` | Giữ hoặc trích xuất count trước khi biến đổi; không biến câu hỏi thành câu kể |
| Khoảng trắng/ký tự vô hình | NFC/NFD, nhiều space, newline | NFC và collapse whitespace theo rule cố định; tránh xóa ký tự cần cho emoji kết hợp |
| Chỉ token đặc biệt | `[TAG]`, `[URL]`, `😂` | Giữ record hợp lệ; feature pipeline phải xử lý trường hợp vocabulary/row vector rỗng an toàn |
| OOV (out-of-vocabulary) | Teencode chưa gặp | Giữ nguyên, ghi thống kê OOV an toàn theo policy; char n-gram giúp giảm phụ thuộc từ điển nhưng không đảm bảo tự suy ra nghĩa |

Không tự động tạo nhãn cảm xúc, spam hoặc role dựa trên từ điển; các rule chỉ tiền xử lý, mọi nhãn đầu ra vẫn do mô hình dự đoán. Không đưa ID hoặc nhãn đích của entity vào model input vì mục đích normalization.

##### F. Dictionary contract và versioning

Tạo `configs/teencode.json` và `configs/preprocessing.yaml`. Từ điển phân nhóm safe mappings, contextual rules, elongated aliases và ambiguous/protected terms. Ví dụ format (minh họa, chưa phải dictionary đã kiểm định):

```json
{
  "dictionary_version": "1.0.0",
  "locale": "vi-VN",
  "domain": "HCMUTE student community",
  "safe_mappings": {
    "ko": "không",
    "hok": "không",
    "mn": "mọi người",
    "ib": "nhắn tin"
  },
  "contextual_rules": [
    {"id": "hp_enrollment", "pattern": "đăng ký hp", "replacement": "đăng ký học phần"},
    {"id": "hp_payment", "pattern": "đóng hp", "replacement": "đóng học phí"},
    {"id": "dk_course", "pattern": "đk hp", "replacement": "đăng ký học phần"}
  ],
  "ambiguous_tokens": ["hp", "đk", "đc", "dc", "k", "kt", "ck", "nch", "e", "hông"],
  "elongated_aliases": {"kooooo": "không", "quáaaaa": "quá"},
  "protected_placeholders": ["[URL]", "[PHONE]", "[EMAIL]", "[TAG]", "[USER]"]
}
```

```yaml
text_preprocessing:
  unicode_form: NFC
  collapse_whitespace: true
  anonymize: true
  teencode_enabled: true
  dictionary_path: configs/teencode.json
  match_mode: unicode_whole_token_or_phrase
  phrase_priority: longest_first
  unknown_token_policy: preserve
  ambiguous_token_policy: context_or_preserve
  repeated_char_policy: approved_alias_only
  preserve_negation: true
  preserve_emoji: true
  preserve_punctuation_signals: true
  protect_identifiers_and_amounts: true
```

- `normalizer.py` nhận text và config, trả text đã chuẩn hóa + feature flags/counts + rule IDs/version. Log debug mặc định không chứa text gốc, phone/email/URL hoặc các token nhận diện.
- Kiểm tra dictionary khi load: keys NFC/casefold cho tra cứu, unique keys/rule IDs, không có mapping vòng lặp hoặc tác động lên placeholders, không có safe mapping cho ambiguous token, rule context có thứ tự rõ ràng. Targets không bị xử lý lại bởi rule khác; bộ test idempotence xác minh toàn pipeline. Dictionary lỗi thì fail rõ ràng, không âm thầm thay đổi kết quả.
- Phân biệt từ điển seed cố định do nhóm định nghĩa trước thực nghiệm và từ điển mở rộng từ corpus. Từ điển mở rộng chỉ khai thác Train; khi sử dụng CV cho model selection, seed độc lập có thể dùng chung, còn rule học từ corpus phải xây trong fold train (hoặc quy trình train-only độc lập không sử dụng holdout của fold). Không mở Validation/Test để tìm alias rồi dùng chúng cho huấn luyện/tuning; nếu dictionary cập nhật sau khi mở Test, tạo version và đánh giá trên holdout mới phù hợp.
- Mỗi artifact lưu `preprocess_version`, `dictionary_version`, checksum của dictionary/config, `teencode_enabled` và tokenizer/vectorizer settings. Inference dùng đúng bundle đã fit, không tự đọc dictionary mới nhất để thay cho artifact cũ. Search index và query sử dụng cùng một normalization config/version riêng của search; rebuild index khi thay đổi version nếu cần.
- EDA Train: báo cáo coverage theo số token hoặc văn bản có rule match, số lần thay theo rule, tỷ lệ unresolved trong danh sách ambiguous/OOV, ví dụ đã ẩn danh, chênh lệch độ dài văn bản. Không công bố danh sách hiếm chứa thông tin nhận diện. Số liệu được sinh thật từ snapshot, không đặt tỷ lệ coverage giả định.

##### G. Character N-gram và thực nghiệm đối chứng

Character TF-IDF (2–5 ký tự, cấu hình thử nghiệm) học các mẫu ký tự mà không cần từ điển bao phủ mọi biến thể. Không xem đây là cơ chế tự dịch teencode; chất lượng phải đo. Word TF-IDF giữ ngữ nghĩa của từ đã chuẩn hóa, còn Char TF-IDF giúp xử lý OOV, lỗi gõ và teencode chưa duyệt. Có thể kết hợp `word + char` bằng sparse FeatureUnion; cả hai vectorizer fit trên cùng Train/fold train.

| Experiment | Biểu diễn văn bản | Features | Mục đích |
|---|---|---|---|
| TCN01 | `text_basic` (teencode OFF) | Word TF-IDF | Control P0 |
| TCN02 | `text_clean` (teencode ON) | Word TF-IDF | So sánh tác động riêng của normalization với TCN01 — P0 |
| TCN03 | `text_basic` | Character TF-IDF | Đối chứng về khả năng xử lý biến thể — P1 |
| TCN04 | `text_clean` | Character TF-IDF | So sánh với TCN03 để đo tác động normalization — P1 |
| TCN05 | `text_basic` | Word + Character TF-IDF | Hybrid control — P1 |
| TCN06 | `text_clean` | Word + Character TF-IDF | Hybrid + normalization — P1 |

So sánh cặp ON/OFF với cùng task, model family, grouped split, feature type, cấu hình hoặc tuning budget tương đương. P0 thực hiện tối thiểu TCN01/TCN02 trên ít nhất một task post và một task comment đã chốt trước trên Train/Validation (ưu tiên sentiment và comment role); nếu tài nguyên cho phép mở rộng cả sáu nhiệm vụ và sáu model. Chỉ dùng Validation chọn cấu hình; Test dùng cho cấu hình đã khóa và những đối chứng đã định nghĩa trước. Báo cáo Macro F1, per-class metrics, delta, ví dụ lỗi do normalize sai và nhóm văn bản có/không chứa teencode. Việc normalization không cải thiện hoặc làm giảm hiệu suất là kết quả hợp lệ; chọn biến thể thắng theo protocol, không bắt buộc bật teencode cho mọi model nếu Validation cho thấy có hại.

Các run vẫn thuộc sáu model families và 36 cặp model–task cuối; normalization variants tạo thêm experiment runs, không tạo thuật toán mới.

##### H. Unit tests và acceptance

Tất cả input dưới đây là fixture giả lập, không trích thông tin nhận diện từ dataset. Expected output dựa trên dictionary seed và rule context đã khai báo; nếu cập nhật dictionary, phải cập nhật test có lý do cùng version.

| Input fixture | Expected behavior |
|---|---|
| `MN ko biết` | `mọi người không biết` khi safe mappings bật |
| `đăng ký hp` / `đóng hp` | `đăng ký học phần` / `đóng học phí` |
| `hp`, `kt`, `ck`, `e` độc lập | Giữ nguyên vì mơ hồ |
| `100k`, `CS101`, `KNN`, `e=2.71`, `token` | Giữ nguyên; không thay substring `ko`/`k`/`e` trong token khác |
| `ib nhé` | `nhắn tin nhé` với dictionary ON, `ib nhé` với OFF |
| `kooooo 😭!!!` | `không 😭!!!` theo alias đã duyệt; feature flags ghi nhận kéo dài, emoji và dấu than |
| `huhu 😂`, `ké`, `chấm`, `hóng` | Giữ tín hiệu, không lọc record vì ít token |
| `https://example.com`, `user@example.com`, phone fixture | Mask đúng loại, từ điển không tác động lên `[URL]`/`[EMAIL]`/`[PHONE]` |
| `[TAG]`, `[EMAIL]`, `@someone` | Placeholder cũ không biến dạng; tag mới được mask |
| Nội dung NFC/NFD và nhiều whitespace | Cùng canonical basic output; không phá dấu tiếng Việt |
| Token chưa có trong dictionary | Giữ nguyên, không raise lỗi chỉ vì OOV |
| Text đã normalize lần một | Normalize lần hai không đổi text canonical (feature flags của lần xử lý đầu được lưu riêng) |

Kiểm thử integration: cùng text/config/version trả cùng canonical text ở train và inference; dictionary OFF không mở rộng teencode nhưng vẫn mask PII và chuẩn hóa cơ bản; artifact cũ không thay đổi khi dictionary mới được cập nhật; search query/index sử dụng config khớp. Test coverage này là một phần AC04/AC06 và không yêu cầu tăng accuracy bắt buộc.

#### 4.1.2. Plan triển khai Data Preparation — đã chốt

Các phase dưới đây là phân rã riêng của giai đoạn data preparation (không thay thế master roadmap P01–P07 tại mục 12). Toàn bộ dữ liệu gốc và nhãn nguồn không được sửa.

| Phase | Công việc | Deliverable |
|---|---|---|
| DP01 | Xuất snapshot, kiểm định schema/ID/labels/date, EDA | SHA-256, `reports/data_audit.json`, HTML EDA |
| DP02 | NFC/whitespace trước dedup; tạo `match_text` nội bộ | Deterministic matching pipeline |
| DP03 | Exact/near-duplicate; review candidate; tạo groups | `duplicate_candidates.csv`, `configs/duplicate_decisions.csv`, `duplicate_report.csv` |
| DP04 | Group-aware stratification 70/15/15, seed 42, cân bằng cả sáu nhiệm vụ | `split_manifest.csv`, `split_report.json`, CV manifest trong Train |
| DP05 | Mask PII, xử lý marker, teencode và contextual abbreviations chỉ duyệt từ Train | `teencode.json`, `text_display/basic/clean`, normalization report |
| DP06 | Đánh dấu low-signal; giữ dữ liệu, cấu hình ablation train-only | `is_low_signal`, `low_signal_reason`, `train_eligibility.csv` |
| DP07 | Đặc trưng phụ nonnegative; BoW, word/char/hybrid TF-IDF; fit Train-only | 4 vectorizer bundles, sparse feature matrices và row manifests |
| DP08 | Export dữ liệu đã xử lý và kiểm tra toàn bộ | 2 CSV processed, audit/leakage/feature reports, notebooks, unit tests |

**Low-signal policy đã chốt:** phân loại `punctuation_only`, `marker_only`, `bump_only`; giữ nguyên mẫu `ké`, `chấm`, `ib`, emoji hoặc biểu cảm có nội dung. Không xóa record chỉ vì ngắn hoặc chỉ có marker. LS01 là baseline dùng tất cả mẫu hợp lệ; LS02 là tập lựa chọn tùy task chỉ loại punctuation/bump trong Train cho sentiment/topic/role; giữ marker, giữ toàn bộ cho spam và giữ nguyên Validation/Test. Có thể khảo sát giảm trọng số thay cho loại bỏ sau này. Lưu danh sách eligibility, không tạo dataset test lọc dễ hơn. Các thí nghiệm LS01/LS02 là P1 cùng model training, chưa đo hiệu suất.

**Marker policy:** giữ `[TAG]`, `[IMAGE]`, `[PHONE]`, `[EMAIL]`, `[URL]`, `[USER]` dưới dạng protected token; tokenizer không tách chúng thành từ thường. Marker `IMAGE` phản ánh có hình, không suy diễn nội dung hay sử dụng OCR từ ảnh không có trong dataset. Tạo `tag_count`, `has_image`, `phone_count`, `has_phone`, `has_email`, `has_url`, `url_count`; có thể đối chứng loại marker khỏi word vocabulary nhưng giữ features ở P1. Masking theo regex không bảo đảm bắt hết tên riêng, cần privacy review trước công bố.

**Teencode chính thức:** `configs/teencode.json` v1.0.0 giữ seed và các alias đã rà trong Train; thêm `mik`, `cmt`, `bth`, `lm`, `đki`, `đky`, `dki` và các trường hợp đủ rõ; `mk`, `j`, `e`, `bn`, `v/z`, `đc/dc`, `k`, `hp/đk` được xử lý theo cụm cụ thể hoặc giữ nguyên. Ví dụ `cho e hỏi → cho em hỏi`, `cho mk xin → cho mình xin`, `các bn → các bạn`, `sao v ạ → sao vậy ạ`, `là đc → là được`, `k đc đâu → không được đâu`. Không mapping global các token đa nghĩa. Đặc tả minh họa ở mục 4.1.1 không thay thế dictionary runtime. Các rule corpus-reviewed có provenance; khi dùng CV, chỉ dùng seed độc lập hoặc xây dictionary trong fold train, không dùng sẵn `text_clean` được tạo bởi full-train corpus-derived dictionary cho CV.

**Đặc trưng phụ thực tế:** `char_count`, `word_count`, `question_count`, `exclamation_count`, `emoji_count`, `has_price`, `has_phone`, `phone_count`, `has_url`, `url_count`, `has_email`, `tag_count`, `has_image`, `uppercase_ratio`, `elongated_word_count`, `teencode_match_count`, `negation_count`, `has_contact_term`. Tính từ text trước/sau normalize theo đúng ngữ nghĩa, lưu nonnegative; scaler fit riêng trên Train. Dùng Unicode-aware tokenizer baseline, chưa tách từ bằng Underthesea. Không dùng ID, split hay nhãn trong vector.

#### 4.1.3. Kết quả thực thi của snapshot hiện tại

| Entity | Train | Validation | Test | Tổng |
|---|---:|---:|---:|---:|
| Post | 667 | 141 | 145 | 953 |
| Comment | 2.300 | 475 | 459 | 3.234 |

- 33 duplicate candidates đã rà soát, 31 liên kết được chấp nhận, 2 bị từ chối vì câu cảm ơn/câu hỏi phổ biến. 934 `split_group_id`, nhóm lớn nhất 6 post, không có group lớn vượt ngưỡng review. Không xóa record chỉ vì trùng text; raw và nhãn được bảo toàn.
- Post Sentiment: 864 neutral, 81 negative, chỉ 8 positive. Positive phân bố Train/Validation/Test = 5/1/2. Cần bổ sung dữ liệu thực, báo cáo độ bất định và tránh kết luận quá mức về lớp hiếm. Tất cả lớp của cả sáu nhiệm vụ có support trong từng split; 3-fold manifest theo task được tạo trong Train, mọi nhóm trong fold không giao nhau.
- 387 post và 591 comment có ít nhất một normalization rule match; 1 post và 344 comment flagged low-signal sau masking. LS02 dự kiến loại riêng 153 comment Train kiểu punctuation/bump khi chạy các task phù hợp; baseline vẫn giữ toàn bộ 4.187 mẫu, không lọc Validation/Test hoặc spam.
- 4 vectorizer bundles (2 entities × basic/teencode) và 60 sparse matrices gồm BoW, Word TF-IDF, Char TF-IDF, Hybrid, Hybrid+Meta. Fit vectorizer/scaler chỉ trên Train, transform Validation/Test. Corpus vocabulary, IDF, scaler và row ordering được kiểm định từ Train. Context feature xây bên trong supervised experiment khi join `post_id`, không dùng ground-truth post labels. Các artifact hiện tại không phải CV-ready nếu dùng để fit trực tiếp trong fold; phải refit theo fold train.
- Leakage kiểm tra: 0 `post_id`/`split_group_id` overlap, 0 accepted duplicate edge xuyên split, nguyên 2 checksum raw. Có 3 nhóm exact text dài đã normalize/mask xuất hiện xuyên split: generic gratitude, contact template và marker-only structure; đã rà soát, ghi ngoại lệ và entity IDs trong `leakage_report.json`, không gọi là substantive duplicate. Kiểm tra chỉ bao phủ exact/near-duplicate theo policy, không khẳng định bắt mọi paraphrase.
- Kiểm thử 15 unit tests (NFC, mapping context, marker/PII, idempotence, low-signal, duplicate grouping, fit guard, seed-only dictionary cho CV, raw checksum) pass; privacy regex scan không phát hiện phone/email/URL hoặc chuỗi chữ số dài còn sót theo pattern đã kiểm tra. Tên riêng/ngữ cảnh định danh vẫn cần review thủ công trước public release.
- Helper `cv_fold_rows(entity, task_id, fold)` tái tạo text dùng dictionary seed độc lập chỉ từ `text_basic`, đánh dấu holdout fold `cv_validation` để fit guard từ chối; `join_comment_context` chỉ nối text post, kiểm tra cùng split/group và không đưa post labels vào input. Dùng task IDs theo mục 3.1.
- Outputs: `data/interim/{posts,comments}_cleaned.csv`, `data/processed/{posts,comments}_processed.csv`, `data/splits/{split_manifest,cv_manifest,train_eligibility}.csv`; `reports/{data_audit,split_report,normalization_report,feature_report,leakage_report}.json`, duplicate CSV reports, `reports/data_audit.html`; notebooks và `artifacts/features/`.
- Reproduce theo `README.md`: CLI `audit`, `split`, `process`, `feature_pipeline`, `verify`, `unittest`, `report`. Notebook cells là hướng dẫn chạy trên kết quả đã xuất. Dataset này đã được chuẩn bị cục bộ; chưa training classifier hoặc đánh giá TCN/LS/ML performance.

### 4.2. Data splitting chống leakage

- Tỷ lệ đề xuất: 70% Train / 15% Validation / 15% Test theo nhóm bài viết, không phải chia từng bình luận ngẫu nhiên.
- Mỗi `post_id` chỉ thuộc đúng một split, tất cả comments của nó theo cùng split. Duplicate/near-duplicate xuyên post chỉ tạo liên kết theo chính sách mục 4.2.1. `split_group_id` kết hợp nhóm post và các liên kết duplicate hợp lệ còn lại; mọi thành viên của một `split_group_id` nằm cùng split.
- Kiểm tra số lượng từng lớp sau khi chia cho cả sáu task; sử dụng seed cố định, lưu manifest, thử phân bổ ở cấp group nếu lớp quá hiếm. Không lấy Test để tùy chỉnh split theo metric.
- Mọi mô hình cùng task phải dùng cùng danh sách record và split để so sánh công bằng. Nếu label thiếu, lọc nhất quán theo task; không điền bằng dự đoán.
- Dùng GroupKFold hoặc StratifiedGroupKFold trong Train khi phù hợp, với `groups=split_group_id` (không chỉ `post_id`); kiểm tra từng fold có đủ lớp và không cắt các nhóm duplicate được chấp nhận. Nếu không đủ, giảm số fold hoặc điều chỉnh protocol có ghi nhận.
- Class weighting hoặc resampling chỉ áp dụng trên train/fold train. Không resample Validation/Test.
- Chốt pipeline bằng Validation; có thể refit cấu hình đã khóa trên Train + Validation sau khi chọn xong, rồi đánh giá trên Test một lần, ghi rõ chính sách refit. Nếu dùng tách calibration thì bảo đảm phần calibration độc lập với phần fit.

#### 4.2.1. Duplicate policy — chống gom nhóm dây chuyền

Bình luận ngắn/boilerplate như `chấm`, `ib`, `ké`, `hóng`, `[TAG]` hoặc emoji thường xuất hiện độc lập ở nhiều bài. Không được nối các post chỉ vì có những comment như vậy. Phân biệt bản ghi crawl trùng, nội dung lặp hợp lệ và nội dung đủ giống để tạo rủi ro leakage.

| Loại candidate | Chính sách |
|---|---|
| Trùng ID | Kiểm tra bản ghi crawl trùng. Giữ một bản nếu xác nhận là cùng entity; nếu dữ liệu/nhãn mâu thuẫn, đánh dấu issue và rà soát thay vì tự chọn. |
| Cùng text, khác ID trong cùng post | Không mặc định xóa: có thể là bình luận độc lập hợp lệ. Chỉ dedup khi có bằng chứng cùng bản ghi; nếu giữ, đã nằm cùng group post. |
| Post trùng hoặc gần trùng | Kiểm tra trên `match_text`, duyệt candidate theo độ tương đồng và nội dung; post quá ngắn/mẫu phổ biến cần rà soát trước khi nối. |
| Comment ngắn xuyên post | Nếu không đủ cả ngưỡng ký tự và token, giữ bản ghi hợp lệ nhưng không tạo cạnh duplicate xuyên post. |
| Comment dài xuyên post | Chỉ xét khi cả hai comment đạt ngưỡng, không thuộc boilerplate đã xác nhận; exact match hoặc near-duplicate đạt ngưỡng tạo candidate cần kiểm định. |
| Boilerplate / text xuất hiện rộng | Đánh dấu template candidate dựa trên tần suất post khác nhau; loại khỏi việc tự động nối nhóm sau khi xác minh là mẫu chung, không loại khỏi dataset chỉ vì xuất hiện nhiều. |

Ngưỡng cấu hình khởi điểm (phải kiểm tra trong Data Audit, ghi version và khóa trước khi chia/evaluate Test):

```yaml
duplicate_detection:
  normalize_before_matching: true
  normalization: nfc_whitespace
  min_comment_chars: 20
  min_comment_tokens: 5
  similarity_method: char_trigram_jaccard
  near_duplicate_similarity: 0.90
  common_text_review_min_distinct_posts: 5
  ignore_common_short_comments: true
  review_large_clusters: true
  review_cluster_min_posts: 20
  review_cluster_fraction_of_posts: 0.05
```

- Ngưỡng độ dài tính trên `match_text` với token tách theo khoảng trắng, yêu cầu đồng thời ≥ 20 ký tự và ≥ 5 token cho liên kết comment xuyên post. Jaccard của tập character 3-grams áp dụng cho candidate đủ dài; exact match dùng so sánh trực tiếp. Các ngưỡng là giả thuyết kỹ thuật ban đầu, không phải kết quả thực nghiệm.
- Tần suất ≥ 5 post khác nhau chỉ bật cờ rà soát boilerplate, không tự động bỏ qua nội dung dài có khả năng trùng thực. Có thể rà soát ngữ cảnh post và mẫu template; không dùng nhãn đích, metric Test hoặc ground truth tương lai để quyết định cạnh.
- Tạo đồ thị ở cấp `post_id`: chỉ cạnh duplicate xuyên post đã được chấp nhận mới nối hai post. Lấy connected components làm `split_group_id`, bao gồm comment theo post; similarity qua chuỗi A–B–C không chứng minh A và C gần nhau.
- Trước khi chốt components, rà soát nhóm có ≥ 20 post **hoặc** chiếm ≥ 5% số post, các bridge edges/candidate chung có bậc cao và các nhóm thiếu tính đồng nhất. Gỡ cạnh khi có lý do xác minh đó là false-positive (ví dụ template chung hoặc match không mang nội dung). **Không cắt tùy tiện một cạnh duplicate hợp lệ để đạt tỷ lệ 70/15/15.** Nếu component lớn thực sự hợp lệ, giữ nguyên và điều chỉnh protocol hoặc báo blocked nếu không thể chia đủ lớp; ghi lý do.
- Lưu exact/near match decisions, score, rule version, candidate type, lý do bỏ cạnh và group sizes. Sau split, xác nhận không có `post_id` hoặc `split_group_id` giao nhau giữa các tập và không có accepted duplicate edge xuyên split. Báo cáo riêng sự lặp lại của comment ngắn/template đã được phép giữ; chúng không bị coi là duplicate leakage mặc định.
- Chạy unit tests với NFC/khoảng trắng khác nhau, comment ngắn lặp ở nhiều post, hai bản sao dài, boilerplate phổ biến, chuỗi A–B–C và component lớn. Test phải xác nhận kết quả nhất quán và có log quyết định trước khi training.

### 4.3. Context-aware comment classification

So sánh có kiểm soát:

- A: chỉ sử dụng `comment.text`.
- B: sử dụng `comment.text` và `post.text`, tách thành trường riêng hoặc có marker rõ ràng.

Thực nghiệm `comment_role` là P0 (AC14); nếu còn thời gian (P1) mở rộng sang comment sentiment và spam. Hai phương án sử dụng cùng thuật toán, split, tiêu chí đánh giá và tuning budget. Khi triển khai B, context bắt buộc hoặc phải có artifact fallback A được registry khai báo. Không bổ sung `post.topic`, `post.sentiment` là nhãn gốc vào đặc trưng inference.

### 4.4. Quy trình experiment

1. Huấn luyện cấu hình cơ sở trên sáu task bằng cả sáu thuật toán.
2. Khảo sát feature variants trên Validation theo ngân sách, ưu tiên phương án hiệu quả thay vì Cartesian product không giới hạn.
3. Tuning hyperparameters bằng GridSearchCV/RandomizedSearchCV với group-aware folds hoặc Validation cố định.
4. Thực nghiệm context-aware và xử lý mất cân bằng.
5. Chọn cấu hình từng model–task bằng Validation (Macro F1 chính); freeze feature/preprocess/hyperparameters trước khi mở Test.
6. Đánh giá 36 cấu hình cuối trên Test. Lưu predictions từng record và report đầy đủ. Không lựa chọn model thắng bằng Test; leaderboard Test mang tính báo cáo.
7. Xuất pipeline, label mapping, cấu hình và metadata vào Model Registry.

Không thêm thuật toán thứ bảy. Có thể ghi tỷ lệ lớp lớn nhất như một mốc tham chiếu thống kê đơn giản, không coi là họ model bổ sung trong sản phẩm.

### 4.5. Không gian tuning tham khảo

| Model | Search space ban đầu |
|---|---|
| Naive Bayes | `alpha ∈ {0.1, 0.5, 1, 2}`, `fit_prior ∈ {true,false}` |
| Logistic Regression | `C ∈ {0.1, 1, 10}`, `class_weight ∈ {null, balanced}`, max_iter đủ hội tụ |
| Linear SVM | `C ∈ {0.1, 1, 10}`, `class_weight ∈ {null, balanced}` |
| KNN | `n_neighbors ∈ {3, 5, 7, 11}`, `weights ∈ {uniform,distance}`, cosine/euclidean |
| Decision Tree | `max_depth ∈ {10, 20, null}`, `criterion ∈ {gini, entropy}`, `min_samples_leaf ∈ {1, 3, 5}` |
| Random Forest | `n_estimators ∈ {100, 200}`, `max_depth ∈ {20, null}`, `max_features ∈ {sqrt, log2}`, `min_samples_leaf ∈ {1, 3}` |

Các tập giá trị trên là đề xuất, giới hạn theo kích thước dữ liệu và RAM/CPU. Không dùng K lớn hơn số mẫu train. Ghi lại các cấu hình được thử, lỗi hội tụ, thời gian và cấu hình thắng.

## 5. Đánh giá, tái lập và lưu artifact

### 5.1. Metrics bắt buộc cho mỗi experiment cuối

| Nhóm | Thông số |
|---|---|
| Tổng thể | Accuracy, Macro Precision, Macro Recall, Macro F1, Weighted F1 |
| Theo lớp | Precision, Recall, F1, Support; lưu tên lớp theo label mapping |
| Lỗi | Confusion matrix (count + normalized), confusion pairs, sample predictions sai |
| Binary spam | Precision/Recall/F1 lớp spam, ROC-AUC và AP/PR-AUC khi có score phù hợp |
| Hiệu năng | Fit time, inference latency p50/p95, model/pipeline size, feature dimension |
| Tuning | CV mean/std hoặc validation score, các trial, hyperparameter thắng |

Macro F1 là tiêu chí chính do nguy cơ mất cân bằng; spam recall và answer recall được báo cáo riêng như metric phụ. Với ROC/PR đa lớp chỉ hiển thị khi triển khai one-vs-rest đúng cách và có score phù hợp. Với lớp không có support, metric không xác định phải được xử lý rõ ràng và không diễn giải như kết quả hoàn chỉnh.

**Score policy:** `predict_proba` không mặc định là xác suất đã hiệu chỉnh. Với LinearSVC mặc định hiển thị `decision_score`, không biến thành phần trăm. Chỉ hiển thị confidence dạng xác suất đã hiệu chỉnh khi có quy trình calibration được đánh giá độc lập và metadata mô tả. Không so sánh trực tiếp raw scores khác thang đo giữa các thuật toán.

Đo latency trên cùng thiết bị, cấu hình thread, batch size và warm-up; phân biệt thời gian load artifact với thời gian inference. Nếu đủ dữ liệu, báo cáo độ bất định bằng group bootstrap hoặc group CV để tránh kết luận từ chênh lệch rất nhỏ.

### 5.2. Registry contract

Mỗi `run_id` duy nhất có metadata tối thiểu:

```json
{
  "run_id": "example-run-untrained",
  "model_id": "svm",
  "task_id": "post_topic",
  "model_version": "0.1.0",
  "dataset_version": "pending-audit",
  "split_version": "pending",
  "preprocess_version": "pending",
  "dictionary_version": "pending",
  "teencode_enabled": true,
  "feature_id": "tfidf_word",
  "context_required": false,
  "seed": 42,
  "hyperparameters": {"C": 1.0},
  "labels": [],
  "metrics": {"validation": null, "test": null},
  "artifact_path": null,
  "status": "planned"
}
```

Đây là contract ví dụ, không phải artifact đã tạo. Khi chạy thật cần thêm package versions, Git commit nếu có, dataset checksum, sample counts, feature dimension, hardware, timestamp, tuning budget, paths và checksum artifact.

| Artifact | Nội dung |
|---|---|
| `pipeline.joblib` | Preprocessor + vectorizer + classifier, fit từ data hợp lệ |
| `metadata.json` | Registry metadata, hyperparameters, label map |
| `metrics.json` | Validation/Test, per-class, confusion matrix, times |
| `predictions.parquet` | `entity_id`, `post_id`, `true_label`, `predicted_label`, score type, split |
| `trials.parquet` | Hyperparameter/feature trials, validation scores và thời gian |
| `explanations.json` | Model-specific feature/coefficient statistics |

Chỉ load joblib từ artifact đã tạo trong project và kiểm tra checksum; không load artifact do người dùng web upload. Registry không trả đường dẫn nội bộ nhạy cảm ra client. Không sửa run đã công bố; run mới có ID mới.

### 5.3. Câu hỏi nghiên cứu

- RQ01: Trong sáu thuật toán, thuật toán nào phù hợp từng task?
- RQ02: BoW, word TF-IDF, char TF-IDF và hybrid khác nhau thế nào?
- RQ03: Mất cân bằng và class weighting ảnh hưởng các lớp như thế nào?
- RQ04: Context bài viết có cải thiện phân loại comment role không?
- RQ05: Độ trễ, dung lượng và hiệu suất phân loại đánh đổi như thế nào?
- RQ06: Lọc spam, ưu tiên comment trả lời và tìm kiếm trên comment hỗ trợ truy hồi ra sao?
- RQ07: Chuẩn hóa teencode/viết tắt có giúp cải thiện Macro F1 và các lớp thiểu số, so với giữ nguyên teencode và sử dụng đặc trưng Word/Character TF-IDF không?

Kết quả có thể không đúng kỳ vọng ban đầu. Báo cáo cả trường hợp hiệu suất giảm; không chọn lọc chỉ số để chứng minh giả thuyết.

## 6. Search Engine

### 6.1. Luồng truy vấn

1. Chuẩn hóa câu hỏi người dùng bằng pipeline tìm kiếm versioned.
2. Vector hóa query và tìm tương đồng cosine trên index post và index comment.
3. Tổng hợp comment matches về post tương ứng qua `post_id`, tránh lặp post trong kết quả.
4. Xếp hạng theo độ tương đồng query–post và query–comment; có thể boost `answer` và giảm/ẩn spam bằng cấu hình rõ ràng.
5. Trả top-K bài viết, matched snippets, bình luận liên quan, metadata, nguồn nhãn và điểm liên quan (không gọi là xác suất đúng).

Index truy hồi có thể fit trên kho tài liệu được phép tìm kiếm, độc lập với vectorizer của model phân loại. Không dùng nội dung hoặc nhãn của tập query đánh giá để tối ưu trên test. Các nhãn dùng để lọc có thể là ground truth đối với bản dữ liệu đã gán nhãn, hoặc predictions từ artifact đã chỉ định; phải ghi rõ `label_source`.

### 6.2. Ranking và đánh giá retrieval (P0 — AC11)

- So sánh tìm theo post-only, post + comment và post + comment + role/spam boost.
- Điểm ranking kết hợp cần có trọng số cấu hình, chuẩn hóa điểm có dấu/scale rõ ràng, được chọn trên query development set.
- Xây dựng bộ câu hỏi độc lập, ưu tiên câu hỏi thực tế của sinh viên; người đánh giá gán relevance (0/1/2) cho post và comment, ghi nguồn/cách pooling.
- Tách development queries và test queries; đo MRR@K, nDCG@K, Precision@K; chỉ báo cáo Recall@K nếu ground truth đủ để tính.
- Thông báo khi không đủ bằng chứng hoặc không tìm thấy kết quả, không tự bịa câu trả lời. `answer` chỉ là vai trò, không xác nhận thông tin chính thức của trường.

## 7. Architecture và công nghệ

```mermaid
flowchart TD
    A[Google Sheets: Post + Comment] --> B[Versioned CSV snapshot]
    B --> C[Data pipeline & grouped splits]
    C --> D[ML experiments: 36 model-task pairs]
    D --> E[Model and experiment registry]
    B --> F[Anonymized data store and search index]
    E --> G[FastAPI: inference and metrics]
    F --> G
    G --> H[Next.js web app]
    H --> I[Smart Search]
    H --> J[Prediction Playground]
    H --> K[Model Lab and Reports]
    H --> L[Dataset & Community Analytics]
```

| Thành phần | Công nghệ dự kiến |
|---|---|
| Training & data | Python, Pandas, NumPy, Scikit-learn, SciPy |
| NLP | Regex, Unicode normalization, Underthesea tùy thực nghiệm |
| Artifact | Joblib, JSON, Parquet; registry file + SQLite |
| Backend | FastAPI, Pydantic |
| Frontend | Next.js, TypeScript, Tailwind CSS, shadcn/ui |
| Chart | Recharts / Plotly cho các visualization đặc thù |
| Storage | SQLite; không cần PostgreSQL ở phiên bản demo |
| Search | Scikit-learn TF-IDF + cosine; BM25 optional |
| Test | Pytest, frontend tests, integration smoke tests |

Backend không train model trong request. Training chạy offline bằng CLI, version artifacts sau đó reload registry. Demo mặc định chạy cục bộ; chỉ triển khai công khai sau khi xác nhận xử lý dữ liệu và quyền truy cập phù hợp. Không cần GPU cho phạm vi sáu thuật toán truyền thống.

## 8. Đặc tả website

Ngôn ngữ giao diện ưu tiên tiếng Việt, giữ tên thuật toán và metrics bằng tiếng Anh. Thiết kế dashboard hiện đại, responsive, light/dark theme, sidebar desktop và navigation gọn trên mobile. Mọi chart, bảng và KPI phải lấy số liệu thực từ API; có empty/loading/error states. Không dùng dữ liệu minh họa như kết quả thật.

### 8.1. Sitemap

| Route | Màn hình | Mục tiêu |
|---|---|---|
| `/` | Overview | Tổng quan dữ liệu, task, model, kết quả |
| `/search` | Smart Search | Truy hồi bài và bình luận |
| `/playground` | Prediction Playground | Kiểm thử nhiều model và nhiều task |
| `/analytics` | Community Analytics | Thống kê cộng đồng |
| `/datasets` | Dataset Explorer | Raw đã ẩn danh, clean, split, labels |
| `/models` | Model Lab | Leaderboard, matrix, compare |
| `/models/[runId]` | Model Detail | Chi tiết model artifact |
| `/evaluation` | Evaluation Reports | Metrics, errors, experiments, export |

### 8.2. FR-01 — Overview

- KPI: số post, comment, task, family, cặp model–task hoàn tất, số run, dataset/version đang sử dụng.
- Hiển thị best model từng task đã chọn bằng Validation, kèm validation và test metrics phân biệt rõ.
- Tổng quan phân bố nhãn, trạng thái registry, các liên kết đến Search/Playground/Model Lab.
- Không hard-code số lượng mẫu, tỷ lệ spam hoặc metric.

### 8.3. FR-02 — Smart Search

- Input câu hỏi tự nhiên, debounce/submit, Top-K và filter topic/sentiment/spam.
- Chọn nguồn nhãn `gold` hoặc model predictions có sẵn; rõ version/policy.
- Kết quả card hiển thị bài viết + snippet, normalized relevance score, labels, thời gian, matched comments, danh sách bình luận phân trang.
- Tùy chọn ưu tiên answer, ẩn spam (không xóa dữ liệu), chuyển giữa search modes hiện có.
- Trạng thái empty/no relevant result và lỗi backend. Nguồn là nội dung cộng đồng, không phải xác minh chính thức.

### 8.4. FR-03 — Prediction Playground

- Chế độ Post, Comment, hoặc Thread. Thread nhận một post và danh sách comments nhập thủ công hoặc import CSV hợp lệ.
- Chọn 1–6 model families, chế độ best-per-task, lựa chọn artifact version hoặc context variant đã có.
- Bảng kết quả mỗi row là model family; columns là ba task, nhãn, score type/value khi có, thời gian inference, run/version.
- Với Thread: một bảng prediction của post và mỗi comment có bảng riêng; expand/collapse; tổng hợp số model đồng thuận, nhãn bất đồng.
- Cho phép so sánh văn bản gốc đã ẩn danh / normalized; hiện đặc trưng ảnh hưởng khi model hỗ trợ.
- Trường context_required báo thiếu context hoặc sử dụng fallback artifact có khai báo, không âm thầm đổi mô hình.
- Batch export CSV có ID tạm, model, task, nhãn, score type, runtime, version. Không lưu hoặc tự gán ground truth cho dữ liệu mới.

**Wireframe logic:**

```text
Prediction Playground
  [Post | Comment | Thread]       [Single | Compare | Best per task]
  [Input text]                    [Optional post context / comments]
  Models: [NB] [LR] [SVM] [KNN] [DT] [RF]     [Analyze]
  Results: Model | Topic/Role | Sentiment | Spam | Latency | Run
  Agreement: per-task consensus + disagreement details
  [Explain prediction] [Inspect features] [Export CSV]
```

### 8.5. FR-04 — Community Analytics

- Filters theo thời gian, topic, sentiment, spam, comment role và nguồn nhãn.
- KPIs số bài, bình luận, bình luận/post, tỷ lệ spam, tỷ lệ answer, nhãn chưa biết.
- Biểu đồ phân bố nhãn, top topics, timeline, topic × sentiment, topic × spam, comment role × sentiment, thread activity.
- Tách rõ nhãn gốc và nhãn dự đoán theo model/version; mẫu số của tỷ lệ phải hiển thị hoặc giải thích.
- Khi dùng prediction cho dữ liệu mới, gắn provenance; không ngầm trộn nguồn khác nhau.

### 8.6. FR-05 — Dataset Explorer

- Hai tab Post/Comment, search, pagination, filter labels, xem nhóm theo `post_id`.
- Data audit report: label counts, missing/duplicate/orphans, textual length distribution, thread size, split distribution, dataset hash/version.
- Xem `text_display`, `text_basic`, `text_clean`, rule IDs/counts và dictionary version, minh họa sparse features/top tokens; không gửi dữ liệu nhận diện gốc cho client.
- Hiển thị kết quả split theo record, `post_id` và `split_group_id`; xác nhận intersection bằng 0, không có cạnh duplicate được chấp nhận xuyên split; tổng hợp thống kê cluster review mà không tiết lộ PII.
- Nếu có nhãn thiếu hoặc lỗi, hiển thị trạng thái và danh sách issue, không tự sửa từ web.

### 8.7. FR-06 — Model Lab

**Leaderboard:** task selector, dataset/split/feature/run filter, Validation/Test selector; sort theo Accuracy, Macro F1, Weighted F1, Recall trọng tâm, latency, fit time và model size. Gắn cờ best-on-validation và trạng thái thiếu run.

**Model × Task Matrix:** 6 hàng model × 6 cột task, mỗi ô chọn metric (Macro F1 mặc định). Click vào ô để mở đúng run; missing/failed run không hiển thị giá trị 0 giả.

**Model Comparison:** chọn 2–6 model families trên cùng task và protocol; grouped bars/heatmap, bảng delta so với model tham chiếu; so sánh F1–latency hoặc F1–size; context/feature/weighting comparisons theo experiment groups.

**Model Detail:**

| Section | Nội dung |
|---|---|
| Overview | Model, task, algorithm description, input cases, version |
| Training Configuration | Param thực tế, preprocessing, vectorizer, vocabulary dimension, seed, split counts |
| Evaluation | Validation/Test metrics, classification report, confusion matrix, curves phù hợp |
| Efficiency | Fit and inference time, model/pipeline size, môi trường benchmark |
| Parameters & Explainability | Thông số riêng từng thuật toán ở mục 3.2, top features theo lớp |
| Error Analysis | Các mẫu đoán sai, true vs predicted, context, filter confusion pair |
| Provenance | Experiment ID, artifact checksum, data/version, trạng thái |

Không hiển thị toàn bộ hàng chục nghìn coefficients cùng lúc; dùng top-N, pagination/selection và export. Naive Bayes dùng class-specific log-probabilities/chênh lệch log probability; LR/SVM dùng trọng số có dấu; KNN dùng hàng xóm an toàn từ Train; Decision Tree hiển thị cây rút gọn có đầu ra rõ; Random Forest dùng importance phù hợp và ghi caveat. Giải thích là đặc trưng ảnh hưởng/association, không khẳng định quan hệ nhân quả.

### 8.8. FR-07 — Evaluation Reports

| Visualization | Đặc tả |
|---|---|
| Model metric comparison | Grouped bar; cho phép chọn task và split |
| Model–task heatmap | Macro F1/Accuracy/Recall; missing cells riêng |
| Confusion matrix | Counts hoặc normalized theo true class, rõ trục true/predicted |
| Per-class metrics | Bảng Precision/Recall/F1/Support và biểu đồ |
| ROC & PR curves | Chỉ từ prediction scores và labels hợp lệ |
| Hyperparameter analysis | Trial score, time, config; không dựng số liệu giả |
| Feature comparison | BoW/TF-IDF/N-gram theo controlled experiments |
| Teencode normalization | ON/OFF với cùng model, task và features; Macro F1, per-class delta, coverage và ví dụ đã ẩn danh theo mục 4.1.1 |
| Context comparison | Comment-only vs context-aware, cùng task và protocol |
| Error analysis | Lọc true/pred/label, mô hình bất đồng, mẫu sai |
| Efficiency comparison | Fit time, latency, size với benchmark đồng nhất |
| Learning curve | Group-aware train size vs score nếu thực nghiệm được chạy thật |

Sáu mô hình không có training epoch loss history chung; không tạo đường loss hoặc epoch giả. P0 (AC16) phải xuất bảng CSV/JSON từ dữ liệu đã lưu. Xuất biểu đồ PNG/SVG hoặc print-friendly report là P1. Báo cáo xuất phải ghi dataset version, run IDs, split và metric definitions.

### 8.9. Non-functional requirements

- **NFR-01:** Responsive 375px trở lên; bảng rộng có cuộn ngang, sidebar có mobile drawer, contrast rõ; không làm mất nhãn metric.
- **NFR-02:** Tất cả trang có loading, error, no-data; request stale không ghi đè kết quả mới; thao tác inference không khóa UI.
- **NFR-03:** API validate text/model/task, giới hạn kích thước input và số comments/batch; hiển thị lỗi theo từng model/task thay vì làm sập toàn request.
- **NFR-04:** Mục tiêu local demo: normal text + 6 families phản hồi trong khoảng 3s trên phần cứng thực tế sau warm-up; đo và công bố kết quả, điều chỉnh nếu không đạt. Search top-K mục tiêu < 1s sau index load.
- **NFR-05:** Không load artifact ngoài trust boundary, không để traceback/PII/secret/raw paths ra UI. Escape text hiển thị; không render HTML từ dataset.
- **NFR-06:** Model training tái lập từ config + dataset snapshot + seed + dependency lock, trừ chênh lệch môi trường được ghi chú.
- **NFR-07:** Kết quả website và báo cáo lấy chung experiment registry; mọi số liệu có provenance; không dùng placeholder giả làm dữ liệu thật.

## 9. Backend API contract

Base path: `/api/v1`. Response lỗi có `code`, `message`, `details` phù hợp; không lộ nội dung nhạy cảm. Các list endpoints hỗ trợ pagination, query/filter được validate. Dùng Pydantic schemas và OpenAPI tự sinh.

| Method | Endpoint | Chức năng |
|---|---|---|
| GET | `/health` | Health check và trạng thái registry/index |
| GET | `/datasets` | Dataset versions |
| GET | `/datasets/{version}/stats` | EDA, label/split stats, issues |
| GET | `/posts` | Danh sách post đã ẩn danh |
| GET | `/posts/{post_id}` | Chi tiết post |
| GET | `/posts/{post_id}/comments` | Bình luận thuộc post |
| POST | `/search` | Query, filters, mode, top_k |
| POST | `/predict/post` | Multi-model post prediction |
| POST | `/predict/comment` | Multi-model comment prediction, optional context |
| POST | `/predict/thread` | Post + list comments |
| POST | `/predict/batch` | Batch theo entity type |
| GET | `/models` | Families, available tasks và runs |
| GET | `/models/{run_id}` | Metadata, params, explainability summaries |
| GET | `/experiments` | Experiment runs và filters |
| GET | `/evaluation` | Metrics theo task/model/split/run |
| GET | `/evaluation/{run_id}/errors` | Lỗi dự đoán đã ẩn danh |
| GET | `/analytics` | Dữ liệu dashboard theo nguồn nhãn |
| GET | `/exports/evaluation` | Export report/tabular metrics |

### 9.1. Prediction request

```json
{
  "text": "Cho mình hỏi khi nào mở đăng ký học kỳ hè?",
  "model_ids": ["naive_bayes", "logistic_regression", "svm", "knn", "decision_tree", "random_forest"],
  "task_ids": ["post_topic", "post_sentiment", "post_spam"],
  "selection": "compare",
  "include_explanation": false
}
```

Response thực tế gồm `request_id`, `entity_type`, `predictions[]`, `agreement_by_task`, `errors[]`. Mỗi phần tử prediction có `model_id`, `task_id`, `run_id`, `model_version`, `label`, `score_type`, `score_value` hoặc null, `latency_ms`, `context_used`, `status`, optional explanation. Không có nhãn hoặc metric giả trong contract.

### 9.2. Search request

```json
{
  "query": "Đăng ký học kỳ hè khi nào?",
  "top_k": 10,
  "mode": "post_and_comment",
  "filters": {"hide_spam": true, "prefer_answers": true},
  "label_source": "gold"
}
```

Response: `results[]` gồm `post_id`, text/snippet an toàn, `relevance_score`, label source/version, timestamps, `matched_comments[]`, count và pagination info. Nếu chọn predictions, request/response phải xác định model artifact hoặc policy chọn model.

## 10. Cấu trúc project

```text
mlproject/
├── PROJECT_SPEC.md
├── README.md
├── .gitignore
├── .gitattributes
├── pyproject.toml
├── configs/
│   ├── tasks.yaml
│   ├── models.yaml
│   ├── features.yaml
│   ├── teencode.json
│   ├── preprocessing.yaml
│   └── experiments.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── splits/
├── notebooks/
│   ├── 01_audit_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_experiments.ipynb
│   ├── 05_context_experiments.ipynb
│   └── 06_evaluation.ipynb
├── ml/
│   ├── data/
│   ├── preprocessing/
│   │   ├── cleaner.py
│   │   ├── anonymizer.py
│   │   ├── normalizer.py
│   │   ├── tokenizer.py
│   │   └── pipeline.py
│   ├── features/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── explainability/
│   ├── search/
│   └── registry/
├── artifacts/
│   ├── models/
│   ├── metrics/
│   ├── predictions/
│   ├── experiments/
│   └── search/
├── backend/
│   └── app/
│       ├── api/
│       ├── schemas/
│       ├── services/
│       └── database/
├── frontend/
│   ├── app/
│   ├── components/
│   ├── charts/
│   └── lib/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
└── reports/
```

Notebooks trình bày quy trình và kết quả thực nghiệm; không là nơi duy nhất chứa logic. CLI và API dùng chung code trong `ml/`. Bốn CSV snapshot tại mục 2.1 được theo dõi trong Git; `.gitignore` giữ các ngoại lệ chính xác và tiếp tục bỏ qua dữ liệu trung gian, ghi chú nguồn, model artifacts, môi trường ảo và cache. Không lưu bí mật vào Git. `.gitattributes` bảo toàn byte snapshot để kiểm chứng checksum. README hướng dẫn cài đặt, sử dụng snapshot, training, evaluation và chạy demo.

### 10.1. Pipeline commands dự kiến

Tên command có thể điều chỉnh khi triển khai nhưng phải có tác vụ tương đương:

```bash
python -m ml.cli audit --config configs/experiments.yaml
python -m ml.cli split --seed 42
python -m ml.cli train --task all --model all
python -m ml.cli evaluate --split test --frozen
python -m ml.cli build-search-index
python -m ml.cli export-reports
```

Các lệnh trên là interface yêu cầu, chưa có module thực thi trong phiên bản đặc tả này.

## 11. Kiểm thử và tiêu chí nghiệm thu

| ID | Kiểm tra | Tiêu chí pass |
|---|---|---|
| AC01 | Data schema | Hai snapshot đọc được; ID/labels/missing/orphans có báo cáo |
| AC02 | Privacy | Không có PII gốc trong API response, demo/export |
| AC03 | Split integrity | Train/Validation/Test và CV folds không giao `post_id`/`split_group_id`; không có accepted duplicate edge xuyên split; có report audit và kiểm thử chính sách mục 4.2.1 (bao gồm comment ngắn, boilerplate và component lớn) |
| AC04 | No leakage | Mọi learned transform và dictionary corpus-derived chỉ dùng train/fold train; Test không dùng tuning; từ điển/config khóa version, có kiểm thử mục 4.1.1 |
| AC05 | Model coverage | 36 cặp model–task có artifact + evaluation hoặc lý do blocked rõ ràng; mục tiêu hoàn thành đủ 36 |
| AC06 | Model consistency | Reload artifact cho cùng input trả cùng nhãn; label map khớp dữ liệu; normalization train/inference đồng nhất, giữ protected tokens, PII masking, idempotence và version bundle theo mục 4.1.1 |
| AC07 | Prediction | Post/Comment/Thread trả đúng ba nhiệm vụ mỗi entity, support 1–6 family |
| AC08 | Error states | Input rỗng, quá dài, task/model sai, artifact thiếu được xử lý rõ |
| AC09 | Score semantics | Không diễn giải score không calibration thành xác suất; missing score rõ |
| AC10 | Search | Post–comment liên kết chính xác, top-K không trùng post, filters hoạt động |
| AC11 | Retrieval evaluation | Có bộ query đánh giá độc lập, relevance judgments và metrics thực |
| AC12 | Model Lab | Ma trận 6×6, filter, detail, compare dùng đúng run/split |
| AC13 | Dashboard | Count, metrics, per-class, matrix khớp registry; không hard-code demo numbers |
| AC14 | Context experiment | So sánh comment-only và context trên cùng grouped split |
| AC15 | Reproducibility | README + config + seed + versions tái tạo quy trình chính |
| AC16 | Export | Tối thiểu CSV/JSON kết quả thực nghiệm truy nguyên dataset version, task, model, split và run ID; xuất báo cáo định dạng đẹp là P1 |
| AC17 | UI | Desktop/mobile, light/dark, loading/error/empty, không tràn text/charts |
| AC18 | Demo performance | Benchmark latency đúng protocol, ghi kết quả và hạn chế nếu không đạt mục tiêu |

AC01–AC18 là tiêu chí nghiệm thu P0. P1/P2 chỉ mở rộng chất lượng và phạm vi, không chặn nghiệm thu khi phần tối thiểu P0 đã pass. Không đặt mục tiêu cứng Accuracy phải đạt một con số khi chưa audit dữ liệu. Tiêu chí học thuật là thiết kế thí nghiệm công bằng, có baseline/confrontation, kết quả có thể kiểm chứng, phân tích lỗi và thảo luận trung thực.

## 12. Kế hoạch thực hiện

Ưu tiên ML trước, không xây dashboard giả rồi mới tìm cách khớp số liệu. Triển khai theo thứ tự các giai đoạn và kết quả nghiệm thu tương ứng.

| Phase | Công việc | Kết quả nghiệm thu |
|---|---|---|
| P01 | Export, schema audit, EDA, rà nhãn, snapshot và chuẩn hóa cơ bản | Audit report, data dictionary, dataset version |
| P02 | Dedup policy, review clusters, group split, NLP preprocessing, teencode dictionary và feature pipelines | Duplicate report, split manifest, kiểm tra integrity, configs, normalization tests |
| P03 | 36 cặp model–task baseline, tuning, feature experiments, đối chứng teencode ON/OFF | Trained runs, validation metrics, normalization comparison |
| P04 | Context-aware, imbalance, freeze configs, evaluate Test | Metrics, predictions, errors, registry |
| P05 | Search index, query evaluation, FastAPI contracts | API và retrieval report |
| P06 | Frontend, Playground, Model Lab, analytics, exports | Web app kết nối artifact thật |
| P07 | Integration test, privacy review, benchmark, báo cáo và slides | Demo hoàn chỉnh và hướng dẫn chạy |

### 12.1. Backlog ưu tiên

**P0 — Bắt buộc:** audit, privacy, chuẩn hóa cơ bản và duplicate-aware group split, teencode normalization an toàn + versioned dictionary + unit tests + đối chứng ON/OFF tối thiểu (mục 4.1.1), 36 model–task, group-aware evaluation, registry, multi-model inference (Post/Comment/Thread), Search TF-IDF, retrieval evaluation với queries và relevance judgments độc lập (AC11), context-aware comment role thực nghiệm đối chứng (AC14), Model Lab, evaluation dashboard, export CSV/JSON cơ bản có provenance (AC16), demo website có error/loading/empty states và responsive light/dark, benchmark, README và kiểm thử AC01–AC18.

**P1 — Quan trọng nhưng không chặn nghiệm thu P0:** feature/tuning comparison mở rộng, mở rộng từ điển/rule ngữ cảnh và TCN03–TCN06, context-aware cho comment sentiment/spam, explainability nâng cao, dataset explorer và community analytics nâng cao, xuất báo cáo định dạng đẹp (biểu đồ PNG/SVG/print-friendly). P1 không được thay thế hoặc trì hoãn các yêu cầu tối thiểu P0 tại AC11, AC14 và AC16.

**P2 — Nếu có thời gian:** BM25 đối chứng, batch import nâng cao, group bootstrap CI, learning curves, tối ưu cache và responsive polishing. Không thêm model ngoài danh sách sáu thuật toán.

### 12.2. Phân công theo workstream

Nếu nhóm có từ hai thành viên, chia theo trách nhiệm thay vì cô lập dữ liệu/mô hình: (A) data + ML + evaluation; (B) backend + search + frontend; cả hai cùng review protocol, hiểu sáu thuật toán, kiểm thử tích hợp và chuẩn bị demo. Tên thành viên, deadline và tỷ lệ công việc cần nhóm xác nhận.

## 13. Kế hoạch báo cáo và bảo vệ

1. Giới thiệu vấn đề và mục tiêu, phạm vi sáu thuật toán.
2. Thu thập, cấu trúc, quy tắc gán nhãn, EDA, chất lượng dữ liệu.
3. Tiền xử lý tiếng Việt và biểu diễn văn bản.
4. Cơ sở lý thuyết Naive Bayes, Logistic Regression, SVM, KNN, Decision Tree, Random Forest.
5. Thiết kế hệ thống phân loại đa nhiệm vụ, đa mô hình; protocol chống leakage.
6. Thực nghiệm so sánh model, feature, context, imbalance; tuning và Test.
7. Phân tích hiệu suất theo lớp, confusion, ví dụ sai, giải thích mô hình, trade-offs.
8. Information retrieval và đánh giá chất lượng tìm kiếm.
9. Kiến trúc website, API, dashboard và tình huống ứng dụng.
10. Hạn chế về dữ liệu, nhãn, ngữ cảnh, tính tổng quát; hướng phát triển.

**Demo sequence:** mở Overview → minh họa dữ liệu/split → chọn một task và so sánh sáu model → mở model detail/metrics/error analysis → nhập một thread mới chưa có trong dataset và chạy nhiều model → tìm một câu hỏi sinh viên → hiển thị post, answer comments, label source → xuất báo cáo. Các ví dụ demo mới phải tách khỏi tập huấn luyện và không được dùng để chỉnh Test.

## 14. Risks và quyết định còn mở

| Rủi ro / giả định | Cách xử lý |
|---|---|
| Kích thước dữ liệu hoặc lớp hiếm chưa biết | Audit, kiểm tra support; điều chỉnh split/fold có ghi rationale |
| Nhãn spam/role/sentiment chưa nhất quán | Label guideline, rà soát các mẫu mơ hồ, version dữ liệu |
| Comment trùng post gây leakage hoặc gom nhóm dây chuyền | NFC/khoảng trắng trước dedup; lọc comment ngắn/template, ngưỡng similarity, rà soát bridge edges và component lớn; split/CV theo `split_group_id`, kiểm tra bằng manifest |
| Class imbalance | Macro F1, per-class metrics, class weighting/train-only sampling |
| Teencode/viết tắt bị chuẩn hóa sai hoặc dictionary leakage | Safe whole-token mappings, context-or-preserve, protected spans; dictionary versioned từ Train/fold train, Character TF-IDF và ON/OFF ablation |
| Đặc trưng text thưa lớn | Sparse pipelines, giới hạn vocab, tuning budget theo RAM/CPU |
| Model bất đồng | Hiển thị tất cả dự đoán, score semantics, kiểm tra mẫu sai |
| Thiếu metadata reply parent | Chỉ hiển thị liên kết post–comment đã biết, không dựng cây giả |
| Comment trả lời có thể sai/cũ | Hiển thị ngày và nguồn nhãn; không bảo đảm tính chính xác |
| Dữ liệu chứa PII | Ẩn danh, artifact/API/export an toàn, local demo mặc định |
| Phạm vi website lớn | Làm P0 trước; P1/P2 theo thời gian còn lại |

Quyết định đã chốt: **chỉ sáu họ mô hình ML truyền thống, sáu nhiệm vụ, 36 cặp model–task, mô hình huấn luyện offline, dữ liệu liên kết theo post_id.** Các lựa chọn khác (ngân sách tuning, định nghĩa nhãn chính xác, tỷ lệ split, deadline, giao diện chi tiết) được xác nhận sau Phase 1. Tài liệu chưa chứng minh bất kỳ metric hay hiệu suất nào; mọi kết quả phải được sinh từ dữ liệu và training thực tế.

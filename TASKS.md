# UTE Insight — Team Task & Collaboration Plan (3 members)

> **Project:** `lwd7071/ute-insight` · **Spec:** `PROJECT_SPEC.md` v1.3.1
>
> **Task plan version:** 2.0.1 · **Scope:** 3 thành viên, mỗi người 2 thuật toán × 6 nhiệm vụ = 12 cặp model–task; triển khai song song theo dependency, không gắn thời gian giả định.
>
> Tài liệu này cụ thể hóa phân công tại mục 12.2 của spec. Họ tên và phân công A/B/C đã chốt; GitHub username cần bổ sung khi xác nhận tài khoản. Không thay đổi phạm vi 6 model families, 6 nhiệm vụ và 36 cặp model–task.

## 1. Phân công đã chốt

Mỗi thành viên phải tự triển khai, huấn luyện, tuning, đánh giá và giải thích chính hai thuật toán của mình. Ngoài phần ML, mỗi người sở hữu một workstream hệ thống để hoàn thành website. Không chia theo dataset, vì cần mỗi thuật toán giải quyết đủ sáu nhiệm vụ trên cả Post và Comment.

| Thành viên | Họ tên | Hai thuật toán | Cặp model–task | Workstream hệ thống |
|---|---|---|---:|---|
| A | Lương Viết Vĩ Đông | Naive Bayes + KNN | 12 | Shared Training Engine, Experiment Registry, Inference Core |
| B | Nguyễn Minh Trí | Logistic Regression + SVM | 12 | FastAPI Backend, Information Retrieval và Search Evaluation |
| C | Trần Lê Thái | Decision Tree + Random Forest | 12 | Next.js Frontend, Visualization và Integration QA |
| **Tổng** | | **6 thuật toán** | **36** | **Một sản phẩm tích hợp** |

A phụ trách hai mô hình tương đối đơn giản để có thời gian làm core dùng chung. B phụ trách hai mô hình tuyến tính, C phụ trách hai mô hình họ cây. Số lượng model–task bằng nhau không đảm bảo thời lượng thực tế bằng nhau; nếu workstream quá tải, nhóm hỗ trợ chéo qua task/PR rõ ràng, không tự sửa phần code của owner khác.

### 1.1. Ma trận trách nhiệm huấn luyện

| Model / Owner | Post Topic | Post Sentiment | Post Spam | Comment Role | Comment Sentiment | Comment Spam |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Naive Bayes — A | A | A | A | A | A | A |
| KNN — A | A | A | A | A | A | A |
| Logistic Regression — B | B | B | B | B | B | B |
| SVM — B | B | B | B | B | B | B |
| Decision Tree — C | C | C | C | C | C | C |
| Random Forest — C | C | C | C | C | C | C |

Owner mỗi dòng chịu trách nhiệm mọi run baseline/tuning/final và phân tích lỗi tương ứng; không chuyển trách nhiệm huấn luyện cho A chỉ vì A làm Training Engine.

## 2. Trạng thái hiện tại — dùng lại, không làm lại

- [x] Data Audit & EDA: 953 post, 3.234 comment, giữ nguyên 4.187 record.
- [x] Chuẩn hóa NFC, ẩn danh regex, dictionary teencode, duplicate review và 934 split groups.
- [x] Locked split: Post 667/141/145; Comment 2.300/475/459 (Train/Validation/Test).
- [x] `split_manifest.csv`, `cv_manifest.csv` (3 folds riêng từng task trong Train) và `train_eligibility.csv`.
- [x] 4 vectorizer bundles, 60 sparse feature matrices; vocabulary/IDF/scaler đã kiểm tra Train-only.
- [x] 15 unit tests và leakage verification; hai raw SHA-256 không đổi.
- [ ] Classifier training, hyperparameter tuning, TCN/LS/context ablation performance, Search evaluation, Backend và Frontend.

Mọi thành viên dùng cùng dataset snapshot, nhãn và manifest. Không tự chia lại, chỉnh nhãn, sửa dictionary hoặc lọc Test. A quản lý thay đổi pipeline/data version có review của B/C nếu phát hiện vấn đề thực tế. Post Sentiment chỉ 8 positive (5/1/2); cần thảo luận độ bất định, không tối ưu để đạt con số Accuracy định trước.

> **G0 implementation:** shared task/model registry, locked data loader, sparse feature fit guards, grouped CV, Validation runner and common metrics are available in `ml/training/` + `ml/evaluation/`. See `contracts/training.md`. All three owners can write and test their own adapters now; review the proposed tuning budget together. Final Test, registry aggregation, inference and owner model training remain pending.

## 3. G0 — Hợp đồng tối thiểu để ba người bắt đầu cùng lúc

G0 là việc chốt interface ngắn, không phải đợi hoàn thành Training Engine. Ba người cùng xác nhận các contract dưới đây, sau đó mỗi người có thể implement adapter mô hình + workstream hệ thống ngay.

| Contract | Owner | Reviewer | Yêu cầu |
|---|---|---|---|
| Dataset/split/CV protocol | A | B, C | Task IDs, dataset/checksum, `split_group_id`, fold IDs, labels, feature variants |
| Model adapter interface / shared training runner | A | B, C | Estimator factory, config, input/output, metrics, serialization; adapter độc lập |
| Per-model config và estimator | Owner model | Hai người còn lại | Hai model files và hyperparameter config riêng, không sửa adapter khác |
| Model Registry / inference port | A | B, C | Run schema, artifact path, score type, model missing status |
| API `/api/v1` | B | A, C | Request/response, pagination, error format, null/status, OpenAPI snapshot |
| UI fixtures / typed client | C | B | Fixture khớp API, mock được đánh dấu rõ, không giả kết quả thật |

### 3.1. IDs và nhãn bất biến

| Task ID | Target | Entity |
|---|---|---|
| `post_topic` | `topic` | Post |
| `post_sentiment` | `sentiment` | Post |
| `post_spam` | `is_spam` | Post |
| `comment_role` | `comment_role` | Comment |
| `comment_sentiment` | `sentiment` | Comment |
| `comment_spam` | `is_spam` | Comment |

| Model ID | Owner | Estimator |
|---|---|---|
| `naive_bayes` | A | `MultinomialNB` |
| `knn` | A | `KNeighborsClassifier` |
| `logistic_regression` | B | `LogisticRegression` |
| `svm` | B | `LinearSVC` |
| `decision_tree` | C | `DecisionTreeClassifier` |
| `random_forest` | C | `RandomForestClassifier` |

Comment role có bốn lớp: `answer`, `follow_up_question`, `other_opinion`, `thank_you`. Lấy label mapping từ schema/dataset chính thức; không đặt thứ tự lớp ngầm định. Không thêm neural network hoặc model family thứ bảy.

### 3.2. Model adapter contract (không phụ thuộc Training Engine đã hoàn thành)

Mỗi algorithm module cung cấp estimator factory theo giao diện tối thiểu dự kiến:

```python
# ml/models/<model_id>.py
MODEL_ID = "naive_bayes"  # thay bằng model đang triển khai

def build_estimator(params: dict, seed: int):
    """Return unfitted sklearn-compatible estimator; no dataset access."""
    ...
```

- Hàm chỉ xây estimator chưa fit; không tự đọc CSV, chia lại dữ liệu, fit vectorizer hoặc truy cập Test.
- `fit(X_train, y_train)`, `predict(X_val)` và score interface chuẩn sklearn. Chủ model ghi rõ `predict_proba`, `decision_function` hoặc `not_available`.
- Params/feature choices ở `configs/models/<model_id>.yaml`, do đúng owner duy nhất quản lý. A tạo registry chung `configs/models.yaml` và task/runner config; không cần tất cả cùng sửa một file model configs.
- A tạo shared runner trong `ml/training/` và factory/registry dispatch sau khi contract được duyệt. B/C có thể viết và unit-test adapter trên synthetic fixture ngay; có thể smoke fit baseline với ma trận Train/Val hiện tại trong local branch, nhưng **không được dùng sẵn vectorizer full-Train để chạy CV**. Smoke runs chỉ là kiểm thử, không dùng thay final protocol.
- Khi runner chung ready, mỗi owner nối hai adapter của mình vào runner theo cùng interface và tự chạy 12 cặp. Không du kích viết ba training engines riêng hoặc yêu cầu A train thay.

### 3.3. Protocol ML bắt buộc cho cả ba người

| Hạng mục | Quy tắc chung |
|---|---|
| Input | Đọc cùng `data/processed/` và `data/splits/`; xác minh dataset hash/version; không dùng ID/split/target làm features |
| Baseline | Cùng `text_basic` + `tfidf_word` (teencode OFF) làm cấu hình đối chứng mặc định, xác nhận ở G0; baseline params versioned; có đủ 12 run mỗi người |
| Feature comparison | BoW, Word, Char, Hybrid, Hybrid+Meta theo kế hoạch spec; dùng cùng validation protocol và ngân sách thử đã thống nhất |
| Cross-validation | Dùng `cv_manifest.csv` cho đúng task, nhóm `split_group_id`; `cv_fold_rows` seed-only hoặc dictionary học riêng fold train; fit vectorizer/scaler trong từng fold |
| Hyperparameter | Tìm trên Train/CV và Validation; mỗi model có search space phù hợp, cùng giới hạn trial/budget được ghi ở `configs/experiments.yaml` |
| Class imbalance | Weighting/resampling chỉ trong Train/fold train; NB/KNN cần phương án phù hợp, không bắt buộc mọi model hỗ trợ cùng tham số |
| Teencode experiment | Với mỗi owner, chạy TCN01/TCN02 ít nhất một post task và một comment task cho ít nhất một model mình sở hữu; ưu tiên cùng `post_sentiment` và `comment_role`; thống nhất chọn task trước |
| Context experiment | Mỗi owner so sánh comment-only vs post+comment trên `comment_role` cho cả hai model; chung split/features/tuning budget; chỉ join text post, không dùng gold post labels |
| Low-signal | LS01 toàn bộ valid; LS02 tùy thời gian, chỉ lọc/giảm weight Train theo eligibility; giữ nguyên Validation/Test |
| Model selection | Macro F1 trên Validation chính; per-class Recall/Precision, support và metric phụ đã chốt; không xếp hạng thắng bằng Test |
| Test freeze | Cả ba freeze selected configs/run IDs trước khi mở Test. Mỗi owner tự evaluate 12 model–task một lần theo protocol; không chỉnh params dựa trên metric Test |
| Metrics | Accuracy, Macro P/R/F1, Weighted F1, per-class support, confusion matrix, fit/inference time, size, feature dims; ROC/PR khi có score hợp lệ |
| Score | SVM margin không phải % confidence; `predict_proba` không mặc định đã calibration; hiển thị score type và null hợp lệ |
| Reproducibility | seed, dataset/split/dictionary/feature versions, hyperparameters, run ID, hardware/latency protocol; model artifacts trusted local only |

A viết logic shared cho metrics, evaluation và registry; B/C chịu trách nhiệm kết quả đúng của hai model họ sở hữu. Cả ba phải review protocol trước khi chạy final Test. Không đổi split để có kết quả đẹp hơn.

### 3.4. Model Registry và API contract

Registry A tổng hợp các run do ba owner tạo, dùng một schema/version, không ghi đè `run_id` của nhau. Artifacts riêng theo model/task/run, ví dụ `artifacts/models/naive_bayes/post_topic/<run_id>/`; chỉ owner run ghi nội dung đó. `artifacts/registry/index.json` là index generated, chỉ runner/registry builder tổng hợp từ metadata, không chỉnh JSON thủ công đồng thời.

Schema tối thiểu (fixture, không phải kết quả training):

```json
{
  "run_id": "example-planned-run",
  "model_id": "svm",
  "task_id": "post_topic",
  "owner": "B",
  "status": "planned",
  "model_version": "0.1.0",
  "dataset_version": "pending",
  "split_version": "pending",
  "dictionary_version": "pending",
  "feature_id": "tfidf_word",
  "context_required": false,
  "labels": [],
  "hyperparameters": {},
  "metrics": {"validation": null, "test": null},
  "artifact_path": null
}
```

A công bố schema tối thiểu ngay ở G0; A/B/C dùng mock metadata có status planned/completed giả lập cho kiểm thử, không tạo metric giả. B tạo `contracts/openapi.json` (hoặc snapshot sinh từ Pydantic/FastAPI) với API spec mục 9; C dùng typed client theo cùng schema.

- Prediction gồm `model_id`, `task_id`, `label`, `score_type`, `score_value`, `run_id`, `model_version`, `latency_ms`, `context_used`, `status`; lỗi riêng từng model/task.
- Evaluation phân biệt Validation/Test/CV, per-class support, matrix true/pred, provenance; null khi chưa có.
- Search gồm `post_id`, `relevance_score`, labels + `label_source`, `matched_comments`, pagination; score truy hồi không phải probability đúng.
- Errors: `code`, `message`, `details` an toàn; loading/empty/partial error là trạng thái hợp lệ.
- B có fake inference provider trong dev/test, không phụ thuộc 36 artifacts; C dùng mock API riêng (`source: mock`), production/integration mode không được thay kết quả thực bằng fixture.

### 3.5. Việc mỗi người làm ngay sau G0

| A | B | C |
|---|---|---|
| Viết NB/KNN adapters + shared runner/registry core | Viết LR/SVM adapters + API skeleton & search trên processed data | Viết DT/RF adapters + UI skeleton/fixtures/typed client |
| Unit test adapter bằng synthetic fixture; smoke baseline | Unit test adapter bằng synthetic fixture; smoke baseline không cần runner A | Unit test adapter bằng synthetic fixture; smoke baseline không cần runner A |
| Sẵn sàng 1 run thực + shared runner để tích hợp sớm | Dataset/post-comment APIs, retrieval ranking/relevance benchmark độc lập | Dashboard, Model Lab, Playground và Search UI với mocked contract |

Đây là ba luồng bắt đầu **song song**. Runner A là chuẩn để final runs không phân mảnh, không phải điều kiện để B/C viết adapter, Search hoặc UI. Nếu runner chưa ready, B/C tiếp tục hoàn thành các phần độc lập và chuẩn bị adapter/config; không ngồi chờ hoặc fork protocol.

## 4. Thành viên A (Lương Viết Vĩ Đông) — Naive Bayes + KNN, Training Engine & Registry

**Đầu ra ML bắt buộc:** 12 model–task (6 NB + 6 KNN), kết quả tuning, TCN/context ablation, metrics cuối, artifacts và phần phân tích riêng. **Đầu ra hệ thống:** runner/evaluation/registry/inference core dùng chung.

| ID | Priority | Công việc | Deliverable / tiêu chí pass |
|---|---|---|---|
| A01 | P0 | Chốt task registry, model adapter contract, run schema cùng B/C | `configs/tasks.yaml`, model IDs, interfaces và `configs/experiments.yaml` với protocol chuẩn |
| A02 | P0 | Xây Naive Bayes | `ml/models/naive_bayes.py`, config riêng; alpha/fit_prior, input nonnegative, class prior/log-probs; unit tests |
| A03 | P0 | Xây KNN | `ml/models/knn.py`, config riêng; K, distance, weights, sparse-compatible; K không vượt train size; unit tests |
| A04 | P0 | Shared Training Engine | Load data/splits, features, adapter dispatch, seed, CLI cho model/task, CV fit guard, chung metrics; không hard-code hai model A |
| A05 | P0 | Shared evaluation và registry | Classification report, confusion (count/normalized), per-class, timings, artifacts, run loader/aggregation; provider interface B dùng được |
| A06 | P0 | Train baseline 12 cặp NB/KNN | Có đủ 12 run Validation hoặc lý do blocked; ghi config, dataset version, fit time; cung cấp một run smoke sớm |
| A07 | P0 | Tuning + TCN/context cho hai model A | CV train-only, TCN01/02, comment_role context comparison, class-imbalance policy phù hợp NB/KNN |
| A08 | P0 | Freeze & evaluate NB/KNN | 12 final pipelines sau Val selection; cùng nhóm khóa Test; kết quả thực, predictions/metrics và labels versioned |
| A09 | P0 | Inference Core | API Python cho `predict_post/comment/thread`, 1–6 family, best-per-task bằng Val; context required/fallback; store score type |
| A10 | P0 | ML integration/QA | Reproducibility, reload consistency, model-specific summaries, no leakage; review adapter của B/C, tổng hợp 36 runs và không train hộ |
| A11 | P1 | LS01/LS02, feature/explainability mở rộng cho NB/KNN | Phân tích error, log-prob/features và nearest neighbors an toàn; thêm ablation nếu đủ thời gian |
| A12 | P0 | Phần báo cáo A | NB/KNN lý thuyết, hyperparameters/kết quả 12 cặp, training architecture, split, evaluation protocol, hạn chế |

**Sở hữu file A:** `ml/models/naive_bayes.py`, `ml/models/knn.py`, `configs/models/{naive_bayes,knn}.yaml`, `ml/training/`, `ml/evaluation/`, `ml/registry/`, shared `ml/explainability/` interface, `configs/tasks.yaml`, `configs/models.yaml`, `configs/experiments.yaml`, existing `ml/preprocessing/` và configs data; `notebooks/models_a/`, `reports/models_a/`, `tests/test_models_a*`, `tests/test_training*`. A review changes metadata/contract, không sửa estimator B/C nếu chưa phối hợp.

## 5. Thành viên B (Nguyễn Minh Trí) — Logistic Regression + SVM, Backend & Search

**Đầu ra ML bắt buộc:** 12 model–task (6 LR + 6 SVM), tuning, TCN/context ablation, metrics cuối, artifacts và phân tích riêng. **Đầu ra hệ thống:** FastAPI, truy hồi bài/bình luận và đánh giá retrieval, tích hợp registry/inference.

| ID | Priority | Công việc | Deliverable / tiêu chí pass |
|---|---|---|---|
| B01 | P0 | Xây Logistic Regression | `ml/models/logistic_regression.py`, config riêng; C/class_weight/max_iter, coefficients/intercepts, convergence log; unit tests |
| B02 | P0 | Xây Linear SVM | `ml/models/svm.py`, config riêng; C/class_weight/max_iter, margin/coef; không gọi LinearSVC là support vectors; unit tests |
| B03 | P0 | Train baseline 12 cặp LR/SVM | Smoke independent rồi shared runner; Validation results, run IDs/config, metadata, 12 cặp đầy đủ |
| B04 | P0 | Tuning + TCN/context | Group CV, LR/SVM class weighting, TCN01/02 và comment_role context experiment cho LR/SVM; so sánh công bằng |
| B05 | P0 | Freeze & evaluate LR/SVM | Chốt 12 config bằng Val, evaluate locked Test theo gate, lưu metrics/predictions/artifacts/score semantics |
| B06 | P0 | FastAPI skeleton + contract | `/api/v1/health`, Pydantic schemas, OpenAPI, provider interfaces, errors; fake prediction provider dev/test thôi |
| B07 | P0 | Dataset/Thread APIs và privacy | `/datasets`, `/posts`, detail/comments, pagination/filter, data/text an toàn; không trả raw/PII |
| B08 | P0 | Search Engine | TF-IDF + Cosine post/comment indices, aggregate by post_id, top-K, filter spam/topics, answer prioritization, label source |
| B09 | P0 | Search Evaluation | Query dev/test độc lập, relevance judgments; post-only vs post+comment vs role/spam; Precision@K/MRR/nDCG và Recall khi đủ ground truth; A/C hỗ trợ review |
| B10 | P0 | Registry/Evaluation APIs | `/models`, `/experiments`, `/evaluation`, errors, analytics, provenance; provider đọc run metadata thật khi có |
| B11 | P0 | Integrate Prediction/Export | Prediction post/comment/thread, optional batch; gọi A core, không copy logic; CSV/JSON export có version/run IDs |
| B12 | P0 | Backend/Search testing & benchmark | API input validation, partial result, search linkage/filter, privacy, dev mock vs real, latency protocol; smoke end-to-end |
| B13 | P1 | BM25, cache hoặc feature/explainability LR/SVM | Chỉ khi P0 pass, feature weights/interpretability và retrieval extension |
| B14 | P0 | Phần báo cáo B | Logistic/SVM lý thuyết, tuning và 12 kết quả, retrieval methodology, benchmark, API architecture và hạn chế |

**Sở hữu file B:** `ml/models/logistic_regression.py`, `ml/models/svm.py`, `configs/models/{logistic_regression,svm}.yaml`, `backend/`, `ml/search/`, `configs/search.yaml`, `contracts/openapi.json`, `notebooks/models_b/`, `reports/models_b/`, `reports/retrieval/`, `tests/test_models_b*`, `tests/test_api*`, `tests/test_search*`. B không viết lại training runner hay thay đổi model files A/C. Nếu chưa có model, API vẫn trả planned/unavailable hoặc dev-only fixture rõ ràng; retrieval thật chạy độc lập.

## 6. Thành viên C (Trần Lê Thái) — Decision Tree + Random Forest, Frontend & Visualization

**Đầu ra ML bắt buộc:** 12 model–task (6 DT + 6 RF), tuning, TCN/context ablation, metrics cuối, artifacts và phân tích riêng. **Đầu ra hệ thống:** Next.js UI, dashboard/evaluation charts, Model Lab, integration QA và demo.

| ID | Priority | Công việc | Deliverable / tiêu chí pass |
|---|---|---|---|
| C01 | P0 | Xây Decision Tree | `ml/models/decision_tree.py`, config riêng; criterion/max_depth/min_samples_leaf/class_weight; depth/nodes/leaves/importances; unit tests |
| C02 | P0 | Xây Random Forest | `ml/models/random_forest.py`, config riêng; n_estimators/depth/features/leaf/class_weight; deterministic seed, resource budget; unit tests |
| C03 | P0 | Train baseline 12 cặp DT/RF | Smoke independent rồi shared runner; 12 Validation runs, config/fit time, node/tree characteristics |
| C04 | P0 | Tuning + TCN/context | Group CV, class weighting, TCN01/02 và comment_role context cho DT/RF; theo dõi memory/time, không densify toàn bộ sparse matrix |
| C05 | P0 | Freeze & evaluate DT/RF | 12 final pipelines chọn bằng Val, đánh giá Test theo gate, metrics/predictions, feature importance có caveat |
| C06 | P0 | Next.js shell + API client | TypeScript, Tailwind, responsive light/dark, nav, reusable charts/table; typed fixtures theo contract B, mock mode tách biệt |
| C07 | P0 | Overview & Dataset Explorer cơ bản | Counts/label/split distribution, dataset version, post/comment list/filter, normalized/data views an toàn |
| C08 | P0 | Smart Search UI | Query, ranking, filters, post/comment preview, label_source, loading/error/empty; kết nối API B khi ready |
| C09 | P0 | Prediction Playground | Post/Comment/Thread, chọn 1–6 models, best-per-task, bảng nhãn/score/latency, partial errors, export nếu có |
| C10 | P0 | Model Lab | 6×6 matrix, leaderboard/model detail/compare, params, accuracy/Macro F1, Validation/Test selector, run statuses |
| C11 | P0 | Evaluation + Community Analytics | Confusion/per-class, ROC/PR khi hợp lệ, context/teencode chart, error table, export; topic/sentiment/spam/role và source filter |
| C12 | P0 | Integration QA + responsive | E2E smoke, desktop/mobile, light/dark, no fake metrics, partial/missing artifacts; tham gia review privacy/export/benchmark |
| C13 | P1 | UI polishing, advanced analytics/explanations | UI nâng cao sau P0; DT/RF tree visualization/importance, metric semantics đúng |
| C14 | P0 | Phần báo cáo C | DT/RF lý thuyết, tuning và 12 kết quả, visualization, frontend architecture, integration tests, demo screens thực |

**Sở hữu file C:** `ml/models/decision_tree.py`, `ml/models/random_forest.py`, `configs/models/{decision_tree,random_forest}.yaml`, `frontend/`, `frontend/mocks/`, `notebooks/models_c/`, `reports/models_c/`, `reports/ui/`, `tests/test_models_c*`, `tests/e2e/` hoặc `frontend/tests/`. C review API contract, không tự chỉnh FastAPI/ML shared runner. Khi B/A chưa hoàn thành backend/models, C dùng fixtures schema-compatible, không chờ hay hard-code dữ liệu giả vào production.

## 7. Parallel execution — các gate tích hợp, không có lịch tuần cứng

```mermaid
flowchart TD
    G0[All: freeze dataset, model adapter and minimal API contracts] --> A1[A: NB/KNN adapters + common runner]
    G0 --> B1[B: LR/SVM adapters + API/Search]
    G0 --> C1[C: DT/RF adapters + Frontend fixtures]
    A1 --> R[Shared runner available]
    R --> A2[A: 12 NB/KNN runs]
    R --> B2[B: 12 LR/SVM runs]
    R --> C2[C: 12 DT/RF runs]
    B1 --> B2
    C1 --> C2
    A1 --> G1[Smoke: one real model + one search query + web]
    B1 --> G1
    C1 --> G1
    A2 --> G2[Freeze selected configs for all 36 pairs]
    B2 --> G2
    C2 --> G2
    G1 --> G2
    G2 --> G3[All evaluate locked Test; aggregate registry and integrate]
    G3 --> G4[End-to-end QA, report and defense]
```

| Gate | Điều kiện pass | Ai làm |
|---|---|---|
| G0 — Contract freeze | IDs, dataset version, adapter interface, baseline feature, minimal registry and API schema, budgets + mock policy được ba người duyệt | A/B/C |
| G1 — Early smoke | Một model thực chạy qua core → FastAPI → UI; một search query thực; cả 6 adapters có smoke test hoặc đang làm | A/B/C |
| G2 — Config freeze | Mỗi owner đủ 12 Validation runs, các đối chứng tuning/context/TCN tối thiểu đã thực hiện trên Train/Validation, selected run IDs/config được review; Test chưa dùng chọn model | A/B/C |
| G3 — Final evaluation | Mỗi owner tự đánh giá 12 final pairs theo Test protocol; A tổng hợp 36 runs, B nối registry & search, C đổi mock thành data thực | A/B/C |
| G4 — Release/demo | AC01–AC18 được verify, hạn chế/blocked được ghi rõ; privacy/benchmark/README/report/slides thống nhất | A/B/C |

**G0 là dependency ngắn duy nhất trước khi bắt đầu.** G1 tích hợp sớm khi chỉ có một model, không phải khi đủ 36. G2 chỉ chặn việc mở Test, không chặn công việc UI/Search/Backend. Tại mỗi gate, người nào còn thiếu phần nào tạo issue riêng; các workstreams khác xử lý phần độc lập hoặc dùng mock adapter đã thống nhất.

## 8. Git, file ownership và phối hợp

Repository: `https://github.com/lwd7071/ute-insight`. `main` là nhánh ổn định. Mỗi người có nhánh riêng theo owner/task, không push thẳng main.

| Owner | Branch dành cho ML | Branch dành cho hệ thống |
|---|---|---|
| A | `feat/a-naive-bayes-knn` | `feat/a-training-registry` |
| B | `feat/b-logistic-svm` | `feat/b-backend-search` |
| C | `feat/c-tree-forest` | `feat/c-frontend-visualization` |

Có thể tách PR nhỏ hơn theo task. Branch ML chỉ chứa hai adapter/config/test/report đúng owner; branch workstream chứa core/backend/frontend. Shared training runner A merge độc lập, B/C cập nhật từ main sau khi contract ổn định. Không cần chờ branch khác hoàn thành để mở PR adapter.

```bash
git clone https://github.com/lwd7071/ute-insight.git
cd ute-insight
git switch main
git pull --ff-only origin main
git switch -c feat/<owner-task>
# Development + verification
git add <owned-paths>
git commit -m "feat(ml): add model adapter and tests"
git push -u origin feat/<owner-task>
```

### 8.1. Ownership và vùng chia sẻ

| Path | Owner | Quy tắc |
|---|---|---|
| `ml/models/{naive_bayes,knn}.py`, config tương ứng | A | B/C review, không cùng sửa |
| `ml/models/{logistic_regression,svm}.py`, config tương ứng | B | A/C review, không cùng sửa |
| `ml/models/{decision_tree,random_forest}.py`, config tương ứng | C | A/B review, không cùng sửa |
| `ml/training/`, `ml/evaluation/`, `ml/registry/`, shared data/preprocess configs | A | Thay contract phải có B/C review |
| `backend/`, `ml/search/`, `contracts/openapi.json` | B | Review A inference, C client |
| `frontend/`, `frontend/mocks/`, E2E tests | C | Review B API, A metric semantics |
| `artifacts/models/<model_id>/<task_id>/<run_id>/` | Owner model | Local/private; không overwrite run ID người khác; A aggregate index tự động |
| Shared spec/tasks/root README/dependencies | Owner change PR | Báo trước; chỉ một người sửa cùng shared file một thời điểm |

### 8.2. PR review và dữ liệu dùng chung

- PR nhỏ, ghi task ID, owner, thay đổi, tests thật, contract impact, run IDs nếu có. Ít nhất một reviewer khác owner. Không force-push shared branch hoặc sửa lịch sử người khác.
- A review estimator/ML protocol B/C; B review API/inference boundary A và client C; C review metric display, API response/testability B/A. Mọi thay đổi split/data version phải ba người đồng ý.
- Update branch từ main (`git fetch origin`, merge main hoặc rebase nhánh cá nhân chưa chia sẻ theo quy ước). Không dùng chung một branch để sửa cùng file.
- Không commit raw/processed CSV, private source URLs, vocab/model binaries, secrets, `.env`, `node_modules/`, `.next/`, virtualenv/caches. Chỉ share dữ liệu trong kênh đã được phép, xác minh SHA-256; tất cả máy dùng đúng snapshot và manifest, không tự tạo split mới.
- Feature matrices/artifacts local được tái tạo từ README nếu có raw hợp lệ. Khi được phép chia model bundle nội bộ, kèm model/task/run ID, hash, versions; không load joblib từ nguồn không tin cậy. A/B/C sở hữu 12 run mình tạo, tập trung metadata aggregate, không gửi PII.
- Mỗi người báo tiến độ theo task: `[ID] Done / Doing / Blocked` + lý do và deliverable hoặc PR. Blocker contract phải nêu field/endpoint/adapter thiếu; tiếp tục task độc lập trong lúc chờ review.

## 9. Nghiệm thu theo member và tiêu chí AC01–AC18

| Phạm vi | Owner | Reviewer / hỗ trợ |
|---|---|---|
| AC01 Data schema, AC03 split, AC04 no leakage | A (protocol chung) | B/C chạy đúng pipeline, review split/fit guard |
| AC02 Privacy | B (API), A (artifacts), C (UI) | Cả nhóm review demo/export |
| AC05 coverage 36, AC06 consistency, AC09 scores | A/B/C, mỗi người 12 | A aggregate registry; B/C review model khác và score semantics |
| AC07 prediction, AC08 error states | B | A core, C UI states |
| AC10 search, AC11 retrieval evaluation | B | A/C review query relevance và dev/test split |
| AC12 Model Lab, AC13 dashboards | C | A/B xác nhận metrics, model/run/split, API provenance |
| AC14 context experiment | A/B/C cho hai model mình sở hữu | A aggregate, C visualization, B review context join |
| AC15 reproducibility | A/B/C | A runner/docs, B API setup, C web setup; fresh-clone check |
| AC16 export | B | A metrics provenance, C UI |
| AC17 UI | C | A/B review use case, responsive |
| AC18 benchmark | B | A model latency/size, C UI demo latency |

### 9.1. Definition of Done — per model family (bắt buộc cho cả 6 model)

- [ ] Adapter và config riêng; estimator smoke + validation tests pass.
- [ ] 6 task baseline trên split chung, metrics Validation được lưu.
- [ ] Group-aware CV và tuning logs; không fit trên Validation/Test hoặc CV holdout.
- [ ] Context role comparison, TCN evidence theo protocol, imbalanced class support và errors.
- [ ] Freeze config bằng Val trước Test, final 6 task results/metadata/artifacts hoặc blocker có lý do.
- [ ] Inference/reload consistency, score type, model-specific param summary, fit/inference time.
- [ ] Owner viết phân tích lỗi và kết quả model; reviewer khác kiểm tra.

### 9.2. Definition of Done — per product task

- [ ] Code đúng ownership, không chỉnh ngoài scope.
- [ ] Interface/version-compatible, tests thật pass, mock mode được đánh dấu.
- [ ] Không thêm PII/secrets/private artifacts vào Git.
- [ ] README/docs cập nhật; PR có reviewer, deliverable usable cho workstream liên quan.
- [ ] Không fake số liệu hoặc metric chưa có; missing/blocked được hiển thị rõ.

## 10. Báo cáo và bảo vệ

| Thành viên | Phần Machine Learning (bắt buộc) | Phần hệ thống / demo |
|---|---|---|
| A | Naive Bayes & KNN: lý thuyết, tuning, 12 kết quả, context/TCN, failure analysis | Data audit, shared training engine, protocol chống leakage, registry/inference |
| B | Logistic Regression & SVM: lý thuyết, weights/margin, tuning, 12 kết quả, context/TCN | Retrieval ranking, query evaluation, FastAPI, search/filter, benchmark/privacy |
| C | Decision Tree & Random Forest: lý thuyết, cây/ensemble/importance, tuning, 12 kết quả, context/TCN | Frontend, trực quan hóa 36 models/tasks, Playground, charts, UI QA; tổng hợp slides/demo script |

Cả ba hiểu sáu nhiệm vụ và sáu thuật toán ở mức khái niệm, biết giải thích model mình train sâu hơn. A tổng hợp metrics từ cùng registry; B cung cấp retrieval evidence; C trực quan hóa từ artifacts thật và thống nhất format báo cáo. Không ai chỉ làm web mà không có kết quả ML cá nhân. Không ai tuyên bố Multi-Task Learning joint loss (sáu thuật toán fit các task độc lập).

## 11. Checklist khởi động chung

- [x] Điền họ tên A/B/C, chốt 2 model/owner.
- [ ] Xác nhận và bổ sung GitHub username của các thành viên.
- [ ] G0: cùng chốt adapter signature, baseline feature, tuning budget, task/model IDs và API/registry schema.
- [ ] A: NB/KNN adapter + training runner; B: LR/SVM adapter + backend/search; C: DT/RF adapter + frontend/mock client — bắt đầu song song.
- [ ] Mỗi người mở PR adapter nhỏ độc lập; unit-test trên synthetic fixture và smoke trên Train/Val nếu cần.
- [ ] A merge runner chung, B/C tích hợp adapter; mỗi người tự chạy 12 model–task và ghi metadata theo schema.
- [ ] G1: một vertical smoke thực; tiếp tục cả ba workstreams, không đợi 36 models mới tích hợp.
- [ ] Mỗi owner tuning, ablation, context, chọn configs trên Val; G2 khóa cả 36 config, rồi mới evaluate Test.
- [ ] G3/G4: tổng hợp registry, kết nối data thật, QA/benchmark/privacy, viết báo cáo/slides/demo.

**Quy tắc cuối:** ba người đều huấn luyện 2 model, mỗi người 12 cặp; dùng chung một training runner và một protocol, tách adapter/config theo owner. Backend và frontend có mock/contract ngay từ đầu để tiến hành song song, không đợi training đạt đủ 36 run. Chỉ tích hợp và mở Test khi đạt gate chung.

## Bản dữ liệu V3 công khai

- Tích hợp API, Search, Logistic Regression và SVM của B. Bản tóm tắt TCN và retrieval công khai được tách khỏi dữ liệu rà từng bản ghi.
- Phát hành [V3 công khai](data/releases/v3-public-20261231/README.md) với Train và Validation, mã nội bộ mới, văn bản rút gọn và 300 dòng synthetic Train-only riêng. Kết quả thực nghiệm V3 cục bộ nằm trong [bảng tổng hợp](reports/models_a/v3_local_aggregate/README.md). Test vẫn khóa.

## Bản V5 công khai cho huấn luyện

- [Dataset V5 và cách chạy CV/Validation chung](data/releases/v5-public-20261231/README.md). Giữ nhóm, split và fold với bản văn bản rút gọn. Synthetic chỉ phía fit. [Gói Test kèm nhãn](data/releases/v5-public-20261231-test/README.md) được công bố riêng cho đánh giá sau freeze.
- [Bảng kết quả NB/KNN V5 nội bộ](reports/models_a/v5_local_aggregate/README.md). Điểm nội bộ và bản rút gọn được báo riêng.
- [Tuning V5 cho sentiment và topic](reports/models_a/raw_v5/focus/v5focus02/README.md) và [kiểm tra xác nhận NB/KNN, gồm Comment Role](reports/models_a/raw_v5/overnight/v5night01/README.md). Hai báo cáo dùng Validation nội bộ V5.
- [Đối chứng bổ sung synthetic Positive cho Post Sentiment](reports/models_a/raw_v5/positive_aug/v5positive01/README.md). Thử năm mức liều với CV nhóm và giữ cấu hình Focus02 cho cả NB và KNN.

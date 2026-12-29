"""Build Owner A's report from aggregate, Validation-only evidence; no data or model loading."""
import csv
import hashlib
import json
from html import escape
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
TASKS = ('post_topic', 'post_sentiment', 'post_spam', 'comment_role', 'comment_sentiment', 'comment_spam')
MODELS = ('naive_bayes', 'knn')
KEYS = [(m, t) for t in TASKS for m in MODELS]
FEATURES = ('bow', 'tfidf_word', 'tfidf_char', 'tfidf_hybrid', 'tfidf_meta')
NAMES = dict(zip(TASKS, ('Post Topic', 'Post Sentiment', 'Post Spam', 'Comment Role', 'Comment Sentiment', 'Comment Spam')))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return row['model_id'], row['task_id']


def name(k):
    return ('NB' if k[0] == 'naive_bayes' else 'KNN') + ' / ' + NAMES[k[1]]


def pct(value):
    return '—' if value is None else f'{100 * float(value):.2f}%'


def pp(value):
    return f'{100 * float(value):+.2f}'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |', *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def svg_chart(path, title, subtitle, rows, series, *, signed=False):
    """Dependency-free grouped bar chart; signed deltas use a zero-centered axis."""
    palette = ('#64748b', '#0e7490', '#7c3aed', '#d97706') if len(series) == 4 else ('#2563eb', '#d97706')
    width, left, plot = 1040, 270, 710
    height = 128 + len(rows) * (20 + len(series) * 19) + 42
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img"><title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="#fff"/>']
    def text(x, y, label, size=15, color='#172554', anchor='start'):
        elements.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(str(label))}</text>')
    text(24, 32, title, 23); text(24, 56, subtitle, 15, '#475569')
    for i, label in enumerate(series):
        x = 24 + i * 240
        elements.append(f'<rect x="{x}" y="73" width="17" height="14" rx="3" fill="{palette[i]}"/>'); text(x+24, 86, label, 15)
    maxabs = max(abs(v) for _, vals in rows for v in vals)
    bound = max(5, (int(maxabs / 5) + 1) * 5) if signed else 100
    origin = left + plot / 2 if signed else left
    scale = plot / (2 * bound) if signed else plot / 100
    ticks = [-bound, -bound/2, 0, bound/2, bound] if signed else [0, 25, 50, 75, 100]
    for tick in ticks:
        x = origin + tick * scale
        elements.append(f'<line x1="{x}" y1="110" x2="{x}" y2="{height-31}" stroke="{"#64748b" if tick == 0 else "#e2e8f0"}"/>'); text(x, 106, f'{tick:g}', 13, '#475569', 'middle')
    y = 129
    for label, values in rows:
        text(24, y+12, label, 15)
        for i, value in enumerate(values):
            x = origin + min(0, value) * scale; w = abs(value) * scale; yy = y+i*19
            elements.append(f'<rect x="{x:.2f}" y="{yy}" width="{w:.2f}" height="13" rx="2" fill="{palette[i]}"/>')
            end = origin + value * scale
            text(end+5 if value >= 0 else end-5, yy+11, f'{value:+.1f}' if signed else f'{value:.1f}', 12, '#334155', 'start' if value >= 0 else 'end')
        y += 20 + len(series)*19
    elements.append('</svg>')
    path.write_text('\n'.join(elements) + '\n', encoding='utf-8')


def generate(root=ROOT):
    root = Path(root)
    p = root / 'reports/models_a'
    config = yaml.safe_load((root/'configs/experiments.yaml').read_text(encoding='utf-8-sig'))
    require(config['test'] == {'enabled': False, 'requires_group_freeze': True}, 'Test gate is not locked')
    sources = {}
    def load(file):
        path = p/file; sources[file] = sha(path)
        return json.loads(path.read_text(encoding='utf-8-sig'))
    def rows(file):
        path = p/file; sources[file] = sha(path)
        with path.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
    def index(file, expected=KEYS):
        records = rows(file); result = {key(r): r for r in records}
        require(len(records) == len(result) and set(result) == set(expected), f'Coverage mismatch: {file}')
        return result
    b = index('baseline_summary.csv'); t = index('tuning_summary.csv'); f = index('feature_summary.csv')
    tc = index('teencode_summary.csv'); cx = index('context_summary.csv', [k for k in KEYS if k[1].startswith('comment')])
    c = index('combined_summary.csv'); combined = load('combined_report.json'); selection = load('provisional_config_a.json')
    tuning = load('tuning_report.json'); ft = rows('feature_trials.csv'); tuning_trials = rows('tuning_trials.csv')
    tcn_trials = rows('teencode_trials.csv'); context_trials = rows('context_trials.csv'); combined_trials = rows('combined_trials.csv')
    require([len(x) for x in (tuning_trials,ft,tcn_trials,context_trials,combined_trials)] == [288,60,24,12,36], 'Trial count mismatch')
    require(selection['test_enabled'] is False and selection['status'] == 'provisional_pending_team_freeze' and selection['configurations'] == combined['provisional_selection'], 'Selection mismatch')
    require(selection['combined_report_sha256'] == sources['combined_report.json'], 'Combined report digest mismatch')
    for file, checksum in combined['prior_report_sha256'].items():
        require(sha(p/file) == checksum, f'Prior evidence digest mismatch: {file}')
    selected = {key(r): r for r in selection['configurations']}
    require(set(selected) == set(KEYS) and len(selection['configurations']) == 12, 'Selected pair coverage mismatch')
    runs = {r['validation']['run_id']: r['validation'] for r in combined['results']}
    error = load('error_analysis.json'); audit = load('inference_integration_audit.json')
    errors = {key(r): r for r in error['results'] if r['purpose'] == 'selected'}
    require(len(errors) == 12 and error['test_evaluated'] is False and audit['test_evaluated'] is False and error['selection_unchanged'] and audit['status'] == 'pass', 'Invalid analysis/audit')
    require(audit['validation_predictions_verified'] == sum(x['overall']['support'] for x in error['results']), 'Audit row count mismatch')
    metrics = {}
    for k in KEYS:
        s, e = selected[k], errors[k]; v = runs[s['run_id']]; m = v['metrics']; metrics[k] = m
        require(s['test'] is None and c[k]['test'] == '' and c[k]['run_id'] == s['run_id'] == e['run_id'] and s['artifact_sha256'] == v['artifact_sha256'] == e['artifact_sha256'], f'Run mismatch: {k}')
        require(float(c[k]['validation_macro_f1']) == s['validation_macro_f1'] == m['macro_f1'] == e['validation_macro_f1'], f'Metric mismatch: {k}')
        require(b[k]['split'] == 'validation' and float(t[k]['baseline_validation_macro_f1']) == float(b[k]['macro_f1']) and float(f[k]['word_validation_macro_f1']) == float(t[k]['tuned_validation_macro_f1']), f'Control mismatch: {k}')
        require(sum(sum(row) for row in m['confusion_matrix']) == e['overall']['support'] and e['overall']['errors'] == e['overall']['support']-sum(row[i] for i,row in enumerate(m['confusion_matrix'])), f'Confusion mismatch: {k}')
    leaks = {}
    for n in ('baseline','tuning','feature_experiment','teencode','context','combined'):
        a = load(n+'_leakage.json'); leaks[n] = a
        require(a['status'] == 'pass' and a['test_evaluated'] is False and a['test_rows_retained_by_trainer'] == 0 and a['split_group_overlap'] == a['post_group_overlap'] == a['duplicate_edge_crossings'] == 0 and a['raw_unchanged'], 'Leakage audit failed: '+n)
        require(a['dataset_version'] == config['dataset_version'] and a['split_version'] == selection['split_version'] and a['cv_version'] == selection['cv_version'], 'Provenance mismatch: '+n)
    require(selection['split_version'] == sha(root/'data/splits/split_manifest.csv') and selection['cv_version'] == sha(root/'data/splits/cv_manifest.csv'), 'Manifest digest mismatch')
    # No raw/processed records, individual predictions, or pipeline files are opened by this builder.
    charts = p/'a12_figures'; charts.mkdir(exist_ok=True)
    stages = {k: [float(b[k]['macro_f1']),float(t[k]['tuned_validation_macro_f1']),float(f[k]['selected_validation_macro_f1']),metrics[k]['macro_f1']] for k in KEYS}
    svg_chart(charts/'validation_progress.svg','Macro F1 – tiến trình thực nghiệm','Validation (%) • cùng split, không phải Test',[(name(k),[100*x for x in stages[k]]) for k in KEYS],['Baseline','Tuning','Feature','Provisional'])
    for stem, data, title in [('teencode',tc,'Teencode: ON − OFF'),('context',cx,'Context: Post + Comment − Comment-only')]:
        svg_chart(charts/(stem+'_delta.svg'),title,'Macro F1 (điểm phần trăm) • dương: ON tốt hơn',[(name(k),[100*float(data[k]['cv_delta']),100*float(data[k]['validation_delta'])]) for k in KEYS if k in data],['Train CV','Validation'],signed=True)
    svg_chart(charts/'validation_errors.svg','Tỷ lệ dự đoán sai','Provisional Validation (%) • mẫu Post: 141; Comment: 475',[(NAMES[t],[100*errors[m,t]['overall']['error_rate'] for m in MODELS]) for t in TASKS],['NB','KNN'])
    return build_markdown(p, b,t,f,tc,cx,c,selected,metrics,stages,errors,error,audit,leaks,tuning,ft,combined,sources)


def build_markdown(p,b,t,f,tc,cx,c,selected,metrics,stages,errors,error,audit,leaks,tuning,ft,combined,sources):
    parts = ["""# UTE Insight — Báo cáo Machine Learning thành viên A (A12)

**Lương Viết Vĩ Đông (A)** — Naive Bayes, K-Nearest Neighbors; Shared Training Engine, Model Registry và Inference Core.

**Phiên bản:** Validation-only, phục vụ review G2. Không phải báo cáo kết quả Test cuối cùng. Các cấu hình còn ở trạng thái provisional; chưa có xác nhận freeze của A/B/C.

## 1. Mục tiêu và phạm vi

Nghiên cứu phân loại nội dung cộng đồng UTE trên hai đối tượng Post và Comment. Mỗi thuật toán được huấn luyện độc lập cho sáu nhiệm vụ (`post_topic`, `post_sentiment`, `post_spam`, `comment_role`, `comment_sentiment`, `comment_spam`), tổng cộng 12 cặp. Đây không phải multi-task learning dùng chung hàm loss. Mục tiêu là so sánh chất lượng mô hình, chi phí tính toán và khả năng giải thích trên cùng dữ liệu, đồng thời tạo hạ tầng dùng chung cho cả nhóm.

## 2. Dữ liệu và thiết kế thực nghiệm

Snapshot `csv-77e7dc2e929b`, seed 42. 4.187 bản ghi (953 bài viết, 3.234 bình luận), 934 split groups. Bảng dưới chỉ nêu số lượng theo manifest, không đọc nội dung Test.

| Đối tượng | Train | Validation | Test khóa | Tổng |
|---|---:|---:|---:|---:|
| Post | 667 | 141 | 145 | 953 |
| Comment | 2.300 | 475 | 459 | 3.234 |
| Tổng | 2.967 | 616 | 604 | 4.187 |

Các bản ghi được chuẩn hóa NFC, che thông tin định danh bằng regex, xử lý teencode có kiểm soát, gom nhóm trùng lặp và liên kết Post–Comment trước khi phân chia. Không xóa bản ghi để tối ưu điểm. CV 3-fold riêng theo task trong Train, dùng `split_group_id` để tránh trùng nhóm giữa fold fit và holdout. LS01 giữ những bản ghi hợp lệ; LS02 chỉ là ablation tùy chọn, chưa huấn luyện.

Metric chính: Macro F1 = trung bình F1 từng lớp, với F1 = 2PR/(P+R). Accuracy đo tỷ lệ đúng; Weighted F1 lấy trung bình theo support. Macro F1 phù hợp hơn để quan sát lớp thiểu số. Precision, Recall, support và confusion matrix giúp phát hiện sai lệch theo từng lớp. Xác suất đầu ra chưa calibration, không được diễn giải là độ tin cậy chắc chắn.

## 3. Lý thuyết và triển khai

### 3.1 Multinomial Naive Bayes (NB)

Với vector đặc trưng không âm x, dự đoán lớp c tối đa hóa `log P(c) + Σ x_j log P(f_j | c)`. Laplace/Lidstone smoothing: `P(f_j|c) = (N_cj + α)/(Σ N_ck + αd)`, trong đó d là số feature. α điều chỉnh độ trơn; `fit_prior` quyết định dùng prior theo dữ liệu hoặc prior đều. Giả định độc lập có điều kiện giúp tính toán nhanh, nhưng Word/Char n-gram tương quan và TF-IDF không phải count thuần, nên đây là cách dùng thực nghiệm của MultinomialNB, không phải mô hình sinh văn bản chính xác. Balanced sample weight là `n/(C n_c)`, chỉ áp dụng trên mẫu Train sau bước fit feature, làm tăng ảnh hưởng của lớp ít mẫu.

### 3.2 K-Nearest Neighbors (KNN)

KNN lưu vector Train và dự đoán theo k mẫu gần nhất. Euclidean: `sqrt(Σ (x_j-y_j)^2)`; cosine distance: `1 - (x·y)/(||x|| ||y||)`. Uniform vote cho mỗi láng giềng trọng số bằng nhau; distance vote tỷ lệ nghịch khoảng cách (nếu có khoảng cách bằng 0, các láng giềng khác bị loại khỏi phiếu theo sklearn). Brute-force sparse giữ tính tương thích TF-IDF, không chuyển toàn bộ ma trận sang dense. K thấp nhạy với nhiễu; k cao có thể lấn át lớp ít mẫu. Capped random oversampling bổ sung mẫu lớp ít trong Train đến tối đa `min(largest_class_count, 3*class_count)`, không làm thay đổi IDF. KNN tốn bộ nhớ và truy vấn hơn NB vì giữ mẫu fit; khoảng cách chỉ có ý nghĩa trong không gian feature của chính artifact.

### 3.3 Pipeline đặc trưng

BoW unigram; Word TF-IDF (1–2 gram); Char TF-IDF (2–5 gram); Hybrid Word+Char; Hybrid+Meta (18 cột metadata row-local, MaxAbsScaler). TF-IDF giảm ảnh hưởng token phổ biến; vocabulary, IDF và scaler chỉ fit trên Train/fold Train. Context nối các block văn bản Post riêng, không sử dụng nhãn bài viết. Teencode ON dùng dictionary seed độc lập khi CV; Outer Validation dùng dictionary đã review từ Train. Khác biệt dictionary cần được ghi rõ khi so sánh.

## 4. Ngân sách thử nghiệm và trình tự lựa chọn

| Giai đoạn | Cấu hình | CV fit | Validation fit | Quy tắc |
|---|---:|---:|---:|---|
| Baseline | 12 | 0 | 12 | Word TF-IDF, basic, không context, không balancing |
| Tuning | 288 | 864 | 12 | Chọn theo mean Macro F1 CV; lower std, no balancing, ID khi hòa |
| Feature | 60 | 180 | 12 | Cố định params/balance; CV chọn feature |
| Teencode | 24 | 72 | 24 | Word TF-IDF, ON/OFF; CV chọn nhánh |
| Context | 12 | 36 | 12 | Feature winner comment; basic; CV chọn nhánh |
| Combined | 36 | 108 (54 mới + 54 dùng lại) | 36 (18 mới + 18 dùng lại) | Provisional theo Validation Macro F1, rồi CV và độ đơn giản |

Tổng thực thi (không cộng lặp evidence tái sử dụng, không tính lần refit phục vụ audit): **1.206 CV fits và 90 Validation fits**. NB grid: α ∈ {0.1, 0.5, 1, 2}, fit_prior ∈ {true,false}, 2 chính sách balancing → 16 candidates/task. KNN grid: k ∈ {3,5,7,11}, 2 metric, 2 weights, 2 balancing → 32 candidates/task. Baseline NB α=1, fit_prior=true; KNN k=5, uniform, cosine, brute, n_jobs=1.

Các vòng ablation đầu chọn theo Train CV, đánh giá trên outer Validation. Combined chỉ kiểm chứng trên feature/params đã chọn, không tìm kiếm toàn bộ tích Descartes. Vì có chọn bằng Validation ở giai đoạn provisional, số điểm có thể lạc quan; Test chưa được dùng để chọn cấu hình.

## 5. Kết quả Baseline → Tuning → Feature → Provisional

Mọi điểm trong bảng là **Validation Macro F1**, không phải CV hoặc Test."""]
    parts += [table(['Model / Task','Baseline','Tuning','Feature','Provisional','Δ từ baseline (đpt)'], [[name(k),*[pct(v) for v in stages[k]],pp(stages[k][-1]-stages[k][0])] for k in KEYS]),'![Tiến trình Macro F1](a12_figures/validation_progress.svg)',
              'Tuning tăng Macro F1 ở 11/12 cặp; KNN Post Spam giảm so với baseline dù CV tăng. NB spam recall tăng từ 0 ở baseline lên 85% (Post) và khoảng 61,8% (Comment) sau tuning. Feature winner: Hybrid+Meta 5, Word TF-IDF 4, Hybrid 3. Bảy cặp tăng điểm so với tuned Word; KNN Comment Sentiment giảm trong bước này. Combined tăng điểm năm cặp so với feature winner, bảy cặp còn lại giữ điểm hoặc cấu hình. Không suy diễn rằng mọi kết quả sẽ tăng trên Test.',
              '### 5.1 Đối chứng balancing trong Train CV',table(['Model / Task','Không balance','Balance','Chính sách được chọn'],[[name(key(r)),pct(r['best_by_policy']['none']['cv_macro_f1_mean']),pct(next(v['cv_macro_f1_mean'] for k,v in r['best_by_policy'].items() if k!='none')),r['winner']['imbalance']] for r in tuning['results']]),
              'Giá trị trên là ứng viên tốt nhất trong mỗi chính sách, do đó không phải thử nghiệm chỉ thay đổi cân bằng tại đúng một bộ params. Chi tiết mọi trial: `tuning_trials.csv`.',
              '### 5.2 So sánh feature trong Train CV',table(['Model / Task',*FEATURES,'Winner'],[[name(k),*[pct(next(r['cv_macro_f1_mean'] for r in ft if key(r)==k and r['feature_id']==feature)) for feature in FEATURES],f[k]['selected_feature']] for k in KEYS]),
              '## 6. Ablation Teencode và Context', '### 6.1 Teencode (Word TF-IDF) — ON/OFF',table(['Model / Task','CV OFF','CV ON','Val OFF','Val ON','CV chọn'],[[name(k),*[pct(tc[k][col]) for col in ('cv_off_macro_f1','cv_on_macro_f1','validation_off_macro_f1','validation_on_macro_f1')],tc[k]['selected_variant']] for k in KEYS]),'![Teencode Delta](a12_figures/teencode_delta.svg)',
              'ON thắng 7/12 theo CV; Outer Validation tăng 4, hòa 2, giảm 6. Không đồng nhất kết quả này với phiên bản Hybrid/Meta ở bước Combined. Khác biệt nguồn dictionary CV/Validation là hạn chế chủ chốt.',
              '### 6.2 Context (các comment task, feature winner, TCN OFF)',table(['Model / Task','CV OFF','CV ON','Val OFF','Val ON','CV chọn'],[[name(k),*[pct(cx[k][col]) for col in ('cv_off_macro_f1','cv_on_macro_f1','validation_off_macro_f1','validation_on_macro_f1')],cx[k]['selected_context']] for k in KEYS if k in cx]),'![Context Delta](a12_figures/context_delta.svg)',
              'Comment-only thắng 6/6 theo CV. Validation context giúp KNN Role và tăng rất nhẹ NB Spam, nhưng giảm bốn cặp khác. Văn bản Post có thể lấn át comment ngắn; đây là giả thuyết về representation, không phải bằng chứng nhân quả.',
              '## 7. Cấu hình provisional và kết quả chi tiết', 'Chưa freeze; nhóm phải review toàn bộ 36 cặp trước Test. Bảng cấu hình ghi chính xác run theo `provisional_config_a.json`.',
              table(['Model / Task','Feature','Params','Balance','TCN','Context','CV mean ± std','Run ID'],[[name(k),selected[k]['feature_id'],'`'+json.dumps(selected[k]['params'],ensure_ascii=False,separators=(',',':'))+'`',selected[k]['imbalance'],selected[k]['variant'],str(selected[k]['context']),pct(selected[k]['cv_macro_f1_mean'])+' ± '+pct(selected[k]['cv_macro_f1_std']), '`'+selected[k]['run_id']+'`'] for k in KEYS]),
              'KNN Comment Role dùng context trong cấu hình provisional mặc dù CV context thấp hơn; lựa chọn theo outer Validation cần review trước freeze. Fallback comment-only `'+str(selected['knn','comment_role']['fallback_validation_run_id'])+'` (không tự thay thế vào bảng model chính).',
              table(['Model / Task','Accuracy','Macro P','Macro R','Macro F1','Weighted F1','Support'],[[name(k),*[pct(metrics[k][x]) for x in ('accuracy','macro_precision','macro_recall','macro_f1','weighted_f1')],metrics[k]['evaluation_count']] for k in KEYS]),
              '### 7.1 Chi phí tính toán trên môi trường thực nghiệm', 'Fit time gồm fit/transform feature và estimator theo runner. Batch inference time là thời gian đánh giá toàn bộ Validation đã transform, không phải latency API; kích thước pipeline là file joblib nén. Không dùng các số này như benchmark sản xuất.',
              table(['Model / Task','Feature dim','Fit (ms)','Eval batch (ms)','Pipeline (KiB)','Train hiệu dụng'],[[name(k),metrics[k]['feature_dimension'],f"{metrics[k]['fit_time_ms']:.1f}",f"{metrics[k]['evaluation_batch_ms']:.1f}",f"{metrics[k]['pipeline_size_bytes']/1024:.1f}",metrics[k]['imbalance_adjustment']['effective_train_count']] for k in KEYS]),
              '### 7.2 Spam metrics theo lớp dương',table(['Model / Task','Precision','Recall','F1','ROC AUC','AP'],[[name(k),*[pct(metrics[k][x]) for x in ('spam_precision','spam_recall','spam_f1','roc_auc','average_precision')]] for k in KEYS if k[1].endswith('spam')]),
              '## 8. Error analysis và Explainability (A11)', '13 artifacts gồm 12 provisional + fallback; 4.171 predictions xác minh trên Validation. Không công bố text hoặc entity ID. Biểu đồ tỷ lệ sai là Accuracy bổ sung, không thay thế Macro F1.', '![Tỷ lệ sai](a12_figures/validation_errors.svg)',
              table(['Task','Cả đúng','NB đúng riêng','KNN đúng riêng','Cả sai'],[[NAMES[task],*[error['paired_selected_errors'][task][x] for x in ('both_correct','nb_only_correct','knn_only_correct','both_wrong')]] for task in TASKS]),
              table(['Model / Task','Sai/tổng','Lỗi nhầm nhiều nhất','Số lần'],[[name(k),f"{errors[k]['overall']['errors']}/{errors[k]['overall']['support']}",errors[k]['confusion_errors'][0]['true_label']+' → '+errors[k]['confusion_errors'][0]['predicted_label'],errors[k]['confusion_errors'][0]['count']] for k in KEYS]),
              'Comment Role: 156/475 mẫu cả hai cùng sai. NB nhầm `other_opinion` → `answer` 134 lần, KNN 84 lần; hướng ngược lại 43/67. Comment Sentiment: NB nhầm neutral sang positive 37 và negative 33 mẫu, KNN nhầm positive/negative sang neutral 27/26 mẫu. Comment Spam: NB bỏ sót 8, KNN 22; Post Spam cả hai sai 8 nhưng NB FN=3, FP=5; KNN FN=6, FP=2. Post Sentiment chỉ có một positive Validation nên không suy diễn khả năng tổng quát. 50 low-signal comment: cả hai đúng 50/50 sentiment, nhưng role NB sai 21, KNN sai 9. Không đủ căn cứ loại bỏ toàn bộ low-signal. Chi tiết slice và điểm số nằm trong `ERROR_ANALYSIS.md`, `error_analysis.json`.',
              'NB giải thích bằng phân rã log-odds giữa lớp chọn và runner-up, gồm prior + đóng góp feature + phần còn lại. KNN trả rank, distance, label và normalized vote share theo đúng pipeline đã fit; mẫu oversampling có thể lặp. `include_explanation=True` cho model A, không tiết lộ vocabulary/ID/text huấn luyện. Giải thích là evidence mô hình, không phải nguyên nhân thực tế. Registry xác minh checksum trước load; fallback được công bố rõ; score không calibration.',
              '## 9. Kiến trúc Training Engine, Registry và Inference',
              '```mermaid\nflowchart TD\n  A[Locked snapshot + task config] --> B[Split manifest / task CV]\n  B --> C[Train or fold Train]\n  C --> D[Fit sparse feature transformer]\n  D --> E[Train-only balancing]\n  E --> F[NB / KNN estimator fit]\n  B --> G[Validation or CV holdout]\n  D --> H[Transform only]\n  G --> H\n  F --> I[Predict and evaluate]\n  H --> I\n  I --> J[Immutable run metadata / trusted artifact]\n  J --> K[Registry validation + provisional run]\n  K --> L[Inference Core + explanation]\n  L --> M[Backend and Frontend]\n  X[Test locked until team freeze]\n```',
              'Shared engine gồm `ml/training/{data,features,imbalance,runner,config}.py`, metrics chung `ml/evaluation/metrics.py`. `ml/registry` aggregate run metadata từ mọi owner (36 pair slots), xác minh run ID, provenance, labels, score semantics, checksum, version và path; chỉ phục vụ lựa chọn đã được khai báo. `ml/inference` thực hiện post/comment/thread, compare hoặc best-per-task theo Validation; transform bằng fitted bundle/dictionary, không fit và không đọc dataset. Cung cấp interface Python cho B/C; hiện chưa xác nhận end-to-end backend/frontend hoặc toàn bộ artifacts B/C. Joblib tin cậy local, không nhận upload tùy ý.',
              '## 10. Leakage prevention và bằng chứng',
              table(['Rủi ro','Biện pháp','Evidence'],[['Trùng nhóm','Grouped split; chung post/child và duplicate groups','0 overlap, 0 reviewed-edge crossing'],['Fit trên held-out','Fit vocabulary/IDF/scaler trên Train hoặc fold Train; holdout transform only','feature_experiment_leakage.json'],['Imbalance','Weight/oversample sau fit feature; chỉ fold Train','tuning_leakage.json'],['Teencode','Seed độc lập trong CV; dictionary full-Train review cho Val','teencode_leakage.json'],['Context','Chỉ post text; comment task CV fold; không post labels','context_leakage.json'],['Selection leakage','CV selection trước outer Val; provisional dùng Val, không Test','combined_leakage.json'],['Artifact / provenance','Checksum + reload parity, safe path, version; null Test','inference_integration_audit.json']]),
              table(['Audit','Status','Test giữ lại','Group overlap','Cross duplicate edge'],[[n,a['status'],a['test_rows_retained_by_trainer'],a['split_group_overlap'],a['duplicate_edge_crossings']] for n,a in leaks.items()]),
              'Các audit ghi nhận raw không đổi, thống nhất split/CV hash, giữ 31 reviewed duplicate edges; 3 ngoại lệ normalized duplicate benign đã được ghi tài liệu. Không bảo đảm phát hiện mọi paraphrase. Từ điển: token count được kiểm tra lại trên Train, lịch sử quyết định thủ công không thể tái dựng hoàn toàn. Validation được dùng nhiều lần nên có nguy cơ optimism; chỉ Test sau freeze mới cung cấp kiểm tra độc lập.',
              f"Registry audit: {audit['registry_runs']} runs, {audit['selected_pairs']}/36 provisional pairs trên máy, {audit['validation_artifacts_audited']} artifacts, {audit['validation_predictions_verified']} predictions, {audit['registry_issues']} registry issues. Explainability: {error['explanations_verified']} mẫu Validation và {audit['smoke']['explanations_verified']} smoke predictions đã xác minh. Test evaluated=false.",
              '## 11. Kết luận, giới hạn và công việc còn lại', 'NB có Macro F1 cao hơn KNN trên '+str(sum(metrics['naive_bayes',task]['macro_f1']>metrics['knn',task]['macro_f1'] for task in TASKS))+'/6 task provisional; KNN vẫn có ưu thế ở Post Sentiment. Chọn dựa trên Macro F1 và per-class/error/chi phí, không xếp hạng thử nghiệm Test. Với Comment Role, nhầm vai trò cần nghiên cứu thêm; corpus nhỏ, imbalance, sự tương quan n-gram, context và low-signal là giới hạn. Bounded combined không đảm bảo optimum; LS02, manual semantic review và calibration chưa thực hiện. Tất cả kết luận chỉ phản ánh Validation snapshot.',
              '**A08/G2–G3 chưa hoàn tất**: nhóm review và freeze 36 cấu hình/run IDs; sau đó mỗi owner đánh giá Test theo protocol đúng một lần, không điều chỉnh params theo Test. Registry final, backend/frontend smoke, benchmark API/UI và review nhóm vẫn cần hoàn thiện. A12 là báo cáo ML hiện tại, phần kết quả Test để trống đúng yêu cầu.',
              table(['Task','NB Test Macro F1','KNN Test Macro F1'],[[NAMES[task],'Chưa đánh giá','Chưa đánh giá'] for task in TASKS]),
              '## Phụ lục A. Per-class Precision / Recall / F1 và support (Validation)']
    for k in KEYS:
        m=metrics[k]
        parts += ['### '+name(k),table(['Label','Precision','Recall','F1','Support'],[[label,*[pct(m['per_class'][label][x]) for x in ('precision','recall','f1')],m['per_class'][label]['support']] for label in m['labels']]),'Confusion matrix (hàng true, cột predicted):',table(['True / Pred',*m['labels']],[[label,*row] for label,row in zip(m['labels'],m['confusion_matrix'])])]
    parts += ['## Phụ lục B. Tái tạo báo cáo và nguồn bằng chứng','Chạy tại root: `python -m ml.evaluation.report_a`. Chỉ đọc các báo cáo aggregate, config và checksum manifest; không đọc raw/processed records, predictions cấp cá nhân, model binary, không train, không mở Test. Các lệnh `python -m ml.training.baseline_a`, `tuning_a`, `feature_experiments_a`, `teencode_experiments_a`, `context_experiments_a`, `combined_experiments_a` (cùng namespace `ml.training`) là các bước tái lập thực nghiệm riêng, không được chạy khi chỉ muốn tái tạo báo cáo. QA: `python -m unittest discover -s tests -q`; audit: `python -m ml.inference.audit`; error analysis: `python -m ml.inference.error_analysis_a`. Các nguồn đầy đủ chứa trial/fold, per-class, run IDs và provenance:',table(['Nguồn','SHA-256'],[[f'[{file}]({file})','`'+digest+'`'] for file,digest in sorted(sources.items())]),'Split SHA-256: `'+leaks['baseline']['split_version']+'`\n\nCV SHA-256: `'+leaks['baseline']['cv_version']+'`']
    report = p/'ML_REPORT_A.md'
    report.write_text('\n\n'.join(parts)+'\n',encoding='utf-8')
    return report


if __name__ == '__main__':
    print(generate())

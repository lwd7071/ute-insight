# V6: Hiệu chỉnh riêng Post Sentiment

Phiên chạy `5bfaea469c9b4812b7bab6a311218824`, snapshot `v6-bc07ac9143f6`. Đối chứng là hai cấu hình V6 real-only đã lưu từ phiên `1a2a9b056bd74156b28c102bb922f09b`.

Sàng lọc 121 cấu hình cơ sở (NB và KNN) với 12 cặp trọng số quyết định, tổng 1.452 tổ hợp trên ba fold Train cố định. Xác nhận shortlist trên ba fold Train phân nhóm độc lập (seed 97). Chỉ thay cấu hình khi điểm trung bình hai sơ đồ tăng và mỗi sơ đồ không giảm quá 1 điểm phần trăm so với đối chứng. Validation không dùng để chọn ứng viên.

Train có 1.241 post thật, trong đó 1.021 đủ điều kiện sentiment. Positive hợp lệ chỉ 26. Thử bổ sung 135 Positive synthetic sẵn có vào fold Train ở các liều 0%, 50%, 100%. Hai cấu hình được chọn đều dùng 0% synthetic. Validation đủ 266 post thật với 227 Neutral, 32 Negative và 7 Positive. Test không được mở hoặc chấm.

| Model | CV cũ (2 sơ đồ) | CV mới (2 sơ đồ) | Val F1 cũ | Val F1 mới | Val Accuracy mới | Val Macro P | Val Macro R |
|---|---:|---:|---:|---:|---:|---:|---:|
| naive_bayes | 62.98% | 64.72% | 49.78% | 52.18% | 87.22% | 53.49% | 51.07% |
| knn | 51.34% | 59.44% | 35.08% | 43.42% | 85.34% | 48.65% | 41.39% |

NB đạt mục tiêu 50% Macro F1. KNN tăng 8,34 điểm phần trăm nhưng chưa đạt 50%. Hai cấu hình đều bỏ sót 7/7 Positive. NB Negative F1 tăng 57,58% lên 63,33%, KNN tăng 19,72% lên 37,50%. Đây là kết quả Validation thăm dò, không phải Test độc lập.

## Cấu hình được chọn

### naive_bayes

```json
{
  "recipe": {
    "signal_weight": 2.0,
    "skip_flagged": false,
    "feature": {
      "variant": "basic",
      "feature_id": "tfidf_hybrid",
      "context": false,
      "low_signal": "LS01"
    },
    "cues": false,
    "chi2": 0,
    "estimator": "control"
  },
  "config": {
    "candidate_id": "nb-3",
    "params": {
      "alpha": 0.05,
      "fit_prior": true
    },
    "imbalance": "balanced_sample_weight",
    "group_diverse": false
  },
  "dose": 0.0,
  "weights": [
    0.5,
    1.0
  ]
}
```

### knn

```json
{
  "recipe": {
    "feature": {
      "variant": "teencode",
      "feature_id": "tfidf_hybrid",
      "context": false,
      "low_signal": "LS01"
    },
    "cues": false,
    "chi2": 0,
    "estimator": "control",
    "signal_weight": 0.65,
    "skip_flagged": false
  },
  "config": {
    "candidate_id": "knn-02-1",
    "params": {
      "n_neighbors": 7,
      "weights": "distance",
      "metric": "cosine",
      "algorithm": "brute",
      "n_jobs": 1
    },
    "imbalance": "none",
    "group_diverse": true
  },
  "dose": 0.0,
  "weights": [
    2.0,
    4.0
  ]
}
```

Trọng số quyết định theo thứ tự Negative, Positive. Neutral có trọng số 1. Hậu nghiệm được chuẩn hóa lại, không diễn giải như xác suất đã hiệu chuẩn. Bốn pipeline được lưu cục bộ và kiểm tra replay qua hàm inference với đủ 266 post. Model registry chưa thay đổi.

Chỉ báo cáo tổng hợp được công bố. Không đưa raw, dự đoán theo dòng hoặc pipeline V6 riêng tư vào repository công khai.

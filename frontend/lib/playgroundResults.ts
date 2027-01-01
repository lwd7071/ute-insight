import type { PredictRequest, V5PredictResponse } from "./apiClient";

export const PLAYGROUND_MODELS = [
  { id: "naive_bayes", label: "NB" },
  { id: "knn", label: "KNN" },
  { id: "svm", label: "SVM" },
  { id: "logistic_regression", label: "LR" },
  { id: "decision_tree", label: "DT" },
  { id: "random_forest", label: "RF" },
] as const;

export function createPlaygroundResults(request: PredictRequest, response: V5PredictResponse) {
  const models = PLAYGROUND_MODELS.filter(model => request.model_ids.includes(model.id));
  const tasks = request.task_ids.map(id => {
    const rows = models.map(({ id: modelId }) => {
      const prediction = response.predictions.find(p => p.model_id === modelId && p.task_id === id);
      const issue = response.errors?.find(error => error.model_id === modelId && error.task_id === id);
      const status = issue?.code === "context_required" ? "Cần bài viết gốc"
        : prediction?.status === "ok" ? prediction.label ?? "Không có nhãn"
        : prediction?.status === "error" || (!prediction && issue && issue.code !== "artifact_unavailable") ? "Lỗi dự đoán"
        : prediction || issue ? "Chưa sẵn sàng" : "API không trả kết quả";
      return { modelId, prediction, issue, status };
    });
    // Keep the comparison pool intact when the UI filters the visible rows.
    const scored = rows.flatMap(({ prediction }) => {
      const score = prediction?.validation?.macro_f1;
      return prediction?.status === "ok" && score != null ? [score] : [];
    });
    return {
      id, rows,
      agreement: response.agreement_by_task[id],
      bestF1: String(response.registry_profile) !== "mixed_versions" && scored.length > 0 ? Math.max(...scored) : null,
      scoredCount: scored.length,
    };
  });
  return { response, models, tasks };
}

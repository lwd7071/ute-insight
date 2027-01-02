// Synthetic browser and unit test data. No trained run or measured metric.
export const identity = {
  dataset_version: "TEST FIXTURE ONLY",
  split_version: "fixture-split",
  cv_version: "fixture-cv",
  release_sha256: "fixture-release",
  registry_profile: "demo_baseline",
};

export const modelIds = ["naive_bayes", "knn", "svm", "logistic_regression", "decision_tree", "random_forest"];
export const postTasks = ["post_topic", "post_sentiment", "post_spam"];

export function fixtureResponse(request) {
  const predictions = [];
  const errors = [];
  const agreement_by_task = {};
  for (const task_id of request.task_ids) {
    const successful = [];
    for (const model_id of request.model_ids) {
      if (model_id === "logistic_regression") continue; // Omitted pair.
      if (["knn", "svm"].includes(model_id)) {
        const code = model_id === "svm" ? "inference_failed"
          : request.entity_type === "comment" ? "context_required" : "artifact_unavailable";
        errors.push({ model_id, task_id, code, message: "Synthetic failure" });
        predictions.push({
          model_id, task_id, status: model_id === "svm" ? "error" : "unavailable",
          validation: { run_id: "fixture-unavailable", feature_id: "fixture", accuracy: 0.99, macro_f1: 0.99 },
        });
        continue;
      }
      successful.push(model_id);
      const score = { naive_bayes: 0.4, decision_tree: 0.6, random_forest: 0.8 }[model_id];
      const run_id = `fixture-${model_id}`;
      predictions.push({
        model_id, task_id, run_id, status: "ok", label: `Fixture · ${request.text}`,
        score_type: "probability_uncalibrated", score_value: score, latency_ms: 1,
        validation: {
          run_id, feature_id: "fixture", accuracy: score, macro_f1: score, cv_macro_f1: 0.6545,
          cv_accuracy: null, train_count: 1241, evaluation_count: 266, synthetic_percent: 0, context_required: false,
        },
      });
    }
    agreement_by_task[task_id] = {
      successful_models: successful.length,
      mode_labels: successful.length ? [`Fixture · ${request.text}`] : [],
      agreement_ratio: successful.length ? 1 : null,
      distinct_labels: successful.length ? 1 : 0,
      tie: false,
    };
  }
  if (request.implementation && request.implementation !== "optimized") {
    const score = request.implementation === "manual" ? .52 : .68;
    return { ...identity, registry_profile: "v6_paired", implementation: request.implementation,
      entity_type: request.entity_type, errors, agreement_by_task,
      predictions: predictions.map(p=>({
        ...p, implementation: request.implementation, context_used: false,
        ...(p.status === "ok" ? {
          validation: {...p.validation, macro_f1: score, accuracy: score, cv_macro_f1: null},
        } : {}),
      })),
    };
  }
  return { ...identity, entity_type: request.entity_type, predictions, errors, agreement_by_task };
}

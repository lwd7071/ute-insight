import assert from "node:assert/strict";
import { test } from "node:test";
import { createPlaygroundResults } from "../lib/playgroundResults.ts";
import { fixtureResponse, modelIds, postTasks } from "./fixtures/playground.mjs";

const request = { text: "Kiểm thử", entity_type: "post", model_ids: modelIds, task_ids: postTasks };

test("creates result tabs and pairs from the request, in comparison order", () => {
  const subset = { ...request, model_ids: ["random_forest", "naive_bayes"], task_ids: ["post_spam"] };
  const result = createPlaygroundResults(subset, fixtureResponse(subset));
  assert.deepEqual(result.models.map(model => model.label), ["NB", "RF"]);
  assert.deepEqual(result.tasks.map(task => task.id), subset.task_ids);
  assert.deepEqual(result.tasks[0].rows.map(row => row.modelId), ["naive_bayes", "random_forest"]);
});

test("distinguishes unavailable, error and omitted predictions", () => {
  const result = createPlaygroundResults(request, fixtureResponse(request));
  assert.deepEqual(result.tasks[0].rows.slice(1, 4).map(row => row.status), [
    "Chưa sẵn sàng", "Lỗi dự đoán", "API không trả kết quả",
  ]);
  const comment = { ...request, entity_type: "comment", model_ids: ["knn"], task_ids: ["comment_role"] };
  const context = createPlaygroundResults(comment, fixtureResponse(comment));
  assert.equal(context.tasks[0].rows[0].status, "Cần bài viết gốc");
  assert.equal(context.tasks[0].bestF1, null);
});

test("keeps agreement and the F1 ranking scoped to the entire comparison", () => {
  const result = createPlaygroundResults(request, fixtureResponse(request));
  const task = result.tasks[0];
  const nb = task.rows.find(row => row.modelId === "naive_bayes");
  assert.equal(task.agreement.successful_models, 3);
  assert.equal(task.agreement.agreement_ratio, 1);
  assert.equal(task.bestF1, 0.8);
  assert.equal(task.scoredCount, 3);
  assert.equal(nb.prediction.validation.macro_f1, 0.4);
});

test("keeps Validation metrics without ranking a mixed release", () => {
  const response = { ...fixtureResponse(request), registry_profile: "mixed_versions" };
  const { tasks } = createPlaygroundResults(request, response);
  assert.equal(tasks[0].scoredCount, 3);
  assert.equal(tasks[0].rows[0].prediction.validation.macro_f1, 0.4);
  assert.equal(tasks[0].bestF1, null);
});

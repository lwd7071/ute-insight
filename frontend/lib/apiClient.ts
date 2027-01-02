/**
 * Typed /api/v1 client for UTE Insight FastAPI backend (Owner B contract in PROJECT_SPEC.md §9).
 * Uses NEXT_PUBLIC_API_BASE_URL (default: http://127.0.0.1:8000/api/v1).
 */

export const API_BASE_URL =
  (typeof process !== "undefined" && process.env.NEXT_PUBLIC_API_BASE_URL) ||
  "http://127.0.0.1:8000/api/v1";

export type DataSource = "api" | "local-data" | "mock";

export interface ApiResult<T> {
  ok: boolean;
  source: DataSource;
  data: T | null;
  error?: string;
}

export interface HealthResponse {
  status: string;
  version?: string;
  dataset_version?: string;
}

export interface SearchRequest {
  query: string;
  top_k?: number;
  mode?: "post_and_comment" | "post_only" | "comment_only";
  filters?: {
    hide_spam?: boolean;
    prefer_answers?: boolean;
    topic?: string;
  };
  label_source?: "gold" | "predicted";
}

export interface SearchHit {
  doc_id: string;
  post_id?: string;
  doc_type: "post" | "comment";
  text: string;
  parent_text?: string | null;
  relevance_score: number;
  label_source?: string;
}

export interface SearchResponse {
  query: string;
  results: SearchHit[];
  total?: number;
}

export type ModelImplementation = "optimized" | "library" | "manual";

export interface PredictRequest {
  implementation?: ModelImplementation;
  text: string;
  entity_type?: "post" | "comment";
  model_ids: string[];
  task_ids: string[];
  selection?: "compare" | "best";
  include_explanation?: boolean;
  parent_text?: string;
}

export type PredictionExplanation =
  | { method: "nb_log_odds"; predicted_label: string; comparison_label: string; log_odds_margin: number; block_contributions: Array<{ block: string; log_odds_contribution: number }> }
  | { method: "knn_neighbor_vote"; predicted_label: string; metric: string; weights: string; k: number; neighbors: Array<{ rank: number; label: string; distance: number; vote_share: number }> };

export interface PredictionItem {
  implementation?: ModelImplementation;
  model_id: string;
  task_id: string;
  run_id: string | null;
  model_version?: string | null;
  label: string | null;
  score_type: "probability_uncalibrated" | "decision_score" | "not_available";
  score_value: number | null;
  latency_ms?: number | null;
  context_used?: boolean;
  fallback_used?: boolean;
  selected_run_id?: string | null;
  selection_status?: "provisional" | null;
  explanation?: PredictionExplanation | null;
  explanation_status?: "ok" | "not_available" | "explanation_failed" | null;
  explanation_latency_ms?: number | null;
  status: "ok" | "planned" | "unavailable" | "error";
}

export interface PredictResponse {
  request_id?: string;
  entity_type: "post" | "comment";
  predictions: PredictionItem[];
  errors?: Array<{ code: string; message: string; model_id?: string; task_id?: string }>;
}

export interface PostsListItem {
  id: string;
  entity: "post" | "comment";
  post_id: string;
  split: "train" | "validation";
  text_basic: string;
  text_clean: string;
  topic?: string;
  comment_role?: string;
  sentiment: string;
  is_spam: "0" | "1" | number;
}

export interface PostsListResponse {
  items: PostsListItem[];
  total: number;
  dataset_version?: string;
}

async function requestJson<T>(
  path: string,
  init?: RequestInit,
  timeoutMs = 3500,
): Promise<ApiResult<T>> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers ?? {}),
      },
      signal: controller.signal,
    });
    if (!response.ok) {
      return {
        ok: false,
        source: "mock",
        data: null,
        error: `HTTP ${response.status}`,
      };
    }
    const payload = (await response.json()) as T;
    return { ok: true, source: "api", data: payload };
  } catch (err) {
    const message = err instanceof Error ? err.message : "Network unavailable";
    return { ok: false, source: "mock", data: null, error: message };
  } finally {
    clearTimeout(timer);
  }
}

async function requestLocalJson<T>(path: string, init?: RequestInit): Promise<ApiResult<T>> {
  try {
    const response = await fetch(path, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers ?? {}),
      },
    });
    if (!response.ok) {
      return { ok: false, source: "mock", data: null, error: `Local HTTP ${response.status}` };
    }
    const payload = (await response.json()) as T;
    return { ok: true, source: "local-data", data: payload };
  } catch (err) {
    const message = err instanceof Error ? err.message : "Local API unavailable";
    return { ok: false, source: "mock", data: null, error: message };
  }
}

export async function checkHealth(): Promise<ApiResult<HealthResponse>> {
  const remote = await requestJson<HealthResponse>("/health", { method: "GET" }, 1500);
  if (remote.ok) return remote;
  const local = await requestLocalJson<{ available?: boolean; dataset_version?: string }>(
    "/api/local/overview",
    { method: "GET" },
  );
  if (local.ok && local.data?.available) {
    return {
      ok: true,
      source: "local-data",
      data: { status: "ok", dataset_version: local.data.dataset_version },
    };
  }
  return remote;
}

export async function searchDocuments(body: SearchRequest): Promise<ApiResult<SearchResponse>> {
  const remote = await requestJson<SearchResponse>("/search", {
    method: "POST",
    body: JSON.stringify(body),
  });
  if (remote.ok || body.label_source === "predicted") return remote;
  return requestLocalJson<SearchResponse>("/api/local/search", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function predictText(body: PredictRequest): Promise<ApiResult<PredictResponse>> {
  return requestJson<PredictResponse>("/predict", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function fetchPosts(params?: {
  entity?: "all" | "post" | "comment";
  q?: string;
  split?: "all" | "train" | "validation";
  topic?: string;
  comment_role?: string;
  sentiment?: string;
  is_spam?: string;
  limit?: number;
  offset?: number;
}): Promise<ApiResult<PostsListResponse>> {
  const query = new URLSearchParams();
  if (params?.entity && params.entity !== "all") query.set("entity", params.entity);
  if (params?.q) query.set("q", params.q);
  if (params?.split && params.split !== "all") query.set("split", params.split);
  for (const field of ["topic", "comment_role", "sentiment", "is_spam"] as const) {
    const value = params?.[field];
    if (value) query.set(field, value);
  }
  if (params?.limit) query.set("limit", String(params.limit));
  if (params?.offset) query.set("offset", String(params.offset));
  const qs = query.toString() ? `?${query.toString()}` : "";
  return requestJson<PostsListResponse>(`/v5/dataset-records${qs}`, { method: "GET" }, 30000);
}

export interface ValidationPerformance {
  run_id: string;
  model_version?: string | null;
  dataset_version?: string | null;
  feature_id: string;
  context_required: boolean;
  accuracy: number | null;
  macro_f1: number | null;
  weighted_f1: number | null;
  cv_macro_f1: number | null;
  cv_accuracy: number | null;
  evaluation_count: number | null;
  train_count: number | null;
  synthetic_percent: number | null;
  labels?: string[] | null;
  per_class?: Record<string, { precision: number; recall: number; f1: number; support: number }> | null;
  confusion_matrix?: number[][] | null;
}

export interface V5Identity {
  dataset_version: string;
  release_sha256: string;
  registry_profile?: "provisional" | "demo_baseline" | "v6_local" | "mixed_versions" | "v6_paired";
  implementation?: ModelImplementation;
  split_version: string;
  cv_version: string;
  test_locked: true;
}

export interface V5ModelRow {
  model_id: string;
  task_id: string;
  owner: string;
  status: "provisional" | "unselected" | "missing";
  selected: ValidationPerformance | null;
  fallback: ValidationPerformance | null;
}

export interface V5ModelsResponse extends V5Identity {
  selected_count: number;
  items: V5ModelRow[];
}

export interface V5PredictionItem extends PredictionItem {
  validation: ValidationPerformance | null;
}

export interface V5PredictResponse extends V5Identity, Omit<PredictResponse, "predictions"> {
  predictions: V5PredictionItem[];
  agreement_by_task: Record<string, {
    successful_models: number;
    mode_labels: string[];
    agreement_ratio: number | null;
    distinct_labels: number;
    tie: boolean;
  }>;
}

export function fetchV5Models(implementation: ModelImplementation = "optimized") {
  return requestJson<V5ModelsResponse>(implementation === "optimized" ? "/v5/models" : "/v5/models?implementation=" + implementation, { method: "GET" }, 30000);
}

export function predictV5(body: PredictRequest) {
  return requestJson<V5PredictResponse>("/v5/predict", {
    method: "POST", body: JSON.stringify(body),
  }, 120000);
}

export interface ModelSearchHit extends SearchHit {
  post_id: string;
  split: "train" | "validation";
  labels: { topic?: string; comment_role?: string; sentiment: string; is_spam: string };
  post_labels: { topic?: string; sentiment: string; is_spam: string };
  cosine_score: number;
  topic_affinity: number | null;
}
export type ModelSearchLists = { post: ModelSearchHit[]; comment: ModelSearchHit[] };
export interface ModelSearchGroup {
  implementation?: ModelImplementation;
  model_id: string;
  model_version?: string;
  status: "ok" | "unavailable";
  query_topic?: string;
  results: ModelSearchLists;
  error?: string;
}
export interface ModelSearchResponse {
  implementation?: ModelImplementation;
  query: string;
  corpus_version: string;
  corpus_counts: {post:number;comment:number};
  candidate_counts: {post:number;comment:number};
  label_source: "gold";
  top_k: number;
  baseline: ModelSearchLists;
  models: ModelSearchGroup[];
  test_locked: true;
}
export function compareSearch(body: SearchRequest & {model_ids:string[]; implementation?:ModelImplementation}) {
  return requestJson<ModelSearchResponse>("/v5/model-search",{method:"POST",body:JSON.stringify(body)},120000);
}
export type ComparisonImplementation = "manual" | "library";
export interface ComparisonRow {
  task: string;
  model: string;
  implementation: ComparisonImplementation;
  macro_f1: number;
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  fit_seconds: number;
  predict_seconds: number;
  train_count: number;
  validation_count: number;
  feature_count?: number | null;
  pair_label_agreement?: number | null;
  labels: string[];
  confusion_matrix: number[][];
  per_class: Array<{label: string; precision: number; recall: number; f1: number; support: number}>;
  config: Record<string, string | number | boolean | null | Array<string | number | boolean | null>>;
}
export interface ManualComparisonResponse {
  status: "ready" | "unavailable";
  version: string | null;
  protocol_summary?: string | null;
  protocol_feature?: string | null;
  rows: ComparisonRow[];
  split: "validation";
  test_locked: true;
}

export function fetchManualComparison() {
  return requestJson<ManualComparisonResponse>("/evaluation/manual-comparison", {method: "GET"}, 10000);
}

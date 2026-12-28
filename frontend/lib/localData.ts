import fs from "node:fs";
import path from "node:path";

export interface ProcessedRecord {
  id: string;
  entity: "post" | "comment";
  post_id: string;
  split: "train" | "validation" | "test";
  text_basic: string;
  text_clean: string;
  topic?: string;
  comment_role?: string;
  sentiment: string;
  is_spam: "0" | "1";
}

export interface RealModelRun {
  run_id: string;
  model_id: string;
  task_id: string;
  owner: string;
  feature_id: string;
  teencode_enabled: boolean;
  context_required: boolean;
  hyperparameters: Record<string, unknown>;
  accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  fit_time_ms: number;
  labels: string[];
  per_class: Record<string, { precision: number; recall: number | null; f1: number | null; support: number }>;
  confusion_matrix: number[][];
}

export interface LocalOverviewPayload {
  available: boolean;
  dataset_version: string;
  posts_total: number;
  comments_total: number;
  split_groups: number;
  splits: {
    post: { train: number; validation: number; test: number };
    comment: { train: number; validation: number; test: number };
  };
  topic_distribution: Array<{ label: string; count: number; pct: number }>;
  comment_role_distribution: Array<{ label: string; count: number; pct: number }>;
  best_runs: Record<string, Record<string, RealModelRun>>;
}

function resolveRepoRoot(): string {
  const cwd = process.cwd();
  if (fs.existsSync(path.join(cwd, "configs", "tasks.yaml"))) return cwd;
  const parent = path.resolve(cwd, "..");
  if (fs.existsSync(path.join(parent, "configs", "tasks.yaml"))) return parent;
  return cwd;
}

/** RFC-4180 compliant CSV parser handling quotes, commas, and newlines inside fields. */
function parseCsv(content: string): Array<Record<string, string>> {
  const cleaned = content.replace(/^\uFEFF/, "");
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < cleaned.length; i++) {
    const ch = cleaned[i];
    if (inQuotes) {
      if (ch === '"') {
        if (cleaned[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && cleaned[i + 1] === "\n") i++;
      row.push(field);
      field = "";
      if (row.length > 1 || row[0] !== "") rows.push(row);
      row = [];
    } else {
      field += ch;
    }
  }
  if (field !== "" || row.length > 0) {
    row.push(field);
    if (row.length > 1 || row[0] !== "") rows.push(row);
  }

  if (rows.length < 2) return [];
  const headers = rows[0].map((h) => h.trim());
  const result: Array<Record<string, string>> = [];
  for (let r = 1; r < rows.length; r++) {
    const values = rows[r];
    const obj: Record<string, string> = {};
    for (let c = 0; c < headers.length; c++) {
      obj[headers[c]] = values[c] ?? "";
    }
    result.push(obj);
  }
  return result;
}

let cachedRecords: ProcessedRecord[] | null = null;
let cachedPostTextById: Map<string, string> | null = null;
let cachedIdf: Map<string, number> | null = null;
let cachedDocVectors: Array<{ record: ProcessedRecord; norm: number; tf: Map<string, number> }> | null = null;

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .normalize("NFC")
    .replace(/[^\p{L}\p{N}\s_[\]]+/gu, " ")
    .split(/\s+/)
    .filter((t) => t.length >= 2);
}

export function loadProcessedRecords(): ProcessedRecord[] {
  if (cachedRecords) return cachedRecords;
  const root = resolveRepoRoot();
  const postsPath = path.join(root, "data", "processed", "posts_processed.csv");
  const commentsPath = path.join(root, "data", "processed", "comments_processed.csv");
  if (!fs.existsSync(postsPath) || !fs.existsSync(commentsPath)) {
    return [];
  }

  const postsRaw = parseCsv(fs.readFileSync(postsPath, "utf-8"));
  const commentsRaw = parseCsv(fs.readFileSync(commentsPath, "utf-8"));

  const records: ProcessedRecord[] = [];
  const postMap = new Map<string, string>();

  for (const r of postsRaw) {
    const textBasic = r.text_basic || "";
    const textClean = r.text_clean || textBasic;
    postMap.set(r.post_id, textClean);
    records.push({
      id: r.post_id,
      entity: "post",
      post_id: r.post_id,
      split: (r.split as ProcessedRecord["split"]) || "train",
      text_basic: textBasic,
      text_clean: textClean,
      topic: r.topic,
      sentiment: r.sentiment,
      is_spam: r.is_spam === "1" ? "1" : "0",
    });
  }

  for (const r of commentsRaw) {
    records.push({
      id: r.comment_id,
      entity: "comment",
      post_id: r.post_id,
      split: (r.split as ProcessedRecord["split"]) || "train",
      text_basic: r.text_basic || "",
      text_clean: r.text_clean || r.text_basic || "",
      comment_role: r.comment_role,
      sentiment: r.sentiment,
      is_spam: r.is_spam === "1" ? "1" : "0",
    });
  }

  cachedRecords = records;
  cachedPostTextById = postMap;
  return records;
}

function ensureSearchIndex() {
  if (cachedDocVectors && cachedIdf) return;
  const records = loadProcessedRecords();
  const df = new Map<string, number>();
  const rawDocs = records.map((record) => {
    const tokens = tokenize(`${record.text_clean} ${record.text_basic}`);
    const tf = new Map<string, number>();
    for (const tok of tokens) {
      tf.set(tok, (tf.get(tok) ?? 0) + 1);
    }
    for (const tok of tf.keys()) {
      df.set(tok, (df.get(tok) ?? 0) + 1);
    }
    return { record, tf };
  });

  const nDocs = Math.max(1, records.length);
  const idf = new Map<string, number>();
  for (const [tok, freq] of df.entries()) {
    idf.set(tok, Math.log((1 + nDocs) / (1 + freq)) + 1);
  }

  cachedDocVectors = rawDocs.map(({ record, tf }) => {
    let sumSq = 0;
    for (const [tok, count] of tf.entries()) {
      const w = (1 + Math.log(count)) * (idf.get(tok) ?? 1);
      sumSq += w * w;
    }
    return { record, tf, norm: Math.sqrt(sumSq) || 1 };
  });
  cachedIdf = idf;
}

export function searchLocalCorpus(options: {
  query: string;
  mode: "post_and_comment" | "post_only" | "comment_only";
  topK: number;
  hideSpam: boolean;
  preferAnswers: boolean;
}) {
  ensureSearchIndex();
  if (!cachedDocVectors || !cachedIdf || cachedDocVectors.length === 0) {
    return [];
  }

  const qTokens = tokenize(options.query);
  if (qTokens.length === 0) return [];
  const qTf = new Map<string, number>();
  for (const t of qTokens) qTf.set(t, (qTf.get(t) ?? 0) + 1);

  let qSumSq = 0;
  const qWeights = new Map<string, number>();
  for (const [t, c] of qTf.entries()) {
    const w = (1 + Math.log(c)) * (cachedIdf.get(t) ?? 1);
    qWeights.set(t, w);
    qSumSq += w * w;
  }
  const qNorm = Math.sqrt(qSumSq) || 1;

  const scored: Array<{ record: ProcessedRecord; score: number }> = [];
  for (const doc of cachedDocVectors) {
    const r = doc.record;
    if (options.mode === "post_only" && r.entity !== "post") continue;
    if (options.mode === "comment_only" && r.entity !== "comment") continue;
    if (options.hideSpam && r.is_spam === "1") continue;

    let dot = 0;
    for (const [t, qw] of qWeights.entries()) {
      const count = doc.tf.get(t);
      if (count) {
        const dw = (1 + Math.log(count)) * (cachedIdf.get(t) ?? 1);
        dot += qw * dw;
      }
    }
    if (dot <= 0) continue;

    let cosine = dot / (qNorm * doc.norm);
    if (options.preferAnswers && r.entity === "comment" && r.comment_role === "answer") {
      cosine *= 1.15;
    }
    scored.push({ record: r, score: cosine });
  }

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, options.topK).map(({ record, score }) => ({
    doc_id: record.id,
    post_id: record.post_id,
    doc_type: record.entity,
    text: record.text_clean,
    parent_text:
      record.entity === "comment" ? (cachedPostTextById?.get(record.post_id) ?? null) : null,
    relevance_score: Number(score.toFixed(4)),
    label_source: "gold (local processed)",
  }));
}

export function scanRealModelRuns(): Record<string, Record<string, RealModelRun>> {
  const root = resolveRepoRoot();
  const modelsRoot = path.join(root, "artifacts", "models");
  const best: Record<string, Record<string, RealModelRun>> = {};
  if (!fs.existsSync(modelsRoot)) return best;

  for (const modelId of fs.readdirSync(modelsRoot)) {
    const modelDir = path.join(modelsRoot, modelId);
    if (!fs.statSync(modelDir).isDirectory()) continue;

    for (const taskId of fs.readdirSync(modelDir)) {
      const taskDir = path.join(modelDir, taskId);
      if (!fs.statSync(taskDir).isDirectory()) continue;

      for (const runId of fs.readdirSync(taskDir)) {
        const metaPath = path.join(taskDir, runId, "metadata.json");
        if (!fs.existsSync(metaPath)) continue;
        try {
          const meta = JSON.parse(fs.readFileSync(metaPath, "utf-8"));
          const val = meta?.metrics?.validation;
          if (!val || typeof val.macro_f1 !== "number") continue;

          const candidate: RealModelRun = {
            run_id: meta.run_id,
            model_id: meta.model_id,
            task_id: meta.task_id,
            owner: meta.owner,
            feature_id: meta.feature_id,
            teencode_enabled: Boolean(meta.teencode_enabled),
            context_required: Boolean(meta.context_required),
            hyperparameters: meta.hyperparameters ?? {},
            accuracy: val.accuracy,
            macro_f1: val.macro_f1,
            weighted_f1: val.weighted_f1,
            fit_time_ms: val.fit_time_ms ?? 0,
            labels: val.labels ?? meta.labels ?? [],
            per_class: val.per_class ?? {},
            confusion_matrix: val.confusion_matrix ?? [],
          };

          best[modelId] = best[modelId] ?? {};
          const prev = best[modelId][taskId];
          if (!prev || candidate.macro_f1 > prev.macro_f1) {
            best[modelId][taskId] = candidate;
          }
        } catch {
          // Ignore malformed metadata files
        }
      }
    }
  }
  return best;
}

export function loadLocalOverview(): LocalOverviewPayload {
  const root = resolveRepoRoot();
  const auditPath = path.join(root, "reports", "data_audit.json");
  const splitPath = path.join(root, "reports", "split_report.json");
  if (!fs.existsSync(auditPath) || !fs.existsSync(splitPath)) {
    return {
      available: false,
      dataset_version: "unknown",
      posts_total: 0,
      comments_total: 0,
      split_groups: 0,
      splits: {
        post: { train: 0, validation: 0, test: 0 },
        comment: { train: 0, validation: 0, test: 0 },
      },
      topic_distribution: [],
      comment_role_distribution: [],
      best_runs: {},
    };
  }

  const audit = JSON.parse(fs.readFileSync(auditPath, "utf-8"));
  const split = JSON.parse(fs.readFileSync(splitPath, "utf-8"));
  const postsTotal = audit.entities.post.rows as number;
  const commentsTotal = audit.entities.comment.rows as number;

  const topicEntries = Object.entries(audit.entities.post.labels.topic as Record<string, number>)
    .map(([label, count]) => ({
      label,
      count,
      pct: Number(((count / Math.max(1, postsTotal)) * 100).toFixed(1)),
    }))
    .sort((a, b) => b.count - a.count);

  const roleEntries = Object.entries(
    audit.entities.comment.labels.comment_role as Record<string, number>,
  )
    .map(([label, count]) => ({
      label,
      count,
      pct: Number(((count / Math.max(1, commentsTotal)) * 100).toFixed(1)),
    }))
    .sort((a, b) => b.count - a.count);

  return {
    available: true,
    dataset_version: "csv-77e7dc2e929b",
    posts_total: postsTotal,
    comments_total: commentsTotal,
    split_groups: split.groups as number,
    splits: {
      post: {
        train: split.counts.train["post:__size__:"],
        validation: split.counts.validation["post:__size__:"],
        test: split.counts.test["post:__size__:"],
      },
      comment: {
        train: split.counts.train["comment:__size__:"],
        validation: split.counts.validation["comment:__size__:"],
        test: split.counts.test["comment:__size__:"],
      },
    },
    topic_distribution: topicEntries,
    comment_role_distribution: roleEntries,
    best_runs: scanRealModelRuns(),
  };
}

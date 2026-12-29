"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import type { NeighborItem, RealModelRun } from "../lib/localData";
import { MODEL_MATRIX, TASK_LIST } from "../mocks/uteInsightMock";

interface Props {
  bestRuns: Record<string, Record<string, RealModelRun>>;
}

type CompareMetric = "macro_f1" | "accuracy" | "weighted_f1" | "fit_time_ms";

const SAMPLE_QUERIES: Record<"post" | "comment", string[]> = {
  post: [
    "Khi nào mở đăng ký học phần học kỳ hè?",
    "Xin đề thi lập trình Python năm trước",
    "Nhận làm bài tập giá rẻ liên hệ zalo",
  ],
  comment: [
    "Theo thông báo phòng đào tạo tuần sau mở đăng ký nha bạn",
    "Cảm ơn bạn nhiều nha",
    "Ib zalo nhận làm hộ giá rẻ",
  ],
};

export function ModelLabInteractive({ bestRuns }: Props) {
  const [selectedTask, setSelectedTask] = useState<string>("post_topic");
  const [selectedModel, setSelectedModel] = useState<string>("knn");
  const [metric, setMetric] = useState<CompareMetric>("macro_f1");
  const [neighborQuery, setNeighborQuery] = useState<string>(SAMPLE_QUERIES.post[0]);
  const [neighbors, setNeighbors] = useState<NeighborItem[]>([]);
  const [loadingNeighbors, setLoadingNeighbors] = useState(false);

  const taskMeta = TASK_LIST.find((t) => t.id === selectedTask) ?? TASK_LIST[0];
  const entity = taskMeta.entity;

  useEffect(() => {
    setNeighborQuery(SAMPLE_QUERIES[entity][0]);
  }, [entity]);

  useEffect(() => {
    let cancelled = false;
    async function loadNeighbors() {
      setLoadingNeighbors(true);
      try {
        const qs = new URLSearchParams({
          q: neighborQuery,
          entity,
          k: "5",
        });
        const res = await fetch(`/api/local/neighbors?${qs.toString()}`);
        if (!res.ok) throw new Error("Failed");
        const data = (await res.json()) as { neighbors?: NeighborItem[] };
        if (!cancelled) setNeighbors(data.neighbors ?? []);
      } catch {
        if (!cancelled) setNeighbors([]);
      } finally {
        if (!cancelled) setLoadingNeighbors(false);
      }
    }
    void loadNeighbors();
    return () => {
      cancelled = true;
    };
  }, [neighborQuery, entity]);

  const rows = MODEL_MATRIX.map((m) => {
    const run = bestRuns[m.id]?.[selectedTask] ?? null;
    const val = run
      ? run[metric]
      : metric === "macro_f1"
        ? m.metrics[selectedTask]
        : null;
    return { model: m, run, value: val };
  });

  const maxFitMs = Math.max(
    1,
    ...rows.map((r) => (r.run ? r.run.fit_time_ms : 0)),
  );

  const activeModelMeta = MODEL_MATRIX.find((m) => m.id === selectedModel) ?? MODEL_MATRIX[0];
  const activeRun = bestRuns[selectedModel]?.[selectedTask] ?? null;

  const handleExportJson = () => {
    const payload = {
      exported_at: new Date().toISOString(),
      task_id: selectedTask,
      models: rows.map((r) => ({
        model_id: r.model.id,
        owner: r.model.owner,
        status: r.run ? "completed_val" : "planned",
        run_id: r.run?.run_id ?? null,
        macro_f1: r.run?.macro_f1 ?? null,
        accuracy: r.run?.accuracy ?? null,
        weighted_f1: r.run?.weighted_f1 ?? null,
        fit_time_ms: r.run?.fit_time_ms ?? null,
        hyperparameters: r.run?.hyperparameters ?? null,
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `ute-insight-${selectedTask}-comparison.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex flex-col gap-6">
      {/* Header + Task Selector + Export */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div className="flex flex-col gap-1">
          <span className="text-[12px] font-mono text-light-tertiary dark:text-dark-tertiary">
            Model Lab · Interactive Comparison &amp; Explainability · Split: Validation
          </span>
          <h1 className="font-headline text-[28px] font-bold">Model Lab &amp; Trực quan hóa mô hình</h1>
          <p className="text-[14px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Chọn nhiệm vụ để so sánh trực quan 6 họ mô hình, sau đó bấm vào từng mô hình để xem cơ chế giải thích (KNN: Top-5 bài gần nhất kèm khoảng cách <code className="font-mono">d</code>; Tree/Forest: Feature Importance &amp; Confusion Matrix thật).
          </p>
        </div>
        <button
          type="button"
          onClick={handleExportJson}
          className="px-4 py-2 rounded-xl bg-light-surface-container dark:bg-dark-surface-container hover:bg-light-surface-container-high dark:hover:bg-dark-surface-container-high text-[13px] font-medium inline-flex items-center gap-1.5 shrink-0"
        >
          <span className="material-symbols-outlined text-[18px]">download</span>
          Export JSON
        </button>
      </div>

      {/* Task Tabs */}
      <div className="flex flex-wrap gap-2">
        {TASK_LIST.map((t) => {
          const active = t.id === selectedTask;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setSelectedTask(t.id)}
              className={
                active
                  ? "px-3.5 py-2 rounded-xl bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary text-[13px] font-medium"
                  : "px-3.5 py-2 rounded-xl bg-light-surface-container-low dark:bg-dark-surface-container-low text-light-on-surface-variant dark:text-dark-on-surface-variant hover:bg-light-surface-container dark:hover:bg-dark-surface-container text-[13px] font-medium"
              }
            >
              {t.label}
            </button>
          );
        })}
      </div>

      {/* Side-by-Side Comparison Bar Chart */}
      <section className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-headline text-[18px] font-semibold">
              So sánh 6 mô hình — {taskMeta.label}
            </h2>
            <p className="text-[12px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
              Bấm vào một dòng mô hình bên dưới để mở bảng trực quan hóa chi tiết.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5 text-[12px]">
            {(
              [
                ["macro_f1", "Macro F1"],
                ["accuracy", "Accuracy"],
                ["weighted_f1", "Weighted F1"],
                ["fit_time_ms", "Fit Time (ms)"],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => setMetric(k)}
                className={
                  metric === k
                    ? "px-3 py-1 rounded-full bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary font-medium"
                    : "px-3 py-1 rounded-full bg-light-surface dark:bg-dark-surface text-light-on-surface-variant dark:text-dark-on-surface-variant"
                }
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-col gap-2.5">
          {rows.map(({ model, run, value }) => {
            const isSelected = model.id === selectedModel;
            const pct =
              value === null
                ? 0
                : metric === "fit_time_ms"
                  ? Math.min(100, (value / maxFitMs) * 100)
                  : Math.min(100, value * 100);
            return (
              <button
                key={model.id}
                type="button"
                onClick={() => setSelectedModel(model.id)}
                className={
                  isSelected
                    ? "w-full text-left p-3.5 rounded-xl bg-light-surface dark:bg-dark-surface border-2 border-light-primary dark:border-dark-primary flex flex-col gap-2 transition-colors"
                    : "w-full text-left p-3.5 rounded-xl bg-light-surface/70 dark:bg-dark-surface/70 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 hover:border-light-primary/60 flex flex-col gap-2 transition-colors"
                }
              >
                <div className="flex items-center justify-between gap-2 text-[13px]">
                  <div className="flex items-center gap-2">
                    <span className="font-semibold">{model.name}</span>
                    <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-light-secondary-container dark:bg-dark-secondary-container text-light-on-secondary-container dark:text-dark-on-secondary-container">
                      Owner {model.owner}
                    </span>
                    {run && (
                      <span className="font-mono text-[11px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                        {run.feature_id}
                        {run.teencode_enabled ? " + teencode" : ""}
                        {run.context_required ? " + context" : ""}
                      </span>
                    )}
                  </div>
                  <span className="font-mono font-semibold">
                    {value !== null
                      ? metric === "fit_time_ms"
                        ? `${value.toFixed(1)} ms`
                        : value.toFixed(4)
                      : "planned"}
                  </span>
                </div>
                <div className="h-2.5 rounded-full bg-light-surface-container-high dark:bg-dark-surface-container-high overflow-hidden">
                  <div
                    className={
                      value !== null
                        ? "h-full rounded-full bg-light-primary dark:bg-dark-primary transition-all"
                        : "h-full rounded-full bg-light-outline-variant/40"
                    }
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* Model-Specific Explainability & Visual Inspector */}
      <section className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-headline text-[20px] font-semibold">
              Trực quan hóa: {activeModelMeta.name} ({taskMeta.label})
            </h2>
            <p className="text-[13px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
              Estimator: <code className="font-mono">{activeModelMeta.estimator}</code> · Score:{" "}
              <code className="font-mono">{activeModelMeta.scoreType}</code>
              {activeRun ? ` · run_id: ${activeRun.run_id.slice(0, 10)}...` : " · chưa có artifact từ Owner " + activeModelMeta.owner}
            </p>
          </div>
          <Link
            href={`/models/${activeModelMeta.id}`}
            className="text-[13px] font-medium text-light-primary dark:text-dark-primary hover:underline"
          >
            Trang chi tiết mô hình →
          </Link>
        </div>

        {/* 1. KNN / Nearest Neighbors Distance Visualization (real TF-IDF cosine distance d = 1 - cos) */}
        <div className="rounded-xl bg-light-surface dark:bg-dark-surface p-4 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-headline text-[15px] font-semibold">
                {selectedModel === "knn"
                  ? `Top-5 láng giềng gần nhất (KNN — khoảng cách cosine d = 1 - cos)`
                  : `5 ${entity === "post" ? "bài viết" : "bình luận"} Train liên quan nhất (đối chiếu khoảng cách d)`}
              </h3>
              <p className="text-[12px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                Tính trực tiếp trên tập Train thật (<code className="font-mono">d</code> càng nhỏ thì văn bản càng giống câu truy vấn).
              </p>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {SAMPLE_QUERIES[entity].map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => setNeighborQuery(q)}
                  className="px-2.5 py-1 rounded-full text-[11px] bg-light-surface-container-low dark:bg-dark-surface-container hover:bg-light-surface-container"
                >
                  {q.slice(0, 28)}...
                </button>
              ))}
            </div>
          </div>

          <input
            type="text"
            value={neighborQuery}
            onChange={(e) => setNeighborQuery(e.target.value)}
            placeholder="Nhập câu hỏi hoặc nội dung để xem 5 bài liên quan và khoảng cách d..."
            className="w-full rounded-xl bg-light-surface-container-low dark:bg-dark-surface-container px-3.5 py-2 text-[14px] border border-light-outline-variant/60 dark:border-dark-outline-variant/60"
          />

          {loadingNeighbors ? (
            <p className="text-[13px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
              Đang tính khoảng cách trên tập Train...
            </p>
          ) : neighbors.length === 0 ? (
            <p className="text-[13px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
              Không tìm thấy bài viết trùng từ khóa trong tập Train.
            </p>
          ) : (
            <div className="flex flex-col gap-2.5">
              {neighbors.map((nb, i) => (
                <div
                  key={nb.id}
                  className="p-3 rounded-xl bg-light-surface-container-low dark:bg-dark-surface-container-low flex flex-col gap-1.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] font-mono">
                    <div className="flex items-center gap-2">
                      <span className="font-bold text-light-primary dark:text-dark-primary">#{i + 1}</span>
                      <span>{nb.id}</span>
                      <span className="px-2 py-0.5 rounded-full bg-light-tertiary-container dark:bg-dark-tertiary-container text-light-on-tertiary-container dark:text-dark-on-tertiary-container">
                        {nb.label}
                      </span>
                      <span className="opacity-75">sentiment: {nb.sentiment}</span>
                    </div>
                    <div className="flex items-center gap-3">
                      <span className="font-bold text-light-error dark:text-dark-error">
                        d = {nb.distance.toFixed(4)}
                      </span>
                      <span className="opacity-75">cos = {nb.similarity.toFixed(4)}</span>
                    </div>
                  </div>
                  {/* Visual distance bar (shorter bar = closer neighbor) */}
                  <div className="flex items-center gap-2">
                    <span className="text-[11px] font-mono opacity-70 w-12">gần 0</span>
                    <div className="flex-1 h-2 rounded-full bg-light-surface-container-high dark:bg-dark-surface-container-high overflow-hidden">
                      <div
                        className="h-full rounded-full bg-light-tertiary dark:bg-dark-tertiary"
                        style={{ width: `${Math.max(4, nb.distance * 100)}%` }}
                      />
                    </div>
                    <span className="text-[11px] font-mono opacity-70 w-10 text-right">xa 1</span>
                  </div>
                  <p className="text-[13px] leading-snug">{nb.text_clean}</p>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* 2. Tree / Forest Feature Importances + Confusion Matrix (when real run exists) */}
        {activeRun && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {/* Feature Importances */}
            <div className="rounded-xl bg-light-surface dark:bg-dark-surface p-4 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-3">
              <div className="flex items-center justify-between">
                <h3 className="font-headline text-[15px] font-semibold">
                  Top đặc trưng phân tách (Feature Importance)
                </h3>
                {activeRun.extra_stats?.depth !== undefined && (
                  <span className="font-mono text-[11px] opacity-75">
                    depth={activeRun.extra_stats.depth} · leaves={activeRun.extra_stats.n_leaves}
                  </span>
                )}
                {activeRun.extra_stats?.n_estimators !== undefined && (
                  <span className="font-mono text-[11px] opacity-75">
                    trees={activeRun.extra_stats.n_estimators} · avgD={activeRun.extra_stats.mean_depth?.toFixed(1)}
                  </span>
                )}
              </div>
              {activeRun.extra_stats?.top_importances && activeRun.extra_stats.top_importances.length > 0 ? (
                <div className="flex flex-col gap-2">
                  {activeRun.extra_stats.top_importances.slice(0, 8).map((item) => {
                    const maxImp = activeRun.extra_stats!.top_importances![0].importance || 1;
                    const widthPct = (item.importance / maxImp) * 100;
                    return (
                      <div key={item.feature_index} className="flex flex-col gap-0.5 text-[12px]">
                        <div className="flex justify-between font-mono">
                          <span className="truncate pr-2">
                            {item.feature_name ?? `feat_${item.feature_index}`}
                          </span>
                          <span>{item.importance.toFixed(4)}</span>
                        </div>
                        <div className="h-2 rounded-full bg-light-surface-container-high dark:bg-dark-surface-container-high overflow-hidden">
                          <div
                            className="h-full rounded-full bg-light-secondary dark:bg-dark-secondary"
                            style={{ width: `${widthPct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <p className="text-[12px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  Chưa có bảng feature importance chi tiết cho run này.
                </p>
              )}
              <div className="text-[11px] font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant pt-1 break-all whitespace-pre-wrap bg-light-surface-container-low dark:bg-dark-surface-container-low p-2.5 rounded-lg">
                params: {JSON.stringify(activeRun.hyperparameters, null, 2)}
              </div>
            </div>

            {/* Confusion Matrix Heatmap */}
            <div className="rounded-xl bg-light-surface dark:bg-dark-surface p-4 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-3 overflow-x-auto">
              <h3 className="font-headline text-[15px] font-semibold">
                Confusion Matrix (Validation thật)
              </h3>
              {activeRun.confusion_matrix.length > 0 ? (
                <table className="w-full text-center text-[11px] font-mono border-collapse">
                  <thead>
                    <tr>
                      <th className="p-1.5 text-left opacity-70">True \ Pred</th>
                      {activeRun.labels.map((lbl) => (
                        <th key={lbl} className="p-1.5 truncate max-w-[80px]" title={lbl}>
                          {lbl}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {activeRun.confusion_matrix.map((rowVals, i) => {
                      const rowSum = rowVals.reduce((a, b) => a + b, 0) || 1;
                      return (
                        <tr key={activeRun.labels[i]}>
                          <td className="p-1.5 text-left font-semibold truncate max-w-[90px]">
                            {activeRun.labels[i]}
                          </td>
                          {rowVals.map((count, j) => {
                            const ratio = count / rowSum;
                            return (
                              <td
                                key={`${i}-${j}`}
                                className="p-1.5 rounded border border-light-outline-variant/30 dark:border-dark-outline-variant/30"
                                style={{
                                  backgroundColor:
                                    i === j
                                      ? `rgba(1, 74, 229, ${Math.max(0.08, ratio * 0.65)})`
                                      : count > 0
                                        ? `rgba(180, 19, 64, ${Math.max(0.08, ratio * 0.5)})`
                                        : "transparent",
                                }}
                              >
                                {count}
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              ) : null}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

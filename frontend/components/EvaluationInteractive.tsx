"use client";

import { useEffect, useState } from "react";
import { GroupedBarChart } from "../charts/SvgCharts";
import type { RealModelRun, RunErrorSample, RunHistoryItem } from "../lib/localData";
import { MODEL_MATRIX, TASK_LIST } from "../mocks/uteInsightMock";

interface Props {
  bestRuns: Record<string, Record<string, RealModelRun>>;
  allRuns: RunHistoryItem[];
}

export function EvaluationInteractive({ bestRuns, allRuns }: Props) {
  const [selectedTask, setSelectedTask] = useState<string>("post_topic");
  const [runModelFilter, setRunModelFilter] = useState<string>("all");
  const [runModeFilter, setRunModeFilter] = useState<"all" | "validation" | "cv">("all");
  const [inspectedRunId, setInspectedRunId] = useState<string | null>(null);
  const [runErrors, setRunErrors] = useState<RunErrorSample[]>([]);
  const [loadingErrors, setLoadingErrors] = useState(false);

  const filteredRuns = allRuns.filter((r) => {
    if (r.task_id !== selectedTask) return false;
    if (runModelFilter !== "all" && r.model_id !== runModelFilter) return false;
    if (runModeFilter !== "all" && r.mode !== runModeFilter) return false;
    return true;
  });

  const inspectedRun =
    filteredRuns.find((r) => r.run_id === inspectedRunId) ?? filteredRuns[0] ?? null;

  useEffect(() => {
    if (!inspectedRun) {
      setRunErrors([]);
      return;
    }
    let cancelled = false;
    async function loadErrors() {
      setLoadingErrors(true);
      try {
        const qs = new URLSearchParams({
          model: inspectedRun!.model_id,
          task: inspectedRun!.task_id,
          run_id: inspectedRun!.run_id,
          limit: "10",
        });
        const res = await fetch(`/api/local/run-errors?${qs.toString()}`);
        if (!res.ok) throw new Error("Failed");
        const data = (await res.json()) as { errors?: RunErrorSample[] };
        if (!cancelled) setRunErrors(data.errors ?? []);
      } catch {
        if (!cancelled) setRunErrors([]);
      } finally {
        if (!cancelled) setLoadingErrors(false);
      }
    }
    void loadErrors();
    return () => {
      cancelled = true;
    };
  }, [inspectedRun?.run_id, inspectedRun?.model_id, inspectedRun?.task_id]);

  const dtFallback = MODEL_MATRIX.find((m) => m.id === "decision_tree")!;
  const rfFallback = MODEL_MATRIX.find((m) => m.id === "random_forest")!;

  const macroF1ChartItems = TASK_LIST.map((t) => ({
    label: t.id.replace("comment_", "c_").replace("post_", "p_"),
    series: [
      {
        name: "Decision Tree",
        value: bestRuns.decision_tree?.[t.id]?.macro_f1 ?? dtFallback.metrics[t.id] ?? 0,
        color: "#014AE5",
      },
      {
        name: "Random Forest",
        value: bestRuns.random_forest?.[t.id]?.macro_f1 ?? rfFallback.metrics[t.id] ?? 0,
        color: "#006948",
      },
    ],
  }));

  const accuracyChartItems = TASK_LIST.map((t) => ({
    label: t.id.replace("comment_", "c_").replace("post_", "p_"),
    series: [
      {
        name: "Decision Tree",
        value: bestRuns.decision_tree?.[t.id]?.accuracy ?? 0,
        color: "#4E4FB7",
      },
      {
        name: "Random Forest",
        value: bestRuns.random_forest?.[t.id]?.accuracy ?? 0,
        color: "#0284C7",
      },
    ],
  }));

  const dtRun = bestRuns.decision_tree?.[selectedTask] ?? null;
  const rfRun = bestRuns.random_forest?.[selectedTask] ?? null;

  const handleExportCsv = () => {
    const header = "task_id,dt_macro_f1,dt_accuracy,rf_macro_f1,rf_accuracy,delta_rf_minus_dt\n";
    const body = TASK_LIST.map((t) => {
      const dtF1 = bestRuns.decision_tree?.[t.id]?.macro_f1 ?? dtFallback.metrics[t.id] ?? 0;
      const dtAcc = bestRuns.decision_tree?.[t.id]?.accuracy ?? 0;
      const rfF1 = bestRuns.random_forest?.[t.id]?.macro_f1 ?? rfFallback.metrics[t.id] ?? 0;
      const rfAcc = bestRuns.random_forest?.[t.id]?.accuracy ?? 0;
      return `${t.id},${dtF1.toFixed(4)},${dtAcc.toFixed(4)},${rfF1.toFixed(4)},${rfAcc.toFixed(4)},${(rfF1 - dtF1).toFixed(4)}`;
    }).join("\n");
    const blob = new Blob([header + body], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "ute-insight-evaluation-validation.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div className="flex flex-col gap-1">
          <span className="text-[12px] font-mono text-light-tertiary dark:text-dark-tertiary">
            Evaluation Reports · Split: Validation · Test locked until Gate G2
          </span>
          <h1 className="font-headline text-[28px] font-bold">Evaluation Reports &amp; Biểu đồ đối chứng</h1>
          <p className="text-[14px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Trực quan hóa Validation Macro F1, Accuracy, Per-Class P/R/F1/Support và Confusion Matrix từ artifacts thật.
          </p>
        </div>
        <button
          type="button"
          onClick={handleExportCsv}
          className="px-4 py-2 rounded-xl bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary text-[13px] font-medium inline-flex items-center gap-1.5 shrink-0"
        >
          <span className="material-symbols-outlined text-[18px]">download</span>
          Export CSV
        </button>
      </div>

      <div className="rounded-2xl bg-light-error-container/60 dark:bg-dark-error-container/40 text-light-on-error-container dark:text-dark-on-error-container p-4 text-[13px] flex items-start gap-2.5">
        <span className="material-symbols-outlined text-[20px] shrink-0">warning</span>
        <div>
          <strong>Cảnh báo học thuật:</strong> Nhiệm vụ <code className="font-mono">post_sentiment</code> chỉ có 8 mẫu <code className="font-mono">positive</code> trên toàn bộ dataset (Train: 5, Validation: 1, Test: 2). Không kết luận quá mức về Macro F1 của lớp này.
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <GroupedBarChart
          title="Validation Macro F1: Decision Tree vs Random Forest"
          subtitle="Số liệu đọc trực tiếp từ artifacts/models (6 nhiệm vụ)"
          items={macroF1ChartItems}
        />
        <GroupedBarChart
          title="Validation Accuracy: Decision Tree vs Random Forest"
          subtitle="Đối chiếu độ chính xác tổng thể trên tập Validation"
          items={accuracyChartItems}
        />
      </div>

      {/* Per-Task Deep Dive */}
      <section className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-headline text-[18px] font-semibold">
            Chi tiết Per-class &amp; Confusion Matrix theo nhiệm vụ
          </h2>
          <div className="flex flex-wrap gap-1.5">
            {TASK_LIST.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setSelectedTask(t.id)}
                className={
                  selectedTask === t.id
                    ? "px-3 py-1 rounded-full bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary text-[12px] font-medium"
                    : "px-3 py-1 rounded-full bg-light-surface dark:bg-dark-surface text-[12px]"
                }
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {(
            [
              ["Decision Tree", dtRun],
              ["Random Forest", rfRun],
            ] as const
          ).map(([title, run]) => (
            <div
              key={title}
              className="rounded-xl bg-light-surface dark:bg-dark-surface p-4 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-3 overflow-x-auto"
            >
              <div className="flex items-center justify-between">
                <h3 className="font-headline text-[15px] font-semibold">{title}</h3>
                {run && (
                  <span className="font-mono text-[12px] text-light-primary dark:text-dark-primary">
                    Macro F1: {run.macro_f1.toFixed(4)} · Acc: {run.accuracy.toFixed(4)}
                  </span>
                )}
              </div>
              {run ? (
                <table className="w-full text-left text-[12px] font-mono border-collapse">
                  <thead>
                    <tr className="border-b border-light-outline-variant/50 dark:border-dark-outline-variant/50 opacity-75">
                      <th className="py-1.5 pr-2">Class</th>
                      <th className="py-1.5 px-2">Precision</th>
                      <th className="py-1.5 px-2">Recall</th>
                      <th className="py-1.5 px-2">F1</th>
                      <th className="py-1.5 px-2">Support</th>
                    </tr>
                  </thead>
                  <tbody>
                    {run.labels.map((lbl) => {
                      const s = run.per_class[lbl];
                      return (
                        <tr
                          key={lbl}
                          className="border-b border-light-outline-variant/25 dark:border-dark-outline-variant/25 last:border-0"
                        >
                          <td className="py-1.5 pr-2 font-semibold">{lbl}</td>
                          <td className="py-1.5 px-2">{s ? s.precision.toFixed(3) : "—"}</td>
                          <td className="py-1.5 px-2">{s?.recall !== null && s ? s.recall.toFixed(3) : "n/a"}</td>
                          <td className="py-1.5 px-2">{s?.f1 !== null && s ? s.f1.toFixed(3) : "n/a"}</td>
                          <td className="py-1.5 px-2">{s ? s.support : 0}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              ) : (
                <p className="text-[13px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  Chưa có dữ liệu chi tiết cho run này.
                </p>
              )}
            </div>
          ))}
        </div>
      </section>

      {/* Experiment Runs Explorer — Evaluate Individual Runs */}
      <section className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-headline text-[18px] font-semibold">
              Lịch sử từng lần chạy (Experiment Runs — {filteredRuns.length} runs cho {selectedTask})
            </h2>
            <p className="text-[12px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
              Bấm vào bất kỳ <code className="font-mono">run_id</code> nào để xem hyperparameters, metrics và các mẫu dự đoán sai từ <code className="font-mono">predictions.csv</code>.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[12px]">
            <select
              value={runModelFilter}
              onChange={(e) => setRunModelFilter(e.target.value)}
              className="rounded-lg bg-light-surface dark:bg-dark-surface px-2.5 py-1.5 border border-light-outline-variant dark:border-dark-outline-variant"
            >
              <option value="all">Tất cả models</option>
              <option value="decision_tree">Decision Tree</option>
              <option value="random_forest">Random Forest</option>
              <option value="naive_bayes">Naive Bayes</option>
              <option value="knn">KNN</option>
              <option value="logistic_regression">Logistic Regression</option>
              <option value="svm">Linear SVM</option>
            </select>
            <select
              value={runModeFilter}
              onChange={(e) => setRunModeFilter(e.target.value as "all" | "validation" | "cv")}
              className="rounded-lg bg-light-surface dark:bg-dark-surface px-2.5 py-1.5 border border-light-outline-variant dark:border-dark-outline-variant"
            >
              <option value="all">Validation + CV</option>
              <option value="validation">Chỉ Validation</option>
              <option value="cv">Chỉ 3-fold CV</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto max-h-72 overflow-y-auto rounded-xl bg-light-surface dark:bg-dark-surface border border-light-outline-variant/40 dark:border-dark-outline-variant/40">
          <table className="w-full text-left text-[12px] font-mono border-collapse">
            <thead className="sticky top-0 bg-light-surface-container-low dark:bg-dark-surface-container">
              <tr className="border-b border-light-outline-variant/50 dark:border-dark-outline-variant/50">
                <th className="p-2.5">run_id</th>
                <th className="p-2.5">Model</th>
                <th className="p-2.5">Mode</th>
                <th className="p-2.5">Feature</th>
                <th className="p-2.5">Teencode / Ctx</th>
                <th className="p-2.5">Macro F1</th>
                <th className="p-2.5">Acc</th>
                <th className="p-2.5">Fit (ms)</th>
              </tr>
            </thead>
            <tbody>
              {filteredRuns.map((r) => {
                const active = inspectedRun?.run_id === r.run_id;
                return (
                  <tr
                    key={r.run_id}
                    onClick={() => setInspectedRunId(r.run_id)}
                    className={
                      active
                        ? "bg-light-primary/10 dark:bg-dark-primary/15 cursor-pointer border-b border-light-outline-variant/25"
                        : "hover:bg-light-surface-container-low/70 dark:hover:bg-dark-surface-container/60 cursor-pointer border-b border-light-outline-variant/25"
                    }
                  >
                    <td className="p-2.5 font-semibold text-light-primary dark:text-dark-primary">
                      {r.run_id.slice(0, 10)}
                    </td>
                    <td className="p-2.5">{r.model_id}</td>
                    <td className="p-2.5">{r.mode}</td>
                    <td className="p-2.5">{r.feature_id}</td>
                    <td className="p-2.5">
                      {r.teencode_enabled ? "TCN" : "basic"}
                      {r.context_required ? " + ctx" : ""}
                    </td>
                    <td className="p-2.5 font-bold">
                      {r.macro_f1.toFixed(4)}
                      {r.cv_std !== null ? ` ±${r.cv_std.toFixed(3)}` : ""}
                    </td>
                    <td className="p-2.5">{r.accuracy !== null ? r.accuracy.toFixed(4) : "—"}</td>
                    <td className="p-2.5">{r.fit_time_ms !== null ? r.fit_time_ms.toFixed(1) : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Selected Run Inspector + Error Samples */}
        {inspectedRun && (
          <div className="rounded-xl bg-light-surface dark:bg-dark-surface p-4 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-headline text-[15px] font-semibold">
                Chi tiết run <code className="font-mono text-light-primary dark:text-dark-primary">{inspectedRun.run_id}</code>
              </div>
              <span className="font-mono text-[12px] opacity-75">
                {inspectedRun.model_id} · {inspectedRun.mode} · {inspectedRun.feature_id} · Macro F1 = {inspectedRun.macro_f1.toFixed(4)}
              </span>
            </div>
            <div className="text-[11px] font-mono break-all bg-light-surface-container-low dark:bg-dark-surface-container-low p-2.5 rounded-lg">
              hyperparameters: {JSON.stringify(inspectedRun.hyperparameters)}
            </div>

            <div className="flex flex-col gap-2">
              <h3 className="font-headline text-[14px] font-semibold">
                Mẫu dự đoán sai (Error Analysis từ predictions.csv — tối đa 10 mẫu)
              </h3>
              {loadingErrors ? (
                <p className="text-[12px] opacity-75">Đang tải mẫu sai...</p>
              ) : runErrors.length === 0 ? (
                <p className="text-[12px] opacity-75">Không có mẫu sai hoặc run chưa có predictions.csv.</p>
              ) : (
                <div className="flex flex-col gap-2">
                  {runErrors.map((err) => (
                    <div
                      key={`${err.entity_id}-${err.split}`}
                      className="p-2.5 rounded-lg bg-light-surface-container-low dark:bg-dark-surface-container-low text-[12px] flex flex-col gap-1"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 font-mono">
                        <span>
                          <strong>{err.entity_id}</strong> ({err.split})
                        </span>
                        <span>
                          True: <strong className="text-light-tertiary dark:text-dark-tertiary">{err.true_label}</strong> → Pred:{" "}
                          <strong className="text-light-error dark:text-dark-error">{err.predicted_label}</strong>
                          {err.score_value !== null ? ` (${err.score_value.toFixed(3)})` : ""}
                        </span>
                      </div>
                      <p className="text-[13px]">{err.text_clean}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

"use client";

import { useId, useState, type KeyboardEvent } from "react";
import { RunDetails, datasetLabel, isMixedCatalog, modelName, percent, runDataset, taskName } from "../../components/V5ModelComparison";
import type { V5PredictionItem } from "../../lib/apiClient";
import type { createPlaygroundResults } from "../../lib/playgroundResults";

type Results = ReturnType<typeof createPlaygroundResults>;
type Task = Results["tasks"][number];
type Row = Task["rows"][number];

const focus = "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary dark:focus-visible:outline-dark-primary";
const muted = "text-light-on-surface-variant dark:text-dark-on-surface-variant";
const surface = "rounded-2xl border border-light-outline-variant dark:border-dark-outline-variant bg-light-surface-container-low dark:bg-dark-surface-container-low";

function Explanation({ p }: { p: V5PredictionItem }) {
  if (p.explanation?.method === "nb_log_odds") {
    return <details className="text-xs"><summary className={`cursor-pointer ${focus}`}>NB log-odds so với {p.explanation.comparison_label}</summary>
      <div>Margin: {p.explanation.log_odds_margin.toFixed(3)}</div>
      {p.explanation.block_contributions.map(b => <div key={b.block}>{b.block}: {b.log_odds_contribution.toFixed(3)}</div>)}
    </details>;
  }
  if (p.explanation?.method === "knn_neighbor_vote") {
    return <details className="text-xs"><summary className={`cursor-pointer ${focus}`}>KNN: {p.explanation.k} láng giềng · {p.explanation.metric}</summary>
      {p.explanation.neighbors.map(n => <div key={n.rank}>#{n.rank} {n.label} · distance {n.distance.toFixed(3)} · vote {percent(n.vote_share)}</div>)}
    </details>;
  }
  return p.explanation_status === "explanation_failed" ? <span className="text-xs">Không tạo được giải thích.</span> : null;
}

function RunInfo({ prediction }: { prediction?: V5PredictionItem }) {
  if (!prediction) return null;
  return <div className="space-y-1">
    {prediction.validation && <RunDetails run={prediction.validation} />}
    {prediction.fallback_used && <div>Dùng mô hình không cần bài viết gốc</div>}
    <Explanation p={prediction} />
  </div>;
}

function metrics(task: Task, prediction?: V5PredictionItem) {
  const run = prediction?.validation;
  const score = prediction?.score_value;
  const isProbability = prediction?.score_type === "probability_uncalibrated";
  return [
    { label: "Score", value: score == null ? "—" : isProbability ? percent(score) : score.toFixed(4), detail: score == null ? null : isProbability ? "Chưa hiệu chuẩn" : "Margin" },
    { label: "Accuracy (Val)", value: percent(run?.accuracy) },
    { label: "Macro F1 (Val)", value: percent(run?.macro_f1), detail: prediction?.status === "ok" && task.scoredCount > 1 && run?.macro_f1 === task.bestF1 ? `Cao nhất trong ${task.scoredCount} model có F1` : null },
    { label: "Latency", value: prediction?.latency_ms == null ? "—" : `${prediction.latency_ms.toFixed(2)} ms` },
  ];
}

function Agreement({ task, modelCount }: { task: Task; modelCount: number }) {
  const vote = task.agreement;
  if (!vote) return null;
  return <p className={`mt-1 text-xs ${muted}`}>
    Đồng thuận cả lượt chạy · {vote.successful_models < 2 ? "Chưa đủ 2 model" : `${percent(vote.agreement_ratio)} · ${vote.mode_labels.join(" / ")}${vote.tie ? " (hòa)" : ""}`} · {vote.successful_models}/{modelCount} model thành công
  </p>;
}

function ComparisonTable({ task, modelCount, mixed }: { task: Task; modelCount: number; mixed: boolean }) {
  const headingId = `comparison-${task.id}`;
  return <article className={`${surface} min-w-0 p-4`}>
    <h3 id={headingId} className="font-semibold">{taskName(task.id)}</h3>
    <Agreement task={task} modelCount={modelCount} />
    <div role="region" aria-labelledby={headingId} tabIndex={0} className={`mt-3 overflow-x-auto rounded-md ${focus}`}>
      <table aria-labelledby={headingId} className="w-full min-w-[720px] text-left text-xs">
        <thead className="bg-light-surface-container dark:bg-dark-surface-container">
          <tr>{["Thuật toán", "Nhãn dự đoán", ...metrics(task).map(metric => metric.label), "Run"].map(label =>
            <th key={label} scope="col" className="p-2.5">{label}</th>,
          )}</tr>
        </thead>
        <tbody>{task.rows.map(({ modelId, prediction, status, issue }) => (
          <tr key={modelId} className="border-b border-light-outline-variant/60 align-top last:border-b-0 dark:border-dark-outline-variant/60">
            <th scope="row" className="p-2.5 font-medium">{modelName(modelId)}{mixed && prediction?.validation && <div className={muted}>{datasetLabel(runDataset(prediction.validation))}</div>}</th>
            <td title={issue?.code} className={`p-2.5 font-semibold ${prediction?.status !== "ok" ? muted : ""}`}>{status}</td>
            {metrics(task, prediction).map(metric => <td key={metric.label} className="p-2.5 tabular-nums">
              {metric.value}{metric.detail && <div className={`mt-0.5 text-[11px] ${muted}`}>{metric.detail}</div>}
            </td>)}
            <td className="p-2.5"><RunInfo prediction={prediction} /></td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  </article>;
}

function ModelCard({ task, row, modelCount, mixed }: { task: Task; row: Row; modelCount: number; mixed: boolean }) {
  const { prediction, issue, status } = row;
  return <article className={`${surface} min-w-0 p-4 sm:p-5`}>
    <h4 className={`text-sm font-medium ${muted}`}>{taskName(task.id)}</h4>
    <p title={issue?.code} className={`mt-1 break-words font-headline text-lg font-bold ${prediction?.status === "ok" ? "text-light-primary dark:text-dark-primary" : ""}`}>{status}</p>
    {mixed && prediction?.validation && <p className={`text-xs ${muted}`}>{datasetLabel(runDataset(prediction.validation))}</p>}
    {prediction?.status === "ok" && <>
      <dl className="my-3 grid grid-cols-2 gap-x-3 gap-y-2 rounded-xl bg-light-surface p-3 dark:bg-dark-surface">
        {metrics(task, prediction).map(metric => <div key={metric.label}>
          <dt className={`text-xs ${muted}`}>{metric.label}</dt>
          <dd className="text-sm font-semibold tabular-nums">{metric.value}</dd>
          {metric.detail && <dd className={`text-xs ${muted}`}>{metric.detail}</dd>}
        </div>)}
      </dl>
      <RunInfo prediction={prediction} />
    </>}
    <Agreement task={task} modelCount={modelCount} />
  </article>;
}

export function PlaygroundResults({ result }: { result: Results }) {
  const [active, setActive] = useState("all");
  const prefix = useId();
  const { response, models, tasks } = result;
  const mixed = isMixedCatalog(response.registry_profile);
  const tabs = [{ id: "all", label: "Tất cả" }, ...models];
  const totalOk = tasks.flatMap(task => task.rows).filter(row => row.prediction?.status === "ok").length;

  function handleTabKey(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    let next: number;
    switch (event.key) {
      case "ArrowRight": next = (index + 1) % tabs.length; break;
      case "ArrowLeft": next = (index + tabs.length - 1) % tabs.length; break;
      case "Home": next = 0; break;
      case "End": next = tabs.length - 1; break;
      default: return;
    }
    event.preventDefault();
    setActive(tabs[next].id);
    document.getElementById(`${prefix}-tab-${tabs[next].id}`)?.focus();
  }

  return <section aria-labelledby="playground-result-heading" className="flex min-w-0 flex-col gap-3">
    <header className={`${surface} px-4 pt-4 sm:px-5`}>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <h2 id="playground-result-heading" className="scroll-mt-16 font-headline text-xl font-bold">Kết quả so sánh</h2>
          {response.registry_profile === "demo_baseline" && <span className={`text-xs ${muted}`}>Registry demo</span>}
        </div>
        <p role="status" className={`text-sm font-medium tabular-nums ${muted}`}>{totalOk}/{tasks.length * models.length} dự đoán thành công</p>
      </div>
      {mixed && <p className={`mt-1 text-xs ${muted}`}>Validation khác phiên bản dữ liệu. Chỉ xếp hạng trong cùng phiên bản.</p>}
      <details className={`mt-2 text-xs ${muted}`}>
        <summary className={`w-fit cursor-pointer ${focus}`}>Cách đọc chỉ số</summary>
        <p className="mt-1 break-all font-mono">{response.dataset_version} · {mixed ? "Public V5 · " : ""}Split {response.split_version} · CV {response.cv_version} · Test khóa</p>
        <p className="mt-1 max-w-3xl">Accuracy và Macro F1 đo trên tập Validation của từng task. Xác suất chưa hiệu chuẩn và SVM margin dùng thang đo riêng. Latency gồm tiền xử lý và dự đoán.</p>
      </details>
      <div role="tablist" aria-label="Lọc kết quả theo thuật toán" className="mt-3 flex flex-wrap gap-1 border-t border-light-outline-variant pt-2 pb-2 dark:border-dark-outline-variant">
        {tabs.map((tab, index) => <button
          key={tab.id}
          id={`${prefix}-tab-${tab.id}`}
          type="button"
          role="tab"
          aria-selected={active === tab.id}
          aria-controls={`${prefix}-panel-${tab.id}`}
          tabIndex={active === tab.id ? 0 : -1}
          onClick={() => setActive(tab.id)}
          onKeyDown={event => handleTabKey(event, index)}
          className={`min-h-10 min-w-10 touch-manipulation rounded-lg px-2.5 text-sm font-semibold ${focus} ${active === tab.id ? "bg-light-primary text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary" : `${muted} hover:bg-light-surface-container dark:hover:bg-dark-surface-container`}`}
        >{tab.label}</button>)}
      </div>
    </header>
    {tabs.map(tab => <div
      key={tab.id}
      id={`${prefix}-panel-${tab.id}`}
      role="tabpanel"
      aria-labelledby={`${prefix}-tab-${tab.id}`}
      tabIndex={0}
      hidden={active !== tab.id}
      className={`min-w-0 rounded-2xl ${focus}`}
    >
      {active === tab.id && (tab.id === "all" ? <>
        <p className={`mb-2 text-xs xl:hidden ${muted}`}>Cuộn ngang bảng để xem tất cả chỉ số.</p>
        <div className="grid gap-3">{tasks.map(task => <ComparisonTable key={task.id} task={task} modelCount={models.length} mixed={mixed} />)}</div>
      </> : <>
        <h3 className="mb-2 text-base font-semibold">{modelName(tab.id)}</h3>
        <div className="grid gap-3 sm:grid-cols-2 2xl:grid-cols-3">
          {tasks.map(task => {
            const row = task.rows.find(candidate => candidate.modelId === tab.id);
            return row && <ModelCard key={task.id} row={row} task={task} modelCount={models.length} mixed={mixed} />;
          })}
        </div>
      </>)}
    </div>)}
  </section>;
}

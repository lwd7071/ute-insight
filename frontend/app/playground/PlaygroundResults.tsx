"use client";

import { Fragment, useId, useState, type KeyboardEvent } from "react";
import { datasetLabel, isMixedCatalog, modelName, percent, runDataset, taskName } from "../../components/V5ModelComparison";
import type { V5PredictionItem } from "../../lib/apiClient";
import { implementationLabel } from "../../components/ImplementationSelector";
import type { createPlaygroundResults } from "../../lib/playgroundResults";

type Results = ReturnType<typeof createPlaygroundResults>;
type Task = Results["tasks"][number];
type Row = Task["rows"][number];

const focus = "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary dark:focus-visible:outline-dark-primary";
const muted = "text-light-on-surface-variant dark:text-dark-on-surface-variant";
const surface = "rounded-2xl border border-light-outline-variant dark:border-dark-outline-variant bg-light-surface-container-low dark:bg-dark-surface-container-low";
const divider = "border-light-outline-variant/60 dark:border-dark-outline-variant/60";
const countFormat = new Intl.NumberFormat("vi-VN");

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

function RunInfo({ prediction }: { prediction: V5PredictionItem }) {
  const run = prediction.validation;
  const identifiers = [

    { label: "Phiên bản dữ liệu", value: datasetLabel(run?.dataset_version ?? prediction.model_version ?? run?.model_version) },
    { label: "Đặc trưng", value: run?.feature_id },
  ];
  const stats = [
    { label: "Mẫu Train", value: run?.train_count == null ? null : countFormat.format(run.train_count) },
    { label: "Mẫu Validation", value: run?.evaluation_count == null ? null : countFormat.format(run.evaluation_count) },
    { label: "Liều dữ liệu tổng hợp", value: run?.synthetic_percent == null ? null : `${run.synthetic_percent}%` },
    { label: "Ngữ cảnh bài viết gốc", value: prediction.context_used == null ? null : prediction.context_used ? "Đã dùng" : "Không dùng" },
    { label: "Macro F1 CV", value: run?.cv_macro_f1 == null ? null : percent(run.cv_macro_f1) },
    { label: "Accuracy CV", value: run?.cv_accuracy == null ? null : percent(run.cv_accuracy) },
  ];
  return <div className="space-y-3">
    <dl className="grid gap-x-6 gap-y-2 sm:grid-cols-2">
      {identifiers.map(({ label, value }) => value && <div key={label} className="min-w-0">
        <dt className={muted}>{label}</dt>
        <dd className="font-mono [overflow-wrap:anywhere]" translate="no">{value}</dd>
      </div>)}
    </dl>
    <dl className={`flex flex-wrap gap-x-6 gap-y-2 border-t pt-3 ${divider}`}>
      {stats.map(({ label, value }) => value != null && <div key={label}>
        <dt className={muted}>{label}</dt>
        <dd className="font-semibold tabular-nums">{value}</dd>
      </div>)}
    </dl>
    <Explanation p={prediction} />
  </div>;
}

function metrics(task: Task, prediction?: V5PredictionItem) {
  const successful = prediction?.status === "ok" ? prediction : undefined;
  const run = successful?.validation;
  const score = successful?.score_value;
  const isProbability = successful?.score_type === "probability_uncalibrated";
  return [
    { label: "Điểm dự đoán", value: score == null ? "—" : isProbability ? percent(score) : score.toFixed(4), hint: score == null ? undefined : isProbability ? "Xác suất chưa hiệu chuẩn" : "SVM margin" },
    { label: "Accuracy", scope: "Validation", value: percent(run?.accuracy) },
    { label: "Macro F1", scope: "Validation", value: percent(run?.macro_f1),
      best: task.scoredCount > 1 && run?.macro_f1 != null && run.macro_f1 === task.bestF1 },
    { label: "Thời gian", value: successful?.latency_ms == null ? "—" : `${successful.latency_ms.toFixed(2)} ms` },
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
  const [expandedModel, setExpandedModel] = useState<string | null>(null);
  const prefix = useId();
  const headingId = `comparison-${task.id}`;
  return <article className={`${surface} min-w-0`}>
    <header className="px-4 py-3.5 sm:px-5">
      <h3 id={headingId} className="font-headline text-base font-bold">{taskName(task.id)}</h3>
      <Agreement task={task} modelCount={modelCount} />
    </header>
    <div role="region" aria-labelledby={headingId} tabIndex={0} className={`relative overflow-x-auto rounded-b-2xl border-t ${divider} ${focus}`}>
      <table aria-labelledby={headingId} className="w-full min-w-[720px] text-left text-[13px]">
        <thead className={`border-b bg-light-surface-container dark:bg-dark-surface-container ${divider}`}>
          <tr>
            <th scope="col" className="px-4 py-2.5 sm:pl-5">Thuật toán</th>
            <th scope="col" className="px-3 py-2.5">Nhãn dự đoán</th>
            {metrics(task).map(({ label, scope }) => <th key={label} scope="col" className="whitespace-nowrap px-3 py-2.5 text-right">
              {label}{scope && <span className={`block text-[11px] font-normal ${muted}`}>{scope}</span>}
            </th>)}
            <th scope="col" className="w-[7.5rem] px-4 py-2.5 text-right sm:pr-5">Lượt chạy</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-light-outline-variant/60 bg-light-surface dark:divide-dark-outline-variant/60 dark:bg-dark-surface">
          {task.rows.map(({ modelId, prediction, status, issue }) => {
            const name = modelId === "svm" && prediction?.run_id?.startsWith("v6-94e6392868-") ? "SVM" : modelName(modelId);
            const successful = prediction?.status === "ok" ? prediction : undefined;
            const expanded = expandedModel === modelId;
            const detailsId = `${prefix}-run-${modelId}`;
            const detailsAction = expanded ? "Thu gọn" : "Xem chi tiết";
            return <Fragment key={modelId}>
              <tr className="align-top">
                <th scope="row" className="px-4 py-3 font-semibold sm:pl-5">
                  {name}
                  {mixed && successful?.validation && <span className={`block text-xs font-normal ${muted}`}>{datasetLabel(runDataset(successful.validation))}</span>}
                  {successful?.fallback_used && <span className={`block text-xs font-normal ${muted}`}>Dùng mô hình dự phòng</span>}
                </th>
                <td title={issue?.code} className="px-3 py-3">
                  {successful
                    ? <span className="inline-block rounded-md bg-light-surface-container px-2 py-0.5 font-medium [overflow-wrap:anywhere] dark:bg-dark-surface-container" translate="no">{status}</span>
                    : <span className={muted}>{status}</span>}
                </td>
                {metrics(task, prediction).map(metric => <td key={metric.label} className="whitespace-nowrap px-3 py-3 text-right tabular-nums">
                  <span title={metric.hint} className={metric.best ? "font-bold text-light-primary dark:text-dark-primary" : "font-medium"}>{metric.value}</span>
                  {metric.best && <span className={`block text-[11px] ${muted}`}>
                    Cao nhất<span className="sr-only"> trong {task.scoredCount} model có F1</span>
                  </span>}
                </td>)}
                <td className="px-4 py-2 text-right sm:pr-5">
                  {successful && <button
                    type="button"
                    aria-label={`${detailsAction} · ${name}`}
                    aria-expanded={expanded}
                    aria-controls={detailsId}
                    onClick={() => setExpandedModel(expanded ? null : modelId)}
                    className={`min-h-8 whitespace-nowrap rounded-md px-2 text-xs font-semibold text-light-primary hover:bg-light-surface-container dark:text-dark-primary dark:hover:bg-dark-surface-container ${focus}`}
                  >{detailsAction}</button>}
                </td>
              </tr>
              {successful && <tr id={detailsId} hidden={!expanded}>
                <td colSpan={7} className="bg-light-surface-container-low px-4 py-3 text-xs sm:px-5 dark:bg-dark-surface-container-low">
                  {expanded && <RunInfo prediction={successful} />}
                </td>
              </tr>}
            </Fragment>;
          })}
        </tbody>
      </table>
    </div>
  </article>;
}

function ModelCard({ task, row, modelCount, mixed }: { task: Task; row: Row; modelCount: number; mixed: boolean }) {
  const { prediction, issue, status } = row;
  return <article className={`${surface} min-w-0 p-4 sm:p-5`}>
    <h4 className={`text-sm font-medium ${muted}`}>{taskName(task.id)}</h4>
    <p title={issue?.code} className={`mt-1 break-words font-headline text-lg font-bold ${prediction?.status === "ok" ? "text-light-primary dark:text-dark-primary" : ""}`}>{status}</p>
    {prediction?.status === "ok" && <>
      {mixed && prediction.validation && <p className={`text-xs ${muted}`}>{datasetLabel(runDataset(prediction.validation))}</p>}
      {prediction.fallback_used && <p className={`mt-1 text-xs ${muted}`}>Dùng mô hình dự phòng</p>}
      <dl className="my-3 grid grid-cols-2 gap-x-3 gap-y-2 rounded-xl bg-light-surface p-3 dark:bg-dark-surface">
        {metrics(task, prediction).map(metric => <div key={metric.label}>
          <dt className={`text-xs ${muted}`}>{metric.label}{metric.scope && ` · ${metric.scope}`}</dt>
          <dd title={metric.hint} className="text-sm font-semibold tabular-nums">{metric.value}</dd>
          {metric.best && <dd className={`text-xs ${muted}`}>Cao nhất trong {task.scoredCount} model có F1</dd>}
        </div>)}
      </dl>
      <details className="mb-3 text-xs">
        <summary className={`w-fit cursor-pointer font-semibold text-light-primary dark:text-dark-primary ${focus}`}>Chi tiết lượt chạy</summary>
        <div className="mt-2"><RunInfo prediction={prediction} /></div>
      </details>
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
          <span className="rounded-md px-2 py-1 text-xs font-semibold bg-light-surface-container dark:bg-dark-surface-container">{implementationLabel[response.implementation ?? "optimized"]}</span>
          {response.registry_profile === "demo_baseline" && <span className={`text-xs ${muted}`}>Registry demo</span>}
        </div>
        <p role="status" className={`text-sm font-medium tabular-nums ${muted}`}>{totalOk}/{tasks.length * models.length} dự đoán thành công</p>
      </div>
      <p className={`mt-1 text-xs ${muted}`}>Dữ liệu từ API · {mixed ? "Public V5 + V6 local" : datasetLabel(response.dataset_version)}</p>
      {mixed && <p className={`mt-1 text-xs ${muted}`}>Validation khác phiên bản dữ liệu. Chỉ xếp hạng trong cùng phiên bản.</p>}
      <details className={`mt-2 text-xs ${muted}`}>
        <summary className={`w-fit cursor-pointer ${focus}`}>Cách đọc chỉ số</summary>
        <p className="mt-1 max-w-3xl">Accuracy và Macro F1 tính trên Validation. Điểm dự đoán có thể là xác suất chưa hiệu chuẩn hoặc khoảng cách đến biên quyết định. Dấu — cho biết mô hình không trả chỉ số này.</p>
        {response.entity_type === "comment" && <p className="mt-1 max-w-3xl">{(response.implementation ?? "optimized") === "optimized" ? "Mở chi tiết từng lượt chạy để xem mô hình có dùng bài viết gốc hay không. Lời mỉa mai ngắn có thể bị hiểu theo nghĩa đen." : "Bản đối chứng chỉ dùng nội dung bình luận, không dùng bài viết gốc."}</p>}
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
        <h3 className="mb-2 text-base font-semibold">{tab.id === "svm" && response.registry_profile === "v6_local" ? "SVM" : modelName(tab.id)}</h3>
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

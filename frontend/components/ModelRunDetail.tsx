"use client";

import Link from "next/link";
import { GroupedBarChart } from "../charts/SvgCharts";
import { MODEL_MATRIX, TASK_LIST } from "../mocks/uteInsightMock";
import { CatalogStatus, RunDetails, percent, useV5Catalog } from "./V5ModelComparison";

export function ModelRunDetail({ id }: { id: string }) {
  const state = useV5Catalog();
  const model = MODEL_MATRIX.find(m => m.id === id);
  if (!model) return <p>Không tìm thấy mô hình. <Link href="/models">Về Model Lab</Link></p>;
  const entries = state.catalog?.items.filter(row => row.model_id === id) ?? [];
  const selected = entries.filter(row => row.selected);
  const chartItems = TASK_LIST.flatMap(task => {
    const run = entries.find(row => row.task_id === task.id)?.selected;
    if (run?.macro_f1 == null || run.accuracy == null) return [];
    return [{ label: task.id.replace("comment_", "c_").replace("post_", "p_"), series: [
      { name: "Macro F1", value: run.macro_f1, color: "#014AE5" },
      { name: "Accuracy", value: run.accuracy, color: "#006948" }
    ] }];
  });
  return <div className="flex flex-col gap-6">
    <header>
      <Link href="/models" className="text-sm text-light-primary dark:text-dark-primary hover:underline">← Quay lại Model Lab</Link>
      <h1 className="font-headline text-3xl font-bold mt-2">{model.name}</h1>
      <p className="text-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">Owner {model.owner} · {selected.length}/6 nhiệm vụ có run Validation</p>
    </header>
    <CatalogStatus {...state} />
    {chartItems.length > 0 && <GroupedBarChart title={`${model.name}: Validation Macro F1 & Accuracy`} subtitle="Các run được chọn từ API" items={chartItems} />}
    <section className="grid grid-cols-1 md:grid-cols-2 gap-4">
      {TASK_LIST.map(task => {
        const run = entries.find(row => row.task_id === task.id)?.selected;
        return <article key={task.id} className="rounded-xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-4 border border-light-outline-variant/40 dark:border-dark-outline-variant/40">
          <h2 className="font-semibold">{task.label}</h2>
          {run ? <>
            <p className="text-xs opacity-75">{run.model_version}</p>
            <dl className="grid grid-cols-3 gap-2 my-3">
              {([["Macro F1", run.macro_f1], ["Accuracy", run.accuracy], ["Weighted F1", run.weighted_f1]] as const).map(([label,value]) => <div key={label}><dt className="text-xs opacity-75">{label}</dt><dd className="font-semibold tabular-nums">{percent(value)}</dd></div>)}
            </dl>
            <RunDetails run={run} />
          </> : <p className="text-sm opacity-75">{state.loading ? "Đang tải…" : "Chưa có run được chọn"}</p>}
        </article>;
      })}
    </section>
  </div>;
}

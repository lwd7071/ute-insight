"use client";

import { useState } from "react";
import { MODEL_MATRIX, TASK_LIST } from "../mocks/uteInsightMock";
import { datasetLabel, percent, runDataset, useV5Catalog } from "./V5ModelComparison";

export function ValidationDetails() {
  const { catalog, loading, error } = useV5Catalog();
  const [model, setModel] = useState("naive_bayes");
  const [task, setTask] = useState("post_sentiment");
  const run = catalog?.items.find(r => r.model_id === model && r.task_id === task)?.selected;
  const labels = run?.labels ?? [];
  return <section className="rounded-2xl border border-light-outline-variant/40 bg-light-surface-container-low p-5 dark:border-dark-outline-variant/40 dark:bg-dark-surface-container-low flex flex-col gap-4">
    <h2 className="font-headline text-xl font-semibold">Per-class metrics &amp; Confusion matrix</h2>
    <div className="flex flex-wrap gap-3 text-sm">
      <select aria-label="Model" className="rounded-lg p-2 bg-light-surface dark:bg-dark-surface" value={model} onChange={e => setModel(e.target.value)}>{MODEL_MATRIX.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}</select>
      <select aria-label="Task" className="rounded-lg p-2 bg-light-surface dark:bg-dark-surface" value={task} onChange={e => setTask(e.target.value)}>{TASK_LIST.map(t => <option key={t.id} value={t.id}>{t.label}</option>)}</select>
    </div>
    {run && <p className="text-sm opacity-75">{datasetLabel(runDataset(run))} · Validation: {run.evaluation_count ?? "-"}</p>}
    {run?.per_class ? <div className="overflow-x-auto"><table className="w-full text-left text-sm"><thead><tr>{["Label", "Precision", "Recall", "F1", "Support"].map(x => <th className="p-2" key={x}>{x}</th>)}</tr></thead><tbody>{labels.map(label => {const row=run.per_class?.[label]; return <tr key={label} className="border-t border-light-outline-variant/40 dark:border-dark-outline-variant/40"><th className="p-2 text-left font-mono">{label}</th><td className="p-2 tabular-nums">{percent(row?.precision)}</td><td className="p-2 tabular-nums">{percent(row?.recall)}</td><td className="p-2 tabular-nums">{percent(row?.f1)}</td><td className="p-2 tabular-nums">{row?.support ?? "-"}</td></tr>})}</tbody></table></div> : <p role="status" className="text-sm">{loading ? "Loading..." : error ?? "Per-class metrics unavailable"}</p>}
    {run?.confusion_matrix && <div className="overflow-x-auto"><table className="w-full text-sm text-left"><caption className="text-left text-xs opacity-75">Actual (rows) / Predicted (columns)</caption><thead><tr><th className="p-2">Actual / Pred.</th>{labels.map(l => <th className="p-2 font-mono" key={l}>{l}</th>)}</tr></thead><tbody>{run.confusion_matrix.map((row,i) => <tr key={labels[i]}><th className="p-2 font-mono">{labels[i]}</th>{row.map((n,j) => <td key={j} className={`p-2 tabular-nums text-center ${i === j ? "font-semibold bg-light-primary-container dark:bg-dark-primary-container" : "bg-light-surface dark:bg-dark-surface"}`}>{n}</td>)}</tr>)}</tbody></table></div>}
  </section>;
}

"use client";

import Link from "next/link";
import { useState } from "react";
import { MODEL_MATRIX, TASK_LIST } from "../mocks/uteInsightMock";
import { CatalogStatus, datasetLabel, isMixedCatalog, percent, runDataset, useV5Catalog } from "./V5ModelComparison";

export function LatestModelMatrix() {
  return <ModelMatrix catalogState={useV5Catalog()} />;
}

export function ModelMatrix({ catalogState: state, showCoverage }: { catalogState: ReturnType<typeof useV5Catalog>; showCoverage?: boolean }) {
  const [metric, setMetric] = useState<"macro_f1" | "accuracy">("macro_f1");
  const runs = state.catalog?.items ?? [];
  const mixed = isMixedCatalog(state.catalog?.registry_profile);
  return <section className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-4">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div>
        <h2 className="font-headline text-xl font-semibold">Kết quả Validation</h2>
        {mixed && <p className="text-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">Các phiên bản dữ liệu có tập Validation riêng.</p>}
      </div>
      <div className="flex gap-1 rounded-xl bg-light-surface-container dark:bg-dark-surface-container p-1" role="group" aria-label="Chỉ số">
        {(["macro_f1", "accuracy"] as const).map(key => <button type="button" key={key} aria-pressed={metric === key} onClick={() => setMetric(key)} className={`rounded-lg px-3 py-2 text-sm font-medium ${metric === key ? "bg-light-primary text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary" : ""}`}>{key === "macro_f1" ? "Macro F1" : "Accuracy"}</button>)}
      </div>
    </div>
    <CatalogStatus {...state} showCoverage={showCoverage} />
    <div role="region" aria-label="Bảng kết quả Validation" tabIndex={0} className="overflow-x-auto">
      <table aria-label={metric === "macro_f1" ? "Validation Macro F1" : "Validation Accuracy"} className="w-full min-w-[770px] text-left text-sm">
        <thead><tr className="border-b border-light-outline-variant dark:border-dark-outline-variant"><th scope="col" className="p-2">Mô hình</th>{TASK_LIST.map(t => <th scope="col" key={t.id} className="p-2 font-medium">{t.label}</th>)}</tr></thead>
        <tbody>{MODEL_MATRIX.map(m => {
          const entries = runs.filter(r => r.model_id === m.id);
          const versions = [...new Set(entries.flatMap(r => {
            const version = r.selected && datasetLabel(runDataset(r.selected));
            return version ? [version] : [];
          }))];
          return <tr key={m.id} className="border-b border-light-outline-variant/30 dark:border-dark-outline-variant/30">
            <th scope="row" className="p-2 font-medium"><Link className="hover:underline" href={`/models/${m.id}`}>{m.name}</Link>{versions.length > 0 && <div className="text-[11px] font-normal opacity-75 break-all">{versions.join(" / ")}</div>}</th>
            {TASK_LIST.map(t => <td key={t.id} className="p-2 tabular-nums font-mono">{percent(entries.find(r => r.task_id === t.id)?.selected?.[metric])}</td>)}
          </tr>;
        })}</tbody>
      </table>
    </div>
  </section>;
}

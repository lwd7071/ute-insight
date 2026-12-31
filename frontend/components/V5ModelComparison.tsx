"use client";

import { useCallback, useEffect, useState } from "react";
import { fetchV5Models, type V5ModelsResponse, type ValidationPerformance } from "../lib/apiClient";
import { MODEL_MATRIX, TASK_LIST } from "../mocks/uteInsightMock";

export const modelName = (id: string) => MODEL_MATRIX.find(m => m.id === id)?.name ?? id;
export const taskName = (id: string) => TASK_LIST.find(t => t.id === id)?.label ?? id;
export const percent = (value: number | null | undefined) => value == null ? "—" : `${(value * 100).toFixed(2)}%`;

export function useV5Catalog() {
  const [catalog, setCatalog] = useState<V5ModelsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const refresh = useCallback(async () => {
    setLoading(true);
    const response = await fetchV5Models();
    setCatalog(response.data);
    setError(response.ok ? null : response.error ?? "Backend offline");
    setLoading(false);
  }, []);
  useEffect(() => { void refresh(); }, [refresh]);
  return { catalog, error, loading, refresh };
}

export function CatalogStatus({ catalog, error, loading, refresh }: ReturnType<typeof useV5Catalog>) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-light-outline-variant/40 dark:border-dark-outline-variant/40 p-3 text-[13px]">
      <div role="status">
        {loading ? "Đang đọc registry V5…" : error ? `Không đọc được registry V5 (${error}). Không sử dụng dữ liệu giả.` : catalog && (
          <>
            <div className="font-medium">{catalog.registry_profile === "demo_baseline" ? `DEMO (${catalog.items.filter(row => row.selected?.model_version?.includes("baseline-demo")).length} cặp baseline) · ` : ""}{catalog.dataset_version} · {catalog.selected_count}/36 cặp đã chọn provisional · Test khóa</div>
            <div className="font-mono text-[11px] opacity-75">Release {catalog.release_sha256.slice(0, 12)} · Split {catalog.split_version.slice(0, 12)} · CV {catalog.cv_version.slice(0, 12)}</div>
          </>
        )}
      </div>
      <button type="button" disabled={loading} onClick={() => void refresh()} className="rounded-lg px-3 py-1.5 bg-light-surface-container dark:bg-dark-surface-container disabled:opacity-40">Làm mới</button>
    </div>
  );
}

export function RunDetails({ run }: { run: ValidationPerformance }) {
  return <details className="text-[11px]">
    <summary className="cursor-pointer">Run {run.run_id.slice(0, 8)} · {run.feature_id}</summary>
    <div className="break-all font-mono">{run.run_id}</div>
    {run.model_version?.includes("baseline-demo") && <div className="font-semibold">Baseline demo, chưa phải cấu hình tuning chính thức</div>}
    <div>Train: {run.train_count ?? "—"} · Validation: {run.evaluation_count ?? "—"}</div>
    <div>Synthetic dose: {run.synthetic_percent == null ? "—" : `${run.synthetic_percent}%`} · Context: {run.context_required ? "có" : "không"}</div>
    <div>Grouped CV Macro F1: {percent(run.cv_macro_f1)} · Accuracy: {percent(run.cv_accuracy)}</div>
  </details>;
}

export function V5ModelComparison() {
  const state = useV5Catalog();
  const [task, setTask] = useState<string>("post_topic");
  const entries = state.catalog?.items.filter(row => row.task_id === task) ?? [];
  const best = Math.max(-1, ...entries.flatMap(row => row.selected?.macro_f1 == null ? [] : [row.selected.macro_f1]));
  return (
    <section className="flex flex-col gap-4 rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40">
      <h2 className="font-headline text-[20px] font-bold">Public V5 · So sánh model API</h2>
      <CatalogStatus {...state} />
      <p className="text-[13px]">Chỉ số Validation của run được chọn bằng grouped CV trên Train. Cùng bản phát hành và split; cấu hình và lượng synthetic có thể khác nhau. Test chưa mở.</p>
      <div className="flex flex-wrap gap-2">
        {TASK_LIST.map(t => <button type="button" key={t.id} aria-pressed={task === t.id} onClick={() => setTask(t.id)} className={`rounded-lg px-3 py-2 text-[13px] ${task === t.id ? "bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary" : "bg-light-surface dark:bg-dark-surface"}`}>{t.label}</button>)}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-[13px] min-w-[650px]">
          <thead><tr className="border-b border-light-outline-variant/40 dark:border-dark-outline-variant/40"><th className="p-2">Thuật toán</th><th className="p-2">Accuracy</th><th className="p-2">Macro F1</th><th className="p-2">Weighted F1</th><th className="p-2">Run / trạng thái</th></tr></thead>
          <tbody>{MODEL_MATRIX.map(model => {
            const row = entries.find(r => r.model_id === model.id);
            const run = row?.selected;
            return <tr key={model.id} className="border-b border-light-outline-variant/30 dark:border-dark-outline-variant/30">
              <th className="p-2 font-medium">{model.name}</th>
              <td className="p-2 tabular-nums">{percent(run?.accuracy)}</td>
              <td className="p-2 tabular-nums">{percent(run?.macro_f1)}{run?.macro_f1 != null && run.macro_f1 === best && <span className="ml-1 text-[11px] font-semibold">cao nhất</span>}</td>
              <td className="p-2 tabular-nums">{percent(run?.weighted_f1)}</td>
              <td className="p-2">{run ? <RunDetails run={run} /> : row ? "Chưa có run được chọn" : "Chưa có dữ liệu API"}</td>
            </tr>;
          })}</tbody>
        </table>
      </div>
    </section>
  );
}

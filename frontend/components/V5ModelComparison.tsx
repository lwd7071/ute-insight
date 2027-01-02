"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { fetchV5Models, type V5ModelsResponse, type ValidationPerformance, type ModelImplementation } from "../lib/apiClient";
import { MODEL_MATRIX, TASK_LIST } from "../mocks/uteInsightMock";

export const modelName = (id: string) => MODEL_MATRIX.find(m => m.id === id)?.name ?? id;
export const taskName = (id: string) => TASK_LIST.find(t => t.id === id)?.label ?? id;
export const percent = (value: number | null | undefined) => value == null ? "—" : `${(value * 100).toFixed(2)}%`;

export function useV5Catalog(implementation: ModelImplementation = "optimized") {
  const [catalog, setCatalog] = useState<V5ModelsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [resolved, setResolved] = useState<ModelImplementation | null>(null);
  const requestId = useRef(0);
  const refresh = useCallback(async () => {
    const id = ++requestId.current;
    setLoading(true);
    const response = await fetchV5Models(implementation);
    if (id !== requestId.current) return;
    const matches = response.data && (response.data.implementation ?? "optimized") === implementation;
    setCatalog(matches ? response.data : null);
    setError(response.ok && matches ? null : response.error ?? "Không tải được bộ mô hình đã chọn.");
    setResolved(implementation);
    setLoading(false);
  }, [implementation]);
  useEffect(() => {
    void refresh();
    return () => { requestId.current += 1; };
  }, [refresh]);
  return { catalog: resolved === implementation ? catalog : null,
    error: resolved === implementation ? error : null,
    loading: resolved !== implementation || loading, refresh };
}

export function datasetLabel(version?: string | null) {
  if (!version) return null;
  if (/^(?:private-)?v6(?:-|$)/i.test(version)) return "V6 local";
  if (/^(?:public-v6|ute-insight-v6-public)(?:-|$)/i.test(version)) return "Public V6";
  if (/^(?:public-v5|ute-insight-v5-public)(?:-|$)/i.test(version)) return "Public V5";
  return version.length > 32 ? `${version.slice(0, 29)}...` : version;
}

export function runDataset(run: ValidationPerformance) {
  return "dataset_version" in run && typeof run.dataset_version === "string"
    ? run.dataset_version
    : run.model_version;
}

export const isMixedCatalog = (profile?: string) => profile === "mixed_versions";

export function CatalogStatus({ catalog, error, loading, refresh, showCoverage = true }: ReturnType<typeof useV5Catalog> & { showCoverage?: boolean }) {
  const mixed = isMixedCatalog(catalog?.registry_profile);
  return (
    <div className="flex flex-wrap items-start justify-between gap-x-3 gap-y-1 text-[13px]">
      <div className="min-w-0">
        <div role="status" className="break-words font-medium">
          {loading ? "Đang tải mô hình…" : error ? "Không tải được mô hình. Hãy làm mới." : catalog && <>
            {mixed ? "NB/KNN: V6 local · LR/SVM/DT/RF: Public V5" : datasetLabel(catalog.dataset_version)}
            {catalog.registry_profile === "demo_baseline" && " · Baseline demo"}
            {catalog.registry_profile === "v6_paired" && " · Đối chứng"}
            {showCoverage && ` · ${catalog.selected_count}/36 cặp có mô hình`}
            {" · Test khóa"}
          </>}
        </div>
        {!loading && (catalog || error) && <details className="mt-1 text-xs">
          <summary className="w-fit cursor-pointer">{error ? "Chi tiết lỗi" : "Nguồn dữ liệu"}</summary>
          {error ? <p className="mt-1 break-words">{error}</p> : catalog && <>
            {catalog.registry_profile === "v6_local" && catalog.items.length === 36 && catalog.items.every(row => row.selected?.run_id.startsWith("v6-94e6392868-")) ? <div className="mt-1 max-w-2xl space-y-1">
              <p>36 mô hình dùng chung Validation V6 gồm 266 bài viết và 1.205 bình luận. Chỉ 7 bài có nhãn tích cực. Nhóm đã xem kết quả này nhiều lần khi chọn phiên bản.</p>
              <p>Dữ liệu huấn luyện và cách chia nhóm CV khác nhau giữa các lần chạy. KNN và SVM cho cảm xúc bài viết dùng 759 bài thật và 18 lượt lặp từ lớp tích cực.</p>
              <p>Validation dùng mã nhóm gốc. Với bài nhập mới, hệ thống tạo mã nhóm từ văn bản. Điều này có thể làm thay đổi dự đoán cảm xúc của LR, DT và RF.</p>
            </div> : catalog.registry_profile === "v6_paired" ? <p>Dữ liệu thật V6, đặc trưng và cấu hình đối chứng. Không tinh chỉnh trên Validation, không dùng Test.</p> : <p>Model được chọn tạm thời từ grouped CV trên Train.</p>}
          </>}
        </details>}
      </div>
      <button type="button" disabled={loading} onClick={() => void refresh()} className="min-h-9 rounded-lg bg-light-surface-container px-3 hover:bg-light-surface-container-high disabled:opacity-40 dark:bg-dark-surface-container dark:hover:bg-dark-surface-container-high">Làm mới</button>
    </div>
  );
}

export function RunDetails({ run }: { run: ValidationPerformance }) {
  return <details className="text-[11px]">
    <summary className="cursor-pointer">Chi tiết run</summary>
    <div>{datasetLabel(runDataset(run))} · {run.feature_id}</div>
    {run.model_version?.includes("baseline-demo") && <div className="font-semibold">Baseline demo, chưa phải cấu hình tuning chính thức</div>}
    <div>Train: {run.train_count ?? "—"} · Validation: {run.evaluation_count ?? "—"}</div>
    <div>Synthetic dose: {run.synthetic_percent == null ? "—" : `${run.synthetic_percent}%`} · Context: {run.context_required ? "có" : "không"}</div>
    <div>Grouped CV Macro F1: {percent(run.cv_macro_f1)} · Accuracy: {percent(run.cv_accuracy)}</div>
  </details>;
}

export function V5ModelComparison({ showCatalog = true }: { showCatalog?: boolean }) {
  const state = useV5Catalog();
  const [task, setTask] = useState<string>("post_topic");
  const entries = state.catalog?.items.filter(row => row.task_id === task) ?? [];
  const mixed = isMixedCatalog(state.catalog?.registry_profile);
  const best = mixed ? -1 : Math.max(-1, ...entries.flatMap(row => row.selected?.macro_f1 == null ? [] : [row.selected.macro_f1]));
  return (
    <section className="flex flex-col gap-4 rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40">
      <h2 className="font-headline text-[20px] font-bold">Theo nhiệm vụ</h2>
      {(showCatalog || state.error) && <CatalogStatus {...state} />}
      {mixed && <p className="text-sm">Không xếp hạng giữa các phiên bản dữ liệu.</p>}
      <div className="flex flex-wrap gap-2">
        {TASK_LIST.map(t => <button type="button" key={t.id} aria-pressed={task === t.id} onClick={() => setTask(t.id)} className={`rounded-lg px-3 py-2 text-[13px] ${task === t.id ? "bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary" : "bg-light-surface dark:bg-dark-surface"}`}>{t.label}</button>)}
      </div>
      <div role="region" aria-label="Kết quả theo nhiệm vụ" tabIndex={0} className="overflow-x-auto">
        <table className="w-full text-left text-[13px] min-w-[650px]">
          <thead><tr className="border-b border-light-outline-variant/40 dark:border-dark-outline-variant/40"><th className="p-2">Thuật toán</th><th className="p-2">Accuracy</th><th className="p-2">Macro F1</th><th className="p-2">Weighted F1</th><th className="p-2">Run / trạng thái</th></tr></thead>
          <tbody>{MODEL_MATRIX.map(model => {
            const row = entries.find(r => r.model_id === model.id);
            const run = row?.selected;
            return <tr key={model.id} className="border-b border-light-outline-variant/30 dark:border-dark-outline-variant/30">
              <th scope="row" className="p-2 font-medium">{model.id === "svm" && run?.run_id.startsWith("v6-94e6392868-") ? "SVM" : model.name}{mixed && run && <div className="text-xs font-normal">{datasetLabel(runDataset(run))}</div>}</th>
              <td className="p-2 tabular-nums">{percent(run?.accuracy)}</td>
              <td className="p-2 tabular-nums">{percent(run?.macro_f1)}{run?.macro_f1 != null && run.macro_f1 === best && <span className="ml-1 text-[11px] font-semibold">cao nhất</span>}</td>
              <td className="p-2 tabular-nums">{percent(run?.weighted_f1)}</td>
              <td className="p-2">{run ? <RunDetails run={run} /> : row ? "Chưa có run" : "Chưa có dữ liệu"}</td>
            </tr>;
          })}</tbody>
        </table>
      </div>
    </section>
  );
}

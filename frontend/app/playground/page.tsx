"use client";

import { useState } from "react";
import { predictV5, type PredictRequest, type ModelImplementation } from "../../lib/apiClient";
import { MODEL_MATRIX, TASK_LIST } from "../../mocks/uteInsightMock";
import { CatalogStatus, useV5Catalog } from "../../components/V5ModelComparison";
import { createPlaygroundResults, PLAYGROUND_MODELS } from "../../lib/playgroundResults";
import { PlaygroundResults } from "./PlaygroundResults";
import { ImplementationSelector } from "../../components/ImplementationSelector";

const focus = "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary dark:focus-visible:outline-dark-primary";
const input = `w-full rounded-xl border border-light-outline-variant bg-light-surface p-3 text-sm dark:border-dark-outline-variant dark:bg-dark-surface ${focus}`;


export default function PlaygroundPage() {
  const [implementation, setImplementation] = useState<ModelImplementation>("optimized");
  const catalogState = useV5Catalog(implementation);
  const [entity, setEntity] = useState<"post" | "comment">("post");
  const [parentText, setParentText] = useState("");
  const [includeExplanation, setIncludeExplanation] = useState(false);
  const canExplain = implementation === "optimized" && !!catalogState.catalog && catalogState.catalog.registry_profile !== "v6_local";
  const [text, setText] = useState("Mn ơi cho e hỏi khi nào mở đăng ký hp học kỳ hè ạ?");
  const [selectedModels, setSelectedModels] = useState<string[]>(() => PLAYGROUND_MODELS.map(m => m.id));
  const [isRunning, setIsRunning] = useState(false);
  const [result, setResult] = useState<ReturnType<typeof createPlaygroundResults> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [resultIsStale, setResultIsStale] = useState(false);
  const tasks = TASK_LIST.filter(t => t.entity === entity);

  function invalidate() {
    if (result) setResultIsStale(true);
    setResult(null);
    setError(null);
  }

  async function handleRunPredict() {
    if (!text.trim() || selectedModels.length === 0 || isRunning) return;
    setResult(null);
    setError(null);
    setResultIsStale(false);
    setIsRunning(true);
    const request: PredictRequest = {
      text: text.trim(), entity_type: entity, model_ids: selectedModels,
      task_ids: tasks.map(t => t.id), selection: "compare", include_explanation: canExplain && includeExplanation,
      ...(implementation !== "optimized" ? { implementation } : {}),
      ...(implementation === "optimized" && entity === "comment" && parentText.trim() ? { parent_text: parentText.trim() } : {}),
    };
    try {
      const response = await predictV5(request);
      if (response.ok && response.data) {
        const matches = (response.data.implementation ?? "optimized") === implementation &&
          response.data.predictions.every(p => (p.implementation ?? "optimized") === implementation);
        if (matches) setResult(createPlaygroundResults(request, response.data));
        else setError("Backend không trả đúng cách cài đặt đã chọn.");
      }
      else setError(response.error ?? "Mất kết nối");
    } finally {
      setIsRunning(false);
    }
  }

  return (
    <div className="flex min-w-0 flex-col gap-4 sm:gap-5">
      <h1 className="font-headline text-[28px] font-bold">Playground</h1>
      <ImplementationSelector value={implementation} disabled={isRunning} onChange={value => { setImplementation(value); invalidate(); }} />
      <CatalogStatus {...catalogState} />
      <fieldset aria-label="Cấu hình lượt dự đoán" disabled={isRunning} className="flex min-w-0 flex-col gap-3 rounded-2xl border border-light-outline-variant bg-light-surface-container-low p-4 disabled:opacity-80 sm:p-5 dark:border-dark-outline-variant dark:bg-dark-surface-container-low">
        <div className="flex flex-wrap gap-2">
          {(["post", "comment"] as const).map(kind => <button type="button" key={kind} aria-pressed={entity === kind} onClick={() => { if (entity !== kind) { setEntity(kind); invalidate(); } }} className={`min-h-10 rounded-lg px-3 text-sm font-medium ${focus} ${entity === kind ? "bg-light-primary text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary" : "bg-light-surface-container hover:bg-light-surface-container-high dark:bg-dark-surface-container dark:hover:bg-dark-surface-container-high"}`}>{kind === "post" ? "Bài viết" : "Bình luận"}</button>)}
        </div>
        <label className="grid gap-1.5 text-sm font-medium">{entity === "comment" ? <span>Bình luận cần dự đoán</span> : <span className="sr-only">Văn bản cần dự đoán</span>}
          <textarea placeholder="Nhập văn bản…" name="text" autoComplete="off" maxLength={10000} rows={3} value={text} onChange={e => { setText(e.target.value); invalidate(); }} className={`${input} font-normal`} />
        </label>
        {entity === "comment" && implementation === "optimized" && <label className="grid gap-1.5 text-sm font-medium">Nội dung bài viết gốc (tùy chọn)
          <textarea name="parent_text" placeholder="Nhập bài viết mà bình luận đang phản hồi…" autoComplete="off" rows={2} maxLength={10000} value={parentText} onChange={e => { setParentText(e.target.value); invalidate(); }} className={`${input} font-normal`} />
        </label>}
        {entity === "comment" && implementation !== "optimized" && <p className="text-xs opacity-75">Bản đối chứng chỉ dùng nội dung bình luận, không dùng bài viết gốc.</p>}
        <div className="flex justify-between flex-wrap items-center gap-2">
          <span className="text-[13px] font-semibold">Thuật toán · {selectedModels.length}/{PLAYGROUND_MODELS.length} đã chọn</span>
          <button type="button" disabled={selectedModels.length === PLAYGROUND_MODELS.length} onClick={() => { setSelectedModels(PLAYGROUND_MODELS.map(m => m.id)); invalidate(); }} className={`min-h-9 rounded-lg px-2 text-sm font-semibold text-light-primary hover:bg-light-surface-container disabled:opacity-60 dark:text-dark-primary dark:hover:bg-dark-surface-container ${focus}`}>Chọn tất cả</button>
        </div>
        <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
          {MODEL_MATRIX.map(m => {
            const active = selectedModels.includes(m.id);
            const coverage = catalogState.catalog?.items.filter(row => row.model_id === m.id && tasks.some(t => t.id === row.task_id) && row.selected).length;
            return <button type="button" key={m.id} aria-pressed={active} onClick={() => { setSelectedModels(prev => active ? prev.filter(id => id !== m.id) : [...prev, m.id]); invalidate(); }} className={`min-h-11 min-w-0 touch-manipulation rounded-xl border px-3 py-2 text-left text-[13px] hover:bg-light-surface-container-high dark:hover:bg-dark-surface-container-high ${focus} ${active ? "border-light-primary bg-light-surface-container-high dark:border-dark-primary dark:bg-dark-surface-container-high" : "border-light-outline-variant dark:border-dark-outline-variant"}`}>
              <div className="break-words font-semibold">{active && <span aria-hidden="true">✓ </span>}{m.id === "svm" && catalogState.catalog?.registry_profile === "v6_local" ? "SVM" : m.name}</div>
              {coverage != null && coverage < tasks.length && <div className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">{coverage === 0 ? "Chưa sẵn sàng" : `${coverage}/${tasks.length} nhiệm vụ có mô hình`}</div>}
            </button>;
          })}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2">
          {canExplain && <details className="min-w-0 text-sm">
            <summary className={`w-fit cursor-pointer rounded py-2 ${focus}`}>Tùy chọn nâng cao</summary>
            <label className="flex min-h-10 cursor-pointer items-center gap-2"><input name="include_explanation" type="checkbox" checked={includeExplanation} onChange={e => { setIncludeExplanation(e.target.checked); invalidate(); }} className={focus} />Giải thích NB/KNN</label>
          </details>}
          <button type="button" onClick={() => void handleRunPredict()} disabled={isRunning || !text.trim() || selectedModels.length === 0} className={`min-h-11 w-full rounded-xl bg-light-primary px-5 font-semibold text-light-on-primary hover:bg-light-primary-container disabled:opacity-50 sm:w-auto dark:bg-dark-primary dark:text-dark-on-primary dark:hover:bg-dark-primary-container ${focus}`}>{isRunning ? "Đang dự đoán…" : "Chạy so sánh"}</button>
        </div>
      </fieldset>
      <div role="status" className="text-sm empty:hidden">
        {isRunning ? <span className="sr-only">Đang dự đoán…</span> : resultIsStale && !error ? "Đầu vào hoặc lựa chọn đã đổi. Chạy lại để xem kết quả." : null}
      </div>
      {error && <div className="break-words rounded-xl bg-light-error-container p-3 text-sm text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container">
        <p role="alert">Dự đoán thất bại. Hãy chạy lại.</p>
        <details className="mt-1"><summary className="cursor-pointer">Chi tiết lỗi</summary>{error}</details>
      </div>}
      {result && <PlaygroundResults result={result} />}
    </div>
  );
}

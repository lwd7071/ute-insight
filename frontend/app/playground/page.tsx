"use client";

import { useState } from "react";
import { predictV5, type PredictRequest } from "../../lib/apiClient";
import { MODEL_MATRIX, TASK_LIST } from "../../mocks/uteInsightMock";
import { CatalogStatus, useV5Catalog } from "../../components/V5ModelComparison";
import { createPlaygroundResults, PLAYGROUND_MODELS } from "../../lib/playgroundResults";
import { PlaygroundResults } from "./PlaygroundResults";

const focus = "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary dark:focus-visible:outline-dark-primary";
const input = `w-full rounded-xl border border-light-outline-variant bg-light-surface p-3 text-sm dark:border-dark-outline-variant dark:bg-dark-surface ${focus}`;


export default function PlaygroundPage() {
  const catalogState = useV5Catalog();
  const [entity, setEntity] = useState<"post" | "comment">("post");
  const [parentText, setParentText] = useState("");
  const [includeExplanation, setIncludeExplanation] = useState(true);
  const [text, setText] = useState("Mn ơi cho e hỏi khi nào mở đăng ký hp học kỳ hè ạ?");
  const [selectedModels, setSelectedModels] = useState<string[]>(["decision_tree", "random_forest"]);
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
      task_ids: tasks.map(t => t.id), selection: "compare", include_explanation: includeExplanation,
      ...(entity === "comment" && parentText.trim() ? { parent_text: parentText.trim() } : {}),
    };
    try {
      const response = await predictV5(request);
      if (response.ok && response.data) setResult(createPlaygroundResults(request, response.data));
      else setError(`Không nhận được dự đoán V5 (${response.error ?? "offline"}). Hãy kiểm tra backend.`);
    } finally {
      setIsRunning(false);
    }
  }

  return (
    <div className="flex min-w-0 flex-col gap-4 sm:gap-5">
      <header>
        <span className="text-[12px] font-mono text-light-tertiary dark:text-dark-tertiary">Public V5 · Live model API · Validation only</span>
        <h1 className="font-headline text-[28px] font-bold">Prediction Playground</h1>
        <p className="text-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">Chạy tối đa 6 thuật toán trên cùng văn bản, rồi dùng tab kết quả để xem từng model ngay.</p>
      </header>
      <CatalogStatus {...catalogState} />
      <fieldset aria-label="Cấu hình lượt dự đoán" disabled={isRunning} className="flex min-w-0 flex-col gap-3 rounded-2xl border border-light-outline-variant bg-light-surface-container-low p-4 disabled:opacity-80 sm:p-5 dark:border-dark-outline-variant dark:bg-dark-surface-container-low">
        <div className="flex flex-wrap gap-2">
          {(["post", "comment"] as const).map(kind => <button type="button" key={kind} aria-pressed={entity === kind} onClick={() => { if (entity !== kind) { setEntity(kind); invalidate(); } }} className={`min-h-10 rounded-lg px-3 text-sm font-medium ${focus} ${entity === kind ? "bg-light-primary text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary" : "bg-light-surface-container hover:bg-light-surface-container-high dark:bg-dark-surface-container dark:hover:bg-dark-surface-container-high"}`}>{kind === "post" ? "Bài viết" : "Bình luận"}</button>)}
        </div>
        <label className="grid gap-1.5 text-sm font-medium">Văn bản cần dự đoán
          <textarea name="text" autoComplete="off" maxLength={10000} rows={3} value={text} onChange={e => { setText(e.target.value); invalidate(); }} className={`${input} font-normal`} />
        </label>
        {entity === "comment" && <label className="grid gap-1.5 text-sm font-medium">Nội dung bài viết gốc (tùy chọn)
          <textarea name="parent_text" autoComplete="off" rows={2} maxLength={10000} value={parentText} onChange={e => { setParentText(e.target.value); invalidate(); }} className={`${input} font-normal`} />
        </label>}
        <div className="flex justify-between flex-wrap items-center gap-2">
          <span className="text-[13px] font-semibold">Thuật toán · {selectedModels.length}/6 đã chọn</span>
          <button type="button" disabled={selectedModels.length === PLAYGROUND_MODELS.length} onClick={() => { setSelectedModels(PLAYGROUND_MODELS.map(m => m.id)); invalidate(); }} className={`min-h-9 rounded-lg px-2 text-sm font-semibold text-light-primary hover:bg-light-surface-container disabled:opacity-60 dark:text-dark-primary dark:hover:bg-dark-surface-container ${focus}`}>Chọn tất cả</button>
        </div>
        <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
          {MODEL_MATRIX.map(m => {
            const active = selectedModels.includes(m.id);
            const coverage = catalogState.catalog?.items.filter(row => row.model_id === m.id && tasks.some(t => t.id === row.task_id) && row.selected).length;
            return <button type="button" key={m.id} aria-pressed={active} onClick={() => { setSelectedModels(prev => active ? prev.filter(id => id !== m.id) : [...prev, m.id]); invalidate(); }} className={`min-w-0 rounded-xl border px-3 py-2 text-left text-[13px] hover:bg-light-surface-container-high dark:hover:bg-dark-surface-container-high ${focus} ${active ? "border-light-primary bg-light-surface-container-high dark:border-dark-primary dark:bg-dark-surface-container-high" : "border-light-outline-variant dark:border-dark-outline-variant"}`}>
              <div className="break-words font-semibold">{active && <span aria-hidden="true">✓ </span>}{m.name} ({m.owner})</div><div className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">{coverage == null ? "Chưa đọc registry" : `${coverage}/${tasks.length} task có run`}</div>
            </button>;
          })}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label className="flex min-h-10 cursor-pointer items-center gap-2 text-[13px]"><input name="include_explanation" type="checkbox" checked={includeExplanation} onChange={e => { setIncludeExplanation(e.target.checked); invalidate(); }} className={focus} />Giải thích NB/KNN (nếu có)</label>
          <button type="button" onClick={() => void handleRunPredict()} disabled={isRunning || !text.trim() || selectedModels.length === 0} className={`min-h-11 w-full rounded-xl bg-light-primary px-5 font-semibold text-light-on-primary hover:bg-light-primary-container disabled:opacity-50 sm:w-auto dark:bg-dark-primary dark:text-dark-on-primary dark:hover:bg-dark-primary-container ${focus}`}>{isRunning ? "Đang dự đoán…" : "Chạy so sánh"}</button>
        </div>
      </fieldset>
      {error && <p role="alert" className="break-words rounded-xl bg-light-error-container p-3 text-sm text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container">{error}</p>}
      {isRunning && <p role="status" className="text-[13px]">Đang nạp các artifact được chọn và chạy inference…</p>}
      {!result && !error && !isRunning && <p role="status" className="text-[13px]">{resultIsStale ? "Đã thay đổi đầu vào hoặc cấu hình. Chạy so sánh để cập nhật kết quả." : "Chạy so sánh để xem dự đoán. Model chưa sẵn sàng sẽ được ghi rõ."}</p>}
      {result && <PlaygroundResults result={result} />}
    </div>
  );
}

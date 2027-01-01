"use client";

import { useState } from "react";
import { predictV5, type PredictRequest, type V5PredictionItem } from "../../lib/apiClient";
import { MODEL_MATRIX, TASK_LIST } from "../../mocks/uteInsightMock";
import { CatalogStatus, RunDetails, modelName, percent, taskName, useV5Catalog } from "../../components/V5ModelComparison";
import { createPlaygroundResults, PLAYGROUND_MODELS } from "../../lib/playgroundResults";

function Explanation({ p }: { p: V5PredictionItem }) {
  if (p.explanation?.method === "nb_log_odds") {
    return <details className="text-[11px]"><summary>NB log-odds so với {p.explanation.comparison_label}</summary>
      <div>Margin: {p.explanation.log_odds_margin.toFixed(3)}</div>
      {p.explanation.block_contributions.map(b => <div key={b.block}>{b.block}: {b.log_odds_contribution.toFixed(3)}</div>)}
    </details>;
  }
  if (p.explanation?.method === "knn_neighbor_vote") {
    return <details className="text-[11px]"><summary>KNN: {p.explanation.k} láng giềng · {p.explanation.metric}</summary>
      {p.explanation.neighbors.map(n => <div key={n.rank}>#{n.rank} {n.label} · distance {n.distance.toFixed(3)} · vote {percent(n.vote_share)}</div>)}
    </details>;
  }
  return p.explanation_status === "explanation_failed" ? <span className="text-[11px]">Không tạo được giải thích.</span> : null;
}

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
    <div className="flex flex-col gap-6">
      <header>
        <span className="text-[12px] font-mono text-light-tertiary dark:text-dark-tertiary">Public V5 · Live model API · Validation only</span>
        <h1 className="font-headline text-[28px] font-bold">Prediction Playground</h1>
        <p className="text-[14px] text-light-on-surface-variant dark:text-dark-on-surface-variant">So sánh 1–6 thuật toán trên cùng văn bản. Dự đoán được tạo từ artifact thật, không phải mock.</p>
      </header>
      <CatalogStatus {...catalogState} />
      <fieldset disabled={isRunning} className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-4 disabled:opacity-80">
        <div className="flex flex-wrap gap-2">
          {(["post", "comment"] as const).map(kind => <button type="button" key={kind} aria-pressed={entity === kind} onClick={() => { if (entity !== kind) { setEntity(kind); invalidate(); } }} className={`rounded-lg px-3 py-2 text-[13px] font-medium ${entity === kind ? "bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary" : "bg-light-surface-container dark:bg-dark-surface-container"}`}>{kind === "post" ? "Bài viết (topic, sentiment, spam)" : "Bình luận (role, sentiment, spam)"}</button>)}
        </div>
        <textarea aria-label="Văn bản cần dự đoán" maxLength={10000} rows={4} value={text} onChange={e => { setText(e.target.value); invalidate(); }} className="w-full rounded-xl bg-light-surface dark:bg-dark-surface p-3.5 border border-light-outline-variant dark:border-dark-outline-variant" />
        {entity === "comment" && <textarea rows={3} maxLength={10000} aria-label="Nội dung bài viết gốc" placeholder="Nội dung bài viết gốc (tùy chọn)" value={parentText} onChange={e => { setParentText(e.target.value); invalidate(); }} className="w-full rounded-xl bg-light-surface dark:bg-dark-surface p-3 border border-light-outline-variant dark:border-dark-outline-variant" />}
        <div className="flex justify-between flex-wrap items-center gap-2">
          <span className="text-[13px] font-semibold">Thuật toán · {selectedModels.length}/6 đã chọn</span>
          <button type="button" disabled={selectedModels.length === PLAYGROUND_MODELS.length} onClick={() => { setSelectedModels(PLAYGROUND_MODELS.map(m => m.id)); invalidate(); }} className="text-[13px] underline disabled:opacity-60">Chọn tất cả</button>
        </div>
        <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
          {MODEL_MATRIX.map(m => {
            const active = selectedModels.includes(m.id);
            const coverage = catalogState.catalog?.items.filter(row => row.model_id === m.id && tasks.some(t => t.id === row.task_id) && row.selected).length;
            return <button type="button" key={m.id} aria-pressed={active} onClick={() => { setSelectedModels(prev => active ? prev.filter(id => id !== m.id) : [...prev, m.id]); invalidate(); }} className={`rounded-xl p-3 text-left text-[13px] border ${active ? "border-light-primary dark:border-dark-primary bg-light-surface-container-high dark:bg-dark-surface-container-high" : "border-light-outline-variant/40 dark:border-dark-outline-variant/40"}`}>
              <div className="font-semibold">{active ? "✓ " : ""}{m.name} ({m.owner})</div><div className="text-[11px] opacity-75">{coverage == null ? "Chưa đọc registry" : `${coverage}/3 task đã chọn run`}</div>
            </button>;
          })}
        </div>
        <label className="flex items-center gap-2 text-[13px]"><input type="checkbox" checked={includeExplanation} onChange={e => { setIncludeExplanation(e.target.checked); invalidate(); }} />Giải thích NB/KNN (nếu có)</label>
        <button type="button" onClick={() => void handleRunPredict()} disabled={isRunning || !text.trim() || selectedModels.length === 0} className="self-start px-5 py-2.5 rounded-xl bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary font-medium disabled:opacity-40">{isRunning ? "Đang dự đoán…" : "Chạy so sánh"}</button>
      </fieldset>
      {error && <p role="alert" className="text-[13px] rounded-xl border p-3">{error}</p>}
      {isRunning && <p role="status" className="text-[13px]">Đang nạp các artifact được chọn và chạy inference…</p>}
      {!result && !error && !isRunning && <p role="status" className="text-[13px]">{resultIsStale ? "Đã thay đổi đầu vào hoặc cấu hình. Chạy so sánh để cập nhật kết quả." : "Chạy so sánh để xem dự đoán. Model chưa sẵn sàng sẽ được ghi rõ."}</p>}
      {result && (
        <section className="flex flex-col gap-4">
          <div>
            <h2 className="font-headline text-[20px] font-semibold">Kết quả · {result.tasks.flatMap(t => t.rows).filter(row => row.prediction?.status === "ok").length}/{result.tasks.length * result.models.length} dự đoán thành công</h2>
            <p className="font-mono text-[11px] break-all">{result.response.registry_profile === "demo_baseline" ? "DEMO (có cặp baseline; xem từng run) · " : ""}{result.response.dataset_version} · Split {result.response.split_version.slice(0, 12)} · CV {result.response.cv_version.slice(0, 12)} · Test khóa</p>
            <p className="text-[13px] mt-2">Accuracy và F1 được đo trên toàn bộ Validation của cùng task, không phải độ chính xác của câu này. Điểm xác suất chưa hiệu chuẩn và SVM margin không so sánh trực tiếp. Latency là tiền xử lý + dự đoán, không gồm nạp model/giải thích.</p>
          </div>
          {result.tasks.map(({ id, rows, bestF1, scoredCount, agreement }) => {
            return <div key={id} className="rounded-2xl border border-light-outline-variant/40 dark:border-dark-outline-variant/40 bg-light-surface-container-low dark:bg-dark-surface-container-low p-4">
              <h3 className="font-semibold">{taskName(id)}</h3>
              {agreement && <p className="text-[12px] mt-1">Đồng thuận: {agreement.successful_models < 2 ? "chưa đủ 2 model" : `${percent(agreement.agreement_ratio)} · ${agreement.mode_labels.join(" / ")}${agreement.tie ? " (hòa)" : ""}`} · {agreement.successful_models}/{result.models.length} model thành công</p>}
              <div className="overflow-x-auto mt-3">
                <table className="min-w-[820px] w-full text-left text-[12px]">
                  <thead><tr className="border-b border-light-outline-variant/40 dark:border-dark-outline-variant/40"><th className="p-2">Thuật toán</th><th className="p-2">Nhãn dự đoán</th><th className="p-2">Score</th><th className="p-2">Validation Accuracy</th><th className="p-2">Validation Macro F1</th><th className="p-2">Latency</th><th className="p-2">Run</th></tr></thead>
                  <tbody>{rows.map(({ modelId, prediction: p, issue, status }) => {
                    const run = p?.validation;
                    return <tr key={modelId} className="border-b border-light-outline-variant/30 dark:border-dark-outline-variant/30 align-top">
                      <th scope="row" className="p-2 font-medium">{modelName(modelId)}</th>
                      <td className="p-2 font-semibold" title={issue?.code}>{status}</td>
                      <td className="p-2 tabular-nums">{p?.score_value == null ? "—" : p.score_type === "probability_uncalibrated" ? percent(p.score_value) : p.score_value.toFixed(4)}{p?.score_value != null && <div className="text-[10px] opacity-75">{p.score_type === "decision_score" ? "margin" : "chưa hiệu chuẩn"}</div>}</td>
                      <td className="p-2 tabular-nums">{percent(run?.accuracy)}</td>
                      <td className="p-2 tabular-nums">{percent(run?.macro_f1)}{p?.status === "ok" && scoredCount > 1 && run?.macro_f1 === bestF1 && <div className="font-semibold text-[10px]">Cao nhất trong {scoredCount} model có F1</div>}</td>
                      <td className="p-2 tabular-nums">{p?.latency_ms == null ? "—" : `${p.latency_ms.toFixed(2)} ms`}</td>
                      <td className="p-2">{run && <RunDetails run={run} />}{p?.fallback_used && <div>Fallback không context</div>}{p && <Explanation p={p} />}</td>
                    </tr>;
                  })}</tbody>
                </table>
              </div>
            </div>;
          })}
        </section>
      )}
    </div>
  );
}

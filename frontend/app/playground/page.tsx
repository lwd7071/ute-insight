"use client";

import { useState } from "react";
import { predictText, type DataSource, type PredictionItem } from "../../lib/apiClient";
import { MODEL_MATRIX } from "../../mocks/uteInsightMock";

export default function PlaygroundPage() {
  const [entity, setEntity] = useState<"post" | "comment">("post");
  const [parentText, setParentText] = useState("");
  const [includeExplanation, setIncludeExplanation] = useState(true);
  const [text, setText] = useState("Mn ơi cho e hỏi khi nào mở đăng ký hp học kỳ hè ạ?");
  const [selectedModels, setSelectedModels] = useState<string[]>(["decision_tree", "random_forest"]);
  const [isRunning, setIsRunning] = useState(false);
  const [dataSource, setDataSource] = useState<DataSource>("mock");
  const [livePredictions, setLivePredictions] = useState<PredictionItem[] | null>(null);
  const [statusNote, setStatusNote] = useState<string | null>(null);

  const toggleModel = (id: string) => {
    setSelectedModels((prev) => (prev.includes(id) ? prev.filter((m) => m !== id) : [...prev, id]));
  };

  const handleRunPredict = async () => {
    const trimmed = text.trim();
    if (!trimmed || selectedModels.length === 0 || isRunning) return;
    setIsRunning(true);
    setStatusNote(null);

    const taskIds =
      entity === "post"
        ? ["post_topic", "post_sentiment", "post_spam"]
        : ["comment_role", "comment_sentiment", "comment_spam"];

    const res = await predictText({
      text: trimmed,
      entity_type: entity,
      model_ids: selectedModels,
      task_ids: taskIds,
      selection: "compare",
      include_explanation: includeExplanation,
      ...(entity === "comment" && parentText.trim() ? { parent_text: parentText.trim() } : {}),
    });

    if (res.ok && res.data) {
      setLivePredictions(res.data.predictions);
      setDataSource("api");
      setStatusNote("Đã nhận dự đoán trực tiếp từ /api/v1/predict.");
    } else {
      setLivePredictions(null);
      setDataSource("mock");
      setStatusNote(`Backend chưa phản hồi (${res.error ?? "offline"}) — hiển thị mock fixture.`);
    }
    setIsRunning(false);
  };

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <span className="text-[12px] font-mono text-light-tertiary dark:text-dark-tertiary">
          Multi-Model Multi-Task Inference · source: {dataSource}
        </span>
        <h1 className="font-headline text-[28px] font-bold">Prediction Playground</h1>
        <p className="text-[14px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
          So sánh dự đoán của 1–6 họ mô hình trên cùng văn bản đầu vào (hiển thị rõ <code className="font-mono">score_type</code>, không gán nhãn xác suất giả cho margin).
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-4">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div className="flex items-center gap-2">
              {(["post", "comment"] as const).map((kind) => (
                <button
                  key={kind}
                  type="button"
                  onClick={() => {
                    setEntity(kind);
                    setLivePredictions(null);
                  }}
                  className={
                    entity === kind
                      ? "px-3.5 py-1.5 rounded-lg bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary text-[13px] font-medium"
                      : "px-3.5 py-1.5 rounded-lg bg-light-surface-container dark:bg-dark-surface-container text-[13px] font-medium"
                  }
                >
                  {kind === "post" ? "Post (topic, sentiment, spam)" : "Comment (role, sentiment, spam)"}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleRunPredict}
              disabled={isRunning || !text.trim() || selectedModels.length === 0}
              className="px-4 py-2 rounded-xl bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary text-[13px] font-medium inline-flex items-center gap-1.5 disabled:opacity-40"
            >
              <span className="material-symbols-outlined text-[18px]">play_arrow</span>
              {isRunning ? "Đang dự đoán..." : "Chạy /api/v1/predict"}
            </button>
          </div>

          <textarea
            rows={4}
            value={text}
            onChange={(e) => setText(e.target.value)}
            className="w-full rounded-xl bg-light-surface dark:bg-dark-surface p-3.5 text-[15px] border border-light-outline-variant dark:border-dark-outline-variant focus:outline-none focus:ring-2 focus:ring-light-primary dark:focus:ring-dark-primary"
          />

          {entity === "comment" && (
            <textarea rows={3} aria-label="Nội dung bài viết gốc (tùy chọn)" placeholder="Nội dung bài viết gốc (tùy chọn)"
              value={parentText} onChange={(e) => setParentText(e.target.value)}
              className="w-full rounded-xl bg-light-surface dark:bg-dark-surface p-3 text-[14px] border border-light-outline-variant dark:border-dark-outline-variant" />
          )}
          <label className="flex items-center gap-2 text-[13px]">
            <input type="checkbox" checked={includeExplanation} onChange={(e) => setIncludeExplanation(e.target.checked)} />
            Giải thích dự đoán NB/KNN
          </label>

          <div className="flex flex-wrap gap-2">
            {MODEL_MATRIX.map((m) => {
              const active = selectedModels.includes(m.id);
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => toggleModel(m.id)}
                  className={
                    active
                      ? "px-3 py-1.5 rounded-full text-[12px] font-medium bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary"
                      : "px-3 py-1.5 rounded-full text-[12px] font-medium bg-light-surface-container dark:bg-dark-surface-container"
                  }
                >
                  {m.name} ({m.owner})
                </button>
              );
            })}
          </div>

          {statusNote && (
            <p className="text-[12px] font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant">
              {statusNote}
            </p>
          )}
        </div>

        <div className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-3">
          <h2 className="font-headline text-[16px] font-semibold">
            Kết quả đối chiếu ({dataSource === "api" ? "Live API" : "Mock"})
          </h2>
          {selectedModels.length === 0 ? (
            <p className="text-[13px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
              Chọn ít nhất 1 họ mô hình để xem dự đoán.
            </p>
          ) : livePredictions ? (
            <div className="flex flex-col gap-2.5">
              {livePredictions.map((p, idx) => (
                <div
                  key={`${p.model_id}-${p.task_id}-${idx}`}
                  className="rounded-xl bg-light-surface dark:bg-dark-surface p-3 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-1 text-[13px]"
                >
                  <div className="flex items-center justify-between font-medium">
                    <span>
                      {p.model_id} · <code className="font-mono text-[11px]">{p.task_id}</code>
                    </span>
                    <span className="font-mono text-[11px] opacity-75">{p.score_type}</span>
                  </div>
                  <div className="font-mono text-[12px] text-light-tertiary dark:text-dark-tertiary">
                    label: {p.label ?? "null"} · score: {p.score_value !== null ? p.score_value.toFixed(4) : "null"} · status: {p.status}
                  </div>
                  {p.fallback_used && <p className="text-[12px]">Đang dùng fallback comment-only đã kiểm chứng.</p>}
                  {p.explanation?.method === "nb_log_odds" && (
                    <details className="text-[12px]">
                      <summary>NB: log-odds {p.explanation.log_odds_margin.toFixed(3)} so với {p.explanation.comparison_label}</summary>
                      {p.explanation.block_contributions.map((b) => <div key={b.block}>{b.block}: {b.log_odds_contribution.toFixed(3)}</div>)}
                    </details>
                  )}
                  {p.explanation?.method === "knn_neighbor_vote" && (
                    <details className="text-[12px]">
                      <summary>KNN: {p.explanation.k} láng giềng · {p.explanation.metric}</summary>
                      {p.explanation.neighbors.map((n) => <div key={n.rank}>#{n.rank} {n.label} · distance {n.distance.toFixed(3)} · vote {(n.vote_share * 100).toFixed(1)}%</div>)}
                    </details>
                  )}
                  {p.explanation_status === "explanation_failed" && <p className="text-[12px]">Không tạo được giải thích; dự đoán vẫn hợp lệ.</p>}
                </div>
              ))}
            </div>
          ) : (
            <div className="flex flex-col gap-2.5">
              {selectedModels.map((id) => {
                const m = MODEL_MATRIX.find((x) => x.id === id);
                if (!m) return null;
                return (
                  <div
                    key={id}
                    className="rounded-xl bg-light-surface dark:bg-dark-surface p-3 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-1 text-[13px]"
                  >
                    <div className="flex items-center justify-between font-medium">
                      <span>{m.name}</span>
                      <span className="font-mono text-[11px] opacity-75">{m.scoreType}</span>
                    </div>
                    {m.status === "completed_val" ? (
                      <div className="font-mono text-[12px] text-light-tertiary dark:text-dark-tertiary">
                        {entity === "post"
                          ? "topic: academic_affairs · sentiment: neutral · spam: 0"
                          : "role: follow_up_question · sentiment: neutral · spam: 0"}
                      </div>
                    ) : (
                      <div className="text-[12px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                        status: <code className="font-mono">planned</code> (chờ artifact từ Owner {m.owner})
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

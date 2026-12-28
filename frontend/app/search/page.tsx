"use client";

import { useRef, useState } from "react";
import { searchDocuments } from "../../lib/apiClient";

type SourceFilter = "all" | "post" | "comment";

interface RetrievedResult {
  doc_id: string;
  doc_type: "post" | "comment";
  text: string;
  parent_text?: string | null;
  rrf_score: number;
}

interface ChatTurn {
  id: string;
  query: string;
  source: SourceFilter;
  topK: number;
  results: RetrievedResult[];
  dataSource: "api" | "local-data" | "mock";
}

const QUICK_PROMPTS = [
  "Vật lý 1 học ném xiên",
  "Cách học Giải tích 2 hiệu quả",
  "Khi nào mở đăng ký học phần học kỳ hè?",
];

const INITIAL_HISTORY = [
  { id: "physics", title: "Vật lý 1 học ném xiên" },
  { id: "gradient", title: "Gradient Descent" },
];

const INITIAL_THREAD: ChatTurn[] = [
  {
    id: "turn-initial",
    query: "Vật lý 1 học ném xiên",
    source: "comment",
    topK: 3,
    dataSource: "mock",
    results: [
      {
        doc_id: "c_1042",
        doc_type: "comment",
        text: "Phần ném xiên Vật lý 1 bạn tách chuyển động theo hai trục Ox (thẳng đều, v_x = v_0·cosα) và Oy (biến đổi đều gia tốc -g) là giải ra hết các bài tầm xa, độ cao cực đại nhé.",
        parent_text:
          "Mọi người cho em hỏi Vật lý 1 phần động học chất điểm, đặc biệt là bài toán chuyển động ném xiên cần nhớ những công thức trọng tâm nào để thi giữa kỳ ạ?",
        rrf_score: 0.0482,
      },
      {
        doc_id: "c_0891",
        doc_type: "comment",
        text: "Nhớ thêm phương trình quỹ đạo y(x) dạng parabol và góc ném α = 45° cho tầm bay xa lớn nhất khi bỏ qua lực cản không khí.",
        parent_text:
          "Tổng hợp mẹo làm nhanh trắc nghiệm Vật lý 1 chương 1: chuyển động tròn đều và ném xiên.",
        rrf_score: 0.0441,
      },
    ],
  },
];

function getFallbackResults(query: string, source: SourceFilter, topK: number): RetrievedResult[] {
  const sample: RetrievedResult[] = [
    {
      doc_id: "c_1042",
      doc_type: "comment",
      text: `Với câu hỏi "${query}", bạn nên tách bài toán thành các thành phần độc lập và đối chiếu lại công thức chuẩn trong tài liệu môn học.`,
      parent_text:
        "Thảo luận về phương pháp giải nhanh và tài liệu ôn tập trọng tâm trên diễn đàn sinh viên HCMUTE.",
      rrf_score: 0.0482,
    },
    {
      doc_id: "p_0318",
      doc_type: "post",
      text: `Tổng hợp ghi chú và ví dụ minh họa liên quan đến "${query}" giúp bạn nắm chắc bản chất trước khi làm bài tập.`,
      parent_text: null,
      rrf_score: 0.0439,
    },
    {
      doc_id: "c_0891",
      doc_type: "comment",
      text: `Kinh nghiệm ôn tập phần "${query}": ưu tiên làm lại đề các năm trước và kiểm tra kỹ các trường hợp biên.`,
      parent_text: "Tổng hợp kinh nghiệm ôn thi cuối kỳ và mẹo làm bài trắc nghiệm nhanh.",
      rrf_score: 0.0412,
    },
  ];
  const filtered = source === "all" ? sample : sample.filter((r) => r.doc_type === source);
  return (filtered.length > 0 ? filtered : sample).slice(0, topK);
}

function sourceLabel(source: SourceFilter): string {
  if (source === "post") return "Bài viết";
  if (source === "comment") return "Bình luận";
  return "Tất cả";
}

export default function SmartSearchChatPage() {
  const [turns, setTurns] = useState<ChatTurn[]>(INITIAL_THREAD);
  const [history, setHistory] = useState(INITIAL_HISTORY);
  const [activeHistoryId, setActiveHistoryId] = useState<string | null>("physics");
  const [input, setInput] = useState("");
  const [activeSource, setActiveSource] = useState<SourceFilter>("comment");
  const [topK, setTopK] = useState<number>(3);
  const [isLoading, setIsLoading] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  const handleNewChat = () => {
    setTurns([]);
    setActiveHistoryId(null);
    setInput("");
  };

  const submitQuery = async (rawQuery: string, resetThread = false) => {
    const query = rawQuery.trim();
    if (!query || query.length > 1000 || isLoading) return;

    setIsLoading(true);
    setInput("");
    if (resetThread) {
      setTurns([]);
    }

    const mode =
      activeSource === "post"
        ? "post_only"
        : activeSource === "comment"
          ? "comment_only"
          : "post_and_comment";

    const apiRes = await searchDocuments({
      query,
      top_k: topK,
      mode,
      filters: { hide_spam: true, prefer_answers: true },
      label_source: "gold",
    });

    const dataSource = apiRes.ok && apiRes.data ? apiRes.source : "mock";
    const results: RetrievedResult[] =
      apiRes.ok && apiRes.data
        ? apiRes.data.results.map((hit) => ({
            doc_id: hit.doc_id,
            doc_type: hit.doc_type,
            text: hit.text,
            parent_text: hit.parent_text ?? null,
            rrf_score: hit.relevance_score,
          }))
        : getFallbackResults(query, activeSource, topK);

    const newTurn: ChatTurn = {
      id: `turn-${Date.now()}`,
      query,
      source: activeSource,
      topK,
      results,
      dataSource,
    };

    setTurns((prev) => (resetThread ? [newTurn] : [...prev, newTurn]));
    setHistory((prev) => {
      if (prev.some((h) => h.title === query)) return prev;
      return [{ id: newTurn.id, title: query }, ...prev].slice(0, 8);
    });
    setActiveHistoryId(newTurn.id);
    setIsLoading(false);

    setTimeout(() => {
      endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }, 50);
  };

  const handleCopy = (turn: ChatTurn) => {
    const text = [
      `Câu hỏi: ${turn.query}`,
      ...turn.results.map(
        (r, i) =>
          `${i + 1}. [${r.doc_type} ${r.doc_id} | RRF ${r.rrf_score.toFixed(4)}] ${r.text}`,
      ),
    ].join("\n");
    if (navigator.clipboard) {
      navigator.clipboard.writeText(text).catch(() => {});
    }
    setCopiedId(turn.id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  return (
    <div className="flex flex-col min-h-[calc(100vh-3rem)] max-w-4xl mx-auto w-full">
      {/* Top Chat Controls: New Chat + History Pills + API Badge */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-4 border-b border-light-outline-variant/40 dark:border-dark-outline-variant/40">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleNewChat}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-light-surface-container-low dark:bg-dark-surface-container text-light-primary dark:text-dark-primary hover:bg-light-surface-container dark:hover:bg-dark-surface-container-high font-label text-[13px] font-medium transition-colors"
          >
            <span className="material-symbols-outlined text-[18px]" aria-hidden="true">
              add
            </span>
            <span>Cuộc trò chuyện mới</span>
          </button>

          {history.map((item) => {
            const active = activeHistoryId === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setActiveHistoryId(item.id);
                  submitQuery(item.title, true);
                }}
                className={
                  active
                    ? "inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-light-surface-container dark:bg-dark-surface-container text-light-on-surface dark:text-dark-on-surface text-[12px] font-medium max-w-[200px]"
                    : "inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-light-on-surface-variant dark:text-dark-on-surface-variant hover:bg-light-surface-container-low dark:hover:bg-dark-surface-container text-[12px] max-w-[200px]"
                }
              >
                <span className="material-symbols-outlined text-[15px] shrink-0" aria-hidden="true">
                  {active ? "chat_bubble" : "chat_bubble_outline"}
                </span>
                <span className="truncate">{item.title}</span>
              </button>
            );
          })}
        </div>

        <div className="px-3 py-1 rounded-full bg-light-surface-container-low dark:bg-dark-surface-container flex items-center gap-2 text-[12px]">
          <span className="inline-block w-2 h-2 rounded-full bg-light-tertiary dark:bg-dark-tertiary" />
          <span className="font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant">
            :8000
          </span>
          <span className="font-medium text-light-tertiary dark:text-dark-tertiary">RRF</span>
        </div>
      </div>

      {/* Scrollable Conversation Stream */}
      <div className="flex-1 w-full max-w-3xl mx-auto py-6 flex flex-col gap-6">
        {turns.length === 0 && !isLoading ? (
          <section className="my-auto py-12 flex flex-col items-center text-center gap-5">
            <span className="inline-flex items-center justify-center w-14 h-14 rounded-full bg-light-surface-container-low dark:bg-dark-surface-container text-light-primary dark:text-dark-primary">
              <span className="material-symbols-outlined text-[28px]" aria-hidden="true">
                neurology
              </span>
            </span>
            <div className="flex flex-col gap-2 max-w-lg">
              <h1 className="font-headline text-[24px] font-bold text-light-on-surface dark:text-dark-on-surface">
                Hỏi đáp &amp; tìm kiếm bài viết, bình luận
              </h1>
              <p className="text-[15px] text-light-on-surface-variant dark:text-dark-on-surface-variant leading-relaxed">
                Nhập câu hỏi tiếng Việt để hệ thống truy xuất ứng viên TF-IDF, xếp hạng lại bằng Logistic Regression, Linear SVM, Random Forest và gộp kết quả qua RRF.
              </p>
            </div>
            <div className="flex flex-wrap justify-center gap-2">
              {QUICK_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => submitQuery(prompt)}
                  className="px-4 py-2 rounded-full bg-light-surface-container-low dark:bg-dark-surface-container text-light-on-surface dark:text-dark-on-surface hover:bg-light-surface-container dark:hover:bg-dark-surface-container-high text-[14px] font-medium transition-colors"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </section>
        ) : (
          <section aria-label="Nội dung hỏi đáp" className="flex flex-col gap-8">
            {turns.map((turn) => (
              <div key={turn.id} className="flex flex-col gap-5">
                {/* User Query Bubble */}
                <div className="flex justify-end">
                  <div className="max-w-xl px-5 py-3 rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container text-light-on-surface dark:text-dark-on-surface">
                    <p className="text-[16px] leading-relaxed">{turn.query}</p>
                  </div>
                </div>

                {/* AI Retrieval Response */}
                <article className="w-full flex flex-col gap-4">
                  <header className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5">
                      <span className="inline-flex items-center justify-center w-8 h-8 rounded-full bg-light-tertiary-container dark:bg-dark-tertiary-container text-light-on-tertiary-container dark:text-dark-on-tertiary-container shrink-0">
                        <span className="material-symbols-outlined text-[18px]" aria-hidden="true">
                          neurology
                        </span>
                      </span>
                      <h2 className="font-headline text-[16px] font-semibold">
                        Kết quả tìm kiếm đa mô hình
                      </h2>
                    </div>
                    <span className="text-[12px] font-medium text-light-on-tertiary-container dark:text-dark-on-tertiary-container bg-light-tertiary-container dark:bg-dark-tertiary-container px-3 py-1 rounded-full shrink-0">
                      Nguồn: {sourceLabel(turn.source)} • Top {turn.topK}
                    </span>
                  </header>

                  <p className="text-[15px] leading-relaxed">
                    Đã tìm thấy <strong>{turn.results.length} kết quả</strong> liên quan nhất sau khi truy xuất TF-IDF và xếp hạng lại bằng <strong>RRF</strong>:
                  </p>

                  <div className="flex flex-col gap-3">
                    {turn.results.map((r) => {
                      const isComment = r.doc_type === "comment";
                      return (
                        <div
                          key={`${turn.id}-${r.doc_id}`}
                          className="p-4 rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low flex flex-col gap-2.5"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span
                                className={
                                  isComment
                                    ? "px-2.5 py-0.5 rounded-full bg-light-tertiary-container dark:bg-dark-tertiary-container text-light-on-tertiary-container dark:text-dark-on-tertiary-container text-[12px] font-medium"
                                    : "px-2.5 py-0.5 rounded-full bg-light-secondary-container dark:bg-dark-secondary-container text-light-on-secondary-container dark:text-dark-on-secondary-container text-[12px] font-medium"
                                }
                              >
                                {isComment ? "Bình luận" : "Bài viết"}
                              </span>
                              <span className="font-mono text-[13px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                                doc_id: {r.doc_id}
                              </span>
                            </div>
                            <span className="font-mono text-[13px] text-light-primary dark:text-dark-primary tabular-nums">
                              RRF: {r.rrf_score.toFixed(4)}
                            </span>
                          </div>

                          <p className="text-[15px] leading-relaxed">{r.text}</p>

                          {isComment && r.parent_text && (
                            <div className="p-3 rounded-xl bg-light-surface dark:bg-dark-surface flex flex-col gap-1">
                              <span className="text-[12px] font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                                Bài viết gốc
                              </span>
                              <p className="text-[14px] text-light-on-surface-variant dark:text-dark-on-surface-variant leading-relaxed">
                                {r.parent_text}
                              </p>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  <footer className="flex items-center justify-between gap-2 text-[12px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    <span>
                      {turn.dataSource === "api"
                        ? "Đã truy xuất từ FastAPI (/api/v1/search)"
                        : turn.dataSource === "local-data"
                          ? "Đã truy xuất trực tiếp từ dữ liệu thật cục bộ (953 posts + 3.234 comments · TF-IDF Cosine)"
                          : "Dữ liệu mẫu (source: mock)"}
                    </span>
                    <button
                      type="button"
                      onClick={() => handleCopy(turn)}
                      className="inline-flex items-center gap-1 px-3 py-1 rounded-full hover:bg-light-surface-container-low dark:hover:bg-dark-surface-container transition-colors"
                    >
                      <span className="material-symbols-outlined text-[16px]" aria-hidden="true">
                        content_copy
                      </span>
                      <span>{copiedId === turn.id ? "Đã sao chép" : "Sao chép"}</span>
                    </button>
                  </footer>
                </article>
              </div>
            ))}

            {isLoading && (
              <div className="flex items-center gap-2.5 text-[14px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                <span className="inline-flex items-center justify-center w-8 h-8 rounded-full bg-light-tertiary-container dark:bg-dark-tertiary-container text-light-on-tertiary-container dark:text-dark-on-tertiary-container">
                  <span className="material-symbols-outlined text-[18px]" aria-hidden="true">
                    neurology
                  </span>
                </span>
                <span>Đang truy xuất TF-IDF và xếp hạng lại bằng RRF...</span>
              </div>
            )}
            <div ref={endRef} />
          </section>
        )}
      </div>

      {/* Anchored Bottom Composer Dock */}
      <div className="sticky bottom-0 z-20 bg-light-surface dark:bg-dark-surface pt-2 pb-4">
        <div className="max-w-3xl mx-auto w-full flex flex-col gap-2.5">
          {/* Source Filter & Top-K Controls */}
          <div className="flex flex-wrap items-center justify-between gap-2 px-1">
            <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Lọc nguồn tìm kiếm">
              {(["all", "post", "comment"] as const).map((src) => {
                const selected = activeSource === src;
                return (
                  <button
                    key={src}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => setActiveSource(src)}
                    className={
                      selected
                        ? "px-3 py-1 rounded-full bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary text-[12px] font-medium transition-colors"
                        : "px-3 py-1 rounded-full bg-light-surface-container-low dark:bg-dark-surface-container text-light-on-surface-variant dark:text-dark-on-surface-variant hover:bg-light-surface-container dark:hover:bg-dark-surface-container-high text-[12px] font-medium transition-colors"
                    }
                  >
                    {sourceLabel(src)}
                  </button>
                );
              })}
            </div>

            <div className="flex items-center gap-1.5 text-[12px]">
              <label htmlFor="topk-select" className="text-light-on-surface-variant dark:text-dark-on-surface-variant">
                Số kết quả:
              </label>
              <select
                id="topk-select"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="rounded-full bg-light-surface-container-low dark:bg-dark-surface-container text-light-on-surface dark:text-dark-on-surface text-[12px] font-medium py-1 px-3 border-0 focus:ring-2 focus:ring-light-primary dark:focus:ring-dark-primary"
              >
                <option value={3}>Top 3</option>
                <option value={5}>Top 5</option>
                <option value={10}>Top 10</option>
              </select>
            </div>
          </div>

          {/* Single-Ring Pill Chat Composer */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              submitQuery(input);
            }}
            className="flex items-center gap-2 pl-5 pr-2 py-2 rounded-full bg-light-surface-container-lowest dark:bg-dark-surface-container border border-light-outline-variant dark:border-dark-outline-variant focus-within:border-light-primary dark:focus-within:border-dark-primary focus-within:ring-2 focus-within:ring-light-primary/20 shadow-sm transition-colors"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Nhập câu hỏi tiếng Việt để tìm kiếm & hỏi đáp..."
              aria-label="Nhập câu hỏi tiếng Việt"
              className="flex-1 border-0 bg-transparent py-1 text-light-on-surface dark:text-dark-on-surface placeholder:text-light-on-surface-variant dark:placeholder:text-dark-on-surface-variant focus:outline-none text-[15px]"
            />
            <button
              type="submit"
              disabled={isLoading || !input.trim()}
              aria-label="Gửi câu hỏi"
              className="inline-flex items-center justify-center w-10 h-10 rounded-full bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary hover:opacity-90 disabled:opacity-40 transition-opacity shrink-0"
            >
              <span className="material-symbols-outlined text-[20px]" aria-hidden="true">
                arrow_upward
              </span>
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}

"use client";

import { useEffect, useState } from "react";
import { fetchPosts } from "../../lib/apiClient";
import { datasetLabel } from "../../components/V5ModelComparison";
import { type SampleRecord } from "../../mocks/uteInsightMock";

const PAGE_SIZE = 60;
const TOPICS = ["academic_affairs", "study", "buying_selling", "daily_life", "events", "other"];
const ROLES = ["answer", "follow_up_question", "other_opinion", "thank_you"];
const filterClass = "min-w-0 rounded-lg bg-light-surface dark:bg-dark-surface px-3 py-2 text-[13px] border border-light-outline-variant dark:border-dark-outline-variant";
const muted = "text-light-on-surface-variant dark:text-dark-on-surface-variant";

export default function DatasetsPage() {
  const [entityFilter, setEntityFilter] = useState<"all" | "post" | "comment">("all");
  const [viewMode, setViewMode] = useState<"clean" | "basic">("clean");
  const [searchText, setSearchText] = useState("");
  const [split, setSplit] = useState<"all" | "train" | "validation">("all");
  const [topicRole, setTopicRole] = useState("");
  const [sentiment, setSentiment] = useState("");
  const [spam, setSpam] = useState("");
  const [page, setPage] = useState(0);
  const activeFilters = entityFilter !== "all" || searchText !== "" || split !== "all" || !!topicRole || !!sentiment || !!spam;
  function resetFilters() {
    setEntityFilter("all"); setSearchText(""); setSplit("all"); setTopicRole("");
    setSentiment(""); setSpam(""); setPage(0);
  }
  const [records, setRecords] = useState<SampleRecord[]>([]);
  const [totalCount, setTotalCount] = useState<number>(0);
  const [version, setVersion] = useState<string | null>(null);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setStatus("loading");
      const [field, label] = topicRole.split(":");
      const res = await fetchPosts({
        entity: entityFilter, q: searchText.trim(), split,
        topic: field === "topic" ? label : undefined,
        comment_role: field === "role" ? label : undefined,
        sentiment: sentiment || undefined, is_spam: spam || undefined,
        limit: PAGE_SIZE, offset: page * PAGE_SIZE,
      });
      if (cancelled) return;
      if (res.ok && res.data) {
        setVersion(res.data.dataset_version ?? null);
        setStatus("ready");
        setTotalCount(res.data.total);
        setRecords(
          res.data.items.map((item) => ({
            id: item.id,
            entity: item.entity,
            postId: item.post_id,
            split: item.split,
            textBasic: item.text_basic,
            textClean: item.text_clean,
            labels: {
              topicOrRole: item.topic ?? item.comment_role ?? "unknown",
              sentiment: item.sentiment,
              isSpam: String(item.is_spam) === "1" ? "1" : "0",
            },
          })),
        );
      } else {
        setStatus("error");
        setVersion(null);
        setTotalCount(0);
        setRecords([]);
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [entityFilter, searchText, split, topicRole, sentiment, spam, page]);

  const rows = status === "ready" ? records : [];
  const pages = Math.max(1, Math.ceil(totalCount / PAGE_SIZE));

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <h1 className="font-headline text-[28px] font-bold">Dataset</h1>
        <p className="text-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
          {status === "loading" ? "Loading..." : status === "error" ? "Data unavailable" : `${datasetLabel(version) ?? ""} · Train + Validation`} · Test locked
        </p>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {(["all", "post", "comment"] as const).map((f) => (
            <button
              key={f}
              type="button"
              aria-pressed={entityFilter === f}
              onClick={() => {
                setEntityFilter(f); setPage(0);
                if ((f === "post" && topicRole.startsWith("role:")) ||
                    (f === "comment" && topicRole.startsWith("topic:"))) setTopicRole("");
              }}
              className={
                entityFilter === f
                  ? "px-3 py-1.5 rounded-lg bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary text-[13px] font-medium"
                  : "px-3 py-1.5 rounded-lg bg-light-surface-container dark:bg-dark-surface-container text-[13px] font-medium"
              }
            >
              {f === "all" ? "Tất cả" : f === "post" ? "Posts" : "Comments"}
            </button>
          ))}
          <input
            type="text"
            value={searchText}
            onChange={(e) => { setSearchText(e.target.value); setPage(0); }}
            name="dataset_filter"
            aria-label="Lọc nội dung"
            placeholder="Lọc nội dung…"
            className="rounded-lg bg-light-surface dark:bg-dark-surface px-3 py-1.5 text-[13px] border border-light-outline-variant dark:border-dark-outline-variant"
          />
          <span className="text-[12px] font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant">
            {status === "ready" ? `${totalCount.toLocaleString("vi-VN")} bản ghi` : ""}
          </span>
        </div>

        <div className="flex items-center gap-2 text-[13px]">
          <span className="text-light-on-surface-variant dark:text-dark-on-surface-variant">Chế độ text:</span>
          {(["clean", "basic"] as const).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setViewMode(m)}
              className={
                viewMode === m
                  ? "px-3 py-1 rounded-lg bg-light-secondary dark:bg-dark-secondary text-light-on-secondary dark:text-dark-on-secondary font-mono text-[12px]"
                  : "px-3 py-1 rounded-lg bg-light-surface-container dark:bg-dark-surface-container font-mono text-[12px]"
              }
            >
              text_{m}
            </button>
          ))}
        </div>
      </div>

      <div className="flex flex-wrap items-end gap-3">
        <label className="flex flex-col gap-1 text-xs">
          <span className={muted}>Split</span>
          <select aria-label="Split" className={filterClass} value={split} onChange={e => { setSplit(e.target.value as typeof split); setPage(0); }}>
            <option value="all">Tất cả</option>
            <option value="train">train</option><option value="validation">validation</option>
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs">
          <span className={muted}>Topic / Role</span>
          <select aria-label="Topic / Role" className={filterClass} value={topicRole} onChange={e => { setTopicRole(e.target.value); setPage(0); }}>
            <option value="">Tất cả</option>
            {entityFilter !== "comment" && <optgroup label="Post Topic">{TOPICS.map(x => <option key={x} value={`topic:${x}`}>{x}</option>)}</optgroup>}
            {entityFilter !== "post" && <optgroup label="Comment Role">{ROLES.map(x => <option key={x} value={`role:${x}`}>{x}</option>)}</optgroup>}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs">
          <span className={muted}>Sentiment</span>
          <select aria-label="Sentiment" className={filterClass} value={sentiment} onChange={e => { setSentiment(e.target.value); setPage(0); }}>
            <option value="">Tất cả</option>
            {["positive", "neutral", "negative"].map(x => <option key={x} value={x}>{x}</option>)}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs">
          <span className={muted}>Spam</span>
          <select aria-label="Spam" className={filterClass} value={spam} onChange={e => { setSpam(e.target.value); setPage(0); }}>
            <option value="">Tất cả</option><option value="0">0</option><option value="1">1</option>
          </select>
        </label>
        {activeFilters && <button type="button" onClick={resetFilters} className="rounded-lg px-3 py-2 text-[13px] font-medium text-light-primary dark:text-dark-primary">Xóa bộ lọc</button>}
      </div>

      <div className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low border border-light-outline-variant/40 dark:border-dark-outline-variant/40 overflow-x-auto">
        <table className="w-full text-left text-[13px] border-collapse">
          <thead>
            <tr className="border-b border-light-outline-variant/60 dark:border-dark-outline-variant/60 text-light-on-surface-variant dark:text-dark-on-surface-variant">
              <th className="p-3.5 font-medium">ID</th>
              <th className="p-3.5 font-medium">Split</th>
              <th className="p-3.5 font-medium">Nội dung ({viewMode === "clean" ? "text_clean" : "text_basic"})</th>
              <th className="p-3.5 font-medium">Topic / Role</th>
              <th className="p-3.5 font-medium">Sentiment</th>
              <th className="p-3.5 font-medium">Spam</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 && <tr><td colSpan={6} className={`p-6 text-center ${muted}`}>{status === "loading" ? "Đang tải..." : status === "error" ? "Không tải được dữ liệu." : "Không có bản ghi phù hợp."}</td></tr>}
            {rows.map((r) => (
              <tr
                key={r.id}
                className="border-b border-light-outline-variant/30 dark:border-dark-outline-variant/30 last:border-0"
              >
                <td className="p-3.5 font-mono whitespace-nowrap">{r.id}</td>
                <td className="p-3.5 font-mono whitespace-nowrap">{r.split}</td>
                <td className="p-3.5 max-w-xl">{viewMode === "clean" ? r.textClean : r.textBasic}</td>
                <td className="p-3.5 font-mono">{r.labels.topicOrRole}</td>
                <td className="p-3.5 font-mono">{r.labels.sentiment}</td>
                <td className="p-3.5 font-mono">{r.labels.isSpam}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {status === "ready" && totalCount > 0 && <nav aria-label="Phân trang" className="flex flex-wrap items-center justify-between gap-3 text-[13px]">
        <span className={muted}>{page * PAGE_SIZE + 1}–{Math.min((page + 1) * PAGE_SIZE, totalCount)} / {totalCount.toLocaleString("vi-VN")}</span>
        <div className="flex items-center gap-3">
          <button type="button" disabled={page === 0} onClick={() => setPage(p => p - 1)} className={`${filterClass} disabled:opacity-40`}>Trước</button>
          <span>Trang {page + 1}/{pages}</span>
          <button type="button" disabled={page + 1 >= pages} onClick={() => setPage(p => p + 1)} className={`${filterClass} disabled:opacity-40`}>Sau</button>
        </div>
      </nav>}
    </div>
  );
}

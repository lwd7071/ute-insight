"use client";

import { useEffect, useState } from "react";
import { fetchPosts, type DataSource } from "../../lib/apiClient";
import { DATASET_OVERVIEW, SAMPLE_RECORDS, type SampleRecord } from "../../mocks/uteInsightMock";

export default function DatasetsPage() {
  const [entityFilter, setEntityFilter] = useState<"all" | "post" | "comment">("all");
  const [viewMode, setViewMode] = useState<"clean" | "basic">("clean");
  const [searchText, setSearchText] = useState("");
  const [records, setRecords] = useState<SampleRecord[]>(SAMPLE_RECORDS);
  const [totalCount, setTotalCount] = useState<number>(SAMPLE_RECORDS.length);
  const [dataSource, setDataSource] = useState<DataSource>("mock");

  useEffect(() => {
    let cancelled = false;
    async function load() {
      const res = await fetchPosts({ entity: entityFilter, q: searchText.trim(), limit: 60 });
      if (cancelled) return;
      if (res.ok && res.data && res.data.items.length > 0) {
        setDataSource(res.source);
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
      } else if (res.ok && res.data && res.data.total === 0) {
        setDataSource(res.source);
        setTotalCount(0);
        setRecords([]);
      } else {
        setDataSource("mock");
        setTotalCount(SAMPLE_RECORDS.length);
        setRecords(SAMPLE_RECORDS);
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [entityFilter, searchText]);

  const rows = records.filter((r) => entityFilter === "all" || r.entity === entityFilter);

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <h1 className="font-headline text-[28px] font-bold">Mẫu dữ liệu lưu trữ</h1>
        <p className="text-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
          {dataSource === "mock" ? "Mẫu minh họa" : "Train + Validation"} · Dữ liệu đã ẩn danh · Test khóa
        </p>
        <details className="text-sm">
          <summary className="w-fit cursor-pointer">Nguồn dữ liệu</summary>
          <p className="break-all font-mono text-xs" translate="no">{DATASET_OVERVIEW.datasetVersion} · {dataSource}</p>
        </details>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {(["all", "post", "comment"] as const).map((f) => (
            <button
              key={f}
              type="button"
              aria-pressed={entityFilter === f}
              onClick={() => setEntityFilter(f)}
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
            onChange={(e) => setSearchText(e.target.value)}
            name="dataset_filter"
            aria-label="Lọc nội dung"
            placeholder="Lọc nội dung…"
            className="rounded-lg bg-light-surface dark:bg-dark-surface px-3 py-1.5 text-[13px] border border-light-outline-variant dark:border-dark-outline-variant"
          />
          <span className="text-[12px] font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Hiển thị {rows.length} / {totalCount} bản ghi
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
    </div>
  );
}

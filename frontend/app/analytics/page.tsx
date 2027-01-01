"use client";

import { DonutChart } from "../../charts/SvgCharts";
import { datasetLabel } from "../../components/V5ModelComparison";
import { type SearchStats, useSearchStats } from "../../lib/searchStats";

const number = new Intl.NumberFormat("vi-VN");

function distribution(counts: Record<string, number>) {
  const entries = Object.entries(counts).sort(([a, first], [b, second]) => second - first || a.localeCompare(b));
  const total = entries.reduce((sum, [, count]) => sum + count, 0);
  const slices = entries.map(([label, count]) => ({ label, count, pct: Number((total ? count * 100 / total : 0).toFixed(1)) }));
  return { total, slices };
}

function allocation(data: SearchStats) {
  return [
    ...(data.raw_counts ? [{ label: "Tổng nguồn", counts: data.raw_counts, subtotal: true }] : []),
    { label: "Có thể tìm kiếm", counts: data.visible_counts, subtotal: true },
    { label: "Train", counts: { post: data.splits.post.train, comment: data.splits.comment.train } },
    { label: "Validation", counts: { post: data.splits.post.validation, comment: data.splits.comment.validation } },
    { label: "Test khóa", counts: { post: data.splits.post.test, comment: data.splits.comment.test } },
    ...(data.outside_counts ? [{ label: "Ngoài tập đã chốt", counts: data.outside_counts }] : []),
  ];
}

export default function AnalyticsPage() {
  const { data, status } = useSearchStats();
  return (
    <div className="flex min-w-0 flex-col gap-5">
      <header>
        <h1 className="font-headline text-[28px] font-bold">Phân tích dữ liệu</h1>
        {data && <p className="break-words text-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">{datasetLabel(data.corpus_version)} · Test khóa</p>}
      </header>
      {!data ? <p role="status" className="text-sm">{status === "loading" ? "Đang tải thống kê…" : "Không tải được thống kê. Hãy tải lại trang."}</p> : <>
        <div className="grid min-w-0 grid-cols-1 gap-4 xl:grid-cols-2">
          {[
            { title: "Chủ đề bài viết", counts: data.label_counts.post.topic },
            { title: "Vai trò bình luận", counts: data.label_counts.comment.comment_role },
            { title: "Post Sentiment", counts: data.label_counts.post.sentiment },
            { title: "Comment Sentiment", counts: data.label_counts.comment.sentiment },
            { title: "Post Spam", counts: data.label_counts.post.is_spam },
            { title: "Comment Spam", counts: data.label_counts.comment.is_spam },
          ].map(({ title, counts }) => {
            const { total, slices } = distribution(counts);
            return total > 0 ? <DonutChart key={title} title={title} totalLabel="Train + Val" totalValue={total} slices={slices} /> :
              <section key={title} className="rounded-2xl bg-light-surface-container-low p-5 dark:bg-dark-surface-container-low">
                <h2 className="font-semibold">{title}</h2><p className="mt-1 text-sm">Chưa có nhãn.</p>
              </section>;
          })}
        </div>

        <section aria-labelledby="analytics-splits" className="min-w-0 rounded-2xl border border-light-outline-variant/40 bg-light-surface-container-low p-4 dark:border-dark-outline-variant/40 dark:bg-dark-surface-container-low">
          <h2 id="analytics-splits" className="font-headline text-lg font-semibold">Phân chia dữ liệu</h2>
          <table className="mt-2 w-full text-left text-sm">
            <thead><tr className="border-b border-light-outline-variant/60 dark:border-dark-outline-variant/60">
              {["Phạm vi", "Bài viết", "Bình luận"].map(label => <th key={label} scope="col" className="px-1 py-2 font-medium">{label}</th>)}
            </tr></thead>
            <tbody>
              {allocation(data).map(({ label, counts, subtotal }) => <tr key={label}>
                <th scope="row" className={`px-1 py-2 ${subtotal ? "font-semibold" : "font-normal"}`}>{label}</th>
                {([["post", counts.post], ["comment", counts.comment]] as const).map(([entity, count]) =>
                  <td key={entity} className={`px-1 py-2 tabular-nums ${subtotal ? "font-semibold" : ""}`}>{count == null ? "Chưa rõ" : number.format(count)}</td>
                )}
              </tr>)}
            </tbody>
          </table>
          <details className="mt-2 text-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
            <summary className="w-fit cursor-pointer">Nguồn dữ liệu</summary>
            <p className="break-all font-mono text-xs" translate="no">{data.corpus_version}</p>
            <p>{number.format(data.visible_groups)} nhóm trong Train và Validation · {number.format(data.group_overlap)} nhóm trùng giữa các tập.</p>
          </details>
        </section>
      </>}
    </div>
  );
}

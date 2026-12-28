import Link from "next/link";
import { loadLocalOverview } from "../lib/localData";
import { DATASET_OVERVIEW, MODEL_MATRIX, TASK_LIST } from "../mocks/uteInsightMock";

export const dynamic = "force-dynamic";

export default function OverviewPage() {
  const local = loadLocalOverview();
  const overview = local.available
    ? {
        postsTotal: local.posts_total,
        commentsTotal: local.comments_total,
        splitGroups: local.split_groups,
        splits: local.splits,
      }
    : DATASET_OVERVIEW;

  const matrix = MODEL_MATRIX.map((m) => {
    const realRuns = local.best_runs[m.id];
    if (!realRuns) return m;
    const merged: Record<string, number | null> = { ...m.metrics };
    for (const t of TASK_LIST) {
      if (realRuns[t.id]) merged[t.id] = realRuns[t.id].macro_f1;
    }
    return { ...m, status: "completed_val" as const, metrics: merged };
  });

  const completedPairs = matrix.reduce(
    (sum, m) => sum + Object.values(m.metrics).filter((v) => v !== null).length,
    0,
  );

  return (
    <div className="flex flex-col gap-6">
      <section className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div className="flex flex-col gap-1">
          <span className="inline-flex w-fit items-center gap-1.5 px-2.5 py-1 rounded-full bg-light-secondary-container dark:bg-dark-secondary-container text-light-on-secondary-container dark:text-dark-on-secondary-container text-[12px] font-medium">
            <span className="material-symbols-outlined text-[15px]">school</span>
            HCMUTE Student Community ML System
          </span>
          <h1 className="font-headline text-[28px] md:text-[32px] font-bold tracking-tight">
            UTE Insight — Overview
          </h1>
          <p className="text-light-on-surface-variant dark:text-dark-on-surface-variant text-[15px] max-w-2xl">
            Hệ thống truy hồi và phân loại đa nhiệm vụ, đa mô hình (6 thuật toán × 6 nhiệm vụ = 36 cặp model-task) trên cộng đồng sinh viên HCMUTE.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Link
            href="/search"
            className="px-4 py-2.5 rounded-xl bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary font-medium text-[14px] inline-flex items-center gap-2 hover:opacity-95 transition-opacity"
          >
            <span className="material-symbols-outlined text-[18px]">search</span>
            Mở Smart Search
          </Link>
          <Link
            href="/playground"
            className="px-4 py-2.5 rounded-xl bg-light-surface-container dark:bg-dark-surface-container text-light-on-surface dark:text-dark-on-surface font-medium text-[14px] inline-flex items-center gap-2 hover:bg-light-surface-container-high dark:hover:bg-dark-surface-container-high transition-colors"
          >
            <span className="material-symbols-outlined text-[18px]">science</span>
            Playground
          </Link>
        </div>
      </section>

      {/* KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          {
            label: "Bài viết (Posts)",
            value: overview.postsTotal.toLocaleString("vi-VN"),
            sub: `Train ${overview.splits.post.train} · Val ${overview.splits.post.validation} · Test ${overview.splits.post.test}`,
            icon: "article",
          },
          {
            label: "Bình luận (Comments)",
            value: overview.commentsTotal.toLocaleString("vi-VN"),
            sub: `Train ${overview.splits.comment.train} · Val ${overview.splits.comment.validation} · Test ${overview.splits.comment.test}`,
            icon: "forum",
          },
          {
            label: "Nhóm chia tập (Groups)",
            value: overview.splitGroups.toLocaleString("vi-VN"),
            sub: "0 overlap · 31 accepted duplicates",
            icon: "hub",
          },
          {
            label: "Cặp Model-Task (Val)",
            value: `${completedPairs} / 36`,
            sub: local.available ? "Đọc trực tiếp từ artifacts/models" : "Mock · Test locked (G2)",
            icon: "model_training",
          },
        ].map((kpi) => (
          <div
            key={kpi.label}
            className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 flex flex-col gap-2 border border-light-outline-variant/40 dark:border-dark-outline-variant/40"
          >
            <div className="flex items-center justify-between text-light-on-surface-variant dark:text-dark-on-surface-variant">
              <span className="text-[13px] font-medium">{kpi.label}</span>
              <span className="material-symbols-outlined text-[20px] text-light-primary dark:text-dark-primary">
                {kpi.icon}
              </span>
            </div>
            <div className="font-headline text-[26px] font-bold">{kpi.value}</div>
            <div className="text-[12px] font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant">
              {kpi.sub}
            </div>
          </div>
        ))}
      </section>

      {/* Quick Matrix Preview */}
      <section className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="font-headline text-[18px] font-semibold">Tiến độ 6 họ thuật toán × 6 nhiệm vụ</h2>
            <p className="text-[13px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
              Hiển thị Validation Macro F1 thực của Owner C; các ô chưa có artifact ghi rõ trạng thái <code className="font-mono">planned</code>.
            </p>
          </div>
          <Link
            href="/models"
            className="text-[13px] font-medium text-light-primary dark:text-dark-primary hover:underline"
          >
            Xem Model Lab →
          </Link>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-[13px] border-collapse">
            <thead>
              <tr className="border-b border-light-outline-variant/60 dark:border-dark-outline-variant/60 text-light-on-surface-variant dark:text-dark-on-surface-variant">
                <th className="py-2.5 pr-4 font-medium">Model (Owner)</th>
                {TASK_LIST.map((t) => (
                  <th key={t.id} className="py-2.5 px-3 font-medium">
                    {t.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {matrix.map((m) => (
                <tr
                  key={m.id}
                  className="border-b border-light-outline-variant/30 dark:border-dark-outline-variant/30 last:border-0"
                >
                  <td className="py-2.5 pr-4 font-medium">
                    <Link href={`/models/${m.id}`} className="hover:text-light-primary dark:hover:text-dark-primary">
                      {m.name} <span className="font-mono text-[11px] opacity-70">({m.owner})</span>
                    </Link>
                  </td>
                  {TASK_LIST.map((t) => {
                    const val = m.metrics[t.id];
                    return (
                      <td key={t.id} className="py-2.5 px-3 font-mono">
                        {val !== null ? (
                          <span className="px-2 py-0.5 rounded-md bg-light-tertiary-container dark:bg-dark-tertiary-container text-light-on-tertiary-container dark:text-dark-on-tertiary-container">
                            {val.toFixed(4)}
                          </span>
                        ) : (
                          <span className="text-light-on-surface-variant/60 dark:text-dark-on-surface-variant/60 text-[12px]">
                            planned
                          </span>
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

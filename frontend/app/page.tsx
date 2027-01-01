import Link from "next/link";
import { loadLocalOverview } from "../lib/localData";
import { DATASET_OVERVIEW } from "../mocks/uteInsightMock";
import { LatestModelMatrix, LiveCoverage } from "../components/LatestModelMatrix";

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
            label: "Bài viết (kho tìm kiếm)",
            value: overview.postsTotal.toLocaleString("vi-VN"),
            sub: `Train ${overview.splits.post.train} · Val ${overview.splits.post.validation} · Test ${overview.splits.post.test}`,
            icon: "article",
          },
          {
            label: "Bình luận (kho tìm kiếm)",
            value: overview.commentsTotal.toLocaleString("vi-VN"),
            sub: `Train ${overview.splits.comment.train} · Val ${overview.splits.comment.validation} · Test ${overview.splits.comment.test}`,
            icon: "forum",
          },
          {
            label: "Nhóm chia tập (kho tìm kiếm)",
            value: overview.splitGroups.toLocaleString("vi-VN"),
            sub: "0 overlap · 31 accepted duplicates",
            icon: "hub",
          },
          {
            label: "Cặp Model-Task (Val)",
            value: <LiveCoverage />,
            sub: "Registry trực tiếp · Test khóa",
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

      <LatestModelMatrix />
    </div>
  );
}

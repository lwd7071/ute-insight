import { loadLocalOverview } from "../../lib/localData";
import { COMMENT_ROLE_DISTRIBUTION, TOPIC_DISTRIBUTION } from "../../mocks/uteInsightMock";

export const dynamic = "force-dynamic";

export default function AnalyticsPage() {
  const local = loadLocalOverview();
  const topics = local.available ? local.topic_distribution : TOPIC_DISTRIBUTION;
  const roles = local.available ? local.comment_role_distribution : COMMENT_ROLE_DISTRIBUTION;
  const postsTotal = local.available ? local.posts_total : 953;
  const commentsTotal = local.available ? local.comments_total : 3234;
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <span className="text-[12px] font-mono text-light-tertiary dark:text-dark-tertiary">
          Snapshot csv-77e7dc2e929b · label_source: gold
        </span>
        <h1 className="font-headline text-[28px] font-bold">Community Analytics</h1>
        <p className="text-[14px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
          Thống kê phân bố chủ đề bài viết (953 posts) và vai trò bình luận (3.234 comments) theo báo cáo kiểm định thực tế.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-4">
          <h2 className="font-headline text-[18px] font-semibold">Phân bố Post Topic (n = {postsTotal.toLocaleString("vi-VN")})</h2>
          <div className="flex flex-col gap-3">
            {topics.map((row) => (
              <div key={row.label} className="flex flex-col gap-1">
                <div className="flex justify-between text-[13px]">
                  <span className="font-mono">{row.label}</span>
                  <span className="font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    {row.count} ({row.pct}%)
                  </span>
                </div>
                <div className="h-2.5 rounded-full bg-light-surface-container-high dark:bg-dark-surface-container-high overflow-hidden">
                  <div
                    className="h-full rounded-full bg-light-primary dark:bg-dark-primary"
                    style={{ width: `${row.pct}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-4">
          <h2 className="font-headline text-[18px] font-semibold">Phân bố Comment Role (n = {commentsTotal.toLocaleString("vi-VN")})</h2>
          <div className="flex flex-col gap-3">
            {roles.map((row) => (
              <div key={row.label} className="flex flex-col gap-1">
                <div className="flex justify-between text-[13px]">
                  <span className="font-mono">{row.label}</span>
                  <span className="font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    {row.count} ({row.pct}%)
                  </span>
                </div>
                <div className="h-2.5 rounded-full bg-light-surface-container-high dark:bg-dark-surface-container-high overflow-hidden">
                  <div
                    className="h-full rounded-full bg-light-tertiary dark:bg-dark-tertiary"
                    style={{ width: `${row.pct}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}

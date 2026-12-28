import { DonutChart, GroupedBarChart } from "../../charts/SvgCharts";
import { loadLocalOverview } from "../../lib/localData";
import { COMMENT_ROLE_DISTRIBUTION, DATASET_OVERVIEW, TOPIC_DISTRIBUTION } from "../../mocks/uteInsightMock";

export const dynamic = "force-dynamic";

export default function AnalyticsPage() {
  const local = loadLocalOverview();
  const topics = local.available ? local.topic_distribution : TOPIC_DISTRIBUTION;
  const roles = local.available ? local.comment_role_distribution : COMMENT_ROLE_DISTRIBUTION;
  const postsTotal = local.available ? local.posts_total : DATASET_OVERVIEW.postsTotal;
  const commentsTotal = local.available ? local.comments_total : DATASET_OVERVIEW.commentsTotal;
  const splits = local.available ? local.splits : DATASET_OVERVIEW.splits;

  const splitChartItems = [
    {
      label: "Posts (n=953)",
      series: [
        { name: "Train", value: splits.post.train, color: "#014AE5" },
        { name: "Validation", value: splits.post.validation, color: "#006948" },
        { name: "Test (Locked)", value: splits.post.test, color: "#4E4FB7" },
      ],
    },
    {
      label: "Comments (n=3.234)",
      series: [
        { name: "Train", value: splits.comment.train, color: "#014AE5" },
        { name: "Validation", value: splits.comment.validation, color: "#006948" },
        { name: "Test (Locked)", value: splits.comment.test, color: "#4E4FB7" },
      ],
    },
  ];

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <span className="text-[12px] font-mono text-light-tertiary dark:text-dark-tertiary">
          Snapshot csv-77e7dc2e929b · label_source: gold · {local.available ? "source: local-data" : "source: mock"}
        </span>
        <h1 className="font-headline text-[28px] font-bold">Community Analytics</h1>
        <p className="text-[14px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
          Biểu đồ phân bố chủ đề bài viết ({postsTotal.toLocaleString("vi-VN")} posts), vai trò bình luận ({commentsTotal.toLocaleString("vi-VN")} comments) và tỷ lệ chia tập 70/15/15 theo nhóm.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <DonutChart
          title="Phân bố Post Topic"
          totalLabel="Posts"
          totalValue={postsTotal}
          slices={topics}
        />
        <DonutChart
          title="Phân bố Comment Role"
          totalLabel="Comments"
          totalValue={commentsTotal}
          slices={roles}
        />
      </div>

      <GroupedBarChart
        title="Phân bố chia tập theo nhóm (Group-Aware Split 70/15/15)"
        subtitle="934 split_group_id · 0 overlap giữa Train / Validation / Test"
        items={splitChartItems}
        maxValue={2500}
        valueMode="integer"
      />
    </div>
  );
}

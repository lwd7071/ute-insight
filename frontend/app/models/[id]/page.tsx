import Link from "next/link";
import { GroupedBarChart } from "../../../charts/SvgCharts";
import { loadLocalOverview } from "../../../lib/localData";
import { MODEL_MATRIX, TASK_LIST } from "../../../mocks/uteInsightMock";

export const dynamic = "force-dynamic";

export default async function ModelDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const local = loadLocalOverview();
  const baseModel = MODEL_MATRIX.find((m) => m.id === id) ?? MODEL_MATRIX[0];
  const realRuns = local.best_runs[baseModel.id] ?? {};
  const hasRealRuns = Object.keys(realRuns).length > 0;

  const model = {
    ...baseModel,
    status: hasRealRuns ? ("completed_val" as const) : baseModel.status,
    metrics: Object.fromEntries(
      TASK_LIST.map((t) => [t.id, realRuns[t.id]?.macro_f1 ?? baseModel.metrics[t.id] ?? null]),
    ),
  };

  const chartItems = TASK_LIST.map((t) => ({
    label: t.id.replace("comment_", "c_").replace("post_", "p_"),
    series: [
      {
        name: "Macro F1",
        value: realRuns[t.id]?.macro_f1 ?? model.metrics[t.id] ?? 0,
        color: "#014AE5",
      },
      {
        name: "Accuracy",
        value: realRuns[t.id]?.accuracy ?? 0,
        color: "#006948",
      },
    ],
  }));

  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div className="flex flex-col gap-1">
          <Link
            href="/models"
            className="text-[13px] text-light-primary dark:text-dark-primary hover:underline"
          >
            ← Quay lại Model Lab (so sánh &amp; khoảng cách KNN)
          </Link>
          <h1 className="font-headline text-[28px] font-bold">
            {model.name} <span className="text-[16px] font-mono opacity-70">({model.id})</span>
          </h1>
          <p className="text-[14px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Estimator: <code className="font-mono">{model.estimator}</code> · Owner: <strong>{model.owner}</strong> · Score: <code className="font-mono">{model.scoreType}</code>
          </p>
        </div>
        <span className="px-3 py-1 rounded-full font-mono text-[12px] bg-light-tertiary-container dark:bg-dark-tertiary-container text-light-on-tertiary-container dark:text-dark-on-tertiary-container">
          {model.status === "completed_val" ? "Validation Completed" : "Planned"}
        </span>
      </div>

      {hasRealRuns && (
        <GroupedBarChart
          title={`${model.name}: Validation Macro F1 & Accuracy trên 6 nhiệm vụ`}
          subtitle="Đọc trực tiếp từ artifacts/models"
          items={chartItems}
        />
      )}

      <section className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40">
        <h2 className="font-headline text-[18px] font-semibold mb-4">Chi tiết 6 nhiệm vụ (Validation)</h2>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {TASK_LIST.map((t) => {
            const run = realRuns[t.id];
            const val = model.metrics[t.id];
            return (
              <div
                key={t.id}
                className="rounded-xl bg-light-surface dark:bg-dark-surface p-4 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-2"
              >
                <div className="flex items-center justify-between">
                  <span className="font-headline text-[15px] font-semibold">{t.label}</span>
                  <span className="font-mono text-[14px] font-bold text-light-primary dark:text-dark-primary">
                    {val !== null ? `F1 ${val.toFixed(4)}` : "planned"}
                  </span>
                </div>
                {run ? (
                  <>
                    <div className="text-[12px] font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant">
                      Acc: {run.accuracy.toFixed(4)} · Weighted F1: {run.weighted_f1.toFixed(4)} · Fit: {run.fit_time_ms.toFixed(1)} ms
                    </div>
                    <div className="text-[11px] font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant">
                      feature: {run.feature_id}
                      {run.teencode_enabled ? " + teencode" : ""}
                      {run.context_required ? " + context" : ""} · run_id: {run.run_id.slice(0, 10)}...
                    </div>
                    {run.extra_stats?.top_importances && run.extra_stats.top_importances.length > 0 && (
                      <div className="text-[11px] font-mono pt-1">
                        Top features:{" "}
                        {run.extra_stats.top_importances
                          .slice(0, 4)
                          .map((f) => `${f.feature_name ?? f.feature_index} (${f.importance.toFixed(3)})`)
                          .join(", ")}
                      </div>
                    )}
                    <div className="text-[11px] font-mono break-all bg-light-surface-container-low dark:bg-dark-surface-container-low p-2 rounded-lg">
                      {JSON.stringify(run.hyperparameters)}
                    </div>
                  </>
                ) : (
                  <span className="text-[12px] font-mono opacity-70">
                    {t.entity} · {t.classes} classes · chờ artifact từ Owner {model.owner}
                  </span>
                )}
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}

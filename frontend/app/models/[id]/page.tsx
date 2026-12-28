import Link from "next/link";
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
  const model = {
    ...baseModel,
    status: Object.keys(realRuns).length > 0 ? ("completed_val" as const) : baseModel.status,
    metrics: Object.fromEntries(
      TASK_LIST.map((t) => [t.id, realRuns[t.id]?.macro_f1 ?? baseModel.metrics[t.id] ?? null]),
    ),
  };

  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div className="flex flex-col gap-1">
          <Link
            href="/models"
            className="text-[13px] text-light-primary dark:text-dark-primary hover:underline"
          >
            ← Quay lại Model Lab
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

      <section className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40">
        <h2 className="font-headline text-[18px] font-semibold mb-4">Validation Macro F1 theo 6 nhiệm vụ</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {TASK_LIST.map((t) => {
            const val = model.metrics[t.id];
            return (
              <div
                key={t.id}
                className="rounded-xl bg-light-surface dark:bg-dark-surface p-4 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-1"
              >
                <span className="text-[13px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  {t.label}
                </span>
                <span className="font-headline text-[24px] font-bold font-mono">
                  {val !== null ? val.toFixed(4) : "planned"}
                </span>
                <span className="text-[11px] font-mono opacity-70">
                  {t.entity} · {t.classes} classes
                </span>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}

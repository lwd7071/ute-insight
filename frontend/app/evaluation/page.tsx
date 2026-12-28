import { loadLocalOverview } from "../../lib/localData";
import { MODEL_MATRIX, TASK_LIST } from "../../mocks/uteInsightMock";

export const dynamic = "force-dynamic";

export default function EvaluationPage() {
  const local = loadLocalOverview();
  const dtRuns = local.best_runs.decision_tree ?? {};
  const rfRuns = local.best_runs.random_forest ?? {};
  const dtFallback = MODEL_MATRIX.find((m) => m.id === "decision_tree")!;
  const rfFallback = MODEL_MATRIX.find((m) => m.id === "random_forest")!;
  const dt = {
    ...dtFallback,
    metrics: Object.fromEntries(
      TASK_LIST.map((t) => [t.id, dtRuns[t.id]?.macro_f1 ?? dtFallback.metrics[t.id] ?? 0]),
    ),
  };
  const rf = {
    ...rfFallback,
    metrics: Object.fromEntries(
      TASK_LIST.map((t) => [t.id, rfRuns[t.id]?.macro_f1 ?? rfFallback.metrics[t.id] ?? 0]),
    ),
  };

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <span className="text-[12px] font-mono text-light-tertiary dark:text-dark-tertiary">
          Evaluation Reports · Split: Validation · Test locked until Gate G2
        </span>
        <h1 className="font-headline text-[28px] font-bold">Evaluation Reports</h1>
        <p className="text-[14px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
          Đối chiếu Validation Macro F1 của hai mô hình họ cây đã hoàn thành (Decision Tree vs Random Forest) và lưu ý học thuật về lớp hiếm.
        </p>
      </div>

      <div className="rounded-2xl bg-light-error-container/60 dark:bg-dark-error-container/40 text-light-on-error-container dark:text-dark-on-error-container p-4 text-[13px] flex items-start gap-2.5">
        <span className="material-symbols-outlined text-[20px] shrink-0">warning</span>
        <div>
          <strong>Cảnh báo học thuật:</strong> Nhiệm vụ <code className="font-mono">post_sentiment</code> chỉ có 8 mẫu <code className="font-mono">positive</code> trên toàn bộ dataset (Train: 5, Validation: 1, Test: 2). Không kết luận quá mức về Macro F1 của lớp này.
        </div>
      </div>

      <section className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 overflow-x-auto">
        <h2 className="font-headline text-[18px] font-semibold mb-4">Decision Tree vs Random Forest (Validation Macro F1)</h2>
        <table className="w-full text-left text-[13px] border-collapse">
          <thead>
            <tr className="border-b border-light-outline-variant/60 dark:border-dark-outline-variant/60 text-light-on-surface-variant dark:text-dark-on-surface-variant">
              <th className="py-2.5 pr-4 font-medium">Task</th>
              <th className="py-2.5 px-3 font-medium">Decision Tree</th>
              <th className="py-2.5 px-3 font-medium">Random Forest</th>
              <th className="py-2.5 px-3 font-medium">Chênh lệch (RF - DT)</th>
            </tr>
          </thead>
          <tbody>
            {TASK_LIST.map((t) => {
              const vDt = dt.metrics[t.id] ?? 0;
              const vRf = rf.metrics[t.id] ?? 0;
              const diff = vRf - vDt;
              return (
                <tr
                  key={t.id}
                  className="border-b border-light-outline-variant/30 dark:border-dark-outline-variant/30 last:border-0 font-mono"
                >
                  <td className="py-2.5 pr-4 font-sans font-medium">{t.label}</td>
                  <td className="py-2.5 px-3">{vDt.toFixed(4)}</td>
                  <td className="py-2.5 px-3">{vRf.toFixed(4)}</td>
                  <td
                    className={
                      diff >= 0
                        ? "py-2.5 px-3 text-light-tertiary dark:text-dark-tertiary"
                        : "py-2.5 px-3 text-light-error dark:text-dark-error"
                    }
                  >
                    {diff >= 0 ? `+${diff.toFixed(4)}` : diff.toFixed(4)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>
    </div>
  );
}

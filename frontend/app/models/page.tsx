import Link from "next/link";
import { loadLocalOverview } from "../../lib/localData";
import { MODEL_MATRIX, TASK_LIST } from "../../mocks/uteInsightMock";

export const dynamic = "force-dynamic";

export default function ModelLabPage() {
  const local = loadLocalOverview();
  const matrix = MODEL_MATRIX.map((m) => {
    const realRuns = local.best_runs[m.id];
    if (!realRuns) return m;
    const merged: Record<string, number | null> = { ...m.metrics };
    for (const t of TASK_LIST) {
      if (realRuns[t.id]) merged[t.id] = realRuns[t.id].macro_f1;
    }
    return { ...m, status: "completed_val" as const, metrics: merged };
  });
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <span className="text-[12px] font-mono text-light-tertiary dark:text-dark-tertiary">
          Model Lab · Split: Validation · Test locked (G2)
        </span>
        <h1 className="font-headline text-[28px] font-bold">Model Lab (6 × 6 Matrix)</h1>
        <p className="text-[14px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
          So sánh 6 họ mô hình trên 6 nhiệm vụ bằng cùng bộ chia nhóm. Chọn tên mô hình để xem chi tiết siêu tham số và thông số thực nghiệm.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {matrix.map((m) => (
          <Link
            key={m.id}
            href={`/models/${m.id}`}
            className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 hover:border-light-primary dark:hover:border-dark-primary transition-colors flex flex-col gap-3"
          >
            <div className="flex items-center justify-between">
              <h2 className="font-headline text-[18px] font-semibold">{m.name}</h2>
              <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-light-secondary-container dark:bg-dark-secondary-container text-light-on-secondary-container dark:text-dark-on-secondary-container">
                Owner {m.owner}
              </span>
            </div>
            <div className="text-[12px] font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant">
              {m.estimator} · {m.scoreType}
            </div>
            <div className="grid grid-cols-2 gap-1.5 text-[12px] font-mono">
              {TASK_LIST.map((t) => {
                const v = m.metrics[t.id];
                return (
                  <div
                    key={t.id}
                    className="flex justify-between px-2 py-1 rounded-lg bg-light-surface dark:bg-dark-surface"
                  >
                    <span className="truncate pr-1 opacity-80">{t.id.replace("comment_", "c_").replace("post_", "p_")}</span>
                    <span>{v !== null ? v.toFixed(3) : "—"}</span>
                  </div>
                );
              })}
            </div>
          </Link>
        ))}
      </div>
    </div>
  );
}

import { LatestModelMatrix } from "../../components/LatestModelMatrix";
import { V5ModelComparison } from "../../components/V5ModelComparison";
import { EvaluationInteractive } from "../../components/EvaluationInteractive";
import { listAllModelRuns, loadLocalOverview } from "../../lib/localData";

export const dynamic = "force-dynamic";

export default function EvaluationPage() {
  const local = loadLocalOverview();
  const allRuns = listAllModelRuns();
  return <div className="flex flex-col gap-6">
    <h1 className="font-headline text-[28px] font-bold">Đánh giá mô hình</h1>
    <LatestModelMatrix />
    <V5ModelComparison showCatalog={false} />
    <details className="rounded-xl border border-light-outline-variant/40 dark:border-dark-outline-variant/40 p-4">
      <summary className="cursor-pointer text-[14px] font-semibold">Đánh giá lưu trữ</summary>
      <EvaluationInteractive bestRuns={local.best_runs} allRuns={allRuns} />
    </details>
  </div>;
}

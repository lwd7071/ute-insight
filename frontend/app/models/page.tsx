import { V5ModelComparison } from "../../components/V5ModelComparison";
import { ModelLabInteractive } from "../../components/ModelLabInteractive";
import { loadLocalOverview } from "../../lib/localData";

export const dynamic = "force-dynamic";

export default function ModelLabPage() {
  const local = loadLocalOverview();
  return <div className="flex flex-col gap-6">
    <h1 className="font-headline text-[28px] font-bold">Model Lab</h1>
    <V5ModelComparison />
    <details className="rounded-xl border border-light-outline-variant/40 dark:border-dark-outline-variant/40 p-4">
      <summary className="cursor-pointer text-[14px] font-semibold">Mô hình lưu trữ</summary>
      <ModelLabInteractive bestRuns={local.best_runs} />
    </details>
  </div>;
}

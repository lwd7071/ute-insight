import { V5ModelComparison } from "../../components/V5ModelComparison";
import { ModelLabInteractive } from "../../components/ModelLabInteractive";
import { loadLocalOverview } from "../../lib/localData";

export const dynamic = "force-dynamic";

export default function ModelLabPage() {
  const local = loadLocalOverview();
  return <div className="flex flex-col gap-6">
    <V5ModelComparison />
    <details className="rounded-xl border border-light-outline-variant/40 dark:border-dark-outline-variant/40 p-4">
      <summary className="cursor-pointer text-[14px] font-semibold">Bản legacy (snapshot cũ; không so sánh với V5)</summary>
      <ModelLabInteractive bestRuns={local.best_runs} />
    </details>
  </div>;
}

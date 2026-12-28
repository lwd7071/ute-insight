import { ModelLabInteractive } from "../../components/ModelLabInteractive";
import { loadLocalOverview } from "../../lib/localData";

export const dynamic = "force-dynamic";

export default function ModelLabPage() {
  const local = loadLocalOverview();
  return <ModelLabInteractive bestRuns={local.best_runs} />;
}

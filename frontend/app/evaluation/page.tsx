import { EvaluationInteractive } from "../../components/EvaluationInteractive";
import { listAllModelRuns, loadLocalOverview } from "../../lib/localData";

export const dynamic = "force-dynamic";

export default function EvaluationPage() {
  const local = loadLocalOverview();
  const allRuns = listAllModelRuns();
  return <EvaluationInteractive bestRuns={local.best_runs} allRuns={allRuns} />;
}

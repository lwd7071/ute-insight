import { LatestModelMatrix } from "../../components/LatestModelMatrix";
import { V5ModelComparison } from "../../components/V5ModelComparison";
import { ValidationDetails } from "../../components/ValidationDetails";

export default function EvaluationPage() {
  return <div className="flex flex-col gap-6">
    <h1 className="font-headline text-[28px] font-bold">Evaluation</h1>
    <LatestModelMatrix />
    <V5ModelComparison showCatalog={false} />
    <ValidationDetails />
  </div>;
}

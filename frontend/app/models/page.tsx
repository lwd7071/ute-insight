import { V5ModelComparison } from "../../components/V5ModelComparison";
import Link from "next/link";
import { MODEL_MATRIX } from "../../mocks/uteInsightMock";

export default function ModelLabPage() {
  return <div className="flex flex-col gap-6">
    <h1 className="font-headline text-[28px] font-bold">Model Lab</h1>
    <div className="flex flex-wrap gap-2">{MODEL_MATRIX.map(m => <Link key={m.id} href={`/models/${m.id}`} className="rounded-lg bg-light-surface-container px-3 py-2 text-sm font-medium dark:bg-dark-surface-container hover:underline">{m.name}</Link>)}</div>
    <Link href="/evaluation?view=compare" className="w-fit rounded-lg px-3 py-2 text-sm font-semibold bg-light-surface-container dark:bg-dark-surface-container hover:underline">Đối chiếu thư viện và tự cài đặt →</Link>
    <V5ModelComparison />
  </div>;
}

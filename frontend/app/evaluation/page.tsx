"use client";

import { useEffect, useState } from "react";
import { LatestModelMatrix } from "../../components/LatestModelMatrix";
import { V5ModelComparison } from "../../components/V5ModelComparison";
import { ValidationDetails } from "../../components/ValidationDetails";
import { ManualComparison, type ComparisonView } from "../../components/ManualComparison";

const views = [
  ["retained", "Đã tối ưu"],
  ["library", "Gọi thư viện"],
  ["manual", "Tự cài đặt"],
  ["compare", "Đối chiếu"],
] as const;

export default function EvaluationPage() {
  const [view, setView] = useState<ComparisonView | "retained">("retained");
  useEffect(() => {
    const value = new URLSearchParams(window.location.search).get("view");
    if (value === "manual" || value === "library" || value === "compare") setView(value);
  }, []);
  return <div className="flex flex-col gap-6">
    <h1 className="font-headline text-[28px] font-bold">Evaluation</h1>
    <div className="flex flex-wrap gap-2 p-1 rounded-xl w-fit bg-light-surface-container dark:bg-dark-surface-container" role="group" aria-label="Cách cài đặt mô hình">
      {views.map(([id, name]) => <button key={id} type="button" aria-pressed={view === id} onClick={() => setView(id)} className={`px-4 py-2.5 text-sm font-medium rounded-lg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary dark:focus-visible:outline-dark-primary ${view === id ? "bg-light-primary text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary" : ""}`}>{name}</button>)}
    </div>
    {view === "retained" ? <>
      <LatestModelMatrix />
      <V5ModelComparison showCatalog={false} />
      <ValidationDetails />
    </> : <ManualComparison key="paired" view={view}/>}
  </div>;
}

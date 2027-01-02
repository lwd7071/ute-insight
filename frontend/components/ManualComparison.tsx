"use client";

import { useEffect, useState } from "react";
import { MODEL_MATRIX, TASK_LIST } from "../mocks/uteInsightMock";
import { fetchManualComparison, type ComparisonRow, type ManualComparisonResponse, type ComparisonImplementation } from "../lib/apiClient";
import { percent } from "./V5ModelComparison";

export type ComparisonView = ComparisonImplementation | "compare";
const metrics = [
  ["macro_f1", "Macro F1"], ["accuracy", "Accuracy"],
  ["precision_macro", "Macro Precision"], ["recall_macro", "Macro Recall"],
] as const;
type Metric = (typeof metrics)[number][0];
const surface = "rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40";
const border = "border-b border-light-outline-variant/40 dark:border-dark-outline-variant/40";
const select = "rounded-lg p-2.5 text-sm bg-light-surface dark:bg-dark-surface border border-light-outline-variant/50 dark:border-dark-outline-variant/50 min-w-0";
const focus = "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary dark:focus-visible:outline-dark-primary";
const modelName = (id: string) => MODEL_MATRIX.find(m => m.id === id)?.name ?? id;
const taskName = (id: string) => TASK_LIST.find(t => t.id === id)?.label ?? id;
const implementationName = (value: ComparisonImplementation) => value === "manual" ? "Tự cài đặt" : "Gọi thư viện";
const seconds = (v?: number) => v == null ? "-" : v.toFixed(3) + " s";
const delta = (a?: number, b?: number) => a == null || b == null ? "-" : ((a-b)*100 >= 0 ? "+" : "") + ((a-b)*100).toFixed(2);

export function ManualComparison({ view }: {view: ComparisonView}) {
  const [data, setData] = useState<ManualComparisonResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const [metric, setMetric] = useState<Metric>("macro_f1");
  const [task, setTask] = useState<string>("post_topic");
  const [model, setModel] = useState("naive_bayes");

  useEffect(() => {
    let live = true;
    setLoading(true);
    void fetchManualComparison().then(response => {
      if (!live) return;
      setData(response.data);
      setError(!response.ok);
      setLoading(false);
    });
    return () => {live = false;};
  }, [refresh]);

  const rows = data?.status === "ready" ? data.rows : [];
  const find = (m: string, t: string, implementation: ComparisonImplementation) =>
    rows.find(row => row.model === m && row.task === t && row.implementation === implementation);
  const implementations: ComparisonImplementation[] = view === "compare" ? ["library", "manual"] : [view];
  return <div className="flex flex-col gap-5">
    <section className={surface + " flex flex-col gap-4"}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="font-headline text-xl font-semibold">{view === "compare" ? "Đối chiếu cài đặt" : implementationName(view)}</h2>
          <p className="text-[13px] opacity-75">V6 · Validation · Cùng đặc trưng và cấu hình đối chứng · Test khóa</p>
        </div>
        <button type="button" className={"min-h-9 rounded-lg px-3 text-sm bg-light-surface-container dark:bg-dark-surface-container " + focus} disabled={loading} onClick={() => setRefresh(x => x + 1)}>Làm mới</button>
      </div>
      <p className="text-sm">Thực nghiệm riêng trên dữ liệu thật, không thay thế bộ mô hình đã tối ưu đang dùng trong Playground và Smart Search.</p>
      <div role="status" className="text-[13px] font-medium">
        {loading ? "Đang tải kết quả…" : error ? "Không tải được kết quả đối chứng." : rows.length === 72 ? "Đủ 36 cặp cho mỗi cách cài đặt." : "Chưa có kết quả đối chứng đầy đủ."}
      </div>
      {rows.length > 0 && <>
        {data?.protocol_summary && <details className="text-xs">
          <summary className="cursor-pointer font-medium">Quy trình đối chứng</summary>
          <p className="mt-2 max-w-3xl break-words">{data.protocol_summary}</p>
          {data.protocol_feature && <p className="mt-1 max-w-3xl break-words">{data.protocol_feature}</p>}
        </details>}
        <div className="flex flex-wrap gap-1 rounded-xl p-1 bg-light-surface-container dark:bg-dark-surface-container w-fit" role="group" aria-label="Chỉ số đối chứng">
          {metrics.map(([key, label]) => <button key={key} type="button" aria-pressed={key === metric} onClick={() => setMetric(key)} className={`rounded-lg px-3 py-2 text-sm font-medium ${focus} ${key === metric ? "bg-light-primary text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary" : ""}`}>{label}</button>)}
        </div>
        {view === "compare" ?
          <div role="region" aria-label="Đối chiếu thư viện và thủ công" tabIndex={0} className={"overflow-x-auto " + focus}>
            <table aria-label="Đối chiếu 36 cặp" className="w-full min-w-[820px] text-left text-sm">
              <thead><tr className={border}><th className="p-2">Mô hình</th>{TASK_LIST.map(t => <th key={t.id} className="p-2 font-medium">{t.label}</th>)}</tr></thead>
              <tbody>{MODEL_MATRIX.map(m => <tr key={m.id} className={border}>
                <th scope="row" className="p-2 font-medium">{m.name}</th>
                {TASK_LIST.map(t => {
                  const library = find(m.id, t.id, "library")?.[metric], manual = find(m.id, t.id, "manual")?.[metric];
                  return <td key={t.id} className="p-2 tabular-nums">
                    <div className="text-xs opacity-75">TV: {percent(library)}</div>
                    <div className="font-semibold">TC: {percent(manual)}</div>
                    <div className="text-xs">Δ {delta(manual, library)} đpt</div>
                  </td>;
                })}
              </tr>)}</tbody>
            </table>
          </div> :
          <div role="region" tabIndex={0} className={"overflow-x-auto " + focus} aria-label={"Bảng " + implementationName(view)}>
            <table className="w-full min-w-[770px] text-left text-sm" aria-label={implementationName(view) + " " + metrics.find(([key]) => key === metric)?.[1]}>
              <thead><tr className={border}><th scope="col" className="p-2">Mô hình</th>{TASK_LIST.map(t => <th key={t.id} scope="col" className="p-2 font-medium">{t.label}</th>)}</tr></thead>
              <tbody>{MODEL_MATRIX.map(m => <tr key={m.id} className={border}><th className="p-2 font-medium" scope="row">{m.name}</th>
                {TASK_LIST.map(t => <td key={t.id} className="p-2 font-mono tabular-nums">{percent(find(m.id, t.id, view)?.[metric])}</td>)}</tr>)}</tbody>
            </table>
          </div>}
        {view === "compare" && <p className="text-xs opacity-75">TV: thư viện. TC: thủ công. Δ = TC − TV (điểm phần trăm).</p>}
      </>}
    </section>
    {rows.length > 0 && <section className={surface + " flex flex-col gap-4"}>
      <h2 className="font-headline text-xl font-semibold">Chi tiết theo nhiệm vụ</h2>
      <div className="flex flex-wrap gap-3">
        <label className="flex flex-col gap-1 text-xs">Nhiệm vụ<select className={select + " " + focus} value={task} onChange={e => setTask(e.target.value)}>{TASK_LIST.map(t => <option key={t.id} value={t.id}>{t.label}</option>)}</select></label>
        <label className="flex flex-col gap-1 text-xs">Mô hình<select className={select + " " + focus} value={model} onChange={e => setModel(e.target.value)}>{MODEL_MATRIX.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}</select></label>
      </div>
      <div role="region" aria-label="Chi tiết thuật toán" tabIndex={0} className={"overflow-x-auto " + focus}>
        <table className="w-full min-w-[740px] text-left text-sm">
          <thead><tr className={border}>{["Thuật toán", ...(view === "compare" ? ["Cài đặt"] : []), "Macro F1", "Accuracy", "Macro Precision", "Macro Recall", "Fit", "Predict"].map(label => <th className="p-2" scope="col" key={label}>{label}</th>)}</tr></thead>
          <tbody>{MODEL_MATRIX.flatMap(m => implementations.map(i => {
            const row = find(m.id, task, i);
            return <tr key={m.id + i} className={border}><th scope="row" className="p-2 font-medium">{m.name}</th>{view === "compare" && <td className="p-2">{implementationName(i)}</td>}
              {metrics.map(([key]) => <td key={key} className="p-2 tabular-nums">{percent(row?.[key])}</td>)}
              <td className="p-2 tabular-nums">{seconds(row?.fit_seconds)}</td><td className="p-2 tabular-nums">{seconds(row?.predict_seconds)}</td>
            </tr>;
          }))}</tbody>
        </table>
      </div>
      <p className="text-xs opacity-75">Thời gian tính bằng giây, riêng bước huấn luyện và dự đoán.</p>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {implementations.map(i => {
          const row = find(model, task, i);
          return row && <RowDetails key={i} row={row}/>;
        })}
      </div>
    </section>}
  </div>;
}

function RowDetails({row}: {row: ComparisonRow}) {
  return <article className="min-w-0 rounded-xl border border-light-outline-variant/40 dark:border-dark-outline-variant/40 bg-light-surface dark:bg-dark-surface p-4 flex flex-col gap-3">
    <h3 className="font-semibold">{modelName(row.model)} · {implementationName(row.implementation)}</h3>
    <p className="text-xs opacity-75">{taskName(row.task)} · Train: {row.train_count.toLocaleString("vi-VN")} · Validation: {row.validation_count.toLocaleString("vi-VN")}{row.feature_count != null && ` · ${row.feature_count.toLocaleString("vi-VN")} đặc trưng`}</p>
    {row.pair_label_agreement != null && <p className="text-xs opacity-75">Trùng nhãn dự đoán giữa hai cài đặt: {percent(row.pair_label_agreement)}</p>}
    {Object.keys(row.config).length > 0 && <details className="text-xs">
      <summary className="cursor-pointer font-medium">Cấu hình</summary>
      <dl className="mt-2 grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-1">
        {Object.entries(row.config).map(([key, value]) => <div className="contents" key={key}><dt className="break-words opacity-75">{key}</dt><dd className="break-words font-mono">{JSON.stringify(value)}</dd></div>)}
      </dl>
    </details>}
    {row.per_class.length > 0 && <div className="overflow-x-auto" role="region" aria-label="Chỉ số từng lớp" tabIndex={0}>
      <table className="w-full text-left text-xs"><thead><tr className={border}>{["Label","Precision","Recall","F1","Support"].map(x => <th key={x} className="p-2">{x}</th>)}</tr></thead>
        <tbody>{row.per_class.map(r => <tr key={r.label} className={border}><th className="p-2 font-mono">{r.label}</th><td className="p-2">{percent(r.precision)}</td><td className="p-2">{percent(r.recall)}</td><td className="p-2">{percent(r.f1)}</td><td className="p-2">{r.support}</td></tr>)}</tbody>
      </table>
    </div>}
    <div role="region" aria-label={"Confusion matrix " + implementationName(row.implementation)} tabIndex={0} className="overflow-x-auto">
      <table className="w-full text-left text-xs"><caption className="text-left text-xs opacity-75 mb-2">Confusion matrix (hàng: thực tế, cột: dự đoán)</caption><thead><tr><th className="p-2">Actual / Pred.</th>{row.labels.map(l => <th className="p-2 font-mono" key={l}>{l}</th>)}</tr></thead>
        <tbody>{row.confusion_matrix.map((cells,i) => <tr key={row.labels[i]}><th className="p-2 font-mono">{row.labels[i]}</th>{cells.map((n,j) => <td key={j} className={`p-2 tabular-nums text-center ${i === j ? "font-semibold bg-light-tertiary-container dark:bg-dark-tertiary-container text-light-on-tertiary-container dark:text-dark-on-tertiary-container" : ""}`}>{n}</td>)}</tr>)}</tbody>
      </table>
    </div>
  </article>;
}

"use client";

import type { ModelImplementation } from "../lib/apiClient";

export const implementationLabel: Record<ModelImplementation, string> = {
  optimized: "Đã tối ưu", library: "Gọi thư viện", manual: "Tự cài đặt",
};

export function ImplementationSelector({ value, onChange, disabled }: {
  value: ModelImplementation; onChange: (value: ModelImplementation) => void; disabled?: boolean;
}) {
  return <div className="flex min-w-0 flex-col gap-1.5">
    <span className="text-[13px] font-semibold">Cách cài đặt</span>
    <div role="group" aria-label="Cách cài đặt mô hình" className="flex flex-wrap gap-1 rounded-xl bg-light-surface-container dark:bg-dark-surface-container p-1 w-fit max-w-full">
      {(Object.keys(implementationLabel) as ModelImplementation[]).map(key => <button
        key={key} type="button" disabled={disabled} aria-pressed={key === value}
        onClick={() => { if (key !== value) onChange(key); }}
        className={`min-h-10 rounded-lg px-3 py-2 text-sm font-medium focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary dark:focus-visible:outline-dark-primary disabled:opacity-50 ${key === value ? "bg-light-primary text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary" : ""}`}
      >{implementationLabel[key]}</button>)}
    </div>
    {value !== "optimized" && <p className="text-xs opacity-75">Cấu hình đối chứng cố định trên dữ liệu thật V6.</p>}
  </div>;
}

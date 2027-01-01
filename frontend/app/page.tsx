"use client";

import Link from "next/link";
import { ModelMatrix } from "../components/LatestModelMatrix";
import { datasetLabel, isMixedCatalog, useV5Catalog } from "../components/V5ModelComparison";
import { useSearchStats } from "../lib/searchStats";

const number = new Intl.NumberFormat("vi-VN");

export default function OverviewPage() {
  const { data, status } = useSearchStats();
  const catalog = useV5Catalog();

  return (
    <div className="flex min-w-0 flex-col gap-6">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <h1 className="font-headline text-[28px] font-bold tracking-tight md:text-[32px]">Tổng quan</h1>
        <div className="flex flex-wrap items-center gap-2">
          <Link href="/search" className="inline-flex items-center gap-2 rounded-xl bg-light-primary px-4 py-2.5 text-sm font-medium text-light-on-primary hover:opacity-95 dark:bg-dark-primary dark:text-dark-on-primary">
            <span className="material-symbols-outlined text-[18px]" aria-hidden="true">search</span>
            Smart Search
          </Link>
          <Link href="/playground" className="inline-flex items-center gap-2 rounded-xl bg-light-surface-container px-4 py-2.5 text-sm font-medium hover:bg-light-surface-container-high dark:bg-dark-surface-container dark:hover:bg-dark-surface-container-high">
            <span className="material-symbols-outlined text-[18px]" aria-hidden="true">science</span>
            Playground
          </Link>
        </div>
      </header>

      <section aria-labelledby="search-corpus-heading" className="grid min-w-0 gap-3">
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <h2 id="search-corpus-heading" className="font-headline text-lg font-semibold">Dữ liệu</h2>
          {data && <p className="break-words text-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">{datasetLabel(data.corpus_version)} · Test khóa</p>}
        </div>
        {status !== "ready" && <p role="status" className="text-sm">{status === "loading" ? "Đang tải quy mô kho tìm kiếm…" : "Không tải được quy mô kho tìm kiếm. Hãy tải lại trang."}</p>}
        <dl className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          {[
            { label: data?.raw_counts ? "Bài viết thu thập" : "Bài viết tìm kiếm", value: data?.raw_counts?.post ?? data?.visible_counts.post, icon: "article", detail: data?.raw_counts ? `Tìm kiếm ${number.format(data.visible_counts.post)}` : "Train + Validation" },
            { label: data?.raw_counts ? "Bình luận thu thập" : "Bình luận tìm kiếm", value: data?.raw_counts?.comment ?? data?.visible_counts.comment, icon: "forum", detail: data?.raw_counts ? `Tìm kiếm ${number.format(data.visible_counts.comment)}` : "Train + Validation" },
            { label: "Nhóm Train + Val", value: data?.visible_groups, icon: "hub", detail: "Kho tìm kiếm" },
            { label: "Cặp mô hình trên web", value: catalog.catalog ? `${catalog.catalog.selected_count}/36` : null, icon: "model_training", detail: isMixedCatalog(catalog.catalog?.registry_profile) ? "V5 + V6" : undefined },
          ].map(({ label, value, icon, detail }) => (
            <div key={label} className="flex min-w-0 flex-col gap-2 rounded-2xl border border-light-outline-variant/40 bg-light-surface-container-low p-3 sm:p-5 dark:border-dark-outline-variant/40 dark:bg-dark-surface-container-low">
              <dt className="flex items-start justify-between gap-2 text-sm font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                {label}
                <span className="material-symbols-outlined text-[18px] text-light-primary dark:text-dark-primary" aria-hidden="true">{icon}</span>
              </dt>
              <dd className="font-headline text-[26px] font-bold tabular-nums">{typeof value === "number" ? number.format(value) : value ?? "–"}</dd>
              {detail && <dd className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">{detail}</dd>}
            </div>
          ))}
        </dl>
        {data && <details className="text-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
          <summary className="w-fit cursor-pointer">Phân chia dữ liệu</summary>
          <dl className="mt-2 grid gap-2">
            {([["post", "Bài viết"], ["comment", "Bình luận"]] as const).map(([entity, label]) => {
              const split = data.splits[entity];
              const raw = data.raw_counts?.[entity];
              const outside = data.outside_counts?.[entity];
              return <div key={entity} className="grid gap-0.5">
                <dt className="font-medium">{label}{raw == null ? "" : ` · Tổng nguồn ${number.format(raw)}`}</dt>
                <dd>Train {number.format(split.train)} · Validation {number.format(split.validation)} · Test khóa{split.test == null ? "" : ` (${number.format(split.test)})`}{outside == null ? "" : ` · Ngoài tập đã chốt ${number.format(outside)}`}</dd>
              </div>;
            })}
            <div className="flex flex-wrap gap-x-2"><dt className="font-medium">Nhóm trùng giữa các tập</dt><dd>{number.format(data.group_overlap)}</dd></div>
          </dl>
          <p className="mt-1 break-all font-mono text-xs" translate="no">{data.corpus_version}</p>
        </details>}
      </section>

      <ModelMatrix catalogState={catalog} showCoverage={false} />
    </div>
  );
}

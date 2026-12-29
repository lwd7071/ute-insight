"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { API_BASE_URL, checkHealth, type DataSource } from "../lib/apiClient";

interface NavItem {
  href: string;
  label: string;
  icon: string;
}

const NAV_ITEMS: NavItem[] = [
  { href: "/", label: "Overview", icon: "dashboard" },
  { href: "/search", label: "Smart Search", icon: "search" },
  { href: "/playground", label: "Playground", icon: "science" },
  { href: "/analytics", label: "Analytics", icon: "bar_chart" },
  { href: "/datasets", label: "Datasets", icon: "dataset" },
  { href: "/models", label: "Model Lab", icon: "model_training" },
  { href: "/evaluation", label: "Evaluation", icon: "assessment" },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [dark, setDark] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [dataSource, setDataSource] = useState<DataSource>("mock");
  const [checkingHealth, setCheckingHealth] = useState(false);

  const handleCheckHealth = useCallback(async () => {
    setCheckingHealth(true);
    const res = await checkHealth();
    setDataSource(res.ok ? res.source : "mock");
    setCheckingHealth(false);
  }, []);

  useEffect(() => {
    const saved = window.localStorage.getItem("ute-insight-theme");
    const isDark = saved === "dark";
    setDark(isDark);
    document.documentElement.classList.toggle("dark", isDark);
    void handleCheckHealth();
  }, [handleCheckHealth]);

  const handleToggleTheme = () => {
    const next = !dark;
    setDark(next);
    document.documentElement.classList.toggle("dark", next);
    window.localStorage.setItem("ute-insight-theme", next ? "dark" : "light");
  };

  const isActive = (href: string) =>
    href === "/" ? pathname === "/" : pathname === href || pathname.startsWith(`${href}/`);

  const sidebarContent = (
    <div className="flex flex-col justify-between h-full gap-4">
      <div className="flex flex-col gap-4">
        <div className="flex items-center justify-between gap-2 px-1">
          <Link href="/" className="flex items-center gap-3" onClick={() => setMobileOpen(false)}>
            <img
              src="/images/ml_gpt_logo.jpg"
              alt="ML GPT"
              className="w-9 h-9 rounded-full object-cover shrink-0"
            />
            <div className="flex flex-col">
              <span className="font-headline text-[19px] font-semibold leading-tight text-light-on-surface dark:text-dark-on-surface">
                ML GPT
              </span>
              <span className="text-[11px] font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant">
                UTE Insight
              </span>
            </div>
          </Link>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={handleToggleTheme}
              aria-label="Đổi giao diện sáng/tối"
              className="inline-flex items-center justify-center w-8 h-8 rounded-full text-light-on-surface-variant dark:text-dark-on-surface-variant hover:bg-light-surface-container dark:hover:bg-dark-surface-container transition-colors"
            >
              <span className="material-symbols-outlined text-[18px]" aria-hidden="true">
                {dark ? "light_mode" : "dark_mode"}
              </span>
            </button>
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              aria-label="Đóng menu"
              className="md:hidden inline-flex items-center justify-center w-8 h-8 rounded-full text-light-on-surface-variant dark:text-dark-on-surface-variant"
            >
              <span className="material-symbols-outlined text-[18px]" aria-hidden="true">
                close
              </span>
            </button>
          </div>
        </div>

        <nav aria-label="Điều hướng chính" className="flex flex-col gap-1">
          {NAV_ITEMS.map((item) => {
            const active = isActive(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                aria-current={active ? "page" : undefined}
                className={
                  active
                    ? "px-3 py-2.5 rounded-xl bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary flex items-center gap-3 font-medium text-[14px] transition-colors"
                    : "px-3 py-2.5 rounded-xl text-light-on-surface-variant dark:text-dark-on-surface-variant hover:bg-light-surface-container dark:hover:bg-dark-surface-container flex items-center gap-3 font-medium text-[14px] transition-colors"
                }
              >
                <span className="material-symbols-outlined text-[20px]" aria-hidden="true">
                  {item.icon}
                </span>
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>
      </div>

      <div className="rounded-xl bg-light-surface-container dark:bg-dark-surface-container p-3 flex flex-col gap-1.5 text-[12px]">
        <div className="flex items-center justify-between gap-2">
          <span className="font-semibold text-light-on-surface dark:text-dark-on-surface">
            Backend
          </span>
          <div className="flex items-center gap-1">
            <span
              className={
                dataSource !== "mock"
                  ? "px-2 py-0.5 rounded-full bg-light-tertiary-container dark:bg-dark-tertiary-container text-light-on-tertiary-container dark:text-dark-on-tertiary-container font-mono text-[11px]"
                  : "px-2 py-0.5 rounded-full bg-light-secondary-container dark:bg-dark-secondary-container text-light-on-secondary-container dark:text-dark-on-secondary-container font-mono text-[11px]"
              }
            >
              source: {dataSource}
            </span>
            <button
              type="button"
              onClick={handleCheckHealth}
              disabled={checkingHealth}
              aria-label="Kiểm tra kết nối backend"
              className="inline-flex items-center justify-center w-6 h-6 rounded-full hover:bg-light-surface-container-high dark:hover:bg-dark-surface-container-high"
            >
              <span className="material-symbols-outlined text-[15px]">refresh</span>
            </button>
          </div>
        </div>
        <p className="text-light-on-surface-variant dark:text-dark-on-surface-variant leading-snug truncate" title={API_BASE_URL}>
          <code className="font-mono text-[11px]">{API_BASE_URL}</code>
        </p>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-light-surface dark:bg-dark-surface text-light-on-surface dark:text-dark-on-surface">
      {/* Desktop Sidebar */}
      <aside className="hidden md:flex md:w-64 shrink-0 min-h-screen sticky top-0 h-screen bg-light-surface-container-low dark:bg-dark-surface-container-low p-4 flex-col border-r border-light-outline-variant/50 dark:border-dark-outline-variant/50">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 md:hidden flex">
          <div className="w-64 bg-light-surface-container-low dark:bg-dark-surface-container-low p-4 shadow-xl h-full">
            {sidebarContent}
          </div>
          <button
            type="button"
            aria-label="Đóng nền"
            className="flex-1 bg-black/40"
            onClick={() => setMobileOpen(false)}
          />
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="md:hidden sticky top-0 z-30 flex items-center justify-between px-4 py-3 bg-light-surface-container-low/95 dark:bg-dark-surface-container-low/95 backdrop-blur border-b border-light-outline-variant/50 dark:border-dark-outline-variant/50">
          <button
            type="button"
            onClick={() => setMobileOpen(true)}
            aria-label="Mở menu"
            className="inline-flex items-center justify-center w-9 h-9 rounded-xl hover:bg-light-surface-container dark:hover:bg-dark-surface-container"
          >
            <span className="material-symbols-outlined text-[22px]">menu</span>
          </button>
          <span className="font-headline font-semibold text-[16px]">ML GPT — UTE Insight</span>
          <button
            type="button"
            onClick={handleToggleTheme}
            aria-label="Đổi giao diện"
            className="inline-flex items-center justify-center w-9 h-9 rounded-xl hover:bg-light-surface-container dark:hover:bg-dark-surface-container"
          >
            <span className="material-symbols-outlined text-[20px]">
              {dark ? "light_mode" : "dark_mode"}
            </span>
          </button>
        </header>
        <main className="flex-1 p-4 md:p-6 max-w-7xl w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}

"use client";

export interface GroupedBarItem {
  label: string;
  series: Array<{ name: string; value: number; color: string }>;
}

export function GroupedBarChart({
  title,
  subtitle,
  items,
  maxValue = 1,
  valueMode = "decimal",
}: {
  title: string;
  subtitle?: string;
  items: GroupedBarItem[];
  maxValue?: number;
  valueMode?: "decimal" | "integer";
}) {
  const formatValue = (v: number) =>
    valueMode === "integer" ? Math.round(v).toLocaleString("vi-VN") : v.toFixed(3);
  const seriesNames = items[0]?.series.map((s) => ({ name: s.name, color: s.color })) ?? [];
  const width = 760;
  const height = 280;
  const pad = { top: 28, right: 16, bottom: 56, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const groupW = plotW / Math.max(1, items.length);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => t * maxValue);

  return (
    <div className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="font-headline text-[17px] font-semibold">{title}</h2>
          {subtitle && (
            <p className="text-[12px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
              {subtitle}
            </p>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-3 text-[12px]">
          {seriesNames.map((s) => (
            <span key={s.name} className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-sm inline-block" style={{ backgroundColor: s.color }} />
              <span>{s.name}</span>
            </span>
          ))}
        </div>
      </div>

      <div className="w-full overflow-x-auto">
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full min-w-[540px] h-auto">
          {ticks.map((tick) => {
            const y = pad.top + plotH - (tick / maxValue) * plotH;
            return (
              <g key={tick}>
                <line
                  x1={pad.left}
                  y1={y}
                  x2={width - pad.right}
                  y2={y}
                  stroke="currentColor"
                  strokeOpacity={0.12}
                  strokeDasharray="3 3"
                />
                <text
                  x={pad.left - 8}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-light-on-surface-variant dark:fill-dark-on-surface-variant font-mono"
                  fontSize="10"
                >
                  {maxValue <= 1 ? tick.toFixed(2) : Math.round(tick)}
                </text>
              </g>
            );
          })}

          {items.map((item, gi) => {
            const gx = pad.left + gi * groupW;
            const n = Math.max(1, item.series.length);
            const innerW = Math.min(groupW * 0.74, 96);
            const barW = innerW / n - 4;
            const startX = gx + (groupW - innerW) / 2;

            return (
              <g key={item.label}>
                {item.series.map((s, si) => {
                  const clamped = Math.max(0, Math.min(maxValue, s.value));
                  const barH = (clamped / maxValue) * plotH;
                  const bx = startX + si * (barW + 4);
                  const by = pad.top + plotH - barH;
                  return (
                    <g key={s.name}>
                      <rect x={bx} y={by} width={Math.max(6, barW)} height={Math.max(1, barH)} rx={4} fill={s.color} />
                      <text
                        x={bx + Math.max(6, barW) / 2}
                        y={by - 5}
                        textAnchor="middle"
                        className="fill-light-on-surface dark:fill-dark-on-surface font-mono"
                        fontSize="9.5"
                      >
                        {formatValue(s.value)}
                      </text>
                    </g>
                  );
                })}
                <text
                  x={gx + groupW / 2}
                  y={height - 16}
                  textAnchor="middle"
                  className="fill-light-on-surface-variant dark:fill-dark-on-surface-variant font-mono"
                  fontSize="10.5"
                >
                  {item.label}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}

export interface DonutSlice {
  label: string;
  count: number;
  pct: number;
}

const PALETTE = ["#014AE5", "#006948", "#4E4FB7", "#D97706", "#B41340", "#0284C7"];

export function DonutChart({
  title,
  totalLabel,
  totalValue,
  slices,
}: {
  title: string;
  totalLabel: string;
  totalValue: number;
  slices: DonutSlice[];
}) {
  const radius = 56;
  const stroke = 20;
  const circumference = 2 * Math.PI * radius;
  let offset = 0;

  return (
    <div className="rounded-2xl bg-light-surface-container-low dark:bg-dark-surface-container-low p-5 border border-light-outline-variant/40 dark:border-dark-outline-variant/40 flex flex-col gap-4">
      <h2 className="font-headline text-[17px] font-semibold">{title}</h2>
      <div className="flex flex-col sm:flex-row items-center gap-6">
        <svg viewBox="0 0 160 160" className="w-40 h-40 shrink-0">
          <g transform="rotate(-90 80 80)">
            {slices.map((s, i) => {
              const frac = totalValue > 0 ? s.count / totalValue : 0;
              const dash = frac * circumference;
              const seg = (
                <circle
                  key={s.label}
                  cx="80"
                  cy="80"
                  r={radius}
                  fill="none"
                  stroke={PALETTE[i % PALETTE.length]}
                  strokeWidth={stroke}
                  strokeDasharray={`${dash} ${circumference - dash}`}
                  strokeDashoffset={-offset}
                />
              );
              offset += dash;
              return seg;
            })}
          </g>
          <text
            x="80"
            y="76"
            textAnchor="middle"
            className="fill-light-on-surface dark:fill-dark-on-surface font-headline"
            fontSize="20"
            fontWeight="700"
          >
            {totalValue.toLocaleString("vi-VN")}
          </text>
          <text
            x="80"
            y="95"
            textAnchor="middle"
            className="fill-light-on-surface-variant dark:fill-dark-on-surface-variant font-mono"
            fontSize="10"
          >
            {totalLabel}
          </text>
        </svg>

        <div className="flex-1 w-full flex flex-col gap-2 text-[13px]">
          {slices.map((s, i) => (
            <div key={s.label} className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <span
                  className="w-3 h-3 rounded-sm shrink-0"
                  style={{ backgroundColor: PALETTE[i % PALETTE.length] }}
                />
                <span className="font-mono truncate">{s.label}</span>
              </div>
              <span className="font-mono text-light-on-surface-variant dark:text-dark-on-surface-variant whitespace-nowrap">
                <strong>{s.count.toLocaleString("vi-VN")}</strong> ({s.pct}%)
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

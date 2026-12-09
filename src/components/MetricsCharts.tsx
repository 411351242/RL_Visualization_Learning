import React, { useState } from 'react';
import { EpisodeMetric } from '../rl/types';

interface MetricsChartsProps {
  history: EpisodeMetric[];
  envId: string;
}

interface ChartSeries {
  label: string;
  color: string;
  dashed?: boolean;
  accessor: (m: EpisodeMetric) => number;
}

function InteractiveLineChart({
  title,
  data,
  series,
  emptyText,
  valueFormatter = (v) => v.toFixed(1),
  testId,
}: {
  title: string;
  data: EpisodeMetric[];
  series: ChartSeries[];
  emptyText: string;
  valueFormatter?: (v: number) => string;
  testId: string;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 420;
  const height = 132;
  const padL = 42;
  const padR = 14;
  const padT = 10;
  const padB = 20;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  if (data.length === 0) {
    return (
      <div
        data-testid={testId}
        className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900"
      >
        <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
          {title}
        </h3>
        <div className="mt-2 flex h-[108px] items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50 px-3 text-center text-xs text-slate-500 dark:border-slate-700 dark:bg-slate-950/50 dark:text-slate-400">
          {emptyText}
        </div>
      </div>
    );
  }

  let minVal = Infinity;
  let maxVal = -Infinity;
  for (const d of data) {
    for (const s of series) {
      const v = s.accessor(d);
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
  }
  if (Math.abs(maxVal - minVal) < 1e-4) {
    maxVal += 1;
    minVal -= 1;
  } else {
    const pad = (maxVal - minVal) * 0.08;
    maxVal += pad;
    minVal -= pad;
  }

  const getX = (idx: number) => {
    if (data.length <= 1) return padL + plotW / 2;
    return padL + (idx / (data.length - 1)) * plotW;
  };

  const getY = (val: number) => {
    return padT + ((maxVal - val) / (maxVal - minVal)) * plotH;
  };

  const buildPath = (accessor: (m: EpisodeMetric) => number) => {
    return data
      .map((d, i) => `${i === 0 ? 'M' : 'L'} ${getX(i).toFixed(1)} ${getY(accessor(d)).toFixed(1)}`)
      .join(' ');
  };

  const activeIdx =
    hoverIdx !== null && hoverIdx < data.length ? hoverIdx : data.length - 1;
  const activePoint = data[activeIdx];
  const zeroVisible = minVal < 0 && maxVal > 0;
  const zeroY = getY(0);

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (data.length <= 1) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const clamped = Math.max(padL, Math.min(padL + plotW, relX));
    const idx = Math.round(((clamped - padL) / plotW) * (data.length - 1));
    setHoverIdx(idx);
  };

  return (
    <div
      data-testid={testId}
      className="min-w-0 rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="flex items-center justify-between gap-2">
        <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
          {title}
        </h3>
        <span className="font-mono text-[11px] text-slate-400 dark:text-slate-500 tabular-nums">
          第 {activePoint.episode} 回
        </span>
      </div>

      {/* Legend + Active Readout */}
      <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px] tabular-nums">
        {series.map((s) => (
          <div key={s.label} className="flex items-center gap-1.5 text-slate-700 dark:text-slate-300">
            <span
              aria-hidden="true"
              className="inline-block h-2 w-2.5 rounded-xs"
              style={{ backgroundColor: s.color }}
            />
            <span>{s.label}：</span>
            <strong className="font-mono font-semibold text-slate-900 dark:text-slate-100">
              {valueFormatter(s.accessor(activePoint))}
            </strong>
          </div>
        ))}
      </div>

      {/* SVG Plot */}
      <svg
        viewBox={`0 0 ${width} ${height}`}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverIdx(null)}
        className="mt-1 block h-auto w-full select-none"
        role="img"
        aria-label={title}
      >
        {[0, 0.5, 1].map((t) => {
          const val = maxVal - t * (maxVal - minVal);
          const y = padT + t * plotH;
          return (
            <g key={t}>
              <line
                x1={padL}
                y1={y}
                x2={padL + plotW}
                y2={y}
                className="stroke-slate-100 dark:stroke-slate-800"
                strokeWidth="1"
              />
              <text
                x={padL - 5}
                y={y + 3.5}
                textAnchor="end"
                className="fill-slate-400 dark:fill-slate-500 font-mono text-[10px]"
              >
                {valueFormatter(val)}
              </text>
            </g>
          );
        })}

        {zeroVisible && (
          <line
            x1={padL}
            y1={zeroY}
            x2={padL + plotW}
            y2={zeroY}
            className="stroke-slate-300 dark:stroke-slate-700"
            strokeWidth="1"
            strokeDasharray="3 3"
          />
        )}

        <text
          x={padL}
          y={height - 4}
          textAnchor="start"
          className="fill-slate-400 dark:fill-slate-500 font-mono text-[10px]"
        >
          第 {data[0].episode} 回
        </text>
        <text
          x={padL + plotW}
          y={height - 4}
          textAnchor="end"
          className="fill-slate-400 dark:fill-slate-500 font-mono text-[10px]"
        >
          第 {data[data.length - 1].episode} 回
        </text>

        {series.map((s) => (
          <path
            key={s.label}
            d={buildPath(s.accessor)}
            fill="none"
            stroke={s.color}
            strokeWidth={s.dashed ? 1.4 : 2.1}
            strokeDasharray={s.dashed ? '3 3' : undefined}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        ))}

        {hoverIdx !== null && (
          <line
            x1={getX(activeIdx)}
            y1={padT}
            x2={getX(activeIdx)}
            y2={padT + plotH}
            stroke="#94a3b8"
            strokeWidth="1"
            strokeDasharray="2 2"
          />
        )}
        {series.map((s) => (
          <circle
            key={s.label}
            cx={getX(activeIdx)}
            cy={getY(s.accessor(activePoint))}
            r="3"
            fill={s.color}
            className="stroke-white dark:stroke-slate-900"
            strokeWidth="1.5"
          />
        ))}
      </svg>
    </div>
  );
}

export function MetricsCharts({ history, envId }: MetricsChartsProps) {
  const latest = history[history.length - 1];
  const recentSuccessCount = history.slice(-20).filter((m) => m.success).length;
  const recentWindow = Math.min(20, history.length);
  const successRate =
    recentWindow > 0 ? Math.round((recentSuccessCount / recentWindow) * 100) : 0;

  return (
    <section id="charts" aria-label="訓練圖表" className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-display text-sm sm:text-base font-semibold text-slate-900 dark:text-slate-100">
          訓練圖表
        </h2>

        {latest && (
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[11px] sm:text-xs text-slate-600 dark:text-slate-400 tabular-nums">
            <span>
              已完成：
              <strong className="font-semibold text-slate-900 dark:text-slate-100">
                {history.length} 回合
              </strong>
            </span>
            <span aria-hidden="true" className="text-slate-300 dark:text-slate-700">
              ·
            </span>
            <span>
              近 {recentWindow} 回成功率：
              <strong className="font-semibold text-emerald-700 dark:text-emerald-400">
                {successRate}%
              </strong>
            </span>
            <span aria-hidden="true" className="text-slate-300 dark:text-slate-700">
              ·
            </span>
            <span>
              平均獎勵：
              <strong className="font-semibold text-sky-700 dark:text-sky-400">
                {latest.movingAvgReward.toFixed(2)}
              </strong>
            </span>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 gap-2.5 md:grid-cols-3 2xl:grid-cols-1">
        <InteractiveLineChart
          testId="chart-reward"
          title="回合獎勵"
          data={history}
          emptyText="完成第 1 回合後顯示"
          valueFormatter={(v) => v.toFixed(1)}
          series={[
            {
              label: '單回合',
              color: '#94a3b8',
              dashed: true,
              accessor: (m) => m.totalReward,
            },
            {
              label: '平均線',
              color: '#0284c7',
              accessor: (m) => m.movingAvgReward,
            },
          ]}
        />

        <InteractiveLineChart
          testId="chart-steps"
          title={envId === 'cartpole' ? '存活步數' : '回合步數'}
          data={history}
          emptyText="完成第 1 回合後顯示"
          valueFormatter={(v) => Math.round(v).toString()}
          series={[
            {
              label: '步數',
              color: '#059669',
              accessor: (m) => m.steps,
            },
          ]}
        />

        <InteractiveLineChart
          testId="chart-td-epsilon"
          title="探索率 ε 與誤差"
          data={history}
          emptyText="完成第 1 回合後顯示"
          valueFormatter={(v) => v.toFixed(2)}
          series={[
            {
              label: '探索率 ε',
              color: '#d97706',
              dashed: true,
              accessor: (m) => m.epsilon,
            },
            {
              label: '誤差',
              color: '#dc2626',
              accessor: (m) => m.avgTdError,
            },
          ]}
        />
      </div>
    </section>
  );
}

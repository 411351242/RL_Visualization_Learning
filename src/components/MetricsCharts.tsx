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
  subtitle,
  data,
  series,
  emptyText,
  valueFormatter = (v) => v.toFixed(1),
  testId,
}: {
  title: string;
  subtitle: string;
  data: EpisodeMetric[];
  series: ChartSeries[];
  emptyText: string;
  valueFormatter?: (v: number) => string;
  testId: string;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 420;
  const height = 185;
  const padL = 44;
  const padR = 14;
  const padT = 16;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  if (data.length === 0) {
    return (
      <div
        data-testid={testId}
        className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5"
      >
        <div>
          <h3 className="font-display text-sm font-semibold text-slate-900">
            {title}
          </h3>
          <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>
        </div>
        <div className="mt-4 flex h-[170px] items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50 px-4 text-center text-xs text-slate-500">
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
      className="rounded-xl border border-slate-200 bg-white p-5"
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="font-display text-sm font-semibold text-slate-900">
            {title}
          </h3>
          <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>
        </div>
        <div className="text-right text-xs tabular-nums">
          <span className="font-mono text-[11px] text-slate-400">
            Ep #{activePoint.episode}
          </span>
        </div>
      </div>

      {/* Legend + Active Readout */}
      <div className="mt-2.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] tabular-nums">
        {series.map((s) => (
          <div key={s.label} className="flex items-center gap-1.5 text-slate-700">
            <span
              aria-hidden="true"
              className="inline-block h-2 w-3 rounded-xs"
              style={{ backgroundColor: s.color }}
            />
            <span>{s.label}:</span>
            <strong className="font-mono font-semibold text-slate-900">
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
        className="mt-2 w-full overflow-visible select-none"
        role="img"
        aria-label={title}
      >
        {/* Horizontal Grid Lines */}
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
                stroke="#f1f5f9"
                strokeWidth="1"
              />
              <text
                x={padL - 6}
                y={y + 3.5}
                textAnchor="end"
                className="fill-slate-400 font-mono text-[10px]"
              >
                {valueFormatter(val)}
              </text>
            </g>
          );
        })}

        {/* Zero Baseline */}
        {zeroVisible && (
          <line
            x1={padL}
            y1={zeroY}
            x2={padL + plotW}
            y2={zeroY}
            stroke="#cbd5e1"
            strokeWidth="1"
            strokeDasharray="3 3"
          />
        )}

        {/* X Axis Endpoints */}
        <text
          x={padL}
          y={height - 6}
          textAnchor="start"
          className="fill-slate-400 font-mono text-[10px]"
        >
          Ep {data[0].episode}
        </text>
        <text
          x={padL + plotW}
          y={height - 6}
          textAnchor="end"
          className="fill-slate-400 font-mono text-[10px]"
        >
          Ep {data[data.length - 1].episode}
        </text>

        {/* Data Curves */}
        {series.map((s) => (
          <path
            key={s.label}
            d={buildPath(s.accessor)}
            fill="none"
            stroke={s.color}
            strokeWidth={s.dashed ? 1.5 : 2.25}
            strokeDasharray={s.dashed ? '3 3' : undefined}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        ))}

        {/* Hover Crosshair */}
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
            r="3.2"
            fill={s.color}
            stroke="#ffffff"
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
    <section id="charts" aria-label="訓練收斂視覺化圖表" className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="font-display text-xl font-semibold text-slate-900">
            即時訓練收斂與數據圖表
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            移動滑鼠至圖表上可精確檢視各回合的獎勵回報、探索率與 TD 誤差變化
          </p>
        </div>

        {latest && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-600 tabular-nums">
            <span>
              已完成回合：
              <strong className="font-semibold text-slate-900">
                {history.length}
              </strong>
            </span>
            <span aria-hidden="true" className="text-slate-300">
              ·
            </span>
            <span>
              近 {recentWindow} 回合成功率：
              <strong className="font-semibold text-emerald-700">
                {successRate}%
              </strong>
            </span>
            <span aria-hidden="true" className="text-slate-300">
              ·
            </span>
            <span>
              最新移動平均獎勵：
              <strong className="font-semibold text-sky-700">
                {latest.movingAvgReward.toFixed(2)}
              </strong>
            </span>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <InteractiveLineChart
          testId="chart-reward"
          title="回合累積獎勵 (Episode Reward)"
          subtitle="淺色為單回合原始回報，深藍為 20 回合移動平均"
          data={history}
          emptyText="完成第 1 回合後將即時繪製獎勵曲線（可點擊「快轉 +50 回合」快速觀察收斂）"
          valueFormatter={(v) => v.toFixed(1)}
          series={[
            {
              label: '單回合獎勵',
              color: '#94a3b8',
              dashed: true,
              accessor: (m) => m.totalReward,
            },
            {
              label: '移動平均',
              color: '#0284c7',
              accessor: (m) => m.movingAvgReward,
            },
          ]}
        />

        <InteractiveLineChart
          testId="chart-steps"
          title={
            envId === 'cartpole'
              ? '每回合存活步數 (Survival Steps)'
              : '每回合探索步數 (Steps / Episode)'
          }
          subtitle={
            envId === 'cartpole'
              ? '倒立擺維持不倒的時間越長越好'
              : '迷宮收斂後步數會顯著下降並趨於最優路徑'
          }
          data={history}
          emptyText="完成第 1 回合後將顯示步數變化趨勢"
          valueFormatter={(v) => Math.round(v).toString()}
          series={[
            {
              label: '回合步數',
              color: '#059669',
              accessor: (m) => m.steps,
            },
          ]}
        />

        <InteractiveLineChart
          testId="chart-td-epsilon"
          title="探索率 ε 與平均 TD Error 收斂"
          subtitle="模型學到穩定策略時，平均時序差分誤差 |δ| 會逐步下降"
          data={history}
          emptyText="完成第 1 回合後將顯示 ε 衰減與 TD Error 收斂軌跡"
          valueFormatter={(v) => v.toFixed(2)}
          series={[
            {
              label: '探索率 ε',
              color: '#d97706',
              dashed: true,
              accessor: (m) => m.epsilon,
            },
            {
              label: '平均 |TD Error|',
              color: '#dc2626',
              accessor: (m) => m.avgTdError,
            },
          ]}
        />
      </div>
    </section>
  );
}

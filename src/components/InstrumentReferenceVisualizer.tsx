import { useMemo, useState } from 'react';
import { ASSET_UNIVERSE, FactorSignalPanel } from '../rl/factorMining';

interface InstrumentReferenceVisualizerProps {
  method: 'rl' | 'dl';
  signalPanel: FactorSignalPanel;
  factorLabel: string;
  oosStartOffset?: number;
  selectedAssetIdx?: number;
  onSelectAssetIdx?: (idx: number) => void;
  activeDayOffset?: number;
  onSelectDayOffset?: (offset: number) => void;
}

function formatVolume(vol: number): string {
  if (vol >= 1_000_000) return `${(vol / 1_000_000).toFixed(1)}M`;
  if (vol >= 1_000) return `${(vol / 1_000).toFixed(0)}K`;
  return String(vol);
}

function getBucketLabel(bucket: number): string {
  if (bucket === 5) return 'Q5 做多';
  if (bucket === 1) return 'Q1 放空';
  return `Q${bucket} 持有`;
}

export function InstrumentReferenceVisualizer({
  method,
  signalPanel,
  factorLabel,
  oosStartOffset,
  selectedAssetIdx: controlledAssetIdx,
  onSelectAssetIdx,
  activeDayOffset: controlledDayOffset,
  onSelectDayOffset,
}: InstrumentReferenceVisualizerProps) {
  const [internalAssetIdx, setInternalAssetIdx] = useState(0); // NVDA 輝達
  const totalDays = signalPanel.dates.length;
  const defaultDay = Math.max(0, totalDays - 1);
  const [internalDayOffset, setInternalDayOffset] = useState(defaultDay);

  const assetIdx = controlledAssetIdx ?? internalAssetIdx;
  const setAssetIdx = (idx: number) => {
    setInternalAssetIdx(idx);
    onSelectAssetIdx?.(idx);
  };

  const dayOffset = Math.min(
    Math.max(0, controlledDayOffset ?? internalDayOffset),
    Math.max(0, totalDays - 1)
  );
  const setDayOffset = (offset: number) => {
    setInternalDayOffset(offset);
    onSelectDayOffset?.(offset);
  };

  const assetMeta = ASSET_UNIVERSE[assetIdx] ?? ASSET_UNIVERSE[0];
  const activeDate = signalPanel.dates[dayOffset] ?? '';
  const activeClose = signalPanel.close[dayOffset]?.[assetIdx] ?? 0;
  const activeVwap = signalPanel.vwap[dayOffset]?.[assetIdx] ?? 0;
  const activeMa5 = signalPanel.ma5[dayOffset]?.[assetIdx] ?? 0;
  const activeVol = signalPanel.vol[dayOffset]?.[assetIdx] ?? 0;
  const activeRank = signalPanel.ranks[dayOffset]?.[assetIdx] ?? 1;
  const activeBucket = signalPanel.buckets[dayOffset]?.[assetIdx] ?? 3;
  const activeZ = signalPanel.zScores[dayOffset]?.[assetIdx] ?? 0;
  const activeNextRet = signalPanel.nextRetPct[dayOffset]?.[assetIdx] ?? 0;
  const isOosDay =
    oosStartOffset !== undefined && dayOffset >= oosStartOffset;

  // Cross-sectional sorted list for Chart B on the selected trading day
  const crossSectionRows = useMemo(() => {
    return ASSET_UNIVERSE.map((meta, idx) => ({
      idx,
      meta,
      close: signalPanel.close[dayOffset]?.[idx] ?? 0,
      zScore: signalPanel.zScores[dayOffset]?.[idx] ?? 0,
      rawScore: signalPanel.scores[dayOffset]?.[idx] ?? 0,
      rank: signalPanel.ranks[dayOffset]?.[idx] ?? idx + 1,
      bucket: signalPanel.buckets[dayOffset]?.[idx] ?? 3,
      nextRetPct: signalPanel.nextRetPct[dayOffset]?.[idx] ?? 0,
    })).sort((a, b) => a.rank - b.rank);
  }, [signalPanel, dayOffset]);

  // Chart A SVG coordinates (viewBox 640 x 278)
  const padL = 48;
  const padR = 14;
  const chartW = 640 - padL - padR;
  const priceTop = 18;
  const priceBottom = 164;
  const scoreTop = 190;
  const scoreZeroY = 226;
  const scoreHalfH = 24;

  const seriesClose = signalPanel.close.map((row) => row[assetIdx] ?? 0);
  const seriesVwap = signalPanel.vwap.map((row) => row[assetIdx] ?? 0);
  const seriesMa5 = signalPanel.ma5.map((row) => row[assetIdx] ?? 0);
  const allPrices = [...seriesClose, ...seriesVwap, ...seriesMa5];
  const minP = Math.min(...allPrices);
  const maxP = Math.max(...allPrices);
  const pPad = Math.max(0.5, (maxP - minP) * 0.14);
  const pLo = minP - pPad;
  const pHi = maxP + pPad;
  const pSpan = Math.max(1e-3, pHi - pLo);

  const dayToX = (d: number) =>
    padL + (d / Math.max(1, totalDays - 1)) * chartW;
  const priceToY = (p: number) =>
    priceBottom - ((p - pLo) / pSpan) * (priceBottom - priceTop);

  const closePath = seriesClose
    .map((p, d) => `${d === 0 ? 'M' : 'L'} ${dayToX(d).toFixed(1)} ${priceToY(p).toFixed(1)}`)
    .join(' ');
  const vwapPath = seriesVwap
    .map((p, d) => `${d === 0 ? 'M' : 'L'} ${dayToX(d).toFixed(1)} ${priceToY(p).toFixed(1)}`)
    .join(' ');
  const ma5Path = seriesMa5
    .map((p, d) => `${d === 0 ? 'M' : 'L'} ${dayToX(d).toFixed(1)} ${priceToY(p).toFixed(1)}`)
    .join(' ');

  const priceTicks = [pLo + pSpan * 0.15, pLo + pSpan * 0.5, pLo + pSpan * 0.85];
  const dateTickIndices = [0, 8, 17, 26, totalDays - 1].filter(
    (idx, pos, arr) => idx >= 0 && idx < totalDays && arr.indexOf(idx) === pos
  );

  const activeX = dayToX(dayOffset);
  const activeY = priceToY(activeClose);
  const barSlotW = chartW / Math.max(1, totalDays);
  const barW = Math.max(5, Math.min(11, barSlotW * 0.65));

  return (
    <section
      data-testid="instrument-reference-visualizer"
      aria-label="實際金融商品參考與因子訊號視覺化"
      className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2.5 dark:border-slate-800">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            實際金融商品參考與因子訊號視覺化
          </h2>
          <span className="text-xs text-slate-500 dark:text-slate-400">
            {method === 'rl' ? '強化學習公式訊號' : '深度學習神經評分'} ·{' '}
            <span className="font-mono text-slate-700 dark:text-slate-300">
              {factorLabel}
            </span>
          </span>
        </div>
      </div>

      {/* Selected Instrument & Selected Trading Day Telemetry Strip */}
      <div className="mt-2.5 grid grid-cols-2 gap-2 text-xs tabular-nums sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-2.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
          <div className="text-[10px] text-slate-500 dark:text-slate-400">
            參考標的 ({assetMeta.sector})
          </div>
          <div
            data-testid="ref-active-ticker"
            className="mt-0.5 font-mono font-semibold text-slate-900 dark:text-slate-100"
          >
            {assetMeta.ticker} · {assetMeta.name}
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-2.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
          <div className="text-[10px] text-slate-500 dark:text-slate-400">
            檢視交易日
          </div>
          <div className="mt-0.5 font-mono font-semibold text-slate-900 dark:text-slate-100">
            {activeDate}
            {oosStartOffset !== undefined && (
              <span className="ml-1.5 text-[10px] font-normal text-sky-700 dark:text-sky-400">
                {isOosDay ? 'OOS' : '訓練期'}
              </span>
            )}
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-2.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
          <div className="text-[10px] text-slate-500 dark:text-slate-400">
            收盤價 / VWAP
          </div>
          <div className="mt-0.5 font-mono font-semibold text-slate-900 dark:text-slate-100">
            ${activeClose.toFixed(2)}{' '}
            <span className="text-[11px] font-normal text-sky-700 dark:text-sky-400">
              / ${activeVwap.toFixed(2)}
            </span>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-2.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
          <div className="text-[10px] text-slate-500 dark:text-slate-400">
            5日均線 / 成交量
          </div>
          <div className="mt-0.5 font-mono font-semibold text-slate-900 dark:text-slate-100">
            ${activeMa5.toFixed(2)}{' '}
            <span className="text-[11px] font-normal text-slate-500 dark:text-slate-400">
              · {formatVolume(activeVol)}
            </span>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-2.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
          <div className="text-[10px] text-slate-500 dark:text-slate-400">
            橫截面排名 / 訊號組別
          </div>
          <div className="mt-0.5 flex items-center gap-1.5 font-mono font-semibold">
            <span className="text-slate-900 dark:text-slate-100">
              第 {activeRank}/15 名
            </span>
            <span
              className={
                activeBucket === 5
                  ? 'text-emerald-700 dark:text-emerald-400'
                  : activeBucket === 1
                  ? 'text-red-600 dark:text-red-400'
                  : 'text-slate-500 dark:text-slate-400'
              }
            >
              ({getBucketLabel(activeBucket)})
            </span>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-2.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
          <div className="text-[10px] text-slate-500 dark:text-slate-400">
            因子 Z 分數 / 次日報酬
          </div>
          <div className="mt-0.5 font-mono font-semibold">
            <span className="text-slate-700 dark:text-slate-300">
              {activeZ >= 0 ? '+' : ''}
              {activeZ.toFixed(2)}σ
            </span>{' '}
            <span
              className={
                activeNextRet >= 0
                  ? 'text-emerald-700 dark:text-emerald-400'
                  : 'text-red-600 dark:text-red-400'
              }
            >
              {activeNextRet >= 0 ? '+' : ''}
              {activeNextRet.toFixed(2)}%
            </span>
          </div>
        </div>
      </div>

      {/* Main Two-Chart Split */}
      <div className="mt-3 grid grid-cols-1 items-stretch gap-3 lg:grid-cols-12">
        {/* Chart A: Price, VWAP, MA5 + Long/Short Signals + Daily Factor Score */}
        <div className="flex flex-col justify-between rounded-lg border border-slate-200 bg-slate-50/60 p-2.5 dark:border-slate-800 dark:bg-slate-950/50 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="font-semibold text-slate-800 dark:text-slate-200">
              {assetMeta.ticker} 股價走勢與每日因子買賣訊號（點擊日期可切換右表快照）
            </div>
            <div className="flex flex-wrap items-center gap-2.5 text-[10.5px] text-slate-600 dark:text-slate-400">
              <span className="inline-flex items-center gap-1">
                <span className="inline-block h-0.5 w-3 bg-slate-800 dark:bg-slate-100" />
                收盤價
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="inline-block h-0.5 w-3 border-t border-dashed border-sky-600 dark:border-sky-400" />
                VWAP
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="inline-block h-0.5 w-3 bg-amber-500" />
                MA5
              </span>
              <span className="font-semibold text-emerald-700 dark:text-emerald-400">
                ▲ Q5 做多
              </span>
              <span className="font-semibold text-red-600 dark:text-red-400">
                ▼ Q1 放空
              </span>
            </div>
          </div>

          <svg
            viewBox="0 0 640 278"
            className="my-auto mt-2 block h-auto w-full select-none"
            role="img"
            aria-label={`${assetMeta.ticker} 股價走勢與每日因子強度圖表`}
          >
            {/* OOS shaded split region for DL */}
            {oosStartOffset !== undefined && oosStartOffset < totalDays && (
              <g>
                <rect
                  x={dayToX(oosStartOffset)}
                  y={priceTop - 4}
                  width={Math.max(0, dayToX(totalDays - 1) - dayToX(oosStartOffset))}
                  height={244}
                  className="fill-sky-500/8 dark:fill-sky-400/10"
                />
                <line
                  x1={dayToX(oosStartOffset)}
                  y1={priceTop - 4}
                  x2={dayToX(oosStartOffset)}
                  y2={258}
                  className="stroke-sky-500/60 dark:stroke-sky-400/60"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                />
                <text
                  x={dayToX(oosStartOffset) + 5}
                  y={priceTop + 8}
                  className="fill-sky-700 font-mono text-[9.5px] font-semibold dark:fill-sky-300"
                >
                  OOS 樣本外測試區間
                </text>
              </g>
            )}

            {/* Price grid lines */}
            {priceTicks.map((tickVal, i) => {
              const y = priceToY(tickVal);
              return (
                <g key={`ptick-${i}`}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={640 - padR}
                    y2={y}
                    className="stroke-slate-200 dark:stroke-slate-800"
                    strokeWidth="1"
                  />
                  <text
                    x={padL - 6}
                    y={y + 3}
                    textAnchor="end"
                    className="fill-slate-500 font-mono text-[9px] dark:fill-slate-400"
                  >
                    ${tickVal.toFixed(tickVal >= 100 ? 0 : 1)}
                  </text>
                </g>
              );
            })}

            {/* Price Lines: MA5, VWAP, Close */}
            <path
              d={ma5Path}
              fill="none"
              className="stroke-amber-500/85 dark:stroke-amber-400/85"
              strokeWidth="1.3"
            />
            <path
              d={vwapPath}
              fill="none"
              className="stroke-sky-600 dark:stroke-sky-400"
              strokeWidth="1.5"
              strokeDasharray="4 3"
            />
            <path
              d={closePath}
              fill="none"
              className="stroke-slate-900 dark:stroke-slate-100"
              strokeWidth="2"
            />

            {/* Q5 Long (▲) and Q1 Short (▼) Markers on Price Chart */}
            {seriesClose.map((p, d) => {
              const bucket = signalPanel.buckets[d]?.[assetIdx] ?? 3;
              if (bucket !== 5 && bucket !== 1) return null;
              const cx = dayToX(d);
              const cy = priceToY(p);
              if (bucket === 5) {
                const ty = Math.min(priceBottom - 3, cy + 12);
                return (
                  <polygon
                    key={`sig-${d}`}
                    points={`${cx},${ty - 7} ${cx - 4.5},${ty + 1} ${cx + 4.5},${ty + 1}`}
                    className="fill-emerald-600 dark:fill-emerald-400"
                  />
                );
              }
              const ty = Math.max(priceTop + 4, cy - 12);
              return (
                <polygon
                  key={`sig-${d}`}
                  points={`${cx},${ty + 7} ${cx - 4.5},${ty - 1} ${cx + 4.5},${ty - 1}`}
                  className="fill-red-600 dark:fill-red-400"
                />
              );
            })}

            {/* Divider & Lower Panel Title */}
            <line
              x1={padL}
              y1={178}
              x2={640 - padR}
              y2={178}
              className="stroke-slate-200 dark:stroke-slate-800"
              strokeWidth="1"
            />
            <text
              x={padL - 6}
              y={scoreZeroY + 3}
              textAnchor="end"
              className="fill-slate-500 font-mono text-[8.5px] dark:fill-slate-400"
            >
              0σ
            </text>
            <text
              x={padL}
              y={scoreTop - 2}
              className="fill-slate-500 font-mono text-[8.5px] dark:fill-slate-400"
            >
              橫截面因子強度 (Z-Score)
            </text>

            {/* Factor Z-score Zero Line */}
            <line
              x1={padL}
              y1={scoreZeroY}
              x2={640 - padR}
              y2={scoreZeroY}
              className="stroke-slate-300 dark:stroke-slate-700"
              strokeWidth="1"
            />

            {/* Factor Z-score Bars */}
            {signalPanel.zScores.map((row, d) => {
              const z = row[assetIdx] ?? 0;
              const bx = dayToX(d) - barW / 2;
              const h = Math.max(2, (Math.min(2.6, Math.abs(z)) / 2.6) * scoreHalfH);
              const by = z >= 0 ? scoreZeroY - h : scoreZeroY;
              const isSelected = d === dayOffset;
              const fillClass =
                z >= 0
                  ? isSelected
                    ? 'fill-emerald-600 dark:fill-emerald-400'
                    : 'fill-emerald-500/75 dark:fill-emerald-500/65'
                  : isSelected
                  ? 'fill-red-600 dark:fill-red-400'
                  : 'fill-red-500/75 dark:fill-red-500/65';
              return (
                <rect
                  key={`zbar-${d}`}
                  x={bx}
                  y={by}
                  width={barW}
                  height={h}
                  rx="1.5"
                  className={fillClass}
                />
              );
            })}

            {/* Active Day Cursor & Dot */}
            <line
              x1={activeX}
              y1={priceTop - 2}
              x2={activeX}
              y2={252}
              className="stroke-sky-600/70 dark:stroke-sky-400/70"
              strokeWidth="1.2"
              strokeDasharray="2 2"
            />
            <circle
              cx={activeX}
              cy={activeY}
              r="4"
              className="fill-sky-600 stroke-white dark:fill-sky-400 dark:stroke-slate-900"
              strokeWidth="1.5"
            />

            {/* Date Ticks */}
            {dateTickIndices.map((d) => (
              <text
                key={`dt-${d}`}
                x={dayToX(d)}
                y={270}
                textAnchor={d === 0 ? 'start' : d === totalDays - 1 ? 'end' : 'middle'}
                className="fill-slate-500 font-mono text-[9px] dark:fill-slate-400"
              >
                {signalPanel.dates[d]?.slice(5)}
              </text>
            ))}

            {/* Interactive Day Hit Columns */}
            {signalPanel.dates.map((dateStr, d) => {
              const cx = dayToX(d);
              const hitW = Math.max(8, barSlotW);
              return (
                <rect
                  key={`hit-${dateStr}`}
                  data-testid={`day-hit-${d}`}
                  x={cx - hitW / 2}
                  y={priceTop - 4}
                  width={hitW}
                  height={244}
                  fill="transparent"
                  className="cursor-pointer"
                  onClick={() => setDayOffset(d)}
                >
                  <title>{dateStr}</title>
                </rect>
              );
            })}
          </svg>
        </div>

        {/* Chart B: Cross-Sectional 15-Instrument Factor Ranking Snapshot */}
        <div className="flex flex-col justify-between rounded-lg border border-slate-200 bg-slate-50/60 p-2.5 dark:border-slate-800 dark:bg-slate-950/50 lg:col-span-5">
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <span className="font-semibold text-slate-800 dark:text-slate-200">
              {activeDate} 全市場 15 檔因子排序快照
            </span>
            <span className="font-mono text-[10.5px] text-slate-500 dark:text-slate-400">
              點擊標的切換主圖
            </span>
          </div>

          <div className="mt-1.5 grid grid-cols-[24px_142px_1fr_28px_50px] items-center gap-1.5 border-b border-slate-200 pb-1 text-[10px] font-medium text-slate-500 dark:border-slate-800 dark:text-slate-400">
            <span>名次</span>
            <span>金融商品 · 產業</span>
            <span className="text-center">因子強度 (Z)</span>
            <span className="text-center">分組</span>
            <span className="text-right">次日報酬</span>
          </div>

          <div className="mt-1 space-y-0.5 text-[11px] tabular-nums">
            {crossSectionRows.map((row) => {
              const isSelected = row.idx === assetIdx;
              const barPct = Math.min(50, (Math.abs(row.zScore) / 2.5) * 50);
              return (
                <button
                  key={row.meta.ticker}
                  type="button"
                  data-testid={`cs-row-${row.meta.ticker}`}
                  onClick={() => setAssetIdx(row.idx)}
                  className={`grid w-full grid-cols-[24px_142px_1fr_28px_50px] items-center gap-1.5 rounded px-1 py-0.5 text-left transition-colors cursor-pointer ${
                    isSelected
                      ? 'bg-sky-100/90 text-slate-900 dark:bg-sky-950/70 dark:text-slate-100'
                      : 'hover:bg-slate-200/60 text-slate-700 dark:text-slate-300 dark:hover:bg-slate-800/60'
                  }`}
                >
                  <span className="font-mono text-[10.5px] text-slate-500 dark:text-slate-400">
                    #{row.rank}
                  </span>

                  <span className="flex items-center justify-between gap-1 truncate">
                    <span className="truncate">
                      <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                        {row.meta.ticker}
                      </span>{' '}
                      <span className="text-[10px] text-slate-600 dark:text-slate-300">
                        {row.meta.name}
                      </span>
                    </span>
                    <span className="shrink-0 text-[9.5px] text-slate-400 dark:text-slate-500">
                      {row.meta.sector}
                    </span>
                  </span>

                  {/* Center-zero factor score bar */}
                  <div className="relative h-2.5 w-full overflow-hidden rounded-sm bg-slate-200/80 dark:bg-slate-800">
                    <div className="absolute inset-y-0 left-1/2 w-px bg-slate-400/70 dark:bg-slate-600" />
                    <div
                      style={{
                        left: row.zScore >= 0 ? '50%' : `${50 - barPct}%`,
                        width: `${Math.max(2, barPct)}%`,
                      }}
                      className={`absolute inset-y-0.5 rounded-xs ${
                        row.zScore >= 0
                          ? 'bg-emerald-500 dark:bg-emerald-400'
                          : 'bg-red-500 dark:bg-red-400'
                      }`}
                    />
                  </div>

                  <span
                    className={`text-center font-mono text-[10px] font-semibold ${
                      row.bucket === 5
                        ? 'text-emerald-700 dark:text-emerald-400'
                        : row.bucket === 1
                        ? 'text-red-600 dark:text-red-400'
                        : 'text-slate-500 dark:text-slate-400'
                    }`}
                  >
                    Q{row.bucket}
                  </span>

                  <span
                    className={`text-right font-mono text-[10.5px] font-semibold ${
                      row.nextRetPct >= 0
                        ? 'text-emerald-700 dark:text-emerald-400'
                        : 'text-red-600 dark:text-red-400'
                    }`}
                  >
                    {row.nextRetPct >= 0 ? '+' : ''}
                    {row.nextRetPct.toFixed(2)}%
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
}

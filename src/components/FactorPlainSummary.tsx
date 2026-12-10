import { CheckCircle2, MinusCircle, TrendingDown, TrendingUp } from 'lucide-react';
import { ASSET_UNIVERSE, FactorMetrics, FactorSignalPanel } from '../rl/factorMining';
import { FeatureImportance } from '../rl/dlFactorMining';

interface FactorPlainSummaryProps {
  method: 'rl' | 'dl';
  metrics: FactorMetrics;
  signalPanel: FactorSignalPanel;
  selectedAssetIdx: number;
  activeDayOffset: number;
  onSelectAssetIdx: (idx: number) => void;
  // RL context
  rpn?: string[];
  formula?: string;
  // DL context
  epoch?: number;
  featureImportances?: FeatureImportance[];
}

const FEATURE_PLAIN_NAME: Record<string, string> = {
  'C-VWAP': '收盤與均價(VWAP)偏離',
  'C-MA5': '股價與5日均線乖離',
  Ret1d: '昨日單日漲跌幅',
  TS_Std5: '近5日價格波動率',
  'ΔVol3': '近3日成交量變化',
  Rank5: '5日均線強弱排名',
};

function describeRlRulePlainly(rpn: string[], rankIc: number): string {
  const hasClose = rpn.includes('close');
  const hasVwap = rpn.includes('vwap');
  const hasMean = rpn.includes('ts_mean');
  const hasStd = rpn.includes('ts_std');
  const hasVol = rpn.includes('vol');
  const isNegative = rankIc < 0;

  if (hasVwap && hasClose) {
    return isNegative
      ? '比較當日收盤價與成交均價（VWAP）：當價格顯著高於均價時反而容易回檔。'
      : '尋找「收盤價低於當日均價（VWAP）較多」的標的，捕捉短線超跌反彈機會。';
  }
  if (hasMean && hasClose) {
    return isNegative
      ? '比較股價與 5 日均線位置：短線漲多乖離過大時，隔日較容易出現獲利了結賣壓。'
      : '挑選「股價低於 5 日均線較多」的落後股，押注價格向短期均線均值回歸。';
  }
  if (hasStd || hasVol) {
    return '結合近 5 日價格波動幅度與成交量縮放，避開高波動雜訊、挑選量價較穩定的股票。';
  }
  return '透過歷史量價特徵組合評分，將 15 檔美股由強到弱排序以挑出隔日漲幅領先標的。';
}

function describeDlRulePlainly(
  importances: FeatureImportance[],
  epoch: number
): string {
  if (importances.length === 0) {
    return '神經網路綜合 6 項每日量價特徵，計算每檔股票隔日上漲的相對強弱分數。';
  }
  const sorted = [...importances].sort((a, b) => b.sharePct - a.sharePct);
  const top1 = sorted[0];
  const top2 = sorted[1];
  const name1 = FEATURE_PLAIN_NAME[top1.label] ?? top1.label;
  const name2 = top2 ? FEATURE_PLAIN_NAME[top2.label] ?? top2.label : '';

  if (epoch === 0) {
    return '模型尚未訓練（權重為隨機初始值），請點擊「+10 輪」或「自動訓練」開始學習量價規律。';
  }
  if (top2) {
    return `模型主要依據「${name1}」(${top1.sharePct.toFixed(0)}%) 與「${name2}」(${top2.sharePct.toFixed(0)}%)，自動加權選出隔日較強勢的標的。`;
  }
  return `模型目前最看重「${name1}」(${top1.sharePct.toFixed(0)}%) 來評估隔日漲跌機率。`;
}

export function FactorPlainSummary({
  method,
  metrics,
  signalPanel,
  selectedAssetIdx,
  activeDayOffset,
  onSelectAssetIdx,
  rpn = [],
  formula,
  epoch = 0,
  featureImportances = [],
}: FactorPlainSummaryProps) {
  const totalDays = signalPanel.dates.length;
  const safeDay = Math.min(Math.max(0, activeDayOffset), Math.max(0, totalDays - 1));
  const safeAsset = Math.min(
    Math.max(0, selectedAssetIdx),
    Math.max(0, ASSET_UNIVERSE.length - 1)
  );

  const assetMeta = ASSET_UNIVERSE[safeAsset];
  const activeDate = signalPanel.dates[safeDay] ?? '';
  const activeRank = signalPanel.ranks[safeDay]?.[safeAsset] ?? 1;
  const activeBucket = signalPanel.buckets[safeDay]?.[safeAsset] ?? 3;
  const activeNextRet = signalPanel.nextRetPct[safeDay]?.[safeAsset] ?? 0;

  const absRankIc = Math.abs(metrics.rankIc);
  const isStrong = absRankIc >= 0.2;
  const isUseful = absRankIc >= 0.08 && absRankIc < 0.2;

  const finalEq = metrics.equityCurve[metrics.equityCurve.length - 1] ?? 1;
  const finalCapitalWan = finalEq * 100;
  const cumRetPct = (finalEq - 1) * 100;
  const q1 = metrics.quantiles[0] ?? 0;
  const q5 = metrics.quantiles[4] ?? 0;
  const evalDaysCount = Math.max(1, metrics.equityCurve.length - 1);

  const ruleText =
    method === 'rl'
      ? describeRlRulePlainly(rpn, metrics.rankIc)
      : describeDlRulePlainly(featureImportances, epoch);

  const dayRanking = ASSET_UNIVERSE.map((meta, idx) => ({
    idx,
    meta,
    rank: signalPanel.ranks[safeDay]?.[idx] ?? idx + 1,
    bucket: signalPanel.buckets[safeDay]?.[idx] ?? 3,
    nextRetPct: signalPanel.nextRetPct[safeDay]?.[idx] ?? 0,
  })).sort((a, b) => a.rank - b.rank);

  const topPicks = dayRanking.slice(0, 3);
  const avoidPicks = dayRanking.slice(-3).reverse();

  const directionMatched =
    (activeBucket === 5 && activeNextRet > 0) ||
    (activeBucket === 1 && activeNextRet < 0);

  return (
    <section
      data-testid="factor-plain-summary"
      aria-label="白話實戰結果總覽"
      className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900"
    >
      {/* Top Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-3 py-2 dark:border-slate-800">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            最簡單看懂的結果摘要
          </h2>
          <span className="text-slate-400 dark:text-slate-600" aria-hidden="true">
            ·
          </span>
          <span className="text-slate-600 dark:text-slate-400">
            {method === 'rl'
              ? `目前公式：${formula ?? ''}`
              : `神經模型進度：第 ${epoch} 輪訓練（樣本外實測 ${evalDaysCount} 日）`}
          </span>
        </div>

        <div className="flex items-center gap-1.5 text-xs font-semibold">
          {isStrong ? (
            <span className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-400">
              <CheckCircle2 className="h-3.5 w-3.5" />
              <span>實戰有效：能明顯區分強弱股</span>
            </span>
          ) : isUseful ? (
            <span className="inline-flex items-center gap-1 text-sky-700 dark:text-sky-400">
              <TrendingUp className="h-3.5 w-3.5" />
              <span>具參考性：勝率略高於隨機</span>
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 text-amber-700 dark:text-amber-400">
              <MinusCircle className="h-3.5 w-3.5" />
              <span>訊號尚弱：建議點擊訓練更新模型</span>
            </span>
          )}
        </div>
      </div>

      {/* 4-Column Plain Language Grid */}
      <div className="grid grid-cols-1 divide-y divide-slate-200 dark:divide-slate-800 md:grid-cols-2 lg:grid-cols-4 lg:divide-x lg:divide-y-0">
        {/* 1. Plain-language insight */}
        <div className="p-3">
          <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            1. AI 找到什麼買賣規律？
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-800 dark:text-slate-200">
            {ruleText}
          </p>
        </div>

        {/* 2. Plain money outcome */}
        <div className="p-3 tabular-nums">
          <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            2. 照這套方法模擬 100 萬本金
          </div>
          <div className="mt-1 flex flex-wrap items-baseline gap-2">
            <span className="font-mono text-base font-bold text-slate-900 dark:text-slate-100">
              期末 {finalCapitalWan.toFixed(1)} 萬
            </span>
            <span
              data-testid="summary-cum-return"
              className={`font-mono text-xs font-semibold ${
                cumRetPct >= 0
                  ? 'text-emerald-700 dark:text-emerald-400'
                  : 'text-red-600 dark:text-red-400'
              }`}
            >
              ({cumRetPct >= 0 ? '+' : ''}
              {cumRetPct.toFixed(1)}% · {evalDaysCount}日)
            </span>
          </div>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
            挑前 3 名平均隔日{' '}
            <strong
              className={
                q5 >= 0
                  ? 'font-mono text-emerald-700 dark:text-emerald-400'
                  : 'font-mono text-red-600 dark:text-red-400'
              }
            >
              {q5 >= 0 ? '+' : ''}
              {q5.toFixed(2)}%
            </strong>{' '}
            vs 後 3 名{' '}
            <strong
              className={
                q1 >= 0
                  ? 'font-mono text-emerald-700 dark:text-emerald-400'
                  : 'font-mono text-red-600 dark:text-red-400'
              }
            >
              {q1 >= 0 ? '+' : ''}
              {q1.toFixed(2)}%
            </strong>
          </p>
        </div>

        {/* 3. Direct action on current reference ticker */}
        <div className="p-3 tabular-nums">
          <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            3. 對「{assetMeta.ticker} {assetMeta.name}」的結論 ({activeDate})
          </div>
          <div className="mt-1 flex items-center gap-1.5">
            {activeBucket === 5 ? (
              <span
                data-testid="summary-asset-verdict"
                className="inline-flex items-center gap-1 text-sm font-bold text-emerald-700 dark:text-emerald-400"
              >
                <TrendingUp className="h-4 w-4" />
                建議買進（前段強勢組）
              </span>
            ) : activeBucket === 1 ? (
              <span
                data-testid="summary-asset-verdict"
                className="inline-flex items-center gap-1 text-sm font-bold text-red-600 dark:text-red-400"
              >
                <TrendingDown className="h-4 w-4" />
                建議避開 / 放空（後段弱勢組）
              </span>
            ) : (
              <span
                data-testid="summary-asset-verdict"
                className="inline-flex items-center gap-1 text-sm font-bold text-slate-800 dark:text-slate-200"
              >
                <MinusCircle className="h-4 w-4 text-slate-500" />
                建議觀望持有（中段中性組）
              </span>
            )}
          </div>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
            當日排第 <strong className="font-mono text-slate-900 dark:text-slate-100">{activeRank}/15</strong> 名，隔天真實漲跌{' '}
            <strong
              className={`font-mono ${
                activeNextRet >= 0
                  ? 'text-emerald-700 dark:text-emerald-400'
                  : 'text-red-600 dark:text-red-400'
              }`}
            >
              {activeNextRet >= 0 ? '+' : ''}
              {activeNextRet.toFixed(2)}%
            </strong>
            {(activeBucket === 5 || activeBucket === 1) && (
              <span> · {directionMatched ? '方向吻合' : '單日雜訊反轉'}</span>
            )}
          </p>
        </div>

        {/* 4. Top 3 buy & bottom 3 avoid on selected day */}
        <div className="p-3 tabular-nums">
          <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            4. {activeDate} 直接選股名單（點擊切換）
          </div>
          <div className="mt-1.5 space-y-1.5 text-[11px]">
            <div className="flex flex-wrap items-center gap-1">
              <span className="font-semibold text-emerald-700 dark:text-emerald-400">
                優先買進：
              </span>
              {topPicks.map((item) => (
                <button
                  key={`buy-${item.meta.ticker}`}
                  type="button"
                  data-testid={`summary-pick-${item.meta.ticker}`}
                  onClick={() => onSelectAssetIdx(item.idx)}
                  className={`rounded border px-1.5 py-0.5 font-mono font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    item.idx === safeAsset
                      ? 'border-sky-500 bg-sky-50 text-sky-800 dark:border-sky-400 dark:bg-sky-950/60 dark:text-sky-200'
                      : 'border-slate-200 bg-slate-50 text-slate-800 hover:border-emerald-400 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
                  }`}
                >
                  {item.meta.ticker}
                </button>
              ))}
            </div>
            <div className="flex flex-wrap items-center gap-1">
              <span className="font-semibold text-red-600 dark:text-red-400">
                建議避開：
              </span>
              {avoidPicks.map((item) => (
                <button
                  key={`avoid-${item.meta.ticker}`}
                  type="button"
                  data-testid={`summary-avoid-${item.meta.ticker}`}
                  onClick={() => onSelectAssetIdx(item.idx)}
                  className={`rounded border px-1.5 py-0.5 font-mono font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    item.idx === safeAsset
                      ? 'border-sky-500 bg-sky-50 text-sky-800 dark:border-sky-400 dark:bg-sky-950/60 dark:text-sky-200'
                      : 'border-slate-200 bg-slate-50 text-slate-800 hover:border-red-400 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
                  }`}
                >
                  {item.meta.ticker}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

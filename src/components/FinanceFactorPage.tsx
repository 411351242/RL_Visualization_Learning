import { useEffect, useMemo, useState } from 'react';
import { FastForward, Pause, Play, RotateCcw, StepForward } from 'lucide-react';
import {
  DiscoveredFactor,
  FACTOR_TOKENS,
  FactorMiningState,
  RewardObjective,
  computeCombinedPoolMetrics,
  createInitialFactorMiningState,
  evaluateFactorSignalPanel,
  getPolicyDistribution,
  rpnToInfix,
  runFactorMiningEpisodes,
  stepFactorMining,
} from '../rl/factorMining';
import { DlFinanceFactorPanel } from './DlFinanceFactorPanel';
import { FactorPlainSummary } from './FactorPlainSummary';
import { InstrumentReferenceVisualizer } from './InstrumentReferenceVisualizer';

export type FinanceMethod = 'rl' | 'dl';

interface FinanceFactorPageProps {
  method?: FinanceMethod;
}

type MdpAspect = 'state' | 'action' | 'env' | 'reward';

const MDP_EXPLANATIONS: Record<
  MdpAspect,
  { title: string; formula: string; detail: string; note: string }
> = {
  state: {
    title: '狀態 State：已生成前綴序列',
    formula: 's_t = [tok_1, tok_2, ..., tok_t],  d_t = stack_depth',
    detail:
      '將因子公式拆解為逆波蘭表示法（RPN）Token 序列。當前狀態包含已選定的運算子與特徵序列，以及語法堆疊深度 d_t，用來判斷距離完整樹結構尚缺多少運算元。',
    note: '與網格座標不同，金融因子挖掘的狀態空間是由運算樹的組裝進度所構成的序列狀態。',
  },
  action: {
    title: '動作 Action：受語法遮罩約束的詞元選擇',
    formula: 'a_t ~ π_θ(a | s_t) ⊙ Mask(d_t, t)',
    detail:
      '策略網路從詞表（收盤價、均價、成交量、報酬率、時間序列與橫截面運算子）中挑選下一個節點。語法遮罩 Mask 會自動屏蔽會造成堆疊下溢或無法閉合的動作，確保每條路徑皆為合法數學式。',
    note: '動作決定運算樹如何展開：選特徵會使堆疊 +1，選雙元運算子會合併兩個子樹使堆疊 -1。',
  },
  env: {
    title: '環境 Environment：橫截面張量計算與回測引擎',
    formula: 'F = Eval(Tree) ∈ ℝ^(T×N),  r_{t+1} ∈ ℝ^(T×N)',
    detail:
      '當 RPN 堆疊收斂為 1 時，環境將運算樹編譯為矩陣運算，對全市場 N 檔資產、T 個交易日進行時間序列滾動計算與橫截面標準化，並與下一期報酬率對齊計算預測績效。',
    note: '每次完整組裝一條因子公式並完成歷史切片回測，即構成強化學習的一個回合（Episode）。',
  },
  reward: {
    title: '獎勵 Reward：資訊係數、換手率與邊際增量',
    formula: 'R = |RankIC(F, r_{t+1})| - λ₁·Turnover - λ₂·Length',
    detail:
      '不同於傳統遺傳規劃的隨機突變，RL 依據策略梯度（如 PPO / REINFORCE）將迴測後的 RankIC 與成本懲罰轉為優勢函數 A_t，提高高預測力運算子組合的取樣機率。',
    note: '進階架構（如 AlphaGen）進一步以加入因子庫後的「組合邊際 IC 增量」作為獎勵，避免挖掘重複因子。',
  },
};

const OBJECTIVE_LABELS: { id: RewardObjective; label: string }[] = [
  { id: 'rank_ic', label: 'RankIC 最大化' },
  { id: 'ic_turnover', label: 'IC 扣減換手率' },
  { id: 'marginal_pool', label: '組合邊際增量' },
];

interface AstNode {
  label: string;
  category: 'feature' | 'op';
  children: AstNode[];
}

function buildAstFromRpn(rpn: string[]): AstNode | null {
  const tokenMap = Object.fromEntries(FACTOR_TOKENS.map((t) => [t.id, t]));
  const stack: AstNode[] = [];
  for (const id of rpn) {
    const tok = tokenMap[id];
    if (!tok) continue;
    if (tok.arity === 0) {
      stack.push({ label: tok.label, category: 'feature', children: [] });
    } else if (tok.arity === 1) {
      const child = stack.pop();
      if (!child) return null;
      stack.push({ label: tok.label, category: 'op', children: [child] });
    } else {
      const right = stack.pop();
      const left = stack.pop();
      if (!left || !right) return null;
      stack.push({ label: tok.label, category: 'op', children: [left, right] });
    }
  }
  return stack.length === 1 ? stack[0] : null;
}

interface PositionedNode {
  x: number;
  y: number;
  label: string;
  category: 'feature' | 'op';
  parentX?: number;
  parentY?: number;
}

function layoutAstTree(root: AstNode | null): PositionedNode[] {
  if (!root) return [];
  const result: PositionedNode[] = [];

  const measureWidth = (node: AstNode): number => {
    if (node.children.length === 0) return 1;
    return node.children.reduce((s, c) => s + measureWidth(c), 0);
  };

  const getMaxDepth = (node: AstNode): number => {
    if (node.children.length === 0) return 1;
    return 1 + Math.max(...node.children.map(getMaxDepth));
  };

  const maxDepth = Math.max(2, getMaxDepth(root));
  const ySpan = 132;
  const yStart = 24;

  const walk = (
    node: AstNode,
    xMin: number,
    xMax: number,
    depth: number,
    parentX?: number,
    parentY?: number
  ) => {
    const x = (xMin + xMax) / 2;
    const y = yStart + (depth / Math.max(1, maxDepth - 1)) * ySpan;
    result.push({
      x,
      y,
      label: node.label,
      category: node.category,
      parentX,
      parentY,
    });
    if (node.children.length === 0) return;
    const totalW = node.children.reduce((s, c) => s + measureWidth(c), 0);
    let cursor = xMin;
    for (const child of node.children) {
      const w = measureWidth(child);
      const nextCursor = cursor + ((xMax - xMin) * w) / totalW;
      walk(child, cursor, nextCursor, depth + 1, x, y);
      cursor = nextCursor;
    }
  };

  walk(root, 24, 336, 0);
  return result;
}

export function FinanceFactorPage({ method = 'rl' }: FinanceFactorPageProps) {

  const [mining, setMining] = useState<FactorMiningState>(() =>
    createInitialFactorMiningState()
  );
  const [mdpAspect, setMdpAspect] = useState<MdpAspect>('state');
  const [isAutoMining, setIsAutoMining] = useState(false);
  const [selectedAssetIdx, setSelectedAssetIdx] = useState(0);
  const [activeDayOffset, setActiveDayOffset] = useState(34);

  const selectedFactor: DiscoveredFactor = useMemo(() => {
    return (
      mining.discovered.find((f) => f.id === mining.selectedFactorId) ??
      mining.discovered[0]
    );
  }, [mining.discovered, mining.selectedFactorId]);

  const policyEntries = useMemo(
    () =>
      getPolicyDistribution(
        mining.logits,
        mining.stackDepth,
        mining.currentRpn.length,
        mining.maxLength
      ),
    [mining.logits, mining.stackDepth, mining.currentRpn.length, mining.maxLength]
  );

  const astNodes = useMemo(
    () => layoutAstTree(buildAstFromRpn(selectedFactor.rpn)),
    [selectedFactor.rpn]
  );

  const poolSummary = useMemo(
    () => computeCombinedPoolMetrics(mining.discovered),
    [mining.discovered]
  );

  const signalPanel = useMemo(
    () => evaluateFactorSignalPanel(selectedFactor.rpn),
    [selectedFactor.rpn]
  );

  useEffect(() => {
    if (!isAutoMining) return;
    const timer = window.setInterval(() => {
      setMining((prev) => stepFactorMining(prev));
    }, 150);
    return () => window.clearInterval(timer);
  }, [isAutoMining]);

  const handleStep = () => {
    setIsAutoMining(false);
    setMining((prev) => stepFactorMining(prev));
  };

  const handleBurst = () => {
    setIsAutoMining(false);
    setMining((prev) => runFactorMiningEpisodes(prev, 10));
  };

  const handleToggleAuto = () => {
    setIsAutoMining((prev) => !prev);
  };

  const handleReset = () => {
    setIsAutoMining(false);
    setMining(createInitialFactorMiningState());
  };

  const handleObjectiveChange = (objective: RewardObjective) => {
    setMining((prev) => ({ ...prev, objective }));
  };

  const handleToggleInclude = (id: string) => {
    setMining((prev) => ({
      ...prev,
      discovered: prev.discovered.map((f) =>
        f.id === id ? { ...f, included: !f.included } : f
      ),
    }));
  };

  const activeMdp = MDP_EXPLANATIONS[mdpAspect];
  const tokenMap = useMemo(
    () => Object.fromEntries(FACTOR_TOKENS.map((t) => [t.id, t])),
    []
  );

  // Backtest chart paths
  const equityData = selectedFactor.metrics.equityCurve;
  const minEq = Math.min(...equityData, 0.96);
  const maxEq = Math.max(...equityData, 1.04);
  const eqRange = Math.max(0.02, maxEq - minEq);
  const equityPath = equityData
    .map((v, i) => {
      const x = 10 + (i / Math.max(1, equityData.length - 1)) * 280;
      const y = 76 - ((v - minEq) / eqRange) * 64;
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');

  const icData = mining.icHistory;
  const maxIc = Math.max(0.4, ...icData.map((d) => Math.max(d.bestIc, d.currentIc)));
  const bestIcPath = icData
    .map((d, i) => {
      const x = 10 + (i / Math.max(1, icData.length - 1)) * 280;
      const y = 76 - (d.bestIc / maxIc) * 64;
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');
  const curIcPath = icData
    .map((d, i) => {
      const x = 10 + (i / Math.max(1, icData.length - 1)) * 280;
      const y = 76 - (d.currentIc / maxIc) * 64;
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');

  const maxAbsQuantile = Math.max(
    0.5,
    ...selectedFactor.metrics.quantiles.map((q) => Math.abs(q))
  );

  return (
    <div data-testid="finance-alpha-page" className="space-y-3">
      {method === 'dl' ? (
        <DlFinanceFactorPanel />
      ) : (
      <>
      {/* Plain-Language Easy-to-Read Verdict Summary */}
      <FactorPlainSummary
        method="rl"
        metrics={selectedFactor.metrics}
        signalPanel={signalPanel}
        selectedAssetIdx={selectedAssetIdx}
        activeDayOffset={activeDayOffset}
        onSelectAssetIdx={setSelectedAssetIdx}
        rpn={selectedFactor.rpn}
        formula={selectedFactor.formula}
      />

      {/* Row 1: 3-Column Core Architecture (Principles + Interactive Sandbox + Backtest Verification) */}
      <div className="grid grid-cols-1 items-stretch gap-3 lg:grid-cols-12">
        {/* Col 1: RL Factor Mining Principle & AST Structure */}
        <section
          aria-label="RL 金融因子挖掘原理"
          className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 lg:col-span-4"
        >
          <div>
            <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
              <h1 className="font-display text-sm sm:text-base font-semibold text-slate-900 dark:text-slate-100">
                RL 金融因子挖掘原理
              </h1>
              <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                MDP 序列生成
              </span>
            </div>

            <p className="mt-2 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
              在量化投資中，Alpha 因子是用於預測未來橫截面報酬的數學運算式。強化學習將「寫出公式」轉化為序列決策問題：由策略網路逐步挑選量價特徵與運算子，依歷史回測的資訊係數（IC）更新策略權重，自動搜尋未過度擬合的因子組合。
            </p>

            {/* 4-Part MDP Interactive Selector */}
            <div
              role="tablist"
              aria-label="MDP 要素切換"
              className="mt-2.5 grid grid-cols-4 gap-1 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800"
            >
              {(
                [
                  { id: 'state', label: '狀態' },
                  { id: 'action', label: '動作' },
                  { id: 'env', label: '環境' },
                  { id: 'reward', label: '獎勵' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={mdpAspect === tab.id}
                  onClick={() => setMdpAspect(tab.id)}
                  className={`rounded-md px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    mdpAspect === tab.id
                      ? 'bg-sky-600 text-white'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-300 dark:hover:text-white'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <div className="mt-2 rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 dark:border-slate-800 dark:bg-slate-950/60">
              <h2 className="font-display text-xs font-semibold text-slate-900 dark:text-slate-100">
                {activeMdp.title}
              </h2>
              <div className="mt-1.5 rounded bg-slate-900 px-2.5 py-1.5 font-mono text-[11px] text-sky-300 dark:bg-slate-950">
                {activeMdp.formula}
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                {activeMdp.detail}
              </p>
              <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                {activeMdp.note}
              </p>
            </div>
          </div>

          {/* Expression AST Tree Visualization */}
          <div className="mt-2.5">
            <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
              <span>當前檢視因子語法樹</span>
              <span className="font-mono text-slate-700 dark:text-slate-300">
                RPN 長度 {selectedFactor.rpn.length}
              </span>
            </div>
            <div className="mt-1 rounded-lg border border-slate-200 bg-slate-50/70 p-1.5 dark:border-slate-800 dark:bg-slate-950/60">
              <svg
                viewBox="0 0 360 176"
                className="block h-auto w-full"
                role="img"
                aria-label="因子公式語法樹"
              >
                {astNodes.map((n, idx) =>
                  n.parentX !== undefined && n.parentY !== undefined ? (
                    <line
                      key={`edge-${idx}`}
                      x1={n.parentX}
                      y1={n.parentY}
                      x2={n.x}
                      y2={n.y}
                      className="stroke-slate-300 dark:stroke-slate-700"
                      strokeWidth="1.5"
                    />
                  ) : null
                )}
                {astNodes.map((n, idx) => (
                  <g key={`node-${idx}`}>
                    <rect
                      x={n.x - 32}
                      y={n.y - 12}
                      width="64"
                      height="24"
                      rx="5"
                      className={
                        n.category === 'op'
                          ? 'fill-sky-50 stroke-sky-500 dark:fill-sky-950 dark:stroke-sky-500'
                          : 'fill-emerald-50 stroke-emerald-600 dark:fill-emerald-950 dark:stroke-emerald-500'
                      }
                      strokeWidth="1.3"
                    />
                    <text
                      x={n.x}
                      y={n.y + 4}
                      textAnchor="middle"
                      className={`font-mono text-[10px] font-semibold ${
                        n.category === 'op'
                          ? 'fill-sky-900 dark:fill-sky-200'
                          : 'fill-emerald-900 dark:fill-emerald-200'
                      }`}
                    >
                      {n.label}
                    </text>
                  </g>
                ))}
              </svg>
            </div>
          </div>
        </section>

        {/* Col 2: Interactive RL Policy Token Sampling Sandbox */}
        <section
          aria-label="互動式因子挖掘沙盒"
          className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 lg:col-span-4"
        >
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
              <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                策略網路因子挖掘沙盒
              </h2>
              <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                輪次 #{mining.episode} · 堆疊 {mining.stackDepth}
              </span>
            </div>

            {/* Sandbox Controls */}
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                data-testid="finance-auto-btn"
                onClick={handleToggleAuto}
                className={`inline-flex items-center gap-1 rounded-lg px-3 py-1 text-xs font-medium text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  isAutoMining
                    ? 'bg-amber-600 hover:bg-amber-700'
                    : 'bg-sky-600 hover:bg-sky-700'
                }`}
              >
                {isAutoMining ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                <span>{isAutoMining ? '暫停' : '自動挖掘'}</span>
              </button>
              <button
                type="button"
                data-testid="finance-step-btn"
                onClick={handleStep}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <StepForward className="h-3.5 w-3.5" />
                <span>單步組裝</span>
              </button>
              <button
                type="button"
                data-testid="finance-burst-btn"
                onClick={handleBurst}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <FastForward className="h-3.5 w-3.5 text-sky-600 dark:text-sky-400" />
                <span>+10 輪</span>
              </button>
              <button
                type="button"
                onClick={handleReset}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span>重置</span>
              </button>
            </div>

            {/* Reward Objective Switcher */}
            <div className="mt-2">
              <div className="mb-1 text-[11px] font-medium text-slate-600 dark:text-slate-400">
                獎勵函數目標
              </div>
              <div className="grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
                {OBJECTIVE_LABELS.map((obj) => (
                  <button
                    key={obj.id}
                    type="button"
                    onClick={() => handleObjectiveChange(obj.id)}
                    className={`rounded-md px-1.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      mining.objective === obj.id
                        ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-slate-100'
                        : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                    }`}
                  >
                    {obj.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Live RPN Sequence Assembly Buffer */}
            <div className="mt-2.5 rounded-lg border border-slate-200 bg-slate-50 p-2 dark:border-slate-800 dark:bg-slate-950/60">
              <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
                <span>正在組裝的 RPN 狀態序列</span>
                <span className="font-mono tabular-nums">
                  {mining.currentRpn.length}/{mining.maxLength}
                </span>
              </div>
              <div className="mt-1.5 flex min-h-[28px] flex-wrap items-center gap-1 font-mono text-[11px]">
                {mining.currentRpn.length === 0 ? (
                  <span className="text-slate-500 dark:text-slate-400">
                    等待從起始狀態採樣特徵節點
                  </span>
                ) : (
                  mining.currentRpn.map((id, i) => (
                    <span
                      key={`${id}-${i}`}
                      className="rounded border border-sky-300 bg-white px-1.5 py-0.5 font-semibold text-sky-800 dark:border-sky-800 dark:bg-slate-900 dark:text-sky-300"
                    >
                      {tokenMap[id]?.label ?? id}
                    </span>
                  ))
                )}
              </div>
              {mining.currentRpn.length > 0 && (
                <div className="mt-1 font-mono text-[11px] text-slate-600 dark:text-slate-400 truncate">
                  式：{rpnToInfix(mining.currentRpn)}
                </div>
              )}
            </div>
          </div>

          {/* Live Policy Action Probabilities + Masking */}
          <div className="mt-2.5">
            <div className="mb-1 flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-400">
              <span>策略輸出機率 π_θ(a | s_t)</span>
              <span>灰階表示語法遮罩</span>
            </div>
            <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] tabular-nums">
              {policyEntries.map(({ token, probability }) => {
                const isMasked = probability <= 1e-6;
                const pct = Math.round(probability * 100);
                return (
                  <div
                    key={token.id}
                    className={`rounded border px-2 py-1 ${
                      isMasked
                        ? 'border-slate-200/60 bg-slate-50 text-slate-400 opacity-55 dark:border-slate-800/60 dark:bg-slate-950/40 dark:text-slate-600'
                        : 'border-slate-200 bg-white text-slate-800 dark:border-slate-800 dark:bg-slate-950/70 dark:text-slate-200'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="truncate font-semibold">{token.label}</span>
                      <span>{isMasked ? '遮罩' : `${pct}%`}</span>
                    </div>
                    <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                      <div
                        style={{
                          transform: `scaleX(${Math.max(0.02, probability)})`,
                          transformOrigin: 'left center',
                        }}
                        className={`h-full w-full rounded-full transition-transform duration-150 ${
                          isMasked
                            ? 'bg-slate-300 dark:bg-slate-700'
                            : token.category === 'feature'
                            ? 'bg-emerald-500'
                            : 'bg-sky-500'
                        }`}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        {/* Col 3: Factor Cross-Sectional Backtest & Verification */}
        <section
          aria-label="因子回測驗證"
          className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 lg:col-span-4"
        >
          <div>
            <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
              <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                橫截面回測與效度驗證
              </h2>
              <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                42 日 × 15 檔資產
              </span>
            </div>

            <div className="mt-2 rounded-lg border border-slate-200 bg-slate-900 px-2.5 py-2 font-mono text-xs text-emerald-300 dark:border-slate-800 dark:bg-slate-950">
              <div className="text-[10px] text-slate-400">檢視因子算式</div>
              <div className="mt-0.5 break-all font-semibold">
                {selectedFactor.formula}
              </div>
            </div>

            {/* Key Factor Metrics */}
            <div className="mt-2 grid grid-cols-4 gap-1.5 text-center tabular-nums">
              <div className="rounded border border-slate-200 bg-slate-50/70 px-1.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="text-[10px] text-slate-500 dark:text-slate-400">RankIC</div>
                <div
                  className={`font-mono text-xs font-bold ${
                    Math.abs(selectedFactor.metrics.rankIc) >= 0.12
                      ? 'text-emerald-700 dark:text-emerald-400'
                      : 'text-slate-800 dark:text-slate-200'
                  }`}
                >
                  {selectedFactor.metrics.rankIc.toFixed(3)}
                </div>
              </div>
              <div className="rounded border border-slate-200 bg-slate-50/70 px-1.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="text-[10px] text-slate-500 dark:text-slate-400">ICIR</div>
                <div className="font-mono text-xs font-bold text-sky-700 dark:text-sky-400">
                  {selectedFactor.metrics.icir.toFixed(2)}
                </div>
              </div>
              <div className="rounded border border-slate-200 bg-slate-50/70 px-1.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="text-[10px] text-slate-500 dark:text-slate-400">多空年化</div>
                <div
                  className={`font-mono text-xs font-bold ${
                    selectedFactor.metrics.longShortReturn >= 0
                      ? 'text-emerald-700 dark:text-emerald-400'
                      : 'text-red-600 dark:text-red-400'
                  }`}
                >
                  {selectedFactor.metrics.longShortReturn >= 0 ? '+' : ''}
                  {selectedFactor.metrics.longShortReturn.toFixed(1)}%
                </div>
              </div>
              <div className="rounded border border-slate-200 bg-slate-50/70 px-1.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="text-[10px] text-slate-500 dark:text-slate-400">換手率</div>
                <div className="font-mono text-xs font-bold text-slate-800 dark:text-slate-200">
                  {Math.round(selectedFactor.metrics.turnover * 100)}%
                </div>
              </div>
            </div>

            {/* 5-Quantile Return Chart */}
            <div className="mt-2.5 rounded-lg border border-slate-200 bg-slate-50/70 p-2 dark:border-slate-800 dark:bg-slate-950/60">
              <div className="flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-400">
                <span>五分位分組下期平均報酬 (%)</span>
                <span>單調性檢驗 Q1 → Q5</span>
              </div>
              <svg
                viewBox="0 0 300 102"
                className="mt-1 block h-auto w-full"
                role="img"
                aria-label="五分位收益長條圖"
              >
                <line
                  x1="12"
                  y1="44"
                  x2="288"
                  y2="44"
                  className="stroke-slate-300 dark:stroke-slate-700"
                  strokeWidth="1"
                />
                {selectedFactor.metrics.quantiles.map((val, idx) => {
                  const barW = 36;
                  const x = 24 + idx * 54;
                  const h = Math.max(3, (Math.abs(val) / maxAbsQuantile) * 26);
                  const y = val >= 0 ? 44 - h : 44;
                  const fillClass =
                    val >= 0
                      ? 'fill-emerald-500 dark:fill-emerald-400'
                      : 'fill-red-500 dark:fill-red-400';
                  return (
                    <g key={`q-${idx}`}>
                      <rect
                        x={x}
                        y={y}
                        width={barW}
                        height={h}
                        rx="3"
                        className={fillClass}
                      />
                      <text
                        x={x + barW / 2}
                        y={val >= 0 ? y - 4 : y + h + 10}
                        textAnchor="middle"
                        className="fill-slate-700 font-mono text-[8.5px] dark:fill-slate-300"
                      >
                        {val >= 0 ? '+' : ''}
                        {val.toFixed(2)}
                      </text>
                      <text
                        x={x + barW / 2}
                        y="96"
                        textAnchor="middle"
                        className="fill-slate-500 font-mono text-[9px] dark:fill-slate-400"
                      >
                        Q{idx + 1}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>
          </div>

          {/* Cumulative Equity + RL Convergence Curves */}
          <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-2">
            <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2 dark:border-slate-800 dark:bg-slate-950/60">
              <div className="flex items-center justify-between text-[10px] text-slate-600 dark:text-slate-400">
                <span>多空淨值曲線</span>
                <span className="font-mono font-semibold text-sky-700 dark:text-sky-400">
                  {equityData[equityData.length - 1]?.toFixed(3)}
                </span>
              </div>
              <svg viewBox="0 0 300 86" className="mt-1 block h-auto w-full" role="img" aria-label="多空淨值曲線">
                <line x1="10" y1="76" x2="290" y2="76" className="stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" />
                <path d={equityPath} fill="none" className="stroke-sky-600 dark:stroke-sky-400" strokeWidth="2" />
              </svg>
            </div>

            <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2 dark:border-slate-800 dark:bg-slate-950/60">
              <div className="flex items-center justify-between text-[10px] text-slate-600 dark:text-slate-400">
                <span>RL 最佳 |RankIC|</span>
                <span className="font-mono font-semibold text-emerald-700 dark:text-emerald-400">
                  {icData[icData.length - 1]?.bestIc.toFixed(3)}
                </span>
              </div>
              <svg viewBox="0 0 300 86" className="mt-1 block h-auto w-full" role="img" aria-label="RL 收斂曲線">
                <line x1="10" y1="76" x2="290" y2="76" className="stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" />
                <path d={curIcPath} fill="none" className="stroke-slate-400 dark:stroke-slate-600" strokeWidth="1.2" strokeDasharray="3 2" />
                <path d={bestIcPath} fill="none" className="stroke-emerald-600 dark:stroke-emerald-400" strokeWidth="2" />
              </svg>
            </div>
          </div>
        </section>
      </div>

      {/* Row 2: Real Financial Instrument Reference & Cross-Sectional Signal Visualization */}
      <InstrumentReferenceVisualizer
        method="rl"
        signalPanel={signalPanel}
        factorLabel={selectedFactor.formula}
        selectedAssetIdx={selectedAssetIdx}
        onSelectAssetIdx={setSelectedAssetIdx}
        activeDayOffset={activeDayOffset}
        onSelectDayOffset={setActiveDayOffset}
      />

      {/* Row 3: Factor Pool Synergy + Comparison with Traditional Methods */}
      <div className="grid grid-cols-1 items-stretch gap-3 lg:grid-cols-12">
        {/* AlphaPool Table */}
        <section
          aria-label="多因子正交組合池"
          className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 lg:col-span-7"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              已挖掘因子庫與組合合成 (Alpha Pool)
            </h2>
            <div className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400 tabular-nums">
              <span>入選 {poolSummary.activeCount} 檔</span>
              <span aria-hidden="true">·</span>
              <span>
                合成 IC{' '}
                <strong className="font-mono text-emerald-700 dark:text-emerald-400">
                  {poolSummary.combinedIc.toFixed(3)}
                </strong>
              </span>
              <span aria-hidden="true">·</span>
              <span>
                合成 ICIR{' '}
                <strong className="font-mono text-sky-700 dark:text-sky-400">
                  {poolSummary.combinedIcir.toFixed(2)}
                </strong>
              </span>
            </div>
          </div>

          <div className="mt-2 overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <th className="py-1.5 pr-2 font-medium">納入</th>
                  <th className="py-1.5 pr-2 font-medium">輪次</th>
                  <th className="py-1.5 pr-2 font-medium">因子算式</th>
                  <th className="py-1.5 pr-2 text-right font-medium">RankIC</th>
                  <th className="py-1.5 pr-2 text-right font-medium">ICIR</th>
                  <th className="py-1.5 text-right font-medium">權重</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                {mining.discovered.map((factor) => {
                  const isSelected = factor.id === selectedFactor.id;
                  return (
                    <tr
                      key={factor.id}
                      onClick={() =>
                        setMining((prev) => ({ ...prev, selectedFactorId: factor.id }))
                      }
                      className={`cursor-pointer transition-colors ${
                        isSelected
                          ? 'bg-sky-50/80 dark:bg-sky-950/40'
                          : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                      }`}
                    >
                      <td
                        className="py-1.5 pr-2"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <input
                          type="checkbox"
                          checked={factor.included}
                          onChange={() => handleToggleInclude(factor.id)}
                          aria-label={`納入因子 ${factor.formula}`}
                          className="h-3.5 w-3.5 rounded border-slate-300 text-sky-600 focus:ring-sky-500 dark:border-slate-600 dark:bg-slate-800"
                        />
                      </td>
                      <td className="py-1.5 pr-2 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                        #{factor.step}
                      </td>
                      <td className="py-1.5 pr-2 font-mono text-[11px] font-medium text-slate-900 dark:text-slate-100">
                        {factor.formula}
                      </td>
                      <td
                        className={`py-1.5 pr-2 text-right font-mono font-semibold ${
                          Math.abs(factor.metrics.rankIc) >= 0.12
                            ? 'text-emerald-700 dark:text-emerald-400'
                            : 'text-slate-700 dark:text-slate-300'
                        }`}
                      >
                        {factor.metrics.rankIc.toFixed(3)}
                      </td>
                      <td className="py-1.5 pr-2 text-right font-mono text-sky-700 dark:text-sky-400">
                        {factor.metrics.icir.toFixed(2)}
                      </td>
                      <td className="py-1.5 text-right font-mono text-slate-700 dark:text-slate-300">
                        {factor.poolWeight.toFixed(2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {/* Principle Comparison & Connection to RL Lab */}
        <section
          aria-label="傳統方法比較與風控原則"
          className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 lg:col-span-5"
        >
          <h2 className="border-b border-slate-100 pb-2 font-display text-sm font-semibold text-slate-900 dark:border-slate-800 dark:text-slate-100">
            方法比較與實務風控
          </h2>

          <div className="mt-2.5 space-y-2.5 text-xs">
            <div>
              <h3 className="font-semibold text-slate-900 dark:text-slate-100">
                1. 遺傳規劃 (GP) 與 RL 策略搜尋差異
              </h3>
              <p className="mt-0.5 leading-relaxed text-slate-600 dark:text-slate-400">
                遺傳規劃依賴隨機突變與交配，容易在大型搜尋空間中重複產生高共線性公式；強化學習將運算樹序列化並結合語法遮罩，透過策略梯度保留對有效子結構（如 <code className="font-mono">Close/VWAP</code>）的偏好。
              </p>
            </div>

            <div>
              <h3 className="font-semibold text-slate-900 dark:text-slate-100">
                2. 邊際貢獻獎勵防共線性
              </h3>
              <p className="mt-0.5 leading-relaxed text-slate-600 dark:text-slate-400">
                實務中會維持動態因子池，以梯度下降更新各因子線性權重 w_k，再把「新增候選因子後組合 IC 的提升量」回傳給 RL 作為獎勵，迫使模型發掘互補訊號。
              </p>
            </div>

            <div>
              <h3 className="font-semibold text-slate-900 dark:text-slate-100">
                3. 樣本外驗證與成本約束
              </h3>
              <p className="mt-0.5 leading-relaxed text-slate-600 dark:text-slate-400">
                嚴格切分訓練集與樣本外測試區間（Walk-Forward），並在獎勵函數扣除雙邊手續費、衝擊成本與限制公式樹深，防止策略記憶雜訊造成過擬合。
              </p>
            </div>
          </div>
        </section>
      </div>
      </>
      )}
    </div>
  );
}

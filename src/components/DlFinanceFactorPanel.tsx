import { useEffect, useMemo, useState } from 'react';
import { FastForward, Pause, Play, RotateCcw, StepForward } from 'lucide-react';
import { ActivationId } from '../rl/deepLearning';
import {
  DL_MARKET_FEATURES,
  DlFactorCheckpoint,
  DlFactorLossId,
  DlFactorMiningState,
  createInitialDlFactorMiningState,
  evaluateDlFactorSignalPanel,
  getDlSampleAssetPass,
  runDlFactorEpochs,
  stepDlFactorEpoch,
} from '../rl/dlFactorMining';
import { ASSET_UNIVERSE } from '../rl/factorMining';
import { FactorPlainSummary } from './FactorPlainSummary';
import { InstrumentReferenceVisualizer } from './InstrumentReferenceVisualizer';

type DlAlphaAspect = 'features' | 'network' | 'loss' | 'oos';

const DL_ALPHA_EXPLANATIONS: Record<
  DlAlphaAspect,
  { title: string; formula: string; detail: string; note: string }
> = {
  features: {
    title: '特徵工程：每日橫截面標準化因子輸入',
    formula: 'x_{t,a} = ZScore_a([C-VWAP, C-MA5, Ret1d, Std5, ΔVol3, Rank5])',
    detail:
      '將原始量價指標在每個交易日 t 對全市場 15 檔資產進行橫截面 Z-Score 標準化，消除股價量級差異與大盤Beta影響，作為神經網路輸入向量。',
    note: '與 RL 組合符號公式不同，深度學習直接將多個原始量價特徵同時輸入第一層矩陣。',
  },
  network: {
    title: '非線性網路：端到端特徵交叉融合',
    formula: 'ŷ_{t,a} = W₂ · f(W₁ · x_{t,a} + b₁) + b₂',
    detail:
      '隱藏層透過 Tanh / ReLU 捕捉「低波動下的均線反轉」或「量縮價跌」等非線性交互作用，自動學習特徵間的複合 Alpha 訊號。',
    note: '網路輸出為單一連續排序分數 ŷ，分數越高代表模型預期下一期報酬越高。',
  },
  loss: {
    title: '可微損失：直接最大化橫截面資訊係數 (IC)',
    formula: 'L_IC = 1 - Corr(ŷ_t, r_{t+1}) + λ·‖W‖²',
    detail:
      '傳統 MSE 容易受極端漲跌日干擾；量化領域常改用可微 Pearson IC 損失，直接最佳化「當日預測分數與下期真實報酬的橫截面排序相關性」。',
    note: '透過反向傳播計算 ∂L/∂W，同步調整全部量價特徵的權重比例。',
  },
  oos: {
    title: '樣本外防過擬合：Walk-Forward 與 L2 懲罰',
    formula: 'Train: t ∈ [6, 27] (22d)  →  OOS Test: t ∈ [28, 40] (13d)',
    detail:
      '金融時間序列雜訊高、信噪比低。嚴格區分訓練期與未見過的樣本外測試期，並以 L2 正規化 λ 限制權重大小，避免網路背誦歷史雜訊。',
    note: '若訓練期 IC 遠高於樣本外測試 IC，代表模型過度擬合，應調高 λ 或提早停止訓練。',
  },
};

const LOSS_LABELS: { id: DlFactorLossId; label: string }[] = [
  { id: 'ic_loss', label: 'IC 損失' },
  { id: 'mse', label: 'MSE 迴歸' },
  { id: 'huber', label: 'Huber 抗極值' },
];

const ACTIVATIONS: { id: ActivationId; label: string }[] = [
  { id: 'tanh', label: 'Tanh' },
  { id: 'relu', label: 'ReLU' },
  { id: 'sigmoid', label: 'Sigmoid' },
];

function distributePositions(count: number, start: number, end: number): number[] {
  if (count <= 1) return [(start + end) / 2];
  const step = (end - start) / (count - 1);
  return Array.from({ length: count }, (_, idx) => start + idx * step);
}

export function DlFinanceFactorPanel() {
  const [dlMining, setDlMining] = useState<DlFactorMiningState>(() =>
    createInitialDlFactorMiningState('tanh', 'ic_loss', 0.18, 0.004)
  );
  const [aspect, setAspect] = useState<DlAlphaAspect>('features');
  const [isAutoTraining, setIsAutoTraining] = useState(false);
  const [selectedAssetIdx, setSelectedAssetIdx] = useState(0); // NVDA
  const [activeDayOffset, setActiveDayOffset] = useState(34);

  useEffect(() => {
    if (!isAutoTraining) return;
    const timer = window.setInterval(() => {
      setDlMining((prev) => stepDlFactorEpoch(prev));
    }, 140);
    return () => window.clearInterval(timer);
  }, [isAutoTraining]);

  const selectedCheckpoint: DlFactorCheckpoint = useMemo(() => {
    return (
      dlMining.checkpoints.find((c) => c.id === dlMining.selectedCheckpointId) ??
      dlMining.checkpoints[0]
    );
  }, [dlMining.checkpoints, dlMining.selectedCheckpointId]);

  const signalPanel = useMemo(
    () => evaluateDlFactorSignalPanel(dlMining),
    [dlMining]
  );

  const activeSamplePass = useMemo(
    () => getDlSampleAssetPass(dlMining, selectedAssetIdx, activeDayOffset),
    [dlMining, selectedAssetIdx, activeDayOffset]
  );

  const activeAssetMeta = ASSET_UNIVERSE[selectedAssetIdx] ?? ASSET_UNIVERSE[0];
  const activeAspect = DL_ALPHA_EXPLANATIONS[aspect];
  const displayMetrics = selectedCheckpoint.oosMetrics;

  const handleStep = () => {
    setIsAutoTraining(false);
    setDlMining((prev) => stepDlFactorEpoch(prev));
  };

  const handleBurst = () => {
    setIsAutoTraining(false);
    setDlMining((prev) => runDlFactorEpochs(prev, 10));
  };

  const handleReset = () => {
    setIsAutoTraining(false);
    setDlMining((prev) =>
      createInitialDlFactorMiningState(
        prev.activation,
        prev.lossId,
        prev.learningRate,
        prev.l2Reg
      )
    );
  };

  const handleLossChange = (lossId: DlFactorLossId) => {
    setIsAutoTraining(false);
    setDlMining((prev) =>
      createInitialDlFactorMiningState(
        prev.activation,
        lossId,
        prev.learningRate,
        prev.l2Reg
      )
    );
  };

  const handleActivationChange = (activation: ActivationId) => {
    setIsAutoTraining(false);
    setDlMining((prev) =>
      createInitialDlFactorMiningState(
        activation,
        prev.lossId,
        prev.learningRate,
        prev.l2Reg
      )
    );
  };

  // Unified neural network SVG geometry (matching ModelWeightsVisualizer & DeepLearningWeightsVisualizer)
  const inputYs = distributePositions(6, 48, 178);
  const hiddenYs = distributePositions(4, 58, 168);
  const outY = 113;
  const scoreClamped = Math.max(-1, Math.min(1, activeSamplePass.output));
  const isBullish = activeSamplePass.output >= 0;

  // Backtest chart paths
  const equityData = displayMetrics.equityCurve;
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

  const hist = dlMining.history;
  const maxIc = Math.max(
    0.4,
    ...hist.map((h) => Math.max(Math.abs(h.trainIc), Math.abs(h.testRankIc)))
  );
  const trainIcPath = hist
    .map((h, i) => {
      const x = 10 + (i / Math.max(1, hist.length - 1)) * 280;
      const y = 76 - (Math.abs(h.trainIc) / maxIc) * 64;
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');
  const testIcPath = hist
    .map((h, i) => {
      const x = 10 + (i / Math.max(1, hist.length - 1)) * 280;
      const y = 76 - (Math.abs(h.testRankIc) / maxIc) * 64;
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');

  const maxAbsQuantile = Math.max(
    0.5,
    ...displayMetrics.quantiles.map((q) => Math.abs(q))
  );
  const maxShare = Math.max(
    25,
    ...dlMining.featureImportances.map((f) => f.sharePct)
  );

  return (
    <div data-testid="dl-finance-panel" className="space-y-3">
      {/* Plain-Language Easy-to-Read Verdict Summary */}
      <FactorPlainSummary
        method="dl"
        metrics={displayMetrics}
        signalPanel={signalPanel}
        selectedAssetIdx={selectedAssetIdx}
        activeDayOffset={activeDayOffset}
        onSelectAssetIdx={setSelectedAssetIdx}
        epoch={dlMining.epoch}
        featureImportances={dlMining.featureImportances}
      />

      {/* Row 1: 3-Column Core DL Alpha Architecture */}
      <div className="grid grid-cols-1 items-stretch gap-3 lg:grid-cols-12">
        {/* Col 1: DL Alpha Principle & Unified Network Diagram */}
        <section
          aria-label="深度學習金融因子原理與網路架構"
          className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 lg:col-span-4"
        >
          <div>
            <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
              <h1 className="font-display text-sm sm:text-base font-semibold text-slate-900 dark:text-slate-100">
                DL 金融因子挖掘原理
              </h1>
              <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                端到端神經 Alpha
              </span>
            </div>

            <p className="mt-2 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
              深度學習直接以 6 項橫截面標準化量價特徵作為輸入，透過隱藏層非線性交叉融合與可微 IC 損失反向傳播，端到端輸出預測下期報酬率的連續排序分數 ŷ。
            </p>

            {/* 4-Stage DL Alpha Selector */}
            <div
              role="tablist"
              aria-label="DL 因子流程切換"
              className="mt-2.5 grid grid-cols-4 gap-1 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800"
            >
              {(
                [
                  { id: 'features', label: '特徵' },
                  { id: 'network', label: '網路' },
                  { id: 'loss', label: 'IC損失' },
                  { id: 'oos', label: '樣本外' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={aspect === tab.id}
                  onClick={() => setAspect(tab.id)}
                  className={`rounded-md px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    aspect === tab.id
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
                {activeAspect.title}
              </h2>
              <div className="mt-1.5 rounded bg-slate-900 px-2.5 py-1.5 font-mono text-[11px] text-sky-300 dark:bg-slate-950">
                {activeAspect.formula}
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                {activeAspect.detail}
              </p>
              <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                {activeAspect.note}
              </p>
            </div>
          </div>

          {/* Unified Network Weight Architecture (6 -> 4 -> 1) */}
          <div className="mt-2.5">
            <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
              <span>神經因子模型權重架構 ({activeAssetMeta.ticker})</span>
              <span className="font-mono text-slate-700 dark:text-slate-300">
                6 → 4 → 1 ({dlMining.activation})
              </span>
            </div>
            <div className="mt-1 rounded-lg border border-slate-200 bg-slate-50/80 p-1.5 dark:border-slate-800 dark:bg-slate-950/60">
              <svg
                viewBox="0 0 380 202"
                className="block h-auto w-full"
                role="img"
                aria-label="深度學習金融因子網路架構圖"
              >
                <rect
                  x="6"
                  y="6"
                  width="302"
                  height="190"
                  rx="8"
                  className="fill-white/70 stroke-slate-300 dark:fill-slate-900/50 dark:stroke-slate-700"
                  strokeWidth="1.2"
                />
                <text
                  x="14"
                  y="21"
                  className="fill-slate-600 font-display text-[11px] font-semibold dark:fill-slate-300"
                >
                  Model
                </text>
                <text
                  x="208"
                  y="21"
                  textAnchor="middle"
                  className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400"
                >
                  網路權重參數 θ
                </text>

                {/* Input Feature Box */}
                <rect
                  x="14"
                  y="30"
                  width="78"
                  height="158"
                  rx="6"
                  className="fill-slate-100 stroke-slate-300 dark:fill-slate-800 dark:stroke-slate-600"
                  strokeWidth="1.1"
                />
                <text
                  x="53"
                  y="42"
                  textAnchor="middle"
                  className="fill-slate-800 font-display text-[10.5px] font-semibold dark:fill-slate-100"
                >
                  Input
                </text>

                {DL_MARKET_FEATURES.map((feat, k) => {
                  const val = activeSamplePass.inputs[k] ?? 0;
                  return (
                    <g key={feat.id}>
                      <text
                        x="19"
                        y={inputYs[k] + 3.5}
                        className="fill-slate-600 font-mono text-[8.5px] dark:fill-slate-300"
                      >
                        {feat.label}
                      </text>
                      <text
                        x="87"
                        y={inputYs[k] + 3.5}
                        textAnchor="end"
                        className="fill-slate-800 font-mono text-[8.5px] font-semibold dark:fill-slate-200"
                      >
                        {val.toFixed(1)}
                      </text>
                      <line
                        x1="92"
                        y1={inputYs[k]}
                        x2="115"
                        y2={inputYs[k]}
                        className="stroke-slate-400 dark:stroke-slate-600"
                        strokeWidth="1.1"
                      />
                    </g>
                  );
                })}

                {/* Edges: Input -> Hidden */}
                {inputYs.map((y1, k) =>
                  hiddenYs.map((y2, h) => {
                    const w = dlMining.w1[h]?.[k] ?? 0;
                    const mag = Math.min(1, Math.abs(w) / 1.2);
                    return (
                      <line
                        key={`dlf-e1-${h}-${k}`}
                        x1="127"
                        y1={y1}
                        x2="196"
                        y2={y2}
                        stroke={
                          w >= 0
                            ? `rgba(16, 185, 129, ${(0.22 + mag * 0.56).toFixed(2)})`
                            : `rgba(239, 68, 68, ${(0.22 + mag * 0.56).toFixed(2)})`
                        }
                        strokeWidth={0.8 + mag * 1.4}
                      />
                    );
                  })
                )}

                {/* Edges: Hidden -> Output */}
                {hiddenYs.map((y1, h) => {
                  const w = dlMining.w2[0]?.[h] ?? 0;
                  const mag = Math.min(1, Math.abs(w) / 1.2);
                  return (
                    <line
                      key={`dlf-e2-${h}`}
                      x1="210"
                      y1={y1}
                      x2="268"
                      y2={outY}
                      stroke={
                        w >= 0
                          ? `rgba(5, 150, 105, ${(0.28 + mag * 0.62).toFixed(2)})`
                          : `rgba(220, 38, 38, ${(0.28 + mag * 0.62).toFixed(2)})`
                      }
                      strokeWidth={1 + mag * 1.7}
                    />
                  );
                })}

                {/* Input Nodes */}
                {inputYs.map((y, k) => {
                  const val = Math.abs(activeSamplePass.inputs[k] ?? 0);
                  return (
                    <circle
                      key={`dlf-in-${k}`}
                      cx="121"
                      cy={y}
                      r="6"
                      className="stroke-slate-700 dark:stroke-slate-300"
                      fill={val > 0.6 ? '#e0f2fe' : '#ffffff'}
                      strokeWidth="1.5"
                    />
                  );
                })}

                {/* Hidden Nodes */}
                {hiddenYs.map((y, h) => {
                  const act = activeSamplePass.hidden[h] ?? 0;
                  const fill =
                    act > 0.1 ? '#d1fae5' : act < -0.1 ? '#fee2e2' : '#ffffff';
                  return (
                    <circle
                      key={`dlf-h-${h}`}
                      cx="203"
                      cy={y}
                      r="7"
                      className="stroke-slate-700 dark:stroke-slate-300"
                      fill={fill}
                      strokeWidth="1.6"
                    />
                  );
                })}

                {/* Output Node */}
                <circle
                  cx="276"
                  cy={outY}
                  r="8"
                  className={
                    isBullish
                      ? 'stroke-sky-600 dark:stroke-sky-400'
                      : 'stroke-red-600 dark:stroke-red-400'
                  }
                  fill={isBullish ? '#bae6fd' : '#fecaca'}
                  strokeWidth="2.2"
                />
                <text
                  x="276"
                  y={outY + 20}
                  textAnchor="middle"
                  className={`font-mono text-[10px] font-bold ${
                    isBullish
                      ? 'fill-sky-700 dark:fill-sky-400'
                      : 'fill-red-600 dark:fill-red-400'
                  }`}
                >
                  ŷ {activeSamplePass.output.toFixed(2)}
                </text>

                {/* Output Arrow + Signal Badge */}
                <line
                  x1="285"
                  y1={outY}
                  x2="314"
                  y2={outY - scoreClamped * 24}
                  className={
                    isBullish
                      ? 'stroke-sky-600 dark:stroke-sky-400'
                      : 'stroke-red-600 dark:stroke-red-400'
                  }
                  strokeWidth="2"
                />
                <rect
                  x="316"
                  y={outY - scoreClamped * 24 - 19}
                  width="58"
                  height="38"
                  rx="6"
                  className={
                    isBullish
                      ? 'fill-sky-600 dark:fill-sky-500'
                      : 'fill-red-600 dark:fill-red-500'
                  }
                />
                <text
                  x="345"
                  y={outY - scoreClamped * 24 - 4}
                  textAnchor="middle"
                  className="fill-white font-display text-[9.5px] font-medium"
                >
                  因子評分
                </text>
                <text
                  x="345"
                  y={outY - scoreClamped * 24 + 11}
                  textAnchor="middle"
                  className="fill-white font-mono text-[10.5px] font-bold"
                >
                  {isBullish ? '做多組' : '放空組'}
                </text>
              </svg>
            </div>
          </div>
        </section>

        {/* Col 2: Interactive DL Neural Alpha Training Sandbox */}
        <section
          aria-label="深度學習神經因子訓練沙盒"
          className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 lg:col-span-4"
        >
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
              <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                神經因子訓練沙盒
              </h2>
              <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                輪次 #{dlMining.epoch} · 損失 {dlMining.trainLoss.toFixed(3)}
              </span>
            </div>

            {/* Playback Controls */}
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                data-testid="dl-finance-auto-btn"
                onClick={() => setIsAutoTraining((r) => !r)}
                className={`inline-flex items-center gap-1 rounded-lg px-3 py-1 text-xs font-medium text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  isAutoTraining
                    ? 'bg-amber-600 hover:bg-amber-700'
                    : 'bg-sky-600 hover:bg-sky-700'
                }`}
              >
                {isAutoTraining ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                <span>{isAutoTraining ? '暫停' : '自動訓練'}</span>
              </button>
              <button
                type="button"
                data-testid="dl-finance-step-btn"
                onClick={handleStep}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <StepForward className="h-3.5 w-3.5" />
                <span>單步</span>
              </button>
              <button
                type="button"
                data-testid="dl-finance-burst-btn"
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

            {/* Loss Function + Activation Switcher */}
            <div className="mt-2 space-y-1.5">
              <div>
                <div className="mb-1 text-[11px] font-medium text-slate-600 dark:text-slate-400">
                  最佳化損失函數
                </div>
                <div className="grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
                  {LOSS_LABELS.map((loss) => (
                    <button
                      key={loss.id}
                      type="button"
                      onClick={() => handleLossChange(loss.id)}
                      className={`rounded-md px-1.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        dlMining.lossId === loss.id
                          ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-slate-100'
                          : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                      }`}
                    >
                      {loss.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
                {ACTIVATIONS.map((act) => (
                  <button
                    key={act.id}
                    type="button"
                    onClick={() => handleActivationChange(act.id)}
                    className={`rounded-md px-1.5 py-1 font-mono text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      dlMining.activation === act.id
                        ? 'bg-white text-sky-700 shadow-xs dark:bg-slate-700 dark:text-sky-300'
                        : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                    }`}
                  >
                    {act.label}
                  </button>
                ))}
              </div>
            </div>

            {/* LR & L2 Regularization Sliders */}
            <div className="mt-2 grid grid-cols-2 gap-2.5 text-[11px] tabular-nums">
              <div>
                <div className="flex items-center justify-between text-slate-600 dark:text-slate-400">
                  <span>學習率 η</span>
                  <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                    {dlMining.learningRate.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.05}
                  max={0.4}
                  step={0.05}
                  value={dlMining.learningRate}
                  aria-label="學習率"
                  onChange={(e) =>
                    setDlMining((prev) => ({ ...prev, learningRate: Number(e.target.value) }))
                  }
                  className="rl-slider mt-1 w-full"
                />
              </div>
              <div>
                <div className="flex items-center justify-between text-slate-600 dark:text-slate-400">
                  <span>L2 正規化 λ</span>
                  <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                    {dlMining.l2Reg.toFixed(3)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.02}
                  step={0.002}
                  value={dlMining.l2Reg}
                  aria-label="L2 正規化"
                  onChange={(e) =>
                    setDlMining((prev) => ({ ...prev, l2Reg: Number(e.target.value) }))
                  }
                  className="rl-slider mt-1 w-full"
                />
              </div>
            </div>
          </div>

          {/* Live Feature Sensitivity Attribution */}
          <div className="mt-2.5 rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 dark:border-slate-800 dark:bg-slate-950/60">
            <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-400">
              <span>特徵歸因權重佔比 (∂ŷ / ∂x)</span>
              <span>正負向訊號方向</span>
            </div>
            <div className="space-y-1.5 font-mono text-[11px] tabular-nums">
              {dlMining.featureImportances.map((feat) => {
                const isPos = feat.signedWeight >= 0;
                return (
                  <div key={feat.id}>
                    <div className="flex items-center justify-between gap-2 text-slate-700 dark:text-slate-300">
                      <span className="truncate font-semibold">{feat.label}</span>
                      <span>
                        <span
                          className={
                            isPos
                              ? 'text-emerald-700 dark:text-emerald-400'
                              : 'text-red-600 dark:text-red-400'
                          }
                        >
                          {isPos ? '正向' : '負向'}
                        </span>{' '}
                        {feat.sharePct.toFixed(1)}%
                      </span>
                    </div>
                    <div className="mt-0.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                      <div
                        style={{
                          transform: `scaleX(${Math.max(0.03, Math.min(1, feat.sharePct / maxShare))})`,
                          transformOrigin: 'left center',
                        }}
                        className={`h-full w-full rounded-full transition-transform duration-150 ${
                          isPos ? 'bg-emerald-500' : 'bg-red-500'
                        }`}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        {/* Col 3: Out-of-Sample Cross-Sectional Backtest & Generalization */}
        <section
          aria-label="樣本外因子回測驗證"
          className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 lg:col-span-4"
        >
          <div>
            <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
              <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                樣本外回測與泛化檢驗
              </h2>
              <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                OOS 13 日 × 15 檔
              </span>
            </div>

            <div className="mt-2 rounded-lg border border-slate-200 bg-slate-900 px-2.5 py-2 font-mono text-xs text-sky-300 dark:border-slate-800 dark:bg-slate-950">
              <div className="text-[10px] text-slate-400">檢視神經模型檢查點</div>
              <div className="mt-0.5 font-semibold">
                Epoch #{selectedCheckpoint.epoch} · {selectedCheckpoint.activation} · 主導特徵{' '}
                <span className="text-emerald-300">{selectedCheckpoint.topFeature}</span>
              </div>
            </div>

            {/* Key Factor Metrics */}
            <div className="mt-2 grid grid-cols-4 gap-1.5 text-center tabular-nums">
              <div className="rounded border border-slate-200 bg-slate-50/70 px-1.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="text-[10px] text-slate-500 dark:text-slate-400">OOS RankIC</div>
                <div
                  data-testid="dl-finance-rankic"
                  className={`font-mono text-xs font-bold ${
                    Math.abs(displayMetrics.rankIc) >= 0.12
                      ? 'text-emerald-700 dark:text-emerald-400'
                      : 'text-slate-800 dark:text-slate-200'
                  }`}
                >
                  {displayMetrics.rankIc.toFixed(3)}
                </div>
              </div>
              <div className="rounded border border-slate-200 bg-slate-50/70 px-1.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="text-[10px] text-slate-500 dark:text-slate-400">ICIR</div>
                <div className="font-mono text-xs font-bold text-sky-700 dark:text-sky-400">
                  {displayMetrics.icir.toFixed(2)}
                </div>
              </div>
              <div className="rounded border border-slate-200 bg-slate-50/70 px-1.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="text-[10px] text-slate-500 dark:text-slate-400">多空年化</div>
                <div
                  className={`font-mono text-xs font-bold ${
                    displayMetrics.longShortReturn >= 0
                      ? 'text-emerald-700 dark:text-emerald-400'
                      : 'text-red-600 dark:text-red-400'
                  }`}
                >
                  {displayMetrics.longShortReturn >= 0 ? '+' : ''}
                  {displayMetrics.longShortReturn.toFixed(1)}%
                </div>
              </div>
              <div className="rounded border border-slate-200 bg-slate-50/70 px-1.5 py-1.5 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="text-[10px] text-slate-500 dark:text-slate-400">換手率</div>
                <div className="font-mono text-xs font-bold text-slate-800 dark:text-slate-200">
                  {Math.round(displayMetrics.turnover * 100)}%
                </div>
              </div>
            </div>

            {/* 5-Quantile Return Chart */}
            <div className="mt-2.5 rounded-lg border border-slate-200 bg-slate-50/70 p-2 dark:border-slate-800 dark:bg-slate-950/60">
              <div className="flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-400">
                <span>樣本外五分位下期平均報酬 (%)</span>
                <span>單調性檢驗 Q1 → Q5</span>
              </div>
              <svg
                viewBox="0 0 300 102"
                className="mt-1 block h-auto w-full"
                role="img"
                aria-label="樣本外五分位收益長條圖"
              >
                <line
                  x1="12"
                  y1="44"
                  x2="288"
                  y2="44"
                  className="stroke-slate-300 dark:stroke-slate-700"
                  strokeWidth="1"
                />
                {displayMetrics.quantiles.map((val, idx) => {
                  const barW = 36;
                  const x = 24 + idx * 54;
                  const h = Math.max(3, (Math.abs(val) / maxAbsQuantile) * 26);
                  const y = val >= 0 ? 44 - h : 44;
                  const fillClass =
                    val >= 0
                      ? 'fill-emerald-500 dark:fill-emerald-400'
                      : 'fill-red-500 dark:fill-red-400';
                  return (
                    <g key={`dlq-${idx}`}>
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

          {/* OOS Equity + Train vs Test IC Curves */}
          <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-2">
            <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2 dark:border-slate-800 dark:bg-slate-950/60">
              <div className="flex items-center justify-between text-[10px] text-slate-600 dark:text-slate-400">
                <span>樣本外多空淨值</span>
                <span className="font-mono font-semibold text-sky-700 dark:text-sky-400">
                  {equityData[equityData.length - 1]?.toFixed(3)}
                </span>
              </div>
              <svg viewBox="0 0 300 86" className="mt-1 block h-auto w-full" role="img" aria-label="樣本外多空淨值曲線">
                <line x1="10" y1="76" x2="290" y2="76" className="stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" />
                <path d={equityPath} fill="none" className="stroke-sky-600 dark:stroke-sky-400" strokeWidth="2" />
              </svg>
            </div>

            <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2 dark:border-slate-800 dark:bg-slate-950/60">
              <div className="flex items-center justify-between text-[10px] text-slate-600 dark:text-slate-400">
                <span>訓練(虛) vs 樣本外 IC</span>
                <span className="font-mono font-semibold text-emerald-700 dark:text-emerald-400">
                  {dlMining.testRankIc.toFixed(3)}
                </span>
              </div>
              <svg viewBox="0 0 300 86" className="mt-1 block h-auto w-full" role="img" aria-label="訓練與樣本外 RankIC 曲線">
                <line x1="10" y1="76" x2="290" y2="76" className="stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" />
                <path d={trainIcPath} fill="none" className="stroke-slate-400 dark:stroke-slate-600" strokeWidth="1.3" strokeDasharray="3 2" />
                <path d={testIcPath} fill="none" className="stroke-emerald-600 dark:stroke-emerald-400" strokeWidth="2" />
              </svg>
            </div>
          </div>
        </section>
      </div>

      {/* Row 2: Real Financial Instrument Reference & Cross-Sectional Signal Visualization */}
      <InstrumentReferenceVisualizer
        method="dl"
        signalPanel={signalPanel}
        oosStartOffset={signalPanel.oosStartOffset}
        factorLabel={`MLP Epoch #${dlMining.epoch} (${dlMining.activation} / ${dlMining.lossId})`}
        selectedAssetIdx={selectedAssetIdx}
        onSelectAssetIdx={setSelectedAssetIdx}
        activeDayOffset={activeDayOffset}
        onSelectDayOffset={setActiveDayOffset}
      />

      {/* Row 3: Model Checkpoints Table + RL vs DL Comparison */}
      <div className="grid grid-cols-1 items-stretch gap-3 lg:grid-cols-12">
        <section
          aria-label="模型檢查點與樣本外績效比較"
          className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 lg:col-span-7"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              神經因子訓練檢查點與樣本外表現
            </h2>
            <div className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400 tabular-nums">
              <span>
                訓練 IC{' '}
                <strong className="font-mono text-slate-800 dark:text-slate-200">
                  {dlMining.trainIc.toFixed(3)}
                </strong>
              </span>
              <span aria-hidden="true">·</span>
              <span>
                測試 RankIC{' '}
                <strong className="font-mono text-emerald-700 dark:text-emerald-400">
                  {dlMining.testRankIc.toFixed(3)}
                </strong>
              </span>
            </div>
          </div>

          <div className="mt-2 overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <th className="py-1.5 pr-2 font-medium">輪次</th>
                  <th className="py-1.5 pr-2 font-medium">結構 / 損失</th>
                  <th className="py-1.5 pr-2 font-medium">主導特徵</th>
                  <th className="py-1.5 pr-2 text-right font-medium">訓練 IC</th>
                  <th className="py-1.5 pr-2 text-right font-medium">樣本外 RankIC</th>
                  <th className="py-1.5 text-right font-medium">OOS ICIR</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                {dlMining.checkpoints.map((ckpt) => {
                  const isSelected = ckpt.id === selectedCheckpoint.id;
                  return (
                    <tr
                      key={ckpt.id}
                      onClick={() =>
                        setDlMining((prev) => ({ ...prev, selectedCheckpointId: ckpt.id }))
                      }
                      className={`cursor-pointer transition-colors ${
                        isSelected
                          ? 'bg-sky-50/80 dark:bg-sky-950/40'
                          : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                      }`}
                    >
                      <td className="py-1.5 pr-2 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                        #{ckpt.epoch}
                      </td>
                      <td className="py-1.5 pr-2 font-mono text-[11px] text-slate-900 dark:text-slate-100">
                        {ckpt.activation} / {ckpt.lossId}
                      </td>
                      <td className="py-1.5 pr-2 font-mono text-[11px] font-medium text-sky-700 dark:text-sky-400">
                        {ckpt.topFeature}
                      </td>
                      <td className="py-1.5 pr-2 text-right font-mono text-slate-700 dark:text-slate-300">
                        {ckpt.trainIc.toFixed(3)}
                      </td>
                      <td
                        className={`py-1.5 pr-2 text-right font-mono font-semibold ${
                          Math.abs(ckpt.testRankIc) >= 0.12
                            ? 'text-emerald-700 dark:text-emerald-400'
                            : 'text-slate-700 dark:text-slate-300'
                        }`}
                      >
                        {ckpt.testRankIc.toFixed(3)}
                      </td>
                      <td className="py-1.5 text-right font-mono text-sky-700 dark:text-sky-400">
                        {ckpt.oosMetrics.icir.toFixed(2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        <section
          aria-label="深度學習與強化學習金融因子比較"
          className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 lg:col-span-5"
        >
          <h2 className="border-b border-slate-100 pb-2 font-display text-sm font-semibold text-slate-900 dark:border-slate-800 dark:text-slate-100">
            DL 神經因子與 RL 符號挖掘對照
          </h2>

          <div className="mt-2.5 space-y-2.5 text-xs">
            <div>
              <h3 className="font-semibold text-slate-900 dark:text-slate-100">
                1. 隱式非線性融合 vs 可解釋算式樹
              </h3>
              <p className="mt-0.5 leading-relaxed text-slate-600 dark:text-slate-400">
                深度學習透過多層權重同時融合全部量價特徵，能捕捉複雜非線性交互作用但可視性較弱；RL 則搜索離散運算子產生清晰可讀的數學公式（如 <code className="font-mono">Rank((VWAP - Close)/VWAP)</code>）。
              </p>
            </div>

            <div>
              <h3 className="font-semibold text-slate-900 dark:text-slate-100">
                2. 連續可微 IC 損失 vs 策略梯度回饋
              </h3>
              <p className="mt-0.5 leading-relaxed text-slate-600 dark:text-slate-400">
                只要損失函數（如 Pearson IC、MSE）對預測值可微分，DL 就能直接以反向傳播精準更新權重；RL 則用於無法直接微分的離散語法樹組裝與換手率懲罰目標。
              </p>
            </div>

            <div>
              <h3 className="font-semibold text-slate-900 dark:text-slate-100">
                3. 實務整合：雙軌互補架構
              </h3>
              <p className="mt-0.5 leading-relaxed text-slate-600 dark:text-slate-400">
                現代量化團隊常以 RL 挖掘低相關性的顯式量價因子作為基礎特徵，再輸入深度學習網路或線性組合層進行權重合成與樣本外動態校準。
              </p>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}

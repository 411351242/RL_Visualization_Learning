import { useEffect, useMemo, useRef, useState } from 'react';
import { FastForward, Pause, Play, RotateCcw, StepForward } from 'lucide-react';
import {
  ActivationId,
  DeepLearningState,
  DlCodePhase,
  DlDatasetId,
  createInitialDeepLearningState,
  forwardSample,
  runDeepLearningEpochs,
  stepDeepLearningEpoch,
} from '../rl/deepLearning';
import { DeepLearningCodeSyncPanel } from './DeepLearningCodeSyncPanel';
import { DeepLearningWeightsVisualizer } from './DeepLearningWeightsVisualizer';

const DATASETS: { id: DlDatasetId; label: string }[] = [
  { id: 'xor', label: 'XOR 分類' },
  { id: 'circle', label: '同心圓' },
  { id: 'moons', label: '雙月彎' },
];

const ACTIVATIONS: { id: ActivationId; label: string }[] = [
  { id: 'tanh', label: 'Tanh' },
  { id: 'relu', label: 'ReLU' },
  { id: 'sigmoid', label: 'Sigmoid' },
];

const CODE_PHASE_CYCLE: DlCodePhase[] = ['forward', 'loss', 'backward', 'update'];

function probToBoundaryColor(p: number): string {
  // Interpolate smoothly from Coral/Red (p=0) -> Neutral (p=0.5) -> Sky/Emerald (p=1)
  if (p >= 0.5) {
    const t = Math.min(1, (p - 0.5) * 2);
    const r = Math.round(248 - t * (248 - 14));
    const g = Math.round(250 - t * (250 - 165));
    const b = Math.round(252 - t * (252 - 233));
    return `rgba(${r}, ${g}, ${b}, ${(0.12 + t * 0.42).toFixed(2)})`;
  }
  const t = Math.min(1, (0.5 - p) * 2);
  const r = Math.round(248 - t * (248 - 239));
  const g = Math.round(250 - t * (250 - 68));
  const b = Math.round(252 - t * (252 - 68));
  return `rgba(${r}, ${g}, ${b}, ${(0.12 + t * 0.42).toFixed(2)})`;
}

export function DeepLearningPage() {
  const [dl, setDl] = useState<DeepLearningState>(() =>
    createInitialDeepLearningState('xor', 'tanh', 0.3, 0.001)
  );
  const [isTraining, setIsTraining] = useState(false);
  const [codePhase, setCodePhase] = useState<DlCodePhase>('init');
  const [probe, setProbe] = useState<{ x1: number; x2: number }>({ x1: 0.6, x2: 0.6 });
  const phaseIdxRef = useRef(0);

  useEffect(() => {
    if (!isTraining) return;
    const timer = window.setInterval(() => {
      setDl((prev) => stepDeepLearningEpoch(prev));
      phaseIdxRef.current = (phaseIdxRef.current + 1) % CODE_PHASE_CYCLE.length;
      setCodePhase(CODE_PHASE_CYCLE[phaseIdxRef.current]);
    }, 85);
    return () => window.clearInterval(timer);
  }, [isTraining]);

  const handleDatasetChange = (datasetId: DlDatasetId) => {
    setIsTraining(false);
    setCodePhase('init');
    setDl((prev) =>
      createInitialDeepLearningState(
        datasetId,
        prev.activation,
        prev.learningRate,
        prev.l2Reg
      )
    );
  };

  const handleActivationChange = (activation: ActivationId) => {
    setIsTraining(false);
    setCodePhase('forward');
    setDl((prev) =>
      createInitialDeepLearningState(
        prev.datasetId,
        activation,
        prev.learningRate,
        prev.l2Reg
      )
    );
  };

  const handleReset = () => {
    setIsTraining(false);
    setCodePhase('init');
    setDl((prev) =>
      createInitialDeepLearningState(
        prev.datasetId,
        prev.activation,
        prev.learningRate,
        prev.l2Reg
      )
    );
  };

  const handleStep = () => {
    setIsTraining(false);
    setDl((prev) => stepDeepLearningEpoch(prev));
    phaseIdxRef.current = (phaseIdxRef.current + 1) % CODE_PHASE_CYCLE.length;
    setCodePhase(CODE_PHASE_CYCLE[phaseIdxRef.current]);
  };

  const handleBurst = () => {
    setIsTraining(false);
    setDl((prev) => runDeepLearningEpochs(prev, 20));
    setCodePhase('update');
  };

  // 20x20 Decision boundary grid
  const gridResolution = 20;
  const boundaryCells = useMemo(() => {
    const cells: { x: number; y: number; size: number; prob: number }[] = [];
    const cellSpan = 220 / gridResolution;
    for (let row = 0; row < gridResolution; row++) {
      for (let col = 0; col < gridResolution; col++) {
        const x1 = -1.1 + ((col + 0.5) / gridResolution) * 2.2;
        const x2 = 1.1 - ((row + 0.5) / gridResolution) * 2.2;
        const { yHat } = forwardSample(dl, x1, x2);
        cells.push({
          x: 10 + col * cellSpan,
          y: 10 + row * cellSpan,
          size: cellSpan + 0.4,
          prob: yHat,
        });
      }
    }
    return cells;
  }, [dl]);

  const probeResult = useMemo(
    () => forwardSample(dl, probe.x1, probe.x2),
    [dl, probe.x1, probe.x2]
  );

  // Loss & accuracy SVG chart paths
  const maxLoss = Math.max(0.9, ...dl.history.map((h) => h.loss));
  const lossPath = dl.history
    .map((h, i) => {
      const x = 10 + (i / Math.max(1, dl.history.length - 1)) * 260;
      const y = 74 - (h.loss / maxLoss) * 62;
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');

  const accPath = dl.history
    .map((h, i) => {
      const x = 10 + (i / Math.max(1, dl.history.length - 1)) * 260;
      const y = 74 - (h.accuracy / 100) * 62;
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <div data-testid="deep-learning-page" className="space-y-3">
      {/* Row 1: 3-Column Simultaneous Learning Workbench */}
      <div className="grid grid-cols-1 items-stretch gap-3 lg:grid-cols-12">
        {/* Col 1: 2D Decision Boundary Sandbox & Hyperparameters */}
        <section
          aria-label="決策邊界與訓練控制"
          className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 lg:col-span-4"
        >
          <div>
            <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-slate-100 pb-2 dark:border-slate-800">
              <h1 className="font-display text-sm sm:text-base font-semibold text-slate-900 dark:text-slate-100">
                深度學習訓練與決策邊界
              </h1>
              <div className="flex items-center gap-2 font-mono text-xs tabular-nums">
                <span className="text-slate-500 dark:text-slate-400">
                  輪次 <strong className="text-slate-900 dark:text-slate-100">#{dl.epoch}</strong>
                </span>
                <span className="text-slate-300 dark:text-slate-700">·</span>
                <span className="text-slate-500 dark:text-slate-400">
                  準確率{' '}
                  <strong
                    data-testid="dl-accuracy"
                    className="text-emerald-700 dark:text-emerald-400"
                  >
                    {dl.accuracy.toFixed(1)}%
                  </strong>
                </span>
              </div>
            </div>

            {/* Playback Toolbar */}
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                data-testid="dl-train-btn"
                onClick={() => setIsTraining((r) => !r)}
                className={`inline-flex items-center gap-1 rounded-lg px-3 py-1 text-xs font-medium text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  isTraining
                    ? 'bg-amber-600 hover:bg-amber-700'
                    : 'bg-sky-600 hover:bg-sky-700'
                }`}
              >
                {isTraining ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                <span>{isTraining ? '暫停' : '訓練'}</span>
              </button>
              <button
                type="button"
                data-testid="dl-step-btn"
                onClick={handleStep}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <StepForward className="h-3.5 w-3.5" />
                <span>單步</span>
              </button>
              <button
                type="button"
                data-testid="dl-burst-btn"
                onClick={handleBurst}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <FastForward className="h-3.5 w-3.5 text-sky-600 dark:text-sky-400" />
                <span>+20 輪</span>
              </button>
              <button
                type="button"
                data-testid="dl-reset-btn"
                onClick={handleReset}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span>重置</span>
              </button>
            </div>

            {/* Dataset + Activation Selectors */}
            <div className="mt-2 grid grid-cols-1 gap-1.5 xl:grid-cols-2">
              <div className="grid grid-cols-3 gap-0.5 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
                {DATASETS.map((ds) => (
                  <button
                    key={ds.id}
                    type="button"
                    onClick={() => handleDatasetChange(ds.id)}
                    className={`rounded-md px-1.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      dl.datasetId === ds.id
                        ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-slate-100'
                        : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                    }`}
                  >
                    {ds.label}
                  </button>
                ))}
              </div>
              <div className="grid grid-cols-3 gap-0.5 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
                {ACTIVATIONS.map((act) => (
                  <button
                    key={act.id}
                    type="button"
                    data-testid={`dl-act-${act.id}`}
                    onClick={() => handleActivationChange(act.id)}
                    className={`rounded-md px-1.5 py-1 font-mono text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      dl.activation === act.id
                        ? 'bg-white text-sky-700 shadow-xs dark:bg-slate-700 dark:text-sky-300'
                        : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                    }`}
                  >
                    {act.label}
                  </button>
                ))}
              </div>
            </div>

            {/* LR & L2 Sliders */}
            <div className="mt-2 grid grid-cols-2 gap-2.5 text-[11px] tabular-nums">
              <div>
                <div className="flex items-center justify-between text-slate-600 dark:text-slate-400">
                  <span>學習率 η</span>
                  <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                    {dl.learningRate.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.05}
                  max={0.8}
                  step={0.05}
                  value={dl.learningRate}
                  aria-label="學習率"
                  onChange={(e) =>
                    setDl((prev) => ({ ...prev, learningRate: Number(e.target.value) }))
                  }
                  className="rl-slider mt-1 w-full"
                />
              </div>
              <div>
                <div className="flex items-center justify-between text-slate-600 dark:text-slate-400">
                  <span>L2 正規化 λ</span>
                  <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                    {dl.l2Reg.toFixed(3)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.015}
                  step={0.001}
                  value={dl.l2Reg}
                  aria-label="L2 正規化"
                  onChange={(e) =>
                    setDl((prev) => ({ ...prev, l2Reg: Number(e.target.value) }))
                  }
                  className="rl-slider mt-1 w-full"
                />
              </div>
            </div>
          </div>

          {/* 2D Decision Boundary Heatmap */}
          <div className="mt-2 rounded-lg border border-slate-200 bg-slate-50 p-2 dark:border-slate-800 dark:bg-slate-950/60">
            <div className="mb-1 flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-400 tabular-nums">
              <span>點選座標測試前向預測</span>
              <span className="font-mono">
                ({probe.x1.toFixed(1)}, {probe.x2.toFixed(1)}) →{' '}
                <strong className="text-sky-700 dark:text-sky-400">
                  ŷ={probeResult.yHat.toFixed(2)}
                </strong>
              </span>
            </div>
            <svg
              viewBox="0 0 240 240"
              className="mx-auto block aspect-square w-full max-w-[260px] cursor-crosshair rounded border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900"
              role="img"
              aria-label="二維決策邊界分類圖"
              onClick={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                const rx = (e.clientX - rect.left) / rect.width;
                const ry = (e.clientY - rect.top) / rect.height;
                const x1 = Number(Math.max(-1.1, Math.min(1.1, ((rx * 240 - 10) / 220) * 2.2 - 1.1)).toFixed(2));
                const x2 = Number(Math.max(-1.1, Math.min(1.1, 1.1 - ((ry * 240 - 10) / 220) * 2.2)).toFixed(2));
                setProbe({ x1, x2 });
              }}
            >
              {boundaryCells.map((c, idx) => (
                <rect
                  key={idx}
                  x={c.x}
                  y={c.y}
                  width={c.size}
                  height={c.size}
                  fill={probToBoundaryColor(c.prob)}
                />
              ))}
              {/* Axes */}
              <line x1="120" y1="10" x2="120" y2="230" className="stroke-slate-400/50" strokeWidth="0.8" strokeDasharray="3 2" />
              <line x1="10" y1="120" x2="230" y2="120" className="stroke-slate-400/50" strokeWidth="0.8" strokeDasharray="3 2" />
              {/* Data Points */}
              {dl.points.map((pt, idx) => {
                const cx = 10 + ((pt.x1 + 1.1) / 2.2) * 220;
                const cy = 10 + ((1.1 - pt.x2) / 2.2) * 220;
                return (
                  <circle
                    key={idx}
                    cx={cx}
                    cy={cy}
                    r="3.8"
                    fill={pt.label === 1 ? '#0284c7' : '#dc2626'}
                    className="stroke-white dark:stroke-slate-900"
                    strokeWidth="1.2"
                  />
                );
              })}
              {/* Probe crosshair */}
              <circle
                cx={10 + ((probe.x1 + 1.1) / 2.2) * 220}
                cy={10 + ((1.1 - probe.x2) / 2.2) * 220}
                r="5.5"
                fill="none"
                stroke="#0f172a"
                className="dark:stroke-white"
                strokeWidth="1.8"
              />
            </svg>
          </div>
        </section>

        {/* Col 2: Unified Neural Network Architecture (matching RL ModelWeightsVisualizer) */}
        <div className="min-w-0 flex lg:col-span-4">
          <DeepLearningWeightsVisualizer dl={dl} probe={probe} />
        </div>

        {/* Col 3: Synchronized Python Code Walkthrough (matches RL CodeSyncPanel) */}
        <div className="min-w-0 flex lg:col-span-4">
          <DeepLearningCodeSyncPanel
            dl={dl}
            activePhase={codePhase}
            probe={probe}
            probePred={probeResult.yHat}
            onSelectPhase={(nextPhase) => setCodePhase(nextPhase)}
          />
        </div>
      </div>

      {/* Row 2: Convergence Curves + Core Deep Learning Principles */}
      <div className="grid grid-cols-1 items-stretch gap-3 lg:grid-cols-12">
        <section
          aria-label="收斂指標曲線"
          className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 lg:col-span-5"
        >
          <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              訓練收斂指標
            </h2>
            <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
              輪次 #{dl.epoch} · BCE {dl.loss.toFixed(4)}
            </span>
          </div>

          <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-2">
            <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2 dark:border-slate-800 dark:bg-slate-950/60">
              <div className="flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-400 tabular-nums">
                <span>訓練損失 Loss</span>
                <span className="font-mono font-semibold text-red-600 dark:text-red-400">
                  {dl.loss.toFixed(3)}
                </span>
              </div>
              <svg viewBox="0 0 280 84" className="mt-1 block h-auto w-full" role="img" aria-label="訓練損失曲線">
                <line x1="10" y1="74" x2="270" y2="74" className="stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" />
                <path d={lossPath} fill="none" className="stroke-red-600 dark:stroke-red-400" strokeWidth="2" />
              </svg>
            </div>

            <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2 dark:border-slate-800 dark:bg-slate-950/60">
              <div className="flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-400 tabular-nums">
                <span>分類準確率 (%)</span>
                <span className="font-mono font-semibold text-emerald-700 dark:text-emerald-400">
                  {dl.accuracy.toFixed(1)}%
                </span>
              </div>
              <svg viewBox="0 0 280 84" className="mt-1 block h-auto w-full" role="img" aria-label="分類準確率曲線">
                <line x1="10" y1="74" x2="270" y2="74" className="stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" />
                <path d={accPath} fill="none" className="stroke-emerald-600 dark:stroke-emerald-400" strokeWidth="2" />
              </svg>
            </div>
          </div>
        </section>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-3 lg:col-span-7">
          <article className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              激活函數與非線性分割
            </h2>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
              若網路不含非線性激活，多層矩陣相乘仍等價於單條直線，無法解出 XOR 或同心圓分類。透過 Tanh、ReLU 彎曲空間，隱藏層得以組合出非線性決策邊界。
            </p>
          </article>

          <article className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              梯度消失與結構選擇
            </h2>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
              當切換為 Sigmoid 並加深網路時，導數最大值僅 0.25，誤差往回傳遞至 L1 輸入層時梯度常衰減接近 0；改用 ReLU 或 Tanh 可維持較穩定的前層梯度傳導。
            </p>
          </article>

          <article className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              監督式深度學習與 RL 對照
            </h2>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
              本頁展示監督式學習：每筆資料具備標準標籤 y，直接以梯度下降逼近真實答案；強化學習則無標準標籤，須靠環境互動獎勵修正策略或價值網路權重。
            </p>
          </article>
        </div>
      </div>
    </div>
  );
}

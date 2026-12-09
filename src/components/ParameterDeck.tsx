import { AlgorithmId, EnvironmentId, HyperParameters } from '../rl/types';

interface ParameterDeckProps {
  envId: EnvironmentId;
  algorithm: AlgorithmId;
  params: HyperParameters;
  onEnvChange: (envId: EnvironmentId) => void;
  onAlgorithmChange: (algo: AlgorithmId) => void;
  onParamChange: <K extends keyof HyperParameters>(
    key: K,
    value: HyperParameters[K]
  ) => void;
  onRestoreDefaults: () => void;
}

const ENV_OPTIONS: { id: EnvironmentId; label: string; desc: string }[] = [
  { id: 'classic_maze', label: '經典迷宮', desc: '6×6 互動網格' },
  { id: 'cliff_walking', label: '懸崖漫步', desc: '4×12 對照實驗' },
  { id: 'cartpole', label: '倒立擺 CartPole', desc: '連續物理平衡' },
];

const ALGO_OPTIONS: { id: AlgorithmId; label: string; desc: string }[] = [
  { id: 'qlearning', label: 'Q-Learning', desc: 'Off-Policy 最大未來值' },
  { id: 'sarsa', label: 'SARSA', desc: 'On-Policy 實際探索路徑' },
  { id: 'expected_sarsa', label: 'Expected SARSA', desc: '期望策略降低變異' },
];

export function ParameterDeck({
  envId,
  algorithm,
  params,
  onEnvChange,
  onAlgorithmChange,
  onParamChange,
  onRestoreDefaults,
}: ParameterDeckProps) {
  return (
    <section
      aria-label="模型與超參數設定"
      className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3.5">
        <div>
          <h2 className="font-display text-base font-semibold text-slate-900">
            實驗環境與超參數設定
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            所有參數調整會即時套用於訓練迴圈與右側 Python 程式碼
          </p>
        </div>
        <button
          type="button"
          onClick={onRestoreDefaults}
          className="text-xs font-medium text-sky-700 hover:text-sky-800 hover:underline underline-offset-4 cursor-pointer whitespace-nowrap shrink-0"
        >
          還原推薦參數
        </button>
      </div>

      {/* Environment & Algorithm Selectors */}
      <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
        <div>
          <span className="block text-xs font-medium text-slate-700 mb-1.5">
            訓練環境 (Environment)
          </span>
          <div
            role="group"
            aria-label="訓練環境選擇"
            className="grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-1"
          >
            {ENV_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onEnvChange(opt.id)}
                data-testid={`env-btn-${opt.id}`}
                className={`rounded-md px-1.5 py-2 text-center transition-colors cursor-pointer ${
                  envId === opt.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <span className="block text-[11px] sm:text-xs font-semibold whitespace-nowrap">
                  {opt.label}
                </span>
              </button>
            ))}
          </div>
        </div>

        <div>
          <span className="block text-xs font-medium text-slate-700 mb-1.5">
            強化學習演算法 (Algorithm)
          </span>
          <div
            role="group"
            aria-label="強化學習演算法選擇"
            className="grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-1"
          >
            {ALGO_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onAlgorithmChange(opt.id)}
                data-testid={`algo-btn-${opt.id}`}
                className={`rounded-md px-1.5 py-2 text-center transition-colors cursor-pointer ${
                  algorithm === opt.id
                    ? 'bg-white text-sky-700 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <span className="block text-[11px] sm:text-xs font-semibold whitespace-nowrap">
                  {opt.label}
                </span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Hyperparameter Sliders */}
      <div className="mt-5 grid grid-cols-1 gap-x-6 gap-y-4 sm:grid-cols-2 lg:grid-cols-3">
        {/* Learning Rate alpha */}
        <div>
          <div className="flex items-center justify-between text-xs mb-1.5">
            <label htmlFor="slider-alpha" className="font-medium text-slate-700">
              學習率 α (Learning Rate)
            </label>
            <span
              data-testid="val-alpha"
              className="font-mono font-semibold text-slate-900 tabular-nums"
            >
              {params.alpha.toFixed(2)}
            </span>
          </div>
          <input
            id="slider-alpha"
            type="range"
            min={0.01}
            max={1.0}
            step={0.01}
            value={params.alpha}
            onChange={(e) => onParamChange('alpha', parseFloat(e.target.value))}
            className="rl-slider w-full"
          />
          <div className="mt-1 flex justify-between text-[11px] text-slate-400">
            <span>0.01 (平緩)</span>
            <span>1.00 (劇烈)</span>
          </div>
        </div>

        {/* Discount Factor gamma */}
        <div>
          <div className="flex items-center justify-between text-xs mb-1.5">
            <label htmlFor="slider-gamma" className="font-medium text-slate-700">
              折扣因子 γ (Discount)
            </label>
            <span
              data-testid="val-gamma"
              className="font-mono font-semibold text-slate-900 tabular-nums"
            >
              {params.gamma.toFixed(2)}
            </span>
          </div>
          <input
            id="slider-gamma"
            type="range"
            min={0.1}
            max={0.99}
            step={0.01}
            value={params.gamma}
            onChange={(e) => onParamChange('gamma', parseFloat(e.target.value))}
            className="rl-slider w-full"
          />
          <div className="mt-1 flex justify-between text-[11px] text-slate-400">
            <span>0.10 (重眼前)</span>
            <span>0.99 (重遠期)</span>
          </div>
        </div>

        {/* Initial Epsilon */}
        <div>
          <div className="flex items-center justify-between text-xs mb-1.5">
            <label htmlFor="slider-epsilon" className="font-medium text-slate-700">
              初始探索率 ε₀ (Epsilon)
            </label>
            <span
              data-testid="val-epsilon"
              className="font-mono font-semibold text-slate-900 tabular-nums"
            >
              {params.initialEpsilon.toFixed(2)}
            </span>
          </div>
          <input
            id="slider-epsilon"
            type="range"
            min={0.0}
            max={1.0}
            step={0.01}
            value={params.initialEpsilon}
            onChange={(e) =>
              onParamChange('initialEpsilon', parseFloat(e.target.value))
            }
            className="rl-slider w-full"
          />
          <div className="mt-1 flex justify-between text-[11px] text-slate-400">
            <span>0.00 (純貪婪)</span>
            <span>1.00 (純探索)</span>
          </div>
        </div>

        {/* Epsilon Decay */}
        <div>
          <div className="flex items-center justify-between text-xs mb-1.5">
            <label htmlFor="slider-decay" className="font-medium text-slate-700">
              探索衰減率 (ε Decay)
            </label>
            <span className="font-mono font-semibold text-slate-900 tabular-nums">
              {params.epsilonDecay.toFixed(3)}
            </span>
          </div>
          <input
            id="slider-decay"
            type="range"
            min={0.9}
            max={0.999}
            step={0.001}
            value={params.epsilonDecay}
            onChange={(e) =>
              onParamChange('epsilonDecay', parseFloat(e.target.value))
            }
            className="rl-slider w-full"
          />
          <div className="mt-1 flex justify-between text-[11px] text-slate-400">
            <span>0.900 (快速收斂)</span>
            <span>0.999 (長探索)</span>
          </div>
        </div>

        {/* Step Penalty (Grid only) */}
        {envId !== 'cartpole' && (
          <div>
            <div className="flex items-center justify-between text-xs mb-1.5">
              <label htmlFor="slider-penalty" className="font-medium text-slate-700">
                每步移動懲罰 (Step Reward)
              </label>
              <span className="font-mono font-semibold text-slate-900 tabular-nums">
                {params.stepPenalty.toFixed(2)}
              </span>
            </div>
            <input
              id="slider-penalty"
              type="range"
              min={-2.0}
              max={0.0}
              step={0.05}
              value={params.stepPenalty}
              onChange={(e) =>
                onParamChange('stepPenalty', parseFloat(e.target.value))
              }
              className="rl-slider w-full"
            />
            <div className="mt-1 flex justify-between text-[11px] text-slate-400">
              <span>-2.00 (催促捷徑)</span>
              <span>0.00 (無時間成本)</span>
            </div>
          </div>
        )}

        {/* Max Steps per Episode */}
        <div>
          <div className="flex items-center justify-between text-xs mb-1.5">
            <label htmlFor="slider-maxsteps" className="font-medium text-slate-700">
              單回合最大步數
            </label>
            <span className="font-mono font-semibold text-slate-900 tabular-nums">
              {params.maxStepsPerEpisode} 步
            </span>
          </div>
          <input
            id="slider-maxsteps"
            type="range"
            min={30}
            max={300}
            step={10}
            value={params.maxStepsPerEpisode}
            onChange={(e) =>
              onParamChange('maxStepsPerEpisode', parseInt(e.target.value, 10))
            }
            className="rl-slider w-full"
          />
          <div className="mt-1 flex justify-between text-[11px] text-slate-400">
            <span>30 步</span>
            <span>300 步</span>
          </div>
        </div>
      </div>
    </section>
  );
}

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

const ENV_OPTIONS: { id: EnvironmentId; label: string }[] = [
  { id: 'classic_maze', label: '經典迷宮' },
  { id: 'cliff_walking', label: '懸崖漫步' },
  { id: 'cartpole', label: '倒立擺平衡' },
];

const ALGO_OPTIONS: { id: AlgorithmId; label: string }[] = [
  { id: 'qlearning', label: 'Q-Learning' },
  { id: 'sarsa', label: 'SARSA' },
  { id: 'expected_sarsa', label: 'Expected SARSA' },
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
      className="rounded-xl border border-slate-200 bg-white p-3"
    >
      <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2">
        <h2 className="font-display text-sm font-semibold text-slate-900">
          環境與超參數設定
        </h2>
        <button
          type="button"
          onClick={onRestoreDefaults}
          className="text-xs font-medium text-sky-700 hover:text-sky-800 hover:underline underline-offset-4 cursor-pointer whitespace-nowrap shrink-0"
        >
          還原預設值
        </button>
      </div>

      {/* Environment & Algorithm Selectors */}
      <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-[0.9fr_1.1fr]">
        <div className="min-w-0">
          <span className="block text-[11px] font-medium text-slate-600 mb-1">
            訓練環境
          </span>
          <div
            role="group"
            aria-label="訓練環境選擇"
            className="flex items-center gap-0.5 rounded-lg bg-slate-100 p-0.5"
          >
            {ENV_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onEnvChange(opt.id)}
                data-testid={`env-btn-${opt.id}`}
                className={`flex-auto min-w-0 rounded-md px-1.5 py-1 text-center transition-colors cursor-pointer ${
                  envId === opt.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <span className="block text-[11px] font-semibold whitespace-nowrap">
                  {opt.label}
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="min-w-0">
          <span className="block text-[11px] font-medium text-slate-600 mb-1">
            演算法
          </span>
          <div
            role="group"
            aria-label="強化學習演算法選擇"
            className="flex items-center gap-0.5 rounded-lg bg-slate-100 p-0.5"
          >
            {ALGO_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onAlgorithmChange(opt.id)}
                data-testid={`algo-btn-${opt.id}`}
                className={`flex-auto min-w-0 rounded-md px-1.5 py-1 text-center transition-colors cursor-pointer ${
                  algorithm === opt.id
                    ? 'bg-white text-sky-700 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <span className="block text-[11px] font-semibold whitespace-nowrap">
                  {opt.label}
                </span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Compact Hyperparameter Sliders */}
      <div className="mt-2.5 grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-3">
        <div>
          <div className="flex items-center justify-between text-xs mb-1">
            <label htmlFor="slider-alpha" className="font-medium text-slate-700">
              學習率 α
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
        </div>

        <div>
          <div className="flex items-center justify-between text-xs mb-1">
            <label htmlFor="slider-gamma" className="font-medium text-slate-700">
              折扣因子 γ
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
        </div>

        <div>
          <div className="flex items-center justify-between text-xs mb-1">
            <label htmlFor="slider-epsilon" className="font-medium text-slate-700">
              初始探索率 ε₀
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
        </div>

        <div>
          <div className="flex items-center justify-between text-xs mb-1">
            <label htmlFor="slider-decay" className="font-medium text-slate-700">
              探索衰減率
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
        </div>

        {envId !== 'cartpole' && (
          <div>
            <div className="flex items-center justify-between text-xs mb-1">
              <label htmlFor="slider-penalty" className="font-medium text-slate-700">
                每步懲罰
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
          </div>
        )}

        <div>
          <div className="flex items-center justify-between text-xs mb-1">
            <label htmlFor="slider-maxsteps" className="font-medium text-slate-700">
              單回步數上限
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
        </div>
      </div>
    </section>
  );
}

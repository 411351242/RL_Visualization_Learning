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
  { id: 'classic_maze', label: '迷宮' },
  { id: 'cliff_walking', label: '懸崖' },
  { id: 'cartpole', label: '倒立擺' },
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
      aria-label="參數設定"
      className="w-full min-w-0 rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
        <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
          環境與參數
        </h2>
        <button
          type="button"
          onClick={onRestoreDefaults}
          className="text-xs font-medium text-sky-700 hover:text-sky-800 hover:underline underline-offset-4 dark:text-sky-400 dark:hover:text-sky-300 cursor-pointer whitespace-nowrap shrink-0"
        >
          還原預設值
        </button>
      </div>

      {/* Environment & Algorithm Selectors */}
      <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-[0.9fr_1.1fr]">
        <div className="min-w-0">
          <span className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">
            環境
          </span>
          <div
            role="group"
            aria-label="環境選擇"
            className="flex items-center gap-0.5 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800"
          >
            {ENV_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onEnvChange(opt.id)}
                data-testid={`env-btn-${opt.id}`}
                className={`flex-auto min-w-0 rounded-md px-1.5 py-1 text-center transition-colors cursor-pointer ${
                  envId === opt.id
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-slate-100'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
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
          <span className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">
            演算法
          </span>
          <div
            role="group"
            aria-label="演算法選擇"
            className="flex items-center gap-0.5 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800"
          >
            {ALGO_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onAlgorithmChange(opt.id)}
                data-testid={`algo-btn-${opt.id}`}
                className={`flex-auto min-w-0 rounded-md px-1.5 py-1 text-center transition-colors cursor-pointer ${
                  algorithm === opt.id
                    ? 'bg-white text-sky-700 shadow-xs dark:bg-slate-700 dark:text-sky-300'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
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

      {/* Hyperparameter Sliders */}
      <div className="mt-2.5 grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-3">
        <div>
          <div className="flex items-center justify-between text-xs mb-1">
            <label htmlFor="slider-alpha" className="font-medium text-slate-700 dark:text-slate-300">
              學習率 α
            </label>
            <span
              data-testid="val-alpha"
              className="font-mono font-semibold text-slate-900 dark:text-slate-100 tabular-nums"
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
            <label htmlFor="slider-gamma" className="font-medium text-slate-700 dark:text-slate-300">
              折扣因子 γ
            </label>
            <span
              data-testid="val-gamma"
              className="font-mono font-semibold text-slate-900 dark:text-slate-100 tabular-nums"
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
            <label htmlFor="slider-epsilon" className="font-medium text-slate-700 dark:text-slate-300">
              探索率 ε₀
            </label>
            <span
              data-testid="val-epsilon"
              className="font-mono font-semibold text-slate-900 dark:text-slate-100 tabular-nums"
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
            <label htmlFor="slider-decay" className="font-medium text-slate-700 dark:text-slate-300">
              衰減率
            </label>
            <span className="font-mono font-semibold text-slate-900 dark:text-slate-100 tabular-nums">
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
              <label htmlFor="slider-penalty" className="font-medium text-slate-700 dark:text-slate-300">
                步懲罰
              </label>
              <span className="font-mono font-semibold text-slate-900 dark:text-slate-100 tabular-nums">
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
            <label htmlFor="slider-maxsteps" className="font-medium text-slate-700 dark:text-slate-300">
              步數上限
            </label>
            <span className="font-mono font-semibold text-slate-900 dark:text-slate-100 tabular-nums">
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

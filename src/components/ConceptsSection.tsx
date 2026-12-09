import { AlgorithmId, EnvironmentId } from '../rl/types';

interface ConceptsSectionProps {
  onLoadPreset: (envId: EnvironmentId, algorithm: AlgorithmId) => void;
}

export function ConceptsSection({ onLoadPreset }: ConceptsSectionProps) {
  return (
    <section
      id="concepts"
      aria-label="演算法對照"
      className="border-t border-slate-200 pt-3 dark:border-slate-800"
    >
      <h2 className="font-display text-sm sm:text-base font-semibold text-slate-900 dark:text-slate-100">
        演算法對照
      </h2>

      <div className="mt-2 grid grid-cols-1 gap-2.5 md:grid-cols-3">
        <article className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Q-Learning 與 SARSA
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
              Q-Learning 以最大 Q 值估計目標，會沿懸崖邊緣前進；SARSA 依探索動作估計目標，會選擇上方路徑。
            </p>
          </div>
          <div className="mt-2.5 flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => onLoadPreset('cliff_walking', 'qlearning')}
              className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-800 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 transition-colors cursor-pointer"
            >
              懸崖 Q-Learning
            </button>
            <button
              type="button"
              onClick={() => onLoadPreset('cliff_walking', 'sarsa')}
              className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-800 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 transition-colors cursor-pointer"
            >
              懸崖 SARSA
            </button>
          </div>
        </article>

        <article className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              探索與利用
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
              初期以探索率 ε 嘗試路徑，隨回合增加衰減探索率並改為利用策略。
            </p>
          </div>
          <div className="mt-2.5">
            <button
              type="button"
              onClick={() => onLoadPreset('classic_maze', 'expected_sarsa')}
              className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-800 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 transition-colors cursor-pointer"
            >
              迷宮 Expected SARSA
            </button>
          </div>
        </article>

        <article className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              倒立擺狀態離散化
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
              將位置、速度、傾角與角速度離散化後建立 Q 表，可施加左右推力測試控制。
            </p>
          </div>
          <div className="mt-2.5">
            <button
              type="button"
              onClick={() => onLoadPreset('cartpole', 'qlearning')}
              className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-800 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 transition-colors cursor-pointer"
            >
              倒立擺
            </button>
          </div>
        </article>
      </div>
    </section>
  );
}

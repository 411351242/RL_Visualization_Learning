import { AlgorithmId, EnvironmentId } from '../rl/types';

interface ConceptsSectionProps {
  onLoadPreset: (envId: EnvironmentId, algorithm: AlgorithmId) => void;
}

export function ConceptsSection({ onLoadPreset }: ConceptsSectionProps) {
  return (
    <section
      id="concepts"
      aria-label="強化學習演算法對照"
      className="border-t border-slate-200 pt-3"
    >
      <h2 className="font-display text-sm sm:text-base font-semibold text-slate-900">
        演算法差異對照
      </h2>

      <div className="mt-2 grid grid-cols-1 gap-2.5 md:grid-cols-3">
        <article className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900">
              Q-Learning 與 SARSA 懸崖實驗
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              Q-Learning 以理想最優值估計未來，因此貼近懸崖邊緣走捷徑；SARSA 納入實際探索失足風險，會學會繞行上方安全通道。
            </p>
          </div>
          <div className="mt-2.5 flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => onLoadPreset('cliff_walking', 'qlearning')}
              className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-800 hover:bg-slate-100 transition-colors cursor-pointer"
            >
              懸崖 Q-Learning
            </button>
            <button
              type="button"
              onClick={() => onLoadPreset('cliff_walking', 'sarsa')}
              className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-800 hover:bg-slate-100 transition-colors cursor-pointer"
            >
              懸崖 SARSA
            </button>
          </div>
        </article>

        <article className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900">
              探索與利用的權衡
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              初期靠較高探索率 ε 嘗試不同路線，隨回合推進逐步衰減為貪婪利用，讓模型穩定收斂至最高回報策略。
            </p>
          </div>
          <div className="mt-2.5">
            <button
              type="button"
              onClick={() => onLoadPreset('classic_maze', 'expected_sarsa')}
              className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-800 hover:bg-slate-100 transition-colors cursor-pointer"
            >
              迷宮 Expected SARSA
            </button>
          </div>
        </article>

        <article className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900">
              倒立擺連續狀態離散化
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              將位置、速度、傾角與角速度離散化後，表格型學習即可維持擺桿平衡，並可隨時施加左右推力干擾測試模型韌性。
            </p>
          </div>
          <div className="mt-2.5">
            <button
              type="button"
              onClick={() => onLoadPreset('cartpole', 'qlearning')}
              className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-800 hover:bg-slate-100 transition-colors cursor-pointer"
            >
              倒立擺實驗
            </button>
          </div>
        </article>
      </div>
    </section>
  );
}

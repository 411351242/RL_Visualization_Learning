import { AlgorithmId, EnvironmentId } from '../rl/types';

interface ConceptsSectionProps {
  onLoadPreset: (envId: EnvironmentId, algorithm: AlgorithmId) => void;
}

export function ConceptsSection({ onLoadPreset }: ConceptsSectionProps) {
  return (
    <section
      id="concepts"
      aria-label="強化學習核心觀念解析"
      className="border-t border-slate-200 pt-10"
    >
      <div className="max-w-2xl">
        <h2 className="font-display text-xl font-semibold text-slate-900">
          實驗室觀察指南與核心演算法對照
        </h2>
        <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
          透過上方模擬器切換不同演算法與環境，直接驗證強化學習理論在真實訓練中的行為差異。
        </p>
      </div>

      <div className="mt-6 grid grid-cols-1 gap-6 md:grid-cols-3">
        <article className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-6">
          <div>
            <div className="text-xs font-medium text-sky-700">
              01 · Off-Policy 與 On-Policy 的經典對比
            </div>
            <h3 className="mt-2 font-display text-base font-semibold text-slate-900">
              Q-Learning vs SARSA 懸崖實驗
            </h3>
            <p className="mt-2 text-sm leading-relaxed text-slate-600">
              在懸崖漫步環境中，Q-Learning 使用 <code className="font-mono text-xs text-slate-800">max Q(s′, a′)</code> 估計理想最優路徑，因此會貼著懸崖邊緣走捷徑；SARSA 則考量探索期可能隨機失足，因而學會繞行上方安全通道。
            </p>
          </div>
          <div className="mt-5 flex flex-wrap gap-2 border-t border-slate-100 pt-4">
            <button
              type="button"
              onClick={() => onLoadPreset('cliff_walking', 'qlearning')}
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-100 transition-colors cursor-pointer"
            >
              載入懸崖 Q-Learning
            </button>
            <button
              type="button"
              onClick={() => onLoadPreset('cliff_walking', 'sarsa')}
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-100 transition-colors cursor-pointer"
            >
              載入懸崖 SARSA
            </button>
          </div>
        </article>

        <article className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-6">
          <div>
            <div className="text-xs font-medium text-amber-700">
              02 · 探索與利用 (Exploration vs Exploitation)
            </div>
            <h3 className="mt-2 font-display text-base font-semibold text-slate-900">
              為什麼需要 ε-Greedy 與衰減？
            </h3>
            <p className="mt-2 text-sm leading-relaxed text-slate-600">
              訓練初期代理人對環境一無所知，需靠較高的探索率 ε 嘗試不同路線（甚至收集額外金幣）；隨著回合推進，ε 按衰減率下降，模型逐步轉為穩定利用已收斂的最優策略。
            </p>
          </div>
          <div className="mt-5 flex flex-wrap gap-2 border-t border-slate-100 pt-4">
            <button
              type="button"
              onClick={() => onLoadPreset('classic_maze', 'expected_sarsa')}
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-100 transition-colors cursor-pointer"
            >
              體驗迷宮 Expected SARSA
            </button>
          </div>
        </article>

        <article className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-6">
          <div>
            <div className="text-xs font-medium text-emerald-700">
              03 · 連續狀態離散化控制
            </div>
            <h3 className="mt-2 font-display text-base font-semibold text-slate-900">
              CartPole 倒立擺即時平衡
            </h3>
            <p className="mt-2 text-sm leading-relaxed text-slate-600">
              將小車位置、速度、擺桿角度與角速度四維連續物理量離散化為狀態箱，即可使用表格型 Q-Learning 在數百回合內學會平衡控制，並可在測試模式下點擊推力干擾測試模型韌性。
            </p>
          </div>
          <div className="mt-5 flex flex-wrap gap-2 border-t border-slate-100 pt-4">
            <button
              type="button"
              onClick={() => onLoadPreset('cartpole', 'qlearning')}
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-100 transition-colors cursor-pointer"
            >
              載入 CartPole 物理平衡
            </button>
          </div>
        </article>
      </div>
    </section>
  );
}

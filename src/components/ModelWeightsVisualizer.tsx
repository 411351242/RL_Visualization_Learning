import { useState } from 'react';
import {
  CARTPOLE_ACTION_NAMES,
  GRID_ACTION_ARROWS,
  GRID_ACTION_NAMES,
  cartPoleStateToKey,
  gridPosToKey,
} from '../rl/environments';
import {
  computeActionProbabilities,
  getActionCount,
  getQValues,
} from '../rl/algorithms';
import { CartPoleAction, GridAction, SimulationState } from '../rl/types';

interface ModelWeightsVisualizerProps {
  sim: SimulationState;
}

export function ModelWeightsVisualizer({ sim }: ModelWeightsVisualizerProps) {
  const [pinnedStateKey, setPinnedStateKey] = useState<string | null>(null);

  const actionCount = getActionCount(sim.envId);
  const trace = sim.lastTrace;

  const liveStateKey =
    trace?.stateKey ??
    (sim.envId === 'cartpole'
      ? cartPoleStateToKey(sim.cartPole)
      : gridPosToKey(sim.agentPos));

  const inspectedKey = pinnedStateKey ?? liveStateKey;
  const isFollowingLive = pinnedStateKey === null || pinnedStateKey === trace?.stateKey;

  const currentWeights = getQValues(sim.qTable, inspectedKey, actionCount);
  const beforeWeights =
    isFollowingLive && trace && trace.beforeWeights.length === actionCount
      ? trace.beforeWeights
      : currentWeights;

  const probsAfter = computeActionProbabilities(currentWeights);
  const probsBefore = computeActionProbabilities(beforeWeights);

  let maxAbsQ = 1;
  for (const key of Object.keys(sim.qTable)) {
    for (const v of sim.qTable[key]) {
      const a = Math.abs(v);
      if (a > maxAbsQ) maxAbsQ = a;
    }
  }

  const getActionShortLabel = (idx: number) => {
    if (sim.envId === 'cartpole') {
      return idx === 0 ? '← 向左推力' : '→ 向右推力';
    }
    return `${GRID_ACTION_ARROWS[idx as GridAction]} ${GRID_ACTION_NAMES[idx as GridAction]}`;
  };

  const traceKeyId = trace ? `${trace.episode}-${trace.stepInEpisode}` : 'idle';
  const learnedCount = Object.keys(sim.qTable).length;

  const cartPoleEntries =
    sim.envId === 'cartpole'
      ? Object.entries(sim.qTable)
          .sort((a, b) => {
            if (a[0] === liveStateKey) return -1;
            if (b[0] === liveStateKey) return 1;
            const maxA = Math.max(...a[1].map(Math.abs));
            const maxB = Math.max(...b[1].map(Math.abs));
            return maxB - maxA;
          })
          .slice(0, 6)
      : [];

  return (
    <section
      id="weights-visualizer"
      data-testid="weights-visualizer"
      aria-label="模型權重變化"
      className="min-w-0 rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            模型權重變化
          </h2>
          <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
            狀態 ({inspectedKey}) · 已學 {learnedCount} 態
          </span>
        </div>

        <div className="flex items-center gap-2 text-xs tabular-nums">
          {trace && isFollowingLive && (
            <span
              key={`flow-${traceKeyId}`}
              className={`animate-rl-weight-pop font-mono text-[11px] font-semibold ${
                trace.deltaWeight > 1e-5
                  ? 'text-emerald-700 dark:text-emerald-400'
                  : trace.deltaWeight < -1e-5
                  ? 'text-red-600 dark:text-red-400'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              ΔQ = {trace.deltaWeight >= 0 ? `+${trace.deltaWeight.toFixed(3)}` : trace.deltaWeight.toFixed(3)}
            </span>
          )}
          {pinnedStateKey && (
            <button
              type="button"
              onClick={() => setPinnedStateKey(null)}
              className="text-[11px] font-medium text-sky-700 hover:underline underline-offset-4 dark:text-sky-400 cursor-pointer whitespace-nowrap"
            >
              跟隨
            </button>
          )}
        </div>
      </div>

      {/* Weight Bars + Matrix */}
      <div className="mt-2.5 grid grid-cols-1 gap-2.5 sm:grid-cols-12">
        {/* Action Weight Bars */}
        <div className="min-w-0 sm:col-span-7 space-y-1.5">
          {currentWeights.map((wAfter, idx) => {
            const wBefore = beforeWeights[idx] ?? wAfter;
            const isUpdatedAction =
              isFollowingLive &&
              trace !== null &&
              trace.stateKey === inspectedKey &&
              trace.action === idx;
            const delta = isUpdatedAction ? trace.deltaWeight : 0;
            const barRatio = Math.min(1, Math.abs(wAfter) / maxAbsQ);
            const probPct = Math.round((probsAfter[idx] ?? 0) * 100);
            const probDeltaPct = Math.round(
              ((probsAfter[idx] ?? 0) - (probsBefore[idx] ?? 0)) * 100
            );

            return (
              <div
                key={idx}
                data-testid={`weight-row-${idx}`}
                data-updated={isUpdatedAction ? 'true' : 'false'}
                className={`rounded-md border px-2 py-1 transition-colors ${
                  isUpdatedAction
                    ? 'border-sky-400 bg-sky-50/70 dark:border-sky-500 dark:bg-sky-950/40'
                    : 'border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900/70'
                }`}
              >
                <div className="flex items-center justify-between gap-2 text-[11px] tabular-nums">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span
                      className={`font-medium truncate ${
                        isUpdatedAction
                          ? 'text-sky-900 font-semibold dark:text-sky-300'
                          : 'text-slate-800 dark:text-slate-200'
                      }`}
                    >
                      {getActionShortLabel(idx)}
                    </span>
                    {isUpdatedAction && Math.abs(delta) > 1e-6 && (
                      <span
                        key={`delta-${traceKeyId}-${idx}`}
                        data-testid="active-weight-delta"
                        className={`animate-rl-weight-pop font-mono text-[10px] font-semibold shrink-0 ${
                          delta >= 0
                            ? 'text-emerald-700 dark:text-emerald-400'
                            : 'text-red-600 dark:text-red-400'
                        }`}
                      >
                        {delta >= 0 ? `▲+${delta.toFixed(2)}` : `▼${delta.toFixed(2)}`}
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-1.5 font-mono text-[11px] shrink-0">
                    {isUpdatedAction && Math.abs(delta) > 1e-6 ? (
                      <span>
                        <span className="text-slate-400 dark:text-slate-500">{wBefore.toFixed(2)}→</span>
                        <strong className="font-semibold text-slate-900 dark:text-slate-100">
                          {wAfter.toFixed(2)}
                        </strong>
                      </span>
                    ) : (
                      <strong className="font-semibold text-slate-900 dark:text-slate-100">
                        {wAfter.toFixed(2)}
                      </strong>
                    )}
                    <span className="text-slate-300 dark:text-slate-600">·</span>
                    <span className="text-slate-600 dark:text-slate-400">
                      {probPct}%
                      {isUpdatedAction && probDeltaPct !== 0 && (
                        <span
                          className={
                            probDeltaPct > 0
                              ? 'ml-0.5 text-emerald-700 dark:text-emerald-400'
                              : 'ml-0.5 text-red-600 dark:text-red-400'
                          }
                        >
                          ({probDeltaPct > 0 ? `+${probDeltaPct}%` : `${probDeltaPct}%`})
                        </span>
                      )}
                    </span>
                  </div>
                </div>

                <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                  <div
                    style={{
                      transform: `scaleX(${Math.max(0.02, barRatio)})`,
                      transformOrigin: 'left center',
                    }}
                    className={`h-full w-full rounded-full transition-transform duration-200 ease-out ${
                      wAfter > 0.001
                        ? 'bg-emerald-500'
                        : wAfter < -0.001
                        ? 'bg-red-500'
                        : 'bg-slate-300 dark:bg-slate-700'
                    }`}
                  />
                </div>
              </div>
            );
          })}
        </div>

        {/* Parameter Matrix */}
        <div className="min-w-0 sm:col-span-5 flex flex-col justify-between rounded-lg border border-slate-200 bg-slate-50 p-2 dark:border-slate-800 dark:bg-slate-950/60">
          <div>
            <div className="flex items-center justify-between text-[11px] mb-1">
              <span className="font-medium text-slate-800 dark:text-slate-200">權重矩陣</span>
              <span className="text-[10px] text-slate-500 dark:text-slate-400">點選檢視</span>
            </div>

            {sim.envId !== 'cartpole' ? (
              <div
                className="mx-auto grid gap-0.5"
                style={{
                  gridTemplateColumns: `repeat(${sim.gridConfig.cols}, minmax(0, 1fr))`,
                }}
              >
                {sim.gridConfig.cells.map((rowCells, r) =>
                  rowCells.map((cellType, c) => {
                    const key = `${r},${c}`;
                    const qRow = sim.qTable[key];
                    const isActiveUpdated =
                      trace?.stateKey === key && sim.mode === 'train';
                    const isInspected = inspectedKey === key;
                    const maxW = qRow ? Math.max(...qRow) : 0;
                    const minW = qRow ? Math.min(...qRow) : 0;
                    const dominant = Math.abs(maxW) >= Math.abs(minW) ? maxW : minW;
                    const alpha =
                      Math.abs(dominant) < 0.001
                        ? 0
                        : Math.min(0.85, 0.18 + (Math.abs(dominant) / maxAbsQ) * 0.65);

                    const bgStyle =
                      cellType === 'wall'
                        ? 'bg-slate-800 dark:bg-slate-950'
                        : dominant > 0.001 || dominant < -0.001
                        ? ''
                        : 'bg-white dark:bg-slate-800/80';

                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={() => setPinnedStateKey(key)}
                        aria-label={`檢視狀態 (${r}, ${c}) 權重`}
                        className={`relative aspect-square w-full rounded-[2px] border border-slate-200 dark:border-slate-700 cursor-pointer ${bgStyle} ${
                          isInspected ? 'ring-2 ring-sky-600 dark:ring-sky-400 z-10' : ''
                        }`}
                        style={
                          cellType !== 'wall' && alpha > 0
                            ? {
                                backgroundColor:
                                  dominant >= 0
                                    ? `rgba(5, 150, 105, ${alpha.toFixed(2)})`
                                    : `rgba(220, 38, 38, ${alpha.toFixed(2)})`,
                              }
                            : undefined
                        }
                      >
                        {isActiveUpdated && (
                          <span
                            key={`pulse-${traceKeyId}-${key}`}
                            aria-hidden="true"
                            className="animate-rl-matrix-pulse pointer-events-none absolute inset-0 rounded-[2px] ring-2 ring-sky-500"
                          />
                        )}
                      </button>
                    );
                  })
                )}
              </div>
            ) : (
              <div className="space-y-1 text-[10px] font-mono tabular-nums">
                {cartPoleEntries.length === 0 ? (
                  <div className="rounded border border-dashed border-slate-200 bg-white px-2 py-4 text-center font-sans text-[11px] text-slate-400 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-500">
                    執行後顯示權重
                  </div>
                ) : (
                  cartPoleEntries.map(([stateKey, vals]) => {
                    const isUpdated = trace?.stateKey === stateKey;
                    const isInspected = inspectedKey === stateKey;
                    return (
                      <button
                        key={stateKey}
                        type="button"
                        onClick={() => setPinnedStateKey(stateKey)}
                        className={`flex w-full items-center justify-between rounded border px-2 py-1 text-left transition-colors cursor-pointer ${
                          isUpdated
                            ? 'border-sky-400 bg-sky-50 dark:border-sky-500 dark:bg-sky-950/40'
                            : isInspected
                            ? 'border-slate-400 bg-white dark:border-slate-500 dark:bg-slate-800'
                            : 'border-slate-200 bg-white hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:hover:bg-slate-800'
                        }`}
                      >
                        <span className="text-slate-700 dark:text-slate-300 truncate max-w-[78px]">
                          {stateKey}
                        </span>
                        <div className="flex items-center gap-1.5">
                          <span
                            className={
                              vals[0] >= vals[1]
                                ? 'font-semibold text-sky-700 dark:text-sky-400'
                                : 'text-slate-500 dark:text-slate-400'
                            }
                            title={CARTPOLE_ACTION_NAMES[0 as CartPoleAction]}
                          >
                            ←{vals[0].toFixed(1)}
                          </span>
                          <span className="text-slate-300 dark:text-slate-600">|</span>
                          <span
                            className={
                              vals[1] > vals[0]
                                ? 'font-semibold text-sky-700 dark:text-sky-400'
                                : 'text-slate-500 dark:text-slate-400'
                            }
                            title={CARTPOLE_ACTION_NAMES[1 as CartPoleAction]}
                          >
                            →{vals[1].toFixed(1)}
                          </span>
                        </div>
                      </button>
                    );
                  })
                )}
              </div>
            )}
          </div>

          <div className="mt-2 flex items-center justify-between text-[10px] text-slate-500 dark:text-slate-400 border-t border-slate-200 dark:border-slate-800 pt-1.5">
            <span>綠正向 · 紅負向</span>
            <span>藍框寫入中</span>
          </div>
        </div>
      </div>
    </section>
  );
}

import { useMemo } from 'react';
import {
  CARTPOLE_THETA_THRESHOLD,
  CARTPOLE_X_THRESHOLD,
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
import { GridAction, SimulationState } from '../rl/types';

interface ModelWeightsVisualizerProps {
  sim: SimulationState;
}

const BASE_W1: number[][] = [
  [0.72, -0.35, 0.48, -0.22],
  [-0.41, 0.68, -0.25, 0.54],
  [0.33, 0.52, -0.61, 0.29],
  [-0.58, -0.29, 0.64, 0.42],
  [0.24, -0.62, 0.37, 0.59],
];

const BASE_W2: number[][] = [
  [0.55, -0.31, 0.42, -0.27, 0.38],
  [-0.39, 0.61, 0.28, 0.49, -0.34],
  [0.31, 0.44, -0.57, 0.35, 0.46],
  [-0.48, -0.26, 0.53, 0.62, -0.29],
  [0.29, -0.52, 0.36, -0.41, 0.64],
];

export function ModelWeightsVisualizer({ sim }: ModelWeightsVisualizerProps) {
  const actionCount = getActionCount(sim.envId);
  const trace = sim.lastTrace;

  const inspectedKey =
    trace?.stateKey ??
    (sim.envId === 'cartpole'
      ? cartPoleStateToKey(sim.cartPole)
      : gridPosToKey(sim.agentPos));

  const currentWeights = getQValues(sim.qTable, inspectedKey, actionCount);
  const probsAfter = computeActionProbabilities(currentWeights);

  let maxAbsQ = 1;
  for (const key of Object.keys(sim.qTable)) {
    for (const v of sim.qTable[key]) {
      const a = Math.abs(v);
      if (a > maxAbsQ) maxAbsQ = a;
    }
  }

  const getActionShortLabel = (idx: number) => {
    if (sim.envId === 'cartpole') {
      return idx === 0 ? '← 左' : '→ 右';
    }
    return `${GRID_ACTION_ARROWS[idx as GridAction]} ${GRID_ACTION_NAMES[idx as GridAction]}`;
  };

  const getActionArrowOnly = (idx: number) => {
    if (sim.envId === 'cartpole') {
      return idx === 0 ? '←' : '→';
    }
    return GRID_ACTION_ARROWS[idx as GridAction];
  };

  const traceKeyId = trace ? `${trace.episode}-${trace.stepInEpisode}` : 'idle';

  const stateFeatures = useMemo(() => {
    if (sim.envId === 'cartpole') {
      const c = sim.cartPole;
      return [
        { label: 'x', value: Math.max(-1, Math.min(1, c.x / CARTPOLE_X_THRESHOLD)) },
        { label: 'ẋ', value: Math.tanh(c.xDot / 2) },
        { label: 'θ', value: Math.max(-1, Math.min(1, c.theta / CARTPOLE_THETA_THRESHOLD)) },
        { label: 'θ̇', value: Math.tanh(c.thetaDot / 2) },
      ];
    }
    const [rStr, cStr] = inspectedKey.split(',');
    const r = Number(rStr) || 0;
    const c = Number(cStr) || 0;
    const rows = Math.max(2, sim.gridConfig.rows);
    const cols = Math.max(2, sim.gridConfig.cols);
    return [
      { label: 'r', value: (r / (rows - 1)) * 2 - 1 },
      { label: 'c', value: (c / (cols - 1)) * 2 - 1 },
      { label: 'dy', value: (sim.gridConfig.goal.row - r) / (rows - 1) },
      { label: 'dx', value: (sim.gridConfig.goal.col - c) / (cols - 1) },
    ];
  }, [sim.envId, sim.cartPole, sim.gridConfig, inspectedKey]);

  const networkModel = useMemo(() => {
    const xVec = stateFeatures.map((f) => f.value);
    const qNorm = currentWeights.map((q) => Math.max(-1, Math.min(1, q / maxAbsQ)));
    const qEnergy =
      qNorm.reduce((sum, v) => sum + Math.abs(v), 0) / Math.max(1, qNorm.length);

    const w1 = BASE_W1.map((row, hIdx) =>
      row.map(
        (base, iIdx) =>
          base * (0.75 + 0.5 * qEnergy) +
          (qNorm[iIdx % qNorm.length] ?? 0) * 0.25 * (hIdx % 2 === 0 ? 1 : -1)
      )
    );
    const h1 = w1.map((row) =>
      Math.tanh(row.reduce((acc, w, idx) => acc + w * xVec[idx], 0))
    );

    const w2 = BASE_W2.map((row, h2Idx) =>
      row.map((base, h1Idx) => base + (qNorm[(h2Idx + h1Idx) % qNorm.length] ?? 0) * 0.3)
    );
    const h2 = w2.map((row) =>
      Math.tanh(row.reduce((acc, w, idx) => acc + w * h1[idx], 0))
    );

    const wOut = Array.from({ length: actionCount }, (_, aIdx) =>
      h2.map((act, h2Idx) => {
        const signBias = h2Idx % 2 === 0 ? 1 : 0.7;
        return (qNorm[aIdx] ?? 0) * signBias + act * 0.22;
      })
    );

    return { xVec, h1, h2, w1, w2, wOut };
  }, [stateFeatures, currentWeights, maxAbsQ, actionCount]);

  const inputYs = [62, 98, 134, 170];
  const hidden1Ys = [28, 66, 104, 142, 180];
  const hidden2Ys = [28, 66, 104, 142, 180];
  const outputYs = actionCount === 2 ? [68, 142] : [38, 82, 126, 170];

  const activeAction =
    trace !== null && trace.stateKey === inspectedKey
      ? trace.action
      : probsAfter.indexOf(Math.max(...probsAfter));
  const hasActiveUpdate =
    trace !== null &&
    trace.stateKey === inspectedKey &&
    Math.abs(trace.deltaWeight) > 1e-6;

  const { policyCurvePath, peakDotX, peakDotY } = useMemo(() => {
    const baseX = 434;
    const peakAmp = 42;
    const sigma = actionCount === 2 ? 24 : 16;
    const curveXAt = (y: number) => {
      let density = 0;
      for (let a = 0; a < actionCount; a++) {
        const dy = y - outputYs[a];
        density += (probsAfter[a] ?? 0) * Math.exp(-(dy * dy) / (2 * sigma * sigma));
      }
      return baseX + density * peakAmp;
    };

    const samples: { x: number; y: number }[] = [];
    for (let y = 20; y <= 190; y += 4) {
      samples.push({ x: curveXAt(y), y });
    }
    const pathStr = samples
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
      .join(' ');
    const dotY = outputYs[activeAction] ?? 104;
    return {
      policyCurvePath: pathStr,
      peakDotX: curveXAt(dotY),
      peakDotY: dotY,
    };
  }, [actionCount, outputYs, probsAfter, activeAction]);

  return (
    <section
      id="weights-visualizer"
      data-testid="weights-visualizer"
      aria-label="模型權重架構"
      className="min-w-0 rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
        <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
          模型權重架構
        </h2>
        <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
          狀態 ({inspectedKey})
        </span>
      </div>

      {/* Neural Network Weight Architecture Diagram */}
      <div className="mt-2 overflow-hidden rounded-lg border border-slate-200 bg-slate-50/80 p-1.5 dark:border-slate-800 dark:bg-slate-950/60">
        <svg
          viewBox="0 0 560 212"
          className="block h-auto w-full"
          role="img"
          aria-label="神經網路權重與策略分佈架構圖"
        >
          {/* Agent Enclosure */}
          <rect
            x="6"
            y="6"
            width="484"
            height="200"
            rx="8"
            className="fill-white/70 stroke-slate-300 dark:fill-slate-900/50 dark:stroke-slate-700"
            strokeWidth="1.2"
          />
          <text
            x="14"
            y="21"
            className="fill-slate-600 font-display text-[11px] font-semibold dark:fill-slate-300"
          >
            Agent
          </text>
          <text
            x="212"
            y="17"
            textAnchor="middle"
            className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400"
          >
            網路權重參數 θ
          </text>

          {/* State Box */}
          <rect
            x="14"
            y="26"
            width="64"
            height="164"
            rx="6"
            className="fill-slate-100 stroke-slate-300 dark:fill-slate-800 dark:stroke-slate-600"
            strokeWidth="1.2"
          />
          <text
            x="46"
            y="42"
            textAnchor="middle"
            className="fill-slate-800 font-display text-[11px] font-semibold dark:fill-slate-100"
          >
            State
          </text>
          <line
            x1="20"
            y1="48"
            x2="72"
            y2="48"
            className="stroke-slate-300 dark:stroke-slate-600"
            strokeWidth="0.8"
          />
          {stateFeatures.map((feat, i) => (
            <g key={feat.label}>
              <text
                x="22"
                y={inputYs[i] + 3}
                className="fill-slate-500 font-mono text-[9px] dark:fill-slate-400"
              >
                {feat.label}
              </text>
              <text
                x="70"
                y={inputYs[i] + 3}
                textAnchor="end"
                className="fill-slate-800 font-mono text-[9px] font-semibold dark:fill-slate-200"
              >
                {feat.value.toFixed(1)}
              </text>
              <line
                x1="78"
                y1={inputYs[i]}
                x2="112"
                y2={inputYs[i]}
                className="stroke-slate-400 dark:stroke-slate-600"
                strokeWidth="1.2"
              />
            </g>
          ))}

          {/* Edges: Input (4) -> Hidden 1 (5) */}
          {inputYs.map((y1, i) =>
            hidden1Ys.map((y2, j) => {
              const w = networkModel.w1[j]?.[i] ?? 0;
              const mag = Math.min(1, Math.abs(w));
              const strokeColor =
                w >= 0
                  ? `rgba(16, 185, 129, ${(0.18 + mag * 0.48).toFixed(2)})`
                  : `rgba(239, 68, 68, ${(0.18 + mag * 0.48).toFixed(2)})`;
              return (
                <line
                  key={`e1-${i}-${j}`}
                  x1="120"
                  y1={y1}
                  x2="200"
                  y2={y2}
                  stroke={strokeColor}
                  strokeWidth={0.8 + mag * 1.1}
                />
              );
            })
          )}

          {/* Edges: Hidden 1 (5) -> Hidden 2 (5) */}
          {hidden1Ys.map((y1, i) =>
            hidden2Ys.map((y2, j) => {
              const w = networkModel.w2[j]?.[i] ?? 0;
              const mag = Math.min(1, Math.abs(w));
              const strokeColor =
                w >= 0
                  ? `rgba(16, 185, 129, ${(0.18 + mag * 0.48).toFixed(2)})`
                  : `rgba(239, 68, 68, ${(0.18 + mag * 0.48).toFixed(2)})`;
              return (
                <line
                  key={`e2-${i}-${j}`}
                  x1="208"
                  y1={y1}
                  x2="288"
                  y2={y2}
                  stroke={strokeColor}
                  strokeWidth={0.8 + mag * 1.1}
                />
              );
            })
          )}

          {/* Edges: Hidden 2 (5) -> Output Layer */}
          {hidden2Ys.map((y1, i) =>
            outputYs.map((y2, a) => {
              const w = networkModel.wOut[a]?.[i] ?? 0;
              const mag = Math.min(1, Math.abs(w));
              const isUpdatedEdge = hasActiveUpdate && a === activeAction;
              const baseColor =
                w >= 0
                  ? `rgba(5, 150, 105, ${(0.22 + mag * 0.62).toFixed(2)})`
                  : `rgba(220, 38, 38, ${(0.22 + mag * 0.62).toFixed(2)})`;
              return (
                <g key={`e3-${i}-${a}`}>
                  <line
                    x1="296"
                    y1={y1}
                    x2="372"
                    y2={y2}
                    stroke={isUpdatedEdge ? '#0284c7' : baseColor}
                    strokeWidth={isUpdatedEdge ? 1.8 : 0.9 + mag * 1.3}
                  />
                  {isUpdatedEdge && (
                    <line
                      key={`pulse-${traceKeyId}-${i}-${a}`}
                      x1="296"
                      y1={y1}
                      x2="372"
                      y2={y2}
                      stroke={trace!.deltaWeight >= 0 ? '#10b981' : '#ef4444'}
                      strokeWidth="2.1"
                      className="animate-rl-synapse"
                    />
                  )}
                </g>
              );
            })
          )}

          {/* Input Nodes */}
          {inputYs.map((y, i) => {
            const act = Math.abs(networkModel.xVec[i] ?? 0);
            return (
              <circle
                key={`in-${i}`}
                cx="116"
                cy={y}
                r="6"
                className="stroke-slate-700 dark:stroke-slate-300"
                fill={act > 0.45 ? '#e0f2fe' : '#ffffff'}
                strokeWidth="1.6"
              />
            );
          })}

          {/* Hidden Layer 1 Nodes */}
          {hidden1Ys.map((y, i) => {
            const act = networkModel.h1[i] ?? 0;
            const fill =
              act > 0.15 ? '#d1fae5' : act < -0.15 ? '#fee2e2' : '#ffffff';
            return (
              <circle
                key={`h1-${i}`}
                cx="204"
                cy={y}
                r="6.5"
                className="stroke-slate-700 dark:stroke-slate-300"
                fill={fill}
                strokeWidth="1.6"
              />
            );
          })}

          {/* Hidden Layer 2 Nodes */}
          {hidden2Ys.map((y, i) => {
            const act = networkModel.h2[i] ?? 0;
            const fill =
              act > 0.15 ? '#d1fae5' : act < -0.15 ? '#fee2e2' : '#ffffff';
            return (
              <circle
                key={`h2-${i}`}
                cx="292"
                cy={y}
                r="6.5"
                className="stroke-slate-700 dark:stroke-slate-300"
                fill={fill}
                strokeWidth="1.6"
              />
            );
          })}

          {/* Output Layer Nodes + Policy Curve π(s,a) */}
          <text
            x="432"
            y="20"
            textAnchor="middle"
            className="fill-slate-600 font-mono text-[10px] dark:fill-slate-300"
          >
            策略 π(s, a)
          </text>

          {outputYs.map((y, a) => {
            const isBest = a === activeAction;
            const qVal = currentWeights[a] ?? 0;
            const prob = Math.round((probsAfter[a] ?? 0) * 100);
            const isUpdated = hasActiveUpdate && a === activeAction;
            return (
              <g key={`out-${a}`}>
                <circle
                  cx="376"
                  cy={y}
                  r="7"
                  className={
                    isUpdated
                      ? 'stroke-sky-600 dark:stroke-sky-400'
                      : isBest
                      ? 'stroke-emerald-600 dark:stroke-emerald-400'
                      : 'stroke-slate-700 dark:stroke-slate-300'
                  }
                  fill={
                    isUpdated
                      ? '#bae6fd'
                      : qVal > 0.01
                      ? '#d1fae5'
                      : qVal < -0.01
                      ? '#fee2e2'
                      : '#ffffff'
                  }
                  strokeWidth={isUpdated || isBest ? '2.2' : '1.6'}
                />
                <text
                  x="388"
                  y={y + 3.5}
                  className={`font-mono text-[10px] ${
                    isBest
                      ? 'fill-sky-700 font-bold dark:fill-sky-400'
                      : 'fill-slate-600 dark:fill-slate-400'
                  }`}
                >
                  {getActionArrowOnly(a)} {prob}%
                </text>
              </g>
            );
          })}

          {/* Policy Distribution Curve */}
          <path
            d={policyCurvePath}
            fill="none"
            className="stroke-slate-600 dark:stroke-slate-300"
            strokeWidth="1.6"
          />

          {/* Take Action Arrow & Badge */}
          <circle
            cx={peakDotX}
            cy={peakDotY}
            r="3.8"
            className="fill-sky-600 dark:fill-sky-400"
          />
          <line
            x1={peakDotX}
            y1={peakDotY}
            x2="498"
            y2={peakDotY}
            className="stroke-sky-600 dark:stroke-sky-400"
            strokeWidth="1.8"
          />
          <polygon
            points={`498,${peakDotY - 3.5} 505,${peakDotY} 498,${peakDotY + 3.5}`}
            className="fill-sky-600 dark:fill-sky-400"
          />

          <rect
            x="507"
            y={peakDotY - 18}
            width="49"
            height="36"
            rx="6"
            className="fill-sky-600 dark:fill-sky-500"
          />
          <text
            x="531.5"
            y={peakDotY - 3}
            textAnchor="middle"
            className="fill-white font-display text-[9px] font-medium"
          >
            動作
          </text>
          <text
            x="531.5"
            y={peakDotY + 11}
            textAnchor="middle"
            className="fill-white font-mono text-[10px] font-bold"
          >
            {getActionShortLabel(activeAction)}
          </text>
        </svg>
      </div>

      {/* Explanation & Legend */}
      <div className="mt-2 space-y-1 text-[11px] text-slate-600 dark:text-slate-400">
        <p>輸入狀態特徵經網路權重 θ 計算各動作機率分佈 π(s, a) 並輸出動作，訓練時依回饋誤差同步更新連線權重。</p>
        <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-500 dark:text-slate-400">
          <span>綠正向權重 · 紅負向權重</span>
          <span>藍線權重寫入中</span>
        </div>
      </div>
    </section>
  );
}

import { useEffect, useMemo, useRef, useState } from 'react';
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

function distributePositions(count: number, start: number, end: number): number[] {
  if (count <= 1) return [(start + end) / 2];
  const step = (end - start) / (count - 1);
  return Array.from({ length: count }, (_, idx) => start + idx * step);
}

export function ModelWeightsVisualizer({ sim }: ModelWeightsVisualizerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [boxSize, setBoxSize] = useState<{ width: number; height: number }>({
    width: 540,
    height: 320,
  });

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const updateSize = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 40 && rect.height > 40) {
        setBoxSize((prev) =>
          Math.abs(prev.width - rect.width) < 2 &&
          Math.abs(prev.height - rect.height) < 2
            ? prev
            : { width: rect.width, height: rect.height }
        );
      }
    };

    updateSize();
    const observer = new ResizeObserver(updateSize);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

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

  const activeAction =
    trace !== null && trace.stateKey === inspectedKey
      ? trace.action
      : probsAfter.indexOf(Math.max(...probsAfter));
  const hasActiveUpdate =
    trace !== null &&
    trace.stateKey === inspectedKey &&
    Math.abs(trace.deltaWeight) > 1e-6;

  // Switch between landscape left-to-right and tall-portrait top-to-bottom so text and nodes stay large and fill 100% of the container
  const innerW = Math.max(180, boxSize.width - 12);
  const innerH = Math.max(180, boxSize.height - 12);
  const isVertical = innerW < 360 && innerH > innerW * 1.15;
  const aspect = innerH / innerW;

  const vbW = isVertical
    ? Math.max(280, Math.round(innerW))
    : Math.max(430, Math.round(innerW));
  const vbH = isVertical
    ? Math.max(420, Math.round(vbW * aspect))
    : Math.max(220, Math.round(vbW * aspect));

  const layout = useMemo(() => {
    if (!isVertical) {
      const badgeW = 54;
      const badgeH = 40;
      const agentX = 6;
      const agentY = 6;
      const agentW = vbW - badgeW - 28;
      const agentH = vbH - 12;
      const rightEdge = agentX + agentW;

      const stateX = 14;
      const stateY = 34;
      const stateW = Math.round(Math.min(78, Math.max(62, agentW * 0.145)));
      const stateH = vbH - 48;
      const stateEnd = stateX + stateW;
      const usableSpan = rightEdge - stateEnd;

      const inputX = stateEnd + usableSpan * 0.08;
      const h1X = stateEnd + usableSpan * 0.25;
      const h2X = stateEnd + usableSpan * 0.43;
      const outX = stateEnd + usableSpan * 0.61;
      const curveBaseX = stateEnd + usableSpan * 0.84;
      const curveAmp = usableSpan * 0.11;

      const yTop = 50;
      const yBot = vbH - 24;
      const inputYs = distributePositions(4, yTop + 26, yBot - 14);
      const hiddenYs = distributePositions(5, yTop, yBot);
      const outputYs =
        actionCount === 2
          ? [yTop + (yBot - yTop) * 0.28, yTop + (yBot - yTop) * 0.72]
          : distributePositions(4, yTop + 10, yBot - 10);

      const sigma = actionCount === 2 ? (yBot - yTop) * 0.16 : (yBot - yTop) * 0.10;
      const curveXAt = (y: number) => {
        let density = 0;
        for (let a = 0; a < actionCount; a++) {
          const dy = y - outputYs[a];
          density += (probsAfter[a] ?? 0) * Math.exp(-(dy * dy) / (2 * sigma * sigma));
        }
        return curveBaseX + density * curveAmp;
      };

      const samples: { x: number; y: number }[] = [];
      for (let y = yTop - 6; y <= yBot + 6; y += 4) {
        samples.push({ x: curveXAt(y), y });
      }
      const policyCurvePath = samples
        .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
        .join(' ');
      const peakY = outputYs[activeAction] ?? (yTop + yBot) / 2;
      const peakX = curveXAt(peakY);

      return {
        mode: 'horizontal' as const,
        agentX,
        agentY,
        agentW,
        agentH,
        stateX,
        stateY,
        stateW,
        stateH,
        inputX,
        h1X,
        h2X,
        outX,
        curveBaseX,
        curveAmp,
        inputYs,
        hiddenYs,
        outputYs,
        policyCurvePath,
        peakX,
        peakY,
        badgeX: vbW - badgeW - 4,
        badgeY: Math.max(22, Math.min(vbH - badgeH - 8, peakY - badgeH / 2)),
        badgeW,
        badgeH,
        arrowTipX: vbW - badgeW - 6,
      };
    }

    // Portrait vertical flow for tall narrow cards
    const badgeW = 114;
    const badgeH = 38;
    const agentX = 6;
    const agentY = 6;
    const agentW = vbW - 12;
    const agentH = vbH - badgeH - 28;
    const agentBottom = agentY + agentH;

    const stateX = 14;
    const stateY = 30;
    const stateW = vbW - 28;
    const stateH = 50;
    const stateBottom = stateY + stateH;
    const usableH = agentBottom - stateBottom;

    const inputY = stateBottom + usableH * 0.09;
    const h1Y = stateBottom + usableH * 0.29;
    const h2Y = stateBottom + usableH * 0.49;
    const outY = stateBottom + usableH * 0.69;
    const curveBaseY = stateBottom + usableH * 0.84;
    const curveAmp = usableH * 0.11;

    const xLeft = 34;
    const xRight = vbW - 34;
    const inputXs = distributePositions(4, xLeft + 10, xRight - 10);
    const hiddenXs = distributePositions(5, xLeft, xRight);
    const outputXs =
      actionCount === 2
        ? [xLeft + (xRight - xLeft) * 0.28, xLeft + (xRight - xLeft) * 0.72]
        : distributePositions(4, xLeft + 8, xRight - 8);

    const sigma = actionCount === 2 ? (xRight - xLeft) * 0.16 : (xRight - xLeft) * 0.10;
    const curveYAt = (x: number) => {
      let density = 0;
      for (let a = 0; a < actionCount; a++) {
        const dx = x - outputXs[a];
        density += (probsAfter[a] ?? 0) * Math.exp(-(dx * dx) / (2 * sigma * sigma));
      }
      return curveBaseY + density * curveAmp;
    };

    const samples: { x: number; y: number }[] = [];
    for (let x = xLeft - 8; x <= xRight + 8; x += 4) {
      samples.push({ x, y: curveYAt(x) });
    }
    const policyCurvePath = samples
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
      .join(' ');
    const peakX = outputXs[activeAction] ?? vbW / 2;
    const peakY = curveYAt(peakX);

    return {
      mode: 'vertical' as const,
      agentX,
      agentY,
      agentW,
      agentH,
      agentBottom,
      stateX,
      stateY,
      stateW,
      stateH,
      stateBottom,
      inputY,
      h1Y,
      h2Y,
      outY,
      curveBaseY,
      curveAmp,
      inputXs,
      hiddenXs,
      outputXs,
      policyCurvePath,
      peakX,
      peakY,
      badgeX: vbW / 2 - badgeW / 2,
      badgeY: vbH - badgeH - 4,
      badgeW,
      badgeH,
      arrowTipY: vbH - badgeH - 6,
    };
  }, [isVertical, vbW, vbH, actionCount, probsAfter, activeAction]);

  return (
    <section
      id="weights-visualizer"
      data-testid="weights-visualizer"
      aria-label="模型權重架構"
      className="flex w-full min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
        <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
          模型權重架構
        </h2>
        <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
          狀態 ({inspectedKey})
        </span>
      </div>

      {/* Full-Container Neural Network Weight Architecture Diagram */}
      <div
        ref={containerRef}
        className="relative my-2 min-h-[260px] flex-1"
      >
        <div className="absolute inset-0 overflow-hidden rounded-lg border border-slate-200 bg-slate-50/80 p-1.5 dark:border-slate-800 dark:bg-slate-950/60">
          <svg
            viewBox={`0 0 ${vbW} ${vbH}`}
            preserveAspectRatio="xMidYMid meet"
            className="block h-full w-full"
            role="img"
            aria-label="神經網路權重與策略分佈架構圖"
          >
            {/* Agent Enclosure */}
            <rect
              x={layout.agentX}
              y={layout.agentY}
              width={layout.agentW}
              height={layout.agentH}
              rx="8"
              className="fill-white/70 stroke-slate-300 dark:fill-slate-900/50 dark:stroke-slate-700"
              strokeWidth="1.2"
            />
            <text
              x="14"
              y="22"
              className="fill-slate-600 font-display text-[12px] font-semibold dark:fill-slate-300"
            >
              Agent
            </text>

            {layout.mode === 'horizontal' ? (
              <>
                <text
                  x={(layout.h1X + layout.h2X) / 2}
                  y="22"
                  textAnchor="middle"
                  className="fill-slate-500 font-mono text-[11px] dark:fill-slate-400"
                >
                  網路權重參數 θ
                </text>

                {/* State Box */}
                <rect
                  x={layout.stateX}
                  y={layout.stateY}
                  width={layout.stateW}
                  height={layout.stateH}
                  rx="6"
                  className="fill-slate-100 stroke-slate-300 dark:fill-slate-800 dark:stroke-slate-600"
                  strokeWidth="1.2"
                />
                <text
                  x={layout.stateX + layout.stateW / 2}
                  y={layout.stateY + 18}
                  textAnchor="middle"
                  className="fill-slate-800 font-display text-[12px] font-semibold dark:fill-slate-100"
                >
                  State
                </text>
                <line
                  x1={layout.stateX + 6}
                  y1={layout.stateY + 25}
                  x2={layout.stateX + layout.stateW - 6}
                  y2={layout.stateY + 25}
                  className="stroke-slate-300 dark:stroke-slate-600"
                  strokeWidth="0.9"
                />
                {stateFeatures.map((feat, i) => (
                  <g key={feat.label}>
                    <text
                      x={layout.stateX + 8}
                      y={layout.inputYs[i] + 3.5}
                      className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400"
                    >
                      {feat.label}
                    </text>
                    <text
                      x={layout.stateX + layout.stateW - 8}
                      y={layout.inputYs[i] + 3.5}
                      textAnchor="end"
                      className="fill-slate-800 font-mono text-[10px] font-semibold dark:fill-slate-200"
                    >
                      {feat.value.toFixed(1)}
                    </text>
                    <line
                      x1={layout.stateX + layout.stateW}
                      y1={layout.inputYs[i]}
                      x2={layout.inputX - 7}
                      y2={layout.inputYs[i]}
                      className="stroke-slate-400 dark:stroke-slate-600"
                      strokeWidth="1.3"
                    />
                  </g>
                ))}

                {/* Edges: Input -> Hidden 1 */}
                {layout.inputYs.map((y1, i) =>
                  layout.hiddenYs.map((y2, j) => {
                    const w = networkModel.w1[j]?.[i] ?? 0;
                    const mag = Math.min(1, Math.abs(w));
                    const strokeColor =
                      w >= 0
                        ? `rgba(16, 185, 129, ${(0.22 + mag * 0.5).toFixed(2)})`
                        : `rgba(239, 68, 68, ${(0.22 + mag * 0.5).toFixed(2)})`;
                    return (
                      <line
                        key={`e1-${i}-${j}`}
                        x1={layout.inputX + 7}
                        y1={y1}
                        x2={layout.h1X - 7.5}
                        y2={y2}
                        stroke={strokeColor}
                        strokeWidth={0.9 + mag * 1.2}
                      />
                    );
                  })
                )}

                {/* Edges: Hidden 1 -> Hidden 2 */}
                {layout.hiddenYs.map((y1, i) =>
                  layout.hiddenYs.map((y2, j) => {
                    const w = networkModel.w2[j]?.[i] ?? 0;
                    const mag = Math.min(1, Math.abs(w));
                    const strokeColor =
                      w >= 0
                        ? `rgba(16, 185, 129, ${(0.22 + mag * 0.5).toFixed(2)})`
                        : `rgba(239, 68, 68, ${(0.22 + mag * 0.5).toFixed(2)})`;
                    return (
                      <line
                        key={`e2-${i}-${j}`}
                        x1={layout.h1X + 7.5}
                        y1={y1}
                        x2={layout.h2X - 7.5}
                        y2={y2}
                        stroke={strokeColor}
                        strokeWidth={0.9 + mag * 1.2}
                      />
                    );
                  })
                )}

                {/* Edges: Hidden 2 -> Output */}
                {layout.hiddenYs.map((y1, i) =>
                  layout.outputYs.map((y2, a) => {
                    const w = networkModel.wOut[a]?.[i] ?? 0;
                    const mag = Math.min(1, Math.abs(w));
                    const isUpdatedEdge = hasActiveUpdate && a === activeAction;
                    const baseColor =
                      w >= 0
                        ? `rgba(5, 150, 105, ${(0.26 + mag * 0.62).toFixed(2)})`
                        : `rgba(220, 38, 38, ${(0.26 + mag * 0.62).toFixed(2)})`;
                    return (
                      <g key={`e3-${i}-${a}`}>
                        <line
                          x1={layout.h2X + 7.5}
                          y1={y1}
                          x2={layout.outX - 8}
                          y2={y2}
                          stroke={isUpdatedEdge ? '#0284c7' : baseColor}
                          strokeWidth={isUpdatedEdge ? 2 : 1 + mag * 1.4}
                        />
                        {isUpdatedEdge && (
                          <line
                            key={`pulse-${traceKeyId}-${i}-${a}`}
                            x1={layout.h2X + 7.5}
                            y1={y1}
                            x2={layout.outX - 8}
                            y2={y2}
                            stroke={trace!.deltaWeight >= 0 ? '#10b981' : '#ef4444'}
                            strokeWidth="2.3"
                            className="animate-rl-synapse"
                          />
                        )}
                      </g>
                    );
                  })
                )}

                {/* Input Nodes */}
                {layout.inputYs.map((y, i) => {
                  const act = Math.abs(networkModel.xVec[i] ?? 0);
                  return (
                    <circle
                      key={`in-${i}`}
                      cx={layout.inputX}
                      cy={y}
                      r="7"
                      className="stroke-slate-700 dark:stroke-slate-300"
                      fill={act > 0.45 ? '#e0f2fe' : '#ffffff'}
                      strokeWidth="1.7"
                    />
                  );
                })}

                {/* Hidden Layer 1 Nodes */}
                {layout.hiddenYs.map((y, i) => {
                  const act = networkModel.h1[i] ?? 0;
                  const fill =
                    act > 0.15 ? '#d1fae5' : act < -0.15 ? '#fee2e2' : '#ffffff';
                  return (
                    <circle
                      key={`h1-${i}`}
                      cx={layout.h1X}
                      cy={y}
                      r="7.5"
                      className="stroke-slate-700 dark:stroke-slate-300"
                      fill={fill}
                      strokeWidth="1.7"
                    />
                  );
                })}

                {/* Hidden Layer 2 Nodes */}
                {layout.hiddenYs.map((y, i) => {
                  const act = networkModel.h2[i] ?? 0;
                  const fill =
                    act > 0.15 ? '#d1fae5' : act < -0.15 ? '#fee2e2' : '#ffffff';
                  return (
                    <circle
                      key={`h2-${i}`}
                      cx={layout.h2X}
                      cy={y}
                      r="7.5"
                      className="stroke-slate-700 dark:stroke-slate-300"
                      fill={fill}
                      strokeWidth="1.7"
                    />
                  );
                })}

                {/* Output Nodes + Policy Label */}
                <text
                  x={layout.curveBaseX + layout.curveAmp * 0.2}
                  y="22"
                  textAnchor="middle"
                  className="fill-slate-600 font-mono text-[11px] dark:fill-slate-300"
                >
                  策略 π(s, a)
                </text>

                {layout.outputYs.map((y, a) => {
                  const isBest = a === activeAction;
                  const qVal = currentWeights[a] ?? 0;
                  const prob = Math.round((probsAfter[a] ?? 0) * 100);
                  const isUpdated = hasActiveUpdate && a === activeAction;
                  return (
                    <g key={`out-${a}`}>
                      <circle
                        cx={layout.outX}
                        cy={y}
                        r="8"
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
                        strokeWidth={isUpdated || isBest ? '2.4' : '1.7'}
                      />
                      <text
                        x={layout.outX + 12}
                        y={y + 4}
                        className={`font-mono text-[11px] ${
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

                {/* Policy Curve */}
                <path
                  d={layout.policyCurvePath}
                  fill="none"
                  className="stroke-slate-600 dark:stroke-slate-300"
                  strokeWidth="1.8"
                />

                {/* Action Arrow & Badge */}
                <circle
                  cx={layout.peakX}
                  cy={layout.peakY}
                  r="4"
                  className="fill-sky-600 dark:fill-sky-400"
                />
                <line
                  x1={layout.peakX}
                  y1={layout.peakY}
                  x2={layout.arrowTipX}
                  y2={layout.peakY}
                  className="stroke-sky-600 dark:stroke-sky-400"
                  strokeWidth="2"
                />
                <polygon
                  points={`${layout.arrowTipX},${layout.peakY - 4} ${layout.badgeX - 1},${layout.peakY} ${layout.arrowTipX},${layout.peakY + 4}`}
                  className="fill-sky-600 dark:fill-sky-400"
                />

                <rect
                  x={layout.badgeX}
                  y={layout.badgeY}
                  width={layout.badgeW}
                  height={layout.badgeH}
                  rx="6"
                  className="fill-sky-600 dark:fill-sky-500"
                />
                <text
                  x={layout.badgeX + layout.badgeW / 2}
                  y={layout.badgeY + 15}
                  textAnchor="middle"
                  className="fill-white font-display text-[10px] font-medium"
                >
                  動作
                </text>
                <text
                  x={layout.badgeX + layout.badgeW / 2}
                  y={layout.badgeY + 31}
                  textAnchor="middle"
                  className="fill-white font-mono text-[11px] font-bold"
                >
                  {getActionShortLabel(activeAction)}
                </text>
              </>
            ) : (
              <>
                <text
                  x={vbW - 14}
                  y="22"
                  textAnchor="end"
                  className="fill-slate-500 font-mono text-[11px] dark:fill-slate-400"
                >
                  網路權重參數 θ
                </text>

                {/* Horizontal State Bar */}
                <rect
                  x={layout.stateX}
                  y={layout.stateY}
                  width={layout.stateW}
                  height={layout.stateH}
                  rx="6"
                  className="fill-slate-100 stroke-slate-300 dark:fill-slate-800 dark:stroke-slate-600"
                  strokeWidth="1.2"
                />
                <text
                  x={layout.stateX + 10}
                  y={layout.stateY + 15}
                  className="fill-slate-800 font-display text-[11px] font-semibold dark:fill-slate-100"
                >
                  State
                </text>
                {stateFeatures.map((feat, i) => (
                  <g key={feat.label}>
                    <text
                      x={layout.inputXs[i]}
                      y={layout.stateY + 29}
                      textAnchor="middle"
                      className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400"
                    >
                      {feat.label}
                    </text>
                    <text
                      x={layout.inputXs[i]}
                      y={layout.stateY + 43}
                      textAnchor="middle"
                      className="fill-slate-800 font-mono text-[11px] font-semibold dark:fill-slate-200"
                    >
                      {feat.value.toFixed(1)}
                    </text>
                    <line
                      x1={layout.inputXs[i]}
                      y1={layout.stateBottom}
                      x2={layout.inputXs[i]}
                      y2={layout.inputY - 7}
                      className="stroke-slate-400 dark:stroke-slate-600"
                      strokeWidth="1.3"
                    />
                  </g>
                ))}

                {/* Edges: Input -> Hidden 1 */}
                {layout.inputXs.map((x1, i) =>
                  layout.hiddenXs.map((x2, j) => {
                    const w = networkModel.w1[j]?.[i] ?? 0;
                    const mag = Math.min(1, Math.abs(w));
                    const strokeColor =
                      w >= 0
                        ? `rgba(16, 185, 129, ${(0.22 + mag * 0.5).toFixed(2)})`
                        : `rgba(239, 68, 68, ${(0.22 + mag * 0.5).toFixed(2)})`;
                    return (
                      <line
                        key={`ve1-${i}-${j}`}
                        x1={x1}
                        y1={layout.inputY + 7}
                        x2={x2}
                        y2={layout.h1Y - 7.5}
                        stroke={strokeColor}
                        strokeWidth={0.9 + mag * 1.2}
                      />
                    );
                  })
                )}

                {/* Edges: Hidden 1 -> Hidden 2 */}
                {layout.hiddenXs.map((x1, i) =>
                  layout.hiddenXs.map((x2, j) => {
                    const w = networkModel.w2[j]?.[i] ?? 0;
                    const mag = Math.min(1, Math.abs(w));
                    const strokeColor =
                      w >= 0
                        ? `rgba(16, 185, 129, ${(0.22 + mag * 0.5).toFixed(2)})`
                        : `rgba(239, 68, 68, ${(0.22 + mag * 0.5).toFixed(2)})`;
                    return (
                      <line
                        key={`ve2-${i}-${j}`}
                        x1={x1}
                        y1={layout.h1Y + 7.5}
                        x2={x2}
                        y2={layout.h2Y - 7.5}
                        stroke={strokeColor}
                        strokeWidth={0.9 + mag * 1.2}
                      />
                    );
                  })
                )}

                {/* Edges: Hidden 2 -> Output */}
                {layout.hiddenXs.map((x1, i) =>
                  layout.outputXs.map((x2, a) => {
                    const w = networkModel.wOut[a]?.[i] ?? 0;
                    const mag = Math.min(1, Math.abs(w));
                    const isUpdatedEdge = hasActiveUpdate && a === activeAction;
                    const baseColor =
                      w >= 0
                        ? `rgba(5, 150, 105, ${(0.26 + mag * 0.62).toFixed(2)})`
                        : `rgba(220, 38, 38, ${(0.26 + mag * 0.62).toFixed(2)})`;
                    return (
                      <g key={`ve3-${i}-${a}`}>
                        <line
                          x1={x1}
                          y1={layout.h2Y + 7.5}
                          x2={x2}
                          y2={layout.outY - 8}
                          stroke={isUpdatedEdge ? '#0284c7' : baseColor}
                          strokeWidth={isUpdatedEdge ? 2 : 1 + mag * 1.4}
                        />
                        {isUpdatedEdge && (
                          <line
                            key={`vpulse-${traceKeyId}-${i}-${a}`}
                            x1={x1}
                            y1={layout.h2Y + 7.5}
                            x2={x2}
                            y2={layout.outY - 8}
                            stroke={trace!.deltaWeight >= 0 ? '#10b981' : '#ef4444'}
                            strokeWidth="2.3"
                            className="animate-rl-synapse"
                          />
                        )}
                      </g>
                    );
                  })
                )}

                {/* Input Nodes */}
                {layout.inputXs.map((x, i) => {
                  const act = Math.abs(networkModel.xVec[i] ?? 0);
                  return (
                    <circle
                      key={`vin-${i}`}
                      cx={x}
                      cy={layout.inputY}
                      r="7"
                      className="stroke-slate-700 dark:stroke-slate-300"
                      fill={act > 0.45 ? '#e0f2fe' : '#ffffff'}
                      strokeWidth="1.7"
                    />
                  );
                })}

                {/* Hidden Layer 1 Nodes */}
                {layout.hiddenXs.map((x, i) => {
                  const act = networkModel.h1[i] ?? 0;
                  const fill =
                    act > 0.15 ? '#d1fae5' : act < -0.15 ? '#fee2e2' : '#ffffff';
                  return (
                    <circle
                      key={`vh1-${i}`}
                      cx={x}
                      cy={layout.h1Y}
                      r="7.5"
                      className="stroke-slate-700 dark:stroke-slate-300"
                      fill={fill}
                      strokeWidth="1.7"
                    />
                  );
                })}

                {/* Hidden Layer 2 Nodes */}
                {layout.hiddenXs.map((x, i) => {
                  const act = networkModel.h2[i] ?? 0;
                  const fill =
                    act > 0.15 ? '#d1fae5' : act < -0.15 ? '#fee2e2' : '#ffffff';
                  return (
                    <circle
                      key={`vh2-${i}`}
                      cx={x}
                      cy={layout.h2Y}
                      r="7.5"
                      className="stroke-slate-700 dark:stroke-slate-300"
                      fill={fill}
                      strokeWidth="1.7"
                    />
                  );
                })}

                {/* Output Nodes */}
                {layout.outputXs.map((x, a) => {
                  const isBest = a === activeAction;
                  const qVal = currentWeights[a] ?? 0;
                  const prob = Math.round((probsAfter[a] ?? 0) * 100);
                  const isUpdated = hasActiveUpdate && a === activeAction;
                  return (
                    <g key={`vout-${a}`}>
                      <circle
                        cx={x}
                        cy={layout.outY}
                        r="8"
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
                        strokeWidth={isUpdated || isBest ? '2.4' : '1.7'}
                      />
                      <text
                        x={x}
                        y={layout.outY + 21}
                        textAnchor="middle"
                        className={`font-mono text-[11px] ${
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

                {/* Policy Curve Label + Path */}
                <text
                  x="14"
                  y={layout.curveBaseY - 6}
                  className="fill-slate-600 font-mono text-[11px] dark:fill-slate-300"
                >
                  策略 π(s, a)
                </text>
                <path
                  d={layout.policyCurvePath}
                  fill="none"
                  className="stroke-slate-600 dark:stroke-slate-300"
                  strokeWidth="1.8"
                />

                {/* Downward Action Arrow & Centered Badge */}
                <circle
                  cx={layout.peakX}
                  cy={layout.peakY}
                  r="4"
                  className="fill-sky-600 dark:fill-sky-400"
                />
                <line
                  x1={layout.peakX}
                  y1={layout.peakY}
                  x2={vbW / 2}
                  y2={layout.arrowTipY}
                  className="stroke-sky-600 dark:stroke-sky-400"
                  strokeWidth="2"
                />
                <polygon
                  points={`${vbW / 2 - 4},${layout.arrowTipY} ${vbW / 2},${layout.badgeY - 1} ${vbW / 2 + 4},${layout.arrowTipY}`}
                  className="fill-sky-600 dark:fill-sky-400"
                />

                <rect
                  x={layout.badgeX}
                  y={layout.badgeY}
                  width={layout.badgeW}
                  height={layout.badgeH}
                  rx="6"
                  className="fill-sky-600 dark:fill-sky-500"
                />
                <text
                  x={layout.badgeX + layout.badgeW / 2}
                  y={layout.badgeY + 15}
                  textAnchor="middle"
                  className="fill-white font-display text-[10px] font-medium"
                >
                  動作
                </text>
                <text
                  x={layout.badgeX + layout.badgeW / 2}
                  y={layout.badgeY + 30}
                  textAnchor="middle"
                  className="fill-white font-mono text-[11px] font-bold"
                >
                  {getActionShortLabel(activeAction)}
                </text>
              </>
            )}
          </svg>
        </div>
      </div>

      {/* Explanation & Legend */}
      <div className="space-y-1 text-[11px] text-slate-600 dark:text-slate-400">
        <p>輸入狀態特徵經網路權重 θ 計算各動作機率分佈 π(s, a) 並輸出動作，訓練時依回饋誤差同步更新連線權重。</p>
        <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-500 dark:text-slate-400">
          <span>綠正向權重 · 紅負向權重</span>
          <span>藍線權重寫入中</span>
        </div>
      </div>
    </section>
  );
}

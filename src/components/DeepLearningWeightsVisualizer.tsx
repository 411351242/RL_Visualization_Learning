import { useEffect, useMemo, useRef, useState } from 'react';
import { DeepLearningState, forwardSample } from '../rl/deepLearning';

interface DeepLearningWeightsVisualizerProps {
  dl: DeepLearningState;
  probe: { x1: number; x2: number };
}

function distributePositions(count: number, start: number, end: number): number[] {
  if (count <= 1) return [(start + end) / 2];
  const step = (end - start) / (count - 1);
  return Array.from({ length: count }, (_, idx) => start + idx * step);
}

export function DeepLearningWeightsVisualizer({
  dl,
  probe,
}: DeepLearningWeightsVisualizerProps) {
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

  const probeResult = useMemo(
    () => forwardSample(dl, probe.x1, probe.x2),
    [dl, probe.x1, probe.x2]
  );

  const inputFeatures = [
    { label: 'x₁', value: probe.x1 },
    { label: 'x₂', value: probe.x2 },
  ];

  const predictedClass = probeResult.yHat >= 0.5 ? 1 : 0;

  // Match ModelWeightsVisualizer adaptive horizontal/vertical sizing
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
      const modelX = 6;
      const modelY = 6;
      const modelW = vbW - badgeW - 28;
      const modelH = vbH - 12;
      const rightEdge = modelX + modelW;

      const inputBoxX = 14;
      const inputBoxY = 34;
      const inputBoxW = Math.round(Math.min(78, Math.max(62, modelW * 0.145)));
      const inputBoxH = vbH - 48;
      const inputBoxEnd = inputBoxX + inputBoxW;
      const usableSpan = rightEdge - inputBoxEnd;

      const inputX = inputBoxEnd + usableSpan * 0.08;
      const h1X = inputBoxEnd + usableSpan * 0.27;
      const h2X = inputBoxEnd + usableSpan * 0.46;
      const outX = inputBoxEnd + usableSpan * 0.65;
      const curveBaseX = inputBoxEnd + usableSpan * 0.85;
      const curveAmp = usableSpan * 0.10;

      const yTop = 50;
      const yBot = vbH - 24;
      const midY = (yTop + yBot) / 2;
      const inputYs = [yTop + (yBot - yTop) * 0.3, yTop + (yBot - yTop) * 0.7];
      const hiddenYs = distributePositions(4, yTop + 6, yBot - 6);
      const outY = midY;

      // Sigmoid squashing curve σ(z) around output node
      const curveHalfH = Math.max(36, (yBot - yTop) * 0.36);
      const samples: { x: number; y: number }[] = [];
      for (let t = -1; t <= 1.001; t += 0.1) {
        const z = -t * 4.5;
        const sig = 1 / (1 + Math.exp(-z));
        samples.push({
          x: curveBaseX + (sig - 0.5) * curveAmp * 1.9,
          y: midY + t * curveHalfH,
        });
      }
      const sigmoidCurvePath = samples
        .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
        .join(' ');

      // Point along curve corresponding to yHat (1 at top, 0 at bottom)
      const clampedP = Math.max(0.02, Math.min(0.98, probeResult.yHat));
      const tNorm = 0.5 - clampedP; // +0.5 bottom, -0.5 top
      const peakY = midY + tNorm * 2 * (curveHalfH * 0.72);
      const peakX = curveBaseX + (clampedP - 0.5) * curveAmp * 1.9;

      return {
        mode: 'horizontal' as const,
        modelX,
        modelY,
        modelW,
        modelH,
        inputBoxX,
        inputBoxY,
        inputBoxW,
        inputBoxH,
        inputX,
        h1X,
        h2X,
        outX,
        curveBaseX,
        curveAmp,
        midY,
        inputYs,
        hiddenYs,
        outY,
        sigmoidCurvePath,
        peakX,
        peakY,
        badgeX: vbW - badgeW - 4,
        badgeY: Math.max(22, Math.min(vbH - badgeH - 8, peakY - badgeH / 2)),
        badgeW,
        badgeH,
        arrowTipX: vbW - badgeW - 6,
      };
    }

    // Portrait vertical flow for narrow viewports
    const badgeW = 114;
    const badgeH = 38;
    const modelX = 6;
    const modelY = 6;
    const modelW = vbW - 12;
    const modelH = vbH - badgeH - 28;
    const modelBottom = modelY + modelH;

    const inputBoxX = 14;
    const inputBoxY = 30;
    const inputBoxW = vbW - 28;
    const inputBoxH = 50;
    const inputBoxBottom = inputBoxY + inputBoxH;
    const usableH = modelBottom - inputBoxBottom;

    const inputY = inputBoxBottom + usableH * 0.09;
    const h1Y = inputBoxBottom + usableH * 0.29;
    const h2Y = inputBoxBottom + usableH * 0.49;
    const outY = inputBoxBottom + usableH * 0.69;
    const curveBaseY = inputBoxBottom + usableH * 0.84;
    const curveAmp = usableH * 0.10;

    const xLeft = 34;
    const xRight = vbW - 34;
    const midX = vbW / 2;
    const inputXs = [xLeft + (xRight - xLeft) * 0.3, xLeft + (xRight - xLeft) * 0.7];
    const hiddenXs = distributePositions(4, xLeft + 6, xRight - 6);
    const outX = midX;

    const curveHalfW = Math.max(48, (xRight - xLeft) * 0.38);
    const samples: { x: number; y: number }[] = [];
    for (let t = -1; t <= 1.001; t += 0.1) {
      const sig = 1 / (1 + Math.exp(-t * 4.5));
      samples.push({
        x: midX + t * curveHalfW,
        y: curveBaseY + (0.5 - sig) * curveAmp * 1.6,
      });
    }
    const sigmoidCurvePath = samples
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
      .join(' ');

    const clampedP = Math.max(0.02, Math.min(0.98, probeResult.yHat));
    const peakX = midX + (clampedP - 0.5) * 2 * (curveHalfW * 0.72);
    const peakY = curveBaseY + (0.5 - clampedP) * curveAmp * 1.6;

    return {
      mode: 'vertical' as const,
      modelX,
      modelY,
      modelW,
      modelH,
      modelBottom,
      inputBoxX,
      inputBoxY,
      inputBoxW,
      inputBoxH,
      inputBoxBottom,
      inputY,
      h1Y,
      h2Y,
      outY,
      outX,
      curveBaseY,
      curveAmp,
      midX,
      inputXs,
      hiddenXs,
      sigmoidCurvePath,
      peakX,
      peakY,
      badgeX: vbW / 2 - badgeW / 2,
      badgeY: vbH - badgeH - 4,
      badgeW,
      badgeH,
      arrowTipY: vbH - badgeH - 6,
    };
  }, [isVertical, vbW, vbH, probeResult.yHat]);

  const maxGradNorm = Math.max(
    0.05,
    dl.lastStats.gradNorm1,
    dl.lastStats.gradNorm2,
    dl.lastStats.gradNorm3
  );

  return (
    <section
      id="dl-weights-visualizer"
      data-testid="dl-weights-visualizer"
      aria-label="模型權重架構"
      className="flex w-full min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
        <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
          模型權重架構
        </h2>
        <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
          座標 ({probe.x1.toFixed(1)}, {probe.x2.toFixed(1)})
        </span>
      </div>

      {/* Full-Container Neural Network Weight Architecture Diagram (Unified with RL format) */}
      <div ref={containerRef} className="relative my-2 min-h-[240px] flex-1">
        <div className="absolute inset-0 overflow-hidden rounded-lg border border-slate-200 bg-slate-50/80 p-1.5 dark:border-slate-800 dark:bg-slate-950/60">
          <svg
            viewBox={`0 0 ${vbW} ${vbH}`}
            preserveAspectRatio="xMidYMid meet"
            className="block h-full w-full"
            role="img"
            aria-label="多層感知器權重與機率輸出架構圖"
          >
            {/* Model Enclosure (counterpart to RL Agent) */}
            <rect
              x={layout.modelX}
              y={layout.modelY}
              width={layout.modelW}
              height={layout.modelH}
              rx="8"
              className="fill-white/70 stroke-slate-300 dark:fill-slate-900/50 dark:stroke-slate-700"
              strokeWidth="1.2"
            />
            <text
              x="14"
              y="22"
              className="fill-slate-600 font-display text-[12px] font-semibold dark:fill-slate-300"
            >
              Model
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

                {/* Input Box (counterpart to RL State) */}
                <rect
                  x={layout.inputBoxX}
                  y={layout.inputBoxY}
                  width={layout.inputBoxW}
                  height={layout.inputBoxH}
                  rx="6"
                  className="fill-slate-100 stroke-slate-300 dark:fill-slate-800 dark:stroke-slate-600"
                  strokeWidth="1.2"
                />
                <text
                  x={layout.inputBoxX + layout.inputBoxW / 2}
                  y={layout.inputBoxY + 18}
                  textAnchor="middle"
                  className="fill-slate-800 font-display text-[12px] font-semibold dark:fill-slate-100"
                >
                  Input
                </text>
                <line
                  x1={layout.inputBoxX + 6}
                  y1={layout.inputBoxY + 25}
                  x2={layout.inputBoxX + layout.inputBoxW - 6}
                  y2={layout.inputBoxY + 25}
                  className="stroke-slate-300 dark:stroke-slate-600"
                  strokeWidth="0.9"
                />
                {inputFeatures.map((feat, i) => (
                  <g key={feat.label}>
                    <text
                      x={layout.inputBoxX + 8}
                      y={layout.inputYs[i] + 3.5}
                      className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400"
                    >
                      {feat.label}
                    </text>
                    <text
                      x={layout.inputBoxX + layout.inputBoxW - 8}
                      y={layout.inputYs[i] + 3.5}
                      textAnchor="end"
                      className="fill-slate-800 font-mono text-[10px] font-semibold dark:fill-slate-200"
                    >
                      {feat.value.toFixed(1)}
                    </text>
                    <line
                      x1={layout.inputBoxX + layout.inputBoxW}
                      y1={layout.inputYs[i]}
                      x2={layout.inputX - 7}
                      y2={layout.inputYs[i]}
                      className="stroke-slate-400 dark:stroke-slate-600"
                      strokeWidth="1.3"
                    />
                  </g>
                ))}

                {/* Edges: Input -> Hidden 1 */}
                {layout.inputYs.map((y1, j) =>
                  layout.hiddenYs.map((y2, i) => {
                    const w = dl.w1[i]?.[j] ?? 0;
                    const mag = Math.min(1, Math.abs(w) / 2.2);
                    const strokeColor =
                      w >= 0
                        ? `rgba(16, 185, 129, ${(0.22 + mag * 0.52).toFixed(2)})`
                        : `rgba(239, 68, 68, ${(0.22 + mag * 0.52).toFixed(2)})`;
                    return (
                      <line
                        key={`dl-e1-${i}-${j}`}
                        x1={layout.inputX + 7}
                        y1={y1}
                        x2={layout.h1X - 7.5}
                        y2={y2}
                        stroke={strokeColor}
                        strokeWidth={0.9 + mag * 1.4}
                      />
                    );
                  })
                )}

                {/* Edges: Hidden 1 -> Hidden 2 */}
                {layout.hiddenYs.map((y1, j) =>
                  layout.hiddenYs.map((y2, i) => {
                    const w = dl.w2[i]?.[j] ?? 0;
                    const mag = Math.min(1, Math.abs(w) / 2.2);
                    const strokeColor =
                      w >= 0
                        ? `rgba(16, 185, 129, ${(0.22 + mag * 0.52).toFixed(2)})`
                        : `rgba(239, 68, 68, ${(0.22 + mag * 0.52).toFixed(2)})`;
                    return (
                      <line
                        key={`dl-e2-${i}-${j}`}
                        x1={layout.h1X + 7.5}
                        y1={y1}
                        x2={layout.h2X - 7.5}
                        y2={y2}
                        stroke={strokeColor}
                        strokeWidth={0.9 + mag * 1.4}
                      />
                    );
                  })
                )}

                {/* Edges: Hidden 2 -> Output */}
                {layout.hiddenYs.map((y1, j) => {
                  const w = dl.w3[0]?.[j] ?? 0;
                  const mag = Math.min(1, Math.abs(w) / 2.2);
                  const strokeColor =
                    w >= 0
                      ? `rgba(5, 150, 105, ${(0.28 + mag * 0.62).toFixed(2)})`
                      : `rgba(220, 38, 38, ${(0.28 + mag * 0.62).toFixed(2)})`;
                  return (
                    <line
                      key={`dl-e3-${j}`}
                      x1={layout.h2X + 7.5}
                      y1={y1}
                      x2={layout.outX - 8}
                      y2={layout.outY}
                      stroke={strokeColor}
                      strokeWidth={1 + mag * 1.6}
                    />
                  );
                })}

                {/* Input Nodes */}
                {layout.inputYs.map((y, i) => {
                  const act = Math.abs(inputFeatures[i].value);
                  return (
                    <circle
                      key={`dl-in-${i}`}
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
                  const act = probeResult.a1[i] ?? 0;
                  const fill =
                    act > 0.15 ? '#d1fae5' : act < -0.15 ? '#fee2e2' : '#ffffff';
                  return (
                    <circle
                      key={`dl-h1-${i}`}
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
                  const act = probeResult.a2[i] ?? 0;
                  const fill =
                    act > 0.15 ? '#d1fae5' : act < -0.15 ? '#fee2e2' : '#ffffff';
                  return (
                    <circle
                      key={`dl-h2-${i}`}
                      cx={layout.h2X}
                      cy={y}
                      r="7.5"
                      className="stroke-slate-700 dark:stroke-slate-300"
                      fill={fill}
                      strokeWidth="1.7"
                    />
                  );
                })}

                {/* Sigmoid Probability Output Label (counterpart to RL 策略 π(s, a)) */}
                <text
                  x={layout.curveBaseX}
                  y="22"
                  textAnchor="middle"
                  className="fill-slate-600 font-mono text-[11px] dark:fill-slate-300"
                >
                  機率 σ(z)
                </text>

                {/* Single Output Node ŷ */}
                <circle
                  cx={layout.outX}
                  cy={layout.outY}
                  r="8"
                  className={
                    predictedClass === 1
                      ? 'stroke-sky-600 dark:stroke-sky-400'
                      : 'stroke-red-600 dark:stroke-red-400'
                  }
                  fill={predictedClass === 1 ? '#bae6fd' : '#fecaca'}
                  strokeWidth="2.4"
                />
                <text
                  x={layout.outX}
                  y={layout.outY + 21}
                  textAnchor="middle"
                  className={`font-mono text-[11px] font-bold ${
                    predictedClass === 1
                      ? 'fill-sky-700 dark:fill-sky-400'
                      : 'fill-red-600 dark:fill-red-400'
                  }`}
                >
                  ŷ {Math.round(probeResult.yHat * 100)}%
                </text>

                {/* Sigmoid Squashing Curve */}
                <line
                  x1={layout.curveBaseX}
                  y1={layout.midY - 46}
                  x2={layout.curveBaseX}
                  y2={layout.midY + 46}
                  className="stroke-slate-300 dark:stroke-slate-700"
                  strokeDasharray="2.5 2.5"
                  strokeWidth="1"
                />
                <path
                  d={layout.sigmoidCurvePath}
                  fill="none"
                  className="stroke-slate-600 dark:stroke-slate-300"
                  strokeWidth="1.8"
                />

                {/* Output Arrow & Class Prediction Badge */}
                <circle
                  cx={layout.peakX}
                  cy={layout.peakY}
                  r="4"
                  className={
                    predictedClass === 1
                      ? 'fill-sky-600 dark:fill-sky-400'
                      : 'fill-red-600 dark:fill-red-400'
                  }
                />
                <line
                  x1={layout.peakX}
                  y1={layout.peakY}
                  x2={layout.arrowTipX}
                  y2={layout.peakY}
                  className={
                    predictedClass === 1
                      ? 'stroke-sky-600 dark:stroke-sky-400'
                      : 'stroke-red-600 dark:stroke-red-400'
                  }
                  strokeWidth="2"
                />
                <polygon
                  points={`${layout.arrowTipX},${layout.peakY - 4} ${layout.badgeX - 1},${layout.peakY} ${layout.arrowTipX},${layout.peakY + 4}`}
                  className={
                    predictedClass === 1
                      ? 'fill-sky-600 dark:fill-sky-400'
                      : 'fill-red-600 dark:fill-red-400'
                  }
                />

                <rect
                  x={layout.badgeX}
                  y={layout.badgeY}
                  width={layout.badgeW}
                  height={layout.badgeH}
                  rx="6"
                  className={
                    predictedClass === 1
                      ? 'fill-sky-600 dark:fill-sky-500'
                      : 'fill-red-600 dark:fill-red-500'
                  }
                />
                <text
                  x={layout.badgeX + layout.badgeW / 2}
                  y={layout.badgeY + 15}
                  textAnchor="middle"
                  className="fill-white font-display text-[10px] font-medium"
                >
                  預測
                </text>
                <text
                  x={layout.badgeX + layout.badgeW / 2}
                  y={layout.badgeY + 31}
                  textAnchor="middle"
                  className="fill-white font-mono text-[11px] font-bold"
                >
                  類別 {predictedClass}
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

                {/* Horizontal Input Bar */}
                <rect
                  x={layout.inputBoxX}
                  y={layout.inputBoxY}
                  width={layout.inputBoxW}
                  height={layout.inputBoxH}
                  rx="6"
                  className="fill-slate-100 stroke-slate-300 dark:fill-slate-800 dark:stroke-slate-600"
                  strokeWidth="1.2"
                />
                <text
                  x={layout.inputBoxX + 10}
                  y={layout.inputBoxY + 15}
                  className="fill-slate-800 font-display text-[11px] font-semibold dark:fill-slate-100"
                >
                  Input
                </text>
                {inputFeatures.map((feat, i) => (
                  <g key={feat.label}>
                    <text
                      x={layout.inputXs[i]}
                      y={layout.inputBoxY + 29}
                      textAnchor="middle"
                      className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400"
                    >
                      {feat.label}
                    </text>
                    <text
                      x={layout.inputXs[i]}
                      y={layout.inputBoxY + 43}
                      textAnchor="middle"
                      className="fill-slate-800 font-mono text-[11px] font-semibold dark:fill-slate-200"
                    >
                      {feat.value.toFixed(1)}
                    </text>
                    <line
                      x1={layout.inputXs[i]}
                      y1={layout.inputBoxBottom}
                      x2={layout.inputXs[i]}
                      y2={layout.inputY - 7}
                      className="stroke-slate-400 dark:stroke-slate-600"
                      strokeWidth="1.3"
                    />
                  </g>
                ))}

                {/* Edges: Input -> Hidden 1 */}
                {layout.inputXs.map((x1, j) =>
                  layout.hiddenXs.map((x2, i) => {
                    const w = dl.w1[i]?.[j] ?? 0;
                    const mag = Math.min(1, Math.abs(w) / 2.2);
                    const strokeColor =
                      w >= 0
                        ? `rgba(16, 185, 129, ${(0.22 + mag * 0.52).toFixed(2)})`
                        : `rgba(239, 68, 68, ${(0.22 + mag * 0.52).toFixed(2)})`;
                    return (
                      <line
                        key={`vdl-e1-${i}-${j}`}
                        x1={x1}
                        y1={layout.inputY + 7}
                        x2={x2}
                        y2={layout.h1Y - 7.5}
                        stroke={strokeColor}
                        strokeWidth={0.9 + mag * 1.4}
                      />
                    );
                  })
                )}

                {/* Edges: Hidden 1 -> Hidden 2 */}
                {layout.hiddenXs.map((x1, j) =>
                  layout.hiddenXs.map((x2, i) => {
                    const w = dl.w2[i]?.[j] ?? 0;
                    const mag = Math.min(1, Math.abs(w) / 2.2);
                    const strokeColor =
                      w >= 0
                        ? `rgba(16, 185, 129, ${(0.22 + mag * 0.52).toFixed(2)})`
                        : `rgba(239, 68, 68, ${(0.22 + mag * 0.52).toFixed(2)})`;
                    return (
                      <line
                        key={`vdl-e2-${i}-${j}`}
                        x1={x1}
                        y1={layout.h1Y + 7.5}
                        x2={x2}
                        y2={layout.h2Y - 7.5}
                        stroke={strokeColor}
                        strokeWidth={0.9 + mag * 1.4}
                      />
                    );
                  })
                )}

                {/* Edges: Hidden 2 -> Output */}
                {layout.hiddenXs.map((x1, j) => {
                  const w = dl.w3[0]?.[j] ?? 0;
                  const mag = Math.min(1, Math.abs(w) / 2.2);
                  const strokeColor =
                    w >= 0
                      ? `rgba(5, 150, 105, ${(0.28 + mag * 0.62).toFixed(2)})`
                      : `rgba(220, 38, 38, ${(0.28 + mag * 0.62).toFixed(2)})`;
                  return (
                    <line
                      key={`vdl-e3-${j}`}
                      x1={x1}
                      y1={layout.h2Y + 7.5}
                      x2={layout.outX}
                      y2={layout.outY - 8}
                      stroke={strokeColor}
                      strokeWidth={1 + mag * 1.6}
                    />
                  );
                })}

                {/* Input Nodes */}
                {layout.inputXs.map((x, i) => {
                  const act = Math.abs(inputFeatures[i].value);
                  return (
                    <circle
                      key={`vdl-in-${i}`}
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
                  const act = probeResult.a1[i] ?? 0;
                  const fill =
                    act > 0.15 ? '#d1fae5' : act < -0.15 ? '#fee2e2' : '#ffffff';
                  return (
                    <circle
                      key={`vdl-h1-${i}`}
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
                  const act = probeResult.a2[i] ?? 0;
                  const fill =
                    act > 0.15 ? '#d1fae5' : act < -0.15 ? '#fee2e2' : '#ffffff';
                  return (
                    <circle
                      key={`vdl-h2-${i}`}
                      cx={x}
                      cy={layout.h2Y}
                      r="7.5"
                      className="stroke-slate-700 dark:stroke-slate-300"
                      fill={fill}
                      strokeWidth="1.7"
                    />
                  );
                })}

                {/* Single Output Node */}
                <circle
                  cx={layout.outX}
                  cy={layout.outY}
                  r="8"
                  className={
                    predictedClass === 1
                      ? 'stroke-sky-600 dark:stroke-sky-400'
                      : 'stroke-red-600 dark:stroke-red-400'
                  }
                  fill={predictedClass === 1 ? '#bae6fd' : '#fecaca'}
                  strokeWidth="2.4"
                />
                <text
                  x={layout.outX + 14}
                  y={layout.outY + 4}
                  className={`font-mono text-[11px] font-bold ${
                    predictedClass === 1
                      ? 'fill-sky-700 dark:fill-sky-400'
                      : 'fill-red-600 dark:fill-red-400'
                  }`}
                >
                  ŷ {Math.round(probeResult.yHat * 100)}%
                </text>

                <text
                  x="14"
                  y={layout.curveBaseY - 6}
                  className="fill-slate-600 font-mono text-[11px] dark:fill-slate-300"
                >
                  機率 σ(z)
                </text>
                <path
                  d={layout.sigmoidCurvePath}
                  fill="none"
                  className="stroke-slate-600 dark:stroke-slate-300"
                  strokeWidth="1.8"
                />

                <circle
                  cx={layout.peakX}
                  cy={layout.peakY}
                  r="4"
                  className={
                    predictedClass === 1
                      ? 'fill-sky-600 dark:fill-sky-400'
                      : 'fill-red-600 dark:fill-red-400'
                  }
                />
                <line
                  x1={layout.peakX}
                  y1={layout.peakY}
                  x2={vbW / 2}
                  y2={layout.arrowTipY}
                  className={
                    predictedClass === 1
                      ? 'stroke-sky-600 dark:stroke-sky-400'
                      : 'stroke-red-600 dark:stroke-red-400'
                  }
                  strokeWidth="2"
                />
                <polygon
                  points={`${vbW / 2 - 4},${layout.arrowTipY} ${vbW / 2},${layout.badgeY - 1} ${vbW / 2 + 4},${layout.arrowTipY}`}
                  className={
                    predictedClass === 1
                      ? 'fill-sky-600 dark:fill-sky-400'
                      : 'fill-red-600 dark:fill-red-400'
                  }
                />

                <rect
                  x={layout.badgeX}
                  y={layout.badgeY}
                  width={layout.badgeW}
                  height={layout.badgeH}
                  rx="6"
                  className={
                    predictedClass === 1
                      ? 'fill-sky-600 dark:fill-sky-500'
                      : 'fill-red-600 dark:fill-red-500'
                  }
                />
                <text
                  x={layout.badgeX + layout.badgeW / 2}
                  y={layout.badgeY + 15}
                  textAnchor="middle"
                  className="fill-white font-display text-[10px] font-medium"
                >
                  預測
                </text>
                <text
                  x={layout.badgeX + layout.badgeW / 2}
                  y={layout.badgeY + 30}
                  textAnchor="middle"
                  className="fill-white font-mono text-[11px] font-bold"
                >
                  類別 {predictedClass}
                </text>
              </>
            )}
          </svg>
        </div>
      </div>

      {/* Compact DL-specific Backprop Gradient Strip + Unified Explanation & Legend */}
      <div className="space-y-1.5 text-[11px] text-slate-600 dark:text-slate-400">
        <div className="grid grid-cols-3 gap-2 rounded-lg border border-slate-200 bg-slate-50/70 px-2 py-1.5 font-mono text-[10.5px] tabular-nums dark:border-slate-800 dark:bg-slate-950/60">
          {[
            { label: 'L3 輸出', val: dl.lastStats.gradNorm3 },
            { label: 'L2 隱藏', val: dl.lastStats.gradNorm2 },
            { label: 'L1 輸入', val: dl.lastStats.gradNorm1 },
          ].map((item) => (
            <div key={item.label} className="min-w-0">
              <div className="flex items-center justify-between gap-1 text-slate-600 dark:text-slate-300">
                <span className="truncate">{item.label}</span>
                <span className="font-semibold text-slate-900 dark:text-slate-100">
                  {item.val.toFixed(3)}
                </span>
              </div>
              <div className="mt-0.5 h-1 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                <div
                  style={{
                    transform: `scaleX(${Math.max(0.03, Math.min(1, item.val / maxGradNorm))})`,
                    transformOrigin: 'left center',
                  }}
                  className="h-full w-full rounded-full bg-sky-600 transition-transform duration-150 dark:bg-sky-400"
                />
              </div>
            </div>
          ))}
        </div>

        <p>
          輸入座標特徵經網路權重 θ 與 {dl.activation} 激活計算類別機率 ŷ 並輸出預測，訓練時依交叉熵梯度反向更新各層權重。
        </p>
        <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-500 dark:text-slate-400">
          <span>綠正向權重 · 紅負向權重</span>
          <span>激活：{dl.activation} · 誤差反向傳播</span>
        </div>
      </div>
    </section>
  );
}

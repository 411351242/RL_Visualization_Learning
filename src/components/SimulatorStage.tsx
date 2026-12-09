import React, { useState } from 'react';
import {
  FastForward,
  Pause,
  Play,
  RotateCcw,
  Shuffle,
  StepForward,
  Zap,
} from 'lucide-react';
import {
  CARTPOLE_THETA_THRESHOLD,
  CARTPOLE_X_THRESHOLD,
  GRID_ACTION_ARROWS,
  GRID_ACTION_NAMES,
  gridPosToKey,
} from '../rl/environments';
import { getQValues } from '../rl/algorithms';
import {
  CellType,
  GridAction,
  GridCoordinate,
  SimulationState,
} from '../rl/types';

export type GridTool = 'inspect' | 'wall' | 'hazard' | 'bonus' | 'start' | 'goal' | 'empty';

interface SimulatorStageProps {
  sim: SimulationState;
  isRunning: boolean;
  speed: 1 | 10 | 50;
  showHeatmap: boolean;
  showPolicy: boolean;
  onToggleRun: () => void;
  onStep: () => void;
  onBurstEpisodes: (count: number) => void;
  onReset: () => void;
  onSpeedChange: (speed: 1 | 10 | 50) => void;
  onModeChange: (mode: 'train' | 'eval') => void;
  onToggleHeatmap: () => void;
  onTogglePolicy: () => void;
  onEditGridCell: (row: number, col: number, tool: Exclude<GridTool, 'inspect'>) => void;
  onRandomizeMaze: () => void;
  onApplyCartPoleForce: (force: number) => void;
}

function valueToHeatColor(val: number, maxAbs: number): string {
  if (Math.abs(val) < 0.001 || maxAbs < 0.001) {
    return 'rgba(241, 245, 249, 0.85)';
  }
  const intensity = Math.min(1, Math.abs(val) / maxAbs);
  const alpha = 0.14 + intensity * 0.55;
  if (val > 0) {
    return `rgba(5, 150, 105, ${alpha.toFixed(3)})`; // Emerald
  }
  return `rgba(220, 38, 38, ${alpha.toFixed(3)})`; // Coral red
}

export function SimulatorStage({
  sim,
  isRunning,
  speed,
  showHeatmap,
  showPolicy,
  onToggleRun,
  onStep,
  onBurstEpisodes,
  onReset,
  onSpeedChange,
  onModeChange,
  onToggleHeatmap,
  onTogglePolicy,
  onEditGridCell,
  onRandomizeMaze,
  onApplyCartPoleForce,
}: SimulatorStageProps) {
  const [activeTool, setActiveTool] = useState<GridTool>('inspect');
  const [inspectedCoord, setInspectedCoord] = useState<GridCoordinate | null>(null);

  const isCartPole = sim.envId === 'cartpole';

  // Compute global maxAbs Q value for consistent heatmap scale
  let maxAbsQ = 1;
  for (const key of Object.keys(sim.qTable)) {
    for (const v of sim.qTable[key]) {
      const a = Math.abs(v);
      if (a > maxAbsQ) maxAbsQ = a;
    }
  }

  const handleCellClick = (row: number, col: number) => {
    if (activeTool === 'inspect') {
      setInspectedCoord({ row, col });
    } else {
      onEditGridCell(row, col, activeTool);
      setInspectedCoord({ row, col });
    }
  };

  const inspectedKey = inspectedCoord
    ? gridPosToKey(inspectedCoord)
    : gridPosToKey(sim.agentPos);
  const inspectedQ = getQValues(sim.qTable, inspectedKey, 4);

  const cellTools: { id: GridTool; label: string }[] = [
    { id: 'inspect', label: '檢視 Q 值' },
    { id: 'wall', label: '牆壁' },
    { id: 'hazard', label: '陷阱' },
    { id: 'bonus', label: '金幣' },
    { id: 'start', label: '起點' },
    { id: 'goal', label: '終點' },
    { id: 'empty', label: '清除' },
  ];

  const getCellBaseClass = (cellType: CellType, isCollectedBonus: boolean) => {
    switch (cellType) {
      case 'wall':
        return 'bg-slate-800 text-slate-100 border-slate-700';
      case 'goal':
        return 'bg-emerald-50 text-emerald-900 border-emerald-300';
      case 'hazard':
        return 'bg-red-50 text-red-900 border-red-300';
      case 'start':
        return 'bg-sky-50 text-sky-900 border-sky-300';
      case 'bonus':
        return isCollectedBonus
          ? 'bg-white text-slate-400 border-slate-200'
          : 'bg-amber-50 text-amber-900 border-amber-300';
      default:
        return 'bg-white text-slate-700 border-slate-200';
    }
  };

  return (
    <section
      id="simulator"
      aria-label="強化學習訓練模擬器"
      className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6"
    >
      {/* Playback & Mode Control Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onToggleRun}
            data-testid="toggle-train-btn"
            className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 ${
              isRunning
                ? 'bg-amber-600 hover:bg-amber-700 focus-visible:outline-amber-600'
                : 'bg-sky-600 hover:bg-sky-700 focus-visible:outline-sky-600'
            }`}
          >
            {isRunning ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
            <span>{isRunning ? '暫停訓練' : sim.mode === 'eval' ? '開始測試' : '開始訓練'}</span>
          </button>

          <button
            type="button"
            onClick={onStep}
            disabled={isRunning}
            data-testid="step-btn"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <StepForward className="h-4 w-4" />
            <span>單步執行</span>
          </button>

          <button
            type="button"
            onClick={() => onBurstEpisodes(50)}
            data-testid="burst-50-btn"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <FastForward className="h-4 w-4 text-sky-600" />
            <span>快轉 +50 回合</span>
          </button>

          <button
            type="button"
            onClick={onReset}
            data-testid="reset-model-btn"
            aria-label="重置模型與訓練紀錄"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="h-4 w-4" />
            <span>重置</span>
          </button>
        </div>

        {/* Speed & Train/Eval Mode Switches */}
        <div className="flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label="模擬速度"
            className="flex items-center rounded-lg bg-slate-100 p-1"
          >
            {([1, 10, 50] as const).map((spd) => (
              <button
                key={spd}
                type="button"
                onClick={() => onSpeedChange(spd)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium tabular-nums transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  speed === spd
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {spd}x
              </button>
            ))}
          </div>

          <div
            role="group"
            aria-label="執行模式"
            className="flex items-center rounded-lg bg-slate-100 p-1"
          >
            <button
              type="button"
              onClick={() => onModeChange('train')}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                sim.mode === 'train'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              訓練學習
            </button>
            <button
              type="button"
              onClick={() => onModeChange('eval')}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                sim.mode === 'eval'
                  ? 'bg-white text-emerald-700 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              模型測試 (ε=0)
            </button>
          </div>
        </div>
      </div>

      {/* Live Unboxed Numeric Telemetry Strip */}
      <div
        data-testid="sim-telemetry"
        className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs sm:text-sm text-slate-600 tabular-nums"
      >
        <div>
          <span className="text-slate-500">回合：</span>
          <strong className="font-semibold text-slate-900" data-testid="episode-count">
            #{sim.episode}
          </strong>
        </div>
        <span aria-hidden="true" className="text-slate-300">
          ·
        </span>
        <div>
          <span className="text-slate-500">步數：</span>
          <strong className="font-semibold text-slate-900" data-testid="step-count">
            {sim.stepInEpisode}
          </strong>
        </div>
        <span aria-hidden="true" className="text-slate-300">
          ·
        </span>
        <div>
          <span className="text-slate-500">累積獎勵：</span>
          <strong
            className={`font-semibold ${
              sim.episodeReward >= 0 ? 'text-emerald-700' : 'text-red-600'
            }`}
          >
            {sim.episodeReward >= 0 ? `+${sim.episodeReward.toFixed(2)}` : sim.episodeReward.toFixed(2)}
          </strong>
        </div>
        <span aria-hidden="true" className="text-slate-300">
          ·
        </span>
        <div>
          <span className="text-slate-500">探索率 ε：</span>
          <strong className="font-semibold text-slate-900">
            {sim.mode === 'eval' ? '0.00 (純利用)' : sim.currentEpsilon.toFixed(3)}
          </strong>
        </div>
        {sim.lastTrace && (
          <>
            <span aria-hidden="true" className="text-slate-300">
              ·
            </span>
            <div>
              <span className="text-slate-500">最近決策：</span>
              <strong
                className={`font-semibold ${
                  sim.lastTrace.isExploration ? 'text-amber-700' : 'text-sky-700'
                }`}
              >
                {sim.lastTrace.isExploration ? '隨機探索 (Explore)' : '貪婪利用 (Exploit)'}
              </strong>
            </div>
          </>
        )}
      </div>

      {/* Main Interactive Stage */}
      {!isCartPole ? (
        <div className="mt-5">
          {/* Grid Display & Editing Controls */}
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1 rounded-lg bg-slate-100 p-1">
              {cellTools.map((tool) => (
                <button
                  key={tool.id}
                  type="button"
                  onClick={() => setActiveTool(tool.id)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    activeTool === tool.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {tool.label}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={onRandomizeMaze}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Shuffle className="h-3.5 w-3.5" />
                <span>隨機迷宮</span>
              </button>
              <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={showHeatmap}
                  onChange={onToggleHeatmap}
                  className="h-3.5 w-3.5 rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                />
                <span>Q 值熱力圖</span>
              </label>
              <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={showPolicy}
                  onChange={onTogglePolicy}
                  className="h-3.5 w-3.5 rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                />
                <span>最優策略箭頭</span>
              </label>
            </div>
          </div>

          {/* Interactive GridWorld Board */}
          <div
            data-testid="grid-board"
            className="mx-auto w-full overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 p-3 sm:p-4"
          >
            <div
              className="mx-auto grid gap-1.5"
              style={{
                gridTemplateColumns: `repeat(${sim.gridConfig.cols}, minmax(0, 1fr))`,
                maxWidth: sim.gridConfig.cols > 8 ? '100%' : '500px',
              }}
            >
              {sim.gridConfig.cells.map((rowCells, r) =>
                rowCells.map((cellType, c) => {
                  const key = `${r},${c}`;
                  const qVals = sim.qTable[key];
                  const isAgentHere = sim.agentPos.row === r && sim.agentPos.col === c;
                  const isInspected =
                    inspectedCoord?.row === r && inspectedCoord?.col === c;
                  const isCollectedBonus =
                    cellType === 'bonus' && sim.collectedBonuses.includes(key);
                  const inTrail = sim.trail.some((t) => t.row === r && t.col === c);

                  let bestAction: GridAction | null = null;
                  let maxQ = 0;
                  if (qVals && qVals.some((v) => Math.abs(v) > 1e-5)) {
                    maxQ = Math.max(...qVals);
                    bestAction = qVals.indexOf(maxQ) as GridAction;
                  }

                  const isSpecial =
                    cellType === 'wall' ||
                    cellType === 'goal' ||
                    cellType === 'hazard';

                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => handleCellClick(r, c)}
                      aria-label={`網格 (${r}, ${c}) 類型 ${cellType}`}
                      data-testid={`grid-cell-${r}-${c}`}
                      className={`relative aspect-square w-full overflow-hidden rounded-md border text-xs transition-all cursor-pointer focus-visible:outline-2 focus-visible:outline-sky-600 ${getCellBaseClass(
                        cellType,
                        isCollectedBonus
                      )} ${isInspected ? 'ring-2 ring-sky-600 ring-offset-1' : ''}`}
                    >
                      {/* 4-Triangle Directional Q-Value Heatmap */}
                      {showHeatmap && !isSpecial && qVals && (
                        <svg
                          viewBox="0 0 100 100"
                          aria-hidden="true"
                          className="pointer-events-none absolute inset-0 h-full w-full"
                        >
                          {/* Top (Up: 0) */}
                          <polygon
                            points="0,0 100,0 50,50"
                            fill={valueToHeatColor(qVals[0], maxAbsQ)}
                          />
                          {/* Right (Right: 1) */}
                          <polygon
                            points="100,0 100,100 50,50"
                            fill={valueToHeatColor(qVals[1], maxAbsQ)}
                          />
                          {/* Bottom (Down: 2) */}
                          <polygon
                            points="0,100 100,100 50,50"
                            fill={valueToHeatColor(qVals[2], maxAbsQ)}
                          />
                          {/* Left (Left: 3) */}
                          <polygon
                            points="0,0 0,100 50,50"
                            fill={valueToHeatColor(qVals[3], maxAbsQ)}
                          />
                          <line
                            x1="0"
                            y1="0"
                            x2="100"
                            y2="100"
                            stroke="rgba(148, 163, 184, 0.25)"
                            strokeWidth="1"
                          />
                          <line
                            x1="100"
                            y1="0"
                            x2="0"
                            y2="100"
                            stroke="rgba(148, 163, 184, 0.25)"
                            strokeWidth="1"
                          />
                        </svg>
                      )}

                      {/* Cell Trail Indicator */}
                      {inTrail && !isAgentHere && !isSpecial && (
                        <span
                          aria-hidden="true"
                          className="pointer-events-none absolute inset-0 bg-sky-500/10"
                        />
                      )}

                      {/* Cell Semantic Label */}
                      <div className="relative z-10 flex h-full w-full flex-col items-center justify-center p-0.5 leading-none">
                        {cellType === 'wall' && (
                          <span className="font-mono text-[10px] font-semibold tracking-tight opacity-80">
                            WALL
                          </span>
                        )}
                        {cellType === 'goal' && (
                          <div className="flex flex-col items-center gap-0.5">
                            <span className="font-semibold text-[11px] sm:text-xs">終點</span>
                            <span className="font-mono text-[10px] tabular-nums text-emerald-700">
                              +{sim.gridConfig.goalReward}
                            </span>
                          </div>
                        )}
                        {cellType === 'hazard' && (
                          <div className="flex flex-col items-center gap-0.5">
                            <span className="font-semibold text-[11px] sm:text-xs">
                              {sim.envId === 'cliff_walking' ? '懸崖' : '陷阱'}
                            </span>
                            <span className="font-mono text-[10px] tabular-nums text-red-700">
                              {sim.gridConfig.hazardReward}
                            </span>
                          </div>
                        )}
                        {cellType === 'start' && !isAgentHere && (
                          <span className="font-mono text-[10px] font-semibold text-sky-800">
                            起點
                          </span>
                        )}
                        {cellType === 'bonus' && !isCollectedBonus && !isAgentHere && (
                          <span className="font-mono text-[10px] font-semibold text-amber-800">
                            +{sim.gridConfig.bonusReward}
                          </span>
                        )}

                        {/* Best Policy Arrow */}
                        {showPolicy &&
                          !isSpecial &&
                          !isAgentHere &&
                          bestAction !== null && (
                            <span
                              className={`font-bold ${
                                sim.gridConfig.cols > 8 ? 'text-xs' : 'text-sm'
                              } text-slate-800`}
                              title={`最佳方向: ${GRID_ACTION_NAMES[bestAction]} (${maxQ.toFixed(2)})`}
                            >
                              {GRID_ACTION_ARROWS[bestAction]}
                            </span>
                          )}
                      </div>

                      {/* Agent Token */}
                      {isAgentHere && (
                        <div
                          data-testid="rl-agent"
                          className="absolute inset-1.5 z-20 flex items-center justify-center rounded-full bg-sky-600 text-white shadow-sm ring-2 ring-white"
                        >
                          <span className="font-mono text-[10px] font-bold">AI</span>
                        </div>
                      )}
                    </button>
                  );
                })
              )}
            </div>
          </div>

          {/* Cell Q-Value Inspector Strip */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700 tabular-nums">
            <div className="font-medium text-slate-800">
              {inspectedCoord
                ? `選定狀態 (${inspectedCoord.row}, ${inspectedCoord.col}) Q 值：`
                : `代理人當前狀態 (${sim.agentPos.row}, ${sim.agentPos.col}) Q 值：`}
            </div>
            <div className="flex flex-wrap items-center gap-3 font-mono">
              {([0, 1, 2, 3] as GridAction[]).map((a) => {
                const val = inspectedQ[a];
                const isBest = val === Math.max(...inspectedQ) && Math.abs(val) > 1e-6;
                return (
                  <span
                    key={a}
                    className={
                      isBest ? 'font-semibold text-sky-700' : 'text-slate-600'
                    }
                  >
                    {GRID_ACTION_ARROWS[a]} {val.toFixed(2)}
                  </span>
                );
              })}
            </div>
          </div>
        </div>
      ) : (
        /* CartPole Physics Interactive Stage */
        <div className="mt-5">
          <div
            data-testid="cartpole-stage"
            className="overflow-hidden rounded-lg border border-slate-200 bg-slate-50 p-4"
          >
            <svg
              viewBox="0 0 640 260"
              className="mx-auto block w-full max-w-[640px]"
              role="img"
              aria-label="CartPole 倒立擺物理平衡模擬畫面"
            >
              {/* Background Track Guidelines */}
              <line
                x1="40"
                y1="196"
                x2="600"
                y2="196"
                stroke="#cbd5e1"
                strokeWidth="3"
                strokeLinecap="round"
              />
              {/* Boundary Limits (-2.4 to +2.4) */}
              <line
                x1="80"
                y1="178"
                x2="80"
                y2="214"
                stroke="#dc2626"
                strokeWidth="2"
                strokeDasharray="4 3"
              />
              <text
                x="80"
                y="230"
                textAnchor="middle"
                className="fill-red-600 font-mono text-[10px]"
              >
                -2.4m 界線
              </text>

              <line
                x1="560"
                y1="178"
                x2="560"
                y2="214"
                stroke="#dc2626"
                strokeWidth="2"
                strokeDasharray="4 3"
              />
              <text
                x="560"
                y="230"
                textAnchor="middle"
                className="fill-red-600 font-mono text-[10px]"
              >
                +2.4m 界線
              </text>

              {/* Center Target Tick */}
              <line
                x1="320"
                y1="186"
                x2="320"
                y2="206"
                stroke="#64748b"
                strokeWidth="1.5"
              />
              <text
                x="320"
                y="230"
                textAnchor="middle"
                className="fill-slate-500 font-mono text-[10px]"
              >
                0.0m 中心
              </text>

              {(() => {
                const clampedX = Math.max(
                  -CARTPOLE_X_THRESHOLD,
                  Math.min(CARTPOLE_X_THRESHOLD, sim.cartPole.x)
                );
                const cartCenterX = 320 + (clampedX / CARTPOLE_X_THRESHOLD) * 240;
                const cartCenterY = 186;
                const poleLen = 115;
                const poleTipX = cartCenterX + Math.sin(sim.cartPole.theta) * poleLen;
                const poleTipY = cartCenterY - Math.cos(sim.cartPole.theta) * poleLen;
                const angleRatio =
                  Math.abs(sim.cartPole.theta) / CARTPOLE_THETA_THRESHOLD;
                const poleColor =
                  angleRatio > 0.75
                    ? '#dc2626'
                    : angleRatio > 0.45
                    ? '#d97706'
                    : '#0284c7';

                const lastAction = sim.lastTrace?.action ?? 1;

                return (
                  <g>
                    {/* Failure Angle Threshold Arcs (+-12 deg) */}
                    <line
                      x1={cartCenterX}
                      y1={cartCenterY}
                      x2={
                        cartCenterX +
                        Math.sin(-CARTPOLE_THETA_THRESHOLD) * (poleLen + 10)
                      }
                      y2={
                        cartCenterY -
                        Math.cos(-CARTPOLE_THETA_THRESHOLD) * (poleLen + 10)
                      }
                      stroke="#e2e8f0"
                      strokeWidth="1.5"
                      strokeDasharray="4 3"
                    />
                    <line
                      x1={cartCenterX}
                      y1={cartCenterY}
                      x2={
                        cartCenterX +
                        Math.sin(CARTPOLE_THETA_THRESHOLD) * (poleLen + 10)
                      }
                      y2={
                        cartCenterY -
                        Math.cos(CARTPOLE_THETA_THRESHOLD) * (poleLen + 10)
                      }
                      stroke="#e2e8f0"
                      strokeWidth="1.5"
                      strokeDasharray="4 3"
                    />

                    {/* Thrust Force Vector Arrow */}
                    {sim.lastTrace && (
                      <g>
                        <line
                          x1={lastAction === 1 ? cartCenterX - 48 : cartCenterX + 48}
                          y1={cartCenterY}
                          x2={lastAction === 1 ? cartCenterX - 30 : cartCenterX + 30}
                          y2={cartCenterY}
                          stroke="#059669"
                          strokeWidth="3"
                          strokeLinecap="round"
                        />
                      </g>
                    )}

                    {/* Cart Body */}
                    <rect
                      x={cartCenterX - 28}
                      y={cartCenterY - 12}
                      width="56"
                      height="22"
                      rx="5"
                      fill="#0f172a"
                    />
                    {/* Wheels */}
                    <circle cx={cartCenterX - 16} cy={cartCenterY + 12} r="5" fill="#475569" />
                    <circle cx={cartCenterX + 16} cy={cartCenterY + 12} r="5" fill="#475569" />

                    {/* Pole */}
                    <line
                      x1={cartCenterX}
                      y1={cartCenterY - 6}
                      x2={poleTipX}
                      y2={poleTipY}
                      stroke={poleColor}
                      strokeWidth="7"
                      strokeLinecap="round"
                    />
                    {/* Pivot */}
                    <circle cx={cartCenterX} cy={cartCenterY - 6} r="4.5" fill="#ffffff" stroke="#0f172a" strokeWidth="2" />
                  </g>
                );
              })()}
            </svg>

            {/* Physics Telemetry & Interactive Disturbance Nudge */}
            <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-3 text-xs tabular-nums">
              <div className="flex flex-wrap items-center gap-3 font-mono text-slate-700">
                <span>位置 x: {sim.cartPole.x.toFixed(2)}m</span>
                <span className="text-slate-300">·</span>
                <span>速度 v: {sim.cartPole.xDot.toFixed(2)}</span>
                <span className="text-slate-300">·</span>
                <span>
                  傾角 θ: {((sim.cartPole.theta * 180) / Math.PI).toFixed(1)}°
                </span>
                <span className="text-slate-300">·</span>
                <span>角速度 ω: {sim.cartPole.thetaDot.toFixed(2)}</span>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => onApplyCartPoleForce(-30)}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 cursor-pointer whitespace-nowrap shrink-0"
                >
                  <Zap className="h-3.5 w-3.5 text-amber-600" />
                  <span>向左推力干擾</span>
                </button>
                <button
                  type="button"
                  onClick={() => onApplyCartPoleForce(30)}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 cursor-pointer whitespace-nowrap shrink-0"
                >
                  <Zap className="h-3.5 w-3.5 text-amber-600" />
                  <span>向右推力干擾</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

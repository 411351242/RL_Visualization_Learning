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
    return 'transparent';
  }
  const intensity = Math.min(1, Math.abs(val) / maxAbs);
  const alpha = 0.16 + intensity * 0.54;
  if (val > 0) {
    return `rgba(5, 150, 105, ${alpha.toFixed(3)})`;
  }
  return `rgba(220, 38, 38, ${alpha.toFixed(3)})`;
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
    { id: 'inspect', label: '檢視' },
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
        return 'bg-slate-800 text-slate-200 border-slate-700 dark:bg-slate-950 dark:text-slate-400 dark:border-slate-800';
      case 'goal':
        return 'bg-emerald-50 text-emerald-900 border-emerald-300 dark:bg-emerald-950/60 dark:text-emerald-200 dark:border-emerald-800';
      case 'hazard':
        return 'bg-red-50 text-red-900 border-red-300 dark:bg-red-950/60 dark:text-red-200 dark:border-red-800';
      case 'start':
        return 'bg-sky-50 text-sky-900 border-sky-300 dark:bg-sky-950/60 dark:text-sky-200 dark:border-sky-800';
      case 'bonus':
        return isCollectedBonus
          ? 'bg-white text-slate-400 border-slate-200 dark:bg-slate-900 dark:text-slate-600 dark:border-slate-700'
          : 'bg-amber-50 text-amber-900 border-amber-300 dark:bg-amber-950/60 dark:text-amber-200 dark:border-amber-800';
      default:
        return 'bg-white text-slate-700 border-slate-200 dark:bg-slate-900 dark:text-slate-200 dark:border-slate-700';
    }
  };

  const inspectedCellType = inspectedCoord
    ? sim.gridConfig.cells[inspectedCoord.row]?.[inspectedCoord.col] ?? 'empty'
    : sim.gridConfig.cells[sim.agentPos.row]?.[sim.agentPos.col] ?? 'empty';

  const getCellTypeLabel = (cellType: CellType) => {
    switch (cellType) {
      case 'wall':
        return '牆壁';
      case 'goal':
        return `終點 +${sim.gridConfig.goalReward}`;
      case 'hazard':
        return `${sim.envId === 'cliff_walking' ? '懸崖' : '陷阱'} ${sim.gridConfig.hazardReward}`;
      case 'start':
        return '起點';
      case 'bonus':
        return `金幣 +${sim.gridConfig.bonusReward}`;
      default:
        return '通道';
    }
  };

  return (
    <section
      id="simulator"
      aria-label="訓練模擬器"
      className="flex w-full min-w-0 flex-col rounded-xl border border-slate-200 bg-white p-2.5 dark:border-slate-800 dark:bg-slate-900"
    >
      {/* Playback & Mode Control Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-slate-100 pb-1.5 dark:border-slate-800">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={onToggleRun}
            data-testid="toggle-train-btn"
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs sm:text-sm font-medium text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 ${
              isRunning
                ? 'bg-amber-600 hover:bg-amber-700 focus-visible:outline-amber-600'
                : 'bg-sky-600 hover:bg-sky-700 focus-visible:outline-sky-600'
            }`}
          >
            {isRunning ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            <span>{isRunning ? '暫停' : sim.mode === 'eval' ? '測試' : '訓練'}</span>
          </button>

          <button
            type="button"
            onClick={onStep}
            disabled={isRunning}
            data-testid="step-btn"
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 cursor-pointer dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            <StepForward className="h-3.5 w-3.5" />
            <span>單步</span>
          </button>

          <button
            type="button"
            onClick={() => onBurstEpisodes(50)}
            data-testid="burst-50-btn"
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            <FastForward className="h-3.5 w-3.5 text-sky-600 dark:text-sky-400" />
            <span>+50 回合</span>
          </button>

          <button
            type="button"
            onClick={onReset}
            data-testid="reset-model-btn"
            aria-label="重置模型與紀錄"
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:text-white dark:hover:bg-slate-700"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>重置</span>
          </button>
        </div>

        {/* Speed & Mode Switches */}
        <div className="flex flex-wrap items-center gap-1.5">
          <div
            role="group"
            aria-label="模擬速度"
            className="flex items-center rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800"
          >
            {([1, 10, 50] as const).map((spd) => (
              <button
                key={spd}
                type="button"
                onClick={() => onSpeedChange(spd)}
                className={`rounded-md px-2 py-1 text-xs font-medium tabular-nums transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  speed === spd
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-slate-100'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                }`}
              >
                {spd}x
              </button>
            ))}
          </div>

          <div
            role="group"
            aria-label="執行模式"
            className="flex items-center rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800"
          >
            <button
              type="button"
              onClick={() => onModeChange('train')}
              className={`rounded-md px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                sim.mode === 'train'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-slate-100'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
              }`}
            >
              訓練
            </button>
            <button
              type="button"
              onClick={() => onModeChange('eval')}
              className={`rounded-md px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                sim.mode === 'eval'
                  ? 'bg-white text-emerald-700 shadow-xs dark:bg-slate-700 dark:text-emerald-300'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
              }`}
            >
              測試
            </button>
          </div>
        </div>
      </div>

      {/* Dense Live Telemetry Strip */}
      <div
        data-testid="sim-telemetry"
        className="mt-1.5 flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-xs text-slate-600 tabular-nums dark:text-slate-400"
      >
        <div>
          <span className="text-slate-500 dark:text-slate-400">回合 </span>
          <strong className="font-semibold text-slate-900 dark:text-slate-100" data-testid="episode-count">
            #{sim.episode}
          </strong>
        </div>
        <span aria-hidden="true" className="text-slate-300 dark:text-slate-700">
          ·
        </span>
        <div>
          <span className="text-slate-500 dark:text-slate-400">步數 </span>
          <strong className="font-semibold text-slate-900 dark:text-slate-100" data-testid="step-count">
            {sim.stepInEpisode}
          </strong>
        </div>
        <span aria-hidden="true" className="text-slate-300 dark:text-slate-700">
          ·
        </span>
        <div>
          <span className="text-slate-500 dark:text-slate-400">獎勵 </span>
          <strong
            className={`font-semibold ${
              sim.episodeReward >= 0 ? 'text-emerald-700 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'
            }`}
          >
            {sim.episodeReward >= 0 ? `+${sim.episodeReward.toFixed(2)}` : sim.episodeReward.toFixed(2)}
          </strong>
        </div>
        <span aria-hidden="true" className="text-slate-300 dark:text-slate-700">
          ·
        </span>
        <div>
          <span className="text-slate-500 dark:text-slate-400">探索率 ε </span>
          <strong className="font-semibold text-slate-900 dark:text-slate-100">
            {sim.mode === 'eval' ? '0.00' : sim.currentEpsilon.toFixed(3)}
          </strong>
        </div>
        {sim.lastTrace && (
          <>
            <span aria-hidden="true" className="text-slate-300 dark:text-slate-700">
              ·
            </span>
            <div>
              <span className="text-slate-500 dark:text-slate-400">決策 </span>
              <strong
                className={`font-semibold ${
                  sim.lastTrace.isExploration ? 'text-amber-700 dark:text-amber-400' : 'text-sky-700 dark:text-sky-400'
                }`}
              >
                {sim.lastTrace.isExploration ? '探索' : '利用'}
              </strong>
            </div>
          </>
        )}
      </div>

      {/* Main Interactive Stage */}
      {!isCartPole ? (
        <div className="mt-1.5">
          {/* Grid Display & Editing Controls */}
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex flex-wrap items-center gap-0.5 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
              {cellTools.map((tool) => (
                <button
                  key={tool.id}
                  type="button"
                  onClick={() => setActiveTool(tool.id)}
                  className={`rounded-md px-1.5 py-0.5 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    activeTool === tool.id
                      ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-slate-100'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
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
                className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
              >
                <Shuffle className="h-3 w-3" />
                <span>生成迷宮</span>
              </button>
              <label className="inline-flex items-center gap-1 text-[11px] text-slate-700 cursor-pointer select-none dark:text-slate-300">
                <input
                  type="checkbox"
                  checked={showHeatmap}
                  onChange={onToggleHeatmap}
                  className="h-3.5 w-3.5 rounded border-slate-300 text-sky-600 focus:ring-sky-500 dark:border-slate-600 dark:bg-slate-800"
                />
                <span>熱力圖</span>
              </label>
              <label className="inline-flex items-center gap-1 text-[11px] text-slate-700 cursor-pointer select-none dark:text-slate-300">
                <input
                  type="checkbox"
                  checked={showPolicy}
                  onChange={onTogglePolicy}
                  className="h-3.5 w-3.5 rounded border-slate-300 text-sky-600 focus:ring-sky-500 dark:border-slate-600 dark:bg-slate-800"
                />
                <span>策略箭頭</span>
              </label>
            </div>
          </div>

          {/* Interactive GridWorld Board + Container-Responsive Inspector */}
          <div className="@container">
            <div
              className={
                sim.gridConfig.cols <= 8
                  ? 'flex flex-col items-stretch gap-2 @[390px]:flex-row'
                  : 'space-y-2'
              }
            >
              <div
                data-testid="grid-board"
                className={
                  sim.gridConfig.cols <= 8
                    ? 'mx-auto w-full max-w-[320px] shrink-0 rounded-lg border border-slate-200 bg-slate-50 p-1.5 @[390px]:mx-0 @[390px]:w-[clamp(220px,60%,310px)] dark:border-slate-800 dark:bg-slate-950/60'
                    : 'w-full overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 p-2 dark:border-slate-800 dark:bg-slate-950/60'
                }
              >
              <div
                className="mx-auto grid gap-1"
                style={{
                  gridTemplateColumns: `repeat(${sim.gridConfig.cols}, minmax(0, 1fr))`,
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

                    const isCellJustUpdated =
                      sim.mode === 'train' &&
                      sim.lastTrace !== null &&
                      sim.lastTrace.stateKey === key &&
                      Math.abs(sim.lastTrace.deltaWeight) > 1e-5;
                    const updatedAction = isCellJustUpdated ? sim.lastTrace!.action : -1;
                    const updatedDelta = isCellJustUpdated ? sim.lastTrace!.deltaWeight : 0;
                    const traceStepKey = sim.lastTrace
                      ? `${sim.lastTrace.episode}-${sim.lastTrace.stepInEpisode}`
                      : '';

                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={() => handleCellClick(r, c)}
                        aria-label={`網格 (${r}, ${c}) 類型 ${cellType}`}
                        data-testid={`grid-cell-${r}-${c}`}
                        className={`relative aspect-square w-full overflow-hidden rounded border text-xs transition-all cursor-pointer focus-visible:outline-2 focus-visible:outline-sky-600 ${getCellBaseClass(
                          cellType,
                          isCollectedBonus
                        )} ${isInspected ? 'ring-2 ring-sky-600 ring-offset-1 dark:ring-sky-400 dark:ring-offset-slate-900' : ''}`}
                      >
                        {/* 4-Triangle Directional Q-Value Heatmap */}
                        {showHeatmap && !isSpecial && qVals && (
                          <svg
                            viewBox="0 0 100 100"
                            preserveAspectRatio="none"
                            aria-hidden="true"
                            className="pointer-events-none absolute inset-0 h-full w-full"
                          >
                          <polygon
                            points="0,0 100,0 50,50"
                            fill={valueToHeatColor(qVals[0], maxAbsQ)}
                            stroke={updatedAction === 0 ? '#0284c7' : undefined}
                            strokeWidth={updatedAction === 0 ? '4' : undefined}
                          />
                          <polygon
                            points="100,0 100,100 50,50"
                            fill={valueToHeatColor(qVals[1], maxAbsQ)}
                            stroke={updatedAction === 1 ? '#0284c7' : undefined}
                            strokeWidth={updatedAction === 1 ? '4' : undefined}
                          />
                          <polygon
                            points="0,100 100,100 50,50"
                            fill={valueToHeatColor(qVals[2], maxAbsQ)}
                            stroke={updatedAction === 2 ? '#0284c7' : undefined}
                            strokeWidth={updatedAction === 2 ? '4' : undefined}
                          />
                          <polygon
                            points="0,0 0,100 50,50"
                            fill={valueToHeatColor(qVals[3], maxAbsQ)}
                            stroke={updatedAction === 3 ? '#0284c7' : undefined}
                            strokeWidth={updatedAction === 3 ? '4' : undefined}
                          />
                          <line
                            x1="0"
                            y1="0"
                            x2="100"
                            y2="100"
                            stroke="rgba(148, 163, 184, 0.28)"
                            strokeWidth="1"
                          />
                          <line
                            x1="100"
                            y1="0"
                            x2="0"
                            y2="100"
                            stroke="rgba(148, 163, 184, 0.28)"
                            strokeWidth="1"
                          />
                        </svg>
                      )}

                      {/* Synchronized Weight Update Delta Flash */}
                      {isCellJustUpdated && !isAgentHere && (
                        <span
                          key={`cell-delta-${traceStepKey}`}
                          aria-hidden="true"
                          className={`animate-rl-weight-pop pointer-events-none absolute top-0.5 right-0.5 z-20 rounded px-1 py-0.5 font-mono text-[9px] font-bold leading-none shadow-xs ${
                            updatedDelta >= 0
                              ? 'bg-emerald-600 text-white'
                              : 'bg-red-600 text-white'
                          }`}
                        >
                          {updatedDelta >= 0
                            ? `+${updatedDelta.toFixed(1)}`
                            : updatedDelta.toFixed(1)}
                        </span>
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
                          <span className="text-[10px] font-semibold opacity-75">
                            牆
                          </span>
                        )}
                        {cellType === 'goal' && (
                          <div className="flex flex-col items-center gap-0.5">
                            <span className="font-semibold text-[10px] sm:text-[11px]">終點</span>
                            <span className="font-mono text-[9px] tabular-nums text-emerald-700 dark:text-emerald-300">
                              +{sim.gridConfig.goalReward}
                            </span>
                          </div>
                        )}
                        {cellType === 'hazard' && (
                          <div className="flex flex-col items-center gap-0.5">
                            <span className="font-semibold text-[10px] sm:text-[11px]">
                              {sim.envId === 'cliff_walking' ? '懸崖' : '陷阱'}
                            </span>
                            <span className="font-mono text-[9px] tabular-nums text-red-700 dark:text-red-300">
                              {sim.gridConfig.hazardReward}
                            </span>
                          </div>
                        )}
                        {cellType === 'start' && !isAgentHere && (
                          <span className="text-[10px] font-semibold text-sky-800 dark:text-sky-300">
                            起點
                          </span>
                        )}
                        {cellType === 'bonus' && !isCollectedBonus && !isAgentHere && (
                          <span className="font-mono text-[10px] font-semibold text-amber-800 dark:text-amber-300">
                            +{sim.gridConfig.bonusReward}
                          </span>
                        )}

                        {showPolicy &&
                          !isSpecial &&
                          !isAgentHere &&
                          bestAction !== null && (
                            <span
                              className={`font-bold ${
                                sim.gridConfig.cols > 8 ? 'text-[11px]' : 'text-xs'
                              } text-slate-800 dark:text-slate-100`}
                              title={`方向：${GRID_ACTION_NAMES[bestAction]} (${maxQ.toFixed(2)})`}
                            >
                              {GRID_ACTION_ARROWS[bestAction]}
                            </span>
                          )}
                      </div>

                      {/* Agent Token */}
                      {isAgentHere && (
                        <div
                          data-testid="rl-agent"
                          className="absolute inset-1.5 z-20 flex items-center justify-center rounded-full bg-sky-600 text-white shadow-sm ring-2 ring-white dark:ring-slate-900"
                        >
                          <span className="text-[9px] font-bold">代理</span>
                        </div>
                      )}
                    </button>
                  );
                })
              )}
              </div>
            </div>

            {/* Cell Q-Value Inspector: side panel on <=8 cols, horizontal strip on 12 cols */}
            {sim.gridConfig.cols <= 8 ? (
              <div className="flex min-w-0 flex-1 flex-col justify-between rounded-lg border border-slate-200 bg-slate-50 p-2 text-[11px] tabular-nums dark:border-slate-800 dark:bg-slate-950/60">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-1.5 border-b border-slate-200 pb-1 dark:border-slate-800">
                    <span className="font-semibold text-slate-900 truncate dark:text-slate-100">
                      {inspectedCoord
                        ? `狀態 (${inspectedCoord.row}, ${inspectedCoord.col})`
                        : `位置 (${sim.agentPos.row}, ${sim.agentPos.col})`}
                    </span>
                    <span className="font-mono text-[10px] font-medium text-slate-600 shrink-0 dark:text-slate-400">
                      {getCellTypeLabel(inspectedCellType)}
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-1.5 @[390px]:grid-cols-1 font-mono">
                    {([0, 1, 2, 3] as GridAction[]).map((a) => {
                      const val = inspectedQ[a];
                      const maxInspected = Math.max(...inspectedQ);
                      const isBest = val === maxInspected && Math.abs(val) > 1e-6;
                      const ratio = Math.min(1, Math.abs(val) / maxAbsQ);
                      return (
                        <div
                          key={a}
                          className={`rounded border px-2 py-1 ${
                            isBest
                              ? 'border-sky-300 bg-white dark:border-sky-700 dark:bg-slate-900'
                              : 'border-slate-200/80 bg-white/75 dark:border-slate-800 dark:bg-slate-900/70'
                          }`}
                        >
                          <div className="flex items-center justify-between">
                            <span
                              className={
                                isBest ? 'font-semibold text-sky-700 dark:text-sky-400' : 'text-slate-700 dark:text-slate-300'
                              }
                            >
                              {GRID_ACTION_ARROWS[a]} {GRID_ACTION_NAMES[a]}
                            </span>
                            <span
                              className={
                                isBest
                                  ? 'font-semibold text-sky-700 dark:text-sky-400'
                                  : val < -0.01
                                  ? 'text-red-600 dark:text-red-400'
                                  : 'text-slate-800 dark:text-slate-200'
                              }
                            >
                              {val.toFixed(2)}
                            </span>
                          </div>
                          <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                            <div
                              style={{
                                transform: `scaleX(${Math.max(0.02, ratio)})`,
                                transformOrigin: 'left center',
                              }}
                              className={`h-full w-full rounded-full transition-transform duration-150 ${
                                val > 0.001
                                  ? 'bg-emerald-500'
                                  : val < -0.001
                                  ? 'bg-red-500'
                                  : 'bg-slate-300 dark:bg-slate-600'
                              }`}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="mt-1.5 flex items-center justify-between border-t border-slate-200 pt-1 text-[10px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <span>點選格點檢視或編輯</span>
                  {inspectedCoord && (
                    <button
                      type="button"
                      onClick={() => setInspectedCoord(null)}
                      className="font-medium text-sky-700 hover:underline cursor-pointer dark:text-sky-400"
                    >
                      跟隨代理
                    </button>
                  )}
                </div>
              </div>
            ) : (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-[11px] text-slate-700 tabular-nums dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-300">
                <span className="font-medium text-slate-800 dark:text-slate-200">
                  {inspectedCoord
                    ? `狀態 (${inspectedCoord.row}, ${inspectedCoord.col}) Q 值：`
                    : `位置 (${sim.agentPos.row}, ${sim.agentPos.col}) Q 值：`}
                </span>
                <div className="flex flex-wrap items-center gap-3 font-mono">
                  {([0, 1, 2, 3] as GridAction[]).map((a) => {
                    const val = inspectedQ[a];
                    const isBest = val === Math.max(...inspectedQ) && Math.abs(val) > 1e-6;
                    return (
                      <span
                        key={a}
                        className={
                          isBest ? 'font-semibold text-sky-700 dark:text-sky-400' : 'text-slate-600 dark:text-slate-400'
                        }
                      >
                        {GRID_ACTION_ARROWS[a]} {val.toFixed(2)}
                      </span>
                    );
                  })}
                </div>
              </div>
            )}
            </div>
          </div>
        </div>
      ) : (
        /* CartPole Physics Interactive Stage */
        <div className="mt-2">
          <div
            data-testid="cartpole-stage"
            className="overflow-hidden rounded-lg border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/60"
          >
            <svg
              viewBox="0 0 640 212"
              className="mx-auto block h-auto w-full max-w-[580px]"
              role="img"
              aria-label="倒立擺模擬畫面"
            >
              <line
                x1="40"
                y1="168"
                x2="600"
                y2="168"
                className="stroke-slate-300 dark:stroke-slate-700"
                strokeWidth="3"
                strokeLinecap="round"
              />
              <line
                x1="80"
                y1="150"
                x2="80"
                y2="186"
                stroke="#dc2626"
                strokeWidth="2"
                strokeDasharray="4 3"
              />
              <text
                x="80"
                y="202"
                textAnchor="middle"
                className="fill-red-600 font-mono text-[10px] dark:fill-red-400"
              >
                -2.4m
              </text>

              <line
                x1="560"
                y1="150"
                x2="560"
                y2="186"
                stroke="#dc2626"
                strokeWidth="2"
                strokeDasharray="4 3"
              />
              <text
                x="560"
                y="202"
                textAnchor="middle"
                className="fill-red-600 font-mono text-[10px] dark:fill-red-400"
              >
                +2.4m
              </text>

              <line
                x1="320"
                y1="158"
                x2="320"
                y2="178"
                className="stroke-slate-500 dark:stroke-slate-400"
                strokeWidth="1.5"
              />
              <text
                x="320"
                y="202"
                textAnchor="middle"
                className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400"
              >
                中心
              </text>

              {(() => {
                const clampedX = Math.max(
                  -CARTPOLE_X_THRESHOLD,
                  Math.min(CARTPOLE_X_THRESHOLD, sim.cartPole.x)
                );
                const cartCenterX = 320 + (clampedX / CARTPOLE_X_THRESHOLD) * 240;
                const cartCenterY = 158;
                const poleLen = 104;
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
                      className="stroke-slate-200 dark:stroke-slate-700"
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
                      className="stroke-slate-200 dark:stroke-slate-700"
                      strokeWidth="1.5"
                      strokeDasharray="4 3"
                    />

                    {sim.lastTrace && (
                      <line
                        x1={lastAction === 1 ? cartCenterX - 48 : cartCenterX + 48}
                        y1={cartCenterY}
                        x2={lastAction === 1 ? cartCenterX - 30 : cartCenterX + 30}
                        y2={cartCenterY}
                        stroke="#059669"
                        strokeWidth="3"
                        strokeLinecap="round"
                      />
                    )}

                    <rect
                      x={cartCenterX - 26}
                      y={cartCenterY - 11}
                      width="52"
                      height="20"
                      rx="5"
                      className="fill-slate-900 dark:fill-slate-200"
                    />
                    <circle cx={cartCenterX - 15} cy={cartCenterY + 11} r="4.5" className="fill-slate-600 dark:fill-slate-400" />
                    <circle cx={cartCenterX + 15} cy={cartCenterY + 11} r="4.5" className="fill-slate-600 dark:fill-slate-400" />

                    <line
                      x1={cartCenterX}
                      y1={cartCenterY - 5}
                      x2={poleTipX}
                      y2={poleTipY}
                      stroke={poleColor}
                      strokeWidth="7"
                      strokeLinecap="round"
                    />
                    <circle
                      cx={cartCenterX}
                      cy={cartCenterY - 5}
                      r="4"
                      className="fill-white stroke-slate-900 dark:fill-slate-900 dark:stroke-slate-200"
                      strokeWidth="2"
                    />
                  </g>
                );
              })()}
            </svg>

            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 pt-2.5 text-[11px] tabular-nums dark:border-slate-800">
              <div className="flex flex-wrap items-center gap-2.5 font-mono text-slate-700 dark:text-slate-300">
                <span>位置 {sim.cartPole.x.toFixed(2)}m</span>
                <span className="text-slate-300 dark:text-slate-700">·</span>
                <span>速度 {sim.cartPole.xDot.toFixed(2)}</span>
                <span className="text-slate-300 dark:text-slate-700">·</span>
                <span>
                  傾角 {((sim.cartPole.theta * 180) / Math.PI).toFixed(1)}°
                </span>
                <span className="text-slate-300 dark:text-slate-700">·</span>
                <span>角速度 {sim.cartPole.thetaDot.toFixed(2)}</span>
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => onApplyCartPoleForce(-30)}
                  className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 cursor-pointer whitespace-nowrap shrink-0 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
                >
                  <Zap className="h-3 w-3 text-amber-600 dark:text-amber-400" />
                  <span>向左推力</span>
                </button>
                <button
                  type="button"
                  onClick={() => onApplyCartPoleForce(30)}
                  className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 cursor-pointer whitespace-nowrap shrink-0 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
                >
                  <Zap className="h-3 w-3 text-amber-600 dark:text-amber-400" />
                  <span>向右推力</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

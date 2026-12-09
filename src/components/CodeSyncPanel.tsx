import { useState } from 'react';
import { getCodeLinesForAlgorithm } from '../rl/algorithms';
import {
  AlgorithmId,
  CodePhase,
  EnvironmentId,
  HyperParameters,
  StepTrace,
} from '../rl/types';

interface CodeSyncPanelProps {
  algorithm: AlgorithmId;
  envId: EnvironmentId;
  params: HyperParameters;
  activePhase: CodePhase;
  lastTrace: StepTrace | null;
  onSelectPhase?: (phase: CodePhase) => void;
}

const PHASE_STEPS: { id: CodePhase; label: string }[] = [
  { id: 'init', label: '1.初始化' },
  { id: 'select_action', label: '2.選動作' },
  { id: 'env_step', label: '3.互動' },
  { id: 'td_target', label: '4.目標值' },
  { id: 'q_update', label: '5.更新Q' },
  { id: 'decay', label: '6.衰減ε' },
];

const PYTHON_KEYWORDS = new Set([
  'for',
  'in',
  'while',
  'not',
  'if',
  'range',
  'max',
]);

function renderHighlightedPythonLine(code: string) {
  const commentIdx = code.indexOf('#');
  const mainPart = commentIdx >= 0 ? code.slice(0, commentIdx) : code;
  const commentPart = commentIdx >= 0 ? code.slice(commentIdx) : '';

  const tokens = mainPart.split(/(\b[A-Za-z_][A-Za-z0-9_]*\b|\d+\.\d+|\d+)/g);

  return (
    <>
      {tokens.map((tok, i) => {
        if (!tok) return null;
        if (PYTHON_KEYWORDS.has(tok)) {
          return (
            <span key={i} className="text-sky-300 font-medium">
              {tok}
            </span>
          );
        }
        if (/^\d+(\.\d+)?$/.test(tok)) {
          return (
            <span key={i} className="text-amber-300">
              {tok}
            </span>
          );
        }
        if (
          tok === 'Q' ||
          tok === 'td_target' ||
          tok === 'td_error' ||
          tok === 'alpha' ||
          tok === 'gamma' ||
          tok === 'epsilon'
        ) {
          return (
            <span key={i} className="text-emerald-300">
              {tok}
            </span>
          );
        }
        return (
          <span key={i} className="text-slate-100">
            {tok}
          </span>
        );
      })}
      {commentPart && <span className="text-slate-400 italic">{commentPart}</span>}
    </>
  );
}

export function CodeSyncPanel({
  algorithm,
  envId,
  params,
  activePhase,
  lastTrace,
  onSelectPhase,
}: CodeSyncPanelProps) {
  const [pinnedLineId, setPinnedLineId] = useState<string | null>(null);
  const [manualPhase, setManualPhase] = useState<CodePhase | null>(null);

  const lines = getCodeLinesForAlgorithm(algorithm, envId, params);
  const effectivePhase = manualPhase ?? activePhase;

  const focusedLine =
    lines.find((l) => l.id === pinnedLineId) ??
    lines.find((l) => l.phase === effectivePhase) ??
    lines[0];

  return (
    <aside
      id="code-sync"
      aria-label="程式碼對照"
      className="@container flex w-full min-w-0 flex-col rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
        <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
          程式碼對照
        </h2>
        {manualPhase ? (
          <button
            type="button"
            onClick={() => {
              setManualPhase(null);
              setPinnedLineId(null);
            }}
            className="text-xs font-medium text-sky-700 hover:underline underline-offset-4 dark:text-sky-400 cursor-pointer whitespace-nowrap shrink-0"
          >
            同步
          </button>
        ) : (
          <span className="text-[11px] text-slate-400 dark:text-slate-500">點選鎖定</span>
        )}
      </div>

      {/* 6-Phase Pipeline Selector */}
      <div
        role="group"
        aria-label="步驟階段篩選"
        className="mt-2 grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800 @[380px]:grid-cols-6"
      >
        {PHASE_STEPS.map((step) => {
          const isActive = effectivePhase === step.id;
          return (
            <button
              key={step.id}
              type="button"
              data-testid={`phase-btn-${step.id}`}
              onClick={() => {
                setPinnedLineId(null);
                setManualPhase(manualPhase === step.id ? null : step.id);
                onSelectPhase?.(step.id);
              }}
              className={`min-w-0 rounded-md px-1 py-1 text-[11px] font-medium transition-colors whitespace-nowrap truncate cursor-pointer ${
                isActive
                  ? 'bg-sky-600 text-white shadow-xs'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              {step.label}
            </button>
          );
        })}
      </div>

      {/* Dark Slate Python Code Block */}
      <div
        data-testid="code-walkthrough-panel"
        className="mt-2 w-full overflow-x-auto rounded-lg bg-slate-900 py-1.5 text-xs leading-[1.4] shadow-xs dark:bg-slate-950 dark:ring-1 dark:ring-slate-800"
      >
        <div className="min-w-fit">
          {lines.map((line) => {
            const isHighlighted =
              pinnedLineId !== null
                ? line.id === pinnedLineId
                : line.phase === effectivePhase;

            return (
              <button
                key={line.id}
                type="button"
                data-active={isHighlighted ? 'true' : 'false'}
                data-phase={line.phase ?? 'none'}
                onClick={() => {
                  setPinnedLineId(pinnedLineId === line.id ? null : line.id);
                  if (line.phase) setManualPhase(null);
                }}
                className={`flex w-full items-center gap-2 px-2.5 py-[1.5px] text-left font-mono transition-colors cursor-pointer ${
                  isHighlighted
                    ? 'bg-sky-500/20 ring-1 ring-inset ring-sky-400/40'
                    : 'hover:bg-slate-800/70 opacity-85 hover:opacity-100'
                }`}
              >
                <span
                  className={`w-4 shrink-0 select-none text-right text-[11px] tabular-nums ${
                    isHighlighted ? 'font-bold text-sky-300' : 'text-slate-500'
                  }`}
                >
                  {isHighlighted ? `▶` : line.lineNumber}
                </span>
                <pre className="whitespace-pre font-mono text-[11px]">
                  {renderHighlightedPythonLine(line.code)}
                </pre>
              </button>
            );
          })}
        </div>
      </div>

      {/* Line Explanation */}
      <div className="mt-2 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-800/70 dark:text-slate-200">
        <span className="font-semibold text-sky-700 dark:text-sky-400">第 {focusedLine.lineNumber} 行：</span>
        <span>{focusedLine.explanation}</span>
      </div>

      {/* Bellman Substitution */}
      <div
        data-testid="bellman-inspector"
        className="mt-2 rounded-lg border border-slate-200 bg-white p-2.5 dark:border-slate-800 dark:bg-slate-900"
      >
        <div className="flex items-center justify-between text-xs">
          <span className="font-semibold text-slate-900 dark:text-slate-100">數值代入</span>
          {lastTrace ? (
            <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
              第 {lastTrace.episode} 回 · 第 {lastTrace.stepInEpisode} 步
            </span>
          ) : (
            <span className="text-[11px] text-slate-400 dark:text-slate-500">未執行</span>
          )}
        </div>

        {lastTrace ? (
          <div className="mt-1.5 space-y-1.5 text-xs tabular-nums">
            <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] @[380px]:grid-cols-4">
              <div className="min-w-0 rounded bg-slate-50 px-2 py-1 dark:bg-slate-800">
                <span className="block text-[10px] text-slate-500 dark:text-slate-400">狀態轉移</span>
                <span className="font-semibold text-slate-900 dark:text-slate-100 truncate block">
                  {lastTrace.stateKey}→{lastTrace.nextStateKey}
                </span>
              </div>
              <div className="min-w-0 rounded bg-slate-50 px-2 py-1 dark:bg-slate-800">
                <span className="block text-[10px] text-slate-500 dark:text-slate-400">動作 / 獎勵</span>
                <span
                  className={`font-semibold truncate block ${
                    lastTrace.reward >= 0
                      ? 'text-emerald-700 dark:text-emerald-400'
                      : 'text-red-600 dark:text-red-400'
                  }`}
                >
                  {lastTrace.actionLabel} {lastTrace.reward >= 0 ? `+${lastTrace.reward.toFixed(1)}` : lastTrace.reward.toFixed(1)}
                </span>
              </div>
              <div className="min-w-0 rounded bg-slate-50 px-2 py-1 dark:bg-slate-800">
                <span className="block text-[10px] text-slate-500 dark:text-slate-400">目標值</span>
                <span className="font-semibold text-sky-700 dark:text-sky-400 truncate block">
                  {lastTrace.tdTarget.toFixed(2)}
                </span>
              </div>
              <div className="min-w-0 rounded bg-slate-50 px-2 py-1 dark:bg-slate-800">
                <span className="block text-[10px] text-slate-500 dark:text-slate-400">誤差 / 新值</span>
                <span className="font-semibold text-slate-900 dark:text-slate-100 truncate block">
                  {lastTrace.tdError >= 0
                    ? `+${lastTrace.tdError.toFixed(2)}`
                    : lastTrace.tdError.toFixed(2)}
                  →{lastTrace.newQ.toFixed(2)}
                </span>
              </div>
            </div>

            <div className="rounded bg-slate-900 px-2.5 py-1.5 font-mono text-[11px] text-slate-100 break-words dark:bg-slate-950 dark:ring-1 dark:ring-slate-800">
              <span className="text-emerald-300">Q_new</span> = {lastTrace.formulaNote} ={' '}
              <span className="font-semibold text-amber-300">
                {lastTrace.newQ.toFixed(3)}
              </span>
            </div>
          </div>
        ) : (
          <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
            執行步驟後顯示數值。
          </p>
        )}
      </div>
    </aside>
  );
}

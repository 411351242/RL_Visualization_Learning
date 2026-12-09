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
  { id: 'init', label: '1. 初始化' },
  { id: 'select_action', label: '2. 選動作' },
  { id: 'env_step', label: '3. 環境互動' },
  { id: 'td_target', label: '4. TD 目標' },
  { id: 'q_update', label: '5. 更新 Q 值' },
  { id: 'decay', label: '6. 衰減 ε' },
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
      aria-label="模型訓練程式碼同步對照"
      className="flex h-full flex-col rounded-xl border border-slate-200 bg-white p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-100 pb-3.5">
        <div>
          <h2 className="font-display text-base font-semibold text-slate-900">
            訓練程式碼同步亮光對照
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            隨模型每一步訓練自動亮光，點擊階段或程式行可鎖定檢視
          </p>
        </div>
        {manualPhase && (
          <button
            type="button"
            onClick={() => {
              setManualPhase(null);
              setPinnedLineId(null);
            }}
            className="text-xs font-medium text-sky-700 hover:underline underline-offset-4 cursor-pointer whitespace-nowrap shrink-0"
          >
            恢復自動同步
          </button>
        )}
      </div>

      {/* 6-Phase Pipeline Selector */}
      <div
        role="group"
        aria-label="訓練步驟階段篩選"
        className="mt-3.5 grid grid-cols-3 sm:grid-cols-6 gap-1 rounded-lg bg-slate-100 p-1"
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
              className={`rounded-md px-1.5 py-1.5 text-[11px] font-medium transition-colors whitespace-nowrap truncate cursor-pointer ${
                isActive
                  ? 'bg-sky-600 text-white shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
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
        className="mt-3.5 overflow-x-auto rounded-lg bg-slate-900 py-2.5 text-xs leading-6 shadow-xs"
      >
        <div className="min-w-full">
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
                className={`flex w-full items-center gap-2 px-2.5 py-0.5 text-left font-mono transition-colors cursor-pointer ${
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

      {/* Active Code Line Explanation */}
      <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5">
        <div className="text-[11px] font-semibold text-sky-700">
          第 {focusedLine.lineNumber} 行解析
        </div>
        <p className="mt-1 text-xs leading-relaxed text-slate-700">
          {focusedLine.explanation}
        </p>
      </div>

      {/* Live Bellman Equation Numerical Inspector */}
      <div
        data-testid="bellman-inspector"
        className="mt-3.5 rounded-lg border border-slate-200 bg-white p-3.5"
      >
        <div className="flex items-center justify-between text-xs">
          <span className="font-semibold text-slate-900">
            即時 Bellman 數值更新拆解
          </span>
          {lastTrace ? (
            <span className="font-mono text-[11px] text-slate-500 tabular-nums">
              Ep #{lastTrace.episode} · Step {lastTrace.stepInEpisode}
            </span>
          ) : (
            <span className="text-[11px] text-slate-400">尚未執行步驟</span>
          )}
        </div>

        {lastTrace ? (
          <div className="mt-2.5 space-y-2 text-xs tabular-nums">
            <div className="grid grid-cols-2 gap-2 font-mono text-[11px] sm:grid-cols-4">
              <div className="rounded-md bg-slate-50 p-2">
                <span className="block text-slate-500">狀態 s → s′</span>
                <span className="font-semibold text-slate-900">
                  ({lastTrace.stateKey}) → ({lastTrace.nextStateKey})
                </span>
              </div>
              <div className="rounded-md bg-slate-50 p-2">
                <span className="block text-slate-500">動作 / 獎勵 r</span>
                <span
                  className={`font-semibold ${
                    lastTrace.reward >= 0 ? 'text-emerald-700' : 'text-red-600'
                  }`}
                >
                  {lastTrace.actionLabel.split(' ')[0]} ·{' '}
                  {lastTrace.reward >= 0
                    ? `+${lastTrace.reward.toFixed(2)}`
                    : lastTrace.reward.toFixed(2)}
                </span>
              </div>
              <div className="rounded-md bg-slate-50 p-2">
                <span className="block text-slate-500">TD Target</span>
                <span className="font-semibold text-sky-700">
                  {lastTrace.tdTarget.toFixed(3)}
                </span>
              </div>
              <div className="rounded-md bg-slate-50 p-2">
                <span className="block text-slate-500">誤差 δ / 新 Q</span>
                <span className="font-semibold text-slate-900">
                  {lastTrace.tdError >= 0
                    ? `+${lastTrace.tdError.toFixed(2)}`
                    : lastTrace.tdError.toFixed(2)}{' '}
                  → {lastTrace.newQ.toFixed(2)}
                </span>
              </div>
            </div>

            <div className="rounded-md bg-slate-900 px-3 py-2 font-mono text-[11px] text-slate-100 overflow-x-auto whitespace-nowrap">
              <span className="text-emerald-300">Q_new</span> = {lastTrace.formulaNote} ={' '}
              <span className="font-semibold text-amber-300">
                {lastTrace.newQ.toFixed(3)}
              </span>
            </div>
          </div>
        ) : (
          <p className="mt-2 text-xs text-slate-500">
            點擊「單步執行」或「開始訓練」後，此處會即時顯示該步代入 Bellman 方程式的真實數字。
          </p>
        )}
      </div>
    </aside>
  );
}

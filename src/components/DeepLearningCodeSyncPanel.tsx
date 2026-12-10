import { useState } from 'react';
import {
  DeepLearningState,
  DlCodePhase,
  getDeepLearningCodeLines,
} from '../rl/deepLearning';

interface DeepLearningCodeSyncPanelProps {
  dl: DeepLearningState;
  activePhase: DlCodePhase;
  probe: { x1: number; x2: number };
  probePred: number;
  onSelectPhase?: (phase: DlCodePhase) => void;
}

const DL_PHASE_STEPS: { id: DlCodePhase; label: string }[] = [
  { id: 'init', label: '1.初始化' },
  { id: 'forward', label: '2.前向' },
  { id: 'loss', label: '3.損失' },
  { id: 'backward', label: '4.反向' },
  { id: 'update', label: '5.更新' },
];

const DL_KEYWORDS = new Set([
  'init_weights',
  'sigmoid',
  'tanh',
  'leaky_relu',
  'tanh_deriv',
  'relu_deriv',
  'sigmoid_deriv',
  'log',
  'outer',
]);

const DL_SYMBOLS = new Set([
  'W1',
  'W2',
  'W3',
  'eta',
  'lam',
  'y_hat',
  'loss',
  'dz1',
  'dz2',
  'dz3',
  'dW1',
  'dW2',
  'dW3',
  'a1',
  'a2',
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
        if (DL_KEYWORDS.has(tok)) {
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
        if (DL_SYMBOLS.has(tok)) {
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

export function DeepLearningCodeSyncPanel({
  dl,
  activePhase,
  probe,
  probePred,
  onSelectPhase,
}: DeepLearningCodeSyncPanelProps) {
  const [pinnedLineId, setPinnedLineId] = useState<string | null>(null);
  const [manualPhase, setManualPhase] = useState<DlCodePhase | null>(null);

  const lines = getDeepLearningCodeLines(dl.activation, dl.learningRate, dl.l2Reg);
  const effectivePhase = manualPhase ?? activePhase;

  const focusedLine =
    lines.find((l) => l.id === pinnedLineId) ??
    lines.find((l) => l.phase === effectivePhase) ??
    lines[0];

  const delta3 = dl.lastStats.samplePred - dl.lastStats.sampleTarget;

  return (
    <aside
      id="dl-code-sync"
      aria-label="深度學習程式碼對照"
      className="@container flex w-full min-w-0 flex-col justify-between rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900"
    >
      <div>
        <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-slate-800">
          <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            程式碼對照
          </h2>
          {manualPhase || pinnedLineId ? (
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

        {/* 5-Phase Pipeline Selector */}
        <div
          role="group"
          aria-label="步驟階段篩選"
          className="mt-2 grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800 @[360px]:grid-cols-5"
        >
          {DL_PHASE_STEPS.map((step) => {
            const isActive = effectivePhase === step.id;
            return (
              <button
                key={step.id}
                type="button"
                data-testid={`dl-phase-btn-${step.id}`}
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
          data-testid="dl-code-walkthrough-panel"
          className="mt-2 w-full overflow-x-auto rounded-lg bg-slate-900 py-1.5 text-xs leading-[1.38] shadow-xs dark:bg-slate-950 dark:ring-1 dark:ring-slate-800"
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
                  data-phase={line.phase}
                  onClick={() => {
                    setPinnedLineId(pinnedLineId === line.id ? null : line.id);
                    setManualPhase(null);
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
                    {isHighlighted ? '▶' : line.lineNumber}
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
          <span className="font-semibold text-sky-700 dark:text-sky-400">
            第 {focusedLine.lineNumber} 行：
          </span>
          <span>{focusedLine.explanation}</span>
        </div>
      </div>

      {/* Live Numeric Substitution */}
      <div
        data-testid="dl-gradient-inspector"
        className="mt-2 rounded-lg border border-slate-200 bg-white p-2.5 dark:border-slate-800 dark:bg-slate-900"
      >
        <div className="flex items-center justify-between text-xs tabular-nums">
          <span className="font-semibold text-slate-900 dark:text-slate-100">數值代入</span>
          <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
            第 {dl.epoch} 輪 · 準確率 {dl.accuracy.toFixed(1)}%
          </span>
        </div>

        <div className="mt-1.5 space-y-1.5 text-xs tabular-nums">
          <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] @[520px]:grid-cols-4">
            <div className="min-w-0 rounded bg-slate-50 px-2 py-1 dark:bg-slate-800">
              <span className="block text-[10px] text-slate-500 dark:text-slate-400">測試點 / ŷ</span>
              <span className="font-semibold text-sky-700 dark:text-sky-400 truncate block">
                {probe.x1.toFixed(1)},{probe.x2.toFixed(1)} → {probePred.toFixed(2)}
              </span>
            </div>
            <div className="min-w-0 rounded bg-slate-50 px-2 py-1 dark:bg-slate-800">
              <span className="block text-[10px] text-slate-500 dark:text-slate-400">BCE 損失</span>
              <span className="font-semibold text-red-600 dark:text-red-400 truncate block">
                {dl.loss.toFixed(4)}
              </span>
            </div>
            <div className="min-w-0 rounded bg-slate-50 px-2 py-1 dark:bg-slate-800">
              <span className="block text-[10px] text-slate-500 dark:text-slate-400">L1 / L3 梯度</span>
              <span className="font-semibold text-slate-900 dark:text-slate-100 truncate block">
                {dl.lastStats.gradNorm1.toFixed(3)} / {dl.lastStats.gradNorm3.toFixed(3)}
              </span>
            </div>
            <div className="min-w-0 rounded bg-slate-50 px-2 py-1 dark:bg-slate-800">
              <span className="block text-[10px] text-slate-500 dark:text-slate-400">最大 ΔW</span>
              <span className="font-semibold text-emerald-700 dark:text-emerald-400 truncate block">
                {dl.lastStats.maxDeltaW.toFixed(4)}
              </span>
            </div>
          </div>

          <div className="rounded bg-slate-900 px-2.5 py-1.5 font-mono text-[11px] text-slate-100 break-words dark:bg-slate-950 dark:ring-1 dark:ring-slate-800">
            <span className="text-emerald-300">dz3</span> = {dl.lastStats.samplePred.toFixed(3)} -{' '}
            {dl.lastStats.sampleTarget} ={' '}
            <span className="text-amber-300">{delta3.toFixed(3)}</span>
            {'  |  '}
            <span className="text-sky-300">W</span> -= {dl.learningRate.toFixed(2)}·(∇W +{' '}
            {dl.l2Reg.toFixed(3)}·W)
          </div>
        </div>
      </div>
    </aside>
  );
}

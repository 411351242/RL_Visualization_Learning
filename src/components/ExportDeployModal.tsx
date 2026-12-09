import { useState } from 'react';
import { Check, Copy, Download, X } from 'lucide-react';
import { generateStandalonePythonScript } from '../rl/algorithms';
import { HyperParameters, SimulationState } from '../rl/types';

interface ExportDeployModalProps {
  isOpen: boolean;
  onClose: () => void;
  sim: SimulationState;
  params: HyperParameters;
}

export function ExportDeployModal({
  isOpen,
  onClose,
  sim,
  params,
}: ExportDeployModalProps) {
  const [activeTab, setActiveTab] = useState<'deploy' | 'export'>('export');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  if (!isOpen) return null;

  const pythonScript = generateStandalonePythonScript(
    sim.algorithm,
    sim.envId,
    params
  );

  const gitCommands = `git init
git add .
git commit -m "Deploy RL Studio interactive learning lab"
git branch -M main
git remote add origin https://github.com/<你的帳號>/<你的儲存庫>.git
git push -u origin main`;

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // Fallback ignored in restricted environments
    }
  };

  const downloadFile = (filename: string, content: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadModelJson = () => {
    const payload = {
      environment: sim.envId,
      algorithm: sim.algorithm,
      episodesTrained: sim.history.length,
      hyperparameters: params,
      learnedStatesCount: Object.keys(sim.qTable).length,
      qTable: sim.qTable,
    };
    downloadFile(
      `rl-studio-${sim.envId}-${sim.algorithm}.json`,
      JSON.stringify(payload, null, 2),
      'application/json'
    );
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="export-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4"
    >
      <div className="w-full max-w-2xl overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xl dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-center justify-between border-b border-slate-200 px-6 py-4 dark:border-slate-800">
          <div>
            <h2
              id="export-modal-title"
              className="font-display text-lg font-semibold text-slate-900 dark:text-slate-100"
            >
              匯出與 GitHub Pages 部署
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              匯出參數與結果，或透過 GitHub Actions 發布網站
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="關閉視窗"
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-200 cursor-pointer"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Modal Tabs */}
        <div className="border-b border-slate-200 bg-slate-50 px-6 py-2 dark:border-slate-800 dark:bg-slate-950">
          <div className="inline-flex rounded-lg bg-slate-200/70 p-1 dark:bg-slate-800">
            <button
              type="button"
              onClick={() => setActiveTab('export')}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'export'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-slate-100'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              匯出程式與模型
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('deploy')}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'deploy'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-slate-100'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              GitHub 部署指南
            </button>
          </div>
        </div>

        <div className="max-h-[70vh] overflow-y-auto p-6">
          {activeTab === 'export' ? (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600 dark:text-slate-400">
                <span>
                  設定：{sim.algorithm.toUpperCase()} · {sim.envId} · 已學{' '}
                  <strong className="font-semibold text-slate-900 dark:text-slate-100">
                    {Object.keys(sim.qTable).length}
                  </strong>{' '}
                  個狀態
                </span>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleCopy('py', pythonScript)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 cursor-pointer"
                  >
                    {copiedId === 'py' ? (
                      <Check className="h-3.5 w-3.5 text-emerald-600" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                    <span>{copiedId === 'py' ? '已複製' : '複製 Python'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      downloadFile(
                        `train_${sim.algorithm}.py`,
                        pythonScript,
                        'text/x-python'
                      )
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-700 cursor-pointer"
                  >
                    <Download className="h-3.5 w-3.5" />
                    <span>下載 .py 腳本</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleDownloadModelJson}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 cursor-pointer"
                  >
                    <Download className="h-3.5 w-3.5" />
                    <span>下載 Q-Table JSON</span>
                  </button>
                </div>
              </div>

              <pre className="overflow-x-auto rounded-lg bg-slate-900 p-4 font-mono text-xs leading-relaxed text-slate-100 dark:bg-slate-950 dark:ring-1 dark:ring-slate-800">
                {pythonScript}
              </pre>
            </div>
          ) : (
            <div className="space-y-4 text-sm text-slate-700 dark:text-slate-300">
              <p className="leading-relaxed">
                專案包含{' '}
                <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-900 dark:bg-slate-800 dark:text-slate-100">
                  .github/workflows/deploy.yml
                </code>{' '}
                部署設定與路徑設定（
                <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-900 dark:bg-slate-800 dark:text-slate-100">
                  base: &apos;./&apos;
                </code>
                ），可發布於 GitHub Pages 或網域。
              </p>

              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                    步驟 1：推送專案至 GitHub Repository
                  </span>
                  <button
                    type="button"
                    onClick={() => handleCopy('git', gitCommands)}
                    className="inline-flex items-center gap-1 text-xs font-medium text-sky-700 hover:underline dark:text-sky-400 cursor-pointer"
                  >
                    {copiedId === 'git' ? (
                      <Check className="h-3.5 w-3.5 text-emerald-600" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                    <span>{copiedId === 'git' ? '已複製指令' : '複製指令'}</span>
                  </button>
                </div>
                <pre className="overflow-x-auto rounded-lg bg-slate-900 p-3.5 font-mono text-xs leading-relaxed text-slate-100 dark:bg-slate-950 dark:ring-1 dark:ring-slate-800">
                  {gitCommands}
                </pre>
              </div>

              <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs leading-relaxed text-slate-700 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-300 space-y-1.5">
                <div className="font-semibold text-slate-900 dark:text-slate-100">
                  步驟 2：啟用 GitHub Pages
                </div>
                <p>
                  前往 GitHub Repository 的 <strong>Settings → Pages</strong>，在{' '}
                  <strong>Build and deployment → Source</strong> 選擇{' '}
                  <strong>GitHub Actions</strong>。推送至{' '}
                  <code className="font-mono">main</code> 分支時會建置並產生連結。
                </p>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

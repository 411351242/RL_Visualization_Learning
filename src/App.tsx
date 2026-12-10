import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowLeftRight, Moon, Sun, TrendingUp } from 'lucide-react';
import { CodeSyncPanel } from './components/CodeSyncPanel';
import { ConceptsSection } from './components/ConceptsSection';
import { DeepLearningPage } from './components/DeepLearningPage';
import { ExportDeployModal } from './components/ExportDeployModal';
import { FinanceFactorPage, FinanceMethod } from './components/FinanceFactorPage';
import { MetricsCharts } from './components/MetricsCharts';
import { ModelWeightsVisualizer } from './components/ModelWeightsVisualizer';
import { ParameterDeck } from './components/ParameterDeck';
import { GridTool, SimulatorStage } from './components/SimulatorStage';
import {
  DEFAULT_HYPERPARAMETERS,
  createInitialSimulationState,
  runFastSteps,
  stepSimulation,
} from './rl/algorithms';
import {
  cloneGridConfig,
  generateRandomMaze,
} from './rl/environments';
import {
  AlgorithmId,
  CodePhase,
  EnvironmentId,
  HyperParameters,
  SimulationState,
} from './rl/types';

export default function App() {
  const [envId, setEnvId] = useState<EnvironmentId>('classic_maze');
  const [algorithm, setAlgorithm] = useState<AlgorithmId>('qlearning');
  const [params, setParams] = useState<HyperParameters>(() => ({
    ...DEFAULT_HYPERPARAMETERS.classic_maze,
  }));
  const [sim, setSim] = useState<SimulationState>(() =>
    createInitialSimulationState(
      'classic_maze',
      'qlearning',
      DEFAULT_HYPERPARAMETERS.classic_maze
    )
  );

  const [isRunning, setIsRunning] = useState(false);
  const [speed, setSpeed] = useState<1 | 10 | 50>(10);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showPolicy, setShowPolicy] = useState(true);
  const [activePhase, setActivePhase] = useState<CodePhase>('init');
  const [activePage, setActivePage] = useState<'training' | 'deep_learning' | 'finance_alpha'>('training');
  const [financeMethod, setFinanceMethod] = useState<FinanceMethod>('rl');
  const [financeOrigin, setFinanceOrigin] = useState<'training' | 'deep_learning'>('training');
  const [isExportOpen, setIsExportOpen] = useState(false);
  const [isDark, setIsDark] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    return window.localStorage.getItem('rl-theme') === 'dark';
  });

  useEffect(() => {
    const root = document.documentElement;
    if (isDark) {
      root.classList.add('dark');
      window.localStorage.setItem('rl-theme', 'dark');
    } else {
      root.classList.remove('dark');
      window.localStorage.setItem('rl-theme', 'light');
    }
  }, [isDark]);

  const paramsRef = useRef(params);
  paramsRef.current = params;

  const phaseTickRef = useRef(0);

  // Simulation loop driven by speed
  useEffect(() => {
    if (!isRunning) return;

    const intervalMs = speed === 1 ? 260 : speed === 10 ? 75 : 32;
    const stepsPerTick = speed === 1 ? 1 : speed === 10 ? 4 : 45;

    const timer = window.setInterval(() => {
      setSim((prev) => {
        if (stepsPerTick === 1) {
          const next = stepSimulation(prev, paramsRef.current);
          // Cycle visual phase naturally in 1x mode
          const phases: CodePhase[] = [
            'select_action',
            'env_step',
            'td_target',
            'q_update',
          ];
          phaseTickRef.current = (phaseTickRef.current + 1) % phases.length;
          setActivePhase(
            next.lastTrace?.phase === 'decay'
              ? 'decay'
              : phases[phaseTickRef.current]
          );
          return next;
        }
        const next = runFastSteps(prev, paramsRef.current, stepsPerTick);
        setActivePhase(next.lastTrace?.phase ?? 'q_update');
        return next;
      });
    }, intervalMs);

    return () => window.clearInterval(timer);
  }, [isRunning, speed]);

  const handleStep = useCallback(() => {
    setIsRunning(false);
    setSim((prev) => {
      const next = stepSimulation(prev, paramsRef.current);
      setActivePhase(next.lastTrace?.phase ?? 'q_update');
      return next;
    });
  }, []);

  const handleBurstEpisodes = useCallback((count: number) => {
    setSim((prev) => {
      const targetEpisode = prev.episode + count;
      let current = prev;
      let safety = 0;
      const maxTotalSteps = count * paramsRef.current.maxStepsPerEpisode + 200;
      while (current.episode < targetEpisode && safety < maxTotalSteps) {
        const batch = Math.min(250, maxTotalSteps - safety);
        current = runFastSteps(current, paramsRef.current, batch);
        safety += batch;
      }
      setActivePhase(current.lastTrace?.phase ?? 'decay');
      return current;
    });
  }, []);

  const handleReset = useCallback(() => {
    setIsRunning(false);
    setActivePhase('init');
    setSim((prev) => {
      const fresh = createInitialSimulationState(
        prev.envId,
        prev.algorithm,
        paramsRef.current
      );
      // Preserve custom edited grid layout if on grid environments
      if (prev.envId !== 'cartpole') {
        fresh.gridConfig = cloneGridConfig(prev.gridConfig);
        fresh.agentPos = { ...prev.gridConfig.start };
        fresh.trail = [{ ...prev.gridConfig.start }];
      }
      return fresh;
    });
  }, []);

  const handleEnvChange = useCallback((nextEnv: EnvironmentId) => {
    setIsRunning(false);
    const nextParams = { ...DEFAULT_HYPERPARAMETERS[nextEnv] };
    setEnvId(nextEnv);
    setParams(nextParams);
    setActivePhase('init');
    setSim((prev) =>
      createInitialSimulationState(nextEnv, prev.algorithm, nextParams)
    );
  }, []);

  const handleAlgorithmChange = useCallback((nextAlgo: AlgorithmId) => {
    setIsRunning(false);
    setAlgorithm(nextAlgo);
    setActivePhase('init');
    setSim((prev) => {
      const fresh = createInitialSimulationState(
        prev.envId,
        nextAlgo,
        paramsRef.current
      );
      if (prev.envId !== 'cartpole') {
        fresh.gridConfig = cloneGridConfig(prev.gridConfig);
        fresh.agentPos = { ...prev.gridConfig.start };
        fresh.trail = [{ ...prev.gridConfig.start }];
      }
      return fresh;
    });
  }, []);

  const handleParamChange = useCallback(
    <K extends keyof HyperParameters>(key: K, value: HyperParameters[K]) => {
      setParams((prev) => ({ ...prev, [key]: value }));
      if (key === 'initialEpsilon') {
        setSim((prev) => ({ ...prev, currentEpsilon: value as number }));
      }
    },
    []
  );

  const handleRestoreDefaults = useCallback(() => {
    const defaults = { ...DEFAULT_HYPERPARAMETERS[envId] };
    setParams(defaults);
    setSim((prev) => ({ ...prev, currentEpsilon: defaults.initialEpsilon }));
  }, [envId]);

  const handleModeChange = useCallback((mode: 'train' | 'eval') => {
    setSim((prev) => ({ ...prev, mode }));
  }, []);

  const handleEditGridCell = useCallback(
    (row: number, col: number, tool: Exclude<GridTool, 'inspect'>) => {
      setSim((prev) => {
        if (prev.envId === 'cartpole') return prev;
        const nextConfig = cloneGridConfig(prev.gridConfig);

        // Prevent overwriting start/goal with non-start/goal directly unless moving them
        if (tool === 'start') {
          nextConfig.cells[nextConfig.start.row][nextConfig.start.col] = 'empty';
          nextConfig.start = { row, col };
          nextConfig.cells[row][col] = 'start';
        } else if (tool === 'goal') {
          nextConfig.cells[nextConfig.goal.row][nextConfig.goal.col] = 'empty';
          nextConfig.goal = { row, col };
          nextConfig.cells[row][col] = 'goal';
        } else {
          if (
            (row === nextConfig.start.row && col === nextConfig.start.col) ||
            (row === nextConfig.goal.row && col === nextConfig.goal.col)
          ) {
            return prev;
          }
          nextConfig.cells[row][col] = tool;
        }

        return {
          ...prev,
          gridConfig: nextConfig,
        };
      });
    },
    []
  );

  const handleRandomizeMaze = useCallback(() => {
    setIsRunning(false);
    setSim((prev) => {
      if (prev.envId === 'cartpole') return prev;
      const randomized = generateRandomMaze(prev.gridConfig);
      return {
        ...createInitialSimulationState(
          prev.envId,
          prev.algorithm,
          paramsRef.current
        ),
        gridConfig: randomized,
        agentPos: { ...randomized.start },
        trail: [{ ...randomized.start }],
      };
    });
  }, []);

  const handleApplyCartPoleForce = useCallback((force: number) => {
    setSim((prev) => ({
      ...prev,
      cartPole: {
        ...prev.cartPole,
        externalForce: force,
      },
    }));
  }, []);

  const handleLoadPreset = useCallback(
    (targetEnv: EnvironmentId, targetAlgo: AlgorithmId) => {
      setIsRunning(false);
      const nextParams = { ...DEFAULT_HYPERPARAMETERS[targetEnv] };
      setEnvId(targetEnv);
      setAlgorithm(targetAlgo);
      setParams(nextParams);
      setActivePhase('init');
      setSim(createInitialSimulationState(targetEnv, targetAlgo, nextParams));
      document.getElementById('simulator')?.scrollIntoView({ behavior: 'smooth' });
    },
    []
  );

  const handleTogglePage = useCallback(() => {
    setIsRunning(false);
    setActivePage((prev) => (prev === 'deep_learning' ? 'training' : 'deep_learning'));
  }, []);

  const handleOpenFinancePage = useCallback(() => {
    setIsRunning(false);
    if (activePage === 'finance_alpha') {
      setActivePage(financeOrigin);
      return;
    }
    const nextMethod: FinanceMethod = activePage === 'deep_learning' ? 'dl' : 'rl';
    setFinanceOrigin(activePage);
    setFinanceMethod(nextMethod);
    setActivePage('finance_alpha');
  }, [activePage, financeOrigin]);

  return (
    <div id="top" className="min-h-screen bg-slate-50 text-slate-900 transition-colors dark:bg-slate-950 dark:text-slate-100">
      <main className="mx-auto w-full max-w-[1920px] space-y-2.5 px-2.5 py-2.5 sm:px-4 sm:py-3 lg:px-5">
        {/* Workspace Header */}
        <section
          aria-label="頁面切換"
          className="flex flex-wrap items-center gap-2"
        >
          <button
            type="button"
            data-testid="page-switch-btn"
            onClick={handleTogglePage}
            aria-label={activePage === 'deep_learning' ? '返回強化學習訓練與分析' : '前往深度學習教學'}
            className={`inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 font-display text-sm sm:text-base font-bold tracking-tight shadow-xs focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activePage === 'deep_learning'
                ? 'border-sky-500 bg-sky-50 text-sky-800 dark:border-sky-600 dark:bg-sky-950/60 dark:text-sky-200'
                : 'border-slate-200 bg-white text-slate-800 hover:border-sky-300 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:border-sky-700 dark:hover:bg-slate-800'
            }`}
          >
            <span>{activePage === 'deep_learning' ? '返回強化學習訓練' : '深度學習教學'}</span>
            <ArrowLeftRight className="h-4 w-4 text-sky-600 dark:text-sky-400" />
          </button>

          <button
            type="button"
            data-testid="finance-page-btn"
            onClick={handleOpenFinancePage}
            aria-label="實際應用：金融因子挖掘"
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-display text-sm sm:text-base font-semibold tracking-tight shadow-xs focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activePage === 'finance_alpha'
                ? 'border-sky-500 bg-sky-50 text-sky-800 dark:border-sky-600 dark:bg-sky-950/60 dark:text-sky-200'
                : 'border-slate-200 bg-white text-slate-800 hover:border-sky-300 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:border-sky-700 dark:hover:bg-slate-800'
            }`}
          >
            <TrendingUp className="h-4 w-4 text-sky-600 dark:text-sky-400" />
            <span>
              {activePage === 'deep_learning'
                ? '實際應用：DL 金融因子挖掘'
                : '實際應用：金融因子挖掘'}
            </span>
          </button>
        </section>

        {activePage === 'training' ? (
          <div className="space-y-2.5 lg:space-y-3">
            {/* Primary Trio Row: Simulator, Model Weights, and Code Sync side-by-side */}
            <div className="grid grid-cols-1 items-stretch gap-2.5 lg:grid-cols-12 lg:gap-3">
              <div className="min-w-0 flex lg:col-span-4">
                <SimulatorStage
                  sim={sim}
                  isRunning={isRunning}
                  speed={speed}
                  showHeatmap={showHeatmap}
                  showPolicy={showPolicy}
                  onToggleRun={() => setIsRunning((r) => !r)}
                  onStep={handleStep}
                  onBurstEpisodes={handleBurstEpisodes}
                  onReset={handleReset}
                  onSpeedChange={setSpeed}
                  onModeChange={handleModeChange}
                  onToggleHeatmap={() => setShowHeatmap((v) => !v)}
                  onTogglePolicy={() => setShowPolicy((v) => !v)}
                  onEditGridCell={handleEditGridCell}
                  onRandomizeMaze={handleRandomizeMaze}
                  onApplyCartPoleForce={handleApplyCartPoleForce}
                />
              </div>

              <div className="min-w-0 flex lg:col-span-4">
                <ModelWeightsVisualizer sim={sim} />
              </div>

              <div className="min-w-0 flex lg:col-span-4">
                <CodeSyncPanel
                  algorithm={algorithm}
                  envId={envId}
                  params={params}
                  activePhase={activePhase}
                  lastTrace={sim.lastTrace}
                  onSelectPhase={(phase) => setActivePhase(phase)}
                />
              </div>
            </div>

            {/* Secondary Row: Parameters + 3 Training Charts */}
            <div className="grid grid-cols-1 items-stretch gap-2.5 lg:grid-cols-12 lg:gap-3">
              <div className="min-w-0 flex lg:col-span-4">
                <ParameterDeck
                  envId={envId}
                  algorithm={algorithm}
                  params={params}
                  onEnvChange={handleEnvChange}
                  onAlgorithmChange={handleAlgorithmChange}
                  onParamChange={handleParamChange}
                  onRestoreDefaults={handleRestoreDefaults}
                />
              </div>

              <div className="min-w-0 flex lg:col-span-8">
                <MetricsCharts history={sim.history} envId={envId} />
              </div>
            </div>

            <ConceptsSection onLoadPreset={handleLoadPreset} />
          </div>
        ) : activePage === 'finance_alpha' ? (
          <FinanceFactorPage method={financeMethod} />
        ) : (
          <DeepLearningPage />
        )}
      </main>

      <footer className="mt-4 border-t border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="mx-auto flex w-full max-w-[1920px] flex-wrap items-center justify-between gap-3 pl-3 pr-16 py-2.5 text-xs text-slate-500 dark:text-slate-400 sm:pl-4 lg:pl-5">
          <span>強化學習實驗室</span>
          <button
            type="button"
            onClick={() => setIsExportOpen(true)}
            className="font-medium text-sky-700 hover:underline underline-offset-4 dark:text-sky-400 cursor-pointer"
          >
            匯出程式與部署
          </button>
        </div>
      </footer>

      <button
        type="button"
        data-testid="theme-toggle-btn"
        onClick={() => setIsDark((prev) => !prev)}
        aria-label={isDark ? '切換淺色模式' : '切換深色模式'}
        title={isDark ? '切換淺色模式' : '切換深色模式'}
        className="fixed bottom-4 right-4 z-40 flex h-10 w-10 items-center justify-center rounded-full border border-slate-200 bg-white text-slate-700 shadow-lg hover:bg-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 dark:border-slate-700 dark:bg-slate-800 dark:text-amber-300 dark:hover:bg-slate-700 transition-colors cursor-pointer"
      >
        {isDark ? <Sun className="h-5 w-5" /> : <Moon className="h-5 w-5" />}
      </button>

      <ExportDeployModal
        isOpen={isExportOpen}
        onClose={() => setIsExportOpen(false)}
        sim={sim}
        params={params}
      />
    </div>
  );
}

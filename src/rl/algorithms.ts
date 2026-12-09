import {
  CARTPOLE_ACTION_NAMES,
  GRID_ACTION_NAMES,
  cartPoleStateToKey,
  cloneGridConfig,
  createClassicMazeConfig,
  createCliffWalkingConfig,
  createInitialCartPoleState,
  gridPosToKey,
  stepCartPoleEnvironment,
  stepGridEnvironment,
} from './environments';
import {
  AlgorithmId,
  CartPoleAction,
  CodeLineDescriptor,
  EnvironmentId,
  EpisodeMetric,
  GridAction,
  HyperParameters,
  SimulationState,
  StepTrace,
} from './types';

export const DEFAULT_HYPERPARAMETERS: Record<EnvironmentId, HyperParameters> = {
  classic_maze: {
    alpha: 0.25,
    gamma: 0.95,
    epsilon: 0.9,
    initialEpsilon: 0.9,
    epsilonMin: 0.05,
    epsilonDecay: 0.985,
    stepPenalty: -0.2,
    maxStepsPerEpisode: 80,
  },
  cliff_walking: {
    alpha: 0.35,
    gamma: 0.95,
    epsilon: 0.3,
    initialEpsilon: 0.3,
    epsilonMin: 0.02,
    epsilonDecay: 0.99,
    stepPenalty: -1.0,
    maxStepsPerEpisode: 120,
  },
  cartpole: {
    alpha: 0.25,
    gamma: 0.98,
    epsilon: 0.95,
    initialEpsilon: 0.95,
    epsilonMin: 0.03,
    epsilonDecay: 0.988,
    stepPenalty: 0,
    maxStepsPerEpisode: 200,
  },
};

export function getActionCount(envId: EnvironmentId): number {
  return envId === 'cartpole' ? 2 : 4;
}

export function getActionLabel(envId: EnvironmentId, action: number): string {
  if (envId === 'cartpole') {
    return CARTPOLE_ACTION_NAMES[action as CartPoleAction] ?? `Action ${action}`;
  }
  return GRID_ACTION_NAMES[action as GridAction] ?? `Action ${action}`;
}

export function getQValues(
  qTable: Record<string, number[]>,
  stateKey: string,
  actionCount: number
): number[] {
  const existing = qTable[stateKey];
  if (existing && existing.length === actionCount) {
    return existing;
  }
  return Array.from({ length: actionCount }, () => 0);
}

export function argMaxWithTieBreak(values: number[], rng: () => number = Math.random): number {
  let maxVal = -Infinity;
  const bestIndices: number[] = [];
  for (let i = 0; i < values.length; i++) {
    if (values[i] > maxVal + 1e-9) {
      maxVal = values[i];
      bestIndices.length = 0;
      bestIndices.push(i);
    } else if (Math.abs(values[i] - maxVal) <= 1e-9) {
      bestIndices.push(i);
    }
  }
  if (bestIndices.length === 0) return 0;
  return bestIndices[Math.floor(rng() * bestIndices.length)];
}

export function chooseEpsilonGreedyAction(
  qValues: number[],
  epsilon: number,
  rng: () => number = Math.random
): { action: number; isExploration: boolean } {
  if (rng() < epsilon) {
    return {
      action: Math.floor(rng() * qValues.length),
      isExploration: true,
    };
  }
  return {
    action: argMaxWithTieBreak(qValues, rng),
    isExploration: false,
  };
}

export function computeExpectedQ(qValues: number[], epsilon: number): number {
  const n = qValues.length;
  if (n === 0) return 0;
  let maxVal = -Infinity;
  let maxCount = 0;
  for (const v of qValues) {
    if (v > maxVal + 1e-9) {
      maxVal = v;
      maxCount = 1;
    } else if (Math.abs(v - maxVal) <= 1e-9) {
      maxCount++;
    }
  }
  const exploreProb = epsilon / n;
  const exploitBonus = (1 - epsilon) / maxCount;

  let expected = 0;
  for (const v of qValues) {
    const isBest = Math.abs(v - maxVal) <= 1e-9;
    const prob = exploreProb + (isBest ? exploitBonus : 0);
    expected += prob * v;
  }
  return expected;
}

export function computeActionProbabilities(weights: number[]): number[] {
  if (weights.length === 0) return [];
  const maxW = Math.max(...weights);
  const exps = weights.map((w) => Math.exp(Math.max(-20, Math.min(20, w - maxW))));
  const sum = exps.reduce((a, b) => a + b, 0);
  if (sum <= 0 || !Number.isFinite(sum)) {
    return weights.map(() => 1 / weights.length);
  }
  return exps.map((e) => e / sum);
}

export function createInitialSimulationState(
  envId: EnvironmentId,
  algorithm: AlgorithmId,
  params: HyperParameters,
  rng: () => number = Math.random
): SimulationState {
  const gridConfig =
    envId === 'cliff_walking' ? createCliffWalkingConfig() : createClassicMazeConfig();

  return {
    envId,
    algorithm,
    mode: 'train',
    episode: 1,
    stepInEpisode: 0,
    episodeReward: 0,
    episodeTdErrorSum: 0,
    episodeStepCount: 0,
    gridConfig,
    agentPos: { ...gridConfig.start },
    collectedBonuses: [],
    trail: [{ ...gridConfig.start }],
    cartPole: createInitialCartPoleState(rng),
    qTable: {},
    pendingAction: null,
    currentEpsilon: params.initialEpsilon,
    history: [],
    lastTrace: null,
  };
}

export function resetEpisodeState(
  state: SimulationState,
  rng: () => number = Math.random
): SimulationState {
  return {
    ...state,
    stepInEpisode: 0,
    episodeReward: 0,
    episodeTdErrorSum: 0,
    episodeStepCount: 0,
    agentPos: { ...state.gridConfig.start },
    collectedBonuses: [],
    trail: [{ ...state.gridConfig.start }],
    cartPole: createInitialCartPoleState(rng),
    pendingAction: null,
  };
}

export function stepSimulation(
  prevState: SimulationState,
  params: HyperParameters,
  rng: () => number = Math.random
): SimulationState {
  const actionCount = getActionCount(prevState.envId);
  const isEval = prevState.mode === 'eval';
  const effectiveEpsilon = isEval ? 0 : prevState.currentEpsilon;

  const stateKey =
    prevState.envId === 'cartpole'
      ? cartPoleStateToKey(prevState.cartPole)
      : gridPosToKey(prevState.agentPos);

  const currentQValues = getQValues(prevState.qTable, stateKey, actionCount);

  // 1. Choose action (SARSA reuses pendingAction from previous step if available)
  let action: number;
  let isExploration = false;
  if (
    prevState.algorithm === 'sarsa' &&
    !isEval &&
    prevState.pendingAction !== null
  ) {
    action = prevState.pendingAction;
  } else {
    const choice = chooseEpsilonGreedyAction(currentQValues, effectiveEpsilon, rng);
    action = choice.action;
    isExploration = choice.isExploration;
  }

  // 2. Step environment
  let nextStateKey = stateKey;
  let reward = 0;
  let done = false;
  let success = false;
  let nextAgentPos = prevState.agentPos;
  let nextCollectedBonuses = prevState.collectedBonuses;
  let nextCartPole = prevState.cartPole;
  let nextTrail = prevState.trail;

  if (prevState.envId === 'cartpole') {
    const res = stepCartPoleEnvironment(prevState.cartPole, action as CartPoleAction);
    nextCartPole = res.nextState;
    reward = res.reward;
    done = res.done;
    nextStateKey = cartPoleStateToKey(nextCartPole);
  } else {
    const res = stepGridEnvironment(
      prevState.gridConfig,
      prevState.agentPos,
      action as GridAction,
      prevState.collectedBonuses,
      params.stepPenalty
    );
    nextAgentPos = res.nextPos;
    nextCollectedBonuses = res.nextCollectedBonuses;
    reward = res.reward;
    done = res.done;
    success = res.success;
    nextStateKey = gridPosToKey(nextAgentPos);
    nextTrail = [...prevState.trail.slice(-24), { ...nextAgentPos }];
  }

  const nextStepCount = prevState.episodeStepCount + 1;
  const hitMaxSteps = nextStepCount >= params.maxStepsPerEpisode;
  const episodeEnded = done || hitMaxSteps;

  if (prevState.envId === 'cartpole' && hitMaxSteps && !done) {
    success = true;
  }

  // 3. Compute TD Target & Update Q-Table (only in train mode)
  const oldQ = currentQValues[action];
  const nextQValues = getQValues(prevState.qTable, nextStateKey, actionCount);

  let nextAction: number | null = null;
  let nextValue = 0;

  if (!done) {
    if (prevState.algorithm === 'qlearning') {
      nextValue = Math.max(...nextQValues);
    } else if (prevState.algorithm === 'sarsa') {
      const nextChoice = chooseEpsilonGreedyAction(nextQValues, effectiveEpsilon, rng);
      nextAction = nextChoice.action;
      nextValue = nextQValues[nextAction];
    } else {
      nextValue = computeExpectedQ(nextQValues, effectiveEpsilon);
    }
  }

  const tdTarget = done ? reward : reward + params.gamma * nextValue;
  const tdError = tdTarget - oldQ;
  const newQ = isEval ? oldQ : oldQ + params.alpha * tdError;

  const beforeWeights = [...currentQValues];
  let afterWeights = [...currentQValues];
  let nextQTable = prevState.qTable;
  if (!isEval) {
    const updatedRow = [...currentQValues];
    updatedRow[action] = newQ;
    afterWeights = updatedRow;
    nextQTable = {
      ...prevState.qTable,
      [stateKey]: updatedRow,
    };
  }

  const nextEpisodeReward = prevState.episodeReward + reward;
  const nextEpisodeTdErrorSum = prevState.episodeTdErrorSum + Math.abs(tdError);

  const trace: StepTrace = {
    episode: prevState.episode,
    stepInEpisode: nextStepCount,
    phase: episodeEnded ? 'decay' : 'q_update',
    stateKey,
    nextStateKey,
    action,
    actionLabel: getActionLabel(prevState.envId, action),
    nextAction,
    reward,
    done,
    isExploration,
    oldQ,
    nextValue,
    tdTarget,
    tdError,
    newQ,
    deltaWeight: newQ - oldQ,
    beforeWeights,
    afterWeights,
    epsilonUsed: effectiveEpsilon,
    alphaUsed: params.alpha,
    gammaUsed: params.gamma,
    formulaNote: `${oldQ.toFixed(2)} + ${params.alpha.toFixed(2)} × (${reward.toFixed(2)} + ${params.gamma.toFixed(2)} × ${nextValue.toFixed(2)} − ${oldQ.toFixed(2)})`,
  };

  if (!episodeEnded) {
    return {
      ...prevState,
      stepInEpisode: nextStepCount,
      episodeReward: nextEpisodeReward,
      episodeTdErrorSum: nextEpisodeTdErrorSum,
      episodeStepCount: nextStepCount,
      agentPos: nextAgentPos,
      collectedBonuses: nextCollectedBonuses,
      trail: nextTrail,
      cartPole: nextCartPole,
      qTable: nextQTable,
      pendingAction: prevState.algorithm === 'sarsa' && !isEval ? nextAction : null,
      lastTrace: trace,
    };
  }

  // Episode finished -> record metric, decay epsilon, reset environment for next episode
  const windowSize = 19;
  const recentRewards = prevState.history
    .slice(-windowSize)
    .map((m) => m.totalReward);
  recentRewards.push(nextEpisodeReward);
  const movingAvgReward =
    recentRewards.reduce((acc, v) => acc + v, 0) / recentRewards.length;

  const metric: EpisodeMetric = {
    episode: prevState.episode,
    totalReward: Number(nextEpisodeReward.toFixed(2)),
    movingAvgReward: Number(movingAvgReward.toFixed(2)),
    steps: nextStepCount,
    epsilon: Number(effectiveEpsilon.toFixed(4)),
    avgTdError: Number((nextEpisodeTdErrorSum / nextStepCount).toFixed(4)),
    success,
  };

  const nextEpsilon = isEval
    ? prevState.currentEpsilon
    : Math.max(params.epsilonMin, prevState.currentEpsilon * params.epsilonDecay);

  const nextHistory = [...prevState.history.slice(-299), metric];

  return {
    ...prevState,
    episode: prevState.episode + 1,
    stepInEpisode: 0,
    episodeReward: 0,
    episodeTdErrorSum: 0,
    episodeStepCount: 0,
    agentPos: { ...prevState.gridConfig.start },
    collectedBonuses: [],
    trail: [{ ...prevState.gridConfig.start }],
    cartPole: createInitialCartPoleState(rng),
    qTable: nextQTable,
    pendingAction: null,
    currentEpsilon: nextEpsilon,
    history: nextHistory,
    lastTrace: trace,
  };
}

export function runFastSteps(
  startState: SimulationState,
  params: HyperParameters,
  stepsToRun: number,
  rng: () => number = Math.random
): SimulationState {
  // Mutate local copies during batch loop for 60fps high-speed performance
  const actionCount = getActionCount(startState.envId);
  const isEval = startState.mode === 'eval';
  const qTable: Record<string, number[]> = {};
  for (const key of Object.keys(startState.qTable)) {
    qTable[key] = [...startState.qTable[key]];
  }

  let episode = startState.episode;
  let stepInEpisode = startState.stepInEpisode;
  let episodeReward = startState.episodeReward;
  let episodeTdErrorSum = startState.episodeTdErrorSum;
  let episodeStepCount = startState.episodeStepCount;
  let agentPos = { ...startState.agentPos };
  let collectedBonuses = [...startState.collectedBonuses];
  let trail = [...startState.trail];
  let cartPole = { ...startState.cartPole };
  let pendingAction = startState.pendingAction;
  let currentEpsilon = startState.currentEpsilon;
  const history = [...startState.history];
  let lastTrace = startState.lastTrace;

  for (let s = 0; s < stepsToRun; s++) {
    const effectiveEpsilon = isEval ? 0 : currentEpsilon;
    const stateKey =
      startState.envId === 'cartpole'
        ? cartPoleStateToKey(cartPole)
        : gridPosToKey(agentPos);

    if (!qTable[stateKey]) {
      qTable[stateKey] = Array.from({ length: actionCount }, () => 0);
    }
    const currentQValues = qTable[stateKey];

    let action: number;
    let isExploration = false;
    if (startState.algorithm === 'sarsa' && !isEval && pendingAction !== null) {
      action = pendingAction;
    } else {
      const choice = chooseEpsilonGreedyAction(currentQValues, effectiveEpsilon, rng);
      action = choice.action;
      isExploration = choice.isExploration;
    }

    let nextStateKey = stateKey;
    let reward = 0;
    let done = false;
    let success = false;

    if (startState.envId === 'cartpole') {
      const res = stepCartPoleEnvironment(cartPole, action as CartPoleAction);
      cartPole = res.nextState;
      reward = res.reward;
      done = res.done;
      nextStateKey = cartPoleStateToKey(cartPole);
    } else {
      const res = stepGridEnvironment(
        startState.gridConfig,
        agentPos,
        action as GridAction,
        collectedBonuses,
        params.stepPenalty
      );
      agentPos = res.nextPos;
      collectedBonuses = res.nextCollectedBonuses;
      reward = res.reward;
      done = res.done;
      success = res.success;
      nextStateKey = gridPosToKey(agentPos);
      trail = [...trail.slice(-24), { ...agentPos }];
    }

    const nextStepCount = episodeStepCount + 1;
    const hitMaxSteps = nextStepCount >= params.maxStepsPerEpisode;
    const episodeEnded = done || hitMaxSteps;
    if (startState.envId === 'cartpole' && hitMaxSteps && !done) {
      success = true;
    }

    if (!qTable[nextStateKey]) {
      qTable[nextStateKey] = Array.from({ length: actionCount }, () => 0);
    }
    const nextQValues = qTable[nextStateKey];
    const oldQ = currentQValues[action];

    let nextAction: number | null = null;
    let nextValue = 0;
    if (!done) {
      if (startState.algorithm === 'qlearning') {
        nextValue = Math.max(...nextQValues);
      } else if (startState.algorithm === 'sarsa') {
        const nextChoice = chooseEpsilonGreedyAction(nextQValues, effectiveEpsilon, rng);
        nextAction = nextChoice.action;
        nextValue = nextQValues[nextAction];
      } else {
        nextValue = computeExpectedQ(nextQValues, effectiveEpsilon);
      }
    }

    const tdTarget = done ? reward : reward + params.gamma * nextValue;
    const tdError = tdTarget - oldQ;
    const newQ = isEval ? oldQ : oldQ + params.alpha * tdError;
    const beforeWeights = s === stepsToRun - 1 ? [...currentQValues] : [];
    if (!isEval) {
      currentQValues[action] = newQ;
    }

    episodeReward += reward;
    episodeTdErrorSum += Math.abs(tdError);
    episodeStepCount = nextStepCount;
    stepInEpisode = nextStepCount;

    if (s === stepsToRun - 1) {
      lastTrace = {
        episode,
        stepInEpisode: nextStepCount,
        phase: episodeEnded ? 'decay' : 'q_update',
        stateKey,
        nextStateKey,
        action,
        actionLabel: getActionLabel(startState.envId, action),
        nextAction,
        reward,
        done,
        isExploration,
        oldQ,
        nextValue,
        tdTarget,
        tdError,
        newQ,
        deltaWeight: newQ - oldQ,
        beforeWeights,
        afterWeights: [...currentQValues],
        epsilonUsed: effectiveEpsilon,
        alphaUsed: params.alpha,
        gammaUsed: params.gamma,
        formulaNote: `${oldQ.toFixed(2)} + ${params.alpha.toFixed(2)} × (${reward.toFixed(2)} + ${params.gamma.toFixed(2)} × ${nextValue.toFixed(2)} − ${oldQ.toFixed(2)})`,
      };
    }

    if (episodeEnded) {
      const windowSize = 19;
      const recentRewards = history.slice(-windowSize).map((m) => m.totalReward);
      recentRewards.push(episodeReward);
      const movingAvgReward =
        recentRewards.reduce((acc, v) => acc + v, 0) / recentRewards.length;

      history.push({
        episode,
        totalReward: Number(episodeReward.toFixed(2)),
        movingAvgReward: Number(movingAvgReward.toFixed(2)),
        steps: nextStepCount,
        epsilon: Number(effectiveEpsilon.toFixed(4)),
        avgTdError: Number((episodeTdErrorSum / nextStepCount).toFixed(4)),
        success,
      });
      if (history.length > 300) {
        history.shift();
      }

      if (!isEval) {
        currentEpsilon = Math.max(
          params.epsilonMin,
          currentEpsilon * params.epsilonDecay
        );
      }
      episode += 1;
      stepInEpisode = 0;
      episodeReward = 0;
      episodeTdErrorSum = 0;
      episodeStepCount = 0;
      agentPos = { ...startState.gridConfig.start };
      collectedBonuses = [];
      trail = [{ ...startState.gridConfig.start }];
      cartPole = createInitialCartPoleState(rng);
      pendingAction = null;
    } else {
      pendingAction = startState.algorithm === 'sarsa' && !isEval ? nextAction : null;
    }
  }

  return {
    ...startState,
    gridConfig: cloneGridConfig(startState.gridConfig),
    episode,
    stepInEpisode,
    episodeReward,
    episodeTdErrorSum,
    episodeStepCount,
    agentPos,
    collectedBonuses,
    trail,
    cartPole,
    qTable,
    pendingAction,
    currentEpsilon,
    history,
    lastTrace,
  };
}

export function getCodeLinesForAlgorithm(
  algorithm: AlgorithmId,
  envId: EnvironmentId,
  params: HyperParameters
): CodeLineDescriptor[] {
  const envName =
    envId === 'cartpole'
      ? 'CartPole-v1'
      : envId === 'cliff_walking'
      ? 'CliffWalking-v0'
      : 'GridWorld-v0';

  const lines: Omit<CodeLineDescriptor, 'lineNumber'>[] = [
    {
      id: 'hyper_alpha',
      code: `alpha, gamma = ${params.alpha.toFixed(2)}, ${params.gamma.toFixed(2)}  # 學習率與折扣因子`,
      phase: null,
      explanation: '設定每次 Bellman 更新的步長 (α) 與未來獎勵權重 (γ)。',
    },
    {
      id: 'hyper_eps',
      code: `epsilon, eps_decay = ${params.initialEpsilon.toFixed(2)}, ${params.epsilonDecay.toFixed(3)}`,
      phase: null,
      explanation: '設定初始探索率 ε 與每回合後的衰減係數。',
    },
    {
      id: 'loop_ep',
      code: `for episode in range(num_episodes):`,
      phase: 'init',
      explanation: `開始新的訓練回合（環境：${envName}）。`,
    },
    {
      id: 'reset_env',
      code: `  state = env.reset()`,
      phase: 'init',
      explanation: '將代理人重設回起點狀態，並清空回合累積獎勵。',
    },
  ];

  if (algorithm === 'sarsa') {
    lines.push({
      id: 'sarsa_init_action',
      code: `  action = epsilon_greedy(Q[state], epsilon)`,
      phase: 'select_action',
      explanation: 'SARSA 在回合開始先依當前 ε-Greedy 策略選出第一個動作 a。',
    });
  }

  lines.push({
    id: 'while_done',
    code: `  while not done:`,
    phase: null,
    explanation: '持續與環境互動直到抵達終點、觸發失敗或達到步數上限。',
  });

  if (algorithm !== 'sarsa') {
    lines.push({
      id: 'select_action',
      code: `    action = epsilon_greedy(Q[state], epsilon)`,
      phase: 'select_action',
      explanation: '以機率 ε 隨機探索新路線，或以機率 1-ε 選擇目前 Q 值最高的最佳動作。',
    });
  }

  lines.push({
    id: 'env_step',
    code: `    next_state, reward, done = env.step(action)`,
    phase: 'env_step',
    explanation: '執行動作並從環境獲得下一個狀態 s′、即時獎勵 r 與結束訊號。',
  });

  if (algorithm === 'qlearning') {
    lines.push({
      id: 'td_target_q',
      code: `    td_target = reward + gamma * np.max(Q[next_state]) * (1 - done)`,
      phase: 'td_target',
      explanation: 'Off-Policy 核心：假設下一步採取最優動作 max Q(s′, a′) 計算目標價值。',
    });
  } else if (algorithm === 'sarsa') {
    lines.push({
      id: 'sarsa_next_act',
      code: `    next_action = epsilon_greedy(Q[next_state], epsilon)`,
      phase: 'select_action',
      explanation: 'On-Policy 核心：實際用相同 ε-Greedy 策略選出下一步動作 a′。',
    });
    lines.push({
      id: 'td_target_sarsa',
      code: `    td_target = reward + gamma * Q[next_state][next_action] * (1 - done)`,
      phase: 'td_target',
      explanation: '使用實際將執行的 Q(s′, a′) 計算目標，因此會避開探索時易墜落的懸崖邊緣。',
    });
  } else {
    lines.push({
      id: 'expected_val',
      code: `    exp_q = expected_policy_value(Q[next_state], epsilon)`,
      phase: 'td_target',
      explanation: '計算 ε-Greedy 策略下所有動作的期望價值 Σ π(a′|s′) Q(s′, a′)。',
    });
    lines.push({
      id: 'td_target_exp',
      code: `    td_target = reward + gamma * exp_q * (1 - done)`,
      phase: 'td_target',
      explanation: '結合期望價值大幅降低 SARSA 的隨機採樣變異數。',
    });
  }

  lines.push({
    id: 'td_error',
    code: `    td_error = td_target - Q[state][action]`,
    phase: 'q_update',
    explanation: '計算時序差分誤差 (TD Error δ)：目標期望與目前估計值的落差。',
  });

  lines.push({
    id: 'q_update',
    code: `    Q[state][action] += alpha * td_error`,
    phase: 'q_update',
    explanation: '依學習率 α 更新 Q(s, a)，讓估計值逐步朝真實回報收斂。',
  });

  if (algorithm === 'sarsa') {
    lines.push({
      id: 'sarsa_advance',
      code: `    state, action = next_state, next_action`,
      phase: 'env_step',
      explanation: '同步推進狀態與已選定的下一步動作 a′。',
    });
  } else {
    lines.push({
      id: 'advance_state',
      code: `    state = next_state`,
      phase: 'env_step',
      explanation: '推進至新狀態 s′ 準備下一輪決策。',
    });
  }

  lines.push({
    id: 'decay_eps',
    code: `  epsilon = max(${params.epsilonMin.toFixed(2)}, epsilon * eps_decay)`,
    phase: 'decay',
    explanation: '回合結束後衰減探索率 ε，讓模型後期專注利用已學到的最優策略。',
  });

  return lines.map((item, idx) => ({
    ...item,
    lineNumber: idx + 1,
  }));
}

export function generateStandalonePythonScript(
  algorithm: AlgorithmId,
  envId: EnvironmentId,
  params: HyperParameters
): string {
  const codeLines = getCodeLinesForAlgorithm(algorithm, envId, params)
    .map((l) => l.code)
    .join('\n');

  return `import numpy as np

# RL Studio 匯出訓練腳本 (${algorithm.toUpperCase()} / ${envId})
def epsilon_greedy(q_row, epsilon):
    if np.random.random() < epsilon:
        return np.random.randint(len(q_row))
    return int(np.argmax(q_row))

def expected_policy_value(q_row, epsilon):
    n = len(q_row)
    best_idx = int(np.argmax(q_row))
    probs = np.full(n, epsilon / n)
    probs[best_idx] += 1.0 - epsilon
    return float(np.dot(probs, q_row))

# 根據目前實驗室參數產生的核心訓練迴圈：
num_episodes = 500
${codeLines}
`;
}

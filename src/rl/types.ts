export type EnvironmentId = 'classic_maze' | 'cliff_walking' | 'cartpole';

export type AlgorithmId = 'qlearning' | 'sarsa' | 'expected_sarsa';

export type CellType = 'empty' | 'wall' | 'start' | 'goal' | 'hazard' | 'bonus';

export type GridAction = 0 | 1 | 2 | 3; // 0: Up, 1: Right, 2: Down, 3: Left
export type CartPoleAction = 0 | 1; // 0: Push Left, 1: Push Right

export type CodePhase =
  | 'init'
  | 'select_action'
  | 'env_step'
  | 'td_target'
  | 'q_update'
  | 'decay';

export interface HyperParameters {
  alpha: number; // Learning rate (0.01 - 1.0)
  gamma: number; // Discount factor (0.1 - 0.99)
  epsilon: number; // Current exploration rate (0.0 - 1.0)
  initialEpsilon: number; // Starting epsilon on reset
  epsilonMin: number; // Minimum epsilon floor
  epsilonDecay: number; // Multiplicative decay per episode
  stepPenalty: number; // Reward per regular step in GridWorld
  maxStepsPerEpisode: number;
}

export interface GridCoordinate {
  row: number;
  col: number;
}

export interface GridEnvironmentConfig {
  id: 'classic_maze' | 'cliff_walking';
  name: string;
  subtitle: string;
  rows: number;
  cols: number;
  cells: CellType[][];
  start: GridCoordinate;
  goal: GridCoordinate;
  goalReward: number;
  hazardReward: number;
  bonusReward: number;
  hazardResetsToStart: boolean;
}

export interface CartPoleState {
  x: number; // Cart position (-2.4 to 2.4)
  xDot: number; // Cart velocity
  theta: number; // Pole angle in radians (failure at +-12 deg)
  thetaDot: number; // Pole angular velocity
  externalForce: number; // Optional user disturbance applied for next step
}

export interface StepTrace {
  episode: number;
  stepInEpisode: number;
  phase: CodePhase;
  stateKey: string;
  nextStateKey: string;
  action: number;
  actionLabel: string;
  nextAction: number | null;
  reward: number;
  done: boolean;
  isExploration: boolean;
  oldQ: number;
  nextValue: number;
  tdTarget: number;
  tdError: number;
  newQ: number;
  deltaWeight: number;
  beforeWeights: number[];
  afterWeights: number[];
  epsilonUsed: number;
  alphaUsed: number;
  gammaUsed: number;
  formulaNote: string;
}

export interface EpisodeMetric {
  episode: number;
  totalReward: number;
  movingAvgReward: number;
  steps: number;
  epsilon: number;
  avgTdError: number;
  success: boolean;
}

export interface SimulationState {
  envId: EnvironmentId;
  algorithm: AlgorithmId;
  mode: 'train' | 'eval';
  episode: number;
  stepInEpisode: number;
  episodeReward: number;
  episodeTdErrorSum: number;
  episodeStepCount: number;
  // Grid state
  gridConfig: GridEnvironmentConfig;
  agentPos: GridCoordinate;
  collectedBonuses: string[];
  trail: GridCoordinate[];
  // CartPole state
  cartPole: CartPoleState;
  // Shared Q-table: stateKey -> array of Q-values for each action
  qTable: Record<string, number[]>;
  // For SARSA on-policy next action carryover
  pendingAction: number | null;
  // Current epsilon
  currentEpsilon: number;
  // History & last trace
  history: EpisodeMetric[];
  lastTrace: StepTrace | null;
}

export interface CodeLineDescriptor {
  id: string;
  lineNumber: number;
  code: string;
  phase: CodePhase | null;
  explanation: string;
}

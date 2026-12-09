import {
  CartPoleAction,
  CartPoleState,
  CellType,
  GridAction,
  GridCoordinate,
  GridEnvironmentConfig,
} from './types';

export const GRID_ACTION_NAMES: Record<GridAction, string> = {
  0: '向上 (Up)',
  1: '向右 (Right)',
  2: '向下 (Down)',
  3: '向左 (Left)',
};

export const GRID_ACTION_ARROWS: Record<GridAction, string> = {
  0: '↑',
  1: '→',
  2: '↓',
  3: '←',
};

export const CARTPOLE_ACTION_NAMES: Record<CartPoleAction, string> = {
  0: '向左推力 (-10N)',
  1: '向右推力 (+10N)',
};

export function createClassicMazeConfig(): GridEnvironmentConfig {
  const rows = 6;
  const cols = 6;
  const cells: CellType[][] = Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => 'empty' as CellType)
  );

  // Walls creating an intuitive maze with two routes
  const walls: [number, number][] = [
    [0, 2],
    [1, 2],
    [2, 2],
    [4, 1],
    [4, 2],
    [4, 3],
    [1, 4],
    [2, 4],
  ];
  for (const [r, c] of walls) {
    cells[r][c] = 'wall';
  }

  // Hazard traps
  cells[3][2] = 'hazard';
  cells[2][5] = 'hazard';

  // Bonus coins
  cells[0][4] = 'bonus';
  cells[5][1] = 'bonus';

  cells[0][0] = 'start';
  cells[5][5] = 'goal';

  return {
    id: 'classic_maze',
    name: '經典迷宮尋路',
    subtitle: '6×6 互動網格 · 可點擊繪製牆壁、陷阱與獎勵金幣',
    rows,
    cols,
    cells,
    start: { row: 0, col: 0 },
    goal: { row: 5, col: 5 },
    goalReward: 10,
    hazardReward: -10,
    bonusReward: 3,
    hazardResetsToStart: false,
  };
}

export function createCliffWalkingConfig(): GridEnvironmentConfig {
  const rows = 4;
  const cols = 12;
  const cells: CellType[][] = Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => 'empty' as CellType)
  );

  for (let c = 1; c < cols - 1; c++) {
    cells[rows - 1][c] = 'hazard';
  }

  cells[rows - 1][0] = 'start';
  cells[rows - 1][cols - 1] = 'goal';

  return {
    id: 'cliff_walking',
    name: '懸崖漫步 (Cliff Walking)',
    subtitle: '4×12 經典對照環境 · 比較 Q-Learning 冒險走邊緣與 SARSA 保守繞行',
    rows,
    cols,
    cells,
    start: { row: rows - 1, col: 0 },
    goal: { row: rows - 1, col: cols - 1 },
    goalReward: 20,
    hazardReward: -100,
    bonusReward: 3,
    hazardResetsToStart: true,
  };
}

export function cloneGridConfig(config: GridEnvironmentConfig): GridEnvironmentConfig {
  return {
    ...config,
    start: { ...config.start },
    goal: { ...config.goal },
    cells: config.cells.map((row) => [...row]),
  };
}

export function generateRandomMaze(
  baseConfig: GridEnvironmentConfig,
  rng: () => number = Math.random
): GridEnvironmentConfig {
  const next = cloneGridConfig(baseConfig);
  const { rows, cols, start, goal } = next;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if ((r === start.row && c === start.col) || (r === goal.row && c === goal.col)) {
        continue;
      }
      if (next.id === 'cliff_walking' && r === rows - 1 && c > 0 && c < cols - 1) {
        next.cells[r][c] = 'hazard';
        continue;
      }
      const roll = rng();
      if (roll < 0.22) {
        next.cells[r][c] = 'wall';
      } else if (roll < 0.29) {
        next.cells[r][c] = 'hazard';
      } else if (roll < 0.35) {
        next.cells[r][c] = 'bonus';
      } else {
        next.cells[r][c] = 'empty';
      }
    }
  }

  // Ensure start and goal neighbors aren't completely blocked
  const clearNeighbor = (coord: GridCoordinate) => {
    const dirs = [
      [0, 1],
      [1, 0],
      [0, -1],
      [-1, 0],
    ];
    for (const [dr, dc] of dirs) {
      const nr = coord.row + dr;
      const nc = coord.col + dc;
      if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
        if (next.cells[nr][nc] === 'wall') {
          next.cells[nr][nc] = 'empty';
          break;
        }
      }
    }
  };
  clearNeighbor(start);
  clearNeighbor(goal);

  return next;
}

export function gridPosToKey(pos: GridCoordinate): string {
  return `${pos.row},${pos.col}`;
}

export function stepGridEnvironment(
  config: GridEnvironmentConfig,
  pos: GridCoordinate,
  action: GridAction,
  collectedBonuses: string[],
  stepPenalty: number
): {
  nextPos: GridCoordinate;
  reward: number;
  done: boolean;
  success: boolean;
  hitWall: boolean;
  nextCollectedBonuses: string[];
} {
  const deltas: Record<GridAction, [number, number]> = {
    0: [-1, 0], // Up
    1: [0, 1], // Right
    2: [1, 0], // Down
    3: [0, -1], // Left
  };

  const [dr, dc] = deltas[action];
  const candRow = pos.row + dr;
  const candCol = pos.col + dc;

  const outOfBounds =
    candRow < 0 || candRow >= config.rows || candCol < 0 || candCol >= config.cols;
  const isWall = !outOfBounds && config.cells[candRow][candCol] === 'wall';

  const nextPos: GridCoordinate =
    outOfBounds || isWall ? { ...pos } : { row: candRow, col: candCol };

  const cell = config.cells[nextPos.row][nextPos.col];
  let reward = stepPenalty;
  let done = false;
  let success = false;
  const nextCollectedBonuses = [...collectedBonuses];

  if (outOfBounds || isWall) {
    // Small extra bump feedback so agent prefers valid moves
    reward = stepPenalty - 0.15;
  }

  if (cell === 'goal') {
    reward = config.goalReward;
    done = true;
    success = true;
  } else if (cell === 'hazard') {
    reward = config.hazardReward;
    if (config.hazardResetsToStart) {
      // Classic Cliff Walking: falling off the cliff returns agent to start, episode continues (or terminates if preferred; Sutton & Barto resets to start with -100)
      return {
        nextPos: { ...config.start },
        reward,
        done: false,
        success: false,
        hitWall: false,
        nextCollectedBonuses,
      };
    } else {
      done = true;
      success = false;
    }
  } else if (cell === 'bonus') {
    const key = gridPosToKey(nextPos);
    if (!nextCollectedBonuses.includes(key)) {
      reward += config.bonusReward;
      nextCollectedBonuses.push(key);
    }
  }

  return {
    nextPos,
    reward,
    done,
    success,
    hitWall: outOfBounds || isWall,
    nextCollectedBonuses,
  };
}

// ============================================================================
// CartPole-v1 Physics & State Discretization
// ============================================================================

const GRAVITY = 9.8;
const MASS_CART = 1.0;
const MASS_POLE = 0.1;
const TOTAL_MASS = MASS_CART + MASS_POLE;
const HALF_LENGTH = 0.5;
const POLE_MASS_LENGTH = MASS_POLE * HALF_LENGTH;
const FORCE_MAG = 10.0;
const TAU = 0.02;
export const CARTPOLE_X_THRESHOLD = 2.4;
export const CARTPOLE_THETA_THRESHOLD = (12 * Math.PI) / 180; // ~0.2094 rad (12 deg)

export function createInitialCartPoleState(rng: () => number = Math.random): CartPoleState {
  return {
    x: (rng() - 0.5) * 0.08,
    xDot: (rng() - 0.5) * 0.08,
    theta: (rng() - 0.5) * 0.08,
    thetaDot: (rng() - 0.5) * 0.08,
    externalForce: 0,
  };
}

export function stepCartPoleEnvironment(
  state: CartPoleState,
  action: CartPoleAction
): {
  nextState: CartPoleState;
  reward: number;
  done: boolean;
  success: boolean;
} {
  const baseForce = action === 1 ? FORCE_MAG : -FORCE_MAG;
  const force = baseForce + state.externalForce;
  const cosTheta = Math.cos(state.theta);
  const sinTheta = Math.sin(state.theta);

  const temp =
    (force + POLE_MASS_LENGTH * state.thetaDot * state.thetaDot * sinTheta) / TOTAL_MASS;
  const thetaAcc =
    (GRAVITY * sinTheta - cosTheta * temp) /
    (HALF_LENGTH * (4.0 / 3.0 - (MASS_POLE * cosTheta * cosTheta) / TOTAL_MASS));
  const xAcc = temp - (POLE_MASS_LENGTH * thetaAcc * cosTheta) / TOTAL_MASS;

  const nextX = state.x + TAU * state.xDot;
  const nextXDot = state.xDot + TAU * xAcc;
  const nextTheta = state.theta + TAU * state.thetaDot;
  const nextThetaDot = state.thetaDot + TAU * thetaAcc;

  const done =
    nextX < -CARTPOLE_X_THRESHOLD ||
    nextX > CARTPOLE_X_THRESHOLD ||
    nextTheta < -CARTPOLE_THETA_THRESHOLD ||
    nextTheta > CARTPOLE_THETA_THRESHOLD;

  // Reward +1 for surviving each step, small shaping bonus for staying upright & centered
  const reward = done ? -10 : 1.0 - Math.abs(nextTheta) * 1.5 - Math.abs(nextX) * 0.08;

  return {
    nextState: {
      x: nextX,
      xDot: nextXDot,
      theta: nextTheta,
      thetaDot: nextThetaDot,
      externalForce: 0,
    },
    reward,
    done,
    success: false,
  };
}

function digitize(value: number, bins: number[]): number {
  for (let i = 0; i < bins.length; i++) {
    if (value < bins[i]) return i;
  }
  return bins.length;
}

export function cartPoleStateToKey(state: CartPoleState): string {
  const xBin = digitize(state.x, [-1.2, 1.2]);
  const xDotBin = digitize(state.xDot, [-0.8, 0.8]);
  const thetaBin = digitize(state.theta, [-0.14, -0.06, -0.015, 0.015, 0.06, 0.14]);
  const thetaDotBin = digitize(state.thetaDot, [-0.9, -0.25, 0.25, 0.9]);
  return `${xBin}:${xDotBin}:${thetaBin}:${thetaDotBin}`;
}

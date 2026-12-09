import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_HYPERPARAMETERS,
  computeActionProbabilities,
  computeExpectedQ,
  createInitialSimulationState,
  generateStandalonePythonScript,
  getCodeLinesForAlgorithm,
  runFastSteps,
  stepSimulation,
} from './algorithms';
import {
  CARTPOLE_THETA_THRESHOLD,
  cartPoleStateToKey,
  createClassicMazeConfig,
  createCliffWalkingConfig,
  createInitialCartPoleState,
  stepCartPoleEnvironment,
  stepGridEnvironment,
} from './environments';

function createSeededRng(seed = 42): () => number {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 0xffffffff;
  };
}

test('GridWorld blocks walls and grants goal reward on arrival', () => {
  const config = createClassicMazeConfig();
  // Moving left from (0,0) hits boundary and stays at (0,0)
  const hitBoundary = stepGridEnvironment(config, { row: 0, col: 0 }, 3, [], -0.2);
  assert.deepEqual(hitBoundary.nextPos, { row: 0, col: 0 });
  assert.equal(hitBoundary.hitWall, true);
  assert.equal(hitBoundary.done, false);

  // Moving down from (4,5) reaches goal at (5,5)
  const reachGoal = stepGridEnvironment(config, { row: 4, col: 5 }, 2, [], -0.2);
  assert.deepEqual(reachGoal.nextPos, { row: 5, col: 5 });
  assert.equal(reachGoal.reward, config.goalReward);
  assert.equal(reachGoal.done, true);
  assert.equal(reachGoal.success, true);
});

test('CliffWalking resets agent to start with -100 reward when stepping on cliff', () => {
  const cliff = createCliffWalkingConfig();
  // From (3,0) moving right lands on (3,1) which is a hazard cliff
  const fell = stepGridEnvironment(cliff, { row: 3, col: 0 }, 1, [], -1.0);
  assert.deepEqual(fell.nextPos, cliff.start);
  assert.equal(fell.reward, -100);
  assert.equal(fell.done, false);
});

test('Q-Learning Bellman update computes exact TD target, newQ, and weight transition trace', () => {
  const params = { ...DEFAULT_HYPERPARAMETERS.classic_maze, alpha: 0.5, gamma: 0.9, initialEpsilon: 0 };
  let state = createInitialSimulationState('classic_maze', 'qlearning', params);
  // Pre-seed Q-values: from (0,0), action 1 (Right) goes to (0,1)
  state.qTable['0,0'] = [0, 1.0, 0, 0];
  state.qTable['0,1'] = [0, 4.0, 2.0, 0]; // max is 4.0

  // Deterministic RNG returns 0 -> picks action 1 since index 1 is highest (1.0)
  state = stepSimulation(state, params, () => 0.5);
  assert.ok(state.lastTrace);
  assert.equal(state.lastTrace.action, 1);
  // tdTarget = -0.2 + 0.9 * 4.0 = 3.4
  assert.ok(Math.abs(state.lastTrace.tdTarget - 3.4) < 1e-6);
  // newQ = 1.0 + 0.5 * (3.4 - 1.0) = 2.2
  assert.ok(Math.abs(state.lastTrace.newQ - 2.2) < 1e-6);
  assert.ok(Math.abs(state.lastTrace.deltaWeight - 1.2) < 1e-6);
  assert.deepEqual(state.lastTrace.beforeWeights, [0, 1.0, 0, 0]);
  assert.ok(Math.abs(state.lastTrace.afterWeights[1] - 2.2) < 1e-6);
  assert.ok(Math.abs(state.qTable['0,0'][1] - 2.2) < 1e-6);
});

test('computeActionProbabilities returns valid normalized distribution', () => {
  const probs = computeActionProbabilities([0, 2, 0, 0]);
  const sum = probs.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-9);
  assert.ok(probs[1] > probs[0] && probs[0] === probs[2]);
});

test('Expected SARSA computes exact weighted policy value', () => {
  const qRow = [10, 2, 2, 2];
  // epsilon = 0.2 -> best action prob = 0.8 + 0.2/4 = 0.85; others = 0.05 each
  // expected = 0.85 * 10 + 3 * (0.05 * 2) = 8.5 + 0.3 = 8.8
  const expected = computeExpectedQ(qRow, 0.2);
  assert.ok(Math.abs(expected - 8.8) < 1e-9);
});

test('Q-Learning converges on Classic Maze and improves moving average reward', () => {
  const rng = createSeededRng(12345);
  const params = { ...DEFAULT_HYPERPARAMETERS.classic_maze };
  let state = createInitialSimulationState('classic_maze', 'qlearning', params, rng);

  state = runFastSteps(state, params, 8000, rng);
  assert.ok(state.history.length >= 100, `Expected >= 100 episodes, got ${state.history.length}`);

  const earlyAvg =
    state.history.slice(0, 10).reduce((s, m) => s + m.totalReward, 0) / 10;
  const lateAvg =
    state.history.slice(-15).reduce((s, m) => s + m.totalReward, 0) / 15;

  assert.ok(
    lateAvg > earlyAvg && lateAvg > 2.0,
    `Expected late average reward (${lateAvg.toFixed(2)}) > early (${earlyAvg.toFixed(2)}) and > 2.0`
  );
});

test('CartPole physics terminates when pole angle exceeds 12 degrees', () => {
  const initial = createInitialCartPoleState(() => 0.5);
  const tilted = { ...initial, theta: CARTPOLE_THETA_THRESHOLD + 0.05, thetaDot: 0.5 };
  const res = stepCartPoleEnvironment(tilted, 0);
  assert.equal(res.done, true);
  assert.equal(res.reward, -10);
  const key = cartPoleStateToKey(initial);
  assert.equal(key.split(':').length, 4);
});

test('Code walkthrough and Python generator reflect active algorithm and hyperparameters', () => {
  const params = { ...DEFAULT_HYPERPARAMETERS.cliff_walking, alpha: 0.42, gamma: 0.88 };
  const sarsaLines = getCodeLinesForAlgorithm('sarsa', 'cliff_walking', params);
  assert.ok(sarsaLines.some((l) => l.code.includes('Q[next_state][next_action]')));
  assert.ok(sarsaLines.some((l) => l.code.includes('0.42, 0.88')));

  const pyScript = generateStandalonePythonScript('expected_sarsa', 'classic_maze', params);
  assert.ok(pyScript.includes('expected_policy_value'));
  assert.ok(pyScript.includes('0.42, 0.88'));
});

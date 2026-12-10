import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createInitialDeepLearningState,
  forwardSample,
  getDeepLearningCodeLines,
  runDeepLearningEpochs,
} from './deepLearning';

test('MLP with Tanh activation converges on non-linear XOR dataset', () => {
  const init = createInitialDeepLearningState('xor', 'tanh', 0.35, 0.0005);
  const trained = runDeepLearningEpochs(init, 120);
  assert.ok(trained.loss < init.loss);
  assert.ok(trained.accuracy >= 90, `Expected XOR accuracy >= 90, got ${trained.accuracy}`);
});

test('MLP with ReLU activation converges on concentric circle dataset', () => {
  const init = createInitialDeepLearningState('circle', 'relu', 0.3, 0.0005);
  const trained = runDeepLearningEpochs(init, 140);
  assert.ok(trained.loss < init.loss);
  assert.ok(trained.accuracy >= 88, `Expected Circle accuracy >= 88, got ${trained.accuracy}`);
});

test('forwardSample outputs probability strictly within (0, 1)', () => {
  const state = createInitialDeepLearningState('moons', 'sigmoid', 0.25, 0.001);
  const res = forwardSample(state, 0.4, -0.3);
  assert.ok(res.yHat > 0 && res.yHat < 1);
  assert.equal(res.a1.length, 4);
  assert.equal(res.a2.length, 4);
});

test('getDeepLearningCodeLines reflects active activation, learning rate, and L2 regularization', () => {
  const lines = getDeepLearningCodeLines('relu', 0.45, 0.005);
  const joined = lines.map((l) => l.code).join('\n');
  assert.ok(joined.includes('0.45'));
  assert.ok(joined.includes('0.005'));
  assert.ok(joined.includes('leaky_relu'));
  assert.ok(joined.includes('relu_deriv'));
  assert.equal(lines.length, 13);
});

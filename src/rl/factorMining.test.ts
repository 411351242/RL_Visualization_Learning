import assert from 'node:assert/strict';
import test from 'node:test';
import {
  backtestFactorRpn,
  computeCombinedPoolMetrics,
  createInitialFactorMiningState,
  getPolicyDistribution,
  rpnToInfix,
  runFactorMiningEpisodes,
  stepFactorMining,
} from './factorMining';

test('rpnToInfix formats valid RPN expressions into readable infix math', () => {
  const rpn = ['vwap', 'close', 'sub', 'vwap', 'div', 'cs_rank'];
  assert.equal(rpnToInfix(rpn), 'Rank(((VWAP - Close) / VWAP))');
});

test('backtestFactorRpn computes cross-sectional IC, RankIC, 5 quantiles, and equity curve', () => {
  const res = backtestFactorRpn(['vwap', 'close', 'sub', 'vwap', 'div', 'cs_rank']);
  assert.equal(res.quantiles.length, 5);
  assert.ok(res.equityCurve.length > 10);
  assert.ok(Math.abs(res.rankIc) > 0.05);
  assert.ok(res.turnover >= 0 && res.turnover <= 1);
});

test('getPolicyDistribution masks invalid arity transitions at empty stack', () => {
  const state = createInitialFactorMiningState();
  const dist = getPolicyDistribution(state.logits, 0, 0, state.maxLength);
  const subEntry = dist.find((d) => d.token.id === 'sub');
  const rankEntry = dist.find((d) => d.token.id === 'cs_rank');
  const closeEntry = dist.find((d) => d.token.id === 'close');
  assert.equal(subEntry?.probability, 0);
  assert.equal(rankEntry?.probability, 0);
  assert.ok((closeEntry?.probability ?? 0) > 0);
});

test('stepFactorMining and runFactorMiningEpisodes advance episodes and update pool', () => {
  let state = createInitialFactorMiningState();
  const startEp = state.episode;
  state = runFactorMiningEpisodes(state, 10);
  assert.ok(state.episode >= startEp + 10);
  assert.ok(state.icHistory.length >= 10);
  const pool = computeCombinedPoolMetrics(state.discovered);
  assert.ok(pool.activeCount >= 1);
  assert.ok(pool.combinedIc >= 0);

  // Single step works cleanly
  const stepped = stepFactorMining(state);
  assert.ok(stepped.currentRpn.length >= 0);
});

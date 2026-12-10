import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createInitialDlFactorMiningState,
  evaluateDlFactorSignalPanel,
  getDlSampleAssetPass,
  runDlFactorEpochs,
  stepDlFactorEpoch,
} from './dlFactorMining';

test('DL factor mining with IC loss increases out-of-sample RankIC and reduces train loss', () => {
  const init = createInitialDlFactorMiningState('tanh', 'ic_loss', 0.2, 0.004);
  const trained = runDlFactorEpochs(init, 25);
  assert.ok(trained.epoch === 25);
  assert.ok(trained.trainLoss < init.trainLoss, 'Expected train IC loss to decrease');
  assert.ok(
    trained.testRankIc > 0.15,
    `Expected positive OOS RankIC > 0.15, got ${trained.testRankIc}`
  );
  assert.equal(trained.oosMetrics.quantiles.length, 5);
});

test('DL factor mining with MSE loss converges and reports valid feature attributions', () => {
  const init = createInitialDlFactorMiningState('relu', 'mse', 0.15, 0.002);
  const stepped = stepDlFactorEpoch(init);
  assert.equal(stepped.epoch, 1);
  const trained = runDlFactorEpochs(stepped, 20);
  assert.ok(trained.trainLoss < init.trainLoss);
  const shareSum = trained.featureImportances.reduce((s, f) => s + f.sharePct, 0);
  assert.ok(Math.abs(shareSum - 100) < 0.6, `Expected sharePct sum ~100, got ${shareSum}`);
});

test('evaluateDlFactorSignalPanel and getDlSampleAssetPass track individual instruments across OOS split', () => {
  const trained = runDlFactorEpochs(createInitialDlFactorMiningState('tanh', 'ic_loss', 0.18, 0.004), 10);
  const signalPanel = evaluateDlFactorSignalPanel(trained);
  assert.equal(signalPanel.dates.length, 35);
  assert.equal(signalPanel.oosStartOffset, 22);
  const tsmPass = getDlSampleAssetPass(trained, 1, 28);
  assert.equal(tsmPass.inputs.length, 6);
  assert.equal(tsmPass.hidden.length, 4);
  assert.ok(Number.isFinite(tsmPass.output));
});

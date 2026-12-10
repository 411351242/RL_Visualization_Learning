import { ActivationId } from './deepLearning';
import {
  FactorMetrics,
  FactorSignalPanel,
  buildSignalPanelFromMatrix,
  getMarketPanel,
} from './factorMining';

export type DlFactorLossId = 'ic_loss' | 'mse' | 'huber';

export interface DlFactorFeatureMeta {
  id: string;
  label: string;
  description: string;
}

export const DL_MARKET_FEATURES: DlFactorFeatureMeta[] = [
  { id: 'c_vwap', label: 'C-VWAP', description: '收盤與均價偏離' },
  { id: 'c_ma5', label: 'C-MA5', description: '5日均線偏離' },
  { id: 'ret1d', label: 'Ret1d', description: '單日報酬率' },
  { id: 'std5', label: 'TS_Std5', description: '5日報酬波動率' },
  { id: 'dvol3', label: 'ΔVol3', description: '3日成交量變化' },
  { id: 'rank5', label: 'Rank5', description: '5日趨勢橫截面分位' },
];

export interface FeatureImportance {
  id: string;
  label: string;
  signedWeight: number;
  sharePct: number;
}

export interface DlFactorCheckpoint {
  id: string;
  epoch: number;
  activation: ActivationId;
  lossId: DlFactorLossId;
  l2Reg: number;
  trainIc: number;
  testRankIc: number;
  oosMetrics: FactorMetrics;
  topFeature: string;
}

export interface DlFactorMiningState {
  epoch: number;
  activation: ActivationId;
  lossId: DlFactorLossId;
  learningRate: number;
  l2Reg: number;
  w1: number[][]; // 4 x 6
  b1: number[]; // 4
  w2: number[][]; // 1 x 4
  b2: number[]; // 1
  trainLoss: number;
  testLoss: number;
  trainIc: number;
  testRankIc: number;
  oosMetrics: FactorMetrics;
  featureImportances: FeatureImportance[];
  sampleInputs: number[]; // 6 standardized features of inspected asset
  sampleHidden: number[]; // 4 hidden activations of inspected asset
  sampleOutput: number; // scalar alpha score
  history: {
    epoch: number;
    trainLoss: number;
    testLoss: number;
    trainIc: number;
    testRankIc: number;
  }[];
  checkpoints: DlFactorCheckpoint[];
  selectedCheckpointId: string;
}

interface DaySample {
  dayIndex: number;
  features: number[][]; // assets x 6
  targetZ: number[]; // z-scored nextRet for training loss
  rawNextRet: number[]; // raw nextRet for financial backtest
}

function zScoreRow(vals: number[]): number[] {
  const n = vals.length;
  const mean = vals.reduce((s, v) => s + v, 0) / Math.max(1, n);
  const variance = vals.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, n);
  const std = Math.sqrt(variance);
  if (std < 1e-8) return vals.map(() => 0);
  return vals.map((v) => Math.max(-3, Math.min(3, (v - mean) / std)));
}

function toRanks(arr: number[]): number[] {
  const indexed = arr.map((v, idx) => ({ v, idx }));
  indexed.sort((a, b) => a.v - b.v);
  const ranks = Array(arr.length).fill(0);
  for (let i = 0; i < indexed.length; i++) {
    ranks[indexed[i].idx] = (i + 0.5) / indexed.length;
  }
  return ranks;
}

function pearsonCorr(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 3) return 0;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i];
    sy += ys[i];
  }
  const mx = sx / n;
  const my = sy / n;
  let num = 0;
  let dx2 = 0;
  let dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  const den = Math.sqrt(dx2 * dy2);
  return den < 1e-12 ? 0 : num / den;
}

// Precompute daily cross-sectional feature panels and split into In-Sample (t=6..27) and OOS (t=28..40)
const { TRAIN_DAYS, TEST_DAYS } = (() => {
  const panel = getMarketPanel();
  const allDays: DaySample[] = [];

  for (let t = 6; t < panel.days - 1; t++) {
    const rawCols: number[][] = Array.from({ length: 6 }, () => Array(panel.assets).fill(0));
    for (let a = 0; a < panel.assets; a++) {
      const c = panel.close[t][a];
      const v = panel.vwap[t][a];
      let mean5 = 0;
      let retMean = 0;
      for (let k = t - 4; k <= t; k++) {
        mean5 += panel.close[k][a];
        retMean += panel.ret[k][a];
      }
      mean5 /= 5;
      retMean /= 5;
      let retVar = 0;
      for (let k = t - 4; k <= t; k++) {
        retVar += (panel.ret[k][a] - retMean) ** 2;
      }

      rawCols[0][a] = (c - v) / Math.max(1e-3, v);
      rawCols[1][a] = (c - mean5) / Math.max(1e-3, mean5);
      rawCols[2][a] = panel.ret[t][a];
      rawCols[3][a] = Math.sqrt(retVar / 5);
      rawCols[4][a] = (panel.vol[t][a] - panel.vol[t - 3][a]) / Math.max(1, panel.vol[t - 3][a]);
      rawCols[5][a] = c - mean5;
    }

    const rankCol = toRanks(rawCols[5]).map((r) => r - 0.5);
    const zCols = [
      zScoreRow(rawCols[0]),
      zScoreRow(rawCols[1]),
      zScoreRow(rawCols[2]),
      zScoreRow(rawCols[3]),
      zScoreRow(rawCols[4]),
      zScoreRow(rankCol),
    ];

    const features: number[][] = Array.from({ length: panel.assets }, (_, a) =>
      zCols.map((col) => col[a])
    );

    const rawNextRet = [...panel.nextRet[t]];
    const targetZ = zScoreRow(rawNextRet);

    allDays.push({
      dayIndex: t,
      features,
      targetZ,
      rawNextRet,
    });
  }

  return {
    TRAIN_DAYS: allDays.slice(0, 22), // days 6..27
    TEST_DAYS: allDays.slice(22), // days 28..40
  };
})();

function activate(z: number, fn: ActivationId): number {
  if (fn === 'relu') return z > 0 ? z : 0.05 * z;
  if (fn === 'sigmoid') {
    const c = Math.max(-15, Math.min(15, z));
    return 1 / (1 + Math.exp(-c));
  }
  return Math.tanh(z);
}

function activateDeriv(z: number, a: number, fn: ActivationId): number {
  if (fn === 'relu') return z > 0 ? 1 : 0.05;
  if (fn === 'sigmoid') return a * (1 - a);
  return 1 - a * a;
}

function forwardAsset(
  w1: number[][],
  b1: number[],
  w2: number[][],
  b2: number[],
  activation: ActivationId,
  x: number[]
) {
  const z1 = w1.map(
    (row, h) => row.reduce((acc, w, k) => acc + w * x[k], 0) + b1[h]
  );
  const a1 = z1.map((z) => activate(z, activation));
  const yHat = w2[0].reduce((acc, w, h) => acc + w * a1[h], 0) + b2[0];
  return { z1, a1, yHat };
}

function evaluateSplit(
  w1: number[][],
  b1: number[],
  w2: number[][],
  b2: number[],
  activation: ActivationId,
  lossId: DlFactorLossId,
  days: DaySample[]
): { loss: number; meanIc: number; metrics: FactorMetrics } {
  let lossSum = 0;
  const dailyIcs: number[] = [];
  const dailyRankIcs: number[] = [];
  const qSums = [0, 0, 0, 0, 0];
  const qCounts = [0, 0, 0, 0, 0];
  const equityCurve: number[] = [1];
  let equity = 1;
  let prevTopSet = new Set<number>();
  let turnoverSum = 0;
  let turnoverDays = 0;

  for (const day of days) {
    const preds = day.features.map((x) => forwardAsset(w1, b1, w2, b2, activation, x).yHat);

    if (lossId === 'ic_loss') {
      const corr = pearsonCorr(preds, day.targetZ);
      lossSum += 1 - corr;
    } else if (lossId === 'mse') {
      let dayMse = 0;
      for (let i = 0; i < preds.length; i++) {
        dayMse += 0.5 * (preds[i] - day.targetZ[i]) ** 2;
      }
      lossSum += dayMse / preds.length;
    } else {
      let dayHuber = 0;
      for (let i = 0; i < preds.length; i++) {
        const err = Math.abs(preds[i] - day.targetZ[i]);
        dayHuber += err <= 1 ? 0.5 * err * err : err - 0.5;
      }
      lossSum += dayHuber / preds.length;
    }

    const ic = pearsonCorr(preds, day.rawNextRet);
    const rankIc = pearsonCorr(toRanks(preds), toRanks(day.rawNextRet));
    dailyIcs.push(ic);
    dailyRankIcs.push(rankIc);

    const assets = preds.length;
    const order = preds
      .map((val, idx) => ({ val, idx }))
      .sort((a, b) => a.val - b.val);
    const bucketSize = Math.max(1, Math.floor(assets / 5));

    for (let q = 0; q < 5; q++) {
      let sum = 0;
      for (let k = 0; k < bucketSize; k++) {
        sum += day.rawNextRet[order[q * bucketSize + k].idx];
      }
      qSums[q] += sum / bucketSize;
      qCounts[q] += 1;
    }

    const topSet = new Set(order.slice(assets - bucketSize).map((o) => o.idx));
    if (prevTopSet.size > 0) {
      let changed = 0;
      topSet.forEach((idx) => {
        if (!prevTopSet.has(idx)) changed += 1;
      });
      turnoverSum += changed / bucketSize;
      turnoverDays += 1;
    }
    prevTopSet = topSet;

    const q1Ret =
      order.slice(0, bucketSize).reduce((s, o) => s + day.rawNextRet[o.idx], 0) / bucketSize;
    const q5Ret =
      order.slice(assets - bucketSize).reduce((s, o) => s + day.rawNextRet[o.idx], 0) / bucketSize;
    equity *= 1 + (q5Ret - q1Ret) * 0.5;
    equityCurve.push(Number(equity.toFixed(4)));
  }

  const n = Math.max(1, days.length);
  const meanIc = dailyIcs.reduce((s, v) => s + v, 0) / n;
  const meanRankIc = dailyRankIcs.reduce((s, v) => s + v, 0) / n;
  const stdIc = Math.sqrt(
    dailyRankIcs.reduce((s, v) => s + (v - meanRankIc) ** 2, 0) / n
  );
  const icir = stdIc > 1e-6 ? meanRankIc / stdIc : 0;
  const quantiles = qSums.map((s, idx) =>
    qCounts[idx] > 0 ? (s / qCounts[idx]) * 100 : 0
  );
  const longShortReturn = (quantiles[4] - quantiles[0]) * 252 * 0.25;
  const turnover = turnoverDays > 0 ? turnoverSum / turnoverDays : 0.4;

  return {
    loss: Number((lossSum / n).toFixed(4)),
    meanIc: Number(meanIc.toFixed(4)),
    metrics: {
      ic: Number(meanIc.toFixed(4)),
      rankIc: Number(meanRankIc.toFixed(4)),
      icir: Number(icir.toFixed(2)),
      longShortReturn: Number(longShortReturn.toFixed(1)),
      turnover: Number(turnover.toFixed(2)),
      quantiles: quantiles.map((q) => Number(q.toFixed(3))),
      equityCurve,
    },
  };
}

function computeFeatureImportances(
  w1: number[][],
  w2: number[][]
): FeatureImportance[] {
  const raw = DL_MARKET_FEATURES.map((feat, k) => {
    let signed = 0;
    let absImpact = 0;
    for (let h = 0; h < w1.length; h++) {
      const pathW = w1[h][k] * w2[0][h];
      signed += pathW;
      absImpact += Math.abs(pathW);
    }
    return { feat, signed, absImpact };
  });

  const total = raw.reduce((s, r) => s + r.absImpact, 0) || 1;
  return raw.map((r) => ({
    id: r.feat.id,
    label: r.feat.label,
    signedWeight: Number(r.signed.toFixed(3)),
    sharePct: Number(((r.absImpact / total) * 100).toFixed(1)),
  }));
}

function createRng(seedInit: number) {
  let seed = seedInit >>> 0;
  return () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

export function createInitialDlFactorMiningState(
  activation: ActivationId = 'tanh',
  lossId: DlFactorLossId = 'ic_loss',
  learningRate = 0.18,
  l2Reg = 0.004
): DlFactorMiningState {
  const rand = createRng(4207 + activation.length * 19 + lossId.length * 13);
  const w1 = Array.from({ length: 4 }, () =>
    Array.from({ length: 6 }, () => Number(((rand() * 2 - 1) * 0.45).toFixed(4)))
  );
  const b1 = [0, 0, 0, 0];
  const w2 = [
    Array.from({ length: 4 }, () => Number(((rand() * 2 - 1) * 0.45).toFixed(4))),
  ];
  const b2 = [0];

  const trainEval = evaluateSplit(w1, b1, w2, b2, activation, lossId, TRAIN_DAYS);
  const testEval = evaluateSplit(w1, b1, w2, b2, activation, lossId, TEST_DAYS);
  const featureImportances = computeFeatureImportances(w1, w2);
  const sortedFeats = [...featureImportances].sort((a, b) => b.sharePct - a.sharePct);

  const sampleX = TEST_DAYS[TEST_DAYS.length - 1].features[0];
  const sampleFwd = forwardAsset(w1, b1, w2, b2, activation, sampleX);

  const initialCheckpoint: DlFactorCheckpoint = {
    id: 'ckpt-0',
    epoch: 0,
    activation,
    lossId,
    l2Reg,
    trainIc: trainEval.metrics.rankIc,
    testRankIc: testEval.metrics.rankIc,
    oosMetrics: testEval.metrics,
    topFeature: sortedFeats[0]?.label ?? 'C-VWAP',
  };

  return {
    epoch: 0,
    activation,
    lossId,
    learningRate,
    l2Reg,
    w1,
    b1,
    w2,
    b2,
    trainLoss: trainEval.loss,
    testLoss: testEval.loss,
    trainIc: trainEval.metrics.rankIc,
    testRankIc: testEval.metrics.rankIc,
    oosMetrics: testEval.metrics,
    featureImportances,
    sampleInputs: sampleX,
    sampleHidden: sampleFwd.a1,
    sampleOutput: sampleFwd.yHat,
    history: [
      {
        epoch: 0,
        trainLoss: trainEval.loss,
        testLoss: testEval.loss,
        trainIc: trainEval.metrics.rankIc,
        testRankIc: testEval.metrics.rankIc,
      },
    ],
    checkpoints: [initialCheckpoint],
    selectedCheckpointId: initialCheckpoint.id,
  };
}

export function stepDlFactorEpoch(state: DlFactorMiningState): DlFactorMiningState {
  const gw1 = Array.from({ length: 4 }, () => Array(6).fill(0));
  const gb1 = [0, 0, 0, 0];
  const gw2 = [[0, 0, 0, 0]];
  const gb2 = [0];

  for (const day of TRAIN_DAYS) {
    const forwards = day.features.map((x) =>
      forwardAsset(state.w1, state.b1, state.w2, state.b2, state.activation, x)
    );
    const preds = forwards.map((f) => f.yHat);
    const m = preds.length;

    // Gradient dL/dyHat per asset on day t
    const dyHat = Array(m).fill(0);

    if (state.lossId === 'ic_loss') {
      const meanP = preds.reduce((s, v) => s + v, 0) / m;
      const meanT = day.targetZ.reduce((s, v) => s + v, 0) / m;
      const dp = preds.map((v) => v - meanP);
      const dt = day.targetZ.map((v) => v - meanT);
      const sp = Math.sqrt(dp.reduce((s, v) => s + v * v, 0) + 1e-6);
      const st = Math.sqrt(dt.reduce((s, v) => s + v * v, 0) + 1e-6);
      const corr = dp.reduce((s, v, i) => s + v * dt[i], 0) / (sp * st);
      for (let i = 0; i < m; i++) {
        dyHat[i] = -((dt[i] - corr * (st / sp) * dp[i]) / (sp * st)) * m;
      }
    } else if (state.lossId === 'mse') {
      for (let i = 0; i < m; i++) {
        dyHat[i] = preds[i] - day.targetZ[i];
      }
    } else {
      for (let i = 0; i < m; i++) {
        const diff = preds[i] - day.targetZ[i];
        dyHat[i] = Math.max(-1, Math.min(1, diff));
      }
    }

    for (let i = 0; i < m; i++) {
      const x = day.features[i];
      const { z1, a1 } = forwards[i];
      const dz2 = dyHat[i];

      for (let h = 0; h < 4; h++) {
        gw2[0][h] += dz2 * a1[h];
      }
      gb2[0] += dz2;

      for (let h = 0; h < 4; h++) {
        const dz1 =
          dz2 * state.w2[0][h] * activateDeriv(z1[h], a1[h], state.activation);
        gb1[h] += dz1;
        for (let k = 0; k < 6; k++) {
          gw1[h][k] += dz1 * x[k];
        }
      }
    }
  }

  const totalSamples = Math.max(1, TRAIN_DAYS.length * TRAIN_DAYS[0].features.length);
  const invN = 1 / totalSamples;
  const lr = state.learningRate;
  const reg = state.l2Reg;

  const w1 = state.w1.map((row, h) =>
    row.map((w, k) => {
      const g = gw1[h][k] * invN + reg * w;
      return w - Math.max(-0.2, Math.min(0.2, lr * g));
    })
  );
  const b1 = state.b1.map((b, h) => b - lr * (gb1[h] * invN));

  const w2 = [
    state.w2[0].map((w, h) => {
      const g = gw2[0][h] * invN + reg * w;
      return w - Math.max(-0.2, Math.min(0.2, lr * g));
    }),
  ];
  const b2 = [state.b2[0] - lr * (gb2[0] * invN)];

  const nextEpoch = state.epoch + 1;
  const trainEval = evaluateSplit(w1, b1, w2, b2, state.activation, state.lossId, TRAIN_DAYS);
  const testEval = evaluateSplit(w1, b1, w2, b2, state.activation, state.lossId, TEST_DAYS);
  const featureImportances = computeFeatureImportances(w1, w2);
  const sortedFeats = [...featureImportances].sort((a, b) => b.sharePct - a.sharePct);

  const sampleX = TEST_DAYS[TEST_DAYS.length - 1].features[0];
  const sampleFwd = forwardAsset(w1, b1, w2, b2, state.activation, sampleX);

  const nextHistory = [
    ...state.history,
    {
      epoch: nextEpoch,
      trainLoss: trainEval.loss,
      testLoss: testEval.loss,
      trainIc: trainEval.metrics.rankIc,
      testRankIc: testEval.metrics.rankIc,
    },
  ].slice(-45);

  const checkpointId = `ckpt-${nextEpoch}-${state.activation}-${state.lossId}`;
  let nextCheckpoints = state.checkpoints;
  let selectedId = state.selectedCheckpointId;

  const shouldSave =
    nextEpoch === 1 || nextEpoch % 5 === 0 || testEval.metrics.rankIc > (state.checkpoints[0]?.testRankIc ?? 0);

  if (shouldSave) {
    const newCkpt: DlFactorCheckpoint = {
      id: checkpointId,
      epoch: nextEpoch,
      activation: state.activation,
      lossId: state.lossId,
      l2Reg: state.l2Reg,
      trainIc: trainEval.metrics.rankIc,
      testRankIc: testEval.metrics.rankIc,
      oosMetrics: testEval.metrics,
      topFeature: sortedFeats[0]?.label ?? 'C-VWAP',
    };
    const filtered = state.checkpoints.filter((c) => c.id !== checkpointId);
    nextCheckpoints = [newCkpt, ...filtered]
      .sort((a, b) => Math.abs(b.testRankIc) - Math.abs(a.testRankIc))
      .slice(0, 7);
    selectedId = newCkpt.id;
  }

  return {
    ...state,
    epoch: nextEpoch,
    w1,
    b1,
    w2,
    b2,
    trainLoss: trainEval.loss,
    testLoss: testEval.loss,
    trainIc: trainEval.metrics.rankIc,
    testRankIc: testEval.metrics.rankIc,
    oosMetrics: testEval.metrics,
    featureImportances,
    sampleInputs: sampleX,
    sampleHidden: sampleFwd.a1,
    sampleOutput: sampleFwd.yHat,
    history: nextHistory,
    checkpoints: nextCheckpoints,
    selectedCheckpointId: selectedId,
  };
}

export function runDlFactorEpochs(
  state: DlFactorMiningState,
  count: number
): DlFactorMiningState {
  let cur = state;
  for (let i = 0; i < count; i++) {
    cur = stepDlFactorEpoch(cur);
  }
  return cur;
}

export function evaluateDlFactorSignalPanel(
  state: DlFactorMiningState
): FactorSignalPanel & { oosStartOffset: number } {
  const allSamples = [...TRAIN_DAYS, ...TEST_DAYS];
  const scoreRows = allSamples.map((day) =>
    day.features.map(
      (x) => forwardAsset(state.w1, state.b1, state.w2, state.b2, state.activation, x).yHat
    )
  );
  return {
    ...buildSignalPanelFromMatrix(scoreRows),
    oosStartOffset: TRAIN_DAYS.length,
  };
}

export function getDlSampleAssetPass(
  state: DlFactorMiningState,
  assetIdx: number,
  dayOffset?: number
): { inputs: number[]; hidden: number[]; output: number } {
  const allSamples = [...TRAIN_DAYS, ...TEST_DAYS];
  const clampedDay =
    dayOffset === undefined
      ? allSamples.length - 1
      : Math.max(0, Math.min(allSamples.length - 1, dayOffset));
  const clampedAsset = Math.max(
    0,
    Math.min((allSamples[clampedDay]?.features.length ?? 1) - 1, assetIdx)
  );
  const x = allSamples[clampedDay].features[clampedAsset];
  const fwd = forwardAsset(
    state.w1,
    state.b1,
    state.w2,
    state.b2,
    state.activation,
    x
  );
  return {
    inputs: x,
    hidden: fwd.a1,
    output: fwd.yHat,
  };
}

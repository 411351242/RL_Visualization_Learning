export type DlDatasetId = 'xor' | 'circle' | 'moons';
export type ActivationId = 'tanh' | 'relu' | 'sigmoid';
export type BackpropPhase = 'forward' | 'loss' | 'backward' | 'update';
export type DlCodePhase = 'init' | BackpropPhase;

export interface DlCodeLine {
  id: string;
  lineNumber: number;
  code: string;
  phase: DlCodePhase;
  explanation: string;
}

export interface DataPoint {
  x1: number;
  x2: number;
  label: 0 | 1;
}

export interface LayerStats {
  gradNorm1: number;
  gradNorm2: number;
  gradNorm3: number;
  sampleLoss: number;
  samplePred: number;
  sampleTarget: number;
  maxDeltaW: number;
}

export interface DeepLearningState {
  datasetId: DlDatasetId;
  activation: ActivationId;
  learningRate: number;
  l2Reg: number;
  epoch: number;
  points: DataPoint[];
  w1: number[][]; // 4 x 2
  b1: number[]; // 4
  w2: number[][]; // 4 x 4
  b2: number[]; // 4
  w3: number[][]; // 1 x 4
  b3: number[]; // 1
  loss: number;
  accuracy: number;
  history: { epoch: number; loss: number; accuracy: number }[];
  lastStats: LayerStats;
}

function createRng(seedInit: number) {
  let seed = seedInit >>> 0;
  return () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

export function generateDataset(datasetId: DlDatasetId): DataPoint[] {
  const rand = createRng(datasetId === 'xor' ? 101 : datasetId === 'circle' ? 202 : 303);
  const points: DataPoint[] = [];

  if (datasetId === 'xor') {
    for (let i = 0; i < 64; i++) {
      const qx = i % 2 === 0 ? 1 : -1;
      const qy = Math.floor(i / 2) % 2 === 0 ? 1 : -1;
      const x1 = qx * (0.25 + rand() * 0.68);
      const x2 = qy * (0.25 + rand() * 0.68);
      const label: 0 | 1 = qx * qy > 0 ? 1 : 0;
      points.push({ x1, x2, label });
    }
    return points;
  }

  if (datasetId === 'circle') {
    for (let i = 0; i < 64; i++) {
      const isInner = i < 32;
      const angle = rand() * Math.PI * 2;
      const radius = isInner ? rand() * 0.44 : 0.64 + rand() * 0.34;
      points.push({
        x1: Math.cos(angle) * radius,
        x2: Math.sin(angle) * radius,
        label: isInner ? 1 : 0,
      });
    }
    return points;
  }

  // moons (two interleaving arcs)
  for (let i = 0; i < 64; i++) {
    const isTop = i < 32;
    const t = (i % 32) / 31;
    const angle = Math.PI * t;
    const jitterX = (rand() - 0.5) * 0.14;
    const jitterY = (rand() - 0.5) * 0.14;
    if (isTop) {
      points.push({
        x1: Math.cos(angle) * 0.62 - 0.22 + jitterX,
        x2: Math.sin(angle) * 0.62 - 0.08 + jitterY,
        label: 1,
      });
    } else {
      points.push({
        x1: 0.22 - Math.cos(angle) * 0.62 + jitterX,
        x2: 0.08 - Math.sin(angle) * 0.62 + jitterY,
        label: 0,
      });
    }
  }
  return points;
}

function activate(z: number, fn: ActivationId): number {
  if (fn === 'relu') return z > 0 ? z : 0.01 * z; // leaky tiny slope keeps dead ReLU recoverable
  if (fn === 'sigmoid') {
    const c = Math.max(-18, Math.min(18, z));
    return 1 / (1 + Math.exp(-c));
  }
  return Math.tanh(z);
}

function activateDeriv(z: number, a: number, fn: ActivationId): number {
  if (fn === 'relu') return z > 0 ? 1 : 0.01;
  if (fn === 'sigmoid') return a * (1 - a);
  return 1 - a * a;
}

function sigmoid(z: number): number {
  const c = Math.max(-18, Math.min(18, z));
  return 1 / (1 + Math.exp(-c));
}

export function forwardSample(
  state: Pick<DeepLearningState, 'w1' | 'b1' | 'w2' | 'b2' | 'w3' | 'b3' | 'activation'>,
  x1: number,
  x2: number
) {
  const x = [x1, x2];
  const z1 = state.w1.map(
    (row, i) => row[0] * x[0] + row[1] * x[1] + state.b1[i]
  );
  const a1 = z1.map((z) => activate(z, state.activation));

  const z2 = state.w2.map(
    (row, i) => row.reduce((acc, w, j) => acc + w * a1[j], 0) + state.b2[i]
  );
  const a2 = z2.map((z) => activate(z, state.activation));

  const z3 =
    state.w3[0].reduce((acc, w, j) => acc + w * a2[j], 0) + state.b3[0];
  const yHat = sigmoid(z3);

  return { x, z1, a1, z2, a2, z3, yHat };
}

function evaluateMetrics(
  state: Pick<DeepLearningState, 'w1' | 'b1' | 'w2' | 'b2' | 'w3' | 'b3' | 'activation' | 'points'>
) {
  let lossSum = 0;
  let correct = 0;
  for (const pt of state.points) {
    const { yHat } = forwardSample(state, pt.x1, pt.x2);
    const p = Math.max(1e-6, Math.min(1 - 1e-6, yHat));
    lossSum += -(pt.label * Math.log(p) + (1 - pt.label) * Math.log(1 - p));
    if ((yHat >= 0.5 ? 1 : 0) === pt.label) correct += 1;
  }
  const n = Math.max(1, state.points.length);
  return {
    loss: Number((lossSum / n).toFixed(4)),
    accuracy: Number(((correct / n) * 100).toFixed(1)),
  };
}

export function createInitialDeepLearningState(
  datasetId: DlDatasetId = 'xor',
  activation: ActivationId = 'tanh',
  learningRate = 0.25,
  l2Reg = 0.001
): DeepLearningState {
  const rand = createRng(9001 + datasetId.length * 17 + activation.length * 31);
  const scale1 = activation === 'relu' ? 1.15 : 0.95;
  const scale2 = activation === 'relu' ? 0.95 : 0.85;

  const initMatrix = (rows: number, cols: number, scale: number) =>
    Array.from({ length: rows }, () =>
      Array.from({ length: cols }, () => Number(((rand() * 2 - 1) * scale).toFixed(4)))
    );

  const w1 = initMatrix(4, 2, scale1);
  const b1 = Array.from({ length: 4 }, () => 0);
  const w2 = initMatrix(4, 4, scale2);
  const b2 = Array.from({ length: 4 }, () => 0);
  const w3 = initMatrix(1, 4, 0.8);
  const b3 = [0];
  const points = generateDataset(datasetId);

  const metrics = evaluateMetrics({ w1, b1, w2, b2, w3, b3, activation, points });
  const firstSample = forwardSample({ w1, b1, w2, b2, w3, b3, activation }, points[0].x1, points[0].x2);

  return {
    datasetId,
    activation,
    learningRate,
    l2Reg,
    epoch: 0,
    points,
    w1,
    b1,
    w2,
    b2,
    w3,
    b3,
    loss: metrics.loss,
    accuracy: metrics.accuracy,
    history: [{ epoch: 0, loss: metrics.loss, accuracy: metrics.accuracy }],
    lastStats: {
      gradNorm1: 0,
      gradNorm2: 0,
      gradNorm3: 0,
      sampleLoss: metrics.loss,
      samplePred: Number(firstSample.yHat.toFixed(3)),
      sampleTarget: points[0].label,
      maxDeltaW: 0,
    },
  };
}

export function stepDeepLearningEpoch(state: DeepLearningState): DeepLearningState {
  const n = state.points.length;
  const gw1 = Array.from({ length: 4 }, () => [0, 0]);
  const gb1 = [0, 0, 0, 0];
  const gw2 = Array.from({ length: 4 }, () => [0, 0, 0, 0]);
  const gb2 = [0, 0, 0, 0];
  const gw3 = [[0, 0, 0, 0]];
  const gb3 = [0];

  for (const pt of state.points) {
    const { x, z1, a1, z2, a2, yHat } = forwardSample(state, pt.x1, pt.x2);

    // Output delta for BCE + Sigmoid: dL/dz3 = yHat - y
    const dz3 = yHat - pt.label;
    for (let j = 0; j < 4; j++) {
      gw3[0][j] += dz3 * a2[j];
    }
    gb3[0] += dz3;

    // Hidden layer 2 deltas
    const dz2 = Array.from({ length: 4 }, (_, i) => {
      const upstream = dz3 * state.w3[0][i];
      return upstream * activateDeriv(z2[i], a2[i], state.activation);
    });
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        gw2[i][j] += dz2[i] * a1[j];
      }
      gb2[i] += dz2[i];
    }

    // Hidden layer 1 deltas
    const dz1 = Array.from({ length: 4 }, (_, i) => {
      let upstream = 0;
      for (let k = 0; k < 4; k++) {
        upstream += dz2[k] * state.w2[k][i];
      }
      return upstream * activateDeriv(z1[i], a1[i], state.activation);
    });
    for (let i = 0; i < 4; i++) {
      gw1[i][0] += dz1[i] * x[0];
      gw1[i][1] += dz1[i] * x[1];
      gb1[i] += dz1[i];
    }
  }

  const invN = 1 / Math.max(1, n);
  const lr = state.learningRate;
  const reg = state.l2Reg;
  let gradNorm1 = 0;
  let gradNorm2 = 0;
  let gradNorm3 = 0;
  let maxDeltaW = 0;

  const w1 = state.w1.map((row, i) =>
    row.map((w, j) => {
      const g = gw1[i][j] * invN + reg * w;
      gradNorm1 += g * g;
      const d = Math.max(-0.35, Math.min(0.35, lr * g));
      if (Math.abs(d) > maxDeltaW) maxDeltaW = Math.abs(d);
      return w - d;
    })
  );
  const b1 = state.b1.map((b, i) => b - lr * (gb1[i] * invN));

  const w2 = state.w2.map((row, i) =>
    row.map((w, j) => {
      const g = gw2[i][j] * invN + reg * w;
      gradNorm2 += g * g;
      const d = Math.max(-0.35, Math.min(0.35, lr * g));
      if (Math.abs(d) > maxDeltaW) maxDeltaW = Math.abs(d);
      return w - d;
    })
  );
  const b2 = state.b2.map((b, i) => b - lr * (gb2[i] * invN));

  const w3 = [
    state.w3[0].map((w, j) => {
      const g = gw3[0][j] * invN + reg * w;
      gradNorm3 += g * g;
      const d = Math.max(-0.35, Math.min(0.35, lr * g));
      if (Math.abs(d) > maxDeltaW) maxDeltaW = Math.abs(d);
      return w - d;
    }),
  ];
  const b3 = [state.b3[0] - lr * (gb3[0] * invN)];

  const metrics = evaluateMetrics({
    w1,
    b1,
    w2,
    b2,
    w3,
    b3,
    activation: state.activation,
    points: state.points,
  });

  const nextEpoch = state.epoch + 1;
  const firstSample = forwardSample(
    { w1, b1, w2, b2, w3, b3, activation: state.activation },
    state.points[0].x1,
    state.points[0].x2
  );

  return {
    ...state,
    epoch: nextEpoch,
    w1,
    b1,
    w2,
    b2,
    w3,
    b3,
    loss: metrics.loss,
    accuracy: metrics.accuracy,
    history: [
      ...state.history,
      { epoch: nextEpoch, loss: metrics.loss, accuracy: metrics.accuracy },
    ].slice(-80),
    lastStats: {
      gradNorm1: Number(Math.sqrt(gradNorm1).toFixed(3)),
      gradNorm2: Number(Math.sqrt(gradNorm2).toFixed(3)),
      gradNorm3: Number(Math.sqrt(gradNorm3).toFixed(3)),
      sampleLoss: metrics.loss,
      samplePred: Number(firstSample.yHat.toFixed(3)),
      sampleTarget: state.points[0].label,
      maxDeltaW: Number(maxDeltaW.toFixed(4)),
    },
  };
}

export function runDeepLearningEpochs(
  state: DeepLearningState,
  epochs: number
): DeepLearningState {
  let cur = state;
  for (let i = 0; i < epochs; i++) {
    cur = stepDeepLearningEpoch(cur);
  }
  return cur;
}

export function getDeepLearningCodeLines(
  activation: ActivationId,
  learningRate: number,
  l2Reg: number
): DlCodeLine[] {
  const actName = activation === 'relu' ? 'leaky_relu' : activation;
  const actDeriv =
    activation === 'relu'
      ? 'relu_deriv'
      : activation === 'sigmoid'
        ? 'sigmoid_deriv'
        : 'tanh_deriv';
  const actNote =
    activation === 'relu'
      ? 'Leaky ReLU 保留正區間線性斜率 1，負區間給予 0.01 避免神經元死亡。'
      : activation === 'sigmoid'
        ? 'Sigmoid 導數最大值僅 0.25，層數加深時易造成前層梯度衰減。'
        : 'Tanh 將特徵對稱壓縮至 (-1, 1)，零中心輸出有助隱藏層更快收斂。';

  return [
    {
      id: 'dl-1',
      lineNumber: 1,
      phase: 'init',
      code: 'W1, W2, W3 = init_weights([2, 4, 4, 1])',
      explanation: '初始化三層全連接權重矩陣：2 維座標輸入，經兩層 4 節點隱藏層輸出 1 維機率。',
    },
    {
      id: 'dl-2',
      lineNumber: 2,
      phase: 'init',
      code: `eta, lam = ${learningRate.toFixed(2)}, ${l2Reg.toFixed(3)}`,
      explanation: `設定梯度下降步長學習率 η=${learningRate.toFixed(2)}，以及抑制過擬合的 L2 衰減係數 λ=${l2Reg.toFixed(3)}。`,
    },
    {
      id: 'dl-3',
      lineNumber: 3,
      phase: 'forward',
      code: `z1 = W1 @ x + b1; a1 = ${actName}(z1)`,
      explanation: `第 1 隱藏層進行線性加權後通過 ${actName} 函數；${actNote}`,
    },
    {
      id: 'dl-4',
      lineNumber: 4,
      phase: 'forward',
      code: `z2 = W2 @ a1 + b2; a2 = ${actName}(z2)`,
      explanation: '第 2 隱藏層將前層特徵再次組合與彎曲，形成能分割 XOR 或同心圓的非線性幾何空間。',
    },
    {
      id: 'dl-5',
      lineNumber: 5,
      phase: 'forward',
      code: 'y_hat = sigmoid(W3 @ a2 + b3)',
      explanation: '輸出層經由 Sigmoid 函數把 logits 壓縮成屬於類別 1 的預測機率 ŷ ∈ (0, 1)。',
    },
    {
      id: 'dl-6',
      lineNumber: 6,
      phase: 'loss',
      code: 'loss = -(y*log(y_hat) + (1-y)*log(1-y_hat))',
      explanation: '計算二元交叉熵損失（BCE）：預測機率 ŷ 越偏離真實標籤 y，損失懲罰越陡峭。',
    },
    {
      id: 'dl-7',
      lineNumber: 7,
      phase: 'backward',
      code: 'dz3 = y_hat - y',
      explanation: 'BCE 搭配 Sigmoid 輸出層的微分相消後，輸出端梯度誤差簡潔地等於預測差值 (ŷ - y)。',
    },
    {
      id: 'dl-8',
      lineNumber: 8,
      phase: 'backward',
      code: 'dW3 = outer(dz3, a2) / N + lam * W3',
      explanation: '將輸出誤差 dz3 乘上隱藏層 2 激活輸出 a2 平均，並加上 L2 權重衰減項得到 ∇W3。',
    },
    {
      id: 'dl-9',
      lineNumber: 9,
      phase: 'backward',
      code: `dz2 = (W3.T @ dz3) * ${actDeriv}(z2)`,
      explanation: `依連鎖律把誤差經轉置權重 W3.T 回傳，再逐元素乘上激活導數 ${actDeriv}(z2)。`,
    },
    {
      id: 'dl-10',
      lineNumber: 10,
      phase: 'backward',
      code: 'dW2 = outer(dz2, a1) / N + lam * W2',
      explanation: '根據第 2 層局部誤差 dz2 與前層激活 a1，計算第 2 隱藏層權重梯度 ∇W2。',
    },
    {
      id: 'dl-11',
      lineNumber: 11,
      phase: 'backward',
      code: `dz1 = (W2.T @ dz2) * ${actDeriv}(z1)`,
      explanation: `誤差繼續經 W2.T 與 ${actDeriv}(z1) 傳遞至第 1 層；若使用 Sigmoid 可在此處觀察梯度明顯衰減。`,
    },
    {
      id: 'dl-12',
      lineNumber: 12,
      phase: 'backward',
      code: 'dW1 = outer(dz1, x) / N + lam * W1',
      explanation: '計算輸入層權重梯度 ∇W1，衡量輸入特徵 (x1, x2) 權重對總損失的敏感程度。',
    },
    {
      id: 'dl-13',
      lineNumber: 13,
      phase: 'update',
      code: 'W1 -= eta*dW1; W2 -= eta*dW2; W3 -= eta*dW3',
      explanation: `沿損失函數負梯度方向依學習率 η=${learningRate.toFixed(2)} 同步更新三層權重，完成單輪最佳化。`,
    },
  ];
}

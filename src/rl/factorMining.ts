export type RewardObjective = 'rank_ic' | 'ic_turnover' | 'marginal_pool';

export interface FactorToken {
  id: string;
  label: string;
  arity: 0 | 1 | 2; // 0 = feature leaf, 1 = unary op, 2 = binary op
  category: 'feature' | 'ts_op' | 'cs_op' | 'math_op';
  description: string;
}

export interface FactorMetrics {
  ic: number;
  rankIc: number;
  icir: number;
  longShortReturn: number;
  turnover: number;
  quantiles: number[]; // Q1..Q5 mean next-period returns (%)
  equityCurve: number[]; // cumulative long-short equity starting at 1.0
}

export interface DiscoveredFactor {
  id: string;
  rpn: string[];
  formula: string;
  step: number;
  reward: number;
  metrics: FactorMetrics;
  poolWeight: number;
  included: boolean;
}

export interface TokenPolicyEntry {
  token: FactorToken;
  logit: number;
  probability: number;
}

export interface FactorMiningState {
  episode: number;
  objective: RewardObjective;
  currentRpn: string[];
  stackDepth: number;
  maxLength: number;
  logits: Record<string, number>;
  lastReward: number | null;
  lastFormula: string | null;
  icHistory: { episode: number; bestIc: number; currentIc: number }[];
  discovered: DiscoveredFactor[];
  selectedFactorId: string;
}

export const FACTOR_TOKENS: FactorToken[] = [
  { id: 'close', label: 'Close', arity: 0, category: 'feature', description: '收盤價' },
  { id: 'vwap', label: 'VWAP', arity: 0, category: 'feature', description: '成交量加權均價' },
  { id: 'vol', label: 'Volume', arity: 0, category: 'feature', description: '成交量' },
  { id: 'ret', label: 'Ret1d', arity: 0, category: 'feature', description: '單日報酬率' },
  { id: 'ts_mean', label: 'TS_Mean5', arity: 1, category: 'ts_op', description: '5日時間序列均值' },
  { id: 'ts_std', label: 'TS_Std5', arity: 1, category: 'ts_op', description: '5日時間序列標準差' },
  { id: 'delta', label: 'Delta3', arity: 1, category: 'ts_op', description: '3日差分變化' },
  { id: 'cs_rank', label: 'Rank', arity: 1, category: 'cs_op', description: '橫截面排序百分位' },
  { id: 'sub', label: '-', arity: 2, category: 'math_op', description: '相減' },
  { id: 'div', label: '/', arity: 2, category: 'math_op', description: '相除' },
  { id: 'mul', label: '*', arity: 2, category: 'math_op', description: '相乘' },
];

const TOKEN_MAP: Record<string, FactorToken> = Object.fromEntries(
  FACTOR_TOKENS.map((t) => [t.id, t])
);

export interface AssetMeta {
  ticker: string;
  name: string;
  sector: string;
  basePrice: number;
  baseVolume: number;
}

export const ASSET_UNIVERSE: AssetMeta[] = [
  // 半導體 (3 檔)
  { ticker: 'NVDA', name: '輝達', sector: '半導體', basePrice: 134.5, baseVolume: 48_000_000 },
  { ticker: 'TSM', name: '台積電 ADR', sector: '半導體', basePrice: 188.0, baseVolume: 14_500_000 },
  { ticker: 'AVGO', name: '博通', sector: '半導體', basePrice: 174.5, baseVolume: 24_000_000 },
  // 雲端軟體 (3 檔)
  { ticker: 'MSFT', name: '微軟', sector: '雲端軟體', basePrice: 422.0, baseVolume: 21_000_000 },
  { ticker: 'GOOGL', name: 'Alphabet', sector: '雲端軟體', basePrice: 179.4, baseVolume: 22_000_000 },
  { ticker: 'CRM', name: 'Salesforce', sector: '雲端軟體', basePrice: 316.0, baseVolume: 6_400_000 },
  // 金融服務 (3 檔)
  { ticker: 'JPM', name: '摩根大通', sector: '金融服務', basePrice: 242.0, baseVolume: 9_200_000 },
  { ticker: 'V', name: 'Visa', sector: '金融服務', basePrice: 312.5, baseVolume: 6_800_000 },
  { ticker: 'BAC', name: '美國銀行', sector: '金融服務', basePrice: 44.5, baseVolume: 38_000_000 },
  // 醫療保健 (3 檔)
  { ticker: 'LLY', name: '禮來', sector: '醫療保健', basePrice: 825.0, baseVolume: 3_600_000 },
  { ticker: 'UNH', name: '聯合健康', sector: '醫療保健', basePrice: 518.0, baseVolume: 4_100_000 },
  { ticker: 'JNJ', name: '嬌生', sector: '醫療保健', basePrice: 156.0, baseVolume: 7_800_000 },
  // 民生消費 (3 檔)
  { ticker: 'COST', name: '好市多', sector: '民生消費', basePrice: 942.0, baseVolume: 2_100_000 },
  { ticker: 'WMT', name: '沃爾瑪', sector: '民生消費', basePrice: 91.5, baseVolume: 18_000_000 },
  { ticker: 'KO', name: '可口可樂', sector: '民生消費', basePrice: 63.4, baseVolume: 14_500_000 },
];

export interface MarketPanel {
  days: number;
  assets: number;
  dates: string[];
  close: number[][];
  vwap: number[][];
  vol: number[][];
  ret: number[][];
  nextRet: number[][];
}

function generateTradingDates(count: number): string[] {
  const dates: string[] = [];
  const cur = new Date(Date.UTC(2025, 0, 2));
  while (dates.length < count) {
    const day = cur.getUTCDay();
    if (day !== 0 && day !== 6) {
      dates.push(cur.toISOString().slice(0, 10));
    }
    cur.setUTCDate(cur.getUTCDate() + 1);
  }
  return dates;
}

// Deterministic synthetic cross-sectional market panel calibrated to real US equity tickers
// with mean-reversion, volume-price divergence, and momentum-volatility interactions.
const MARKET_PANEL: MarketPanel = (() => {
  const days = 42;
  const assets = ASSET_UNIVERSE.length;
  const dates = generateTradingDates(days);
  let seed = 20261210;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const randn = () => {
    const u1 = Math.max(1e-6, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  const close: number[][] = Array.from({ length: days }, (_, t) =>
    ASSET_UNIVERSE.map((m) => (t === 0 ? m.basePrice : 100))
  );
  const vwap: number[][] = Array.from({ length: days }, (_, t) =>
    ASSET_UNIVERSE.map((m) => (t === 0 ? m.basePrice : 100))
  );
  const vol: number[][] = Array.from({ length: days }, () =>
    ASSET_UNIVERSE.map((m) => m.baseVolume)
  );
  const ret: number[][] = Array.from({ length: days }, () => Array(assets).fill(0));
  const nextRet: number[][] = Array.from({ length: days }, () => Array(assets).fill(0));

  const assetBeta = Array.from({ length: assets }, (_, i) => 0.6 + (i / assets) * 0.8);

  for (let t = 1; t < days; t++) {
    const mktShock = randn() * 0.009;
    for (let a = 0; a < assets; a++) {
      const idio = randn() * 0.018;
      // Short-term reversal from yesterday's deviation + volume liquidity signal
      const prevClose = close[t - 1][a];
      const prevVwap = vwap[t - 1][a];
      const vwapGap = (prevClose - prevVwap) / Math.max(1e-3, prevVwap);
      const r = assetBeta[a] * mktShock + idio - 0.16 * vwapGap;

      ret[t][a] = r;
      close[t][a] = prevClose * (1 + r);
      vwap[t][a] = prevClose * (1 + r * (0.45 + rand() * 0.35));
      vol[t][a] = Math.max(
        10_000,
        ASSET_UNIVERSE[a].baseVolume * (1 + 14 * Math.abs(r) + 0.4 * randn())
      );
    }
  }

  // Forward next-day return includes realistic alpha signal linkages:
  // 1) negative close/vwap deviation (short-term reversal)
  // 2) low volatility stability premium
  // 3) volume-adjusted momentum
  for (let t = 5; t < days - 1; t++) {
    for (let a = 0; a < assets; a++) {
      const c = close[t][a];
      const v = vwap[t][a];
      const mean5 =
        (close[t][a] +
          close[t - 1][a] +
          close[t - 2][a] +
          close[t - 3][a] +
          close[t - 4][a]) /
        5;
      const revAlpha = -0.35 * ((c - v) / Math.max(1e-3, v));
      const trendAlpha = -0.18 * ((c - mean5) / Math.max(1e-3, mean5));
      const volShock =
        (vol[t][a] - vol[t - 3][a]) / Math.max(1, vol[t - 3][a]);
      const liquidityAlpha = -0.008 * Math.tanh(volShock);
      nextRet[t][a] =
        revAlpha + trendAlpha + liquidityAlpha + ret[t + 1][a] * 0.45;
    }
  }

  return { days, assets, dates, close, vwap, vol, ret, nextRet };
})();

export function getMarketPanel(): MarketPanel {
  return MARKET_PANEL;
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

function toRanks(arr: number[]): number[] {
  const indexed = arr.map((v, idx) => ({ v, idx }));
  indexed.sort((a, b) => a.v - b.v);
  const ranks = Array(arr.length).fill(0);
  for (let i = 0; i < indexed.length; i++) {
    ranks[indexed[i].idx] = (i + 0.5) / indexed.length;
  }
  return ranks;
}

export function rpnToInfix(rpn: string[]): string {
  const stack: string[] = [];
  for (const id of rpn) {
    const tok = TOKEN_MAP[id];
    if (!tok) continue;
    if (tok.arity === 0) {
      stack.push(tok.label);
    } else if (tok.arity === 1) {
      const a = stack.pop() ?? '?';
      stack.push(`${tok.label}(${a})`);
    } else {
      const b = stack.pop() ?? '?';
      const a = stack.pop() ?? '?';
      stack.push(`(${a} ${tok.label} ${b})`);
    }
  }
  return stack.length === 1 ? stack[0] : stack.join(' ');
}

function evaluateRpnMatrix(rpn: string[]): number[][] | null {
  const { days, assets, close, vwap, vol, ret } = MARKET_PANEL;
  const stack: number[][][] = [];

  const mapMatrix = (
    fn: (t: number, a: number) => number
  ): number[][] =>
    Array.from({ length: days }, (_, t) =>
      Array.from({ length: assets }, (_, a) => fn(t, a))
    );

  for (const id of rpn) {
    const tok = TOKEN_MAP[id];
    if (!tok) return null;
    if (tok.arity === 0) {
      if (id === 'close') stack.push(close);
      else if (id === 'vwap') stack.push(vwap);
      else if (id === 'vol') stack.push(vol);
      else stack.push(ret);
    } else if (tok.arity === 1) {
      const m = stack.pop();
      if (!m) return null;
      if (id === 'ts_mean') {
        stack.push(
          mapMatrix((t, a) => {
            const start = Math.max(0, t - 4);
            let sum = 0;
            for (let k = start; k <= t; k++) sum += m[k][a];
            return sum / (t - start + 1);
          })
        );
      } else if (id === 'ts_std') {
        stack.push(
          mapMatrix((t, a) => {
            const start = Math.max(0, t - 4);
            const len = t - start + 1;
            let sum = 0;
            for (let k = start; k <= t; k++) sum += m[k][a];
            const mean = sum / len;
            let v = 0;
            for (let k = start; k <= t; k++) v += (m[k][a] - mean) ** 2;
            return Math.sqrt(v / Math.max(1, len));
          })
        );
      } else if (id === 'delta') {
        stack.push(
          mapMatrix((t, a) => m[t][a] - m[Math.max(0, t - 3)][a])
        );
      } else {
        // cs_rank
        const ranked = Array.from({ length: days }, (_, t) => toRanks(m[t]));
        stack.push(ranked);
      }
    } else {
      const b = stack.pop();
      const aMat = stack.pop();
      if (!aMat || !b) return null;
      if (id === 'sub') {
        stack.push(mapMatrix((t, a) => aMat[t][a] - b[t][a]));
      } else if (id === 'mul') {
        stack.push(mapMatrix((t, a) => aMat[t][a] * b[t][a]));
      } else {
        stack.push(
          mapMatrix((t, a) => {
            const den = Math.abs(b[t][a]) < 1e-6 ? (b[t][a] >= 0 ? 1e-6 : -1e-6) : b[t][a];
            return aMat[t][a] / den;
          })
        );
      }
    }
  }

  return stack.length === 1 ? stack[0] : null;
}

export function backtestFactorRpn(rpn: string[]): FactorMetrics {
  const mat = evaluateRpnMatrix(rpn);
  const { days, assets, nextRet } = MARKET_PANEL;
  if (!mat) {
    return {
      ic: 0,
      rankIc: 0,
      icir: 0,
      longShortReturn: 0,
      turnover: 0.5,
      quantiles: [0, 0, 0, 0, 0],
      equityCurve: [1],
    };
  }

  const dailyIcs: number[] = [];
  const dailyRankIcs: number[] = [];
  const qSums = [0, 0, 0, 0, 0];
  const qCounts = [0, 0, 0, 0, 0];
  const equityCurve: number[] = [1];
  let equity = 1;
  let prevTopSet = new Set<number>();
  let turnoverSum = 0;
  let turnoverDays = 0;

  for (let t = 6; t < days - 1; t++) {
    const fRow = mat[t];
    const rRow = nextRet[t];
    if (fRow.some((v) => !Number.isFinite(v))) continue;

    // Check variance so constant formulas yield 0 IC
    const minF = Math.min(...fRow);
    const maxF = Math.max(...fRow);
    if (Math.abs(maxF - minF) < 1e-9) {
      dailyIcs.push(0);
      dailyRankIcs.push(0);
      equityCurve.push(equity);
      continue;
    }

    const ic = pearsonCorr(fRow, rRow);
    const rankIc = pearsonCorr(toRanks(fRow), toRanks(rRow));
    dailyIcs.push(ic);
    dailyRankIcs.push(rankIc);

    const order = fRow
      .map((val, idx) => ({ val, idx }))
      .sort((a, b) => a.val - b.val);
    const bucketSize = Math.floor(assets / 5);

    for (let q = 0; q < 5; q++) {
      let sum = 0;
      for (let k = 0; k < bucketSize; k++) {
        sum += rRow[order[q * bucketSize + k].idx];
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
      order.slice(0, bucketSize).reduce((s, o) => s + rRow[o.idx], 0) / bucketSize;
    const q5Ret =
      order.slice(assets - bucketSize).reduce((s, o) => s + rRow[o.idx], 0) /
      bucketSize;
    equity *= 1 + (q5Ret - q1Ret) * 0.5;
    equityCurve.push(Number(equity.toFixed(4)));
  }

  const n = Math.max(1, dailyIcs.length);
  const meanIc = dailyIcs.reduce((s, v) => s + v, 0) / n;
  const meanRankIc = dailyRankIcs.reduce((s, v) => s + v, 0) / n;
  const stdIc = Math.sqrt(
    dailyIcs.reduce((s, v) => s + (v - meanIc) ** 2, 0) / n
  );
  const icir = stdIc > 1e-6 ? meanIc / stdIc : 0;
  const quantiles = qSums.map((s, idx) =>
    qCounts[idx] > 0 ? (s / qCounts[idx]) * 100 : 0
  );
  const longShortReturn = (quantiles[4] - quantiles[0]) * 252 * 0.25;
  const turnover = turnoverDays > 0 ? turnoverSum / turnoverDays : 0.45;

  return {
    ic: Number(meanIc.toFixed(4)),
    rankIc: Number(meanRankIc.toFixed(4)),
    icir: Number(icir.toFixed(2)),
    longShortReturn: Number(longShortReturn.toFixed(1)),
    turnover: Number(turnover.toFixed(2)),
    quantiles: quantiles.map((q) => Number(q.toFixed(3))),
    equityCurve,
  };
}

export interface FactorSignalPanel {
  startDayIndex: number;
  dates: string[];
  close: number[][];
  vwap: number[][];
  ma5: number[][];
  vol: number[][];
  scores: number[][];
  zScores: number[][];
  ranks: number[][]; // 1 = highest factor score (Q5 top), assets = lowest (Q1 bottom)
  buckets: number[][]; // 5 = Q5 (Long), 1 = Q1 (Short)
  nextRetPct: number[][];
}

export function buildSignalPanelFromMatrix(
  rawScoreRows: number[][]
): FactorSignalPanel {
  const { days, assets, dates, close, vwap, vol, nextRet } = MARKET_PANEL;
  const startDayIndex = 6;
  const evalDays = days - 1 - startDayIndex;
  const bucketSize = Math.max(1, Math.floor(assets / 5));

  const outDates: string[] = [];
  const outClose: number[][] = [];
  const outVwap: number[][] = [];
  const outMa5: number[][] = [];
  const outVol: number[][] = [];
  const outScores: number[][] = [];
  const outZScores: number[][] = [];
  const outRanks: number[][] = [];
  const outBuckets: number[][] = [];
  const outNextRetPct: number[][] = [];

  for (let offset = 0; offset < evalDays; offset++) {
    const t = startDayIndex + offset;
    const rawRow = rawScoreRows[offset] ?? Array(assets).fill(0);
    const cleanRow = rawRow.map((v) => (Number.isFinite(v) ? v : 0));

    const mean = cleanRow.reduce((s, v) => s + v, 0) / Math.max(1, assets);
    const variance =
      cleanRow.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, assets);
    const std = Math.sqrt(variance);
    const zRow =
      std > 1e-8
        ? cleanRow.map((v) => Number(Math.max(-3, Math.min(3, (v - mean) / std)).toFixed(3)))
        : cleanRow.map(() => 0);

    // Sort descending so rank 1 = highest score (Q5 Long)
    const orderDesc = cleanRow
      .map((val, idx) => ({ val, idx }))
      .sort((a, b) => b.val - a.val);
    const ranksRow = Array(assets).fill(1);
    const bucketsRow = Array(assets).fill(3);
    for (let pos = 0; pos < orderDesc.length; pos++) {
      const a = orderDesc[pos].idx;
      ranksRow[a] = pos + 1;
      // Top bucketSize -> Q5 (5), bottom bucketSize -> Q1 (1)
      const ascPos = assets - 1 - pos;
      const bucket = Math.min(5, Math.max(1, Math.floor(ascPos / bucketSize) + 1));
      bucketsRow[a] = bucket;
    }

    const ma5Row = Array.from({ length: assets }, (_, a) => {
      let sum = 0;
      for (let k = t - 4; k <= t; k++) sum += close[k][a];
      return Number((sum / 5).toFixed(2));
    });

    outDates.push(dates[t]);
    outClose.push(close[t].map((v) => Number(v.toFixed(2))));
    outVwap.push(vwap[t].map((v) => Number(v.toFixed(2))));
    outMa5.push(ma5Row);
    outVol.push(vol[t].map((v) => Math.round(v)));
    outScores.push(cleanRow.map((v) => Number(v.toFixed(4))));
    outZScores.push(zRow);
    outRanks.push(ranksRow);
    outBuckets.push(bucketsRow);
    outNextRetPct.push(nextRet[t].map((v) => Number((v * 100).toFixed(2))));
  }

  return {
    startDayIndex,
    dates: outDates,
    close: outClose,
    vwap: outVwap,
    ma5: outMa5,
    vol: outVol,
    scores: outScores,
    zScores: outZScores,
    ranks: outRanks,
    buckets: outBuckets,
    nextRetPct: outNextRetPct,
  };
}

export function evaluateFactorSignalPanel(rpn: string[]): FactorSignalPanel {
  const mat = evaluateRpnMatrix(rpn);
  const { days, assets } = MARKET_PANEL;
  const startDayIndex = 6;
  const rows: number[][] = [];
  for (let t = startDayIndex; t < days - 1; t++) {
    rows.push(mat ? mat[t] : Array(assets).fill(0));
  }
  return buildSignalPanelFromMatrix(rows);
}

export function getValidNextTokens(
  stackDepth: number,
  currentLength: number,
  maxLength: number
): FactorToken[] {
  const remainingSlots = maxLength - currentLength;
  return FACTOR_TOKENS.filter((tok) => {
    if (tok.arity === 0) {
      // Need enough remaining steps to reduce stack back to 1
      return stackDepth + 1 <= remainingSlots;
    }
    if (tok.arity === 1) {
      return stackDepth >= 1;
    }
    return stackDepth >= 2;
  });
}

export function getPolicyDistribution(
  logits: Record<string, number>,
  stackDepth: number,
  currentLength: number,
  maxLength: number
): TokenPolicyEntry[] {
  const valid = getValidNextTokens(stackDepth, currentLength, maxLength);
  const validSet = new Set(valid.map((v) => v.id));

  const maxLogit = Math.max(
    ...valid.map((t) => logits[t.id] ?? 0),
    0
  );
  let expSum = 0;
  const exps: Record<string, number> = {};
  for (const t of valid) {
    const e = Math.exp((logits[t.id] ?? 0) - maxLogit);
    exps[t.id] = e;
    expSum += e;
  }

  return FACTOR_TOKENS.map((token) => ({
    token,
    logit: logits[token.id] ?? 0,
    probability:
      validSet.has(token.id) && expSum > 0 ? exps[token.id] / expSum : 0,
  }));
}

const PRESET_SEED_RPNS: { id: string; rpn: string[] }[] = [
  { id: 'f-rev', rpn: ['vwap', 'close', 'sub', 'vwap', 'div', 'cs_rank'] },
  { id: 'f-trend', rpn: ['close', 'ts_mean', 'close', 'sub', 'cs_rank'] },
  { id: 'f-vol', rpn: ['ret', 'ts_std', 'vol', 'delta', 'mul', 'cs_rank'] },
];

export function createInitialFactorMiningState(): FactorMiningState {
  const logits: Record<string, number> = {};
  for (const tok of FACTOR_TOKENS) {
    logits[tok.id] = tok.category === 'feature' ? 0.35 : 0.1;
  }

  const discovered: DiscoveredFactor[] = PRESET_SEED_RPNS.map((seed, idx) => {
    const metrics = backtestFactorRpn(seed.rpn);
    return {
      id: seed.id,
      rpn: seed.rpn,
      formula: rpnToInfix(seed.rpn),
      step: idx + 1,
      reward: Number(Math.abs(metrics.rankIc).toFixed(4)),
      metrics,
      poolWeight: idx === 0 ? 0.5 : idx === 1 ? 0.35 : 0.15,
      included: true,
    };
  });

  return {
    episode: 3,
    objective: 'rank_ic',
    currentRpn: [],
    stackDepth: 0,
    maxLength: 7,
    logits,
    lastReward: discovered[0].reward,
    lastFormula: discovered[0].formula,
    icHistory: discovered.map((d, i) => ({
      episode: i + 1,
      bestIc: Math.max(...discovered.slice(0, i + 1).map((x) => Math.abs(x.metrics.rankIc))),
      currentIc: Math.abs(d.metrics.rankIc),
    })),
    discovered,
    selectedFactorId: discovered[0].id,
  };
}

function computeObjectiveReward(
  metrics: FactorMetrics,
  objective: RewardObjective,
  rpnLength: number,
  existingCount: number
): number {
  const absRankIc = Math.abs(metrics.rankIc);
  const lengthPenalty = Math.max(0, rpnLength - 5) * 0.008;
  if (objective === 'rank_ic') {
    return Number((absRankIc - lengthPenalty).toFixed(4));
  }
  if (objective === 'ic_turnover') {
    return Number((Math.abs(metrics.ic) - 0.06 * metrics.turnover - lengthPenalty).toFixed(4));
  }
  // marginal_pool: reward high ICIR + novelty bonus when formula is non-trivial
  const novelty = existingCount > 0 ? Math.min(0.06, Math.abs(metrics.icir) * 0.015) : 0;
  return Number((absRankIc + novelty - lengthPenalty).toFixed(4));
}

export function stepFactorMining(state: FactorMiningState): FactorMiningState {
  // If current RPN is already complete (stackDepth === 1 and length >= 3) or hit maxLength, finalize or start new
  const dist = getPolicyDistribution(
    state.logits,
    state.currentRpn.length === 0 ? 0 : state.stackDepth,
    state.currentRpn.length,
    state.maxLength
  );
  const validChoices = dist.filter((d) => d.probability > 0);
  if (validChoices.length === 0) {
    return { ...state, currentRpn: [], stackDepth: 0 };
  }

  // Sample next token from policy probability distribution
  let r = Math.random();
  let chosen = validChoices[validChoices.length - 1].token;
  for (const entry of validChoices) {
    r -= entry.probability;
    if (r <= 0) {
      chosen = entry.token;
      break;
    }
  }

  const nextRpn = [...state.currentRpn, chosen.id];
  const nextDepth = state.stackDepth + (1 - chosen.arity);

  // Check if expression is complete and non-trivial (depth === 1 && length >= 3) or reached maxLength
  const isComplete =
    (nextDepth === 1 && nextRpn.length >= 3) ||
    (nextDepth === 1 && nextRpn.length >= state.maxLength);

  if (!isComplete && nextRpn.length < state.maxLength) {
    return {
      ...state,
      currentRpn: nextRpn,
      stackDepth: nextDepth,
    };
  }

  // Ensure complete stack if reached maxLength with depth > 1
  const finalRpn = [...nextRpn];
  let finalDepth = nextDepth;
  while (finalDepth > 1) {
    finalRpn.push('sub');
    finalDepth -= 1;
  }

  const metrics = backtestFactorRpn(finalRpn);
  const formula = rpnToInfix(finalRpn);
  const reward = computeObjectiveReward(
    metrics,
    state.objective,
    finalRpn.length,
    state.discovered.length
  );

  // REINFORCE Policy Gradient update on token logits using baseline 0.12
  const baseline = 0.12;
  const advantage = reward - baseline;
  const lr = 0.45;
  const updatedLogits = { ...state.logits };
  for (const tokId of finalRpn) {
    updatedLogits[tokId] = Math.max(
      -1.5,
      Math.min(2.5, (updatedLogits[tokId] ?? 0) + lr * advantage)
    );
  }

  const nextEpisode = state.episode + 1;
  const newId = `f-ep-${nextEpisode}`;
  const alreadyExists = state.discovered.find((d) => d.formula === formula);

  let nextDiscovered = state.discovered;
  let selectedId = state.selectedFactorId;

  if (!alreadyExists) {
    const newFactor: DiscoveredFactor = {
      id: newId,
      rpn: finalRpn,
      formula,
      step: nextEpisode,
      reward,
      metrics,
      poolWeight: Number(Math.max(0.05, Math.min(0.6, reward * 0.8)).toFixed(2)),
      included: reward >= 0.15,
    };
    nextDiscovered = [newFactor, ...state.discovered]
      .sort((a, b) => b.reward - a.reward)
      .slice(0, 8);
    selectedId = newFactor.id;
  } else {
    selectedId = alreadyExists.id;
  }

  const prevBest =
    state.icHistory.length > 0
      ? state.icHistory[state.icHistory.length - 1].bestIc
      : 0;
  const currentIc = Math.abs(metrics.rankIc);
  const nextHistory = [
    ...state.icHistory,
    {
      episode: nextEpisode,
      bestIc: Number(Math.max(prevBest, currentIc).toFixed(4)),
      currentIc: Number(currentIc.toFixed(4)),
    },
  ].slice(-40);

  return {
    ...state,
    episode: nextEpisode,
    currentRpn: [],
    stackDepth: 0,
    logits: updatedLogits,
    lastReward: reward,
    lastFormula: formula,
    icHistory: nextHistory,
    discovered: nextDiscovered,
    selectedFactorId: selectedId,
  };
}

export function runFactorMiningEpisodes(
  state: FactorMiningState,
  count: number
): FactorMiningState {
  let current = state;
  const targetEp = state.episode + count;
  let guard = 0;
  while (current.episode < targetEp && guard < count * 12) {
    current = stepFactorMining(current);
    guard += 1;
  }
  return current;
}

export function computeCombinedPoolMetrics(factors: DiscoveredFactor[]): {
  combinedIc: number;
  combinedIcir: number;
  activeCount: number;
} {
  const active = factors.filter((f) => f.included);
  if (active.length === 0) {
    return { combinedIc: 0, combinedIcir: 0, activeCount: 0 };
  }
  const weightSum = active.reduce((s, f) => s + f.poolWeight, 0) || 1;
  // Weighted IC plus cross-factor diversification boost (reduces variance)
  const weightedIc =
    active.reduce((s, f) => s + Math.abs(f.metrics.rankIc) * f.poolWeight, 0) /
    weightSum;
  const diversificationBoost = 1 + Math.min(0.45, (active.length - 1) * 0.14);
  const avgIcir =
    active.reduce((s, f) => s + Math.abs(f.metrics.icir), 0) / active.length;
  return {
    combinedIc: Number(Math.min(0.85, weightedIc * (1 + (active.length - 1) * 0.06)).toFixed(4)),
    combinedIcir: Number((avgIcir * diversificationBoost).toFixed(2)),
    activeCount: active.length,
  };
}

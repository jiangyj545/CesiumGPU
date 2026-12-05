import { bufferPoint, type BufferPolygon } from './BufferAnalysis';

/**
 * GnssDisplacement —— GNSS 地表位移时序分析与风险预警（纯计算、确定性）。
 *
 * 大白话：每个监测站每天记录它往东、往北、往上下挪了多少；把这些记录画成随时间的曲线，
 * 用一条直线去拟合就得到「每天挪几毫米」（速率），再用一条抛物线去拟合就得到「越挪越快
 * 的程度」（加速度）。速率或加速度超过阈值就升级预警，并在站点周围画三级同心影响区。
 *
 * 专业术语：
 * - **位移时序**（displacement time series）：ENU（East / North / Up）局地坐标下的三维位移
 *   `dx / dy / dz`（米），时间 `t`（天，相对任一历元）。
 * - **速率**（velocity，mm/天）：每个分量对时间做**最小二乘线性回归**的斜率
 *   v = Σ(t−t̄)(d−d̄) / Σ(t−t̄)²；水平速率 = hypot(vE, vN)。
 * - **加速度**（acceleration，mm/天²）：d = b0 + b1·τ + b2·τ²（τ = t − t̄）的二次最小二乘拟合，
 *   a = 2·b2；水平加速度 = hypot(aE, aN)。
 * - **累计位移**（cumulative）：末样本 − 首样本（mm）。
 * - **风险分级**：速率分级与加速度分级取较高者——stable / watch / warning / critical。
 * - **影响区**（influence zone）：以站心为圆心的同心圆（`bufferPoint` 解析圆），半径 = 基准
 *   半径 × 倍数 [1, 3, 6]，面积比 1 : 9 : 36。
 *
 * 所有函数不依赖 Date / 随机数；模拟时序用线性同余发生器（LCG）种子化，同参数逐位相同。
 */

/** 单期位移样本：`t` 天，`dx / dy / dz` 米（ENU）。 */
export interface GnssSample {
  /** 观测时刻（天，相对任意基准；单调不减）。 */
  t: number;
  /** 东向位移（**米**；速率输出为 mm/天，函数内部 ×1000 换算）。 */
  dx: number;
  /** 北向位移（米）。 */
  dy: number;
  /** 天顶向位移（米）。 */
  dz: number;
}

/** 监测站：位置 + 位移时序。 */
export interface GnssStation {
  id: string;
  /** 经度（度）。 */
  lon: number;
  /** 纬度（度）。 */
  lat: number;
  /** 位移时序（按 t 升序；≥ 3 期才能算加速度）。 */
  history: GnssSample[];
  /** 可选名称。 */
  name?: string;
}

/** 风险等级（由低到高）。 */
export type RiskLevel = 'stable' | 'watch' | 'warning' | 'critical';
/** 风险等级顺序表（索引 = 严重度）。 */
export const RISK_LEVELS: readonly RiskLevel[] = ['stable', 'watch', 'warning', 'critical'];

/** 风险阈值（缺省值按「90 天观测窗」的滑坡监测量级设定）。 */
export interface RiskThresholds {
  /** 水平速率 watch / warning / critical 阈值（mm/天，≥ 即入级）。 */
  watchMmPerDay: number;
  warningMmPerDay: number;
  criticalMmPerDay: number;
  /** 水平加速度 watch / warning / critical 阈值（mm/天²，|a| ≥ 即入级）。 */
  watchAccelMmPerDay2: number;
  warningAccelMmPerDay2: number;
  criticalAccelMmPerDay2: number;
}

export const DEFAULT_RISK_THRESHOLDS: Readonly<RiskThresholds> = Object.freeze({
  watchMmPerDay: 1,
  warningMmPerDay: 3,
  criticalMmPerDay: 8,
  watchAccelMmPerDay2: 0.02,
  warningAccelMmPerDay2: 0.05,
  criticalAccelMmPerDay2: 0.15,
});

/** 三维向量结果（E / N / U 分量 + 水平模长）。 */
export interface Vector3Mm {
  e: number;
  n: number;
  u: number;
  horizontal: number;
}

function horizontalOf(e: number, n: number): number {
  return Math.hypot(e, n);
}

function validateHistory(history: readonly GnssSample[] | undefined, what: string, minSamples: number): void {
  if (!Array.isArray(history) || history.length < minSamples) {
    throw new RangeError(`${what}: 至少需要 ${minSamples} 期位移样本，收到 ${history ? history.length : 0}`);
  }
  for (const s of history) {
    if (!s || !Number.isFinite(s.t) || !Number.isFinite(s.dx) || !Number.isFinite(s.dy) || !Number.isFinite(s.dz)) {
      throw new RangeError(`${what}: 样本含非有限值 ${JSON.stringify(s)}`);
    }
  }
}

/** 时间均值（天）。 */
function meanT(history: readonly GnssSample[]): number {
  let t = 0;
  for (const s of history) t += s.t;
  return t / history.length;
}

/**
 * 线性回归速率（mm/天）：各分量对时间的最小二乘斜率。
 * @returns E / N / U 分量速率与水平模长
 */
export function computeVelocity(history: readonly GnssSample[]): Vector3Mm {
  validateHistory(history, 'computeVelocity', 2);
  const tbar = meanT(history);
  let stt = 0;
  for (const s of history) stt += (s.t - tbar) * (s.t - tbar);
  if (!(stt > 0)) throw new Error('computeVelocity: 时间全部相同，无法回归');
  const sums = [0, 0, 0];
  const means = [0, 0, 0];
  for (const s of history) {
    means[0] += s.dx;
    means[1] += s.dy;
    means[2] += s.dz;
  }
  for (let k = 0; k < 3; k++) means[k] /= history.length;
  for (const s of history) {
    const dt = s.t - tbar;
    sums[0] += dt * (s.dx - means[0]);
    sums[1] += dt * (s.dy - means[1]);
    sums[2] += dt * (s.dz - means[2]);
  }
  const e = (sums[0] / stt) * 1000;
  const n = (sums[1] / stt) * 1000;
  const u = (sums[2] / stt) * 1000;
  return { e, n, u, horizontal: horizontalOf(e, n) };
}

/** 三对角对称正定方程组高斯消元（部分主元）；`A` 3×3 行主序，`b` 右端，原地解出 `x`。 */
function solve3(a: number[], b: number[]): number[] {
  const n = 3;
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(a[r * n + col]) > Math.abs(a[piv * n + col])) piv = r;
    if (Math.abs(a[piv * n + col]) < 1e-300) throw new Error('computeAcceleration: 最小二乘法方程奇异（时间取值不足 3 个）');
    if (piv !== col) {
      for (let k = 0; k < n; k++) {
        const tmp = a[col * n + k];
        a[col * n + k] = a[piv * n + k];
        a[piv * n + k] = tmp;
      }
      const tb = b[col];
      b[col] = b[piv];
      b[piv] = tb;
    }
    for (let r = col + 1; r < n; r++) {
      const f = a[r * n + col] / a[col * n + col];
      if (f === 0) continue;
      for (let k = col; k < n; k++) a[r * n + k] -= f * a[col * n + k];
      b[r] -= f * b[col];
    }
  }
  const x = [0, 0, 0];
  for (let r = n - 1; r >= 0; r--) {
    let s = b[r];
    for (let k = r + 1; k < n; k++) s -= a[r * n + k] * x[k];
    x[r] = s / a[r * n + r];
  }
  return x;
}

/**
 * 加速度（mm/天²）：d = b0 + b1·τ + b2·τ² 的二次最小二乘拟合，a = 2·b2（τ = t − t̄）。
 * 线性速率 v̄（全窗口平均）≈ b1，与 {@link computeVelocity} 一致。
 * @returns E / N / U 分量加速度与水平模长
 */
export function computeAcceleration(history: readonly GnssSample[]): Vector3Mm {
  validateHistory(history, 'computeAcceleration', 3);
  const tbar = meanT(history);
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  let s4 = 0;
  for (const s of history) {
    const tau = s.t - tbar;
    const tau2 = tau * tau;
    s0 += 1;
    s1 += tau;
    s2 += tau2;
    s3 += tau2 * tau;
    s4 += tau2 * tau2;
  }
  const rhs = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (const s of history) {
    const tau = s.t - tbar;
    rhs[0][0] += s.dx;
    rhs[1][0] += s.dy;
    rhs[2][0] += s.dz;
    rhs[0][1] += tau * s.dx;
    rhs[1][1] += tau * s.dy;
    rhs[2][1] += tau * s.dz;
    rhs[0][2] += tau * tau * s.dx;
    rhs[1][2] += tau * tau * s.dy;
    rhs[2][2] += tau * tau * s.dz;
  }
  const comps: number[] = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const x = solve3([s0, s1, s2, s1, s2, s3, s2, s3, s4], [rhs[c][0], rhs[c][1], rhs[c][2]]);
    comps[c] = 2 * x[2] * 1000;
  }
  const e = comps[0];
  const n = comps[1];
  const u = comps[2];
  return { e, n, u, horizontal: horizontalOf(e, n) };
}

/** 累计位移（mm）：末样本 − 首样本。 */
export function cumulativeDisplacement(history: readonly GnssSample[]): Vector3Mm {
  validateHistory(history, 'cumulativeDisplacement', 1);
  const first = history[0];
  const last = history[history.length - 1];
  const e = (last.dx - first.dx) * 1000;
  const n = (last.dy - first.dy) * 1000;
  const u = (last.dz - first.dz) * 1000;
  return { e, n, u, horizontal: horizontalOf(e, n) };
}

function validateThresholds(thresholds: RiskThresholds, what: string): void {
  const vals = [
    thresholds.watchMmPerDay, thresholds.warningMmPerDay, thresholds.criticalMmPerDay,
    thresholds.watchAccelMmPerDay2, thresholds.warningAccelMmPerDay2, thresholds.criticalAccelMmPerDay2,
  ];
  if (!vals.every((v) => Number.isFinite(v) && v >= 0)) {
    throw new RangeError(`${what}: 阈值须为 ≥ 0 的有限数，收到 ${JSON.stringify(thresholds)}`);
  }
  if (!(thresholds.watchMmPerDay <= thresholds.warningMmPerDay && thresholds.warningMmPerDay <= thresholds.criticalMmPerDay)) {
    throw new RangeError(`${what}: 速率阈值须递增，收到 ${JSON.stringify(thresholds)}`);
  }
  if (!(thresholds.watchAccelMmPerDay2 <= thresholds.warningAccelMmPerDay2 && thresholds.warningAccelMmPerDay2 <= thresholds.criticalAccelMmPerDay2)) {
    throw new RangeError(`${what}: 加速度阈值须递增，收到 ${JSON.stringify(thresholds)}`);
  }
}

/** 数值落在哪一级：`< watch` 0，`≥ watch` 1，`≥ warning` 2，`≥ critical` 3。 */
function levelOf(value: number, watch: number, warning: number, critical: number): number {
  if (value >= critical) return 3;
  if (value >= warning) return 2;
  if (value >= watch) return 1;
  return 0;
}

/**
 * 风险分级：水平速率分级与水平加速度分级取较高者（阈值「≥ 即入级」）。
 * @param velocityMmPerDay 水平速率（取绝对值）
 * @param accelerationMmPerDay2 水平加速度（取绝对值）
 */
export function classifyRisk(
  velocityMmPerDay: number,
  accelerationMmPerDay2: number,
  thresholds: RiskThresholds = DEFAULT_RISK_THRESHOLDS,
): RiskLevel {
  if (!Number.isFinite(velocityMmPerDay) || !Number.isFinite(accelerationMmPerDay2)) {
    throw new RangeError(`classifyRisk: 速率 / 加速度须为有限数，收到 ${velocityMmPerDay} / ${accelerationMmPerDay2}`);
  }
  validateThresholds(thresholds, 'classifyRisk');
  const v = Math.abs(velocityMmPerDay);
  const a = Math.abs(accelerationMmPerDay2);
  const lv = levelOf(v, thresholds.watchMmPerDay, thresholds.warningMmPerDay, thresholds.criticalMmPerDay);
  const la = levelOf(a, thresholds.watchAccelMmPerDay2, thresholds.warningAccelMmPerDay2, thresholds.criticalAccelMmPerDay2);
  return RISK_LEVELS[Math.max(lv, la)];
}

/** 一级影响区。 */
export interface InfluenceZone {
  /** 级别 0 = 最内圈。 */
  level: number;
  /** 半径（米）。 */
  radiusM: number;
  /** 同心圆多边形（`bufferPoint` 解析圆，逆时针）。 */
  polygon: BufferPolygon;
}

/**
 * 三级同心影响区：半径 = `radiusM` × `zones[k]`（缺省 100 m × [1, 3, 6] = 100 / 300 / 600 m，
 * 面积比 1 : 9 : 36），每圈 `segments` 边形。
 */
export function buildInfluenceZones(
  station: Pick<GnssStation, 'lon' | 'lat'>,
  radiusM = 100,
  zones: readonly number[] = [1, 3, 6],
  segments = 64,
): InfluenceZone[] {
  if (!station || !Number.isFinite(station.lon) || !Number.isFinite(station.lat)) {
    throw new RangeError(`buildInfluenceZones: 站点经纬度须为有限数，收到 ${JSON.stringify(station)}`);
  }
  if (!Number.isFinite(radiusM) || radiusM <= 0) {
    throw new RangeError(`buildInfluenceZones: radiusM 须为 > 0 的有限数，收到 ${radiusM}`);
  }
  if (!Array.isArray(zones) || zones.length === 0 || !zones.every((z) => Number.isFinite(z) && z > 0)) {
    throw new RangeError(`buildInfluenceZones: zones 须为正数倍数数组，收到 ${JSON.stringify(zones)}`);
  }
  for (let k = 1; k < zones.length; k++) {
    if (!(zones[k] > zones[k - 1])) throw new RangeError(`buildInfluenceZones: zones 须严格递增，收到 ${JSON.stringify(zones)}`);
  }
  return zones.map((z, k) => {
    const radius = radiusM * z;
    return { level: k, radiusM: radius, polygon: bufferPoint([station.lon, station.lat], radius, segments) };
  });
}

/** 单站评估结果。 */
export interface StationAssessment {
  station: GnssStation;
  velocity: Vector3Mm;
  acceleration: Vector3Mm;
  cumulative: Vector3Mm;
  risk: RiskLevel;
}

/** 监测网评估汇总。 */
export interface NetworkAssessment {
  stations: StationAssessment[];
  /** 各等级站数。 */
  counts: Record<RiskLevel, number>;
  /** 水平速率最大的站（null = 无站点）。 */
  worst: StationAssessment | null;
  /** 全网最高等级（null = 无站点）。 */
  networkLevel: RiskLevel | null;
  /** 平均水平速率（mm/天）。 */
  meanVelocityMmPerDay: number;
  /** 需关注的站（warning 及以上），按速率降序。 */
  attention: StationAssessment[];
}

/** 监测网评估：逐站算速率 / 加速度 / 累计 / 等级，再汇总。空数组抛错。 */
export function assessNetwork(
  stations: readonly GnssStation[],
  thresholds: RiskThresholds = DEFAULT_RISK_THRESHOLDS,
): NetworkAssessment {
  if (!Array.isArray(stations) || stations.length === 0) {
    throw new RangeError('assessNetwork: stations 不能为空');
  }
  validateThresholds(thresholds, 'assessNetwork');
  const list: StationAssessment[] = [];
  for (const station of stations) {
    if (!station || !Number.isFinite(station.lon) || !Number.isFinite(station.lat)) {
      throw new RangeError(`assessNetwork: 站点 ${station ? station.id : 'null'} 经纬度非法`);
    }
    const velocity = computeVelocity(station.history);
    const acceleration = computeAcceleration(station.history);
    const cumulative = cumulativeDisplacement(station.history);
    list.push({ station, velocity, acceleration, cumulative, risk: classifyRisk(velocity.horizontal, acceleration.horizontal, thresholds) });
  }
  const counts: Record<RiskLevel, number> = { stable: 0, watch: 0, warning: 0, critical: 0 };
  let sum = 0;
  let worst: StationAssessment | null = null;
  for (const s of list) {
    counts[s.risk]++;
    sum += s.velocity.horizontal;
    if (!worst || s.velocity.horizontal > worst.velocity.horizontal) worst = s;
  }
  const attention = list.filter((s) => RISK_LEVELS.indexOf(s.risk) >= 2).sort((a, b) => b.velocity.horizontal - a.velocity.horizontal);
  let networkLevel: RiskLevel | null = null;
  for (const s of list) {
    if (networkLevel === null || RISK_LEVELS.indexOf(s.risk) > RISK_LEVELS.indexOf(networkLevel)) networkLevel = s.risk;
  }
  return { stations: list, counts, worst, networkLevel, meanVelocityMmPerDay: sum / list.length, attention };
}

/** 模拟时序参数（全部确定性）。 */
export interface DisplacementSimSpec {
  /** 匀速速率分量（mm/天）。 */
  vE: number;
  vN: number;
  vU?: number;
  /** 加速度分量（mm/天²），缺省 0。 */
  aE?: number;
  aN?: number;
  /** 周期项振幅（mm），缺省 0。 */
  ampE?: number;
  ampN?: number;
  ampU?: number;
  /** 周期项周期（天），缺省 365.25（季节项）。 */
  periodDays?: number;
  /** 周期项初相位（度），缺省 0。 */
  phaseE?: number;
  phaseN?: number;
  phaseU?: number;
  /** 均匀噪声半幅（mm），缺省 0；LCG 种子化，逐分量独立。 */
  noiseMm?: number;
  /** LCG 种子，缺省 1。 */
  seed?: number;
}

/** 线性同余发生器：32 位状态，返回 [−1, 1) 均匀随机数（确定性）。 */
function makeLcg(seed: number): () => number {
  let state = (Math.floor(Math.abs(seed)) >>> 0) || 1;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state / 2147483648) - 1;
  };
}

/**
 * 生成确定性模拟位移时序：d(t) = v·t + ½·a·t² + A·sin(2πt/T + φ) + 噪声（毫米 → 米）。
 * @param t0Days 起始日（含）
 * @param t1Days 结束日（含；样本数 = floor((t1 − t0)/step) + 1）
 * @param stepDays 采样步长（天）
 */
export function simulateDisplacementSeries(
  spec: DisplacementSimSpec,
  t0Days: number,
  t1Days: number,
  stepDays: number,
): GnssSample[] {
  if (!spec || !Number.isFinite(spec.vE) || !Number.isFinite(spec.vN)) {
    throw new RangeError(`simulateDisplacementSeries: vE / vN 须为有限数，收到 ${JSON.stringify(spec)}`);
  }
  if (![t0Days, t1Days, stepDays].every(Number.isFinite) || stepDays <= 0 || t1Days < t0Days) {
    throw new RangeError(`simulateDisplacementSeries: 时间参数非法，收到 ${t0Days} / ${t1Days} / ${stepDays}`);
  }
  const vU = spec.vU ?? 0;
  const aE = spec.aE ?? 0;
  const aN = spec.aN ?? 0;
  const ampE = spec.ampE ?? 0;
  const ampN = spec.ampN ?? 0;
  const ampU = spec.ampU ?? 0;
  const period = spec.periodDays ?? 365.25;
  if (!(period > 0)) throw new RangeError(`simulateDisplacementSeries: periodDays 须 > 0，收到 ${period}`);
  const omega = (2 * Math.PI) / period;
  const phaseE = ((spec.phaseE ?? 0) * Math.PI) / 180;
  const phaseN = ((spec.phaseN ?? 0) * Math.PI) / 180;
  const phaseU = ((spec.phaseU ?? 0) * Math.PI) / 180;
  const noiseMm = spec.noiseMm ?? 0;
  if (!Number.isFinite(noiseMm) || noiseMm < 0) {
    throw new RangeError(`simulateDisplacementSeries: noiseMm 须为 ≥ 0 的有限数，收到 ${noiseMm}`);
  }
  const rand = makeLcg(spec.seed ?? 1);
  const count = Math.floor((t1Days - t0Days) / stepDays) + 1;
  const out: GnssSample[] = [];
  for (let k = 0; k < count; k++) {
    const t = t0Days + k * stepDays;
    const mm = (v: number, a: number, amp: number, phase: number): number =>
      v * t + 0.5 * a * t * t + amp * Math.sin(omega * t + phase) + (noiseMm > 0 ? noiseMm * rand() : 0);
    out.push({
      t,
      dx: mm(spec.vE, aE, ampE, phaseE) / 1000,
      dy: mm(spec.vN, aN, ampN, phaseN) / 1000,
      dz: mm(vU, 0, ampU, phaseU) / 1000,
    });
  }
  return out;
}

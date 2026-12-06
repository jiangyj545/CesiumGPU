/**
 * TrackExtrapolation —— 航迹运动学估计与外推（纯函数模块，无 GPU / DOM 依赖）。
 *
 * 三件事：
 * 1. {@link estimateKinematics}：取航迹末段样本，在参考点（最新点）的局部东—北切平面里做
 *    **加权最小二乘**拟合，得到参考时刻的航向 / 地速 / 转向率 / 爬升率。航向由**位置差分**
 *    得到，不读遥测 heading 字段（`trakline.json` 末点 heading=0 是遥测伪值，而位置仍在前进）。
 * 2. {@link extrapolate}：等速 + 定转向率 + 定爬升率的外推——在 WGS84 椭球上按子午圈 /
 *    卯酉圈曲率半径逐步推进（中点法，子步 ≤ 100 m），等价于沿大地线前进并按转向率改变方位。
 * 3. {@link uncertaintyCone} / {@link buildUncertaintyBand}：横向不确定半径按随机游走模型
 *    `r(t) = √(r0² + 2·D·t)` 增长（扩散项随 √t 增长），并给出锥面左右边界的经纬度点列。
 *
 * 约定：
 * - 时间戳单位 **毫秒**（与 `trakline.json` 一致），只要求严格递增。
 * - 经纬度为度、高度 / 速度为米 / 米每秒；航向 0 = 北、顺时针为正（局部 ENU）；
 *   转向率 = 航向变化率，正 = 右转（顺时针）。
 * - 坐标为 WGS84 大地经纬高；曲率半径用标准公式（a = 6378137，1/f = 298.257223563）。
 * - 全部函数为确定性纯函数，不修改入参。
 */

/** 单个航迹样本。 */
export interface TrackSample {
  /** 时间戳（毫秒），相邻样本须严格递增。 */
  time: number;
  /** 经度（度）。 */
  lon: number;
  /** 纬度（度）。 */
  lat: number;
  /** 海拔（米），缺省按 0。 */
  alt?: number;
}

/** {@link estimateKinematics} 选项。 */
export interface KinematicsOptions {
  /**
   * 参与拟合的末段样本数（含参考点）。缺省 8。
   * ≥ 5 用二次模型（常加速度，可估转向率）；3–4 只能解线性模型，转向率记 0。
   */
  windowSize?: number;
  /** 加权最小二乘的半衰期（秒）：权重 w = 0.5^(Δt / halfLifeSec)，越新的样本权重越大。缺省 6。 */
  halfLifeSec?: number;
}

/** 参考时刻（最新样本）的运动学状态。 */
export interface TrackKinematics {
  /** 参考时刻（毫秒，= 末样本 time）。 */
  t0: number;
  /** 参考位置（度 / 米）。 */
  lon0: number;
  lat0: number;
  alt0: number;
  /** 地速（米/秒，水平）。 */
  speedMps: number;
  /** 航向（弧度，0 = 北，顺时针为正）。 */
  headingRad: number;
  /** 航向（度，[0, 360)）。 */
  headingDeg: number;
  /** 转向率 dψ/dt（弧度/秒），正 = 右转。 */
  turnRateRadPerSec: number;
  /** 转向率（度/秒）。 */
  turnRateDegPerSec: number;
  /** 爬升率（米/秒）。 */
  climbRateMps: number;
  /** 局部东 / 北速度分量（米/秒）。 */
  vEastMps: number;
  vNorthMps: number;
  /** 局部东 / 北加速度分量（米/秒²，含向心与切向）。 */
  aEastMps2: number;
  aNorthMps2: number;
  /** 位置拟合的加权残差 RMSE（米）——衡量末段对该模型的可信度。 */
  fitRmseM: number;
  /** 实际参与拟合的样本数与时间跨度（秒）。 */
  sampleCount: number;
  windowSpanSec: number;
  /** 模型阶数：2 = 二次（常加速度），1 = 线性。 */
  modelOrder: 1 | 2;
}

/** 外推点。 */
export interface ExtrapolatedPoint {
  /** 距参考时刻的秒数。 */
  t: number;
  /** 绝对时间（毫秒）。 */
  time: number;
  lon: number;
  lat: number;
  alt: number;
  /** 该时刻航向（弧度，(−π, π]）。 */
  headingRad: number;
}

/** {@link extrapolate} 结果。 */
export interface ExtrapolationResult {
  /** t = 0（参考点）起，按 stepSec 等距，末点恰在 horizonSec。 */
  points: ExtrapolatedPoint[];
  /** 水平路径长（米）= 地速 × 时长（恒定，与转向无关）。 */
  pathLengthM: number;
  /** 起点到末点的三维直线位移（米）。 */
  endDisplacementM: number;
  horizonSec: number;
  stepSec: number;
}

/** {@link uncertaintyCone} 选项。 */
export interface UncertaintyOptions {
  /** 初始横向不确定（米）。缺省取 state.fitRmseM。 */
  r0M?: number;
  /** 未建模横向速度误差占 地速 的比例（缺省 0.05）。 */
  lateralVelFrac?: number;
  /** 速度误差相关时间（秒，缺省 10）。 */
  corrSec?: number;
}

/** 不确定锥左右边界（经纬度点列，与外推点一一对应）。 */
export interface UncertaintyBand {
  /** 中心线（= 外推点）。 */
  center: ExtrapolatedPoint[];
  /** 左边界（行进方向左侧 r(t) 处）。 */
  left: Array<{ lon: number; lat: number; alt: number }>;
  /** 右边界。 */
  right: Array<{ lon: number; lat: number; alt: number }>;
  /** 各点横向半径（米）。 */
  radiiM: number[];
}

/** WGS84 赤道半径（米）。 */
const WGS84_A = 6378137.0;
/** WGS84 扁率倒数。 */
const WGS84_INVERSE_F = 298.257223563;
/** WGS84 第一偏心率平方。 */
const WGS84_E2 = (1 / WGS84_INVERSE_F) * (2 - 1 / WGS84_INVERSE_F);

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
/** 外推推进的子步上限（米）。 */
const SUB_STEP_M = 100;
/** 单个外推步内的子步数上限（防超长步爆炸；配合中点法误差仍是米级以下）。 */
const MAX_SUB_STEPS = 256;

/** 卯酉圈曲率半径 N（米）。 */
export function primeVerticalRadius(latRad: number): number {
  const s = Math.sin(latRad);
  return WGS84_A / Math.sqrt(1 - WGS84_E2 * s * s);
}

/** 子午圈曲率半径 M（米）。 */
export function meridionalRadius(latRad: number): number {
  const s = Math.sin(latRad);
  return (WGS84_A * (1 - WGS84_E2)) / Math.pow(1 - WGS84_E2 * s * s, 1.5);
}

/** 大地经纬高 → ECEF（米，真 WGS84）。 */
export function ecefMeters(lonDeg: number, latDeg: number, heightM: number, out: [number, number, number]): [number, number, number] {
  const lat = latDeg * DEG2RAD;
  const n = primeVerticalRadius(lat);
  const c = Math.cos(lat) * (n + heightM);
  out[0] = c * Math.cos(lonDeg * DEG2RAD);
  out[1] = c * Math.sin(lonDeg * DEG2RAD);
  out[2] = Math.sin(lat) * (n * (1 - WGS84_E2) + heightM);
  return out;
}

function assertFinite(value: number, name: string): number {
  if (!Number.isFinite(value)) throw new RangeError(`${name} 须为有限数，收到 ${value}`);
  return value;
}

function wrapPi(angle: number): number {
  const twoPi = Math.PI * 2;
  let a = angle % twoPi;
  if (a > Math.PI) a -= twoPi;
  else if (a <= -Math.PI) a += twoPi;
  return a;
}

interface PolyFit {
  c0: number;
  c1: number;
  c2: number;
  rmse: number;
}

/**
 * 加权最小二乘多项式拟合 y(τ) = c0 + c1·τ (+ c2·τ²)。
 * τ 以 0 为参考（c0 / c1 / c2 即参考时刻的位置 / 速度 / 半加速度）。
 */
function weightedPolyFit(tau: number[], y: number[], w: number[], order: 1 | 2): PolyFit {
  const n = tau.length;
  if (order === 1) {
    let sw = 0, st = 0, sy = 0, stt = 0, sty = 0;
    for (let i = 0; i < n; i++) {
      sw += w[i]; st += w[i] * tau[i]; sy += w[i] * y[i];
      stt += w[i] * tau[i] * tau[i]; sty += w[i] * tau[i] * y[i];
    }
    const det = sw * stt - st * st;
    if (Math.abs(det) < 1e-300) throw new RangeError('estimateKinematics: 拟合退化（样本时间无跨度）');
    const c0 = (sy * stt - st * sty) / det;
    const c1 = (sw * sty - st * sy) / det;
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const r = y[i] - (c0 + c1 * tau[i]);
      ss += w[i] * r * r;
    }
    return { c0, c1, c2: 0, rmse: Math.sqrt(ss / sw) };
  }
  // 二次：正规方程 Σ w φ_i φ_j c = Σ w φ_i y，φ = [1, τ, τ²]
  const A = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ];
  for (let i = 0; i < n; i++) {
    const t = tau[i], wi = w[i], wy = wi * y[i];
    const t2 = t * t, t3 = t2 * t, t4 = t2 * t2;
    A[0][0] += wi; A[0][1] += wi * t; A[0][2] += wi * t2; A[0][3] += wy;
    A[1][0] += wi * t; A[1][1] += wi * t2; A[1][2] += wi * t3; A[1][3] += wy * t;
    A[2][0] += wi * t2; A[2][1] += wi * t3; A[2][2] += wi * t4; A[2][3] += wy * t2;
  }
  // 高斯消元（列主元）
  const scale = Math.max(Math.abs(A[0][0]), 1e-300);
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    if (Math.abs(A[piv][col]) < 1e-14 * scale) {
      throw new RangeError('estimateKinematics: 二次拟合退化（样本时间无跨度或权重全零）');
    }
    if (piv !== col) { const tmp = A[piv]; A[piv] = A[col]; A[col] = tmp; }
    const d = A[col][col];
    for (let c = col; c < 4; c++) A[col][c] /= d;
    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const f = A[r][col];
      if (f === 0) continue;
      for (let c = col; c < 4; c++) A[r][c] -= f * A[col][c];
    }
  }
  const c0 = A[0][3], c1 = A[1][3], c2 = A[2][3];
  let sw = 0, ss = 0;
  for (let i = 0; i < n; i++) {
    const r = y[i] - (c0 + c1 * tau[i] + c2 * tau[i] * tau[i]);
    sw += w[i]; ss += w[i] * r * r;
  }
  return { c0, c1, c2, rmse: Math.sqrt(ss / sw) };
}

function validateSamples(samples: ReadonlyArray<TrackSample>): void {
  if (!Array.isArray(samples)) throw new TypeError('estimateKinematics: samples 须为数组');
  if (samples.length < 3) throw new RangeError(`estimateKinematics: 至少 3 个样本，收到 ${samples.length}`);
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    if (!s || typeof s !== 'object') throw new TypeError(`estimateKinematics: samples[${i}] 须为对象`);
    assertFinite(s.time, `samples[${i}].time`);
    assertFinite(s.lon, `samples[${i}].lon`);
    assertFinite(s.lat, `samples[${i}].lat`);
    if (s.alt !== undefined) assertFinite(s.alt, `samples[${i}].alt`);
    if (i > 0 && !(s.time > samples[i - 1].time)) {
      throw new RangeError(`estimateKinematics: 时间戳须严格递增（samples[${i}].time=${s.time} ≤ 前一个）`);
    }
  }
}

function validateState(state: TrackKinematics): void {
  if (!state || typeof state !== 'object') throw new TypeError('运动学状态对象不能为空');
  assertFinite(state.t0, 'state.t0');
  assertFinite(state.lon0, 'state.lon0');
  assertFinite(state.lat0, 'state.lat0');
  assertFinite(state.alt0, 'state.alt0');
  assertFinite(state.speedMps, 'state.speedMps');
  assertFinite(state.headingRad, 'state.headingRad');
  assertFinite(state.turnRateRadPerSec, 'state.turnRateRadPerSec');
  assertFinite(state.climbRateMps, 'state.climbRateMps');
  if (state.lat0 < -90 || state.lat0 > 90) throw new RangeError(`state.lat0 须在 [−90, 90]，收到 ${state.lat0}`);
}

/**
 * 估计航迹末段运动学（航向 / 地速 / 转向率 / 爬升率）。
 *
 * 取末 `windowSize` 个样本，在最新点的局部东—北切平面（米制）里做加权最小二乘：
 * - 东 / 北位移各拟合一个多项式（样本 ≥ 5：二次 = 常加速度；3–4：线性），
 *   权重 w = 0.5^(Δt / halfLifeSec)；
 * - 高度拟合一次多项式（常爬升率）；
 * - 参考时刻（τ = 0）取最新样本：位置 = 常数项，速度 = 一次项，转向率 = 速度与加速度的叉积 / 速度²，
 *   再扣掉大地线固有方位漂移率 sin α·tan φ·V / N（见 {@link extrapolate}），即**操纵**转向率。
 *
 * @param samples 按时间递增的航迹样本（时间毫秒）
 * @param options 见 {@link KinematicsOptions}
 * @throws TypeError samples 非数组 / 样本非对象
 * @throws RangeError 样本数 < 3、字段非有限数、时间非严格递增、windowSize / halfLifeSec 非法、拟合退化
 */
export function estimateKinematics(samples: ReadonlyArray<TrackSample>, options?: KinematicsOptions): TrackKinematics {
  validateSamples(samples);
  const windowSize = options?.windowSize ?? 8;
  if (!Number.isInteger(windowSize) || windowSize < 3 || windowSize > samples.length) {
    throw new RangeError(`estimateKinematics: windowSize 须为 [3, ${samples.length}] 内的整数，收到 ${windowSize}`);
  }
  const halfLifeSec = options?.halfLifeSec ?? 6;
  assertFinite(halfLifeSec, 'halfLifeSec');
  if (halfLifeSec <= 0) throw new RangeError(`estimateKinematics: halfLifeSec 须 > 0，收到 ${halfLifeSec}`);

  const last = samples[samples.length - 1];
  const start = samples.length - windowSize;
  const win = samples.slice(start);
  const lat0Rad = last.lat * DEG2RAD;
  const h0 = last.alt ?? 0;
  const n0 = primeVerticalRadius(lat0Rad);
  const m0 = meridionalRadius(lat0Rad);
  const mPerRadLon = (n0 + h0) * Math.cos(lat0Rad);
  const mPerRadLat = m0 + h0;

  const tau: number[] = new Array(windowSize);
  const east: number[] = new Array(windowSize);
  const north: number[] = new Array(windowSize);
  const alt: number[] = new Array(windowSize);
  const w: number[] = new Array(windowSize);
  for (let i = 0; i < windowSize; i++) {
    const s = win[i];
    tau[i] = (s.time - last.time) / 1000;
    east[i] = (s.lon - last.lon) * DEG2RAD * mPerRadLon;
    north[i] = (s.lat - last.lat) * DEG2RAD * mPerRadLat;
    alt[i] = s.alt ?? 0;
    w[i] = Math.pow(0.5, -tau[i] / halfLifeSec);
  }

  const order: 1 | 2 = windowSize >= 5 ? 2 : 1;
  const fx = weightedPolyFit(tau, east, w, order);
  const fy = weightedPolyFit(tau, north, w, order);
  const fa = weightedPolyFit(tau, alt, w, 1);

  const vEast = fx.c1;
  const vNorth = fy.c1;
  const aEast = 2 * fx.c2;
  const aNorth = 2 * fy.c2;
  const speed = Math.hypot(vEast, vNorth);
  const heading = wrapPi(Math.atan2(vEast, vNorth));
  // 表观转向率 = 垂直于速度的加速度分量 / 速度（正 = 右转）；速度为 0 时无定义，记 0
  const apparent = speed > 1e-9 ? (vNorth * aEast - vEast * aNorth) / (speed * speed) : 0;
  // 扣掉大地线固有的方位漂移率 sin α·tan φ / N · V（Clairaut）：直线（沿大地线）飞行在切平面里
  // 看起来也在「转」，那不是操纵转向；extrapolate 推进时会按同一公式把漂移加回去，这里不扣
  // 就会重复计入（31°N 正东直飞外推 10 km 纬降被放大到 12.5 m，正确值 4.7 m）。
  const geodesicDrift = (Math.sin(heading) * Math.tan(lat0Rad) / n0) * speed;
  const turnRate = apparent - geodesicDrift;
  const headingDeg = ((heading * RAD2DEG) % 360 + 360) % 360;

  return {
    t0: last.time,
    lon0: last.lon,
    lat0: last.lat,
    alt0: h0,
    speedMps: speed,
    headingRad: heading,
    headingDeg,
    turnRateRadPerSec: turnRate,
    turnRateDegPerSec: turnRate * RAD2DEG,
    climbRateMps: fa.c1,
    vEastMps: vEast,
    vNorthMps: vNorth,
    aEastMps2: aEast,
    aNorthMps2: aNorth,
    fitRmseM: Math.hypot(fx.rmse, fy.rmse),
    sampleCount: windowSize,
    windowSpanSec: -tau[0],
    modelOrder: order,
  };
}

function validateHorizonStep(horizonSec: number, stepSec: number): void {
  assertFinite(horizonSec, 'horizonSec');
  assertFinite(stepSec, 'stepSec');
  if (horizonSec <= 0) throw new RangeError(`horizonSec 须 > 0，收到 ${horizonSec}`);
  if (stepSec <= 0) throw new RangeError(`stepSec 须 > 0，收到 ${stepSec}`);
  if (stepSec > horizonSec) throw new RangeError(`stepSec (${stepSec}) 不能大于 horizonSec (${horizonSec})`);
}

/**
 * 等速 + 定转向率 + 定爬升率外推（沿大地线）。
 *
 * 在 WGS84 椭球上从参考点按大地线微分方程逐步推进（中点法，子步 ≤ 100 m）：
 *   dφ/ds = cos α / M，dλ/ds = sin α / (N·cos φ)，dα/ds = sin α·tan φ / N + ω / V，
 * α 为航向、s 为弧长；末项即 Clairaut 关系 N·cos φ·sin α = 常数给出的方位漂移——
 * 直线（ω = 0）外推因此是大地线（球面近似下即大圆：31°N 正东直飞 10 km 纬度下降
 * ≈ tan φ·s²/(2R) ≈ 4.7 m），而不是沿纬线的等角航线。高度按爬升率线性变化，
 * 曲率半径按当前纬度取 M + h / N + h。
 * 点列时刻：0, stepSec, 2·stepSec, …（< horizonSec），末点恰为 horizonSec。
 *
 * @param state 由 {@link estimateKinematics} 得到的状态（或手工构造的等价对象）
 * @param horizonSec 外推时长（秒）
 * @param stepSec 采样步长（秒）
 */
export function extrapolate(state: TrackKinematics, horizonSec: number, stepSec: number): ExtrapolationResult {
  validateState(state);
  validateHorizonStep(horizonSec, stepSec);

  const times: number[] = [0];
  for (let t = stepSec; t < horizonSec - 1e-9; t += stepSec) times.push(t);
  if (horizonSec - times[times.length - 1] > 1e-9) times.push(horizonSec);

  const speed = state.speedMps;
  const omega = state.turnRateRadPerSec;
  const climb = state.climbRateMps;
  let lon = state.lon0, lat = state.lat0, alt = state.alt0;
  let heading = state.headingRad;

  const points: ExtrapolatedPoint[] = [];
  const pA: [number, number, number] = [0, 0, 0];
  const pB: [number, number, number] = [0, 0, 0];
  ecefMeters(state.lon0, state.lat0, state.alt0, pA);
  let prevT = 0;
  for (let k = 0; k < times.length; k++) {
    const t = times[k];
    const dt = t - prevT;
    if (dt > 0) {
      const subSteps = Math.min(MAX_SUB_STEPS, Math.max(1, Math.ceil((speed * dt) / SUB_STEP_M)));
      const h = dt / subSteps;
      const ds = speed * h;
      for (let s = 0; s < subSteps; s++) {
        const latRad = lat * DEG2RAD;
        const n = primeVerticalRadius(latRad);
        const m = meridionalRadius(latRad);
        // 大地线方位漂移（Clairaut）：sin α·tan φ / N 每米弧长；与转向率叠加
        const geoTurn = (Math.sin(heading) * Math.tan(latRad) * ds) / n;
        const midHeading = heading + (omega * h + geoTurn) * 0.5;
        const de = ds * Math.sin(midHeading);
        const dn = ds * Math.cos(midHeading);
        lat += (dn / (m + alt)) * RAD2DEG;
        lon += (de / ((n + alt) * Math.cos(latRad))) * RAD2DEG;
        alt += climb * h;
        heading += omega * h + geoTurn;
      }
      prevT = t;
    }
    points.push({ t, time: state.t0 + t * 1000, lon, lat, alt, headingRad: wrapPi(heading) });
  }
  ecefMeters(points[points.length - 1].lon, points[points.length - 1].lat, points[points.length - 1].alt, pB);
  const endDisplacementM = Math.hypot(pB[0] - pA[0], pB[1] - pA[1], pB[2] - pA[2]);
  return { points, pathLengthM: speed * horizonSec, endDisplacementM, horizonSec, stepSec };
}

/**
 * 横向不确定半径（米）：随机游走模型 r(t) = √(r0² + 2·D·t)，
 * D = (lateralVelFrac·V)²·corrSec（未建模横向速度误差 × 相关时间）。
 * 增长项随 √t 增长；r0 = 0 时 r(4t) = 2·r(t)。
 */
export function uncertaintyCone(state: TrackKinematics, tSec: number, options?: UncertaintyOptions): number {
  validateState(state);
  assertFinite(tSec, 'tSec');
  if (tSec < 0) throw new RangeError(`tSec 须 ≥ 0，收到 ${tSec}`);
  const r0 = options?.r0M ?? state.fitRmseM;
  assertFinite(r0, 'r0M');
  if (r0 < 0) throw new RangeError(`r0M 须 ≥ 0，收到 ${r0}`);
  const frac = options?.lateralVelFrac ?? 0.05;
  assertFinite(frac, 'lateralVelFrac');
  if (frac < 0) throw new RangeError(`lateralVelFrac 须 ≥ 0，收到 ${frac}`);
  const corr = options?.corrSec ?? 10;
  assertFinite(corr, 'corrSec');
  if (corr < 0) throw new RangeError(`corrSec 须 ≥ 0，收到 ${corr}`);
  const sigmaV = frac * state.speedMps;
  const diffusion = sigmaV * sigmaV * corr;
  return Math.sqrt(r0 * r0 + 2 * diffusion * tSec);
}

/**
 * 不确定锥的左右边界：沿 {@link extrapolate} 的中心线，在每个点按其航向向左右各偏移
 * r(t)（{@link uncertaintyCone}），偏移按该点纬度的曲率半径换算成经纬度。
 * 相邻左右边界点连成三角带即为锥面；r(0) = 0 时锥顶在参考点。
 */
export function buildUncertaintyBand(
  state: TrackKinematics,
  horizonSec: number,
  stepSec: number,
  options?: UncertaintyOptions,
): UncertaintyBand {
  const center = extrapolate(state, horizonSec, stepSec).points;
  const left: Array<{ lon: number; lat: number; alt: number }> = [];
  const right: Array<{ lon: number; lat: number; alt: number }> = [];
  const radiiM: number[] = [];
  for (const p of center) {
    const r = uncertaintyCone(state, p.t, options);
    radiiM.push(r);
    // 行进方向左法向 = (−cos ψ, sin ψ)，右法向取反
    const de = r * -Math.cos(p.headingRad);
    const dn = r * Math.sin(p.headingRad);
    const latRad = p.lat * DEG2RAD;
    const n = primeVerticalRadius(latRad);
    const m = meridionalRadius(latRad);
    const dLon = (de / ((n + p.alt) * Math.cos(latRad))) * RAD2DEG;
    const dLat = (dn / (m + p.alt)) * RAD2DEG;
    left.push({ lon: p.lon + dLon, lat: p.lat + dLat, alt: p.alt });
    right.push({ lon: p.lon - dLon, lat: p.lat - dLat, alt: p.alt });
  }
  return { center, left, right, radiiM };
}

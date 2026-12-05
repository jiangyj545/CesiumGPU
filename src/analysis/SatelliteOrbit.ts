import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';

/**
 * SatelliteOrbit — 卫星轨道 / 星下点推演（经典轨道力学，原创实现）。
 *
 * 不依赖 sgp4 等第三方库，也不解析 TLE 里的 B* / 一阶二阶平均运动修正：
 * 模型 = 开普勒二体传播 + J2 长期项（升交点赤经 / 近地点幅角的长期漂移），
 * 日月引力不做。对近地卫星在 TLE 历元附近数小时内精度在公里量级，
 * 用于可视化推演、过境预报足够；不用于碰撞规避等高精度用途。
 *
 * 时间基准：`epochJ2000Sec` / `tSec` 均为「距 J2000 历元的秒数」，J2000 取
 * 2000-01-01T12:00:00 **UTC**（严格定义是 TT，与 UTC 差 69.184 s，本模块忽略：
 * 对 GMST 的影响约 0.29°，对低阶太阳方向的影响可忽略）。
 *
 * 坐标链：ECI（J2000 惯性系，X 轴指向春分点）— Rz(gmst) → ECEF（km）—
 * WGS84 反算 → 大地经纬高（复用 {@link Cartographic.fromCartesian}）。
 */

/** 地球引力常数 μ（km³/s²）。 */
export const EARTH_MU_KM3_S2 = 398600.4418;
/** WGS84 赤道半径（km）。 */
export const EARTH_RADIUS_KM = 6378.137;
/** 地球引力场二阶带谐系数 J2。 */
export const EARTH_J2 = 1.08262668e-3;
/** J2000 历元（2000-01-01T12:00:00 UTC）对应的 Unix 毫秒。 */
export const J2000_UNIX_MS = Date.UTC(2000, 0, 1, 12, 0, 0);

/** J2000 历元的儒略日。 */
const J2000_JD = 2451545.0;
/** 1970-01-01T00:00:00 UTC 的儒略日（Unix 毫秒 → 儒略日用）。 */
const UNIX_EPOCH_JD = 2440587.5;

const DEG = Math.PI / 180;
const RAD = 180 / Math.PI;
const TWO_PI = 2.0 * Math.PI;

/** 三维向量（km 或 km/s，视字段名而定）。 */
export type Vec3Km = [number, number, number];

/** 经典轨道根数（瞬时 / 平均根数，角度单位度）。 */
export interface OrbitalElements {
  /** 根数对应的历元（距 J2000 的秒数）。 */
  epochJ2000Sec: number;
  /** 半长轴（km）。 */
  semiMajorKm: number;
  /** 偏心率（0 ≤ e < 1，本模块只支持椭圆轨道）。 */
  ecc: number;
  /** 倾角（度）。 */
  incDeg: number;
  /** 升交点赤经 RAAN（度，J2000 惯性系）。 */
  raanDeg: number;
  /** 近地点幅角 ω（度）。 */
  argPerigeeDeg: number;
  /** 历元时刻平近点角 M0（度）。 */
  meanAnomaly0Deg: number;
}

/** ECI（J2000 惯性系）位置 / 速度。 */
export interface EciState {
  /** 位置（km）。 */
  posEciKm: Vec3Km;
  /** 速度（km/s）。 */
  velEciKm: Vec3Km;
}

/** 大地经纬高单个采样点。 */
export interface LlaSample {
  lonDeg: number;
  latDeg: number;
  /** WGS84 椭球面以上高度（km）。 */
  heightKm: number;
}

/** 星下点轨迹采样序列（等步长）。 */
export interface GroundTrack {
  /** 采样时刻（距 J2000 的秒数）。 */
  t: Float64Array;
  lonDeg: Float64Array;
  latDeg: Float64Array;
  heightKm: Float64Array;
  /** 1 = 日照，0 = 地影（圆柱模型）。 */
  sunlit: Uint8Array;
}

/** 一次过境（地面观测者仰角 ≥ 门槛的连续时段）。 */
export interface SatellitePass {
  /** AOS 时刻（距 J2000 的秒数；窗口起点已可见则为窗口起点）。 */
  startSec: number;
  /** LOS 时刻（距 J2000 的秒数；窗口终点仍可见则为窗口终点）。 */
  endSec: number;
  durationSec: number;
  /** 最大仰角（度）及其时刻。 */
  maxElevDeg: number;
  maxElevSec: number;
  /** AOS / LOS 方位角（度，正北 0° 顺时针到东 90°）。 */
  aosAzDeg: number;
  losAzDeg: number;
}

/** 卫星相对地面观测者的视角观测量。 */
export interface LookAngles {
  rangeKm: number;
  /** 仰角（度，地平以上为正）。 */
  elevDeg: number;
  /** 方位角（度，0..360，正北 0° 顺时针）。 */
  azDeg: number;
}

/** TLE 解析结果：轨道根数 + 元信息。 */
export interface TleElements extends OrbitalElements {
  satNum: string;
  /** TLE 历元对应的 Unix 毫秒。 */
  epochMs: number;
  /** 平运动（圈/天）。 */
  meanMotionRevPerDay: number;
}

/** 单时刻卫星状态（页面 / 探针用的一站式采样）。 */
export interface SatelliteSample {
  tSec: number;
  posEciKm: Vec3Km;
  velEciKm: Vec3Km;
  posEcefKm: Vec3Km;
  /** 归一化 ECEF（赤道半径 = 1，与引擎 `Cartesian3` 约定一致）。 */
  posEcefNormalized: Cartesian3;
  lla: LlaSample;
  /** 速度模（km/s）。 */
  speedKmS: number;
  /** 是否日照。 */
  sunlit: boolean;
}

/** 传播选项。 */
export interface PropagateOptions {
  /** 是否叠加 J2 长期项（RAAN / 近地点幅角漂移）。默认 false = 纯开普勒。 */
  j2?: boolean;
}

// ── 时间基准 ─────────────────────────────────────────────────────────────────

/** Unix 毫秒 → 距 J2000 的秒数。 */
export function j2000SecFromMs(ms: number): number {
  return (ms - J2000_UNIX_MS) / 1000;
}

/** 距 J2000 的秒数 → Unix 毫秒。 */
export function msFromJ2000Sec(sec: number): number {
  return J2000_UNIX_MS + sec * 1000;
}

/** Unix 毫秒 → 儒略日。 */
export function julianDateFromMs(ms: number): number {
  return UNIX_EPOCH_JD + ms / 86400000;
}

/** 距 J2000 的秒数 → 儒略日。 */
export function julianDateFromJ2000Sec(sec: number): number {
  return J2000_JD + sec / 86400;
}

/**
 * 格林尼治平恒星时 GMST（弧度，0..2π），IAU-1982 简化式：
 *   gmst = 280.46061837 + 360.98564736629·d + 0.000387933·T² − T³/38710000（度）
 * d = JD − 2451545.0（UTC），T = d / 36525。UTC 当作 TT 用（69 s 偏差 → 约 0.29°）。
 */
export function gmstRad(tSec: number): number {
  const d = tSec / 86400;
  const T = d / 36525;
  const deg =
    280.46061837 +
    360.98564736629 * d +
    0.000387933 * T * T -
    (T * T * T) / 38710000;
  return (((deg % 360) + 360) % 360) * DEG;
}

// ── 开普勒 ───────────────────────────────────────────────────────────────────

/** 平均角速度 n = √(μ/a³)（rad/s）。 */
export function meanMotionRadPerSec(semiMajorKm: number): number {
  return Math.sqrt(EARTH_MU_KM3_S2 / (semiMajorKm * semiMajorKm * semiMajorKm));
}

/** 轨道周期 T = 2π√(a³/μ)（秒）。 */
export function orbitalPeriodSec(semiMajorKm: number): number {
  return TWO_PI / meanMotionRadPerSec(semiMajorKm);
}

function wrapDeg(deg: number): number {
  return ((deg % 360) + 360) % 360;
}

function assertElements(elements: OrbitalElements): void {
  const values = [
    elements.epochJ2000Sec,
    elements.semiMajorKm,
    elements.ecc,
    elements.incDeg,
    elements.raanDeg,
    elements.argPerigeeDeg,
    elements.meanAnomaly0Deg,
  ];
  if (values.some((v) => !Number.isFinite(v))) {
    throw new RangeError('SatelliteOrbit: 轨道根数含 NaN / Infinity');
  }
  if (elements.semiMajorKm <= 0) {
    throw new RangeError(`SatelliteOrbit: 半长轴必须为正，得到 ${elements.semiMajorKm}`);
  }
  if (elements.ecc < 0 || elements.ecc >= 1) {
    throw new RangeError(`SatelliteOrbit: 只支持椭圆轨道（0 ≤ e < 1），得到 e = ${elements.ecc}`);
  }
}

/**
 * 解开普勒方程 E − e·sinE = M（牛顿迭代）。
 *
 * 初值 E0 = M + e·sinM；e ≥ 0.8 时改用 E0 = π（大偏心保护：近地点附近
 * 导数 1 − e·cosE → 0，从 M 出发会过冲）。M 先归一到 [0, 2π)，M > π 时
 * 用对称性解 2π − M 再反射，牛顿始终工作在 M ≤ π 的收敛区。
 * 收敛阈值 |ΔE| < 1e-12；60 轮未收敛则二分法兜底（f 在 [0, π] 单调）。
 *
 * @returns 偏近点角 E（弧度，[0, 2π)）
 */
export function solveKeplerEquation(meanAnomalyRad: number, ecc: number): number {
  if (!Number.isFinite(meanAnomalyRad) || !Number.isFinite(ecc)) {
    throw new RangeError('SatelliteOrbit: 解开普勒方程的入参含 NaN / Infinity');
  }
  if (ecc < 0 || ecc >= 1) {
    throw new RangeError(`SatelliteOrbit: 只支持椭圆轨道（0 ≤ e < 1），得到 e = ${ecc}`);
  }
  let M = meanAnomalyRad % TWO_PI;
  if (M < 0) M += TWO_PI;
  const reflect = M > Math.PI;
  if (reflect) M = TWO_PI - M;

  let E = ecc < 0.8 ? M + ecc * Math.sin(M) : Math.PI;
  let converged = false;
  for (let i = 0; i < 60; i++) {
    const f = E - ecc * Math.sin(E) - M;
    const fp = 1 - ecc * Math.cos(E);
    const dE = f / fp;
    E -= dE;
    if (Math.abs(dE) < 1e-12) {
      converged = true;
      break;
    }
  }
  if (!converged) {
    let lo = 0;
    let hi = Math.PI;
    for (let i = 0; i < 200; i++) {
      const mid = 0.5 * (lo + hi);
      if (mid - ecc * Math.sin(mid) - M < 0) lo = mid;
      else hi = mid;
      if (hi - lo < 1e-13) break;
    }
    E = 0.5 * (lo + hi);
  }
  if (reflect) E = TWO_PI - E;
  // 牛顿可能从下方逼近根 0（或反射后越过 2π）得到 ±1e-37 量级的越界值：按模 2π 归回 [0, 2π)
  if (E < 0) {
    E = E > -1e-9 ? 0.0 : ((E % TWO_PI) + TWO_PI) % TWO_PI;
  } else if (E >= TWO_PI) {
    E = E < TWO_PI + 1e-9 ? 0.0 : E % TWO_PI;
  }
  return E;
}

/**
 * J2 长期项速率（rad/s）：
 *   raanDot = −1.5·n·J2·(Re/p)²·cos(i)
 *   argpDot =  0.75·n·J2·(Re/p)²·(5cos²i − 1)
 * p = a(1 − e²)。只依赖 a / e / i，与时间无关。
 */
export function j2SecularRates(elements: OrbitalElements): { raanDot: number; argpDot: number } {
  const p = elements.semiMajorKm * (1 - elements.ecc * elements.ecc);
  const n = meanMotionRadPerSec(elements.semiMajorKm);
  const cosI = Math.cos(elements.incDeg * DEG);
  const k = n * EARTH_J2 * (EARTH_RADIUS_KM / p) * (EARTH_RADIUS_KM / p);
  return {
    raanDot: -1.5 * k * cosI,
    argpDot: 0.75 * k * (5 * cosI * cosI - 1),
  };
}

/**
 * 把根数推进到 tSec 的新历元（只叠加 J2 长期项：RAAN、近地点幅角、平近点角），
 * 返回新对象；入参不变。推进后 `propagateKepler(newEl, tSec)` 即得 tSec 时刻状态。
 */
export function secularElements(elements: OrbitalElements, tSec: number): OrbitalElements {
  assertElements(elements);
  const dt = tSec - elements.epochJ2000Sec;
  const { raanDot, argpDot } = j2SecularRates(elements);
  const n = meanMotionRadPerSec(elements.semiMajorKm);
  return {
    ...elements,
    epochJ2000Sec: tSec,
    raanDeg: wrapDeg(elements.raanDeg + (raanDot * dt) / DEG),
    argPerigeeDeg: wrapDeg(elements.argPerigeeDeg + (argpDot * dt) / DEG),
    meanAnomaly0Deg: wrapDeg(elements.meanAnomaly0Deg + (n * dt) / DEG),
  };
}

/**
 * 开普勒传播：根数 + 时刻 → ECI 位置（km）/ 速度（km/s）。
 *
 * 过程：M = M0 + n·Δt → 牛顿解开普勒方程得 E → 近焦点坐标
 * (a(cosE − e), a√(1−e²) sinE) 与速度 (−a sinE·Ė, a√(1−e²) cosE·Ė)，
 * Ė = n/(1 − e·cosE) → Rz(Ω)·Rx(i)·Rz(ω) 旋转到 ECI。
 * `opts.j2` 为真时先按 {@link secularElements} 叠加 J2 长期项。
 */
export function propagateKepler(
  elements: OrbitalElements,
  tSec: number,
  opts?: PropagateOptions
): EciState {
  assertElements(elements);
  if (!Number.isFinite(tSec)) {
    throw new RangeError('SatelliteOrbit: tSec 含 NaN / Infinity');
  }
  const el = opts?.j2 ? secularElements(elements, tSec) : elements;
  const dt = tSec - el.epochJ2000Sec;
  const a = el.semiMajorKm;
  const e = el.ecc;
  const n = meanMotionRadPerSec(a);
  const E = solveKeplerEquation(el.meanAnomaly0Deg * DEG + n * dt, e);
  const cosE = Math.cos(E);
  const sinE = Math.sin(E);
  const sqrt1e2 = Math.sqrt(1 - e * e);
  const x = a * (cosE - e);
  const y = a * sqrt1e2 * sinE;
  const Edot = n / (1 - e * cosE);
  const vx = -a * sinE * Edot;
  const vy = a * sqrt1e2 * cosE * Edot;

  const cO = Math.cos(el.raanDeg * DEG);
  const sO = Math.sin(el.raanDeg * DEG);
  const cI = Math.cos(el.incDeg * DEG);
  const sI = Math.sin(el.incDeg * DEG);
  const cW = Math.cos(el.argPerigeeDeg * DEG);
  const sW = Math.sin(el.argPerigeeDeg * DEG);
  // 近焦点 → ECI 旋转矩阵 Rz(Ω)·Rx(i)·Rz(ω)（Vallado 式）
  const r11 = cO * cW - sO * sW * cI;
  const r12 = -cO * sW - sO * cW * cI;
  const r21 = sO * cW + cO * sW * cI;
  const r22 = -sO * sW + cO * cW * cI;
  const r31 = sW * sI;
  const r32 = cW * sI;
  return {
    posEciKm: [r11 * x + r12 * y, r21 * x + r22 * y, r31 * x + r32 * y],
    velEciKm: [r11 * vx + r12 * vy, r21 * vx + r22 * vy, r31 * vx + r32 * vy],
  };
}

// ── 坐标转换 ─────────────────────────────────────────────────────────────────

/** ECI → ECEF：绕 Z 轴旋转 GMST（Rz(gmst)）。 */
export function eciToEcef(posEci: Vec3Km, gmst: number, out?: Vec3Km): Vec3Km {
  const c = Math.cos(gmst);
  const s = Math.sin(gmst);
  const r: Vec3Km = out ?? [0, 0, 0];
  r[0] = c * posEci[0] + s * posEci[1];
  r[1] = -s * posEci[0] + c * posEci[1];
  r[2] = posEci[2];
  return r;
}

/** 经纬度（度）→ WGS84 椭球面以上的 ECEF（km）。 */
export function ecefKmFromLonLatHeight(
  lonDeg: number,
  latDeg: number,
  heightKm: number,
  out?: Vec3Km
): Vec3Km {
  const p = Cartesian3.fromDegrees(lonDeg, latDeg, heightKm * 1000);
  const r: Vec3Km = out ?? [0, 0, 0];
  r[0] = p.x / 1000;
  r[1] = p.y / 1000;
  r[2] = p.z / 1000;
  return r;
}

/**
 * ECEF（km）→ WGS84 大地经纬高。复用 {@link Cartographic.fromCartesian}
 * （米制输入，`.height` 为归一化单位 × EARTH_SCALE = 米）。经度归到 [−180, 180)。
 */
export function ecefToLonLatHeight(ecefKm: Vec3Km, out?: LlaSample): LlaSample {
  const carto = Cartographic.fromCartesian(
    new Cartesian3(ecefKm[0] * 1000, ecefKm[1] * 1000, ecefKm[2] * 1000)
  );
  let lonDeg = carto.longitude * RAD;
  if (lonDeg >= 180) lonDeg -= 360;
  const r: LlaSample = out ?? { lonDeg: 0, latDeg: 0, heightKm: 0 };
  r.lonDeg = lonDeg;
  r.latDeg = carto.latitude * RAD;
  r.heightKm = (carto.height * Cartographic.EARTH_SCALE) / 1000;
  return r;
}

// ── 太阳 / 地影 ──────────────────────────────────────────────────────────────

/**
 * 太阳方向（地球 → 太阳，ECI 单位向量），低阶太阳轨道（度）：
 *   λ = 280.460 + 0.9856474·n，g = 357.528 + 0.9856003·n，
 *   λecl = λ + 1.915·sin g + 0.020·sin 2g，黄赤交角 23.439°；n = 距 J2000 的天数。
 * 与 `SunPosition`（ECEF 版）同源公式，这里独立给 ECI 版。
 */
export function sunDirectionEci(tSec: number, out?: Vec3Km): Vec3Km {
  const n = tSec / 86400;
  const L = (280.460 + 0.9856474 * n) * DEG;
  const g = (357.528 + 0.9856003 * n) * DEG;
  const lambda = L + 1.915 * DEG * Math.sin(g) + 0.02 * DEG * Math.sin(2 * g);
  const eps = 23.439 * DEG;
  const r: Vec3Km = out ?? [0, 0, 0];
  r[0] = Math.cos(lambda);
  r[1] = Math.cos(eps) * Math.sin(lambda);
  r[2] = Math.sin(eps) * Math.sin(lambda);
  return r;
}

/**
 * 日照判定（圆柱地影模型）：太阳方向单位向量 s，点 r，
 * 若 r·s < 0 且 |r − (r·s)s| < Re 则在地影（返回 false）。
 */
export function computeSunlit(
  posEci: Vec3Km,
  sunDirEci: Vec3Km,
  earthRadiusKm: number = EARTH_RADIUS_KM
): boolean {
  const rs = posEci[0] * sunDirEci[0] + posEci[1] * sunDirEci[1] + posEci[2] * sunDirEci[2];
  if (rs >= 0) return true;
  const px = posEci[0] - rs * sunDirEci[0];
  const py = posEci[1] - rs * sunDirEci[1];
  const pz = posEci[2] - rs * sunDirEci[2];
  return px * px + py * py + pz * pz >= earthRadiusKm * earthRadiusKm;
}

// ── 采样 / 星下点 / 过境 ─────────────────────────────────────────────────────

/** 单时刻一站式采样（ECI / ECEF / 经纬高 / 速度 / 日照）。 */
export function sampleSatellite(
  elements: OrbitalElements,
  tSec: number,
  opts?: PropagateOptions,
  out?: SatelliteSample
): SatelliteSample {
  const st = propagateKepler(elements, tSec, opts);
  const ecef = eciToEcef(st.posEciKm, gmstRad(tSec));
  const inv = 1 / EARTH_RADIUS_KM;
  const s: SatelliteSample =
    out ??
    ({
      tSec,
      posEciKm: [0, 0, 0],
      velEciKm: [0, 0, 0],
      posEcefKm: [0, 0, 0],
      posEcefNormalized: new Cartesian3(),
      lla: { lonDeg: 0, latDeg: 0, heightKm: 0 },
      speedKmS: 0,
      sunlit: false,
    } satisfies SatelliteSample);
  s.tSec = tSec;
  s.posEciKm[0] = st.posEciKm[0];
  s.posEciKm[1] = st.posEciKm[1];
  s.posEciKm[2] = st.posEciKm[2];
  s.velEciKm[0] = st.velEciKm[0];
  s.velEciKm[1] = st.velEciKm[1];
  s.velEciKm[2] = st.velEciKm[2];
  s.posEcefKm[0] = ecef[0];
  s.posEcefKm[1] = ecef[1];
  s.posEcefKm[2] = ecef[2];
  s.posEcefNormalized.x = ecef[0] * inv;
  s.posEcefNormalized.y = ecef[1] * inv;
  s.posEcefNormalized.z = ecef[2] * inv;
  ecefToLonLatHeight(ecef, s.lla);
  s.speedKmS = Math.hypot(st.velEciKm[0], st.velEciKm[1], st.velEciKm[2]);
  s.sunlit = computeSunlit(st.posEciKm, sunDirectionEci(tSec));
  return s;
}

/**
 * 星下点轨迹：[t0, t1] 内每 stepSec 采样一点（含两端；点数 = floor((t1−t0)/stepSec)+1）。
 * `opts.j2` 叠加 J2 长期项。经度在 ±180° 处回绕（调用方按 3D 位置画线即可，不必处理）。
 */
export function groundTrack(
  elements: OrbitalElements,
  t0: number,
  t1: number,
  stepSec: number = 30,
  opts?: PropagateOptions
): GroundTrack {
  assertElements(elements);
  if (!Number.isFinite(t0) || !Number.isFinite(t1) || !Number.isFinite(stepSec) || stepSec <= 0) {
    throw new RangeError(`SatelliteOrbit: groundTrack 时间参数非法 (t0=${t0}, t1=${t1}, stepSec=${stepSec})`);
  }
  if (t1 < t0) {
    throw new RangeError(`SatelliteOrbit: groundTrack 要求 t1 ≥ t0 (t0=${t0}, t1=${t1})`);
  }
  const count = Math.floor((t1 - t0) / stepSec) + 1;
  const t = new Float64Array(count);
  const lonDeg = new Float64Array(count);
  const latDeg = new Float64Array(count);
  const heightKm = new Float64Array(count);
  const sunlit = new Uint8Array(count);
  const lla: LlaSample = { lonDeg: 0, latDeg: 0, heightKm: 0 };
  const ecef: Vec3Km = [0, 0, 0];
  const sun: Vec3Km = [0, 0, 0];
  for (let i = 0; i < count; i++) {
    const ti = t0 + i * stepSec;
    const st = propagateKepler(elements, ti, opts);
    eciToEcef(st.posEciKm, gmstRad(ti), ecef);
    ecefToLonLatHeight(ecef, lla);
    t[i] = ti;
    lonDeg[i] = lla.lonDeg;
    latDeg[i] = lla.latDeg;
    heightKm[i] = lla.heightKm;
    sunlit[i] = computeSunlit(st.posEciKm, sunDirectionEci(ti, sun)) ? 1 : 0;
  }
  return { t, lonDeg, latDeg, heightKm, sunlit };
}

/**
 * 卫星 ECEF（km）相对地面观测者（经纬度 + 海拔 km）的距离 / 仰角 / 方位角。
 * 观测者 ENU 基按大地经纬度取；方位角 atan2(e, n)（正北 0° 顺时针）。
 */
export function lookAngles(
  satEcefKm: Vec3Km,
  obsLonDeg: number,
  obsLatDeg: number,
  obsHeightKm: number = 0,
  out?: LookAngles
): LookAngles {
  const obs = ecefKmFromLonLatHeight(obsLonDeg, obsLatDeg, obsHeightKm);
  const dx = satEcefKm[0] - obs[0];
  const dy = satEcefKm[1] - obs[1];
  const dz = satEcefKm[2] - obs[2];
  const lon = obsLonDeg * DEG;
  const lat = obsLatDeg * DEG;
  const sinLon = Math.sin(lon);
  const cosLon = Math.cos(lon);
  const sinLat = Math.sin(lat);
  const cosLat = Math.cos(lat);
  const east = -sinLon * dx + cosLon * dy;
  const north = -sinLat * cosLon * dx - sinLat * sinLon * dy + cosLat * dz;
  const up = cosLat * cosLon * dx + cosLat * sinLon * dy + sinLat * dz;
  const rangeKm = Math.sqrt(dx * dx + dy * dy + dz * dz);
  const r: LookAngles = out ?? { rangeKm: 0, elevDeg: 0, azDeg: 0 };
  r.rangeKm = rangeKm;
  r.elevDeg = Math.asin(up / rangeKm) * RAD;
  r.azDeg = ((Math.atan2(east, north) * RAD) % 360 + 360) % 360;
  return r;
}

/**
 * 过境预报：[t0, t1] 内每 stepSec 采样卫星相对观测者的仰角，仰角 ≥ minElevDeg
 * 的连续段合并为一趟过境；起止时刻在相邻采样间线性插值。触及窗口边界的过境
 * 为不完整过境（起点 = 窗口起点或终点 = 窗口终点）。
 */
export function nextPasses(
  elements: OrbitalElements,
  groundLon: number,
  groundLat: number,
  t0: number,
  t1: number,
  minElevDeg: number = 0,
  stepSec: number = 30,
  opts?: PropagateOptions
): SatellitePass[] {
  assertElements(elements);
  if (!Number.isFinite(t0) || !Number.isFinite(t1) || !Number.isFinite(stepSec) || stepSec <= 0) {
    throw new RangeError(`SatelliteOrbit: nextPasses 时间参数非法 (t0=${t0}, t1=${t1}, stepSec=${stepSec})`);
  }
  if (t1 < t0) {
    throw new RangeError(`SatelliteOrbit: nextPasses 要求 t1 ≥ t0 (t0=${t0}, t1=${t1})`);
  }
  if (!Number.isFinite(groundLon) || !Number.isFinite(groundLat) || !Number.isFinite(minElevDeg)) {
    throw new RangeError('SatelliteOrbit: nextPasses 观测者经纬度 / 仰角门槛含 NaN / Infinity');
  }
  const passes: SatellitePass[] = [];
  const ecef: Vec3Km = [0, 0, 0];
  const la: LookAngles = { rangeKm: 0, elevDeg: 0, azDeg: 0 };
  const count = Math.floor((t1 - t0) / stepSec) + 1;
  let inPass = false;
  let startSec = 0;
  let aosAzDeg = 0;
  let maxElevDeg = -Infinity;
  let maxElevSec = 0;
  let prevT = t0;
  let prevElev = 0;
  let prevAz = 0;
  let hasPrev = false;

  const closePass = (endSec: number, losAzDeg: number): void => {
    passes.push({
      startSec,
      endSec,
      durationSec: endSec - startSec,
      maxElevDeg,
      maxElevSec,
      aosAzDeg,
      losAzDeg,
    });
    inPass = false;
  };

  for (let i = 0; i < count; i++) {
    const ti = t0 + i * stepSec;
    const st = propagateKepler(elements, ti, opts);
    eciToEcef(st.posEciKm, gmstRad(ti), ecef);
    lookAngles(ecef, groundLon, groundLat, 0, la);
    const visible = la.elevDeg >= minElevDeg;
    if (visible) {
      if (!inPass) {
        inPass = true;
        if (hasPrev) {
          // 与上一采样点之间线性插值到仰角门槛
          const frac = (minElevDeg - prevElev) / (la.elevDeg - prevElev);
          startSec = prevT + Math.min(Math.max(frac, 0), 1) * stepSec;
        } else {
          startSec = ti;
        }
        aosAzDeg = la.azDeg;
        maxElevDeg = la.elevDeg;
        maxElevSec = ti;
      } else if (la.elevDeg > maxElevDeg) {
        maxElevDeg = la.elevDeg;
        maxElevSec = ti;
      }
    } else if (inPass) {
      const frac = (minElevDeg - prevElev) / (la.elevDeg - prevElev);
      closePass(prevT + Math.min(Math.max(frac, 0), 1) * stepSec, prevAz);
    }
    prevT = ti;
    prevElev = la.elevDeg;
    prevAz = la.azDeg;
    hasPrev = true;
  }
  if (inPass) closePass(t1, prevAz);
  return passes;
}

// ── TLE ──────────────────────────────────────────────────────────────────────

/**
 * TLE 行校验位：逐位数字之和 mod 10，`-` 计 1，字母 / 空格 / 小数点 / `+` 等其余字符计 0。
 * 真实 TLE 规范即此（字母计 0；若按「字母 10 起编号」带字母国际编号的真实 TLE 会校验失败）。
 */
export function tleChecksum(line: string): number {
  let sum = 0;
  for (let i = 0; i < line.length; i++) {
    const code = line.charCodeAt(i);
    if (code >= 48 && code <= 57) sum += code - 48;
    else if (code === 45) sum += 1;
  }
  return sum % 10;
}

function parseTleField(text: string, name: string, lineNo: number): number {
  const v = Number.parseFloat(text);
  if (!Number.isFinite(v)) {
    throw new Error(`TLE 第 ${lineNo} 行字段「${name}」解析失败："${text}"`);
  }
  return v;
}

/** 校验位是否正确（校验位 = 行末最后一个数字；行尾空白允许被传输层裁掉）。 */
export function tleLineChecksumValid(line: string): boolean {
  const raw = line.trimEnd();
  if (raw.length === 0) return false;
  const code = raw.charCodeAt(raw.length - 1);
  if (code < 48 || code > 57) return false;
  return tleChecksum(raw.slice(0, -1)) === code - 48;
}

/**
 * 规整一行 TLE：去掉行尾空白（含 CRLF）并要求恰好 69 列——校验位固定在第 69 列，
 * 传输层若把连续空格压缩掉（列错位）这里直接拒绝，而不是按错位的列静默解析出垃圾。
 */
function normalizeTleLine(line: string, lineNo: number): string {
  if (typeof line !== 'string') {
    throw new Error(`TLE 第 ${lineNo} 行不是字符串`);
  }
  const raw = line.trimEnd();
  if (raw.length !== 69) {
    throw new Error(`TLE 第 ${lineNo} 行长度应为 69 列，得到 ${raw.length}（固定列宽格式，空白不能被压缩）`);
  }
  return raw;
}

/**
 * TLE 两行 → 轨道根数（固定列宽，各 69 列；行号 / 卫星编号 / 校验位不符即抛错）。
 *
 * 列号（1 起）：行 1 卫星编号 3–7、历元 19–32（YYDDD.ddddddd）、校验位 69；
 * 行 2 倾角 9–16、RAAN 18–25、偏心率 27–33（隐含小数点）、近地点幅角 35–42、
 * 平近点角 44–51、平运动 53–63（圈/天）、校验位 69。
 * 半长轴由平运动反推 a = (μ / n²)^(1/3)。B* / 阻力项不解析。
 * 历元年份：YY < 57 → 20YY，否则 19YY。
 */
export function tleToElements(line1: string, line2: string): TleElements {
  const l1 = normalizeTleLine(line1, 1);
  const l2 = normalizeTleLine(line2, 2);
  if (l1.charAt(0) !== '1' || l2.charAt(0) !== '2') {
    throw new Error('TLE 行号错误：第 1 行须以 "1" 开头、第 2 行须以 "2" 开头');
  }
  if (!tleLineChecksumValid(l1)) throw new Error('TLE 第 1 行校验位错误');
  if (!tleLineChecksumValid(l2)) throw new Error('TLE 第 2 行校验位错误');
  const satNum = l1.slice(2, 7);
  if (satNum !== l2.slice(2, 7)) {
    throw new Error(`TLE 两行卫星编号不一致："${satNum}" vs "${l2.slice(2, 7)}"`);
  }

  // 历元 YYDDD.ddddddd
  const epochText = l1.slice(18, 32);
  const yy = Number.parseInt(epochText.slice(0, 2), 10);
  const doy = parseTleField(epochText.slice(2), 'epoch day', 1);
  if (!Number.isFinite(yy) || doy < 1 || doy > 367) {
    throw new Error(`TLE 历元解析失败："${epochText}"`);
  }
  const year = yy < 57 ? 2000 + yy : 1900 + yy;
  const epochMs = Date.UTC(year, 0, 1) + (doy - 1) * 86400000;

  const incDeg = parseTleField(l2.slice(8, 16), 'inclination', 2);
  const raanDeg = parseTleField(l2.slice(17, 25), 'RAAN', 2);
  const ecc = parseTleField(`0.${l2.slice(26, 33)}`, 'eccentricity', 2);
  const argPerigeeDeg = parseTleField(l2.slice(34, 42), 'arg perigee', 2);
  const meanAnomaly0Deg = parseTleField(l2.slice(43, 51), 'mean anomaly', 2);
  const meanMotionRevPerDay = parseTleField(l2.slice(52, 63), 'mean motion', 2);
  if (!(meanMotionRevPerDay > 0)) {
    throw new Error(`TLE 平运动必须为正，得到 ${meanMotionRevPerDay}`);
  }
  const nRadPerSec = (meanMotionRevPerDay * TWO_PI) / 86400;
  const semiMajorKm = Math.cbrt(EARTH_MU_KM3_S2 / (nRadPerSec * nRadPerSec));

  const result: TleElements = {
    epochJ2000Sec: j2000SecFromMs(epochMs),
    semiMajorKm,
    ecc,
    incDeg,
    raanDeg,
    argPerigeeDeg,
    meanAnomaly0Deg,
    satNum,
    epochMs,
    meanMotionRevPerDay,
  };
  assertElements(result);
  return result;
}

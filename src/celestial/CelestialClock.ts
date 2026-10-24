/**
 * CelestialClock —— 自写低精度天文星历（无 npm 依赖，96 页昼夜循环用）。
 *
 * 背景：96_oceanFFT.html 的昼夜循环需要太阳/月亮方向随日期与时刻变化。
 * 参考项目（threejswaterpro 复刻）用 @takram/three-atmosphere 的
 * getSunDirectionECEF / getMoonDirectionECEF，但本仓库不引入 npm 依赖，
 * 故按标准天文年历低精度算法自写（太阳 ~0.01°、月亮 ~0.3° 量级，
 * 远高于视觉需求的 ±0.5° 目标）。
 *
 * 约定（与参考项目 weather.ts 一致，见 .omc/tmp/vue3-threejs）：
 * - 固定 2026 非闰年：dayOfYear 1–365 可复现（第 1 天 = 1 月 1 日）。
 * - timeOfDay 为「当地平均太阳时」（0–24 小时，经度每 15° 差 1 小时），
 *   不随机器时区变化；UTC = timeOfDay - lonDeg/15。
 * - 输出为「归一化 ECEF」单位向量（CesiumGPU 全引擎语义：模长 1，
 *   方向同真实 ECEF 天体视方向）。
 *
 * 校准锚点（硬指标，tests/celestial/celestialClock.spec.ts 断言 <0.5°）：
 * 东京 lat=35.7455 / lon=139.8146：
 * - 夏至 dayOfYear=172、timeOfDay=12.0 → 太阳仰角 ≈ 77.69°
 * - 冬至 dayOfYear=355、timeOfDay=12.0 → 太阳仰角 ≈ 30.81°
 *
 * @example
 * ```typescript
 * const sun = sunDirectionECEF(172, 15, 31.15, 121.65);
 * sky.setSunDirection(sun);
 * const daylight = daylightFactor(sun, 31.15, 121.65); // 0=夜 1=昼
 * ```
 */

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

/** 固定 2026 非闰年（参考项目同款约定）。 */
export const CELESTIAL_YEAR = 2026;

/** J2000.0 儒略日（2000-01-01 12:00 UT）。 */
const JD_J2000 = 2451545.0;
/** 2026-01-01 0h UT 儒略日（2024-01-01=2460310.5 + 366 + 365 逐日累加）。 */
const JD_2026_0101 = 2461041.5;
/** 黄赤交角（deg）。任务约定值 23.4367°（真值 23.4393°，差 0.003° 可忽略）。 */
const OBLIQUITY_DEG = 23.4367;

function norm360(deg: number): number {
  return ((deg % 360) + 360) % 360;
}

/** 平滑阶梯（Hermite）：edge0→edge1 之间 0→1 平滑过渡。 */
export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = (x - edge0) / (edge1 - edge0);
  const c = t < 0 ? 0 : (t > 1 ? 1 : t);
  return c * c * (3 - 2 * c);
}

/**
 * 当地日期/时刻 → 儒略日（UT）。
 * @param dayOfYear 1–365（固定 2026 非闰年）
 * @param timeOfDay 当地平均太阳时 0–24
 * @param lonDeg 东经为正
 */
export function julianDay(dayOfYear: number, timeOfDay: number, lonDeg: number): number {
  const utHours = timeOfDay - lonDeg / 15;
  return JD_2026_0101 + (dayOfYear - 1) + utHours / 24;
}

function julianCenturies(jd: number): number {
  return (jd - JD_J2000) / 36525;
}

// ── 太阳视位置（天文年历低精度算法，精度 ~0.01°）──────────────────────────

function sunRaDecDeg(T: number): { raDeg: number; decDeg: number } {
  // 平黄经 / 平近点角 / 中心差 → 真黄经 → 视黄经（含光行差与章动主项近似）
  const L0 = 280.46646 + 36000.76983 * T + 0.0003032 * T * T;
  const M = 357.52911 + 35999.05029 * T - 0.0001537 * T * T;
  const Mr = M * DEG2RAD;
  const C = (1.914602 - 0.004817 * T - 0.000014 * T * T) * Math.sin(Mr)
    + (0.019993 - 0.000101 * T) * Math.sin(2 * Mr)
    + 0.000289 * Math.sin(3 * Mr);
  const omega = 125.04 - 1934.136 * T;
  const lambda = (L0 + C - 0.00569 - 0.00478 * Math.sin(omega * DEG2RAD)) * DEG2RAD;
  const eps = OBLIQUITY_DEG * DEG2RAD;
  return {
    raDeg: norm360(Math.atan2(Math.cos(eps) * Math.sin(lambda), Math.cos(lambda)) * RAD2DEG),
    decDeg: Math.asin(Math.sin(eps) * Math.sin(lambda)) * RAD2DEG,
  };
}

// ── 月球视位置（Meeus《Astronomical Algorithms》ELP2000 截断主项，~0.3°）──

function moonRaDecDeg(T: number): { raDeg: number; decDeg: number } {
  // 月球平黄经 / 平均距角 / 太阳平近点角 / 月球平近点角 / 升交点纬度参数
  const T2 = T * T;
  const Lp = 218.3164477 + 481267.88123421 * T - 0.0015786 * T2
    + T2 * T / 538841 - T2 * T2 / 65194000;
  const D = 297.8501921 + 445267.1114034 * T - 0.0018819 * T2;
  const M = 357.5291092 + 35999.0502909 * T;
  const Mp = 134.9633964 + 477198.8675055 * T + 0.0087414 * T2;
  const F = 93.2720950 + 483202.0175233 * T - 0.0036539 * T2;
  const E = 1 - 0.002516 * T - 0.0000074 * T2; // 地球轨道偏心率修正（只乘含 M 项）
  const s = (deg: number): number => Math.sin(deg * DEG2RAD);

  // 黄经周期项（Meeus 表 47.A 主项截断；E² 高阶项差 <0.05° 已舍）
  const lambdaDeg = Lp
    + 6.289 * s(Mp)
    + 1.274 * s(2 * D - Mp)
    + 0.658 * s(2 * D)
    + 0.214 * s(2 * Mp)
    - 0.186 * E * s(M)
    - 0.114 * s(2 * F)
    + 0.059 * s(2 * D - 2 * Mp)
    + 0.057 * E * s(2 * D - M - Mp)
    + 0.053 * E * s(2 * D + Mp)
    + 0.046 * E * s(2 * D - M)
    - 0.041 * E * s(M - Mp)
    - 0.035 * s(D)
    - 0.031 * E * s(M + Mp);

  // 黄纬周期项（表 47.B 主项截断）
  const betaDeg = 5.128 * s(F)
    + 0.280 * s(Mp + F)
    + 0.277 * s(Mp - F)
    + 0.173 * s(2 * D - F)
    + 0.055 * s(2 * D + F - Mp)
    + 0.046 * s(2 * D - F - Mp)
    + 0.033 * s(2 * D + F)
    + 0.017 * s(2 * Mp + F);

  // 黄道 → 赤道
  const eps = OBLIQUITY_DEG * DEG2RAD;
  const lambda = lambdaDeg * DEG2RAD;
  const beta = betaDeg * DEG2RAD;
  return {
    raDeg: norm360(Math.atan2(
      Math.sin(lambda) * Math.cos(eps) - Math.tan(beta) * Math.sin(eps),
      Math.cos(lambda),
    ) * RAD2DEG),
    decDeg: Math.asin(
      Math.sin(beta) * Math.cos(eps) + Math.cos(beta) * Math.sin(eps) * Math.sin(lambda),
    ) * RAD2DEG,
  };
}

// ── 格林尼治恒星时 + 地平坐标 → 归一化 ECEF ────────────────────────────────

/** 格林尼治平恒星时（deg，IAU 1982 多项式）。 */
function gmstDeg(jd: number): number {
  const T = julianCenturies(jd);
  return norm360(280.46061837 + 360.98564736629 * (jd - JD_J2000)
    + 0.000387933 * T * T - (T * T * T) / 38710000);
}

/**
 * 赤道坐标（RA/Dec）→ 观测点地平坐标 → 归一化 ECEF 单位向量。
 * ENU 基（球面近似，方向与引擎数值差分 ENU 差 <0.1°，视觉无影响）：
 *   up    = (cosφcosλ, cosφsinλ, sinφ)
 *   east  = (-sinλ, cosλ, 0)
 *   north = (-sinφcosλ, -sinφsinλ, cosφ)
 */
function raDecToEcef(
  raDeg: number, decDeg: number, jd: number, latDeg: number, lonDeg: number,
): [number, number, number] {
  // 本地时角（H = 格林尼治恒星时 + 经度 - 赤经；西为正的天文约定）
  const H = norm360(gmstDeg(jd) + lonDeg - raDeg) * DEG2RAD;
  const phi = latDeg * DEG2RAD;
  const dec = decDeg * DEG2RAD;
  const sinEl = Math.sin(phi) * Math.sin(dec) + Math.cos(phi) * Math.cos(dec) * Math.cos(H);
  const el = Math.asin(sinEl < -1 ? -1 : (sinEl > 1 ? 1 : sinEl));
  // 方位角（北起东向）：天体过中天后向西（az > 180°）
  const az = Math.atan2(
    -Math.cos(dec) * Math.sin(H),
    Math.sin(dec) * Math.cos(phi) - Math.cos(dec) * Math.sin(phi) * Math.cos(H),
  );

  const cosEl = Math.cos(el);
  const E = cosEl * Math.sin(az);
  const N = cosEl * Math.cos(az);
  const U = Math.sin(el);

  const sp = Math.sin(phi);
  const cp = Math.cos(phi);
  const sl = Math.sin(lonDeg * DEG2RAD);
  const cl = Math.cos(lonDeg * DEG2RAD);
  // dir = east·E + north·N + up·U；ENU 基正交归一 → 结果即单位向量
  return [
    -sl * E - sp * cl * N + cp * cl * U,
    cl * E - sp * sl * N + cp * sl * U,
    cp * N + sp * U,
  ];
}

/**
 * 太阳方向（归一化 ECEF 单位向量）。
 * @param dayOfYear 1–365（固定 2026 非闰年）
 * @param timeOfDay 当地平均太阳时 0–24
 * @param latDeg 纬度（北正）
 * @param lonDeg 经度（东正）
 */
export function sunDirectionECEF(
  dayOfYear: number, timeOfDay: number, latDeg: number, lonDeg: number,
): [number, number, number] {
  const jd = julianDay(dayOfYear, timeOfDay, lonDeg);
  const { raDeg, decDeg } = sunRaDecDeg(julianCenturies(jd));
  return raDecToEcef(raDeg, decDeg, jd, latDeg, lonDeg);
}

/**
 * 月亮方向（归一化 ECEF 单位向量）。独立星历（Meeus 截断主项），
 * 非太阳反方向——月出没时刻与太阳昼夜循环相互独立。
 */
export function moonDirectionECEF(
  dayOfYear: number, timeOfDay: number, latDeg: number, lonDeg: number,
): [number, number, number] {
  const jd = julianDay(dayOfYear, timeOfDay, lonDeg);
  const { raDeg, decDeg } = moonRaDecDeg(julianCenturies(jd));
  return raDecToEcef(raDeg, decDeg, jd, latDeg, lonDeg);
}

/** 观测点本地 up 向量（归一化 ECEF）。 */
export function upVectorECEF(latDeg: number, lonDeg: number): [number, number, number] {
  const phi = latDeg * DEG2RAD;
  const sl = Math.sin(lonDeg * DEG2RAD);
  const cl = Math.cos(lonDeg * DEG2RAD);
  return [Math.cos(phi) * cl, Math.cos(phi) * sl, Math.sin(phi)];
}

/** 天体仰角（deg，地平为 0，天顶 90，地下为负）。 */
export function elevationDeg(
  dir: readonly [number, number, number], latDeg: number, lonDeg: number,
): number {
  const up = upVectorECEF(latDeg, lonDeg);
  const dot = dir[0] * up[0] + dir[1] * up[1] + dir[2] * up[2];
  const c = dot < -1 ? -1 : (dot > 1 ? 1 : dot);
  return Math.asin(c) * RAD2DEG;
}

/**
 * 昼光因子：太阳仰角 smoothstep(-6°, +8°)。
 * -6° 为民用晨昏蒙影下界（天全黑），+8° 全昼；中间为日出/日落过渡带。
 */
export function daylightFactor(
  sunDir: readonly [number, number, number], latDeg: number, lonDeg: number,
): number {
  return smoothstep(-6, 8, elevationDeg(sunDir, latDeg, lonDeg));
}

// ── 日期/时刻工具（96 页 UI 标签 + 动画跨日/跨年循环）─────────────────────

/** 2026 非闰年每月天数。 */
const MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] as const;

/**
 * 跨日/跨年循环归一：总小时数对 365*24 取欧几里得模（负数倒放也回正）。
 * 例：(170, 25) → (171, 1)；(1, -1) → (365, 23)；(365, 24) → (1, 0)。
 */
export function normalizeLocalDate(
  dayOfYear: number, timeOfDay: number,
): { dayOfYear: number; timeOfDay: number } {
  const d = Number.isFinite(dayOfYear) ? dayOfYear : 170;
  const t = Number.isFinite(timeOfDay) ? timeOfDay : 15;
  const hoursPerYear = 365 * 24;
  const total = ((d - 1) * 24 + t) % hoursPerYear;
  const w = (total + hoursPerYear) % hoursPerYear;
  return { dayOfYear: Math.floor(w / 24) + 1, timeOfDay: w % 24 };
}

/** dayOfYear（1–365）→ 'MM/DD'（固定 2026 非闰年）。 */
export function formatDayLabel(dayOfYear: number): string {
  const day = Math.min(365, Math.max(1, Math.round(Number.isFinite(dayOfYear) ? dayOfYear : 1)));
  let rest = day;
  let month = 1;
  for (let i = 0; i < MONTH_DAYS.length; i++) {
    if (rest <= MONTH_DAYS[i]) { month = i + 1; break; }
    rest -= MONTH_DAYS[i];
  }
  return `${String(month).padStart(2, '0')}/${String(rest).padStart(2, '0')}`;
}

/** timeOfDay（0–24 小时）→ 'HH:MM'（向下取整分，负/越界回绕）。 */
export function formatTimeLabel(timeOfDay: number): string {
  const t = Number.isFinite(timeOfDay) ? timeOfDay : 0;
  const w = ((t % 24) + 24) % 24;
  const hh = String(Math.floor(w)).padStart(2, '0');
  const mi = String(Math.floor((w - Math.floor(w)) * 60)).padStart(2, '0');
  return `${hh}:${mi}`;
}

import { describe, expect, it } from 'vitest';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';
import { Measure } from '../../src/analysis/Measure';

/**
 * measureAccuracy.spec.ts – Measure 贴地 / 量距精度闸门（2026-11-24）。
 *
 * 真值：测试内独立实现的 Vincenty 反算（1975，毫米级），不依赖被测代码；
 * 真值本身先对公开基准自检（赤道弧、子午象限弧、Vincenty 论文算例、数值积分）。
 * 端点由两种正变换生成，分别对应引擎的两种高度约定：
 *  - 沿法线的大地高：`Cartesian3.fromDegrees(lon, lat, h)`（Entity / 用户坐标）；
 *  - 沿径向缩放 × (1 + h / a)：`ecefFromLonLatHeight`（地形网格、相机、拾取）。
 * 椭球为 WGS84：a = 6378137 m、b = 6356752.3142 m（与引擎 POLAR_RATIO 同值）。
 *
 * 背景：`clampToEllipsoid` 原先归一化到 |p| = 1（落在单位球而不是椭球面，45° 的点
 * 高出地表 10.6 km、极点 21.4 km，矩形角点因此浮空）；`_andoyerLambert` 原先取
 * asin(z) 当纬度（地心纬度而不是大地纬度）。现在经纬度取精确逆解
 * （`Cartographic.fromCartesian`，Bowring 初值 + 牛顿迭代）。同一线段表上
 * `Measure.distance([a, b], true)` 对 Vincenty 的相对误差（实测，node 数值脚本）：
 *
 *   线段                       Vincenty(m)     改前        改后
 *   赤道东西向 1° 经度           111 319.491   0.00000%   0.00000%
 *   30°N 东西向 1° 经度           96 485.974  +0.16641%  +0.00004%
 *   45°N 东西向 1° 经度           78 846.335  +0.33401%  −0.00014%
 *   60°N 东西向 1° 经度           55 799.470  +0.50281%  −0.00053%
 *   45°S 东西向 1° 经度（西经）     78 846.335  +0.33401%  −0.00014%
 *   经线向 1° 纬度（30°N）        110 860.926  −0.32890%  +0.00049%
 *   斜向 30N/110E → 45N/125E   2 121 145.803  −0.01274%  +0.00027%
 *   短段 ~1 km                        952.836  −0.11323%  −0.00001%
 *   长段 ~2000 km 东西向        1 927 254.593  +0.16770%  +0.00004%
 *   长段 ~2000 km 南北向        1 995 131.765  −0.35297%  +0.00036%
 *
 *   最大 |相对误差|：改前 0.503%，改后 0.00053%。
 *
 * 退化守卫（2026-11-25，2b 节）：`_andoyerLambert` 的 `s < 1e-18 || c < 1e-18`
 * 原先一律返回 0——近重合段（s ≈ 角距²/4，地表弦长 < ~1.3 cm）被整个吞掉，
 * 近对跖点量出 0。
 */

// ── 测试侧独立定义（不从被测代码 import 常量）────────────────────────────────

/** WGS84 半长轴（米）。 */
const A = 6378137.0;
/** WGS84 半短轴（米）。 */
const B = 6356752.3142;
/** 第一偏心率平方 e² = 1 − b²/a²。 */
const E2 = 1.0 - (B / A) * (B / A);
const DEG = Math.PI / 180;
/** 量距断言界：相对误差 0.05%。 */
const DISTANCE_REL_TOL = 5e-4;
/** 贴地断言界（归一化单位 / rad）：1e-12 ≈ 6 µm。 */
const SNAP_TOL = 1e-12;

/**
 * 归一化椭球正变换（径向高度约定）：大地经纬度（度）+ 高度（米）→ 归一化 ECEF
 * （a = 1），高度沿径向缩放（1 + h / a），与 ecefFromLonLatHeight 同式。
 */
function ellipsoidPoint(lonDeg: number, latDeg: number, heightM = 0): Cartesian3 {
  const lon = lonDeg * DEG;
  const lat = latDeg * DEG;
  const sinLat = Math.sin(lat);
  const n = 1 / Math.sqrt(1 - E2 * sinLat * sinLat);
  const scale = 1 + heightM / A;
  return new Cartesian3(
    n * Math.cos(lat) * Math.cos(lon) * scale,
    n * Math.cos(lat) * Math.sin(lon) * scale,
    n * (1 - E2) * sinLat * scale,
  );
}

/** 米制 ECEF（`Cartesian3.fromDegrees` / `fromRadians` 的返回）→ 归一化 ECEF。 */
function normalisedOf(metres: Cartesian3): Cartesian3 {
  return new Cartesian3(metres.x / A, metres.y / A, metres.z / A);
}

/** 椭球面隐式方程残差 x² + y² + z²/(1−e²) − 1（h = 0 的点为 0）。 */
function ellipsoidResidual(p: Cartesian3): number {
  return p.x * p.x + p.y * p.y + (p.z * p.z) / (1 - E2) - 1;
}

/**
 * 归一化 ECEF → 大地经纬度（rad）+ 大地高（米）：测试内独立实现的定点迭代
 * （h = ρ/cosφ − N，tanφ = z / (ρ·(1 − e²·N/(N+h)))），与被测实现所用的
 * `Cartographic.fromCartesian`（Bowring 初值 + 牛顿迭代）不是同一个算法。
 */
function geodeticOf(p: Cartesian3): { lon: number; lat: number; heightM: number } {
  const x = p.x * A;
  const y = p.y * A;
  const z = p.z * A;
  const rho = Math.hypot(x, y);
  const lon = Math.atan2(y, x);
  if (rho < 1e-6) {
    return { lon, lat: z >= 0 ? Math.PI / 2 : -Math.PI / 2, heightM: Math.abs(z) - B };
  }
  const prime = (lat: number): number => A / Math.sqrt(1 - E2 * Math.sin(lat) * Math.sin(lat));
  let lat = Math.atan2(z, rho * (1 - E2));
  for (let i = 0; i < 100; i++) {
    const n = prime(lat);
    const height = rho / Math.cos(lat) - n;
    const next = Math.atan2(z, rho * (1 - (E2 * n) / (n + height)));
    const done = Math.abs(next - lat) < 1e-16;
    lat = next;
    if (done) break;
  }
  return { lon, lat, heightM: rho / Math.cos(lat) - prime(lat) };
}

/**
 * Vincenty 反算（1975）：大地经纬度（rad）→ 椭球测地线长（米）。
 * 经典 λ 迭代 + A / B 级数修正，对非对跖点收敛到毫米级。
 */
function vincentyInverse(lon1: number, lat1: number, lon2: number, lat2: number): number {
  const a = A;
  const b = B;
  const f = (a - b) / a;
  const L = lon2 - lon1;
  const U1 = Math.atan((1 - f) * Math.tan(lat1));
  const U2 = Math.atan((1 - f) * Math.tan(lat2));
  const sinU1 = Math.sin(U1);
  const cosU1 = Math.cos(U1);
  const sinU2 = Math.sin(U2);
  const cosU2 = Math.cos(U2);

  let lambda = L;
  let sinSigma = 0;
  let cosSigma = 0;
  let sigma = 0;
  let cos2SigmaM = 0;
  let sinAlpha = 0;
  let cos2Alpha = 1;
  let converged = false;
  for (let iteration = 0; iteration < 200 && !converged; iteration++) {
    const sinLambda = Math.sin(lambda);
    const cosLambda = Math.cos(lambda);
    sinSigma = Math.sqrt(
      (cosU2 * sinLambda) ** 2 + (cosU1 * sinU2 - sinU1 * cosU2 * cosLambda) ** 2,
    );
    if (sinSigma === 0) return 0; // 两点重合
    cosSigma = sinU1 * sinU2 + cosU1 * cosU2 * cosLambda;
    sigma = Math.atan2(sinSigma, cosSigma);
    sinAlpha = (cosU1 * cosU2 * sinLambda) / sinSigma;
    cos2Alpha = 1 - sinAlpha * sinAlpha;
    cos2SigmaM = cos2Alpha === 0 ? 0 : cosSigma - (2 * sinU1 * sinU2) / cos2Alpha; // 赤道上 cos²α = 0
    const C = (f / 16) * cos2Alpha * (4 + f * (4 - 3 * cos2Alpha));
    const lambdaPrev = lambda;
    lambda =
      L +
      (1 - C) *
        f *
        sinAlpha *
        (sigma + C * sinSigma * (cos2SigmaM + C * cosSigma * (-1 + 2 * cos2SigmaM * cos2SigmaM)));
    converged = Math.abs(lambda - lambdaPrev) < 1e-12;
  }
  if (!converged || Number.isNaN(lambda)) {
    throw new Error('vincentyInverse: 未收敛（对跖点超出适用范围）');
  }

  const u2 = (cos2Alpha * (a * a - b * b)) / (b * b);
  const bigA = 1 + (u2 / 16384) * (4096 + u2 * (-768 + u2 * (320 - 175 * u2)));
  const bigB = (u2 / 1024) * (256 + u2 * (-128 + u2 * (74 - 47 * u2)));
  const cos2SigmaM2 = cos2SigmaM * cos2SigmaM;
  const sinSigma2 = sinSigma * sinSigma;
  const deltaSigma =
    bigB *
    sinSigma *
    (cos2SigmaM +
      (bigB / 4) *
        (cosSigma * (-1 + 2 * cos2SigmaM2) -
          (bigB / 6) * cos2SigmaM * (-3 + 4 * sinSigma2) * (-3 + 4 * cos2SigmaM2)));
  return b * bigA * (sigma - deltaSigma);
}

/** 度制经纬度的 Vincenty 反算。 */
function geodesicMetres(lon1: number, lat1: number, lon2: number, lat2: number): number {
  return vincentyInverse(lon1 * DEG, lat1 * DEG, lon2 * DEG, lat2 * DEG);
}

/** 子午弧长 ∫ M(φ) dφ 的 Simpson 积分（M = 子午圈曲率半径）。 */
function meridianArcMetres(lat1: number, lat2: number, intervals = 2000): number {
  const m = (phi: number): number => (A * (1 - E2)) / (1 - E2 * Math.sin(phi) * Math.sin(phi)) ** 1.5;
  const h = (lat2 - lat1) / intervals;
  let sum = m(lat1) + m(lat2);
  for (let i = 1; i < intervals; i++) {
    sum += m(lat1 + i * h) * (i % 2 === 1 ? 4 : 2);
  }
  return (sum * h) / 3;
}

/**
 * 断言 `clamped` 就是「(lonDeg, latDeg) 的地表点」：与测试内正变换的位置差、
 * 独立反算的经纬度差、椭球面隐式方程残差都 ≤ 1e-12。
 */
function expectSurfacePointAt(clamped: Cartesian3, lonDeg: number, latDeg: number, tag: string): void {
  expect(
    Cartesian3.distance(clamped, ellipsoidPoint(lonDeg, latDeg)),
    `${tag}：与正变换地表点的位置差`,
  ).toBeLessThan(SNAP_TOL);
  const g = geodeticOf(clamped);
  expect(Math.abs(g.lon - lonDeg * DEG), `${tag}：经度 ${(g.lon / DEG).toFixed(9)}`).toBeLessThan(SNAP_TOL);
  expect(Math.abs(g.lat - latDeg * DEG), `${tag}：纬度 ${(g.lat / DEG).toFixed(9)}`).toBeLessThan(SNAP_TOL);
  expect(Math.abs(ellipsoidResidual(clamped)), `${tag}：椭球面隐式方程残差`).toBeLessThan(SNAP_TOL);
}

// ── 1. 真值与参照的自检 ───────────────────────────────────────────────────────

describe('真值自检：Vincenty 反算与公开基准一致', () => {
  it('赤道 1° 经度差 = a·π/180（< 1e-6 m）', () => {
    expect(Math.abs(vincentyInverse(0, 0, DEG, 0) - (A * Math.PI) / 180)).toBeLessThan(1e-6);
  });

  it('赤道 → 北极的子午象限弧 = 10 001 965.729 m（< 1e-3 m）', () => {
    expect(Math.abs(vincentyInverse(0, 0, 0, Math.PI / 2) - 10001965.729)).toBeLessThan(1e-3);
  });

  it('Vincenty (1975) 标准算例 Flinders Peak → Buninyong = 54 972.271 m（< 1e-3 m）', () => {
    // (-37°57′03.72030″, 144°25′29.52440″) → (-37°39′10.15610″, 143°55′35.38390″)
    const dms = (d: number, m: number, s: number): number => d + m / 60 + s / 3600;
    const s = vincentyInverse(
      dms(144, 25, 29.52440) * DEG,
      -dms(37, 57, 3.72030) * DEG,
      dms(143, 55, 35.38390) * DEG,
      -dms(37, 39, 10.15610) * DEG,
    );
    expect(Math.abs(s - 54972.271)).toBeLessThan(1e-3);
  });

  it('子午弧 30° → 31° 与子午圈曲率半径的 Simpson 积分一致（相对 < 1e-9）', () => {
    const vincenty = vincentyInverse(110 * DEG, 30 * DEG, 110 * DEG, 31 * DEG);
    const integral = meridianArcMetres(30 * DEG, 31 * DEG);
    expect(Math.abs(vincenty - integral) / integral).toBeLessThan(1e-9);
  });
});

describe('参照自检：独立大地反算 geodeticOf 与引擎 Cartographic.fromCartesian 互证', () => {
  it('两种高度约定的点（含负高 / 南北半球）：< 1e-13 rad，< 1e-6 m', () => {
    // geodeticOf 是下面「经纬度不变」断言的独立参照（定点迭代），先证明它与
    // 另一套算法（引擎的 Bowring + 牛顿）给出同一个答案。
    const samples: Array<[string, Cartesian3]> = [
      ['径向 +5 km', ellipsoidPoint(114.30, 30.59, 5000)],
      ['径向 +30 km', ellipsoidPoint(110, -80, 30_000)],
      ['法线 +20 km', normalisedOf(Cartesian3.fromDegrees(-75.28, 40.08, 20_000))],
      ['法线 −3 km', normalisedOf(Cartesian3.fromDegrees(45, -45, -3000))],
    ];
    for (const [label, p] of samples) {
      const mine = geodeticOf(p);
      const engine = Cartographic.fromCartesian(new Cartesian3(p.x * A, p.y * A, p.z * A));
      expect(Math.abs(mine.lon - engine.longitude), `${label}：经度`).toBeLessThan(1e-13);
      expect(Math.abs(mine.lat - engine.latitude), `${label}：纬度`).toBeLessThan(1e-13);
      expect(Math.abs(mine.heightM - engine.height * A), `${label}：大地高`).toBeLessThan(1e-6);
    }
  });
});

// ── 2. Measure.distance 对 Vincenty ───────────────────────────────────────────

/** [说明, lon1, lat1, lon2, lat2]（度）。 */
const SEGMENTS: Array<[string, number, number, number, number]> = [
  ['赤道东西向，跨度 1° 经度', 110, 0, 111, 0],
  ['30°N 东西向，跨度 1° 经度', 110, 30, 111, 30],
  ['45°N 东西向，跨度 1° 经度', 110, 45, 111, 45],
  ['60°N 东西向，跨度 1° 经度', 110, 60, 111, 60],
  ['45°S 东西向（西经），跨度 1° 经度', -75, -45, -74, -45],
  ['经线向，跨度 1° 纬度（30°N）', 110, 30, 110, 31],
  ['斜向 (30°N, 110°E) → (45°N, 125°E)', 110, 30, 125, 45],
  ['短段 ~1 km', 114.30, 30.59, 114.3065, 30.5965],
  ['长段 ~2000 km，东西向', 100, 30, 120, 30],
  ['长段 ~2000 km，南北向', 110, 20, 110, 38],
];

/** 带高度短线用：地面点 G 与其正北约 998 m 的 N。 */
const GROUND: [number, number] = [114.30, 30.59];
const NORTH: [number, number] = [114.30, 30.599];

describe('Measure.distance 对 Vincenty 反算的相对误差 < 0.05%', () => {
  it.each(SEGMENTS)('%s', (_label, lon1, lat1, lon2, lat2) => {
    const a = ellipsoidPoint(lon1, lat1);
    const b = ellipsoidPoint(lon2, lat2);
    const truth = geodesicMetres(lon1, lat1, lon2, lat2);
    const rel = (got: number): number => Math.abs(got - truth) / truth;

    // clamped = true：端点贴地后每段即纯地表测地线长
    expect(rel(Measure.distance([a, b], true))).toBeLessThan(DISTANCE_REL_TOL);
    // clamped = false（示例页 11 / 14 / 19 / 76 / 80 的用法）：地表点走同一条
    //「弦长 × 测地线/地表投影弦长」链，结果应相同
    expect(rel(Measure.distance([a, b]))).toBeLessThan(DISTANCE_REL_TOL);
  });

  it('三点折线 = 两段测地线长之和（< 0.05%）', () => {
    const points = [ellipsoidPoint(110, 30), ellipsoidPoint(111, 30.5), ellipsoidPoint(112, 31)];
    const truth = geodesicMetres(110, 30, 111, 30.5) + geodesicMetres(111, 30.5, 112, 31);
    expect(Math.abs(Measure.distance(points, true) - truth) / truth).toBeLessThan(DISTANCE_REL_TOL);
  });

  it('clamped = true 丢弃大地高：端点带 +5 km / −3 km（Cartesian3.fromDegrees，法线抬升）时结果与地表点一致', () => {
    const lifted = [
      normalisedOf(Cartesian3.fromDegrees(110, 30, 5000)),
      normalisedOf(Cartesian3.fromDegrees(111, 31, -3000)),
    ];
    const surface = Measure.distance([ellipsoidPoint(110, 30), ellipsoidPoint(111, 31)], true);
    expect(Measure.distance(lifted, true) / surface).toBeCloseTo(1, 9);
    // 对照：不贴地时高度差进入弦长，结果明显偏长
    expect(Measure.distance(lifted)).toBeGreaterThan(surface * 1.001);
  });

  it('两端都在 10 km 大地高、相距 ~1 km 的南北向短线：< 0.05%', () => {
    // 两端的纬度偏移同号同量级、基本抵消，闭式反解也能过（实测 +0.001%）——
    // 这一条说明行为，不承担判别；判别见下一条「一端地面、一端高空」。
    const a = normalisedOf(Cartesian3.fromDegrees(GROUND[0], GROUND[1], 10_000));
    const b = normalisedOf(Cartesian3.fromDegrees(NORTH[0], NORTH[1], 10_000));
    const truth = geodesicMetres(GROUND[0], GROUND[1], NORTH[0], NORTH[1]);
    expect(Math.abs(Measure.distance([a, b], true) - truth) / truth).toBeLessThan(DISTANCE_REL_TOL);
  });

  it('一端在地面、另一端在 10 km 大地高、相距 ~1 km 的南北向短线：< 0.05%（闭式反解偏 +2.9%）', () => {
    // 高空端的闭式纬度比真实大地纬度大 e²·sinφ·cosφ·h/(N+h) ≈ 4.6e-9 rad（≈29 m），
    // 地面端无偏移 → 线长多出约 29 m（+2.9%），远超 0.05%。精确逆解下无此偏差。
    const a = normalisedOf(Cartesian3.fromDegrees(GROUND[0], GROUND[1], 0));
    const b = normalisedOf(Cartesian3.fromDegrees(NORTH[0], NORTH[1], 10_000));
    const truth = geodesicMetres(GROUND[0], GROUND[1], NORTH[0], NORTH[1]);
    expect(truth).toBeGreaterThan(900);
    expect(truth).toBeLessThan(1100);
    expect(Math.abs(Measure.distance([a, b], true) - truth) / truth).toBeLessThan(DISTANCE_REL_TOL);
  });
});

// ── 2b. Measure.distance 退化段：近重合 / 近对跖 ─────────────────────────────

/** 赤道处子午圈曲率半径 M(0) = a(1 − e²)：沿 (0°E) 经线的米数 → 纬差（rad）。 */
const equatorMeridianRad = (metres: number): number => metres / (A * (1 - E2));

describe('Measure.distance 退化段：近重合不被吞成 0，近对跖不返回 0', () => {
  it('相距 5 mm 的两点：distance ≈ 0.005 m（相对误差 < 1e-6），clamped 两种取值一致', () => {
    const a = ellipsoidPoint(0, 0);
    const b = ellipsoidPoint(0, equatorMeridianRad(0.005) / DEG);
    const truth = geodesicMetres(0, 0, 0, equatorMeridianRad(0.005) / DEG);
    expect(Math.abs(truth - 0.005) / 0.005).toBeLessThan(1e-9); // 真值自检
    for (const clamped of [true, false]) {
      const got = Measure.distance([a, b], clamped);
      expect(Math.abs(got - 0.005) / 0.005, `clamped = ${clamped}`).toBeLessThan(1e-6);
      expect(Math.abs(got - truth) / truth, `clamped = ${clamped}`).toBeLessThan(1e-6);
    }
  });

  it('折线含一段近重合（8 mm）+ 一段 5 cm：两段都计入（对 Vincenty < 0.05%）', () => {
    const p = ellipsoidPoint(0, 0);
    const q = ellipsoidPoint(0, equatorMeridianRad(0.008) / DEG);
    const r = ellipsoidPoint(0, equatorMeridianRad(0.058) / DEG);
    const truth =
      geodesicMetres(0, 0, 0, equatorMeridianRad(0.008) / DEG) +
      geodesicMetres(0, equatorMeridianRad(0.008) / DEG, 0, equatorMeridianRad(0.058) / DEG);
    expect(Math.abs(truth - 0.058) / 0.058).toBeLessThan(1e-9); // 真值自检

    const got = Measure.distance([p, q, r], true);
    expect(Math.abs(got - truth) / truth).toBeLessThan(DISTANCE_REL_TOL);
    expect(got).toBeGreaterThan(0.0579); // 旧值 ≈ 0.050：8 mm 那一段被吞掉
  });

  it('完全重合的两点仍为 0', () => {
    const p = ellipsoidPoint(114.30, 30.59);
    for (const clamped of [true, false]) {
      expect(Measure.distance([p, p.clone()], clamped), `clamped = ${clamped}`).toBe(0);
    }
  });

  /** [说明, lon1, lat1, lon2, lat2, 真值（米）]（度）。 */
  const ANTIPODAL: Array<[string, number, number, number, number, number]> = [
    // 赤道半周长 = π·a（精确值）。
    ['赤道对跖 (0°E, 0°N) → (180°E, 0°N)', 0, 0, 180, 0, Math.PI * A],
    // 两极对跖 = 两个子午象限弧（10 001 965.729 m，见真值自检）；π·a 是一阶
    // 近似（按半径 = 半长轴的球估计，未含扁率），这里偏长 0.17%。
    ['两极对跖 (0°E, 90°N) → (0°E, 90°S)', 0, 90, 0, -90, 2 * 10001965.729],
  ];

  it.each(ANTIPODAL)('%s：distance 在真值的 ±1% 内（旧守卫返回 0）', (_label, lon1, lat1, lon2, lat2, truth) => {
    const a = ellipsoidPoint(lon1, lat1);
    const b = ellipsoidPoint(lon2, lat2);
    for (const clamped of [true, false]) {
      const got = Measure.distance([a, b], clamped);
      expect(Math.abs(got - truth) / truth, `clamped = ${clamped}`).toBeLessThan(0.01);
    }
  });
});

// ── 3. Measure.clampToEllipsoid ───────────────────────────────────────────────

/** [说明, lon, lat, 大地高(m)]：Cartesian3.fromDegrees（法线抬升），含 10 km / 100 km。 */
const SITES: Array<[string, number, number, number]> = [
  ['赤道本初子午线，h = 5 km', 0, 0, 5000],
  ['武汉（86 页），h = 50 m', 114.30, 30.59, 50],
  ['45°N，h = −3 km（椭球面以内）', 110, 45, -3000],
  ['费城（20 页，西经），h = 10 km', -75.28, 40.08, 10000],
  ['悉尼（南半球），h = 600 m', 151.2, -33.9, 600],
  ['近对径经线，h = 1 km', 179.5, 60, 1000],
  ['近北极，h = 2 km', 110, 89.9, 2000],
  ['南极内陆，h = 100 km', -120, -80, 100000],
  ['东南斜向（45°S），h = 0', 45, -45, 0],
];

describe('Measure.clampToEllipsoid：任意点精确落到其大地经纬度的椭球面（h = 0）', () => {
  it.each(SITES)('%s：贴地后大地经纬度不变（≤ 1e-12 rad）且在椭球面上', (label, lon, lat, heightM) => {
    const lifted = normalisedOf(Cartesian3.fromDegrees(lon, lat, heightM));
    const clamped = Measure.clampToEllipsoid(lifted);
    expectSurfacePointAt(clamped, lon, lat, label);
    // 独立反算的大地高为 0（迭代舍入 ~1e-9 m 量级）
    expect(Math.abs(geodeticOf(clamped).heightM), `${label}：大地高`).toBeLessThan(1e-6);
  });

  it('径向缩放点（× (1 + h/a)，地形 / 相机约定）：h = 0 与闭式反解同点；h ≠ 0 落在其真实大地纬度的地表点，与闭式差「径向倾斜」', () => {
    const sites: Array<[number, number]> = [[114.30, 30.59], [-75.28, 40.08], [151.2, -33.9]];
    for (const [lon, lat] of sites) {
      // h = 0：径向射线与椭球面的交点 = 闭式反解的地表点 = 正变换地表点
      expectSurfacePointAt(Measure.clampToEllipsoid(ellipsoidPoint(lon, lat)), lon, lat, `(${lon}, ${lat}) h = 0`);

      for (const h of [800, 5000, 260_000]) {
        const lifted = ellipsoidPoint(lon, lat, h);
        const got = Measure.clampToEllipsoid(lifted);
        const tag = `(${lon}, ${lat}) h = ${h}`;
        // 贴地结果 = 该点真实大地经纬度的地表点（独立反算给参照）
        const g = geodeticOf(lifted);
        expectSurfacePointAt(got, g.lon / DEG, g.lat / DEG, tag);

        // 与闭式反解（= 生成经纬度的地表点）的差：径向抬升点的真实大地纬度比生成
        // 纬度小 e²·sinφ·cosφ·h/(a+h)（一阶估计；实测比值在 0.95–1.05 内）。
        // 800 m ≈ 2.6 m、5 km ≈ 16 m、260 km ≈ 0.8 km。这是两种高度约定固有的
        // 差别，不是逆解误差。
        const tilt = (E2 * Math.abs(Math.sin(lat * DEG) * Math.cos(lat * DEG)) * h) / (A + h);
        const gap = Cartesian3.distance(got, ellipsoidPoint(lon, lat));
        expect(gap, `${tag}：径向倾斜下界`).toBeGreaterThan(tilt * 0.95);
        expect(gap, `${tag}：径向倾斜上界`).toBeLessThan(tilt * 1.05 + SNAP_TOL);
      }
    }
  });

  it('两极：z = ±b/a、模长 = b/a、经度分量归零', () => {
    for (const sign of [1, -1]) {
      const out = Measure.clampToEllipsoid(ellipsoidPoint(110, 90 * sign, 3000));
      expect(Math.abs(out.z - (sign * B) / A)).toBeLessThan(SNAP_TOL);
      expect(Math.abs(Cartesian3.magnitude(out) - B / A)).toBeLessThan(SNAP_TOL);
      expect(Math.abs(out.x) + Math.abs(out.y)).toBeLessThan(SNAP_TOL);
    }
  });

  it('不再是单位球：45° 贴地点模长 ≈ 0.99833（< 1），赤道仍为 1', () => {
    const mid = Cartesian3.magnitude(Measure.clampToEllipsoid(ellipsoidPoint(110, 45, 0)));
    expect(mid).toBeGreaterThan(0.998);
    expect(mid).toBeLessThan(0.999);
    expect(Cartesian3.magnitude(Measure.clampToEllipsoid(ellipsoidPoint(0, 0, 3000)))).toBeCloseTo(1, 12);
  });

  it('回归：已在椭球面上的点幂等（≤ 1e-12）', () => {
    const sites: Array<[number, number]> = [
      [0, 0], [114.30, 30.59], [-75.28, 40.08], [151.2, -33.9], [179.5, 60], [110, -80],
    ];
    for (const [lon, lat] of sites) {
      const surface = ellipsoidPoint(lon, lat);
      const once = Measure.clampToEllipsoid(surface);
      const twice = Measure.clampToEllipsoid(once);
      expect(Cartesian3.distance(once, surface), `(${lon}, ${lat}) 首次`).toBeLessThan(SNAP_TOL);
      expect(Cartesian3.distance(twice, once), `(${lon}, ${lat}) 二次`).toBeLessThan(SNAP_TOL);
    }
  });

  it('零向量原样返回；传入 result 时写入并返回同一对象，入参不被修改', () => {
    const zero = Measure.clampToEllipsoid(new Cartesian3(0, 0, 0));
    expect(zero.x).toBe(0);
    expect(zero.y).toBe(0);
    expect(zero.z).toBe(0);

    const input = normalisedOf(Cartesian3.fromDegrees(114.30, 30.59, 50));
    const snapshot = input.clone();
    const result = new Cartesian3();
    const out = Measure.clampToEllipsoid(input, result);
    expect(out).toBe(result);
    expect(Math.abs(ellipsoidResidual(out))).toBeLessThan(SNAP_TOL);
    expect(input.x).toBe(snapshot.x);
    expect(input.y).toBe(snapshot.y);
    expect(input.z).toBe(snapshot.z);
  });

  it('DrawHandler 矩形角点链：clampToEllipsoid(Cartesian3.fromRadians(lon, lat) ÷ a) 落在输入经纬度的地表点', () => {
    // DrawHandler._rectanglePositions 的角点正是这个组合（米制先除以赤道半径）。
    // 旧实现把它归一化到单位球，45° 的角点高出地表 10.6 km（矩形浮空的根因）。
    const metres = Cartesian3.fromRadians(111 * DEG, 45 * DEG);
    expectSurfacePointAt(Measure.clampToEllipsoid(normalisedOf(metres)), 111, 45, '矩形角点');
  });
});

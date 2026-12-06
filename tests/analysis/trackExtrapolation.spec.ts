import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import {
  estimateKinematics,
  extrapolate,
  uncertaintyCone,
  buildUncertaintyBand,
  ecefMeters,
  primeVerticalRadius,
  meridionalRadius,
  type TrackSample,
  type TrackKinematics,
} from '../../src/analysis/TrackExtrapolation';

/**
 * TrackExtrapolation 回归测试（包 D1 · 125 页）。
 *
 * 合成航迹全部在局部东—北切平面（米制）里按解析公式生成，再用参考点纬度的
 * 曲率半径换算成经纬度——与被测模块的坐标换算相互独立（测试只用一次换算，
 * 模块要反解出速度 / 转向率）。真实数据用例读 `public/data/trakline.json`
 * 第 1 条航迹（100 点 / 3 s 一点），数值区间由独立手算给出（见各用例注释）。
 */

const DEG = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

/** 局部切平面 (e, n) 米 → 相对参考点 (lon0, lat0) 的经纬度（用参考点纬度 + 高度的曲率半径）。 */
function enuToLonLat(lon0: number, lat0: number, e: number, n: number, alt = 0): [number, number] {
  const latRad = lat0 * DEG;
  const mPerDegLon = (primeVerticalRadius(latRad) + alt) * Math.cos(latRad) * DEG;
  const mPerDegLat = (meridionalRadius(latRad) + alt) * DEG;
  return [lon0 + e / mPerDegLon, lat0 + n / mPerDegLat];
}

/**
 * 等速直线（大地线）航迹：测试侧独立实现——对大地线方程
 *   dφ/ds = cos α / (M+h)，dλ/ds = sin α / (N+h)cos φ，dα/ds = sin α·tan φ / N
 * 用 RK4（步长 5 m）积分；与被测模块的中点法推进互不依赖。
 */
function straightTrack(lon0: number, lat0: number, headingDeg: number, speed: number, count: number, dtMs = 3000, alt = 500, climbMps = 2): TrackSample[] {
  const out: TrackSample[] = [];
  const h0 = alt;
  const deriv = (latRad: number, a: number, h: number): [number, number, number] => {
    const n = primeVerticalRadius(latRad);
    const m = meridionalRadius(latRad);
    return [
      Math.cos(a) / (m + h),
      Math.sin(a) / ((n + h) * Math.cos(latRad)),
      (Math.sin(a) * Math.tan(latRad)) / n,
    ];
  };
  let latRad = lat0 * DEG, lon = lon0, a = headingDeg * DEG;
  const rk4 = (ds: number, h: number): void => {
    const k1 = deriv(latRad, a, h);
    const k2 = deriv(latRad + 0.5 * ds * k1[0], a + 0.5 * ds * k1[2], h);
    const k3 = deriv(latRad + 0.5 * ds * k2[0], a + 0.5 * ds * k2[2], h);
    const k4 = deriv(latRad + ds * k3[0], a + ds * k3[2], h);
    latRad += (ds / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
    lon += ((ds / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])) * RAD2DEG;
    a += (ds / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]);
  };
  const sampleSpacingM = speed * dtMs / 1000;
  let s = 0;
  for (let i = 0; i < count; i++) {
    const target = i * sampleSpacingM;
    while (s < target - 1e-9) {
      const ds = Math.min(5, target - s);
      rk4(ds, h0 + climbMps * (s / speed));
      s += ds;
    }
    const t = s / speed;
    out.push({ time: 1_700_000_000_000 + Math.round(t * 1000), lon, lat: latRad * RAD2DEG, alt: h0 + climbMps * t });
  }
  return out;
}

/**
 * 等速定转向率航迹：ω > 0 右转（圆心在起点正南 R 处，航向 90° + θ），ω < 0 左转（圆心正北）。
 * θ = |ω|·t，(e, n) = (R·sin θ, sign(ω)·R·(cos θ − 1))。
 */
function circleTrack(lon0: number, lat0: number, speed: number, omega: number, count: number, dtMs = 3000): TrackSample[] {
  const R = speed / Math.abs(omega);
  const s = Math.sign(omega);
  const out: TrackSample[] = [];
  for (let i = 0; i < count; i++) {
    const t = i * dtMs / 1000;
    const th = Math.abs(omega) * t;
    const e = R * Math.sin(th);
    const n = s * R * (Math.cos(th) - 1);
    const [lon, lat] = enuToLonLat(lon0, lat0, e, n, 300);
    out.push({ time: 1_700_000_000_000 + i * dtMs, lon, lat, alt: 300 });
  }
  return out;
}

/** 手工构造的精确运动学状态（不经拟合，用来单独验证 extrapolate 的推进精度）。 */
function exactState(speed: number, headingRad: number, omega: number, climb = 0, lon0 = 131, lat0 = 31, alt0 = 300): TrackKinematics {
  return {
    t0: 0, lon0, lat0, alt0, speedMps: speed, headingRad, headingDeg: 0, turnRateRadPerSec: omega, turnRateDegPerSec: 0,
    climbRateMps: climb, vEastMps: 0, vNorthMps: 0, aEastMps2: 0, aNorthMps2: 0, fitRmseM: 0,
    sampleCount: 0, windowSpanSec: 0, modelOrder: 2,
  };
}

function distM(a: { lon: number; lat: number; alt: number }, b: { lon: number; lat: number; alt: number }): number {
  const p: [number, number, number] = [0, 0, 0];
  const q: [number, number, number] = [0, 0, 0];
  ecefMeters(a.lon, a.lat, a.alt, p);
  ecefMeters(b.lon, b.lat, b.alt, q);
  return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
}

function realTrack(): TrackSample[] {
  const url = new URL('../../public/data/trakline.json', import.meta.url);
  const data = JSON.parse(readFileSync(url, 'utf8')) as Array<{ trackline: Array<{ time: number; lon: number; lat: number; alt: number }> }>;
  return data[0].trackline.map((p) => ({ time: p.time, lon: p.lon, lat: p.lat, alt: p.alt }));
}

describe('estimateKinematics', () => {
  it('沿子午线等速正北（大地线 = 生成器直线）：速度 / 航向复原，转向率 0，残差 ≈ 0', () => {
    const s = estimateKinematics(straightTrack(131.0, 31.0, 0, 100, 20, 3000, 500, 0));
    expect(s.speedMps).toBeCloseTo(100, 7);
    expect(s.headingDeg).toBeCloseTo(0, 9);
    expect(s.turnRateDegPerSec).toBeCloseTo(0, 6);
    expect(s.climbRateMps).toBeCloseTo(0, 9);
    expect(s.vNorthMps).toBeCloseTo(100, 7);
    expect(Math.abs(s.vEastMps)).toBeLessThan(1e-9);
    expect(s.fitRmseM).toBeLessThan(1e-6);
    expect(s.sampleCount).toBe(8);
    expect(s.modelOrder).toBe(2);
    expect(s.t0).toBe(1_700_000_000_000 + 19 * 3000);
    expect(s.lon0).toBe(131);
    // 子午线弧长 5.7 km（M 随纬度略增，取中点曲率半径修正）
    const latMid = (31 * DEG) + 0.5 * (5700 / (meridionalRadius(31 * DEG) + 500));
    expect(s.lat0).toBeCloseTo(31 + (5700 / (meridionalRadius(latMid) + 500)) * RAD2DEG, 9);
  });

  it('爬升率：以 2 m/s 爬升的航迹 climbRate ≈ 2', () => {
    const s = estimateKinematics(straightTrack(131.0, 31.0, 0, 80, 12));
    expect(s.climbRateMps).toBeCloseTo(2, 3);
  });

  it('航向 0 = 北、顺时针为正：北偏西 30° 起飞的航迹末点航向 ≈ 330° + 大地线漂移（东分量为负）', () => {
    const s = estimateKinematics(straightTrack(114.0, 30.5, 330, 60, 12, 3000, 500, 0));
    // 1.98 km 大地线（航向 330°）的方位漂移 = sin α·tan φ·L / N ≈ −0.0052°
    const driftDeg = (Math.sin(330 * DEG) * Math.tan(30.5 * DEG) / primeVerticalRadius(30.5 * DEG)) * 1980 * RAD2DEG;
    expect(driftDeg).toBeCloseTo(-0.0052, 3);
    const endHeading = (330 + driftDeg) * DEG;
    expect(s.headingDeg).toBeCloseTo(330 + driftDeg, 3);
    expect(s.vNorthMps).toBeCloseTo(60 * Math.cos(endHeading), 3);
    expect(s.vEastMps).toBeCloseTo(60 * Math.sin(endHeading), 3);
    // 漂移已从转向率里扣掉：直线飞行的操纵转向率 ≈ 0（残差来自切平面东向尺度随纬度的 1e-4 变化）
    expect(Math.abs(s.turnRateDegPerSec)).toBeLessThan(2e-4);
  });

  it('右转圆弧（R = 20 km、V = 100 m/s）：转向率 ≈ +0.286°/s；左转为负', () => {
    // 末 8 点窗口 21 s，ωτ ≤ 0.105：二次模型对圆弧的截断偏差 ≈ (ωτ)²/12 ≈ 0.1%
    const omega = 0.005;
    const right = estimateKinematics(circleTrack(131.0, 31.0, 100, omega, 40));
    expect(right.turnRateRadPerSec / omega).toBeCloseTo(1, 2);
    expect(right.speedMps / 100).toBeCloseTo(1, 2);
    expect(right.fitRmseM).toBeLessThan(0.5);
    const left = estimateKinematics(circleTrack(131.0, 31.0, 100, -omega, 40));
    expect(left.turnRateRadPerSec / omega).toBeCloseTo(-1, 2);
  });

  it('半衰期加权：旧样本的离群点对估计的影响被压低（对比等权）', () => {
    const base = straightTrack(131.0, 31.0, 45, 80, 12);
    // 把窗口内最旧的样本横跳 2 km（一个离群值）
    const outlier = base.map((s, i) => (i === base.length - 8 ? { ...s, lat: s.lat + 2 / 111_000 } : s));
    const fresh = estimateKinematics(outlier, { halfLifeSec: 2 });
    const flat = estimateKinematics(outlier, { halfLifeSec: 1e9 });
    expect(fresh.fitRmseM).toBeLessThan(flat.fitRmseM);
    expect(Math.abs(fresh.speedMps - 80)).toBeLessThan(Math.abs(flat.speedMps - 80));
  });

  it('windowSize 3–4 退化为线性模型（转向率记 0），≥ 5 为二次', () => {
    expect(estimateKinematics(straightTrack(131.0, 31.0, 90, 100, 8), { windowSize: 4 }).modelOrder).toBe(1);
    expect(estimateKinematics(straightTrack(131.0, 31.0, 90, 100, 8), { windowSize: 5 }).modelOrder).toBe(2);
  });

  it('非法入参：样本 < 3 / 字段非有限 / 时间非递增 / windowSize / halfLifeSec 抛错', () => {
    const ok = straightTrack(131.0, 31.0, 90, 100, 6);
    expect(() => estimateKinematics([])).toThrow(RangeError);
    expect(() => estimateKinematics(ok.slice(0, 2))).toThrow(RangeError);
    expect(() => estimateKinematics([ok[0], ok[0], ok[1]])).toThrow(RangeError);
    expect(() => estimateKinematics([{ ...ok[0] }, { ...ok[1] }, { ...ok[2], lon: NaN }, ok[3]])).toThrow(RangeError);
    expect(() => estimateKinematics([ok[0], ok[1], { ...ok[2], lat: Infinity }])).toThrow(RangeError);
    // 恰好 4 个样本合法（窗口取 4）：参考点 = 最新样本
    expect(estimateKinematics(ok.slice(0, 4), { windowSize: 4 }).lon0).toBe(ok[3].lon);
    expect(() => estimateKinematics([ok[0], null, ok[2]] as unknown as TrackSample[])).toThrow(TypeError);
    expect(() => estimateKinematics('x' as unknown as TrackSample[])).toThrow(TypeError);
    expect(() => estimateKinematics(ok, { windowSize: 2 })).toThrow(RangeError);
    expect(() => estimateKinematics(ok, { windowSize: 7 })).toThrow(RangeError);
    expect(() => estimateKinematics(ok, { windowSize: 3.5 })).toThrow(RangeError);
    expect(() => estimateKinematics(ok, { halfLifeSec: 0 })).toThrow(RangeError);
    expect(() => estimateKinematics(ok, { halfLifeSec: NaN })).toThrow(RangeError);
  });
});

describe('extrapolate', () => {
  const straight = estimateKinematics(straightTrack(131.0, 31.0, 0, 80, 12, 3000, 500, 0));

  it('正北直线外推 60 s：位移 = 速度 × 时间 = 4800 m，经度不变', () => {
    const r = extrapolate(straight, 60, 10);
    expect(r.pathLengthM).toBeCloseTo(4800, 6);
    // ECEF 弦长 vs 子午线弧长：差 d³/(24R²) ≈ 0.2 mm
    expect(r.endDisplacementM).toBeCloseTo(4800, 3);
    const end = r.points[r.points.length - 1];
    expect(end.lon).toBe(straight.lon0);
    expect(end.t).toBe(60);
    expect(end.time).toBe(straight.t0 + 60_000);
    // 北向 4800 m 的纬差：4800 / (M(31°) + h) ≈ 0.0432°
    const mPerDegLat = (meridionalRadius(31 * DEG) + straight.alt0) * DEG;
    expect(end.lat - straight.lat0).toBeCloseTo(4800 / mPerDegLat, 5);
  });

  it('沿大地线（大圆）直飞：31°N 正东 10 km 纬度下降 ≈ tan φ·s²/(2R) ≈ 4.7 m（等角航线为 0），航向漂移 sin α·tan φ·s/N', () => {
    const rMean = Math.sqrt(meridionalRadius(31 * DEG) * primeVerticalRadius(31 * DEG));
    const analytic = (Math.tan(31 * DEG) * 10_000 * 10_000) / (2 * rMean);
    expect(analytic).toBeCloseTo(4.7, 1);
    const r = extrapolate(exactState(100, Math.PI / 2, 0, 0, 131, 31, 500), 100, 100);
    const dropM = (31 - r.points[1].lat) * DEG * meridionalRadius(31 * DEG);
    // 扁率项 ≈ 0.3%，推进离散 < 1 cm
    expect(dropM / analytic).toBeCloseTo(1, 2);
    const driftDeg = ((Math.tan(31 * DEG) * 10_000) / primeVerticalRadius(31 * DEG)) * RAD2DEG;
    expect(r.points[1].headingRad * RAD2DEG).toBeCloseTo(90 + driftDeg, 5);
    // 经拟合的状态外推：末点航向已含 3.3 km 的累计漂移 δ，后续纬降 = 大圆项 + s·δ
    const s = estimateKinematics(straightTrack(131.0, 31.0, 90, 100, 12, 3000, 500, 0));
    expect(Math.abs(s.turnRateDegPerSec)).toBeLessThan(1e-6);
    const r2 = extrapolate(s, 100, 100);
    const drop2 = (s.lat0 - r2.points[1].lat) * DEG * meridionalRadius(31 * DEG);
    const delta = s.headingRad - Math.PI / 2;
    expect(drop2 / (analytic + 10_000 * delta)).toBeCloseTo(1, 2);
  });

  it('爬升率生效：60 s 后高度 = alt0 + 爬升率 × 60', () => {
    const climbing = estimateKinematics(straightTrack(131.0, 31.0, 0, 80, 12));
    const r = extrapolate(climbing, 60, 15);
    expect(r.points[r.points.length - 1].alt).toBeCloseTo(climbing.alt0 + climbing.climbRateMps * 60, 3);
  });

  it('精确状态的右转圆弧（赤道，方位漂移项为 0）：末点弦长 = 2(V/ω)·sin(ωt/2)，路径长 = V·t', () => {
    const omega = 0.01;
    const r = extrapolate(exactState(100, Math.PI / 2, omega, 0, 131, 0, 300), 60, 5);
    const analytic = 2 * (100 / omega) * Math.sin((omega * 60) / 2); // 5910.404 m
    expect(analytic).toBeCloseTo(5910.404, 3);
    expect(Math.abs(r.endDisplacementM - analytic)).toBeLessThan(0.05);
    expect(r.pathLengthM).toBeCloseTo(6000, 9);
    // 末点航向：起始 90°（东）+ ω·60 = 34.377° 右转 → 124.377°
    const endHeadingDeg = ((r.points[r.points.length - 1].headingRad * RAD2DEG) % 360 + 360) % 360;
    expect(endHeadingDeg).toBeCloseTo(90 + omega * 60 * RAD2DEG, 5);
  });

  it('拟合状态 + 外推（圆弧）：弦长与解析值相差 < 0.3%（偏差来自二次模型的截断而非推进）', () => {
    const omega = 0.005;
    const state = estimateKinematics(circleTrack(131.0, 31.0, 100, omega, 40));
    const r = extrapolate(state, 60, 5);
    const analytic = 2 * (100 / omega) * Math.sin((omega * 60) / 2); // 5977.58 m
    expect(r.endDisplacementM / analytic).toBeCloseTo(1, 2);
    expect(r.pathLengthM).toBeCloseTo(state.speedMps * 60, 9);
  });

  it('点列时刻：0, step, …，末点恰为 horizon（非整步也补）', () => {
    expect(extrapolate(straight, 90, 30).points.map((p) => p.t)).toEqual([0, 30, 60, 90]);
    expect(extrapolate(straight, 100, 30).points.map((p) => p.t)).toEqual([0, 30, 60, 90, 100]);
    expect(extrapolate(straight, 60, 60).points.map((p) => p.t)).toEqual([0, 60]);
  });

  it('高纬度东向 10 km 的经差约为赤道的 2 倍（cos 60° = 0.5）', () => {
    const eq = estimateKinematics(straightTrack(0, 0, 90, 100, 8, 3000, 500, 0));
    const hi = estimateKinematics(straightTrack(0, 60, 90, 100, 8, 3000, 500, 0));
    const dEq = extrapolate(eq, 100, 100).points[1].lon - eq.lon0;
    const dHi = extrapolate(hi, 100, 100).points[1].lon - hi.lon0;
    expect(dEq).toBeCloseTo(10_000 / ((primeVerticalRadius(0) + 500) * DEG), 9);
    expect(dHi / dEq).toBeCloseTo((2 * (primeVerticalRadius(0) + 500)) / (primeVerticalRadius(60 * DEG) + 500), 4);
  });

  it('两次调用逐位相同（确定性）', () => {
    const a = extrapolate(straight, 120, 7);
    const b = extrapolate(straight, 120, 7);
    expect(JSON.stringify(a)).toBe(JSON.stringify(b));
  });

  it('非法入参：horizon ≤ 0 / step > horizon / NaN / 状态缺字段 抛错', () => {
    expect(() => extrapolate(straight, 0, 1)).toThrow(RangeError);
    expect(() => extrapolate(straight, -5, 1)).toThrow(RangeError);
    expect(() => extrapolate(straight, 10, 20)).toThrow(RangeError);
    expect(() => extrapolate(straight, NaN, 1)).toThrow(RangeError);
    expect(() => extrapolate(straight, 10, 0)).toThrow(RangeError);
    expect(() => extrapolate({ ...straight, speedMps: NaN }, 10, 1)).toThrow(RangeError);
    expect(() => extrapolate({ ...straight, lat0: 95 }, 10, 1)).toThrow(RangeError);
    expect(() => extrapolate(null as unknown as TrackKinematics, 10, 1)).toThrow(TypeError);
  });
});

describe('uncertaintyCone / buildUncertaintyBand', () => {
  const straight = estimateKinematics(straightTrack(131.0, 31.0, 0, 80, 12, 3000, 500, 0));

  it('r0 = 0 时严格随 √t 增长：r(4t) = 2 r(t)', () => {
    const r1 = uncertaintyCone(straight, 30, { r0M: 0 });
    const r4 = uncertaintyCone(straight, 120, { r0M: 0 });
    expect(r1).toBeGreaterThan(0);
    expect(r4 / r1).toBeCloseTo(2, 12);
    // 增量符合 r² = 2·(0.05·V)²·10·t
    expect(r1 * r1).toBeCloseTo(2 * (0.05 * 80) ** 2 * 10 * 30, 3);
  });

  it('带 r0 时 r(t)² − r(0)² ∝ t，且 r(0) = r0', () => {
    const r0 = uncertaintyCone(straight, 0, { r0M: 40 });
    const r1 = uncertaintyCone(straight, 20, { r0M: 40 });
    const r3 = uncertaintyCone(straight, 60, { r0M: 40 });
    expect(r0).toBe(40);
    expect(r3 * r3 - r0 * r0).toBeCloseTo(3 * (r1 * r1 - r0 * r0), 6);
  });

  it('锥面左右边界与中心线的距离等于该点半径，且左右对称', () => {
    const band = buildUncertaintyBand(straight, 60, 10, { r0M: 0 });
    expect(band.center.length).toBe(7);
    expect(band.left.length).toBe(7);
    const k = band.center.length - 1;
    expect(band.radiiM[0]).toBe(0);
    const c = band.center[k];
    // ECEF 弦长 vs 切平面半径：椭球映射的相对偏差 ~1e-6
    expect(distM(band.left[k], c) / band.radiiM[k]).toBeCloseTo(1, 5);
    expect(distM(band.right[k], c) / band.radiiM[k]).toBeCloseTo(1, 5);
    // 左右边界经纬度关于中心对称
    expect(band.left[k].lon + band.right[k].lon).toBeCloseTo(2 * c.lon, 9);
    expect(band.left[k].lat + band.right[k].lat).toBeCloseTo(2 * c.lat, 9);
    // 正北行进 → 左侧在西：left.lon < center.lon < right.lon
    expect(band.left[k].lon).toBeLessThan(c.lon);
    expect(band.right[k].lon).toBeGreaterThan(c.lon);
  });

  it('非法入参抛错：负时间 / 负 r0 / 负比例', () => {
    expect(() => uncertaintyCone(straight, -1)).toThrow(RangeError);
    expect(() => uncertaintyCone(straight, 1, { r0M: -1 })).toThrow(RangeError);
    expect(() => uncertaintyCone(straight, 1, { lateralVelFrac: -0.1 })).toThrow(RangeError);
    expect(() => uncertaintyCone(straight, 1, { corrSec: NaN })).toThrow(RangeError);
  });
});

describe('真实航迹 trakline.json 第 1 条', () => {
  const samples = realTrack();

  it('末段（末 8 点 / 21 s）东向北 / 76 m/s 量级 / 左转 / 高度恒为 100 m', () => {
    // 手算（末两点 131.45106, 31.79066 → 131.45340, 31.79114，Δt = 3 s）：
    //   东 0.00234° × 94.6 km/° ≈ 221 m，北 0.00048° × 111.2 km/° ≈ 53 m → 227 m / 3 s ≈ 76 m/s，
    //   航向 atan2(221, 53) ≈ 76.5°；遥测 heading 从 82.9° 降到 76.5°（15 s）→ 约 −0.43°/s（左转）。
    const s = estimateKinematics(samples);
    expect(s.sampleCount).toBe(8);
    expect(s.windowSpanSec).toBe(21);
    expect(s.speedMps).toBeGreaterThan(60);
    expect(s.speedMps).toBeLessThan(90);
    expect(s.headingDeg).toBeGreaterThan(70);
    expect(s.headingDeg).toBeLessThan(85);
    expect(s.turnRateDegPerSec).toBeGreaterThan(-1.5);
    expect(s.turnRateDegPerSec).toBeLessThan(-0.1);
    expect(Math.abs(s.climbRateMps)).toBeLessThan(1e-9);
    expect(s.alt0).toBe(100);
    // 遥测末点 heading = 0 是伪值：估计的航向来自位置差分，不取遥测字段
    expect(s.headingDeg).not.toBe(0);
  });

  it('外推 60 s：路径长 = 速度 × 60；缓转弯下弦长与路径长相差 < 1%', () => {
    const s = estimateKinematics(samples);
    const r = extrapolate(s, 60, 5);
    expect(r.points.length).toBe(13);
    expect(r.pathLengthM).toBeCloseTo(s.speedMps * 60, 9);
    const ratio = r.endDisplacementM / r.pathLengthM;
    // 末段左转约 0.36°/s：弦/弧 = sin(θ/2)/(θ/2) ≈ 0.986
    expect(ratio).toBeGreaterThan(0.98);
    expect(ratio).toBeLessThan(1.0);
    // 起点 = 参考点
    expect(r.points[0].lon).toBe(s.lon0);
    expect(r.points[0].lat).toBe(s.lat0);
  });
});

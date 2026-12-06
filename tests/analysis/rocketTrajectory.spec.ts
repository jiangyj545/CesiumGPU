import { describe, expect, it } from 'vitest';
import {
  APOGEE_SEARCH_MAX_S,
  EARTH_RADIUS_M,
  STANDARD_GRAVITY,
  apogee,
  ascentPointOnSphere,
  ascentSummary,
  burnoutState,
  downrange,
  launchAscent,
  pitchAngleDeg,
  resolveRocketSpec,
  sampleTrajectory,
  standardAtmosphere,
  type RocketSpec,
} from '../../src/analysis/RocketTrajectory';

const G0 = STANDARD_GRAVITY;
/** 示例火箭：8 t 起飞、2.4 t 干重、160 kN、270 s 比冲、C_dA 0.8 m²、8–70 s 程序转弯到 55°。 */
const SPEC: RocketSpec = {
  liftoffMassKg: 8000,
  dryMassKg: 2400,
  thrustN: 160e3,
  ispS: 270,
  cdA: 0.8,
  pitchProgram: { startS: 8, endS: 70, endDeg: 55 },
};
/** 同一枚火箭的「竖直、无阻力」变体（有解析解）。 */
const VERTICAL_VACUUM: RocketSpec = { liftoffMassKg: 8000, dryMassKg: 2400, thrustN: 160e3, ispS: 270, cdA: 0 };

const rel = (a: number, b: number): number => Math.abs(a - b) / Math.max(1e-12, Math.abs(b));

describe('standardAtmosphere — ICAO 标准大气', () => {
  it('海平面 / 11 km / 20 km 的密度、温度、声速与标准表一致', () => {
    const sea = standardAtmosphere(0);
    expect(rel(sea.densityKgM3, 1.2250)).toBeLessThan(1e-3);
    expect(rel(sea.pressurePa, 101325)).toBeLessThan(1e-9);
    expect(rel(sea.soundSpeedMps, 340.294)).toBeLessThan(1e-3);
    expect(sea.temperatureK).toBeCloseTo(288.15, 6);
    const l11 = standardAtmosphere(11000);
    expect(rel(l11.densityKgM3, 0.36392)).toBeLessThan(5e-3);
    expect(l11.temperatureK).toBeCloseTo(216.65, 6);
    const l20 = standardAtmosphere(20000);
    expect(rel(l20.densityKgM3, 0.08803)).toBeLessThan(5e-3);
    expect(l20.temperatureK).toBeCloseTo(216.65, 6);
    expect(rel(l20.pressurePa, 5474.889)).toBeLessThan(5e-3);
  });

  it('密度随高度单调递减（0–86 km），86 km 以上按标高外插且仍为正', () => {
    let prev = Number.POSITIVE_INFINITY;
    for (let h = 0; h <= 86000; h += 500) {
      const rho = standardAtmosphere(h).densityKgM3;
      expect(rho).toBeGreaterThan(0);
      expect(rho).toBeLessThan(prev);
      prev = rho;
    }
    const top = standardAtmosphere(100000);
    expect(top.densityKgM3).toBeGreaterThan(0);
    expect(top.densityKgM3).toBeLessThan(prev);
    expect(top.densityKgM3 / standardAtmosphere(93000).densityKgM3).toBeCloseTo(Math.exp(-7000 / 7000), 3);
  });
});

describe('resolveRocketSpec — 参数校验与派生量', () => {
  it('质量流量 ṁ = T / (Isp·g₀)、关机时间 = 燃料 / ṁ、推重比', () => {
    const r = resolveRocketSpec(SPEC);
    const mdot = 160e3 / (270 * G0);
    expect(rel(r.massFlowKgS, mdot)).toBeLessThan(1e-12);
    expect(rel(r.burnTimeS, 5600 / mdot)).toBeLessThan(1e-12);
    expect(rel(r.exhaustVelocityMps, 270 * G0)).toBeLessThan(1e-12);
    expect(rel(r.thrustToWeight, 160e3 / (8000 * G0))).toBeLessThan(1e-12);
    expect(r.burnoutMassKg).toBeCloseTo(2400, 9);
  });

  it('显式 burnTimeS 时关机质量 = m₀ − ṁ·t_burn；燃料不够烧则抛错', () => {
    const r = resolveRocketSpec({ ...SPEC, burnTimeS: 46.35 });
    expect(r.burnoutMassKg).toBeGreaterThan(2400);
    expect(r.burnoutMassKg).toBeLessThan(8000);
    expect(rel(r.burnoutMassKg, 8000 - r.massFlowKgS * 46.35)).toBeLessThan(1e-12);
    expect(() => resolveRocketSpec({ ...SPEC, burnTimeS: 200 })).toThrow(RangeError);
  });

  it('非法参数抛错', () => {
    expect(() => resolveRocketSpec({ ...SPEC, dryMassKg: 8000 })).toThrow(RangeError);
    expect(() => resolveRocketSpec({ ...SPEC, dryMassKg: 9000 })).toThrow(RangeError);
    expect(() => resolveRocketSpec({ ...SPEC, ispS: 0 })).toThrow(RangeError);
    expect(() => resolveRocketSpec({ ...SPEC, thrustN: -1 })).toThrow(RangeError);
    expect(() => resolveRocketSpec({ ...SPEC, cdA: -0.1 })).toThrow(RangeError);
    expect(() => resolveRocketSpec({ ...SPEC, stepS: 0 })).toThrow(RangeError);
    expect(() => resolveRocketSpec({ ...SPEC, pitchProgram: { startS: 10, endS: 5, endDeg: 30 } })).toThrow(RangeError);
    expect(() => resolveRocketSpec({ ...SPEC, pitchProgram: { startS: 0, endS: 5, endDeg: 120 } })).toThrow(RangeError);
    expect(() => resolveRocketSpec({ ...SPEC, liftoffMassKg: Number.NaN })).toThrow(RangeError);
    expect(() => resolveRocketSpec(null as unknown as RocketSpec)).toThrow(TypeError);
    expect(() => launchAscent(SPEC, -1)).toThrow(RangeError);
    expect(() => launchAscent(SPEC, Number.NaN)).toThrow(RangeError);
  });
});

describe('launchAscent — 竖直无阻力飞行的解析基准', () => {
  it('关机速度 = vₑ·ln(m₀/m_b) − g·t_b（齐奥尔科夫斯基 + 重力损失，精确解）', () => {
    const r = resolveRocketSpec(VERTICAL_VACUUM);
    const b = burnoutState(VERTICAL_VACUUM);
    const ideal = r.exhaustVelocityMps * Math.log(r.liftoffMassKg / r.burnoutMassKg) - r.gravity * r.burnTimeS;
    expect(b.thrustOn).toBe(false);
    expect(b.phase).toBe('coast');
    expect(rel(b.speedMps, ideal)).toBeLessThan(1e-9);
    expect(b.vxDOWNRANGEMps).toBeLessThan(1e-9);
    expect(b.downrangeM).toBeLessThan(1e-6);
    // 量级：理想 Δv 3188 m/s，重力损失 ~909 m/s
    expect(ideal).toBeGreaterThan(2200);
    expect(ideal).toBeLessThan(2400);
  });

  it('燃烧段质量线性减少 m(t) = m₀ − ṁ·t，关机后恒定', () => {
    const r = resolveRocketSpec(VERTICAL_VACUUM);
    for (const t of [0, 10, 30.25, 60, 92]) {
      const s = launchAscent(VERTICAL_VACUUM, t);
      expect(rel(s.massKg, r.liftoffMassKg - r.massFlowKgS * t)).toBeLessThan(1e-12);
      expect(s.thrustOn).toBe(true);
    }
    const after = launchAscent(VERTICAL_VACUUM, r.burnTimeS + 40);
    expect(after.massKg).toBeCloseTo(r.burnoutMassKg, 9);
    expect(after.thrustOn).toBe(false);
  });

  it('滑行段（无阻力）比机械能 E = ½v² + g·h 守恒，最高点 = h_b + v_b²/(2g)', () => {
    const b = burnoutState(VERTICAL_VACUUM);
    const g = resolveRocketSpec(VERTICAL_VACUUM).gravity;
    const e0 = 0.5 * b.speedMps * b.speedMps + g * b.altitudeM;
    for (const t of [b.tS + 5, b.tS + 60, b.tS + 150, b.tS + 300]) {
      const s = launchAscent(VERTICAL_VACUUM, t);
      const e = 0.5 * s.speedMps * s.speedMps + g * s.altitudeM;
      expect(rel(e, e0)).toBeLessThan(1e-9);
    }
    const ap = apogee(VERTICAL_VACUUM);
    expect(ap.apogeeReached).toBe(true);
    expect(Math.abs(ap.vUpMps)).toBeLessThan(1e-6);
    expect(rel(ap.altitudeM, b.altitudeM + (b.vUpMps * b.vUpMps) / (2 * g))).toBeLessThan(1e-8);
    expect(rel(ap.tS - b.tS, b.vUpMps / g)).toBeLessThan(1e-6);
  });
});

describe('launchAscent — 程序转弯与阻力', () => {
  it('转弯前下游距离为 0，之后单调增加；关机点弹道倾角落在 [0°, 程序终点角] 内', () => {
    expect(launchAscent(SPEC, 8).downrangeM).toBeLessThan(1e-6);
    let prev = -1;
    for (let t = 8; t <= 100; t += 2) {
      const x = downrange(SPEC, t);
      expect(x).toBeGreaterThanOrEqual(prev);
      prev = x;
    }
    const b = burnoutState(SPEC);
    expect(b.flightPathAngleDeg).toBeGreaterThan(0);
    expect(b.flightPathAngleDeg).toBeLessThan(55);
    expect(b.pitchDeg).toBeCloseTo(55, 9);
  });

  it('关机速度模长 = vₑ·ln(m₀/m_b) − 重力损失 − 阻力损失（介于理想值的 70% 与 100% 之间）', () => {
    const r = resolveRocketSpec(SPEC);
    const b = burnoutState(SPEC);
    const ideal = r.exhaustVelocityMps * Math.log(r.liftoffMassKg / r.burnoutMassKg);
    expect(b.speedMps).toBeLessThan(ideal);
    expect(b.speedMps / ideal).toBeGreaterThan(0.6);
    expect(b.speedMps / ideal).toBeLessThan(0.8);
    // 有阻力比无阻力慢
    const noDrag = burnoutState({ ...SPEC, cdA: 0 });
    expect(b.speedMps).toBeLessThan(noDrag.speedMps);
  });

  it('阻力降低关机速度与最高点', () => {
    const withDrag = burnoutState(VERTICAL_VACUUM);
    const dragSpec: RocketSpec = { ...VERTICAL_VACUUM, cdA: 0.8 };
    const d = burnoutState(dragSpec);
    expect(d.speedMps).toBeLessThan(withDrag.speedMps);
    expect(d.dragN).toBeGreaterThan(0);
    expect(apogee(dragSpec).altitudeM).toBeLessThan(apogee(VERTICAL_VACUUM).altitudeM);
  });

  it('pitchAngleDeg：起点前 0、终点后 endDeg、中间单调平滑', () => {
    const p = { startS: 8, endS: 70, endDeg: 55 };
    expect(pitchAngleDeg(p, 0)).toBe(0);
    expect(pitchAngleDeg(p, 8)).toBe(0);
    expect(pitchAngleDeg(p, 70)).toBe(55);
    expect(pitchAngleDeg(p, 100)).toBe(55);
    const mid = pitchAngleDeg(p, 39);
    expect(mid).toBeCloseTo(27.5, 9); // smoothstep(0.5) = 0.5
    let prev = 0;
    for (let t = 8; t <= 70; t += 1) {
      const v = pitchAngleDeg(p, t);
      expect(v).toBeGreaterThanOrEqual(prev);
      prev = v;
    }
    expect(pitchAngleDeg(null, 50)).toBe(0);
  });
});

describe('ascentSummary — 最大马赫 / 最大动压', () => {
  it('示例火箭：最大马赫 3–12，最大动压出现在 5–25 km 高度、起飞 10 s 之后', () => {
    const s = ascentSummary(SPEC);
    expect(s.maxMach).toBeGreaterThan(3);
    expect(s.maxMach).toBeLessThan(12);
    expect(s.maxMachTimeS).toBeGreaterThan(10);
    expect(s.maxDynamicPressurePa).toBeGreaterThan(10e3);
    expect(s.maxDynamicPressurePa).toBeLessThan(100e3);
    const atQ = launchAscent(SPEC, s.maxDynamicPressureTimeS);
    expect(atQ.altitudeM).toBeGreaterThan(5000);
    expect(atQ.altitudeM).toBeLessThan(25000);
    expect(s.apogee.apogeeReached).toBe(true);
    expect(s.apogee.altitudeM).toBeGreaterThan(s.burnout.altitudeM);
    expect(s.coastTimeS).toBeGreaterThan(60);
    // 最高点在远裁剪面坑（~300 km）之下，且关机点高度量级为数十公里
    expect(s.apogee.altitudeM).toBeLessThan(300e3);
    expect(s.burnout.altitudeM).toBeGreaterThan(20e3);
  });

  it('sampleTrajectory：等长数组、首点 0、末点 tEnd、时间单调', () => {
    const tr = sampleTrajectory(SPEC, 120, 2);
    expect(tr.tS.length).toBe(61);
    expect(tr.altitudeM.length).toBe(61);
    expect(tr.thrustOn.length).toBe(61);
    expect(tr.tS[0]).toBe(0);
    expect(tr.tS[60]).toBe(120);
    for (let k = 1; k < 61; k++) expect(tr.tS[k]).toBeGreaterThan(tr.tS[k - 1]);
    // 采样值与逐点积分一致
    const s60 = launchAscent(SPEC, 60);
    expect(tr.altitudeM[30]).toBeCloseTo(s60.altitudeM, 3);
    expect(tr.thrustOn[30]).toBe(1);
    expect(tr.thrustOn[60]).toBe(0);
    expect(() => sampleTrajectory(SPEC, 0)).toThrow(RangeError);
    expect(() => sampleTrajectory(SPEC, 10, 0)).toThrow(RangeError);
  });
});

describe('确定性与边界行为', () => {
  it('同一 spec 同一 t 逐位相同；t = 0 为静止起飞初态', () => {
    const a = launchAscent(SPEC, 63.3);
    const b = launchAscent(SPEC, 63.3);
    expect(JSON.stringify(a)).toBe(JSON.stringify(b));
    const s0 = launchAscent(SPEC, 0);
    expect(s0.altitudeM).toBe(0);
    expect(s0.speedMps).toBe(0);
    expect(s0.massKg).toBe(8000);
    expect(s0.phase).toBe('burn');
    expect(s0.thrustOn).toBe(true);
    expect(s0.mach).toBe(0);
    expect(s0.dynamicPressurePa).toBe(0);
  });

  it('步长收敛：0.05 s 与 0.01 s 的关机速度相对差 < 1e-7（关机时刻两侧分开积分）', () => {
    const a = burnoutState({ ...SPEC, stepS: 0.05 });
    const b = burnoutState({ ...SPEC, stepS: 0.01 });
    expect(rel(a.speedMps, b.speedMps)).toBeLessThan(1e-7);
  });

  it('推重比 < 1 的火箭留在台架上（高度 0、速度 0、燃料照烧）', () => {
    // 干重 6 t：即使烧完燃料推重比也只有 0.85 < 1，永远离不开台架
    const weak: RocketSpec = { liftoffMassKg: 8000, dryMassKg: 6000, thrustN: 50e3, ispS: 270 };
    const s = launchAscent(weak, 30);
    expect(s.altitudeM).toBe(0);
    expect(s.speedMps).toBe(0);
    expect(s.massKg).toBeCloseTo(8000 - resolveRocketSpec(weak).massFlowKgS * 30, 9);
    const ap = apogee(weak);
    expect(ap.apogeeReached).toBe(false);
    expect(ap.altitudeM).toBe(0);
  });

  it('过长的搜索时段被拒绝', () => {
    expect(() => launchAscent(SPEC, APOGEE_SEARCH_MAX_S * 5 + 1)).toThrow(RangeError);
  });
});

describe('ascentPointOnSphere — 切平面 → 球面', () => {
  const up: [number, number, number] = [0, 0, 1];
  const east: [number, number, number] = [0, 1, 0];

  it('|p| = R + h 精确、径向夹角 = 弧长 / R、下游 0 时沿 up', () => {
    const R = EARTH_RADIUS_M;
    for (const [s, h] of [[0, 0], [0, 1200], [50e3, 3000], [200e3, 180e3]] as const) {
      const p = ascentPointOnSphere(R, up, east, s, h);
      expect(rel(Math.hypot(p[0], p[1], p[2]), R + h)).toBeLessThan(1e-12);
      const angle = Math.acos(p[2] / Math.hypot(p[0], p[1], p[2]));
      expect(rel(angle, s / R)).toBeLessThan(1e-9);
      expect(p[0]).toBe(0);
      if (s > 0) expect(p[1]).toBeGreaterThan(0);
    }
    // downrange 不是水平单位向量（带径向分量）时结果不变（投影后归一化）
    const tilted = ascentPointOnSphere(R, up, [0.3, 1, 0.7], 100e3, 500);
    const plain = ascentPointOnSphere(R, up, east, 100e3, 500);
    expect(rel(Math.hypot(...tilted), Math.hypot(...plain))).toBeLessThan(1e-12);
  });

  it('非法入参抛错', () => {
    expect(() => ascentPointOnSphere(0, up, east, 1, 0)).toThrow(RangeError);
    expect(() => ascentPointOnSphere(EARTH_RADIUS_M, [0, 0, 0], east, 1, 0)).toThrow(RangeError);
    expect(() => ascentPointOnSphere(EARTH_RADIUS_M, up, [0, 0, 1], 1, 0)).toThrow(RangeError);
    expect(() => ascentPointOnSphere(EARTH_RADIUS_M, up, east, Number.NaN, 0)).toThrow(RangeError);
  });
});

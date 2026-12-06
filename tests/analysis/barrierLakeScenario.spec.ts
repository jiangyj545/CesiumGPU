import { describe, expect, it } from 'vitest';
import {
  BROAD_CRESTED_WEIR_COEFFICIENT,
  breachOutflow,
  breachWidthAt,
  fitHydrographBreakpoints,
  hydrographVolume,
  riseCurve,
  routeBreach,
  sampleSeries,
  triangularWedgeStorage,
  validateHydrograph,
  type BreachParams,
  type WedgeStorage,
} from '../../src/analysis/BarrierLakeScenario';
import { hydrographValue } from '../../src/analysis/DebrisFlowErosion';

const DEG = Math.PI / 180;
/** 示例河谷：河床 229.2 m、纵坡 9°、底宽 60 m、边坡 22°（z = 1/tan22°）。 */
const PARAMS = { bedLevelM: 229.2, bedSlope: Math.tan(9 * DEG), bottomWidthM: 60, sideSlopeHPerV: 1 / Math.tan(22 * DEG) };
const storage = triangularWedgeStorage(PARAMS);
const rel = (a: number, b: number): number => Math.abs(a - b) / Math.max(1e-12, Math.abs(b));

describe('triangularWedgeStorage — 楔形库容', () => {
  it('纯 V 形河谷（底宽 0）：面积 ∝ 水深²、库容 = 面积 × 水深 / 3（棱锥式三角楔体）', () => {
    const v = triangularWedgeStorage({ ...PARAMS, bottomWidthM: 0 });
    const a10 = v.areaAtLevel(PARAMS.bedLevelM + 10);
    const a20 = v.areaAtLevel(PARAMS.bedLevelM + 20);
    expect(rel(a20, 4 * a10)).toBeLessThan(1e-12);
    const aFull = storage.areaAtLevel(PARAMS.bedLevelM + 20);
    expect(aFull).toBeGreaterThan(a20); // 底宽 60 m 的面积更大（多出 w₀·D/S₀ 一项）
    for (const d of [1, 5, 10, 30, 40]) {
      const D = PARAMS.bedLevelM + d;
      expect(rel(v.storageAtLevel(D), (v.areaAtLevel(D) * d) / 3)).toBeLessThan(1e-12);
    }
  });

  it('库容 = ∫ 面积 dh 的梯形积分（独立手算）', () => {
    for (const d of [10, 20, 40]) {
      const n = 20000;
      const dh = d / n;
      let integral = 0;
      for (let i = 0; i <= n; i++) {
        const h = i * dh;
        const w = i === 0 || i === n ? 0.5 : 1;
        integral += w * storage.areaAtLevel(PARAMS.bedLevelM + h) * dh;
      }
      expect(rel(integral, storage.storageAtLevel(PARAMS.bedLevelM + d))).toBeLessThan(1e-6);
    }
    // 解析式手算：V(40) = (60·40²/2 + z·40³/3)/S₀
    const z = PARAMS.sideSlopeHPerV;
    expect(rel(storage.storageAtLevel(PARAMS.bedLevelM + 40), (60 * 800 + (z * 64000) / 3) / PARAMS.bedSlope)).toBeLessThan(1e-12);
  });

  it('库容 → 水位 反函数往返一致', () => {
    for (let d = 0.5; d <= 60; d += 1.7) {
      const level = PARAMS.bedLevelM + d;
      const back = storage.levelForStorage(storage.storageAtLevel(level));
      expect(Math.abs(back - level)).toBeLessThan(1e-9);
    }
    expect(storage.levelForStorage(0)).toBe(PARAMS.bedLevelM);
    expect(() => storage.levelForStorage(-1)).toThrow(RangeError);
  });

  it('面积 / 库容 / 回水长度随水位单调不减，且 dV/dh = A', () => {
    let prevA = -1;
    let prevV = -1;
    let prevL = -1;
    for (let d = 0; d <= 60; d += 2) {
      const level = PARAMS.bedLevelM + d;
      const a = storage.areaAtLevel(level);
      const v = storage.storageAtLevel(level);
      const l = storage.lengthAtLevel(level);
      expect(a).toBeGreaterThanOrEqual(prevA);
      expect(v).toBeGreaterThanOrEqual(prevV);
      expect(l).toBeGreaterThanOrEqual(prevL);
      if (d > 0) {
        const dv = storage.storageAtLevel(level + 0.01) - storage.storageAtLevel(level - 0.01);
        expect(rel(dv / 0.02, a)).toBeLessThan(1e-6);
      }
      prevA = a;
      prevV = v;
      prevL = l;
    }
    // 水位低于河床 → 0
    expect(storage.storageAtLevel(PARAMS.bedLevelM - 5)).toBe(0);
    expect(storage.areaAtLevel(PARAMS.bedLevelM - 5)).toBe(0);
  });

  it('table：等水位间隔、末点 = maxLevelM', () => {
    const t = storage.table(PARAMS.bedLevelM + 40, 5);
    expect(t.levelM.length).toBe(9);
    expect(t.levelM[0]).toBe(PARAMS.bedLevelM);
    expect(t.levelM[8]).toBeCloseTo(PARAMS.bedLevelM + 40, 12);
    expect(rel(t.storageM3[8], storage.storageAtLevel(PARAMS.bedLevelM + 40))).toBeLessThan(1e-15);
  });

  it('非法参数抛错', () => {
    expect(() => triangularWedgeStorage({ ...PARAMS, bedSlope: 0 })).toThrow(RangeError);
    expect(() => triangularWedgeStorage({ ...PARAMS, bedSlope: -1 })).toThrow(RangeError);
    expect(() => triangularWedgeStorage({ ...PARAMS, bottomWidthM: -1 })).toThrow(RangeError);
    expect(() => triangularWedgeStorage({ ...PARAMS, sideSlopeHPerV: 0 })).toThrow(RangeError);
    expect(() => triangularWedgeStorage({ ...PARAMS, bedLevelM: Number.NaN })).toThrow(RangeError);
    expect(() => triangularWedgeStorage(null as unknown as typeof PARAMS)).toThrow(TypeError);
    expect(() => storage.areaAtLevel(Number.POSITIVE_INFINITY)).toThrow(RangeError);
    expect(() => storage.table(PARAMS.bedLevelM - 1, 1)).toThrow(RangeError);
    expect(() => storage.table(PARAMS.bedLevelM + 1, 0)).toThrow(RangeError);
  });
});

describe('riseCurve — 水位上涨（dV/dt = Q_in）', () => {
  it('水量守恒 V(t) = V₀ + ∫Q dt，水位单调不减；常数入流时库容随时间线性', () => {
    const q = 80;
    const r = riseCurve(q, storage, 0, 7200, 30, { initialLevelM: PARAMS.bedLevelM + 2 });
    expect(r.tS.length).toBe(241);
    const v0 = storage.storageAtLevel(PARAMS.bedLevelM + 2);
    for (let k = 0; k < r.tS.length; k++) {
      expect(r.storageM3[k]).toBeCloseTo(v0 + q * r.tS[k], 6);
      if (k > 0) expect(r.levelM[k]).toBeGreaterThanOrEqual(r.levelM[k - 1]);
    }
    expect(r.timeToMaxLevelS).toBeNull();
    expect(r.spilledVolumeM3).toBe(0);
  });

  it('分段线性入流过程线：库容 = 过程线梯形积分（独立复算）', () => {
    const q: Array<[number, number]> = [[0, 40], [600, 160], [2400, 90], [4800, 60]];
    const r = riseCurve(q, storage, 0, 4800, 15);
    for (const k of [1, 40, 100, 319]) {
      const t1 = r.tS[k];
      let integral = 0;
      for (let i = 1; i <= k; i++) {
        const dt = r.tS[i] - r.tS[i - 1];
        integral += 0.5 * (hydrographValue(q, r.tS[i - 1]) + hydrographValue(q, r.tS[i])) * dt;
      }
      expect(rel(r.storageM3[k], integral)).toBeLessThan(1e-12);
      expect(r.inflowM3s[k]).toBe(hydrographValue(q, t1));
      expect(r.areaM2[k]).toBeCloseTo(storage.areaAtLevel(r.levelM[k]), 6);
    }
  });

  it('封顶水位：到达时刻 = (V_max − V₀)/Q，之后水位钉在封顶值、超出体积记为溢流', () => {
    const q = 80;
    const crest = PARAMS.bedLevelM + 40;
    const r = riseCurve(q, storage, 0, 4 * 3600, 30, { initialLevelM: PARAMS.bedLevelM + 2, maxLevelM: crest });
    const v0 = storage.storageAtLevel(PARAMS.bedLevelM + 2);
    const vmax = storage.storageAtLevel(crest);
    const tMax = (vmax - v0) / q;
    expect(r.timeToMaxLevelS).not.toBeNull();
    expect(rel(r.timeToMaxLevelS!, tMax)).toBeLessThan(1e-4);
    const kMax = Math.ceil(tMax / 30);
    for (let k = kMax; k < r.tS.length; k++) expect(r.levelM[k]).toBeCloseTo(crest, 9);
    expect(rel(r.spilledVolumeM3, q * (4 * 3600 - r.timeToMaxLevelS!))).toBeLessThan(1e-4);
    expect(r.storageM3[r.storageM3.length - 1]).toBeCloseTo(vmax, 6);
  });

  it('末点不足一步用短步；非法入参抛错', () => {
    const r = riseCurve(10, storage, 100, 250, 60);
    expect(Array.from(r.tS)).toEqual([100, 160, 220, 250]);
    expect(() => riseCurve(10, storage, 1, 1, 1)).toThrow(RangeError);
    expect(() => riseCurve(10, storage, 2, 1, 1)).toThrow(RangeError);
    expect(() => riseCurve(10, storage, 0, 10, 0)).toThrow(RangeError);
    expect(() => riseCurve(-5, storage, 0, 10, 1)).toThrow(RangeError);
    expect(() => riseCurve([[10, 5], [0, 5]], storage, 0, 10, 1)).toThrow(RangeError);
    expect(() => riseCurve([], storage, 0, 10, 1)).toThrow(TypeError);
    expect(() => riseCurve(10, storage, 0, 10, 1, { initialLevelM: PARAMS.bedLevelM - 1 })).toThrow(RangeError);
    expect(() => riseCurve(10, storage, 0, 10, 1, { maxLevelM: PARAMS.bedLevelM })).toThrow(RangeError);
    expect(() => riseCurve(10, {} as WedgeStorage, 0, 10, 1)).toThrow(TypeError);
    expect(() => validateHydrograph('q', Number.NaN)).toThrow(RangeError);
  });
});

describe('breachOutflow — 宽顶堰 Q = C·b·H^{3/2}', () => {
  it('数值：b = 10 m、H = 4 m → 1.705 × 10 × 8 = 136.4 m³/s；水位不高于溃口底 → 0', () => {
    expect(breachOutflow(254, 250, 10, 100)).toBeCloseTo(BROAD_CRESTED_WEIR_COEFFICIENT * 10 * 8, 12);
    expect(breachOutflow(250, 250, 10, 100)).toBe(0);
    expect(breachOutflow(249, 250, 10, 100)).toBe(0);
    expect(BROAD_CRESTED_WEIR_COEFFICIENT).toBeCloseTo(Math.pow(2 / 3, 1.5) * Math.sqrt(9.80665), 3);
  });

  it('出流随水头 1.5 次方、随溃口宽线性', () => {
    const q1 = breachOutflow(252, 250, 15, 1000);
    const q2 = breachOutflow(254, 250, 15, 1000);
    expect(rel(q2 / q1, Math.pow(2, 1.5))).toBeLessThan(1e-12);
    const q3 = breachOutflow(254, 250, 30, 1000);
    expect(rel(q3, 2 * q2)).toBeLessThan(1e-12);
  });

  it('溃口宽随时间线性增长：形成期内 Q ∝ t，形成期后恒定', () => {
    const o = { formationTimeS: 1200 };
    expect(breachWidthAt(30, 0, o)).toBe(0);
    expect(breachWidthAt(30, 300, o)).toBeCloseTo(7.5, 12);
    expect(breachWidthAt(30, 1200, o)).toBe(30);
    expect(breachWidthAt(30, 9999, o)).toBe(30);
    expect(breachOutflow(254, 250, 30, 0, o)).toBe(0);
    const qa = breachOutflow(254, 250, 30, 300, o);
    const qb = breachOutflow(254, 250, 30, 900, o);
    expect(rel(qb, 3 * qa)).toBeLessThan(1e-12);
    expect(breachOutflow(254, 250, 30, 5000, o)).toBe(breachOutflow(254, 250, 30, 1200, o));
    // 初始宽 + 自定义系数
    expect(breachWidthAt(30, 0, { formationTimeS: 1000, initialWidthM: 6 })).toBe(6);
    expect(breachOutflow(254, 250, 30, 1000, { coefficient: 1.5 })).toBeCloseTo(1.5 * 30 * 8, 12);
    expect(breachOutflow(254, 250, 30, 0)).toBeCloseTo(1.705 * 30 * 8, 12); // 缺省瞬时到终宽
  });

  it('非法入参抛错', () => {
    expect(() => breachOutflow(Number.NaN, 250, 10, 0)).toThrow(RangeError);
    expect(() => breachOutflow(254, 250, -1, 0)).toThrow(RangeError);
    expect(() => breachOutflow(254, 250, 10, -1)).toThrow(RangeError);
    expect(() => breachWidthAt(10, 0, { formationTimeS: 10, initialWidthM: 20 })).toThrow(RangeError);
    expect(() => breachOutflow(254, 250, 10, 0, { coefficient: 0 })).toThrow(RangeError);
  });
});

describe('routeBreach — 溃坝调洪 dV/dt = Q_in − Q_out', () => {
  const crest = PARAMS.bedLevelM + 40;
  const breach: BreachParams = { crestLevelM: PARAMS.bedLevelM + 20, finalWidthM: 15, formationTimeS: 1200, initialWidthM: 0 };
  const H0 = crest - breach.crestLevelM;

  it('水量平衡：V_end − V₀ = ∫Q_in − ∫Q_out（残差 < 出流体积的 1e-4）', () => {
    const r = routeBreach(80, storage, breach, crest, 3600, 2);
    expect(Math.abs(r.massBalanceResidualM3) / r.outflowVolumeM3).toBeLessThan(1e-4);
    expect(r.initialStorageM3).toBeCloseTo(storage.storageAtLevel(crest), 9);
    expect(r.finalStorageM3).toBeCloseTo(storage.storageAtLevel(r.levelM[r.levelM.length - 1]), 6);
    // 峰值不超过「终宽 × 初始水头」的上限 1.705·b·H0^{3/2} = 2288 m³/s，且远大于入流
    expect(r.peakOutflowM3s).toBeLessThanOrEqual(BROAD_CRESTED_WEIR_COEFFICIENT * 15 * Math.pow(H0, 1.5) + 1e-6);
    expect(r.peakOutflowM3s).toBeGreaterThan(80 * 3);
    expect(r.timeToPeakS).toBeGreaterThan(60);
    // 峰值确实是记录序列的最大值
    let maxQ = 0;
    let maxT = 0;
    for (let k = 0; k < r.tS.length; k++) if (r.outflowM3s[k] > maxQ) { maxQ = r.outflowM3s[k]; maxT = r.tS[k]; }
    expect(maxQ).toBe(r.peakOutflowM3s);
    expect(maxT).toBe(r.timeToPeakS);
  });

  it('每条记录的出流 = 宽顶堰公式代入该时刻水位与溃口宽', () => {
    const r = routeBreach(80, storage, breach, crest, 2400, 5);
    for (const k of [0, 50, 120, 200, 479]) {
      const h = Math.max(0, r.levelM[k] - breach.crestLevelM);
      expect(r.outflowM3s[k]).toBeCloseTo(BROAD_CRESTED_WEIR_COEFFICIENT * r.breachWidthM[k] * Math.pow(h, 1.5), 9);
      expect(r.levelM[k]).toBeCloseTo(storage.levelForStorage(r.storageM3[k]), 9);
    }
  });

  it('水位不低于溃口底高程、峰后单调不增；持续入流时最终稳定在 Q_out = Q_in 的水位', () => {
    const r = routeBreach(80, storage, breach, crest, 7200, 5);
    // 溃口从 0 宽开始发展：起初出流 < 入流，水位先略高于起始水位（< 0.5 m）再回落
    let kPeak = 0;
    for (let k = 0; k < r.tS.length; k++) if (r.levelM[k] > r.levelM[kPeak]) kPeak = k;
    expect(r.levelM[kPeak] - crest).toBeLessThan(0.5);
    expect(kPeak).toBeLessThan(200);
    for (let k = 1; k < r.tS.length; k++) {
      if (k > kPeak) expect(r.levelM[k]).toBeLessThanOrEqual(r.levelM[k - 1] + 1e-9);
      expect(r.levelM[k]).toBeGreaterThanOrEqual(breach.crestLevelM - 1e-9);
    }
    const last = r.outflowM3s[r.outflowM3s.length - 1];
    expect(Math.abs(last - 80) / 80).toBeLessThan(0.01);
    // 平衡水位手算：H = (Q / (C·b))^{2/3}
    const hEq = Math.pow(80 / (BROAD_CRESTED_WEIR_COEFFICIENT * 15), 2 / 3);
    expect(r.levelM[r.levelM.length - 1]).toBeCloseTo(breach.crestLevelM + hEq, 3);
  });

  it('无入流：出流总量 = V₀ − V_end（精确到 1e-4），水位渐近溃口底', () => {
    const r = routeBreach(0, storage, breach, crest, 7200, 2);
    expect(r.inflowVolumeM3).toBe(0);
    expect(rel(r.outflowVolumeM3, r.initialStorageM3 - r.finalStorageM3)).toBeLessThan(1e-4);
    expect(r.finalStorageM3).toBeGreaterThan(storage.storageAtLevel(breach.crestLevelM));
    expect(r.finalStorageM3).toBeLessThan(storage.storageAtLevel(breach.crestLevelM) * 1.05);
    expect(r.peakOutflowM3s).toBeGreaterThan(0);
    // 无入流时水位严格单调不增
    for (let k = 1; k < r.tS.length; k++) expect(r.levelM[k]).toBeLessThanOrEqual(r.levelM[k - 1] + 1e-9);
  });

  it('溃口越宽峰值越大、峰现越早；步长 1 s 与 4 s 峰值相对差 < 1e-3', () => {
    const narrow = routeBreach(80, storage, { ...breach, finalWidthM: 8 }, crest, 3600, 2);
    const wide = routeBreach(80, storage, { ...breach, finalWidthM: 25 }, crest, 3600, 2);
    expect(wide.peakOutflowM3s).toBeGreaterThan(narrow.peakOutflowM3s);
    expect(wide.timeToPeakS).toBeLessThan(narrow.timeToPeakS);
    const a = routeBreach(80, storage, breach, crest, 3600, 1).peakOutflowM3s;
    const b = routeBreach(80, storage, breach, crest, 3600, 4).peakOutflowM3s;
    expect(rel(a, b)).toBeLessThan(1e-3);
  });

  it('非法入参抛错', () => {
    expect(() => routeBreach(80, storage, breach, crest, 0, 2)).toThrow(RangeError);
    expect(() => routeBreach(80, storage, { ...breach, initialWidthM: 20 }, crest, 100, 2)).toThrow(RangeError);
    expect(() => routeBreach(80, storage, { ...breach, finalWidthM: 0 }, crest, 100, 2)).toThrow(RangeError);
    expect(() => routeBreach(80, storage, null as unknown as BreachParams, crest, 100, 2)).toThrow(TypeError);
    expect(() => routeBreach(80, storage, breach, PARAMS.bedLevelM - 1, 100, 2)).toThrow(RangeError);
    expect(() => routeBreach(80, storage, breach, crest, 100, 0)).toThrow(RangeError);
  });
});

describe('fitHydrographBreakpoints — 稠密过程线 → ≤ N 折点', () => {
  const crest = PARAMS.bedLevelM + 40;
  const breach: BreachParams = { crestLevelM: PARAMS.bedLevelM + 20, finalWidthM: 15, formationTimeS: 1200 };
  const routed = routeBreach(80, storage, breach, crest, 3600, 2);

  it('8 折点：含首 / 峰 / 末点、时间升序、积分与稠密曲线相差 < 5%', () => {
    const pts = fitHydrographBreakpoints(routed.tS, routed.outflowM3s, 8);
    expect(pts.length).toBe(8);
    expect(pts[0][0]).toBe(0);
    expect(pts[pts.length - 1][0]).toBe(3600);
    expect(Math.max(...pts.map((p) => p[1]))).toBe(routed.peakOutflowM3s);
    for (let i = 1; i < pts.length; i++) expect(pts[i][0]).toBeGreaterThan(pts[i - 1][0]);
    const vFit = hydrographVolume(pts);
    expect(Math.abs(vFit - routed.outflowVolumeM3) / routed.outflowVolumeM3).toBeLessThan(0.05);
  });

  it('点数 ≤ maxPoints 时原样返回；maxPoints ≥ 3 但点很多时也不超过上限', () => {
    const small: Array<[number, number]> = [[0, 1], [1, 2], [2, 0]];
    expect(fitHydrographBreakpoints(small.map((p) => p[0]), small.map((p) => p[1]), 8)).toEqual(small);
    const pts = fitHydrographBreakpoints(routed.tS, routed.outflowM3s, 3);
    expect(pts.length).toBe(3);
    expect(pts[0][0]).toBe(0);
    expect(pts[2][0]).toBe(3600);
    expect(pts[1][1]).toBe(routed.peakOutflowM3s);
  });

  it('非法入参抛错', () => {
    expect(() => fitHydrographBreakpoints([0, 1], [1], 8)).toThrow(RangeError);
    expect(() => fitHydrographBreakpoints([], [], 8)).toThrow(RangeError);
    expect(() => fitHydrographBreakpoints([0, 2, 1], [1, 1, 1], 8)).toThrow(RangeError);
    expect(() => fitHydrographBreakpoints([0, 1], [1, -1], 8)).toThrow(RangeError);
    expect(() => fitHydrographBreakpoints([0, 1], [1, 1], 1)).toThrow(RangeError);
    expect(() => fitHydrographBreakpoints(null as unknown as number[], [1], 8)).toThrow(TypeError);
    expect(() => hydrographVolume([])).toThrow(TypeError);
    expect(() => hydrographVolume([[1, 1], [0, 1]])).toThrow(RangeError);
    expect(hydrographVolume([[0, 2], [10, 2]])).toBe(20);
  });
});

describe('sampleSeries — 时间序列插值', () => {
  it('区间内线性、两端取端值', () => {
    const t = [0, 10, 20, 30];
    const v = [0, 100, 100, 0];
    expect(sampleSeries(t, v, 5)).toBeCloseTo(50, 12);
    expect(sampleSeries(t, v, 15)).toBeCloseTo(100, 12);
    expect(sampleSeries(t, v, 25)).toBeCloseTo(50, 12);
    expect(sampleSeries(t, v, -5)).toBe(0);
    expect(sampleSeries(t, v, 99)).toBe(0);
    expect(sampleSeries(t, v, 30)).toBe(0);
    expect(() => sampleSeries(t, [1, 2], 0)).toThrow(RangeError);
    expect(() => sampleSeries(t, v, Number.NaN)).toThrow(RangeError);
  });
});

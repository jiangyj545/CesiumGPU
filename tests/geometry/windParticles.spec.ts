import { describe, expect, it } from 'vitest';
import { WindFieldBuilder, windEnuToLonLatAlt, windPlaceLonLatAlt } from '../../src/geometry/WindFieldBuilder';
import {
  WindParticles, mulberry32, createWindSampler, spawnEnu, initParticles,
  advectParticle, stepParticles,
} from '../../src/geometry/WindParticles';
import { GeometryPipeline } from '../../src/geometry/GeometryPipeline';
import type { WindFieldData, WindFieldArrow } from '../../src/geometry/WindFieldBuilder';

/**
 * WindParticles 纯函数单测（无 GPU，windFieldBuilder.spec 同模式）：
 * 确定性 rng、最近格点采样、advectParticle 均匀场直线/剪切场弯曲、
 * 重生域内 + 同 seed 同轨迹、bakeBuckets 色桶映射（渲染薄壳走纯路径）。
 */

const ORIGIN = { lon: 114.405, lat: 30.501, alt_m: 23 };
const STRIDE = GeometryPipeline.VERTEX_STRIDE;
const QUAD_FLOATS = 4 * STRIDE;

/** 合成风场：给定每格点 (e,n) → vec/speed。enu u 固定 30。 */
function makeField(
  cells: { e: number; n: number; vec: [number, number, number]; speed: number }[],
  opts: { dx?: number; dy?: number; stats?: boolean } = {},
): WindFieldData {
  const arrows: WindFieldArrow[] = cells.map((c, idx) => ({
    i: idx, j: 0, k: 0,
    enu: [c.e, c.n, 30],
    vec: c.vec,
    speed: c.speed,
  }));
  const speeds = cells.map((c) => c.speed);
  return {
    schema: 'wind-field/v1',
    origin: ORIGIN,
    grid: {
      nx: cells.length, ny: 1,
      dx_m: opts.dx ?? 100, dy_m: opts.dy ?? 100,
      heights_m: [30],
    },
    arrows,
    stats: opts.stats === false
      ? undefined
      : { count: cells.length, speed_min: Math.min(...speeds), speed_max: Math.max(...speeds) },
  };
}

/** 规则网格便利构造：2×2（e,n ∈ {0,100}）。 */
function makeGrid2x2(perCell: (e: number, n: number) => { vec: [number, number, number]; speed: number }) {
  const cells = [];
  for (const n of [0, 100]) for (const e of [0, 100]) {
    const { vec, speed } = perCell(e, n);
    cells.push({ e, n, vec, speed });
  }
  const field = makeField(cells, { dx: 100, dy: 100 });
  field.grid!.ny = 2;
  return field;
}

describe('mulberry32 确定性随机流', () => {
  it('同 seed 同序列、异 seed 异序列、值域 [0,1)', () => {
    const a = mulberry32(7), b = mulberry32(7), c = mulberry32(8);
    const sa = [a(), a(), a()];
    const sb = [b(), b(), b()];
    const sc = [c(), c(), c()];
    expect(sa).toEqual(sb);
    expect(sa).not.toEqual(sc);
    for (const v of [...sa, ...sc]) { expect(v).toBeGreaterThanOrEqual(0); expect(v).toBeLessThan(1); }
  });
});

describe('createWindSampler 最近格点采样', () => {
  it('均匀场：场内任意点取到该矢量与速率', () => {
    const field = makeGrid2x2(() => ({ vec: [2, 0, 0], speed: 3 }));
    const s = createWindSampler(field);
    expect(s.bounds).toEqual({ minE: 0, maxE: 100, minN: 0, maxN: 100, minU: 30, maxU: 30 });
    for (const [e, n] of [[0, 0], [37, 82], [100, 100], [-50, 150]] as const) {
      expect(s.sampleAt(e, n, 30)).toEqual({ u: 2, v: 0, w: 0, speed: 3 });
    }
  });

  it('邻格异风：取最近格点矢量（西列南风、东列北风）', () => {
    const field = makeGrid2x2((e) => (e < 50 ? { vec: [0, -1, 0], speed: 1 } : { vec: [0, 1, 0], speed: 1 }));
    const s = createWindSampler(field);
    expect(s.sampleAt(20, 50, 30)).toEqual({ u: 0, v: -1, w: 0, speed: 1 });
    expect(s.sampleAt(80, 50, 30)).toEqual({ u: 0, v: 1, w: 0, speed: 1 });
  });

  it('空场：零矢量零速率、bounds 归零，不抛错', () => {
    const field = makeField([], { stats: false });
    const s = createWindSampler(field);
    expect(s.bounds.minE).toBe(0);
    expect(s.sampleAt(1, 2, 3)).toEqual({ u: 0, v: 0, w: 0, speed: 0 });
  });
});

describe('advectParticle 欧拉一步平流（纯函数）', () => {
  it('均匀场直线：p + v·dt 精确，dt ≤ 0 no-op', () => {
    const field = makeGrid2x2(() => ({ vec: [3, -2, 0], speed: 3.6 }));
    const s = createWindSampler(field);
    expect(advectParticle([10, 20, 30], 5, s)).toEqual([25, 10, 30]);
    expect(advectParticle([10, 20, 30], 0, s)).toEqual([10, 20, 30]);
    expect(advectParticle([10, 20, 30], -1, s)).toEqual([10, 20, 30]);
  });

  it('剪切场弯曲：u 同 1、v 随 e 由 +1 翻 −1 → 轨迹先升后降（弯）', () => {
    const field = makeGrid2x2((e) => (e < 50 ? { vec: [1, 1, 0], speed: 1.41 } : { vec: [1, -1, 0], speed: 1.41 }));
    const s = createWindSampler(field);
    let p: [number, number, number] = [0, 0, 30];
    const ns: number[] = [];
    for (let i = 0; i < 120; i++) {   // 足量步数：跨过 e=50 翻转边界（e=1..120）
      p = advectParticle(p, 1, s);
      ns.push(p[1]);
    }
    const peak = Math.max(...ns);
    const peakAt = ns.indexOf(peak);
    expect(peakAt).toBeGreaterThan(0);                 // 确实先爬升
    expect(peak).toBeGreaterThan(20);                  // 爬升显著
    expect(ns[ns.length - 1]!).toBeLessThan(peak - 10); // 后段明显回落 = 弯曲
  });
});

describe('spawn/init/step 生命周期（确定性）', () => {
  const field = makeGrid2x2(() => ({ vec: [1, 0, 0], speed: 2 }));
  const sampler = createWindSampler(field);
  const b = sampler.bounds;

  it('spawnEnu 落在域内；initParticles 同 seed 同群体', () => {
    const rng = mulberry32(11);
    for (let i = 0; i < 50; i++) {
      const [e, n, u] = spawnEnu(rng, b);
      expect(e).toBeGreaterThanOrEqual(b.minE); expect(e).toBeLessThanOrEqual(b.maxE);
      expect(n).toBeGreaterThanOrEqual(b.minN); expect(n).toBeLessThanOrEqual(b.maxN);
      expect(u).toBeGreaterThanOrEqual(b.minU); expect(u).toBeLessThanOrEqual(b.maxU);
    }
    const p1 = initParticles(20, mulberry32(5), b, 30);
    const p2 = initParticles(20, mulberry32(5), b, 30);
    expect(p1).toEqual(p2);
    expect(p1).toHaveLength(20);
    for (const p of p1) expect(p.ageS).toBeGreaterThanOrEqual(0);
  });

  it('超龄重生：age 归零、新位在域内、respawned 计数正确', () => {
    const ps = initParticles(4, mulberry32(3), b, 1.0);
    // 错峰初始年龄 ∈ [0,1)；步进 0.5×4 = 2s > maxAge → 至少部分重生
    let resp = 0;
    for (let i = 0; i < 4; i++) resp += stepParticles(ps, 0.5, { sampler, rng: mulberry32(9), maxAgeS: 1.0 }).respawned;
    expect(resp).toBeGreaterThan(0);
    for (const p of ps) {
      expect(p.ageS).toBeLessThanOrEqual(1.0);
      expect(p.e).toBeGreaterThanOrEqual(b.minE); expect(p.e).toBeLessThanOrEqual(b.maxE);
      expect(p.n).toBeGreaterThanOrEqual(b.minN); expect(p.n).toBeLessThanOrEqual(b.maxN);
    }
  });

  it('出域重生：顺风飘出场域即原位重生（域内保持）', () => {
    const ps: { e: number; n: number; u: number; ageS: number }[] = [{ e: 99, n: 50, u: 30, ageS: 0 }];
    const rng = mulberry32(21);
    for (let i = 0; i < 5; i++) stepParticles(ps, 1, { sampler, rng, maxAgeS: 1e9 });
    for (const p of ps) {
      expect(p.e).toBeGreaterThanOrEqual(b.minE); expect(p.e).toBeLessThanOrEqual(b.maxE);
    }
  });

  it('同 seed 同轨迹：两群体同 dt 序列步进后逐位一致；异 seed 不一致', () => {
    const a = initParticles(30, mulberry32(42), b, 30);
    const a2 = initParticles(30, mulberry32(42), b, 30);
    const d = initParticles(30, mulberry32(43), b, 30);
    for (let i = 0; i < 10; i++) {
      stepParticles(a, 0.016, { sampler, rng: mulberry32(100 + i), maxAgeS: 30 });
      stepParticles(a2, 0.016, { sampler, rng: mulberry32(100 + i), maxAgeS: 30 });
      stepParticles(d, 0.016, { sampler, rng: mulberry32(100 + i), maxAgeS: 30 });
    }
    expect(a).toEqual(a2);
    expect(a).not.toEqual(d);
    expect(stepParticles(a, 0, { sampler, rng: mulberry32(1), maxAgeS: 30 }).respawned).toBe(0);
  });
});

describe('WindParticles 渲染薄壳纯路径（bakeBuckets 色桶映射）', () => {
  it('分桶数/桶色与 WindFieldBuilder 同源；quad 总数 = 粒子数；缓冲容量固定', () => {
    const field = makeGrid2x2((e) => (e < 50 ? { vec: [1, 0, 0], speed: 1 } : { vec: [1, 0, 0], speed: 5 }));
    const builder = new WindFieldBuilder(field, { rtcOrigin: null });
    const parts = new WindParticles(builder, field, { particleCount: 12, seed: 42 });
    expect(parts.particleCount).toBe(12);
    const baked = parts.bakeBuckets();
    expect(baked).toHaveLength(builder.bucketCount);
    baked.forEach((bk, i) => {
      expect(bk.bucket).toBe(i);
      expect(bk.color).toEqual(WindFieldBuilder.bucketColor(i));   // 色表复用
      expect(bk.quadCount).toBeGreaterThanOrEqual(0);
      expect(bk.vertices).toHaveLength(12 * QUAD_FLOATS);          // 固定容量
    });
    const total = baked.reduce((s, bk) => s + bk.quadCount, 0);
    expect(total).toBe(12);
    const hasSlow = baked[0]!.quadCount > 0;
    const hasFast = baked[baked.length - 1]!.quadCount > 0;
    expect(hasSlow && hasFast).toBe(true);                          // 两侧格点都有粒子落档
  });

  it('step 后 simTime 累加、年龄受控；同 seed 两实例烘焙逐位一致', () => {
    const field = makeGrid2x2(() => ({ vec: [2, 1, 0], speed: 2.2 }));
    const builder = new WindFieldBuilder(field, { rtcOrigin: null });
    const p1 = new WindParticles(builder, field, { particleCount: 16, seed: 7, maxAgeS: 10 });
    const p2 = new WindParticles(builder, field, { particleCount: 16, seed: 7, maxAgeS: 10 });
    for (let i = 0; i < 20; i++) p1.step(0.033);
    for (let i = 0; i < 20; i++) p2.step(0.033);
    expect(p1.simTimeS).toBeCloseTo(0.66, 9);
    expect(p1.getParticles()).toEqual(p2.getParticles());
    for (const p of p1.getParticles()) expect(p.ageS).toBeLessThanOrEqual(10);
    expect(p1.bakeBuckets().map((bk) => Array.from(bk.vertices)))
      .toEqual(p2.bakeBuckets().map((bk) => Array.from(bk.vertices)));
  });

  it('顶点烘焙走 WindFieldBuilder 同款坐标变换（绝对 / RTC 相对两路径）', () => {
    const field = makeGrid2x2(() => ({ vec: [1, 0, 0], speed: 2 }));
    const abs = new WindParticles(new WindFieldBuilder(field, { rtcOrigin: null, flattened: true }), field, { particleCount: 4, seed: 1 });
    const rtc = new WindParticles(new WindFieldBuilder(field, { rtcOrigin: [0.6, -0.7, 0.2], flattened: true }), field, { particleCount: 4, seed: 1 });
    const bAbs = abs.bakeBuckets(), bRtc = rtc.bakeBuckets();
    let checked = 0;
    for (let bk = 0; bk < bAbs.length; bk++) {
      const qa = bAbs[bk]!.quadCount, qr = bRtc[bk]!.quadCount;
      expect(qr).toBe(qa);   // 同 seed 同群体 → 分桶一致
      const rtcOrigin: [number, number, number] = [0.6, -0.7, 0.2];
      for (let q = 0; q < qa; q++) {
        // 每顶点：RTC 顶点 = 绝对顶点 − rtc 中心（bake 走同一 windPlace 通路）
        for (let v = 0; v < 4; v++) {
          const d = q * QUAD_FLOATS + v * STRIDE;
          for (let c = 0; c < 3; c++) {
            expect(bRtc[bk]!.vertices[d + c]!)
              .toBeCloseTo(bAbs[bk]!.vertices[d + c]! - rtcOrigin[c]!, 6);
          }
        }
        checked++;
      }
    }
    expect(checked).toBe(4);
    // 位置量级合理：归一化 ECEF ≈ 单位球（|pos| ≈ 1 ± 高度/半径）
    const v0 = bAbs[0]!.vertices;
    if (bAbs[0]!.quadCount > 0) {
      const r = Math.hypot(v0[0]!, v0[1]!, v0[2]!);
      expect(r).toBeGreaterThan(0.9);
      expect(r).toBeLessThan(1.1);
    }
    // 变换通路 spot check：首粒子 ENU → 经纬高 → 世界（同款导出函数）
    const p = abs.getParticles()[0]!;
    const { latDeg, lonDeg } = windEnuToLonLatAlt(ORIGIN.lon, ORIGIN.lat, ORIGIN.alt_m, p.e, p.n, p.u);
    const world = windPlaceLonLatAlt(lonDeg, latDeg, ORIGIN.alt_m + p.u, true);
    expect(Number.isFinite(world[0])).toBe(true);
  });
});

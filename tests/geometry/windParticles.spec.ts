import { describe, expect, it } from 'vitest';
import { WindFieldBuilder, windEnuToLonLatAlt, windPlaceLonLatAlt } from '../../src/geometry/WindFieldBuilder';
import {
  WindParticles, mulberry32, createWindSampler, spawnEnu, initParticles,
  advectParticle, stepParticles, stepParticlesSoA,
} from '../../src/geometry/WindParticles';
import type { WindParticleState } from '../../src/geometry/WindParticles';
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
  it('视觉默认值钉扎：宽 6 m / 粒子 1200 / 速度放大 3.5 / 轨迹 15 段×16 点', () => {
    expect(WindParticles.DEFAULT_RIBBON_WIDTH_M).toBe(6);
    expect(WindParticles.DEFAULT_PARTICLE_COUNT).toBe(1200);
    expect(WindParticles.DEFAULT_SPEED_FACTOR).toBe(3.5);
    expect(WindParticles.TRAIL_SEGMENTS).toBe(15);
    expect(WindParticles.TRAIL_POINTS).toBe(16);
    expect(WindParticles.TRAIL_SAMPLE_DIST_M).toBe(5);
  });

  it('分桶数/桶色与 WindFieldBuilder 同源；容量 = 粒子×15 段；段数恒定', () => {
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
      expect(bk.vertices).toHaveLength(12 * 15 * QUAD_FLOATS);     // 固定容量（15 段/粒）
    });
    // quadCount 单位 = 段（分档粒数 × 15，布局恒定；未攒齐历史段为退化零片元）
    const total = baked.reduce((s, bk) => s + bk.quadCount, 0);
    expect(total).toBe(12 * 15);
    const hasSlow = baked[0]!.quadCount > 0;
    const hasFast = baked[baked.length - 1]!.quadCount > 0;
    expect(hasSlow && hasFast).toBe(true);                          // 两侧格点都有粒子落档
  });

  it('丝带生长 + uv 渐变：步进攒历史；uv.x 沿头(0)→尾(1)线性；speedFactor 生效', () => {
    const field = makeGrid2x2(() => ({ vec: [4, 0, 0], speed: 5 }));
    const builder = new WindFieldBuilder(field, { rtcOrigin: null });
    const parts = new WindParticles(builder, field, { particleCount: 2, seed: 3, speedFactor: 3.5 });
    // speedFactor 放大平流位移（同一 advect 纯函数通路）
    expect(advectParticle([0, 0, 30], 1, createWindSampler(field), 3.5)).toEqual([14, 0, 30]);
    // 初始历史全对齐出生点 → 段两端重合（零片元丝带）
    const verts0 = parts.bakeBuckets().find((bk) => bk.quadCount > 0)!.vertices;
    expect(verts0[0]).toBeCloseTo(verts0[16], 5);   // 段 0 的 v0 与 v2 位置 x（v2 顶点基址 2×STRIDE）；容差 5e-6 吸收头点实时位与历史快照的浮点舍入差（实测 <1e-6）
    expect(verts0[1]).toBeCloseTo(verts0[17], 5);
    expect(verts0[2]).toBeCloseTo(verts0[18], 5);
    // 步进：5×3.5 = 17.5 m/s × 1s = 17.5 m ≫ 5 m 采样距 → 攒 ≥1 记录点
    parts.step(1);
    const bk1 = parts.bakeBuckets().find((bk) => bk.quadCount > 0)!;
    const verts = bk1.vertices;   // 该档第 0 粒的 15 段从基址 0 开始
    for (let k = 0; k < 15; k++) {
      for (let v = 0; v < 4; v++) {
        const expected = v < 2 ? k / 15 : (k + 1) / 15;
        expect(verts[k * QUAD_FLOATS + v * STRIDE + 6]!).toBeCloseTo(expected, 7);   // uv.x（f32 顶点存储舍入 ~4e-9，精度 7=5e-8 容差足够）
        expect(verts[k * QUAD_FLOATS + v * STRIDE + 7]!).toBe(0);                    // uv.y 恒 0
      }
    }
  });

  it('重生重置历史：maxAge 触发重生后丝带从头生长（段两端重合）', () => {
    const field = makeGrid2x2(() => ({ vec: [4, 0, 0], speed: 5 }));
    const builder = new WindFieldBuilder(field, { rtcOrigin: null });
    const parts = new WindParticles(builder, field, { particleCount: 1, seed: 5, maxAgeS: 0.5 });
    parts.step(1);   // 初始年龄错峰 <0.5 + 1 s > maxAge → 必重生 → 历史对齐出生点
    const bk = parts.bakeBuckets().find((b) => b.quadCount > 0)!;
    expect(bk.vertices[0]).toBeCloseTo(bk.vertices[16], 5);
    expect(bk.vertices[1]).toBeCloseTo(bk.vertices[17], 5);
    expect(bk.vertices[2]).toBeCloseTo(bk.vertices[18], 5);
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
      expect(qr).toBe(qa);   // 同 seed 同群体 → 分桶一致（单位 = 段）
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
    expect(checked).toBe(4 * 15);   // 4 粒 × 15 段（段布局恒定）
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

describe('stepParticlesSoA 与 AoS 参考实现逐位对齐(Saltline 技巧 4)', () => {
  const field = makeGrid2x2(() => ({ vec: [1, 0, 0], speed: 2 }));
  const sampler = createWindSampler(field);
  const b = sampler.bounds;

  it('同 seed 同 dt 序列:SoA 与 AoS 群体轨迹/重生列表完全一致(Float64 零漂移)', () => {
    // AoS 群体
    const aos = initParticles(50, mulberry32(42), b, 30);
    // SoA 群体(同 seed 初始化后摊平)
    const init2 = initParticles(50, mulberry32(42), b, 30);
    const pE = new Float64Array(50), pN = new Float64Array(50), pU = new Float64Array(50), pAge = new Float64Array(50);
    for (let i = 0; i < 50; i++) {
      pE[i] = init2[i]!.e; pN[i] = init2[i]!.n; pU[i] = init2[i]!.u; pAge[i] = init2[i]!.ageS;
    }
    // 60 步 dt=0.5 推进(每步新 rng 流,覆盖出域+超龄重生两路)
    for (let s = 0; s < 60; s++) {
      const rA = stepParticles(aos as WindParticleState[], 0.5, { sampler, rng: mulberry32(7 + s), maxAgeS: 12 });
      const rB = stepParticlesSoA(pE, pN, pU, pAge, 50, 0.5, { sampler, rng: mulberry32(7 + s), maxAgeS: 12 });
      expect(rB.respawned).toBe(rA.respawned);
      expect(rB.respawnedList).toEqual(rA.respawnedList);
    }
    // 60 步后逐粒逐字段全等(Float64 存储保证逐位一致)
    for (let i = 0; i < 50; i++) {
      expect(pE[i]).toBe(aos[i]!.e);
      expect(pN[i]).toBe(aos[i]!.n);
      expect(pU[i]).toBe(aos[i]!.u);
      expect(pAge[i]).toBe(aos[i]!.ageS);
    }
  });

});

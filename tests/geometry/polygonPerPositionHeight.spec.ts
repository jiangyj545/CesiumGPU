/**
 * polygonPerPositionHeight.spec.ts – PolygonGeometry 的 `perPositionHeight`
 * （Cesium 同名语义，2026-12-06）：逐顶点保留各自的半径，而不是把环顶点放回
 * `1 + height` 的平壳。
 *
 * 背景：第四轮独立检查（2026-12-05，119 页）实证——顶点本来在真椭球面上
 * （`Cartesian3.fromDegrees` / 地形拾取）的非贴地多边形，被放回半径 `1 + height`
 * 的球面；真椭球在纬度 30.5° 的表面 |p| ≈ 0.99914，整片面因此悬在地表上方 5.49 km
 * （旧斜视机位在它下面看不到，改正俯视就露出来）。
 *
 * 本 spec 钉住：
 *   ① 缺省契约不变（顶点在 `1 + height` 球面上，与输入半径无关），显式 `false`
 *      与缺省逐位相同，非布尔真值按 `false` 处理；
 *   ② `perPositionHeight: true`：每个环顶点（外环与洞）的输出半径 = 输入半径
 *      （f32 量级），此时 `height` 被忽略；
 *   ③ 最长边细分的中点半径 = 两端半径的平均值——跨纬度的大面，全部输出顶点的
 *      半径落在环顶点半径的 [min, max] 里（没有被悄悄拉回某个球面）；
 *   ④ 与 `heightReference: 'clampToGround'` 同时给出时贴地优先（输出与只写贴地
 *      逐位相同）。
 */
import { describe, expect, it } from 'vitest';
import { PolygonGeometry } from '../../src/geometry/PolygonGeometry';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { GeometryPipeline } from '../../src/geometry/GeometryPipeline';

const STRIDE = GeometryPipeline.VERTEX_STRIDE;

/** 以 (lon, lat) 为中心、半边长 dDeg（度）的 4 角环（西南 → 东南 → 东北 → 西北），大地高 hM。 */
function square(lon: number, lat: number, dDeg: number, hM = 0): Cartesian3[] {
  return [
    Cartesian3.fromDegreesNormalized(lon - dDeg, lat - dDeg, hM),
    Cartesian3.fromDegreesNormalized(lon + dDeg, lat - dDeg, hM),
    Cartesian3.fromDegreesNormalized(lon + dDeg, lat + dDeg, hM),
    Cartesian3.fromDegreesNormalized(lon - dDeg, lat + dDeg, hM),
  ];
}

/** 输出顶点位置（按顶点缓冲顺序）。 */
function positions(buffers: ReturnType<typeof PolygonGeometry.fromCartesianPositions>): Cartesian3[] {
  const v = buffers.vertices;
  const out: Cartesian3[] = [];
  for (let o = 0; o + 2 < v.length; o += STRIDE) out.push(new Cartesian3(v[o], v[o + 1], v[o + 2]));
  return out;
}

const radius = (p: Cartesian3): number => Cartesian3.magnitude(p);

describe('① 缺省契约不变', () => {
  it('不写 / 显式 false：环顶点被放回 1 + height 球面，与输入半径无关；两者输出逐位相同', () => {
    const ring = square(110, 30, 0.1, 0); // 真椭球面：|p| ≈ 0.99800×…（30°N 约 0.99914），不是 1
    expect(Math.abs(radius(ring[0]) - 1)).toBeGreaterThan(5e-4);
    const byDefault = PolygonGeometry.fromCartesianPositions(ring);
    const explicitFalse = PolygonGeometry.fromCartesianPositions(ring, { perPositionHeight: false });
    for (const p of positions(byDefault)) expect(Math.abs(radius(p) - 1), '缺省：输出顶点半径').toBeLessThan(2e-7);
    expect(explicitFalse.vertices).toEqual(byDefault.vertices);
    expect(explicitFalse.indices).toEqual(byDefault.indices);
  });

  it('height 与缺省一起用：输出顶点在 1 + height 球面上', () => {
    const height = 500 / 6378137;
    const out = positions(PolygonGeometry.fromCartesianPositions(square(110, 30, 0.1, 0), { height }));
    expect(out).toHaveLength(4);
    for (const p of out) expect(Math.abs(radius(p) - (1 + height))).toBeLessThan(2e-6);
  });

  it('非布尔真值按 false 处理（字符串 / 1 都不开）', () => {
    const ring = square(110, 30, 0.1, 0);
    const byDefault = PolygonGeometry.fromCartesianPositions(ring);
    for (const bogus of ['yes', 1, {}]) {
      const out = PolygonGeometry.fromCartesianPositions(ring, { perPositionHeight: bogus as never });
      expect(out.vertices, `perPositionHeight: ${String(bogus)}`).toEqual(byDefault.vertices);
    }
  });
});

describe('② perPositionHeight: true —— 逐顶点保留输入半径', () => {
  it('真椭球面输入（30°N，大地高 0）：输出顶点半径 = 输入半径（f32 量级）', () => {
    const ring = square(110, 30, 0.1, 0);
    const out = positions(PolygonGeometry.fromCartesianPositions(ring, { perPositionHeight: true }));
    expect(out).toHaveLength(4);
    for (let i = 0; i < 4; i++) {
      expect(Math.abs(radius(out[i]) - radius(ring[i])), `顶点 ${i}`).toBeLessThan(2e-7);
      expect(Math.abs(radius(out[i]) - 1), '顶点不在 1 + 0 球面上').toBeGreaterThan(5e-4);
    }
  });

  it('height 被忽略：同时写 height 也保留输入半径', () => {
    const ring = square(110, 30, 0.1, 120);
    const withHeight = PolygonGeometry.fromCartesianPositions(ring, { perPositionHeight: true, height: 0.01 });
    const withoutHeight = PolygonGeometry.fromCartesianPositions(ring, { perPositionHeight: true });
    expect(withHeight.vertices).toEqual(withoutHeight.vertices);
    const out = positions(withHeight);
    // 真椭球半径随纬度变（0.2° 纬差约 1e-5），逐顶点与各自的输入比
    for (let i = 0; i < 4; i++) {
      expect(Math.abs(radius(out[i]) - radius(ring[i])), `顶点 ${i}`).toBeLessThan(2e-7);
      expect(Math.abs(radius(out[i]) - (1 + 0.01)), '顶点不在 1 + height 球面上').toBeGreaterThan(5e-3);
    }
  });

  it('各顶点半径可以不同（一面贴地、一面悬空）：输出按各自的输入半径', () => {
    const ring = square(110, 30, 0.1, 0);
    ring[2] = Cartesian3.fromDegreesNormalized(110.1, 30.1, 3000);
    ring[3] = Cartesian3.fromDegreesNormalized(109.9, 30.1, 3000);
    const out = positions(PolygonGeometry.fromCartesianPositions(ring, { perPositionHeight: true }));
    expect(out).toHaveLength(4);
    for (let i = 0; i < 4; i++) expect(Math.abs(radius(out[i]) - radius(ring[i])), `顶点 ${i}`).toBeLessThan(2e-7);
    // 同纬度（30.1°N）两点：北边一对被抬高 3000 m，南边一对贴地
    const lifted = Cartesian3.magnitude(ring[2]) - Cartesian3.magnitude(
      Cartesian3.fromDegreesNormalized(110.1, 30.1, 0));
    expect(lifted).toBeCloseTo(3000 / 6378137, 6);
    // 输出是 f32（半径 ≈ 1 处 ULP ≈ 6e-8），两个抬高点之间的半径差与输入一致到 f32 量级
    expect(Math.abs((radius(out[2]) - radius(out[3])) - (radius(ring[2]) - radius(ring[3])))).toBeLessThan(1e-7);
  });

  it('洞的顶点同样保留半径', () => {
    const outer = square(110, 30, 0.3, 0);
    // 洞的 4 个角（西南 → 东南 → 东北 → 西北），抬到 800 m
    const holeLonLat: Array<[number, number]> = [[109.95, 29.95], [110.05, 29.95], [110.05, 30.05], [109.95, 30.05]];
    const hole = holeLonLat.map(([lo, la]) => Cartesian3.fromDegreesNormalized(lo, la, 800));
    const out = positions(PolygonGeometry.fromCartesianPositions(outer, { holes: [hole], perPositionHeight: true }));
    // 环顶点在前（外环 4 个 + 洞 4 个），细分中点追加在后
    expect(out.length).toBeGreaterThanOrEqual(8);
    for (let i = 0; i < 4; i++) expect(Math.abs(radius(out[i]) - radius(outer[i])), `外环顶点 ${i}`).toBeLessThan(2e-7);
    for (let i = 0; i < 4; i++) {
      expect(Math.abs(radius(out[4 + i]) - radius(hole[i])), `洞顶点 ${i}`).toBeLessThan(2e-7);
      // 同一经纬度的贴地点比对：洞角高出 800 m（真椭球半径随纬度变，所以用同点对照而不是外环角）
      const [lo, la] = holeLonLat[i];
      expect(radius(out[4 + i]) - radius(Cartesian3.fromDegreesNormalized(lo, la, 0))).toBeCloseTo(800 / 6378137, 6);
    }
  });
});

describe('③ 细分中点半径 = 两端半径的平均', () => {
  it('跨纬度 20°–40° 的大面：确实发生了细分，且全部输出顶点半径落在环顶点半径的 [min, max] 内', () => {
    const ring = [
      Cartesian3.fromDegreesNormalized(100, 20, 0),
      Cartesian3.fromDegreesNormalized(120, 20, 0),
      Cartesian3.fromDegreesNormalized(120, 40, 0),
      Cartesian3.fromDegreesNormalized(100, 40, 0),
    ];
    const ringRadii = ring.map(radius);
    const min = Math.min(...ringRadii), max = Math.max(...ringRadii);
    expect(max - min).toBeGreaterThan(5e-4); // 20°N 与 40°N 的椭球半径差 ~3.6 km
    const buffers = PolygonGeometry.fromCartesianPositions(ring, { perPositionHeight: true, maxEdgeLength: 300_000 });
    const out = positions(buffers);
    expect(out.length).toBeGreaterThan(4); // 20° ≈ 2200 km 的边 → 300 km 上限下必须细分
    expect(out.length).toBeLessThan(200_000); // 总量安全阀之下（没有失控）
    let midMin = Infinity, midMax = -Infinity;
    for (let i = 0; i < out.length; i++) {
      const r = radius(out[i]);
      expect(Number.isFinite(r), `顶点 ${i}`).toBe(true);
      expect(r, `顶点 ${i} 半径下界`).toBeGreaterThanOrEqual(min - 2e-7);
      expect(r, `顶点 ${i} 半径上界`).toBeLessThanOrEqual(max + 2e-7);
      if (i >= 4) { midMin = Math.min(midMin, r); midMax = Math.max(midMax, r); }
    }
    // 中点不全是同一个半径（两端半径随纬度变化 → 平均值随位置变化）
    expect(midMax - midMin).toBeGreaterThan(1e-5);
    // 环顶点原样保留
    for (let i = 0; i < 4; i++) expect(Math.abs(radius(out[i]) - ringRadii[i])).toBeLessThan(2e-7);
    // 对照：缺省模式下同一个面的全部输出顶点都在半径 1 的球面上
    const shell = positions(PolygonGeometry.fromCartesianPositions(ring, { maxEdgeLength: 300_000 }));
    expect(shell).toHaveLength(out.length);
    for (const p of shell) expect(Math.abs(radius(p) - 1)).toBeLessThan(2e-6);
  });

  it('细分不改变顶点数 / 索引：开关只影响半径', () => {
    const ring = square(110, 30, 1.0, 0);
    const on = PolygonGeometry.fromCartesianPositions(ring, { perPositionHeight: true });
    const off = PolygonGeometry.fromCartesianPositions(ring);
    expect(on.vertices.length).toBe(off.vertices.length);
    expect(on.indices).toEqual(off.indices);
    // 法线 / uv 不受影响：逐顶点比较法线槽与 uv 槽
    for (let o = 0; o + STRIDE <= on.vertices.length; o += STRIDE) {
      for (let k = 3; k < STRIDE; k++) expect(on.vertices[o + k], `顶点 ${o / STRIDE} 槽 ${k}`).toBe(off.vertices[o + k]);
    }
  });
});

describe('④ 与贴地模式同时给出：贴地优先', () => {
  it("heightReference: 'clampToGround' + 采样器 + perPositionHeight —— 输出与只写 clampToGround 逐位相同", () => {
    const ring = square(110, 30, 0.1, 0);
    const sample = (lon: number, lat: number): number => 200 + 50 * Math.sin(lon * 0.7) + 30 * Math.cos(lat * 0.9);
    const clamped = PolygonGeometry.fromCartesianPositions(ring, { heightReference: 'clampToGround', sampleHeight: sample });
    const both = PolygonGeometry.fromCartesianPositions(ring, {
      heightReference: 'clampToGround', sampleHeight: sample, perPositionHeight: true,
    });
    expect(both.vertices).toEqual(clamped.vertices);
    expect(both.indices).toEqual(clamped.indices);
    // 前提：贴地输出确实不在输入半径上
    const out = positions(clamped);
    for (let i = 0; i < 4; i++) expect(radius(out[i]) - radius(ring[i]), `贴地顶点 ${i} 高差`).toBeGreaterThan(150 / 6378137);
  });
});

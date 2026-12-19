/**
 * wallGeometry.spec.ts – W3 Entity 六图元（T6）：`WallGeometry`。
 *
 *   1. 状态：单面输出顶点数 = 2N（N 个位置，短边不细分）、索引 6(N−1)；双面（缺省）翻倍。
 *  2. 转移：沿测地法线抬升 —— 同一位置上下顶点距离 = 高度差 / EARTH_SCALE（相对误差 < 1e-3）。
 *  3. 前置条件：< 2 个位置 / 高度全缺 → 空缓冲；高度数组长度不匹配 / 非有限 → 抛错。
 *  4. 后置条件：min > max 自动交换；closed=true 闭合到首点；长边按 granularity 细分。
 *  5. 不变量：侧面法线水平（⊥ 大地法线）且单位长；正面三角形 CCW（几何法向 · n > 0）；
 *     背面法线取反、绕序反向。
 *
 * 容差说明：顶点存进 `Float32Array`（|p| ≈ 1 → f32 量化 ≈ 6e-8 单位 ≈ 0.4 m），
 * 几何量按相对误差 / 米级绝对容差断言。
 */
import { describe, expect, it } from 'vitest';
import { WallGeometry } from '../../src/geometry/WallGeometry';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';

const EARTH = 6378137.0;
const STRIDE = 8;
/** f32 顶点带来的高度误差上界（米）。 */
const HEIGHT_TOLERANCE_M = 1.0;

/** 赤道上经度 lonDeg、高度 h 米的归一化 ECEF 位置。 */
const at = (lonDeg: number, h = 0): Cartesian3 => Cartesian3.fromDegreesNormalized(lonDeg, 0, h);

const vertexAt = (vertices: Float32Array, i: number): Cartesian3 =>
  new Cartesian3(vertices[i * STRIDE], vertices[i * STRIDE + 1], vertices[i * STRIDE + 2]);
const normalAt = (vertices: Float32Array, i: number): Cartesian3 =>
  new Cartesian3(vertices[i * STRIDE + 3], vertices[i * STRIDE + 4], vertices[i * STRIDE + 5]);
const geodeticHeightM = (p: Cartesian3): number =>
  Cartographic.fromCartesian(new Cartesian3(p.x * EARTH, p.y * EARTH, p.z * EARTH)).height * EARTH;
const expectHeight = (p: Cartesian3, metres: number): void => {
  expect(Math.abs(geodeticHeightM(p) - metres)).toBeLessThan(HEIGHT_TOLERANCE_M);
};

describe('WallGeometry.createGeometry', () => {
  const positions = [at(0), at(0.01), at(0.02), at(0.03)];

  it('状态：单面顶点数 = 2N、索引 6(N−1)；缺省双面翻倍', () => {
    const single = WallGeometry.createGeometry({
      positions, minimumHeights: 100, maximumHeights: 1100, doubleSided: false,
    });
    expect(single.vertexCount).toBe(8);            // 2 × 4
    expect(single.indexCount).toBe(18);            // 6 × 3
    expect(single.vertices).toHaveLength(8 * STRIDE);
    expect(single.indices).toHaveLength(18);

    const dbl = WallGeometry.createGeometry({
      positions, minimumHeights: 100, maximumHeights: 1100,
    });
    expect(dbl.vertexCount).toBe(16);
    expect(dbl.indexCount).toBe(36);
  });

  it('转移：上下顶点沿测地法线分离，距离 = 高度差 / EARTH_SCALE', () => {
    const g = WallGeometry.createGeometry({
      positions, minimumHeights: 100, maximumHeights: 1100, doubleSided: false,
    });
    const expected = 1000 / EARTH;
    for (let k = 0; k < positions.length; k++) {
      const bottom = vertexAt(g.vertices, k * 2);
      const top = vertexAt(g.vertices, k * 2 + 1);
      expect(Math.abs(Cartesian3.distance(bottom, top) / expected - 1)).toBeLessThan(1e-3);
      expectHeight(bottom, 100);
      expectHeight(top, 1100);
    }
    // 底边落在输入位置的经纬度上（方向一致）。
    for (let k = 0; k < positions.length; k++) {
      const bottom = vertexAt(g.vertices, k * 2);
      const unit = Cartesian3.normalize(bottom, new Cartesian3());
      const input = Cartesian3.normalize(positions[k], new Cartesian3());
      expect(Cartesian3.distance(unit, input)).toBeLessThan(1e-6);
    }
  });

  it('不变量：侧面法线水平且单位长；正面三角形 CCW；背面法线取反、绕序反向', () => {
    const g = WallGeometry.createGeometry({ positions, minimumHeights: 0, maximumHeights: 500 });
    const half = g.vertexCount / 2;
    for (let i = 0; i < half; i++) {
      const p = vertexAt(g.vertices, i);
      const n = normalAt(g.vertices, i);
      expect(Math.abs(Cartesian3.magnitude(n) - 1)).toBeLessThan(1e-6);
      const up = Cartesian3.normalize(p, new Cartesian3());
      expect(Cartesian3.dot(n, up)).toBeCloseTo(0, 5); // 水平
      const back = normalAt(g.vertices, half + i);
      expect(back.x).toBe(-n.x);
      expect(back.y).toBe(-n.y);
      expect(back.z).toBe(-n.z);
    }
    // 正面：第一个三角形 (B0, B1, T1) 的几何法向与顶点法线同向
    const i0 = g.indices[0], i1 = g.indices[1], i2 = g.indices[2];
    expect([i0, i1, i2]).toEqual([0, 2, 3]);
    const a = vertexAt(g.vertices, i0), b = vertexAt(g.vertices, i1), c = vertexAt(g.vertices, i2);
    const e1 = Cartesian3.subtract(b, a, new Cartesian3());
    const e2 = Cartesian3.subtract(c, a, new Cartesian3());
    const faceN = Cartesian3.cross(e1, e2, new Cartesian3());
    expect(Cartesian3.dot(Cartesian3.normalize(faceN, faceN), normalAt(g.vertices, i0))).toBeGreaterThan(0.99);
    // 背面：对应三角形绕序反向
    const j0 = g.indices[g.indexCount / 2], j1 = g.indices[g.indexCount / 2 + 1], j2 = g.indices[g.indexCount / 2 + 2];
    expect([j0, j1, j2]).toEqual([i0 + half, i2 + half, i1 + half]);
  });

  it('前置条件：< 2 个位置 / 高度全缺 → 空缓冲；坏高度数组 → 抛错', () => {
    expect(WallGeometry.createGeometry({ positions: [at(0)], minimumHeights: 0, maximumHeights: 1 }).vertexCount).toBe(0);
    expect(WallGeometry.createGeometry({ positions: [] as Cartesian3[], minimumHeights: 0, maximumHeights: 1 }).indexCount).toBe(0);
    expect(WallGeometry.createGeometry({ positions }).vertexCount).toBe(0); // 没有高度范围
    expect(() => WallGeometry.createGeometry({ positions, maximumHeights: [1, 2] })).toThrow(/length \(2\) must match positions\.length \(4\)/);
    expect(() => WallGeometry.createGeometry({ positions, minimumHeights: [0, 0, Number.NaN, 0], maximumHeights: 1 })).toThrow(/finite/);
    expect(() => WallGeometry.createGeometry({ positions, maximumHeights: Number.POSITIVE_INFINITY })).toThrow(/finite/);
    expect(() => WallGeometry.createGeometry({ positions, maximumHeights: 'x' as unknown as number })).toThrow(/number or an array/);
  });

  it('后置条件：min > max 自动交换；逐位置数组高度；省略一侧取位置自身高度', () => {
    const swapped = WallGeometry.createGeometry({
      positions: [at(0, 0), at(0.01, 0)], minimumHeights: 200, maximumHeights: 100, doubleSided: false,
    });
    expectHeight(vertexAt(swapped.vertices, 0), 100);   // bottom = min
    expectHeight(vertexAt(swapped.vertices, 1), 200);   // top = max

    const perVertex = WallGeometry.createGeometry({
      positions: [at(0), at(0.01)],
      minimumHeights: [0, 50],
      maximumHeights: [1000, 1050],
      doubleSided: false,
    });
    expectHeight(vertexAt(perVertex.vertices, 0), 0);
    expectHeight(vertexAt(perVertex.vertices, 1), 1000);
    expectHeight(vertexAt(perVertex.vertices, 2), 50);
    expectHeight(vertexAt(perVertex.vertices, 3), 1050);

    // 只给 maximumHeights：底部取位置自身高度（此处位置在 30 m 高度）
    const lifted = WallGeometry.createGeometry({
      positions: [at(0, 30), at(0.01, 30)], maximumHeights: 300, doubleSided: false,
    });
    expectHeight(vertexAt(lifted.vertices, 0), 30);
    expectHeight(vertexAt(lifted.vertices, 1), 300);
  });

  it('后置条件：closed=true 闭合到首点（多一个重复顶点）；长边按 granularity 细分', () => {
    const closed = WallGeometry.createGeometry({
      positions: [at(0), at(0.01), at(0.02)], minimumHeights: 0, maximumHeights: 10, closed: true, doubleSided: false,
    });
    expect(closed.vertexCount).toBe(8); // 3 段 × 1 步 + 闭合重复点 = 4 个细分点 × 2
    const first = vertexAt(closed.vertices, 0);
    const last = vertexAt(closed.vertices, closed.vertexCount - 2);
    expect(Cartesian3.distance(first, last)).toBeLessThan(1e-6);

    const coarse = WallGeometry.createGeometry({
      positions: [at(0), at(7.75)], minimumHeights: 0, maximumHeights: 10, doubleSided: false,
    });
    expect(coarse.vertexCount).toBe(2 * 9); // 7.75° / 1° → ceil = 8 步 → 9 个细分点
    const fine = WallGeometry.createGeometry({
      positions: [at(0), at(7.75)], minimumHeights: 0, maximumHeights: 10, doubleSided: false,
      granularity: 0.5 * Math.PI / 180,
    });
    expect(fine.vertexCount).toBe(2 * 17); // 7.75° / 0.5° → ceil = 16 步 → 17 个细分点
  });
});

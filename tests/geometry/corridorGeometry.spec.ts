/**
 * corridorGeometry.spec.ts – W3 Entity 六图元（T6）：`CorridorGeometry`。
 *
 *   1. 状态：直线段顶点数 = 2N、索引 6(N−1)；每点左右各一顶点。
 *  2. 转移：左右边缘间距 = width / EARTH_SCALE（切平面内 ±width/2），中点回到中心线。
 *  3. 前置条件：< 2 个有效位置 / width ≤ 0 / 非有限 → 空缓冲；非有限 height → 抛错。
 *  4. 后置条件：height 给定时全部顶点落在该高度；斜接拐角外侧顶点距中心
 *      = (width/2)/cos(θ/2)（θ = 转向角）；重复连续位置被丢弃。
 *  5. 不变量：顶点法线 = 大地法线（单位长、朝外）；三角形从上方看 CCW
 *      （(R−L) × (R'−L) · up > 0）；左侧顶点在行进方向左边。
 *
 * 容差：顶点为 f32（≈ 0.4 m 量化），按相对误差 / 米级绝对容差断言。
 */
import { describe, expect, it } from 'vitest';
import { CorridorGeometry } from '../../src/geometry/CorridorGeometry';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';

const EARTH = 6378137.0;
const STRIDE = 8;
const at = (lonDeg: number, latDeg = 0, h = 0): Cartesian3 =>
  Cartesian3.fromDegreesNormalized(lonDeg, latDeg, h);
const vertexAt = (v: Float32Array, i: number): Cartesian3 =>
  new Cartesian3(v[i * STRIDE], v[i * STRIDE + 1], v[i * STRIDE + 2]);
const normalAt = (v: Float32Array, i: number): Cartesian3 =>
  new Cartesian3(v[i * STRIDE + 3], v[i * STRIDE + 4], v[i * STRIDE + 5]);
const geodeticHeightM = (p: Cartesian3): number =>
  Cartographic.fromCartesian(new Cartesian3(p.x * EARTH, p.y * EARTH, p.z * EARTH)).height * EARTH;

describe('CorridorGeometry.createGeometry', () => {
  it('状态：直线段顶点数 = 2N、索引 6(N−1)', () => {
    const g = CorridorGeometry.createGeometry({
      positions: [at(0), at(0.01), at(0.02)], width: 1000,
    });
    expect(g.vertexCount).toBe(6);
    expect(g.indexCount).toBe(12);
    expect(g.vertices).toHaveLength(6 * STRIDE);
    expect(Array.from(g.indices.slice(0, 6))).toEqual([0, 1, 3, 0, 3, 2]);
  });

  it('转移：左右边缘间距 = width / EARTH_SCALE，中点回到中心线（赤道向东行进）', () => {
    const width = 2000;
    const g = CorridorGeometry.createGeometry({
      positions: [at(0), at(0.01), at(0.02)], width,
    });
    for (let k = 0; k < 3; k++) {
      const left = vertexAt(g.vertices, k * 2);
      const right = vertexAt(g.vertices, k * 2 + 1);
      const separation = Cartesian3.distance(left, right);
      expect(separation / (width / EARTH)).toBeCloseTo(1, 3);
      const mid = Cartesian3.multiplyByScalar(Cartesian3.add(left, right, new Cartesian3()), 0.5, new Cartesian3());
      const input = at(k * 0.01);
      expect(Cartesian3.distance(mid, input)).toBeLessThan(2.0); // 米级（f32 量化）
      // 行进向东：左侧在北（z 更大）
      expect(left.z).toBeGreaterThan(right.z);
    }
  });

  it('不变量：顶点法线 = 大地法线；三角形从上方看 CCW', () => {
    const g = CorridorGeometry.createGeometry({
      positions: [at(0, 10), at(0.01, 10), at(0.02, 10)], width: 500,
    });
    for (let i = 0; i < g.vertexCount; i++) {
      const p = vertexAt(g.vertices, i);
      const n = normalAt(g.vertices, i);
      const up = Cartesian3.normalize(p, new Cartesian3());
      expect(Math.abs(Cartesian3.magnitude(n) - 1)).toBeLessThan(1e-6);
      // 纬度 10° 处大地法线与地心方向差 ~0.19°（cos ≈ 0.9999945）
      expect(Cartesian3.dot(n, up)).toBeGreaterThan(0.9999);
    }
    // 每个三角形的几何法向 · up > 0
    for (let t = 0; t < g.indexCount; t += 3) {
      const a = vertexAt(g.vertices, g.indices[t]);
      const b = vertexAt(g.vertices, g.indices[t + 1]);
      const c = vertexAt(g.vertices, g.indices[t + 2]);
      const e1 = Cartesian3.subtract(b, a, new Cartesian3());
      const e2 = Cartesian3.subtract(c, a, new Cartesian3());
      const faceN = Cartesian3.cross(e1, e2, new Cartesian3());
      expect(Cartesian3.dot(faceN, Cartesian3.normalize(a, new Cartesian3()))).toBeGreaterThan(0);
    }
  });

  it('后置条件：height 给定时全部顶点落在该高度；缺省取位置自身高度', () => {
    const flat = CorridorGeometry.createGeometry({
      positions: [at(0, 0, 0), at(0.01, 0, 0), at(0.01, 0.01, 0)], width: 300, height: 50,
    });
    for (let i = 0; i < flat.vertexCount; i++) {
      expect(Math.abs(geodeticHeightM(vertexAt(flat.vertices, i)) - 50)).toBeLessThan(1.0);
    }
    const own = CorridorGeometry.createGeometry({
      positions: [at(0, 0, 20), at(0.01, 0, 20)], width: 300,
    });
    for (let i = 0; i < own.vertexCount; i++) {
      expect(Math.abs(geodeticHeightM(vertexAt(own.vertices, i)) - 20)).toBeLessThan(1.0);
    }
  });

  it('后置条件：90° 拐角斜接 —— 外侧顶点到中心距离 = (width/2)/cos(45°)', () => {
    const width = 1000;
    const corner = at(0.01, 0);
    const g = CorridorGeometry.createGeometry({
      positions: [at(0, 0), corner, at(0.01, 0.01)], width,
    });
    // 细分点顺序：段 0 只发 k=0（L0,R0 = 顶点 0/1）；段 1（末段）发 k=0（拐角，顶点 2/3）与 k=1（终点，顶点 4/5）
    const left = vertexAt(g.vertices, 2);   // 拐角左侧 = 外侧（西北）
    const right = vertexAt(g.vertices, 3);  // 拐角右侧 = 内侧（东南）
    const miterDistance = (width / 2) / Math.cos(Math.PI / 4);
    expect(Cartesian3.distance(left, corner) / (miterDistance / EARTH)).toBeCloseTo(1, 2);
    // 内侧斜接点同样离中心 miter 距离（斜接对称），方向相反
    expect(Cartesian3.distance(right, corner) / (miterDistance / EARTH)).toBeCloseTo(1, 2);
    // 外侧点在拐角的北侧（左转的外侧），内侧点在南侧
    expect(left.z).toBeGreaterThan(corner.z);
    expect(right.z).toBeLessThan(corner.z);
    // 端点（无拐角）保持 width/2
    expect(Cartesian3.distance(vertexAt(g.vertices, 0), at(0, 0)) / (width / 2 / EARTH)).toBeCloseTo(1, 2);
  });

  it('前置条件：退化输入 → 空缓冲；非有限 height → 抛错；重复位置被丢弃', () => {
    expect(CorridorGeometry.createGeometry({ positions: [at(0)], width: 10 }).vertexCount).toBe(0);
    expect(CorridorGeometry.createGeometry({ positions: [at(0), at(0.01)], width: 0 }).vertexCount).toBe(0);
    expect(CorridorGeometry.createGeometry({ positions: [at(0), at(0.01)], width: -5 }).vertexCount).toBe(0);
    expect(CorridorGeometry.createGeometry({ positions: [at(0), at(0.01)], width: Number.NaN }).vertexCount).toBe(0);
    expect(() => CorridorGeometry.createGeometry({ positions: [at(0), at(0.01)], width: 10, height: Number.NaN })).toThrow(/finite/);
    // 全部重复 → 无有效段
    expect(CorridorGeometry.createGeometry({ positions: [at(0), at(0), at(0)], width: 10 }).vertexCount).toBe(0);
    // 中间重复位置被丢弃后仍是一条两点的走廊
    const dedup = CorridorGeometry.createGeometry({ positions: [at(0), at(0), at(0.01)], width: 10 });
    expect(dedup.vertexCount).toBe(4);
    expect(dedup.indexCount).toBe(6);
  });
});

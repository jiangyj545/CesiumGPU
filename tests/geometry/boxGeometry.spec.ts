/**
 * boxGeometry.spec.ts – W3 Entity 六图元（T6）：`BoxGeometry`（+ `EntityEllipsoidGeometry`）。
 *
 *   1. 状态：24 顶点（每面 4 个、平面法线）、36 索引（12 三角形）。
 *  2. 转移：尺寸（米）÷ EARTH_SCALE 烘进顶点 —— 三轴半长 = dimensions / 2 / EARTH_SCALE。
 *  3. 前置条件：缺尺寸 / 非有限 / ≤ 0 → 空缓冲。
 *  4. 后置条件：每个三角形几何法向与顶点法线同向（外向 CCW）；6 个面法线各出现 4 次。
 *  5. 不变量：盒关于原点对称（质心 ≈ 0）；法线单位长。
 */
import { describe, expect, it } from 'vitest';
import { BoxGeometry } from '../../src/geometry/BoxGeometry';
import { EntityEllipsoidGeometry } from '../../src/geometry/EntityEllipsoidGeometry';
import { Cartesian3 } from '../../src/math/Cartesian3';

const EARTH = 6378137.0;
const STRIDE = 8;
const vertexAt = (v: Float32Array, i: number): Cartesian3 =>
  new Cartesian3(v[i * STRIDE], v[i * STRIDE + 1], v[i * STRIDE + 2]);
const normalAt = (v: Float32Array, i: number): Cartesian3 =>
  new Cartesian3(v[i * STRIDE + 3], v[i * STRIDE + 4], v[i * STRIDE + 5]);

describe('BoxGeometry.createGeometry', () => {
  const dims = new Cartesian3(300, 200, 100);
  const g = BoxGeometry.createGeometry({ dimensions: dims });

  it('状态：24 顶点 / 36 索引 / 6 面 × 4 顶点，平面法线', () => {
    expect(g.vertexCount).toBe(24);
    expect(g.indexCount).toBe(36);
    expect(g.vertices).toHaveLength(24 * STRIDE);
    expect(g.indices).toHaveLength(36);
    for (let i = 0; i < 24; i += 4) {
      const n0 = normalAt(g.vertices, i);
      for (let j = 1; j < 4; j++) {
        const nj = normalAt(g.vertices, i + j);
        expect([nj.x, nj.y, nj.z]).toEqual([n0.x, n0.y, n0.z]);
      }
    }
  });

  it('转移：三轴半长 = dimensions / 2 / EARTH_SCALE（尺寸烘进顶点）', () => {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (let i = 0; i < 24; i++) {
      const p = vertexAt(g.vertices, i);
      minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
      minZ = Math.min(minZ, p.z); maxZ = Math.max(maxZ, p.z);
    }
    expect(maxX / (150 / EARTH)).toBeCloseTo(1, 6);
    expect(minX / (-150 / EARTH)).toBeCloseTo(1, 6);
    expect(maxY / (100 / EARTH)).toBeCloseTo(1, 6);
    expect(maxZ / (50 / EARTH)).toBeCloseTo(1, 6);
  });

  it('不变量 / 后置条件：关于原点对称；法线单位长；每个三角形 CCW 外向', () => {
    let cx = 0, cy = 0, cz = 0;
    for (let i = 0; i < 24; i++) {
      const p = vertexAt(g.vertices, i);
      cx += p.x; cy += p.y; cz += p.z;
      expect(Math.abs(Cartesian3.magnitude(normalAt(g.vertices, i)) - 1)).toBeLessThan(1e-6);
    }
    expect(Math.hypot(cx, cy, cz)).toBeLessThan(1e-12);

    const faceNormals = new Set<string>();
    for (let t = 0; t < 36; t += 3) {
      const ia = g.indices[t], ib = g.indices[t + 1], ic = g.indices[t + 2];
      const a = vertexAt(g.vertices, ia), b = vertexAt(g.vertices, ib), c = vertexAt(g.vertices, ic);
      const e1 = Cartesian3.subtract(b, a, new Cartesian3());
      const e2 = Cartesian3.subtract(c, a, new Cartesian3());
      const faceN = Cartesian3.normalize(Cartesian3.cross(e1, e2, new Cartesian3()), new Cartesian3());
      const n0 = normalAt(g.vertices, ia);
      expect(Cartesian3.dot(faceN, n0)).toBeGreaterThan(0.999);
      faceNormals.add(`${n0.x},${n0.y},${n0.z}`);
    }
    expect(faceNormals.size).toBe(6);
  });

  it('前置条件：缺尺寸 / 非有限 / ≤ 0 → 空缓冲', () => {
    expect(BoxGeometry.createGeometry({ dimensions: undefined as unknown as Cartesian3 }).vertexCount).toBe(0);
    expect(BoxGeometry.createGeometry({ dimensions: new Cartesian3(0, 1, 1) }).vertexCount).toBe(0);
    expect(BoxGeometry.createGeometry({ dimensions: new Cartesian3(1, -1, 1) }).vertexCount).toBe(0);
    expect(BoxGeometry.createGeometry({ dimensions: new Cartesian3(1, Number.NaN, 1) }).vertexCount).toBe(0);
  });
});

describe('EntityEllipsoidGeometry.createGeometry', () => {
  it('状态：UV 球细分 (stacks+1)×(slices+1) 顶点；索引 = stacks×slices×6', () => {
    const g = EntityEllipsoidGeometry.createGeometry({
      radii: new Cartesian3(100, 80, 60), stackPartitions: 8, slicePartitions: 12,
    });
    expect(g.vertexCount).toBe(9 * 13);
    expect(g.indexCount).toBe(8 * 12 * 6);
  });

  it('转移：三轴半长 = radii / EARTH_SCALE（非均匀半径烘进顶点）', () => {
    const g = EntityEllipsoidGeometry.createGeometry({ radii: new Cartesian3(1000, 500, 250) });
    let maxX = 0, maxY = 0, maxZ = 0;
    for (let i = 0; i < g.vertexCount; i++) {
      const p = vertexAt(g.vertices, i);
      maxX = Math.max(maxX, Math.abs(p.x));
      maxY = Math.max(maxY, Math.abs(p.y));
      maxZ = Math.max(maxZ, Math.abs(p.z));
      // 椭球方程 (x/a)² + (y/b)² + (z/c)² = 1
      const e = (p.x / (1000 / EARTH)) ** 2 + (p.y / (500 / EARTH)) ** 2 + (p.z / (250 / EARTH)) ** 2;
      expect(Math.abs(e - 1)).toBeLessThan(1e-4);
    }
    expect(maxX / (1000 / EARTH)).toBeCloseTo(1, 5);
    expect(maxY / (500 / EARTH)).toBeCloseTo(1, 5);
    expect(maxZ / (250 / EARTH)).toBeCloseTo(1, 5);
  });

  it('不变量：顶点法线单位长且指向外侧（· 位置方向 > 0）；退化半径 → 空缓冲', () => {
    const g = EntityEllipsoidGeometry.createGeometry({ radii: new Cartesian3(100, 100, 100) });
    for (let i = 0; i < g.vertexCount; i += 7) {
      const p = vertexAt(g.vertices, i);
      const n = normalAt(g.vertices, i);
      expect(Math.abs(Cartesian3.magnitude(n) - 1)).toBeLessThan(1e-5);
      expect(Cartesian3.dot(n, p)).toBeGreaterThan(0);
    }
    expect(EntityEllipsoidGeometry.createGeometry({ radii: new Cartesian3(0, 1, 1) }).vertexCount).toBe(0);
    expect(EntityEllipsoidGeometry.createGeometry({ radii: new Cartesian3(1, Number.NaN, 1) }).vertexCount).toBe(0);
  });

  it('不变量：非均匀椭球逐顶点法线 = 解析法线 (px/a², py/b², pz/c²) 归一化', () => {
    const radii = new Cartesian3(1000, 500, 250);
    const g = EntityEllipsoidGeometry.createGeometry({ radii });
    const a = radii.x / EARTH;
    const b = radii.y / EARTH;
    const c = radii.z / EARTH;
    let minDot = 1;
    for (let i = 0; i < g.vertexCount; i++) {
      const p = vertexAt(g.vertices, i);
      const n = normalAt(g.vertices, i);
      const nx = p.x / (a * a);
      const ny = p.y / (b * b);
      const nz = p.z / (c * c);
      const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
      const dot = (n.x * nx + n.y * ny + n.z * nz) / len;
      minDot = Math.min(minDot, dot);
    }
    expect(minDot).toBeGreaterThan(0.9999);
  });
});

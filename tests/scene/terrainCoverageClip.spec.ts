/**
 * 祖先回退重叠裁剪（2026-11-30）闸门测试：src/scene/terrainCoverageClip.ts。
 *
 * 背景：渲染集里没 mesh 的选中瓦片走「最近已缓存祖先」整块回退，粗祖先（z6：280 km、
 * 17×17 点的插值面）整块画在几百块细子孙下面，山谷处从细地形里穿出（14 页中键旋转
 * 实测：只删 22 块 z12 mesh 就有 10.5% 像素变化）。修法 = 几何构建时把粗块地表三角形
 * 减去更细渲染子瓦片矩形的并集。
 *
 * a. 无覆盖 → 原数组直通（positions 同一引用、indices 等值拷贝、裙边起点不变）；
 * b. 全覆盖 → 地表三角形全部消失、裙边三角形原样保留；
 * c. 半覆盖（右半矩形）→ 保留面积 = 左半、所有保留顶点 u ≤ 0.5（+ε）；
 * d. 两个矩形（左下象限 + 右半）→ 只剩左上象限，面积守恒；
 * e. 不相交的矩形 → 同 a（逐字节直通）；
 * f. terrainCoverageByTile：渲染集祖先链上每块被记入其子孙矩形与签名，无子孙的瓦片不出现。
 */
import { describe, expect, it } from 'vitest';
import {
  clipTerrainMeshForCoverage,
  clipSurfaceOutsideRects,
  terrainCoverageByTile,
} from '../../src/scene/terrainCoverageClip';
import type { TerrainTileBounds } from '../../src/terrain/TerrainLayer';

const A = 6378137;
const E2 = 1 - (6356752.3142 / A) ** 2;

/** 真 WGS84 正算（与引擎 ecefFromLonLatHeight 同式），模块内逆解应逐位还原经纬度。 */
function ecef(lon: number, lat: number, h = 100): [number, number, number] {
  const la = (lat * Math.PI) / 180;
  const lo = (lon * Math.PI) / 180;
  const n = 1 / Math.sqrt(1 - E2 * Math.sin(la) ** 2);
  const s = 1 + h / A;
  return [n * Math.cos(la) * Math.cos(lo) * s, n * Math.cos(la) * Math.sin(lo) * s, n * (1 - E2) * Math.sin(la) * s];
}

/**
 * 1°×1°（lon 0..1 / lat 0..1）的 3×3 格网 + 四边裙边副本（下压 400 m），与量化网格
 * 的「地表格点 + 裙边副本」同构。
 */
function gridMesh(): { positions: Float32Array; indices: Uint32Array; skirtVertexStart: number } {
  const pos: number[] = [];
  const idx: number[] = [];
  for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) pos.push(...ecef(i * 0.5, j * 0.5));
  for (let j = 0; j < 2; j++) {
    for (let i = 0; i < 2; i++) {
      const a = j * 3 + i;
      const b = a + 1;
      const c = a + 3;
      const d = c + 1;
      idx.push(a, b, d, a, d, c);
    }
  }
  const surfaceCount = 9;
  // 裙边：沿西边复制一列（下压），组成 2 个裙边三角形
  for (let j = 0; j < 3; j++) pos.push(...ecef(0, j * 0.5, -300));
  for (let j = 0; j < 2; j++) {
    const t0 = j * 3;
    const t1 = (j + 1) * 3;
    idx.push(t0, surfaceCount + j, t1, t1, surfaceCount + j, surfaceCount + j + 1);
  }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx), skirtVertexStart: surfaceCount };
}

function lonLatOf(positions: Float32Array, i: number): [number, number] {
  const x = positions[i * 3];
  const y = positions[i * 3 + 1];
  const z = positions[i * 3 + 2];
  return [(Math.atan2(y, x) * 180) / Math.PI, (Math.atan2(z / (1 - E2), Math.hypot(x, y)) * 180) / Math.PI];
}

/** 地表三角形（三下标都 < skirtVertexStart）的经纬度平面有向面积之和。 */
function surfaceArea(positions: Float32Array, indices: Uint32Array, skirtVertexStart: number): number {
  let area = 0;
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i];
    const b = indices[i + 1];
    const c = indices[i + 2];
    if (a >= skirtVertexStart || b >= skirtVertexStart || c >= skirtVertexStart) continue;
    const [u0, v0] = lonLatOf(positions, a);
    const [u1, v1] = lonLatOf(positions, b);
    const [u2, v2] = lonLatOf(positions, c);
    area += Math.abs((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)) / 2;
  }
  return area;
}

describe('terrainCoverageClip：祖先回退重叠裁剪', () => {
  it('a/e. 无覆盖或不相交 → 原数组直通', () => {
    const mesh = gridMesh();
    const none = clipTerrainMeshForCoverage(mesh.positions, mesh.indices, mesh.skirtVertexStart, null, undefined, 0);
    expect(none.positions).toBe(mesh.positions);
    expect(none.skirtVertexStart).toBe(mesh.skirtVertexStart);
    expect(none.invalid).toBeNull();
    expect(Array.from(none.indices)).toEqual(Array.from(mesh.indices));

    const far: TerrainTileBounds = { west: 5, east: 6, south: 5, north: 6 };
    const miss = clipTerrainMeshForCoverage(mesh.positions, mesh.indices, mesh.skirtVertexStart, null, [far], 0);
    expect(miss.positions).toBe(mesh.positions);
    expect(Array.from(miss.indices)).toEqual(Array.from(mesh.indices));
    expect(clipSurfaceOutsideRects(mesh.positions, mesh.indices, mesh.skirtVertexStart, [far], 0)).toBeNull();
  });

  it('b. 全覆盖 → 地表三角形全消失，裙边保留，不新增顶点', () => {
    const mesh = gridMesh();
    const full: TerrainTileBounds = { west: -1, east: 2, south: -1, north: 2 };
    const r = clipTerrainMeshForCoverage(mesh.positions, mesh.indices, mesh.skirtVertexStart, null, [full], 0);
    expect(r.positions.length).toBe(mesh.positions.length);
    expect(r.skirtVertexStart).toBe(mesh.skirtVertexStart);
    // 只剩裙边三角形（原 4 个裙边三角形 = 12 个下标）；量化网格的裙边三角形混合
    // 地表边缘顶点与裙边副本，这里断言「没有纯地表三角形、每个三角形都带裙边副本」
    expect(r.indices.length).toBe(12);
    for (let i = 0; i < r.indices.length; i += 3) {
      const tri = [r.indices[i], r.indices[i + 1], r.indices[i + 2]];
      expect(tri.some((v) => v >= r.skirtVertexStart), `三角形 ${tri.join(',')} 应是裙边`).toBe(true);
    }
  });

  it('c. 半覆盖 → 保留面积 = 左半，保留顶点全在矩形外（u ≤ 0.5+ε）', () => {
    const mesh = gridMesh();
    const rightHalf: TerrainTileBounds = { west: 0.5, east: 1, south: 0, north: 1 };
    const r = clipTerrainMeshForCoverage(mesh.positions, mesh.indices, mesh.skirtVertexStart, null, [rightHalf], 0);
    expect(r.positions.length).toBeGreaterThan(mesh.positions.length); // 裁剪线上的新顶点
    expect(r.skirtVertexStart).toBeGreaterThan(mesh.skirtVertexStart);
    const total = surfaceArea(mesh.positions, mesh.indices, mesh.skirtVertexStart);
    const kept = surfaceArea(r.positions, r.indices, r.skirtVertexStart);
    expect(kept).toBeCloseTo(total / 2, 6) // f32 位置 → 经纬度回算有 ~1e-8 相对误差;
    for (let i = 0; i < r.indices.length; i += 3) {
      const a = r.indices[i];
      const b = r.indices[i + 1];
      const c = r.indices[i + 2];
      if (a >= r.skirtVertexStart || b >= r.skirtVertexStart || c >= r.skirtVertexStart) continue;
      for (const v of [a, b, c]) {
        const [lon] = lonLatOf(r.positions, v);
        expect(lon, `顶点 ${v} lon=${lon}`).toBeLessThanOrEqual(0.5 + 1e-7); // f32 位置回算 ~1e-8°
      }
    }
    // 裙边三角形（混合地表边缘顶点 + 裙边副本）原样保留 4 个；副本下标整体后移
    // addedVertexCount，位置仍是原裙边顶点（西边下压 400 m）
    const added = r.skirtVertexStart - mesh.skirtVertexStart;
    let skirtTris = 0;
    for (let i = 0; i < r.indices.length; i += 3) {
      const tri = [r.indices[i], r.indices[i + 1], r.indices[i + 2]];
      const copies = tri.filter((v) => v >= r.skirtVertexStart);
      if (copies.length === 0) continue;
      skirtTris++;
      for (const v of copies) {
        expect(v - added >= mesh.skirtVertexStart && v - added < 12, `副本下标 ${v}`).toBe(true);
      }
    }
    expect(skirtTris).toBe(4);
    const [, , z0] = [r.positions[(mesh.skirtVertexStart + added) * 3], r.positions[(mesh.skirtVertexStart + added) * 3 + 1], r.positions[(mesh.skirtVertexStart + added) * 3 + 2]];
    expect(z0).toBeCloseTo(mesh.positions[mesh.skirtVertexStart * 3 + 2], 5);
  });

  it('d. 两个矩形（左下象限 + 右半）→ 只剩左上象限', () => {
    const mesh = gridMesh();
    const rects: TerrainTileBounds[] = [
      { west: 0.5, east: 1, south: 0, north: 1 },
      { west: 0, east: 0.5, south: 0, north: 0.5 },
    ];
    const r = clipTerrainMeshForCoverage(mesh.positions, mesh.indices, mesh.skirtVertexStart, null, rects, 0);
    const total = surfaceArea(mesh.positions, mesh.indices, mesh.skirtVertexStart);
    const kept = surfaceArea(r.positions, r.indices, r.skirtVertexStart);
    expect(kept).toBeCloseTo(total / 4, 6);
    for (let i = 0; i < r.indices.length; i += 3) {
      const a = r.indices[i];
      const b = r.indices[i + 1];
      const c = r.indices[i + 2];
      if (a >= r.skirtVertexStart || b >= r.skirtVertexStart || c >= r.skirtVertexStart) continue;
      for (const v of [a, b, c]) {
        const [lon, lat] = lonLatOf(r.positions, v);
        expect(lon).toBeLessThanOrEqual(0.5 + 1e-7);
        expect(lat).toBeGreaterThanOrEqual(0.5 - 1e-7);
      }
    }
  });

  it('f. terrainCoverageByTile：祖先链上每块记入其渲染子孙的矩形与签名', () => {
    // geographic 链：12/6620/2750 → 11/3310/1375 → 10/1655/687 → … → 6/103/42
    const tiles = [
      { z: 6, x: 103, y: 42 },
      { z: 11, x: 3310, y: 1375 },
      { z: 12, x: 6620, y: 2750 },
      { z: 12, x: 6621, y: 2750 },
      { z: 12, x: 6620, y: 2751 }, // 父 = 11/3310/1375，祖父 = 10/1655/687（未渲染）
    ];
    const cov = terrainCoverageByTile(tiles as never[], 'geographic');
    expect(cov.size).toBe(2);
    const root = cov.get('6/103/42')!;
    expect(root.rects.length).toBe(4); // 11/3310/1375 + 三块 z12 都上溯到 6/103/42
    expect(root.signature).toBe('11/3310/1375|12/6620/2750|12/6620/2751|12/6621/2750'.split('|').sort().join('|'));
    const mid = cov.get('11/3310/1375')!;
    expect(mid.rects.length).toBe(3);
    expect(mid.signature).toBe('12/6620/2750|12/6620/2751|12/6621/2750'.split('|').sort().join('|'));
    // 子孙矩形就是 geographic 边界（z12：8192 列 / 4096 行，y 自南极起算）
    expect(mid.rects[0].west).toBeCloseTo(-180 + (6620 / 8192) * 360, 9);
    expect(mid.rects[0].north).toBeCloseTo(-90 + (2751 / 4096) * 180, 9);
    // 没有渲染子孙的瓦片不出现
    expect(cov.has('12/6620/2750')).toBe(false);
  });
});

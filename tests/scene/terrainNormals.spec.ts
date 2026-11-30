import { describe, expect, it } from 'vitest';
import { accumulateSurfaceNormals, Globe } from '../../src/scene/Globe';
import { ecefFromLonLatHeight, geographicTileBounds } from '../../src/terrain/TerrainProvider';

import type { Context } from '../../src/renderer/Context';
import type { TerrainMeshData } from '../../src/terrain/TerrainProvider';

/**
 * 地形法线累积跳过裙边三角形（14 页 7777 瓦片边界暗带修复）。
 *
 * 大白话：7777 量化网格四周挂着防露缝的竖直「裙边」墙（深 max(400, hMax−hMin)），
 * 旧实现把墙的三角形也拿去累积顶点法线——墙面积大十几倍且朝向水平，把瓦片边缘
 * 一排顶点的法线拉成水平，地表光照一开每条瓦片边界就是一条暗带。修法 = 法线只按
 * 地表三角形累积（accumulateSurfaceNormals 跳过含裙边顶点的三角形）；裙边副本顶点
 * 累积为 0，由几何构建的「零长度 → 径向」回退兜底（法线 = 归一化位置）。
 */

/** 顶点间距（归一化单位）：7777 z12 瓦片 65 点网格实测中位 131 米。 */
const SPACING = 131 / 6378137;

/** 倾角（度）：向量 n 相对参照 p 的夹角。 */
function tiltDeg(
  nx: number, ny: number, nz: number,
  px: number, py: number, pz: number
): number {
  const dot = nx * px + ny * py + nz * pz;
  const cos = dot / (Math.hypot(nx, ny, nz) * Math.hypot(px, py, pz));
  return Math.acos(Math.min(1, Math.max(-1, cos))) * 180 / Math.PI;
}

/**
 * 合成带裙边网格（局部平面近似，径向 = +Y）：主网格 rows×cols 顶点（y=1 平面，
 * 行 0 = z=0），每个边缘主顶点一个副本（径向下压 depthMetres 米），裙边 quad 绕序模仿
 * QuantizedMeshDecoder.emitSkirtQuad（(a, sa, b) + (b, sa, sb)）。主网格三角形
 * 绕序使面法线 = +Y（照抄 flatMesh 的 (r0, r1, r0+1) 绕序）。
 */
function skirtedGridMesh(
  rows: number, cols: number, depthMetres: number
): { positions: Float32Array; indices: Uint32Array; skirtStart: number } {
  const mainCount = rows * cols;
  const edgeMain = [] as number[];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const isEdge = r === 0 || r === rows - 1 || c === 0 || c === cols - 1;
      if (isEdge) edgeMain.push(r * cols + c);
    }
  }
  const skirtStart = mainCount;
  const n = mainCount + edgeMain.length;
  const positions = new Float32Array(n * 3);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i = (r * cols + c) * 3;
      // 主网格放在 y = 1 平面（径向距离 1 = 地球半径）：「径向下压」= 按到原点的距离
      // 缩放。比例照真实瓦片：顶点间距 131 米、裙深 1000 米对 6378 公里半径——过原点
      // 的平面（y = 0）缩放后不动、裙边副本不会下沉；depth ≥ 半径则副本被缩到原点
      // 另一侧，墙就歪了。
      positions[i]     = (c / (cols - 1)) * SPACING;
      positions[i + 1] = 1;
      positions[i + 2] = (r / (rows - 1)) * SPACING;
    }
  }
  const copy = new Map<number, number>(edgeMain.map((v, k) => [v, skirtStart + k]));
  const tris: number[] = [];
  for (let r = 0; r + 1 < rows; r++) {
    for (let c = 0; c + 1 < cols; c++) {
      const r0 = r * cols, r1 = (r + 1) * cols;
      tris.push(r0 + c, r1 + c, r0 + c + 1);
      tris.push(r0 + c + 1, r1 + c, r1 + c + 1);
    }
  }
  // 每条边按另一坐标排序后相邻边缘顶点连 quad（解码器同序）。
  const byCol = [...edgeMain].sort((a, b) => (a % cols) - (b % cols));
  const byRow = [...edgeMain].sort((a, b) => Math.floor(a / cols) - Math.floor(b / cols));
  const south = byCol.filter((v) => Math.floor(v / cols) === 0);
  const north = byCol.filter((v) => Math.floor(v / cols) === rows - 1);
  const west = byRow.filter((v) => v % cols === 0);
  const east = byRow.filter((v) => v % cols === cols - 1);
  const emit = (a: number, b: number): void => {
    const sa = copy.get(a) as number;
    const sb = copy.get(b) as number;
    tris.push(a, sa, b);
    tris.push(b, sa, sb);
  };
  for (let k = 0; k + 1 < south.length; k++) emit(south[k], south[k + 1]);
  for (let k = 0; k + 1 < north.length; k++) emit(north[k], north[k + 1]);
  for (let k = 0; k + 1 < west.length; k++) emit(west[k], west[k + 1]);
  for (let k = 0; k + 1 < east.length; k++) emit(east[k], east[k + 1]);
  const indices = Uint32Array.from(tris);
  // 副本位置 = 对应边缘主顶点位置径向下压 depth（解码器同法：位置 × (1 − depth/R)）。
  for (let k = 0; k < edgeMain.length; k++) {
    const v = edgeMain[k];
    const s = skirtStart + k;
    const k2 = 1 - depthMetres / 6378137;
    positions[s*3]   = positions[v*3]   * k2;
    positions[s*3+1] = positions[v*3+1] * k2;
    positions[s*3+2] = positions[v*3+2] * k2;
  }
  return { positions, indices, skirtStart };
}

describe('地形法线累积跳过裙边三角形', () => {
  it('A1 2×2 四角 + 4 副本（skirtStart = 4）：不跳过时角顶点被裙边拉水平（> 60°），跳过后恢复（< 25°）', () => {
    const depth = 1000;
    const m = skirtedGridMesh(2, 2, depth);
    const nSkip = new Float32Array(m.positions.length / 3 * 3);
    const nAll = new Float32Array(m.positions.length / 3 * 3);
    accumulateSurfaceNormals(m.positions, m.indices, m.skirtStart, nSkip);
    accumulateSurfaceNormals(m.positions, m.indices, undefined, nAll);
    // 跳过裙边：4 个角主顶点法线 ≈ 径向（+Y），倾角 < 25°
    for (let v = 0; v < 4; v++) {
      expect(tiltDeg(nSkip[v*3], nSkip[v*3+1], nSkip[v*3+2], 0, 1, 0)).toBeLessThan(25);
    }
    // 不跳过（skirtStart = undefined）：裙边贡献主导 → 角顶点法线几乎水平（倾角 > 60°）——证明裙边确实会污染法线
    for (let v = 0; v < 4; v++) {
      expect(tiltDeg(nAll[v*3], nAll[v*3+1], nAll[v*3+2], 0, 1, 0)).toBeGreaterThan(60);
    }
    // 裙边副本顶点累积为 0（纯函数只累积不归一化；归一化与径向回退由调用方做）
    expect([...nSkip.slice(12)]).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  });

  it('A2 3×3 主网格 + 12 副本（skirtStart = 9）：边缘 < 25°、不跳过 > 60°、内部顶点两种情况夹角 0°', () => {
    const depth = 1000;
    const m = skirtedGridMesh(3, 3, depth);
    const nSkip = new Float32Array(m.positions.length / 3 * 3);
    const nAll = new Float32Array(m.positions.length / 3 * 3);
    accumulateSurfaceNormals(m.positions, m.indices, m.skirtStart, nSkip);
    accumulateSurfaceNormals(m.positions, m.indices, undefined, nAll);
    // 8 个边缘主顶点：跳过裙边 → 径向（< 25°）；不跳过 → 被裙边拉水平（> 60°）
    for (const v of [0, 1, 2, 3, 5, 6, 7, 8]) {
      expect(tiltDeg(nSkip[v*3], nSkip[v*3+1], nSkip[v*3+2], 0, 1, 0)).toBeLessThan(25);
      expect(tiltDeg(nAll[v*3], nAll[v*3+1], nAll[v*3+2], 0, 1, 0)).toBeGreaterThan(60);
    }
    // 内部顶点（中心 4）不被任何裙边三角形引用：两种情况累积逐位相同 → 夹角 0°
    expect([...nSkip.slice(12, 15)]).toEqual([...nAll.slice(12, 15)]);
    expect(tiltDeg(nSkip[12], nSkip[13], nSkip[14], 0, 1, 0)).toBe(0);
  });

  it('B skirtStart = undefined（LERC / Terrarium 无裙边网格）：与旧逐三角形累加逐位相同', () => {
    // 规则网格 5×5 顶点（4×4 单元），无裙边副本、无裙边三角形——LERC 形态。
    const rows = 5, cols = 5;
    const positions = new Float32Array(rows * cols * 3);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = (r * cols + c) * 3;
        positions[i]     = c / (cols - 1);
        positions[i + 1] = 0;
        positions[i + 2] = r / (rows - 1);
      }
    }
    const tris: number[] = [];
    for (let r = 0; r + 1 < rows; r++) {
      for (let c = 0; c + 1 < cols; c++) {
        const r0 = r * cols, r1 = (r + 1) * cols;
        tris.push(r0 + c, r1 + c, r0 + c + 1);
        tris.push(r0 + c + 1, r1 + c, r1 + c + 1);
      }
    }
    const indices = Uint32Array.from(tris);
    // 旧累积循环（Globe.ts 改动前的写法，逐字保留）
    const legacy = (normals: Float32Array): void => {
      for (let i = 0; i < indices.length; i += 3) {
        const a = indices[i] * 3;
        const b = indices[i + 1] * 3;
        const c = indices[i + 2] * 3;
        const e0x = positions[b]     - positions[a];
        const e0y = positions[b + 1] - positions[a + 1];
        const e0z = positions[b + 2] - positions[a + 2];
        const e1x = positions[c]     - positions[a];
        const e1y = positions[c + 1] - positions[a + 1];
        const e1z = positions[c + 2] - positions[a + 2];
        const nx = e0y * e1z - e0z * e1y;
        const ny = e0z * e1x - e0x * e1z;
        const nz = e0x * e1y - e0y * e1x;
        normals[a] += nx; normals[a + 1] += ny; normals[a + 2] += nz;
        normals[b] += nx; normals[b + 1] += ny; normals[b + 2] += nz;
        normals[c] += nx; normals[c + 1] += ny; normals[c + 2] += nz;
      }
    };
    const n1 = new Float32Array(rows * cols * 3);
    const n2 = new Float32Array(rows * cols * 3);
    accumulateSurfaceNormals(positions, indices, undefined, n1);
    legacy(n2);
    expect([...n1]).toEqual([...n2]);
  });

  it('C Globe 几何构建（整块路径）：裙边副本顶点法线 = 径向（零累积 → 回退），边缘主顶点 < 25°', () => {
    // 最小桩：_getTerrainGeometry 只读 provider.tilingScheme；context 构造时不使用。
    const globe = new Globe({} as unknown as Context);
    (globe as unknown as { _terrainLayer: unknown })._terrainLayer = {
      provider: { tilingScheme: 'geographic' },
    };
    const tile = { z: 12, x: 6608, y: 2755, ancestorLevels: 0, stitchedPositions: null, stitchSignature: '-' };
    const mesh = ecefSkirtedMesh(12, 6608, 2755);
    const geo = (globe as unknown as {
      _getTerrainGeometry(tile: unknown, mesh: unknown, uvRect: undefined, textureLevels: null): { vertices: Float32Array; indices: Uint32Array };
    })._getTerrainGeometry(tile, mesh, undefined, null);
    // 交错顶点 [pos(3), normal(3), uv(2)]：主网格 9 顶点 + 8 个边缘副本 = 17 顶点
    expect(geo.vertices.length).toBe(17 * 8);
    // 裙边副本顶点（下标 9..16）法线 = 归一化位置（径向回退，逐分量近似）
    for (let s = 9; s < 17; s++) {
      const px = mesh.positions[s*3], py = mesh.positions[s*3+1], pz = mesh.positions[s*3+2];
      const len = Math.hypot(px, py, pz);
      expect(geo.vertices[s*8+3]).toBeCloseTo(px / len, 5);
      expect(geo.vertices[s*8+4]).toBeCloseTo(py / len, 5);
      expect(geo.vertices[s*8+5]).toBeCloseTo(pz / len, 5);
    }
    // 边缘主顶点（除中心 4）法线相对径向倾角 < 25°
    for (const v of [0, 1, 2, 3, 5, 6, 7, 8]) {
      const px = mesh.positions[v*3], py = mesh.positions[v*3+1], pz = mesh.positions[v*3+2];
      expect(tiltDeg(geo.vertices[v*8+3], geo.vertices[v*8+4], geo.vertices[v*8+5], px, py, pz)).toBeLessThan(25);
    }
  });
});

/** ECEF 带裙边网格：z12 瓦片矩形 3×3 主网格 + 每个边缘主顶点一个副本（径向下压 1000 m），skirtVertexStart = 9。 */
function ecefSkirtedMesh(z: number, x: number, y: number): TerrainMeshData {
  const b = geographicTileBounds(z, x, y);
  const edgeMain = [0, 1, 2, 3, 5, 6, 7, 8];
  const n = 9 + edgeMain.length;
  const positions = new Float32Array(n * 3);
  const tmp: [number, number, number] = [0, 0, 0];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const lon = b.west + (c / 2) * (b.east - b.west);
      const lat = b.south + (r / 2) * (b.north - b.south);
      ecefFromLonLatHeight(lon, lat, 0, tmp);
      const i = (r * 3 + c) * 3;
      positions[i]     = tmp[0];
      positions[i + 1] = tmp[1];
      positions[i + 2] = tmp[2];
    }
  }
  // 副本 = 边缘主顶点位置 × (1 − 1000/R)（解码器同法径向下压）
  const S = 1 - 1000 / 6378137;
  for (let k = 0; k < edgeMain.length; k++) {
    const v = edgeMain[k];
    const s = 9 + k;
    positions[s*3]   = positions[v*3]   * S;
    positions[s*3+1] = positions[v*3+1] * S;
    positions[s*3+2] = positions[v*3+2] * S;
  }
  // 主网格 8 三角形（朝外绕序）+ 每边 2 个 quad = 16 裙边三角形
  const tris: number[] = [];
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < 2; c++) {
      const r0 = r * 3, r1 = (r + 1) * 3;
      // ECEF 里「北 × 东 = −天顶」：(A, 北, 东) 绕序的面法线朝内；真实解码器网格朝外，
      // 这里用 (A, 东, 北)。
      tris.push(r0 + c, r0 + c + 1, r1 + c);
      tris.push(r0 + c + 1, r1 + c + 1, r1 + c);
    }
  }
  const copy = new Map<number, number>(edgeMain.map((v, k) => [v, 9 + k]));
  const emit = (a: number, b: number): void => {
    const sa = copy.get(a) as number;
    const sb = copy.get(b) as number;
    tris.push(a, sa, b);
    tris.push(b, sa, sb);
  };
  emit(0, 1); emit(1, 2); emit(6, 7); emit(7, 8);
  emit(0, 3); emit(3, 6); emit(2, 5); emit(5, 8);
  return {
    positions,
    indices: Uint32Array.from(tris),
    minHeight: 0,
    maxHeight: 1000,
    center: [0, 0, 0],
    skirtVertexStart: 9,
  };
}

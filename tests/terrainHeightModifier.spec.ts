import { describe, it, expect, vi } from 'vitest';
import { Camera } from '../src/scene/Camera';
import { TerrainLayer } from '../src/terrain/TerrainLayer';
import {
  geographicTileBounds,
  ecefFromLonLatHeight,
  webmercatorTileBounds,
  type TerrainProvider,
  type TerrainMeshData,
} from '../src/terrain/TerrainProvider';
import {
  createModificationHeightModifier,
  collectModifierBounds,
  composeHeightModifiers,
  createExaggerationModifier,
  type TerrainHeightRegion,
} from '../src/terrain/TerrainHeightModifier';
import {
  SyntheticTerrainProvider,
  buildSyntheticTile,
  syntheticMountainDem,
  syntheticValleyDem,
  syntheticPlateauDem,
} from '../src/terrain/SyntheticTerrainProvider';
import { TerrainFlattenManager } from '../src/analysis/TerrainModification';

/**
 * TerrainLayer 高度修改器（setHeightModifier / refreshHeightModifier）单测。
 *
 * 约定同 tests/terrain/stitching.spec.ts：按键返回预置合成网格的桩 provider
 * （geographic 切片）+ 规则网格 mesh（可选裙边，布局同 quantized-mesh 解码器），
 * 用 ensureRegion 定点装载瓦片、Camera.setView + layer.update 驱动渲染集与缝合。
 * 全程 CPU，不需要 WebGPU device。
 */

/** WGS84 polar / equatorial ratio（与引擎约定一致）。 */
const POLAR_RATIO = 6356752.3142 / 6378137.0;
/** WGS84 semi-major axis（metres）。 */
const SEMI_MAJOR = 6378137.0;
const E2 = 1 - POLAR_RATIO * POLAR_RATIO;

type Tile = { z: number; x: number; y: number };

/** 按键返回预置合成网格的桩 provider（同 stitching.spec.ts 的 ScriptedProvider）。 */
class ScriptedProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = 14;
  readonly tilingScheme = 'geographic' as const;
  readonly meshes = new Map<string, TerrainMeshData>();

  async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
    return this.meshes.get(`${z}/${x}/${y}`) ?? null;
  }

  getTileDataAvailable(z: number, x: number, y: number): boolean {
    return this.meshes.has(`${z}/${x}/${y}`);
  }

  destroy(): void { /* nothing */ }
}

/** 裙边副本下标表：贴边地表顶点 v 的副本绝对下标（-1 = 不贴边），与解码器同序（按地表下标升序）。 */
function buildSkirtOf(n: number): Int32Array {
  const rimCount = n * n;
  const skirtOf = new Int32Array(rimCount).fill(-1);
  let edgeCount = 0;
  for (let iy = 0; iy < n; iy++) {
    for (let ix = 0; ix < n; ix++) {
      if (iy === 0 || iy === n - 1 || ix === 0 || ix === n - 1) {
        skirtOf[iy * n + ix] = rimCount + edgeCount++;
      }
    }
  }
  return skirtOf;
}

/**
 * n×n 规则网格 mesh（0 行 = 南边），可选裙边：贴边顶点各配一个沿径向下压
 * max(400, 极差) 米的副本，裙边三角形布局同 QuantizedMeshDecoder。
 */
function gridMesh(
  z: number,
  x: number,
  y: number,
  heightFn: (lon: number, lat: number) => number,
  n: number,
  withSkirt = false
): TerrainMeshData {
  const b = geographicTileBounds(z, x, y);
  const rimCount = n * n;
  const skirtOf = buildSkirtOf(n);
  let edgeCount = 0;
  for (let v = 0; v < rimCount; v++) if (skirtOf[v] >= 0) edgeCount++;
  const total = rimCount + (withSkirt ? edgeCount : 0);
  const positions = new Float32Array(total * 3);
  const tmp: [number, number, number] = [0, 0, 0];
  let minH = Infinity;
  let maxH = -Infinity;
  for (let iy = 0; iy < n; iy++) {
    for (let ix = 0; ix < n; ix++) {
      const lon = b.west + (ix / (n - 1)) * (b.east - b.west);
      const lat = b.south + (iy / (n - 1)) * (b.north - b.south);
      const h = heightFn(lon, lat);
      ecefFromLonLatHeight(lon, lat, h, tmp);
      const i = iy * n + ix;
      positions[i * 3] = tmp[0];
      positions[i * 3 + 1] = tmp[1];
      positions[i * 3 + 2] = tmp[2];
      minH = Math.min(minH, h);
      maxH = Math.max(maxH, h);
    }
  }
  if (withSkirt) {
    const scale = 1 - Math.max(400, maxH - minH) / SEMI_MAJOR;
    for (let v = 0; v < rimCount; v++) {
      const s = skirtOf[v];
      if (s < 0) continue;
      for (let k = 0; k < 3; k++) positions[s * 3 + k] = positions[v * 3 + k] * scale;
    }
  }
  const idx: number[] = [];
  for (let iy = 0; iy < n - 1; iy++) {
    for (let ix = 0; ix < n - 1; ix++) {
      const r0 = iy * n;
      const r1 = r0 + n;
      idx.push(r0 + ix, r1 + ix, r0 + ix + 1, r0 + ix + 1, r1 + ix, r1 + ix + 1);
    }
  }
  if (withSkirt) {
    const emit = (a: number, b: number): void => {
      idx.push(a, skirtOf[a], b, b, skirtOf[a], skirtOf[b]);
    };
    for (let iy = n - 1; iy >= 1; iy--) {
      emit(iy * n, (iy - 1) * n);                       // west
      emit(iy * n + n - 1, (iy - 1) * n + n - 1);       // east
    }
    const south = (n - 1) * n;
    for (let ix = 0; ix + 1 < n; ix++) {
      emit(south + ix, south + ix + 1);                 // south
      emit(ix, ix + 1);                                 // north
    }
  }
  return {
    positions,
    indices: new Uint32Array(idx),
    minHeight: minH,
    maxHeight: maxH,
    center: [0, 0, 0],
    skirtVertexStart: withSkirt ? rimCount : undefined,
  };
}

/** 从归一化 ECEF 位置反推高度（米）——真椭球约定，同 stitching.spec.ts。 */
function heightOf(positions: Float32Array, vertex: number): number {
  const i = vertex * 3;
  const x = positions[i];
  const y = positions[i + 1];
  const z = positions[i + 2];
  const lat = Math.atan2(z / (1 - E2), Math.hypot(x, y));
  const n = 1 / Math.sqrt(1 - E2 * Math.sin(lat) * Math.sin(lat));
  return (Math.hypot(x, y, z / (1 - E2)) / n - 1) * SEMI_MAJOR;
}

/** 两个 TypedArray 逐字节相同。 */
function bytesEqual(a: ArrayBufferView, b: ArrayBufferView): boolean {
  const ua = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  const ub = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
  if (ua.length !== ub.length) return false;
  for (let i = 0; i < ua.length; i++) if (ua[i] !== ub[i]) return false;
  return true;
}

/** 缝合位置缓冲的逐字节指纹（null → '-'），供 toBe 比较。 */
function stitchBytes(positions: Float32Array | null): string {
  if (positions === null) return '-';
  return Array.from(new Uint8Array(positions.buffer, positions.byteOffset, positions.byteLength)).map(v => v.toString(16)).join('');
}

function key(t: Tile): string {
  return `${t.z}/${t.x}/${t.y}`;
}

/** 把若干瓦片定点装进 LRU（bounds 向内收缩一点，保证只命中这一块）。 */
async function loadTiles(layer: TerrainLayer, tiles: readonly Tile[]): Promise<void> {
  for (const t of tiles) {
    const b = geographicTileBounds(t.z, t.x, t.y);
    const padLon = (b.east - b.west) * 1e-6;
    const padLat = (b.north - b.south) * 1e-6;
    await layer.ensureRegion(
      { west: b.west + padLon, south: b.south + padLat, east: b.east - padLon, north: b.north - padLat },
      t.z
    );
  }
}

/** 让已 resolve 的请求回调跑完。 */
function flush(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/** 网格节点 (ix, iy) 的经纬度（0 行 = 南边，同 gridMesh）。 */
function nodeLonLat(t: Tile, n: number, ix: number, iy: number): [number, number] {
  const b = geographicTileBounds(t.z, t.x, t.y);
  return [
    b.west + (ix / (n - 1)) * (b.east - b.west),
    b.south + (iy / (n - 1)) * (b.north - b.south),
  ];
}

function rectPolygon(west: number, south: number, east: number, north: number): [number, number][] {
  return [[west, south], [east, south], [east, north], [west, north]];
}

// ── 场景 ─────────────────────────────────────────────────────────────────────

/** 主测试瓦片：z12，17×17 网格。 */
const T: Tile = { z: 12, x: 5202, y: 2048 };
const TN = 17;
const TB = geographicTileBounds(T.z, T.x, T.y);
const SPAN_LON = TB.east - TB.west;
const SPAN_LAT = TB.north - TB.south;

/** 缓起伏地形：随经纬度线性倾斜 + 正弦起伏（任何点都有确定的非恒定高程）。 */
const terrain = (lon: number, lat: number): number =>
  600 + 900 * (lon - TB.west) + 700 * (lat - TB.south) + 120 * Math.sin(lon * 900) * Math.cos(lat * 700);

/** 压平区：瓦片内部的一个矩形（离四边各 ≥ 4 个格距，边界上没有格点）。 */
const PAD = {
  west: TB.west + 0.3 * SPAN_LON,
  east: TB.west + 0.6 * SPAN_LON,
  south: TB.south + 0.2 * SPAN_LAT,
  north: TB.south + 0.7 * SPAN_LAT,
};
const PAD_POLYGON = rectPolygon(PAD.west, PAD.south, PAD.east, PAD.north);
const TARGET = 1234;

/**
 * 相对压平区边的分类，余量按格距计（0 行 = 南边）。顶点级断言用 0.2 格即可；
 * 采样点要落在「四个节点都在区内」的格子里才有精确的目标高程（线性插值在贴着
 * 多边形边的一圈格子内过渡），余量须 ≥ 1 格。
 */
function padClass(lon: number, lat: number, marginCells = 0.2): 'in' | 'out' | 'edge' {
  const mLon = marginCells * SPAN_LON / (TN - 1);
  const mLat = marginCells * SPAN_LAT / (TN - 1);
  if (lon > PAD.west + mLon && lon < PAD.east - mLon && lat > PAD.south + mLat && lat < PAD.north - mLat) return 'in';
  if (lon < PAD.west - mLon || lon > PAD.east + mLon || lat < PAD.south - mLat || lat > PAD.north + mLat) return 'out';
  return 'edge';
}

function providerWith(tiles: readonly Tile[], n = TN, withSkirt = false): ScriptedProvider {
  const provider = new ScriptedProvider();
  for (const t of tiles) provider.meshes.set(key(t), gridMesh(t.z, t.x, t.y, terrain, n, withSkirt));
  return provider;
}

/** 一块瓦片全部顶点上的采样值（Float64，逐位比较用）：37×37 等分点。 */
function sampleGrid(layer: TerrainLayer, bounds: { west: number; south: number; east: number; north: number }): Float64Array {
  const out = new Float64Array(37 * 37);
  for (let iy = 0; iy < 37; iy++) {
    for (let ix = 0; ix < 37; ix++) {
      const lon = bounds.west + (bounds.east - bounds.west) * (ix / 36);
      const lat = bounds.south + (bounds.north - bounds.south) * (iy / 36);
      out[iy * 37 + ix] = layer.sampleHeight(lon, lat);
    }
  }
  return out;
}

// ── 粗细相邻（LOD 混合）缝合场景：同 tests/terrain/stitching.spec.ts ──────────
// COARSE 的东邻 EAST_SIB 的西南子瓦片 = FINE；FINE 的西边与 COARSE 的东边共享边界。
const ST = {
  COARSE: { z: 11, x: 2600, y: 1024 },
  EAST_SIB: { z: 11, x: 2601, y: 1024 },
  FINE: { z: 12, x: 5202, y: 2048 },
};
const hCoarse = (lon: number, lat: number): number => 1000 + 500 * Math.sin(3 * lon) * Math.cos(2 * lat);
const hFine = (lon: number, lat: number): number => hCoarse(lon, lat) + 400;

function stitchProvider(): ScriptedProvider {
  const provider = new ScriptedProvider();
  provider.meshes.set(key(ST.COARSE), gridMesh(ST.COARSE.z, ST.COARSE.x, ST.COARSE.y, hCoarse, 17, true));
  provider.meshes.set(key(ST.EAST_SIB), gridMesh(ST.EAST_SIB.z, ST.EAST_SIB.x, ST.EAST_SIB.y, hCoarse, 17, true));
  provider.meshes.set(key(ST.FINE), gridMesh(ST.FINE.z, ST.FINE.x, ST.FINE.y, hFine, 9, true));
  return provider;
}

function findFine(layer: TerrainLayer): TerrainLayer['renderTiles'][number] {
  return layer.renderTiles.find(r => r.z === ST.FINE.z && r.x === ST.FINE.x && r.y === ST.FINE.y)!;
}

/** 把若干层一起推进到「FINE 以 COARSE 为粗邻居」的缝合场景（两阶段飞入，同 stitching.spec）。 */
async function driveStitchScene(layers: readonly TerrainLayer[], camera: Camera): Promise<void> {
  const cb = geographicTileBounds(ST.COARSE.z, ST.COARSE.x, ST.COARSE.y);
  const fb = geographicTileBounds(ST.FINE.z, ST.FINE.x, ST.FINE.y);
  const sharedLon = cb.east;
  const latMid = (fb.south + fb.north) / 2;
  camera.setView({ destination: { lon: sharedLon, lat: latMid, height: 0.015 * SEMI_MAJOR } });
  await vi.waitFor(() => {
    for (const layer of layers) layer.update(camera, 1080);
    for (const layer of layers) {
      expect(layer.getMesh(ST.COARSE.z, ST.COARSE.x, ST.COARSE.y)).not.toBeNull();
      expect(layer.getMesh(ST.EAST_SIB.z, ST.EAST_SIB.x, ST.EAST_SIB.y)).not.toBeNull();
    }
  });
  camera.setView({ destination: { lon: sharedLon, lat: latMid, height: 0.008 * SEMI_MAJOR } });
  await vi.waitFor(() => {
    for (const layer of layers) layer.update(camera, 1080);
    for (const layer of layers) expect(findFine(layer).stitchSignature).toContain(key(ST.COARSE));
  });
}

// ── TerrainLayer.setHeightModifier / refreshHeightModifier ──────────────────

describe('TerrainLayer 高度修改器：压平', () => {
  it('多边形内顶点 = 目标高程；多边形外与无修改器的构建结果逐字节一致', async () => {
    const provider = providerWith([T]);
    const plain = new TerrainLayer({ provider });
    await loadTiles(plain, [T]);
    const source = provider.meshes.get(key(T))!;
    // 未挂修改器：拿到的就是 provider 的网格对象本身
    expect(plain.getMesh(T.z, T.x, T.y)).toBe(source);
    expect(plain.heightModifier).toBeNull();

    const layer = new TerrainLayer({ provider });
    await loadTiles(layer, [T]);
    layer.setHeightModifier(
      createModificationHeightModifier([{ id: 'pad', polygon: PAD_POLYGON, targetHeight: TARGET }])
    );

    const mesh = layer.getMesh(T.z, T.x, T.y)!;
    expect(mesh).not.toBe(source);          // 生效网格是副本
    expect(mesh.indices).toBe(source.indices); // 索引、裙边信息与原始网格共享
    expect(mesh.skirtVertexStart).toBe(source.skirtVertexStart);

    let inside = 0;
    let outside = 0;
    for (let iy = 0; iy < TN; iy++) {
      for (let ix = 0; ix < TN; ix++) {
        const v = iy * TN + ix;
        const [lon, lat] = nodeLonLat(T, TN, ix, iy);
        const cls = padClass(lon, lat);
        if (cls === 'edge') continue;
        if (cls === 'in') {
          expect(Math.abs(heightOf(mesh.positions, v) - TARGET)).toBeLessThan(1.0);
          inside++;
        } else {
          // 区外顶点：三个分量逐位等于无修改器的构建
          expect(mesh.positions[v * 3]).toBe(source.positions[v * 3]);
          expect(mesh.positions[v * 3 + 1]).toBe(source.positions[v * 3 + 1]);
          expect(mesh.positions[v * 3 + 2]).toBe(source.positions[v * 3 + 2]);
          outside++;
        }
      }
    }
    expect(inside).toBeGreaterThan(20);
    expect(outside).toBeGreaterThan(200);
  });

  it('sampleHeight / sampleRenderedHeight 在区域内返回修改后的高程，区外与基线逐位相同', async () => {
    const provider = providerWith([T]);
    const plain = new TerrainLayer({ provider });
    await loadTiles(plain, [T]);

    const layer = new TerrainLayer({ provider });
    await loadTiles(layer, [T]);
    layer.setHeightModifier(
      createModificationHeightModifier([{ id: 'pad', polygon: PAD_POLYGON, targetHeight: TARGET }])
    );

    // 区内：整块常高程 → 重心插值精确等于目标值
    const midLon = (PAD.west + PAD.east) / 2;
    const midLat = (PAD.south + PAD.north) / 2;
    expect(layer.sampleHeight(midLon, midLat)).toBe(TARGET);
    expect(layer.sampleRenderedHeight(midLon, midLat)).toBe(TARGET); // 未 update → 回退 sampleHeight
    expect(layer.sampleHeight(midLon, midLat, 12)).toBe(TARGET);
    // 基线同一处是原始地形（与目标差得很远）
    expect(Math.abs(plain.sampleHeight(midLon, midLat) - TARGET)).toBeGreaterThan(100);

    // 区外逐位相同；区内 = 目标（采样点须离多边形边 ≥ 1 格，见 padClass）
    const base = sampleGrid(plain, TB);
    const modified = sampleGrid(layer, TB);
    let inCount = 0;
    for (let iy = 0; iy < 37; iy++) {
      for (let ix = 0; ix < 37; ix++) {
        const lon = TB.west + SPAN_LON * (ix / 36);
        const lat = TB.south + SPAN_LAT * (iy / 36);
        const i = iy * 37 + ix;
        if (padClass(lon, lat, 1.05) === 'in') {
          expect(modified[i]).toBe(TARGET);
          inCount++;
        } else if (padClass(lon, lat, 1.05) === 'out') {
          expect(Object.is(modified[i], base[i])).toBe(true);
        }
      }
    }
    expect(inCount).toBeGreaterThan(20);
  });

  it('裙边随地表副本移动、裙深保持（整瓦压平：地表 = 目标，裙边 ≈ 目标 − 裙深）', async () => {
    const provider = providerWith([T], TN, true);
    const layer = new TerrainLayer({ provider });
    await loadTiles(layer, [T]);
    const source = provider.meshes.get(key(T))!;
    const rimCount = TN * TN;
    const skirtOf = buildSkirtOf(TN);

    // 压平区盖住整块瓦片（含边界）
    const whole = rectPolygon(TB.west - SPAN_LON, TB.south - SPAN_LAT, TB.east + SPAN_LON, TB.north + SPAN_LAT);
    layer.setHeightModifier(createModificationHeightModifier([{ id: 'all', polygon: whole, targetHeight: TARGET }]));
    const mesh = layer.getMesh(T.z, T.x, T.y)!;

    let checked = 0;
    for (let v = 0; v < rimCount; v++) {
      const s = skirtOf[v];
      if (s < 0) continue;
      const rimBase = heightOf(source.positions, v);
      const skirtBase = heightOf(source.positions, s);
      const depth = rimBase - skirtBase; // 裙深（米）
      expect(depth).toBeGreaterThan(399);
      // 期望：裙边与地表副本用同一个径向系数
      const factor = (1 + TARGET / SEMI_MAJOR) / (1 + rimBase / SEMI_MAJOR);
      const expectedSkirt = ((1 + skirtBase / SEMI_MAJOR) * factor - 1) * SEMI_MAJOR;
      expect(Math.abs(heightOf(mesh.positions, v) - TARGET)).toBeLessThan(1.0);
      expect(Math.abs(heightOf(mesh.positions, s) - expectedSkirt)).toBeLessThan(1.0);
      // 裙边仍在其副本下方（差值 ≈ 裙深，误差来自 float32 位置量化）
      expect(heightOf(mesh.positions, v) - heightOf(mesh.positions, s)).toBeGreaterThan(depth - 1.0);
      expect(heightOf(mesh.positions, v) - heightOf(mesh.positions, s)).toBeLessThan(depth + 1.0);
      checked++;
    }
    expect(checked).toBe(4 * (TN - 1));
    // 贴边采样不被裙边污染（裙边三角形仍被排除）：边界节点上采到的是地表高程
    expect(Math.abs(layer.sampleHeight(TB.west, (TB.south + TB.north) / 2) - TARGET)).toBeLessThan(1.0);
  });

  it('相邻两块瓦片共享边上的顶点（含裙边副本）修改后高度一致——不开裂', async () => {
    const N = 9;
    const W: Tile = { z: 12, x: 5201, y: 2048 };
    const E: Tile = { z: 12, x: 5202, y: 2048 };
    const provider = providerWith([W, E], N, true);
    const layer = new TerrainLayer({ provider });
    await loadTiles(layer, [W, E]);

    // 压平区横跨两瓦片的共享经线（W.east = E.west），纬度取中间 5 行的范围
    const wb = geographicTileBounds(W.z, W.x, W.y);
    const eb = geographicTileBounds(E.z, E.x, E.y);
    expect(wb.east).toBe(eb.west);
    const spanLon = wb.east - wb.west;
    const region = rectPolygon(
      wb.east - 0.35 * spanLon,
      wb.south + 0.25 * (wb.north - wb.south),
      wb.east + 0.35 * spanLon,
      wb.south + 0.75 * (wb.north - wb.south)
    );
    layer.setHeightModifier(createModificationHeightModifier([{ id: 'pad', polygon: region, targetHeight: TARGET }]));

    const wm = layer.getMesh(W.z, W.x, W.y)!;
    const em = layer.getMesh(E.z, E.x, E.y)!;
    const skirtOf = buildSkirtOf(N);
    for (let iy = 0; iy < N; iy++) {
      const wv = iy * N + (N - 1); // W 的东缘节点
      const ev = iy * N + 0;       // E 的西缘节点（同一经纬度）
      const [, lat] = nodeLonLat(W, N, N - 1, iy);
      for (let k = 0; k < 3; k++) {
        // 位置逐位相同（修改器是 (lon, lat, h) 的纯函数，两侧算出同一个结果）
        expect(wm.positions[wv * 3 + k]).toBe(em.positions[ev * 3 + k]);
        expect(wm.positions[skirtOf[wv] * 3 + k]).toBe(em.positions[skirtOf[ev] * 3 + k]);
      }
      const h = heightOf(wm.positions, wv);
      if (lat > region[0][1] + 1e-9 && lat < region[2][1] - 1e-9) {
        expect(Math.abs(h - TARGET)).toBeLessThan(1.0); // 共享边落在压平区内
      }
      // 两侧裙边副本的高程也一致（且在各自副本下方）
      expect(heightOf(wm.positions, skirtOf[wv])).toBe(heightOf(em.positions, skirtOf[ev]));
      expect(heightOf(wm.positions, skirtOf[wv])).toBeLessThan(h - 399);
    }
  });

  it('粗细相邻（LOD 混合）：细瓦片边缘贴合到修改后的粗邻居表面', async () => {
    const ready = vi.fn();
    const layer = new TerrainLayer({
      provider: stitchProvider(),
      maximumScreenSpaceError: 2.0,
      onTileReady: ready,
    });
    const cb = geographicTileBounds(ST.COARSE.z, ST.COARSE.x, ST.COARSE.y);
    const fb = geographicTileBounds(ST.FINE.z, ST.FINE.x, ST.FINE.y);
    const sharedLon = cb.east;
    const latMid = (fb.south + fb.north) / 2;
    const camera = new Camera();
    const update = (): void => layer.update(camera, 1080);
    await driveStitchScene([layer], camera);

    expect(findFine(layer).stitchedPositions).not.toBeNull();
    const beforeAt = heightOf(findFine(layer).stitchedPositions!, 4 * 9 + 0); // 西缘中点（修改前：粗面）
    expect(Math.abs(beforeAt - hCoarse(sharedLon, latMid))).toBeLessThan(2.0);

    // 压平条带横跨共享经线：经度两侧各 0.02°，纬度取 FINE 的中间 40%
    const region = rectPolygon(
      sharedLon - 0.02,
      fb.south + 0.3 * (fb.north - fb.south),
      sharedLon + 0.02,
      fb.south + 0.7 * (fb.north - fb.south)
    );
    ready.mockClear();
    layer.setHeightModifier(
      createModificationHeightModifier([{ id: 'pad', polygon: region, targetHeight: TARGET }])
    );
    // COARSE（自身重建）与 FINE（自身也被改、且以 COARSE 为粗邻居）都应通知重建
    const notifiedKeys = ready.mock.calls.map(c => `${c[0]}/${c[1]}/${c[2]}`);
    expect(notifiedKeys).toContain(key(ST.COARSE));
    expect(notifiedKeys).toContain(key(ST.FINE));
    expect(notifiedKeys).toContain(key(ST.EAST_SIB));
    // setHeightModifier 内部已同步重算缝合：不必等下一帧
    const fine = findFine(layer);
    expect(fine.stitchedPositions).not.toBeNull();
    const hMid = heightOf(fine.stitchedPositions!, 4 * 9 + 0);
    expect(Math.abs(hMid - TARGET)).toBeLessThan(1.0); // 西缘中点贴到了压平后的粗面
    expect(Math.abs(hMid - beforeAt)).toBeGreaterThan(100);
    // 与粗瓦片修改后的表面一致（采样读的是修改后的几何）
    expect(Math.abs(layer.sampleHeight(sharedLon, latMid, 11) - TARGET)).toBeLessThan(1.0);
    // 区外的西缘节点仍是粗面原高程
    const hLow = heightOf(fine.stitchedPositions!, 0 * 9 + 0);
    const [, latLow] = nodeLonLat(ST.FINE, 9, 0, 0);
    expect(Math.abs(hLow - hCoarse(sharedLon, latLow))).toBeLessThan(2.0);

    // 再跑一帧：签名稳定、缝合结果引用复用
    update();
    expect(findFine(layer).stitchSignature).toBe(fine.stitchSignature);
    expect(findFine(layer).stitchedPositions).toBe(fine.stitchedPositions);
  });

  it('refreshHeightModifier：只重建相交瓦片、返回变化数、重复调用幂等', async () => {
    const U: Tile = { z: 12, x: 5300, y: 2100 }; // 远处的另一块瓦片
    const provider = providerWith([T, U]);
    const ready = vi.fn();
    const layer = new TerrainLayer({ provider, onTileReady: ready });
    await loadTiles(layer, [T, U]);
    ready.mockClear();

    const manager = new TerrainFlattenManager();
    const regions: TerrainHeightRegion[] = [{ id: 'pad', polygon: PAD_POLYGON, targetHeight: 1000, featherMeters: 0 }];
    layer.setHeightModifier(createModificationHeightModifier(regions, { manager }));
    expect(ready).toHaveBeenCalledTimes(1);
    expect(ready.mock.calls[0][3]).toBe(layer.getMesh(T.z, T.x, T.y)); // 通知拿到的是生效网格
    const sourceT = provider.meshes.get(key(T))!;
    const mesh0 = layer.getMesh(T.z, T.x, T.y)!;
    expect(mesh0).not.toBe(sourceT);
    expect(Math.abs(heightOf(mesh0.positions, 8 * TN + 8) - 1000)).toBeLessThan(1.0);
    expect(layer.getMesh(U.z, U.x, U.y)).toBe(provider.meshes.get(key(U))); // 区外瓦片不动

    // 滑杆：经管理器改目标高程 → 局部刷新
    manager.setTargetHeight('pad', 1400);
    ready.mockClear();
    const bounds = collectModifierBounds(regions)!;
    const n1 = layer.refreshHeightModifier(bounds);
    expect(n1).toBe(1);
    expect(ready).toHaveBeenCalledTimes(1);
    const mesh1 = layer.getMesh(T.z, T.x, T.y)!;
    expect(mesh1).not.toBe(mesh0);
    expect(Math.abs(heightOf(mesh1.positions, 8 * TN + 8) - 1400)).toBeLessThan(1.0);
    expect(Math.abs(layer.sampleHeight((PAD.west + PAD.east) / 2, (PAD.south + PAD.north) / 2) - 1400)).toBeLessThan(1e-9);

    // 幂等：同一修改器再刷一次 → 0 处变化、不通知、网格对象不变
    ready.mockClear();
    expect(layer.refreshHeightModifier(bounds)).toBe(0);
    expect(ready).not.toHaveBeenCalled();
    expect(layer.getMesh(T.z, T.x, T.y)).toBe(mesh1);

    // bounds 远离 T → 0 处变化
    const ub = geographicTileBounds(U.z, U.x, U.y);
    expect(layer.refreshHeightModifier({ west: ub.west, south: ub.south, east: ub.east, north: ub.north })).toBe(0);
    expect(layer.getMesh(T.z, T.x, T.y)).toBe(mesh1);

    // 非法 bounds：抛错且不动缓存
    expect(() => layer.refreshHeightModifier({ west: NaN, south: 0, east: 1, north: 1 })).toThrow(TypeError);
    expect(() => layer.refreshHeightModifier({ west: 2, south: 0, east: 1, north: 1 })).toThrow(RangeError);
    expect(layer.getMesh(T.z, T.x, T.y)).toBe(mesh1);

    // 停用区域 → 局部刷新后该瓦片回到原始网格对象
    manager.setEnabled('pad', false);
    expect(layer.refreshHeightModifier(bounds)).toBe(1);
    expect(layer.getMesh(T.z, T.x, T.y)).toBe(sourceT);
    expect(collectModifierBounds(regions)).not.toBeNull(); // regions 表本身仍启用
  });

  it('修改器先挂、瓦片后到：入库即套用，onTileReady 收到修改后的网格', async () => {
    const provider = providerWith([T]);
    const ready = vi.fn();
    const layer = new TerrainLayer({ provider, onTileReady: ready });
    layer.setHeightModifier(createModificationHeightModifier([{ id: 'pad', polygon: PAD_POLYGON, targetHeight: TARGET }]));
    expect(ready).not.toHaveBeenCalled(); // 缓存为空 → 无事可做
    await loadTiles(layer, [T]);
    expect(ready).toHaveBeenCalledTimes(1);
    const mesh = layer.getMesh(T.z, T.x, T.y)!;
    expect(ready.mock.calls[0][3]).toBe(mesh);
    expect(mesh).not.toBe(provider.meshes.get(key(T)));
    expect(Math.abs(heightOf(mesh.positions, 8 * TN + 8) - TARGET)).toBeLessThan(1.0);
  });

  it('setHeightModifier(null) 恢复为与基线逐字节一致的缓冲、查询与缝合结果', async () => {
    // 粗细相邻场景里只有 FINE 一块 z12 瓦片：sampleHeight 恒取「最细的一块」，
    // 结果不随 LRU 访问序变化（同层共边的两块瓦片才有访问序依赖），可以逐位比较。
    const provider = stitchProvider();
    const plain = new TerrainLayer({ provider, maximumScreenSpaceError: 2.0 });
    const ready = vi.fn();
    const layer = new TerrainLayer({ provider, maximumScreenSpaceError: 2.0, onTileReady: ready });
    const camera = new Camera();
    await driveStitchScene([plain, layer], camera);

    const fb = geographicTileBounds(ST.FINE.z, ST.FINE.x, ST.FINE.y);
    const sourceFine = provider.meshes.get(key(ST.FINE))!;
    const plainSamples = sampleGrid(plain, fb);
    const initial = sampleGrid(layer, fb);
    const plainStitch = plain.renderTiles.map(t => [t.z, t.x, t.y, t.stitchSignature, t.stitchedPositions] as const);
    expect(plainStitch.filter(t => t[4] !== null).length).toBeGreaterThan(0); // 场景确有缝合
    expect(layer.renderTiles.length).toBe(plainStitch.length);

    // 压平条带横跨 COARSE / FINE 的共享经线 → 挂修改器、换两次目标高程（全量）→ 卸载
    const cb = geographicTileBounds(ST.COARSE.z, ST.COARSE.x, ST.COARSE.y);
    const region = rectPolygon(
      cb.east - 0.01, fb.south + 0.2 * (fb.north - fb.south), cb.east + 0.01, fb.south + 0.8 * (fb.north - fb.south)
    );
    for (const target of [TARGET, 1500, 900]) {
      layer.setHeightModifier(
        createModificationHeightModifier([{ id: 'pad', polygon: region, targetHeight: target }])
      );
      expect(findFine(layer).stitchedPositions).not.toBeNull();
    }
    expect(layer.getMesh(ST.FINE.z, ST.FINE.x, ST.FINE.y)).not.toBe(sourceFine);
    ready.mockClear();
    layer.setHeightModifier(null);
    expect(layer.heightModifier).toBeNull();
    expect(ready.mock.calls.length).toBeGreaterThanOrEqual(2); // 被套用过的瓦片各通知一次
    expect(layer.getMesh(ST.FINE.z, ST.FINE.x, ST.FINE.y)).toBe(sourceFine); // 原始网格对象本身

    // 查询逐位回到基线
    const restored = sampleGrid(layer, fb);
    expect(restored.length).toBe(plainSamples.length);
    for (let i = 0; i < restored.length; i++) {
      expect(Object.is(restored[i], plainSamples[i])).toBe(true);
      expect(Object.is(restored[i], initial[i])).toBe(true);
    }
    // 卸载时已同步重算缝合：签名与缝合位置同基线逐字节一致；再跑一帧引用复用
    const compare = (): void => {
      const tiles = layer.renderTiles.map(t => [t.z, t.x, t.y, t.stitchSignature, t.stitchedPositions] as const);
      expect(tiles.length).toBe(plainStitch.length);
      for (let i = 0; i < tiles.length; i++) {
        expect(tiles[i][0]).toBe(plainStitch[i][0]);
        expect(tiles[i][1]).toBe(plainStitch[i][1]);
        expect(tiles[i][2]).toBe(plainStitch[i][2]);
        expect(tiles[i][3]).toBe(plainStitch[i][3]);
        expect(stitchBytes(tiles[i][4])).toBe(stitchBytes(plainStitch[i][4]));
      }
    };
    compare();
    const afterRestore = layer.renderTiles.map(t => t.stitchedPositions);
    layer.update(camera, 1080);
    compare();
    expect(layer.renderTiles.map(t => t.stitchedPositions)).toEqual(afterRestore);
    // 已是 null 再传 null：无操作、不通知
    ready.mockClear();
    layer.setHeightModifier(null);
    expect(ready).not.toHaveBeenCalled();
  });

  it('地形夸张经 composeHeightModifiers 叠加：区外起伏按倍率缩放、压平区仍是绝对目标高程', async () => {
    const provider = providerWith([T]);
    const plain = new TerrainLayer({ provider });
    await loadTiles(plain, [T]);
    const base = plain.getMesh(T.z, T.x, T.y)!;

    const layer = new TerrainLayer({ provider });
    await loadTiles(layer, [T]);
    const REF = 100;
    const K = 2;
    layer.setHeightModifier(composeHeightModifiers(
      createExaggerationModifier(K, REF),
      createModificationHeightModifier([{ id: 'pad', polygon: PAD_POLYGON, targetHeight: TARGET }])
    ));
    const mesh = layer.getMesh(T.z, T.x, T.y)!;
    let outside = 0;
    for (let iy = 0; iy < TN; iy++) {
      for (let ix = 0; ix < TN; ix++) {
        const v = iy * TN + ix;
        const [lon, lat] = nodeLonLat(T, TN, ix, iy);
        const cls = padClass(lon, lat);
        if (cls === 'edge') continue;
        const h = heightOf(mesh.positions, v);
        if (cls === 'in') {
          expect(Math.abs(h - TARGET)).toBeLessThan(1.0);
        } else {
          const expected = REF + (heightOf(base.positions, v) - REF) * K;
          expect(Math.abs(h - expected)).toBeLessThan(2.5);
          outside++;
        }
      }
    }
    expect(outside).toBeGreaterThan(200);
    // 倍率回到 1：恒等 → 地形层判定无变化，瓦片回到原始网格对象
    const source = provider.meshes.get(key(T))!;
    layer.setHeightModifier(composeHeightModifiers(
      createExaggerationModifier(1, REF),
      createModificationHeightModifier([])
    ));
    expect(layer.getMesh(T.z, T.x, T.y)).toBe(source);
  });

  it('修改器返回非有限值的顶点保持原始高程，并只告警一条', async () => {
    const provider = providerWith([T]);
    const layer = new TerrainLayer({ provider });
    await loadTiles(layer, [T]);
    const source = provider.meshes.get(key(T))!;
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      // 第 9 行及以上的节点（纬度高于第 8.5 行）返回 NaN，其余压低 50 m（阈值放在
      // 两行之间：节点纬度由 float32 位置反解，带 ~1e-7° 抖动）
      const latThreshold = TB.south + (8.5 / (TN - 1)) * SPAN_LAT;
      layer.setHeightModifier((_lon, lat, h) => (lat > latThreshold ? Number.NaN : h - 50));
      expect(warn).toHaveBeenCalledTimes(1);
      expect(String(warn.mock.calls[0][0])).toContain('非有限');
      const mesh = layer.getMesh(T.z, T.x, T.y)!;
      let kept = 0;
      let lowered = 0;
      for (let iy = 0; iy < TN; iy++) {
        for (let ix = 0; ix < TN; ix++) {
          const v = iy * TN + ix;
          if (iy >= 9) {
            expect(mesh.positions[v * 3]).toBe(source.positions[v * 3]);
            kept++;
          } else {
            expect(Math.abs(heightOf(mesh.positions, v) - (heightOf(source.positions, v) - 50))).toBeLessThan(1.0);
            lowered++;
          }
        }
      }
      expect(kept + lowered).toBe(TN * TN);
      // 每次调用最多告警一条：再刷一次会再报一条（按调用计）
      layer.refreshHeightModifier();
      expect(warn).toHaveBeenCalledTimes(2);
    } finally {
      warn.mockRestore();
    }
  });

  it('入参校验：非函数修改器抛 TypeError 且不改状态', () => {
    const provider = providerWith([T]);
    const layer = new TerrainLayer({ provider });
    expect(() => layer.setHeightModifier(42 as unknown as () => number)).toThrow(TypeError);
    expect(layer.heightModifier).toBeNull();
  });

  it('性能：数百块缓存瓦片下 refreshHeightModifier(bounds) 的重建耗时（打印实测）', async () => {
    const provider = new SyntheticTerrainProvider({ heightFunction: syntheticMountainDem, maximumLevel: 15 });
    const layer = new TerrainLayer({ provider });
    const center = { lon: 114.31, lat: 30.55 };
    // z12 的 20×20 块（400 块，65×65 带裙边）定点预载
    const cols = 2 ** 12;
    const cx = Math.floor(((center.lon + 180) / 360) * cols);
    const rad = Math.PI / 180;
    const latToY = (lat: number): number =>
      ((1 - Math.asinh(Math.tan(Math.min(85.05112878, Math.max(-85.05112878, lat)) * rad)) / Math.PI) / 2) * cols;
    const cy = Math.floor(latToY(center.lat));
    const tile = webmercatorTileBounds(12, cx, cy);
    const blockBounds = {
      west: tile.west - 10 * (tile.east - tile.west),
      east: tile.east + 10 * (tile.east - tile.west),
      south: webmercatorTileBounds(12, cx, cy + 10).south,
      north: webmercatorTileBounds(12, cx, cy - 10).north,
    };
    await layer.ensureRegion(blockBounds, 12);
    expect(layer.stats.cachedMeshes).toBeGreaterThanOrEqual(400);

    // 相机在区块上方 60 km（setView 的 height 单位是米），跑若干帧让选择集的细瓦片到齐
    const camera = new Camera();
    camera.setView({ destination: { lon: center.lon, lat: center.lat, height: 60_000 } });
    for (let i = 0; i < 12; i++) { layer.update(camera, 1080); await flush(); layer.update(camera, 1080); }
    expect(layer.stats.renderTiles).toBeGreaterThan(100); // 场景确实是「数百块瓦片」的视角

    const manager = new TerrainFlattenManager();
    const regions: TerrainHeightRegion[] = [{
      id: 'pad',
      polygon: rectPolygon(center.lon - 0.006, center.lat - 0.005, center.lon + 0.006, center.lat + 0.005),
      targetHeight: 300,
      featherMeters: 250,
    }];
    layer.setHeightModifier(createModificationHeightModifier(regions, { manager }));
    const bounds = collectModifierBounds(regions)!;

    // 有界刷新 ×5（滑杆节流路径）
    const bounded: number[] = [];
    for (let i = 0; i < 5; i++) {
      manager.setTargetHeight('pad', 300 + 10 * (i + 1));
      const t0 = performance.now();
      const n = layer.refreshHeightModifier(bounds);
      bounded.push(performance.now() - t0);
      expect(n).toBeGreaterThan(0);
    }
    // 全量刷新 ×3（换夸张倍率路径）
    const full: number[] = [];
    for (let i = 0; i < 3; i++) {
      const t0 = performance.now();
      layer.setHeightModifier(composeHeightModifiers(
        createExaggerationModifier(1.1 + 0.1 * i, 0),
        createModificationHeightModifier(regions, { manager })
      ));
      full.push(performance.now() - t0);
    }
    const info = {
      cached: layer.stats.cachedMeshes,
      render: layer.stats.renderTiles,
      boundedMs: bounded.map(v => Math.round(v * 10) / 10),
      fullMs: full.map(v => Math.round(v * 10) / 10),
    };
    console.log('[terrainHeightModifier perf]', JSON.stringify(info));
    // 只做量级守卫（避免 CI 抖动误报）：有界刷新远低于全量、且在秒级以内
    const maxBounded = Math.max(...bounded);
    expect(maxBounded).toBeLessThan(2000);
  }, 120_000);

  /** Web Mercator 下含某经纬度的瓦片坐标（与 TerrainLayer._tilesInBounds 同式）。 */
  function webmercatorTileOf(lon: number, lat: number, z: number): Tile {
    const n = 2 ** z;
    const latRad = Math.min(85.05112878, Math.max(-85.05112878, lat)) * Math.PI / 180;
    return {
      z,
      x: Math.floor(((lon + 180) / 360) * n),
      y: Math.floor(((1 - Math.asinh(Math.tan(latRad)) / Math.PI) / 2) * n),
    };
  }

  /** 只对给定瓦片有数据的合成源：其余瓦片不发请求（避免 update() 的选择集拉进别的瓦片干扰计数）。 */
  class SubsetProvider implements TerrainProvider {
    readonly ready = true;
    readonly tilingScheme = 'webmercator' as const;
    readonly inner: SyntheticTerrainProvider;
    private readonly _keys: Set<string>;
    private _destroyed = false;
    constructor(tiles: readonly Tile[], maximumLevel: number) {
      this._keys = new Set(tiles.map(key));
      this.inner = new SyntheticTerrainProvider({ heightFunction: syntheticMountainDem, maximumLevel, skirts: false, gridSize: 17 });
      this.maximumLevel = maximumLevel;
    }
    readonly maximumLevel: number;
    getTileDataAvailable(z: number, x: number, y: number): boolean {
      return !this._destroyed && this._keys.has(`${z}/${x}/${y}`);
    }
    async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
      return this.getTileDataAvailable(z, x, y) ? this.inner.requestTileGeometry(z, x, y) : null;
    }
    destroy(): void {
      this._destroyed = true;
      this.inner.destroy();
    }
  }

  const keyOfCall = (c: unknown[]): string => `${c[0]}/${c[1]}/${c[2]}`;

  /** 一组 Web Mercator 瓦片的并集包围盒（向内收 1e-9°，保证 ensureRegion 反算回同一批瓦片）。 */
  function webmercatorBlockBounds(tiles: readonly Tile[]): { west: number; south: number; east: number; north: number } {
    let west = Infinity;
    let south = Infinity;
    let east = -Infinity;
    let north = -Infinity;
    for (const t of tiles) {
      const b = webmercatorTileBounds(t.z, t.x, t.y);
      west = Math.min(west, b.west);
      south = Math.min(south, b.south);
      east = Math.max(east, b.east);
      north = Math.max(north, b.north);
    }
    return { west: west + 1e-9, south: south + 1e-9, east: east - 1e-9, north: north - 1e-9 };
  }


  describe('修改器通知分帧（一次改动几百块瓦片时）', () => {
    it('首批同步通知、其余按每次 update 的预算发出；排队期间网格与采样已是新几何；每块恰好通知一次', async () => {
      const centre = webmercatorTileOf(114.31, 30.55, 12);
      const tiles: Tile[] = [];
      for (let dy = -6; dy < 6; dy++) {
        for (let dx = -6; dx < 6; dx++) tiles.push({ z: 12, x: centre.x + dx, y: centre.y + dy }); // 144 块
      }
      const keys = new Set(tiles.map(key));
      const provider = new SubsetProvider(tiles, 12);
      const ready = vi.fn();
      const layer = new TerrainLayer({ provider, onTileReady: ready });
      await layer.ensureRegion(webmercatorBlockBounds(tiles), 12);
      expect(layer.stats.cachedMeshes).toBe(tiles.length);
      expect(layer.pendingModifierNotifications).toBe(0);
      ready.mockClear();

      const LIMIT = TerrainLayer.MODIFIER_NOTIFY_SYNC_LIMIT;
      const PER_UPDATE = TerrainLayer.MODIFIER_NOTIFY_PER_UPDATE;
      layer.setHeightModifier(createExaggerationModifier(1.5, 0));
      const syncKeys = ready.mock.calls.map(keyOfCall);
      expect(syncKeys.length).toBe(LIMIT);                                    // 只有前 LIMIT 块当场通知
      expect(layer.pendingModifierNotifications).toBe(tiles.length - LIMIT);  // 其余排队

      // 排队中的瓦片：图元还没通知重建，但 getMesh / sampleHeight 已是修改后的几何
      const pending = tiles.filter((t) => !syncKeys.includes(key(t)));
      expect(pending.length).toBe(tiles.length - LIMIT);
      const probe = pending[pending.length - 1];
      const pb = webmercatorTileBounds(probe.z, probe.x, probe.y);
      const lon = (pb.west + pb.east) / 2;
      const lat = (pb.south + pb.north) / 2;
      const modified = layer.getMesh(probe.z, probe.x, probe.y)!;
      const original = buildSyntheticTile(syntheticMountainDem, probe.z, probe.x, probe.y, 17, false);
      expect(bytesEqual(modified.positions, original.positions)).toBe(false);
      // 17 点粗网格的插值面与解析值差几厘米：只要明显是 ×1.5 后的高程（而非原始值）即可
      expect(Math.abs(layer.sampleHeight(lon, lat) - syntheticMountainDem(lon, lat) * 1.5)).toBeLessThan(2);

      // 之后每次 update 取一批；渲染集为空（相机不在这些瓦片上）也要照发
      const camera = new Camera();
      camera.setView({ destination: { lon: -150, lat: -40, height: 20_000_000 } });
      const notified = new Set(syncKeys);
      let updates = 0;
      while (layer.pendingModifierNotifications > 0) {
        const remaining = layer.pendingModifierNotifications;
        ready.mockClear();
        layer.update(camera, 1080);
        updates++;
        const batch = ready.mock.calls.map(keyOfCall);
        expect(batch.length).toBe(Math.min(PER_UPDATE, remaining));
        for (const k of batch) {
          expect(keys.has(k)).toBe(true);
          expect(notified.has(k)).toBe(false); // 不重复
          notified.add(k);
        }
      }
      expect(updates).toBe(Math.ceil((tiles.length - LIMIT) / PER_UPDATE));
      expect(notified.size).toBe(tiles.length);
      ready.mockClear();
      layer.update(camera, 1080);
      expect(ready).not.toHaveBeenCalled(); // 队列空了就不再通知
    });

    it('同步批次细层级优先；挂载→排空→卸载→排空每块恰好通知两次；排队中再次刷新按键去重', async () => {
      const centre = webmercatorTileOf(114.31, 30.55, 12);
      const fine: Tile[] = [];
      for (let dy = -5; dy < 5; dy++) for (let dx = -5; dx < 5; dx++) fine.push({ z: 12, x: centre.x + dx, y: centre.y + dy }); // 100
      const coarse: Tile[] = [];
      for (let dx = -4; dx < 4; dx++) for (let dy = -4; dy < 4; dy++) coarse.push({ z: 10, x: Math.floor(centre.x / 4) + dx, y: Math.floor(centre.y / 4) + dy }); // 64
      const all = [...fine, ...coarse];
      const LIMIT = TerrainLayer.MODIFIER_NOTIFY_SYNC_LIMIT;
      const provider = new SubsetProvider(all, 12);
      const ready = vi.fn();
      const layer = new TerrainLayer({ provider, onTileReady: ready });
      await layer.ensureRegion(webmercatorBlockBounds(fine), 12);
      await layer.ensureRegion(webmercatorBlockBounds(coarse), 10);
      expect(layer.stats.cachedMeshes).toBe(all.length);
      ready.mockClear(); // 清掉装载期间的到达通知，只数修改器刷新的
      // 相机放在地球另一头（这些瓦片不进渲染集）：分帧通知不依赖渲染集
      const camera = new Camera();
      camera.setView({ destination: { lon: -150, lat: -40, height: 20_000_000 } });

      const notified: string[] = [];
      const collect = (): string[] => {
        const ks = ready.mock.calls.map(keyOfCall);
        notified.push(...ks);
        ready.mockClear();
        return ks;
      };
      const drain = (): number[] => {
        const sizes: number[] = [];
        while (layer.pendingModifierNotifications > 0) {
          layer.update(camera, 1080);
          sizes.push(collect().length);
        }
        return sizes;
      };

      // 挂载：最细的一级先同步通知，其余排进队列
      layer.setHeightModifier(createExaggerationModifier(2, 0));
      const syncKeys = collect();
      expect(syncKeys.length).toBe(LIMIT);
      for (const k of syncKeys) expect(k.startsWith('12/')).toBe(true);
      expect(layer.pendingModifierNotifications).toBe(all.length - LIMIT);
      const sizes = drain();
      expect(sizes.length).toBe(Math.ceil((all.length - LIMIT) / TerrainLayer.MODIFIER_NOTIFY_PER_UPDATE));
      for (const s of sizes) expect(s).toBeLessThanOrEqual(TerrainLayer.MODIFIER_NOTIFY_PER_UPDATE);
      expect(new Set(notified).size).toBe(all.length); // 每块一次

      // 卸载 → 排空：又是每块一次 → 合计恰好两次
      layer.setHeightModifier(null);
      expect(collect().length).toBe(LIMIT);
      drain();
      expect(notified.length).toBe(all.length * 2);
      const counts = new Map<string, number>();
      for (const k of notified) counts.set(k, (counts.get(k) ?? 0) + 1);
      for (const n of counts.values()) expect(n).toBe(2);
      // 全部恢复为原始网格，队列空
      for (const t of all) {
        expect(bytesEqual(layer.getMesh(t.z, t.x, t.y)!.positions,
          buildSyntheticTile(syntheticMountainDem, t.z, t.x, t.y, 17, false).positions)).toBe(true);
      }
      expect(layer.pendingModifierNotifications).toBe(0);

      // 排队未发完就再次刷新：队列按键去重，不增长；排空后每块自挂载起至少通知一次
      layer.setHeightModifier(createExaggerationModifier(2, 0));
      collect();
      const queued = layer.pendingModifierNotifications;
      layer.setHeightModifier(createExaggerationModifier(3, 0));
      expect(collect().length).toBe(LIMIT);
      expect(layer.pendingModifierNotifications).toBe(queued);
      drain();
      // 先回到未修改态（全量，排空），再做小改动（不超过上限）：全部当场通知、不排队——
      // 只压平一块瓦片大小的范围
      layer.setHeightModifier(null);
      collect();
      drain();
      const bb = webmercatorTileBounds(fine[0].z, fine[0].x, fine[0].y);
      layer.setHeightModifier(createModificationHeightModifier([{
        id: 'pad',
        kind: 'flatten',
        polygon: rectPolygon(bb.west, bb.south, bb.east, bb.north),
        targetHeight: 300,
      }]));
      const few = collect();
      expect(few.length).toBeGreaterThanOrEqual(1);                                    // 至少那块 z12 瓦片
      expect(few.length).toBeLessThanOrEqual(LIMIT);
      expect(few.includes(key(fine[0]))).toBe(true);
      expect(layer.pendingModifierNotifications).toBe(0);                               // 没有排队
      // 只有与该范围相交的瓦片变了：远处一块 z12 瓦片仍是原始网格
      const farTile = fine[fine.length - 1];
      expect(bytesEqual(layer.getMesh(farTile.z, farTile.x, farTile.y)!.positions,
        buildSyntheticTile(syntheticMountainDem, farTile.z, farTile.x, farTile.y, 17, false).positions)).toBe(true);
    });
  });
});

// ── SyntheticTerrainProvider ─────────────────────────────────────────────────

describe('SyntheticTerrainProvider', () => {
  it('确定性：同一瓦片两次请求逐字节相同；不同瓦片不同', async () => {
    const provider = new SyntheticTerrainProvider();
    const a = await provider.requestTileGeometry(14, 13441, 6694);
    const b = await provider.requestTileGeometry(14, 13441, 6694);
    expect(a).not.toBeNull();
    expect(b).not.toBeNull();
    expect(bytesEqual(a!.positions, b!.positions)).toBe(true);
    expect(bytesEqual(a!.indices, b!.indices)).toBe(true);
    expect(a!.minHeight).toBe(b!.minHeight);
    expect(a!.maxHeight).toBe(b!.maxHeight);
    const c = await provider.requestTileGeometry(14, 13442, 6694);
    expect(bytesEqual(a!.positions, c!.positions)).toBe(false);
  });

  it('网格节点高程 = 高程函数；索引数量合法；tilingScheme / 采样数 / 裙边布局正确', async () => {
    const G = 33;
    const provider = new SyntheticTerrainProvider({ heightFunction: syntheticMountainDem, gridSize: G, maximumLevel: 14 });
    expect(provider.tilingScheme).toBe('webmercator');
    expect(provider.ready).toBe(true);
    expect(provider.tileSampleCount).toBe(G);
    expect(provider.maximumLevel).toBe(14);
    const z = 14; const x = 13441; const y = 6694;
    const mesh = await provider.requestTileGeometry(z, x, y);
    expect(mesh).not.toBeNull();
    const m = mesh!;
    const rim = G * G;
    const skirtCount = 4 * (G - 1);
    expect(m.positions.length).toBe((rim + skirtCount) * 3);
    expect(m.skirtVertexStart).toBe(rim);
    expect(m.heightGrid).toEqual({ rows: G, cols: G });
    expect(m.indices.length % 3).toBe(0);
    expect(m.indices.length).toBe((G - 1) * (G - 1) * 6 + skirtCount * 2 * 3);
    let maxIndex = 0;
    for (let i = 0; i < m.indices.length; i++) maxIndex = Math.max(maxIndex, m.indices[i]);
    expect(maxIndex).toBeLessThan(rim + skirtCount);

    // 节点高程 = 高程函数（float32 位置反推，容差 1 m）
    const b = webmercatorTileBounds(z, x, y);
    let minH = Infinity; let maxH = -Infinity;
    for (let r = 0; r < G; r++) {
      const lat = b.north + (b.south - b.north) * (r / (G - 1));
      for (let c = 0; c < G; c++) {
        const lon = b.west + (b.east - b.west) * (c / (G - 1));
        const h = syntheticMountainDem(lon, lat);
        minH = Math.min(minH, h); maxH = Math.max(maxH, h);
        expect(Math.abs(heightOf(m.positions, r * G + c) - h)).toBeLessThan(1.0);
      }
    }
    expect(m.minHeight).toBeCloseTo(minH, 3);
    expect(m.maxHeight).toBeCloseTo(maxH, 3);
    // 裙边：副本 = 地表位置沿径向下压 max(400, 极差)，三角形不含未贴边顶点
    const skirtDepth = Math.max(400, maxH - minH);
    let checked = 0;
    for (let v = 0; v < rim; v++) {
      const r = Math.floor(v / G); const c = v % G;
      if (r !== 0 && r !== G - 1 && c !== 0 && c !== G - 1) continue;
      const s = rim + checked;
      const rimH = heightOf(m.positions, v);
      const skirtH = heightOf(m.positions, s);
      expect(Math.abs((rimH - skirtH) - skirtDepth)).toBeLessThan(1.0);
      checked++;
    }
    expect(checked).toBe(skirtCount);
    const surfaceIndexCount = (G - 1) * (G - 1) * 6;
    for (let i = 0; i < m.indices.length; i += 3) {
      const ia = m.indices[i], ib = m.indices[i + 1], ic = m.indices[i + 2];
      const hasSkirt = ia >= rim || ib >= rim || ic >= rim;
      if (i >= surfaceIndexCount) expect(hasSkirt).toBe(true); // 裙边段
      else expect(hasSkirt).toBe(false);                       // 地表段
    }
    // 相邻瓦片共享边上的节点位置逐位相同（不开裂）
    const east = (await provider.requestTileGeometry(z, x + 1, y))!;
    for (let r = 0; r < G; r++) {
      for (let k = 0; k < 3; k++) {
        expect(m.positions[(r * G + (G - 1)) * 3 + k]).toBe(east.positions[(r * G + 0) * 3 + k]);
      }
    }
  });

  it('可用性与销毁：越界 / 超层 → null；destroy 后一律 null；构造参数校验', async () => {
    const provider = new SyntheticTerrainProvider({ maximumLevel: 3 });
    expect(provider.getTileDataAvailable(3, 7, 7)).toBe(true);
    expect(provider.getTileDataAvailable(4, 0, 0)).toBe(false);
    expect(provider.getTileDataAvailable(3, 8, 0)).toBe(false);
    expect(provider.getTileDataAvailable(-1, 0, 0)).toBe(false);
    expect(provider.getTileDataAvailable(2.5, 0, 0)).toBe(false);
    expect(await provider.requestTileGeometry(4, 0, 0)).toBeNull();
    provider.destroy();
    expect(await provider.requestTileGeometry(1, 0, 0)).toBeNull();
    expect(provider.getTileDataAvailable(1, 0, 0)).toBe(false);
    provider.destroy(); // 幂等

    expect(() => new SyntheticTerrainProvider({ gridSize: 1 })).toThrow(RangeError);
    expect(() => new SyntheticTerrainProvider({ gridSize: 2.5 })).toThrow(RangeError);
    expect(() => new SyntheticTerrainProvider({ maximumLevel: -1 })).toThrow(RangeError);
    expect(() => new SyntheticTerrainProvider({ heightFunction: 1 as unknown as () => number })).toThrow(TypeError);
    expect(() => new SyntheticTerrainProvider(null as unknown as {})).toThrow(TypeError);
    expect(() => buildSyntheticTile(syntheticMountainDem, 14, 13441, 6694, 1, true)).toThrow(RangeError);
    expect(() => buildSyntheticTile(syntheticMountainDem, 2, 4, 0, 9, true)).toThrow(RangeError);
  });

  it('无裙边模式与内置高程场：处处有限、有界，演示区附近值域合理', async () => {
    const flat = new SyntheticTerrainProvider({ skirts: false, gridSize: 9 });
    const mesh = (await flat.requestTileGeometry(10, 838, 420))!;
    expect(mesh.skirtVertexStart).toBeUndefined();
    expect(mesh.positions.length).toBe(9 * 9 * 3);

    const dems = [syntheticMountainDem, syntheticValleyDem, syntheticPlateauDem];
    // 全球任意点：有限且非负
    for (const fn of dems) {
      for (let i = 0; i < 600; i++) {
        const lon = -179 + ((i * 7919) % 3580) / 10;
        const lat = -89 + ((i * 104729) % 1780) / 10;
        const h = fn(lon, lat);
        expect(Number.isFinite(h)).toBe(true);
        expect(h).toBeGreaterThanOrEqual(0);
      }
    }
    // 双峰山地：西峰处高、远离山峰处低
    expect(syntheticMountainDem(114.302, 30.558)).toBeGreaterThan(700);
    expect(syntheticMountainDem(113.9, 30.2)).toBeLessThan(400);
    // 河谷：沿穿越谷底的南北剖面，谷底低、坡上高
    const transect: number[] = [];
    for (let i = 0; i <= 80; i++) transect.push(syntheticValleyDem(114.31, 30.50 + (i / 80) * 0.08));
    expect(Math.min(...transect)).toBeLessThan(220);
    expect(Math.max(...transect)).toBeGreaterThan(600);
    // 台地：60 m 一档
    for (let i = 0; i < 40; i++) {
      expect(syntheticPlateauDem(114.28 + i * 0.002, 30.52 + i * 0.001) % 60).toBe(0);
    }
    expect(new Set(transect.map((_, i) => syntheticPlateauDem(114.31, 30.50 + (i / 80) * 0.08))).size).toBeGreaterThan(3);
  });

  it('高程函数返回 NaN 的节点按 0 m 处理', async () => {
    const mesh = buildSyntheticTile((_lon, lat) => (lat > 30 ? Number.NaN : 500), 10, 838, 420, 9, false);
    const b = webmercatorTileBounds(10, 838, 420);
    for (let r = 0; r < 9; r++) {
      const lat = b.north + (b.south - b.north) * (r / 8);
      const h = heightOf(mesh.positions, r * 9 + 3);
      if (lat > 30) expect(Math.abs(h)).toBeLessThan(1.0);
      else expect(Math.abs(h - 500)).toBeLessThan(1.0);
    }
  });
});

// ── 修改器工厂的数值正确性 ───────────────────────────────────────────────────

describe('TerrainHeightModifier 工厂', () => {
  // 凹 L 形（同 tests/terrainModification.spec.ts）
  const concaveL: [number, number][] = [
    [114.0, 30.0], [114.01, 30.0], [114.01, 30.005], [114.005, 30.005], [114.005, 30.01], [114.0, 30.01],
  ];
  const base = (lon: number, lat: number): number => 500 + 100 * Math.sin(lon * 50) * Math.cos(lat * 40);

  it('压平：区域内 = 目标；羽化带按 smoothstep 混合；硬边区外 = 原高程', () => {
    const rect = rectPolygon(114.0, 30.0, 114.01, 30.01);
    const TARGET0 = 300;
    const FEATHER = 111; // 米
    const hard = createModificationHeightModifier([{ id: 'a', polygon: rect, targetHeight: TARGET0 }]);
    const soft = createModificationHeightModifier([{ id: 'a', polygon: rect, targetHeight: TARGET0, featherMeters: FEATHER }]);

    const b0 = base(114.005, 30.005);
    expect(hard(114.005, 30.005, b0)).toBe(TARGET0);
    expect(soft(114.005, 30.005, b0)).toBe(TARGET0);
    // 凹多边形：两臂都压平，缺口处不动
    const lMod = createModificationHeightModifier([{ id: 'l', polygon: concaveL, targetHeight: TARGET0 }]);
    const bl = base(114.002, 30.002);
    expect(lMod(114.002, 30.002, bl)).toBe(TARGET0);   // 下臂
    expect(lMod(114.002, 30.008, bl)).toBe(TARGET0);   // 左上臂
    expect(lMod(114.008, 30.008, bl)).toBe(bl);        // 缺口
    // 硬边：区外一点不动
    expect(hard(114.0105, 30.005, 777)).toBe(777);
    // 羽化：区外半程处 smoothstep(0.5) = 0.5 → 目标与原高程的中点。经度差折算米数
    // 要乘 cos(纬度)（管理器用平均半径的局部平面近似，同式反解采样点）。
    const mPerDegLon = 6371008.8 * (Math.PI / 180) * Math.cos(30.005 * Math.PI / 180);
    const halfLon = 114.01 + (FEATHER / 2) / mPerDegLon;
    const half = soft(halfLon, 30.005, 777);
    expect(Math.abs(half - (TARGET0 + 777) / 2)).toBeLessThan(1.5);
    // 羽化带外 = 原高程
    expect(soft(114.01 + (FEATHER * 1.5) / mPerDegLon, 30.005, 777)).toBe(777);
    // 羽化带上靠近边界处几乎 = 目标
    const near = soft(114.01 + 2 / mPerDegLon, 30.005, 777);
    expect(near).toBeLessThan(TARGET0 + 2);
  });

  it('开挖：区域内压到坑底、硬边（忽略羽化）', () => {
    const rect = rectPolygon(114.0, 30.0, 114.01, 30.01);
    const dig = createModificationHeightModifier([{ id: 'pit', kind: 'excavate', polygon: rect, targetHeight: 120, featherMeters: 500 }]);
    expect(dig(114.005, 30.005, 800)).toBe(120);
    expect(dig(114.0105, 30.005, 777)).toBe(777); // 紧贴区外仍是原高程（没有羽化）
  });

  it('多区域按表顺序套用（后一个覆盖前一个）；enabled:false 不参与；空表恒等', () => {
    const a = rectPolygon(114.0, 30.0, 114.01, 30.01);
    const b = rectPolygon(114.005, 30.005, 114.015, 30.015);
    const mod = createModificationHeightModifier([
      { id: 'a', polygon: a, targetHeight: 200 },
      { id: 'b', polygon: b, targetHeight: 400 },
    ]);
    expect(mod(114.0075, 30.0075, 900)).toBe(400); // 同时在 a、b 内 → 后者胜
    expect(mod(114.002, 30.002, 900)).toBe(200);
    expect(mod(114.012, 30.012, 900)).toBe(400);
    expect(mod(114.016, 30.016, 900)).toBe(900);
    const disabled = createModificationHeightModifier([
      { id: 'a', polygon: a, targetHeight: 200, enabled: false },
    ]);
    expect(disabled(114.005, 30.005, 900)).toBe(900);
    expect(collectModifierBounds([{ id: 'a', polygon: a, targetHeight: 200, enabled: false }])).toBeNull();
    const empty = createModificationHeightModifier([]);
    expect(empty(114.0, 30.0, 55)).toBe(55);
    expect(collectModifierBounds([])).toBeNull();
  });

  it('包围盒预筛与直接求值逐位相同（随机 3000 点）', () => {
    const regions: TerrainHeightRegion[] = [
      { id: 'l', polygon: concaveL, targetHeight: 250, featherMeters: 220 },
      { id: 'r', polygon: rectPolygon(114.012, 30.002, 114.02, 30.012), targetHeight: 480 },
    ];
    const manager = new TerrainFlattenManager();
    const mod = createModificationHeightModifier(regions, { manager });
    let state = 12345;
    const rand = (): number => {
      state = (state * 1103515245 + 12345) & 0x7fffffff;
      return state / 0x7fffffff;
    };
    let hits = 0;
    for (let i = 0; i < 3000; i++) {
      const lon = 113.98 + rand() * 0.05;
      const lat = 29.99 + rand() * 0.03;
      const h = 100 + rand() * 900;
      const direct = manager.sampleModifiedHeight(lon, lat, () => h);
      const actual = mod(lon, lat, h);
      expect(Object.is(actual, direct)).toBe(true);
      if (actual !== h) hits++;
    }
    expect(hits).toBeGreaterThan(100); // 确实覆盖到了区域内部
    // 非有限入参：原始高程原样返回（不进区域判定）
    expect(mod(Number.NaN, 30, 5)).toBe(5);
    expect(mod(114, 30, Number.POSITIVE_INFINITY)).toBe(Number.POSITIVE_INFINITY);
    expect(Number.isNaN(mod(114, Number.NaN, Number.NaN))).toBe(true);
  });

  it('复用调用方的管理器：setTargetHeight / setEnabled 实时生效，addRegion 后预筛表自动重编', () => {
    const manager = new TerrainFlattenManager();
    const rect = rectPolygon(114.0, 30.0, 114.01, 30.01);
    const mod = createModificationHeightModifier([{ id: 'a', polygon: rect, targetHeight: 200 }], { manager });
    expect(manager.version).toBe(1);
    expect(mod(114.005, 30.005, 900)).toBe(200);
    manager.setTargetHeight('a', 333);
    expect(mod(114.005, 30.005, 900)).toBe(333);
    expect(manager.version).toBe(1); // 改参数不计版本
    manager.setEnabled('a', false);
    expect(mod(114.005, 30.005, 900)).toBe(900);
    manager.setEnabled('a', true);
    // 追加一个原先不在任何预筛盒里的区域 → 版本 +1 → 预筛表重编 → 新区域生效
    manager.addRegion({ id: 'c', polygon: rectPolygon(114.03, 30.03, 114.04, 30.04), targetHeight: 111 });
    expect(manager.version).toBe(2);
    expect(mod(114.035, 30.035, 900)).toBe(111);
    expect(collectModifierBounds([{ id: 'a', polygon: rect, targetHeight: 200 }])).not.toBeNull();
    manager.removeRegion('c');
    expect(manager.version).toBe(3);
    expect(mod(114.035, 30.035, 900)).toBe(900);
    manager.clear();
    expect(manager.version).toBe(4);
    manager.clear(); // 空表再清不计版本
    expect(manager.version).toBe(4);
  });

  it('collectModifierBounds：生效区域包围盒之并集，含羽化带外扩', () => {
    const b = collectModifierBounds([
      { id: 'a', polygon: rectPolygon(114.0, 30.0, 114.01, 30.01), targetHeight: 200 },
      { id: 'b', polygon: rectPolygon(114.012, 30.004, 114.02, 30.012), targetHeight: 200, enabled: false },
      { id: 'c', polygon: rectPolygon(114.015, 30.014, 114.018, 30.016), targetHeight: 200 },
    ])!;
    expect(b).toEqual({ west: 114.0, south: 30.0, east: 114.018, north: 30.016 });
    const feathered = collectModifierBounds([
      { id: 'a', polygon: rectPolygon(114.0, 30.0, 114.01, 30.01), targetHeight: 200, featherMeters: 1110 },
    ])!;
    // 1110 m ≈ 0.01°，再乘 1.2 余量 → 约 0.012°
    expect(feathered.west).toBeCloseTo(113.988, 2);
    expect(feathered.north).toBeCloseTo(30.022, 2);
    // 跨极 / 反经线夹到全球范围
    const polar = collectModifierBounds([
      { id: 'p', polygon: rectPolygon(10, 89.99, 10.01, 89.995), targetHeight: 0, featherMeters: 50000 },
    ])!;
    expect(polar.north).toBe(90);
    expect(polar.south).toBeLessThan(89.9);
  });

  it('composeHeightModifiers：顺序串联、跳过 null、空组合为 null、非法项抛错', () => {
    const dbl = (lon: number, lat: number, h: number): number => { void lon; void lat; return h * 2; };
    const add10 = (_lon: number, _lat: number, h: number): number => h + 10;
    const composed = composeHeightModifiers(dbl, null, add10, undefined)!;
    expect(composed(1, 2, 5)).toBe(20); // 5×2 再 +10
    expect(composed(1, 2, 5)).not.toBe(30); // 不是先 +10 再 ×2
    expect(composeHeightModifiers(null, undefined)).toBeNull();
    expect(composeHeightModifiers(dbl)).toBe(dbl);
    expect(() => composeHeightModifiers(7 as unknown as () => number)).toThrow(TypeError);
  });

  it('createExaggerationModifier：ref + (h − ref) × factor；factor 1 恒等；非法入参抛错', () => {
    const ex = createExaggerationModifier(2.5, 100);
    expect(ex(0, 0, 180)).toBe(300);
    expect(ex(0, 0, 100)).toBe(100);
    const zero = createExaggerationModifier(0, 100);
    expect(zero(0, 0, 999)).toBe(100);
    const id = createExaggerationModifier(1, 100);
    expect(id(0, 0, 123.456)).toBe(123.456);
    // 非有限原始高程原样返回（交给地形层的防护处理）
    expect(Number.isNaN(id(0, 0, Number.NaN))).toBe(true);
    expect(Number.isNaN(createExaggerationModifier(2)(0, 0, Number.NaN))).toBe(true);
    expect(() => createExaggerationModifier(-1)).toThrow(Error);
    expect(() => createExaggerationModifier(Number.NaN)).toThrow(Error);
    expect(() => createExaggerationModifier(2, Number.POSITIVE_INFINITY)).toThrow(Error);
  });

  it('入参校验：区域表 / kind / 管理器类型不合法抛 TypeError，多边形不合法抛管理器的错', () => {
    expect(() => createModificationHeightModifier(null as unknown as TerrainHeightRegion[])).toThrow(TypeError);
    expect(() => createModificationHeightModifier([null as unknown as TerrainHeightRegion])).toThrow(TypeError);
    expect(() => createModificationHeightModifier([
      { id: 'x', polygon: rectPolygon(0, 0, 1, 1), targetHeight: 1, kind: 'bomb' as unknown as 'flatten' },
    ])).toThrow(TypeError);
    expect(() => createModificationHeightModifier([], { manager: {} as TerrainFlattenManager })).toThrow(TypeError);
    expect(() => createModificationHeightModifier([{ id: 'x', polygon: [], targetHeight: 1 }])).toThrow(/at least 3/);
    expect(() => createModificationHeightModifier([{ id: 'x', polygon: rectPolygon(0, 0, 1, 1), targetHeight: Number.NaN }])).toThrow(/finite/);
    expect(() => createModificationHeightModifier([{ id: '', polygon: rectPolygon(0, 0, 1, 1), targetHeight: 1 }])).toThrow(/id/);
    expect(() => collectModifierBounds([{ id: 'x', polygon: [[0, Number.NaN], [1, 0], [1, 1]], targetHeight: 1 }])).toThrow(/non-finite/);
    // 半写入防护：靠后的区域不合法时，调用方的管理器一个都不写入
    const manager = new TerrainFlattenManager();
    expect(() => createModificationHeightModifier([
      { id: 'ok', polygon: rectPolygon(0, 0, 1, 1), targetHeight: 1 },
      { id: 'bad', polygon: [[0, 0], [1, 1]], targetHeight: 1 },
    ], { manager })).toThrow(/at least 3/);
    expect(manager.listRegions()).toHaveLength(0);
  });
});

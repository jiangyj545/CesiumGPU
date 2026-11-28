/**
 * gridSampleFastPath.spec.ts – 规则格网瓦片的高程采样 O(1) 直查（2026-11-28 第三轮）。
 *
 * 背景：`TerrainLayer._sampleMeshHeight` 原先对网格全部三角形线性扫描、返回第一个含
 * 该点的重心插值高——ArcGIS 的 LERC 瓦片一块 257×257 格网 = 13 万个三角形，单次
 * `sampleRenderedHeight` 0.2–2.5 毫秒；贴地加密每 500 ms 重建一次、每次成千上万次采样，
 * 多边形建几何因此失控（14 页首建 12 秒、换机位后重建 480 秒）。
 *
 * 修复：`triangulateHeightGrid`（LERC / Terrarium 共用）给网格打 `heightGrid = { rows, cols }`；
 * `_sampleMeshHeight` 对带 `heightGrid` 的网格由 (lon, lat) 直接算出所在格，只按索引顺序测
 * 它及 8 邻格的三角形（`_sampleHeightGrid`），未命中再退回线性扫描。两条路径对同一个
 * 三角形的判定是同一份算术（`barycentricMeshHeight`），所以结果必须逐位相同。
 *
 * 本 spec 用 `triangulateHeightGrid` 造一块 9×9 格网的 webmercator 瓦片，建两个除
 * `heightGrid` 外完全相同的层（快路径 / 把 `heightGrid` 删掉强制走旧扫描），对一批点
 * 逐个比较：
 *   (a) `triangulateHeightGrid` 输出带 `heightGrid`；
 *   (b) `sampleHeight`：格内 / 格边 / 格点 / 瓦片边缘与四角 / 格线两侧 1e-7°（重心容差带）/
 *       固定种子随机点 / 非有限输入——直查与扫描 `Object.is` 逐位相同，且直查确实被走到；
 *   (c) `sampleRenderedHeight`（渲染集命中图元，直接调 `_sampleMeshHeight`）：同样逐位相同；
 *   (d) `heightGrid` 缺省 → 不走直查（旧路径原样）。
 */
import { describe, it, expect, vi, afterEach } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { TerrainLayer } from '../../src/terrain/TerrainLayer';
import type { TerrainProvider, TerrainMeshData } from '../../src/terrain/TerrainProvider';
import { webmercatorTileBounds } from '../../src/terrain/TerrainProvider';
import { triangulateHeightGrid } from '../../src/terrain/TerrariumProvider';

/** WGS84 semi-major axis（米）。 */
const SEMI_MAJOR = 6378137.0;
/** 格网边长（顶点数）：9×9 = 8×8 格 = 128 个三角形，小到能手工核对位置。 */
const GRID = 9;
/** z10 webmercator 瓦片（约 109.7–110.0°E / 29.8–30.2°N）。 */
const TILE = { z: 10, x: 824, y: 422 };
/**
 * 高程断言容差（米）：顶点由 f32 位置反解经纬高（量化 < 0.5 m），格内点是网格的线性
 * 插值、与解析高度场差一个格内的二阶项（< 0.5 m），合起来留 2 m。只用来证明采样
 * 确实命中了网格、数值合理；两条路径的一致性另有逐位比较。
 */
const HEIGHT_TOLERANCE_M = 2;

const bounds = webmercatorTileBounds(TILE.z, TILE.x, TILE.y);
/** 与 `triangulateHeightGrid` 相同的行列公式：行 0 = 北边。 */
const lonAt = (c: number): number => bounds.west + (bounds.east - bounds.west) * (c / (GRID - 1));
const latAt = (r: number): number => bounds.north + (bounds.south - bounds.north) * (r / (GRID - 1));

/** 已知高度场（米）：平滑、在瓦片内有几百米起伏。 */
function heightAt(lon: number, lat: number): number {
  return 1200 + 300 * Math.sin(3 * lon) * Math.cos(2 * lat) + 50 * (lon - bounds.west);
}

function buildHeights(): Float32Array {
  const heights = new Float32Array(GRID * GRID);
  for (let r = 0; r < GRID; r++) {
    for (let c = 0; c < GRID; c++) heights[r * GRID + c] = heightAt(lonAt(c), latAt(r));
  }
  return heights;
}

/** 可复现的均匀随机数（mulberry32，固定种子）。 */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 采样点集合：覆盖格内、格边、格点、瓦片边缘、容差带、随机点与非法输入。 */
function samplePoints(): [number, number][] {
  const pts: [number, number][] = [];
  const last = GRID - 1;
  // 格内（两种不同位置的内部点）
  for (let r = 0; r < last; r++) {
    for (let c = 0; c < last; c++) {
      pts.push([lonAt(c + 0.37), latAt(r + 0.61)]);
      pts.push([lonAt(c + 0.5), latAt(r + 0.5)]);
    }
  }
  // 竖向格线（经度恰为格点列）与横向格线（纬度恰为格点行）
  for (let k = 1; k < last; k++) {
    for (let j = 0; j < last; j++) {
      pts.push([lonAt(k), latAt(j + 0.5)]);
      pts.push([lonAt(j + 0.5), latAt(k)]);
    }
  }
  // 格点
  for (let r = 0; r < GRID; r++) {
    for (let c = 0; c < GRID; c++) pts.push([lonAt(c), latAt(r)]);
  }
  // 瓦片四边（含四角）
  for (let i = 0; i <= 10; i++) {
    const f = i / 10;
    pts.push([lonAt(f * last), bounds.south]);
    pts.push([lonAt(f * last), bounds.north]);
    pts.push([bounds.west, latAt(f * last)]);
    pts.push([bounds.east, latAt(f * last)]);
  }
  // 格线两侧 1e-7°：重心容差（−2e-3）会把命中区向外扩，这些点可能被索引更靠前的邻格先命中
  for (let k = 1; k < last; k++) {
    pts.push([lonAt(k) + 1e-7, latAt(3.5)], [lonAt(k) - 1e-7, latAt(3.5)]);
    pts.push([lonAt(4.5), latAt(k) + 1e-7], [lonAt(4.5), latAt(k) - 1e-7]);
    pts.push([lonAt(k) + 1e-7, latAt(k)], [lonAt(k) - 1e-7, latAt(k) - 1e-7]);
  }
  // 随机点
  const rand = mulberry32(20261128);
  for (let i = 0; i < 200; i++) {
    pts.push([
      bounds.west + rand() * (bounds.east - bounds.west),
      bounds.south + rand() * (bounds.north - bounds.south),
    ]);
  }
  // 非有限输入：两条路径都不得命中（sampleHeight 返回 0）
  pts.push([Number.NaN, Number.NaN], [bounds.west, Number.NaN]);
  return pts;
}

/** 按键返回预置网格的桩 provider（webmercator 方案）；`coverage` 给出选择级覆盖剪枝。 */
class ScriptedProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = TILE.z;
  readonly tilingScheme = 'webmercator' as const;
  readonly meshes = new Map<string, TerrainMeshData>();
  coverage: ((z: number, x: number, y: number) => boolean) | null = null;

  async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
    return this.meshes.get(`${z}/${x}/${y}`) ?? null;
  }

  getTileDataAvailable(z: number, x: number, y: number): boolean {
    return this.meshes.has(`${z}/${x}/${y}`);
  }

  isTileInCoverage(z: number, x: number, y: number): boolean {
    return this.coverage === null ? true : this.coverage(z, x, y);
  }

  destroy(): void { /* nothing */ }
}

const key = (t: { z: number; x: number; y: number }): string => `${t.z}/${t.x}/${t.y}`;

/** 覆盖 = TILE 的祖先链 + 它自己（没有兄弟 / 其它后代），近景渲染集就只有 TILE。 */
const chainOfTile = (z: number, x: number, y: number): boolean =>
  z <= TILE.z && (TILE.x >> (TILE.z - z)) === x && (TILE.y >> (TILE.z - z)) === y;

/** `ensureRegion` 的 bounds：恰好覆盖这一块瓦片（东 / 北边界取 floor 会把边界点归入下一块，须内缩）。 */
const INSET = { west: bounds.west, south: bounds.south, east: bounds.east - 1e-9, north: bounds.north - 1e-9 };

/**
 * 建层：网格由 `triangulateHeightGrid` 产出；`fast = false` 时删掉 `heightGrid`，强制走
 * 原来的线性扫描。相机俯视瓦片中心、SSE 阈值 2.0 / 视口 1080（与 sampleRenderedHeight.spec
 * 同一组标定：0.01 高细化到 z10 = maximumLevel 停下）。
 */
function makeLayer(fast: boolean): { layer: TerrainLayer; update: () => void; pump: (n: number) => Promise<void> } {
  const provider = new ScriptedProvider();
  const mesh = triangulateHeightGrid(buildHeights(), GRID, TILE.z, TILE.x, TILE.y);
  if (!fast) delete mesh.heightGrid;
  provider.meshes.set(key(TILE), mesh);
  provider.coverage = chainOfTile;
  const layer = new TerrainLayer({ provider, maximumLevel: TILE.z, maximumScreenSpaceError: 2.0 });
  const camera = new Camera();
  const update = (): void => layer.update(camera, 1080);
  /** 泵 `frames` 帧：每帧 update 前先冲刷 microtask（上一帧发起的请求在下一帧之前落地）。 */
  const pump = async (frames: number): Promise<void> => {
    for (let f = 0; f < frames; f++) {
      await new Promise(resolve => setTimeout(resolve, 0));
      update();
    }
  };
  const center = { lon: (bounds.west + bounds.east) / 2, lat: (bounds.south + bounds.north) / 2 };
  camera.setView({ destination: { lon: center.lon, lat: center.lat, height: 0.01 * SEMI_MAJOR } });
  return { layer, update, pump };
}

/** 近景泵到渲染集含 TILE 自己的网格就位，再稳几帧。 */
async function settleTile(layer: TerrainLayer, update: () => void, pump: (n: number) => Promise<void>): Promise<void> {
  await vi.waitFor(() => {
    update();
    expect(layer.renderTiles.some(t => t.z === TILE.z && t.x === TILE.x && t.y === TILE.y)).toBe(true);
  }, { timeout: 5000 });
  await pump(6);
}

/** 白盒：直查私有方法在这次建层上被调用的次数监视。 */
function spyFastPath(layer: TerrainLayer) {
  return vi.spyOn(
    layer as unknown as { _sampleHeightGrid: (...args: unknown[]) => number | null },
    '_sampleHeightGrid',
  );
}

afterEach(() => {
  vi.restoreAllMocks();
});

// ── (a) heightGrid ───────────────────────────────────────────────────────────

describe('(a) triangulateHeightGrid 给网格打 heightGrid', () => {
  it('9×9 格网 → { rows: 9, cols: 9 }；顶点 / 三角形排布与直查公式一致', () => {
    const mesh = triangulateHeightGrid(buildHeights(), GRID, TILE.z, TILE.x, TILE.y);
    expect(mesh.heightGrid).toEqual({ rows: GRID, cols: GRID });
    expect(mesh.positions).toHaveLength(GRID * GRID * 3);
    expect(mesh.indices).toHaveLength((GRID - 1) * (GRID - 1) * 6);
    // 格 (r, c) = (2, 3) 的两个三角形从索引 (2·8 + 3)·6 = 138 起：a = 2·9 + 3 = 21、b = 30、d = 22、e = 31
    const i = (2 * (GRID - 1) + 3) * 6;
    expect(Array.from(mesh.indices.slice(i, i + 6))).toEqual([21, 30, 22, 30, 31, 22]);
  });
});

// ── (b) sampleHeight 逐位相同 ────────────────────────────────────────────────

describe('(b) sampleHeight：直查与线性扫描逐位相同', () => {
  it('格内 / 格边 / 格点 / 瓦片边缘 / 容差带 / 随机点 / 非有限输入', async () => {
    const fast = makeLayer(true);
    const slow = makeLayer(false);
    // 只灌缓存、不经渲染集：`ensureRegion` 在 bounds 内取 z10 瓦片。
    await fast.layer.ensureRegion(INSET, TILE.z);
    await slow.layer.ensureRegion(INSET, TILE.z);
    expect(fast.layer.getMesh(TILE.z, TILE.x, TILE.y)?.heightGrid).toEqual({ rows: GRID, cols: GRID });
    expect(slow.layer.getMesh(TILE.z, TILE.x, TILE.y)?.heightGrid).toBeUndefined();

    const fastPath = spyFastPath(fast.layer);
    const slowPath = spyFastPath(slow.layer);
    const pts = samplePoints();
    let compared = 0;
    let nonZero = 0;
    for (const [lon, lat] of pts) {
      const a = fast.layer.sampleHeight(lon, lat);
      const b = slow.layer.sampleHeight(lon, lat);
      expect(Object.is(a, b), `sampleHeight(${lon}, ${lat})：直查 ${a} vs 扫描 ${b}`).toBe(true);
      compared++;
      if (a !== 0) nonZero++;
    }
    expect(compared).toBe(pts.length);
    expect(nonZero).toBeGreaterThan(0.9 * pts.length); // 自检：绝大多数点确实命中了网格（不是 0 === 0）
    expect(fastPath.mock.calls.length).toBeGreaterThan(0);  // 直查被走到
    expect(slowPath.mock.calls.length).toBe(0);             // 没有 heightGrid → 不走直查
  });

  it('数值正确：格内点的高度 ≈ 解析高度场（f32 顶点反解 + 格内线性插值，容差 2 米）', async () => {
    const fast = makeLayer(true);
    await fast.layer.ensureRegion(INSET, TILE.z);
    for (let r = 0; r < GRID - 1; r++) {
      for (let c = 0; c < GRID - 1; c++) {
        const lon = lonAt(c + 0.37);
        const lat = latAt(r + 0.61);
        expect(
          Math.abs(fast.layer.sampleHeight(lon, lat) - heightAt(lon, lat)),
          `格 (${r}, ${c}) 内点的高程`,
        ).toBeLessThan(HEIGHT_TOLERANCE_M);
      }
    }
  });
});

// ── (c) sampleRenderedHeight 逐位相同 ────────────────────────────────────────

describe('(c) sampleRenderedHeight：渲染集命中图元时直查与线性扫描逐位相同', () => {
  it('近景渲染集 = TILE 自己的网格；两条路径对全部采样点逐位相同，直查被走到', async () => {
    const fast = makeLayer(true);
    const slow = makeLayer(false);
    await settleTile(fast.layer, fast.update, fast.pump);
    await settleTile(slow.layer, slow.update, slow.pump);
    expect(fast.layer.renderTiles.map(t => key(t))).toEqual([key(TILE)]);
    expect(slow.layer.renderTiles.map(t => key(t))).toEqual([key(TILE)]);

    const fastPath = spyFastPath(fast.layer);
    const slowPath = spyFastPath(slow.layer);
    const pts = samplePoints();
    for (const [lon, lat] of pts) {
      const a = fast.layer.sampleRenderedHeight(lon, lat);
      const b = slow.layer.sampleRenderedHeight(lon, lat);
      expect(Object.is(a, b), `sampleRenderedHeight(${lon}, ${lat})：直查 ${a} vs 扫描 ${b}`).toBe(true);
    }
    expect(fastPath.mock.calls.length).toBeGreaterThan(0);
    expect(slowPath.mock.calls.length).toBe(0);
    // 与 sampleHeight 同一张网格 → 同样的值（渲染集里只有它）
    const centre = fast.layer.sampleRenderedHeight((bounds.west + bounds.east) / 2, (bounds.south + bounds.north) / 2);
    expect(Math.abs(centre - heightAt((bounds.west + bounds.east) / 2, (bounds.south + bounds.north) / 2))).toBeLessThan(HEIGHT_TOLERANCE_M);
  });
});

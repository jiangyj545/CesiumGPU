import { describe, it, expect } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { TerrainLayer } from '../../src/terrain/TerrainLayer';
import { geographicTileBounds } from '../../src/terrain/TerrainProvider';
import type {
  TerrainProvider,
  TerrainMeshData,
  TerrainTilingScheme,
} from '../../src/terrain/TerrainProvider';

/**
 * TerrainLayer 的全局 SSE 缩放系数 `sseScale`（自动画质第 ① 波第 1 步：SSE 系数通路；
 * 设计文档 `.omc/plans/tier3/wave1-auto-quality.md` §4.4 / §6.4 E1）。
 *
 * 大白话：引擎挑地形瓦片有一个「够不够细」的松紧标准，这个系数把标准整体放大——
 * 系数越大越容易觉得「够细了」，于是少细分、少下载、少画；系数为 1 就是原来的标准。
 *
 * 专业版：SSE（screen space error，屏幕空间误差 = 一个网格采样在屏幕上占几个像素）
 * 只在**比较阈值**上乘系数（`entry.sse > _maximumScreenSpaceError × _sseScale`），SSE
 * 本身不动——系数为 1 时 `x × 1` 精确，缺省路径逐位不变。星下点链上 SSE 约每升一级
 * 减半，所以阈值 × 4 ≈ 少细分 2 级。
 *
 * 期望值全部按 `_getVolume` + `_selectTiles` 的公式手算，测试内另独立转写一份算术模型
 * （`nadirChainSse`）交叉核对，没有靠改源码试跑得到。
 */

/** WGS84 半长轴（米）——机位高度换算基准。 */
const SEMI_MAJOR = 6378137.0;
/** 星下点（度）。 */
const LON = 110.9;
const LAT = 32.0;
/**
 * 视口高（px）：取 540 让选中集保持在一两百块（加载快、远低于每帧细分预算 512）；
 * SSE 与视口高成正比，停层随之浅一级，但各临界 SSE 离阈值的相对余量不变。
 */
const VIEWPORT_HEIGHT = 540;
const MAX_LEVEL = 12;
/** TerrainLayer 私有常量（测试按语义取值）：SSE 分母 = quantized-mesh 的 65×65 采样网格。 */
const TERRAIN_TILE_SIZE = 65;
/** WGS84 极半径比 b/a（与 TerrainLayer 的 WGS84_POLAR_RATIO 同值）。 */
const WGS84_POLAR_RATIO = 6356752.3142 / 6378137.0;
/** TerrainLayer 私有常量 RENDER_MEMBERSHIP_HYSTERESIS_FRAMES = 3：渲染集成员进出都要连续 3 帧一致。 */
const MEMBERSHIP_HYSTERESIS_FRAMES = 3;
/** 离地高度（米）：200 km 天底机位，星下点链 z9 ≈ 1.40 > 1、z10 ≈ 0.70 ≤ 1（见用例内手算）。 */
const CAMERA_HEIGHT_M = 200_000;

/** 占位最小网格（选层 / 渲染集链路只要非 null 即可，不采样）。 */
function stubMesh(): TerrainMeshData {
  return {
    positions: new Float32Array([1, 0, 0, 0, 0.6, 0, 0, 0, 0.6]),
    indices: new Uint16Array([0, 1, 2]),
    minHeight: 0,
    maxHeight: 0,
    center: [0, 0, 0],
  };
}

/** 地理切片桩 provider（全部有数据、同步落地）。 */
class StubProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = MAX_LEVEL;
  readonly tilingScheme: TerrainTilingScheme = 'geographic';

  async requestTileGeometry(): Promise<TerrainMeshData | null> {
    return stubMesh();
  }

  getTileDataAvailable(): boolean {
    return true;
  }
}

/** 天底机位（只给 destination → 相机正对地心）。 */
function nadirCamera(): Camera {
  const camera = new Camera();
  camera.setView({ destination: { lon: LON, lat: LAT, height: CAMERA_HEIGHT_M } });
  return camera;
}

/** WGS84 归一化地表点（与 TerrainLayer 的 ecefSurfacePoint 同式）。 */
function surfacePoint(latDeg: number, lonDeg: number): Cartesian3 {
  const rad = Math.PI / 180;
  const e2 = 1 - WGS84_POLAR_RATIO * WGS84_POLAR_RATIO;
  const sinLat = Math.sin(latDeg * rad);
  const cosLat = Math.cos(latDeg * rad);
  const n = 1 / Math.sqrt(1 - e2 * sinLat * sinLat);
  return new Cartesian3(
    n * cosLat * Math.cos(lonDeg * rad),
    n * cosLat * Math.sin(lonDeg * rad),
    n * (1 - e2) * sinLat,
  );
}

/** 含星下点的 level 级 geographic 瓦片（TMS south-up；坐标换算与 TerrainLayer._tilesInBounds 同式）。 */
function nadirTile(level: number): { z: number; x: number; y: number } {
  const cols = 2 ** (level + 1);
  const rows = 2 ** level;
  return {
    z: level,
    x: Math.min(cols - 1, Math.max(0, Math.floor(((LON + 180) / 360) * cols))),
    y: Math.min(rows - 1, Math.max(0, Math.floor(((LAT + 90) / 180) * rows))),
  };
}

/** 星下点链上 level 级瓦片的 SSE（与 _getVolume + _selectTiles 同式，独立转写）。 */
function nadirChainSse(camera: Camera, level: number): number {
  const tile = nadirTile(level);
  const b = geographicTileBounds(tile.z, tile.x, tile.y);
  const centerLat = (b.south + b.north) / 2;
  const centerLon = (b.west + b.east) / 2;
  const rad = Math.PI / 180;
  const worldSize = Math.max(
    (b.east - b.west) * rad * Math.cos(centerLat * rad),
    (b.north - b.south) * rad,
  ) * WGS84_POLAR_RATIO;
  const distance = Math.max(Cartesian3.distance(camera.position, surfacePoint(centerLat, centerLon)), 1e-3);
  const tanHalfFov = Camera.tanHalfFovXY(camera.frustum.fov, camera.frustum.aspectRatio).y;
  return (worldSize / TERRAIN_TILE_SIZE) * (VIEWPORT_HEIGHT / (distance * 2 * tanHalfFov));
}

/**
 * 星下点链的停层：沿链自粗到细第一个 SSE ≤ 阈值的层级（它上面的层级 SSE 都 > 阈值 →
 * 被细分，它自己入选、不再往下）。
 */
function nadirStopLevel(camera: Camera, threshold: number): number {
  for (let level = 1; level <= MAX_LEVEL; level++) {
    if (nadirChainSse(camera, level) <= threshold) return level;
  }
  return MAX_LEVEL;
}

/** 渲染集里覆盖 `(lon, lat)` 的最深瓦片（未命中 = undefined）。 */
function findTileAt(
  tiles: ReadonlyArray<{ z: number; x: number; y: number }>,
  lon: number,
  lat: number,
): { z: number; x: number; y: number } | undefined {
  let best: { z: number; x: number; y: number } | undefined;
  for (const t of tiles) {
    const b = geographicTileBounds(t.z, t.x, t.y);
    if (
      lon >= b.west && lon <= b.east &&
      lat >= b.south && lat <= b.north &&
      (best === undefined || t.z > best.z)
    ) {
      best = t;
    }
  }
  return best;
}

/**
 * 泵 update 直到「选中块全部落地、在途清零、渲染集 = 选中集」连续 hold 帧成立。
 * 渲染集成员进出都要连续 MEMBERSHIP_HYSTERESIS_FRAMES 帧一致才生效——换系数后
 * 必须多泵几帧再读层级（选中块数 `stats.selectedTiles` 是同步的，不受滞回影响）。
 */
async function pumpSettled(layer: TerrainLayer, camera: Camera, hold = 2 * MEMBERSHIP_HYSTERESIS_FRAMES): Promise<void> {
  let stable = 0;
  for (let frame = 0; frame < 400 && stable < hold; frame++) {
    layer.update(camera, VIEWPORT_HEIGHT);
    await new Promise((resolve) => setTimeout(resolve, 0));
    const stats = layer.stats;
    stable = stats.inFlightRequests === 0 && stats.renderTiles === stats.selectedTiles ? stable + 1 : 0;
  }
  const stats = layer.stats;
  expect(stats.inFlightRequests, '泵完后不应再有在途请求').toBe(0);
  expect(stats.renderTiles, '泵完后渲染集应与选中集一致').toBe(stats.selectedTiles);
}

describe('TerrainLayer 全局 SSE 缩放系数 sseScale（自动画质通路）', () => {
  it('缺省 1；setSseScale：0 / -1 / NaN / ±Infinity → RangeError 且值不变；同值幂等', () => {
    const layer = new TerrainLayer({ provider: new StubProvider() });
    expect(layer.sseScale).toBe(1);
    for (const bad of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(() => layer.setSseScale(bad), `sseScale=${String(bad)}`).toThrow(RangeError);
      expect(layer.sseScale, `非法值 ${String(bad)} 不得写入`).toBe(1);
    }
    layer.setSseScale(2.5);
    expect(layer.sseScale).toBe(2.5);
    layer.setSseScale(2.5); // 幂等：同值再设不变
    expect(layer.sseScale).toBe(2.5);
    layer.setSseScale(1);
    expect(layer.sseScale).toBe(1);
  });

  it('同一机位同一视口 1 → 4 → 1：选中块数先减后回原值；星下点停层按手算浅 2 级再复原', async () => {
    const camera = nadirCamera();

    // 手算（视口 540、离地 200 km，星下点链）：
    //   z7 ≈ 5.36  z8 ≈ 2.80  z9 ≈ 1.40  z10 ≈ 0.70  z11 ≈ 0.35（SSE 每级减半）
    // k = 1：z9 > 1 仍细分，z10 ≤ 1 → 停在 z10；
    // k = 4：z7 > 4 仍细分，z8 ≤ 4 → 停在 z8（阈值 × 4 ≈ 少细分 2 级）。
    expect(nadirStopLevel(camera, 1)).toBe(10);
    expect(nadirStopLevel(camera, 4)).toBe(8);
    // 前提自检：临界 SSE 离阈值都有 ≥ 20% 余量——结论不是踩线碰巧，也对浮点稳健
    expect(nadirChainSse(camera, 10)).toBeLessThan(0.8);
    expect(nadirChainSse(camera, 9)).toBeGreaterThan(1.2);
    expect(nadirChainSse(camera, 8)).toBeLessThan(3.2);
    expect(nadirChainSse(camera, 7)).toBeGreaterThan(4.8);

    // 并发放大：桩网格同步落地，一两帧内选中块全部到位，测试只花在滞回落定上
    const layer = new TerrainLayer({
      provider: new StubProvider(), maximumLevel: MAX_LEVEL, maxConcurrentRequests: 512,
    });

    // k = 1
    await pumpSettled(layer, camera);
    const selected1 = layer.stats.selectedTiles;
    expect(selected1).toBeGreaterThan(0);
    expect(findTileAt(layer.renderTiles, LON, LAT)?.z).toBe(10);

    // k = 4：阈值放大 → 选层变粗
    layer.setSseScale(4);
    await pumpSettled(layer, camera);
    const selected4 = layer.stats.selectedTiles;
    expect(selected4).toBeLessThan(selected1);
    expect(selected4).toBeGreaterThan(0);
    expect(findTileAt(layer.renderTiles, LON, LAT)?.z).toBe(8);

    // 回 k = 1：选中块数回原值、星下点停层复原（网格仍在 LRU，不用重新请求）
    layer.setSseScale(1);
    await pumpSettled(layer, camera);
    expect(layer.stats.selectedTiles).toBe(selected1);
    expect(findTileAt(layer.renderTiles, LON, LAT)?.z).toBe(10);
  });
});

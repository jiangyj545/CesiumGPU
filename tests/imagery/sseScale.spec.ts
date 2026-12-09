import { describe, it, expect } from 'vitest';
import { ImageryLayer } from '../../src/imagery/ImageryLayer';
import type { ImageryProvider } from '../../src/imagery/ImageryProvider';
import { TileKey } from '../../src/imagery/TileKey';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';

/**
 * ImageryLayer 的全局 SSE 缩放系数 `sseScale`（自动画质第 ① 波第 1 步：SSE 系数通路；
 * 设计文档 `.omc/plans/tier3/wave1-auto-quality.md` §4.4 / §6.4 E2）。
 *
 * 大白话：挑影像瓦片的「够不够清晰」标准被这个系数整体放大——系数越大越容易觉得
 * 「够清晰了」，于是少细分、少下载；系数为 1 就是原来的标准。另有一个给地形披覆用的
 * 「按阈值算停层」函数，它的阈值是调用方传进来的，本系数不直接改它。
 *
 * 专业版：SSE（screen space error，屏幕空间误差 = 一个纹素在屏幕上占几个像素）只在
 * **比较阈值**上乘系数（`sse > _maximumScreenSpaceError × _sseScale`），SSE 本身不动
 * ——系数为 1 时 `x × 1` 精确，缺省路径逐位不变。星下点链上 SSE 约每升一级减半，
 * 所以阈值 × 4 ≈ 少细分 2 级。`screenSpaceErrorLevel(tile, camera, vh, threshold)` 的
 * 行为不变：阈值仍是入参（Globe 传 `terrainDrapingScreenSpaceError × 系数`）。
 *
 * 期望值按 `_getVolume` + `_selectTiles` 的公式手算，测试内另独立转写一份算术模型
 * （`nadirChainSse`）交叉核对，没有靠改源码试跑得到。
 */

/** 站点（度）。 */
const SITE = { lon: 114.3, lat: 30.5 };
/** 视口高（px）：与仓库其它选层测试同款（`layer.update(camera, 1080)`）。 */
const VIEWPORT_HEIGHT = 1080;
const TILE_SIZE = 256;
const MAX_LEVEL = 18;
/** 四叉树根层级（公开静态常量 = 2；4×4 = 16 个根块）。 */
const ROOT_LEVEL = ImageryLayer.ROOT_LEVEL;
/** WGS84 极半径比 b/a（与 ImageryLayer 的 WGS84_POLAR_RATIO 同值）。 */
const WGS84_POLAR_RATIO = 6356752.3142 / 6378137.0;
/**
 * 离地高度（米）：180 km 天底机位。星下点链 z7 ≈ 5.27、z8 ≈ 2.64、z9 ≈ 1.37、
 * z10 ≈ 0.68（SSE 每级减半）——k = 1 停在 z10、k = 4 停在 z8，各临界值离阈值余量 ≥ 30%。
 */
const CAMERA_HEIGHT_M = 180_000;

/** 桩 provider：只给选层所需的元数据；requestTile 一律返回 null（不产出位图，不触碰 GPU）。 */
function stubProvider(): ImageryProvider {
  return {
    url: 'stub://sse-scale',
    maximumLevel: MAX_LEVEL,
    tileSize: TILE_SIZE,
    subdomains: [],
    ready: true,
    resolveUrl: (key: TileKey) => `stub://sse-scale/${key.key}`,
    requestTile: async () => null,
  };
}

/** 上传队列为空时 `update` 用不到 device（桩 provider 永不产出位图）。 */
const noDevice = {} as unknown as GPUDevice;

/** 天底机位（只给 destination → 相机正对地心；视口 1:1，纵向视场角 = 60°）。 */
function nadirCamera(): Camera {
  const camera = new Camera();
  camera.setView({ destination: { lon: SITE.lon, lat: SITE.lat, height: CAMERA_HEIGHT_M } });
  return camera;
}

/** 跑一帧选层，返回选中集（选层是纯几何、同步的，不需要等流送）。 */
function selectAt(layer: ImageryLayer, camera: Camera): readonly TileKey[] {
  layer.update(noDevice, camera, VIEWPORT_HEIGHT);
  return layer.selectedTiles;
}

/** 选中集里的最高层级（空集为 -1）。 */
function maxSelectedLevel(tiles: readonly TileKey[]): number {
  return tiles.reduce((highest, tile) => Math.max(highest, tile.level), -1);
}

/** 站点（相机正下方）在 level 级所在的 mercator 瓦片。 */
function nadirTile(level: number): TileKey {
  return new TileKey(
    level,
    TileKey.longitudeToTileX((SITE.lon * Math.PI) / 180, level),
    TileKey.latitudeToTileY((SITE.lat * Math.PI) / 180, level),
  );
}

/** WGS84 归一化地表点（与 ImageryLayer 的 surfacePosition 同式；入参是弧度）。 */
function surfacePoint(latitude: number, longitude: number): Cartesian3 {
  const e2 = 1 - WGS84_POLAR_RATIO * WGS84_POLAR_RATIO;
  const sinLat = Math.sin(latitude);
  const cosLat = Math.cos(latitude);
  const n = 1 / Math.sqrt(1 - e2 * sinLat * sinLat);
  return new Cartesian3(
    n * cosLat * Math.cos(longitude),
    n * cosLat * Math.sin(longitude),
    n * (1 - e2) * sinLat,
  );
}

/** 瓦片包围体的边长（归一化）：与 ImageryLayer._getVolume 同式。 */
function worldSizeOf(tile: TileKey): number {
  const rect = tile.rectangle();
  const centerLat = (rect.north + rect.south) / 2;
  const width = (rect.east - rect.west) * Math.cos(centerLat) * WGS84_POLAR_RATIO;
  const height = (rect.north - rect.south) * WGS84_POLAR_RATIO;
  return Math.max(width, height);
}

/** 瓦片中心到相机的距离（归一化，下限 1e-9 与 _selectTiles 同）。 */
function distanceTo(camera: Camera, tile: TileKey): number {
  const rect = tile.rectangle();
  const center = surfacePoint((rect.north + rect.south) / 2, (rect.west + rect.east) / 2);
  return Math.max(Cartesian3.distance(camera.position, center), 1e-9);
}

/** SSE（「一个纹素在屏幕上占几个像素」）：与 tileScreenSpaceError 同式，> 阈值就继续细分。 */
function sseFor(camera: Camera, tile: TileKey): number {
  const tanHalfFov = Camera.tanHalfFovXY(camera.frustum.fov, camera.frustum.aspectRatio).y;
  return (worldSizeOf(tile) / TILE_SIZE) * (VIEWPORT_HEIGHT / (distanceTo(camera, tile) * 2 * tanHalfFov));
}

/** 星下点链的停层：自粗到细第一个 SSE ≤ 阈值的层级（上面的层级都被细分，它自己入选）。 */
function nadirStopLevel(camera: Camera, threshold: number): number {
  for (let level = ROOT_LEVEL; level <= MAX_LEVEL; level++) {
    if (sseFor(camera, nadirTile(level)) <= threshold) return level;
  }
  return MAX_LEVEL;
}

/** `screenSpaceErrorLevel` 的手算期望：sse₀ ≤ 阈值 → 自身层级；否则再往下 ceil(log2(sse₀ / 阈值)) 级。 */
function expectedSseLevel(tile: TileKey, camera: Camera, threshold: number): number {
  const sse0 = sseFor(camera, tile);
  if (!(sse0 > threshold)) return Math.min(tile.level, MAX_LEVEL);
  return Math.min(tile.level + Math.ceil(Math.log2(sse0 / threshold)), MAX_LEVEL);
}

describe('ImageryLayer 全局 SSE 缩放系数 sseScale（自动画质通路）', () => {
  it('缺省 1；setSseScale：0 / -1 / NaN / ±Infinity → RangeError 且值不变；同值幂等', () => {
    const layer = new ImageryLayer({ provider: stubProvider(), maximumScreenSpaceError: 1 });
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

  it('同一机位同一视口 1 → 4 → 1：选中数先减后回原值、选中集逐块复原；最高选中层级按手算浅 2 级', () => {
    const camera = nadirCamera();

    // 手算（视口 1080、离地 180 km，星下点链）：z7 ≈ 5.27  z8 ≈ 2.64  z9 ≈ 1.37  z10 ≈ 0.68
    // k = 1：z9 > 1 仍细分，z10 ≤ 1 → 停在 z10；
    // k = 4：z7 > 4 仍细分，z8 ≤ 4 → 停在 z8（阈值 × 4 ≈ 少细分 2 级）。
    expect(nadirStopLevel(camera, 1)).toBe(10);
    expect(nadirStopLevel(camera, 4)).toBe(8);
    // 前提自检：临界 SSE 离阈值都有 ≥ 20% 余量——结论不是踩线碰巧，也对浮点稳健
    expect(sseFor(camera, nadirTile(10))).toBeLessThan(0.8);
    expect(sseFor(camera, nadirTile(9))).toBeGreaterThan(1.2);
    expect(sseFor(camera, nadirTile(8))).toBeLessThan(3.2);
    expect(sseFor(camera, nadirTile(7))).toBeGreaterThan(4.8);

    const layer = new ImageryLayer({ provider: stubProvider(), maximumScreenSpaceError: 1 });

    // k = 1
    const tiles1 = selectAt(layer, camera);
    expect(layer.stats.selectedTiles).toBe(tiles1.length);
    expect(tiles1.length).toBeGreaterThan(0);
    // 最高选中层级 = 手算停层 z10：同层其它块的 SSE 与星下点块最多只差「瓦片中心离星下点
    // 不超过半个瓦片对角线」带来的距离差（本机位 < 2%），而临界值离阈值余量 ≥ 20%
    // （见上方前提自检）⇒ 该层没有任何块越过阈值、细分不到更深层级
    expect(maxSelectedLevel(tiles1)).toBe(10);

    // k = 4：阈值放大 → 选层变粗
    layer.setSseScale(4);
    const tiles4 = selectAt(layer, camera);
    expect(tiles4.length).toBeLessThan(tiles1.length);
    expect(tiles4.length).toBeGreaterThan(0);
    expect(maxSelectedLevel(tiles4)).toBe(8);

    // 回 k = 1：选中集逐块复原（选层是确定性遍历，连顺序都相同）
    layer.setSseScale(1);
    const tiles1Again = selectAt(layer, camera);
    expect(tiles1Again.map((t) => t.key)).toEqual(tiles1.map((t) => t.key));
    expect(maxSelectedLevel(tiles1Again)).toBe(10);
  });

  it('screenSpaceErrorLevel 的阈值仍是调用方入参：不随 sseScale 变（披覆侧的放大由 Globe 乘好再传）', () => {
    const camera = nadirCamera();
    const layer = new ImageryLayer({ provider: stubProvider(), maximumScreenSpaceError: 1 });
    const tile = nadirTile(10);

    // 手算：L10 星下点块 sse₀ ≈ 0.68——阈值 0.5 时 sse₀ / 0.5 ≈ 1.36 → 再往下 1 级（L11）
    expect(layer.screenSpaceErrorLevel(tile, camera, VIEWPORT_HEIGHT, 0.5)).toBe(11);
    expect(expectedSseLevel(tile, camera, 0.5)).toBe(11);

    // 系数改成 4：同一入参阈值 → 结果不变（本字段不参与这个函数）
    layer.setSseScale(4);
    expect(layer.sseScale).toBe(4);
    expect(layer.screenSpaceErrorLevel(tile, camera, VIEWPORT_HEIGHT, 0.5)).toBe(11);

    // 地形披覆侧的放大由调用方完成：阈值 0.5 × 4 = 2 → sse₀ ≤ 2 → 停在自身层级（L10）
    expect(layer.screenSpaceErrorLevel(tile, camera, VIEWPORT_HEIGHT, 0.5 * 4)).toBe(10);
    expect(expectedSseLevel(tile, camera, 2)).toBe(10);
  });
});

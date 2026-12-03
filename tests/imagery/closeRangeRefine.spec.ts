import { describe, expect, it } from 'vitest';
import { ImageryLayer } from '../../src/imagery/ImageryLayer';
import type { ImageryProvider } from '../../src/imagery/ImageryProvider';
import { TileKey } from '../../src/imagery/TileKey';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';

/**
 * closeRangeRefine.spec.ts – 影像选层「距离下限」缺陷回归闸门。
 *
 * 根因：`ImageryLayer._selectTiles` 把相机到瓦片中心的距离钳成不小于 1e-3
 * （归一化，≈ 6.4 km）。相机贴近地面（几米 ~ 几百米）时每个瓦片都按
 * 「6.4 km 外」算屏幕空间误差（SSE = 屏幕上每个纹素占几个像素），层级被
 * 钉死在 ~L14（720 px 视口）/ L15（1080 px 视口），影像一片模糊。修复后
 * 下限只留 1e-9（≈ 6.4 mm，防零 / 防无穷大），近景一路细分到
 * provider.maximumLevel。
 *
 * 覆盖：
 * a. 50 m 正下方 / 7 m 斜视：最高选中层级 = provider.maximumLevel（18）；
 * b. 1000 km 高度：最高选中层级明显更低（≤ 10；手算 L7）；
 * c. 选中数上界：到顶（512）后不再细分，但栈内剩余瓦片照样入选（不留
 *    空洞），所以上界是 512 + 栈余量（≤ 63）而不是 512——含一个确实撞顶的
 *    机位（4K@DPR2 视口、300 m 低空斜视）；
 * d. 相机距瓦片中心 1e-9：不抛错、无 NaN、SSE 有限（下限确实在防零）；
 * e. 近景的祖先链预取不会让请求爆炸：在途数受 maxConcurrentRequests 约束；
 * f. 守卫自检：把下限按旧值 1e-3 在测试内独立复算，近景停层 = L14（720 px）
 *    / L15（1080 px）< 18，且真实选中集已越过这个层级——修复前 a 必红。
 *
 * 用例里的数值（L7、L14/L15、SSE ≈ 7.5e4 等）是按 `_selectTiles` /
 * `_getVolume` 的公式手算的，另用一个独立转写的算术模型复核过；没有靠改
 * 源码试跑得到。
 */

/** 站点（度）。 */
const SITE = { lon: 114.3, lat: 30.5 };
/** 视口高度（px）：与仓库其它选层测试同款（`layer.update(camera, 1080)`）。 */
const VIEWPORT_HEIGHT = 1080;
/**
 * 纵向视场角（弧度）：Camera.frustum.fov 缺省 60° 按 Cesium 规则作用于宽高较大边
 * （2026-12-03），16:9 视口下它是横向角，纵向 = 2·atan(tan30°·9/16) ≈ 35.98°。
 */
const FOV_Y_RAD = 2 * Math.atan(Math.tan(Math.PI / 6) * (9 / 16));
const TILE_SIZE = 256;
const MAX_LEVEL = 18;
/** ImageryLayer 的私有常量 MAX_SELECTED_TILES，测试按语义取值。 */
const MAX_SELECTED_TILES = 512;
/** 四叉树根层级（公开静态常量，= 2；4×4 = 16 个根块）。 */
const ROOT_LEVEL = ImageryLayer.ROOT_LEVEL;
/** 旧距离下限（归一化，≈ 6.4 km）——只用于测试内独立复算，不去改源码。 */
const OLD_DISTANCE_FLOOR = 1e-3;
/** 修复后的距离下限（归一化，≈ 6.4 mm）。 */
const NEW_DISTANCE_FLOOR = 1e-9;
/** WGS84 极半径比 b/a（与 ImageryLayer / Camera 的 WGS84_POLAR_RATIO 同值）。 */
const WGS84_POLAR_RATIO = 6356752.3142 / 6378137.0;
/** 地球赤道半径（m）：归一化 ECEF 的 1 个单位。 */
const EARTH_SCALE = 6378137.0;

/**
 * 选中数上界 = MAX_SELECTED_TILES + 栈余量。选层是显式栈的深度优先：某块
 * 细分时 4 个子块入栈，处理其中一个期间其余 3 个兄弟留在栈里；selected
 * 到 512 后栈内剩余瓦片不再细分、但照样进 selected（不留空洞）。栈余量
 * ≤ 尚未访问的其它根块（4×4 − 1 = 15）+ 当前路径每层 3 个兄弟
 * （3 × (18 − 2) = 48）= 63。
 */
const CAP_OVERSHOOT_BOUND = 4 * 4 - 1 + 3 * (MAX_LEVEL - ROOT_LEVEL);

interface TestView {
  /** 经度 / 纬度（度）。 */
  lon: number;
  lat: number;
  /** 离地高度（m）。 */
  height: number;
  /** 给出 pitch 即斜视（弧度，负 = 俯视）；省略 = 正下方。 */
  heading?: number;
  pitch?: number;
}

/** 桩 provider：只给选层所需的元数据；requestTile 一律返回 null（不产出位图，不触碰 GPU）。 */
function stubProvider(): ImageryProvider {
  return {
    url: 'stub://close-range',
    maximumLevel: MAX_LEVEL,
    tileSize: TILE_SIZE,
    subdomains: [],
    ready: true,
    resolveUrl: (key: TileKey) => `stub://close-range/${key.key}`,
    requestTile: async () => null,
  };
}

/** 上传队列为空时 `update` 用不到 device（桩 provider 永不产出位图）。 */
const noDevice = {} as unknown as GPUDevice;

/** 建相机（16:9 视口）并跑一帧选层；SSE 阈值显式取 1。 */
function selectAt(
  view: TestView,
  viewportHeight = VIEWPORT_HEIGHT,
): { layer: ImageryLayer; tiles: readonly TileKey[] } {
  const camera = new Camera();
  camera.setAspectRatio(16 / 9);
  const destination = { lon: view.lon, lat: view.lat, height: view.height };
  if (view.pitch === undefined) {
    camera.setView({ destination }); // 省略 orientation = 正下方
  } else {
    camera.setView({
      destination,
      orientation: { heading: view.heading ?? 0, pitch: view.pitch },
    });
  }
  const layer = new ImageryLayer({ provider: stubProvider(), maximumScreenSpaceError: 1 });
  layer.update(noDevice, camera, viewportHeight);
  return { layer, tiles: layer.selectedTiles };
}

/** 选中集里的最高层级（空集为 -1）。 */
function maxSelectedLevel(tiles: readonly TileKey[]): number {
  return tiles.reduce((highest, tile) => Math.max(highest, tile.level), -1);
}

/** 站点（相机正下方）在 level 级所在的瓦片。 */
function nadirTile(level: number): TileKey {
  return new TileKey(
    level,
    TileKey.longitudeToTileX((SITE.lon * Math.PI) / 180, level),
    TileKey.latitudeToTileY((SITE.lat * Math.PI) / 180, level),
  );
}

/**
 * 与 ImageryLayer._getVolume 同式的瓦片边长（归一化）：
 * max(东西向弧长·cos(中心纬度), 南北向弧长)·b/a。
 */
function worldSizeOf(tile: TileKey): number {
  const rect = tile.rectangle();
  const centerLat = (rect.north + rect.south) / 2;
  const width = (rect.east - rect.west) * Math.cos(centerLat) * WGS84_POLAR_RATIO;
  const height = (rect.north - rect.south) * WGS84_POLAR_RATIO;
  return Math.max(width, height);
}

/** 与 _selectTiles 同式的 SSE：屏幕上每个纹素占的像素数（> 1 就继续细分）。 */
function sseFor(worldSize: number, distance: number, viewportHeight = VIEWPORT_HEIGHT): number {
  return (worldSize / TILE_SIZE) * (viewportHeight / (distance * 2 * Math.tan(FOV_Y_RAD / 2)));
}

/**
 * 旧下限（距离钳到 1e-3）下正下方瓦片链的停层：SSE 随层级约每级减半，
 * 第一个 sse ≤ 1 的层级即停层（上一级 sse > 1 仍会细分）。没有则返回
 * MAX_LEVEL + 1。
 *
 * 这也是旧下限下整帧选层的最高层级：任何瓦片要细分，须
 * sse(L, max(真实距离, 1e-3)) > 1，从而 sse(L, 1e-3) > 1——层级 ≥ 停层的
 * 瓦片谁都不会被细分。
 */
function stopLevelUnderOldFloor(viewportHeight: number): number {
  for (let level = ROOT_LEVEL; level <= MAX_LEVEL; level++) {
    if (sseFor(worldSizeOf(nadirTile(level)), OLD_DISTANCE_FLOOR, viewportHeight) <= 1) {
      return level;
    }
  }
  return MAX_LEVEL + 1;
}

/** 与 ImageryLayer.surfacePosition 同式的真 WGS84 地表点（米制 ECEF）。 */
function surfacePoint(latitude: number, longitude: number): Cartesian3 {
  const e2 = 1 - WGS84_POLAR_RATIO * WGS84_POLAR_RATIO;
  const sinLat = Math.sin(latitude);
  const n = 1 / Math.sqrt(1 - e2 * sinLat * sinLat);
  return new Cartesian3(
    n * Math.cos(latitude) * Math.cos(longitude) * EARTH_SCALE,
    n * Math.cos(latitude) * Math.sin(longitude) * EARTH_SCALE,
    n * (1 - e2) * sinLat * EARTH_SCALE,
  );
}

describe('ImageryLayer 近景选层（距离下限 1e-3 → 1e-9）', () => {
  it('a. 相机上空 50 m：最高选中层级 = provider.maximumLevel（18），站点所在的 L18 瓦片在选中集里', () => {
    const { layer, tiles } = selectAt({ ...SITE, height: 50 });
    // 手算：L17 瓦片边长 ≈ 262 m（worldSize ≈ 4.1e-5），相机到其中心最多
    // ~190 m，sse ≈ 9 ~ 19 ≫ 1 → L17 仍细分；L18 就是 maximumLevel。
    expect(layer.provider.maximumLevel).toBe(MAX_LEVEL);
    expect(maxSelectedLevel(tiles)).toBe(layer.provider.maximumLevel);
    const nadir = nadirTile(MAX_LEVEL);
    expect(tiles.some(t => t.level === nadir.level && t.x === nadir.x && t.y === nadir.y)).toBe(true);
  });

  it('a′. 贴地斜视（7 m、俯角 25°）：最高选中层级同样是 18', () => {
    const { tiles } = selectAt({ ...SITE, height: 7, heading: 0, pitch: -25 * Math.PI / 180 });
    expect(maxSelectedLevel(tiles)).toBe(MAX_LEVEL);
  });

  it('b. 相机 1000 km 高度：最高选中层级明显更低（≤ 10）', () => {
    const { tiles } = selectAt({ ...SITE, height: 1_000_000 });
    // 手算：正下方距离 ≈ 1000 km（归一化 0.157），L7 瓦片 worldSize ≈ 0.0421，
    // sse ≈ 1.74 > 1 → L8 ≈ 0.87 ≤ 1 → 停在 L8；其余瓦片更远、sse 更小，层级只会更低。
    // （此处距离 ≫ 旧下限 1e-3，修复前后结果相同。）
    expect(maxSelectedLevel(tiles)).toBeGreaterThan(ROOT_LEVEL);
    expect(maxSelectedLevel(tiles)).toBeLessThanOrEqual(10);
  });

  it('c. 选中数上界 = 512 + 栈余量：到顶后不再细分、栈内瓦片照样入选（无空洞）', () => {
    const cases: Array<[string, TestView, number]> = [
      ['50 m 正下方', { ...SITE, height: 50 }, VIEWPORT_HEIGHT],
      ['7 m 斜视', { ...SITE, height: 7, heading: 0, pitch: -25 * Math.PI / 180 }, VIEWPORT_HEIGHT],
      ['300 m 斜视', { ...SITE, height: 300, heading: 0, pitch: -20 * Math.PI / 180 }, VIEWPORT_HEIGHT],
      ['1000 km', { ...SITE, height: 1_000_000 }, VIEWPORT_HEIGHT],
    ];
    for (const [name, view, viewportHeight] of cases) {
      const tiles = selectAt(view, viewportHeight).tiles;
      expect(tiles.length, name).toBeGreaterThan(0);
      expect(tiles.length, name).toBeLessThanOrEqual(MAX_SELECTED_TILES + CAP_OVERSHOOT_BOUND);
    }
    // 4K@DPR2 视口（4320 px）下 300 m 斜视要上千块，必然撞顶：选中数越过
    // 512，但只多出栈余量。
    const capped = selectAt(
      { ...SITE, height: 300, heading: 0, pitch: -20 * Math.PI / 180 },
      4320,
    ).tiles;
    expect(capped.length).toBeGreaterThan(MAX_SELECTED_TILES);
    expect(capped.length).toBeLessThanOrEqual(MAX_SELECTED_TILES + CAP_OVERSHOOT_BOUND);
  });

  it('d. 相机距瓦片中心 1e-9：不抛错、无 NaN，SSE 有限（下限确实在防零）', () => {
    const tile = nadirTile(MAX_LEVEL);
    const rect = tile.rectangle();
    const centre = surfacePoint((rect.north + rect.south) / 2, (rect.west + rect.east) / 2);
    // 瓦片中心正上方 1e-9（≈ 6.4 mm）：米制 ECEF 直接作为 destination。
    const above = Cartesian3.multiplyByScalar(
      centre,
      1 + NEW_DISTANCE_FLOOR / Cartesian3.magnitude(centre),
      new Cartesian3(),
    );
    const camera = new Camera();
    camera.setAspectRatio(16 / 9);
    camera.setView({ destination: above });

    const layer = new ImageryLayer({ provider: stubProvider(), maximumScreenSpaceError: 1 });
    expect(() => layer.update(noDevice, camera, VIEWPORT_HEIGHT)).not.toThrow();

    const tiles = layer.selectedTiles;
    expect(layer.stats.selectedTiles).toBe(tiles.length);
    expect(maxSelectedLevel(tiles)).toBe(MAX_LEVEL);
    expect(tiles.some(t => t.key === tile.key)).toBe(true);
    for (const t of tiles) {
      // 坐标全为整数、层级在 [根, max] 内——没有 NaN / Infinity 混进来。
      expect(Number.isInteger(t.level), t.key).toBe(true);
      expect(Number.isInteger(t.x), t.key).toBe(true);
      expect(Number.isInteger(t.y), t.key).toBe(true);
      expect(t.level, t.key).toBeGreaterThanOrEqual(ROOT_LEVEL);
      expect(t.level, t.key).toBeLessThanOrEqual(MAX_LEVEL);
    }

    // 独立复算同一公式：距离取下限 1e-9 → 有限且仍 > 1（L18 瓦片手算
    // ≈ 1.34e5）；距离取 0 → Infinity，正是下限要挡的情况。
    const worldSize = worldSizeOf(tile);
    const tiny = sseFor(worldSize, NEW_DISTANCE_FLOOR);
    expect(Number.isFinite(tiny)).toBe(true);
    expect(tiny).toBeGreaterThan(1.3e5);
    expect(tiny).toBeLessThan(1.4e5);
    expect(sseFor(worldSize, 0)).toBe(Infinity);
  });

  it('e. 近景的祖先链预取不会让请求爆炸：在途数受 maxConcurrentRequests（默认 10）约束', () => {
    const { layer, tiles } = selectAt(
      { ...SITE, height: 300, heading: 0, pitch: -20 * Math.PI / 180 },
      4320,
    );
    // 选中块 + 祖先链的待取队列远大于 10，同一帧只发得出去 10 个。
    expect(tiles.length).toBeGreaterThan(10);
    expect(layer.stats.inFlightRequests).toBeGreaterThan(0);
    expect(layer.stats.inFlightRequests).toBeLessThanOrEqual(10);
  });

  it('f. 守卫自检：按旧下限 1e-3 复算，近景停层 = L15（720 px）/ L16（1080 px），真实选中集已越过它', () => {
    // 距离钳到 1e-3 后，层级 L 的 SSE 约每级减半：1080 px 下 L15 = 1.069 > 1
    // （仍细分）、L16 = 0.535 ≤ 1（停）；720 px 下 L14 = 1.426 > 1、L15 = 0.713 ≤ 1（停）。
    expect(stopLevelUnderOldFloor(720)).toBe(15);
    expect(stopLevelUnderOldFloor(VIEWPORT_HEIGHT)).toBe(16);
    // 自检不是恒真的：视口足够大时旧下限也挡不住（到 18 级都 > 1）。
    expect(stopLevelUnderOldFloor(1_000_000)).toBe(MAX_LEVEL + 1);

    // 旧下限下，某块要到 L > 停层，它的父块（层级 ≥ 停层）必须被细分，而
    // 那时 SSE 必 ≤ 1——所以这些层级旧代码永远到不了。修复后的真实选中集
    // 里必须有这样的瓦片，否则 a 的断言（最高层级 = 18）就是空话。
    const oldStop = stopLevelUnderOldFloor(VIEWPORT_HEIGHT);
    const tiles = selectAt({ ...SITE, height: 50 }).tiles;
    const beyond = tiles.filter(t => t.level > oldStop);
    expect(beyond.length).toBeGreaterThan(0);
    for (const tile of beyond) {
      const parent = tile.parent();
      expect(parent, tile.key).not.toBeNull();
      if (parent === null) continue;
      expect(sseFor(worldSizeOf(parent), OLD_DISTANCE_FLOOR), tile.key).toBeLessThanOrEqual(1);
    }
  });
});

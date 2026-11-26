import { describe, expect, it } from 'vitest';
import { ImageryLayer } from '../../src/imagery/ImageryLayer';
import { PLACEHOLDER_TILE } from '../../src/imagery/ImageryProvider';
import type { ImageryProvider } from '../../src/imagery/ImageryProvider';
import { TileKey } from '../../src/imagery/TileKey';
import { Camera } from '../../src/scene/Camera';

/**
 * imageryPlaceholderStop.spec.ts – 影像源返回「此级别下无影像」占位图时停止细化、
 * 保留上一层真实影像。
 *
 * 根因：近景选层修好（距离下限 1e-3 → 1e-9）以后影像会一路取到最高层级；但
 * 天地图在没有高清影像覆盖的区域从 L15 起返回同一张浅灰占位图，这些区域的
 * 近景反而从「模糊但真实的地表」变成「一片灰白块」。修复后影像源把占位图
 * 报成哨兵 PLACEHOLDER_TILE，影像层据此：不上传、不缓存、不重试，并把它的
 * 父瓦片记进 _noDataBeyond——选层不再细分该父块，画面用父块纹理。
 *
 * 配方沿用 closeRangeRefine.spec.ts（真实 Camera + 桩 provider + 1080 px 视口）；
 * 区别是这里的 provider 真的产出「位图」，所以要走完上传链。上传不碰 GPU：
 * 假 device 的 createTexture 返回 mipLevelCount = 1 的假纹理，MipmapGenerator
 * 开头就按 mipLevelCount ≤ 1 早退，整条「请求 → 上传 → 进缓存」照常走完。
 *
 * 覆盖：
 * a. / a′. 50 m 正下方、7 m 斜视：L15 起是占位 → 收敛后最高选中层级 = 14，
 *        站点所在的 L14 瓦片入选且有自身纹理；
 * b.  占位瓦片只请求一次：收敛后再跑两帧，provider 调用数不增加，每个占位
 *        key 在调用记录里恰好出现一次；
 * c.  stats.placeholderTiles = 收到的占位数；占位不算失败、不进纹理缓存；
 * d.  「保留上一层真实影像」：站点 L15 瓦片解析到父块（L14）的纹理，
 *        ancestorLevels = 1；
 * e.  对照：全部返回正常图 → 最高选中层级 = 18（a 的 14 确实是占位造成的，
 *        不是 SSE 不够——自检不是恒真的）；
 * f.  隐藏层预热路径（_warmRootTiles，第二个 requestTile 调用点）：根块全是
 *        占位 → 每块只请求一次、全部记账、不算失败、不入缓存；
 * g.  占位从根层级起且可见：没有可回退的真实影像，但所有瓦片仍只请求一次；
 * h.  根之上没有父块（maximumLevel = 0）：占位记账不抛错。
 *
 * 「14」是手算的：桩 provider 规定 level ≥ 15 返回哨兵、≤ 14 返回正常图，
 * 所以停层 = 第一层占位的父级 = 14；50 m / 7 m 机位下 L14–L18 的 SSE 都 ≫ 1
 * （见 closeRangeRefine.spec.ts 用例 a 的手算），不修的话必然到 18——即用例 e。
 */

// node 环境无 WebGPU 全局枚举 —— ImageryLayer._createTileTexture 引用 GPUTextureUsage
// （桩范式照 tests/postprocess/rtResize.spec.ts:4-11，位值取 WebGPU 规范真值）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUTextureUsage ??= {
  COPY_SRC: 1,
  COPY_DST: 2,
  TEXTURE_BINDING: 4,
  STORAGE_BINDING: 8,
  RENDER_ATTACHMENT: 16,
};

/** 站点（度）。 */
const SITE = { lon: 114.3, lat: 30.5 };
/** 视口高度（px）：与仓库其它选层测试同款。 */
const VIEWPORT_HEIGHT = 1080;
const TILE_SIZE = 256;
const MAX_LEVEL = 18;
/** 桩 provider 的分界：这一级起返回占位哨兵（天地图实测是 L15）。 */
const PLACEHOLDER_FROM_LEVEL = 15;
/** 四叉树根层级（= 2；4×4 = 16 个根块）。 */
const ROOT_LEVEL = ImageryLayer.ROOT_LEVEL;
/** 收敛判据：连续这么多帧「零新请求、零在途、零待上传」。 */
const QUIET_FRAMES = 2;
/** 收敛循环的帧数上限（真不收敛时给出诊断而不是挂到超时）。 */
const MAX_FRAMES = 400;

interface TestView {
  lon: number;
  lat: number;
  /** 离地高度（m）。 */
  height: number;
  /** 给出 pitch 即斜视（弧度，负 = 俯视）；省略 = 正下方。 */
  heading?: number;
  pitch?: number;
}

interface Recording {
  /** provider 收到的每次请求（tile key，按先后）。 */
  calls: string[];
  /** provider 返回过哨兵的 key 集合。 */
  placeholderKeys: Set<string>;
  /** 「位图」被 close 的次数（上传后统一释放）。 */
  closed: number;
}

/**
 * 记录型桩 provider：level ≥ placeholderFromLevel 返回 PLACEHOLDER_TILE，
 * 其余返回 256×256 的「位图」（带 close）；placeholderFromLevel = null 表示
 * 永不占位（对照组）。
 */
function recordingProvider(
  rec: Recording,
  placeholderFromLevel: number | null,
  maximumLevel = MAX_LEVEL
): ImageryProvider {
  return {
    url: 'stub://placeholder',
    maximumLevel,
    tileSize: TILE_SIZE,
    subdomains: [],
    ready: true,
    resolveUrl: (key: TileKey) => `stub://placeholder/${key.key}`,
    requestTile: async (key: TileKey) => {
      rec.calls.push(key.key);
      if (placeholderFromLevel !== null && key.level >= placeholderFromLevel) {
        rec.placeholderKeys.add(key.key);
        return PLACEHOLDER_TILE;
      }
      return {
        width: TILE_SIZE,
        height: TILE_SIZE,
        close: (): void => { rec.closed++; },
      } as unknown as ImageBitmap;
    },
  };
}

/**
 * 假 device：createTexture 返回 mipLevelCount = 1 的假纹理（MipmapGenerator
 * 据此早退，不碰任何 GPU 接口），copyExternalImageToTexture 空操作。
 */
function fakeDevice(): GPUDevice {
  const fakeTexture = (): GPUTexture =>
    ({ mipLevelCount: 1, destroy() {}, createView: () => ({}) }) as unknown as GPUTexture;
  return {
    createTexture: () => fakeTexture(),
    queue: { copyExternalImageToTexture: () => undefined },
  } as unknown as GPUDevice;
}

const device = fakeDevice();

/** 让所有已发出的请求（微任务）落地。 */
function settle(): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, 0));
}

function cameraAt(view: TestView): Camera {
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
  return camera;
}

function newRecording(): Recording {
  return { calls: [], placeholderKeys: new Set<string>(), closed: 0 };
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

/** 跑一帧：选层 → 请求 → 上传，然后等请求落地。 */
async function runFrame(layer: ImageryLayer, camera: Camera): Promise<void> {
  layer.update(device, camera, VIEWPORT_HEIGHT);
  await settle();
}

/**
 * 跑到收敛：连续 QUIET_FRAMES 帧零新请求、零在途、零待上传。返回是否收敛
 * 与所用的帧数（不收敛由调用方带诊断断言，不在这里挂死）。
 */
async function runUntilSettled(
  layer: ImageryLayer,
  camera: Camera,
  rec: Recording,
  maxFrames = MAX_FRAMES
): Promise<{ settled: boolean; frames: number }> {
  let quietStreak = 0;
  let frames = 0;
  while (quietStreak < QUIET_FRAMES && frames < maxFrames) {
    const callsBefore = rec.calls.length;
    await runFrame(layer, camera);
    frames++;
    const quiet =
      rec.calls.length === callsBefore &&
      layer.stats.inFlightRequests === 0 &&
      layer.stats.pendingUploads === 0;
    quietStreak = quiet ? quietStreak + 1 : 0;
  }
  return { settled: quietStreak >= QUIET_FRAMES, frames };
}

function build(
  placeholderFromLevel: number | null,
  maximumLevel = MAX_LEVEL
): { layer: ImageryLayer; rec: Recording } {
  const rec = newRecording();
  const layer = new ImageryLayer({
    provider: recordingProvider(rec, placeholderFromLevel, maximumLevel),
    maximumScreenSpaceError: 1,
  });
  return { layer, rec };
}

const VIEWS: Array<[string, TestView]> = [
  ['50 m 正下方', { ...SITE, height: 50 }],
  ['7 m 斜视（俯角 25°）', { ...SITE, height: 7, heading: 0, pitch: -25 * Math.PI / 180 }],
];

describe('ImageryLayer 占位图：停止细化、保留上一层真实影像', () => {
  it('a. / a′. L15 起是占位 → 收敛后最高选中层级 = 14，站点 L14 瓦片入选且有自身纹理，没有任何 ≥ 15 的选中块', async () => {
    for (const [name, view] of VIEWS) {
      const { layer, rec } = build(PLACEHOLDER_FROM_LEVEL);
      const camera = cameraAt(view);
      const run = await runUntilSettled(layer, camera, rec);
      expect(run.settled, `${name}：${run.frames} 帧未收敛`).toBe(true);

      const tiles = layer.selectedTiles;
      expect(tiles.length, name).toBeGreaterThan(0);
      expect(maxSelectedLevel(tiles), name).toBe(PLACEHOLDER_FROM_LEVEL - 1);
      expect(tiles.some(t => t.level > PLACEHOLDER_FROM_LEVEL - 1), name).toBe(false);

      const parent = nadirTile(PLACEHOLDER_FROM_LEVEL - 1);
      expect(tiles.some(t => t.key === parent.key), `${name}：站点 L14 瓦片入选`).toBe(true);
      // 父块自己的纹理已上传（ancestorLevels = 0 = 用的是自身纹理）
      const own = layer.resolveTexture(parent);
      expect(own, name).not.toBeNull();
      if (own === null) continue;
      expect(own.ancestorLevels, name).toBe(0);
      expect(own.texture).toBe(layer.textureCache.get(parent.key));

      // 确实走到了占位：站点链上的 L15 被请求过并返回了哨兵
      expect(rec.placeholderKeys.has(nadirTile(PLACEHOLDER_FROM_LEVEL).key), name).toBe(true);
    }
  });

  it('b. 占位瓦片只请求一次：收敛后再跑两帧，provider 调用数不变；每个占位 key 恰好出现一次', async () => {
    for (const [name, view] of VIEWS) {
      const { layer, rec } = build(PLACEHOLDER_FROM_LEVEL);
      const camera = cameraAt(view);
      const run = await runUntilSettled(layer, camera, rec);
      expect(run.settled, `${name}：${run.frames} 帧未收敛`).toBe(true);

      const callsAfterSettle = rec.calls.length;
      await runFrame(layer, camera);
      await runFrame(layer, camera);
      expect(rec.calls.length, `${name}：收敛后两帧的新增请求`).toBe(callsAfterSettle);

      // 每个占位 key 恰好一次：占位图既不进上传队列（不触发「待上传期间再请求
      // 一次」的既有行为），又在 _placeholderTiles 里被请求循环跳过。只对占位
      // key 断言——正常瓦片在解码后、上传前的那一帧会被 _launchRequests 再排
      // 一次队（它只对在途请求去重），那是既有行为，不在本用例范围。
      expect(rec.placeholderKeys.size, `${name}：站点链 L15/L16/L17 至少 3 块占位`).toBeGreaterThanOrEqual(3);
      for (const key of rec.placeholderKeys) {
        expect(rec.calls.filter(k => k === key).length, `${name}：占位瓦片 ${key} 的请求次数`).toBe(1);
      }
    }
  });

  it('c. stats.placeholderTiles = 收到的占位数；占位不算失败、不进纹理缓存', async () => {
    for (const [name, view] of VIEWS) {
      const { layer, rec } = build(PLACEHOLDER_FROM_LEVEL);
      const run = await runUntilSettled(layer, cameraAt(view), rec);
      expect(run.settled, `${name}：${run.frames} 帧未收敛`).toBe(true);

      expect(layer.stats.placeholderTiles, name).toBe(rec.placeholderKeys.size);
      expect(layer.stats.failedTiles, name).toBe(0);
      for (const key of rec.placeholderKeys) {
        expect(layer.textureCache.has(key), `${name}：占位瓦片 ${key} 不该进缓存`).toBe(false);
      }
      // 缓存里只有 ≤ 14 级的真实瓦片
      for (const key of rec.calls) {
        if (!rec.placeholderKeys.has(key)) {
          expect(TileKey.fromKey(key).level, `${name}：${key}`).toBeLessThan(PLACEHOLDER_FROM_LEVEL);
        }
      }
    }
  });

  it('d. 保留上一层真实影像：站点 L15 瓦片解析到父块（L14）的纹理，ancestorLevels = 1', async () => {
    const { layer, rec } = build(PLACEHOLDER_FROM_LEVEL);
    const run = await runUntilSettled(layer, cameraAt(VIEWS[0][1]), rec);
    expect(run.settled).toBe(true);

    const parent = nadirTile(PLACEHOLDER_FROM_LEVEL - 1);
    const parentTexture = layer.textureCache.get(parent.key);
    expect(parentTexture).not.toBeNull();

    const child = nadirTile(PLACEHOLDER_FROM_LEVEL);
    const resolved = layer.resolveTexture(child);
    expect(resolved).not.toBeNull();
    if (resolved === null || parentTexture === null) return;
    expect(resolved.texture).toBe(parentTexture);
    expect(resolved.ancestorLevels).toBe(1);
  });

  it('e. 对照：全部返回正常图 → 最高选中层级 = 18（既有行为不变），站点 L18 瓦片有自身纹理', async () => {
    for (const [name, view] of VIEWS) {
      const { layer, rec } = build(null);
      const run = await runUntilSettled(layer, cameraAt(view), rec);
      expect(run.settled, `${name}：${run.frames} 帧未收敛`).toBe(true);

      const tiles = layer.selectedTiles;
      expect(maxSelectedLevel(tiles), name).toBe(MAX_LEVEL);
      expect(rec.placeholderKeys.size, name).toBe(0);
      expect(layer.stats.placeholderTiles, name).toBe(0);
      expect(layer.stats.failedTiles, name).toBe(0);

      const leaf = nadirTile(MAX_LEVEL);
      expect(tiles.some(t => t.key === leaf.key), `${name}：站点 L18 瓦片入选`).toBe(true);
      const own = layer.resolveTexture(leaf);
      expect(own, name).not.toBeNull();
      if (own !== null) expect(own.ancestorLevels, name).toBe(0);
      // 位图上传后统一释放：每张进了缓存的真实瓦片都 close 过一次
      expect(rec.closed, name).toBeGreaterThan(0);
    }
  });

  it('f. 隐藏层预热路径：根块全是占位 → 16 块各请求一次、全部记账、不算失败、不入缓存', async () => {
    const { layer, rec } = build(ROOT_LEVEL);
    layer.show = false;
    const camera = cameraAt(VIEWS[0][1]);

    const run = await runUntilSettled(layer, camera, rec);
    expect(run.settled).toBe(true);

    const rootCount = 4 * 4;
    expect(rec.calls).toHaveLength(rootCount);
    expect(new Set(rec.calls).size).toBe(rootCount);
    expect(rec.placeholderKeys.size).toBe(rootCount);
    expect(layer.stats.placeholderTiles).toBe(rootCount);
    expect(layer.stats.failedTiles).toBe(0);
    expect(layer.textureCache.size).toBe(0);
    expect(layer.selectedTiles).toHaveLength(0); // 隐藏层不选层

    // 隐藏层每帧都走预热：占位瓦片不记账就会被无限重请求
    const callsAfterSettle = rec.calls.length;
    await runFrame(layer, camera);
    await runFrame(layer, camera);
    expect(rec.calls.length).toBe(callsAfterSettle);
  });

  it('g. 占位从根层级起且可见：没有可回退的真实影像——所有瓦片仍只请求一次、不计失败', async () => {
    const { layer, rec } = build(ROOT_LEVEL);
    const run = await runUntilSettled(layer, cameraAt(VIEWS[0][1]), rec);
    expect(run.settled).toBe(true);

    // 选层停不下来（根块的父块在根之下，不在选层范围内）——这是已知的退化
    // 情形，代价只是每帧多选一些瓦片；这里保证的是零重复请求、零失败、零纹理。
    expect(new Set(rec.calls).size).toBe(rec.calls.length);
    expect(layer.stats.failedTiles).toBe(0);
    expect(layer.stats.placeholderTiles).toBe(rec.calls.length);
    expect(layer.textureCache.size).toBe(0);
    for (const key of rec.calls) {
      expect(TileKey.fromKey(key).level, key).toBeGreaterThanOrEqual(ROOT_LEVEL);
    }
    expect(rec.calls.length).toBeGreaterThan(0);
  });

  it('h. 根之上没有父块（maximumLevel = 0）：占位记账不抛错', async () => {
    const { layer, rec } = build(0, 0);
    // 唯一的 L0 根瓦片中心在 (0°, 0°)：地平线锥测试看的是瓦片中心方向与相机
    // 天底的夹角，相机放在默认站点（114.3°E）时这块根会被裁掉、根本不请求。
    const camera = cameraAt({ lon: 0, lat: 0, height: 50 });
    await expect(runFrame(layer, camera)).resolves.toBeUndefined();
    expect(rec.calls).toEqual(['0/0/0']);
    await expect(runFrame(layer, camera)).resolves.toBeUndefined();
    expect(rec.calls).toEqual(['0/0/0']);
    expect(layer.stats.placeholderTiles).toBe(1);
    expect(layer.stats.failedTiles).toBe(0);
  });
});

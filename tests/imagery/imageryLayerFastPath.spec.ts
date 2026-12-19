import { afterEach, describe, expect, it, vi } from 'vitest';
import { ImageryLayer } from '../../src/imagery/ImageryLayer';
import { PLACEHOLDER_TILE } from '../../src/imagery/ImageryProvider';
import type { ImageryProvider } from '../../src/imagery/ImageryProvider';
import { TileKey } from '../../src/imagery/TileKey';
import { Camera } from '../../src/scene/Camera';

/**
 * ImageryLayer 稳态快路径守卫（第三波 C 路 T3，2026-12-19）。
 *
 * 大白话：相机、视口、SSE 系数、provider、纹理缓存内容、请求/占位/失败/披覆状态
 * 都没变的帧，选层结果、保护集、请求发射全部可以证明是空操作——这一帧什么都不用
 * 做（连字符串都不拼）。本 spec 用「红-proof」钉住守卫：每类输入变化都会打破快路径
 * （若把关守比较删掉或写错，对应用例先红），稳态帧确实跳过了重算。
 *
 * 专业版：守卫 = 相机/配置指纹（viewProjectionMatrix 16×f32 + 相机位置 f64 +
 * viewportHeight + 纵向半视场角 + sseScale + 细分阈值/层级上限/provider 引用与
 * tileSize/maximumLevel 标量快照）+ `TileTextureCache.generation` + 状态版本号
 * `_stateVersion`（`_inflight`/上传排队键/`_failed`/`_placeholderTiles`/
 * `_noDataBeyond`/`_drapeRequests` 的任何增删改都 +1）+ `_failed.size === 0`
 * （30 s 冷却窗口是时间相关的，必须由慢路径驱动）。守卫不成立时慢路径与旧实现
 * 逐位等价；保护集与旧实现逐帧新建的 `ImageryLayer.renderProtectionKeys` 逐键对拍。
 *
 * 红-proof 思路：守卫漏检某类输入 → 该输入变化后快路径仍跳过重算 → 断言「重算
 * 发生了」（protectRenderSet 被调 / 新请求发出）先红。稳态断言（零调用）则是
 * 「守卫真的省了事」的正向证据。
 */

// node 无 WebGPU 全局：_createTileTexture 读 usage 位标志，补桩即可（仓库既有配方）。
vi.stubGlobal('GPUTextureUsage', {
  COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16,
});

const TILE_SIZE = 256;
const VIEWPORT_HEIGHT = 720;

/** 桩 provider：记录 requestTile 调用清单，位图立即落地（微任务内 resolve）。 */
function makeProvider(calls: string[]): ImageryProvider {
  return {
    url: 'stub://fast-path',
    maximumLevel: 18,
    tileSize: TILE_SIZE,
    subdomains: [],
    ready: true,
    resolveUrl: (key: TileKey) => `stub://fast-path/${key.key}`,
    requestTile: async (tile) => {
      calls.push(tile.key);
      return { width: TILE_SIZE, height: TILE_SIZE, close: () => undefined } as unknown as ImageBitmap;
    },
  };
}

/** 假 device：纹理 mipLevelCount = 1（MipmapGenerator 据此早退）、上传空操作。 */
function fakeDevice(): GPUDevice {
  return {
    createTexture: () =>
      ({ mipLevelCount: 1, destroy() {}, createView: () => ({}) }) as unknown as GPUTexture,
    queue: { copyExternalImageToTexture: () => undefined },
  } as unknown as GPUDevice;
}

/** 让所有已发出的请求（微任务）落地。 */
function settle(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/** 300 km 天底机位（16:9 视口；SSE 停层 ≈ L9）。 */
function nadirCamera(heightM: number, lon = 112, lat = 31): Camera {
  const camera = new Camera();
  camera.setAspectRatio(16 / 9);
  camera.setView({ destination: { lon, lat, height: heightM } });
  return camera;
}

/** 夹具：层 + 相机 + 请求清单 + 假 device。在途/上传预算放开，2~3 帧即可收敛。 */
interface Fixture {
  layer: ImageryLayer;
  camera: Camera;
  calls: string[];
  device: GPUDevice;
}

function makeFixture(): Fixture {
  const calls: string[] = [];
  const layer = new ImageryLayer({
    provider: makeProvider(calls),
    maximumScreenSpaceError: 1,
    uploadsPerFrame: 10_000,
    maxConcurrentRequests: 10_000,
  });
  return { layer, camera: nadirCamera(300_000), calls, device: fakeDevice() };
}

/** 跑一帧（update + 等请求落地）。 */
async function runFrame(f: Fixture): Promise<void> {
  f.layer.update(f.device, f.camera, VIEWPORT_HEIGHT);
  await settle();
}

/**
 * 跑到稳态（快路径可命中）：无在途、无待上传，且再跑一帧仍无新请求。
 * 返回后调用 `layer.update(...)` 且不动任何输入 → 应命中快路径。
 */
async function reachSteady(f: Fixture): Promise<void> {
  for (let i = 0; i < 50; i++) {
    await runFrame(f);
    const s = f.layer.stats;
    if (s.inFlightRequests !== 0 || s.pendingUploads !== 0) continue;
    const callsBefore = f.calls.length;
    await runFrame(f);
    const after = f.layer.stats;
    if (after.inFlightRequests === 0 && after.pendingUploads === 0 && f.calls.length === callsBefore) return;
  }
  throw new Error('reachSteady: 50 帧内未到达稳态');
}

/** 选中集 key 清单（顺序敏感：选层是确定性遍历，用于判断是否重算）。 */
function selectedKeys(layer: ImageryLayer): string[] {
  return layer.selectedTiles.map((t) => t.key);
}

/** 选中集的最高层级（空集为 -1）。 */
function maxSelectedLevel(layer: ImageryLayer): number {
  return layer.selectedTiles.reduce((highest, tile) => Math.max(highest, tile.level), -1);
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe('ImageryLayer 稳态快路径守卫（P1）', () => {
  it('稳态守卫命中：不重选层、不调 protectRenderSet、不重发请求；每块瓦片只请求一次且各有自身纹理', async () => {
    const f = makeFixture();
    await reachSteady(f);

    // 请求发射路径不变：选中块 + 祖先链各请求一次，无重复
    expect(f.calls.length).toBeGreaterThan(0);
    expect(new Set(f.calls).size, '每块瓦片全程只请求一次').toBe(f.calls.length);
    const keysBefore = selectedKeys(f.layer);
    expect(keysBefore.length).toBeGreaterThan(0);
    for (const tile of f.layer.selectedTiles) {
      const resolved = f.layer.resolveTexture(tile);
      expect(resolved, tile.key).not.toBeNull();
      expect(resolved?.ancestorLevels, tile.key).toBe(0);
    }

    // 稳态帧：同相机 / 同视口 / 缓存与状态不变 → 快路径
    const protectSpy = vi.spyOn(f.layer.textureCache, 'protectRenderSet');
    const callsBefore = f.calls.length;
    for (let i = 0; i < 3; i++) f.layer.update(f.device, f.camera, VIEWPORT_HEIGHT);
    await settle();
    expect(protectSpy, '快路径不重选层 → 不重调保护集').not.toHaveBeenCalled();
    expect(f.calls.length, '快路径不重发请求').toBe(callsBefore);
    expect(selectedKeys(f.layer), '选中集沿用上一帧结果').toEqual(keysBefore);
  });

  it('保护集与旧实现逐键等价（对拍 renderProtectionKeys）；选层不变的慢路径不重设保护集', () => {
    const f = makeFixture();
    const spy = vi.spyOn(f.layer.textureCache, 'protectRenderSet');
    f.layer.update(f.device, f.camera, VIEWPORT_HEIGHT); // 首帧：慢路径 → 选层 + 设保护集
    expect(spy).toHaveBeenCalledTimes(1);
    const passed = new Set(spy.mock.calls[0][0]);
    const expected = ImageryLayer.renderProtectionKeys(f.layer.selectedTiles);
    expect(passed.size).toBeGreaterThan(0);
    expect(passed, '保护域 = selected ∪ 祖先链（到 ROOT_LEVEL）').toEqual(expected);

    // 第二帧（同输入，首帧发出的请求还没落地）：不重选、不重调 protectRenderSet
    f.layer.update(f.device, f.camera, VIEWPORT_HEIGHT);
    expect(spy, '选层不变不重调 protectRenderSet').toHaveBeenCalledTimes(1);
  });

  it('指纹守卫红-proof：视口高度 / sseScale / 相机移动 → 重选层并重设保护集（守卫漏检则先红）', async () => {
    const f = makeFixture();
    await reachSteady(f);
    const spy = vi.spyOn(f.layer.textureCache, 'protectRenderSet');
    const baseKeys = selectedKeys(f.layer);

    // 基线：同输入 → 快路径，零调用
    f.layer.update(f.device, f.camera, VIEWPORT_HEIGHT);
    expect(spy, '基线稳态应命中快路径').not.toHaveBeenCalled();

    // 1) 视口高度变化（同一相机）
    f.layer.update(f.device, f.camera, VIEWPORT_HEIGHT + 120);
    expect(spy, 'viewportHeight 变化必须打破快路径').toHaveBeenCalledTimes(1);
    await settle();

    // 恢复视口 → 选中集逐块复原（确定性遍历）
    f.layer.update(f.device, f.camera, VIEWPORT_HEIGHT);
    expect(spy, '恢复视口高度 → 再重选一次').toHaveBeenCalledTimes(2);
    expect(selectedKeys(f.layer), '视口恢复后选中集复原').toEqual(baseKeys);
    await settle();

    // 2) sseScale 变化 → 阈值放大、选层变粗
    f.layer.setSseScale(4);
    f.layer.update(f.device, f.camera, VIEWPORT_HEIGHT);
    expect(spy, 'sseScale 变化必须打破快路径').toHaveBeenCalledTimes(3);
    const coarseKeys = selectedKeys(f.layer);
    expect(coarseKeys, 'sseScale 4 选中集与基准不同').not.toEqual(baseKeys);
    expect(coarseKeys.length, 'sseScale 4 选中块更少').toBeLessThan(baseKeys.length);
    await settle();

    // 恢复 sseScale 1
    f.layer.setSseScale(1);
    f.layer.update(f.device, f.camera, VIEWPORT_HEIGHT);
    expect(spy, '恢复 sseScale → 再重选一次').toHaveBeenCalledTimes(4);
    expect(selectedKeys(f.layer), 'sseScale 恢复后选中集复原').toEqual(baseKeys);
    await settle();

    // 3) 相机移动（经度 +5°）
    const moved = nadirCamera(300_000, 117, 30.5);
    f.layer.update(f.device, moved, VIEWPORT_HEIGHT);
    expect(spy, '相机变化必须打破快路径').toHaveBeenCalledTimes(5);
    expect(selectedKeys(f.layer), '相机移动后选中集必变').not.toEqual(baseKeys);
    await settle();
  });

  it('缓存代数守卫红-proof：删除选中瓦片纹理 → 下一帧必须重新请求该瓦片', async () => {
    const f = makeFixture();
    await reachSteady(f);
    const tile = f.layer.selectedTiles[0];
    expect(tile).toBeDefined();
    const key = tile.key;
    // 稳态下删掉一块选中瓦片的缓存纹理：generation +1，但选层指纹与状态版本都没动
    expect(f.layer.textureCache.delete(key), '选中瓦片纹理在缓存中').toBe(true);
    const callsBefore = f.calls.length;
    f.layer.update(f.device, f.camera, VIEWPORT_HEIGHT);
    expect(f.calls.length, '缓存代数变 → 慢路径 → 重新发射请求').toBe(callsBefore + 1);
    expect(f.calls[f.calls.length - 1], '重新请求的正是被删的那块').toBe(key);
    await settle();
  });

  it('状态版本守卫红-proof：ensureTiles 新披覆请求 → 下一帧必须发射（不跳过慢路径）', async () => {
    const f = makeFixture();
    await reachSteady(f);
    const drape = new TileKey(15, 12345, 6789);
    expect(f.layer.textureCache.has(drape.key)).toBe(false);
    const callsBefore = f.calls.length;
    f.layer.ensureTiles([{ tile: drape, priority: 1 }]);
    f.layer.update(f.device, f.camera, VIEWPORT_HEIGHT);
    expect(f.calls.length, '披覆清单变 → 慢路径 → 发射新请求').toBe(callsBefore + 1);
    expect(f.calls[f.calls.length - 1]).toBe(drape.key);
    await settle();
  });

  it('失败冷却守卫红-proof：_failed 非空时每帧走慢路径，30 s 冷却过期后清表并重试', async () => {
    const calls: string[] = [];
    const FAIL_FROM_LEVEL = 8; // sse(L8) ≈ 1.9 > 1 必细分到 ≥ L9，深层选中块必失败
    const provider: ImageryProvider = {
      url: 'stub://fast-path-fail',
      maximumLevel: 18,
      tileSize: TILE_SIZE,
      subdomains: [],
      ready: true,
      resolveUrl: (key: TileKey) => `stub://fast-path-fail/${key.key}`,
      requestTile: async (tile) => {
        calls.push(tile.key);
        if (tile.level >= FAIL_FROM_LEVEL) return null;
        return { width: TILE_SIZE, height: TILE_SIZE, close: () => undefined } as unknown as ImageBitmap;
      },
    };
    const layer = new ImageryLayer({
      provider,
      maximumScreenSpaceError: 1,
      uploadsPerFrame: 10_000,
      maxConcurrentRequests: 10_000,
    });
    const f: Fixture = { layer, camera: nadirCamera(300_000), calls, device: fakeDevice() };
    await reachSteady(f);
    expect(layer.stats.failedTiles, '深层选中瓦片失败已记账').toBeGreaterThan(0);
    expect(layer.stats.pendingUploads).toBe(0);

    // 冷却窗口内：连跑两帧零新请求（失败退避生效，慢路径照跑但不发射）
    const callsAtQuiet = calls.length;
    await runFrame(f);
    await runFrame(f);
    expect(calls.length, '冷却窗口内不重试').toBe(callsAtQuiet);

    // 拨过 30 s 冷却窗口：守卫允许慢路径清出过期失败并重新发射请求
    const baseNow = performance.now();
    const nowSpy = vi.spyOn(performance, 'now').mockReturnValue(baseNow + 31_000);
    try {
      layer.update(f.device, f.camera, VIEWPORT_HEIGHT);
    } finally {
      nowSpy.mockRestore();
    }
    expect(calls.length, '冷却过期后慢路径重新发射请求').toBeGreaterThan(callsAtQuiet);
    await settle();
  });

  it('占位图守卫红-proof：占位停细分收敛后最高选中层级 = 占位层级 − 1，收敛帧零新请求', async () => {
    const calls: string[] = [];
    const PLACEHOLDER_FROM_LEVEL = 8;
    const provider: ImageryProvider = {
      url: 'stub://fast-path-placeholder',
      maximumLevel: 18,
      tileSize: TILE_SIZE,
      subdomains: [],
      ready: true,
      resolveUrl: (key: TileKey) => `stub://fast-path-placeholder/${key.key}`,
      requestTile: async (tile) => {
        calls.push(tile.key);
        if (tile.level >= PLACEHOLDER_FROM_LEVEL) return PLACEHOLDER_TILE;
        return { width: TILE_SIZE, height: TILE_SIZE, close: () => undefined } as unknown as ImageBitmap;
      },
    };
    const layer = new ImageryLayer({
      provider,
      maximumScreenSpaceError: 1,
      uploadsPerFrame: 10_000,
      maxConcurrentRequests: 10_000,
    });
    const f: Fixture = { layer, camera: nadirCamera(300_000), calls, device: fakeDevice() };

    // 首帧（同步选层）：被选中的深层块 ≥ L9 > 占位层级（红-proof 自检：确实细分到了占位层）
    layer.update(f.device, f.camera, VIEWPORT_HEIGHT);
    expect(maxSelectedLevel(layer), '首帧选层必须细到占位层级之下').toBeGreaterThan(PLACEHOLDER_FROM_LEVEL);
    await settle();

    // 占位哨兵落地 → `_noDataVersion`/`_stateVersion` 推进 → 慢路径重选、停在占位层的父级
    await reachSteady(f);
    expect(maxSelectedLevel(layer), '收敛后停在占位层级 − 1').toBe(PLACEHOLDER_FROM_LEVEL - 1);
    expect(layer.stats.placeholderTiles, '占位已记账').toBeGreaterThan(0);
    expect(layer.stats.failedTiles, '占位不算失败').toBe(0);
    expect(new Set(calls).size, '每块瓦片只请求一次').toBe(calls.length);
    for (const key of calls) {
      if (TileKey.fromKey(key).level >= PLACEHOLDER_FROM_LEVEL) {
        expect(layer.textureCache.has(key), `占位块 ${key} 不进缓存`).toBe(false);
      }
    }

    // 收敛后（占位与 normal 位图都稳定）→ 快路径：再跑两帧零新请求
    const callsAfterSteady = calls.length;
    await runFrame(f);
    await runFrame(f);
    expect(calls.length, '收敛后快路径零新请求').toBe(callsAfterSteady);
  });

  it('隐藏层 warm-root 不受快路径守卫影响：根块各请求一次，切回可见后首帧正常选层', async () => {
    const calls: string[] = [];
    const layer = new ImageryLayer({
      provider: makeProvider(calls),
      maximumScreenSpaceError: 1,
      uploadsPerFrame: 10_000,
      maxConcurrentRequests: 10_000,
    });
    layer.show = false;
    const camera = nadirCamera(300_000);
    const device = fakeDevice();
    for (let i = 0; i < 4; i++) {
      layer.update(device, camera, VIEWPORT_HEIGHT);
      await settle();
    }

    // 隐藏层不走快路径：预热始终是 ROOT_LEVEL 网格（4×4 = 16 块），每块恰一次
    const rootCount = (2 ** ImageryLayer.ROOT_LEVEL) ** 2;
    expect(calls, '隐藏层只预热根块').toHaveLength(rootCount);
    for (const key of calls) expect(TileKey.fromKey(key).level).toBe(ImageryLayer.ROOT_LEVEL);
    expect(layer.selectedTiles.length, '隐藏层不选层').toBe(0);
    expect(layer.completeness.settled, '隐藏层预热完成').toBe(true);

    // 切回可见：慢路径重选层并设保护集
    const spy = vi.spyOn(layer.textureCache, 'protectRenderSet');
    layer.show = true;
    layer.update(device, camera, VIEWPORT_HEIGHT);
    expect(spy, '可见首帧必须重选层并设保护集').toHaveBeenCalledTimes(1);
    expect(layer.selectedTiles.length).toBeGreaterThan(0);
    await settle();
  });
});



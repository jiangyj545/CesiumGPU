import { afterEach, describe, expect, it, vi } from 'vitest';
import { ImageryLayer } from '../../src/imagery/ImageryLayer';
import { Camera } from '../../src/scene/Camera';
import type { ImageryProvider } from '../../src/imagery/ImageryProvider';

/**
 * ImageryLayer 请求去重必须把「已解码、排队待上传」的瓦片算作在途（2026-11-29）。
 *
 * 背景：`update()` 里 `_launchRequests` 先于 `_flushUploads` 跑，而位图落地后 key 就
 * 离开了 `_inflight`、要等上传才进缓存——旧实现只对 `_inflight` 去重，于是每块瓦片在
 * 排队期间都会被再请求一次（浏览器里靠 HTTP 缓存兜底），第二张位图上传时
 * `TileTextureCache.put(key, 新纹理)` 替换第一张（旧纹理排队销毁）。单纹理路径按纹理
 * 身份重建图元所以只是白忙；地形多纹理路径的槽位签名不含纹理身份，就把已销毁的旧
 * 纹理留在组 2 里提交——真机每帧 "Destroyed texture used in a submit"（2.6 万条）。
 * 多纹理侧已改为逐槽身份比较（tests/scene/terrainDrapeRebind.spec R3/R4），本 spec 钉住
 * 重复请求本身不再发生。
 *
 * node 配方沿用 tests/imagery/imageryPlaceholderStop.spec.ts：假 device 的 createTexture
 * 返回 mipLevelCount = 1（MipmapGenerator 据此早退）、copyExternalImageToTexture 空操作；
 * 每帧后让微任务落地。
 */

// node 无 WebGPU 全局：_createTileTexture 读 usage 位标志，补桩即可。
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

const TILE_SIZE = 256;
const VIEWPORT_HEIGHT = 720;

/** 只记录请求、位图立即落地的影像源桩。 */
function makeProvider(): { provider: ImageryProvider; calls: string[] } {
  const calls: string[] = [];
  const provider: ImageryProvider = {
    url: 'stub://dedup',
    maximumLevel: 18,
    tileSize: TILE_SIZE,
    subdomains: [],
    ready: true,
    resolveUrl: (key) => `stub://dedup/${key.key}`,
    requestTile: async (key) => {
      calls.push(key.key);
      return { width: TILE_SIZE, height: TILE_SIZE, close: () => undefined } as unknown as ImageBitmap;
    },
  };
  return { provider, calls };
}

/** 假 device：纹理 mipLevelCount = 1，上传空操作。 */
function fakeDevice(): GPUDevice {
  return {
    createTexture: () => ({ mipLevelCount: 1, destroy() {}, createView: () => ({}) }) as unknown as GPUTexture,
    queue: { copyExternalImageToTexture: () => undefined },
  } as unknown as GPUDevice;
}

/** 让所有已发出的请求（微任务）落地。 */
function settle(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/** 300 km 正俯视：选中集（含祖先链）上百块，远超每帧 10 的在途 / 上传预算，排队窗口必然出现。 */
function makeCamera(): Camera {
  const camera = new Camera();
  camera.setAspectRatio(16 / 9);
  camera.setView({ destination: { lon: 112, lat: 31, height: 300_000 } });
  return camera;
}

describe('ImageryLayer：排队待上传的瓦片不再被重复请求', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('位图已解码、尚未上传（_uploadQueue）期间不会再发同一 key 的请求；每块瓦片全程只请求一次', async () => {
    const { provider, calls } = makeProvider();
    const layer = new ImageryLayer({ provider, maximumScreenSpaceError: 1 });
    const device = fakeDevice();
    const camera = makeCamera();

    // 第 1 帧：发出首批请求（在途上限 10）
    layer.update(device, camera, VIEWPORT_HEIGHT);
    expect(calls.length).toBeGreaterThan(0);
    expect(calls.length).toBeLessThanOrEqual(10);
    await settle();
    // 位图全部落地、排队待上传：在途 0、待上传 = 已请求数
    expect(layer.stats.inFlightRequests).toBe(0);
    expect(layer.stats.pendingUploads).toBe(calls.length);

    // 第 2 帧：旧行为会把这些排队中的 key 再请求一遍；现在只请求新的 key，然后上传首批
    const callsBefore = calls.length;
    expect(callsBefore).toBe(10); // 在途上限
    layer.update(device, camera, VIEWPORT_HEIGHT);
    expect(new Set(calls).size).toBe(calls.length); // 没有任何重复
    expect(calls.length).toBe(callsBefore + 10); // 空出的 10 个在途名额全给了新 key
    expect(layer.textureCache.size).toBe(callsBefore); // 首批已上传进缓存

    // 跑到收敛：无在途、无待上传，再跑两帧确认不再有新请求
    let frames = 0;
    while (frames < 300 && (layer.stats.inFlightRequests > 0 || layer.stats.pendingUploads > 0)) {
      layer.update(device, camera, VIEWPORT_HEIGHT);
      await settle();
      frames++;
    }
    const callsAfterSettle = calls.length;
    layer.update(device, camera, VIEWPORT_HEIGHT);
    await settle();
    layer.update(device, camera, VIEWPORT_HEIGHT);
    expect(calls.length).toBe(callsAfterSettle);
    expect(layer.stats.inFlightRequests).toBe(0);
    expect(layer.stats.pendingUploads).toBe(0);
    // 全程每块瓦片只请求一次；选中集（含祖先链）每块都有自己的纹理
    expect(new Set(calls).size).toBe(calls.length);
    for (const tile of layer.selectedTiles) {
      const resolved = layer.resolveTexture(tile);
      expect(resolved, tile.key).not.toBeNull();
      expect(resolved?.ancestorLevels, tile.key).toBe(0);
    }
  });

  it('上传预算紧张（每帧只传 1 张）时排队的 key 同样不被重复请求', async () => {
    const { provider, calls } = makeProvider();
    const layer = new ImageryLayer({ provider, maximumScreenSpaceError: 1, uploadsPerFrame: 1 });
    const device = fakeDevice();
    const camera = makeCamera();
    layer.update(device, camera, VIEWPORT_HEIGHT);
    await settle();
    const first = calls.length;
    expect(first).toBeGreaterThan(1);
    expect(layer.stats.pendingUploads).toBe(first);
    // 连跑几帧：每帧只上传 1 张，其余继续排队；排队的 key 不被重复请求
    for (let i = 0; i < 3; i++) {
      layer.update(device, camera, VIEWPORT_HEIGHT);
      await settle();
    }
    expect(new Set(calls).size).toBe(calls.length);
    expect(layer.textureCache.size).toBeGreaterThanOrEqual(3);
    expect(layer.stats.pendingUploads).toBeGreaterThan(0);
  });
});

import { describe, expect, it, vi } from 'vitest';
import { ImageryLayer } from '../../src/imagery/ImageryLayer';
import type { ImageryProvider } from '../../src/imagery/ImageryProvider';
import { TileKey } from '../../src/imagery/TileKey';
import { Camera } from '../../src/scene/Camera';

/**
 * imageryCompleteness.spec.ts – P2-18 瓦片加载完成度信号（`ImageryLayer.completeness`）。
 *
 * 背景：P2-15 渲染确定性探针在 grid 时钟下仍有 2/10 对各 1 px 的 RGB 纹理差，
 * 归因到「瓦片集合差」：探针的静默门（连续 N 个采样没有新网络请求）把失败瓦片
 * 的 30 s 冷却窗口误判成「加载完成」——冷却期内一个请求都不发，而未到位的瓦片
 * 正用祖先纹理上采样凑数。两次运行失败的瓦片不同，凑数的像素就不同。
 *
 * `completeness` 是只读快照：选中瓦片里多少以自身纹理出图（own）、多少在凑数
 * （fallback）、多少无纹理可用（missing），加在途工作计数与汇总判据 settled。
 * 采集 / 回归对拍应等 settled 而不是等「安静」。
 *
 * 配方沿用 imageryPlaceholderStop.spec.ts（真实 Camera + 桩 provider + 1080 px 视口 +
 * 假 device：mipLevelCount = 1 让 MipmapGenerator 早退，不碰 GPU）。
 *
 * 覆盖：
 * a.  全部正常图收敛后 settled = true，own = selected，各在途计数为 0；
 * b.  与 resolveTexture 逐瓦片一致：ancestorLevels = 0 ⟺ own，> 0 ⟺ fallback，
 *     null ⟺ missing；三者之和 = selected；
 * c.  请求在途：settled = false、inFlight > 0；请求全部落地并上传后 settled = true；
 * d.  失败冷却 = 「静默但不完成」：连续两帧零新请求、零在途、零待上传，
 *     settled 仍为 false，fallback > 0、failed > 0（被选中的失败瓦片在凑数）；
 * d′. 冷却窗口（30 s）过后恢复重试：新请求发出（门等到的是真完成，不是永久卡死）；
 * e.  隐藏层（空选中集）：预热在途时 settled = false，落地后 selected = 0 且
 *     settled = true（平凡完成）；销毁后同样平凡完成；
 * f.  只读：反复读 completeness 不改变纹理缓存的 hits/misses（has() 不刷新 LRU），
 *     对照 resolveTexture 的 get() 每次命中都记一笔。
 */

// node 环境无 WebGPU 全局枚举 —— ImageryLayer._createTileTexture 引用 GPUTextureUsage
// （桩范式照 imageryPlaceholderStop.spec.ts，位值取 WebGPU 规范真值）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUTextureUsage ??= {
  COPY_SRC: 1,
  COPY_DST: 2,
  TEXTURE_BINDING: 4,
  STORAGE_BINDING: 8,
  RENDER_ATTACHMENT: 16,
};

/** 站点（度），与仓库其它选层测试同款。 */
const SITE = { lon: 114.3, lat: 30.5 };
const VIEWPORT_HEIGHT = 1080;
const TILE_SIZE = 256;
const MAX_LEVEL = 18;
/** 桩 provider 的失败分界：这一级起请求失败（模拟在线源限流 / 瞬时故障）。 */
const FAIL_FROM_LEVEL = 15;

interface Stub {
  /** provider 收到的每次请求（tile key，按先后）。 */
  calls: string[];
  /** 这一级行起返回失败（null）；null 表示永不失败。 */
  failFromLevel: number | null;
  /** 需要扣住不放的 key 集合（在途场景）；resolve 函数存进 releases。 */
  hold: Set<string>;
  releases: Array<() => void>;
  /** 「位图」被 close 的次数（上传后统一释放）。 */
  closed: number;
}

function newStub(failFromLevel: number | null = null): Stub {
  return { calls: [], failFromLevel, hold: new Set(), releases: [], closed: 0 };
}

function stubProvider(stub: Stub): ImageryProvider {
  return {
    url: 'stub://completeness',
    maximumLevel: MAX_LEVEL,
    tileSize: TILE_SIZE,
    subdomains: [],
    ready: true,
    resolveUrl: (key: TileKey) => `stub://completeness/${key.key}`,
    requestTile: (key: TileKey) =>
      new Promise((resolve) => {
        stub.calls.push(key.key);
        if (stub.failFromLevel !== null && key.level >= stub.failFromLevel) {
          resolve(null);
          return;
        }
        const bitmap = {
          width: TILE_SIZE,
          height: TILE_SIZE,
          close: (): void => { stub.closed++; },
        } as unknown as ImageBitmap;
        if (stub.hold.has(key.key)) {
          stub.releases.push(() => resolve(bitmap));
          return;
        }
        resolve(bitmap);
      }),
  };
}

/** 假 device：createTexture 返回 mipLevelCount = 1 的假纹理（MipmapGenerator 据此早退）。 */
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

function cameraAtSite(): Camera {
  const camera = new Camera();
  camera.setAspectRatio(16 / 9);
  camera.setView({ destination: { ...SITE, height: 50 } }); // 省略 orientation = 正下方
  return camera;
}

/** 跑一帧：选层 → 请求 → 上传，然后等请求落地。 */
async function runFrame(layer: ImageryLayer, camera: Camera): Promise<void> {
  layer.update(device, camera, VIEWPORT_HEIGHT);
  await settle();
}

/**
 * 跑到「安静」：连续 QUIET_FRAMES 帧零新请求、零在途、零待上传——注意这正是
 * 静默判据，失败冷却场景下它同样成立（用例 d 的要点就是安静 ≠ 完成）。
 */
async function runUntilQuiet(
  layer: ImageryLayer,
  camera: Camera,
  stub: Stub,
  maxFrames = 400
): Promise<{ quiet: boolean; frames: number }> {
  let streak = 0;
  let frames = 0;
  while (streak < 2 && frames < maxFrames) {
    const callsBefore = stub.calls.length;
    await runFrame(layer, camera);
    frames++;
    const quiet =
      stub.calls.length === callsBefore &&
      layer.stats.inFlightRequests === 0 &&
      layer.stats.pendingUploads === 0;
    streak = quiet ? streak + 1 : 0;
  }
  return { quiet: streak >= 2, frames };
}

function build(failFromLevel: number | null = null): { layer: ImageryLayer; stub: Stub } {
  const stub = newStub(failFromLevel);
  const layer = new ImageryLayer({ provider: stubProvider(stub), maximumScreenSpaceError: 1 });
  return { layer, stub };
}

describe('ImageryLayer.completeness：瓦片加载完成度信号（P2-18）', () => {
  it('a. 全部正常图收敛后 settled = true，own = selected，各在途计数为 0', async () => {
    const { layer, stub } = build(null);
    const camera = cameraAtSite();
    const run = await runUntilQuiet(layer, camera, stub);
    expect(run.quiet, `${run.frames} 帧未安静`).toBe(true);

    const c = layer.completeness;
    expect(c.selected).toBeGreaterThan(0);
    expect(c.selected).toBe(layer.stats.selectedTiles);
    expect(c.own).toBe(c.selected);
    expect(c.fallback).toBe(0);
    expect(c.missing).toBe(0);
    expect(c.fallbackLevels).toBe(0);
    expect(c.inFlight).toBe(0);
    expect(c.pendingUploads).toBe(0);
    expect(c.failed).toBe(0);
    expect(c.drapePending).toBe(0);
    expect(c.settled).toBe(true);
  });

  it('b. 与 resolveTexture 逐瓦片一致：own / fallback / missing 三分 selected', async () => {
    // 失败场景下三类瓦片并存，比全成功场景更能区分 fallback 与 missing
    for (const failFrom of [null, FAIL_FROM_LEVEL]) {
      const { layer, stub } = build(failFrom);
      const camera = cameraAtSite();
      const run = await runUntilQuiet(layer, camera, stub);
      expect(run.quiet, `failFrom=${failFrom}：${run.frames} 帧未安静`).toBe(true);

      const c = layer.completeness;
      let own = 0;
      let fallback = 0;
      let missing = 0;
      let levels = 0;
      for (const tile of layer.selectedTiles) {
        const resolved = layer.resolveTexture(tile);
        if (resolved === null) {
          missing++;
        } else if (resolved.ancestorLevels === 0) {
          own++;
        } else {
          fallback++;
          levels += resolved.ancestorLevels;
        }
      }
      const tag = `failFrom=${failFrom}`;
      expect(own, tag).toBe(c.own);
      expect(fallback, tag).toBe(c.fallback);
      expect(missing, tag).toBe(c.missing);
      expect(levels, tag).toBe(c.fallbackLevels);
      expect(own + fallback + missing, tag).toBe(c.selected);
    }
  });

  it("c. 请求在途：settled = false、inFlight > 0；全部落地并上传后 settled = true", async () => {
    const { layer, stub } = build(null);
    const camera = cameraAtSite();

    // 第一帧之前不知道会请求哪些 key：先扣住「一切请求」——用 hold 的超集做法：
    // 第一帧正常跑完拿到调用清单，重建一层并扣住这些 key。
    const probe = build(null);
    await runFrame(probe.layer, camera);
    for (const key of probe.stub.calls) stub.hold.add(key);

    await runFrame(layer, camera);
    const held = layer.completeness;
    expect(stub.releases.length).toBeGreaterThan(0);
    expect(held.inFlight).toBeGreaterThan(0);
    expect(held.inFlight).toBe(stub.releases.length);
    expect(held.own).toBe(0);
    expect(held.missing).toBe(held.selected); // 连祖先都还没有纹理
    expect(held.settled).toBe(false);

    // 放行全部在途请求，跑到安静（含上传）
    for (const release of stub.releases.splice(0)) release();
    const run = await runUntilQuiet(layer, camera, stub);
    expect(run.quiet, `${run.frames} 帧未安静`).toBe(true);
    const c = layer.completeness;
    expect(c.inFlight).toBe(0);
    expect(c.pendingUploads).toBe(0);
    expect(c.own).toBe(c.selected);
    expect(c.settled).toBe(true);
  });

  it('d. 失败冷却 = 静默但不完成：零新请求、零在途、零待上传，settled 仍为 false', async () => {
    const { layer, stub } = build(FAIL_FROM_LEVEL);
    const camera = cameraAtSite();
    const run = await runUntilQuiet(layer, camera, stub);
    expect(run.quiet, `${run.frames} 帧未安静`).toBe(true);

    // 静默判据成立：再跑两帧，provider 零新调用
    const callsAfterQuiet = stub.calls.length;
    await runFrame(layer, camera);
    await runFrame(layer, camera);
    expect(stub.calls.length, '冷却窗口内不应有新请求').toBe(callsAfterQuiet);
    expect(layer.stats.inFlightRequests).toBe(0);
    expect(layer.stats.pendingUploads).toBe(0);

    // 但没完成：被选中的 ≥ L15 瓦片自身无纹理，正用祖先凑数
    const c = layer.completeness;
    expect(c.settled).toBe(false);
    expect(c.fallback).toBeGreaterThan(0);
    expect(c.fallbackLevels).toBeGreaterThan(0);
    expect(c.missing).toBe(0); // 失败层的祖先（≤ L14）都成功 → 不露底
    expect(c.failed).toBeGreaterThan(0);
    expect(c.own + c.fallback + c.missing).toBe(c.selected);

    // 自检不是恒真：确有 ≥ L15 的选中瓦片在凑数（否则上面的 fallback 断言没有针对性）
    const failing = layer.selectedTiles.filter(t => t.level >= FAIL_FROM_LEVEL);
    expect(failing.length).toBeGreaterThan(0);
    for (const tile of failing) {
      expect(layer.textureCache.has(tile.key), tile.key).toBe(false);
    }
  });

  it('d′. 冷却窗口（30 s）过后恢复重试：新请求发出', async () => {
    const { layer, stub } = build(FAIL_FROM_LEVEL);
    const camera = cameraAtSite();
    const run = await runUntilQuiet(layer, camera, stub);
    expect(run.quiet).toBe(true);
    const callsAfterQuiet = stub.calls.length;

    // 把时钟拨过 FAILED_TILE_RETRY_MS（30 s）：失败瓦片重新可请求
    const baseNow = performance.now();
    const nowSpy = vi.spyOn(performance, 'now').mockReturnValue(baseNow + 31_000);
    try {
      await runFrame(layer, camera);
    } finally {
      nowSpy.mockRestore();
    }
    expect(stub.calls.length, '冷却过期后应重试').toBeGreaterThan(callsAfterQuiet);
    // 重试仍然失败（桩不变）→ 回到冷却，依然未完成
    expect(layer.completeness.settled).toBe(false);
    expect(layer.completeness.failed).toBeGreaterThan(0);
  });

  it('d″. failed 只数冷却窗口内的：过期且未被重新请求的失败不计（stats.failedTiles 仍计）', async () => {
    const { layer, stub } = build(FAIL_FROM_LEVEL);
    const run = await runUntilQuiet(layer, cameraAtSite(), stub);
    expect(run.quiet).toBe(true);
    expect(layer.completeness.failed).toBeGreaterThan(0);

    // 时钟拨过 FAILED_TILE_RETRY_MS：不跑帧、不触发重试，只读 getter
    const baseNow = performance.now();
    const nowSpy = vi.spyOn(performance, 'now').mockReturnValue(baseNow + 31_000);
    try {
      expect(layer.completeness.failed, '过期的失败不再计入 completeness.failed').toBe(0);
      expect(layer.stats.failedTiles, 'stats.failedTiles 是整张表的大小，惰性清理前仍计').toBeGreaterThan(0);
    } finally {
      nowSpy.mockRestore();
    }
  });

  it('e. 隐藏层：预热在途时 settled = false；落地后与销毁后都是 selected = 0 的平凡完成', async () => {
    const { layer, stub } = build(null);
    layer.show = false;
    const camera = cameraAtSite();

    // 首帧：_warmRootTiles 发根块请求，但受并发上限（缺省 maxConcurrentRequests = 10）
    // 约束只发 10 个；桩立即 resolve（微任务内落地）→ 请求已不在途，位图等下一帧上传
    await runFrame(layer, camera);
    expect(stub.calls).toHaveLength(10);
    expect(layer.completeness.selected).toBe(0);
    expect(layer.completeness.inFlight).toBe(0);
    expect(layer.completeness.pendingUploads).toBe(10); // 位图已取回、等上传 → 不算完成
    expect(layer.completeness.settled).toBe(false);

    const run = await runUntilQuiet(layer, camera, stub);
    expect(run.quiet, `${run.frames} 帧未安静`).toBe(true);
    const c = layer.completeness;
    expect(c.selected).toBe(0);
    expect(c.own).toBe(0);
    expect(c.inFlight).toBe(0);
    expect(c.pendingUploads).toBe(0);
    expect(c.settled).toBe(true);

    layer.destroy();
    const d = layer.completeness;
    expect(d.selected).toBe(0);
    expect(d.settled).toBe(true);
  });

  it('f. 只读：反复读 completeness 不改变缓存 hits/misses；对照 resolveTexture 每次命中记一笔', async () => {
    const { layer, stub } = build(null);
    const camera = cameraAtSite();
    const run = await runUntilQuiet(layer, camera, stub);
    expect(run.quiet).toBe(true);

    const before = layer.textureCache.stats;
    const hits0 = before.hits;
    const misses0 = before.misses;
    for (let i = 0; i < 5; i++) expect(layer.completeness.settled).toBe(true);
    const after = layer.textureCache.stats;
    expect(after.hits, 'completeness 不应刷新 LRU / 不计命中').toBe(hits0);
    expect(after.misses, 'completeness 不应计未命中').toBe(misses0);

    // 对照：resolveTexture 走 get()，命中一次记一笔
    const tile = layer.selectedTiles[0];
    const resolved = layer.resolveTexture(tile);
    expect(resolved).not.toBeNull();
    expect(layer.textureCache.stats.hits).toBe(hits0 + 1);
  });
});

/**
 * tileset3dIntegration.spec.ts – Tileset3D 调度状态机集成测试。
 *
 * 桩策略（先例：tests/picking/pickViewport.spec.ts 的记录型假 Primitive）：
 * - scene = 记录型桩（真实 PrimitiveCollection 收集 add/remove/destroy）；
 * - content 加载经 `_contentLoader` 测试缝注入：返回手动 resolve 的
 *   Promise（精确控制「L0 已上屏 / L1 在途 / L1 就绪」时序）；
 * - tileset.json 经 global.fetch 桩供给（合成树，无网络）；
 * - 相机用真 `Camera`（纯数学，无 GPU）俯视原点瓦片球。
 *
 * 覆盖：L0 先上屏 → L1 就绪后 REPLACE 父隐藏；LRU 驱逐 → 下一帧 remove；
 * 并发上限 8；destroy 清场（含在途请求不自注册）；
 * pnts 点云内容（2026-12-18）：不再被 `_launchRequests` 拦截计 failed，经 loader 组装成
 * PointCloudBatch 挂到 `scene.pointClouds`（假 scene 带真实 PointCloudCollection 记录器）。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Tileset3D } from '../../src/tileset/Tileset3D';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import type { Scene } from '../../src/scene/Scene';
import { PointCloudBatch, PointCloudCollection } from '../../src/scene/PointCloudCollection';
import { TilesetTileCache } from '../../src/tileset/TilesetTileCache';
import type { TileNode } from '../../src/tileset/TilesetContentLoader';
import { Camera } from '../../src/scene/Camera';
import { Matrix4 } from '../../src/math/Matrix4';
import type { Context } from '../../src/renderer/Context';

// ── 桩 ───────────────────────────────────────────────────────────────────────

class FakePrimitive {
  show = false; // Tileset3D 注册时先置 false，由渲染集决定显隐
  translucent = false;
  destroyed = false;
  modelMatrix: Matrix4 = Matrix4.identity();
  destroy(): void { this.destroyed = true; }
}

function makeFakeScene(): {
  scene: Scene;
  collection: PrimitiveCollection;
  pointClouds: PointCloudCollection;
} {
  const collection = new PrimitiveCollection();
  // 真实 PointCloudCollection 作记录器：Tileset3D 把点云批次 add/remove 到这里
  const pointClouds = new PointCloudCollection();
  const scene = {
    primitives: collection,
    pointClouds,
    addPrimitive: (p: Primitive) => { collection.add(p); },
    addTransparentPrimitive: (p: Primitive) => { collection.add(p); },
    _context: {} as Context,
  } as unknown as Scene;
  return { scene, collection, pointClouds };
}

interface ManualLoader {
  loader: ReturnType<typeof vi.fn>;
  requestedUrls: string[];
  resolve(url: string): void;
}

/** 手动 resolve 的假 content loader：url → 未决 Promise（逐 Primitive 1 个假件）。 */
function makeManualLoader(): ManualLoader {
  const resolvers = new Map<string, () => void>();
  const requestedUrls: string[] = [];
  const loader = vi.fn(
    (_ctx: Context, content: { resolvedUrl: string }, _t: Matrix4) => {
      requestedUrls.push(content.resolvedUrl);
      return new Promise<{ primitives: Primitive[]; textures: GPUTexture[] }>((resolve) => {
        resolvers.set(content.resolvedUrl, () =>
          resolve({ primitives: [new FakePrimitive() as unknown as Primitive], textures: [] })
        );
      });
    }
  );
  return {
    loader,
    requestedUrls,
    resolve(url: string): void {
      const r = resolvers.get(url);
      if (!r) throw new Error(`no pending request for ${url}`);
      r();
    },
  };
}

/** tileset.json 的 fetch 桩（content 加载走测试缝，不会 fetch glb）。 */
function stubTilesetFetch(payload: object): void {
  vi.stubGlobal('fetch', vi.fn(async () => ({
    ok: true,
    arrayBuffer: async () =>
      new TextEncoder().encode(JSON.stringify(payload)).buffer as ArrayBuffer,
  })));
}

/** 俯视原点的相机（位置模长 2.0，nadir 朝 (0,0,0)）。 */
function makeNadirCamera(): Camera {
  const camera = new Camera();
  camera.setView({
    destination: { lon: 0, lat: 0, height: Camera.EARTH_SCALE }, // 归一化后 |p| = 2
    orientation: { heading: 0, pitch: -Math.PI / 2 },
  });
  return camera;
}

/** 让微任务/宏任务链（注册、缓存插入）全部落定。 */
async function settle(): Promise<void> {
  for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0));
}

/** 合成树骨架：单位 transform、原点球（半径 0.001 已是归一化尺度）。 */
function treeWith(root: object): object {
  return {
    root: {
      boundingVolume: { sphere: [0, 0, 0, 0.001] },
      ...root,
    },
  };
}

async function makeTileset(
  payload: object,
  loader: ManualLoader['loader'],
  extra?: { cacheCapacity?: number }
): Promise<{ tileset: Tileset3D; collection: PrimitiveCollection }> {
  const { scene, collection } = makeFakeScene();
  stubTilesetFetch(payload);
  const tileset = new Tileset3D({
    url: 'http://test/tileset.json',
    scene,
    maximumSseError: 16,
    ...extra,
    _contentLoader: loader,
  });
  await tileset.ready();
  return { tileset, collection };
}

// SSE 数值背景（d = 2，vh = 1080，fov 60°）：factor = 1080/(2×1.1547) ≈ 467.7
// g = 1e6 → sse ≈ 73（细分）；g = 100 → sse ≈ 0.007（选中自身）

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('Tileset3D – REPLACE 状态机（L0 上屏 → L1 就绪后父隐藏）', () => {
  it('父可见回退 → 子就绪后父 show=false', async () => {
    const manual = makeManualLoader();
    const { tileset, collection } = await makeTileset(treeWith({
      geometricError: 1e6,                       // sse≈73 → 细分
      content: { uri: 'root.glb' },              // REPLACE（缺省）
      children: [{
        geometricError: 100,                     // sse≈0.007 → 选中
        boundingVolume: { sphere: [0, 0, 0, 0.0005] },
        content: { uri: 'child.glb' },
      }],
    }), manual.loader);

    const camera = makeNadirCamera();

    // 帧 1：child 选中；祖先 root 优先入队 → 两个请求都在途
    tileset.update(camera);
    expect(tileset.stats.selected).toBe(1);
    expect(tileset.stats.requested).toBe(2);
    expect(collection.length).toBe(0); // 尚无 Primitive 上屏

    // L0 就绪 → 上屏（回退显示）
    manual.resolve('http://test/root.glb');
    await settle();
    expect(collection.length).toBe(1);

    tileset.update(camera);
    expect(tileset.stats.drawn).toBe(1);
    expect(collection.get(0).show).toBe(true); // L0 先上屏 ✓

    // L1 就绪 → REPLACE 父隐藏、子显示
    manual.resolve('http://test/child.glb');
    await settle();
    expect(collection.length).toBe(2);

    tileset.update(camera);
    expect(tileset.stats.drawn).toBe(1);            // 仍只有一个瓦片可见
    expect(collection.get(0).show).toBe(false);     // REPLACE 父已隐藏 ✓
    expect(collection.get(1).show).toBe(true);
  });
});

describe('Tileset3D – LRU 驱逐（两段式延迟销毁）', () => {
  it('容量 1：载入第二个子瓦片 → 驱逐第一个 → 下一帧真正 remove', async () => {
    const manual = makeManualLoader();
    const { tileset, collection } = await makeTileset(treeWith({
      geometricError: 1e6,
      children: [
        { geometricError: 100, boundingVolume: { sphere: [0, 0, 0, 0.0005] }, content: { uri: 'a.glb' } },
        { geometricError: 100, boundingVolume: { sphere: [0, 0, 0, 0.0006] }, content: { uri: 'b.glb' } },
      ],
    }), manual.loader, { cacheCapacity: 1 });

    const camera = makeNadirCamera();
    tileset.update(camera);
    expect(tileset.stats.requested).toBe(2);

    manual.resolve('http://test/a.glb');
    await settle();
    tileset.update(camera);
    const primA = collection.get(0);
    expect(primA.show).toBe(true);
    expect(tileset.stats.cached).toBe(1);

    // b 插入 → a 被驱逐（墓碑）：延迟销毁第 1 段——尚未 update，
    // a 的 GPU 资源必须还活着（不能在驱逐当刻立即 destroy）
    manual.resolve('http://test/b.glb');
    await settle();
    expect(tileset.stats.cached).toBe(1);        // 驻留只剩 b
    expect(primA.destroyed).toBe(false);         // 墓碑期：未销毁
    expect(collection.contains(primA)).toBe(true);

    // 下一次 update 开头 flush → 真正 remove/destroy（第 2 段，
    // 期间已跨过一次完整 render/submit 边界，满足 WebGPU 约束）
    tileset.update(camera);
    expect(primA.destroyed).toBe(true);
    expect(collection.contains(primA)).toBe(false);
    expect(collection.length).toBe(1); // 只剩 b
  });
});

describe('Tileset3D – 并发上限', () => {
  it('10 个选中瓦片 + 请求永不完成 → 在途恒 ≤ 8', async () => {
    const manual = makeManualLoader();
    const children = Array.from({ length: 10 }, (_, i) => ({
      geometricError: 100,
      boundingVolume: { sphere: [i * 1e-6, 0, 0, 0.0001] },
      content: { uri: `leaf_${i}.glb` },
    }));
    const { tileset } = await makeTileset(
      treeWith({ geometricError: 1e6, children }), manual.loader
    );

    const camera = makeNadirCamera();
    tileset.update(camera);
    expect(tileset.stats.requested).toBe(8); // 上限 8（root 无 content）
    expect(manual.requestedUrls.length).toBe(8);

    tileset.update(camera); // 在途去重：不追加请求
    expect(tileset.stats.requested).toBe(8);
    expect(manual.requestedUrls.length).toBe(8);
  });
});

describe('Tileset3D – destroy 与生命周期', () => {
  it('ready 幂等（同一 Promise）；destroy 卸载已上屏 Primitive', async () => {
    const manual = makeManualLoader();
    const { tileset, collection } = await makeTileset(treeWith({
      geometricError: 100, // 不细分：root 自身选中
      content: { uri: 'root.glb' },
    }), manual.loader);

    expect(tileset.ready()).toBe(tileset.ready()); // 幂等

    const camera = makeNadirCamera();
    tileset.update(camera);
    manual.resolve('http://test/root.glb');
    await settle();
    expect(collection.length).toBe(1);
    tileset.update(camera); // 上屏后跑一次渲染集，统计 drawn
    expect(tileset.stats.drawn).toBe(1);

    tileset.destroy();
    expect(collection.length).toBe(0);
    expect((collection.get(0) as FakePrimitive | undefined)).toBeUndefined();
  });

  it('在途请求于 destroy 后完成 → 不得自注册（防御性释放）', async () => {
    const manual = makeManualLoader();
    const { tileset, collection } = await makeTileset(treeWith({
      geometricError: 100,
      content: { uri: 'root.glb' },
    }), manual.loader);

    const camera = makeNadirCamera();
    tileset.update(camera);
    expect(tileset.stats.requested).toBe(1);

    // 先销毁，再让请求完成 → Primitive 不得进入场景
    tileset.destroy();
    manual.resolve('http://test/root.glb');
    await settle();
    expect(collection.length).toBe(0);
    expect(tileset.stats.cached).toBe(0);
  });
});

// ── 全局 SSE 缩放系数（自动画质第 ① 波第 1 步：SSE 系数通路；设计文档 §4.4 / §6.4 E4）──
//
// 大白话：3D Tiles 挑瓦片的「够不够细」标准可以被一个总系数整体放大——系数越大越容易
// 觉得「够细了」，于是少加载子瓦片；系数为 1 就是原来的标准。
//
// 专业版：SSE（screen space error，屏幕空间误差）只在 shouldRefine 的**比较阈值**上乘
// 系数（`_maximumSseError × _sseScale`），SSE 本身不动——系数为 1 时 `x × 1` 精确，
// 缺省路径逐位不变。瓦片集构造时向 scene 登记（registerLodSource）、destroy 时注销
// （unregisterLodSource），自动画质经这张注册表找到它；两处都是**可选调用**——本文件
// 上面的假 scene 就没有这两个方法。

describe('Tileset3D – 全局 SSE 缩放系数 sseScale（自动画质通路）', () => {
  /** 根节点几何误差（米）：星下点 d = 2（归一化）、视口 1080、fovy 60° 下 SSE ≈ 22.0 ∈ (16, 32]。 */
  const ROOT_GEOMETRIC_ERROR = 3e5;
  /** 本文件所有 update 的缺省视口高。 */
  const VIEWPORT_HEIGHT = 1080;
  /** 细分阈值（makeTileset 传入的 maximumSseError）。 */
  const BASE_MAXIMUM_SSE = 16;

  /** 两层树：根（SSE ≈ 22）+ 两个叶子（geometricError 100 → SSE ≈ 0.007，不再细分）。 */
  function twoLevelTree(): object {
    return treeWith({
      geometricError: ROOT_GEOMETRIC_ERROR,
      children: [
        { geometricError: 100, boundingVolume: { sphere: [0, 0, 0, 0.0005] }, content: { uri: 'a.glb' } },
        { geometricError: 100, boundingVolume: { sphere: [0, 0, 0, 0.0006] }, content: { uri: 'b.glb' } },
      ],
    });
  }

  /** 与 computeTileSse 同式的根节点 SSE（独立转写，给前提自检用；根球心在原点）。 */
  function rootSseOf(camera: Camera): number {
    const distance = Math.hypot(camera.position.x, camera.position.y, camera.position.z);
    return (ROOT_GEOMETRIC_ERROR / Camera.EARTH_SCALE)
      * (VIEWPORT_HEIGHT / (distance * 2 * Math.tan(camera.frustum.fovy / 2)));
  }

  /** 带登记 / 注销间谍的假 scene。 */
  function makeSpyScene(): {
    scene: Scene;
    registerLodSource: ReturnType<typeof vi.fn>;
    unregisterLodSource: ReturnType<typeof vi.fn>;
  } {
    const collection = new PrimitiveCollection();
    const registerLodSource = vi.fn();
    const unregisterLodSource = vi.fn();
    const scene = {
      primitives: collection,
      addPrimitive: (p: Primitive) => { collection.add(p); },
      addTransparentPrimitive: (p: Primitive) => { collection.add(p); },
      registerLodSource,
      unregisterLodSource,
      _context: {} as Context,
    } as unknown as Scene;
    return { scene, registerLodSource, unregisterLodSource };
  }

  it('缺省 1；setSseScale：0 / -1 / NaN / ±Infinity → RangeError 且值不变；同值幂等', async () => {
    const manual = makeManualLoader();
    const { tileset } = await makeTileset(twoLevelTree(), manual.loader);
    expect(tileset.sseScale).toBe(1);
    for (const bad of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(() => tileset.setSseScale(bad), `sseScale=${String(bad)}`).toThrow(RangeError);
      expect(tileset.sseScale, `非法值 ${String(bad)} 不得写入`).toBe(1);
    }
    tileset.setSseScale(2);
    tileset.setSseScale(2); // 幂等：同值再设不变
    expect(tileset.sseScale).toBe(2);
    tileset.setSseScale(1);
    expect(tileset.sseScale).toBe(1);
  });

  it('根节点 SSE ∈ (16, 32]：sseScale = 1 细分到子级（选中 2），= 2 只选根（选中 1），回 1 复原', async () => {
    const manual = makeManualLoader();
    const { tileset } = await makeTileset(twoLevelTree(), manual.loader);
    const camera = makeNadirCamera();

    // 前提自检（手算 ≈ 22.0）：离 16 / 32 两边都有 ≥ 25% 余量，结论不是踩线碰巧
    const rootSse = rootSseOf(camera);
    expect(rootSse).toBeGreaterThan(BASE_MAXIMUM_SSE * 1.25);
    expect(rootSse).toBeLessThan(BASE_MAXIMUM_SSE * 2 * 0.75);

    tileset.update(camera); // 阈值 16：≈ 22 > 16 → 根细分，两个叶子入选
    expect(tileset.stats.selected).toBe(2);

    tileset.setSseScale(2);
    tileset.update(camera); // 阈值 16 × 2 = 32：≈ 22 ≤ 32 → 只选根
    expect(tileset.stats.selected).toBe(1);

    tileset.setSseScale(1);
    tileset.update(camera);
    expect(tileset.stats.selected).toBe(2);
  });

  it('构造时向 scene 登记、destroy() 时注销（各恰一次，入参是瓦片集自己）', async () => {
    const manual = makeManualLoader();
    const { scene, registerLodSource, unregisterLodSource } = makeSpyScene();
    stubTilesetFetch(twoLevelTree());
    const tileset = new Tileset3D({
      url: 'http://test/tileset.json',
      scene,
      maximumSseError: BASE_MAXIMUM_SSE,
      _contentLoader: manual.loader,
    });

    // 登记发生在构造期，不依赖 ready()
    expect(registerLodSource).toHaveBeenCalledTimes(1);
    expect(registerLodSource.mock.calls[0][0]).toBe(tileset);
    expect(unregisterLodSource).not.toHaveBeenCalled();
    await tileset.ready();
    expect(registerLodSource).toHaveBeenCalledTimes(1);

    tileset.destroy();
    tileset.destroy(); // _destroyed 守卫：重复 destroy 不重复注销
    expect(unregisterLodSource).toHaveBeenCalledTimes(1);
    expect(unregisterLodSource.mock.calls[0][0]).toBe(tileset);
    expect(registerLodSource).toHaveBeenCalledTimes(1);
  });

  it('假 scene 没有登记 / 注销方法：构造与 destroy 都不抛（可选调用）', async () => {
    const manual = makeManualLoader();
    // makeTileset 用的 makeFakeScene() 没有 registerLodSource / unregisterLodSource
    const { tileset } = await makeTileset(twoLevelTree(), manual.loader);
    expect(() => tileset.destroy()).not.toThrow();
  });
});

// ── pnts 点云内容（2026-12-18，P0 真实资产兼容）────────────────────────────────
//
// 大白话：以前调度器一看到 .pnts 就直接记失败、不发请求；现在它和别的瓦片一样交给
// loader，loader 把点云装成 PointCloudBatch 挂到 scene.pointClouds，随瓦片显示 / 隐藏 / 驱逐。
// 专业版：`_launchRequests` 不再按 `content.kind === 'pnts'` 短路；`_startRequest` 把
// `built.pointBatches` 以 show=false 加进 `scene.pointClouds` 并随缓存条目记录；渲染集按条目
// 同步 `batch.show`；`_removeEntry` / `_disposeBuilt` 从集合移除并 `destroy()`。

describe('Tileset3D – pnts 点云内容不再被拦截', () => {
  it('pnts 内容入队 → loader 组装 PointCloudBatch → 挂 scene.pointClouds → 随渲染集 show；failed=0', async () => {
    const batch = new PointCloudBatch({} as Context, {
      positions: new Float32Array([0, 0, 0, 1, 0, 0]),
      colors: new Uint32Array([0xff0000ff, 0xff0000ff]),
      center: { x: 1, y: 0, z: 0 },
      radiusMeters: 10,
    });
    const loader = vi.fn(() =>
      Promise.resolve({
        primitives: [], textures: [], batch: null, primitiveBatches: [], pointBatches: [batch],
      })
    );
    const { scene, pointClouds } = makeFakeScene();
    stubTilesetFetch(treeWith({
      geometricError: 100, // 不细分：root 自身选中
      content: { uri: 'cloud.pnts' },
    }));
    const tileset = new Tileset3D({
      url: 'http://test/tileset.json', scene, maximumSseError: 16, _contentLoader: loader as never,
    });
    await tileset.ready();
    const camera = makeNadirCamera();

    tileset.update(camera);
    expect(loader).toHaveBeenCalledTimes(1);
    expect(loader.mock.calls[0][1]).toMatchObject({ kind: 'pnts', resolvedUrl: 'http://test/cloud.pnts' });
    expect(tileset.stats.failed).toBe(0);

    await settle();
    expect(pointClouds.size).toBe(1);
    expect(pointClouds.list[0]).toBe(batch);
    expect(batch.show).toBe(false); // 入场隐藏，等渲染集
    tileset.update(camera);
    expect(batch.show).toBe(true);
    expect(tileset.stats.drawn).toBe(1);

    tileset.destroy();
    expect(pointClouds.size).toBe(0);
    expect(batch.destroyed).toBe(true);
  });

  it('假 scene 没有 pointClouds：点云内容照常加载（可选调用），不抛', async () => {
    const batch = new PointCloudBatch({} as Context, {
      positions: new Float32Array([0, 0, 0]),
      colors: new Uint32Array([0xff0000ff]),
      center: { x: 1, y: 0, z: 0 },
      radiusMeters: 10,
    });
    const loader = vi.fn(() =>
      Promise.resolve({
        primitives: [], textures: [], batch: null, primitiveBatches: [], pointBatches: [batch],
      })
    );
    const collection = new PrimitiveCollection();
    const bareScene = {
      primitives: collection,
      addPrimitive: (p: Primitive) => { collection.add(p); },
      addTransparentPrimitive: (p: Primitive) => { collection.add(p); },
      _context: {} as Context,
    } as unknown as Scene;
    stubTilesetFetch(treeWith({ geometricError: 100, content: { uri: 'cloud.pnts' } }));
    const tileset = new Tileset3D({
      url: 'http://test/tileset.json', scene: bareScene, maximumSseError: 16, _contentLoader: loader as never,
    });
    await tileset.ready();
    tileset.update(makeNadirCamera());
    await settle();
    expect(tileset.stats.failed).toBe(0);
    expect(tileset.stats.cached).toBe(1);
    expect(() => tileset.destroy()).not.toThrow();
    expect(batch.destroyed).toBe(true);
  });
});

// ── TilesetTileCache.insert 返回值（墓碑复活 / 已驻留语义，审查 #6）────────────────
//
// 大白话：同一个瓦片内容被重复「存进缓存」时，缓存会沿用旧条目；旧实现不告诉调用方，
// 调用方刚组装的新图元已经挂进场景、却不在任何缓存条目里——永不销毁，还重复做了拾取注册。
// 专业版：`insert` 返回 true = 新建并驻留；false = key 已驻留 / 从墓碑复活（沿用旧条目，
// 入参 primitives 不被采用）。Tileset3D._startRequest 据此先 insert 再注册场景，false 时
// 直接 `_disposeBuilt(built)`（新产物尚未进场景，安全释放）。

describe('TilesetTileCache – insert 返回值与复活语义', () => {
  const tile = { depth: 0 } as unknown as TileNode;
  class P { destroyed = false; destroy(): void { this.destroyed = true; } }

  it('首次 insert → true；同 key 再 insert → false 且沿用旧 primitives（只刷新 recency）', () => {
    const cache = new TilesetTileCache({ capacity: 4 });
    const a1 = [new P()] as unknown as Primitive[];
    const a2 = [new P()] as unknown as Primitive[];
    expect(cache.insert('a', tile, a1, 1)).toBe(true);
    expect(cache.insert('a', tile, a2, 2)).toBe(false);
    const entry = cache.peek('a')!;
    expect(entry.primitives).toBe(a1);   // 旧条目
    expect(entry.lastFrame).toBe(2);     // recency 刷新
    expect(cache.size).toBe(1);
  });

  it('容量 1：A 被驱逐进墓碑后同 key 再 insert → false 并复活 A 的旧条目（新 primitives 不被采用）', () => {
    const cache = new TilesetTileCache({ capacity: 1 });
    const oldA = [new P()] as unknown as Primitive[];
    const b = [new P()] as unknown as Primitive[];
    const newA = [new P()] as unknown as Primitive[];
    expect(cache.insert('a', tile, oldA, 1)).toBe(true);
    expect(cache.insert('b', tile, b, 2)).toBe(true);      // A 驱逐进墓碑（下一帧销毁）
    expect(cache.has('a')).toBe(false);
    expect(cache.stats.pendingDestroy).toBe(1);
    // 在 flush 之前同 key 到达：复活旧条目，返回 false —— 调用方据此销毁 newA
    expect(cache.insert('a', tile, newA, 3)).toBe(false);
    expect(cache.has('a')).toBe(true);
    expect(cache.peek('a')!.primitives).toBe(oldA);
    expect(cache.stats.pendingDestroy).toBe(0);            // 从墓碑搬回，不再待销毁
    expect(cache.flushDestroyed(10)).toEqual([]);           // A 不会被销毁
    expect(oldA[0].destroyed).toBe(false);
  });

  it('反例守卫：调用方若忽略返回值直接采用新 primitives，新图元就会脱离缓存（本用例钉住契约）', () => {
    const cache = new TilesetTileCache({ capacity: 4 });
    const oldP = [new P()] as unknown as Primitive[];
    const fresh = [new P()] as unknown as Primitive[];
    cache.insert('k', tile, oldP, 1);
    const freshAccepted = cache.insert('k', tile, fresh, 2);
    // 契约：false ⇒ fresh 没有被缓存；若调用方把 fresh 注册进场景又没销毁，就是泄漏
    expect(freshAccepted).toBe(false);
    cache.forEach((entry) => expect(entry.primitives).not.toBe(fresh));
  });
});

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
 * 并发上限 8；destroy 清场（含在途请求不自注册）。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Tileset3D } from '../../src/tileset/Tileset3D';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import type { Scene } from '../../src/scene/Scene';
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

function makeFakeScene(): { scene: Scene; collection: PrimitiveCollection } {
  const collection = new PrimitiveCollection();
  const scene = {
    primitives: collection,
    addPrimitive: (p: Primitive) => { collection.add(p); },
    addTransparentPrimitive: (p: Primitive) => { collection.add(p); },
    _context: {} as Context,
  } as unknown as Scene;
  return { scene, collection };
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

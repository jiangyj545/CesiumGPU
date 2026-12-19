/**
 * tileset3dFastPath.spec.ts – Tileset3D 稳态快路径（W3-C T4）专项单测。
 *
 * 核心方法：黑盒「探针 = 手动改脏可见性 + 断言不被重算」+ 白盒注入（在途/墓碑集合）
 * + 输入往返，逐因子证明守卫的等价性：
 *  - 命中：稳态下同一相机重复 update，手动改脏的显隐不被改写（证明真的跳过了
 *    _buildRenderSet），stats 沿用上一帧快照；
 *  - 逐因子 miss：viewportHeight / 相机位置 / 朝向 / 纵横比（fovy+viewProj）/
 *    setSseScale / setVertexProcessor / setFlattenRegions / clearFlattenRegions /
 *    在途内容 / 在途子树 / 待压平重算队列 / 墓碑待销毁 / 失败重试窗口，任一变化
 *    都必须走完整路径（显隐被恢复 = 红证明：守卫漏了该因子 → 显隐保持脏值 → 变红）；
 *  - 复用结构不串帧：请求队列/去重集跨帧逐步放行、相机近↔远往返、缺叶回退清除、
 *    点云批次随渲染集同步。
 *
 * 红证明说明（每条断言被破坏时谁会变红）：
 *  - 「命中」断言红 = 快路径根本没生效（每次都全量重算把脏值洗掉）；
 *  - 「miss」断言红 = 守卫漏了对应输入因子（陈旧渲染集 = 画面冻结 bug）；
 *  - 「复用」断言红 = 复用数组/Set/池的 clear 缺失或引用跨帧泄漏。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Tileset3D } from '../../src/tileset/Tileset3D';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import type { Scene } from '../../src/scene/Scene';
import { PointCloudBatch, PointCloudCollection } from '../../src/scene/PointCloudCollection';
import { TilesetTileCache } from '../../src/tileset/TilesetTileCache';
import type { TilesetFlattenRegion } from '../../src/tileset/TilesetModifier';
import type { TileNode } from '../../src/tileset/TilesetContentLoader';
import { Camera } from '../../src/scene/Camera';
import { Matrix4 } from '../../src/math/Matrix4';
import type { Context } from '../../src/renderer/Context';
import type { BuiltTileContent } from '../../src/tileset/TilesetPrimitive';

// ── 桩 ───────────────────────────────────────────────────────────────────────

class FakePrimitive {
  show = false; // Tileset3D 注册时先置 false，由渲染集决定显隐
  translucent = false;
  destroyed = false;
  modelMatrix: Matrix4 = Matrix4.identity();
  vertices: Float32Array | null = null;
  destroy(): void { this.destroyed = true; }
  updateVertices(data: Float32Array): void { this.vertices = data; }
}

function makeFakeScene(): {
  scene: Scene;
  collection: PrimitiveCollection;
  pointClouds: PointCloudCollection;
  requestRender: ReturnType<typeof vi.fn>;
} {
  const collection = new PrimitiveCollection();
  const pointClouds = new PointCloudCollection();
  const requestRender = vi.fn();
  const scene = {
    primitives: collection,
    pointClouds,
    addPrimitive: (p: Primitive) => { collection.add(p); },
    addTransparentPrimitive: (p: Primitive) => { collection.add(p); },
    requestRender,
    _context: {} as Context,
  } as unknown as Scene;
  return { scene, collection, pointClouds, requestRender };
}

interface ResolveOpts {
  /** loader 产物带顶点快照（压平重算队列需要）。 */
  withVertices?: boolean;
  /** loader 产物附带点云批次。 */
  pointBatch?: PointCloudBatch;
}

interface ControlledLoader {
  loader: ReturnType<typeof vi.fn>;
  requestedUrls: string[];
  resolve(url: string, opts?: ResolveOpts): void;
  reject(url: string, error?: unknown): void;
}

/** 手动 resolve 的可控 content loader：每次请求记 URL，产物可带顶点快照 / 点云批次。 */
function makeControlledLoader(): ControlledLoader {
  const resolvers = new Map<string, (opts?: ResolveOpts) => void>();
  const rejecters = new Map<string, (error: unknown) => void>();
  const requestedUrls: string[] = [];
  const loader = vi.fn(
    (_ctx: Context, content: { resolvedUrl: string }) => {
      requestedUrls.push(content.resolvedUrl);
      return new Promise<BuiltTileContent>((resolve, reject) => {
        resolvers.set(content.resolvedUrl, (opts) => {
          const prim = new FakePrimitive();
          const built: BuiltTileContent = {
            primitives: [prim as unknown as Primitive],
            textures: [],
            batch: null,
          };
          if (opts?.withVertices) {
            built.sourceVertices = [new Float32Array(8)]; // 1 顶点 × 8 floats
            built.currentVertices = [new Float32Array(8)];
          }
          if (opts?.pointBatch) built.pointBatches = [opts.pointBatch];
          resolve(built);
        });
        rejecters.set(content.resolvedUrl, reject);
      });
    }
  );
  return {
    loader,
    requestedUrls,
    resolve(url: string, opts?: ResolveOpts): void {
      const r = resolvers.get(url);
      if (!r) throw new Error(`no pending request for ${url}`);
      r(opts);
    },
    reject(url: string, error: unknown = new Error('load failed')): void {
      const r = rejecters.get(url);
      if (!r) throw new Error(`no pending request for ${url}`);
      r(error);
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

/** 俯视原点的星下点相机。height 缺省 EARTH_SCALE（归一化 |p| = 2）。 */
function makeNadirCamera(height: number = Camera.EARTH_SCALE): Camera {
  const camera = new Camera();
  camera.setView({
    destination: { lon: 0, lat: 0, height },
    orientation: { heading: 0, pitch: -Math.PI / 2 },
  });
  return camera;
}

/** 让微任务/宏任务链（注册、缓存插入、finally 代数自增）全部落定。 */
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

/** 单叶树：根自身带内容、无子（任何 SSE 下都选中根）。 */
function singleTileTree(): object {
  return treeWith({ geometricError: 100, content: { uri: 'root.glb' } });
}

/** 两层树：根（SSE ≈ 22，细分）+ 两个叶子（geometricError 100 → SSE ≈ 0.007）。 */
function twoLevelTree(): object {
  return treeWith({
    geometricError: 3e5,
    children: [
      { geometricError: 100, boundingVolume: { sphere: [0, 0, 0, 0.0005] }, content: { uri: 'a.glb' } },
      { geometricError: 100, boundingVolume: { sphere: [0, 0, 0, 0.0006] }, content: { uri: 'b.glb' } },
    ],
  });
}

/** 两层树 + 根内容（远机位选根时可显示；近机位 REPLACE 隐藏）。 */
function twoLevelTreeWithRootContent(): object {
  return treeWith({
    geometricError: 3e5,
    content: { uri: 'root.glb' },
    children: [
      { geometricError: 100, boundingVolume: { sphere: [0, 0, 0, 0.0005] }, content: { uri: 'a.glb' } },
      { geometricError: 100, boundingVolume: { sphere: [0, 0, 0, 0.0006] }, content: { uri: 'b.glb' } },
    ],
  });
}

async function makeTileset(
  payload: object,
  loader: ControlledLoader['loader'],
  extra?: { cacheCapacity?: number; requestConcurrency?: number },
): Promise<{
  tileset: Tileset3D;
  collection: PrimitiveCollection;
  pointClouds: PointCloudCollection;
  requestRender: ReturnType<typeof vi.fn>;
}> {
  const { scene, collection, pointClouds, requestRender } = makeFakeScene();
  stubTilesetFetch(payload);
  const tileset = new Tileset3D({
    url: 'http://test/tileset.json',
    scene,
    maximumSseError: 16,
    ...extra,
    _contentLoader: loader as never,
  });
  await tileset.ready();
  return { tileset, collection, pointClouds, requestRender };
}

/** 相机不动时 update 的缺省视口高（与 update 缺省一致，显式写出便于阅读）。 */
const VIEWPORT_HEIGHT = 1080;

/**
 * 单叶树稳态夹具：请求 → resolve → settle → 完整路径上屏。
 * 之后的同相机 update 即快路径命中态。
 */
async function makeSteadySingle(extra?: { cacheCapacity?: number }): Promise<{
  tileset: Tileset3D;
  collection: PrimitiveCollection;
  camera: Camera;
  prim: FakePrimitive;
  controlled: ControlledLoader;
  pointClouds: PointCloudCollection;
  requestRender: ReturnType<typeof vi.fn>;
}> {
  const controlled = makeControlledLoader();
  const { tileset, collection, pointClouds, requestRender } =
    await makeTileset(singleTileTree(), controlled.loader, extra);
  const camera = makeNadirCamera();
  tileset.update(camera);                       // 帧 1：发起 root.glb
  controlled.resolve('http://test/root.glb');   // 落定：入缓存 + finally _stateGen++
  await settle();
  tileset.update(camera);                       // 帧 2：gen 变 → 完整路径，root 上屏
  const prim = collection.get(0) as unknown as FakePrimitive;
  expect(prim.show).toBe(true);
  return { tileset, collection, camera, prim, controlled, pointClouds, requestRender };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

// ── 命中：稳态整段跳过 ───────────────────────────────────────────────────────

describe('Tileset3D 快路径 – 命中', () => {
  it('稳态下同一相机重复 update：手动改脏的显隐不被重算（真的跳过），stats 沿用快照', async () => {
    const { tileset, camera, prim } = await makeSteadySingle();
    expect(tileset.stats).toMatchObject({ selected: 1, requested: 0, cached: 1, drawn: 1 });

    prim.show = false;
    tileset.update(camera);
    expect(prim.show).toBe(false); // 红证明：若快路径未生效，全量重算会把它洗回 true
    expect(tileset.stats.drawn).toBe(1); // 快路径沿用上一帧快照

    // 扰动相机 → 完整路径 → 显隐恢复
    camera.setView({
      destination: { lon: 0, lat: 0, height: Camera.EARTH_SCALE * 1.01 },
      orientation: { heading: 0, pitch: -Math.PI / 2 },
    });
    tileset.update(camera);
    expect(prim.show).toBe(true);
    tileset.destroy();
  });

  it('内容落定后第一次 update 必走完整路径（gen 失效）：root 就绪即上屏', async () => {
    const controlled = makeControlledLoader();
    const { tileset, collection } = await makeTileset(singleTileTree(), controlled.loader);
    const camera = makeNadirCamera();
    tileset.update(camera, VIEWPORT_HEIGHT); // 帧 1：快路径不可用（_fastStateGen = -1）→ 完整路径发起请求
    expect(controlled.requestedUrls).toEqual(['http://test/root.glb']);
    controlled.resolve('http://test/root.glb');
    await settle();
    tileset.update(camera, VIEWPORT_HEIGHT); // 帧 2：finally 里 _stateGen++ → 完整路径重算渲染集
    const rootPrim = collection.get(0) as unknown as FakePrimitive;
    expect(rootPrim.show).toBe(true);
    expect(tileset.stats.drawn).toBe(1);
    tileset.destroy();
  });
});

// ── miss：逐因子破坏（任一因子漏守卫 → 显隐保持脏值 → 断言变红）──────────────

describe('Tileset3D 快路径 – 指纹/状态因子逐个 miss', () => {
  it('viewportHeight 变化 → miss；同值恢复命中', async () => {
    const { tileset, camera, prim } = await makeSteadySingle();
    prim.show = false;
    tileset.update(camera, 720);
    expect(prim.show).toBe(true); // 完整路径重算
    // 新稳态（720）：再命中
    prim.show = false;
    tileset.update(camera, 720);
    expect(prim.show).toBe(false);
    tileset.destroy();
  });

  it('相机位置 / 朝向 / 纵横比变化 → miss（每因子都恢复渲染集）', async () => {
    const { tileset, camera, prim } = await makeSteadySingle();
    // 先确认稳态命中
    prim.show = false;
    tileset.update(camera);
    expect(prim.show).toBe(false);
    // ① 位置变化
    camera.setView({
      destination: { lon: 0, lat: 0, height: Camera.EARTH_SCALE * 1.01 },
      orientation: { heading: 0, pitch: -Math.PI / 2 },
    });
    tileset.update(camera);
    expect(prim.show).toBe(true);
    // ② 再稳态 → 朝向变化
    prim.show = false;
    tileset.update(camera);
    expect(prim.show).toBe(false);
    camera.setView({
      destination: { lon: 0, lat: 0, height: Camera.EARTH_SCALE * 1.01 },
      orientation: { heading: 0, pitch: -Math.PI / 2 + 0.02 },
    });
    tileset.update(camera);
    expect(prim.show).toBe(true);
    // ③ 再稳态 → 纵横比变化（改变 fovy/投影 → viewProj 指纹必然不同）
    prim.show = false;
    tileset.update(camera);
    expect(prim.show).toBe(false);
    camera.setAspectRatio(1.5);
    tileset.update(camera);
    expect(prim.show).toBe(true);
    tileset.destroy();
  });

  it('setSseScale：同值幂等不破坏命中；改值 / setVertexProcessor / setFlattenRegions / clearFlattenRegions → miss', async () => {
    const { tileset, camera, prim } = await makeSteadySingle();
    // 同值 setSseScale(1)：值未变 → 不 bump gen → 快路径仍命中
    tileset.setSseScale(1);
    prim.show = false;
    tileset.update(camera);
    expect(prim.show).toBe(false);
    // 改值 → gen++ → miss
    tileset.setSseScale(2);
    tileset.update(camera);
    expect(prim.show).toBe(true);
    // 回 1 → miss（新稳态再命中）
    tileset.setSseScale(1);
    tileset.update(camera);
    expect(prim.show).toBe(true);
    prim.show = false;
    tileset.update(camera);
    expect(prim.show).toBe(false);
    // setVertexProcessor(null)（当前本就是 null，仍 gen++）→ miss
    tileset.setVertexProcessor(null);
    tileset.update(camera);
    expect(prim.show).toBe(true);
    // setFlattenRegions([])（无激活区、条目无顶点快照，仅 gen++）→ miss
    prim.show = false;
    tileset.update(camera);
    expect(prim.show).toBe(false);
    tileset.setFlattenRegions([]);
    tileset.update(camera);
    expect(prim.show).toBe(true);
    // clearFlattenRegions() → miss
    prim.show = false;
    tileset.update(camera);
    expect(prim.show).toBe(false);
    tileset.clearFlattenRegions();
    tileset.update(camera);
    expect(prim.show).toBe(true);
    tileset.destroy();
  });

  it('在途内容请求（_inflight > 0）→ miss：另一叶未落定期间不得走快路径', async () => {
    const controlled = makeControlledLoader();
    const { tileset, collection } = await makeTileset(twoLevelTree(), controlled.loader);
    const camera = makeNadirCamera();
    tileset.update(camera); // 两叶同时请求
    expect(controlled.requestedUrls.length).toBe(2);
    controlled.resolve('http://test/a.glb');
    await settle();          // a 落定（gen++）；b 仍在途
    tileset.update(camera);  // gen 变 → 完整路径；a 上屏
    const primA = collection.get(0) as unknown as FakePrimitive;
    expect(primA.show).toBe(true);

    primA.show = false;
    tileset.update(camera);  // gen 未变，但 b 在途 → 守卫必须 miss
    expect(primA.show).toBe(true); // 红证明：inflight 守卫缺失 → 显隐保持脏值

    // b 落定后进入稳态
    controlled.resolve('http://test/b.glb');
    await settle();
    tileset.update(camera);
    const primB = collection.get(1) as unknown as FakePrimitive;
    expect(primB.show).toBe(true);
    expect(tileset.stats).toMatchObject({ selected: 2, requested: 0, cached: 2, drawn: 2 });
    tileset.destroy();
  });

  it('在途子树（_subtreeInflight > 0）→ miss（白盒注入）；清空后恢复命中', async () => {
    const { tileset, camera, prim } = await makeSteadySingle();
    const internals = tileset as unknown as { _subtreeInflight: Set<string> };
    internals._subtreeInflight.add('http://test/subtree.bin');
    prim.show = false;
    tileset.update(camera);
    expect(prim.show).toBe(true); // 子树在途 → 完整路径
    internals._subtreeInflight.delete('http://test/subtree.bin');
    prim.show = false;
    tileset.update(camera);
    expect(prim.show).toBe(false); // 恢复命中
    tileset.destroy();
  });

  it('墓碑待销毁（pendingDestroy > 0）→ miss 并真正销毁（白盒注入幽灵条目绕过 gen）', async () => {
    const { tileset, collection, camera, prim } =
      await makeSteadySingle({ cacheCapacity: 1 });
    const internals = tileset as unknown as { _frame: number; _cache: TilesetTileCache };
    const ghostNode = { refine: 'REPLACE', parent: null } as unknown as TileNode;
    // 直接向容量 1 的缓存插一条幽灵条目（绕过 _stateGen）：驱逐 root.glb 进入墓碑，
    // 代数与相机指纹都不变 —— 单独验证 pendingDestroy 守卫
    internals._cache.insert('http://test/ghost.glb', ghostNode, [], internals._frame);
    expect(internals._cache.pendingDestroy).toBe(1);
    expect(prim.destroyed).toBe(false);
    tileset.update(camera); // 若守卫漏墓碑 → 快路径命中 → prim 永不被销毁
    expect(prim.destroyed).toBe(true);
    expect(collection.length).toBe(0);
    tileset.destroy();
  });

  it('待压平重算队列非空（_flattenPending > 0）→ miss 并继续泵完；泵空后恢复命中', async () => {
    const controlled = makeControlledLoader();
    const { tileset, collection, requestRender } =
      await makeTileset(twoLevelTreeWithRootContent(), controlled.loader);
    const camera = makeNadirCamera();
    tileset.update(camera); // root/a/b 三块同时请求
    for (const name of ['root.glb', 'a.glb', 'b.glb']) {
      controlled.resolve(`http://test/${name}`, { withVertices: true });
    }
    await settle();
    tileset.update(camera); // 完整路径：a、b 可见，root（REPLACE 且有已加载子）隐藏
    const primOf = (idx: number) => collection.get(idx) as unknown as FakePrimitive;
    expect(primOf(0).show).toBe(false);
    expect(primOf(1).show).toBe(true);
    expect(primOf(2).show).toBe(true);

    // 全禁用压平区：仍会为全部驻留瓦片排入重算队列（3 条）
    const region: TilesetFlattenRegion = {
      id: 'r', polygon: [[0, 0], [1, 0], [1, 1], [0, 1]], targetHeight: 0, enabled: false,
    };
    tileset.setFlattenRegions([region]);
    expect(tileset.flattenPendingCount).toBe(3);

    // 假时钟：每帧预算 FLATTEN_FRAME_BUDGET_MS 内只处理 1 条就超预算
    let nowValue = 0;
    const nowSpy = vi.spyOn(performance, 'now').mockImplementation(() => {
      const v = nowValue;
      nowValue += 100;
      return v;
    });
    tileset.update(camera);
    nowSpy.mockRestore();
    expect(tileset.flattenPendingCount).toBe(2);

    // 队列非空期间不得走快路径：改脏显隐必须被完整路径洗回
    const leafPrim = primOf(1);
    leafPrim.show = false;
    const rendersBefore = requestRender.mock.calls.length;
    tileset.update(camera);
    expect(tileset.flattenPendingCount).toBe(0);
    expect(leafPrim.show).toBe(true); // 红证明：flattenPending 守卫缺失 → 保持脏值
    expect(requestRender.mock.calls.length).toBeGreaterThan(rendersBefore);

    // 泵空后恢复命中
    leafPrim.show = false;
    tileset.update(camera);
    expect(leafPrim.show).toBe(false);
    tileset.destroy();
  });

  it('失败重试窗口：窗口内不阻断命中；临近到期/到期强制完整路径并按窗口重试', async () => {
    const controlled = makeControlledLoader();
    const { tileset, collection } = await makeTileset(treeWith({
      geometricError: 1e6,
      content: { uri: 'root.glb' },
      children: [{ geometricError: 100, boundingVolume: { sphere: [0, 0, 0, 0.0005] }, content: { uri: 'child.glb' } }],
    }), controlled.loader);
    const camera = makeNadirCamera();
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const clock = { t: 1_000_000 };
    const nowSpy = vi.spyOn(performance, 'now').mockImplementation(() => clock.t);

    tileset.update(camera); // root（祖先预取，距离更小排前）+ child
    expect(controlled.requestedUrls.length).toBe(2);
    controlled.resolve('http://test/root.glb');
    await settle();
    controlled.reject('http://test/child.glb');
    await settle();
    expect(tileset.stats.failed).toBe(1);

    tileset.update(camera); // gen 变 → 完整路径；root 作为回退显示
    const rootPrim = collection.get(0) as unknown as FakePrimitive;
    expect(rootPrim.show).toBe(true);
    expect(controlled.requestedUrls.length).toBe(2); // 窗口内不重发

    // ① 窗口内（age = 10s ≤ 29s 保护边）→ 允许快路径（历史语义：_isFailed 恒跳过请求）
    clock.t += 10_000;
    rootPrim.show = false;
    tileset.update(camera);
    expect(rootPrim.show).toBe(false); // 命中
    expect(controlled.requestedUrls.length).toBe(2);

    // ② 临近到期（age = 29.5s > 29s 保护边）→ 守卫 miss 走完整路径，但仍不重发
    clock.t += 19_500;
    tileset.update(camera);
    expect(rootPrim.show).toBe(true);
    expect(controlled.requestedUrls.length).toBe(2);
    expect(tileset.stats.failed).toBe(1);

    // ③ 到期（age = 30.1s）→ 守卫删除过期条目（惰性语义、不计 failed）并完整路径重试
    clock.t += 600;
    tileset.update(camera);
    expect(controlled.requestedUrls.length).toBe(3);
    expect(controlled.requestedUrls[2]).toBe('http://test/child.glb');
    expect(tileset.stats.failed).toBe(1);

    // 重试成功 → child 上屏、root 隐藏；新稳态命中
    nowSpy.mockRestore();
    controlled.resolve('http://test/child.glb');
    await settle();
    tileset.update(camera);
    const childPrim = collection.get(1) as unknown as FakePrimitive;
    expect(childPrim.show).toBe(true);
    expect(rootPrim.show).toBe(false);
    childPrim.show = false;
    tileset.update(camera);
    expect(childPrim.show).toBe(false); // 命中
    tileset.destroy();
  });
});

// ── 复用结构不串帧（请求队列 / 相机往返 / 回退集 / 点云批次 / destroy）────────

describe('Tileset3D 快路径 – 复用结构不串帧', () => {
  it('请求队列/去重集跨帧复用：并发 1 + 三叶逐个放行，请求不重不漏；稳态后零请求', async () => {
    const controlled = makeControlledLoader();
    const { tileset } = await makeTileset(treeWith({
      geometricError: 1e6,
      children: [
        { geometricError: 100, boundingVolume: { sphere: [0, 0, 0, 0.0005] }, content: { uri: 'a.glb' } },
        { geometricError: 100, boundingVolume: { sphere: [0.0004, 0, 0, 0.0005] }, content: { uri: 'b.glb' } },
        { geometricError: 100, boundingVolume: { sphere: [-0.0004, 0, 0, 0.0005] }, content: { uri: 'c.glb' } },
      ],
    }), controlled.loader, { requestConcurrency: 1 });
    const camera = makeNadirCamera();

    tileset.update(camera);
    expect(controlled.requestedUrls.length).toBe(1);
    // 在途期间重复 update：完整路径（inflight 守卫）+ 去重集，不重复发
    tileset.update(camera);
    expect(controlled.requestedUrls.length).toBe(1);

    controlled.resolve(controlled.requestedUrls[0]);
    await settle();
    tileset.update(camera); // gen 变 → 完整路径；去重集已清 → 放行第 2 个
    expect(controlled.requestedUrls.length).toBe(2);
    // 第 2 个在途期间重复 update：去重集复用后仍不重发
    tileset.update(camera);
    expect(controlled.requestedUrls.length).toBe(2);

    controlled.resolve(controlled.requestedUrls[1]);
    await settle();
    tileset.update(camera);
    expect(controlled.requestedUrls.length).toBe(3);
    expect(new Set(controlled.requestedUrls).size).toBe(3); // 三个不同 URL，不重不漏

    controlled.resolve(controlled.requestedUrls[2]);
    await settle();
    tileset.update(camera);
    expect(tileset.stats).toMatchObject({ selected: 3, requested: 0, cached: 3, drawn: 3 });
    // 稳态命中：不再发任何请求
    tileset.update(camera);
    expect(controlled.requestedUrls.length).toBe(3);
    tileset.destroy();
  });

  it('相机近↔远往返（选叶↔选根）：复用选中池/渲染集集不串帧；稳态命中仅在同相机', async () => {
    const controlled = makeControlledLoader();
    const { tileset, collection } =
      await makeTileset(twoLevelTreeWithRootContent(), controlled.loader);
    const near = makeNadirCamera();                       // |p| = 2 → 根 SSE ≈ 22 > 16 → 选两叶
    const far = makeNadirCamera(Camera.EARTH_SCALE * 3);  // |p| = 4 → 根 SSE ≈ 11 ≤ 16 → 只选根
    tileset.update(near);
    for (const name of ['root.glb', 'a.glb', 'b.glb']) {
      controlled.resolve(`http://test/${name}`);
    }
    await settle();
    const primOf = (idx: number) => collection.get(idx) as unknown as FakePrimitive;

    // 近：a、b 选中可见；root（REPLACE 且有已加载子）隐藏
    tileset.update(near);
    expect(tileset.stats).toMatchObject({ selected: 2, drawn: 2 });
    expect(primOf(0).show).toBe(false);
    expect(primOf(1).show).toBe(true);
    expect(primOf(2).show).toBe(true);

    // 远：只选根（REPLACE 父显示、叶子隐藏）
    tileset.update(far);
    expect(tileset.stats).toMatchObject({ selected: 1, drawn: 1 });
    expect(primOf(0).show).toBe(true);
    expect(primOf(1).show).toBe(false);
    expect(primOf(2).show).toBe(false);

    // 远稳态命中（改脏根显隐不被洗回）
    primOf(0).show = false;
    tileset.update(far);
    expect(primOf(0).show).toBe(false); // 命中
    expect(tileset.stats.drawn).toBe(1);

    // 回近：指纹变 → 完整路径；叶显示、根隐藏（选中池 / 渲染集集复用不残留）
    tileset.update(near);
    expect(tileset.stats).toMatchObject({ selected: 2, drawn: 2 });
    expect(primOf(0).show).toBe(false);
    expect(primOf(1).show).toBe(true);
    expect(primOf(2).show).toBe(true);

    // 近稳态命中
    primOf(1).show = false;
    tileset.update(near);
    expect(primOf(1).show).toBe(false); // 命中
    tileset.destroy();
  });

  it('缺叶回退集复用不残留：子未就绪时父作回退显示，子就绪后父立即隐藏（_fallbackVisible.clear）', async () => {
    const controlled = makeControlledLoader();
    const { tileset, collection } =
      await makeTileset(twoLevelTreeWithRootContent(), controlled.loader);
    const near = makeNadirCamera();
    tileset.update(near); // root/a/b 同时请求
    expect(controlled.requestedUrls.length).toBe(3);
    controlled.resolve('http://test/root.glb');
    controlled.resolve('http://test/a.glb');
    await settle();

    // b 仍在途：父（root）作为 b 的回退显示；a 选中显示
    tileset.update(near);
    const primOf = (idx: number) => collection.get(idx) as unknown as FakePrimitive;
    expect(primOf(0).show).toBe(true);  // 回退祖先
    expect(primOf(1).show).toBe(true);  // 选中叶 a

    // b 落定：回退集必须被清空 → root 隐藏、b 显示
    controlled.resolve('http://test/b.glb');
    await settle();
    tileset.update(near);
    expect(primOf(0).show).toBe(false); // 红证明：clear 缺失 → 残留 true
    expect(primOf(1).show).toBe(true);
    expect(primOf(2).show).toBe(true);
    expect(tileset.stats).toMatchObject({ selected: 2, requested: 0, cached: 3, drawn: 2 });

    // 稳态命中
    primOf(2).show = false;
    tileset.update(near);
    expect(primOf(2).show).toBe(false);
    tileset.destroy();
  });

  it('点云批次随渲染集同步：快路径命中时保持脏值，相机变化后完整路径恢复', async () => {
    const batch = new PointCloudBatch({} as Context, {
      positions: new Float32Array([0, 0, 0, 1, 0, 0]),
      colors: new Uint32Array([0xff0000ff, 0xff0000ff]),
      center: { x: 1, y: 0, z: 0 },
      radiusMeters: 10,
    });
    const controlled = makeControlledLoader();
    const { tileset, collection, pointClouds } =
      await makeTileset(singleTileTree(), controlled.loader);
    const camera = makeNadirCamera();
    tileset.update(camera); // 请求 root.glb
    controlled.resolve('http://test/root.glb', { pointBatch: batch });
    await settle();
    tileset.update(camera); // 完整路径：primitive 与 batch 同时上屏
    const rootPrim = collection.get(0) as unknown as FakePrimitive;
    expect(pointClouds.size).toBe(1);
    expect(pointClouds.list[0]).toBe(batch);
    expect(batch.show).toBe(true);
    expect(rootPrim.show).toBe(true);

    // 稳态命中：改脏 batch.show 不被渲染集改写
    batch.show = false;
    tileset.update(camera);
    expect(batch.show).toBe(false); // 红证明：若快路径未生效 → 被洗回 true

    // 相机扰动 → 完整路径 → primitive 与 batch 同步恢复
    rootPrim.show = false;
    camera.setView({
      destination: { lon: 0, lat: 0, height: Camera.EARTH_SCALE * 1.01 },
      orientation: { heading: 0, pitch: -Math.PI / 2 },
    });
    tileset.update(camera);
    expect(batch.show).toBe(true);
    expect(rootPrim.show).toBe(true);
    tileset.destroy();
    expect(pointClouds.size).toBe(0);
    expect(batch.destroyed).toBe(true);
  });

  it('destroy：清空复用结构，destroy 后 update 为 no-op', async () => {
    const { tileset, collection, camera, prim } = await makeSteadySingle();
    tileset.destroy();
    expect(prim.destroyed).toBe(true);
    expect(collection.length).toBe(0);
    expect(tileset.stats).toMatchObject({ selected: 0, cached: 0, drawn: 0 });
    prim.show = false;
    tileset.update(camera); // 已销毁 → 静默 no-op
    expect(prim.show).toBe(false);
    expect(tileset.stats.drawn).toBe(0);
  });
});

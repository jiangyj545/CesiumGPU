/**
 * entityUpdaterEdgeCases.spec.ts – 引擎契约：EntityVisualizer 四个逐帧更新器
 * （_updateModel / _updatePath / _updateFlowArrow / _updateCylinder）的边界情况。
 *
 * 背景（2026-11-25）：更新器只在「首次出现」时建资源，之后几类变化不被响应——
 *   ①a model.uri 换了不重载（旧条件只认 modelLoadingUri，加载完成即清空）；
 *   ①b position 变空时已加载的模型停在最后位姿、也不再跟随 entity.show
 *      （`if (!entry.model || !position) return` 排在 show 同步之前）；
 *   ② path 还在而 position 变空：旧轨迹既不隐藏也不再跟随 entity.show；
 *   ③ 仍是 type:'flow' 但材质参数 / polyline.width 变了：旧 FlowArrow 实例
 *      不重建，新参数不生效（实例只在构造时读材质）；
 *   ④ cylinder.length 变成 ≤ 0 / 非有限数：旧柱体留在场景里。
 *
 * 搭桩同 entityUntrackCleanup / entityPolylineShow.spec：Context 用 Proxy device
 * 桩（node 无 WebGPU，图元构造只读 usage 位标志）；host 的 primitives.remove 记入
 * removed，`live()` = 仍在场的图元。模型加载用 `vi.spyOn(Model, 'fromGltfAsync')`
 * 换成手动结算的 Promise（返回记录型假模型），用来排布 uri 切换与加载完成的先后。
 * FlowArrow 用真 FlowArrowPolyline（构造 / setPositions / destroy 不触 GPU），
 * 经真 EffectManager 挂载，`effects.list` = 在场实例。
 *
 * 第二批（2026-11-25，真机验证打回）：
 *   - 柱体重建后位姿漏发：移除 / 新建柱体时没清位姿缓存（cylinderLastPos /
 *     cylinderLastOrient），位置没变的重建那一帧新图元停在单位阵（地心）。
 *     ④ 的用例改为断言「新图元 modelMatrix 平移列 = 实体位置」。
 *   - 实体模型缩放被乘两次：有效缩放拼进了框架矩阵，`Model.fromGltfAsync`
 *     又收到 `model.scale`，而 Model 内部会把 `_scale` 再乘一次（米制模型
 *     (1/6378137)² 肉眼不可见）。用真 Model + 最小 GLB 走完 EntityVisualizer，
 *     断言子图元基底列范数 = 有效缩放（恰好一次）。
 */
import { afterEach, describe, expect, it, vi, type Mock } from 'vitest';
import { EntityVisualizer, type EntityVisualizerHost } from '../../src/scene/EntityVisualizer';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import { Model } from '../../src/scene/Model';
import { Matrix4 } from '../../src/math/Matrix4';
import { Quaternion } from '../../src/math/Quaternion';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import {
  Entity,
  type CylinderGraphics,
  type ModelGraphics,
  type PolylineGraphics,
} from '../../src/dataSource/Entity';
import { DistanceDisplayCondition } from '../../src/dataSource/BillboardStyle';
import { Context } from '../../src/renderer/Context';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { EffectManager } from '../../src/effect/EffectManager';
import { FlowArrowPolyline } from '../../src/effect/FlowArrowPolyline';
import type { FlowArrowPolylineMaterial } from '../../src/effect/FlowArrowMath';
import { composeEntityFrameMatrix } from '../../src/scene/EntityModelMatrix';
import { buildGlb } from '../loader/helpers';

const EARTH = 6378137.0;
/** 实体位置（lon 0 / lat 0 地表）。 */
const entityAt = new Cartesian3(1, 0, 0);
/** flow 折线的两个端点。 */
const LINE = [new Cartesian3(1, 0, 0), new Cartesian3(0, 1, 0)];

// node 无 WebGPU 全局：Primitive 构造只读 usage 位标志常量，stub 即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

/** 本用例创建的 blob URL（真 Model 加载用），用例结束统一 revoke。 */
const blobUrls: string[] = [];

afterEach(() => {
  for (const url of blobUrls) URL.revokeObjectURL(url);
  blobUrls.length = 0;
  vi.restoreAllMocks(); // Model.fromGltfAsync / console.error 的 spy 不跨用例
});

/** Proxy device：任意方法调用返回空对象（Primitive 构造 / destroy 足够，无真实 GPU）。 */
function stubContext(): Context {
  const device = new Proxy(
    {},
    {
      get: (_target, prop) => {
        if (prop === 'queue') {
          return {
            writeBuffer: () => undefined,
            copyExternalImageToTexture: () => undefined,
            writeTexture: () => undefined,
          };
        }
        return () => ({ label: String(prop), destroy: () => undefined });
      },
    }
  ) as unknown as GPUDevice;
  return {
    device,
    writeBuffer: () => undefined,
    createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
}

/** 相机与 entityAt 相距 distanceMetres（同向径向，纯数值可控）。 */
function cameraAt(distanceMetres: number): Cartesian3 {
  return new Cartesian3(1 + distanceMetres / EARTH, 0, 0);
}

/**
 * 记录型 host：add* 入 added、primitives.remove 入 removed；`live()` = 仍在场的
 * 图元。特效走真 EffectManager（add / remove 上挂 spy 记调用）。
 */
function makeVisualizer(collection: EntityCollection, cameraDistanceMetres = 2000) {
  const added: Primitive[] = [];
  const removed: Primitive[] = [];
  const effects = new EffectManager();
  const addEffect = vi.spyOn(effects, 'add');
  const removeEffect = vi.spyOn(effects, 'remove');
  const camera = { position: cameraAt(cameraDistanceMetres), frustum: { fov: 1 } };
  const context = stubContext();
  const host: EntityVisualizerHost & { _context: Context } = {
    primitives: {
      remove: (p: Primitive) => {
        removed.push(p);
      },
    } as unknown as PrimitiveCollection,
    addPrimitive: (p) => added.push(p),
    addTransparentPrimitive: (p) => added.push(p),
    camera,
    viewportHeightPx: 800,
    effects,
    // 真 Model.fromGltfAsync 经 scene._context 取 Context（Scene 同款）。
    _context: context,
  };
  const visualizer = new EntityVisualizer(context, collection, host);
  const live = (): Primitive[] => added.filter((p) => !removed.includes(p));
  return { visualizer, added, removed, live, effects, addEffect, removeEffect, camera };
}

/** 建集合 + 可视化器并挂一个实体。 */
function setup(entity: Entity, cameraDistanceMetres = 2000) {
  const collection = new EntityCollection();
  collection.add(entity);
  return makeVisualizer(collection, cameraDistanceMetres);
}

/** 唯一在场的图元（本 spec 的 path / cylinder 实体只建 1 个图元）。 */
function onlyLive(live: Primitive[]): Primitive {
  expect(live, '场上应恰有 1 个图元').toHaveLength(1);
  return live[0];
}

// ── ① model ─────────────────────────────────────────────────────────────────

/** 记录型假模型：只需 Model 的 show / modelMatrix / destroy / applyModelMatrix。 */
interface FakeModel {
  show: boolean;
  modelMatrix: Matrix4;
  destroy: Mock<() => void>;
  applyModelMatrix: Mock<() => void>;
}

const fakeModel = (): FakeModel => ({
  show: true,
  modelMatrix: Matrix4.identity(),
  destroy: vi.fn(),
  applyModelMatrix: vi.fn(),
});

const asModel = (fake: FakeModel): Model => fake as unknown as Model;

/** 手动结算的模型加载：resolve 前「加载中」。 */
function deferredModel(): {
  promise: Promise<Model>;
  resolve: (model: Model) => void;
  reject: (reason: unknown) => void;
} {
  let resolve!: (model: Model) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<Model>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

/** 跑完已入队的微任务（fromGltfAsync 的 .then / .catch 回调）。 */
async function settle(): Promise<void> {
  for (let i = 0; i < 4; i++) await Promise.resolve();
}

/** Model.fromGltfAsync 换成 spy：默认永不结算，用例按需排队 / 手动结算。 */
function spyOnModelLoad() {
  return vi.spyOn(Model, 'fromGltfAsync').mockImplementation(
    () => new Promise<Model>(() => undefined)
  );
}

/** 换 uri 的两种页面写法：经 entity.model setter（触发 definitionChanged）/ 原地改字段（只靠逐帧轮询）。 */
type UriSwitch = 'setter' | 'in-place';
const URI_SWITCHES: Array<[string, UriSwitch]> = [
  ['entity.model setter', 'setter'],
  ['原地改 model.uri', 'in-place'],
];

/** 带 uri 的模型实体；`switchTo(uri)` 按指定写法换 uri。 */
function modelEntity(switchMode: UriSwitch): {
  entity: Entity;
  switchTo: (uri: string) => void;
} {
  const graphics: ModelGraphics = { uri: 'a.glb' };
  const entity = new Entity({ position: entityAt, model: graphics });
  const switchTo = (uri: string): void => {
    if (switchMode === 'setter') {
      entity.model = { uri }; // definitionChanged → _rebuild（本实体无 polygon / polyline 图元）
    } else {
      graphics.uri = uri; // 无 definitionChanged
    }
  };
  return { entity, switchTo };
}

describe('① model：uri 变化重载；position 变空隐藏', () => {
  it.each(URI_SWITCHES)('①a 加载完成后换 uri（%s）：旧模型 destroy，按新 uri 重新加载并接管位姿', async (_label, mode) => {
    const loadSpy = spyOnModelLoad();
    const firstLoad = deferredModel();
    const secondLoad = deferredModel();
    loadSpy
      .mockImplementationOnce(() => firstLoad.promise)
      .mockImplementationOnce(() => secondLoad.promise);
    const { entity, switchTo } = modelEntity(mode);
    const { visualizer } = setup(entity);

    visualizer.update(0.1);
    expect(loadSpy).toHaveBeenCalledTimes(1);
    expect(loadSpy.mock.calls[0][0]).toMatchObject({ url: 'a.glb', scale: 1 });

    const modelA = fakeModel();
    firstLoad.resolve(asModel(modelA));
    await settle();
    visualizer.update(0.2);
    visualizer.update(0.3);
    expect(modelA.applyModelMatrix).toHaveBeenCalledTimes(2);
    expect(modelA.modelMatrix.values[12]).toBeCloseTo(1, 9); // 位姿跟随 entityAt

    switchTo('b.glb');
    visualizer.update(0.4);
    expect(modelA.destroy).toHaveBeenCalledTimes(1);
    expect(loadSpy).toHaveBeenCalledTimes(2);
    expect(loadSpy.mock.calls[1][0]).toMatchObject({ url: 'b.glb' });

    visualizer.update(0.5); // 新模型加载中：旧模型不再被更新，也不重复发起加载
    expect(modelA.applyModelMatrix).toHaveBeenCalledTimes(2);
    expect(loadSpy).toHaveBeenCalledTimes(2);

    const modelB = fakeModel();
    secondLoad.resolve(asModel(modelB));
    await settle();
    visualizer.update(0.6);
    expect(modelB.destroy).not.toHaveBeenCalled();
    expect(modelB.applyModelMatrix).toHaveBeenCalledTimes(1);
    expect(modelB.modelMatrix.values[12]).toBeCloseTo(1, 9);
    expect(modelB.show).toBe(true);
  });

  it.each(URI_SWITCHES)('①a 加载中换 uri（%s）：先到的新模型接管，迟到的旧加载被销毁、不覆盖', async (_label, mode) => {
    const loadSpy = spyOnModelLoad();
    const loadA = deferredModel();
    const loadB = deferredModel();
    loadSpy
      .mockImplementationOnce(() => loadA.promise)
      .mockImplementationOnce(() => loadB.promise);
    const { entity, switchTo } = modelEntity(mode);
    const { visualizer } = setup(entity);

    visualizer.update(0.1); // 发起 a.glb
    switchTo('b.glb');
    visualizer.update(0.2); // a 仍在加载 → 发起 b.glb
    expect(loadSpy).toHaveBeenCalledTimes(2);

    const modelB = fakeModel();
    loadB.resolve(asModel(modelB));
    await settle();
    visualizer.update(0.3);
    expect(modelB.applyModelMatrix).toHaveBeenCalledTimes(1);

    const modelA = fakeModel();
    loadA.resolve(asModel(modelA)); // a 迟到
    await settle();
    expect(modelA.destroy).toHaveBeenCalledTimes(1);
    expect(modelB.destroy).not.toHaveBeenCalled();
    modelB.applyModelMatrix.mockClear();
    visualizer.update(0.4);
    expect(modelB.applyModelMatrix).toHaveBeenCalledTimes(1); // 场上仍是 b
  });

  it.each(URI_SWITCHES)('①a 加载中换 uri（%s）后旧加载迟到失败：不清掉新 uri 的加载状态（不重复发起加载）', async (_label, mode) => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const loadSpy = spyOnModelLoad();
    const loadA = deferredModel();
    const loadB = deferredModel();
    loadSpy
      .mockImplementationOnce(() => loadA.promise)
      .mockImplementationOnce(() => loadB.promise);
    const { entity, switchTo } = modelEntity(mode);
    const { visualizer } = setup(entity);

    visualizer.update(0.1);
    switchTo('b.glb');
    visualizer.update(0.2);
    expect(loadSpy).toHaveBeenCalledTimes(2);

    loadA.reject(new Error('late failure: a.glb'));
    await settle();
    expect(errorSpy).toHaveBeenCalledTimes(1);
    expect(errorSpy.mock.calls[0][1]).toBe('a.glb'); // 报的是发起加载时的 uri

    visualizer.update(0.3); // b 仍在加载：不得对 b.glb 重复发起
    expect(loadSpy).toHaveBeenCalledTimes(2);

    const modelB = fakeModel();
    loadB.resolve(asModel(modelB));
    await settle();
    visualizer.update(0.4);
    expect(modelB.applyModelMatrix).toHaveBeenCalledTimes(1);
    expect(modelB.destroy).not.toHaveBeenCalled();
  });

  it('①a 加载失败：记录清空，下一帧按同一 uri 重试（行为不变）', async () => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const loadSpy = spyOnModelLoad();
    const failed = deferredModel();
    const retry = deferredModel();
    loadSpy
      .mockImplementationOnce(() => failed.promise)
      .mockImplementationOnce(() => retry.promise);
    const entity = new Entity({ position: entityAt, model: { uri: 'a.glb' } });
    const { visualizer } = setup(entity);

    visualizer.update(0.1);
    failed.reject(new Error('boom'));
    await settle();
    expect(errorSpy).toHaveBeenCalledTimes(1);

    visualizer.update(0.2);
    expect(loadSpy).toHaveBeenCalledTimes(2);
    expect(loadSpy.mock.calls[1][0]).toMatchObject({ url: 'a.glb' });

    const model = fakeModel();
    retry.resolve(asModel(model));
    await settle();
    visualizer.update(0.3);
    expect(model.applyModelMatrix).toHaveBeenCalledTimes(1);
  });

  it('①a 加载期间实体离开集合：迟到的加载被销毁（「实体已被移除就丢弃」保留）', async () => {
    const loadSpy = spyOnModelLoad();
    const pending = deferredModel();
    loadSpy.mockImplementationOnce(() => pending.promise);
    const collection = new EntityCollection();
    const entity = new Entity({ position: entityAt, model: { uri: 'a.glb' } });
    collection.add(entity);
    const { visualizer } = makeVisualizer(collection);

    visualizer.update(0.1);
    expect(collection.remove(entity)).toBe(true);
    visualizer.update(0.2);

    const model = fakeModel();
    pending.resolve(asModel(model));
    await settle();
    expect(model.destroy).toHaveBeenCalledTimes(1);
    expect(visualizer.visualCount).toBe(0);
  });

  it('①b position 变空：模型 show = false（位姿不动）；恢复后继续跟随 entity.show 与新位姿', async () => {
    const loadSpy = spyOnModelLoad();
    const pending = deferredModel();
    loadSpy.mockImplementationOnce(() => pending.promise);
    const entity = new Entity({ position: entityAt, model: { uri: 'a.glb' } });
    const { visualizer } = setup(entity);

    visualizer.update(0.1);
    const model = fakeModel();
    pending.resolve(asModel(model));
    await settle();
    visualizer.update(0.2);
    expect(model.show).toBe(true);
    visualizer.consumeChange(); // 清掉初始加载的脏标记

    entity.position = undefined; // definitionChanged → _rebuild（无 polygon / polyline 图元）
    visualizer.update(0.3);
    expect(model.show).toBe(false);
    expect(visualizer.consumeChange()).toBe(true); // 显隐变化置脏（P2-5 按需渲染重绘一帧）
    visualizer.update(0.4);
    expect(model.show).toBe(false);
    expect(visualizer.consumeChange()).toBe(false); // 保持隐藏：不逐帧置脏

    entity.show = false; // 空位姿期间改实体总开关
    visualizer.update(0.5);
    expect(model.show).toBe(false);

    entity.position = new Cartesian3(0, 1, 0);
    visualizer.update(0.6);
    expect(model.show).toBe(false); // 恢复后 show 同步先于 position：entity.show 仍为 false
    expect(model.modelMatrix.values[13]).toBeCloseTo(1, 9); // 位姿已跟随新位置

    entity.show = true;
    visualizer.update(0.7);
    expect(model.show).toBe(true);
  });

  it('①b 加载完成时 position 为空：更新即隐藏，位姿不被改写', async () => {
    const loadSpy = spyOnModelLoad();
    const pending = deferredModel();
    loadSpy.mockImplementationOnce(() => pending.promise);
    const entity = new Entity({ model: { uri: 'a.glb' } }); // 没有 position
    const { visualizer } = setup(entity);

    visualizer.update(0.1);
    const model = fakeModel();
    pending.resolve(asModel(model));
    await settle();
    visualizer.update(0.2);
    expect(model.show).toBe(false);
    expect(model.applyModelMatrix).not.toHaveBeenCalled();
    expect(model.modelMatrix.values[12]).toBe(0); // 仍是初始单位阵
  });
});

// ── ①c 实体模型缩放（真 Model + 最小 GLB）───────────────────────────────────

/** 单个不透明三角形的 GLB（节点无变换 → nodeMatrix 为单位阵）。 */
function triangleGlb(): ArrayBuffer {
  const bin = new Uint8Array(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer);
  const json = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, mode: 4 }] }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 36 }],
    buffers: [{ byteLength: 36 }],
  };
  return buildGlb(json, bin);
}

/** 3×3 基底第 0 列的范数 = 均匀缩放量（Model 把自己的 `_scale` 乘进子图元 modelMatrix）。 */
const basisNorm = (m: Matrix4): number => Math.hypot(m.values[0], m.values[1], m.values[2]);

/** 断言「实际缩放 / 期望缩放 ≈ 1」（Matrix4 是 f32，逐级相乘有 ~1e-7 相对舍入）。 */
function expectScaledBy(actual: number, expected: number, tag: string): void {
  expect(Math.abs(actual / expected - 1), tag).toBeLessThan(1e-6);
}

/**
 * 经 EntityVisualizer 加载一个真 Model（最小 GLB，blob URL）：`fromGltfAsync`
 * 的 spy 透传，只为读调用参数和拿到真加载的 Promise。加载完成后再跑一帧，
 * 让框架矩阵 / 缩放下发到子图元。
 */
async function loadEntityModel(graphics: Omit<ModelGraphics, 'uri'>, cameraDistanceMetres: number) {
  const loadSpy = vi.spyOn(Model, 'fromGltfAsync');
  const url = URL.createObjectURL(new Blob([triangleGlb()]));
  blobUrls.push(url);
  const entity = new Entity({ position: entityAt, model: { ...graphics, uri: url } });
  const harness = setup(entity, cameraDistanceMetres);

  harness.visualizer.update(0.1);
  expect(loadSpy).toHaveBeenCalledTimes(1);
  await loadSpy.mock.results[0].value; // 真加载完成
  await settle(); // _updateModel 的 .then：entry.model = loaded
  harness.visualizer.update(0.2); // 位姿 / 缩放下发到子图元

  const entry = (
    harness.visualizer as unknown as { _visuals: Map<Entity, { model: Model | null }> }
  )._visuals.get(entity);
  expect(entry?.model, '实体应已加载模型').not.toBeNull();
  const prims = (entry?.model as unknown as { _primitives: Primitive[] })._primitives;
  return { ...harness, loadSpy, prims };
}

describe('实体模型缩放只乘一次（真 Model + 最小 GLB）', () => {
  it('只有 scale：fromGltfAsync 收到 scale = 1，子图元基底列范数 = model.scale', async () => {
    const { loadSpy, prims } = await loadEntityModel({ scale: 0.5 }, 20);

    expect(loadSpy.mock.calls[0][0]).toMatchObject({ scale: 1 });
    expect(prims).toHaveLength(1);
    // 真实合成 = 框架矩阵 × Model 内部 scale：内部 scale 为 1 → 恰好乘一次
    //（旧实现在这里再乘 model.scale → 0.25）。
    expectScaledBy(basisNorm(prims[0].modelMatrix), 0.5, '子图元缩放');
    // 缩放只作用在基底，平移仍是实体位置。
    expect(prims[0].modelMatrix.values[12]).toBeCloseTo(1, 6);
  });

  it('scale + minimumPixelSize：相机远近变化时子图元基底列范数 = 有效缩放', async () => {
    const scale = 1 / EARTH; // 米制模型：1 glTF 单位 = 1 m
    const { visualizer, camera, loadSpy, prims } = await loadEntityModel(
      { scale, minimumPixelSize: 48 },
      5
    );

    expect(loadSpy.mock.calls[0][0]).toMatchObject({ scale: 1 });
    expect(prims).toHaveLength(1);
    // 近（5 m）：minimumPixelSize 不放大 → 有效缩放 = model.scale。旧实现为
    // (1/6378137)² ≈ 2.46e-14，肉眼不可见。
    expectScaledBy(basisNorm(prims[0].modelMatrix), scale, '近处子图元缩放');

    // 远（20 m）：minimumPixelSize 把有效缩放抬到「48 px 对应的世界尺寸」。
    camera.position = cameraAt(20);
    visualizer.update(0.3);
    const metresPerPixel = (2 * 20 * Math.tan(1 / 2)) / 800; // fov = 1，视口 800 px
    const required = (48 * metresPerPixel) / EARTH;
    expect(required).toBeGreaterThan(scale);
    expectScaledBy(basisNorm(prims[0].modelMatrix), required, '远处子图元缩放');
  });
});

// ── ② path ──────────────────────────────────────────────────────────────────

/**
 * 可切到「本帧解析为空」的最小 Property 形状（duck-typed，同
 * entityPolylineShow.spec 的 SwitchablePositions）——遥测丢帧时页面回调返回
 * undefined 的形态。「解析为空」超出 PropertyOrValue 的类型约定，边界用例，
 * 刻意为之。
 */
class DroppablePosition {
  dropped = false;

  constructor(private sample: () => Cartesian3) {}

  getValue(): Cartesian3 {
    return (this.dropped ? undefined : this.sample()) as Cartesian3;
  }
}

describe('② path：position 变空时轨迹隐藏', () => {
  it('path 还在而 position 变空：轨迹图元隐藏（不移除、不清历史）；恢复后继续并照常跟随 entity.show / DDC', () => {
    let step = 0;
    // 每次采样沿 +x 移 ~64 m：非退化轨迹几何，且与相机距离可控。
    const position = new DroppablePosition(() => new Cartesian3(1 + 1e-5 * ++step, 0, 0));
    const entity = new Entity({
      position,
      path: { trailTime: 10, distanceDisplayCondition: new DistanceDisplayCondition(0, 1000) },
    });
    const { visualizer, added, removed, live, camera } = setup(entity, 600);
    const history = (): number | undefined =>
      (
        visualizer as unknown as {
          _visuals: Map<Entity, { history: { length: number } }>;
        }
      )._visuals.get(entity)?.history.length;

    visualizer.update(0.1); // 1 个采样点：仅入史
    expect(added).toHaveLength(0);
    visualizer.update(0.2); // 2 个点 → 轨迹图元（相机距实体 ~470 m，窗内）
    const trail = onlyLive(live());
    expect(trail.show).toBe(true);
    expect(history()).toBe(2);

    position.dropped = true; // 丢帧：position 本帧解析为空
    visualizer.update(0.3);
    visualizer.update(0.4);
    expect(added).toHaveLength(1);
    expect(removed).toHaveLength(0); // 同一个图元：未移除、未重建
    expect(trail.show).toBe(false);
    expect(history()).toBe(2); // 不清历史

    position.dropped = false; // 恢复：新采样点 → 轨迹重建为可见
    visualizer.update(0.5);
    expect(history()).toBe(3);
    expect(removed).toEqual([trail]);
    const resumed = onlyLive(live());
    expect(resumed).not.toBe(trail);
    expect(resumed.show).toBe(true);

    // 恢复后显隐与距离显示条件的门控照常。
    entity.show = false;
    visualizer.update(0.6);
    expect(onlyLive(live()).show).toBe(false);
    entity.show = true;
    visualizer.update(0.7);
    expect(onlyLive(live()).show).toBe(true);

    camera.position = cameraAt(2000); // 距实体 ~1.6 km > far 1 km → 窗外
    visualizer.update(0.8);
    expect(onlyLive(live()).show).toBe(false);
    camera.position = cameraAt(600);
    visualizer.update(0.9);
    expect(onlyLive(live()).show).toBe(true);
  });
});

// ── ③ FlowArrow ─────────────────────────────────────────────────────────────

type Rgba = [number, number, number, number];

const BASE_COLOR: Rgba = [0, 1, 1, 0.25];
const ARROW_COLOR: Rgba = [0, 1, 1, 0.95];

/** flow 材质：每次调用都新建对象（含新颜色数组），字段取值相同。 */
const flowMaterial = (overrides: Partial<FlowArrowPolylineMaterial> = {}): FlowArrowPolylineMaterial => ({
  type: 'flow',
  speed: 1 / 3,
  color: [...BASE_COLOR],
  arrowColor: [...ARROW_COLOR],
  repeatCount: 30,
  gap: 40,
  ...overrides,
});

const flowLine = (material: FlowArrowPolylineMaterial, width = 6): PolylineGraphics => ({
  positions: LINE,
  material,
  width,
});

/** FlowArrowPolyline 私有字段的白盒读取口（断言新实例带上了新参数）。 */
interface FlowInternals {
  _speed: number;
  _width: number;
  _arrowColor: Rgba;
  _destroyed: boolean;
}

const internals = (flow: FlowArrowPolyline): FlowInternals => flow as unknown as FlowInternals;

/** 场景里唯一的特效实例（本 spec 的 flow 实体只挂一条 FlowArrow）。 */
function onlyEffect(effects: EffectManager): FlowArrowPolyline {
  expect(effects.list, '场上应恰有 1 个 FlowArrow 实例').toHaveLength(1);
  return effects.list[0] as FlowArrowPolyline;
}

describe('③ FlowArrow：材质参数 / 线宽变化重建', () => {
  it('材质对象每帧新建但内容相同：不重建；改 speed / arrowColor / width / 颜色元素：旧实例移除并销毁，新实例带上新参数', () => {
    const entity = new Entity({ polyline: flowLine(flowMaterial()) });
    const { visualizer, effects, addEffect, removeEffect } = setup(entity);

    visualizer.update(0.1);
    const first = onlyEffect(effects);
    expect(internals(first)._speed).toBe(1 / 3);
    expect(internals(first)._width).toBe(6);
    expect(internals(first)._arrowColor).toEqual(ARROW_COLOR);
    expect(addEffect).toHaveBeenCalledTimes(1);

    // 页面每帧新建材质对象（内容相同）→ 不重建。
    for (const t of [0.2, 0.3]) {
      entity.polyline = flowLine(flowMaterial());
      visualizer.update(t);
    }
    expect(effects.list).toEqual([first]);
    expect(addEffect).toHaveBeenCalledTimes(1);
    expect(removeEffect).not.toHaveBeenCalled();
    expect(internals(first)._destroyed).toBe(false);

    // speed
    const faster = flowLine(flowMaterial({ speed: 0.8 }));
    entity.polyline = faster;
    visualizer.update(0.4);
    const second = onlyEffect(effects);
    expect(second).not.toBe(first);
    expect(removeEffect.mock.calls).toEqual([[first]]);
    expect(internals(first)._destroyed).toBe(true);
    expect(internals(second)._speed).toBe(0.8);
    expect(internals(second)._width).toBe(6);
    expect(second.version).toBe(1); // 新实例重新收到 positions（引用变化 → 几何重建计数 +1）

    // arrowColor：原地改字段（没有 definitionChanged，靠逐帧签名）
    const recolored: Rgba = [1, 1, 0, 0.9];
    (faster.material as FlowArrowPolylineMaterial).arrowColor = recolored;
    visualizer.update(0.5);
    const third = onlyEffect(effects);
    expect(third).not.toBe(second);
    expect(internals(second)._destroyed).toBe(true);
    expect(internals(third)._arrowColor).toEqual(recolored);
    expect(internals(third)._speed).toBe(0.8); // 其余参数原样带过去

    // width
    faster.width = 10;
    visualizer.update(0.6);
    const fourth = onlyEffect(effects);
    expect(fourth).not.toBe(third);
    expect(internals(third)._destroyed).toBe(true);
    expect(internals(fourth)._width).toBe(10);
    expect(internals(fourth)._arrowColor).toEqual(recolored);

    // 底线颜色数组原地改一个元素
    (faster.material as FlowArrowPolylineMaterial).color![1] = 0;
    visualizer.update(0.7);
    const fifth = onlyEffect(effects);
    expect(fifth).not.toBe(fourth);
    expect(internals(fourth)._destroyed).toBe(true);

    expect(removeEffect).toHaveBeenCalledTimes(4);
    expect(addEffect).toHaveBeenCalledTimes(5);
    expect(effects.list).toEqual([fifth]);
    expect(internals(fifth)._destroyed).toBe(false);

    // 新实例照常工作：显隐跟随 entity.show，且不再重建。
    entity.show = false;
    visualizer.update(0.8);
    expect(fifth.show).toBe(false);
    expect(addEffect).toHaveBeenCalledTimes(5);

    // 重建那一帧状态不漏发：positions 同帧重新下发。
    entity.show = true;
    faster.width = 12;
    visualizer.update(0.9);
    const sixth = onlyEffect(effects);
    expect(sixth).not.toBe(fifth);
    expect(internals(fifth)._destroyed).toBe(true);
    expect(internals(sixth)._width).toBe(12);
    expect(sixth.version).toBe(1); // setPositions 已重新下发（几何重建计数 +1）

    // 显隐与参数在同一帧变化：新实例同帧即隐藏，不闪现一帧。
    entity.show = false;
    faster.width = 14;
    visualizer.update(1.0);
    const seventh = onlyEffect(effects);
    expect(seventh).not.toBe(sixth);
    expect(seventh.show).toBe(false);
    expect(seventh.version).toBe(1);
    expect(addEffect).toHaveBeenCalledTimes(7);
  });
});

// ── ④ cylinder ──────────────────────────────────────────────────────────────

function setupCylinder(cameraDistanceMetres = 2000) {
  const cylinder: CylinderGraphics = { length: 100, topRadius: 0, bottomRadius: 20 };
  const entity = new Entity({ position: entityAt, cylinder });
  return { cylinder, ...setup(entity, cameraDistanceMetres) };
}

/** 断言柱体图元的 modelMatrix 平移列 == 归一化实体位置（Matrix4 是 f32，按 6 位小数比）。 */
function expectTranslationAt(primitive: Primitive, position: Cartesian3, tag: string): void {
  const t = primitive.modelMatrix.values;
  expect(t[12], `${tag}：平移列 x`).toBeCloseTo(position.x, 6);
  expect(t[13], `${tag}：平移列 y`).toBeCloseTo(position.y, 6);
  expect(t[14], `${tag}：平移列 z`).toBeCloseTo(position.z, 6);
}

describe('④ cylinder：length ≤ 0 / 非有限；重建后位姿同帧下发', () => {
  it('length 改为 0：柱体图元被移除并清签名；改回原值重新出现且同帧拿到位姿', () => {
    const { cylinder, visualizer, added, removed, live } = setupCylinder();

    visualizer.update(0.1);
    const first = onlyLive(live());
    expect(first.show).toBe(true);
    expectTranslationAt(first, entityAt, '首建');
    expect(visualizer.consumeChange()).toBe(true); // 清掉初始构建的脏标记

    cylinder.length = 0;
    visualizer.update(0.2);
    expect(live()).toHaveLength(0);
    expect(removed).toEqual([first]);
    expect(visualizer.consumeChange()).toBe(true); // 场景内容变了 → 置脏

    visualizer.update(0.3); // 仍为 0：无变化，不重复置脏
    expect(live()).toHaveLength(0);
    expect(visualizer.consumeChange()).toBe(false);

    cylinder.length = 100; // 签名与最初相同：签名没清就不会重建
    visualizer.update(0.4);
    const second = onlyLive(live());
    expect(second).not.toBe(first);
    expect(second.show).toBe(true);
    expect(added).toHaveLength(2);
    // 位置没变：位姿缓存若没随移除失效，这一帧 posMoved 为 false，
    // 新图元停在单位阵（世界包围球中心模长 ≈ 0 = 地心，不可见）。
    expectTranslationAt(second, entityAt, 'length 改回后重建');
  });

  it.each([
    ['NaN', Number.NaN],
    ['Infinity', Number.POSITIVE_INFINITY],
    ['-Infinity', Number.NEGATIVE_INFINITY],
    ['负数', -5],
  ] as Array<[string, number]>)('④ length 为 %s：同样移除已有柱体', (_label, bad) => {
    const { cylinder, visualizer, added, removed, live } = setupCylinder();

    visualizer.update(0.1);
    const first = onlyLive(live());
    cylinder.length = bad;
    visualizer.update(0.2);

    expect(live()).toHaveLength(0);
    expect(removed).toEqual([first]);
    expect(added).toHaveLength(1); // 也不新建退化几何
  });

  it('位置不动、length 从 1500 改成 2000（既有重建路径）：新柱体同帧拿到位姿与朝向', () => {
    const orientation = Quaternion.fromAxisAngle(new Cartesian3(0, 0, 1), 0.7);
    const cylinder: CylinderGraphics = { length: 1500, topRadius: 0, bottomRadius: 20 };
    const entity = new Entity({ position: entityAt, orientation, cylinder });
    const { visualizer, live } = setup(entity);

    visualizer.update(0.1);
    const first = onlyLive(live());
    expectTranslationAt(first, entityAt, '首建');

    cylinder.length = 2000; // 位置 / 朝向都没变
    visualizer.update(0.2);
    const second = onlyLive(live());
    expect(second).not.toBe(first);
    const expected = composeEntityFrameMatrix(entityAt, orientation).values;
    expect([...second.modelMatrix.values]).toEqual([...expected]);
  });

  it('position 变空被移除、恢复成同一个位置：新柱体同帧拿到位姿', () => {
    const cylinder: CylinderGraphics = { length: 100, topRadius: 0, bottomRadius: 20 };
    const entity = new Entity({ position: entityAt, cylinder });
    const { visualizer, live } = setup(entity);

    visualizer.update(0.1);
    expectTranslationAt(onlyLive(live()), entityAt, '首建');

    entity.position = undefined; // definitionChanged → _rebuild；柱体由 _updateCylinder 自己移除
    visualizer.update(0.2);
    expect(live()).toHaveLength(0);

    entity.position = entityAt; // 同一个位置
    visualizer.update(0.3);
    const again = onlyLive(live());
    expect(again.show).toBe(true);
    expectTranslationAt(again, entityAt, 'position 恢复后重建');
  });
});

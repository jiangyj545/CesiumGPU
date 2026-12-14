/**
 * sceneDiagnostics.spec.ts – SceneDiagnostics 采集器 + Scene.getDiagnostics 接线。
 *
 * 纯采集器层用可变假 source 覆盖：逐字段计数、销毁后归零、leaks 反例自检、
 * 非法值 / 抛错兜底、三轮建毁无累积。
 * 接线层用真 `Scene` + 记录型桩 device（范式照 tests/scene/whenReady.spec.ts）跑
 * `initialize()` 真实维护的集合，钉住「销毁后全零 + 重复 destroy 幂等」。
 * node 环境无 document：不构造 Viewer（Viewer 侧仅转发，见 getDiagnostics 实现）。
 */
import { describe, expect, it, vi } from 'vitest';
import { SceneDiagnostics } from '../../src/core/SceneDiagnostics';
import type {
  SceneDiagnosticsSnapshot,
  SceneDiagnosticsSource,
} from '../../src/core/SceneDiagnostics';
import { Scene } from '../../src/scene/Scene';
import type { Context } from '../../src/renderer/Context';

// node 环境无 WebGPU 全局枚举 —— 桩范式照 tests/scene/whenReady.spec.ts
const g = globalThis as unknown as Record<string, unknown>;
g.GPUTextureUsage ??= {
  TEXTURE_BINDING: 0x08, COPY_DST: 0x04, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x02,
};
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUBufferUsage ??= {
  MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40,
  COPY_DST: 0x08, COPY_SRC: 0x04, STORAGE: 0x80,
};
g.GPUColorWrite ??= { RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8 };

// ── 纯采集器：可变假 source ─────────────────────────────────────────────────

interface FakeCounts {
  renderPasses: number;
  opaque: number;
  transparent: number;
  entities: number;
  imageryLayers: number;
  tilesets: number;
  splats: number;
  effects: number;
  localLights: number;
  postProcessStages: number;
  readinessWaiters: number;
}

interface FakeState {
  destroyed: boolean;
  initialized: boolean;
  counts: FakeCounts;
  taa: boolean;
  shadow: boolean;
}

/** 有内容时的样例计数（每项都非零，便于一次性覆盖全部字段）。 */
const FULL_COUNTS: FakeCounts = {
  renderPasses: 6,
  opaque: 3,
  transparent: 2,
  entities: 4,
  imageryLayers: 2,
  tilesets: 1,
  splats: 1,
  effects: 2,
  localLights: 3,
  postProcessStages: 2,
  readinessWaiters: 1,
};

const ZERO_COUNTS: FakeCounts = {
  renderPasses: 0, opaque: 0, transparent: 0, entities: 0, imageryLayers: 0,
  tilesets: 0, splats: 0, effects: 0, localLights: 0, postProcessStages: 0,
  readinessWaiters: 0,
};

function makeState(overrides: Partial<FakeState> = {}): FakeState {
  return {
    destroyed: false,
    initialized: true,
    counts: { ...FULL_COUNTS },
    taa: true,
    shadow: true,
    ...overrides,
  };
}

function fakeSource(state: FakeState): SceneDiagnosticsSource {
  return {
    destroyed: () => state.destroyed,
    initialized: () => state.initialized,
    renderPasses: () => state.counts.renderPasses,
    primitives: () => ({ opaque: state.counts.opaque, transparent: state.counts.transparent }),
    entities: () => state.counts.entities,
    imageryLayers: () => state.counts.imageryLayers,
    tilesets: () => state.counts.tilesets,
    splats: () => state.counts.splats,
    effects: () => state.counts.effects,
    localLights: () => state.counts.localLights,
    postProcessStages: () => state.counts.postProcessStages,
    readinessWaiters: () => state.counts.readinessWaiters,
    taa: () => state.taa,
    shadow: () => state.shadow,
  };
}

/** 遵守销毁归零契约的「destroy」：计数清零、标志复位（模拟 Scene 销毁后的采样视图）。 */
function destroyState(state: FakeState): void {
  state.destroyed = true;
  state.initialized = false; // 真实契约：destroy 后 initialized 必须为 false
  state.counts = { ...ZERO_COUNTS };
  state.taa = false;
  state.shadow = false;
}

/** 断言快照里的全部计数为 0、标志为 false、leaks / errors 为空。 */
function expectAllZero(snapshot: SceneDiagnosticsSnapshot, what: string): void {
  expect(snapshot.destroyed, `${what}: destroyed`).toBe(true);
  expect(snapshot.initialized, `${what}: initialized`).toBe(false);
  expect(snapshot.renderPasses, `${what}: renderPasses`).toBe(0);
  expect(snapshot.primitives, `${what}: primitives`).toEqual({ opaque: 0, transparent: 0 });
  expect(snapshot.entities, `${what}: entities`).toBe(0);
  expect(snapshot.imageryLayers, `${what}: imageryLayers`).toBe(0);
  expect(snapshot.tilesets, `${what}: tilesets`).toBe(0);
  expect(snapshot.splats, `${what}: splats`).toBe(0);
  expect(snapshot.effects, `${what}: effects`).toBe(0);
  expect(snapshot.localLights, `${what}: localLights`).toBe(0);
  expect(snapshot.postProcessStages, `${what}: postProcessStages`).toBe(0);
  expect(snapshot.readinessWaiters, `${what}: readinessWaiters`).toBe(0);
  expect(snapshot.taa, `${what}: taa`).toBe(false);
  expect(snapshot.shadow, `${what}: shadow`).toBe(false);
  expect(snapshot.leaks, `${what}: leaks`).toEqual([]);
  expect(snapshot.errors, `${what}: errors`).toEqual([]);
}

// ── ① 纯采集器 ─────────────────────────────────────────────────────────────

describe('SceneDiagnostics 纯采集器', () => {
  it('有内容时逐字段如实计数', () => {
    const state = makeState();
    const snapshot = new SceneDiagnostics(fakeSource(state)).snapshot();

    expect(snapshot.destroyed).toBe(false);
    expect(snapshot.initialized).toBe(true);
    expect(snapshot.renderPasses).toBe(6);
    expect(snapshot.primitives).toEqual({ opaque: 3, transparent: 2 });
    expect(snapshot.entities).toBe(4);
    expect(snapshot.imageryLayers).toBe(2);
    expect(snapshot.tilesets).toBe(1);
    expect(snapshot.splats).toBe(1);
    expect(snapshot.effects).toBe(2);
    expect(snapshot.localLights).toBe(3);
    expect(snapshot.postProcessStages).toBe(2);
    expect(snapshot.readinessWaiters).toBe(1);
    expect(snapshot.taa).toBe(true);
    expect(snapshot.shadow).toBe(true);
    expect(snapshot.leaks).toEqual([]); // 未销毁：不做归零检查
    expect(snapshot.errors).toEqual([]);
  });

  it('销毁后（source 遵守契约）全部归零、leaks / errors 为空', () => {
    const state = makeState();
    const diagnostics = new SceneDiagnostics(fakeSource(state));
    expectAllZeroAfterDestroy(diagnostics, state);
  });

  it('反例自检：销毁后 source 仍报非零 → 采集器如实报告并把它列进 leaks', () => {
    const state = makeState();
    // 故意只「销毁」一半：destroyed 置真，但 renderPasses / taa / initialized 没清
    // （不遵守归零契约；initialized 在销毁后仍 true 本身就是违约）。
    state.destroyed = true;
    state.counts = { ...ZERO_COUNTS, renderPasses: 2 };
    state.taa = true;
    state.shadow = false;
    // state.initialized 保持 makeState 默认的 true。

    const snapshot = new SceneDiagnostics(fakeSource(state)).snapshot();

    // 采集器不改写数据（不掩盖泄漏）：非零值 / true 标志原样返回……
    expect(snapshot.renderPasses).toBe(2);
    expect(snapshot.taa).toBe(true);
    expect(snapshot.initialized).toBe(true);
    // ……并把泄漏字段点名暴露出来（证明「销毁后归零」断言不是空转——
    // 若 Scene 侧真的漏清，这里会红）。
    expect(snapshot.leaks).toEqual(['renderPasses', 'taa', 'initialized']);
    // 数据本身合法，只是状态不一致：不是采样错误。
    expect(snapshot.errors).toEqual([]);
    // 归零断言在这种输入下必然失败（对照 expectAllZero 的口径）。
    expect(snapshot.renderPasses).not.toBe(0);
  });

  it('非法采样值 / 采样抛错 → 安全值 + errors 记录，不抛', () => {
    const state = makeState();
    const source = fakeSource(state);
    source.effects = () => Number.NaN;
    source.entities = () => { throw new Error('boom-entities'); };
    source.primitives = () => ({ opaque: -1, transparent: 2 });
    source.taa = () => 'yes' as unknown as boolean;

    const snapshot = new SceneDiagnostics(source).snapshot();

    expect(snapshot.effects).toBe(0);
    expect(snapshot.entities).toBe(0);
    expect(snapshot.primitives).toEqual({ opaque: 0, transparent: 2 });
    expect(snapshot.taa).toBe(false);
    expect(snapshot.errors).toHaveLength(4);
    expect(snapshot.errors.some((e) => e.includes('effects'))).toBe(true);
    expect(snapshot.errors.some((e) => e.includes('entities') && e.includes('boom-entities'))).toBe(true);
    expect(snapshot.errors.some((e) => e.includes('primitives.opaque'))).toBe(true);
    expect(snapshot.errors.some((e) => e.includes('taa'))).toBe(true);
  });

  it('三轮 create→destroy→归零：每轮结束无累积、重复调用幂等', () => {
    const state = makeState();
    const diagnostics = new SceneDiagnostics(fakeSource(state));

    for (let round = 1; round <= 3; round++) {
      // 新一轮：重置为有内容状态，上一轮的销毁态不得残留影响。
      state.destroyed = false;
      state.initialized = true;
      state.counts = { ...FULL_COUNTS };
      state.taa = true;
      state.shadow = true;
      expect(diagnostics.snapshot().renderPasses, `第 ${round} 轮填充`).toBe(6);

      // 销毁（契约态）→ 全零。
      expectAllZeroAfterDestroy(diagnostics, state);

      // 幂等：再次 destroy 后快照与第一次销毁后逐字段相同。
      const first = diagnostics.snapshot();
      destroyState(state);
      expect(diagnostics.snapshot()).toEqual(first);
    }
  });
});

/** 把 state 置为「销毁后契约态」，断言快照全零、leaks / errors 空。 */
function expectAllZeroAfterDestroy(diagnostics: SceneDiagnostics, state: FakeState): void {
  destroyState(state);
  expectAllZero(diagnostics.snapshot(), '销毁后');
}

// ── ② 接线层：记录型桩 device（照 tests/scene/whenReady.spec.ts 的 makeSceneHarness）──

function makeSceneHarness(): Scene {
  const passStub = {
    setPipeline: vi.fn(), setComputePipeline: vi.fn(), setBindGroup: vi.fn(), setVertexBuffer: vi.fn(),
    setIndexBuffer: vi.fn(), draw: vi.fn(), drawIndexed: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn(),
  };
  const device = {
    createBuffer: (): GPUBuffer => ({ label: 'buf', size: 16, destroy: vi.fn() } as unknown as GPUBuffer),
    createTexture: (): GPUTexture => {
      const view = {} as GPUTextureView;
      return { label: 'tex', destroy: vi.fn(), createView: () => view } as unknown as GPUTexture;
    },
    createShaderModule: vi.fn(() => ({})),
    createBindGroupLayout: vi.fn(() => ({})),
    createPipelineLayout: vi.fn(() => ({})),
    createBindGroup: vi.fn(() => ({})),
    createRenderPipeline: (): GPURenderPipeline =>
      ({ label: 'pipe', getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline),
    createComputePipeline: vi.fn(() => ({ getBindGroupLayout: () => ({}) })),
    createSampler: vi.fn(() => ({})),
    createCommandEncoder: () => ({
      beginRenderPass: (desc: GPURenderPassDescriptor) => { void desc; return passStub; },
      beginComputePass: () => passStub,
      copyTextureToTexture: vi.fn(),
      finish: () => ({}),
    }),
    queue: {
      writeBuffer: vi.fn(), writeTexture: vi.fn(), submit: vi.fn(), copyExternalImageToTexture: vi.fn(),
    },
  };
  const canvas = { width: 320, height: 240 };
  const context = {
    device,
    canvas,
    preferredFormat: 'bgra8unorm',
    initialized: true,
    deviceLost: false,
    get drawingBufferWidth() { return canvas.width; },
    get drawingBufferHeight() { return canvas.height; },
    createSampler: () => ({}),
    createShaderModule: () => ({}),
    writeBuffer: () => {},
    getCurrentTextureView: () => ({}),
    submit: () => {},
    resize: () => {},
  } as unknown as Context;
  return new Scene(context);
}

/** 往真 Scene 的各集合里塞最少量对象（集合只读长度；destroy 会逐个调 destroy，故都带桩）。 */
function populateScene(scene: Scene, round: number): void {
  type PrimitiveArg = Parameters<Scene['primitives']['add']>[0];
  scene.primitives.add({ show: true, translucent: false, destroy: () => {} } as unknown as PrimitiveArg);
  scene.primitives.add({ show: true, translucent: true, destroy: () => {} } as unknown as PrimitiveArg);
  scene.entities.add({ id: `round-${round}` });
  scene.effects.add({ show: true, destroy: () => {} } as unknown as Parameters<Scene['effects']['add']>[0]);
  scene.splats.add({
    show: true, isReady: true, _attach: () => {}, _detach: () => {}, destroy: () => {},
  } as unknown as Parameters<Scene['splats']['add']>[0]);
  scene.localLights.add({ enabled: true, intensity: 1 } as unknown as Parameters<Scene['localLights']['add']>[0]);
  // 影像层走真实 API：addImageryProvider 内建真 ImageryLayer（构造只读 provider.maximumLevel，
  // destroy 只清自身集合不回调 provider），假 provider 带上 maximumLevel 即可，无需 destroy 桩。
  scene.globe.layers.addImageryProvider({ maximumLevel: 8 } as unknown as Parameters<Scene['globe']['layers']['addImageryProvider']>[0]);
  scene.registerLodSource({ setSseScale: () => {} });
  scene.shadow.enabled = true;
  scene.taa.enabled = true; // 惰性创建纯 CPU 控制器（不碰 GPU）
  scene.postProcess.enabled = true;
  scene.postProcess.bloom.enabled = true;
  // bloom / lensFlare 缺省 enabled=true（PostProcessConfig.ts:109-110，godRays/fxaa 缺省 false）
  // ——开总开关后缺省计数是 2。这里显式关 lensFlare 把 postProcessStages 钉在 1：
  // 断言不随缺省值漂移，同时覆盖「只计 enabled 子开关」的口径。
  scene.postProcess.lensFlare.enabled = false;
}

// ── ② 接线层断言 ────────────────────────────────────────────────────────────

describe('Scene.getDiagnostics 接线（真 Scene + 记录型桩 device）', () => {
  it('initialize 前可调用：initialized:false、计数全 0，不抛', () => {
    const scene = makeSceneHarness();
    const d = scene.getDiagnostics();
    expect(d.destroyed).toBe(false);
    expect(d.initialized).toBe(false);
    expect(d.renderPasses).toBe(0);
    expect(d.primitives).toEqual({ opaque: 0, transparent: 0 });
    expect(d.entities).toBe(0);
    expect(d.imageryLayers).toBe(0);
    expect(d.tilesets).toBe(0);
    expect(d.splats).toBe(0);
    expect(d.effects).toBe(0);
    expect(d.localLights).toBe(0);
    expect(d.postProcessStages).toBe(0);
    expect(d.readinessWaiters).toBe(0);
    expect(d.taa).toBe(false);
    expect(d.shadow).toBe(false);
    expect(d.leaks).toEqual([]);
    expect(d.errors).toEqual([]);
  });

  it('三轮 create→populate→destroy→归零 + 幂等（真集合驱动）', async () => {
    for (let round = 1; round <= 3; round++) {
      const scene = makeSceneHarness();
      await scene.initialize();
      populateScene(scene, round);
      const live = scene.getDiagnostics();

      expect(live.initialized).toBe(true);
      expect(live.renderPasses).toBeGreaterThan(0);
      expect(live.primitives).toEqual({ opaque: 1, transparent: 1 });
      expect(live.entities).toBe(1);
      expect(live.effects).toBe(1);
      expect(live.splats).toBe(1);
      expect(live.localLights).toBe(1);
      expect(live.imageryLayers).toBe(1);
      expect(live.tilesets).toBe(1);
      expect(live.shadow).toBe(true);
      expect(live.taa).toBe(true);
      expect(live.postProcessStages).toBe(1);
      expect(live.readinessWaiters).toBe(0);
      expect(live.leaks).toEqual([]);
      expect(live.errors).toEqual([]);

      scene.destroy();
      const afterFirst = scene.getDiagnostics();
      expectAllZero(afterFirst, `第 ${round} 轮 destroy 后`);
      expect(afterFirst.errors).toEqual([]);

      scene.destroy(); // 幂等：第二次 destroy 不改变结果
      expect(scene.getDiagnostics()).toEqual(afterFirst);
    }
  });

  it('whenReady 等待者计入 readinessWaiters；destroy 放行后归零', async () => {
    const scene = makeSceneHarness();
    await scene.initialize();
    const pending = scene.whenReady({ timeoutMs: 30000 });
    expect(scene.getDiagnostics().readinessWaiters).toBe(1);

    scene.destroy();
    const result = await pending;
    expect(result.destroyed).toBe(true);
    expect(scene.getDiagnostics().readinessWaiters).toBe(0);
  });
});



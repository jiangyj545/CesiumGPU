/**
 * whenReady.spec.ts – 场景就绪信号 `scene.whenReady()` / `scene.readiness`（SceneReadiness）。
 *
 * 逻辑层用桩数据源（手动时钟 + 假定时器）覆盖判据、稳定帧、超时、停滞、泵帧与三档 gating；
 * 接线层用记录型桩 device（范式照 backgroundColor.spec.ts）跑真 `Scene.initialize()+render()`，
 * 钉住「首帧前调用 → 多帧后 ready」「destroy 放行等待者」「readiness 只读」「渲染命令流零变化」。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { SceneReadiness } from '../../src/core/SceneReadiness';
import type {
  SceneImageryReadiness,
  SceneReadinessSource,
  SceneReadyResult,
  SceneTaaReadiness,
  SceneTerrainReadiness,
  SceneTilesetsReadiness,
} from '../../src/core/SceneReadiness';
import { Scene } from '../../src/scene/Scene';
import type { Context } from '../../src/renderer/Context';

// node 环境无 WebGPU 全局枚举 —— 桩范式照 tests/scene/backgroundColor.spec.ts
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

// ── 逻辑层桩数据源 ──────────────────────────────────────────────────────────

interface StubState {
  prepared: boolean;
  destroyed: boolean;
  frames: number;
  imagery: SceneImageryReadiness;
  terrain: SceneTerrainReadiness;
  tilesets: SceneTilesetsReadiness;
  taa: SceneTaaReadiness;
  /** `requestFrame` 被调用的次数（泵帧行为）。 */
  requestFrames: number;
}

function settledImagery(overrides: Partial<SceneImageryReadiness> = {}): SceneImageryReadiness {
  return {
    settled: true, selected: 1, own: 1, fallback: 0, missing: 0,
    inFlight: 0, pendingUploads: 0, drapePending: 0, failed: 0,
    ...overrides,
  };
}

function makeStub(overrides: Partial<StubState> = {}): { source: SceneReadinessSource; state: StubState } {
  const state: StubState = {
    prepared: true,
    destroyed: false,
    frames: 0,
    imagery: settledImagery(),
    terrain: { attached: false, settled: true, inFlight: 0, fallbackTiles: 0, pendingNotifications: 0 },
    tilesets: { tracked: 0, requested: 0, settled: true },
    taa: { enabled: false, needsMoreFrames: false, contentAge: 0, settleFrames: 16 },
    requestFrames: 0,
    ...overrides,
  };
  const source: SceneReadinessSource = {
    prepared: () => state.prepared,
    destroyed: () => state.destroyed,
    framesRendered: () => state.frames,
    imagery: () => ({ ...state.imagery }),
    terrain: () => ({ ...state.terrain }),
    tilesets: () => ({ ...state.tilesets }),
    taa: () => ({ ...state.taa }),
    requestFrame: () => { state.requestFrames++; },
  };
  return { source, state };
}

/** 推进一帧：帧计数 +1、手动时钟 +16 ms、调 onFrame。 */
function drive(readiness: SceneReadiness, state: StubState, frames = 1): void {
  for (let i = 0; i < frames; i++) {
    state.frames++;
    clockMs += 16;
    readiness.onFrame(true);
  }
}

/** 手动时钟：测试里只通过 drive / 直接加 clockMs 推进（假定时器只负责 setTimeout）。 */
let clockMs = 0;
const manualNow = (): number => clockMs;

/** 检查 Promise 是否已决议（冲刷微任务队列后读值）。 */
async function peek(promise: Promise<SceneReadyResult>): Promise<SceneReadyResult | null> {
  let value: SceneReadyResult | null = null;
  void promise.then((v) => { value = v; });
  await Promise.resolve();
  return value;
}

// ── 接线层：记录型桩 device（照 backgroundColor.spec.ts 的 makeSceneHarness）──

interface SceneHarness {
  scene: Scene;
  labels: string[];
  counts: () => { buffers: number; pipelines: number };
}

function makeSceneHarness(): SceneHarness {
  const labels: string[] = [];
  let buffers = 0;
  let pipelines = 0;
  const passStub = {
    setPipeline: vi.fn(), setComputePipeline: vi.fn(), setBindGroup: vi.fn(), setVertexBuffer: vi.fn(),
    setIndexBuffer: vi.fn(), draw: vi.fn(), drawIndexed: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn(),
  };
  const device = {
    createBuffer: (): GPUBuffer => {
      buffers++;
      return { label: 'buf', size: 16, destroy: vi.fn() } as unknown as GPUBuffer;
    },
    createTexture: (): GPUTexture => {
      const view = {} as GPUTextureView;
      return { label: 'tex', destroy: vi.fn(), createView: () => view } as unknown as GPUTexture;
    },
    createShaderModule: vi.fn(() => ({})),
    createBindGroupLayout: vi.fn(() => ({})),
    createPipelineLayout: vi.fn(() => ({})),
    createBindGroup: vi.fn(() => ({})),
    createRenderPipeline: (): GPURenderPipeline => {
      pipelines++;
      return { label: 'pipe', getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline;
    },
    createComputePipeline: vi.fn(() => ({ getBindGroupLayout: () => ({}) })),
    createSampler: vi.fn(() => ({})),
    createCommandEncoder: () => ({
      beginRenderPass: (desc: GPURenderPassDescriptor) => { labels.push(desc.label ?? ''); return passStub; },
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
  return { scene: new Scene(context), labels, counts: () => ({ buffers, pipelines }) };
}

afterEach(() => {
  clockMs = 0;
  vi.useRealTimers();
});

// ── ① 接线层：真 Scene.initialize() + render() ─────────────────────────────

describe('Scene.whenReady 接线（真 Scene + 记录型桩 device）', () => {
  it('① 首帧前调用 → 多帧后 ready:true、pendingTiles:0、framesRendered 计数', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    expect(h.scene.readiness.ready).toBe(false); // 还没提交过帧

    const p = h.scene.whenReady({ timeoutMs: 30000 });
    h.scene.render(); // stableFrames 缺省 2：一帧不解锁
    expect(await peek(p)).toBeNull();

    h.scene.render();
    const result = await p;
    expect(result).toMatchObject({
      ready: true, timedOut: false, destroyed: false, stalled: false,
      pendingTiles: 0, framesRendered: 2,
    });
    expect(result.imagery.settled).toBe(true);
    expect(result.terrain.attached).toBe(false);
    expect(result.tilesets.tracked).toBe(0);
  });

  it('④ 等待中 destroy() → destroyed:true 立即返回；之后的调用同样立即 destroyed', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    const p = h.scene.whenReady({ timeoutMs: 30000 });
    h.scene.render(); // 只有一帧，达不到 stableFrames
    h.scene.destroy();

    const result = await p;
    expect(result.destroyed).toBe(true);
    expect(result.ready).toBe(false);

    const again = await h.scene.whenReady();
    expect(again.destroyed).toBe(true);
    expect(again.timedOut).toBe(false);
    expect(h.scene.readiness.destroyed).toBe(true);
  });

  it('⑪ scene.readiness 只读：不请求帧、不注册等待者，渲染过的静止场景即时 ready', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    let requested = 0;
    h.scene.setRequestRenderHook(() => { requested++; });

    h.scene.render();
    const snapshot = h.scene.readiness;
    expect(requested).toBe(0);
    expect(snapshot.ready).toBe(true);
    expect(snapshot.waitedMs).toBe(0);
    expect(h.scene.readiness).toEqual(snapshot);

    h.scene.render(); // 无等待者：不该泵帧
    expect(requested).toBe(0);
  });

  it('⑫ 渲染命令流不变：调用 whenReady 前后两次会话的 pass 标签与资源创建数逐项相等', async () => {
    const plain = makeSceneHarness();
    await plain.scene.initialize();
    plain.scene.render();
    plain.scene.render();
    plain.scene.render();

    const waited = makeSceneHarness();
    await waited.scene.initialize();
    const p = waited.scene.whenReady({ timeoutMs: 30000 });
    for (let i = 0; i < 3; i++) waited.scene.render();
    expect((await p).ready).toBe(true);

    expect(waited.labels).toEqual(plain.labels);
    expect(waited.counts()).toEqual(plain.counts());
  });

  it('加固 c. 真 Scene：就绪数据源 getter 抛错 → render() 不抛、不误判 ready，destroy 后以 destroyed 返回', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const h = makeSceneHarness();
    await h.scene.initialize();
    const internals = h.scene as unknown as { _readiness: { _source: SceneReadinessSource } };
    internals._readiness._source.imagery = () => { throw new Error('completeness getter'); };

    const p = h.scene.whenReady({ timeoutMs: 1000, stallMs: 0 });
    expect(() => h.scene.render()).not.toThrow();
    expect(() => h.scene.render()).not.toThrow();
    expect(await peek(p)).toBeNull(); // 采样失败按未就绪：不会误判 ready
    expect(() => h.scene.readiness).not.toThrow();
    expect(h.scene.readiness.ready).toBe(false);

    h.scene.destroy();
    expect(await p).toMatchObject({ ready: false, destroyed: true });
    expect(warn).toHaveBeenCalledTimes(1); // 失败被报告过（不静默），且不逐帧刷屏
    warn.mockRestore();
  });
});

// ── 逻辑层：稳定帧 / 迁移 / gating / 泵帧 ──────────────────────────────────

describe('SceneReadiness 逻辑（桩数据源）', () => {
  it('② 影像 fallback 2 → 0 两帧迁移：连续两帧满足才解锁', async () => {
    const { source, state } = makeStub();
    state.imagery = settledImagery({ settled: false, own: 0, fallback: 2 });
    const readiness = new SceneReadiness(source, manualNow);
    const p = readiness.whenReady();

    drive(readiness, state, 1);
    expect(await peek(p)).toBeNull();
    expect(readiness.snapshot().pendingTiles).toBe(2);

    state.imagery = settledImagery();
    drive(readiness, state, 1); // 稳定帧 1
    expect(await peek(p)).toBeNull();

    drive(readiness, state, 1); // 稳定帧 2 → 解锁
    const result = await p;
    expect(result.ready).toBe(true);
    expect(result.pendingTiles).toBe(0);
  });

  it('⑦ stableFrames=3 需要连续三个满足的渲染帧', async () => {
    const { source, state } = makeStub();
    const readiness = new SceneReadiness(source, manualNow);
    const p = readiness.whenReady({ stableFrames: 3 });

    drive(readiness, state, 2);
    expect(await peek(p)).toBeNull();
    drive(readiness, state, 1);
    expect((await p).ready).toBe(true);
  });

  it('⑨ 泵帧：有等待者时 requestFrame 被调用，无等待者时零调用', async () => {
    const { source, state } = makeStub();
    const readiness = new SceneReadiness(source, manualNow);

    readiness.onFrame(true);
    expect(state.requestFrames).toBe(0); // 无等待者：不泵

    const p = readiness.whenReady({ stableFrames: 2 });
    expect(state.requestFrames).toBe(1); // 注册即泵一帧（按需渲染静止场景不会自己出帧）
    drive(readiness, state, 1);
    expect(state.requestFrames).toBe(2); // 未解锁 → 请求下一帧
    drive(readiness, state, 1);
    expect((await p).ready).toBe(true);
    expect(state.requestFrames).toBe(2); // 解锁后不再泵

    drive(readiness, state, 5);
    expect(state.requestFrames).toBe(2);
  });

  it('⑩ includeTerrain / includeTilesets / includeTaa 三档 gating', async () => {
    const { source, state } = makeStub({
      frames: 1,
      terrain: { attached: true, settled: false, inFlight: 3, fallbackTiles: 2, pendingNotifications: 0 },
      tilesets: { tracked: 1, requested: 4, settled: false },
      taa: { enabled: true, needsMoreFrames: true, contentAge: 0, settleFrames: 16 },
    });
    const readiness = new SceneReadiness(source, manualNow);

    // 缺省：地形 / 瓦片集不纳入判据（快照仍可见），TAA 纳入 → 未就绪
    expect(readiness.snapshot()).toMatchObject({ ready: false, pendingTiles: 0 });
    expect(readiness.snapshot().terrain.attached).toBe(true);
    // 逐档打开
    expect(readiness.snapshot({ includeTaa: false }).ready).toBe(true);
    expect(readiness.snapshot({ includeTaa: false, includeTerrain: true }).ready).toBe(false);
    expect(readiness.snapshot({ includeTaa: false, includeTilesets: true }).ready).toBe(false);
    expect(readiness.snapshot({ includeTaa: false, includeTerrain: true, includeTilesets: true }).pendingTiles)
      .toBe(6); // 2 地形凑数 + 4 瓦片集在途

    // 各源到位后全纳入也 ready
    state.terrain = { attached: true, settled: true, inFlight: 0, fallbackTiles: 0, pendingNotifications: 0 };
    state.tilesets = { tracked: 1, requested: 0, settled: true };
    state.taa = { enabled: true, needsMoreFrames: false, contentAge: 3, settleFrames: 16 };
    expect(readiness.snapshot({ includeTerrain: true, includeTilesets: true }).ready).toBe(true);
  });

  it('includeTerrain 等待者：地形在途时不就绪，到位后按稳定帧解锁', async () => {
    const { source, state } = makeStub({
      terrain: { attached: true, settled: false, inFlight: 2, fallbackTiles: 0, pendingNotifications: 0 },
    });
    const readiness = new SceneReadiness(source, manualNow);
    const p = readiness.whenReady({ includeTerrain: true });

    drive(readiness, state, 2);
    expect(await peek(p)).toBeNull();
    state.terrain = { attached: true, settled: true, inFlight: 0, fallbackTiles: 0, pendingNotifications: 0 };
    drive(readiness, state, 2);
    expect((await p).ready).toBe(true);
  });

  it('③ timeoutMs 到点 timedOut:true；状态恢复后再调一次能正常 ready', async () => {
    vi.useFakeTimers();
    const { source, state } = makeStub();
    state.imagery = settledImagery({ settled: false, own: 0, fallback: 1 });
    const readiness = new SceneReadiness(source, manualNow);

    const p = readiness.whenReady({ timeoutMs: 1000, stallMs: 0 });
    drive(readiness, state, 1); // 无进展，但停滞检测关闭
    clockMs = 1000;
    await vi.advanceTimersByTimeAsync(1000);

    const first = await p;
    expect(first.timedOut).toBe(true);
    expect(first.ready).toBe(false);
    expect(readiness.waiterCount).toBe(0);

    state.imagery = settledImagery();
    const p2 = readiness.whenReady({ timeoutMs: 1000, stableFrames: 1 });
    drive(readiness, state, 1);
    const second = await p2;
    expect(second.ready).toBe(true);
    expect(second.timedOut).toBe(false);
  });

  it('⑤ 已销毁后调用 → 立即 destroyed:true（不注册等待者、不等超时）', async () => {
    const { source, state } = makeStub({ destroyed: true, frames: 3 });
    const readiness = new SceneReadiness(source, manualNow);
    const result = await readiness.whenReady({ timeoutMs: 60000 });
    expect(result.destroyed).toBe(true);
    expect(result.timedOut).toBe(false);
    expect(result.waitedMs).toBe(0);
    expect(readiness.waiterCount).toBe(0);
    expect(state.requestFrames).toBe(0);
  });

  it('④b 等待中 destroyAll() → 全部等待者 destroyed:true，计时器清掉', async () => {
    vi.useFakeTimers();
    const stub = makeStub();
    stub.state.imagery = settledImagery({ settled: false, fallback: 1 });
    const readiness = new SceneReadiness(stub.source, manualNow);
    const p = readiness.whenReady({ timeoutMs: 5000, stallMs: 0 });
    expect(readiness.waiterCount).toBe(1);

    readiness.destroyAll();
    const result = await p;
    expect(result.destroyed).toBe(true);
    expect(result.ready).toBe(false);
    expect(readiness.waiterCount).toBe(0);

    // 计时器已清：推进到超时点不会二次决议
    await vi.advanceTimersByTimeAsync(6000);
    expect(readiness.waiterCount).toBe(0);
  });

  it('⑥ 并发两个等待者各自独立超时', async () => {
    vi.useFakeTimers();
    const { source, state } = makeStub();
    state.imagery = settledImagery({ settled: false, fallback: 1 });
    const readiness = new SceneReadiness(source, manualNow);

    const p1 = readiness.whenReady({ timeoutMs: 100, stallMs: 0 });
    const p2 = readiness.whenReady({ timeoutMs: 300, stallMs: 0 });
    expect(readiness.waiterCount).toBe(2);

    await vi.advanceTimersByTimeAsync(100);
    expect((await p1).timedOut).toBe(true);
    expect(await peek(p2)).toBeNull();
    expect(readiness.waiterCount).toBe(1);

    await vi.advanceTimersByTimeAsync(200);
    expect((await p2).timedOut).toBe(true);
    expect(readiness.waiterCount).toBe(0);
  });

  it('⑧ stallMs 判停：无进展超过 stallMs → stalled:true 并停止泵帧', async () => {
    const { source, state } = makeStub();
    state.imagery = settledImagery({ settled: false, fallback: 1 });
    const readiness = new SceneReadiness(source, manualNow);
    const p = readiness.whenReady({ timeoutMs: 60000, stallMs: 500 });
    expect(state.requestFrames).toBe(1);

    drive(readiness, state, 1); // t=16 ms，签名未变
    expect(await peek(p)).toBeNull();

    clockMs = 500; // 距注册已 500 ms，仍无进展
    drive(readiness, state, 1);
    const result = await p;
    expect(result.stalled).toBe(true);
    expect(result.ready).toBe(false);
    expect(result.timedOut).toBe(false);

    const pumped = state.requestFrames;
    drive(readiness, state, 5);
    expect(state.requestFrames).toBe(pumped); // 停泵
  });

  // ── 加固：数据源 / 泵钩子抛错的结构性保证 ────────────────────────────────

  it('加固 a. 全部数据源 getter 抛错 → whenReady 不 reject、onFrame 不抛，按未就绪由停滞收尾', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    let pumped = 0;
    const throwing: SceneReadinessSource = {
      prepared: () => { throw new Error('prepared'); },
      destroyed: () => { throw new Error('destroyed'); },
      framesRendered: () => { throw new Error('framesRendered'); },
      imagery: () => { throw new Error('imagery'); },
      terrain: () => { throw new Error('terrain'); },
      tilesets: () => { throw new Error('tilesets'); },
      taa: () => { throw new Error('taa'); },
      requestFrame: () => { pumped++; },
    };
    const readiness = new SceneReadiness(throwing, manualNow);

    const p = readiness.whenReady({ timeoutMs: 60000, stallMs: 500 });
    expect(pumped).toBe(1); // 采样失败不阻塞注册，照常泵帧
    clockMs = 16;
    expect(() => readiness.onFrame(true)).not.toThrow();
    expect(await peek(p)).toBeNull(); // 采样失败 ≠ 就绪：不会误判 ready
    clockMs = 500;
    expect(() => readiness.onFrame(true)).not.toThrow();

    const result = await p;
    expect(result).toMatchObject({
      ready: false, stalled: true, timedOut: false, destroyed: false,
      pendingTiles: 0, framesRendered: 0, waitedMs: 500,
    });
    expect(result.imagery.settled).toBe(false);
    expect(() => readiness.snapshot()).not.toThrow(); // 只读查询同样不抛
    expect(readiness.snapshot().ready).toBe(false);
    // 失败被报告过（不静默）：按消息去重——4 个不同消息各报一次，逐帧重复不再报
    //（terrain / tilesets / taa 排在 imagery 之后，采样在 imagery 处已中止，没被调用）
    const names = warn.mock.calls.map((call) => String(call[0]).split('：').pop()).sort();
    expect(names).toEqual(['destroyed', 'framesRendered', 'imagery', 'prepared']);
    warn.mockRestore();
  });

  it('加固 b. requestFrame 抛错 → whenReady 不 reject、onFrame 不抛，等待者照常按稳定帧就绪', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const { source, state } = makeStub();
    source.requestFrame = () => { throw new Error('requestFrame'); };
    const readiness = new SceneReadiness(source, manualNow);

    const p = readiness.whenReady(); // 注册阶段的泵帧抛错不能让 Promise reject
    expect(readiness.waiterCount).toBe(1);
    drive(readiness, state, 2);
    expect((await p).ready).toBe(true);
    expect(warn).toHaveBeenCalledTimes(1);
    warn.mockRestore();
  });

  // ── 第 2 轮修复环：TAA 单独未满足不判停滞 / 超时夹取 ───────────────────────

  it('CR-1. 只差 TAA 且持续超过 stallMs → 不判停滞（相机运动中 TAA 每帧失效）；TAA 收敛后 ready', async () => {
    const { source, state } = makeStub({
      frames: 1,
      taa: { enabled: true, needsMoreFrames: true, contentAge: 0, settleFrames: 16 },
    });
    const readiness = new SceneReadiness(source, manualNow);
    const p = readiness.whenReady({ timeoutMs: 60000, stallMs: 500 });

    drive(readiness, state, 40); // 40 帧 × 16 ms = 640 ms > stallMs，影像计数全程不变
    expect(await peek(p)).toBeNull(); // 既没 ready，也没被误判 stalled
    expect(readiness.snapshot().taa.needsMoreFrames).toBe(true);
    expect(state.requestFrames).toBe(41); // 仍在泵帧（注册 1 次 + 40 帧）

    state.taa = { enabled: true, needsMoreFrames: false, contentAge: 2, settleFrames: 16 }; // 相机停下 → 收敛
    drive(readiness, state, 2);
    expect(await p).toMatchObject({ ready: true, stalled: false, timedOut: false });
  });

  it('CR-1b. TAA 单独未满足期间影像开始流送并随后卡住 → 停滞判定照常生效（基准从新进展起算）', async () => {
    const { source, state } = makeStub({
      frames: 1,
      taa: { enabled: true, needsMoreFrames: true, contentAge: 0, settleFrames: 16 },
    });
    const readiness = new SceneReadiness(source, manualNow);
    const p = readiness.whenReady({ timeoutMs: 60000, stallMs: 500 });

    drive(readiness, state, 40); // 640 ms 只差 TAA → 不判停
    expect(await peek(p)).toBeNull();

    state.imagery = settledImagery({ settled: false, fallback: 1 }); // 换机位：新瓦片开始凑数
    drive(readiness, state, 1); // 签名变化 = 有进展，停滞基准重置
    expect(await peek(p)).toBeNull();

    clockMs += 500; // 之后卡住（距上次进展 ≥ stallMs）
    drive(readiness, state, 1);
    expect(await p).toMatchObject({ stalled: true, ready: false, timedOut: false });
  });

  it('CR-2. timeoutMs 夹到 [0, 2147483647]：超上限 / Infinity 取上限（不立即超时、不换缺省），NaN 用缺省，负值取 0', async () => {
    vi.useFakeTimers();
    const { source, state } = makeStub();
    state.imagery = settledImagery({ settled: false, fallback: 1 });
    const readiness = new SceneReadiness(source, manualNow);

    const delays: number[] = [];
    const fakeSetTimeout = globalThis.setTimeout;
    const setTimeoutSpy = vi.spyOn(globalThis, 'setTimeout').mockImplementation(((
      fn: (...args: unknown[]) => void,
      ms?: number,
      ...args: unknown[]
    ) => {
      delays.push(Number(ms));
      return fakeSetTimeout(fn, ms, ...args);
    }) as unknown as typeof globalThis.setTimeout);

    const huge = readiness.whenReady({ timeoutMs: 1e12, stallMs: 0 });
    const inf = readiness.whenReady({ timeoutMs: Number.POSITIVE_INFINITY, stallMs: 0 });
    const nan = readiness.whenReady({ timeoutMs: Number.NaN, stallMs: 0 });
    const neg = readiness.whenReady({ timeoutMs: -5, stallMs: 0 });
    expect(delays).toEqual([2_147_483_647, 2_147_483_647, 15_000, 0]);

    await vi.advanceTimersByTimeAsync(1); // 负值夹到 0 → 立即超时
    expect(await peek(neg)).toMatchObject({ timedOut: true, ready: false });

    await vi.advanceTimersByTimeAsync(14_998); // 累计 14 999
    expect(await peek(huge)).toBeNull(); // 没有因溢出立即超时
    expect(await peek(inf)).toBeNull();
    expect(await peek(nan)).toBeNull();

    await vi.advanceTimersByTimeAsync(1); // 累计 15 000 → NaN 用缺省 15000
    expect(await peek(nan)).toMatchObject({ timedOut: true });
    expect(await peek(huge)).toBeNull();
    expect(await peek(inf)).toBeNull();

    await vi.advanceTimersByTimeAsync(2_147_483_647 - 15_000); // 上限到点
    expect(await peek(huge)).toMatchObject({ timedOut: true, ready: false });
    expect(await peek(inf)).toMatchObject({ timedOut: true, ready: false });
    setTimeoutSpy.mockRestore();
  });

  it('补 2. 错误上报按消息去重（不永久锁存）：A 之后出现 B → 两条都报；同一条重复 → 只报一次', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const { source, state } = makeStub();
    let imageryError: Error | null = new Error('A: imagery');
    source.imagery = () => {
      if (imageryError) throw imageryError;
      return settledImagery();
    };
    const readiness = new SceneReadiness(source, manualNow);

    const p = readiness.whenReady({ timeoutMs: 60000, stallMs: 0 }); // 注册采样：A 第 1 次
    clockMs = 16;
    readiness.onFrame(true); // A 第 2 次（重复，不再报）
    imageryError = new Error('B: imagery'); // 换成另一个缺陷
    clockMs = 32;
    readiness.onFrame(true); // B 第 1 次

    imageryError = null; // 采样恢复 → 就绪
    drive(readiness, state, 3);
    expect((await p).ready).toBe(true);

    const messages = warn.mock.calls.map((call) => String(call[0]).split('：').pop());
    expect(messages).toEqual(['A: imagery', 'B: imagery']); // A、B 各一次
    warn.mockRestore();
  });
});

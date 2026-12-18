import { afterEach, describe, expect, it, vi } from 'vitest';
import { Scene } from '../../src/scene/Scene';
import { Viewer } from '../../src/core/Viewer';
import { Context } from '../../src/renderer/Context';
import type { Context as ContextType } from '../../src/renderer/Context';

/**
 * T2：`ViewerOptions.gpuTiming` opt-in GPU 帧计时。
 *
 * 大白话：缺省不碰 GPU 时间戳（零回归）；显式打开后才建 GpuFrameTimer、每帧夹起止时间戳，
 * 回读到账后把 `{ seq, gpuMs, cpuMs }` 放进 `scene.gpuFrameSamples`；destroy 时释放干净。
 * 用「只会记流水账的假 GPU」跑 Scene.initialize + Scene.render（照 tests/scene/autoQualityRuntime.spec.ts 的桩）。
 */
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= {
  MAP_READ: 0x01, MAP_WRITE: 0x02, COPY_SRC: 0x04, COPY_DST: 0x08, INDEX: 0x10,
  VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100, QUERY_RESOLVE: 0x200,
};
g.GPUMapMode ??= { READ: 0x01, WRITE: 0x02 };
g.GPUTextureUsage ??= {
  COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10,
};
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUColorWrite ??= { RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8 };

interface BufRec {
  label: string | undefined;
  size: number;
  destroy: ReturnType<typeof vi.fn>;
  mapAsync: ReturnType<typeof vi.fn>;
}
interface PassRec { label: string; begin?: number; end?: number }
interface HarnessOpts { timestamps?: boolean; deferMap?: boolean }
interface Harness {
  scene: Scene;
  passes: PassRec[];
  buffers: BufRec[];
  querySets: Array<{ label: string; count?: number; destroy: ReturnType<typeof vi.fn> }>;
  context: ContextType;
  /** 在途（未 resolve）的 mapAsync 数：deferMap 模式下用于断言「readback 延迟时多帧同时在飞」。 */
  pendingMaps(): number;
  /** 放行全部在途 mapAsync（模拟 GPU 回读到账）。 */
  resolveMaps(): void;
  setTick(ms: number): void;
  settle(): Promise<void>;
}

/** Scene 侧 gpuTiming 环槽数（与 src/scene/Scene.ts GPU_TIMING_RING_SLOTS 同值）。 */
const RING_SLOTS = 256;

function makeHarness(sceneOpts: { gpuTiming?: boolean } = {}, opts: HarnessOpts = {}): Harness {
  const state = { tickMs: 5 };
  const canvas = { width: 320, height: 240, clientWidth: 320, clientHeight: 240 };
  const passes: PassRec[] = [];
  const buffers: BufRec[] = [];
  const querySets: Array<{ label: string; count?: number; destroy: ReturnType<typeof vi.fn> }> = [];
  const deferredMaps: Array<() => void> = [];
  const passStub = {
    setPipeline: vi.fn(), setComputePipeline: vi.fn(), setBindGroup: vi.fn(), setVertexBuffer: vi.fn(),
    setIndexBuffer: vi.fn(), draw: vi.fn(), drawIndexed: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn(),
  };
  const device = {
    features: opts.timestamps ? { has: (f: string) => f === 'timestamp-query' } : undefined,
    createQuerySet: (d: GPUQuerySetDescriptor) => {
      const q = { label: d.label ?? '', count: d.count, destroy: vi.fn() };
      querySets.push(q);
      return q;
    },
    createBuffer: (d: GPUBufferDescriptor): GPUBuffer => {
      const b: BufRec = {
        label: d.label, size: d.size, destroy: vi.fn(),
        // deferMap：mapAsync 挂起到 resolveMaps()（模拟去帧率限制后 readback 延迟数 ms 的真实情形）
        mapAsync: vi.fn((): Promise<void> => (opts.deferMap
          ? new Promise<void>((resolve) => { deferredMaps.push(resolve); })
          : Promise.resolve())),
        getMappedRange: vi.fn((): ArrayBuffer => {
          // 两个 u64 刻度（小端）：[1000, 1000 + tickMs × 1e6] → 回读 = tickMs 毫秒（period = 1）
          const buf = new ArrayBuffer(16);
          const dv = new DataView(buf);
          dv.setBigUint64(0, 1000n, true);
          dv.setBigUint64(8, 1000n + BigInt(Math.round(state.tickMs * 1e6)), true);
          return buf;
        }),
        unmap: vi.fn(),
      };
      buffers.push(b);
      return b as unknown as GPUBuffer;
    },
    createTexture: (d: GPUTextureDescriptor): GPUTexture => {
      const view = {} as GPUTextureView;
      return { label: d.label, destroy: vi.fn(), createView: () => view } as unknown as GPUTexture;
    },
    createShaderModule: vi.fn(() => ({})),
    createBindGroupLayout: vi.fn(() => ({})),
    createPipelineLayout: vi.fn(() => ({})),
    createBindGroup: vi.fn(() => ({})),
    createRenderPipeline: (d: GPURenderPipelineDescriptor): GPURenderPipeline =>
      ({ label: d.label, getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline),
    createComputePipeline: vi.fn(() => ({ getBindGroupLayout: () => ({}) })),
    createSampler: vi.fn(() => ({})),
    createCommandEncoder: (): GPUCommandEncoder => ({
      beginRenderPass: (desc: GPURenderPassDescriptor) => { passes.push({ label: desc.label ?? '' }); return passStub; },
      beginComputePass: (desc?: GPUComputePassDescriptor) => {
        const tw = desc?.timestampWrites;
        passes.push({ label: desc?.label ?? '', begin: tw?.beginningOfPassWriteIndex, end: tw?.endOfPassWriteIndex });
        return passStub;
      },
      copyTextureToTexture: vi.fn(),
      resolveQuerySet: vi.fn(),
      copyBufferToBuffer: vi.fn(),
      finish: () => ({}),
    } as unknown as GPUCommandEncoder),
    queue: {
      writeBuffer: vi.fn(), writeTexture: vi.fn(), submit: vi.fn(), copyExternalImageToTexture: vi.fn(),
      onSubmittedWorkDone: vi.fn(() => Promise.resolve()),
    },
  };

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
  } as unknown as ContextType;

  return {
    scene: new Scene(context, sceneOpts),
    passes, buffers, querySets, context,
    pendingMaps: () => deferredMaps.length,
    resolveMaps: () => { for (const resolve of deferredMaps.splice(0)) resolve(); },
    setTick: (ms) => { state.tickMs = ms; },
    settle: async () => { for (let i = 0; i < 24; i++) await Promise.resolve(); },
  };
}

describe('T2 gpuTiming（Scene 侧）', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('缺省关闭：不建 GpuFrameTimer / 不建查询集与时间戳缓冲 / 不编码时间戳 pass，样本恒空', async () => {
    const h = makeHarness({}, { timestamps: true }); // 即使适配器支持 timestamp-query 也不建
    expect(h.scene.gpuTimingSupported).toBe(false);
    expect(h.scene.gpuFrameSamples).toEqual([]);
    await h.scene.initialize();
    h.scene.render();
    await h.settle();
    expect(h.querySets).toHaveLength(0);
    expect(h.buffers.filter((b) => /FrameTs/.test(b.label ?? ''))).toHaveLength(0);
    expect(h.passes.filter((p) => /Timestamp/.test(p.label))).toHaveLength(0);
    expect(h.scene.gpuTimingSupported).toBe(false);
    expect(h.scene.gpuFrameSamples).toHaveLength(0);
    h.scene.destroy();
  });

  it('开启（适配器支持）：建 1 个查询集 + 时间戳缓冲，每帧 begin/end/readback，样本 {seq,gpuMs,cpuMs}', async () => {
    const h = makeHarness({ gpuTiming: true }, { timestamps: true });
    expect(h.scene.gpuTimingSupported).toBe(false); // initialize 前尚未建
    await h.scene.initialize();
    expect(h.scene.gpuTimingSupported).toBe(true);
    expect(h.querySets).toHaveLength(1);
    expect(h.querySets[0].count).toBe(RING_SLOTS * 2); // 每槽起止两个时间戳
    expect(h.buffers.filter((b) => /FrameTsResolve/.test(b.label ?? ''))).toHaveLength(1);
    expect(h.buffers.filter((b) => /FrameTsStaging/.test(b.label ?? ''))).toHaveLength(RING_SLOTS);

    h.scene.render();
    await h.settle();
    const first = h.scene.gpuFrameSamples[0];
    expect(h.scene.gpuFrameSamples).toHaveLength(1);
    expect(first.seq).toBe(0);
    expect(first.gpuMs).toBeCloseTo(5, 6);
    expect(Number.isFinite(first.cpuMs)).toBe(true);
    expect(first.cpuMs).toBeGreaterThanOrEqual(0);

    const tsPasses = h.passes.filter((p) => /Timestamp/.test(p.label));
    expect(tsPasses.some((p) => p.begin === 0)).toBe(true);
    expect(tsPasses.some((p) => p.end === 1)).toBe(true);

    // 第二帧：换 tick 读数、seq 递增
    h.setTick(7.5);
    h.scene.render();
    await h.settle();
    expect(h.scene.gpuFrameSamples).toHaveLength(2);
    expect(h.scene.gpuFrameSamples[1].seq).toBe(1);
    expect(h.scene.gpuFrameSamples[1].gpuMs).toBeCloseTo(7.5, 6);

    // 与 autoQuality 互不共用：autoQuality 仍关闭（不会因 gpuTiming 被启用/降画质）
    expect(h.scene.autoQuality.enabled).toBe(false);
    h.scene.destroy();
  });

  it('开启但适配器不支持 timestamp-query：supported=false、不建查询集、render 不抛、无样本', async () => {
    const h = makeHarness({ gpuTiming: true }, { timestamps: false });
    await h.scene.initialize();
    expect(h.scene.gpuTimingSupported).toBe(false);
    expect(h.querySets).toHaveLength(0);
    h.scene.render();
    await h.settle();
    expect(h.scene.gpuFrameSamples).toHaveLength(0);
    expect(h.passes.filter((p) => /Timestamp/.test(p.label))).toHaveLength(0);
    h.scene.destroy();
  });

  it('destroy 释放：查询集 / resolve / staging 全部 destroy，样本清空，gpuTimingSupported=false，二次调用幂等', async () => {
    const h = makeHarness({ gpuTiming: true }, { timestamps: true });
    await h.scene.initialize();
    h.scene.render();
    await h.settle();
    expect(h.scene.gpuFrameSamples).toHaveLength(1);
    const tsBuffers = h.buffers.filter((b) => /FrameTs/.test(b.label ?? ''));
    expect(tsBuffers).toHaveLength(RING_SLOTS + 1); // 1 resolve + RING_SLOTS staging
    h.scene.destroy();
    expect(h.querySets[0]?.destroy).toHaveBeenCalledTimes(1);
    for (const b of tsBuffers) expect(b.destroy).toHaveBeenCalledTimes(1);
    expect(h.scene.gpuTimingSupported).toBe(false);
    expect(h.scene.gpuFrameSamples).toEqual([]);
    expect(() => h.scene.destroy()).not.toThrow();
  });

  it('H1 去帧率限制下不饿死：readback 延迟时连续 200 帧各占独立槽并全部回来（64/4 槽会饿死到 64/4 个）', async () => {
    const h = makeHarness({ gpuTiming: true }, { timestamps: true, deferMap: true });
    await h.scene.initialize();
    // 200 帧连发，mapAsync 全部挂起（模拟 0.1–0.3 ms/帧 + 回读数 ms 才到账）：每帧 seq % 256 落在不同槽，
    // endFrame 都能拷贝；槽位不够（4/64）时后续帧撞上仍在映射中的槽被跳过，样本数骤降（实测 N≈46–55 < 60）。
    const N = 200;
    for (let i = 0; i < N; i++) h.scene.render();
    expect(h.pendingMaps()).toBe(N);
    expect(h.scene.gpuFrameSamples).toHaveLength(0);
    h.resolveMaps();
    await h.settle();
    expect(h.scene.gpuFrameSamples).toHaveLength(N);
    expect(h.scene.gpuFrameSamples[0].seq).toBe(0);
    expect(h.scene.gpuFrameSamples[N - 1].seq).toBe(N - 1);
    for (const s of h.scene.gpuFrameSamples) expect(s.gpuMs).toBeCloseTo(5, 6);
    // 槽位可复用：清空后再来一轮（mapAsync 仍挂起 → 放行后）仍回来，seq 继续递增
    h.scene.render();
    expect(h.pendingMaps()).toBe(1);
    h.resolveMaps();
    await h.settle();
    expect(h.scene.gpuFrameSamples).toHaveLength(N + 1);
    expect(h.scene.gpuFrameSamples[N].seq).toBe(N);
    h.scene.destroy();
  });
});

/** 极简 DOM 桩（只够 new Viewer + initialize；Context.initialize / Scene.initialize 被 spy 掉）。 */
function makeDomStub() {
  const el = (): Record<string, unknown> => ({
    style: { cssText: '' }, width: 0, height: 0, clientWidth: 1280, clientHeight: 720,
    appendChild: vi.fn(), remove: vi.fn(), addEventListener: vi.fn(), removeEventListener: vi.fn(),
    querySelectorAll: () => [],
  });
  const container = el();
  const canvas = el();
  const win = {
    innerWidth: 1280, innerHeight: 720, devicePixelRatio: 1,
    addEventListener: vi.fn(), removeEventListener: vi.fn(),
  };
  vi.stubGlobal('document', {
    getElementById: (id: string) => (id === 'bench-container' ? container : null),
    createElement: (tag: string) => (tag === 'canvas' ? canvas : el()),
  });
  vi.stubGlobal('window', win);
  vi.stubGlobal('location', { search: '' });
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} unobserve() {} });
  vi.stubGlobal('requestAnimationFrame', () => 1);
  vi.stubGlobal('cancelAnimationFrame', () => {});
  return { container };
}

describe('T2 gpuTiming（Viewer 接线）', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('缺省不申请 timestamp-query；gpuTiming:true 时 optionalFeatures 带 timestamp-query 并传给 Scene', async () => {
    const ctxInit = vi.spyOn(Context.prototype, 'initialize').mockResolvedValue(undefined);
    vi.spyOn(Scene.prototype, 'initialize').mockResolvedValue(undefined);
    const { container } = makeDomStub();

    const vOff = new Viewer(container as unknown as HTMLElement);
    await vOff.initialize();
    const offArg = ctxInit.mock.calls[0]?.[0] as { optionalFeatures?: string[] } | undefined;
    expect(offArg?.optionalFeatures).toBeUndefined();
    expect((vOff.scene as unknown as { _gpuTiming: boolean })._gpuTiming).toBe(false);

    const vOn = new Viewer(container as unknown as HTMLElement, { gpuTiming: true });
    await vOn.initialize();
    const onArg = ctxInit.mock.calls[1]?.[0] as { optionalFeatures?: string[] } | undefined;
    expect(onArg?.optionalFeatures).toEqual(['timestamp-query']);
    expect((vOn.scene as unknown as { _gpuTiming: boolean })._gpuTiming).toBe(true);
  });
});

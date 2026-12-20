import { afterEach, describe, expect, it, vi } from 'vitest';
import { Scene, resolveGpuTimingStride } from '../../src/scene/Scene';
import { Viewer } from '../../src/core/Viewer';
import type { Context } from '../../src/renderer/Context';

/**
 * gpuTimingStride.spec.ts — GPU 时间戳 stride 采样（`ViewerOptions.gpuTimingStride` / Scene 构造选项）。
 *
 * 大白话：原来每帧都要在命令流首尾各插一个时间戳章、再把结果异步读回；帧特别快时这些回读挤在
 * 一起会把环槽占满、样本反而被吞。现在改成「每 stride 帧才盖一次章」，其余帧完全不碰计时器。
 *
 * 专业版：`Scene._gpuTimingSeq` 仍逐帧自增（seq = 帧序号，基准页用它界定采样窗），只有
 * `seq % stride === 0` 的帧才调用 `GpuFrameTimer.beginFrame / endFrame / readback` 并把 cpuMs 写进
 * `_gpuPendingCpu`；非采样帧 gpuSeq = -1 → 帧编码器上零时间戳命令、零 resolve / copy、零 mapAsync。
 * 门控放在 Scene 层（GpuFrameTimer 本身不改；缺省 stride=1 与引入前逐字节相同）。
 * 用「只会记流水账的假 GPU」跑 Scene.initialize + Scene.render（桩照 tests/bench/gpuTiming.spec.ts）。
 *
 * node 环境没有 WebGPU 全局枚举 —— 先补上（值取规范位标记；gpuFrameTimer.spec.ts 同范式）。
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

/** Scene 侧 gpuTiming 环槽数（与 src/scene/Scene.ts GPU_TIMING_RING_SLOTS 同值；故意不从被测模块 import，常量被改错时这里才红）。 */
const RING_SLOTS = 256;

interface TsPass { label: string; begin?: number; end?: number }
/** 单个 command encoder 上的时间戳调用记录（autoQuality 关闭时 compute pass 只可能是时间戳括号）。 */
interface EncoderRec {
  compute: TsPass[];
  renderPasses: number;
  resolveCalls: number;
  copyCalls: number;
}
interface BufRec {
  label: string | undefined;
  mapAsync: ReturnType<typeof vi.fn>;
  getMappedRange: ReturnType<typeof vi.fn>;
  unmap: ReturnType<typeof vi.fn>;
  destroy: ReturnType<typeof vi.fn>;
}
interface HarnessOpts { timestamps?: boolean; deferMap?: boolean }
interface Harness {
  scene: Scene;
  context: Context;
  encoders: EncoderRec[];
  buffers: BufRec[];
  /** 渲染一帧并返回该帧 encoder 的记录（render() 恰好建一个 encoder）。 */
  frame(): EncoderRec;
  /** 某环槽的 staging 缓冲（label = AutoQuality.FrameTsStaging<slot>）。 */
  staging(slot: number): BufRec;
  mapCalls(): number;
  pendingMaps(): number;
  resolveMaps(): void;
  settle(): Promise<void>;
}

/** 记录型桩 device + context（照 tests/bench/gpuTiming.spec.ts 的 makeHarness，补 encoder 级调用计数）。 */
function makeHarness(
  sceneOpts: { gpuTiming?: boolean; gpuTimingStride?: number } = {},
  opts: HarnessOpts = {},
): Harness {
  const canvas = { width: 320, height: 240, clientWidth: 320, clientHeight: 240 };
  const encoders: EncoderRec[] = [];
  const buffers: BufRec[] = [];
  const deferredMaps: Array<() => void> = [];
  const passStub = {
    setPipeline: vi.fn(), setComputePipeline: vi.fn(), setBindGroup: vi.fn(), setVertexBuffer: vi.fn(),
    setIndexBuffer: vi.fn(), draw: vi.fn(), drawIndexed: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn(),
  };
  const device = {
    features: opts.timestamps ? { has: (f: string) => f === 'timestamp-query' } : undefined,
    createQuerySet: (d: GPUQuerySetDescriptor) => ({ label: d.label ?? '', count: d.count, destroy: vi.fn() }),
    createBuffer: (d: GPUBufferDescriptor): GPUBuffer => {
      const b: BufRec = {
        label: d.label,
        destroy: vi.fn(),
        // deferMap：mapAsync 挂起到 resolveMaps()（模拟去帧率限制后回读延迟数 ms、多帧同时在飞）
        mapAsync: vi.fn((): Promise<void> => (opts.deferMap
          ? new Promise<void>((resolve) => { deferredMaps.push(resolve); })
          : Promise.resolve())),
        getMappedRange: vi.fn((): ArrayBuffer => {
          // 两个 u64 刻度（小端）：[1000, 1000 + 5 ms × 1e6] → 回读 = 5 毫秒（period = 1）
          const buf = new ArrayBuffer(16);
          const dv = new DataView(buf);
          dv.setBigUint64(0, 1000n, true);
          dv.setBigUint64(8, 1000n + 5_000_000n, true);
          return buf;
        }),
        unmap: vi.fn(),
      };
      buffers.push(b);
      return b as unknown as GPUBuffer;
    },
    createTexture: (d: GPUTextureDescriptor): GPUTexture => ({
      label: d.label, destroy: vi.fn(), createView: () => ({} as GPUTextureView),
    } as unknown as GPUTexture),
    createShaderModule: vi.fn(() => ({})),
    createBindGroupLayout: vi.fn(() => ({})),
    createPipelineLayout: vi.fn(() => ({})),
    createBindGroup: vi.fn(() => ({})),
    createRenderPipeline: (d: GPURenderPipelineDescriptor): GPURenderPipeline =>
      ({ label: d.label, getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline),
    createComputePipeline: vi.fn(() => ({ getBindGroupLayout: () => ({}) })),
    createSampler: vi.fn(() => ({})),
    createCommandEncoder: (): GPUCommandEncoder => {
      const rec: EncoderRec = { compute: [], renderPasses: 0, resolveCalls: 0, copyCalls: 0 };
      encoders.push(rec);
      return {
        beginRenderPass: () => { rec.renderPasses++; return passStub; },
        beginComputePass: (desc?: GPUComputePassDescriptor) => {
          const tw = desc?.timestampWrites;
          rec.compute.push({ label: desc?.label ?? '', begin: tw?.beginningOfPassWriteIndex, end: tw?.endOfPassWriteIndex });
          return passStub;
        },
        copyTextureToTexture: vi.fn(),
        resolveQuerySet: vi.fn(() => { rec.resolveCalls++; }),
        copyBufferToBuffer: vi.fn(() => { rec.copyCalls++; }),
        finish: () => ({}),
      } as unknown as GPUCommandEncoder;
    },
    queue: {
      writeBuffer: vi.fn(), writeTexture: vi.fn(), submit: vi.fn(), copyExternalImageToTexture: vi.fn(),
      onSubmittedWorkDone: vi.fn(() => Promise.resolve()),
    },
  };
  const context = {
    device, canvas, preferredFormat: 'bgra8unorm', initialized: true, deviceLost: false,
    get drawingBufferWidth() { return canvas.width; },
    get drawingBufferHeight() { return canvas.height; },
    createSampler: () => ({}), createShaderModule: () => ({}), writeBuffer: () => {},
    getCurrentTextureView: () => ({}), submit: () => {}, resize: () => {},
  } as unknown as Context;
  const scene = new Scene(context, sceneOpts);
  return {
    scene, context, encoders, buffers,
    frame: () => {
      const before = encoders.length;
      scene.render();
      const created = encoders.length - before;
      if (created !== 1) throw new Error(`Scene.render() 应恰好建 1 个 command encoder，收到 ${created}`);
      return encoders[before]!;
    },
    staging: (slot: number) => {
      const b = buffers.find((x) => x.label === `AutoQuality.FrameTsStaging${slot}`);
      if (!b) throw new Error(`缺少 staging 缓冲 AutoQuality.FrameTsStaging${slot}`);
      return b;
    },
    mapCalls: () => buffers.reduce((n, b) => n + b.mapAsync.mock.calls.length, 0),
    pendingMaps: () => deferredMaps.length,
    resolveMaps: () => { for (const resolve of deferredMaps.splice(0)) resolve(); },
    settle: async () => { for (let i = 0; i < 24; i++) await Promise.resolve(); },
  };
}

describe('resolveGpuTimingStride（门控参数校验）', () => {
  it('undefined → 1（缺省逐帧）；正整数原样返回', () => {
    expect(resolveGpuTimingStride(undefined)).toBe(1);
    expect(resolveGpuTimingStride(1)).toBe(1);
    expect(resolveGpuTimingStride(4)).toBe(4);
    expect(resolveGpuTimingStride(225)).toBe(225);
  });

  it('非法值（0 / 负 / 小数 / NaN / ±Infinity / 非数字）抛 RangeError', () => {
    // 红-proof 变异点：把 `< 1` 改成 `< 0` → 0 被接受，断言红；去掉 `!Number.isInteger` → 1.5 被接受，红；
    // 把校验改成 console.warn + 回落 1 → 不抛异常，红。
    const bads: Array<number> = [0, -1, 1.5, 0.5, NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY];
    for (const bad of bads) {
      expect(() => resolveGpuTimingStride(bad), `stride=${String(bad)}`).toThrow(RangeError);
    }
    expect(() => resolveGpuTimingStride('4' as unknown as number)).toThrow(RangeError);
  });
});

type SceneInternals = { _gpuTimingSeq: number; _gpuTimingStride: number; _gpuPendingCpu: Map<number, number> };
const internals = (scene: Scene): SceneInternals => scene as unknown as SceneInternals;

describe('Scene stride 采样门控（gpuTimingStride）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  /**
   * 红-proof 变异点（src/scene/Scene.ts render()）：
   * - 把门控 `this._gpuTimingSeq % this._gpuTimingStride === 0` 改成按「采样帧计数」取模（即只在采样帧自增
   *   seq）→ 9 帧后 `_gpuTimingSeq` = 3 而不是 9、采样 seq 仍是 0/4/8 的假设失效，断言红；
   * - 非采样帧仍调用 `gpuTimer.beginFrame` / `endFrame`（只跳过 readback）→ seq 1/2/3/5/6/7 的 compute 记录非空，红；
   * - 把 `_gpuPendingCpu.set` 挪出 `gpuSeq >= 0` 守卫（每帧登记）→ `_gpuPendingCpu` 变成 0..8 共 9 项，红；
   * - 把 `gpuTimer.readback` 挪出守卫 → 非采样帧也发起 mapAsync（mapCalls = 9），红。
   */
  it('stride=4：只在 seq 0/4/8 采样；其余帧零时间戳命令 / 零 resolve / 零 copy / 零 mapAsync；_gpuTimingSeq 仍逐帧自增', async () => {
    const h = makeHarness({ gpuTiming: true, gpuTimingStride: 4 }, { timestamps: true, deferMap: true });
    await h.scene.initialize();
    expect(h.scene.gpuTimingSupported).toBe(true);
    expect(h.scene.gpuFrameSamples).toEqual([]);

    // deferMap：回读全部挂起 → 期间能看清「哪些帧登记了待配对 cpuMs、哪些帧发了 mapAsync」
    const recs: Array<{ encoder: EncoderRec; mapDelta: number; pendingSize: number }> = [];
    for (let seq = 0; seq < 9; seq++) {
      const mapBefore = h.mapCalls();
      const encoder = h.frame();
      recs.push({ encoder, mapDelta: h.mapCalls() - mapBefore, pendingSize: internals(h.scene)._gpuPendingCpu.size });
    }

    // 采样帧 seq = 0 / 4 / 8：2 个时间戳空 pass（槽 = seq % 256 → 写下标 2·slot / 2·slot+1）+ resolve + copy + 1 次 mapAsync
    for (const [i, seq] of [0, 4, 8].entries()) {
      const r = recs[seq]!;
      const slot = seq % RING_SLOTS;
      expect(r.encoder.compute, `seq ${seq}`).toEqual([
        { label: 'AutoQuality.TimestampBegin', begin: slot * 2, end: undefined },
        { label: 'AutoQuality.TimestampEnd', begin: undefined, end: slot * 2 + 1 },
      ]);
      expect(r.encoder.resolveCalls).toBe(1);
      expect(r.encoder.copyCalls).toBe(1);
      expect(r.mapDelta).toBe(1);
      expect(r.pendingSize).toBe(i + 1);
      expect(h.staging(slot).mapAsync).toHaveBeenCalledTimes(1);
    }
    // 其余 6 帧（1,2,3,5,6,7）：仍是完整一帧（有 render pass），但时间戳相关调用全为 0、待配对表不变
    for (const seq of [1, 2, 3, 5, 6, 7]) {
      const r = recs[seq]!;
      expect(r.encoder.compute, `seq ${seq}`).toEqual([]);
      expect(r.encoder.renderPasses, `seq ${seq} 仍出帧`).toBeGreaterThan(0);
      expect(r.encoder.resolveCalls).toBe(0);
      expect(r.encoder.copyCalls).toBe(0);
      expect(r.mapDelta).toBe(0);
      expect(r.pendingSize).toBe(recs[seq - 1]!.pendingSize);
    }

    // seq 语义 = 帧序号：9 帧后 _gpuTimingSeq = 9（非采样帧也自增，基准页的采样窗语义不变）
    expect(internals(h.scene)._gpuTimingSeq).toBe(9);
    // 待配对表只含采样帧的 seq（非采样帧不写 → Map 不随帧数增长）
    expect([...internals(h.scene)._gpuPendingCpu.keys()]).toEqual([0, 4, 8]);
    // 在途 mapAsync 只有 3 个；样本要等回读到账才出现
    expect(h.pendingMaps()).toBe(3);
    expect(h.mapCalls()).toBe(3);
    for (const slot of [1, 2, 3]) expect(h.staging(slot).mapAsync).not.toHaveBeenCalled();
    expect(h.scene.gpuFrameSamples).toHaveLength(0);

    h.resolveMaps();
    await h.settle();
    expect(h.scene.gpuFrameSamples.map((s) => s.seq)).toEqual([0, 4, 8]);
    for (const s of h.scene.gpuFrameSamples) {
      expect(s.gpuMs).toBeCloseTo(5, 6);
      expect(Number.isFinite(s.cpuMs)).toBe(true);
    }
    expect(internals(h.scene)._gpuPendingCpu.size).toBe(0); // 回读到账后配对项被删除
    h.scene.destroy();
  });

  it('缺省（不传 stride）与显式 stride=1 逐帧等价：每帧 2 个时间戳 pass + resolve + copy + mapAsync，样本 seq 0..N-1', async () => {
    // 红-proof 变异点：把缺省值从 1 改成 2（或 `resolveGpuTimingStride(undefined)` 返回别的）→ 缺省那组每两帧才采样，红。
    const run = async (sceneOpts: { gpuTiming: true; gpuTimingStride?: number }) => {
      const h = makeHarness(sceneOpts, { timestamps: true, deferMap: true });
      await h.scene.initialize();
      const trace = Array.from({ length: 5 }, () => {
        const e = h.frame();
        return { compute: e.compute, resolveCalls: e.resolveCalls, copyCalls: e.copyCalls };
      });
      const out = {
        trace,
        seqAfter: internals(h.scene)._gpuTimingSeq,
        pendingSize: internals(h.scene)._gpuPendingCpu.size,
        maps: h.mapCalls(),
      };
      h.resolveMaps();
      await h.settle();
      const samples = h.scene.gpuFrameSamples.map((s) => ({ seq: s.seq, gpuMs: s.gpuMs }));
      h.scene.destroy();
      return { ...out, samples };
    };
    const dflt = await run({ gpuTiming: true });
    const one = await run({ gpuTiming: true, gpuTimingStride: 1 });
    // 两组的命令迹与样本逐项相同（逐字节等价的可观测投影）
    expect(dflt).toEqual(one);
    for (let seq = 0; seq < 5; seq++) {
      expect(dflt.trace[seq]!.compute).toEqual([
        { label: 'AutoQuality.TimestampBegin', begin: seq * 2, end: undefined },
        { label: 'AutoQuality.TimestampEnd', begin: undefined, end: seq * 2 + 1 },
      ]);
      expect(dflt.trace[seq]!.resolveCalls).toBe(1);
      expect(dflt.trace[seq]!.copyCalls).toBe(1);
    }
    expect(dflt.seqAfter).toBe(5);
    expect(dflt.pendingSize).toBe(5);
    expect(dflt.maps).toBe(5);
    expect(dflt.samples.map((s) => s.seq)).toEqual([0, 1, 2, 3, 4]);
    for (const s of dflt.samples) expect(s.gpuMs).toBeCloseTo(5, 6);
  });

  it('gpuTiming 关闭时 stride 不生效（不建 timer、零时间戳命令）；非法 stride 在构造时抛 RangeError（即使 gpuTiming 关闭）', async () => {
    // 红-proof 变异点：把校验挪进 `if (this._gpuTiming)` 分支 → gpuTiming 关闭时非法值被静默接受，红。
    const h = makeHarness({}, { timestamps: true, deferMap: true });
    expect(internals(h.scene)._gpuTimingStride).toBe(1);
    await h.scene.initialize();
    for (let i = 0; i < 3; i++) {
      const e = h.frame();
      expect(e.compute).toEqual([]);
      expect(e.resolveCalls).toBe(0);
      expect(e.copyCalls).toBe(0);
    }
    expect(h.buffers.filter((b) => /FrameTs/.test(b.label ?? ''))).toHaveLength(0);
    expect(h.mapCalls()).toBe(0);
    expect(h.scene.gpuFrameSamples).toEqual([]);
    h.scene.destroy();

    for (const bad of [0, -4, 2.5, NaN, Number.POSITIVE_INFINITY]) {
      expect(() => new Scene(h.context, { gpuTiming: true, gpuTimingStride: bad }), `gpuTiming=true stride=${String(bad)}`).toThrow(RangeError);
      expect(() => new Scene(h.context, { gpuTimingStride: bad }), `gpuTiming=false stride=${String(bad)}`).toThrow(RangeError);
    }
  });

  it('适配器不支持 timestamp-query + stride=4：supported=false、不建查询集、每帧零时间戳命令、无样本', async () => {
    const h = makeHarness({ gpuTiming: true, gpuTimingStride: 4 }, { timestamps: false });
    await h.scene.initialize();
    expect(h.scene.gpuTimingSupported).toBe(false);
    for (let i = 0; i < 5; i++) {
      const e = h.frame();
      expect(e.compute).toEqual([]);
      expect(e.resolveCalls).toBe(0);
      expect(e.copyCalls).toBe(0);
    }
    expect(h.buffers.filter((b) => /FrameTs/.test(b.label ?? ''))).toHaveLength(0);
    expect(h.mapCalls()).toBe(0);
    expect(h.scene.gpuFrameSamples).toEqual([]);
    h.scene.destroy();
  });
});

/** 极简 DOM 桩（只够 new Viewer；照 tests/bench/gpuTiming.spec.ts 的 makeDomStub）。 */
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

describe('Viewer 接线（ViewerOptions.gpuTimingStride）', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('gpuTimingStride 透传给 Scene（缺省 1）；非法值在创建画布 / 场景之前抛 RangeError，容器不被改动', () => {
    // 红-proof 变异点：把校验挪到 appendChild(canvas) 之后（或只在 Scene 构造里校验）→ 抛错时画布已挂上容器，
    // `appendChild` 计数断言红；把 stride 忘了透传 → `_gpuTimingStride` 断言红。
    const { container } = makeDomStub();
    const vDefault = new Viewer(container as unknown as HTMLElement);
    expect(internals(vDefault.scene)._gpuTimingStride).toBe(1);

    const vStride = new Viewer(container as unknown as HTMLElement, { gpuTiming: true, gpuTimingStride: 4 });
    expect(internals(vStride.scene)._gpuTimingStride).toBe(4);

    const badContainer = makeDomStub().container;
    for (const bad of [0, -1, 1.5, NaN]) {
      expect(
        () => new Viewer(badContainer as unknown as HTMLElement, { gpuTiming: true, gpuTimingStride: bad }),
        `stride=${String(bad)}`,
      ).toThrow(RangeError);
    }
    expect(badContainer.appendChild).not.toHaveBeenCalled();
  });
});

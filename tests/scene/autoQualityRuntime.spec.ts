import { afterEach, describe, expect, it, vi } from 'vitest';
import { Scene } from '../../src/scene/Scene';
import type { Context } from '../../src/renderer/Context';
import {
  AUTO_QUALITY_CONSTANTS,
  computeBudgetMs,
  type AutoQualityDebugSnapshot,
  type QualityRung,
} from '../../src/core/AutoQuality';

/**
 * autoQualityRuntime.spec.ts — 自动画质运行时 + Scene 集成（设计文档 6.3 的 D1–D7，另加 D8 记忆、
 * D9 阴影开关在运行期间变化时换阶梯）。
 *
 * 大白话：用一个「只会记流水账的假 GPU」把整条回路跑起来——显示循环点名 → Scene.render 编码
 * 时间戳 → 提交后回读 → 运行时喂样本 → 控制器决定降档 → 宿主（地球 / 阴影 / 瓦片源）收到新系数。
 * 逐项断言「关闭时一条命令都不多」「决定落到宿主的值与阶梯逐项一致」。
 *
 * node 环境没有 WebGPU 全局枚举 —— 先补上（值取规范位标记；gpuFrameTimer.spec.ts 同范式）。
 */
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= {
  MAP_READ: 0x01, MAP_WRITE: 0x02, COPY_SRC: 0x04, COPY_DST: 0x08, INDEX: 0x10,
  VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100, QUERY_RESOLVE: 0x200,
};
g.GPUMapMode ??= { READ: 0x01, WRITE: 0x02 };
// Scene 构造会建 G-Buffer / 深度等纹理，Primitive 顶点缓冲也按 RENDER_ATTACHMENT / TEXTURE_BINDING 取用途位。
g.GPUTextureUsage ??= {
  COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08,
  RENDER_ATTACHMENT: 0x10,
};
// 与 backgroundColor.spec.ts 同一套：Scene 构造管线布局 / 混合状态时还要这两个枚举。
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUColorWrite ??= { RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8 };

const DISPLAY = 16.667;             // 60 Hz 显示帧（与 AUTO_QUALITY_CONSTANTS.DISPLAY_DEFAULT_MS 相同）
const BUDGET = computeBudgetMs(DISPLAY, false); // 13.3
const C = AUTO_QUALITY_CONSTANTS;
// D9（阴影开关在运行期间变化 → 换阶梯）用的合成帧间隔（ms），说明见文末 D9 段：
// 17 → 比值 1.02（死区 0.75–1.10 以内，档位不动；不低于显示帧估计 16.667，估计不会被拉低）；
// 24 → 比值 1.44（> 1.10 超预算、≤ 1.5 不跨档：每次只降一档）。
const FRAME_STEADY = 17;
const FRAME_HEAVY = 24;

interface BufRec {
  label: string | undefined;
  size: number;
  destroy: ReturnType<typeof vi.fn>;
  mapAsync: ReturnType<typeof vi.fn>;
  getMappedRange: ReturnType<typeof vi.fn>;
  unmap: ReturnType<typeof vi.fn>;
}
interface PassRec { label: string; begin?: number; end?: number }
interface WriteRec { label: string | undefined; bytes: number[] }
interface Mark {
  passes: number; calls: number; buffers: number; textures: number;
  pipelines: number; writes: number; bindGroups: number; shaders: number;
}
interface FrameOpts { rendered?: boolean; prevRendered?: boolean; gpuMs?: number }
interface HarnessOpts { timestamps?: boolean; tickMs?: number; deferMap?: boolean }

interface Harness {
  scene: Scene;
  canvas: { width: number; height: number; clientWidth: number; clientHeight: number };
  passes: PassRec[];
  calls: string[];
  buffers: BufRec[];
  textures: string[];
  pipelines: string[];
  writes: WriteRec[];
  counters: { bindGroups: number; shaders: number };
  querySets: Array<{ label: string; destroy: ReturnType<typeof vi.fn> }>;
  onSubmittedWorkDone: ReturnType<typeof vi.fn>;
  setTick(ms: number): void;
  encoder(): GPUCommandEncoder;
  mark(): Mark;
  sigOf(m: Mark): string;
  frame(aq: Scene['autoQuality'], nowMs: number, o?: FrameOpts): void;
  rejectMaps(err: Error): void;
  settle(): Promise<void>;
}

/** 一次 writeBuffer 的数据（按字节记，浮点 / 整型缓冲都能逐项比较）。 */
function bytesOf(data: ArrayBufferView | ArrayBuffer): number[] {
  if (data instanceof ArrayBuffer) return Array.from(new Uint8Array(data));
  return Array.from(new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength));
}

/**
 * 记录型桩（照 tests/scene/backgroundColor.spec.ts:434-499 的 makeSceneHarness，补时间戳相关记录）。
 * - timestamps: 桩 device 带 `features.has('timestamp-query')`、createQuerySet、queue.onSubmittedWorkDone；
 * - tickMs: 下一帧时间戳读数（两个刻度相差 tickMs × 1e6 ns → 回读即 tickMs 毫秒）；
 * - deferMap: mapAsync 返回挂起的 Promise（D7 手动 reject）。
 */
function makeHarness(opts: HarnessOpts = {}): Harness {
  const state = { tickMs: opts.tickMs ?? 5 };
  const canvas = { width: 320, height: 240, clientWidth: 320, clientHeight: 240 };
  const passes: PassRec[] = [];
  const calls: string[] = [];
  const buffers: BufRec[] = [];
  const textures: string[] = [];
  const pipelines: string[] = [];
  const writes: WriteRec[] = [];
  const counters = { bindGroups: 0, shaders: 0 };
  const querySets: Array<{ label: string; destroy: ReturnType<typeof vi.fn> }> = [];
  const deferred: Array<(e: unknown) => void> = [];
  const passStub = {
    setPipeline: vi.fn(), setComputePipeline: vi.fn(), setBindGroup: vi.fn(), setVertexBuffer: vi.fn(),
    setIndexBuffer: vi.fn(), draw: vi.fn(), drawIndexed: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn(),
  };

  /** encoder 桩：渲染 / 计算 pass 都按编码顺序记标签；计算 pass 另记时间戳写入下标。 */
  const makeEncoder = (): GPUCommandEncoder => ({
    beginRenderPass: (desc: GPURenderPassDescriptor) => { passes.push({ label: desc.label ?? '' }); return passStub; },
    beginComputePass: (desc?: GPUComputePassDescriptor) => {
      const tw = desc?.timestampWrites;
      passes.push({ label: desc?.label ?? '', begin: tw?.beginningOfPassWriteIndex, end: tw?.endOfPassWriteIndex });
      return passStub;
    },
    copyTextureToTexture: vi.fn(),
    resolveQuerySet: vi.fn(() => { calls.push('resolveQuerySet'); }),
    copyBufferToBuffer: vi.fn(() => { calls.push('copyBufferToBuffer'); }),
    finish: () => ({}),
  } as unknown as GPUCommandEncoder);

  const device = {
    features: opts.timestamps ? { has: (f: string) => f === 'timestamp-query' } : undefined,
    createQuerySet: (d: GPUQuerySetDescriptor) => {
      const q = { label: d.label ?? '', destroy: vi.fn() };
      querySets.push(q);
      return q;
    },
    createBuffer: (d: GPUBufferDescriptor): GPUBuffer => {
      const b: BufRec = {
        label: d.label, size: d.size, destroy: vi.fn(), unmap: vi.fn(),
        mapAsync: vi.fn((): Promise<void> => (opts.deferMap
          ? new Promise<void>((_resolve, reject) => { deferred.push(reject); })
          : Promise.resolve())),
        getMappedRange: vi.fn((): ArrayBuffer => {
          // 两个 u64 刻度（小端）：[1000, 1000 + tickMs × 1e6] → 回读 = tickMs 毫秒（period = 1）
          const buf = new ArrayBuffer(16);
          const dv = new DataView(buf);
          dv.setBigUint64(0, 1000n, true);
          dv.setBigUint64(8, 1000n + BigInt(Math.round(state.tickMs * 1e6)), true);
          return buf;
        }),
      };
      buffers.push(b);
      return b as unknown as GPUBuffer;
    },
    createTexture: (d: GPUTextureDescriptor): GPUTexture => {
      const view = {} as GPUTextureView;
      textures.push(d.label ?? '');
      return { label: d.label, destroy: vi.fn(), createView: () => view } as unknown as GPUTexture;
    },
    createShaderModule: vi.fn(() => { counters.shaders++; return {}; }),
    createBindGroupLayout: vi.fn(() => ({})),
    createPipelineLayout: vi.fn(() => ({})),
    createBindGroup: vi.fn(() => { counters.bindGroups++; return {}; }),
    createRenderPipeline: (d: GPURenderPipelineDescriptor): GPURenderPipeline => {
      pipelines.push(d.label ?? '');
      return { label: d.label, getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline;
    },
    createComputePipeline: vi.fn(() => ({ getBindGroupLayout: () => ({}) })),
    createSampler: vi.fn(() => ({})),
    createCommandEncoder: makeEncoder,
    queue: {
      writeBuffer: (buffer: BufRec, _offset: number, data: ArrayBufferView | ArrayBuffer) => {
        writes.push({ label: buffer.label, bytes: bytesOf(data) });
      },
      writeTexture: vi.fn(), submit: vi.fn(), copyExternalImageToTexture: vi.fn(),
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
  } as unknown as Context;

  const mark = (): Mark => ({
    passes: passes.length, calls: calls.length, buffers: buffers.length, textures: textures.length,
    pipelines: pipelines.length, writes: writes.length,
    bindGroups: counters.bindGroups, shaders: counters.shaders,
  });
  /** 自 mark 以来的全部 GPU 侧动作（命令流 + 对象创建 + 上传），序列化成可逐项比较的文本。 */
  const sigOf = (m: Mark): string => JSON.stringify({
    passes: passes.slice(m.passes).map((p) => [p.label, p.begin ?? null, p.end ?? null]),
    calls: calls.slice(m.calls),
    buffers: buffers.slice(m.buffers).map((b) => [b.label ?? '', b.size]),
    textures: textures.slice(m.textures),
    pipelines: pipelines.slice(m.pipelines),
    bindGroups: counters.bindGroups - m.bindGroups,
    shaders: counters.shaders - m.shaders,
    writes: writes.slice(m.writes),
  });

  /** 手动推一帧（不过 Scene.render 的整帧命令）：点名 → 时间戳括号 → 提交后 → endFrame。 */
  const frame = (aq: Scene['autoQuality'], nowMs: number, o: FrameOpts = {}): void => {
    const rendered = o.rendered ?? true;
    if (o.gpuMs !== undefined) state.tickMs = o.gpuMs;
    if (rendered) {
      aq.armDisplayFrame();
      const enc = makeEncoder();
      const seq = aq.beginFrameEncode(enc);
      aq.endFrameEncode(enc, seq);
      aq.afterFrameSubmit(seq);
    }
    aq.endFrame(nowMs, { rendered, prevRendered: o.prevRendered ?? true, cpuMs: rendered ? 2 : Number.NaN });
  };

  return {
    scene: new Scene(context), canvas, passes, calls, buffers, textures, pipelines, writes, counters, querySets,
    onSubmittedWorkDone: device.queue.onSubmittedWorkDone,
    setTick: (ms) => { state.tickMs = ms; },
    encoder: makeEncoder,
    mark,
    sigOf,
    frame,
    rejectMaps: (err) => { for (const reject of deferred.splice(0)) reject(err); },
    settle: async () => { for (let i = 0; i < 6; i++) await Promise.resolve(); },
  };
}

/** 同一夹具跑「initialize() + render() × 2」，interact 在其间做任意读写；返回两次 render 的 GPU 侧动作。 */
async function renderTwice(h: Harness, interact: (aq: Scene['autoQuality']) => void): Promise<string> {
  await h.scene.initialize();
  const m = h.mark();
  interact(h.scene.autoQuality);
  h.scene.render();
  h.scene.render();
  return h.sigOf(m);
}

const isAq = (s: string | undefined): boolean => (s ?? '').startsWith('AutoQuality');

describe('D 组：运行时 + Scene 集成', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('D1 缺省关闭逐项不变：读全部 getter、显式 enabled = false、configure({ enabled: false }) 都不产生命令或 GPU 对象', async () => {
    const baseSig = await renderTwice(makeHarness(), () => {});
    const h = makeHarness(); // 桩 device 没有 features：timingSupported 必须是 false 且不抛
    const seen: Record<string, unknown> = {};
    let snap: AutoQualityDebugSnapshot | null = null;
    const probeSig = await renderTwice(h, (aq) => {
      seen.enabled = aq.enabled;
      seen.budgetMs = aq.budgetMs;
      seen.effectiveBudgetMs = aq.effectiveBudgetMs;
      seen.maxSseScale = aq.maxSseScale;
      seen.minRenderScale = aq.minRenderScale;
      seen.remember = aq.remember;
      seen.timingSupported = aq.timingSupported;
      seen.rung = aq.rung;
      seen.sseScale = aq.sseScale;
      seen.shadowScale = aq.shadowScale;
      seen.renderScale = aq.renderScale;
      seen.log = aq.log;
      snap = aq.debugSnapshot();
      aq.enabled = false;
      aq.configure({ enabled: false });
      aq.reset();
      aq.armDisplayFrame();
      aq.endFrame(performance.now(), { rendered: true, prevRendered: true, cpuMs: 1 });
    });
    // 两次 render 的 pass 序列 / encoder 调用 / createBuffer·createTexture·createBindGroup·createRenderPipeline·
    // createShaderModule / queue.writeBuffer 逐项相等
    expect(probeSig).toBe(baseSig);
    expect(seen).toEqual({
      enabled: false, budgetMs: 'auto', effectiveBudgetMs: 13.3, maxSseScale: 4, minRenderScale: 0.5,
      remember: false, timingSupported: false, rung: 0, sseScale: 1, shadowScale: 1, renderScale: 1, log: [],
    });
    expect(snap).toMatchObject({
      enabled: false, timingSupported: false, rung: 0, rungCount: 13, saturated: false,
      futileResolution: false, state: { sseScale: 1, shadowScale: 1, renderScale: 1 },
      baseShadowSize: 2048, measureWindowRemainingMs: 0, trial: null, log: [],
    });
    expect(h.scene.globe.sseScale).toBe(1);
    expect(h.scene.shadow.mapSize).toBe(2048);
    expect(h.passes.some((p) => isAq(p.label))).toBe(false);
    expect(h.querySets).toHaveLength(0);
    expect(h.buffers.filter((b) => isAq(b.label))).toHaveLength(0);
  });

  it('D1b 关闭状态调参：越界抛 RangeError 且不改状态；合法值不建 GPU 对象、命令流不变；阶梯按新配置重建', async () => {
    const baseSig = await renderTwice(makeHarness({ timestamps: true }), () => {});
    const h = makeHarness({ timestamps: true });
    const aq = h.scene.autoQuality;
    const sig = await renderTwice(h, (rt) => {
      rt.budgetMs = 7;
      rt.maxSseScale = 2;
      rt.minRenderScale = 0.6;
      expect(() => { rt.budgetMs = 0; }).toThrow(RangeError);
      expect(() => { rt.budgetMs = Number.NaN; }).toThrow(RangeError);
      expect(() => { rt.maxSseScale = 1; }).toThrow(RangeError);
      expect(() => { rt.minRenderScale = 1; }).toThrow(RangeError);
      // configure 先全部校验：预算非法时抛错，maxSseScale（哪怕合法）也不写入
      expect(() => rt.configure({ budgetMs: -1, maxSseScale: 4 })).toThrow(RangeError);
    });
    expect(sig).toBe(baseSig);
    expect(aq.budgetMs).toBe(7);
    expect(aq.maxSseScale).toBe(2);
    expect(aq.minRenderScale).toBe(0.6);
    expect(aq.enabled).toBe(false);
    expect(h.querySets).toHaveLength(0);
    expect(h.buffers.filter((b) => isAq(b.label))).toHaveLength(0);
    // 开启后的阶梯 = SSE 段（1.3^k < 2 的 1.3 / 1.69 都入档，再补上限 2.0，连第 0 档共 4 档）
    // + 无阴影段 + 分辨率段（≥ 0.6：0.85 / 0.7 / 0.6）。设计文档 4.1 的「maxSseScale=2 → 1.3、2.0」
    // 例子漏了 1.69，以 buildQualityLadder 的规则为准（tests/core/autoQuality.spec.ts A3 同此）。
    aq.enabled = true;
    const snap = aq.debugSnapshot();
    expect(snap.enabled).toBe(true);
    expect(snap.timingSupported).toBe(true);
    // 每档三个系数都带全（分辨率段沿用当时的 SSE 上限 2 与阴影 1）
    expect(snap.ladder.map((r) => r.sseScale)).toEqual([1, 1.3 ** 1, 1.3 ** 2, 2, 2, 2, 2]);
    expect(snap.ladder.map((r) => r.renderScale)).toEqual([1, 1, 1, 1, 0.85, 0.7, 0.6]);
    expect(snap.rungCount).toBe(7);
  });

  it('D2 开 → 关往返：点名帧编码带 timestampWrites 的两个 compute pass + resolve + copy；关闭后命令流回到基线，恢复时 setMapSize(2048)', async () => {
    const h = makeHarness({ timestamps: true });
    await h.scene.initialize();
    const aq = h.scene.autoQuality;
    h.scene.render(); // 预热：管线首建等一次性动作不进比较
    const m0 = h.mark();
    h.scene.render();
    const baseSig = h.sigOf(m0);
    const baseLabels = h.passes.slice(m0.passes).map((p) => p.label);
    const spy = vi.spyOn(h.scene.shadow, 'setMapSize');

    aq.enabled = true;
    expect(aq.timingSupported).toBe(true);
    expect(h.querySets).toHaveLength(1);
    expect(h.buffers.filter((b) => isAq(b.label)).map((b) => b.label)).toEqual([
      'AutoQuality.FrameTsResolve',
      'AutoQuality.FrameTsStaging0', 'AutoQuality.FrameTsStaging1', 'AutoQuality.FrameTsStaging2', 'AutoQuality.FrameTsStaging3',
    ]);

    let t = performance.now();
    for (let i = 0; i < 3; i++) {
      t += DISPLAY;
      const m = h.mark();
      aq.armDisplayFrame();   // 显示循环点名
      h.scene.render();
      aq.endFrame(t, { rendered: true, prevRendered: i > 0, cpuMs: 2 });
      await h.settle();
      const p = h.passes.slice(m.passes);
      // 括号夹住整帧：帧首 begin（下标 = 槽 × 2）、帧尾 end（下标 + 1），中间的 pass 与基线完全相同
      expect(p[0]).toEqual({ label: 'AutoQuality.TimestampBegin', begin: i * 2 });
      expect(p[p.length - 1]).toEqual({ label: 'AutoQuality.TimestampEnd', end: i * 2 + 1 });
      expect(p.slice(1, -1).map((x) => x.label)).toEqual(baseLabels);
      expect(h.calls.slice(m.calls)).toEqual(['resolveQuerySet', 'copyBufferToBuffer']);
      expect(h.buffers.slice(m.buffers).filter((b) => isAq(b.label))).toHaveLength(0); // 计时器对象只在开启时建一次
    }
    // 没被点名的 render()（等价 SensorCam 的额外渲染）：不编码时间戳
    const m1 = h.mark();
    h.scene.render();
    expect(h.passes.slice(m1.passes).map((x) => x.label)).toEqual(baseLabels);
    expect(h.calls.slice(m1.calls)).toEqual([]);
    expect(spy).not.toHaveBeenCalled(); // 没有决策 → 不碰阴影图

    aq.enabled = false;
    expect(spy.mock.calls.map((c) => c[0])).toEqual([2048]); // 恢复恒执行（阴影关着也回基准）
    expect(h.querySets[0]?.destroy).toHaveBeenCalledTimes(1);
    const m2 = h.mark();
    aq.armDisplayFrame();   // 关闭后点名无效
    h.scene.render();
    expect(h.sigOf(m2)).toBe(baseSig);
    expect(aq.renderScale).toBe(1);
    expect(h.scene.globe.sseScale).toBe(1);
  });

  it('D3 应用一致性：稳定超预算逐档下调 → globe.sseScale / 瓦片源系数 / shadow.mapSize / renderScale 与 ladder[rung] 逐项一致；没变的量不重复下发', async () => {
    const h = makeHarness({ timestamps: true });
    const aq = h.scene.autoQuality;
    // 阴影开 → 阶梯含阴影段（13 档）。本例只走 h.frame（不经 scene.render），桩 device 不会真的画阴影。
    h.scene.shadow.enabled = true;
    const source = { setSseScale: vi.fn() };
    h.scene.registerLodSource(source);
    const setMapSize = vi.spyOn(h.scene.shadow, 'setMapSize');
    const t0 = performance.now();
    aq.enabled = true;
    expect(aq.debugSnapshot().rungCount).toBe(13);

    const { steps } = await runFrames(h, { from: t0, dt: DT, gpuMs: GPU_OVER, maxFrames: 900, until: (a) => a.rung >= 8 });
    expect(aq.rung).toBe(8);
    const snap = aq.debugSnapshot();
    expect(snap.ladder[8]).toEqual({ sseScale: 4, shadowScale: 0.25, renderScale: 1 });
    expect(snap.state).toEqual(snap.ladder[8]);
    // 宿主上三个被控量 = 当前档
    expect(h.scene.globe.sseScale).toBe(4);
    expect(aq.sseScale).toBe(4);
    expect(aq.shadowScale).toBe(0.25);
    expect(h.scene.shadow.mapSize).toBe(512);
    expect(aq.renderScale).toBe(1);
    // 瓦片源只收到「变了」的系数：SSE 段 0→6 每档一次；7、8 档的 SSE 仍是 4 → 不重复下发
    expect(source.setSseScale.mock.calls.map((c) => c[0])).toEqual([1.3, 1.3 ** 2, 1.3 ** 3, 1.3 ** 4, 1.3 ** 5, 4]);
    // 阴影图：首次下发（尚无 prev）恒对齐基准 2048；之后只在 shadowScale 变化的 7 档（0.5 → 1024）、
    // 8 档（0.25 → 512）才调；SSE 段的 shadowScale 没变 → 不调
    expect(setMapSize.mock.calls.map((c) => c[0])).toEqual([2048, 1024, 512]);
    // 决策日志：8 条 down、逐档 +1，成本行 17.3/13.3ms、来源 gpu（时间前缀取自真实时钟，比较时去掉）
    const reasons = snap.log.map((l) => l.replace(/^\d+s /, ''));
    expect(reasons).toEqual([0, 1, 2, 3, 4, 5, 6, 7].map((i) => `down ${i}->${i + 1} cost 17.3/13.3ms gpu`));
    // 逐帧：档位只在这些决策帧变化、每次 +1；相邻决策间隔 ≥ DWELL_MS（决策只能落在出帧时刻）
    const changes = steps.filter((s, i) => i > 0 && s.rung !== steps[i - 1]?.rung);
    expect(changes.map((s) => s.rung)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    for (let i = 1; i < changes.length; i++) {
      expect(changes[i]?.t - (changes[i - 1]?.t ?? 0)).toBeGreaterThanOrEqual(C.DWELL_MS);
    }
    expect(snap.metrics).toMatchObject({ timed: true, source: 'gpu', gpuMs: GPU_OVER, frameMs: DT, budgetMs: BUDGET });
    expect(h.scene.shadow.enabled).toBe(true); // 运行时只调 setMapSize，不碰阴影开关
  });

  it('D4 测量窗与 requestRender：开启后 5 s 窗内逐帧请求、窗外不请求；每次应用决策请求一次并重开 3 s 窗；关闭时恢复再请求一次', async () => {
    const h = makeHarness({ timestamps: true });
    const rr = vi.fn();
    h.scene.setRequestRenderHook(rr);
    const aq = h.scene.autoQuality;
    const t0 = performance.now();
    aq.enabled = true;
    expect(rr).not.toHaveBeenCalled(); // 从第 0 档起步：没有决策可应用，开启本身不请求
    const winEnd = C.WARMUP_MS + C.MEASURE_MS; // 开启时的测量窗 = 5 s
    // ① 远富余（已在第 0 档，无决策）
    const light = await runFrames(h, { from: t0, dt: DT, gpuMs: GPU_IDLE, maxFrames: 340, rr });
    const inWin = light.steps.filter((s) => s.t - t0 <= winEnd - 200);
    const pastWin = light.steps.filter((s) => s.t - t0 >= winEnd + 200);
    expect(inWin.length).toBeGreaterThan(200);
    expect(pastWin.length).toBeGreaterThan(20);
    expect(inWin.every((s) => s.rrDelta === 1 && s.rung === 0)).toBe(true); // 窗内每个 rAF 请求一次
    expect(pastWin.every((s) => s.rrDelta === 0)).toBe(true);               // 窗外不再请求帧
    // ② 窗外切成超预算：样本窗被新样本填满后的那次评估 down 0->1 —— 只有决策帧多请求一次
    const heavy = await runFrames(h, { from: light.t, dt: DT, gpuMs: GPU_OVER, maxFrames: 200, rr, until: (a) => a.rung === 1 });
    const dIdx = heavy.steps.findIndex((s) => s.rung === 1);
    expect(dIdx).toBeGreaterThan(0);
    expect(heavy.steps.slice(0, dIdx).every((s) => s.rrDelta === 0 && s.rung === 0)).toBe(true);
    expect(heavy.steps[dIdx]?.rrDelta).toBe(1);
    const tDec = heavy.steps[dIdx]?.t ?? 0;
    // ③ 决策后换成死区成本（不再调档）：决策时刻起 MEASURE_MS 内逐帧请求，之后归零
    const after = await runFrames(h, { from: heavy.t, dt: DT, gpuMs: GPU_DEAD, maxFrames: 220, rr });
    expect(after.steps.every((s) => s.rung === 1)).toBe(true);
    const inMeasure = after.steps.filter((s) => s.t < tDec + C.MEASURE_MS);
    const pastMeasure = after.steps.filter((s) => s.t >= tDec + C.MEASURE_MS);
    expect(inMeasure.length).toBeGreaterThan(100);
    expect(inMeasure.every((s) => s.rrDelta === 1)).toBe(true);
    expect(pastMeasure.length).toBeGreaterThan(50);
    expect(pastMeasure.every((s) => s.rrDelta === 0)).toBe(true);
    expect(aq.log.map((l) => l.replace(/^\d+s /, ''))).toEqual(['down 0->1 cost 17.3/13.3ms gpu']);
    // ④ 关闭：恢复第 0 档时请求一次；此后 endFrame 首行早退，不再请求
    const n = rr.mock.calls.length;
    aq.enabled = false;
    expect(rr.mock.calls.length).toBe(n + 1);
    expect(h.scene.globe.sseScale).toBe(1);
    await runFrames(h, { from: after.t, dt: DT, gpuMs: GPU_OVER, maxFrames: 5, rr });
    expect(rr.mock.calls.length).toBe(n + 1);
  });

  it('D4b 按需渲染 + 场景静止时关闭自动画质：恢复第 0 档时 requestRender 恰好一次，显示循环据此出一帧；reset() 同样恰好一次', async () => {
    // 真实的按需渲染调度器（Viewer 的 shouldRender 闸门）：场景静止 = 不脏不出帧，运行时只能靠 requestRender 要帧。
    // 画布尺寸由 Viewer 在出帧后的逐帧轮询里恢复，所以「关掉之后还有一帧」是尺寸回到原值的前提。
    const sched = new RenderScheduler();
    const h = makeHarness({ timestamps: true });
    const rr = vi.fn();
    h.scene.setRequestRenderHook(() => { rr(); sched.requestRender(); });
    const aq = h.scene.autoQuality;
    aq.enabled = true;
    // 超预算（GPU 40 ms、帧 40 ms：ratio 3）→ 每次跨 2 档急降；桩场景阴影关（11 档），rung 8 起分辨率降到 0.7
    await runFrames(h, { from: performance.now(), dt: 40, gpuMs: 40, maxFrames: 300, until: (a) => a.renderScale < 1 });
    expect(aq.rung).toBe(8);
    expect(aq.renderScale).toBe(0.7);
    await h.settle(); // 在途的回读 / 队列探针全部落地：此后不再有任何异步动作
    expect(sched.shouldRender(0)).toBe(true);  // 调度器构造时的初始脏
    expect(sched.shouldRender(0)).toBe(false); // 场景静止：显示循环不出帧
    // ① 关闭：三个系数同步恢复，并且恰好请求一帧
    const n = rr.mock.calls.length;
    aq.enabled = false;
    expect(rr.mock.calls.length).toBe(n + 1);
    expect(aq.renderScale).toBe(1);
    expect(h.scene.globe.sseScale).toBe(1);
    expect(sched.shouldRender(1)).toBe(true);  // 要到的这一帧确实会出
    expect(sched.shouldRender(1)).toBe(false); // 静止场景不会没完没了地要帧
    await h.settle();
    expect(rr.mock.calls.length).toBe(n + 1);
    // ② reset()：从记忆档（rung 9，分辨率 0.6）重新开启后重置 → 同样恰好请求一帧并回到第 0 档
    vi.stubGlobal('localStorage', makeStorage({ [C.REMEMBER_KEY]: '{"rung":9,"w":320,"h":240,"dpr":1}' }));
    aq.remember = true;
    aq.enabled = true;
    expect(aq.rung).toBe(9);
    expect(aq.renderScale).toBe(0.6);
    expect(sched.shouldRender(2)).toBe(true);  // 开启时 restore 决策要的那一帧
    expect(sched.shouldRender(2)).toBe(false);
    const n2 = rr.mock.calls.length;
    aq.reset();
    expect(rr.mock.calls.length).toBe(n2 + 1);
    expect(aq.rung).toBe(0);
    expect(aq.renderScale).toBe(1);
    expect(sched.shouldRender(3)).toBe(true);
    expect(sched.shouldRender(3)).toBe(false);
  });

  it('D5 时间线断裂：画布后备缓冲尺寸变化 / 两帧间隔超过 GAP_MS → 样本窗被清（gpuMs / frameMs / queueMs → NaN），空闲间隔不算慢帧', async () => {
    const h = makeHarness({ timestamps: true });
    const aq = h.scene.autoQuality;
    const t0 = performance.now();
    aq.enabled = true;
    // 开启后有 500 ms 样本空白期；60 帧（1080 ms）后最近一次评估的窗口里已有可信 GPU 样本（预热期内不调档）
    const warm = await runFrames(h, { from: t0, dt: DT, gpuMs: GPU_OVER, maxFrames: 60 });
    expect(aq.metrics).toMatchObject({ gpuMs: GPU_OVER, frameMs: DT, timed: true });
    // ① 画布后备缓冲尺寸变了（等价分辨率档 / 窗口 resize）：下一帧先清窗再采样（本帧样本落在空白期，同样丢）
    h.canvas.width = 640;
    let t = warm.t + DT;
    h.frame(aq, t, { gpuMs: GPU_OVER });
    await h.settle();
    expect(aq.metrics).toMatchObject({ gpuMs: NaN, frameMs: NaN, queueMs: NaN, ratio: NaN });
    // 之后重新累积：约 1 s 后指标恢复
    const back = await runFrames(h, { from: t, dt: DT, gpuMs: GPU_OVER, maxFrames: 60 });
    expect(aq.metrics.gpuMs).toBe(GPU_OVER);
    // ② 两帧之间空 2 s（切后台再回来）：下一帧同样清窗；这 2 s 的间隔不会被当成慢帧
    t = back.t + 2000;
    h.frame(aq, t, { gpuMs: GPU_OVER });
    await h.settle();
    expect(aq.metrics).toMatchObject({ gpuMs: NaN, frameMs: NaN });
    const tail = await runFrames(h, { from: t, dt: DT, gpuMs: GPU_OVER, maxFrames: 20 });
    expect(tail.steps.every((s) => s.rung === 0)).toBe(true);
    expect(aq.log).toEqual([]); // 全程没有决策（预热期 + 驻留未满）
  });

  it('D6 时间戳不可用（device 没申请 timestamp-query）：仍可开启；点名后 beginFrameEncode 返回 -1、无多余编码；帧间隔模式照样评估降档', async () => {
    // 日志标签是「绝对 performance.now() 四舍五入到秒」。vitest 里本文件 import 已花了约 1 s，
    // 直接用真实时钟会让标签整体偏移 1 s（起点落在 1.xxx s）——把时钟平移到从 0 起、照常流逝，
    // 断言才与「开启后第几秒」一一对应（afterEach 的 restoreAllMocks 会还原）。
    const realNow = performance.now.bind(performance);
    const clockBase = realNow();
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() - clockBase);
    const h = makeHarness(); // 桩 device 没有 features
    const aq = h.scene.autoQuality;
    aq.enabled = true;
    expect(aq.timingSupported).toBe(false);
    aq.armDisplayFrame();
    expect(aq.beginFrameEncode(h.encoder())).toBe(-1); // 点了名也没有计时器：-1，且点名额被消耗
    expect(aq.beginFrameEncode(h.encoder())).toBe(-1);
    // 帧间隔 40 ms（vsync 量化下的「跟不上」）：帧模式 ratio = 40 / 16.667 = 2.4 → 每次跨 2 档急降，直到末档
    await runFrames(h, { from: performance.now(), dt: 40, maxFrames: 250 });
    const snap = aq.debugSnapshot();
    expect(snap).toMatchObject({ enabled: true, timingSupported: false, rung: 10, rungCount: 11, saturated: true });
    expect(snap.state).toEqual({ sseScale: 4, shadowScale: 1, renderScale: 0.5 }); // 阴影关：11 档，末档分辨率 0.5
    expect(h.scene.globe.sseScale).toBe(4);
    expect(aq.renderScale).toBe(0.5);
    expect(snap.metrics).toMatchObject({ timed: false, source: 'frame', gpuMs: NaN, frameMs: 40, costMs: 40, ratio: 40 / DISPLAY });
    expect(snap.log).toEqual([
      '2s down-hurry 0->2 cost 40.0/16.7ms frame',
      '3s down-hurry 2->4 cost 40.0/16.7ms frame',
      '4s down-hurry 4->6 cost 40.0/16.7ms frame',
      '5s down-hurry 6->8 cost 40.0/16.7ms frame',
      '6s down-hurry 8->10 cost 40.0/16.7ms frame',
    ]);
    // 无多余编码 / 无 GPU 对象：全程没有 AutoQuality 的 pass、resolve / copy、查询集与缓冲
    expect(h.passes.some((p) => isAq(p.label))).toBe(false);
    expect(h.calls).toEqual([]);
    expect(h.querySets).toHaveLength(0);
    expect(h.buffers.filter((b) => isAq(b.label))).toHaveLength(0);
  });

  it('D7 scene.destroy()：查询集 / resolve / staging 缓冲全部 destroy；在途 mapAsync 被拒 → 无未处理拒绝、不告警、不再入账', async () => {
    const h = makeHarness({ timestamps: true, deferMap: true });
    await h.scene.initialize();
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const unhandled: unknown[] = [];
    const onUnhandled = (err: unknown): void => { unhandled.push(err); };
    process.on('unhandledRejection', onUnhandled);
    try {
      const aq = h.scene.autoQuality;
      const m0 = h.mark(); // initialize 的一次性上传不进比较
      aq.enabled = true;
      let t = performance.now();
      for (let i = 0; i < 5; i++) { // 4 个槽各挂起一个 mapAsync（deferMap：映射不落地）；第 5 帧槽仍忙 → 不拷贝
        t += DT;
        h.frame(aq, t, { gpuMs: GPU_OVER });
      }
      await h.settle(); // 让第 1 帧的队列探针落地（否则后续探针不会发起）
      const aqBuffers = h.buffers.filter((b) => isAq(b.label));
      expect(aqBuffers.map((b) => b.label)).toEqual([
        'AutoQuality.FrameTsResolve',
        'AutoQuality.FrameTsStaging0', 'AutoQuality.FrameTsStaging1', 'AutoQuality.FrameTsStaging2', 'AutoQuality.FrameTsStaging3',
      ]);
      expect(h.calls.slice(m0.calls)).toEqual([
        'resolveQuerySet', 'copyBufferToBuffer', 'resolveQuerySet', 'copyBufferToBuffer',
        'resolveQuerySet', 'copyBufferToBuffer', 'resolveQuerySet', 'copyBufferToBuffer',
        'resolveQuerySet', // 第 5 帧：槽 0 仍在映射中 → 只 resolve、不拷贝
      ]);
      expect(aqBuffers.slice(1).map((b) => b.mapAsync.mock.calls.length)).toEqual([1, 1, 1, 1]);
      // 队列探针被拒（未销毁）：告警一次、不吞错
      const aqWarns = (): string[] => warn.mock.calls.map((c) => String(c[0])).filter((m) => m.startsWith('AutoQuality'));
      h.onSubmittedWorkDone.mockImplementationOnce(() => Promise.reject(new Error('queue gone')));
      t += DT;
      h.frame(aq, t, { gpuMs: GPU_OVER });
      await h.settle();
      expect(aqWarns()).toEqual(['AutoQuality: onSubmittedWorkDone 被拒绝，丢弃本次队列样本']);
      // 销毁：计时器全部资源 destroy；随后在途映射落地为拒绝 → 静默处理（无告警、无未处理拒绝、样本不入账）
      h.scene.destroy();
      expect(h.querySets[0]?.destroy).toHaveBeenCalledTimes(1);
      for (const b of aqBuffers) expect(b.destroy).toHaveBeenCalledTimes(1);
      h.rejectMaps(new Error('Destroyed buffer was used'));
      await h.settle();
      expect(unhandled).toEqual([]);
      expect(aqWarns()).toHaveLength(1);
      expect(aq.enabled).toBe(false);
      expect(aq.debugSnapshot().enabled).toBe(false);
      expect(aq.metrics.gpuMs).toBeNaN(); // 回读一个都没到账
    } finally {
      process.off('unhandledRejection', onUnhandled);
    }
  });

  it('D8a 记忆写入：开启 + remember、档位稳定 ≥ 8 s 后写一次 {rung,w,h,dpr}（屏幕指纹 = 画布 CSS 尺寸 × dpr，不含 renderScale）', async () => {
    const h = makeHarness({ timestamps: true });
    const storage = makeStorage();
    vi.stubGlobal('localStorage', storage);
    const aq = h.scene.autoQuality;
    aq.remember = true;
    const t0 = performance.now();
    aq.enabled = true;
    expect(storage.getItem.mock.calls.map((c) => c[0])).toEqual([C.REMEMBER_KEY]); // 开启时读一次
    expect(storage.setItem).not.toHaveBeenCalled();
    const heavy = await runFrames(h, { from: t0, dt: DT, gpuMs: GPU_OVER, maxFrames: 400, until: (a) => a.rung >= 2 });
    expect(aq.rung).toBe(2);
    expect(storage.setItem).not.toHaveBeenCalled(); // 距上次调档不足 8 s：不写
    const tStep = heavy.t;
    const early = await runFrames(h, { from: tStep, dt: DT, gpuMs: GPU_DEAD, maxFrames: 20 });
    expect(storage.setItem).not.toHaveBeenCalled(); // ~360 ms，仍不足 8 s
    const written = await runFrames(h, { from: early.t, dt: DT, gpuMs: GPU_DEAD, maxFrames: 520, until: () => storage.setItem.mock.calls.length > 0 });
    expect(aq.rung).toBe(2); // 死区成本：没有再调档
    expect(written.t - tStep).toBeGreaterThanOrEqual(C.REMEMBER_STABLE_MS);
    expect(written.t - tStep).toBeLessThan(C.REMEMBER_STABLE_MS + DT + 1); // 稳定后第一帧就写
    expect(storage.setItem.mock.calls).toEqual([[C.REMEMBER_KEY, '{"rung":2,"w":320,"h":240,"dpr":1}']]);
    // 稳定后继续出帧：文本与已存相同 → 不再重写
    await runFrames(h, { from: written.t, dt: DT, gpuMs: GPU_DEAD, maxFrames: 30 });
    expect(storage.setItem).toHaveBeenCalledTimes(1);
    expect(aq.log.filter((l) => l.startsWith('remember：'))).toEqual([]); // 存储可用：没有告警日志
  });

  it('D8b 记忆读回：下次开启从记忆档起步（restore）；越界钳到末档；屏幕指纹不符 / 损坏文本 / 空记忆 → 第 0 档', async () => {
    const KEY = C.REMEMBER_KEY;
    const cases = [
      { raw: '{"rung":2,"w":320,"h":240,"dpr":1}', rung: 2, note: '合法记忆' },
      { raw: '{"dpr":1,"h":240,"rung":4,"w":320}', rung: 4, note: '字段顺序无关（按 JSON 解析，不按文本匹配）' },
      { raw: '{"rung":99,"w":320,"h":240,"dpr":1}', rung: 10, note: '越界 → 钳到末档（桩场景阴影关：11 档）' },
      { raw: '{"rung":5,"w":640,"h":480,"dpr":1}', rung: 0, note: '屏幕尺寸不符' },
      { raw: '{"rung":5,"w":320,"h":240,"dpr":2}', rung: 0, note: 'dpr 不符' },
      { raw: '{oops', rung: 0, note: '损坏 JSON' },
      { raw: '{"w":320,"h":240,"dpr":1}', rung: 0, note: '缺 rung' },
      { raw: '{"rung":-1,"w":320,"h":240,"dpr":1}', rung: 0, note: '负档位' },
      { raw: null, rung: 0, note: '空记忆' },
    ] as const;
    for (const c of cases) {
      const h = makeHarness({ timestamps: true });
      vi.stubGlobal('localStorage', makeStorage(c.raw === null ? {} : { [KEY]: c.raw }));
      const aq = h.scene.autoQuality;
      aq.remember = true;
      aq.enabled = true;
      expect(aq.rung, c.note).toBe(c.rung);
      const want = aq.debugSnapshot().ladder[c.rung];
      expect(h.scene.globe.sseScale, c.note).toBe(want?.sseScale); // 下发到宿主的就是记忆档
      expect(aq.renderScale, c.note).toBe(want?.renderScale);
      // 与上一档不同才产出一条 restore 决策；回到第 0 档则没有
      const restore = aq.log.filter((l) => / restore \d+->\d+$/.test(l));
      if (c.rung === 0) {
        expect(restore, c.note).toEqual([]);
      } else {
        expect(restore, c.note).toHaveLength(1);
        expect(restore[0] ?? '', c.note).toMatch(new RegExp(`^\\d+s restore 0->${c.rung}$`));
      }
      vi.unstubAllGlobals(); // 下一轮换一份存储
    }
  });

  it('D8c 存储失败：写失败 → 记一条日志并停用记忆（只报一次、不逐帧重试）；读失败同样停用；环境没有 localStorage 也不抛', async () => {
    // ① 写失败：开启后稳定 8 s 才第一次尝试写 → 抛错 → 记一条，之后不再尝试
    const storage = makeStorage();
    vi.stubGlobal('localStorage', storage);
    const h1 = makeHarness({ timestamps: true });
    const aq1 = h1.scene.autoQuality;
    aq1.remember = true;
    const t0 = performance.now();
    aq1.enabled = true;
    storage.setItem.mockImplementation(() => { throw new Error('QuotaExceededError'); });
    await runFrames(h1, { from: t0, dt: DT, gpuMs: GPU_DEAD, maxFrames: 470 });
    expect(storage.setItem).toHaveBeenCalledTimes(1);
    expect(aq1.log.filter((l) => l.startsWith('remember：'))).toEqual(['remember：写入 localStorage 失败，已停用记忆（QuotaExceededError）']);
    // ② 读失败：下次开启时读存储抛错 → 记一条、停用，从第 0 档起步，不向上抛
    const storage2 = makeStorage({ [C.REMEMBER_KEY]: '{"rung":3,"w":320,"h":240,"dpr":1}' });
    storage2.getItem.mockImplementation(() => { throw new Error('SecurityError'); });
    vi.stubGlobal('localStorage', storage2);
    const h2 = makeHarness({ timestamps: true });
    const aq2 = h2.scene.autoQuality;
    aq2.remember = true;
    expect(() => { aq2.enabled = true; }).not.toThrow();
    expect(aq2.rung).toBe(0);
    expect(h2.scene.globe.sseScale).toBe(1);
    expect(aq2.log).toEqual(['remember：读取 localStorage 失败，已停用记忆（SecurityError）']);
    // ③ 环境没有 localStorage：同样只记一条，不抛。node 25 已自带 Web Storage 全局（访问器属性），
    //    所以先撤掉前面的桩，再把它抹成 undefined 来模拟「没有存储」的环境
    vi.unstubAllGlobals();
    vi.stubGlobal('localStorage', undefined);
    expect(typeof localStorage).toBe('undefined');
    const h3 = makeHarness();
    const aq3 = h3.scene.autoQuality;
    aq3.remember = true;
    expect(() => { aq3.enabled = true; }).not.toThrow();
    await runFrames(h3, { from: performance.now(), dt: DT, gpuMs: GPU_IDLE, maxFrames: 470 });
    expect(aq3.log.filter((l) => l.startsWith('remember：'))).toEqual([
      'remember：读取 localStorage 失败，已停用记忆（当前环境没有 localStorage）',
    ]);
  });

  // ── D9：阴影开关在自动画质运行期间变化 → 按新状态换阶梯（保留下标、重新下发当前档、基准不动）──
  // 本组全程同步推进（runSync / recordMethod 见文末），断言只看阶梯（debugSnapshot）与两处下发记录。

  it('D9a 阴影后开 → 阶梯出现阴影档：阴影关着启动（11 档）后页面才开阴影，下一次 endFrame 就换成 13 档，阴影档以启动时的边长为基准；之后降档照常缩阴影图；开关没再变就不重建', () => {
    const h = makeHarness();
    const aq = h.scene.autoQuality;
    const setMapSize = recordMethod(h.scene.shadow, 'setMapSize');
    const setLadder = recordMethod((aq as unknown as { _controller: object })._controller, 'setLadder');
    let t = performance.now();
    aq.enabled = true;
    t = runSync(h, t, FRAME_STEADY, 5);
    // 阴影关着启动：阶梯 11 档（没有阴影档），运行时不碰阴影图
    let snap = aq.debugSnapshot();
    expect(snap.rungCount).toBe(11);
    expect(snap.ladder.every((r) => r.shadowScale === 1)).toBe(true);
    expect(setLadder).toHaveBeenCalledTimes(1); // 只有 _start 那一次
    expect(setMapSize).not.toHaveBeenCalled();
    // 页面趁阴影关着改了阴影图边长（这期间运行时不管阴影图）：基准仍是启动时的 2048
    h.scene.shadow.mapSize = 1024;
    t = runSync(h, t, FRAME_STEADY, 3);
    expect(setLadder).toHaveBeenCalledTimes(1);
    expect(setMapSize).not.toHaveBeenCalled();
    h.scene.shadow.enabled = true;      // 后开阴影
    t = runSync(h, t, FRAME_STEADY, 1); // 下一次 endFrame 就换阶梯
    snap = aq.debugSnapshot();
    expect(snap.rungCount).toBe(13);
    // 阴影档按启动时的基准 2048 生成（1024 / 512）；若拿开阴影那一刻宿主上的 1024 当基准，只剩 512 一档
    expect(snap.ladder.slice(7, 9)).toEqual([
      { sseScale: 4, shadowScale: 0.5, renderScale: 1 },
      { sseScale: 4, shadowScale: 0.25, renderScale: 1 },
    ]);
    expect(snap.baseShadowSize).toBe(2048);
    expect(setLadder).toHaveBeenCalledTimes(2);
    expect(setMapSize.mock.calls.map((c) => c[0])).toEqual([2048]); // 换阶梯后当前档（第 0 档）下发：基准 × 1
    expect(h.scene.shadow.mapSize).toBe(2048);
    expect(aq.rung).toBe(0);
    // 开关没再变：之后每一帧都不重建
    t = runSync(h, t, FRAME_STEADY, 30);
    expect(setLadder).toHaveBeenCalledTimes(2);
    expect(setMapSize.mock.calls).toHaveLength(1);
    // 阴影档已就位：超预算逐档下调走到阴影段时阴影图跟着缩，下发值 = 基准 2048 × 档位 shadowScale
    t = runSync(h, t, FRAME_HEAVY, 800, (a) => a.rung >= 8);
    expect(aq.rung).toBe(8);
    expect(setMapSize.mock.calls.map((c) => c[0])).toEqual([2048, 1024, 512]);
    expect(h.scene.shadow.mapSize).toBe(512);
    expect(aq.shadowScale).toBe(0.25);
    expect(setLadder).toHaveBeenCalledTimes(2);
    // 运行时日志只在开关真变化时记这一条
    expect(aq.log.filter((l) => l.startsWith('shadow enabled'))).toEqual([
      'shadow enabled false → true: ladder rebuilt (13 rungs)',
    ]);
  });

  it('D9b 阴影关 → 开往返、基准不漂移：停在阴影档（1024）时关阴影 → 阶梯去掉阴影档、阴影图回基准且此后不再碰；再开 → 阶梯恢复阴影档，按原基准 2048 × 当前档 shadowScale 下发（不拿宿主当前的边长当基准）', () => {
    const h = makeHarness();
    const aq = h.scene.autoQuality;
    h.scene.shadow.enabled = true;
    const setMapSize = recordMethod(h.scene.shadow, 'setMapSize');
    const setLadder = recordMethod((aq as unknown as { _controller: object })._controller, 'setLadder');
    let t = performance.now();
    aq.enabled = true;
    expect(aq.debugSnapshot().rungCount).toBe(13);
    // 超预算逐档下调到阴影段第一档：阴影图 2048 → 1024
    t = runSync(h, t, FRAME_HEAVY, 800, (a) => a.rung >= 7);
    expect(aq.rung).toBe(7);
    expect(setMapSize.mock.calls.map((c) => c[0])).toEqual([2048, 1024]);
    expect(h.scene.shadow.mapSize).toBe(1024);
    const ladderCalls = setLadder.mock.calls.length; // 到此只有 _start 那一次
    expect(ladderCalls).toBe(1);
    // 关阴影：下一次 endFrame 换成没有阴影档的阶梯（13 → 11 档），下标保留——第 7 档变成分辨率段首档
    h.scene.shadow.enabled = false;
    t = runSync(h, t, FRAME_STEADY, 1);
    let snap = aq.debugSnapshot();
    expect(snap.rungCount).toBe(11);
    expect(snap.ladder.every((r) => r.shadowScale === 1)).toBe(true);
    expect(snap.state).toEqual({ sseScale: 4, shadowScale: 1, renderScale: 0.85 });
    expect(aq.rung).toBe(7);
    expect(aq.renderScale).toBe(0.85);
    expect(setLadder.mock.calls.length).toBe(ladderCalls + 1);
    // 当前档的 shadowScale 0.5 → 1 是「恢复」：按 _applyRung 既有语义恒执行（阴影关着也回基准 2048）
    expect(setMapSize.mock.calls.map((c) => c[0])).toEqual([2048, 1024, 2048]);
    expect(h.scene.shadow.mapSize).toBe(2048);
    // 阴影关着：阶梯里没有阴影档 → 之后既不再碰阴影图，也不再重建
    t = runSync(h, t, FRAME_STEADY, 20);
    expect(setMapSize.mock.calls).toHaveLength(3);
    expect(setLadder.mock.calls.length).toBe(ladderCalls + 1);
    // 页面趁阴影关着改了边长（这期间运行时不管阴影图）：不能被当成基准
    h.scene.shadow.mapSize = 4096;
    t = runSync(h, t, FRAME_STEADY, 5);
    expect(setMapSize.mock.calls).toHaveLength(3);
    // 再开阴影：阶梯恢复阴影档；下标保留，第 7 档的 shadowScale = 0.5 → 原基准 2048 × 0.5 = 1024
    // （若拿宿主当前的 4096 当基准会下发 2048）
    h.scene.shadow.enabled = true;
    t = runSync(h, t, FRAME_STEADY, 1);
    snap = aq.debugSnapshot();
    expect(snap.rungCount).toBe(13);
    expect(snap.ladder[7]).toEqual({ sseScale: 4, shadowScale: 0.5, renderScale: 1 });
    expect(snap.state).toEqual(snap.ladder[7]);
    expect(snap.baseShadowSize).toBe(2048);
    expect(aq.shadowScale).toBe(0.5);
    expect(aq.renderScale).toBe(1);
    expect(setLadder.mock.calls.length).toBe(ladderCalls + 2);
    expect(setMapSize.mock.calls.map((c) => c[0])).toEqual([2048, 1024, 2048, 1024]);
    expect(h.scene.shadow.mapSize).toBe(1024);
    t = runSync(h, t, FRAME_STEADY, 20);
    expect(setLadder.mock.calls.length).toBe(ladderCalls + 2);
    expect(setMapSize.mock.calls).toHaveLength(4);
    // 两次真变化各记一条运行时日志
    expect(aq.log.filter((l) => l.startsWith('shadow enabled'))).toEqual([
      'shadow enabled true → false: ladder rebuilt (11 rungs)',
      'shadow enabled false → true: ladder rebuilt (13 rungs)',
    ]);
  });

  it('D9c 没变不重建：阴影开关不变（关 / 开各一轮）时连续多帧 endFrame，setLadder / setMapSize / requestRender 计数与日志都不变（测量窗外不请求帧）', () => {
    for (const shadowOn of [false, true]) {
      const h = makeHarness();
      const rr = vi.fn();
      h.scene.setRequestRenderHook(rr);
      const aq = h.scene.autoQuality;
      h.scene.shadow.enabled = shadowOn;
      const setMapSize = recordMethod(h.scene.shadow, 'setMapSize');
      const setLadder = recordMethod((aq as unknown as { _controller: object })._controller, 'setLadder');
      let t = performance.now();
      aq.enabled = true;
      expect(aq.debugSnapshot().rungCount, `shadow=${shadowOn}`).toBe(shadowOn ? 13 : 11);
      // 6.12 s：走出开启时的测量窗（5 s；窗内本就逐帧请求帧，不能拿来判「有没有重建」）
      t = runSync(h, t, FRAME_STEADY, 360);
      const counts = (): Record<string, number> => ({
        setLadder: setLadder.mock.calls.length,
        setMapSize: setMapSize.mock.calls.length,
        requestRender: rr.mock.calls.length,
        log: aq.log.length,
      });
      const before = counts();
      expect(before.setLadder, `shadow=${shadowOn}`).toBe(1);
      expect(before.setMapSize, `shadow=${shadowOn}`).toBe(0);
      expect(before.requestRender, `shadow=${shadowOn}`).toBeGreaterThan(0); // 钩子是通的
      t = runSync(h, t, FRAME_STEADY, 60); // 再推约 1 s：开关没变
      expect(counts(), `shadow=${shadowOn}`).toEqual(before);
      expect(aq.rung, `shadow=${shadowOn}`).toBe(0);
      // 样本窗没被清（换阶梯等同一次时间线断裂，会清窗）：没有多余的重建
      expect(Number.isFinite(aq.metrics.frameMs), `shadow=${shadowOn}`).toBe(true);
      // 日志行只在开关真变化时记（运行时日志是 16 条的环形缓冲，上面的「长度不变」查不出逐帧记，单看内容）
      expect(aq.log.filter((l) => l.startsWith('shadow enabled')), `shadow=${shadowOn}`).toEqual([]);
    }
  });

  it('D9d 关 → 开自动画质：重新 _start() 时按当时的阴影开关建阶梯（开关记的就是新值）；关闭期间开关怎么变都不重建、不记日志', () => {
    // ① 开着阴影启动（13 档）→ 关自动画质 → 关阴影 → 再开：直接按「阴影关」起步（11 档）
    const h = makeHarness();
    const aq = h.scene.autoQuality;
    h.scene.shadow.enabled = true;
    const setMapSize = recordMethod(h.scene.shadow, 'setMapSize');
    const setLadder = recordMethod((aq as unknown as { _controller: object })._controller, 'setLadder');
    let t = performance.now();
    aq.enabled = true;
    expect(aq.debugSnapshot().rungCount).toBe(13);
    expect(setLadder).toHaveBeenCalledTimes(1);
    aq.enabled = false;
    expect(setMapSize.mock.calls.map((c) => c[0])).toEqual([2048]); // 关闭恢复恒回基准（同 D2）
    h.scene.shadow.enabled = false;
    t = runSync(h, t, FRAME_STEADY, 5); // 关着：endFrame 首行早退
    expect(setLadder).toHaveBeenCalledTimes(1);
    expect(aq.debugSnapshot().rungCount).toBe(13); // 关闭期间阶梯不更新，下次 _start 才重建
    aq.enabled = true;
    let snap = aq.debugSnapshot();
    expect(snap.rungCount).toBe(11);
    expect(snap.ladder.every((r) => r.shadowScale === 1)).toBe(true);
    expect(setLadder).toHaveBeenCalledTimes(2);
    t = runSync(h, t, FRAME_STEADY, 10);
    expect(setLadder).toHaveBeenCalledTimes(2); // _start 记的就是「关」：开关没变，不重建
    expect(aq.log.filter((l) => l.startsWith('shadow enabled'))).toEqual([]); // 关闭期间那次变化不记
    h.scene.shadow.enabled = true;
    t = runSync(h, t, FRAME_STEADY, 1);
    snap = aq.debugSnapshot();
    expect(snap.rungCount).toBe(13);
    expect(setLadder).toHaveBeenCalledTimes(3);
    // 第二次 setMapSize = 换阶梯后当前档（第 0 档）下发：基准 2048 × 1
    expect(setMapSize.mock.calls.map((c) => c[0])).toEqual([2048, 2048]);
    expect(aq.log.filter((l) => l.startsWith('shadow enabled'))).toEqual([
      'shadow enabled false → true: ladder rebuilt (13 rungs)',
    ]);
    // ② 反过来：关着阴影启动（11 档）→ 关自动画质 → 开阴影 → 再开：直接按「阴影开」起步（13 档）
    const h2 = makeHarness();
    const aq2 = h2.scene.autoQuality;
    const setLadder2 = recordMethod((aq2 as unknown as { _controller: object })._controller, 'setLadder');
    aq2.enabled = true;
    expect(aq2.debugSnapshot().rungCount).toBe(11);
    aq2.enabled = false;
    h2.scene.shadow.enabled = true;
    let t2 = performance.now();
    t2 = runSync(h2, t2, FRAME_STEADY, 5); // 关着：endFrame 首行早退
    expect(setLadder2).toHaveBeenCalledTimes(1);
    aq2.enabled = true;
    expect(aq2.debugSnapshot().rungCount).toBe(13);
    expect(setLadder2).toHaveBeenCalledTimes(2);
    t2 = runSync(h2, t2, FRAME_STEADY, 10);
    expect(setLadder2).toHaveBeenCalledTimes(2); // _start 记的就是「开」：开关没变，不重建
    expect(aq2.log.filter((l) => l.startsWith('shadow enabled'))).toEqual([]);
  });

  it('D9e setter 抢在下一帧之前：页面开阴影后立刻改 maxSseScale——setter 已按新开关换过阶梯，下一帧不重复重建、不记日志', () => {
    const h = makeHarness();
    const aq = h.scene.autoQuality;
    const setLadder = recordMethod((aq as unknown as { _controller: object })._controller, 'setLadder');
    let t = performance.now();
    aq.enabled = true;
    expect(aq.debugSnapshot().rungCount).toBe(11);
    h.scene.shadow.enabled = true;
    aq.maxSseScale = 2; // 同一段同步代码里紧跟开关：setter 按宿主当前（已开）的开关建阶梯
    const snap = aq.debugSnapshot();
    expect(snap.rungCount).toBe(10); // SSE 段 4 档（1 / 1.3 / 1.69 / 2）+ 阴影段 2 档 + 分辨率段 4 档
    expect(snap.ladder.slice(4, 6).map((r) => r.shadowScale)).toEqual([0.5, 0.25]);
    expect(setLadder).toHaveBeenCalledTimes(2);
    t = runSync(h, t, FRAME_STEADY, 5);
    expect(setLadder).toHaveBeenCalledTimes(2); // 开关与已装的阶梯一致：下一帧不再重建
    expect(aq.log.filter((l) => l.startsWith('shadow enabled'))).toEqual([]);
  });
});

// D4b 用：真实的按需渲染调度器。import 写在文末同样合法（ESM 会把它提升到模块顶部）；
// 按「只追加、不动文件头」的约定放这里（tests/core/autoQuality.spec.ts 的 M 组同此）。
import { RenderScheduler } from '../../src/core/RenderScheduler';

// ── D3 起共用：合成时钟下的逐帧推进 ───────────────────────────────────────────
// 开启那一刻记 t0 = performance.now()，之后每帧 t += dt（控制器的时间全部由调用方传入）。运行时内部只有
// _start / _stop / reset 自己取 performance.now()，与 t0 相差亚毫秒级；上面的断言只依赖「驻留 / 样本空白期 /
// 测量窗」这类以整帧计的节拍，不依赖具体落在哪一帧。
// 成本取值（预算 13.3）：GPU_OVER = 1.3 × 预算 → ratio 1.3，每次只降一档（down）；GPU_DEAD = 死区正中；
// GPU_IDLE = 远富余。帧间隔 DT = 18 ms > GPU_OVER → 计时可信（gpu ≤ frame × 1.2 + 2）且不判 behind
// （18 < 16.667 × 1.2）。
const DT = 18;
const GPU_OVER = 17.29;
const GPU_DEAD = 13.3;
const GPU_IDLE = 1;

interface RunOpts {
  /** 首帧之前的合成时刻（首帧 = from + dt）。 */
  from: number;
  dt: number;
  /** 下一帧的时间戳回读值（ms）；不传 = 该帧没有 GPU 样本。 */
  gpuMs?: number;
  maxFrames: number;
  /** 每帧 endFrame + settle 之后检查，命中即停。 */
  until?: (aq: Scene['autoQuality']) => boolean;
  /** setRequestRenderHook 挂的间谍：逐帧记它的调用增量。 */
  rr?: ReturnType<typeof vi.fn>;
}
interface Step { t: number; rung: number; rrDelta: number }

async function runFrames(h: Harness, o: RunOpts): Promise<{ t: number; steps: Step[] }> {
  const aq = h.scene.autoQuality;
  let t = o.from;
  const steps: Step[] = [];
  for (let i = 0; i < o.maxFrames; i++) {
    t += o.dt;
    const rrBefore = o.rr ? o.rr.mock.calls.length : 0;
    h.frame(aq, t, o.gpuMs === undefined ? {} : { gpuMs: o.gpuMs });
    await h.settle(); // 时间戳回读 / 队列探针落地
    steps.push({ t, rung: aq.rung, rrDelta: o.rr ? o.rr.mock.calls.length - rrBefore : 0 });
    if (o.until?.(aq)) break;
  }
  return { t, steps };
}

/** 内存版 localStorage（换成可逐调用记录、可按需抛错的桩）：getItem / setItem / removeItem 都是 vi.fn。 */
function makeStorage(initial: Record<string, string> = {}) {
  const store = new Map<string, string>(Object.entries(initial));
  const getItem = vi.fn((k: string): string | null => (store.has(k) ? (store.get(k) ?? null) : null));
  const setItem = vi.fn((k: string, v: string): void => { store.set(k, String(v)); });
  const removeItem = vi.fn((k: string): void => { store.delete(k); });
  return { store, getItem, setItem, removeItem };
}

// ── D9 起共用：阴影开关在运行期间变化 → 换阶梯 ────────────────────────────────
// D9 不需要 GPU 样本：用 makeHarness() 的缺省桩（device 不带 timestamp-query），控制器走帧间隔模式，
// 没有时间戳回读要等，整段同步推进（runFrames 每帧的 settle 在这里无事可做）。帧间隔取文件头的
// FRAME_STEADY / FRAME_HEAVY（数值依据写在那里）。

/** D9 用：合成时钟下同步推进 frames 帧（首帧 = from + dt），命中 until 提前停；返回最后一帧的时刻。 */
function runSync(
  h: Harness, from: number, dt: number, frames: number, until?: (aq: Scene['autoQuality']) => boolean,
): number {
  const aq = h.scene.autoQuality;
  let t = from;
  for (let i = 0; i < frames; i++) {
    t += dt;
    h.frame(aq, t);
    if (until?.(aq)) break;
  }
  return t;
}

/**
 * D9 用：记录型桩——把 obj[name] 换成「vi.fn 包一层、照常调原实现」的替身（宿主 / 控制器的状态才会
 * 真的变），观察方式同 D3 的 vi.spyOn：`stub.mock.calls.map((c) => c[0])`。
 */
function recordMethod(obj: object, name: string): ReturnType<typeof vi.fn> {
  const target = obj as Record<string, (...args: unknown[]) => void>;
  const orig = target[name].bind(obj);
  const stub = vi.fn((...args: unknown[]) => { orig(...args); });
  target[name] = stub;
  return stub;
}

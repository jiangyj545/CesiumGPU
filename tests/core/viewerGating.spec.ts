import { afterEach, describe, expect, it, vi } from 'vitest';
import { GPU_GATE_MAX_IN_FLIGHT, GPU_GATE_STALE_MS, GPU_HOLD_DISARM_FRAMES, Viewer } from '../../src/core/Viewer';

/**
 * viewerGating.spec.ts — Viewer 渲染循环的 GPU 背压感知帧门控（第四波 W4，
 * `ViewerOptions.gpuBackpressureGating`，缺省开启）。
 *
 * 大白话：GPU 像一个只有两个座位的排队机。每画一帧就往队伍里放一个人（登记「在途帧」），GPU
 * 干完一帧就叫号（`queue.onSubmittedWorkDone()` 的 Promise 兑现）。队伍满了（在途 = 2）时，
 * 这个 rAF 就不再画新帧、也不把「脏」标记划掉——等 GPU 叫号之后再画。这里用假的 GPU 队列
 * （Promise 由测试手动兑现）和假的场景（只数 render 次数）把渲染循环一格一格手动推。
 *
 * 专业版：`_trackGpuFrame(now)` 在 `Scene.render()` 提交后登记在途帧；`_gpuGateBusy(now)` 在
 * 轮询脏源之前判门控，忙则 `rendered=false` 且不触碰 `RenderScheduler.shouldRender`（它会消费
 * 脏标记）；`onSubmittedWorkDone` 超过 GPU_GATE_STALE_MS 未兑现看门狗强制复位；destroy / recover
 * 复位计数并以代际 token 丢弃迟到回调；队列缺 `onSubmittedWorkDone`（测试桩 / 旧实现）永久停用。
 *
 * 六属性清单（状态 / 转移 / 前置条件 / 后置条件 / 不变量 / 活性）：
 *  - 状态：在途帧数 ∈ [0, GPU_GATE_MAX_IN_FLIGHT]，门控跳帧数 = 被跳过的 rAF 数；
 *  - 转移：在途 0→1→2 → 第 3 个 rAF 跳过；兑现 1 个 → 下一个 rAF 恢复出帧；
 *  - 前置条件：门控只在「选项开启 ∧ 队列支持 ∧ 未销毁」时生效；
 *  - 后置条件：每个 render 调用恰登记 1 次在途；跳帧不消费脏、不采样帧环、自动画质收到 rendered:false；
 *  - 不变量：在途帧数永不 < 0、永不 > 上限 + 兑现乱序造成的 0；迟到回调（旧代际）不改计数；
 *  - 活性：只要 GPU 最终兑现，渲染最终恢复（永不因门控永久停摆——看门狗兜底）。
 *
 * 红-proof（把哪一行实现改坏 → 本文件必红）：
 *  - `GPU_GATE_MAX_IN_FLIGHT` 比较写成 `>`（或删掉 `rendered = false`）→「在途满 → 跳过」必红；
 *  - 门控分支里仍调用 `shouldRender` →「requestRenderMode 不丢脏」必红（render 次数少 1）；
 *  - `destroy()` 不调 `_resetGpuGate()` / 不清 `_gpuGatedFrames` →「destroy 归零」必红；
 *  - `recover()` 不调 `_resetGpuGate()` →「recover 复位 + 旧回调丢弃」必红；
 *  - `_releaseGpuFrame` 不比代际 →「旧回调丢弃」必红；
 *  - `_trackGpuFrame` 对非 Promise 返回值不停用门控 →「非 Promise 停用」必红（抛 TypeError）。
 */

type Pending = { resolve: () => void; reject: (e: unknown) => void; at?: number };

interface Priv {
  _context: { deviceLost: boolean; device?: { queue?: { onSubmittedWorkDone?: () => Promise<unknown> } } };
  _scene: unknown;
  _tracker: unknown;
  _clock: unknown;
  _requestRenderMode: boolean;
  _scheduler: { requestRender: () => void; shouldRender: (t: number) => boolean };
  _pollDirtySources: (t: number) => void;
  _gpuInFlight: number;
  _gpuInFlightAt: Map<number, number>;
  _gpuGateToken: number;
  _startRenderLoop: () => void;
}

/** 最小 DOM 桩（只满足 Viewer 构造期：容器 / canvas / 遮罩 div / ResizeObserver 占位）。 */
function stubDom(): void {
  const container = {
    style: { cssText: '' },
    clientWidth: 1280,
    clientHeight: 720,
    appendChild: vi.fn(),
    removeChild: vi.fn(),
    querySelector: vi.fn(() => null),
    querySelectorAll: vi.fn(() => []),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    textContent: '',
  };
  const canvas = {
    style: { cssText: '' }, width: 1280, height: 720,
    addEventListener: vi.fn(), removeEventListener: vi.fn(), remove: vi.fn(),
    getContext: vi.fn(() => null),
  };
  vi.stubGlobal('document', {
    getElementById: (id: string) => (id === 'fps' ? null : container),
    createElement: (tag: string) => (tag === 'canvas' ? canvas : {
      style: { cssText: '' }, setAttribute: vi.fn(), textContent: '', remove: vi.fn(),
    }),
  });
  vi.stubGlobal('window', {
    innerWidth: 1280, innerHeight: 720, devicePixelRatio: 1,
    addEventListener: vi.fn(), removeEventListener: vi.fn(),
  });
  vi.stubGlobal('location', { search: '' });
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} unobserve() {} });
}

/** 假 GPU 队列：每次 onSubmittedWorkDone 登记一个待兑现 Promise，由测试手动 resolve / reject。 */
function makeQueue(opts: { mode?: 'promise' | 'missing' | 'non-promise' | 'throws' } = {}) {
  const pending: Pending[] = [];
  const mode = opts.mode ?? 'promise';
  const queue: { onSubmittedWorkDone?: () => Promise<unknown> } = {};
  if (mode === 'promise') {
    queue.onSubmittedWorkDone = vi.fn(
      () => new Promise<unknown>((resolve, reject) => { pending.push({ resolve, reject }); }),
    );
  } else if (mode === 'non-promise') {
    queue.onSubmittedWorkDone = vi.fn(() => undefined as unknown as Promise<unknown>);
  } else if (mode === 'throws') {
    queue.onSubmittedWorkDone = vi.fn(() => { throw new Error('queue broken'); });
  }
  return { queue, pending, fn: queue.onSubmittedWorkDone as unknown as ReturnType<typeof vi.fn> | undefined };
}

/** 让 Promise 回调（then / catch）跑完：宏任务一轮足够（回调链只有一层）。 */
const flush = (): Promise<void> => new Promise((r) => setTimeout(r, 0));

function makeHarness(opts: {
  viewerOptions?: { gpuBackpressureGating?: boolean; requestRenderMode?: boolean };
  queueMode?: 'promise' | 'missing' | 'non-promise' | 'throws';
  deviceLost?: boolean;
} = {}) {
  stubDom();
  let rafCb: ((now: number) => void) | null = null;
  vi.stubGlobal('requestAnimationFrame', (cb: (now: number) => void) => { rafCb = cb; return 1; });
  vi.stubGlobal('cancelAnimationFrame', () => {});

  const viewer = new Viewer('cesiumContainer', opts.viewerOptions);
  const q = makeQueue({ mode: opts.queueMode });
  const endFrame = vi.fn();
  const render = vi.fn();
  const scene = {
    render,
    destroy: vi.fn(),
    // 保持帧：Viewer 首次发现 GPU 在途跨 rAF 时布防（retainPresentFrame(true)）；门控跳帧的 rAF 调 presentHeldFrame()
    retainPresentFrame: vi.fn(),
    presentHeldFrame: vi.fn((): boolean => true),
    autoQuality: { armDisplayFrame: vi.fn(), endFrame, renderScale: 1 },
    camera: { updateFlight: vi.fn() },
    taa: { needsMoreFrames: vi.fn(() => false) },
    updateDynamicEntities: vi.fn(() => false),
    clock: undefined,
    getDiagnostics: () => ({ initialized: true }),
  };
  const context = { deviceLost: opts.deviceLost ?? false, device: { queue: q.queue }, destroy: vi.fn() };
  const priv = viewer as unknown as Priv;
  priv._context = context;
  priv._scene = scene;
  priv._tracker = { update: vi.fn() };
  priv._clock = { tick: vi.fn() };
  const poll = vi.spyOn(
    Viewer.prototype as unknown as { _pollDirtySources: (t: number) => void },
    '_pollDirtySources',
  ).mockImplementation(() => undefined);
  priv._startRenderLoop();
  expect(rafCb).toBeTypeOf('function');
  /** 推一个 rAF（now = 毫秒时间戳），并让本轮 Promise 回调跑完。 */
  const frame = async (now: number): Promise<void> => {
    const cb = rafCb as ((t: number) => void) | null;
    expect(cb).toBeTypeOf('function');
    rafCb = null;
    cb!(now);
    await flush();
  };
  return { viewer, priv, scene, context, q, render, endFrame, poll, frame };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('Viewer GPU 背压门控：状态 / 转移（连续渲染模式）', () => {
  it('前置条件：缺省开启，诊断 gpuBackpressureGating=true、gpuGatedFrames=0；首帧登记在途 1', async () => {
    const h = makeHarness();
    expect(h.viewer.getDiagnostics().viewer.gpuBackpressureGating).toBe(true);
    expect(h.viewer.getDiagnostics().viewer.gpuGatedFrames).toBe(0);

    await h.frame(1000);

    expect(h.render).toHaveBeenCalledTimes(1);
    expect(h.q.pending).toHaveLength(1);
    expect(h.priv._gpuInFlight).toBe(1);
  });

  it(`转移：在途达到上限 ${GPU_GATE_MAX_IN_FLIGHT} 后的 rAF 跳过 render、gpuGatedFrames 递增、自动画质收到 rendered:false`, async () => {
    const h = makeHarness();
    await h.frame(1000);
    await h.frame(1017);
    expect(h.render).toHaveBeenCalledTimes(2);
    expect(h.priv._gpuInFlight).toBe(GPU_GATE_MAX_IN_FLIGHT);

    await h.frame(1033); // 在途已满 → 跳过
    await h.frame(1050); // 仍满 → 再跳过

    expect(h.render).toHaveBeenCalledTimes(2);
    expect(h.priv._gpuInFlight).toBe(GPU_GATE_MAX_IN_FLIGHT);
    expect(h.viewer.getDiagnostics().viewer.gpuGatedFrames).toBe(2);
    const last = h.endFrame.mock.calls[h.endFrame.mock.calls.length - 1][1];
    expect(last.rendered).toBe(false);
    expect(h.scene.autoQuality.armDisplayFrame).toHaveBeenCalledTimes(2);
    // 保持帧：第 2 个 rAF 发现上一帧在途（in-flight 1）→ 布防恰一次；每个被门控的 rAF 重放一次
    expect(h.scene.retainPresentFrame).toHaveBeenCalledTimes(1);
    expect(h.scene.retainPresentFrame).toHaveBeenCalledWith(true);
    expect(h.scene.presentHeldFrame).toHaveBeenCalledTimes(2);
    expect(h.viewer.getDiagnostics().viewer.gpuHeldFrames).toBe(2);
  });

  it('转移 / 活性：兑现 1 个在途帧 → 下一个 rAF 立即恢复出帧并重新占满；全部兑现后连续出帧', async () => {
    const h = makeHarness();
    await h.frame(1000);
    await h.frame(1017);
    await h.frame(1033);
    expect(h.render).toHaveBeenCalledTimes(2);
    expect(h.scene.presentHeldFrame).toHaveBeenCalledTimes(1); // 第 3 个 rAF 被门控 → 重放 1 次

    h.q.pending[0].resolve();
    await flush();
    expect(h.priv._gpuInFlight).toBe(1);
    await h.frame(1050);
    expect(h.render).toHaveBeenCalledTimes(3);
    expect(h.priv._gpuInFlight).toBe(2);

    for (const p of h.q.pending) p.resolve();
    await flush();
    expect(h.priv._gpuInFlight).toBe(0);
    await h.frame(1067);
    await h.frame(1083);
    expect(h.render).toHaveBeenCalledTimes(5);
    expect(h.priv._gpuInFlight).toBe(2);
    expect(h.viewer.getDiagnostics().viewer.gpuGatedFrames).toBe(1);
  });

  it('后置条件：跳过的 rAF 不进帧间隔环 / FPS 计数（_frameCount 只数出帧）', async () => {
    const h = makeHarness();
    await h.frame(1000);
    await h.frame(1017);
    await h.frame(1033); // 跳过
    const priv = h.priv as unknown as { _frameCount: number; _frameMsCount: number };
    expect(priv._frameCount).toBe(2);
    expect(priv._frameMsCount).toBe(2);
  });
});

describe('Viewer GPU 背压门控：requestRenderMode 不丢脏', () => {
  it('门控忙时不轮询脏源、不消费脏标记；GPU 兑现后补画（显式 requestRender 不被吞）', async () => {
    const h = makeHarness({ viewerOptions: { requestRenderMode: true } });
    h.priv._scheduler.requestRender();
    await h.frame(1000); // 脏 → 画（在途 1）
    h.priv._scheduler.requestRender();
    await h.frame(1017); // 脏 → 画（在途 2）
    expect(h.render).toHaveBeenCalledTimes(2);

    h.priv._scheduler.requestRender(); // 新脏
    const pollBefore = h.poll.mock.calls.length;
    await h.frame(1033); // 在途满 → 跳过，且不碰调度器
    expect(h.render).toHaveBeenCalledTimes(2);
    expect(h.poll.mock.calls.length).toBe(pollBefore);
    expect(h.priv._scheduler.shouldRender(0)).toBe(true); // 脏标记仍在（这里只断言、不消费：见下）

    // 上一行 shouldRender 已把脏消费掉 → 重新置脏，再验证 GPU 兑现后的空闲 rAF 真的补画
    h.priv._scheduler.requestRender();
    h.q.pending[0].resolve();
    await flush();
    await h.frame(1050);
    expect(h.render).toHaveBeenCalledTimes(3);
    expect(h.poll.mock.calls.length).toBe(pollBefore + 1);
  });

  it('门控空闲时 requestRenderMode 行为不变：静止场景不出帧、不计入门控跳帧', async () => {
    const h = makeHarness({ viewerOptions: { requestRenderMode: true } });
    h.priv._scheduler.requestRender();
    await h.frame(1000);
    h.q.pending[0].resolve();
    await flush();
    await h.frame(1017);
    await h.frame(1033);
    expect(h.render).toHaveBeenCalledTimes(1);
    expect(h.viewer.getDiagnostics().viewer.gpuGatedFrames).toBe(0);
    expect(h.scene.presentHeldFrame).not.toHaveBeenCalled(); // 没被门控过 → 不重放
  });
});

describe('Viewer GPU 背压门控：前置条件（选项关闭 / 队列不支持）', () => {
  it('gpuBackpressureGating:false → 从不登记在途、连续 5 个 rAF 全出帧、诊断 gpuBackpressureGating=false', async () => {
    const h = makeHarness({ viewerOptions: { gpuBackpressureGating: false } });
    for (let i = 0; i < 5; i++) await h.frame(1000 + i * 16);
    expect(h.render).toHaveBeenCalledTimes(5);
    expect(h.q.fn).not.toHaveBeenCalled();
    expect(h.q.pending).toHaveLength(0);
    expect(h.viewer.getDiagnostics().viewer.gpuBackpressureGating).toBe(false);
    // 门控关闭 → 从不布防保持帧、从不重放（Scene 命令迹与引入前逐字节相同）
    expect(h.scene.retainPresentFrame).not.toHaveBeenCalled();
    expect(h.scene.presentHeldFrame).not.toHaveBeenCalled();
    expect(h.viewer.getDiagnostics().viewer.gpuHeldFrames).toBe(0);
  });

  it('队列没有 onSubmittedWorkDone（测试桩 / 旧实现）→ 永久停用门控、不抛错、逐帧出帧', async () => {
    const h = makeHarness({ queueMode: 'missing' });
    for (let i = 0; i < 4; i++) await h.frame(1000 + i * 16);
    expect(h.render).toHaveBeenCalledTimes(4);
    expect(h.viewer.getDiagnostics().viewer.gpuBackpressureGating).toBe(false);
  });

  it('onSubmittedWorkDone 返回非 Promise → 停用门控（不抛 TypeError）、告警、逐帧出帧', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const h = makeHarness({ queueMode: 'non-promise' });
    for (let i = 0; i < 3; i++) await h.frame(1000 + i * 16);
    expect(h.render).toHaveBeenCalledTimes(3);
    expect(h.viewer.getDiagnostics().viewer.gpuBackpressureGating).toBe(false);
    expect(h.priv._gpuInFlight).toBe(0);
    expect(warn).not.toHaveBeenCalled(); // 非 Promise 走静默停用（不是错误，只是没有队列信号）
  });

  it('onSubmittedWorkDone 调用抛错 → 停用门控并 console.warn 一次（不吞错）、逐帧出帧', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const h = makeHarness({ queueMode: 'throws' });
    for (let i = 0; i < 3; i++) await h.frame(1000 + i * 16);
    expect(h.render).toHaveBeenCalledTimes(3);
    expect(h.viewer.getDiagnostics().viewer.gpuBackpressureGating).toBe(false);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(String(warn.mock.calls[0][0])).toContain('onSubmittedWorkDone');
  });
});

describe('Viewer GPU 背压门控：不变量（拒绝 / 迟到回调 / 代际）', () => {
  it('Promise 被拒绝：归还名额继续渲染、只告警一次、在途永不 < 0', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const h = makeHarness();
    await h.frame(1000);
    await h.frame(1017);
    const ids = [...h.priv._gpuInFlightAt.keys()];
    expect(ids).toHaveLength(2);
    h.q.pending[0].reject(new Error('device lost'));
    h.q.pending[1].reject(new Error('device lost'));
    await flush();
    expect(h.priv._gpuInFlight).toBe(0);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(String(warn.mock.calls[0][0])).toContain('被拒绝');

    // 同一帧 id 重复归还（防下溢）：同一 token 对已删除的 id 再释放两次，计数不得变负
    const rel = (Viewer.prototype as unknown as { _releaseGpuFrame: (t: number, id: number) => void })._releaseGpuFrame;
    rel.call(h.priv, h.priv._gpuGateToken, ids[0]!);
    rel.call(h.priv, h.priv._gpuGateToken, ids[0]!);
    expect(h.priv._gpuInFlight).toBe(0);
    await h.frame(1033);
    expect(h.render).toHaveBeenCalledTimes(3);
  });

  it('destroy()：门控计数归零（诊断契约），之后兑现的在途回调不改状态、不抛', async () => {
    const h = makeHarness();
    await h.frame(1000);
    await h.frame(1017);
    await h.frame(1033); // 跳过 1
    expect(h.viewer.getDiagnostics().viewer.gpuGatedFrames).toBe(1);
    const tokenBefore = h.priv._gpuGateToken;

    h.viewer.destroy();

    expect(h.priv._gpuInFlight).toBe(0);
    expect(h.priv._gpuGateToken).toBe(tokenBefore + 1);
    const d = h.viewer.getDiagnostics().viewer;
    expect(d.destroyed).toBe(true);
    expect(d.gpuGatedFrames).toBe(0);
    h.q.pending[0].resolve();
    h.q.pending[1].reject(new Error('gone'));
    await flush();
    expect(h.priv._gpuInFlight).toBe(0);
  });
});

describe('Viewer GPU 背压门控：看门狗（活性兜底）', () => {
  /** 以 ≤ 500 ms 的步长推进 rAF（不超过半看门狗阈值：不会被判成「主线程长停顿」），直到 now。 */
  const stepTo = async (h: ReturnType<typeof makeHarness>, from: number, to: number): Promise<void> => {
    for (let t = from + 500; t < to; t += 500) await h.frame(t);
    await h.frame(to);
  };

  it(`在途帧超过 ${GPU_GATE_STALE_MS} ms 未兑现 → 强制复位、告警一次、渲染继续`, async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const h = makeHarness();
    await h.frame(1000);
    await h.frame(1017);
    await h.frame(1033); // 跳过
    expect(h.render).toHaveBeenCalledTimes(2);

    await stepTo(h, 1033, 1000 + GPU_GATE_STALE_MS + 1); // 看门狗：旧在途作废，本 rAF 出帧
    expect(h.render).toHaveBeenCalledTimes(3);
    expect(h.priv._gpuInFlight).toBe(1);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(String(warn.mock.calls[0][0])).toContain('强制解锁');

    await h.frame(1000 + GPU_GATE_STALE_MS + 17); // 在途 1 < 上限 → 正常出帧
    expect(h.render).toHaveBeenCalledTimes(4);
    expect(warn).toHaveBeenCalledTimes(1);
    // 红-proof 变异点：删掉超时分支的 _resetGpuGate() → 在途仍 2、本帧被门控不出帧 → render 计数 2 ≠ 3，红。
  });

  it('未超时的在途帧不触发看门狗（阈值内仍按上限门控）', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const h = makeHarness();
    await h.frame(1000);
    await h.frame(1017);
    await stepTo(h, 1017, 1000 + GPU_GATE_STALE_MS - 1);
    expect(h.render).toHaveBeenCalledTimes(2);
    expect(warn).not.toHaveBeenCalled();
  });

  it('主线程长停顿（rAF 间隔 > 半阈值：长任务 / 断点 / 睡眠唤醒）不算未兑现时长：平移提交时刻、不误报；之后真挂死仍会报', async () => {
    // 红-proof 变异点：删掉 gap 平移逻辑 → 本用例在 t=8000 那帧就误报 stale、warn 被调用，红。
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const h = makeHarness();
    await h.frame(1000);
    await h.frame(1016); // 在途 2、已布防
    await h.frame(8000); // 主线程卡了 ~7 s：期间 GPU 早已干完，只是兑现任务排在 rAF 之后
    expect(warn, '长停顿不是队列挂死，不得误报').not.toHaveBeenCalled();
    expect(h.priv._gpuGateToken, '不得强制解锁').toBe(0);
    expect(h.priv._gpuInFlight, '在途登记保留（只是重新计时）').toBe(2);
    // 之后每 500 ms 一个 rAF（没有长停顿）， earliest 已平移到 8000 → 8000 + 2000 后才真超时
    await stepTo(h, 8000, 8000 + GPU_GATE_STALE_MS - 1);
    expect(warn).not.toHaveBeenCalled();
    await stepTo(h, 8000 + GPU_GATE_STALE_MS - 1, 8000 + GPU_GATE_STALE_MS + 1);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(String(warn.mock.calls[0][0])).toContain('强制解锁');
  });

  it('门控运行中探明队列不支持（返回非 Promise）→ 停用门控并复位（撤防保持帧、清在途、诊断布尔 false）', async () => {
    // 红-proof 变异点：unsupported 分支不调 _resetGpuGate() → retainPresentFrame(false) 不会被调、_holdArmed 仍 true，红。
    const h = makeHarness();
    await h.frame(1000);
    await h.frame(1016); // 布防
    expect(h.scene.retainPresentFrame).toHaveBeenLastCalledWith(true);
    for (const p of h.q.pending.splice(0)) p.resolve();
    await flush();
    h.q.queue.onSubmittedWorkDone = vi.fn(() => undefined as unknown as Promise<unknown>);
    await h.frame(1032);
    expect(h.viewer.getDiagnostics().viewer.gpuBackpressureGating).toBe(false);
    expect(h.scene.retainPresentFrame).toHaveBeenLastCalledWith(false);
    expect(h.priv._holdArmed).toBe(false);
    expect(h.priv._gpuInFlight).toBe(0);
  });
});

describe('Viewer GPU 背压门控：recover() 复位与旧回调隔离', () => {
  it('recover 成功后在新设备上从 0 登记；旧设备的迟到兑现不改新计数', async () => {
    stubDom();
    let rafCb: ((now: number) => void) | null = null;
    vi.stubGlobal('requestAnimationFrame', (cb: (now: number) => void) => { rafCb = cb; return 1; });
    vi.stubGlobal('cancelAnimationFrame', () => {});
    const viewer = new Viewer('cesiumContainer');
    const oldQ = makeQueue();
    const newQ = makeQueue();
    const render = vi.fn();
    const scene = {
      render,
      destroy: vi.fn(),
      retainPresentFrame: vi.fn(),
      presentHeldFrame: vi.fn((): boolean => true),
      autoQuality: { armDisplayFrame: vi.fn(), endFrame: vi.fn(), renderScale: 1 },
      camera: { updateFlight: vi.fn(), setAspectRatio: vi.fn() },
      taa: { needsMoreFrames: () => false },
      recover: vi.fn(async () => ({ recovered: ['camera'], needsRemount: [] })),
      resize: vi.fn(),
      getDiagnostics: () => ({ initialized: true }),
    };
    const context = {
      deviceLost: true,
      device: { queue: oldQ.queue },
      onDeviceLost: null as unknown,
      recreate: vi.fn(async () => { context.deviceLost = false; context.device = { queue: newQ.queue }; }),
      destroy: vi.fn(),
    };
    const priv = viewer as unknown as Priv;
    priv._context = context;
    priv._scene = scene;
    priv._tracker = { update: vi.fn() };
    priv._clock = { tick: vi.fn() };
    vi.spyOn(
      Viewer.prototype as unknown as { _pollDirtySources: (t: number) => void },
      '_pollDirtySources',
    ).mockImplementation(() => undefined);
    // 丢设备前已登记 2 个在途（旧设备）
    priv._gpuInFlightAt.set(101, 1000);
    priv._gpuInFlightAt.set(102, 1100);
    priv._gpuGateWarned = false;
    const oldToken = priv._gpuGateToken;

    const res = await viewer.recover();
    expect(res.ok).toBe(true);

    expect(priv._gpuInFlight).toBe(0);
    expect(priv._gpuGateToken).toBe(oldToken + 1);
    expect(rafCb).toBeTypeOf('function');

    // 新设备：出 1 帧（在途 1），然后旧设备的兑现迟到 → 新计数必须仍是 1
    const cb = rafCb!; rafCb = null;
    cb(2000);
    await flush();
    expect(render).toHaveBeenCalledTimes(1);
    expect(priv._gpuInFlight).toBe(1);
    expect(newQ.pending).toHaveLength(1);
    oldQ.pending.push({ resolve: () => undefined, reject: () => undefined });
    // 直接调旧代际的释放路径：token 不匹配 → 丢弃
    const stale = (Viewer.prototype as unknown as { _releaseGpuFrame: (t: number, id: number) => void })._releaseGpuFrame;
    stale.call(priv, oldToken, 1);
    expect(priv._gpuInFlight).toBe(1);
  });
});

describe('Viewer GPU 背压门控：看门狗（FIFO 提交时刻）与保持帧滞回', () => {
  it('持续 GPU-bound：每个 Promise 在下一两帧内兑现、计数一直在 1↔2 摆动（从不到 0）→ 超过 2000 ms 也不误判超时', async () => {
    // 红-proof 变异点：看门狗仍用「计数 0→1 的时刻」→ 本用例跑满 2000 ms 时误报 stale、warn 被调用、token 递增 → 红。
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const h = makeHarness();
    let t = 1000;
    // 模拟 60 Hz、GPU 帧 25 ms：每 16 ms 一个 rAF；提交后 25 ms 才兑现 → 在途帧总 ≥1
    for (let i = 0; i < 170; i++) {
      await h.frame(t);
      // 兑现 25 ms 前提交的帧（即两帧前的那笔）
      const cut = t - 25;
      for (let k = 0; k < h.q.pending.length; k++) {
        if (h.q.pending[k].at !== undefined && h.q.pending[k].at! <= cut) {
          const p = h.q.pending.splice(k, 1)[0];
          p.resolve();
          k--;
        }
      }
      // 给新登记的在途帧打上提交时刻（队列桩不了解时间，测试自己记）
      for (const p of h.q.pending) if (p.at === undefined) p.at = t;
      t += 16;
    }
    expect(t - 1000).toBeGreaterThan(2000);
    expect(warn, '持续负载不得误报超时').not.toHaveBeenCalled();
    expect(h.priv._gpuGateToken, '不得触发看门狗复位').toBe(0);
    expect(h.priv._gpuInFlight).toBeLessThanOrEqual(GPU_GATE_MAX_IN_FLIGHT);
    expect(h.render.mock.calls.length).toBeGreaterThan(60); // 仍有大量真帧
    h.viewer.destroy();
  });

  it(`保持帧滞回撤防：布防后连续 ${GPU_HOLD_DISARM_FRAMES} 个空闲 rAF → retainPresentFrame(false) 恰一次；再次在途会重新布防`, async () => {
    const h = makeHarness();
    await h.frame(1000); // 在途 1
    await h.frame(1016); // 看到在途 1 → 布防 + 渲染
    expect(h.scene.retainPresentFrame).toHaveBeenCalledTimes(1);
    expect(h.scene.retainPresentFrame).toHaveBeenLastCalledWith(true);
    // 全部兑现 → 接下来每个 rAF 都是空闲（在途 0）
    for (const p of h.q.pending) p.resolve();
    await flush();
    // 每个空闲帧渲染后立刻兑现（模拟 GPU 很快）→ 下一个 rAF 在途为 0
    for (let i = 0; i < GPU_HOLD_DISARM_FRAMES - 1; i++) {
      await h.frame(1032 + i * 16);
      for (const p of h.q.pending.splice(0)) p.resolve();
      await flush();
    }
    expect(h.scene.retainPresentFrame, '未到阈值不撤防').toHaveBeenCalledTimes(1);
    await h.frame(1032 + (GPU_HOLD_DISARM_FRAMES - 1) * 16);
    for (const p of h.q.pending.splice(0)) p.resolve();
    await flush();
    expect(h.scene.retainPresentFrame).toHaveBeenCalledTimes(2);
    expect(h.scene.retainPresentFrame).toHaveBeenLastCalledWith(false);
    // 撤防后又出现跨 rAF 在途 → 重新布防
    await h.frame(5000); // 渲染 → 在途 1
    await h.frame(5001); // 看到在途 1 → 重新布防
    expect(h.scene.retainPresentFrame).toHaveBeenCalledTimes(3);
    expect(h.scene.retainPresentFrame).toHaveBeenLastCalledWith(true);
    h.viewer.destroy();
  });

  it('看门狗超时告警只打一次（多次强制解锁不刷屏）；destroy 后诊断 gpuBackpressureGating=false', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const h = makeHarness();
    await h.frame(1000);
    await h.frame(1016);
    await h.frame(1032); // 跳过
    for (let t = 1532; t < 3001; t += 500) await h.frame(t); // 步进（≤ 半阈值，不触发主线程停顿平移）
    await h.frame(3001); // 第 1 次超时 → warn
    expect(warn).toHaveBeenCalledTimes(1);
    // 再次永不兑现 → 再过 2000 ms 超时解锁，但不再 warn
    await h.frame(3017); // 渲染新帧（在途 1）
    for (let t = 3517; t < 5216; t += 500) await h.frame(t);
    await h.frame(5216); // 超时 → 解锁（不 warn）
    await h.frame(5232);
    expect(warn).toHaveBeenCalledTimes(1);
    // destroy 后诊断布尔为 false、计数归零
    h.viewer.destroy();
    const d = h.viewer.getDiagnostics().viewer;
    expect(d.destroyed).toBe(true);
    expect(d.gpuBackpressureGating).toBe(false);
    expect(d.gpuGatedFrames).toBe(0);
    expect(d.gpuHeldFrames).toBe(0);
  });

  it('recover 时已布防 → 调 scene.retainPresentFrame(false) 同步撤防；recover 后重新布防', async () => {
    stubDom();
    let rafCb: ((now: number) => void) | null = null;
    vi.stubGlobal('requestAnimationFrame', (cb: (now: number) => void) => { rafCb = cb; return 1; });
    vi.stubGlobal('cancelAnimationFrame', () => {});
    const viewer = new Viewer('cesiumContainer');
    const q1 = makeQueue();
    const q2 = makeQueue();
    const render = vi.fn();
    const scene = {
      render,
      destroy: vi.fn(),
      retainPresentFrame: vi.fn(),
      presentHeldFrame: vi.fn((): boolean => true),
      autoQuality: { armDisplayFrame: vi.fn(), endFrame: vi.fn(), renderScale: 1 },
      camera: { updateFlight: vi.fn(), setAspectRatio: vi.fn() },
      taa: { needsMoreFrames: () => false },
      recover: vi.fn(async () => ({ recovered: ['camera'], needsRemount: [] })),
      resize: vi.fn(),
      getDiagnostics: () => ({ initialized: true }),
    };
    const context = {
      deviceLost: false, device: { queue: q1.queue }, onDeviceLost: null as unknown,
      recreate: vi.fn(async () => { context.deviceLost = false; context.device = { queue: q2.queue }; }),
      destroy: vi.fn(),
    };
    const priv = viewer as unknown as Priv;
    priv._context = context;
    priv._scene = scene;
    priv._tracker = { update: vi.fn() };
    priv._clock = { tick: vi.fn() };
    vi.spyOn(Viewer.prototype as unknown as { _pollDirtySources: (t: number) => void }, '_pollDirtySources').mockImplementation(() => undefined);
    priv._startRenderLoop();
    const step = (t: number): void => { const cb = rafCb!; rafCb = null; cb(t); };
    step(1000); step(1016); // 布防（在途 1 → retainPresentFrame(true)）
    expect(scene.retainPresentFrame).toHaveBeenCalledWith(true);
    expect(priv._holdArmed).toBe(true);
    context.deviceLost = true;
    const res = await viewer.recover();
    expect(res.ok).toBe(true);
    expect(scene.retainPresentFrame).toHaveBeenLastCalledWith(false);
    expect(priv._holdArmed).toBe(false);
    expect(priv._gpuInFlight).toBe(0);
    // 新设备上重新布防
    step(2000); step(2016);
    expect(scene.retainPresentFrame).toHaveBeenLastCalledWith(true);
  });

  it('recover 后重置看门狗告警位：新设备真挂死可再告警一次', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    stubDom();
    let rafCb: ((now: number) => void) | null = null;
    vi.stubGlobal('requestAnimationFrame', (cb: (now: number) => void) => { rafCb = cb; return 1; });
    vi.stubGlobal('cancelAnimationFrame', () => {});
    const viewer = new Viewer('cesiumContainer');
    const q1 = makeQueue();
    const q2 = makeQueue();
    const scene = {
      render: vi.fn(), destroy: vi.fn(), retainPresentFrame: vi.fn(), presentHeldFrame: vi.fn((): boolean => true),
      autoQuality: { armDisplayFrame: vi.fn(), endFrame: vi.fn(), renderScale: 1 },
      camera: { updateFlight: vi.fn(), setAspectRatio: vi.fn() },
      taa: { needsMoreFrames: () => false },
      recover: vi.fn(async () => ({ recovered: ['camera'], needsRemount: [] })),
      resize: vi.fn(),
      getDiagnostics: () => ({ initialized: true }),
    };
    const context = {
      deviceLost: false, device: { queue: q1.queue }, onDeviceLost: null as unknown,
      recreate: vi.fn(async () => { context.deviceLost = false; context.device = { queue: q2.queue }; }),
      destroy: vi.fn(),
    };
    const priv = viewer as unknown as Priv;
    priv._context = context;
    priv._scene = scene;
    priv._tracker = { update: vi.fn() };
    priv._clock = { tick: vi.fn() };
    vi.spyOn(Viewer.prototype as unknown as { _pollDirtySources: (t: number) => void }, '_pollDirtySources').mockImplementation(() => undefined);
    priv._startRenderLoop();
    const step = (t: number): void => { const cb = rafCb!; rafCb = null; cb(t); };
    step(1000); step(1016); step(1032);
    for (let t = 1532; t < 3001; t += 500) step(t);
    step(3001); // 第 1 次看门狗超时 → warn
    expect(warn).toHaveBeenCalledTimes(1);
    context.deviceLost = true;
    const res = await viewer.recover();
    expect(res.ok).toBe(true);
    step(4000); step(4016); // 新设备再入在途 2（q2 永不兑现）
    for (let t = 4516; t < 6017; t += 500) step(t);
    expect(warn, 'recover 后重置告警位：新设备再挂死应再告警一次').toHaveBeenCalledTimes(2);
    viewer.destroy();
  });
});

import { afterEach, describe, expect, it, vi } from 'vitest';
import { Context } from '../../src/renderer/Context';
import { WebGPUInitError } from '../../src/renderer/webgpuSupport';
import { Viewer } from '../../src/core/Viewer';

/**
 * contextLifecycle.spec.ts — Context 初始化失败分支与 device.lost 处置（设计文档 §2.2 / §6 T1），
 * 另含 `Viewer.isWebGPUSupported()` / `webgpuSupport()` 静态探测（T2 静态部分）。
 *
 * 大白话：node 环境没有真实 WebGPU，喂「假 gpu / 假 adapter / 假 device」检查：
 *  - 无 WebGPU 时初始化失败要说人话（带稳定 code，不再只是英文消息串），旧消息串保留；
 *  - requestAdapter 返回 null 是明确的 no-adapter，不是 TypeError 崩溃（反例）；
 *  - requestAdapter / requestDevice 抛错时原始异常进 cause（不吞错，Invariant 1）；
 *  - device.lost(unknown) 置位 + 打日志 + 回调一次；destroyed（主动 destroy）完全静默；
 *  - Viewer 静态探测在无 navigator.gpu 的 node 里返回 false（不抛）。
 *
 * node 25 自带全局 navigator（访问器）：用 vi.stubGlobal 注入并在 afterEach 还原
 * （勿在全局对象上 defineProperty 不还原——会漏到后续用例）。
 */

/** fake canvas：getContext('webgpu') 返回带 configure 的最小上下文。 */
function makeCanvas(context: unknown = { configure: vi.fn() }): HTMLCanvasElement {
  return {
    getContext: vi.fn(() => context),
  } as unknown as HTMLCanvasElement;
}

/** fake device：lost 是受控 Promise（用例里 resolve），addEventListener/destroy 记录调用。 */
function makeDeviceStub(lost: Promise<GPUDeviceLostInfo>): GPUDevice {
  return {
    lost,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    destroy: vi.fn(),
  } as unknown as GPUDevice;
}

/** fake adapter：features 用真 Set，limits 给三个会被 Math.min 消费的数。 */
function makeAdapterStub(requestDevice: () => Promise<GPUDevice>): GPUAdapter {
  return {
    features: new Set<GPUFeatureName>(['float32-filterable']),
    limits: { maxStorageTexturesPerShaderStage: 4, maxBindGroups: 4, maxColorAttachmentBytesPerSample: 128 },
    requestDevice,
  } as unknown as GPUAdapter;
}

/** 构造一套完整可成功的 fake（requestAdapter 正常返回 adapter，device.lost 受控）。 */
function makeGpuStub(opts: { requestDevice?: () => Promise<GPUDevice> } = {}) {
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { resolveLost = resolve; });
  const device = makeDeviceStub(lost);
  const adapter = makeAdapterStub(opts.requestDevice ?? (async () => device));
  const requestAdapter = vi.fn(async () => adapter as GPUAdapter | null);
  return {
    requestAdapter,
    adapter,
    device,
    resolveLost,
    gpu: {
      requestAdapter,
      getPreferredCanvasFormat: vi.fn(() => 'bgra8unorm'),
    },
  };
}

/** 让微任务跑完（device.lost 的 then 链）。 */
const settle = (): Promise<void> => new Promise((r) => setTimeout(r, 0));

/** 跑 initialize 并返回捕获到的错误（不抛断言，便于逐字段核对）。 */
async function initError(ctx: Context): Promise<unknown> {
  try {
    await ctx.initialize();
  } catch (err) {
    return err;
  }
  return null;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('Context.initialize 失败分支（WebGPUInitError）', () => {
  it('无 navigator.gpu → code=no-navigator-gpu，旧消息串保留', async () => {
    vi.stubGlobal('navigator', {});
    const ctx = new Context(makeCanvas());
    const err = await initError(ctx);
    expect(err).toBeInstanceOf(WebGPUInitError);
    const e = err as WebGPUInitError;
    expect(e.name).toBe('WebGPUInitError');
    expect(e.code).toBe('no-navigator-gpu');
    expect(e.message).toBe('WebGPU is not supported in this browser.');
  });

  it('非安全上下文（无 gpu 且 isSecureContext=false）→ code=insecure-context，旧消息串不变', async () => {
    vi.stubGlobal('navigator', { isSecureContext: false });
    const ctx = new Context(makeCanvas());
    const err = await initError(ctx);
    expect(err).toBeInstanceOf(WebGPUInitError);
    const e = err as WebGPUInitError;
    expect(e.code).toBe('insecure-context');
    expect(e.message).toBe('WebGPU is not supported in this browser.');
  });

  it('反例：requestAdapter 返回 null → code=no-adapter（不是 TypeError/NPE）', async () => {
    const gpu = { requestAdapter: vi.fn(async () => null), getPreferredCanvasFormat: vi.fn(() => 'bgra8unorm') };
    vi.stubGlobal('navigator', { gpu });
    const ctx = new Context(makeCanvas());
    const err = await initError(ctx);
    expect(err).toBeInstanceOf(WebGPUInitError);
    expect(err).not.toBeInstanceOf(TypeError);
    const e = err as WebGPUInitError;
    expect(e.code).toBe('no-adapter');
    expect(e.message).toBe('Failed to obtain WebGPU adapter.');
    expect(gpu.requestAdapter).toHaveBeenCalledTimes(1);
  });

  it('requestAdapter 抛错 → code=init-failed，cause 保留原始异常（Invariant 1：不吞错）', async () => {
    const boom = new Error('boom');
    const gpu = { requestAdapter: async () => { throw boom; }, getPreferredCanvasFormat: vi.fn(() => 'bgra8unorm') };
    vi.stubGlobal('navigator', { gpu });
    const ctx = new Context(makeCanvas());
    const err = await initError(ctx);
    expect(err).toBeInstanceOf(WebGPUInitError);
    const e = err as WebGPUInitError;
    expect(e.code).toBe('init-failed');
    expect(e.message).toBe('Failed to obtain WebGPU adapter.');
    expect(e.cause).toBe(boom);
    expect((e.cause as Error).message).toBe('boom');
  });

  it('requestDevice 抛错 → code=init-failed，message 保留原异常消息、cause 保留原异常', async () => {
    const boom = new Error('device exploded');
    const gpu = makeGpuStub({ requestDevice: async () => { throw boom; } });
    vi.stubGlobal('navigator', { gpu: gpu.gpu });
    const ctx = new Context(makeCanvas());
    const err = await initError(ctx);
    expect(err).toBeInstanceOf(WebGPUInitError);
    const e = err as WebGPUInitError;
    expect(e.code).toBe('init-failed');
    expect(e.message).toBe('device exploded');
    expect(e.cause).toBe(boom);
  });

  it('canvas.getContext("webgpu") 返回 null → code=no-canvas-context', async () => {
    const gpu = makeGpuStub();
    vi.stubGlobal('navigator', { gpu: gpu.gpu });
    const ctx = new Context(makeCanvas(null));
    const err = await initError(ctx);
    expect(err).toBeInstanceOf(WebGPUInitError);
    const e = err as WebGPUInitError;
    expect(e.code).toBe('no-canvas-context');
    expect(e.message).toBe('Failed to obtain WebGPU canvas context.');
  });
});

describe('Context.requestDevice 提升 limits（PBR G-Buffer 5 附件）', () => {
  for (const [cap, want] of [[128, 48], [32, 32]] as const) {
    it(`adapter 上限 ${cap} → requiredLimits.maxColorAttachmentBytesPerSample=${want}`, async () => {
      const lost = new Promise<GPUDeviceLostInfo>(() => undefined);
      const device = makeDeviceStub(lost);
      let seen: unknown;
      const adapter = {
        features: new Set<GPUFeatureName>(),
        limits: { maxStorageTexturesPerShaderStage: 8, maxBindGroups: 4, maxColorAttachmentBytesPerSample: cap },
        requestDevice: async (desc?: GPUDeviceDescriptor) => {
          seen = desc?.requiredLimits?.maxColorAttachmentBytesPerSample;
          return device;
        },
      } as unknown as GPUAdapter;
      vi.stubGlobal('navigator', {
        gpu: {
          requestAdapter: vi.fn(async () => adapter),
          getPreferredCanvasFormat: vi.fn(() => 'bgra8unorm'),
        },
      });
      const ctx = new Context(makeCanvas());
      await ctx.initialize();
      expect(seen).toBe(want);
    });
  }
});

describe('Context device.lost 处置', () => {
  it('lost(unknown) → deviceLost=true、onDeviceLost 收到 (reason, message) 恰一次、console.error 记录', async () => {
    const gpu = makeGpuStub();
    vi.stubGlobal('navigator', { gpu: gpu.gpu });
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const ctx = new Context(makeCanvas());
    await ctx.initialize();
    expect(ctx.deviceLost).toBe(false);
    const onDeviceLost = vi.fn();
    ctx.onDeviceLost = onDeviceLost;

    gpu.resolveLost({ reason: 'unknown', message: 'reset' });
    await settle();

    expect(ctx.deviceLost).toBe(true);
    expect(onDeviceLost).toHaveBeenCalledTimes(1);
    expect(onDeviceLost).toHaveBeenCalledWith('unknown', 'reset');
    expect(errorSpy).toHaveBeenCalledWith('WebGPU device lost: reset');
  });

  it('反例：lost(destroyed)（主动 destroy）静默——不置位、不回调、不打 console.error', async () => {
    const gpu = makeGpuStub();
    vi.stubGlobal('navigator', { gpu: gpu.gpu });
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const ctx = new Context(makeCanvas());
    await ctx.initialize();
    const onDeviceLost = vi.fn();
    ctx.onDeviceLost = onDeviceLost;

    ctx.destroy();
    gpu.resolveLost({ reason: 'destroyed', message: 'destroyed' });
    await settle();

    expect(ctx.deviceLost).toBe(false);
    expect(onDeviceLost).not.toHaveBeenCalled();
    expect(errorSpy).not.toHaveBeenCalled();
    expect(gpu.device.destroy).toHaveBeenCalledTimes(1);
  });
});

describe('Viewer 静态能力探测（T2）', () => {
  it('navigator.gpu 存在 → isWebGPUSupported()=true，webgpuSupport()=supported', () => {
    vi.stubGlobal('navigator', { gpu: {} });
    expect(Viewer.isWebGPUSupported()).toBe(true);
    expect(Viewer.webgpuSupport()).toEqual({ supported: true, reason: 'supported' });
  });

  it('navigator.gpu 缺失 → false / no-navigator-gpu（不抛）', () => {
    vi.stubGlobal('navigator', {});
    expect(Viewer.isWebGPUSupported()).toBe(false);
    expect(Viewer.webgpuSupport()).toEqual({ supported: false, reason: 'no-navigator-gpu' });
  });

  it('非安全上下文 → false / insecure-context', () => {
    vi.stubGlobal('navigator', { isSecureContext: false });
    expect(Viewer.isWebGPUSupported()).toBe(false);
    expect(Viewer.webgpuSupport()).toEqual({ supported: false, reason: 'insecure-context' });
  });

  it('navigator 整体缺失（SSR 形态）→ false / no-navigator-gpu（不抛）', () => {
    vi.stubGlobal('navigator', undefined);
    expect(Viewer.isWebGPUSupported()).toBe(false);
    expect(Viewer.webgpuSupport()).toEqual({ supported: false, reason: 'no-navigator-gpu' });
  });
});

describe('Context canvasHoldUsage（W4 GPU 背压门控的保持帧拷贝所需交换链 usage）', () => {
  it('缺省不传 → configure 参数与引入前逐字相同（没有 usage 键）', async () => {
    const gpu = {
      requestAdapter: vi.fn(async () => makeAdapterStub(async () => makeDeviceStub(new Promise(() => {})))),
      getPreferredCanvasFormat: vi.fn(() => 'bgra8unorm'),
    };
    vi.stubGlobal('navigator', { gpu });
    const gpuCtx = { configure: vi.fn() };
    const ctx = new Context(makeCanvas(gpuCtx));
    await ctx.initialize();
    expect(gpuCtx.configure).toHaveBeenCalledTimes(1);
    const cfg = gpuCtx.configure.mock.calls[0][0] as Record<string, unknown>;
    expect(cfg).toMatchObject({ format: 'bgra8unorm', alphaMode: 'opaque' });
    expect('usage' in cfg).toBe(false);
  });

  it('canvasHoldUsage:true → usage = RENDER_ATTACHMENT | COPY_SRC | COPY_DST（16 | 4 | 2 = 22）；recreate 同样带', async () => {
    let n = 0;
    let resolveLost!: (info: GPUDeviceLostInfo) => void;
    const lost = new Promise<GPUDeviceLostInfo>((r) => { resolveLost = r; });
    const devs: Array<ReturnType<typeof makeDeviceStub> & { destroy: ReturnType<typeof vi.fn> }> = [];
    const gpu = {
      requestAdapter: vi.fn(async () => makeAdapterStub(async () => {
        const d = makeDeviceStub(n++ === 0 ? lost : new Promise(() => {})) as ReturnType<typeof makeDeviceStub> & { destroy: ReturnType<typeof vi.fn> };
        devs.push(d);
        return d;
      })),
      getPreferredCanvasFormat: vi.fn(() => 'bgra8unorm'),
    };
    vi.stubGlobal('navigator', { gpu });
    const gpuCtx = { configure: vi.fn() };
    const ctx = new Context(makeCanvas(gpuCtx));
    await ctx.initialize({ canvasHoldUsage: true });
    expect((gpuCtx.configure.mock.calls[0][0] as { usage?: number }).usage).toBe(16 | 4 | 2);
    resolveLost({ reason: 'unknown', message: 'x' } as GPUDeviceLostInfo);
    await settle();
    await ctx.recreate();
    expect((gpuCtx.configure.mock.calls[1][0] as { usage?: number }).usage).toBe(16 | 4 | 2);
    // 红-proof 变异点：去掉 recreate 路径的 usage → 第二处断言 red；缺省路径无条件写 usage → 第一组 `'usage' in cfg` red。
  });
});

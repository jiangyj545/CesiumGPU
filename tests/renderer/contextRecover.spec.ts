import { afterEach, describe, expect, it, vi } from 'vitest';
import { Context } from '../../src/renderer/Context';
import { WebGPUInitError } from '../../src/renderer/webgpuSupport';

/**
 * contextRecover.spec.ts — `Context.recreate()`（设计文档 .omc/plans/w3-release-design.md §1.2 / §1.6 T2）。
 *
 * 大白话：node 里没有真 WebGPU，喂「假 gpu / 假 adapter / 两台假 device（d1、d2）」检查设备丢失后原地重建：
 *  - 正常链：d1 丢失 → 置位 + 回调恰一次 → recreate 换到 d2、canvas context 重新 configure 到 d2、
 *    旧 d1 best-effort destroy、旧监听器解绑、新 d2 的 lost 再触发回调恰一次；
 *  - 前置条件：未丢 / 未 initialize / 已 destroy 时 recreate 优雅 reject（不同步抛）；
 *  - 失败转移：第二次 requestAdapter/requestDevice 失败 → 抛 WebGPUInitError 且 deviceLost 保持 true；
 *  - 不变量：initialize 保存的 options（requiredFeatures）在 recreate 时原样复用。
 *
 * 红-proof（把哪一行实现改坏 → 本文件必红）：
 *  - `Context.recreate` 去掉前置 `_initialized && _deviceLost` 校验 →「未丢时 reject」「未 initialize 时 reject」必红；
 *  - `recreate` 不把 `_deviceLost` 重置为 false → 正常链 `expect(ctx.deviceLost).toBe(false)` 必红；
 *  - `recreate` 失败路径不保持 `_deviceLost = true` →「requestDevice 返回 null … deviceLost 保持 true」必红；
 *  - `recreate` 成功后不重新 `configure({ device: d2 })`（或仍绑 d1）→ 正常链 `configure.mock.calls[1]` 必红；
 *  - `recreate` 不给新 device 重绑 `lost` → 正常链「d2.lost 再回调恰一次（总数 2）」必红；
 *  - `recreate` 不调旧 `d1.destroy()` → 正常链 `d1.destroy 被调` 必红；
 *  - `recreate` 不先移除旧 `uncapturederror` 监听 → 正常链 `d1.removeEventListener('uncapturederror', fn)` 必红；
 *  - `recreate` 丢弃 initialize 保存的 options →「options 持久化」用例 `requiredFeatures` 断言必红；
 *  - 第二次 requestDevice 返回 null 不转成 WebGPUInitError（放行 null 或抛 TypeError）→「失败转移」必红。
 */

/** fake canvas：getContext('webgpu') 返回带 configure 的最小上下文。 */
function makeCanvas() {
  const gpuCtx = { configure: vi.fn() };
  const canvas = { getContext: vi.fn(() => gpuCtx), width: 0, height: 0 } as unknown as HTMLCanvasElement;
  return { canvas, gpuCtx };
}

/** fake device：lost 是受控 Promise（用例里 resolve），addEventListener/removeEventListener/destroy 记录调用。 */
function makeDevice() {
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { resolveLost = resolve; });
  const addEventListener = vi.fn();
  const removeEventListener = vi.fn();
  const destroy = vi.fn();
  const device = { lost, addEventListener, removeEventListener, destroy } as unknown as GPUDevice;
  return { device, resolveLost, addEventListener, removeEventListener, destroy };
}

/**
 * 可控多设备 gpu 桩：第一次 requestAdapter 返回 adapter，第一次 requestDevice 返回 d1；
 * 之后由 setSecondDevice / setSecondAdapter 决定第二次返回什么（缺省 d2 / 同一 adapter）。
 */
function makeRecoverGpu(opts: { features?: GPUFeatureName[] } = {}) {
  const d1 = makeDevice();
  const d2 = makeDevice();
  let devCalls = 0;
  let secondDevice: (() => Promise<GPUDevice | null>) | null = null;
  const requestDevice = vi.fn(async (_desc?: GPUDeviceDescriptor): Promise<GPUDevice | null> => {
    devCalls++;
    if (devCalls === 1) return d1.device;
    return secondDevice ? secondDevice() : d2.device;
  });
  const adapter = {
    features: new Set<GPUFeatureName>(opts.features ?? ['float32-filterable']),
    limits: { maxStorageTexturesPerShaderStage: 4, maxBindGroups: 4, maxColorAttachmentBytesPerSample: 128 },
    requestDevice,
  } as unknown as GPUAdapter;
  let adCalls = 0;
  let secondAdapter: (() => Promise<GPUAdapter | null>) | null = null;
  const requestAdapter = vi.fn(async (_opts?: GPURequestAdapterOptions): Promise<GPUAdapter | null> => {
    adCalls++;
    if (adCalls === 1) return adapter;
    return secondAdapter ? secondAdapter() : adapter;
  });
  const gpu = {
    requestAdapter,
    getPreferredCanvasFormat: vi.fn((): GPUTextureFormat => 'bgra8unorm'),
  };
  return {
    gpu, d1, d2, requestDevice, requestAdapter,
    setSecondDevice: (fn: () => Promise<GPUDevice | null>) => { secondDevice = fn; },
    setSecondAdapter: (fn: () => Promise<GPUAdapter | null>) => { secondAdapter = fn; },
  };
}

/** 让微任务跑完（device.lost 的 then 链）。 */
const settle = (): Promise<void> => new Promise((r) => setTimeout(r, 0));

/** 跑一次并捕获抛出的错误（不抛断言，便于逐字段核对）。 */
async function catchError<T>(fn: () => Promise<T>): Promise<unknown> {
  try {
    await fn();
  } catch (err) {
    return err;
  }
  return null;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('Context.recreate 正常链（状态 / 转移 / 后置条件）', () => {
  it('正常链：d1 lost → deviceLost=true/回调恰一次 → recreate 得 d2、重绑 configure、deviceLost=false → d2.lost 再回调恰一次', async () => {
    const h = makeRecoverGpu();
    vi.stubGlobal('navigator', { gpu: h.gpu });
    vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const { canvas, gpuCtx } = makeCanvas();
    const ctx = new Context(canvas);
    await ctx.initialize();
    expect(ctx.deviceLost).toBe(false);
    expect(gpuCtx.configure).toHaveBeenCalledTimes(1);
    expect(gpuCtx.configure.mock.calls[0][0]).toMatchObject({
      device: h.d1.device, format: 'bgra8unorm', alphaMode: 'opaque',
    });
    const onLost = vi.fn();
    ctx.onDeviceLost = onLost;

    h.d1.resolveLost({ reason: 'unknown', message: 'x' });
    await settle();
    expect(ctx.deviceLost).toBe(true);
    expect(onLost).toHaveBeenCalledTimes(1);
    expect(onLost).toHaveBeenCalledWith('unknown', 'x');

    await ctx.recreate();

    expect(h.requestAdapter).toHaveBeenCalledTimes(2);
    expect(h.requestDevice).toHaveBeenCalledTimes(2);
    expect(ctx.device).toBe(h.d2.device);
    expect(ctx.deviceLost).toBe(false);
    expect(gpuCtx.configure).toHaveBeenCalledTimes(2);
    expect(gpuCtx.configure.mock.calls[1][0]).toMatchObject({
      device: h.d2.device, format: 'bgra8unorm', alphaMode: 'opaque',
    });
    // 旧 device best-effort destroy（d1 被销毁）
    expect(h.d1.destroy).toHaveBeenCalled();
    // 旧 uncapturederror 监听器先移除，新 device 重新绑定
    expect(h.d1.removeEventListener).toHaveBeenCalledWith('uncapturederror', expect.any(Function));
    expect(h.d2.addEventListener).toHaveBeenCalledWith('uncapturederror', expect.any(Function));

    // 新设备 lost 再次触发回调恰一次（总 2 次）；旧监听器不再产生额外回调
    h.d2.resolveLost({ reason: 'unknown', message: 'y' });
    await settle();
    expect(onLost).toHaveBeenCalledTimes(2);
    expect(onLost).toHaveBeenLastCalledWith('unknown', 'y');
    expect(ctx.deviceLost).toBe(true);
  });

  it('不变量（旧设备迟到事件）：d1 的 lost 在 recreate 换到 d2 之后再 resolve → 不改 deviceLost、不回调（`_device !== device` 守卫）', async () => {
    const h = makeRecoverGpu();
    vi.stubGlobal('navigator', { gpu: h.gpu });
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const ctx = new Context(makeCanvas().canvas);
    await ctx.initialize();
    const onLost = vi.fn();
    ctx.onDeviceLost = onLost;

    // 不经 d1.lost，直接把上下文置成丢失态（模拟「丢失事件尚未送达 / 被吞」但调用方已触发 recreate）
    (ctx as unknown as { _deviceLost: boolean })._deviceLost = true;
    await ctx.recreate();
    expect(ctx.device).toBe(h.d2.device);
    expect(ctx.deviceLost).toBe(false);

    // 旧设备 d1 的 lost 现在才 resolve：必须被忽略（当前 _device 已是 d2）
    h.d1.resolveLost({ reason: 'unknown', message: 'late' });
    await settle();
    expect(ctx.deviceLost).toBe(false);
    expect(onLost).not.toHaveBeenCalled();
    expect(errSpy).not.toHaveBeenCalled();
    // 新设备 d2 的 lost 仍正常生效
    h.d2.resolveLost({ reason: 'unknown', message: 'y' });
    await settle();
    expect(ctx.deviceLost).toBe(true);
    expect(onLost).toHaveBeenCalledTimes(1);
    expect(onLost).toHaveBeenCalledWith('unknown', 'y');
  });

  it('失败转移：recreate 时 configure 抛错 → WebGPUInitError(init-failed)、新设备 best-effort destroy、deviceLost 保持 true；再次 recreate 仍可重试', async () => {
    const h = makeRecoverGpu();
    vi.stubGlobal('navigator', { gpu: h.gpu });
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const { canvas, gpuCtx } = makeCanvas();
    const ctx = new Context(canvas);
    await ctx.initialize();
    (ctx as unknown as { _deviceLost: boolean })._deviceLost = true;
    gpuCtx.configure.mockImplementationOnce(() => { throw new Error('configure boom'); });

    const err = await catchError(() => ctx.recreate());

    expect(err).toBeInstanceOf(WebGPUInitError);
    expect((err as WebGPUInitError).code).toBe('init-failed');
    expect(ctx.deviceLost).toBe(true);
    expect(h.d2.destroy).toHaveBeenCalledTimes(1); // configure 失败的新设备被释放
    // 再次 recreate：拿第三台设备（这里桩仍给 d2）重新 configure 成功
    gpuCtx.configure.mockImplementation(() => undefined);
    await ctx.recreate();
    expect(ctx.deviceLost).toBe(false);
    expect(errSpy).not.toHaveBeenCalled();
  });

  it('不变量（options 持久化）：initialize 传入的 optionalFeatures 在 recreate 的 requestDevice 中复用', async () => {
    const h = makeRecoverGpu({ features: ['float32-filterable', 'timestamp-query'] });
    vi.stubGlobal('navigator', { gpu: h.gpu });
    vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const ctx = new Context(makeCanvas().canvas);
    await ctx.initialize({ optionalFeatures: ['timestamp-query'] });
    const firstFeatures = h.requestDevice.mock.calls[0]?.[0]?.requiredFeatures ?? [];
    expect(firstFeatures).toContain('timestamp-query');

    h.d1.resolveLost({ reason: 'unknown', message: 'x' });
    await settle();
    await ctx.recreate();

    expect(h.requestDevice).toHaveBeenCalledTimes(2);
    const secondFeatures = h.requestDevice.mock.calls[1]?.[0]?.requiredFeatures ?? [];
    expect(secondFeatures).toContain('timestamp-query');
    expect(secondFeatures).toContain('float32-filterable');
  });
});

describe('Context.recreate 前置条件（不满足即 reject，不触碰 GPU）', () => {
  it('前置条件：未丢设备时 recreate() reject，且不重建设备（requestDevice 仍 1 次）', async () => {
    const h = makeRecoverGpu();
    vi.stubGlobal('navigator', { gpu: h.gpu });
    const ctx = new Context(makeCanvas().canvas);
    await ctx.initialize();
    await expect(ctx.recreate()).rejects.toThrow();
    expect(h.requestDevice).toHaveBeenCalledTimes(1);
    expect(ctx.deviceLost).toBe(false);
  });

  it('前置条件：未 initialize 时 recreate() reject，不触碰 navigator.gpu', async () => {
    const h = makeRecoverGpu();
    vi.stubGlobal('navigator', { gpu: h.gpu });
    const ctx = new Context(makeCanvas().canvas);
    await expect(ctx.recreate()).rejects.toThrow();
    expect(h.requestAdapter).not.toHaveBeenCalled();
    expect(h.requestDevice).not.toHaveBeenCalled();
  });

  it('前置条件：destroy() 后 recreate() 静默/不抛（不同步抛，返回 rejected Promise，不重建）', async () => {
    const h = makeRecoverGpu();
    vi.stubGlobal('navigator', { gpu: h.gpu });
    const ctx = new Context(makeCanvas().canvas);
    await ctx.initialize();
    ctx.destroy();
    let p: Promise<void> | null = null;
    expect(() => { p = ctx.recreate(); }).not.toThrow();
    await expect(p!).rejects.toThrow();
    expect(h.requestDevice).toHaveBeenCalledTimes(1);
  });
});

describe('Context.recreate 失败转移（抛 WebGPUInitError 且维护 deviceLost 不变量）', () => {
  it('失败转移：第二次 requestDevice 返回 null → 抛 WebGPUInitError（init-failed/no-adapter），deviceLost 保持 true、不重新 configure', async () => {
    const h = makeRecoverGpu();
    h.setSecondDevice(async () => null);
    vi.stubGlobal('navigator', { gpu: h.gpu });
    vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const { canvas, gpuCtx } = makeCanvas();
    const ctx = new Context(canvas);
    await ctx.initialize();
    h.d1.resolveLost({ reason: 'unknown', message: 'x' });
    await settle();
    expect(ctx.deviceLost).toBe(true);

    const err = await catchError(() => ctx.recreate());

    expect(err).toBeInstanceOf(WebGPUInitError);
    expect(['init-failed', 'no-adapter']).toContain((err as WebGPUInitError).code);
    // 失败后状态不变量：deviceLost 仍为 true，且没有拿坏设备去重新 configure
    expect(ctx.deviceLost).toBe(true);
    expect(h.requestDevice).toHaveBeenCalledTimes(2);
    expect(gpuCtx.configure).toHaveBeenCalledTimes(1);
  });

  it('失败转移：第二次 requestAdapter 返回 null → 抛 WebGPUInitError(no-adapter)，deviceLost 保持 true、不请求第二次 device', async () => {
    const h = makeRecoverGpu();
    h.setSecondAdapter(async () => null);
    vi.stubGlobal('navigator', { gpu: h.gpu });
    vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const ctx = new Context(makeCanvas().canvas);
    await ctx.initialize();
    h.d1.resolveLost({ reason: 'unknown', message: 'x' });
    await settle();
    expect(ctx.deviceLost).toBe(true);

    const err = await catchError(() => ctx.recreate());

    expect(err).toBeInstanceOf(WebGPUInitError);
    expect((err as WebGPUInitError).code).toBe('no-adapter');
    expect(ctx.deviceLost).toBe(true);
    expect(h.requestAdapter).toHaveBeenCalledTimes(2);
    expect(h.requestDevice).toHaveBeenCalledTimes(1);
  });

  it('失败转移：第二次 requestDevice reject → 抛 WebGPUInitError(init-failed)，deviceLost 保持 true', async () => {
    const h = makeRecoverGpu();
    const boom = new Error('device busy');
    h.setSecondDevice(async () => { throw boom; });
    vi.stubGlobal('navigator', { gpu: h.gpu });
    vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const ctx = new Context(makeCanvas().canvas);
    await ctx.initialize();
    h.d1.resolveLost({ reason: 'unknown', message: 'x' });
    await settle();
    expect(ctx.deviceLost).toBe(true);

    const err = await catchError(() => ctx.recreate());

    expect(err).toBeInstanceOf(WebGPUInitError);
    expect((err as WebGPUInitError).code).toBe('init-failed');
    expect(ctx.deviceLost).toBe(true);
  });
});

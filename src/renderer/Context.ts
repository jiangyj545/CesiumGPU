/**
 * Context - WebGPU device and adapter management.
 * Provides the core WebGPU resources required for rendering.
 */
import { detectWebGPUSupport, WebGPUInitError } from './webgpuSupport';

export interface ContextOptions {
  powerPreference?: GPUPowerPreference;
  requiredFeatures?: GPUFeatureName[];
  /** 「适配器支持才申请」的可选特性：不支持时静默跳过，不会让 requestDevice 失败。 */
  optionalFeatures?: GPUFeatureName[];
  /**
   * 交换链纹理额外允许 `COPY_SRC | COPY_DST`（第四波 W4，供 Viewer GPU 背压门控的「保持帧」在
   * 交换链与内部纹理之间 `copyTextureToTexture`）。缺省 undefined / false = 不写 `usage`，画布
   * 配置与引入前逐字相同（渲染路径与像素不受 usage 影响；只在门控开启时由 Viewer 置 true）。
   */
  canvasHoldUsage?: boolean;
}

/** 画布交换链 usage：渲染附件 + 可拷出（保持帧留存）+ 可拷入（保持帧重放）。 */
const CANVAS_HOLD_USAGE = (typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.RENDER_ATTACHMENT : 0x10)
  | (typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.COPY_SRC : 0x04)
  | (typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.COPY_DST : 0x02);

export class Context {
  private _adapter!: GPUAdapter;
  private _device!: GPUDevice;
  private _canvas: HTMLCanvasElement;
  private _context!: GPUCanvasContext;
  private _format!: GPUTextureFormat;
  private _initialized = false;
  private _deviceLost = false;
  private _errorListener: ((event: Event) => void) | null = null;
  /** `initialize()` 收到的选项（`recreate()` 按同一份 requiredFeatures / optionalFeatures 重建设备）。 */
  private _options: ContextOptions = {};

  /**
   * Optional callback invoked once when the WebGPU device is lost.
   * `reason` is `GPUDeviceLostInfo.reason` (`'unknown'` | `'destroyed'`) and `message`
   * is the browser-provided description. A deliberate `destroy()` resolves
   * `device.lost` with `reason === 'destroyed'`, which is silent (no flag, no log, no callback).
   * 重新 {@link recreate} 拿到新设备后回调仍然有效（新设备的 `lost` 同样走这里）。
   */
  onDeviceLost: ((reason: string, message: string) => void) | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this._canvas = canvas;
  }

  get adapter(): GPUAdapter { return this._adapter; }
  get device(): GPUDevice { return this._device; }
  get canvas(): HTMLCanvasElement { return this._canvas; }
  get gpuContext(): GPUCanvasContext { return this._context; }
  get preferredFormat(): GPUTextureFormat { return this._format; }
  get initialized(): boolean { return this._initialized; }
  /** True once the GPU device has been lost (rendering is no longer possible). */
  get deviceLost(): boolean { return this._deviceLost; }

  get drawingBufferWidth(): number { return this._canvas.width; }
  get drawingBufferHeight(): number { return this._canvas.height; }

  /**
   * Initialize WebGPU adapter, device, and canvas context.
   * Throws a {@link WebGPUInitError} (with a stable `code`) when WebGPU is
   * unavailable or initialization fails; the `message` strings match the
   * historical plain-Error messages.
   */
  async initialize(options: ContextOptions = {}): Promise<void> {
    const support = detectWebGPUSupport(typeof navigator === 'undefined' ? undefined : navigator);
    if (!support.supported) {
      // 旧消息串保留（兼容按消息判断的调用方）；细分原因见 WebGPUInitError.code
      throw new WebGPUInitError(support.reason, 'WebGPU is not supported in this browser.');
    }

    this._options = { ...options };
    this._device = await this._openDevice(options);
    this._bindDeviceEvents(this._device);

    this._context = this._canvas.getContext('webgpu') as GPUCanvasContext;
    if (!this._context) {
      throw new WebGPUInitError('no-canvas-context', 'Failed to obtain WebGPU canvas context.');
    }

    this._format = navigator.gpu.getPreferredCanvasFormat();
    this._context.configure({
      device: this._device,
      format: this._format,
      alphaMode: 'opaque',
      // 门控开启时才多带 usage（缺省不写：画布配置与引入前逐字相同）
      ...(this._options.canvasHoldUsage ? { usage: CANVAS_HOLD_USAGE } : {}),
    });

    this._initialized = true;
  }

  /**
   * 运行期 `device.lost` 后的原地恢复（`deviceLost === true` 时）：
   * 释放旧设备（best-effort `destroy()`）、重新 requestAdapter/requestDevice（复用
   * {@link initialize} 的 features / limits 逻辑，含 `maxColorAttachmentBytesPerSample` 申请）、
   * 用新设备重新 `configure` 画布上下文并重绑 `lost` / `uncapturederror` 监听。
   *
   * - 前置条件不满足（未初始化或设备未丢失）→ reject（不改变任何状态）；
   * - 重建失败 → 抛 {@link WebGPUInitError}（`no-adapter` / `init-failed`），`deviceLost` 保持 true，可再次调用
   *   （`configure` 失败时新设备 best-effort `destroy()`，不泄漏）；
   * - 成功 → `deviceLost` 置 false，`device` / `adapter` getter 指向新对象，`onDeviceLost` 回调保留。
   *
   * 只负责设备层；场景侧资源释放与重建由 `Scene.recover()` / `Viewer.recover()` 完成。
   */
  async recreate(): Promise<void> {
    if (!this._initialized || !this._deviceLost) {
      throw new Error('Context.recreate(): WebGPU device is not lost.');
    }

    // 旧设备：先摘错误监听器，再 best-effort destroy（已丢失设备上的 destroy 通常为 no-op）
    if (this._errorListener) {
      try {
        this._device?.removeEventListener('uncapturederror', this._errorListener as EventListener);
      } catch (err) {
        console.warn('[Context] failed to remove listener from lost GPUDevice:', err);
      }
      this._errorListener = null;
    }
    try {
      this._device?.destroy();
    } catch (err) {
      console.warn('[Context] failed to destroy lost GPUDevice:', err);
    }

    this._deviceLost = false;
    let device: GPUDevice;
    try {
      device = await this._openDevice(this._options);
    } catch (err) {
      this._deviceLost = true; // 仍处丢失态：调用方可再次尝试 recreate()
      throw err;
    }

    this._device = device;
    try {
      this._context.configure({
        device,
        format: this._format,
        alphaMode: 'opaque',
        ...(this._options.canvasHoldUsage ? { usage: CANVAS_HOLD_USAGE } : {}),
      });
    } catch (err) {
      // configure 失败：新设备未通过画布绑定，best-effort 释放（避免泄漏）并保持 deviceLost === true
      //（调用方可再次 recreate()；下次 recreate 开头对旧设备的 destroy 亦为 no-op）。
      this._deviceLost = true;
      try {
        device.destroy();
      } catch (destroyErr) {
        console.warn('[Context] failed to destroy GPUDevice after configure failure:', destroyErr);
      }
      throw new WebGPUInitError(
        'init-failed',
        err instanceof Error ? err.message : 'Failed to configure WebGPU canvas context.',
        err,
      );
    }
    this._bindDeviceEvents(device);
  }

  /**
   * 获取适配器并请求设备（`initialize()` / `recreate()` 共用，行为与拆分前逐行等价）。
   * 失败抛 {@link WebGPUInitError}（`no-adapter` / `init-failed`）。
   */
  private async _openDevice(options: ContextOptions): Promise<GPUDevice> {
    try {
      this._adapter = await navigator.gpu.requestAdapter({
        powerPreference: options.powerPreference ?? 'high-performance',
      }) as GPUAdapter;
    } catch (err) {
      throw new WebGPUInitError('init-failed', 'Failed to obtain WebGPU adapter.', err);
    }

    if (!this._adapter) {
      throw new WebGPUInitError('no-adapter', 'Failed to obtain WebGPU adapter.');
    }

    const requiredFeatures: GPUFeatureName[] = options.requiredFeatures ?? [];
    // Request float32-filterable if available (needed for G-Buffer position texture)
    // 另拼入调用方显式声明的可选特性（如自动画质的 'timestamp-query'）：同样只在适配器支持时申请。
    // 不传 optionalFeatures 时数组内容与旧版逐项相同，设备创建零差异。
    const availableFeatures: GPUFeatureName[] = ['float32-filterable', ...(options.optionalFeatures ?? [])];
    for (const feat of availableFeatures) {
      if (this._adapter.features.has(feat) && !requiredFeatures.includes(feat)) {
        requiredFeatures.push(feat);
      }
    }

    // 提升每像素采样颜色附件总字节上限（WebGPU 默认上限 32）：PBR 改造后 G-Buffer 为 5 个
    // 颜色附件（RGBA8 + RGBA16F + RGBA32F + RGBA8 + RGBA8；Dawn 计 48 B/px，2026-12-18 真机
    // "Total color attachment bytes per sample (48) exceeds maximum (32)"）。Math.min 收敛到
    // adapter 真实能力（桌面适配器普遍支持 128）；限值只有 32 的 adapter 上 5 附件管线仍会被
    // 校验拒绝（规格最低保证只有 32）。旧 fake stub 无该字段时跳过，保持兼容。
    const adapterCat = (this._adapter.limits as { maxColorAttachmentBytesPerSample?: number })
      .maxColorAttachmentBytesPerSample;
    const requiredLimits: Record<string, number> = {
      // 提升每着色阶段 storage texture 上限（默认 4）：FFT 海洋的 mip
      // 归约 kernel 一次写出 level1-5 共 5 个级联纹理。Math.min 收敛到
      // adapter 真实能力——requestDevice 超限会直接 reject（规范行为），
      // 不满足时各 pass 仍按默认限制走。
      maxStorageTexturesPerShaderStage: Math.min(
        8,
        this._adapter.limits.maxStorageTexturesPerShaderStage
      ),
      // 提升管线布局 bind group 数上限（默认 4）：LightingPass AP 变体 =
      // 基础 + CSSM 阴影 + 云影 + 大气透视共 5 组正交堆叠（2026-09-29 真机
      // "bindGroupLayoutCount (5) is larger than the maximum allowed (4)"）。
      // 注：limit 键名是 maxBindGroups——Dawn 内部名
      // maxBindGroupLayoutsPerPipelineLayout 不在 JS API（读它得 undefined，
      // Math.min 出 NaN 直接 TypeError "not of type 'unsigned long long'"）。
      maxBindGroups: Math.min(8, this._adapter.limits.maxBindGroups),
    };
    if (typeof adapterCat === 'number' && Number.isFinite(adapterCat)) {
      requiredLimits.maxColorAttachmentBytesPerSample = Math.min(48, adapterCat);
    }

    let device: GPUDevice | null;
    try {
      device = await this._adapter.requestDevice({
        requiredFeatures,
        requiredLimits,
      });
    } catch (err) {
      throw new WebGPUInitError(
        'init-failed',
        err instanceof Error ? err.message : 'Failed to request WebGPU device.',
        err,
      );
    }
    if (!device) {
      // 规范上 requestDevice 只会 reject，但旧 stub / 异常实现可能 resolve null：统一成 WebGPUInitError
      throw new WebGPUInitError('init-failed', 'Failed to request WebGPU device.');
    }

    // 能力提示：限值 < 48 的设备无法通过 5 附件 G-Buffer 的管线校验（见上）。
    const deviceCat = (device.limits as { maxColorAttachmentBytesPerSample?: number } | undefined)
      ?.maxColorAttachmentBytesPerSample;
    if (typeof deviceCat === 'number' && deviceCat < 48) {
      console.warn(
        `WebGPU adapter maxColorAttachmentBytesPerSample=${deviceCat} (< 48)：` +
        '5 附件 G-Buffer（PBR）管线在此设备上无法通过校验。',
      );
    }

    return device;
  }

  /**
   * 绑定设备事件：`device.lost`（置位 + 日志 + 回调一次）与 `uncapturederror`（诊断日志）。
   * 只对当前 `_device` 生效的迟到 lost 事件会被忽略（`recreate()` 换设备后旧设备的
   * 事件不应再影响状态）。
   */
  private _bindDeviceEvents(device: GPUDevice): void {
    device.lost.then((info) => {
      // 主动 destroy() 也会 resolve device.lost（reason === 'destroyed'）：静默，不置位、不打日志、不回调
      if (info.reason === 'destroyed') return;
      if (this._device !== device) return; // 已被 recreate() 替换的旧设备：迟到事件忽略
      this._deviceLost = true;
      console.error(`WebGPU device lost: ${info.message}`);
      try {
        this.onDeviceLost?.(info.reason, info.message);
      } catch (err) {
        // 回调同步抛错只记日志（避免 .then 内抛出变成未处理 rejection），不影响设备丢失状态
        console.error('[Context] onDeviceLost callback threw:', err);
      }
    });

    // Surface async GPU validation / OutOfMemory errors (diagnostic only).
    this._errorListener = (event: Event) => {
      console.error('WebGPU uncaptured error:', (event as GPUUncapturedErrorEvent).error.message);
    };
    device.addEventListener('uncapturederror', this._errorListener as EventListener);
  }

  /**
   * Create a GPU buffer with given usage and optional initial data.
   */
  createBuffer(descriptor: GPUBufferDescriptor): GPUBuffer {
    return this._device.createBuffer(descriptor);
  }

  /**
   * Write data to a GPU buffer.
   */
  writeBuffer(buffer: GPUBuffer, offset: number, data: BufferSource): void {
    this._device.queue.writeBuffer(buffer, offset, data);
  }

  /**
   * Create a GPU texture.
   */
  createTexture(descriptor: GPUTextureDescriptor): GPUTexture {
    return this._device.createTexture(descriptor);
  }

  /**
   * Create a sampler.
   */
  createSampler(descriptor: GPUSamplerDescriptor = {}): GPUSampler {
    return this._device.createSampler(descriptor);
  }

  /**
   * Create a shader module from WGSL source.
   */
  createShaderModule(code: string, label?: string): GPUShaderModule {
    return this._device.createShaderModule({ code, label });
  }

  /**
   * Get the current swap chain texture for rendering to screen. 规范保证同一帧内重复调用返回同一张
   * 纹理（直到它被呈现），所以 `getCurrentTextureView()` 之后同一帧再取仍是同一张（保持帧拷贝用）。
   */
  getCurrentTexture(): GPUTexture {
    return this._context.getCurrentTexture();
  }

  /**
   * Get the current swap chain texture view for rendering to screen.
   */
  getCurrentTextureView(): GPUTextureView {
    return this.getCurrentTexture().createView();
  }

  /**
   * Submit command buffers.
   */
  submit(commandBuffers: GPUCommandBuffer[]): void {
    this._device.queue.submit(commandBuffers);
  }

  /**
   * Resize canvas and update WebGPU context.
   *
   * 只需改写 canvas.width/height：GPUCanvasContext.configure() 未固定 size，
   * getCurrentTexture() 每帧自动跟随画布当前尺寸（WebGPU 规范行为），
   * 因此 VideoRecorder 触发的 4K resize 无需 reconfigure，下一帧即按新尺寸出纹理。
   */
  resize(width: number, height: number): void {
    this._canvas.width = width;
    this._canvas.height = height;
  }

  destroy(): void {
    if (this._errorListener) {
      this._device?.removeEventListener('uncapturederror', this._errorListener as EventListener);
      this._errorListener = null;
    }
    this._device?.destroy();
  }
}

export default Context;

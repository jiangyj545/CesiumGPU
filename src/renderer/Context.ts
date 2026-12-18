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
}

export class Context {
  private _adapter!: GPUAdapter;
  private _device!: GPUDevice;
  private _canvas: HTMLCanvasElement;
  private _context!: GPUCanvasContext;
  private _format!: GPUTextureFormat;
  private _initialized = false;
  private _deviceLost = false;
  private _errorListener: ((event: Event) => void) | null = null;

  /**
   * Optional callback invoked once when the WebGPU device is lost.
   * `reason` is `GPUDeviceLostInfo.reason` (`'unknown'` | `'destroyed'`) and `message`
   * is the browser-provided description. A deliberate `destroy()` resolves
   * `device.lost` with `reason === 'destroyed'`, which is silent (no flag, no log, no callback).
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
      if (this._adapter.features.has(feat)) {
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

    try {
      this._device = await this._adapter.requestDevice({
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

    // 能力提示：限值 < 48 的设备无法通过 5 附件 G-Buffer 的管线校验（见上）。
    const deviceCat = (this._device.limits as { maxColorAttachmentBytesPerSample?: number } | undefined)
      ?.maxColorAttachmentBytesPerSample;
    if (typeof deviceCat === 'number' && deviceCat < 48) {
      console.warn(
        `WebGPU adapter maxColorAttachmentBytesPerSample=${deviceCat} (< 48)：` +
        '5 附件 G-Buffer（PBR）管线在此设备上无法通过校验。',
      );
    }

    this._device.lost.then((info) => {
      // 主动 destroy() 也会 resolve device.lost（reason === 'destroyed'）：静默，不置位、不打日志、不回调
      if (info.reason === 'destroyed') return;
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
    this._device.addEventListener('uncapturederror', this._errorListener as EventListener);

    this._context = this._canvas.getContext('webgpu') as GPUCanvasContext;
    if (!this._context) {
      throw new WebGPUInitError('no-canvas-context', 'Failed to obtain WebGPU canvas context.');
    }

    this._format = navigator.gpu.getPreferredCanvasFormat();
    this._context.configure({
      device: this._device,
      format: this._format,
      alphaMode: 'opaque',
    });

    this._initialized = true;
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
   * Get the current swap chain texture view for rendering to screen.
   */
  getCurrentTextureView(): GPUTextureView {
    return this._context.getCurrentTexture().createView();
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

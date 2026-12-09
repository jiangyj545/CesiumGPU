/**
 * Context - WebGPU device and adapter management.
 * Provides the core WebGPU resources required for rendering.
 */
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
   * `reason` combines the GPUDeviceLostInfo reason with the browser message.
   */
  onDeviceLost: ((reason: string) => void) | null = null;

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
   * Throws if WebGPU is not supported.
   */
  async initialize(options: ContextOptions = {}): Promise<void> {
    if (!navigator.gpu) {
      throw new Error('WebGPU is not supported in this browser.');
    }

    this._adapter = await navigator.gpu.requestAdapter({
      powerPreference: options.powerPreference ?? 'high-performance',
    }) as GPUAdapter;

    if (!this._adapter) {
      throw new Error('Failed to obtain WebGPU adapter.');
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

    this._device = await this._adapter.requestDevice({
      requiredFeatures,
      // 提升每着色阶段 storage texture 上限（默认 4）：FFT 海洋的 mip
      // 归约 kernel 一次写出 level1-5 共 5 个级联纹理。Math.min 收敛到
      // adapter 真实能力——requestDevice 超限会直接 reject（规范行为），
      // 不满足时各 pass 仍按默认限制走。
      requiredLimits: {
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
      },
    });

    this._device.lost.then((info) => {
      this._deviceLost = true;
      console.error(`WebGPU device lost: ${info.message}`);
      this.onDeviceLost?.(info.message);
    });

    // Surface async GPU validation / OutOfMemory errors (diagnostic only).
    this._errorListener = (event: Event) => {
      console.error('WebGPU uncaptured error:', (event as GPUUncapturedErrorEvent).error.message);
    };
    this._device.addEventListener('uncapturederror', this._errorListener as EventListener);

    this._context = this._canvas.getContext('webgpu') as GPUCanvasContext;
    if (!this._context) {
      throw new Error('Failed to obtain WebGPU canvas context.');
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

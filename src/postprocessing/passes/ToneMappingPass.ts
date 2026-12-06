import { TONEMAPPING_SHADER, TONE_PARAMS_UBO_SIZE } from '../../shaders/postprocess/ToneMappingShader';
import { DEFAULT_EXPOSURE, sanitizeExposure } from '../PostProcessConfig';

/**
 * ToneMappingPass - 链末输出：none / reinhard / aces + gamma → swapChain。
 *
 * 唯一以交换链格式为输出目标的 pass（其余 pass 针对内部 rgba16float
 * 中间 RT）。bindGroup 绑定 [srcTex, sampler, params, globeMask]；pipeline 懒创建。
 * 第 4 项 globeMask（F 清单包 E6）= GBuffer 法线纹理视图（w 通道 = 地表标记），
 * 未接时 Manager 绑 1×1 黑占位且 `bypassGlobe = 0`（着色器不读它）。
 */
export class ToneMappingPass {
  readonly label = 'PostProcess.ToneMapping';

  private _device: GPUDevice;
  private _format: GPUTextureFormat;   // 交换链格式（preferredFormat）
  private _pipeline: GPURenderPipeline | null = null;
  private _layout: GPUBindGroupLayout | null = null;
  private _ubo: GPUBuffer | null = null;
  private _ditherAmount = 0.4;         // 终帧 dither 强度（±1/255 的倍率），setDitherAmount 可调

  // UBO 暂存（48B：u32[0]=mode，f32[4]=ditherAmount，f32[8]=exposure，u32[9]=bypassGlobe，
  // 余为 pad，与 WGSL 布局逐字节对应；偏移单一来源 TONE_PARAMS_OFFSETS）
  private _paramsBuf = new ArrayBuffer(TONE_PARAMS_UBO_SIZE);
  private _paramsU32 = new Uint32Array(this._paramsBuf);
  private _paramsF32 = new Float32Array(this._paramsBuf);

  constructor(device: GPUDevice, format: GPUTextureFormat) {
    this._device = device;
    this._format = format;
  }

  prepare(): void {
    if (this._pipeline) return;
    const device = this._device;
    const shader = device.createShaderModule({ code: TONEMAPPING_SHADER, label: 'PostProcess.ToneMappingShader' });

    this._layout = device.createBindGroupLayout({
      label: 'PostProcess.ToneMap.BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        // 地表掩膜（纹素直取，不过滤）：非 filtering 采样类型对 rgba16float 合法
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });

    this._pipeline = device.createRenderPipeline({
      label:  'PostProcess.ToneMapPipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this._layout] }),
      vertex:   { module: shader, entryPoint: 'vs_main' },
      fragment: { module: shader, entryPoint: 'fs_main', targets: [{ format: this._format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    this._ubo = device.createBuffer({
      label: 'PostProcess.ToneMap.UBO',
      size:  TONE_PARAMS_UBO_SIZE, // mode(u32)+pad×3 + ditherAmount(f32)+pad×3 + exposure(f32) + bypassGlobe(u32) + pad×2
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  get bindGroupLayout(): GPUBindGroupLayout {
    this.prepare();
    return this._layout!;
  }

  /** 参数 UBO（Manager 构建 bindGroup 时绑定，懒触发 prepare）。 */
  get uniformBuffer(): GPUBuffer {
    this.prepare();
    return this._ubo!;
  }

  /**
   * 终帧 dither 强度（±1/255 的倍率）。0 = 关闭，默认 0.4。
   * 只影响量化噪声幅度，不改 ACES 曲线（与 CPU 参考同步约定无关）。
   */
  setDitherAmount(v: number): void {
    this._ditherAmount = Math.max(0, v);
    // 负值截断为 0（clamp 而非报错，与 bloom 参数风格一致——运行期调参不抛异常）
  }

  /**
   * @param mode         0 = none（直通），1 = reinhard+gamma，2 = aces+gamma
   * @param exposure     曝光系数（曲线前的线性乘子；非有限值回落 1、越界夹到 [0, 16]）
   * @param bypassGlobe  true = 地表像素（掩膜 w∈(0.25,0.75)）旁路曲线 + gamma（显示色直通）
   */
  execute(
    encoder: GPUCommandEncoder,
    bindGroup: GPUBindGroup,
    outputView: GPUTextureView,
    mode: number,
    exposure: number = DEFAULT_EXPOSURE,
    bypassGlobe: boolean = false,
  ): void {
    this.prepare();
    if (!this._pipeline || !this._ubo) return;

    this._paramsU32[0] = mode;
    this._paramsF32[4] = this._ditherAmount;
    this._paramsF32[8] = sanitizeExposure(exposure);
    this._paramsU32[9] = bypassGlobe ? 1 : 0;
    this._device.queue.writeBuffer(this._ubo, 0, this._paramsBuf);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{
        view:       outputView,
        clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
        loadOp:     'clear',
        storeOp:    'store',
      }],
    });
    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
  }

  destroy(): void {
    this._ubo?.destroy();
    this._ubo = null;
    this._pipeline = null;
    this._layout = null;
  }
}

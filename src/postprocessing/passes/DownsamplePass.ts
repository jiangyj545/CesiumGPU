import { BLUR_PARAMS_OFFSETS, BLUR_PARAMS_UBO_SIZE, BLUR_SHADER } from '../../shaders/postprocess/BlurShader';

/**
 * DownsamplePass - 13-tap 半分辨率下采样（bloom 金字塔逐级收缩）。
 *
 * 管线针对中间 RT 格式构建（Manager 内部 rgba16float），bindGroup 由
 * PostProcessManager 按级构建。pipeline 懒创建，幂等。
 */
export class DownsamplePass {
  readonly label = 'PostProcess.Downsample';

  private _device: GPUDevice;
  private _format: GPUTextureFormat;
  private _pipeline: GPURenderPipeline | null = null;
  private _layout: GPUBindGroupLayout | null = null;
  private _ubo: GPUBuffer | null = null;

  constructor(device: GPUDevice, format: GPUTextureFormat) {
    this._device = device;
    this._format = format;
  }

  prepare(): void {
    if (this._pipeline) return;
    const device = this._device;
    const shader = device.createShaderModule({ code: BLUR_SHADER, label: 'PostProcess.BlurShader' });

    this._layout = device.createBindGroupLayout({
      label: 'PostProcess.Down.BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });

    this._pipeline = device.createRenderPipeline({
      label:  'PostProcess.DownPipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this._layout] }),
      vertex:   { module: shader, entryPoint: 'vs_main' },
      fragment: { module: shader, entryPoint: 'fs_main', targets: [{ format: this._format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    this._ubo = device.createBuffer({
      label: 'PostProcess.Down.UBO',
      // BlurParams = vec2 + 3×f32 = 20B（uniform 对齐后绑定要求 24B）；
      // 原 16B 触发 too-small 校验错、整帧命令缓冲失效（真机 CDP 验证发现）
      size:  BLUR_PARAMS_UBO_SIZE,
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
   * 执行一级下采样。
   * @param srcWidth/Height 源纹理尺寸（texel 偏移基准）
   */
  execute(
    encoder: GPUCommandEncoder,
    bindGroup: GPUBindGroup,
    outputView: GPUTextureView,
    srcWidth: number,
    srcHeight: number,
  ): void {
    this.prepare();
    if (!this._pipeline || !this._ubo) return;

    // 偏移单一来源：BLUR_PARAMS_OFFSETS（字节偏移 >> 2 = float 下标）。
    const data = new Float32Array(BLUR_PARAMS_UBO_SIZE >> 2);
    const texel = BLUR_PARAMS_OFFSETS.texel >> 2;
    data[texel]     = 1 / Math.max(srcWidth, 1);
    data[texel + 1] = 1 / Math.max(srcHeight, 1);
    this._device.queue.writeBuffer(this._ubo, 0, data);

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

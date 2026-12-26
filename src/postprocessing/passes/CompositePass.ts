import {
  COMPOSITE_PARAMS_OFFSETS,
  COMPOSITE_PARAMS_UBO_SIZE,
  COMPOSITE_SHADER,
} from '../../shaders/postprocess/CompositeShader';

/** CompositePass 每帧参数（Manager 从配置 + 太阳投影计算得出）。 */
export interface CompositeFrameParams {
  bloomIntensity: number;
  flareIntensity: number;   // 屏外太阳 = 0
  sunUv: [number, number];  // uv 域（y 已翻转）
  ghosts: number;
  time: number;
  dirtStrength: number;
  aspect: number;
  godRayIntensity: number;  // god rays 叠加强度（未启用 = 0，零回归）
  /**
   * god rays 高光软限幅系数 k（波 F-B）：0 = 关闭（旧直加，逐位不变）；>0 时
   * Composite 把叠加项按 g' = g/(1 + k·luma(g)) 压缩（亮部单通道上界 ≈ 1/k）。未传按 0。
   */
  godRaySoftLimit?: number;
}

/**
 * CompositePass - sceneColor + bloom + lensFlare（ghost + DirtMask）
 * + godRays 光束（Track G）合成。
 *
 * bindGroup 绑定 [sceneTex, bloomTex, dirtTex, sampler, params, godTex]；由
 * PostProcessManager 构建并按帧传入参数。pipeline 懒创建，幂等。
 */
export class CompositePass {
  readonly label = 'PostProcess.Composite';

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
    const shader = device.createShaderModule({ code: COMPOSITE_SHADER, label: 'PostProcess.CompositeShader' });

    this._layout = device.createBindGroupLayout({
      label: 'PostProcess.Composite.BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } }, // godRays 光束
      ],
    });

    this._pipeline = device.createRenderPipeline({
      label:  'PostProcess.CompositePipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this._layout] }),
      vertex:   { module: shader, entryPoint: 'vs_main' },
      fragment: { module: shader, entryPoint: 'fs_main', targets: [{ format: this._format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    // CompositeParams：sunUv 取 vec4 后 64B（roundUp(16, 56)），大小单一来源
    // COMPOSITE_PARAMS_UBO_SIZE——小于 struct 会触发绑定校验失败
    this._ubo = device.createBuffer({
      label: 'PostProcess.Composite.UBO',
      size:  COMPOSITE_PARAMS_UBO_SIZE,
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

  /** 执行合成（输出仍是线性域，ToneMapping 在下一 pass）。 */
  execute(
    encoder: GPUCommandEncoder,
    bindGroup: GPUBindGroup,
    outputView: GPUTextureView,
    p: CompositeFrameParams,
  ): void {
    this.prepare();
    if (!this._pipeline || !this._ubo) return;

    // 偏移单一来源：COMPOSITE_PARAMS_OFFSETS（字节偏移 >> 2 = float 下标）。
    const data = new Float32Array(COMPOSITE_PARAMS_UBO_SIZE >> 2);
    const o = COMPOSITE_PARAMS_OFFSETS;
    data[o.bloomIntensity >> 2]  = p.bloomIntensity;
    data[o.flareIntensity >> 2]  = p.flareIntensity;
    data[o.sunUv >> 2]           = p.sunUv[0];
    data[(o.sunUv >> 2) + 1]     = p.sunUv[1];
    data[o.ghosts >> 2]          = p.ghosts;
    data[o.time >> 2]            = p.time;
    data[o.dirtStrength >> 2]    = p.dirtStrength;
    data[o.aspect >> 2]          = p.aspect;
    data[o.godRayIntensity >> 2] = p.godRayIntensity;
    // 波 F-B：@52 原 pad 槽写入软限幅 k；未传（undefined）/非有限按 0（关闭 = 旧直加）
    const softLimit = p.godRaySoftLimit;
    data[o.godRaySoftLimit >> 2] = typeof softLimit === 'number' && Number.isFinite(softLimit) ? softLimit : 0;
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

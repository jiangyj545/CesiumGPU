/**
 * ProceduralBaker - 程序化贴图 MRT 烘焙器(Saltline 技巧 6,源 :4733-5442
 * 的 WebGL2 MRT bake——一次 pass 同时产出 albedo+normal+ORM 贴图集)。
 *
 * WebGPU 版:一次 fragment render pass 写 **双 color target**:
 *   target 0 = albedo(rgba16float,rgb=反照率 a=height)
 *   target 1 = normal(rgba16float,rg=[0,1] 切线法线 b= reserved a=1)
 * 用户供给完整 fragment WGSL(输出结构约定见 BAKE_FSOUT_SNIPPET),
 * 本类只负责装配(全屏三角 → MRT 管线 → draw(3) → submit)。
 *
 * 与 FoamPatternTexture(compute 单 target)互补:需要一次产出多张
 * 派生贴图(albedo+normal 成对最常见)时用本类;零资产加载。
 * 用后 destroy()。幂等:bake 只生效一次。
 *
 * TargetFormatAware 豁免理由:自持离屏目标——烘焙的 rgba16float 双 target
 * 仅供后续 GPU 采样,永不呈现到 swapchain;target 格式是类自身的固定契约
 * (用户 shader 按 rgba16float 写 FSOut),不随呈现目标格式变化。
 */

import { Context } from '../renderer/Context';
import { FULLSCREEN_VS } from '../shaders/postprocess/Fullscreen';

/** fragment 输出结构约定(用户 shader 必须导出同名 FSOut/fs_main)。 */
export const BAKE_FSOUT_SNIPPET = /* wgsl */ `
struct FSOut {
  @location(0) albedo : vec4<f32>,
  @location(1) normal : vec4<f32>,
}
`;

export interface ProceduralBakerOptions {
  /** 纹理边长(像素,默认 256)。 */
  size?: number;
  /**
   * 完整 fragment WGSL(含 FSOut 结构与 fs_main;VS 由本类注入
   * FULLSCREEN_VS,其输出为 vec2 uv + 视口位置)。可含 BAKE_FSOUT_SNIPPET。
   */
  fragmentCode: string;
  /** 调试标签(纹理/管线 label 前缀)。默认 'ProceduralBaker'。 */
  label?: string;
}

/** 双 target 烘焙结果视图(albedo/normal)。 */
export interface BakeOutputs {
  albedoView: GPUTextureView;
  normalView: GPUTextureView;
}

export class ProceduralBaker {
  readonly size: number;
  private readonly _context: Context;
  private readonly _fragmentCode: string;
  private readonly _label: string;
  private _albedo: GPUTexture | null = null;
  private _normal: GPUTexture | null = null;
  private _albedoView: GPUTextureView | null = null;
  private _normalView: GPUTextureView | null = null;
  private _destroyed = false;

  constructor(context: Context, options: ProceduralBakerOptions) {
    if (!context.initialized) {
      throw new Error('ProceduralBaker: Context.initialize() must complete first.');
    }
    if (!options.fragmentCode || typeof options.fragmentCode !== 'string') {
      throw new Error('ProceduralBaker: fragmentCode 必须为非空字符串');
    }
    this._context = context;
    this._fragmentCode = options.fragmentCode;
    this._label = options.label ?? 'ProceduralBaker';
    const size = options.size ?? 256;
    if (!Number.isInteger(size) || size < 8 || size > 4096) {
      throw new Error(`ProceduralBaker: size 需 8~4096 整数, got ${size}`);
    }
    this.size = size;
  }

  /** fragment 输出结构约定(供调用方拼接 shader 用)。 */
  static get fsOutSnippet(): string {
    return BAKE_FSOUT_SNIPPET;
  }

  /** 一次性烘焙:建双 target → 单 render pass draw(3) → submit。幂等。 */
  bake(): BakeOutputs {
    if (this._destroyed) {
      throw new Error(`${this._label}: 已 destroy,不可再 bake`);
    }
    if (this._albedoView && this._normalView) {
      return { albedoView: this._albedoView, normalView: this._normalView };
    }
    const device = this._context.device;
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    this._albedo = device.createTexture({
      label: `${this._label}.Albedo`,
      size: [this.size, this.size],
      format: 'rgba16float',
      usage,
    });
    this._normal = device.createTexture({
      label: `${this._label}.Normal`,
      size: [this.size, this.size],
      format: 'rgba16float',
      usage,
    });
    this._albedoView = this._albedo.createView({ label: `${this._label}.AlbedoView` });
    this._normalView = this._normal.createView({ label: `${this._label}.NormalView` });

    const module = this._context.createShaderModule(
      FULLSCREEN_VS + this._fragmentCode,
      `${this._label}.Module`,
    );
    const pipeline = device.createRenderPipeline({
      label: `${this._label}.Pipeline`,
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_main' },
      fragment: {
        module,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }, { format: 'rgba16float' }],
      },
    });

    const encoder = device.createCommandEncoder({ label: `${this._label}.Encoder` });
    const pass = encoder.beginRenderPass({
      label: `${this._label}.Pass`,
      colorAttachments: [
        { view: this._albedoView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
        { view: this._normalView, clearValue: { r: 0.5, g: 0.5, b: 0.5, a: 1 }, loadOp: 'clear', storeOp: 'store' },
      ],
    });
    pass.setPipeline(pipeline);
    pass.draw(3);
    pass.end();
    this._context.submit([encoder.finish()]);

    return { albedoView: this._albedoView, normalView: this._normalView };
  }

  /** 销毁:毁纹理、置空视图(幂等)。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._albedo?.destroy();
    this._normal?.destroy();
    this._albedo = null;
    this._normal = null;
    this._albedoView = null;
    this._normalView = null;
  }
}

export default ProceduralBaker;

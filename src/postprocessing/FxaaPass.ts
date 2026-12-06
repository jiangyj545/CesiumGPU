import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from '../effect/EffectManager';
import type { Context } from '../renderer/Context';

/**
 * FxaaPass - FXAA 3.11 简化版（包 G，2026-12-05）。
 *
 * 输入：一张颜色纹理视图（`setSource(view)`，由调用方提供）+ 线性采样器；
 * 输出：目标视图（全屏三角形，`loadOp: 'clear'`——本 pass 是「重绘整幅」
 * 而非叠加，与 ToneMappingPass 同款）。
 *
 * 算法（经典 FXAA 3.11 的精简版，保留核心三步）：
 *   1. **luma 边缘检测**：采样中心 + N/S/E/W 四点 luma，`contrast = max − min`；
 *      低于 `contrastDirThreshold.x`（绝对阈值）或相对阈值（`contrastDirThreshold.y · max`）
 *      早退返回原色——平坦区域零开销；
 *   2. **求边方向**：采四角 NW/NE/SW/SE，`dir = normalize((−(NW+NE−SW−SE), NE+SE−NW−SW))`；
 *      方向模长低于阈值也早退（孤立噪点）；
 *   3. **沿边混合**：在 `dir` 两端各采一次（`rcpFrame` 为步长单位），按 luma
 *      做双线性权重混合，再与中心色按 `subpixTexel.x` 的子像素偏移量混合。
 *
 * **接入 PostProcessManager（2026-12-06）**：`scene.postProcess.fxaa.enabled = true` 即走
 * `ToneMappingPass → 中间 RT（swapChain 格式）→ FxaaPass → swapChain`；默认关闭时 ToneMapping
 * 仍直接写 swapChain（旧路径逐 pass 不变）。120 页另有对程序生成测试图的离线对比演示。
 *
 * **已知观感（独立检查 2026-12-06 实测）**：FXAA 对 1 px 细线会把整条线揉进背景（线色像素
 * −16%~−20%，呈珠串 / 虚线观感）——这是 FXAA 的固有表现，不是缺陷；以 1 px 矢量线为主的
 * 场景慎开，2 px 以上的线正常平滑。斜线阶梯平顶占比 0.435 → 0.294，亮度均值不变。
 *
 * UBO 全 vec4（`rcpFrame` / `subpixTexel` / `contrastDirThreshold`），
 * 48 B，两种 vec2 对齐规则下布局一致。
 */

/** FXAA UBO 字节数：3 个 vec4<f32> = 48 B。 */
export const FXAA_UNIFORM_BYTES = 48;

/**
 * FxaaPass 只用到 Context 的 `device` 与 `preferredFormat`；PostProcessManager 手里只有
 * `GPUDevice`（没有 Context），所以接受这个最小结构（`Context` 结构上兼容它）。
 */
export interface FxaaContextLike {
  device: GPUDevice;
  preferredFormat?: GPUTextureFormat;
}

/**
 * FXAA WGSL（全屏三角形 + uv→NDC 竖直翻转 + luma 边缘检测 + 沿边混合）。
 * 布局：p0 = rcpFrame(1/size.xy, pad, pad)；p1 = subpixTexel(subpix, texel, pad, pad)；
 *       p2 = contrastDirThreshold(contrast, dirThreshold, relThreshold, pad)。
 */
export const FXAA_WGSL = /* wgsl */ `
struct FxaaUniforms {
  // x=1/width, y=1/height, z/w 保留
  rcpFrame: vec4<f32>,
  // x=subpixMix, y=texelScale, z/w 保留
  subpixTexel: vec4<f32>,
  // x=contrastThreshold(绝对), y=dirThreshold, z=relativeThreshold, w 保留
  contrastDirThreshold: vec4<f32>,
};

@group(0) @binding(0) var<uniform> fx: FxaaUniforms;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var linSampler: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(2.0, 0.0),
    vec2<f32>(0.0, 2.0),
  );
  let uv = uvs[vid];
  var out: VsOut;
  // uv.y = 0 在屏顶（NDC +1），uv.y = 1 在屏底（NDC -1）
  out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  out.uv = uv;
  return out;
}

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let uv = in.uv;
  let rcp = fx.rcpFrame.xy * fx.subpixTexel.y;
  let center = textureSampleLevel(srcTex, linSampler, uv, 0.0).rgb;
  let lumaM = luma(center);

  // ── 1. 边缘检测：N / S / E / W 四点 luma ─────────────────────────────────
  let lumaN = luma(textureSampleLevel(srcTex, linSampler, uv + vec2<f32>(0.0, -rcp.y), 0.0).rgb);
  let lumaS = luma(textureSampleLevel(srcTex, linSampler, uv + vec2<f32>(0.0, rcp.y), 0.0).rgb);
  let lumaE = luma(textureSampleLevel(srcTex, linSampler, uv + vec2<f32>(rcp.x, 0.0), 0.0).rgb);
  let lumaW = luma(textureSampleLevel(srcTex, linSampler, uv - vec2<f32>(rcp.x, 0.0), 0.0).rgb);
  let maxL = max(max(lumaN, lumaS), max(lumaE, max(lumaW, lumaM)));
  let minL = min(min(lumaN, lumaS), min(lumaE, min(lumaW, lumaM)));
  let contrast = maxL - minL;
  // 绝对阈值（极低对比 = 噪声底）或相对阈值（随局部亮度缩放）低于即视为平坦
  if (contrast < max(fx.contrastDirThreshold.x, fx.contrastDirThreshold.z * maxL)) {
    return vec4<f32>(center, 1.0);
  }

  // ── 2. 求边方向：四角 luma 差分（先验模长，再归一化——normalize 恒返回单位向量）──
  let nw = luma(textureSampleLevel(srcTex, linSampler, uv + vec2<f32>(-rcp.x, -rcp.y), 0.0).rgb);
  let ne = luma(textureSampleLevel(srcTex, linSampler, uv + vec2<f32>(rcp.x, -rcp.y), 0.0).rgb);
  let sw = luma(textureSampleLevel(srcTex, linSampler, uv + vec2<f32>(-rcp.x, rcp.y), 0.0).rgb);
  let se = luma(textureSampleLevel(srcTex, linSampler, uv + vec2<f32>(rcp.x, rcp.y), 0.0).rgb);
  let rawDir = vec2<f32>(
    -((nw + ne) - (sw + se)),
    (ne + se) - (nw + sw),
  );
  if (length(rawDir) < fx.contrastDirThreshold.y) {
    return vec4<f32>(center, 1.0);
  }
  let dir = normalize(rawDir);

  // ── 3. 沿边两端各采一次，按 luma 权重混合 ───────────────────────────────
  let sampleA = textureSampleLevel(srcTex, linSampler, uv + dir * rcp, 0.0).rgb;
  let sampleB = textureSampleLevel(srcTex, linSampler, uv - dir * rcp, 0.0).rgb;
  let lumaA = luma(sampleA);
  let lumaB = luma(sampleB);
  let wA = abs(lumaA - lumaM) + 1e-4;
  let wB = abs(lumaB - lumaM) + 1e-4;
  // 距中心 luma 更近的一端权重大（沿边方向 → 混合后保留边缘锐度）
  let blended = (sampleA * wB + sampleB * wA) / (wA + wB);
  let result = mix(center, blended, clamp(fx.subpixTexel.x, 0.0, 1.0));
  return vec4<f32>(result, 1.0);
}
`;

export interface FxaaPassOptions {
  /** 子像素混合量 0–1（0 = 只做边缘检测不混合）。默认 0.75。 */
  subpixMix?: number;
  /** 采样步长缩放（1 = 一个纹素）。默认 1。 */
  texelScale?: number;
  /** 边缘绝对阈值（luma 差）。默认 0.06（约 15/255）。 */
  contrastThreshold?: number;
  /** 方向模长阈值。默认 0.01。 */
  dirThreshold?: number;
  /** 边缘相对阈值（× 局部最大 luma）。默认 0.08。 */
  relativeThreshold?: number;
}

/**
 * FxaaPass - 对一张颜色纹理视图做 FXAA 后输出到目标。
 *
 * ```ts
 * const fxaa = new FxaaPass(viewer.context);
 * fxaa.setSource(someView);                               // 输入视图
 * fxaa.execute(encoder, targetView, 0);                   // 输出到 target
 * ```
 *
 * 实现 `IPass` 是为了复用 EffectManager 的挂载 / 格式下发协议；但本 pass
 * 是「重绘整幅」（clear），**不要**在它之前往同一目标叠加别的 pass。
 */
export class FxaaPass implements IPass, TargetFormatAware {
  readonly label = 'FxaaPass';
  show = true;

  subpixMix: number;
  texelScale: number;
  contrastThreshold: number;
  dirThreshold: number;
  relativeThreshold: number;

  private readonly _context: FxaaContextLike | null;
  private _targetFormat: GPUTextureFormat = 'bgra8unorm';
  private _sourceView: GPUTextureView | null = null;
  private _sourceSize: readonly number[] = [0, 0, 1];
  private _pipeline: GPURenderPipeline | null = null;
  private _uniformBuffer: GPUBuffer | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private _sampler: GPUSampler | null = null;
  private _placeholderTex: GPUTexture | null = null;
  private _placeholderView: GPUTextureView | null = null;
  private readonly _uboData: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(FXAA_UNIFORM_BYTES));

  constructor(context: Context | FxaaContextLike | null, options?: FxaaPassOptions) {
    this._context = context;
    if (context?.preferredFormat) {
      this._targetFormat = context.preferredFormat;
    }
    this.subpixMix = options?.subpixMix ?? 0.75;
    this.texelScale = options?.texelScale ?? 1.0;
    this.contrastThreshold = options?.contrastThreshold ?? 0.06;
    this.dirThreshold = options?.dirThreshold ?? 0.01;
    this.relativeThreshold = options?.relativeThreshold ?? 0.08;
  }

  /** 当前输入视图（setSource 传入的那个；未设置 / 已清空为 null）。 */
  get sourceView(): GPUTextureView | null {
    return this._sourceView;
  }

  /**
   * 设置输入颜色纹理视图；传 null 清空（execute 早退）。
   * 纹理尺寸在 execute 时从 bindGroup 无关的 `_sourceSize` 读取——调用方可
   * 选传 `size`（`[width, height]`），不传则按 1×1 处理（rcpFrame 无意义但安全）。
   */
  setSource(view: GPUTextureView | null, size?: readonly number[]): void {
    this._sourceView = view;
    if (size && size.length >= 2 && size[0] > 0 && size[1] > 0) {
      this._sourceSize = [size[0], size[1], 1];
    } else {
      this._sourceSize = [0, 0, 1];
    }
    // 视图身份变化 → bindGroup 重建
    this._bindGroup = null;
  }

  /** TargetFormatAware：目标格式变更 → 只重建管线。 */
  setTargetFormat(format: GPUTextureFormat): void {
    if (format === this._targetFormat) return;
    this._targetFormat = format;
    this._pipeline = null;
    if (this._uniformBuffer) {
      this._buildPipeline();
    }
  }

  prepare(): void {
    if (!this._context?.device) return;
    const device = this._context.device;
    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'FxaaPass.UBO',
        size: FXAA_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._sampler) {
      this._sampler = device.createSampler({
        label: 'FxaaPass.LinearSampler',
        minFilter: 'linear',
        magFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      });
    }
    if (!this._placeholderTex) {
      // 1×1 黑占位：setSource(null) 后 bindGroup 仍能建出来（execute 早退不画）
      this._placeholderTex = device.createTexture({
        label: 'FxaaPass.Placeholder',
        size: [1, 1, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      const zero: Uint8Array<ArrayBuffer> = new Uint8Array(4);
      device.queue.writeTexture(
        { texture: this._placeholderTex },
        zero,
        { bytesPerRow: 4, rowsPerImage: 1 },
        [1, 1, 1],
      );
      this._placeholderView = this._placeholderTex.createView({ label: 'FxaaPass.Placeholder.View' });
    }
    if (!this._bgl) {
      this._bgl = device.createBindGroupLayout({
        label: 'FxaaPass.BGL',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      });
    }
    if (!this._bindGroup && this._bgl && this._uniformBuffer && this._sampler) {
      this._rebuildBindGroup();
    }
    if (!this._pipeline) {
      this._buildPipeline();
    }
  }

  private _rebuildBindGroup(): void {
    if (!this._context?.device || !this._bgl || !this._uniformBuffer || !this._sampler) return;
    const view = this._sourceView ?? this._placeholderView;
    if (!view) return;
    this._bindGroup = this._context.device.createBindGroup({
      label: 'FxaaPass.BG',
      layout: this._bgl,
      entries: [
        { binding: 0, resource: { buffer: this._uniformBuffer } },
        { binding: 1, resource: view },
        { binding: 2, resource: this._sampler },
      ],
    });
  }

  private _buildPipeline(): void {
    if (!this._context?.device || !this._bgl) return;
    const device = this._context.device;
    const module = device.createShaderModule({
      label: 'FxaaPass.WGSL',
      code: FXAA_WGSL,
    });
    const layout = device.createPipelineLayout({
      label: 'FxaaPass.PL',
      bindGroupLayouts: [this._bgl],
    });
    this._pipeline = device.createRenderPipeline({
      label: 'FxaaPass.Pipeline',
      layout,
      vertex: { module, entryPoint: 'vs_main' },
      fragment: {
        module,
        entryPoint: 'fs_main',
        targets: [{ format: this._targetFormat }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time: number): void {
    // 无输入视图：早退不画（setSource(null) 即「关闭」）
    if (!this.show || !this._sourceView) return;
    if (!this._context?.device) return;
    if (!this._pipeline) this.prepare();
    if (!this._bindGroup) this._rebuildBindGroup();
    if (!this._pipeline || !this._uniformBuffer || !this._bindGroup) return;

    const w = this._sourceSize[0];
    const h = this._sourceSize[1];
    this._uboData[0] = w > 0 ? 1 / w : 1;
    this._uboData[1] = h > 0 ? 1 / h : 1;
    this._uboData[2] = 0;
    this._uboData[3] = 0;
    this._uboData[4] = Math.max(0, Math.min(1, this.subpixMix));
    this._uboData[5] = Math.max(1e-4, this.texelScale);
    this._uboData[6] = 0;
    this._uboData[7] = 0;
    this._uboData[8] = Math.max(0, this.contrastThreshold);
    this._uboData[9] = Math.max(0, this.dirThreshold);
    this._uboData[10] = Math.max(0, this.relativeThreshold);
    this._uboData[11] = 0;
    this._context.device.queue.writeBuffer(this._uniformBuffer, 0, this._uboData);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [
        {
          view: target,
          // 重绘整幅（非叠加）：先清屏
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, this._bindGroup);
    pass.draw(3);
    pass.end();
  }

  destroy(): void {
    this._uniformBuffer?.destroy();
    this._uniformBuffer = null;
    this._placeholderTex?.destroy();
    this._placeholderTex = null;
    this._placeholderView = null;
    this._sampler = null;
    this._sourceView = null;
    this._pipeline = null;
    this._bindGroup = null;
    this._bgl = null;
  }
}

export default FxaaPass;

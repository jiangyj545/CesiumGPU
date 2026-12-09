import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from '../effect/EffectManager';
import type { Context } from '../renderer/Context';
import type { Camera } from '../scene/Camera';

/**
 * OutlineHaloPass - 结构熵描边（任务包 D，2026-12-05）。
 *
 * 读 GBuffer 的法线（`rgba16float`，xyz 世界空间法线、w 标记）与深度
 * （`depth32float`）做屏幕空间边缘检测，并用 **3×3 邻域法线方向分布的香农熵**
 * 调制光晕强度——熵高 = 多个朝向的结构交汇（楼角、屋脊、设备密集处）→ 光晕更强：
 *
 *   edge = max(Sobel(相对线性深度), 法线夹角)          // 两类边缘取大
 *   H    = −Σ pᵢ·log₂ pᵢ，pᵢ = 3×3 邻域内法线落在八分体 bin i 的占比（8 bin，H ∈ [0, 3]）
 *   halo = edge × (baseHalo + entropyWeight × H / 3) × intensity
 *   out  = rgba(color.rgb × halo × color.a, halo × color.a)   // 预乘 alpha 叠加
 *
 * 深度用 `textureLoad` + 整数像素坐标读（depth32float 不能线性采样），再经
 * `D = B / (d + A)`（A = proj[10]、B = proj[14]，WebGPU 裁剪空间 z ∈ [0,1]）线性化，
 * 边缘判据用相对深度跳变，对相机距离不敏感。法线用 `textureSampleLevel`（线性采样器）。
 *
 * **TAA 抖动感知**：G-Buffer 是抖动投影渲染的——像素 i 中心存的是未抖动位置 i + 0.5 + j
 * 处的内容（j = 本帧抖动，像素、y 向下）。直接按像素网格做 Sobel，描边会随相位在相邻像素
 * 间整体平移，被 TAA 的静止邻域盒拒绝（117 页实测冻结后仍逐帧翻转）。故本 pass 的全部
 * G-Buffer 采样都还原到「未抖动内容坐标」：content = fragCoord.xy − j，j 由
 * `setCameraJitter` 经 uniform 的 halo.zw 下发；(0,0)（TAA 关 / 非时域帧）时逐位退化为
 * 引入前实现。scene 层特效必须在 TAA resolve 之前输出与相位无关的描边。
 *
 * 数据源（惰性）：`setGbuffer(viewer.scene.gbufferPass)` 后每帧 `execute` 时才取
 * `textures.normalView / depthView`，视图身份变化（画布 resize 重建 GBuffer）才重建
 * bind group；任一视图为 null 时挂 1×1 占位纹理并早退不画。占位的深度纹理必须是
 * 深度格式（`depth32float`）：BGL 的 `sampleType: 'depth'` 只接受深度格式，`r32float`
 * 视图绑上去会触发校验错误。
 *
 * 挂载：`IPass` + `TargetFormatAware`，`scene.effects.add(outline)`（Effect 协议：
 * 画在透明合成之后、同一 encoder 内，此时 GBuffer 纹理仍完整）。
 *
 * ```ts
 * const outline = new OutlineHaloPass(viewer.context, { intensity: 1.5 });
 * outline.setGbuffer(viewer.scene.gbufferPass);
 * viewer.scene.effects.add(outline);
 * ```
 */

/** 描边参数 UBO 字节数：edges(16) + halo(16) + color(16) + screen(16) + proj(16)。 */
export const OUTLINE_HALO_UNIFORM_BYTES = 80;
/** 法线方向量化 bin 数（八分体：x/y/z 符号的 2³ 组合）。 */
export const OUTLINE_ENTROPY_BINS = 8;

export interface OutlineHaloOptions {
  /** 描边颜色（线性 RGB，0–1）。缺省青色 (0.25, 0.95, 1.0)。 */
  color?: [number, number, number];
  /** 描边不透明度（0–1）。缺省 0.9。 */
  alpha?: number;
  /** 强度倍率（≥ 0）。缺省 1。 */
  intensity?: number;
  /** 深度边缘阈值：3×3 Sobel 相对线性深度跳变（≥ 0）。缺省 0.02（2%）。 */
  depthThreshold?: number;
  /** 法线边缘阈值：1 − cos(夹角)（≥ 0）。缺省 0.3（约 39°）。 */
  normalThreshold?: number;
  /** 邻域采样步长（像素，≥ 1）。缺省 1。 */
  radiusPx?: number;
  /** 光晕基线（edge 为 1、熵为 0 时的强度）。缺省 0.4。 */
  baseHalo?: number;
  /** 熵权重：满熵（3 bit）时的额外强度。缺省 0.6。 */
  entropyWeight?: number;
}

/** 可提供 GBuffer 纹理视图的最小结构（`GBufferPass` 满足它）。 */
export interface GBufferTextureSource {
  readonly textures: {
    normalView: GPUTextureView;
    depthView: GPUTextureView;
  };
}

/** 一帧解析出的 GBuffer 视图（任一为 null = 不可用）。 */
export interface GBufferViews {
  normalView: GPUTextureView;
  depthView: GPUTextureView;
}

const DEFAULT_COLOR: [number, number, number] = [0.25, 0.95, 1.0];

function finiteOr(v: number | undefined, fallback: number): number {
  return v !== undefined && Number.isFinite(v) ? v : fallback;
}

/**
 * 法线方向量化到八分体 bin：`4·(x>0) + 2·(y>0) + (z>0)`，共 8 个 bin
 * （WGSL `normalBin` 同式）。
 */
export function normalOctantBin(nx: number, ny: number, nz: number): number {
  return (nx > 0 ? 4 : 0) + (ny > 0 ? 2 : 0) + (nz > 0 ? 1 : 0);
}

/** 香农熵（bit）：`H = −Σ p·log₂ p`，pᵢ = countsᵢ / Σcounts。计数全零 → 0。 */
export function shannonEntropyBits(counts: ArrayLike<number>): number {
  let total = 0;
  for (let i = 0; i < counts.length; i++) {
    if (!Number.isFinite(counts[i]) || counts[i] < 0) {
      throw new RangeError(`shannonEntropyBits: 计数须为 ≥ 0 的有限数，收到 counts[${i}] = ${counts[i]}`);
    }
    total += counts[i];
  }
  if (total <= 0) return 0;
  let h = 0;
  for (let i = 0; i < counts.length; i++) {
    if (counts[i] <= 0) continue;
    const p = counts[i] / total;
    h -= p * Math.log2(p);
  }
  return h;
}

/**
 * 3×3 邻域法线方向的结构熵（bit；WGSL `computeStructureEntropy` 同式）。
 * `normals` = 9 个法线的 xyz 交错（27 个数）；零长度法线（unlit / 背景）不计入；
 * 全部不计入 → 0。
 */
export function computeStructureEntropy(normals: ArrayLike<number>): number {
  if (normals.length < 27) {
    throw new RangeError(`computeStructureEntropy: 需要 9 个法线（27 个分量），收到 ${normals.length}`);
  }
  const counts = new Array<number>(OUTLINE_ENTROPY_BINS).fill(0);
  for (let i = 0; i < 9; i++) {
    const x = normals[i * 3];
    const y = normals[i * 3 + 1];
    const z = normals[i * 3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new RangeError(`computeStructureEntropy: 法线 ${i} 含非有限数`);
    }
    if (x * x + y * y + z * z < 0.5) continue;
    counts[normalOctantBin(x, y, z)] += 1;
  }
  return shannonEntropyBits(counts);
}

/**
 * 结构熵描边 WGSL。uniform 全部 vec4（两种 vec2 对齐规则下布局一致）。
 * 绑定：@0 uniform（边缘阈值等）、@1 法线纹理、@2 深度纹理、@3 线性采样器。
 */
export const OUTLINE_HALO_WGSL = /* wgsl */`
// OutlineHalo：GBuffer 深度 / 法线边缘 + 3×3 邻域法线方向熵调制光晕
struct OutlineParams {
  edges  : vec4<f32>,   // x = depthThreshold, y = normalThreshold, z = radiusPx, w = intensity
  halo   : vec4<f32>,   // x = baseHalo, y = entropyWeight, zw = 本帧 TAA 抖动 (jx, jy)（像素、y 向下；(0,0) = 未抖动）
  color  : vec4<f32>,   // rgb + alpha
  screen : vec4<f32>,   // x = width, y = height, z = 1/width, w = 1/height
  proj   : vec4<f32>,   // x = proj[10] (A), y = proj[14] (B), zw 未用
}

@group(0) @binding(0) var<uniform> outlineParams : OutlineParams;
@group(0) @binding(1) var outlineNormalTex : texture_2d<f32>;
@group(0) @binding(2) var outlineDepthTex : texture_depth_2d;
@group(0) @binding(3) var outlineSampler : sampler;

struct OutlineVsOut {
  @builtin(position) pos : vec4<f32>,
  @location(0)       uv  : vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> OutlineVsOut {
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(2.0, 0.0),
    vec2<f32>(0.0, 2.0),
  );
  var out: OutlineVsOut;
  // uv(0,0) = 屏幕左上 = NDC(−1, +1)：uv → NDC 竖直翻转 1 − 2·uv.y
  out.pos = vec4<f32>(uvs[vid].x * 2.0 - 1.0, 1.0 - uvs[vid].y * 2.0, 0.0, 1.0);
  out.uv  = uvs[vid];
  return out;
}

// 深度纹理值 → 视轴深度（归一化单位）：WebGPU 裁剪空间 z ∈ [0,1]，D = B / (d + A)
fn outlineLinearDepth(d: f32) -> f32 {
  return outlineParams.proj.y / (d + outlineParams.proj.x);
}

// 深度采样：内容坐标（未抖动连续像素坐标）→ 2×2 双线性。
// depth32float 不能线性采样，只能 textureLoad：先在纹素序号空间求 g = 内容坐标 − 0.5，
// 再对 floor / frac 做 2×2 加权。j = (0,0) 时 g 为整数、frac = 0、权重 (1,0,0,0)，
// 与旧实现 textureLoad(px) 逐位相同（TAA 关 / 非时域帧必须走这条）。
// 9 次邻域深度采样变 36 次 load：该 pass 只在挂载页运行，是可接受的代价。
fn sampleDepthAt(g: vec2<f32>) -> f32 {
  let size = vec2<i32>(outlineParams.screen.xy);
  let hi = size - vec2<i32>(1);
  let lo = vec2<i32>(0);
  let i0 = vec2<i32>(floor(g));
  let f = g - floor(g);
  let d00 = textureLoad(outlineDepthTex, clamp(i0, lo, hi), 0);
  let d10 = textureLoad(outlineDepthTex, clamp(i0 + vec2<i32>(1, 0), lo, hi), 0);
  let d01 = textureLoad(outlineDepthTex, clamp(i0 + vec2<i32>(0, 1), lo, hi), 0);
  let d11 = textureLoad(outlineDepthTex, clamp(i0 + vec2<i32>(1, 1), lo, hi), 0);
  return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
}

// 法线方向量化：八分体 bin = 4·(x>0) + 2·(y>0) + (z>0)，共 8 个
fn normalBin(n: vec3<f32>) -> u32 {
  return select(0u, 4u, n.x > 0.0) + select(0u, 2u, n.y > 0.0) + select(0u, 1u, n.z > 0.0);
}

// 3×3 邻域法线方向的香农熵（bit，0…3）：H = −Σ p·log2 p；unlit / 背景（零法线）不计入。
// content = 未抖动内容坐标；法线用线性采样器，uv = 内容坐标 × 1/屏幕尺寸（j = 0 时与旧实现
// 按纹素中心 uv 采样逐位相同）。
fn computeStructureEntropy(content: vec2<f32>, stepPx: i32) -> f32 {
  var counts = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  var total = 0.0;
  for (var j: i32 = -1; j <= 1; j = j + 1) {
    for (var i: i32 = -1; i <= 1; i = i + 1) {
      let delta = vec2<f32>(f32(i), f32(j)) * f32(stepPx);
      let n = textureSampleLevel(outlineNormalTex, outlineSampler, (content + delta) * outlineParams.screen.zw, 0.0).xyz;
      if (dot(n, n) < 0.5) { continue; }
      counts[normalBin(n)] = counts[normalBin(n)] + 1.0;
      total = total + 1.0;
    }
  }
  if (total < 1.0) { return 0.0; }
  var h = 0.0;
  for (var k: u32 = 0u; k < 8u; k = k + 1u) {
    let p = counts[k] / total;
    if (p > 0.0) { h = h - p * log2(p); }
  }
  return h;
}

@fragment
fn fs_main(in: OutlineVsOut) -> @location(0) vec4<f32> {
  // 内容坐标：像素 i 中心存的是未抖动位置 i + 0.5 + j 的内容（j = 本帧抖动，像素、y 向下，
  // 来自 halo.zw）；本片元按未抖动像素中心 in.pos.xy 定位，「内容落在本片元」= in.pos.xy − j。
  // j = (0,0) 时 content = in.pos.xy（整数 + 0.5），全部采样逐位退化到旧像素网格。
  let jitter = outlineParams.halo.zw;
  let content = in.pos.xy - jitter;
  let dC = sampleDepthAt(content - vec2<f32>(0.5));
  let nC = textureSampleLevel(outlineNormalTex, outlineSampler, content * outlineParams.screen.zw, 0.0).xyz;
  // 背景（深度 clear = 1）/ unlit（零法线）：无结构信息，不描边
  if (dC >= 1.0 || dot(nC, nC) < 0.5) {
    return vec4<f32>(0.0);
  }
  let zC = outlineLinearDepth(dC);
  let stepPx = max(1, i32(round(outlineParams.edges.z)));
  // 8 邻域：相对线性深度（背景按「无穷远」= +1 处理 → 轮廓边缘）与法线夹角
  var sobelX = 0.0;
  var sobelY = 0.0;
  var normalMax = 0.0;
  for (var j: i32 = -1; j <= 1; j = j + 1) {
    for (var i: i32 = -1; i <= 1; i = i + 1) {
      if (i == 0 && j == 0) { continue; }
      let delta = vec2<f32>(f32(i), f32(j)) * f32(stepPx);
      let dQ = sampleDepthAt(content - vec2<f32>(0.5) + delta);
      let relQ = select(1.0, (outlineLinearDepth(dQ) - zC) / zC, dQ < 1.0);
      // 3×3 Sobel 权重（i = 列 dx、j = 行 dy）；4 = 单侧权重和，使 |G| ≈ 相对跳变
      let wx = f32(i) * select(1.0, 2.0, j == 0);
      let wy = f32(j) * select(1.0, 2.0, i == 0);
      sobelX = sobelX + wx * relQ;
      sobelY = sobelY + wy * relQ;
      let nQ = textureSampleLevel(outlineNormalTex, outlineSampler, (content + delta) * outlineParams.screen.zw, 0.0).xyz;
      if (dot(nQ, nQ) >= 0.5) {
        normalMax = max(normalMax, 1.0 - dot(normalize(nC), normalize(nQ)));
      }
    }
  }
  let sobelRel = (abs(sobelX) + abs(sobelY)) * 0.25;
  // 阈值下限 1e-6：smoothstep(edge0 == edge1) 会除零
  let depthT = max(outlineParams.edges.x, 1e-6);
  let normalT = max(outlineParams.edges.y, 1e-6);
  let depthEdge = smoothstep(depthT, depthT * 2.0, sobelRel);
  let normalEdge = smoothstep(normalT, normalT * 2.0, normalMax);
  let edge = max(depthEdge, normalEdge);
  if (edge <= 0.0) { return vec4<f32>(0.0); }
  // 结构熵：高熵 = 多朝向结构交汇 → 光晕更强
  let entropy = computeStructureEntropy(content, stepPx);
  let halo = edge * (outlineParams.halo.x + outlineParams.halo.y * (entropy / 3.0)) * outlineParams.edges.w;
  let a = clamp(halo, 0.0, 1.0) * outlineParams.color.a;
  return vec4<f32>(outlineParams.color.rgb * a, a);
}
`;

export class OutlineHaloPass implements IPass, TargetFormatAware {
  readonly label = 'OutlineHaloPass';
  /** TAA 分层：对 G-Buffer 法线 / 深度做 Sobel，深度边界是抖动的 → 在 TAA resolve 之前。 */
  readonly taaLayer = 'scene' as const;
  show = true;

  /** 描边颜色（线性 RGB）。 */
  color: [number, number, number];
  /** 描边不透明度（0–1）。 */
  alpha: number;
  /** 强度倍率（≥ 0）。 */
  intensity: number;
  /** 深度边缘阈值（相对线性深度）。 */
  depthThreshold: number;
  /** 法线边缘阈值（1 − cos）。 */
  normalThreshold: number;
  /** 邻域采样步长（像素）。 */
  radiusPx: number;
  /** 光晕基线。 */
  baseHalo: number;
  /** 熵权重。 */
  entropyWeight: number;

  private _context: Context | null;
  private _camera: Camera | null = null;
  /** 本帧 TAA 抖动（像素、y 向下）；(0,0) = 未抖动（TAA 关 / 非时域帧）。 */
  private _jitterX = 0;
  private _jitterY = 0;
  private _targetFormat: GPUTextureFormat = 'bgra8unorm';

  private _gbuffer: GBufferTextureSource | null = null;
  private _explicitViews: GBufferViews | null = null;

  private _uniformBuffer: GPUBuffer | null = null;
  private _uniformData = new Float32Array(new ArrayBuffer(OUTLINE_HALO_UNIFORM_BYTES));
  private _placeholderNormal: GPUTexture | null = null;
  private _placeholderDepth: GPUTexture | null = null;
  private _sampler: GPUSampler | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private _placeholderBindGroup: GPUBindGroup | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _pipeline: GPURenderPipeline | null = null;
  /** 上次建 bind group 时的视图身份（任一变化即重建）。 */
  private _lastNormalView: GPUTextureView | null = null;
  private _lastDepthView: GPUTextureView | null = null;
  private _destroyed = false;

  constructor(context: Context | null, options?: OutlineHaloOptions) {
    this._context = context;
    if (context?.preferredFormat) this._targetFormat = context.preferredFormat;
    const c = options?.color ?? DEFAULT_COLOR;
    if (c.length !== 3 || !c.every(Number.isFinite)) {
      throw new RangeError(`OutlineHaloPass: color 须为 3 个有限数，收到 ${JSON.stringify(c)}`);
    }
    this.color = [c[0], c[1], c[2]];
    this.alpha = finiteOr(options?.alpha, 0.9);
    this.intensity = finiteOr(options?.intensity, 1);
    this.depthThreshold = finiteOr(options?.depthThreshold, 0.02);
    this.normalThreshold = finiteOr(options?.normalThreshold, 0.3);
    this.radiusPx = finiteOr(options?.radiusPx, 1);
    this.baseHalo = finiteOr(options?.baseHalo, 0.4);
    this.entropyWeight = finiteOr(options?.entropyWeight, 0.6);
    this._validateParams();
  }

  private _validateParams(): void {
    const bad = (name: string, v: number, min: number, max: number): void => {
      if (!Number.isFinite(v) || v < min || v > max) {
        throw new RangeError(`OutlineHaloPass: ${name} 须在 [${min}, ${max}]，收到 ${v}`);
      }
    };
    bad('alpha', this.alpha, 0, 1);
    bad('intensity', this.intensity, 0, 16);
    bad('depthThreshold', this.depthThreshold, 0, 10);
    bad('normalThreshold', this.normalThreshold, 0, 2);
    bad('radiusPx', this.radiusPx, 1, 16);
    bad('baseHalo', this.baseHalo, 0, 4);
    bad('entropyWeight', this.entropyWeight, 0, 4);
  }

  /** 当前是否已有可用的 GBuffer 视图（非占位）。 */
  get hasSource(): boolean {
    return this._resolveViews() !== null;
  }

  /**
   * 设置 GBuffer 来源（通常是 `viewer.scene.gbufferPass`）。只存引用——视图在每帧
   * `execute` 时惰性读取，画布 resize 重建 GBuffer 后自动跟上。`null` = 摘除。
   */
  setGbuffer(gbuffer: GBufferTextureSource | null): void {
    this._gbuffer = gbuffer;
  }

  /** 直接指定法线 / 深度视图（任一为 null = 不可用，早退不画）；优先于 {@link setGbuffer}。 */
  setSources(normalView: GPUTextureView | null, depthView: GPUTextureView | null): void {
    this._explicitViews = normalView && depthView ? { normalView, depthView } : null;
  }

  /** IPass 可选协议：Scene 在 execute 前注入相机（取投影矩阵线性化深度）。 */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /**
   * TAA 抖动感知：Scene 每帧在渲染前下发本帧抖动（像素、y 向下），`null` = 未抖动。
   * 全部 G-Buffer 采样据此还原到「未抖动内容坐标」；`null` 时 (0,0)，逐位同引入前。
   */
  setCameraJitter(jitter: { x: number; y: number } | null): void {
    this._jitterX = finiteOr(jitter?.x, 0);
    this._jitterY = finiteOr(jitter?.y, 0);
  }

  /** TargetFormatAware：目标格式变更 → 只重建管线。 */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._destroyed || format === this._targetFormat) return;
    this._targetFormat = format;
    this._pipeline = null;
  }

  /** 幂等初始化（UBO / 采样器 / 占位纹理 / BGL / 占位 bind group / 管线）。 */
  prepare(): void {
    if (this._destroyed) return;
    this._prepare();
  }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time: number): void {
    if (this._destroyed || !this.show) return;
    this._prepare();
    const ctx = this._context;
    const pipeline = this._pipeline;
    if (!ctx || !pipeline || !this._uniformBuffer) return;

    const views = this._resolveViews();
    if (!views) {
      // 任一视图缺失：挂 1×1 占位并早退不画
      this._bindGroup = this._placeholderBindGroup;
      return;
    }
    this._bindGroup = this._syncBindGroup(ctx.device, views);

    const d = this._uniformData;
    d[0] = this.depthThreshold;  // edges @0
    d[1] = this.normalThreshold;
    d[2] = this.radiusPx;
    d[3] = this.intensity;
    d[4] = this.baseHalo;        // halo @16
    d[5] = this.entropyWeight;
    d[6] = this._jitterX;        // halo.zw = 本帧 TAA 抖动（像素、y 向下；0 = 未抖动）
    d[7] = this._jitterY;
    d[8] = this.color[0];        // color @32
    d[9] = this.color[1];
    d[10] = this.color[2];
    d[11] = this.alpha;
    const w = Math.max(1, ctx.drawingBufferWidth || 1);   // screen @48
    const h = Math.max(1, ctx.drawingBufferHeight || 1);
    d[12] = w;
    d[13] = h;
    d[14] = 1 / w;
    d[15] = 1 / h;
    // proj @64：A = proj[10]、B = proj[14]（列主序）；无相机时用 D = 1 / (1 − d) 的退化投影
    const proj = this._camera?.projectionMatrix.values;
    d[16] = proj ? proj[10] : -1;
    d[17] = proj ? proj[14] : 1;
    d[18] = 0;
    d[19] = 0;
    ctx.device.queue.writeBuffer(this._uniformBuffer, 0, d);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{
        view: target,
        loadOp: 'load',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this._bindGroup);
    pass.draw(3);
    pass.end();
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._uniformBuffer?.destroy();
    this._placeholderNormal?.destroy();
    this._placeholderDepth?.destroy();
    this._uniformBuffer = null;
    this._placeholderNormal = null;
    this._placeholderDepth = null;
    this._sampler = null;
    this._bgl = null;
    this._placeholderBindGroup = null;
    this._bindGroup = null;
    this._pipeline = null;
    this._lastNormalView = null;
    this._lastDepthView = null;
  }

  // ── Internals ─────────────────────────────────────────────────────────────

  /** 本帧的 GBuffer 视图：显式设置优先，其次惰性读 `gbuffer.textures`；任一缺失 → null。 */
  private _resolveViews(): GBufferViews | null {
    if (this._explicitViews) return this._explicitViews;
    const gb = this._gbuffer;
    if (!gb) return null;
    const t = gb.textures;
    if (!t || !t.normalView || !t.depthView) return null;
    return { normalView: t.normalView, depthView: t.depthView };
  }

  /** 视图身份变化才重建 bind group；返回本帧应挂的 bind group。 */
  private _syncBindGroup(device: GPUDevice, views: GBufferViews): GPUBindGroup | null {
    if (!this._bgl || !this._uniformBuffer || !this._sampler) return null;
    if (this._bindGroup && views.normalView === this._lastNormalView && views.depthView === this._lastDepthView) {
      return this._bindGroup;
    }
    this._bindGroup = device.createBindGroup({
      label: 'OutlineHaloPass.BindGroup',
      layout: this._bgl,
      entries: [
        { binding: 0, resource: { buffer: this._uniformBuffer } },
        { binding: 1, resource: views.normalView },
        { binding: 2, resource: views.depthView },
        { binding: 3, resource: this._sampler },
      ],
    });
    this._lastNormalView = views.normalView;
    this._lastDepthView = views.depthView;
    return this._bindGroup;
  }

  private _prepare(): void {
    const ctx = this._context;
    if (!ctx) return;
    const device = ctx.device;
    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'OutlineHaloPass.Uniforms',
        size: OUTLINE_HALO_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._sampler) {
      this._sampler = device.createSampler({
        label: 'OutlineHaloPass.LinearClamp',
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      });
    }
    if (!this._placeholderNormal) {
      this._placeholderNormal = device.createTexture({
        label: 'OutlineHaloPass.PlaceholderNormal',
        size: [1, 1, 1],
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING,
      });
    }
    if (!this._placeholderDepth) {
      // 深度绑定（sampleType 'depth'）只接受深度格式：r32float 视图会校验失败
      this._placeholderDepth = device.createTexture({
        label: 'OutlineHaloPass.PlaceholderDepth',
        size: [1, 1, 1],
        format: 'depth32float',
        usage: GPUTextureUsage.TEXTURE_BINDING,
      });
    }
    if (!this._bgl) {
      const FRAG = GPUShaderStage.FRAGMENT;
      this._bgl = device.createBindGroupLayout({
        label: 'OutlineHaloPass.BGL',
        entries: [
          { binding: 0, visibility: FRAG, buffer: { type: 'uniform' } },
          { binding: 1, visibility: FRAG, texture: { sampleType: 'float' } },
          { binding: 2, visibility: FRAG, texture: { sampleType: 'depth' } },
          { binding: 3, visibility: FRAG, sampler: { type: 'filtering' } },
        ],
      });
    }
    if (!this._placeholderBindGroup && this._bgl && this._uniformBuffer && this._placeholderNormal && this._placeholderDepth && this._sampler) {
      this._placeholderBindGroup = device.createBindGroup({
        label: 'OutlineHaloPass.PlaceholderBindGroup',
        layout: this._bgl,
        entries: [
          { binding: 0, resource: { buffer: this._uniformBuffer } },
          { binding: 1, resource: this._placeholderNormal.createView({ label: 'OutlineHaloPass.PlaceholderNormalView' }) },
          { binding: 2, resource: this._placeholderDepth.createView({ label: 'OutlineHaloPass.PlaceholderDepthView' }) },
          { binding: 3, resource: this._sampler },
        ],
      });
    }
    if (!this._pipeline && this._bgl) {
      const module = device.createShaderModule({ code: OUTLINE_HALO_WGSL, label: 'OutlineHaloPass.Module' });
      this._pipeline = device.createRenderPipeline({
        label: 'OutlineHaloPass.Pipeline',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
        vertex: { module, entryPoint: 'vs_main' },
        fragment: {
          module,
          entryPoint: 'fs_main',
          targets: [{
            format: this._targetFormat,
            // 预乘 alpha 叠加：着色器输出的 rgb 已乘 alpha
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
    }
  }
}

export default OutlineHaloPass;

import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from '../effect/EffectManager';
import type { Context } from '../renderer/Context';

/** 屏幕后期/传感器成像风格预设。 */
export type PostFilterPreset =
  | 'none'
  | 'thermal'
  | 'nightvision'
  | 'film'
  | 'tiltshift'
  | 'drone_osd'
  | 'cinematic_lut'
  | 'ssao_preview';

/** 自动曝光配置。 */
export interface AutoExposureOptions {
  /** 目标中间灰亮度（经典值 0.18）。 */
  targetKey?: number;
  /** 亮部适应速度（1/s）。 */
  adaptSpeedUp?: number;
  /** 暗部适应速度（1/s）。 */
  adaptSpeedDown?: number;
  minExposure?: number;
  maxExposure?: number;
}

/** 确定性线性同余伪随机数（用于 SSAO 采样核与旋转噪声）。 */
function lcg(seed: number): () => number {
  let state = (seed >>> 0) || 1;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

/**
 * 生成切线空间单位半球内 SSAO 采样核（长度 `sampleCount * 4` 便于直接写入 `array<vec4<f32>>`）。
 * 样本全部满足 `z >= 0`、`length <= 1` 且采用二次加速分布使更多样本聚集在原点附近。
 * 返回类型钉 `Float32Array<ArrayBuffer>`（TS 5.7 泛型 TypedArray）：可直接作
 * `queue.writeBuffer` 的 BufferSource 上传（SsaoPass 采样核 UBO）。
 */
export function generateSsaoKernel(sampleCount: number = 16, seed: number = 42): Float32Array<ArrayBuffer> {
  const n = Math.max(4, Math.min(64, Math.floor(sampleCount)));
  const rand = lcg(seed);
  const out = new Float32Array(n * 4);

  for (let i = 0; i < n; i++) {
    let x = rand() * 2 - 1;
    let y = rand() * 2 - 1;
    let z = rand(); // 严格上半球 [0, 1)
    const len = Math.hypot(x, y, z) || 1;
    x /= len;
    y /= len;
    z /= len;

    // 加速缩放：越靠前的样本越靠近核心
    const t = i / n;
    const scale = 0.1 + 0.9 * t * t;
    const mag = scale * (0.3 + 0.7 * rand());
    // 压扁系数：法线分量取平方根（z ∈ [0,1) → √z 更大？否——这里取 z 的 1.6 次幂把样本
    // 推向切平面（近地平线方向），因为楼群场景的遮蔽体几乎都在地平线方向（墙面、邻楼），
    // 朝天的样本在屏幕空间里只会落到更远的地面、永远测不到遮蔽（2026-12-04 真机 CPU 参考：
    // 均匀半球核贴墙 1 px 带平均 AO 0.85，压扁后同等样本数暗带明显加宽）。
    const flat = 1.6;

    out[i * 4 + 0] = x * mag;
    out[i * 4 + 1] = y * mag;
    out[i * 4 + 2] = Math.pow(z, flat) * mag;
    out[i * 4 + 3] = 0;
  }
  return out;
}

/**
 * 生成 `size × size` 的 SSAO 切线空间随机旋转向量（RGBA float32，z=0）。
 */
export function generateSsaoNoise(size: number = 4, seed: number = 1337): Float32Array {
  const s = Math.max(2, Math.min(16, Math.floor(size)));
  const rand = lcg(seed);
  const out = new Float32Array(s * s * 4);
  for (let i = 0; i < s * s; i++) {
    const angle = rand() * Math.PI * 2;
    out[i * 4 + 0] = Math.cos(angle);
    out[i * 4 + 1] = Math.sin(angle);
    out[i * 4 + 2] = 0;
    out[i * 4 + 3] = 1;
  }
  return out;
}

/**
 * 物理自动曝光纯函数：根据当前画面平均亮度平滑调节曝光倍率。
 * 亮场景降低曝光、暗场景提升曝光；对 0 / NaN / 负 dt 做安全钳制。
 */
export function computeAutoExposure(
  avgLuminance: number,
  currentExposure: number,
  dtSec: number,
  options?: AutoExposureOptions,
): number {
  const key = options?.targetKey ?? 0.18;
  const speedUp = options?.adaptSpeedUp ?? 2.5;
  const speedDown = options?.adaptSpeedDown ?? 1.2;
  const minExp = options?.minExposure ?? 0.25;
  const maxExp = options?.maxExposure ?? 4.0;

  const safeCur = Number.isFinite(currentExposure)
    ? Math.max(minExp, Math.min(maxExp, currentExposure))
    : 1.0;
  if (!Number.isFinite(avgLuminance) || !Number.isFinite(dtSec) || dtSec <= 0) {
    return safeCur;
  }

  const clampedLum = Math.max(1e-3, avgLuminance);
  const targetExposure = Math.max(minExp, Math.min(maxExp, key / clampedLum));
  const rate = targetExposure < safeCur ? speedUp : speedDown;
  const alpha = 1 - Math.exp(-Math.max(0, dtSec) * Math.max(0, rate));
  return safeCur + (targetExposure - safeCur) * alpha;
}

/**
 * 生成 3D LUT（`size × size × size × 4` RGBA Uint8Array）用于颜色分级与传感器成像风格映射。
 */
export function buildColorGradingLut(
  preset: PostFilterPreset,
  size: number = 16,
): Uint8Array {
  const n = Math.max(4, Math.min(32, Math.floor(size)));
  const out = new Uint8Array(n * n * n * 4);

  const clamp255 = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255)));

  for (let bz = 0; bz < n; bz++) {
    const b = bz / (n - 1);
    for (let gy = 0; gy < n; gy++) {
      const g = gy / (n - 1);
      for (let rx = 0; rx < n; rx++) {
        const r = rx / (n - 1);
        const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let or = r;
        let og = g;
        let ob = b;

        switch (preset) {
          case 'thermal': {
            // 铁红热成像调色板：深紫 → 橙红 → 亮黄 → 炽白
            or = Math.min(1, Math.max(0, luma * 1.85));
            og = Math.min(1, Math.max(0, (luma - 0.35) * 1.7));
            ob = Math.min(1, Math.max(0, luma < 0.35 ? 0.15 + luma * 1.2 : (luma - 0.75) * 4.0));
            break;
          }
          case 'nightvision': {
            // 绿荧光夜视仪增强暗部
            const boosted = Math.pow(luma, 0.75);
            or = boosted * 0.16;
            og = Math.min(1, boosted * 1.15);
            ob = boosted * 0.22;
            break;
          }
          case 'film': {
            // 胶片暖高光 + 轻微青暗部 + S 曲线对比
            const sCurve = (x: number) => x * x * (3 - 2 * x);
            or = Math.min(1, sCurve(r) * 1.04 + 0.02);
            og = Math.min(1, sCurve(g) * 1.0);
            ob = Math.min(1, sCurve(b) * 0.92 + 0.04 * (1 - luma));
            break;
          }
          case 'cinematic_lut': {
            // Teal & Orange 电影感色调分离
            or = Math.min(1, r * (0.94 + 0.18 * luma));
            og = Math.min(1, g * 0.99);
            ob = Math.min(1, b * (1.12 - 0.22 * luma));
            break;
          }
          default:
            break;
        }

        const idx = ((bz * n + gy) * n + rx) * 4;
        out[idx + 0] = clamp255(or);
        out[idx + 1] = clamp255(og);
        out[idx + 2] = clamp255(ob);
        out[idx + 3] = 255;
      }
    }
  }
  return out;
}

/** SSAO 屏幕空间环境光遮蔽 WGSL 着色器（深度+法线半球采样，uv→NDC 严格竖直翻转）。 */
export const SSAO_WGSL = /* wgsl */ `
struct SsaoParams {
  // x=radius, y=bias, z=intensity, w=sampleCount
  cfg: vec4<f32>,
  // x=invWidth, y=invHeight, z=near, w=far
  screen: vec4<f32>,
  kernel: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var<uniform> params: SsaoParams;
@group(0) @binding(1) var depthTex: texture_2d<f32>;
@group(0) @binding(2) var normalTex: texture_2d<f32>;
@group(0) @binding(3) var linSampler: sampler;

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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let centerDepth = textureSampleLevel(depthTex, linSampler, in.uv, 0.0).r;
  let nRaw = textureSampleLevel(normalTex, linSampler, in.uv, 0.0).xyz;
  if (length(nRaw) < 1e-4) {
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
  }
  let N = normalize(nRaw);
  let radius = params.cfg.x;
  let bias = params.cfg.y;
  let count = min(16u, u32(max(1.0, params.cfg.w)));
  var occlusion = 0.0;

  let hashAngle = fract(sin(dot(in.uv * 1024.0, vec2<f32>(12.9898, 78.233))) * 43758.5453) * 6.2831853;
  let ca = cos(hashAngle);
  let sa = sin(hashAngle);

  for (var i: u32 = 0u; i < count; i = i + 1u) {
    let k = params.kernel[i].xyz;
    let rx = k.x * ca - k.y * sa;
    let ry = k.x * sa + k.y * ca;
    let sampleUv = clamp(in.uv + vec2<f32>(rx, ry) * radius * params.screen.xy * 64.0, vec2<f32>(0.0), vec2<f32>(1.0));
    let sampleDepth = textureSampleLevel(depthTex, linSampler, sampleUv, 0.0).r;
    let dz = centerDepth - sampleDepth;
    let rangeCheck = smoothstep(0.0, 1.0, radius / max(abs(dz), 1e-5));
    if (dz > bias) {
      occlusion += rangeCheck * (0.5 + 0.5 * max(0.0, dot(N, normalize(vec3<f32>(rx, ry, max(0.1, k.z))))));
    }
  }
  let ao = clamp(1.0 - (occlusion / f32(count)) * params.cfg.z, 0.0, 1.0);
  return vec4<f32>(ao, ao, ao, 1.0);
}
`;

const PRESET_TO_ID: Record<PostFilterPreset, number> = {
  none: 0,
  thermal: 1,
  nightvision: 2,
  film: 3,
  tiltshift: 4,
  drone_osd: 5,
  cinematic_lut: 6,
  ssao_preview: 7,
};

/** 传感器成像与电影感屏幕叠加 WGSL（严格 16B vec4 对齐 + 正确的 uv→NDC 竖直翻转）。 */
export const SENSOR_POST_WGSL = /* wgsl */ `
struct SensorFxUniforms {
  // x=presetId, y=intensity, z=timeSec, w=exposure
  p0: vec4<f32>,
  // x=vignette, y=scanline, z=grain, w=focusCenterY
  p1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SensorFxUniforms;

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
  out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  out.uv = uv;
  return out;
}

fn hash21(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let preset = u32(u.p0.x + 0.5);
  let intensity = clamp(u.p0.y, 0.0, 1.0);
  if (preset == 0u || intensity <= 1e-4) {
    discard;
  }

  let uv = in.uv;
  let centered = uv - vec2<f32>(0.5, 0.5);
  let dist = length(centered);
  let vig = smoothstep(0.32, 0.78, dist) * u.p1.x;
  let noise = (hash21(floor(uv * 512.0) + vec2<f32>(u.p0.z * 37.0, u.p0.z * 19.0)) - 0.5) * u.p1.z;
  let scan = sin(uv.y * 420.0 + u.p0.z * 4.0) * 0.5 + 0.5;

  var color = vec3<f32>(0.0);
  var alpha = 0.0;

  if (preset == 1u) {
    // 红外热成像：暖色梯度染色 + 测温十字准星 + 轻微噪声
    let grad = clamp(1.0 - dist * 1.15 + noise * 0.6, 0.0, 1.0);
    color = mix(vec3<f32>(0.22, 0.05, 0.35), vec3<f32>(1.0, 0.58, 0.08), grad);
    let crossX = step(abs(centered.y), 0.002) * step(abs(centered.x), 0.035);
    let crossY = step(abs(centered.x), 0.0014) * step(abs(centered.y), 0.05);
    let reticle = max(crossX, crossY);
    color = mix(color, vec3<f32>(1.0, 0.96, 0.8), reticle);
    alpha = clamp(0.28 + vig * 0.45 + reticle * 0.65, 0.0, 0.9) * intensity;
  } else if (preset == 2u) {
    // 夜视仪：绿荧光 + 圆形目镜暗角 + 扫描线颗粒
    let scopeEdge = smoothstep(0.42, 0.52, dist);
    color = vec3<f32>(0.08, 0.82, 0.24) * (0.75 + 0.25 * scan + noise);
    color = mix(color, vec3<f32>(0.0, 0.04, 0.01), scopeEdge);
    alpha = clamp(0.24 + scopeEdge * 0.72 + u.p1.y * 0.08 * scan, 0.0, 0.95) * intensity;
  } else if (preset == 3u) {
    // 胶片风格：暖色高光压边 + 细腻胶片颗粒 + 上下宽银幕暗带
    let letterbox = step(0.43, abs(centered.y));
    color = mix(vec3<f32>(0.96, 0.82, 0.62) * (0.35 + noise), vec3<f32>(0.02, 0.02, 0.03), letterbox);
    alpha = clamp(0.14 + vig * 0.42 + letterbox * 0.85, 0.0, 0.95) * intensity;
  } else if (preset == 4u) {
    // 移轴微缩：焦平面上下柔和微光虚化提示
    let band = smoothstep(0.12, 0.44, abs(uv.y - u.p1.w));
    color = vec3<f32>(0.85, 0.92, 1.0) * 0.25;
    alpha = band * 0.48 * intensity;
  } else if (preset == 5u) {
    // 无人机图传 OSD：框线 + 中心准星 + 扫描线干扰
    let frameX = step(0.42, abs(centered.x)) * step(abs(centered.y), 0.40);
    let frameY = step(0.38, abs(centered.y)) * step(abs(centered.x), 0.44);
    let hudBorder = clamp(frameX * frameY, 0.0, 1.0);
    let tickH = step(abs(centered.y), 0.0018) * step(0.012, abs(centered.x)) * step(abs(centered.x), 0.055);
    let tickV = step(abs(centered.x), 0.0012) * step(0.018, abs(centered.y)) * step(abs(centered.y), 0.065);
    let hud = max(max(tickH, tickV), hudBorder * 0.5);
    color = mix(vec3<f32>(0.05, 0.22, 0.18), vec3<f32>(0.35, 1.0, 0.72), hud);
    alpha = clamp(hud * 0.85 + scan * u.p1.y * 0.14 + abs(noise) * 0.25, 0.0, 0.9) * intensity;
  } else if (preset == 6u) {
    // 电影感 Teal & Orange LUT 色调叠加
    color = mix(vec3<f32>(0.06, 0.34, 0.42), vec3<f32>(0.95, 0.56, 0.22), clamp(1.0 - uv.y, 0.0, 1.0));
    alpha = clamp(0.16 + vig * 0.35, 0.0, 0.75) * intensity;
  } else {
    // SSAO 轮廓暗角预览
    let aoMask = smoothstep(0.2, 0.85, dist);
    color = vec3<f32>(0.04, 0.06, 0.09);
    alpha = clamp(aoMask * 0.55 + u.p1.y * 0.05, 0.0, 0.85) * intensity;
  }

  return vec4<f32>(color * clamp(u.p0.w, 0.25, 4.0), alpha);
}
`;

export interface SensorPostEffectOptions {
  preset?: PostFilterPreset;
  intensity?: number;
  exposure?: number;
  vignette?: number;
  scanline?: number;
  grain?: number;
  focusCenterY?: number;
}

/**
 * SensorPostEffect - 可直接挂入 `scene.effects.add(...)` 的传感器成像 / 电影感全屏后期特效。
 * 支持红外热成像、夜视仪、胶片、移轴、无人机 OSD 图传、电影 LUT 与 SSAO 预览。
 */
export class SensorPostEffect implements IPass, TargetFormatAware {
  readonly label = 'SensorPostEffect';
  show = true;

  preset: PostFilterPreset;
  intensity: number;
  exposure: number;
  vignette: number;
  scanline: number;
  grain: number;
  focusCenterY: number;

  private readonly _context: Context | null;
  private _targetFormat: GPUTextureFormat = 'bgra8unorm';
  private _pipeline: GPURenderPipeline | null = null;
  private _uniformBuffer: GPUBuffer | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private readonly _uboData = new Float32Array(8);

  constructor(context: Context | null, options?: SensorPostEffectOptions) {
    this._context = context;
    if (context?.preferredFormat) {
      this._targetFormat = context.preferredFormat;
    }
    this.preset = options?.preset ?? 'none';
    this.intensity = options?.intensity ?? 1.0;
    this.exposure = options?.exposure ?? 1.0;
    this.vignette = options?.vignette ?? 0.65;
    this.scanline = options?.scanline ?? 0.5;
    this.grain = options?.grain ?? 0.18;
    this.focusCenterY = options?.focusCenterY ?? 0.5;
  }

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
        label: 'SensorPostEffect.UBO',
        size: 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._bgl) {
      this._bgl = device.createBindGroupLayout({
        label: 'SensorPostEffect.BGL',
        entries: [
          {
            binding: 0,
            visibility: GPUShaderStage.FRAGMENT,
            buffer: { type: 'uniform' },
          },
        ],
      });
    }
    if (!this._bindGroup) {
      this._bindGroup = device.createBindGroup({
        label: 'SensorPostEffect.BG',
        layout: this._bgl,
        entries: [{ binding: 0, resource: { buffer: this._uniformBuffer } }],
      });
    }
    if (!this._pipeline) {
      this._buildPipeline();
    }
  }

  private _buildPipeline(): void {
    if (!this._context?.device || !this._bgl) return;
    const device = this._context.device;
    const module = device.createShaderModule({
      label: 'SensorPostEffect.WGSL',
      code: SENSOR_POST_WGSL,
    });
    const layout = device.createPipelineLayout({
      label: 'SensorPostEffect.PL',
      bindGroupLayouts: [this._bgl],
    });
    this._pipeline = device.createRenderPipeline({
      label: 'SensorPostEffect.Pipeline',
      layout,
      vertex: { module, entryPoint: 'vs_main' },
      fragment: {
        module,
        entryPoint: 'fs_main',
        targets: [
          {
            format: this._targetFormat,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    if (!this.show || this.preset === 'none' || this.intensity <= 1e-4) return;
    if (!this._context?.device) return;
    if (!this._pipeline) this.prepare();
    if (!this._pipeline || !this._bindGroup || !this._uniformBuffer) return;

    this._uboData[0] = PRESET_TO_ID[this.preset] ?? 0;
    this._uboData[1] = Math.max(0, Math.min(1, this.intensity));
    this._uboData[2] = Number.isFinite(time) ? time : 0;
    this._uboData[3] = Math.max(0.25, Math.min(4.0, this.exposure));
    this._uboData[4] = Math.max(0, Math.min(1, this.vignette));
    this._uboData[5] = Math.max(0, Math.min(1, this.scanline));
    this._uboData[6] = Math.max(0, Math.min(1, this.grain));
    this._uboData[7] = Math.max(0.1, Math.min(0.9, this.focusCenterY));

    this._context.device.queue.writeBuffer(this._uniformBuffer, 0, this._uboData);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [
        {
          view: target,
          loadOp: 'load',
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
    this._pipeline = null;
    this._bindGroup = null;
    this._bgl = null;
  }
}

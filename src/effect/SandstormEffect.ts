import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from '../effect/EffectManager';
import type { Context } from '../renderer/Context';

/**
 * SandstormEffect - 沙尘暴全屏叠加（包 G，2026-12-05）。
 *
 * 范式照 `SensorPostEffect`：全屏三角形（uv→NDC 竖直翻转）、UBO 全 vec4、
 * alpha 混合 `src-alpha / one-minus-src-alpha`、`prepare()` 惰性建管线，
 * 经 `scene.effects.add(this)` 挂载（EffectManager 逐帧下发 `setTargetFormat`）。
 *
 * 画面由四层叠加（全部在片元着色器里解析计算，无纹理依赖）：
 *   1. 棕黄色调（`color`）：固定色底 + 逐像素颗粒抖动；
 *   2. 密度随时间脉动：`density · (0.8 + 0.2·sin(t·0.7))`，阵风来去；
 *   3. 风向斜纹：沿 `windDirDeg` 方向的行进波（`fract(dot(p, dir)·k − t·speed)`）
 *      取锐化后的窄带，叠加 2 层不同频率/速度错开做层次；
 *   4. 远处能见度衰减：`alpha` 随屏幕到地平线的距离平滑增厚（地平线带
 *      最浓，近地清晰），用 `smoothstep` 做「远处糊成一片」。
 *
 * 参数全部为公共字段，页面滑杆直接赋值即时生效（下一帧 execute 读取）。
 */

export interface SandstormEffectOptions {
  /** 总强度 0–1（0 = 不画）。默认 0.6。 */
  intensity?: number;
  /** 风向（度，0 = 自西向东 / 屏幕从左到右，逆时针为正）。默认 35。 */
  windDirDeg?: number;
  /** 沙尘颜色（线性 RGB 0–1）。默认棕黄 (0.78, 0.58, 0.32)。 */
  color?: [number, number, number];
  /** 沙尘密度 0–1（脉动中心值）。默认 0.55。 */
  density?: number;
  /** 地平线位置（uv.y，0 屏顶 1 屏底）；此处最浓。默认 0.42。 */
  horizonY?: number;
}

/** 沙尘暴 UBO 字节数：4 个 vec4<f32>。 */
export const SANDSTORM_UNIFORM_BYTES = 32;

/**
 * 沙尘暴 WGSL（全屏三角形 + uv→NDC 竖直翻转 + 四层叠加）。
 * 布局：p0 = (intensity, density, time, windRad)；p1 = (color.rgb, horizonY)。
 * 全 vec4 → 两种 vec2 对齐规则下布局一致（Chrome 157 守卫）。
 */
export const SANDSTORM_WGSL = /* wgsl */ `
struct SandstormUniforms {
  // x=intensity, y=density, z=timeSec, w=windRad
  p0: vec4<f32>,
  // x/y/z=color.rgb, w=horizonY
  p1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SandstormUniforms;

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

fn hash21(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);
}

fn vnoise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let w = f * f * (vec2<f32>(3.0) - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let intensity = clamp(u.p0.x, 0.0, 1.0);
  if (intensity <= 1e-4) {
    discard;
  }
  let uv = in.uv;
  let t = u.p0.z;
  let density = clamp(u.p0.y, 0.0, 1.0);
  let windDir = vec2<f32>(cos(u.p0.w), sin(u.p0.w));

  // ── 2. 密度脉动：阵风来去（主 0.7 Hz + 次级 0.23 Hz 调制）──────────────
  let pulse = 0.8 + 0.14 * sin(t * 4.4) + 0.06 * sin(t * 1.45 + 1.3);

  // ── 3. 风向斜纹：沿风向行进的窄带，两层不同频率/速度错开 ─────────────
  let along = dot(uv, windDir);
  let band1 = fract(along * 9.0 - t * 0.55);
  let band2 = fract(along * 23.0 - t * 1.1 + 0.37);
  let streak1 = smoothstep(0.0, 0.35, band1) * smoothstep(1.0, 0.65, band1);
  let streak2 = smoothstep(0.0, 0.5, band2) * smoothstep(1.0, 0.5, band2);

  // ── 颗粒噪声：两层值噪声（不同尺度 + 随时间平流） ───────────────────────
  let flow = windDir * t * vec2<f32>(0.18, 0.18);
  let n1 = vnoise(uv * vec2<f32>(140.0, 90.0) + flow * 60.0);
  let n2 = vnoise(uv * vec2<f32>(37.0, 23.0) + flow * 14.0 + vec2<f32>(7.7, 3.1));
  let grain = (n1 * 0.65 + n2 * 0.35);

  // ── 4. 远处能见度衰减：地平线带最浓，近地（屏底）清晰 ─────────────────
  let distH = abs(uv.y - u.p1.w);
  let haze = smoothstep(0.45, 0.0, distH);

  // ── 合成：颜色 = 基色 × (0.75 + 0.5·grain) 略带亮暗起伏 ──────────────────
  var col = u.p1.xyz * (0.75 + 0.5 * grain);
  // 斜纹提亮（细窄亮带，像被风卷起的沙脊）
  col = col + u.p1.xyz * (streak1 * 0.18 + streak2 * 0.10) * density;

  var alpha = density * pulse * (0.22 + 0.55 * haze);
  alpha = alpha * (0.72 + 0.28 * grain);
  alpha = alpha + (streak1 * 0.10 + streak2 * 0.06) * density * pulse;
  alpha = clamp(alpha, 0.0, 0.96) * intensity;
  return vec4<f32>(col, alpha);
}
`;

function clamp01(v: number, fallback: number): number {
  return Number.isFinite(v) ? (v < 0 ? 0 : v > 1 ? 1 : v) : fallback;
}

/**
 * 纯函数：沙尘 alpha（0–1）的 CPU 参考——与 WGSL `fs_main` 同一套公式，
 * 供单测对账与页面 metrics 文本显示（不做逐像素，只给几个采样点）。
 */
export function sandstormAlphaAt(
  uvX: number,
  uvY: number,
  time: number,
  intensity: number,
  density: number,
  windDirDeg: number,
  horizonY: number,
): number {
  const inten = clamp01(intensity, 0);
  const dens = clamp01(density, 0.55);
  const t = Number.isFinite(time) ? time : 0;
  const hz = Number.isFinite(horizonY) ? horizonY : 0.42;
  const rad = (windDirDeg * Math.PI) / 180;
  const windX = Math.cos(rad);
  const windY = Math.sin(rad);
  const pulse = 0.8 + 0.14 * Math.sin(t * 4.4) + 0.06 * Math.sin(t * 1.45 + 1.3);
  const along = uvX * windX + uvY * windY;
  const fract = (x: number) => x - Math.floor(x);
  const sstep = (e0: number, e1: number, x: number) => {
    const k = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
    return k * k * (3 - 2 * k);
  };
  const band1 = fract(along * 9 - t * 0.55);
  const band2 = fract(along * 23 - t * 1.1 + 0.37);
  const streak1 = sstep(0, 0.35, band1) * sstep(1, 0.65, band1);
  const streak2 = sstep(0, 0.5, band2) * sstep(1, 0.5, band2);
  const haze = sstep(0.45, 0, Math.abs(uvY - hz));
  let alpha = dens * pulse * (0.22 + 0.55 * haze);
  // 噪声项在 CPU 侧取期望 0.5（grain 均值），只对账确定性部分
  alpha = alpha * (0.72 + 0.28 * 0.5);
  alpha = alpha + (streak1 * 0.1 + streak2 * 0.06) * dens * pulse;
  return Math.min(0.96, Math.max(0, alpha)) * inten;
}

/**
 * SandstormEffect - 可直接挂入 `scene.effects.add(...)` 的沙尘暴全屏叠加特效。
 *
 * ```ts
 * const storm = new SandstormEffect(viewer.context, { intensity: 0.6, windDirDeg: 35 });
 * viewer.scene.effects.add(storm);
 * storm.intensity = 0.9;  // 滑杆即时生效
 * ```
 */
export class SandstormEffect implements IPass, TargetFormatAware {
  readonly label = 'SandstormEffect';
  show = true;

  intensity: number;
  windDirDeg: number;
  color: [number, number, number];
  density: number;
  horizonY: number;

  private readonly _context: Context | null;
  private _targetFormat: GPUTextureFormat = 'bgra8unorm';
  private _pipeline: GPURenderPipeline | null = null;
  private _uniformBuffer: GPUBuffer | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  // 8 个 f32 = 32 B，与 SANDSTORM_UNIFORM_BYTES 一致
  private readonly _uboData: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(SANDSTORM_UNIFORM_BYTES));

  constructor(context: Context | null, options?: SandstormEffectOptions) {
    this._context = context;
    if (context?.preferredFormat) {
      this._targetFormat = context.preferredFormat;
    }
    this.intensity = options?.intensity ?? 0.6;
    this.windDirDeg = options?.windDirDeg ?? 35;
    const c = options?.color ?? [0.78, 0.58, 0.32];
    this.color = [c[0], c[1], c[2]];
    this.density = options?.density ?? 0.55;
    this.horizonY = options?.horizonY ?? 0.42;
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
        label: 'SandstormEffect.UBO',
        size: SANDSTORM_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._bgl) {
      this._bgl = device.createBindGroupLayout({
        label: 'SandstormEffect.BGL',
        entries: [
          {
            binding: 0,
            visibility: GPUShaderStage.FRAGMENT,
            buffer: { type: 'uniform' },
          },
        ],
      });
    }
    if (!this._bindGroup && this._bgl && this._uniformBuffer) {
      this._bindGroup = device.createBindGroup({
        label: 'SandstormEffect.BG',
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
      label: 'SandstormEffect.WGSL',
      code: SANDSTORM_WGSL,
    });
    const layout = device.createPipelineLayout({
      label: 'SandstormEffect.PL',
      bindGroupLayouts: [this._bgl],
    });
    this._pipeline = device.createRenderPipeline({
      label: 'SandstormEffect.Pipeline',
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
    if (!this.show || this.intensity <= 1e-4) return;
    if (!this._context?.device) return;
    if (!this._pipeline) this.prepare();
    if (!this._pipeline || !this._uniformBuffer || !this._bindGroup) return;

    this._uboData[0] = Math.max(0, Math.min(1, this.intensity));
    this._uboData[1] = Math.max(0, Math.min(1, this.density));
    this._uboData[2] = Number.isFinite(time) ? time : 0;
    this._uboData[3] = (Number.isFinite(this.windDirDeg) ? this.windDirDeg : 0) * Math.PI / 180;
    this._uboData[4] = this.color[0];
    this._uboData[5] = this.color[1];
    this._uboData[6] = this.color[2];
    this._uboData[7] = Number.isFinite(this.horizonY) ? this.horizonY : 0.42;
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

export default SandstormEffect;

import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from '../effect/EffectManager';
import type { Context } from '../renderer/Context';
import type { Camera } from '../scene/Camera';

/**
 * ElecSphereEffect - 电弧球（包 G，2026-12-05）。
 *
 * 球面上 N 条**大圆弧**折线段批（line-list），随时间在顶点着色器里沿法向
 * 抖动，发光青紫色。所有弧一次性生成进一个顶点 buffer，一次 `draw` 画完。
 *
 * 几何：每条弧的两端点由种子 LCG 在单位球面上选点，沿**大圆**（球面与
 * 过球心平面的交线）插值 `segments` 段——比随机小线段更像「闪电沿球面爬」，
 * 且端点确定、可复现。顶点 `{ posNorm: vec3, phase: f32, arcId: f32 }`
 * = 20 B；line-list 每段 2 个顶点 → 顶点数 = `N × segments × 2`。
 *
 * 抖动：`pos + normal · sin(time·freq + phase + arcId·k) · jitterM`（normal 即
 * posNorm，球心在原点）。抖动量以**米**计，经 `_radius`（归一化 ECEF 球半径
 * ≈ 1）换算成世界单位：`jitterM / EARTH_SCALE`，再乘 `radius`——页面滑杆
 * 改 `jitterM` 即时生效，不需重建几何。
 *
 * 位置：球心由 `center`（归一化 ECEF）给定，顶点 buffer 存**相对球心**的偏移
 * （幅度 ~radius，f32 精度足够），片元着色器里加回 center；`viewProjectionMatrix`
 * 由 Scene 在 execute 前经 `updateCamera` 注入（同 `CfdGeoSlice`）。
 *
 * 已知限制：WebGPU `line-list` 线宽固定 1 px（无可编程线宽），发光感靠
 * alpha + 亮色补；Effect 协议无深度附件，不做深度测试。
 */

export interface ElecSphereEffectOptions {
  /** 弧条数 N（≥1）。默认 48。 */
  arcs?: number;
  /** 每条弧的折线段数（≥1）。默认 24。 */
  segments?: number;
  /** LCG 种子（0 视为 1）。默认 7。 */
  seed?: number;
  /** 球半径（归一化 ECEF 单位，1 ≈ 6378 km）。默认 0.012（≈ 77 km）。 */
  radius?: number;
  /** 球心（归一化 ECEF）。默认武汉附近地表上方。 */
  center?: [number, number, number];
  /** 顶点抖动幅度（米）。默认 1800。 */
  jitterM?: number;
  /** 抖动频率（Hz）。默认 2.2。 */
  freq?: number;
  /** 弧线颜色（线性 RGB）。默认发光青紫 (0.5, 0.85, 1.0)。 */
  color?: [number, number, number];
  /** 弧线透明度 0–1。默认 0.9。 */
  opacity?: number;
}

/** 每顶点浮点数：[posNorm.xyz, phase, arcId] = 20 B。 */
export const ELEC_FLOATS_PER_VERTEX = 5;
/** 顶点字节步长。 */
export const ELEC_VERTEX_BYTES = ELEC_FLOATS_PER_VERTEX * 4;
/** UBO 字节数：mat4x4(viewProj) + vec4(centerRadius) + vec4(colorOpacity) + vec4(params) = 112 B。 */
export const ELEC_UNIFORM_BYTES = 112;
/** 地球半径（米），与 Camera.EARTH_SCALE 同值——抖动米 → 归一化单位换算用。 */
export const EARTH_SCALE_M = 6378137;

/**
 * 确定性 LCG（Numerical Recipes 常数）：返回 [0, 1) 的伪随机函数。
 * 种子 0 被视为 1（全零状态会卡死在 0）。
 */
export function makeLcg(seed: number): () => number {
  let state = (Math.floor(seed) >>> 0) || 1;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

/**
 * 球面均匀随机点（LCG）：z ∈ [−1, 1]、方位角 ∈ [0, 2π)，再投到单位球。
 * 返回 `[x, y, z]`。
 */
export function randomSpherePoint(rand: () => number, out: [number, number, number] = [0, 0, 0]): [number, number, number] {
  const z = rand() * 2 - 1;
  const phi = rand() * Math.PI * 2;
  const r = Math.sqrt(Math.max(0, 1 - z * z));
  out[0] = r * Math.cos(phi);
  out[1] = r * Math.sin(phi);
  out[2] = z;
  return out;
}

/**
 * 沿大圆从 `a` 到 `b`（单位向量）插值参数 `t ∈ [0, 1]`：
 * `p = (a·sin((1−t)ω) + b·sin(tω)) / sin(ω)`，`ω = acos(a·b)`。
 * a ≈ b（ω → 0）时退化为归一化 lerp；a ≈ −b（ω → π，大圆不唯一）时
 * 沿任意与 a 正交的方向走——两者都是测度零事件，仅为数值安全兜底。
 */
export function slerpUnit(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
  t: number,
  out: [number, number, number] = [0, 0, 0],
): [number, number, number] {
  const dot = Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
  const omega = Math.acos(dot);
  if (omega < 1e-6) {
    out[0] = a[0] + (b[0] - a[0]) * t;
    out[1] = a[1] + (b[1] - a[1]) * t;
    out[2] = a[2] + (b[2] - a[2]) * t;
  } else {
    const so = Math.sin(omega);
    const ka = Math.sin((1 - t) * omega) / so;
    const kb = Math.sin(t * omega) / so;
    out[0] = a[0] * ka + b[0] * kb;
    out[1] = a[1] * ka + b[1] * kb;
    out[2] = a[2] * ka + b[2] * kb;
  }
  const len = Math.hypot(out[0], out[1], out[2]) || 1;
  out[0] /= len;
  out[1] /= len;
  out[2] /= len;
  return out;
}

/**
 * 生成 N 条大圆弧的 line-list 顶点数据（交错 `[posNorm.xyz, phase, arcId]`）。
 * 纯函数、确定性：同 `(arcs, segments, seed)` 两次调用逐位一致。
 * 顶点数 = `arcs × segments × 2`。
 */
export function buildElecArcs(arcs: number, segments: number, seed: number): Float32Array<ArrayBuffer> {
  const n = Math.max(1, Math.floor(arcs));
  const seg = Math.max(1, Math.floor(segments));
  const rand = makeLcg(seed);
  const vertexCount = n * seg * 2;
  const data = new Float32Array(new ArrayBuffer(vertexCount * ELEC_FLOATS_PER_VERTEX * 4));
  const a: [number, number, number] = [0, 0, 0];
  const b: [number, number, number] = [0, 0, 0];
  const p0: [number, number, number] = [0, 0, 0];
  const p1: [number, number, number] = [0, 0, 0];
  let vi = 0;
  for (let arc = 0; arc < n; arc++) {
    randomSpherePoint(rand, a);
    randomSpherePoint(rand, b);
    // 避免大圆不唯一的对径点（ω → π）：把 b 往 a 拉一点
    if (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < -0.98) {
      b[0] = a[0] + 0.1;
      b[1] = a[1] + 0.1;
      b[2] = a[2] + 0.1;
    }
    const phase = rand() * Math.PI * 2;
    for (let s = 0; s < seg; s++) {
      const t0 = s / seg;
      const t1 = (s + 1) / seg;
      slerpUnit(a, b, t0, p0);
      slerpUnit(a, b, t1, p1);
      // 段起点
      data[vi++] = p0[0];
      data[vi++] = p0[1];
      data[vi++] = p0[2];
      data[vi++] = phase;
      data[vi++] = arc;
      // 段终点
      data[vi++] = p1[0];
      data[vi++] = p1[1];
      data[vi++] = p1[2];
      data[vi++] = phase;
      data[vi++] = arc;
    }
  }
  return data;
}

/**
 * 电弧球 WGSL：顶点沿法向按 `sin(time·freq + phase + arcId)` 抖动，
 * 加回球心后经 viewProj 投影；片元输出青紫色 + alpha。
 * 布局：viewProj @0（64 B）、centerRadius @64、colorOpacity @80、params @96，共 112 B。
 */
export const ELEC_SPHERE_WGSL = /* wgsl */ `
struct ElecUniforms {
  viewProj: mat4x4<f32>,
  // x/y/z=center, w=radius
  centerRadius: vec4<f32>,
  // x/y/z=color.rgb, w=opacity
  colorOpacity: vec4<f32>,
  // x=jitterNorm (米→归一化), y=freq, z=time, w=arcCount
  params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ElecUniforms;

struct VsIn {
  @location(0) posNorm: vec3<f32>,
  @location(1) phase: f32,
  @location(2) arcId: f32,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) along: f32,
  @location(1) arcId: f32,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
  let wob = sin(u.params.z * u.params.y + in.phase + in.arcId * 1.7) * u.params.x;
  let local = in.posNorm * u.centerRadius.w + in.posNorm * wob;
  let world = local + u.centerRadius.xyz;
  var out: VsOut;
  out.pos = u.viewProj * vec4<f32>(world, 1.0);
  out.along = in.phase;
  out.arcId = in.arcId;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  // 每条弧亮度略有差异（arcId 做微调制），让弧线不呆板
  let flicker = 0.82 + 0.18 * sin(in.arcId * 2.399963 + u.params.z * 9.0);
  let alpha = clamp(u.colorOpacity.w * flicker, 0.0, 1.0);
  return vec4<f32>(u.colorOpacity.rgb * flicker, alpha);
}
`;

function validatePositive(name: string, v: number): number {
  if (!Number.isFinite(v)) {
    throw new Error(`ElecSphereEffect: ${name} 须为有限数，got ${v}`);
  }
  return v;
}

/**
 * ElecSphereEffect - 可挂入 `scene.effects.add(...)` 的电弧球特效。
 *
 * ```ts
 * const elec = new ElecSphereEffect(viewer.context, { arcs: 48, segments: 24, radius: 0.012 });
 * viewer.scene.effects.add(elec);   // Scene 自动注入相机（updateCamera）
 * elec.jitterM = 3000;             // 滑杆即时生效
 * elec.setArcs(96);                // 改弧数 → 重建顶点 buffer
 * ```
 */
export class ElecSphereEffect implements IPass, TargetFormatAware {
  readonly label = 'ElecSphereEffect';
  show = true;

  arcs: number;
  segments: number;
  /** LCG 种子（只读：改种子 = 新建实例）。 */
  readonly seed: number;
  radius: number;
  center: [number, number, number];
  jitterM: number;
  freq: number;
  color: [number, number, number];
  opacity: number;

  private readonly _context: Context | null;
  private _camera: Camera | null = null;
  private _targetFormat: GPUTextureFormat = 'bgra8unorm';
  private _vertexBuffer: GPUBuffer | null = null;
  private _vertexCount = 0;
  private _uniformBuffer: GPUBuffer | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private _pipeline: GPURenderPipeline | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _destroyed = false;
  /** 顶点数据 [posNorm.xyz, phase, arcId]×N（f32，CPU 端 f64 计算后写入）；setArcs / setSegments 后重建。 */
  private _vertices: Float32Array<ArrayBuffer> = new Float32Array(0);
  private readonly _uniformData: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(ELEC_UNIFORM_BYTES));

  constructor(context: Context | null, options?: ElecSphereEffectOptions) {
    this._context = context;
    if (context?.preferredFormat) this._targetFormat = context.preferredFormat;
    this.arcs = Math.max(1, Math.floor(validatePositive('arcs', options?.arcs ?? 48)));
    this.segments = Math.max(1, Math.floor(validatePositive('segments', options?.segments ?? 24)));
    this.seed = Math.floor(validatePositive('seed', options?.seed ?? 7));
    const radius = validatePositive('radius', options?.radius ?? 0.012);
    if (radius <= 0) {
      throw new Error(`ElecSphereEffect: radius 须 > 0，got ${radius}`);
    }
    this.radius = radius;
    const c = options?.center ?? [-0.2305, 0.4943, 0.8371];
    if (![c[0], c[1], c[2]].every(Number.isFinite)) {
      throw new Error(`ElecSphereEffect: center 须为有限数，got ${JSON.stringify(c)}`);
    }
    this.center = [c[0], c[1], c[2]];
    this.jitterM = Math.max(0, validatePositive('jitterM', options?.jitterM ?? 1800));
    this.freq = Math.max(0, validatePositive('freq', options?.freq ?? 2.2));
    const col = options?.color ?? [0.5, 0.85, 1.0];
    this.color = [col[0], col[1], col[2]];
    this.opacity = Number.isFinite(options?.opacity) ? Math.max(0, Math.min(1, options!.opacity!)) : 0.9;

    this._vertices = buildElecArcs(this.arcs, this.segments, this.seed);
    this._vertexCount = this._vertices.length / ELEC_FLOATS_PER_VERTEX;
    // 静态部分预填
    const d = this._uniformData;
    d[16] = this.center[0];
    d[17] = this.center[1];
    d[18] = this.center[2];
    d[19] = this.radius;
    d[20] = this.color[0];
    d[21] = this.color[1];
    d[22] = this.color[2];
    d[23] = this.opacity;
  }

  /** 当前顶点数据（f32，交错 [posNorm.xyz, phase, arcId]）；只读。 */
  get vertices(): Readonly<Float32Array<ArrayBuffer>> {
    return this._vertices;
  }

  /** 当前顶点数 = arcs × segments × 2。 */
  get vertexCount(): number {
    return this._vertexCount;
  }

  /** IPass 可选协议：Scene 在 execute 前注入相机。 */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /** 设置弧数（≥1，取整）；非法值抛错不改状态。下次 prepare 重建顶点。 */
  setArcs(arcs: number): void {
    if (!Number.isFinite(arcs) || arcs < 1) {
      throw new Error(`ElecSphereEffect: arcs 须为 ≥ 1 的有限数，got ${arcs}`);
    }
    this.arcs = Math.floor(arcs);
    this._rebuildVertices();
  }

  /** 设置每弧段数（≥1，取整）；非法值抛错不改状态。下次 prepare 重建顶点。 */
  setSegments(segments: number): void {
    if (!Number.isFinite(segments) || segments < 1) {
      throw new Error(`ElecSphereEffect: segments 须为 ≥ 1 的有限数，got ${segments}`);
    }
    this.segments = Math.floor(segments);
    this._rebuildVertices();
  }

  /** TargetFormatAware：目标格式变更 → 只重建管线。 */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._destroyed || format === this._targetFormat) return;
    this._targetFormat = format;
    this._pipeline = null;
  }

  /** 幂等初始化（顶点 / UBO / BGL / bindGroup / 管线）。 */
  prepare(): void {
    if (this._destroyed) return;
    const ctx = this._context;
    if (!ctx) return;
    const device = ctx.device;
    if (!this._vertexBuffer) {
      this._vertexBuffer = device.createBuffer({
        label: 'ElecSphereEffect.Vertices',
        size: Math.max(16, this._vertices.byteLength),
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(this._vertexBuffer, 0, this._vertices);
    }
    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'ElecSphereEffect.Uniforms',
        size: ELEC_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._bgl) {
      this._bgl = device.createBindGroupLayout({
        label: 'ElecSphereEffect.BGL',
        entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        ],
      });
    }
    if (!this._bindGroup && this._bgl && this._uniformBuffer) {
      this._bindGroup = device.createBindGroup({
        label: 'ElecSphereEffect.BindGroup',
        layout: this._bgl,
        entries: [{ binding: 0, resource: { buffer: this._uniformBuffer } }],
      });
    }
    if (!this._pipeline && this._bgl) {
      const module = device.createShaderModule({ code: ELEC_SPHERE_WGSL, label: 'ElecSphereEffect.Module' });
      this._pipeline = device.createRenderPipeline({
        label: 'ElecSphereEffect.Pipeline',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
        vertex: {
          module,
          entryPoint: 'vs_main',
          buffers: [{
            arrayStride: ELEC_VERTEX_BYTES,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },  // posNorm
              { shaderLocation: 1, offset: 12, format: 'float32' },   // phase
              { shaderLocation: 2, offset: 16, format: 'float32' },   // arcId
            ],
          }],
        },
        fragment: {
          module,
          entryPoint: 'fs_main',
          targets: [{
            format: this._targetFormat,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'line-list', cullMode: 'none' },
      });
    }
  }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    if (this._destroyed || !this.show) return;
    this.prepare();
    const ctx = this._context;
    const pipeline = this._pipeline;
    const bindGroup = this._bindGroup;
    const vertexBuffer = this._vertexBuffer;
    const uniformBuffer = this._uniformBuffer;
    if (!ctx || !pipeline || !bindGroup || !vertexBuffer || !uniformBuffer) return;
    // 无相机 = 无投影矩阵，画出来没有意义
    if (!this._camera) return;

    const d = this._uniformData;
    d.set(this._camera.viewProjectionMatrix.values, 0); // viewProj @ offset 0
    // 公共字段改动即时生效（radius / center / color / opacity 都可热改）
    d[16] = this.center[0];
    d[17] = this.center[1];
    d[18] = this.center[2];
    d[19] = this.radius;
    d[20] = this.color[0];
    d[21] = this.color[1];
    d[22] = this.color[2];
    d[23] = this.opacity;
    // params: jitterNorm（米 → 归一化 ECEF 单位）、freq、time、arcCount
    d[24] = this.jitterM / EARTH_SCALE_M;
    d[25] = this.freq;
    d[26] = Number.isFinite(time) ? time : 0;
    d[27] = this.arcs;
    ctx.device.queue.writeBuffer(uniformBuffer, 0, d);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{
        view: target,        // swap-chain，叠加在已合成的场景之上
        loadOp: 'load',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.setVertexBuffer(0, vertexBuffer);
    pass.draw(this._vertexCount);
    pass.end();
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._vertexBuffer?.destroy();
    this._uniformBuffer?.destroy();
    this._vertexBuffer = null;
    this._uniformBuffer = null;
    this._bgl = null;
    this._pipeline = null;
    this._bindGroup = null;
    this._camera = null;
  }

  // ── Internals ─────────────────────────────────────────────────────────────

  private _rebuildVertices(): void {
    this._vertexBuffer?.destroy();
    this._vertexBuffer = null;
    this._vertices = buildElecArcs(this.arcs, this.segments, this.seed);
    this._vertexCount = this._vertices.length / ELEC_FLOATS_PER_VERTEX;
  }
}

export default ElecSphereEffect;

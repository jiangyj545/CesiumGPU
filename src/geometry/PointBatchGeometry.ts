import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from '../effect/EffectManager';
import type { Context } from '../renderer/Context';
import { Camera } from '../scene/Camera';

/**
 * PointBatchGeometry - 百万级点精灵，单 draw call（任务包 D，2026-12-05）。
 *
 * WebGPU `point-list` 的 `maxPointSize` 缺省 1.0 且多数实现不支持更大，所以用
 * **quad instancing**：一个共享的 6 顶点 quad 顶点缓冲（`corner ∈ {−1,1}²`）+ 一个
 * 每实例 28 B 的实例缓冲，`drawIndexed(6, count)` 一次画完全部点。
 *
 * 实例布局（7 个 32 位字 = 28 B，`POINT_BATCH_WORDS_PER_INSTANCE`）：
 *
 * | 字 | 偏移 | 字段        | 格式        |
 * |----|------|-------------|-------------|
 * | 0-2| 0    | center      | float32x3   | 归一化 ECEF（地球赤道半径 = 1）
 * | 3  | 12   | sizePx      | float32     | 参考距离处的基准尺寸（设备像素）
 * | 4  | 16   | color       | uint32      | rgba8 打包 `r | g<<8 | b<<16 | a<<24`（WGSL `unpack4x8unorm`）
 * | 5  | 20   | pickId      | uint32      | 预留（本包不做拾取，着色器不读）
 * | 6  | 24   | —           | （填充）     |
 *
 * 顶点着色器：`center` 经 `viewProj` 投到裁剪空间，`corner × sizePx × (2/w, 2/h)`
 * 偏移 NDC 并乘 `clip.w`——透视除法后恒为 `sizePx` 个像素。尺寸衰减
 * `sizePx = clamp(basePx · refDist / dist, minPx, maxPx)`（`dist` = 相机到点的距离，
 * CPU 侧同式见 {@link pointSizePx}）。地平线剔除：球面近似下只有
 * `dot(center, camPos) > |center|²` 的点落在可见帽内，其余（以及相机背后的点）
 * 顶点被挪到裁剪体外，整块 quad 被裁掉，不穿透地球。
 *
 * 挂载方式同 `CfdGeoSlice`：`IPass` + `TargetFormatAware`，`scene.effects.add(batch)`，
 * Scene 每帧经 `updateCamera` 注入相机（`viewProjectionMatrix` + `position`）。
 * Effect 协议只给颜色目标、无深度附件——点不做深度测试，靠地平线剔除保证不
 * 穿透地球。
 *
 * ```ts
 * const batch = new PointBatchGeometry(viewer.context, { capacity: 1_000_000, refDistM: 4_000_000 });
 * batch.addPoints(positions, colors, 3);            // 增量追加
 * batch.setPoints(records.subarray(0, n * 7), 0);   // 或整段写入预打包的实例记录
 * viewer.scene.effects.add(batch);
 * ```
 */

/** 每实例 32 位字数（center 3 + sizePx 1 + color 1 + pickId 1 + 填充 1）。 */
export const POINT_BATCH_WORDS_PER_INSTANCE = 7;
/** 每实例字节数。 */
export const POINT_BATCH_INSTANCE_BYTES = POINT_BATCH_WORDS_PER_INSTANCE * 4;
/** 共享 quad 的顶点数（两个三角形，各带独立角点）。 */
export const POINT_BATCH_QUAD_VERTICES = 6;
/** 相机 UBO 字节数：viewProj(64) + camPos(16) + viewport(16) + params(16)。 */
export const POINT_BATCH_UNIFORM_BYTES = 112;
/** 缺省容量（点数）。 */
const DEFAULT_CAPACITY = 4096;
/** 缺省基准尺寸（设备像素）。 */
const DEFAULT_BASE_PX = 3;

/** 6 个 quad 顶点的角点 (x, y) ∈ {−1, 1}²：两个三角形 (0,1,2) 与 (3,4,5)。 */
const QUAD_CORNERS: ReadonlyArray<readonly [number, number]> = [
  [-1, -1], [1, -1], [1, 1],
  [-1, -1], [1, 1], [-1, 1],
];

/**
 * 点精灵 WGSL。uniform 全部 vec4 / mat4x4（两种 vec2 对齐规则下布局一致，
 * 见 tests/shaders/uniformLayoutSweep.spec.ts）。
 */
export const POINT_BATCH_WGSL = /* wgsl */`
// PointBatch：quad instancing 点精灵。像素尺寸 = clamp(basePx · refDist / dist, minPx, maxPx)。
struct PointBatchUniforms {
  viewProj : mat4x4<f32>,   // @0   camera.viewProjectionMatrix（列主序）
  camPos   : vec4<f32>,     // @64  相机位置（归一化 ECEF，xyz；w 未用）
  viewport : vec4<f32>,     // @80  x = width(px), y = height(px), z = 2/width, w = 2/height
  params   : vec4<f32>,     // @96  x = refDist（归一化）, y = minPx, z = maxPx, w = opacity
}

@group(0) @binding(0) var<uniform> pb : PointBatchUniforms;

struct QuadVertex {
  @location(0) corner : vec2<f32>,
}

struct PointInstance {
  @location(1) center : vec3<f32>,
  @location(2) sizePx : f32,
  @location(3) color  : u32,
  @location(4) pickId : u32,
}

struct PointVsOut {
  @builtin(position) pos    : vec4<f32>,
  @location(0)       color  : vec4<f32>,
  @location(1)       corner : vec2<f32>,
}

@vertex
fn vs_main(q: QuadVertex, inst: PointInstance) -> PointVsOut {
  var out: PointVsOut;
  out.color = vec4<f32>(0.0);
  out.corner = q.corner;
  let clip = pb.viewProj * vec4<f32>(inst.center, 1.0);
  // 地平线剔除（球面近似）：dot(center, camPos) > |center|² 的点才在可见帽内；
  // 相机背后（clip.w ≤ 0）同样丢弃——顶点挪到裁剪体外，整块 quad 被裁掉。
  if (clip.w <= 0.0 || dot(inst.center, pb.camPos.xyz) <= dot(inst.center, inst.center)) {
    out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    return out;
  }
  let rgba = unpack4x8unorm(inst.color);
  // 尺寸衰减：dist 与 refDist 同为归一化单位，比值无量纲
  let dist = max(length(inst.center - pb.camPos.xyz), 1e-9);
  let sizePx = clamp(inst.sizePx * pb.params.x / dist, pb.params.y, pb.params.z);
  // 像素 → NDC（viewport.zw = 2/w, 2/h），乘 clip.w 使透视除法后恒为 sizePx 像素
  out.pos = vec4<f32>(clip.xy + q.corner * sizePx * pb.viewport.zw * clip.w, clip.z, clip.w);
  out.color = vec4<f32>(rgba.rgb, rgba.a * pb.params.w);
  return out;
}

@fragment
fn fs_main(in: PointVsOut) -> @location(0) vec4<f32> {
  // 软边圆点：r ≤ 0.55 实心，0.55–1 线性淡出
  let alpha = in.color.a * (1.0 - smoothstep(0.55, 1.0, length(in.corner)));
  if (alpha <= 0.004) { discard; }
  return vec4<f32>(in.color.rgb, alpha);
}
`;

/** {@link PointBatchGeometry} 构造选项（全部可选）。 */
export interface PointBatchOptions {
  /** 初始容量（点数，≥ 1）。超出时按需增长。缺省 4096。 */
  capacity?: number;
  /** 尺寸衰减的参考距离（米）：该距离处点的屏幕尺寸 = basePx。缺省 4,000 km。 */
  refDistM?: number;
  /** 尺寸衰减下限（设备像素，≥ 0）。缺省 1。 */
  minPx?: number;
  /** 尺寸衰减上限（设备像素，≥ minPx）。缺省 8。 */
  maxPx?: number;
  /** 全局透明度倍率（0–1）。缺省 1。 */
  opacity?: number;
}

function finiteOr(v: number | undefined, fallback: number): number {
  return v !== undefined && Number.isFinite(v) ? v : fallback;
}

/**
 * rgba（各分量 0–1，越界钳住）→ rgba8 打包的 u32：`r | g<<8 | b<<16 | a<<24`
 * （与 WGSL `unpack4x8unorm` 互逆：低 8 位 = r）。
 */
export function packPointColor(r: number, g: number, b: number, a: number): number {
  const toByte = (c: number): number => {
    if (!Number.isFinite(c)) throw new RangeError(`packPointColor: 颜色分量须为有限数，收到 ${c}`);
    return Math.round(Math.min(1, Math.max(0, c)) * 255);
  };
  return (toByte(r) | (toByte(g) << 8) | (toByte(b) << 16) | (toByte(a) << 24)) >>> 0;
}

/** rgba8 打包的 u32 → `[r, g, b, a]`（各分量 0–1，按 8 位量化）。 */
export function unpackPointColor(packed: number): [number, number, number, number] {
  const p = packed >>> 0;
  return [(p & 255) / 255, ((p >>> 8) & 255) / 255, ((p >>> 16) & 255) / 255, ((p >>> 24) & 255) / 255];
}

/**
 * 尺寸衰减（WGSL `vs_main` 同式）：`clamp(basePx · refDistM / distM, minPx, maxPx)`。
 * 关于距离严格单调不增（minPx / maxPx 钳位段除外）。
 */
export function pointSizePx(basePx: number, distM: number, refDistM: number, minPx: number, maxPx: number): number {
  if (!(distM > 0) || !Number.isFinite(distM)) {
    throw new RangeError(`pointSizePx: distM 须为正有限数，收到 ${distM}`);
  }
  if (!(refDistM > 0) || !Number.isFinite(refDistM)) {
    throw new RangeError(`pointSizePx: refDistM 须为正有限数，收到 ${refDistM}`);
  }
  if (!Number.isFinite(basePx)) {
    throw new RangeError(`pointSizePx: basePx 须为有限数，收到 ${basePx}`);
  }
  return Math.min(maxPx, Math.max(minPx, basePx * refDistM / distM));
}

export class PointBatchGeometry implements IPass, TargetFormatAware {
  readonly label = 'PointBatchGeometry';
  show = true;

  /** 尺寸衰减参考距离（米）。 */
  refDistM: number;
  /** 尺寸衰减下限（设备像素）。 */
  minPx: number;
  /** 尺寸衰减上限（设备像素）。 */
  maxPx: number;
  /** 全局透明度倍率（0–1）。 */
  opacity: number;

  private _context: Context | null;
  private _camera: Camera | null = null;
  private _targetFormat: GPUTextureFormat = 'bgra8unorm';

  /** CPU 侧实例记录暂存（7 字 / 实例，容量 × 7 字）。 */
  private _records: Float32Array<ArrayBuffer>;
  private _recordsU32: Uint32Array<ArrayBuffer>;
  private _capacity: number;
  private _count = 0;

  private _quadBuffer: GPUBuffer | null = null;
  private _indexBuffer: GPUBuffer | null = null;
  private _instanceBuffer: GPUBuffer | null = null;
  private _uniformBuffer: GPUBuffer | null = null;
  private _uniformData = new Float32Array(new ArrayBuffer(POINT_BATCH_UNIFORM_BYTES));
  private _bgl: GPUBindGroupLayout | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _pipeline: GPURenderPipeline | null = null;
  private _destroyed = false;

  constructor(context: Context | null, options?: PointBatchOptions) {
    this._context = context;
    if (context?.preferredFormat) this._targetFormat = context.preferredFormat;
    this.refDistM = finiteOr(options?.refDistM, 4_000_000);
    this.minPx = finiteOr(options?.minPx, 1);
    this.maxPx = finiteOr(options?.maxPx, 8);
    this.opacity = finiteOr(options?.opacity, 1);
    this._validateParams();
    const capacity = options?.capacity ?? DEFAULT_CAPACITY;
    if (!Number.isInteger(capacity) || capacity < 1) {
      throw new RangeError(`PointBatchGeometry: capacity 须为 ≥ 1 的整数，收到 ${options?.capacity}`);
    }
    this._capacity = capacity;
    this._records = new Float32Array(new ArrayBuffer(capacity * POINT_BATCH_WORDS_PER_INSTANCE * 4));
    this._recordsU32 = new Uint32Array(this._records.buffer);
  }

  /** 当前容量（点数）。 */
  get capacity(): number {
    return this._capacity;
  }

  /** 当前有效点数（下次 draw 的 instanceCount）。 */
  get count(): number {
    return this._count;
  }

  /** CPU 侧实例记录（只读视图，容量 × 7 字；布局见文件头表格）。 */
  get records(): Readonly<Float32Array<ArrayBuffer>> {
    return this._records;
  }

  /** 参考距离 / 像素上下限 / 透明度的合法性（构造与 setter 共用）。 */
  private _validateParams(): void {
    if (!(this.refDistM > 0) || !Number.isFinite(this.refDistM)) {
      throw new RangeError(`PointBatchGeometry: refDistM 须为正有限数，收到 ${this.refDistM}`);
    }
    if (!Number.isFinite(this.minPx) || this.minPx < 0) {
      throw new RangeError(`PointBatchGeometry: minPx 须为 ≥ 0 的有限数，收到 ${this.minPx}`);
    }
    if (!Number.isFinite(this.maxPx) || this.maxPx < this.minPx) {
      throw new RangeError(`PointBatchGeometry: maxPx 须为 ≥ minPx 的有限数，收到 ${this.maxPx}`);
    }
    if (!Number.isFinite(this.opacity) || this.opacity < 0 || this.opacity > 1) {
      throw new RangeError(`PointBatchGeometry: opacity 须在 [0, 1]，收到 ${this.opacity}`);
    }
  }

  /** 设置尺寸衰减参数（非法值抛错、不改状态）。 */
  setSizeAttenuation(refDistM: number, minPx: number, maxPx: number): void {
    if (!Number.isFinite(refDistM) || refDistM <= 0) {
      throw new RangeError(`PointBatchGeometry.setSizeAttenuation: refDistM 须为正有限数，收到 ${refDistM}`);
    }
    if (!Number.isFinite(minPx) || minPx < 0) {
      throw new RangeError(`PointBatchGeometry.setSizeAttenuation: minPx 须为 ≥ 0 的有限数，收到 ${minPx}`);
    }
    if (!Number.isFinite(maxPx) || maxPx < minPx) {
      throw new RangeError(`PointBatchGeometry.setSizeAttenuation: maxPx 须为 ≥ minPx 的有限数，收到 ${maxPx}`);
    }
    this.refDistM = refDistM;
    this.minPx = minPx;
    this.maxPx = maxPx;
  }

  /** 确保容量 ≥ n：增长时重建实例 buffer 并重传已有记录（不缩容）。 */
  setCapacity(n: number): void {
    if (!Number.isInteger(n) || n < 1) {
      throw new RangeError(`PointBatchGeometry.setCapacity: n 须为 ≥ 1 的整数，收到 ${n}`);
    }
    this._ensureCapacity(n, false);
  }

  /** 清空全部点（容量不变）。 */
  clear(): void {
    this._count = 0;
  }

  /** 设置有效点数（0 – 容量）；用于在已写入的记录上截取前 n 个。 */
  setCount(n: number): void {
    if (!Number.isInteger(n) || n < 0 || n > this._capacity) {
      throw new RangeError(`PointBatchGeometry.setCount: n 须为 [0, ${this._capacity}] 内的整数，收到 ${n}`);
    }
    this._count = n;
  }

  /**
   * 增量追加点：`positions` = 归一化 ECEF（xyz 交错，3 / 点）；`colors` = 每点
   * rgba（4 / 点，各 0–1）或已打包的 u32（1 / 点）；`sizes` = 基准尺寸（设备像素，
   * 标量或每点一个，缺省 3）；`pickIds` = 可选 u32（1 / 点）。非法入参抛错且不改
   * 状态。返回首个新点的索引。
   */
  addPoints(
    positions: ArrayLike<number>,
    colors: ArrayLike<number>,
    sizes?: ArrayLike<number> | number,
    pickIds?: ArrayLike<number>,
  ): number {
    const n = Math.floor(positions.length / 3);
    if (n < 1) throw new RangeError('PointBatchGeometry.addPoints: positions 至少含一个点（3 个分量）');
    const packed = colors.length === n;
    if (!packed && colors.length < n * 4) {
      throw new RangeError(`PointBatchGeometry.addPoints: colors 须为每点 4 个（rgba）或 1 个（打包 u32），收到 ${colors.length} / ${n} 点`);
    }
    const sizeArr = sizes === undefined || typeof sizes === 'number' ? null : sizes;
    if (sizeArr && sizeArr.length < n) {
      throw new RangeError(`PointBatchGeometry.addPoints: sizes 至少 ${n} 个，收到 ${sizeArr.length}`);
    }
    const basePx = typeof sizes === 'number' ? sizes : DEFAULT_BASE_PX;
    if (sizeArr === null && (!Number.isFinite(basePx) || basePx < 0)) {
      throw new RangeError(`PointBatchGeometry.addPoints: sizes 须为 ≥ 0 的有限数，收到 ${basePx}`);
    }
    if (pickIds && pickIds.length < n) {
      throw new RangeError(`PointBatchGeometry.addPoints: pickIds 至少 ${n} 个，收到 ${pickIds.length}`);
    }
    // Validate before mutate：先把全部输入过一遍
    for (let i = 0; i < n * 3; i++) {
      if (!Number.isFinite(positions[i])) {
        throw new RangeError(`PointBatchGeometry.addPoints: positions[${i}] 不是有限数（${positions[i]}）`);
      }
    }
    if (!packed) {
      for (let i = 0; i < n * 4; i++) {
        if (!Number.isFinite(colors[i])) {
          throw new RangeError(`PointBatchGeometry.addPoints: colors[${i}] 不是有限数（${colors[i]}）`);
        }
      }
    }
    if (sizeArr) {
      for (let i = 0; i < n; i++) {
        if (!Number.isFinite(sizeArr[i]) || sizeArr[i] < 0) {
          throw new RangeError(`PointBatchGeometry.addPoints: sizes[${i}] 须为 ≥ 0 的有限数（${sizeArr[i]}）`);
        }
      }
    }
    const first = this._count;
    this._ensureCapacity(first + n, true);
    const rec = this._records;
    const recU32 = this._recordsU32;
    const W = POINT_BATCH_WORDS_PER_INSTANCE;
    for (let i = 0; i < n; i++) {
      const o = (first + i) * W;
      rec[o] = positions[i * 3];
      rec[o + 1] = positions[i * 3 + 1];
      rec[o + 2] = positions[i * 3 + 2];
      rec[o + 3] = sizeArr ? sizeArr[i] : basePx;
      if (packed) {
        recU32[o + 4] = colors[i];
      } else {
        const c = i * 4;
        recU32[o + 4] = packPointColor(colors[c], colors[c + 1], colors[c + 2], colors[c + 3]);
      }
      recU32[o + 5] = pickIds ? pickIds[i] : 0;
      recU32[o + 6] = 0;
    }
    this._count = first + n;
    this._upload(first, n);
    return first;
  }

  /**
   * 整段写入预打包的实例记录（{@link records} 同布局：7 字 / 实例）到索引
   * `offset` 起；`count` 取 `max(count, offset + n)`（缩小用 {@link setCount}）。
   * 返回写入的点数 n。
   */
  setPoints(records: ArrayLike<number>, offset = 0): number {
    if (!Number.isInteger(offset) || offset < 0) {
      throw new RangeError(`PointBatchGeometry.setPoints: offset 须为 ≥ 0 的整数，收到 ${offset}`);
    }
    const n = Math.floor(records.length / POINT_BATCH_WORDS_PER_INSTANCE);
    if (n < 1) throw new RangeError('PointBatchGeometry.setPoints: records 至少含一条记录（7 个字）');
    for (let i = 0; i < n * POINT_BATCH_WORDS_PER_INSTANCE; i++) {
      if (!Number.isFinite(records[i])) {
        throw new RangeError(`PointBatchGeometry.setPoints: records[${i}] 不是有限数（${records[i]}）`);
      }
    }
    this._ensureCapacity(offset + n, true);
    const W = POINT_BATCH_WORDS_PER_INSTANCE;
    const rec = this._records;
    for (let i = 0; i < n * W; i++) rec[offset * W + i] = records[i];
    this._count = Math.max(this._count, offset + n);
    this._upload(offset, n);
    return n;
  }

  /**
   * 动态更新一段连续点的位置（xyz 交错，3 / 点），起始索引 `firstIndex`；只重传
   * 这一段实例记录（尺寸 / 颜色保持原值）。
   */
  updatePositions(positions: ArrayLike<number>, firstIndex = 0): void {
    const n = Math.floor(positions.length / 3);
    if (n < 1) throw new RangeError('PointBatchGeometry.updatePositions: positions 至少含一个点');
    if (!Number.isInteger(firstIndex) || firstIndex < 0 || firstIndex + n > this._count) {
      throw new RangeError(`PointBatchGeometry.updatePositions: 范围 [${firstIndex}, ${firstIndex + n}) 超出已有点数 ${this._count}`);
    }
    for (let i = 0; i < n * 3; i++) {
      if (!Number.isFinite(positions[i])) {
        throw new RangeError(`PointBatchGeometry.updatePositions: positions[${i}] 不是有限数（${positions[i]}）`);
      }
    }
    const W = POINT_BATCH_WORDS_PER_INSTANCE;
    const rec = this._records;
    for (let i = 0; i < n; i++) {
      const o = (firstIndex + i) * W;
      rec[o] = positions[i * 3];
      rec[o + 1] = positions[i * 3 + 1];
      rec[o + 2] = positions[i * 3 + 2];
    }
    this._upload(firstIndex, n);
  }

  /** IPass 可选协议：Scene 在 execute 前注入相机（viewProj / position / 视口每帧重传）。 */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /** TargetFormatAware：目标格式变更 → 只重建管线。 */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._destroyed || format === this._targetFormat) return;
    this._targetFormat = format;
    this._pipeline = null;
  }

  /** 幂等初始化（quad / 索引 / 实例 buffer / UBO / 管线 / bind group）。 */
  prepare(): void {
    if (this._destroyed) return;
    this._prepare();
  }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time: number): void {
    if (this._destroyed || !this.show || this._count === 0) return;
    this._prepare();
    const ctx = this._context;
    const uniformBuffer = this._uniformBuffer;
    const bindGroup = this._bindGroup;
    const pipeline = this._pipeline;
    if (!ctx || !uniformBuffer || !bindGroup || !pipeline) return;
    // 无相机 = 无投影矩阵，画出来没有意义
    if (!this._camera) return;

    const d = this._uniformData;
    d.set(this._camera.viewProjectionMatrix.values, 0); // viewProj @0
    const p = this._camera.position;
    d[16] = p.x;                                      // camPos @64
    d[17] = p.y;
    d[18] = p.z;
    d[19] = 1;
    const w = Math.max(1, ctx.drawingBufferWidth || 1);
    const h = Math.max(1, ctx.drawingBufferHeight || 1);
    d[20] = w;                                        // viewport @80
    d[21] = h;
    d[22] = 2 / w;
    d[23] = 2 / h;
    d[24] = this.refDistM / Camera.EARTH_SCALE;       // params @96（归一化）
    d[25] = this.minPx;
    d[26] = this.maxPx;
    d[27] = this.opacity;
    ctx.device.queue.writeBuffer(uniformBuffer, 0, d);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{
        view: target,        // 叠加在已合成的场景之上
        loadOp: 'load',
        storeOp: 'store',
      }],
    });
    this.draw(pass);
    pass.end();
  }

  /**
   * 把本批点画进一个已打开的渲染 pass（供调用方并入自己的 pass；`execute`
   * 内部也走这里）。要求 pass 的颜色目标格式与当前 `_targetFormat` 一致。
   */
  draw(pass: GPURenderPassEncoder): void {
    if (!this._pipeline || !this._bindGroup || !this._quadBuffer || !this._instanceBuffer || !this._indexBuffer) return;
    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, this._bindGroup);
    pass.setVertexBuffer(0, this._quadBuffer);
    pass.setVertexBuffer(1, this._instanceBuffer);
    pass.setIndexBuffer(this._indexBuffer, 'uint16');
    pass.drawIndexed(POINT_BATCH_QUAD_VERTICES, this._count);
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._quadBuffer?.destroy();
    this._indexBuffer?.destroy();
    this._instanceBuffer?.destroy();
    this._uniformBuffer?.destroy();
    this._quadBuffer = null;
    this._indexBuffer = null;
    this._instanceBuffer = null;
    this._uniformBuffer = null;
    this._bgl = null;
    this._bindGroup = null;
    this._pipeline = null;
  }

  // ── Internals ─────────────────────────────────────────────────────────────

  /** 容量不足时增长：`exact` = 精确到 n（setCapacity），否则按 2 倍向上取整。 */
  private _ensureCapacity(n: number, autoGrow: boolean): void {
    if (n <= this._capacity) return;
    let next = autoGrow ? Math.max(16, this._capacity * 2) : n;
    while (next < n) next *= 2;
    const records = new Float32Array(new ArrayBuffer(next * POINT_BATCH_WORDS_PER_INSTANCE * 4));
    records.set(this._records.subarray(0, this._count * POINT_BATCH_WORDS_PER_INSTANCE), 0);
    this._records = records;
    this._recordsU32 = new Uint32Array(records.buffer);
    this._capacity = next;
    if (this._context) {
      // 实例 buffer 重建后把已有记录整段重传
      this._instanceBuffer?.destroy();
      this._instanceBuffer = null;
      if (this._count > 0) {
        this._createInstanceBuffer(this._context.device);
        this._upload(0, this._count);
      }
    }
  }

  /** 把暂存记录 [first, first + n) 上传到实例 buffer 的同一段。 */
  private _upload(first: number, n: number): void {
    const ctx = this._context;
    if (!ctx) return;
    if (!this._instanceBuffer) this._createInstanceBuffer(ctx.device);
    const buffer = this._instanceBuffer;
    if (!buffer) return;
    const W = POINT_BATCH_WORDS_PER_INSTANCE;
    ctx.device.queue.writeBuffer(buffer, first * POINT_BATCH_INSTANCE_BYTES, this._records.subarray(first * W, (first + n) * W));
  }

  private _createInstanceBuffer(device: GPUDevice): void {
    this._instanceBuffer = device.createBuffer({
      label: 'PointBatchGeometry.Instances',
      size: this._capacity * POINT_BATCH_INSTANCE_BYTES,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
  }

  private _prepare(): void {
    const ctx = this._context;
    if (!ctx) return;
    const device = ctx.device;
    if (!this._quadBuffer) {
      const corners = new Float32Array(new ArrayBuffer(QUAD_CORNERS.length * 2 * 4));
      QUAD_CORNERS.forEach(([x, y], i) => { corners[i * 2] = x; corners[i * 2 + 1] = y; });
      this._quadBuffer = device.createBuffer({
        label: 'PointBatchGeometry.Quad',
        size: corners.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(this._quadBuffer, 0, corners);
    }
    if (!this._indexBuffer) {
      // 恒等索引 [0..5]：保持 drawIndexed(6, count) 的调用形态
      const indices = new Uint16Array(new ArrayBuffer(POINT_BATCH_QUAD_VERTICES * 2));
      for (let i = 0; i < POINT_BATCH_QUAD_VERTICES; i++) indices[i] = i;
      this._indexBuffer = device.createBuffer({
        label: 'PointBatchGeometry.Indices',
        size: indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(this._indexBuffer, 0, indices);
    }
    if (!this._instanceBuffer) this._createInstanceBuffer(device);
    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'PointBatchGeometry.Uniforms',
        size: POINT_BATCH_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._bgl) {
      this._bgl = device.createBindGroupLayout({
        label: 'PointBatchGeometry.BGL',
        entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        ],
      });
    }
    if (!this._bindGroup && this._bgl && this._uniformBuffer) {
      this._bindGroup = device.createBindGroup({
        label: 'PointBatchGeometry.BindGroup',
        layout: this._bgl,
        entries: [{ binding: 0, resource: { buffer: this._uniformBuffer } }],
      });
    }
    if (!this._pipeline && this._bgl) {
      const module = device.createShaderModule({ code: POINT_BATCH_WGSL, label: 'PointBatchGeometry.Module' });
      this._pipeline = device.createRenderPipeline({
        label: 'PointBatchGeometry.Pipeline',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
        vertex: {
          module,
          entryPoint: 'vs_main',
          buffers: [
            {
              // slot 0：共享 quad（每顶点 corner）
              arrayStride: 8,
              attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
            },
            {
              // slot 1：每实例 28 B（center 3 + sizePx 1 + color 1 + pickId 1 + 填充 1）
              arrayStride: POINT_BATCH_INSTANCE_BYTES,
              stepMode: 'instance',
              attributes: [
                { shaderLocation: 1, offset: 0, format: 'float32x3' },
                { shaderLocation: 2, offset: 12, format: 'float32' },
                { shaderLocation: 3, offset: 16, format: 'uint32' },
                { shaderLocation: 4, offset: 20, format: 'uint32' },
              ],
            },
          ],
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
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
    }
  }
}

export default PointBatchGeometry;

/**
 * PointCloudCollection – 场景层点云批次集合（`scene.pointClouds`），配套
 * `PointCloudPass`（`src/scene/passes/PointCloudPass.ts`）渲染。
 *
 * 大白话：3D Tiles 点云瓦片（pnts）解码后，转成「一批点」挂到这里；渲染 pass 每帧
 * 把可见批次画出来，画的时候会和场景里已有的不透明几何做深度测试（被山挡住就看不见）。
 *
 * 分层约定（`scripts/import-boundaries.json`）：本文件属于 `scene` 层，**不** import
 * `tileset` / `geometry` —— 批次只吃「已经是归一化 ECEF 中心 + 相对中心米制偏移」的
 * 记录（由 `tileset` 层的 `TilesetPrimitive.buildPointCloudRecords` 组装），GPU 资源由
 * {@link PointCloudBatch} 自己持有，渲染由 `PointCloudPass` 统一做。
 *
 * 数据布局（每点 16 字节，交 `PointCloudPass` 的顶点着色器按实例读取）：
 * - 位置：相对批次 `center` 的米制偏移（`float32 × 3`）——中心与相机都在归一化 ECEF
 *   里做 Sterbenz 精确相减（见 GPU 相机 UBO 的 `camHi` / `camLo`），米制小量级 f32
 *   不丢精度；
 * - 颜色：rgba8 打包 `u32`（`r | g<<8 | b<<16 | a<<24`，与 WGSL `unpack4x8unorm` 互逆）。
 */

import type { Context } from '../renderer/Context';

/** 归一化 ECEF 中心点（地球赤道半径 = 1；f64 JS 数值）。 */
export interface PointCloudCenter {
  x: number;
  y: number;
  z: number;
}

/** 一批点云的 CPU 侧记录（{@link PointCloudBatch} 构造入参）。 */
export interface PointCloudRecords {
  /** 相对 `center` 的米制位置（3 float / 点，长度 = 3 × 点数）。 */
  readonly positions: Float32Array;
  /** 每点 rgba8 打包颜色（`r | g<<8 | b<<16 | a<<24`，长度 = 点数）。 */
  readonly colors: Uint32Array;
  /** 包围球中心（归一化 ECEF，f64 数值；GPU 侧拆 hi/lo）。 */
  readonly center: PointCloudCenter;
  /** 包围球半径（米；视锥剔除用，GPU 里换算成归一化单位）。 */
  readonly radiusMeters: number;
}

/** `PointCloudBatch` 的可选渲染参数（缺省值见常量）。 */
export interface PointCloudBatchOptions {
  /** 固定像素尺寸（`attenuation = false` 时生效，设备像素，quad 半径）。缺省 2。 */
  pointSizePx?: number;
  /** 是否按距离衰减尺寸（`true` 时尺寸 = 该点几何误差的屏幕空间像素数，见下）。缺省 false。 */
  attenuation?: boolean;
  /**
   * 尺寸衰减的基准分辨率（米，通常取瓦片 `geometricError`）：衰减时点的像素尺寸 =
   * `baseResolution × viewportHeight × proj[1][1] / (2 × dist)`（与 SSE 公式同构，
   * 同 CesiumJS `PointCloudShading` 的 baseResolution 口径）。
   */
  baseResolutionMeters?: number;
  /** 尺寸衰减下限（设备像素）。缺省 1。 */
  minPointSizePx?: number;
  /** 尺寸衰减上限（设备像素）。缺省 64。 */
  maxPointSizePx?: number;
}

/** 缺省基准点尺寸（设备像素，quad 半径）。 */
export const POINT_CLOUD_DEFAULT_POINT_SIZE_PX = 2;
/** 尺寸衰减缺省下限（设备像素）。 */
export const POINT_CLOUD_DEFAULT_MIN_SIZE_PX = 1;
/** 尺寸衰减缺省上限（设备像素）。 */
export const POINT_CLOUD_DEFAULT_MAX_SIZE_PX = 64;
/** 每点实例记录字节数（位置 float32×3 + 颜色 uint32×1）。 */
export const POINT_CLOUD_INSTANCE_BYTES = 16;
/** 1 个归一化 ECEF 单位对应的米数（WGS84 赤道半径）。与 `Cartesian3.EARTH_RADIUS` 同值。 */
export const POINT_CLOUD_EARTH_RADIUS = 6378137.0;

function finiteOr(value: number | undefined, fallback: number): number {
  return value !== undefined && Number.isFinite(value) ? value : fallback;
}

/**
 * 一批点云（一个 pnts 瓦片 / 其后代内容）。
 *
 * - `show` 与包围球视锥剔除由 `PointCloudPass` 每帧判定；
 * - GPU 实例缓冲**惰性**创建（首次被可见绘制时）：构造只做 CPU 打包，不触 GPU——
 *   测试（无 GPU context）可直接构造，隐藏批次不占显存；
 * - `destroy()` 幂等：释放实例缓冲；之后 `show` 不再上屏。
 */
export class PointCloudBatch {
  /** 是否显示（`Tileset3D` 渲染集状态机每帧同步）。 */
  show = true;
  /** 固定像素尺寸（设备像素；`attenuation = false` 时生效）。 */
  pointSizePx: number;
  /** 是否按距离衰减（见 `PointCloudBatchOptions.attenuation`）。 */
  attenuation: boolean;
  /** 尺寸衰减基准分辨率（米）。 */
  baseResolutionMeters: number;
  /** 尺寸衰减下限（设备像素）。 */
  minPointSizePx: number;
  /** 尺寸衰减上限（设备像素）。 */
  maxPointSizePx: number;
  /** 点数。 */
  readonly pointCount: number;
  /** 包围球中心（归一化 ECEF）。 */
  readonly center: PointCloudCenter;
  /** 包围球半径（归一化单位 = 米 / 赤道半径；视锥剔除用）。 */
  readonly radius: number;

  private readonly _context: Context;
  /** 打包后的实例记录（点 × 16 字节）；首次上传 GPU 后释放。 */
  private _packed: ArrayBuffer | null;
  private _instanceBuffer: GPUBuffer | null = null;
  private _destroyed = false;

  /**
   * @param context 宿主渲染上下文（实例缓冲的创建 / 上传统一取其 `device`；构造期不访问）
   * @param records CPU 侧点记录（位置 / 颜色 / 中心 / 半径）
   * @param options 渲染参数（缺省见 `PointCloudBatchOptions`）
   * @throws RangeError 位置 / 颜色长度不一致、非有限坐标或半径非法
   */
  constructor(context: Context, records: PointCloudRecords, options?: PointCloudBatchOptions) {
    const positions = records.positions;
    const colors = records.colors;
    if (positions.length % 3 !== 0) {
      throw new RangeError(`PointCloudBatch: positions.length ${positions.length} 不是 3 的倍数`);
    }
    const count = positions.length / 3;
    if (colors.length !== count) {
      throw new RangeError(`PointCloudBatch: colors.length ${colors.length} ≠ 点数 ${count}`);
    }
    for (let i = 0; i < positions.length; i++) {
      if (!Number.isFinite(positions[i])) {
        throw new RangeError(`PointCloudBatch: positions[${i}] 不是有限数（${positions[i]}）`);
      }
    }
    const center = records.center;
    if (!Number.isFinite(center.x) || !Number.isFinite(center.y) || !Number.isFinite(center.z)) {
      throw new RangeError('PointCloudBatch: center 含非有限坐标');
    }
    const radiusMeters = records.radiusMeters;
    if (!Number.isFinite(radiusMeters) || radiusMeters < 0) {
      throw new RangeError(`PointCloudBatch: radiusMeters 非法（${radiusMeters}）`);
    }

    this._context = context;
    this.pointCount = count;
    this.center = { x: center.x, y: center.y, z: center.z };
    this.radius = Math.max(radiusMeters / POINT_CLOUD_EARTH_RADIUS, 1e-9);
    this.pointSizePx = finiteOr(options?.pointSizePx, POINT_CLOUD_DEFAULT_POINT_SIZE_PX);
    this.attenuation = options?.attenuation === true;
    this.baseResolutionMeters = Math.max(0, finiteOr(options?.baseResolutionMeters, 0));
    this.minPointSizePx = finiteOr(options?.minPointSizePx, POINT_CLOUD_DEFAULT_MIN_SIZE_PX);
    this.maxPointSizePx = finiteOr(options?.maxPointSizePx, POINT_CLOUD_DEFAULT_MAX_SIZE_PX);

    // 打包为 16 字节/点的交错实例记录：[posRel.xyz f32, color u32]
    const packed = new ArrayBuffer(count * POINT_CLOUD_INSTANCE_BYTES);
    const f32 = new Float32Array(packed);
    const u32 = new Uint32Array(packed);
    for (let i = 0; i < count; i++) {
      const o = i * 4;
      f32[o] = positions[i * 3];
      f32[o + 1] = positions[i * 3 + 1];
      f32[o + 2] = positions[i * 3 + 2];
      u32[o + 3] = colors[i] >>> 0;
    }
    this._packed = packed;
  }

  /** 是否已销毁。 */
  get destroyed(): boolean {
    return this._destroyed;
  }

  /**
   * 取（必要时创建并上传）GPU 实例缓冲。由 `PointCloudPass` 在绘制可见批次前调用。
   * 创建与上传统一走 `context.device`（单一 device 来源，避免与渲染 pass 的 device 不一致）。
   * @throws Error 已销毁 / 空批次 / context 没有 device
   */
  getInstanceBuffer(): GPUBuffer {
    if (this._destroyed) throw new Error('PointCloudBatch: 已销毁，不能再取实例缓冲');
    if (this.pointCount === 0) throw new Error('PointCloudBatch: 空批次没有实例缓冲');
    if (this._instanceBuffer) return this._instanceBuffer;
    const packed = this._packed;
    if (!packed) throw new Error('PointCloudBatch: 内部错误——实例记录已释放');
    const device = this._context.device;
    if (!device) throw new Error('PointCloudBatch: context 没有可用的 GPUDevice');
    const buffer = device.createBuffer({
      label: 'PointCloudBatch.Instances',
      size: packed.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buffer, 0, packed);
    this._instanceBuffer = buffer;
    // 上传后释放 CPU 打包副本（大点云减半内存；GPU 缓冲丢失 = 设备丢失，无需重建）
    this._packed = null;
    return buffer;
  }

  /** 释放 GPU 实例缓冲并丢弃 CPU 打包数据。幂等。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._instanceBuffer?.destroy();
    this._instanceBuffer = null;
    this._packed = null;
  }
}

/**
 * 点云批次集合（`scene.pointClouds`）。
 *
 * 与 `SplatCollection` 同款薄容器：持有添加顺序的批次列表；渲染 pass 每帧遍历
 * {@link list}，按 `show` + 包围球视锥剔除决定画谁。`remove` 只摘除（不销毁批次——
 * 调用方决定销毁时机），`destroy` 销毁全部批次（`Scene.destroy` / 瓦片集销毁用）。
 */
export class PointCloudCollection {
  private _batches: PointCloudBatch[] = [];

  /** 当前集合中的全部批次（添加顺序；只读类型，调用方不得改写数组）。 */
  get list(): readonly PointCloudBatch[] {
    return this._batches;
  }

  /** 当前批次数量。 */
  get size(): number {
    return this._batches.length;
  }

  /** 加入批次（重复加入是空操作）；返回传入的批次以便链式使用。 */
  add(batch: PointCloudBatch): PointCloudBatch {
    if (!this._batches.includes(batch)) this._batches.push(batch);
    return batch;
  }

  /** 摘除批次（不销毁 GPU 资源——销毁由调用方显式调用 `batch.destroy()`）。 */
  remove(batch: PointCloudBatch): boolean {
    const index = this._batches.indexOf(batch);
    if (index < 0) return false;
    this._batches.splice(index, 1);
    return true;
  }

  /** 清空集合（不销毁批次；`Scene.destroy` 用 {@link destroy}）。 */
  clear(): void {
    this._batches = [];
  }

  /** 销毁集合中的全部批次并清空。幂等。 */
  destroy(): void {
    for (const batch of this._batches) batch.destroy();
    this._batches = [];
  }
}

export default PointCloudCollection;

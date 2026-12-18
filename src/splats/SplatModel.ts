// SplatModel：3DGS 对外 API（加载 / 摆放 / 显隐 / 销毁）与分块 GPU 存储上传。
// modelMatrix 语义：把「局部坐标（源文件单位）」映射到「引擎归一化世界坐标」的
// 4×4（例如 ENU × yUpFix）；scale 是附加的均匀缩放乘子（缺省 1 / EARTH_SCALE，
// 即源文件按米直读）。二者由 SplatPass 每帧分别组合，模型自身不改写 matrix。

import { Matrix4 } from '../math/Matrix4';
import { Camera } from '../scene/Camera';
import type { Context } from '../renderer/Context';
import { SPLAT_CHUNK, SPLAT_SH_WORDS, type SplatData, type SplatShDegree } from './SplatData';
import { decodeSplatBuffer, fetchSplatData } from './SplatLoader';
import type { SplatCollection } from './SplatCollection';

/** 分块 GPU 缓冲：statics = count×64 B，sh = count×SPLAT_SH_WORDS[阶]×4 B（阶 0 = 4 B 占位）。 */
export interface SplatGpuChunk {
  count: number;
  statics: GPUBuffer;
  sh: GPUBuffer;
}

/** 模型需要的场景能力（Scene 结构上满足；公开 `context` getter 返回 `_context`）。 */
export interface SplatSceneHost {
  context: Context;
  splats: SplatCollection;
  taa?: { notifyContentChange(): void };
}

export interface SplatModelOptions {
  url?: string;
  buffer?: ArrayBuffer;
  fileName?: string;
  scene: SplatSceneHost;
  modelMatrix?: Matrix4;
  scale?: number;
  axis?: 'auto' | 'y-up' | 'y-down';
  maxShDegree?: SplatShDegree;
  show?: boolean;
}

/** 渲染 pass 消费的只读视图（SplatPass 只认这些字段）。 */
export interface SplatRenderable {
  readonly isReady: boolean;
  readonly show: boolean;
  readonly splatCount: number;
  readonly data: SplatData | null;
  readonly gpu: { chunks: readonly SplatGpuChunk[] } | null;
  modelMatrix: Matrix4;
  readonly scale: number;
  readonly axisFix: readonly number[];
}

// 3×3 行主序：RUB（y 向上）单位阵；RDF（y 向下）绕 X 轴 180°。
const AXIS_IDENTITY: readonly number[] = Object.freeze([1, 0, 0, 0, 1, 0, 0, 0, 1]);
const AXIS_FLIP_YZ: readonly number[] = Object.freeze([1, 0, 0, 0, -1, 0, 0, 0, -1]);

/**
 * 源文件坐标系 → 引擎「y 向上」修正矩阵（3×3 行主序）。
 * 显式 y-up / y-down 覆盖文件坐标系；auto 时按坐标系统名判定
 * （null = PLY 缺省 RDF）。其它系名不做转换，抛错。
 */
export function resolveAxisFix(
  axis: 'auto' | 'y-up' | 'y-down',
  coordinateSystem: string | null
): readonly number[] {
  if (axis === 'y-up') return AXIS_IDENTITY;
  if (axis === 'y-down') return AXIS_FLIP_YZ;
  if (coordinateSystem === null || coordinateSystem === 'RDF') return AXIS_FLIP_YZ;
  if (coordinateSystem === 'RUB') return AXIS_IDENTITY;
  throw new Error(
    `SplatModel: 暂不支持的坐标系 ${coordinateSystem}（只支持 RUB / RDF；可用 axis 显式覆盖）`
  );
}

/** statics 每高斯的 f32 数 × 4 B（= 64 B），用于上限检查与缓冲尺寸。 */
const STATICS_BYTES_PER_SPLAT = 16 * 4;

/**
 * SplatData 声明的 `Float32Array` / `Uint32Array` 泛型是 ArrayBufferLike，
 * 与 writeBuffer 的 BufferSource（要 ArrayBuffer）不匹配；底层数组其实都是
 * 普通 ArrayBuffer（buildSplatData 构造），此处统一收口类型。
 */
function asBufferSource(view: Float32Array | Uint32Array): BufferSource {
  return view as unknown as BufferSource;
}

/**
 * 把解码后的高斯数据切成 ≤ SPLAT_CHUNK 个高斯的存储缓冲并上传。
 * statics / sh 用途均为 STORAGE | COPY_DST；阶 0 时 sh 为 4 B 占位缓冲（不上传）。
 * count = 0 → 返回空 chunks、不创建任何缓冲。总投影字缓冲超过设备的
 * maxStorageBufferBindingSize 时先抛错（不创建缓冲）。
 */
export function uploadSplatData(
  context: Context,
  data: SplatData
): { chunks: readonly SplatGpuChunk[] } {
  const chunks: SplatGpuChunk[] = [];
  if (data.count === 0) return { chunks };

  const staticsBytes = 16 * data.count;
  const limit = context.device.limits.maxStorageBufferBindingSize;
  if (staticsBytes > limit) {
    throw new Error(
      `SplatModel: 投影字缓冲 ${staticsBytes} B 超过设备上限 ${limit} B（maxStorageBufferBindingSize）`
    );
  }

  const shWords = SPLAT_SH_WORDS[data.maxShDegree];
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const staticStride = STATICS_BYTES_PER_SPLAT / 4; // 每高斯 f32 数（16）

  for (let start = 0, index = 0; start < data.count; start += SPLAT_CHUNK, index++) {
    const count = Math.min(SPLAT_CHUNK, data.count - start);
    const statics = context.device.createBuffer({
      label: `Splat.chunkStatics#${index}`,
      size: count * STATICS_BYTES_PER_SPLAT,
      usage,
    });
    const shSize = shWords === 0 ? 4 : count * shWords * 4;
    const sh = context.device.createBuffer({
      label: `Splat.chunkSh#${index}`,
      size: shSize,
      usage,
    });

    context.writeBuffer(
      statics,
      0,
      asBufferSource(data.statics.subarray(start * staticStride, (start + count) * staticStride))
    );
    if (shWords > 0) {
      context.writeBuffer(sh, 0, asBufferSource(data.sh.subarray(start * shWords, (start + count) * shWords)));
    }
    chunks.push({ count, statics, sh });
  }
  return { chunks };
}

/** 模型加载来源：url（fetch）、buffer（调用方已拿到字节）或 data（已解码的 SplatData）。 */
type SplatSource = 'url' | 'buffer' | 'data';

/**
 * 3DGS 模型：加载解码 → 分块上传 GPU → 自加入 `scene.splats`。
 * 就绪与 show 翻转各通知 TAA 一次；show 翻转与 applyModelMatrix() 让集合版本递增。
 */
export class SplatModel implements SplatRenderable {
  readonly readyPromise: Promise<SplatModel>;
  readonly scale: number;
  modelMatrix: Matrix4;

  private readonly _scene: SplatSceneHost;
  private readonly _axis: 'auto' | 'y-up' | 'y-down';
  private readonly _maxShDegree: SplatShDegree | undefined;
  private _data: SplatData | null = null;
  private _gpu: { chunks: readonly SplatGpuChunk[] } | null = null;
  private _isReady = false;
  private _show: boolean;
  private _axisFix: readonly number[] = [];
  private _notify: (() => void) | null = null;
  private _destroyed = false;

  private constructor(options: SplatModelOptions, source: SplatSource, predecoded?: SplatData) {
    this._scene = options.scene;
    this._axis = options.axis ?? 'auto';
    this._maxShDegree = options.maxShDegree;
    this._show = options.show ?? true;
    this.scale = options.scale ?? 1 / Camera.EARTH_SCALE;
    this.modelMatrix = options.modelMatrix ? options.modelMatrix.clone() : Matrix4.identity();
    this.readyPromise = this._load(options, source, predecoded).then(() => this);
  }

  static fromUrlAsync(options: SplatModelOptions): Promise<SplatModel> {
    if (options.url === undefined) {
      return Promise.reject(new Error('SplatModel.fromUrlAsync: 缺少 url'));
    }
    return new SplatModel(options, 'url').readyPromise;
  }

  static fromBufferAsync(options: SplatModelOptions): Promise<SplatModel> {
    if (options.buffer === undefined) {
      return Promise.reject(new Error('SplatModel.fromBufferAsync: 缺少 buffer'));
    }
    return new SplatModel(options, 'buffer').readyPromise;
  }

  /**
   * 由已解码的 {@link SplatData} 直接建模型（分块层的块模型走这里）：跳过识别与解码，
   * 坐标系修正 / GPU 上传 / 加入集合与其它路径完全相同。`data` 由调用方持有，引擎不改写它。
   */
  static fromDataAsync(options: SplatModelOptions & { data: SplatData }): Promise<SplatModel> {
    if (options.data === undefined) {
      return Promise.reject(new Error('SplatModel.fromDataAsync: 缺少 data'));
    }
    return new SplatModel(options, 'data', options.data).readyPromise;
  }

  get isReady(): boolean {
    return this._isReady;
  }

  get show(): boolean {
    return this._show;
  }

  set show(value: boolean) {
    if (this._show === value) return;
    this._show = value;
    this._notify?.();
    this._scene.taa?.notifyContentChange();
  }

  get splatCount(): number {
    return this._data?.count ?? 0;
  }

  get data(): SplatData | null {
    return this._data;
  }

  get gpu(): { chunks: readonly SplatGpuChunk[] } | null {
    return this._gpu;
  }

  get axisFix(): readonly number[] {
    return this._axisFix;
  }

  /** 外部改写 modelMatrix 后调用：让集合版本递增并通知 TAA（已销毁则忽略）。 */
  applyModelMatrix(): void {
    if (this._destroyed) return;
    this._notify?.();
    this._scene.taa?.notifyContentChange();
  }

  /** 销毁 GPU 缓冲、把模型移出集合并通知 TAA；幂等。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    for (const chunk of this._gpu?.chunks ?? []) {
      chunk.statics.destroy();
      chunk.sh.destroy();
    }
    this._gpu = null;
    this._isReady = false;
    this._scene.splats.remove(this);
    this._scene.taa?.notifyContentChange();
  }

  /** 内部：SplatCollection 在 add / remove 时挂接 / 摘除状态回调。 */
  _attach(notify: () => void): void {
    this._notify = notify;
  }

  _detach(): void {
    this._notify = null;
  }

  /**
   * 加载解码（url / buffer）或直接取用已解码数据（data）→ 坐标系修正 → 上传 GPU →
   * 挂进集合并通知 TAA。
   */
  private async _load(
    options: SplatModelOptions,
    source: SplatSource,
    predecoded?: SplatData,
  ): Promise<void> {
    let data: SplatData;
    if (source === 'data') {
      if (predecoded === undefined) throw new Error('SplatModel: 内部错误——data 未提供');
      data = predecoded;
    } else if (source === 'url') {
      const url = options.url;
      if (url === undefined) throw new Error('SplatModel: 内部错误——url 未提供');
      data = await fetchSplatData(url, { maxShDegree: this._maxShDegree });
    } else {
      const buffer = options.buffer;
      if (buffer === undefined) throw new Error('SplatModel: 内部错误——buffer 未提供');
      data = await decodeSplatBuffer(buffer, { maxShDegree: this._maxShDegree, url: options.fileName });
    }

    const axisFix = resolveAxisFix(this._axis, data.coordinateSystem);
    const { chunks } = uploadSplatData(this._scene.context, data);
    if (this._destroyed) {
      // 加载期间被销毁：新缓冲就地释放，不进集合、不上报就绪。
      for (const chunk of chunks) {
        chunk.statics.destroy();
        chunk.sh.destroy();
      }
      return;
    }

    this._data = data;
    this._axisFix = axisFix;
    this._gpu = { chunks };
    this._isReady = true;
    this._scene.splats.add(this);
    this._scene.taa?.notifyContentChange();
  }
}

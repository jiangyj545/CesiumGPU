// SplatPass：3D 高斯泼溅渲染 pass——资源、布局、缓冲、每帧参数与投影 / 排序 / 绘制编码（波 2）。
// execute：确保资源就绪 → 写帧参数 / 每块参数 → 投影 + 压缩 + 三趟基数排序 + 参数内核
// （静态相机短路）+ 只读重挂深度后间接绘制。
//
// 硬约束（真机实测 / 评审裁定）：
//  · R26：本机适配器 maxBindGroups = 4，所有 compute 管线布局最多 4 个组槽，空槽放空 BGL。
//  · R34：不申请 maxStorageBuffersPerShaderStage；布局按内核类裁剪（组 1 两个变体 + 投影专用
//    变体、组 2 四个变体、排序管线不带组 3，每阶段存储 ≤ 8）。绘制用单独的只读组 1。
//  · 帧缓冲容量 = 可见总数向上取整到 SPLAT_SORT_BLOCK；只增不减（O4 容量回收须显式
//    setCapacityReclaim 开启）；words 超设备上限即抛错。
//  · 分块层挂点（perf-splat-lod）：execute 在 visible() 之前调 collection.update(camera, viewport)，
//    层只在块集变化时翻块模型 show（集合版本递增）；相机静止且块集不变时静态短路照常。
//  · 调试探针（Task 18；正常渲染不走）：debugSort / debugProject / debugModelFrames——在独立 encoder
//    上编码同一套内核，拷进 MAP_READ 暂存回读。它们复用帧缓冲，所以会覆盖帧路径的缓冲内容。

import type { Context } from '../../renderer/Context';
import { Camera } from '../Camera';
import type { GBufferPass } from './GBufferPass';
import type { IPass } from './IPass';
import type { TargetFormatAware } from '../../effect/EffectManager';
import { isLinearColorTarget } from './BackgroundPass';
import type { SplatCollection } from '../../splats/SplatCollection';
import type { SplatModel, SplatGpuChunk } from '../../splats/SplatModel';
import { SPLAT_CHUNK } from '../../splats/SplatData';
import {
  SPLAT_CHUNK_PARAM_BYTES,
  SPLAT_DEFAULT_PARAMS,
  SPLAT_QUADS_PER_INSTANCE,
  SPLAT_SORT_BLOCK,
} from '../../splats/SplatParams';
import { buildCameraRtcTail, type CameraJitter } from '../../renderer/CameraUniforms';
import { SPLAT_PROJECT_WGSL } from '../../shaders/SplatProjectShader';
import { SPLAT_SORT_WGSL } from '../../shaders/SplatSortShader';
import { SPLAT_DRAW_WGSL } from '../../shaders/SplatDrawShader';

/** 每高斯投影字（4 × vec4<u32> = 16 B）与排序键 / 下标（4 B）的字节数。 */
const WORDS_BYTES_PER_SPLAT = 16;
const SORT_BYTES_PER_SPLAT = 4;
/** 四边形索引：每个实例 1024 个四边形 × 6 个 u16 索引。 */
const QUAD_INDEX_COUNT = SPLAT_QUADS_PER_INSTANCE * 6;
/** 每帧参数 uniform 的字节数。 */
const FRAME_PARAMS_BYTES = 64;
/** SplatChunkParams 结构体字节数（绑定 size；动态偏移步长是 256 B，见 SplatParams）。 */
const CHUNK_PARAMS_STRUCT_BYTES = 128;
/** 每阶段存储缓冲上限（缺省设备；R34 不提高）。 */
const MAX_STORAGE_PER_STAGE = 8;
/**
 * 投影内核的工作组大小（与 SplatProjectShader.ts 的 `@workgroup_size(256)` 一致）。
 * 每块派发 ceil(count / 256) 个工作组：块内实际高斯数 < 262,144 时不再空转满 1024 组。
 * 越界线程在 project_main 读任何缓冲之前就 return（SplatProjectShader.ts:392-394），
 * 因此与写死 1024 的派发逐字节等价（ceil(count/256) ≤ 1024 恒成立，因 count ≤ SPLAT_CHUNK）。
 */
const PROJECT_WORKGROUP_SIZE = 256;
/** 相机指纹的 f32 段数：view(16) + proj(16) + viewRotProj(16) + camHi(4) + camLo(4) + viewportSize(2)。 */
const FINGERPRINT_FLOATS = 58;

/** 帧缓冲容量回收策略（O4，显式 opt-in；缺省关闭，保持「只增不减」的既有语义）。 */
export interface SplatCapacityReclaim {
  /** 是否启用回收；false 时行为与旧版完全一致。 */
  enabled: boolean;
  /** 连续多少帧低于阈值才缩容（缺省 120）。 */
  stableFrames?: number;
  /** 可见规模 ≤ 容量 × shrinkRatio 才视为可回收（缺省 0.5，须在 (0, 1) 内）。 */
  shrinkRatio?: number;
}

/** 一帧的全局帧缓冲（容量相关的全部缓冲 + 常驻小缓冲）。 */
interface SplatFrameBuffers {
  words: GPUBuffer;
  keysRaw: GPUBuffer;
  cKeys: GPUBuffer;
  cValues: GPUBuffer;
  sortedKeys: GPUBuffer;
  order: GPUBuffer;
  blockHistograms: GPUBuffer;
  digitTotals: GPUBuffer;
  blockOffsets: GPUBuffer;
  splatCount: GPUBuffer;
  dispatchArgs: GPUBuffer;
  drawArgs: GPUBuffer;
  passShift: readonly [GPUBuffer, GPUBuffer, GPUBuffer];
  quadIndex: GPUBuffer;
  frameParams: GPUBuffer;
  chunkParams: GPUBuffer;
  placeholder: readonly [GPUBuffer, GPUBuffer];
}

/**
 * 一块的 CPU 侧参数（全部是落成 f32 的值）：写 chunkParams 与 debugModelFrames 共用同一份中间结果。
 * a / n 的每行 4 个 f32（第 4 位恒 0），offset 4 个 f32（第 4 位恒 0）。
 */
interface SplatChunkFrame {
  /** 全局起始下标与块内个数（info.x / info.y）。 */
  base: number;
  count: number;
  shDegree: number;
  /** A = (scale × EARTH_SCALE) · M₃ · axisFix 的三行（数据单位 → 米）。 */
  a: readonly [Float32Array, Float32Array, Float32Array];
  /** A⁻¹ 的三行（方向向量回数据坐标系）。 */
  n: readonly [Float32Array, Float32Array, Float32Array];
  /** offsetM = (模型重定心原点 − 相机位置) × EARTH_SCALE（米）。 */
  offset: Float32Array;
}

/** 一次建好、随缓冲容量增长只重建缓冲与绑定组（布局 / 管线复用）。 */
interface SplatLayouts {
  camera: GPUBindGroupLayout;
  empty: GPUBindGroupLayout;
  g1Compact: GPUBindGroupLayout;
  g1Sort: GPUBindGroupLayout;
  g1Project: GPUBindGroupLayout;
  g1Draw: GPUBindGroupLayout;
  g2Compact: GPUBindGroupLayout;
  g2Radix: GPUBindGroupLayout;
  g2BlockScan: GPUBindGroupLayout;
  g2Args: GPUBindGroupLayout;
  g3Chunk: GPUBindGroupLayout;
  pipelineProject: GPUPipelineLayout;
  pipelineCompact: GPUPipelineLayout;
  pipelineRadix: GPUPipelineLayout;
  pipelineBlockScan: GPUPipelineLayout;
  pipelineArgs: GPUPipelineLayout;
  pipelineDraw: GPUPipelineLayout;
}

interface SplatPipelines {
  project: GPUComputePipeline;
  compactCounts: GPUComputePipeline;
  compactScan: GPUComputePipeline;
  compactScatter: GPUComputePipeline;
  radixHistogram: GPUComputePipeline;
  radixBlockScan: GPUComputePipeline;
  radixScatter: GPUComputePipeline;
  writeDispatchArgs: GPUComputePipeline;
  writeDrawArgs: GPUComputePipeline;
}

interface SplatBindGroups {
  camera: GPUBindGroup;
  /** 投影布局的组 2 是空 BGL —— 也必须绑一个空绑定组才能 dispatch。 */
  empty: GPUBindGroup;
  g1Compact: GPUBindGroup;
  g1Sort: GPUBindGroup;
  g1Project: GPUBindGroup;
  g1Draw: GPUBindGroup;
  g2Compact: GPUBindGroup;
  g2Radix: readonly [GPUBindGroup, GPUBindGroup, GPUBindGroup];
  g2BlockScan: GPUBindGroup;
  g2Args: GPUBindGroup;
}

/**
 * 3D 高斯泼溅 pass（IPass）。空集合 / 设备丢失 / destroy 之后 execute 对 encoder 零调用；
 * prepare() 不建资源，首次 execute 遇到可见模型才建（_ensureResources）。
 */
export class SplatPass implements IPass, TargetFormatAware {
  readonly label = 'SplatPass';

  private readonly _context: Context;
  private readonly _collection: SplatCollection;
  private readonly _cameraBuffer: GPUBuffer;
  /** 绘制深度只读挂 G-Buffer（Task 15 使用）；本任务只持有。 */
  protected readonly _gbuffer: GBufferPass;

  /** 已分配容量（SPLAT_SORT_BLOCK 的整数倍，只增不减）与每分块参数 uniform 的块数容量。 */
  private _capacity = 0;
  private _chunkParamCapacity = 0;
  private _destroyed = false;

  /** 场景目标格式与「线性输出」开关（Task 15 建绘制管线用）。 */
  protected _outputFormat: GPUTextureFormat;
  protected _toneMapped = false;
  /** 每帧相机（updateCamera 注入，写每帧参数用）。 */
  protected _camera: Camera | null = null;
  /** TAA 抖动（Scene 每帧下发；只进 viewRotProj 指纹——抖动画面的投影字必须重算）。 */
  private _jitter: CameraJitter | null = null;
  /** 静态相机短路指纹（相机六段字节 + 集合版本 + 容量）；全等则跳过投影 / 绘制参数派发。 */
  private _fingerprint: Float32Array | null = null;
  private _fingerprintVersion = -1;
  private _fingerprintCapacity = -1;
  /** 最近一次写 chunkParams 用的每块 CPU 参数（debugModelFrames 原样取用，不重算）。 */
  private _chunkFrames: readonly SplatChunkFrame[] | null = null;
  /** 容量回收（O4，缺省关）的当前配置与连续低占用帧计数。 */
  private _reclaim: { enabled: boolean; stableFrames: number; shrinkRatio: number } = {
    enabled: false,
    stableFrames: 120,
    shrinkRatio: 0.5,
  };
  private _reclaimLowFrames = 0;
  /**
   * 每 GPU 块的组 3 绑定组缓存（O2）：以分块对象为键，同一块跨帧复用同一绑定组。
   * 缓冲重建（chunkParams 换新）时整体作废（_destroyBuffers / destroy 置 null，_createBindGroups 新建）。
   */
  private _chunkBindGroups: WeakMap<SplatGpuChunk, GPUBindGroup> | null = null;

  private _layouts: SplatLayouts | null = null;
  /** 编码时消费；与布局分开守卫（布局成功、管线失败不留半状态）。 */
  protected _pipelines: SplatPipelines | null = null;
  protected _bindGroups: SplatBindGroups | null = null;
  private _buffers: SplatFrameBuffers | null = null;
  /** 绘制管线（按 `${format}:${linear ? 1 : 0}` 缓存）与共用的绘制着色器模块。 */
  private readonly _drawPipelines = new Map<string, GPURenderPipeline>();
  private _drawModule: GPUShaderModule | null = null;
  /** 自建缓冲的销毁清单（容量增长 / destroy 时逐块释放）。 */
  private readonly _bufferList: GPUBuffer[] = [];

  constructor(
    context: Context,
    gbuffer: GBufferPass,
    cameraBuffer: GPUBuffer,
    collection: SplatCollection,
    outputFormat: GPUTextureFormat,
  ) {
    this._context = context;
    this._gbuffer = gbuffer;
    this._cameraBuffer = cameraBuffer;
    this._collection = collection;
    this._outputFormat = outputFormat;
  }

  /** 幂等初始化；本 pass 的资源依赖可见高斯数，故这里不建任何 GPU 资源。 */
  prepare(): void { /* 资源在首次 execute 的 _ensureResources 里建 */ }

  /** 记录本帧相机（写每帧参数 / 相机指纹时读取；相机 UBO 由 Scene 统一上传）。 */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /**
   * 下发本帧 TAA 抖动（与 G-Buffer 同一份）。抖动只改相机 UBO 的 viewRotProj；
   * 投影字的 NDC 量化依赖它，所以抖动同时进静态短路的指纹——Scene 必须每帧调用
   * （未开 TAA 时传 null）。缺省 null 时与未抖动路径逐位一致。
   */
  setCameraJitter(jitter: CameraJitter | null): void {
    this._jitter = jitter;
  }

  /** 场景目标格式下发；绘制管线按 `${format}:${linear ? 1 : 0}` 键缓存，换格式自动换键。 */
  setTargetFormat(format: GPUTextureFormat): void {
    if (format === this._outputFormat) return;
    this._outputFormat = format;
  }

  /** 「线性输出」开关（HDR 离屏 + 有色调映射）；写 flags.x 的 bit0。 */
  setToneMapped(toneMapped: boolean): void {
    this._toneMapped = toneMapped;
  }

  /**
   * 帧缓冲容量回收开关（O4，显式 opt-in）：缺省关闭，容量只增不减。
   * 启用后，连续 `stableFrames` 帧可见规模 ≤ 容量 × `shrinkRatio` 时把帧缓冲缩到
   * 当前需求（`ceil(visible / 2048) × 2048`，chunkParams 按当前可见块数），并整组重建
   * 缓冲与绑定组；缩容当帧因容量变化会强制重新投影（静态短路失效一次）。
   * 参数非法（stableFrames 非正整数 / shrinkRatio 不在 (0,1)）直接抛错。
   */
  setCapacityReclaim(options: SplatCapacityReclaim): void {
    const stableFrames = options.stableFrames ?? 120;
    const shrinkRatio = options.shrinkRatio ?? 0.5;
    if (!Number.isInteger(stableFrames) || stableFrames < 1) {
      throw new Error(`SplatPass: setCapacityReclaim 的 stableFrames 须为正整数（收到 ${stableFrames}）`);
    }
    if (!Number.isFinite(shrinkRatio) || shrinkRatio <= 0 || shrinkRatio >= 1) {
      throw new Error(`SplatPass: setCapacityReclaim 的 shrinkRatio 须在 (0, 1) 内（收到 ${shrinkRatio}）`);
    }
    this._reclaim = { enabled: options.enabled, stableFrames, shrinkRatio };
    this._reclaimLowFrames = 0;
  }

  /**
   * @inheritdoc IPass
   * 首行判 destroyed / 设备丢失 / 可见总数为 0：对 encoder 零命令、不建资源。
   * 有可见模型时确保帧缓冲就绪（容量只增不减），然后每帧写参数并编码：
   *   ① writeBuffer（帧参数 + 每块参数，始终写）
   *   ② compute pass：逐可见块投影 → 压缩三内核 → 三趟基数排序 → write_draw_args
   *      （静态相机短路时整段跳过）
   *   ③ render pass：只读重挂深度 → drawIndexedIndirect（始终画）
   * 未 updateCamera 时（Scene 尚未接线的调用方）只完成资源准备、不编码。
   */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time: number): void {
    if (this._destroyed || this._context.deviceLost) return;
    // 空集合且无分块层：下面的 collection.update（零层）/ visible()（零模型 → 新数组）/ 合计对象 /
    // 视口对象全是空操作（visibleSplats 恒 0、原样早退），直接返回——没有高斯模型的页面每帧零分配。
    if (this._collection.list.length === 0 && this._collection.layers.length === 0) return;

    const camera = this._camera;
    // 分块层挂点：在 visible() 之前驱动层按当前相机 / 视口选块（首帧 0 可见也能选出块）。
    // 层只在块集变化时翻转块模型 show → 集合版本递增；块集不变时静态短路照常生效。
    if (camera) {
      this._collection.update(camera, {
        width: this._context.drawingBufferWidth,
        height: this._context.drawingBufferHeight,
      });
    }

    const visible = this._collection.visible();
    const { splats: visibleSplats, chunks: chunkCount } = SplatPass._visibleTotals(visible);
    if (visibleSplats === 0) return;

    this._ensureResources(visibleSplats, chunkCount);
    const buffers = this._buffers;
    if (!camera || !buffers) return;

    this._writeFrameParams(buffers, visibleSplats);
    const chunkFrames = this._buildChunkFrames(visible, camera);
    this._writeChunkParams(chunkFrames, buffers);
    this._chunkFrames = chunkFrames;

    const fingerprint = this._cameraFingerprint(camera);
    const version = this._collection.version;
    // 绘制管线在 beginRenderPass 之前建（pass 内不再编译 / 建管线对象）
    const drawPipeline = this._getDrawPipeline();
    if (!this._fingerprintMatches(fingerprint, version)) {
      this._encodeCompute(encoder, visible, visibleSplats);
      this._fingerprint = fingerprint;
      this._fingerprintVersion = version;
      this._fingerprintCapacity = this._capacity;
    }

    this._encodeRender(encoder, target, drawPipeline);
  }

  /** 线性输出：线性域目标（浮点 RT / *-srgb）+ 下游做色调映射（照 BackgroundPass 的判据）。 */
  private _linearOutput(): boolean {
    return isLinearColorTarget(this._outputFormat) && this._toneMapped;
  }

  /** 每帧参数（64 B）：viewport / params / params2 / flags（bit0 线性输出、y = N）。 */
  private _writeFrameParams(buffers: SplatFrameBuffers, visibleSplats: number): void {
    const w = this._context.drawingBufferWidth;
    const h = this._context.drawingBufferHeight;
    const data = new ArrayBuffer(FRAME_PARAMS_BYTES);
    const f = new Float32Array(data);
    const u = new Uint32Array(data);
    f[0] = w; f[1] = h; f[2] = 2 / w; f[3] = 2 / h;
    const p = SPLAT_DEFAULT_PARAMS;
    f[4] = p.blurAmount; f[5] = p.maxStdDev; f[6] = p.minAlpha; f[7] = p.falloff;
    f[8] = p.clipXY; f[9] = p.minPixelRadius; f[10] = p.maxPixelRadius;
    f[11] = 1 / Camera.EARTH_SCALE;
    u[12] = this._linearOutput() ? 1 : 0;
    u[13] = visibleSplats;
    u[14] = 0;
    u[15] = 0;
    this._context.writeBuffer(buffers.frameParams, 0, data);
  }

  /**
   * 每块参数（SplatChunkParams，128 B / 块，步长 256 B，按可见顺序连续写入）。值全部取自
   * {@link _buildChunkFrames} 的同一份中间结果（debugModelFrames 给参考实现的也是它）：
   *   A = (scale × EARTH_SCALE) · M₃ · axisFix（数据单位 → 米）；
   *   nRow = A⁻¹ 的行（方向向量用逆矩阵，R23）；
   *   offsetM = (originWorld − camera.position) × EARTH_SCALE，平移在 f64 里组合；
   *   info = (全局起始下标, 块内个数, 球谐阶, 0)。
   */
  private _writeChunkParams(frames: readonly SplatChunkFrame[], buffers: SplatFrameBuffers): void {
    for (let chunkIndex = 0; chunkIndex < frames.length; chunkIndex++) {
      const frame = frames[chunkIndex];
      const data = new ArrayBuffer(CHUNK_PARAMS_STRUCT_BYTES);
      const f = new Float32Array(data);
      const u = new Uint32Array(data);
      f.set(frame.a[0], 0); f.set(frame.a[1], 4); f.set(frame.a[2], 8);
      f.set(frame.n[0], 12); f.set(frame.n[1], 16); f.set(frame.n[2], 20);
      f.set(frame.offset, 24);
      u[28] = frame.base; u[29] = frame.count; u[30] = frame.shDegree; u[31] = 0;
      this._context.writeBuffer(buffers.chunkParams, chunkIndex * SPLAT_CHUNK_PARAM_BYTES, data);
    }
  }

  /**
   * 每块 CPU 参数（按可见顺序；每模型的各块共用同一组 A / A⁻¹ / offsetM，info 的起始下标跨块累加）。
   * 每帧重算——offsetM 依赖相机位置。
   */
  private _buildChunkFrames(visible: readonly SplatModel[], camera: Camera): SplatChunkFrame[] {
    const frames: SplatChunkFrame[] = [];
    let base = 0;
    for (const model of visible) {
      const chunks = SplatPass._chunksOf(model);
      const { a, n, offset } = SplatPass._modelChunkMatrices(model, camera);
      const shDegree = model.data?.maxShDegree ?? 0;
      for (const chunk of chunks) {
        frames.push({ base, count: chunk.count, shDegree, a, n, offset });
        base += chunk.count;
      }
    }
    return frames;
  }

  /** 可见模型的分块（未就绪模型不该出现在 visible 里；缺分块直接报错，不静默画空）。 */
  private static _chunksOf(model: SplatModel): readonly SplatGpuChunk[] {
    const chunks = model.gpu?.chunks;
    if (!chunks || chunks.length === 0) {
      throw new Error('SplatPass: 可见模型缺少 GPU 分块（应已就绪）');
    }
    return chunks;
  }

  /**
   * 每模型的 A 三行、A⁻¹ 三行与相机相对原点偏移（全部 f64 组合，最后落 f32 写入）。
   * A = s·M₃·axisFix（裁定 R42）；originWorld 的平移优先用 `modelMatrix.exactTranslation`
   * （f32 的巨大平移会丢精度），中心项同一条组合：T + scale · M₃ · axisFix · center。
   */
  private static _modelChunkMatrices(
    model: SplatModel,
    camera: Camera,
  ): {
    a: [Float32Array, Float32Array, Float32Array];
    n: [Float32Array, Float32Array, Float32Array];
    offset: Float32Array;
  } {
    const v = model.modelMatrix.values;
    const m = (r: number, c: number): number => v[c * 4 + r];
    const axis = model.axisFix;
    const s = model.scale * Camera.EARTH_SCALE;

    // A = s · M₃ · axisFix（裁定 R42：axisFix 在模型变换右侧乘——world = M·axisFix·p）。
    // B = M₃ · axisFix：B[r][c] = Σk M₃[r][k] · axisFix[k][c]；再整体乘 s。
    const a00 = s * (m(0, 0) * axis[0] + m(0, 1) * axis[3] + m(0, 2) * axis[6]);
    const a01 = s * (m(0, 0) * axis[1] + m(0, 1) * axis[4] + m(0, 2) * axis[7]);
    const a02 = s * (m(0, 0) * axis[2] + m(0, 1) * axis[5] + m(0, 2) * axis[8]);
    const a10 = s * (m(1, 0) * axis[0] + m(1, 1) * axis[3] + m(1, 2) * axis[6]);
    const a11 = s * (m(1, 0) * axis[1] + m(1, 1) * axis[4] + m(1, 2) * axis[7]);
    const a12 = s * (m(1, 0) * axis[2] + m(1, 1) * axis[5] + m(1, 2) * axis[8]);
    const a20 = s * (m(2, 0) * axis[0] + m(2, 1) * axis[3] + m(2, 2) * axis[6]);
    const a21 = s * (m(2, 0) * axis[1] + m(2, 1) * axis[4] + m(2, 2) * axis[7]);
    const a22 = s * (m(2, 0) * axis[2] + m(2, 1) * axis[5] + m(2, 2) * axis[8]);

    const det = a00 * (a11 * a22 - a12 * a21)
      - a01 * (a10 * a22 - a12 * a20)
      + a02 * (a10 * a21 - a11 * a20);
    if (!Number.isFinite(det) || det === 0) {
      throw new Error(`SplatPass: 模型数据 → 米的线性变换不可逆（det = ${det}）`);
    }
    const inv = [
      [(a11 * a22 - a12 * a21) / det, (a02 * a21 - a01 * a22) / det, (a01 * a12 - a02 * a11) / det],
      [(a12 * a20 - a10 * a22) / det, (a00 * a22 - a02 * a20) / det, (a02 * a10 - a00 * a12) / det],
      [(a10 * a21 - a11 * a20) / det, (a01 * a20 - a00 * a21) / det, (a00 * a11 - a01 * a10) / det],
    ];

    // originWorld = T + scale · M₃ · axisFix · center（与 A 同一组合，裁定 R42），全程 f64
    const exact = model.modelMatrix.exactTranslation;
    const tx = exact ? exact[0] : v[12];
    const ty = exact ? exact[1] : v[13];
    const tz = exact ? exact[2] : v[14];
    const center = model.data?.center ?? ([0, 0, 0] as const);
    // 先过 axisFix，再乘 scale 进归一化坐标 —— 漏掉 axisFix 会引入 scale·M₃·(I−axis)·c 的常量位移
    const ac0 = axis[0] * center[0] + axis[1] * center[1] + axis[2] * center[2];
    const ac1 = axis[3] * center[0] + axis[4] * center[1] + axis[5] * center[2];
    const ac2 = axis[6] * center[0] + axis[7] * center[1] + axis[8] * center[2];
    const cx = ac0 * model.scale;
    const cy = ac1 * model.scale;
    const cz = ac2 * model.scale;
    const ox = tx + (m(0, 0) * cx + m(0, 1) * cy + m(0, 2) * cz);
    const oy = ty + (m(1, 0) * cx + m(1, 1) * cy + m(1, 2) * cz);
    const oz = tz + (m(2, 0) * cx + m(2, 1) * cy + m(2, 2) * cz);
    const scaleMeters = Camera.EARTH_SCALE;
    const offset = new Float32Array([
      (ox - camera.position.x) * scaleMeters,
      (oy - camera.position.y) * scaleMeters,
      (oz - camera.position.z) * scaleMeters,
      0,
    ]);

    return {
      a: [
        new Float32Array([a00, a01, a02, 0]),
        new Float32Array([a10, a11, a12, 0]),
        new Float32Array([a20, a21, a22, 0]),
      ],
      n: [
        new Float32Array([inv[0][0], inv[0][1], inv[0][2], 0]),
        new Float32Array([inv[1][0], inv[1][1], inv[1][2], 0]),
        new Float32Array([inv[2][0], inv[2][1], inv[2][2], 0]),
      ],
      offset,
    };
  }

  /** 本 pass 读的相机 UBO 六段：view / proj / 抖动后的 viewRotProj / camHi / camLo / viewportSize。 */
  private _cameraFingerprint(camera: Camera): Float32Array {
    const tail = buildCameraRtcTail(camera, this._jitter ?? undefined);
    const out = new Float32Array(FINGERPRINT_FLOATS);
    out.set(camera.viewMatrix.values, 0);
    out.set(camera.projectionMatrix.values, 16);
    out.set(tail.viewRotProjMatrix, 32);
    out[48] = tail.positionHi.x; out[49] = tail.positionHi.y; out[50] = tail.positionHi.z; out[51] = 0;
    out[52] = tail.positionLo.x; out[53] = tail.positionLo.y; out[54] = tail.positionLo.z; out[55] = 0;
    out[56] = this._context.drawingBufferWidth;
    out[57] = this._context.drawingBufferHeight;
    return out;
  }

  /** 静态相机短路：六段相机字节 + 集合版本 + 容量全等才跳过投影（绘制照做）。 */
  private _fingerprintMatches(fingerprint: Float32Array, version: number): boolean {
    const prev = this._fingerprint;
    if (!prev || this._fingerprintVersion !== version || this._fingerprintCapacity !== this._capacity) {
      return false;
    }
    for (let i = 0; i < FINGERPRINT_FLOATS; i++) {
      if (prev[i] !== fingerprint[i]) return false;
    }
    return true;
  }

  /**
   * compute pass（静态相机短路时整段跳过）：
   *   ① 逐可见块投影（组 3 动态偏移 = [0, 0, 块序号 × 256]）；
   *   ② 压缩三内核（块内计数 → 带进位扫描（写 splatCount[0]）→ 按输入顺序散射）；
   *   ③ write_dispatch_args 写间接派发尺寸 dispatchArgs = [ceil(count / 2048), 1, 1]；
   *   ④ 三趟 LSD 基数排序（8 位 / 趟）：直方图 / 散射走间接派发，块间扫描每 digit 一个工作组；
   *   ⑤ write_draw_args 写绘制参数（末位）。
   * 压缩的派发尺寸用 ceil(N / 2048)：核内以 frame.flags.y = N 定边界（R34），这是恰好够用的块数；
   * 容量可能因前几帧更大的模型而更大，按容量派发只会多做空块。直方图 / 散射在 dispatch 里不绑
   * dispatchArgs（R34 的裁剪布局），所以只能 dispatchWorkgroupsIndirect。
   */
  private _encodeCompute(
    encoder: GPUCommandEncoder,
    visible: readonly SplatModel[],
    visibleSplats: number,
  ): void {
    const pass = encoder.beginComputePass({ label: 'Splat.Compute' });
    this._encodeProject(pass, visible);
    this._encodeSort(pass, visibleSplats);
    this._encodeDrawArgs(pass);
    pass.end();
  }

  /** 编码前的资源守卫：布局 / 管线 / 绑定组 / 缓冲四件套齐备才返回，否则是内部错误。 */
  private _requireResources(): {
    buffers: SplatFrameBuffers;
    layouts: SplatLayouts;
    pipelines: SplatPipelines;
    groups: SplatBindGroups;
  } {
    const buffers = this._buffers;
    const layouts = this._layouts;
    const pipelines = this._pipelines;
    const groups = this._bindGroups;
    if (!buffers || !layouts || !pipelines || !groups) {
      throw new Error('SplatPass: 内部错误——编码前资源未就绪');
    }
    return { buffers, layouts, pipelines, groups };
  }

  /**
   * 投影段（上面 ①；debugProject 复用）：逐可见块投影，组 3 动态偏移 = [0, 0, 块序号 × 256]。
   * 组 3 的分块绑定组按分块对象缓存（O2）：同一块跨帧复用，chunkParams 重建（容量变化）
   * 后缓存作废重建，避免引用已销毁的缓冲。
   * 每块派发 ceil(count / 256) 个工作组（O1）：越界线程在着色器入口即返回，与固定 1024
   * 组逐字节等价（见 PROJECT_WORKGROUP_SIZE 注释）。
   */
  private _encodeProject(pass: GPUComputePassEncoder, visible: readonly SplatModel[]): void {
    const { buffers, layouts, pipelines, groups } = this._requireResources();
    const device = this._context.device;
    const cache = this._chunkBindGroups ?? (this._chunkBindGroups = new WeakMap());
    pass.setPipeline(pipelines.project);
    pass.setBindGroup(0, groups.camera);
    pass.setBindGroup(1, groups.g1Project);
    pass.setBindGroup(2, groups.empty);
    let chunkIndex = 0;
    for (const model of visible) {
      for (const chunk of SplatPass._chunksOf(model)) {
        let chunkGroup = cache.get(chunk);
        if (chunkGroup === undefined) {
          chunkGroup = device.createBindGroup({
            label: `Splat.BG.G3.chunk#${chunkIndex}`,
            layout: layouts.g3Chunk,
            entries: [
              { binding: 0, resource: { buffer: chunk.statics } },
              { binding: 1, resource: { buffer: chunk.sh } },
              // uniform 绑定显式给 128 B：动态偏移按 256 B 走，缺省 size 会按整块缓冲校验越界
              {
                binding: 2,
                resource: { buffer: buffers.chunkParams, offset: 0, size: CHUNK_PARAMS_STRUCT_BYTES },
              },
            ],
          });
          cache.set(chunk, chunkGroup);
        }
        pass.setBindGroup(3, chunkGroup, [0, 0, chunkIndex * SPLAT_CHUNK_PARAM_BYTES]);
        const workgroups = Math.max(1, Math.ceil(chunk.count / PROJECT_WORKGROUP_SIZE));
        pass.dispatchWorkgroups(workgroups, 1, 1);
        chunkIndex++;
      }
    }
  }

  /**
   * 压缩 + 排序段（上面 ②–④；debugSort 复用）：inputCount = keysRaw 里的输入总数 N
   * （frame.flags.y 必须已是它——核内以它定边界）。
   * 压缩：组 2 = bgComp（0/1 占位 → 2/3 = cKeys/cValues，6 = blockOffsets）。
   * 三个内核共用同一绑定组；compact_scan 是单工作组带进位扫描，另外两个按块派发。
   */
  private _encodeSort(pass: GPUComputePassEncoder, inputCount: number): void {
    const { buffers, pipelines, groups } = this._requireResources();
    const blockCount = Math.ceil(inputCount / SPLAT_SORT_BLOCK);
    pass.setPipeline(pipelines.compactCounts);
    pass.setBindGroup(0, groups.camera);
    pass.setBindGroup(1, groups.g1Compact);
    pass.setBindGroup(2, groups.g2Compact);
    pass.dispatchWorkgroups(blockCount, 1, 1);
    pass.setPipeline(pipelines.compactScan);
    pass.dispatchWorkgroups(1, 1, 1);
    pass.setPipeline(pipelines.compactScatter);
    pass.dispatchWorkgroups(blockCount, 1, 1);

    // 间接定尺寸：dispatchArgs = [ceil(压缩后 count / 2048), 1, 1]。
    pass.setPipeline(pipelines.writeDispatchArgs);
    pass.setBindGroup(0, groups.camera);
    pass.setBindGroup(1, groups.g1Sort);
    pass.setBindGroup(2, groups.g2Args);
    pass.dispatchWorkgroups(1, 1, 1);

    // 三趟 LSD 基数排序：组 2 每趟换一组（radix0/8/16），块间扫描换 bgBlockScan。
    // 直方图与散射的 dispatch 里不绑 dispatchArgs，尺寸只能从间接参数读。
    for (let i = 0; i < groups.g2Radix.length; i++) {
      pass.setPipeline(pipelines.radixHistogram);
      pass.setBindGroup(0, groups.camera);
      pass.setBindGroup(1, groups.g1Sort);
      pass.setBindGroup(2, groups.g2Radix[i]);
      pass.dispatchWorkgroupsIndirect(buffers.dispatchArgs, 0);
      pass.setPipeline(pipelines.radixBlockScan);
      pass.setBindGroup(0, groups.camera);
      pass.setBindGroup(1, groups.g1Sort);
      pass.setBindGroup(2, groups.g2BlockScan);
      pass.dispatchWorkgroups(256, 1, 1);
      pass.setPipeline(pipelines.radixScatter);
      pass.setBindGroup(0, groups.camera);
      pass.setBindGroup(1, groups.g1Sort);
      pass.setBindGroup(2, groups.g2Radix[i]);
      pass.dispatchWorkgroupsIndirect(buffers.dispatchArgs, 0);
    }
  }

  /** 末位 ⑤（debugSort 也走）：write_draw_args 读压缩后的 splatCount[0]，写 drawArgs。 */
  private _encodeDrawArgs(pass: GPUComputePassEncoder): void {
    const { pipelines, groups } = this._requireResources();
    pass.setPipeline(pipelines.writeDrawArgs);
    pass.setBindGroup(0, groups.camera);
    pass.setBindGroup(1, groups.g1Sort);
    pass.setBindGroup(2, groups.g2Args);
    pass.dispatchWorkgroups(1, 1, 1);
  }

  /** render pass：只读重挂 G-Buffer 深度（不设 depthLoadOp / depthStoreOp），一次间接绘制。 */
  private _encodeRender(
    encoder: GPUCommandEncoder,
    target: GPUTextureView,
    pipeline: GPURenderPipeline,
  ): void {
    const buffers = this._buffers;
    const groups = this._bindGroups;
    if (!buffers || !groups) throw new Error('SplatPass: 内部错误——绘制前资源未就绪');
    const pass = encoder.beginRenderPass({
      label: 'Splat Pass',
      colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: {
        view: this._gbuffer.textures.depthView,
        depthReadOnly: true,
      },
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, groups.camera);
    pass.setBindGroup(1, groups.g1Draw);
    pass.setIndexBuffer(buffers.quadIndex, 'uint16');
    pass.drawIndexedIndirect(buffers.drawArgs, 0);
    pass.end();
  }

  /** 绘制管线按 `${format}:${linear ? 1 : 0}` 缓存：深度只读不写、不剔除、预乘 over 混合。 */
  private _getDrawPipeline(): GPURenderPipeline {
    const key = `${this._outputFormat}:${this._linearOutput() ? 1 : 0}`;
    const cached = this._drawPipelines.get(key);
    if (cached) return cached;
    const layouts = this._layouts;
    const module = this._drawModule;
    if (!layouts || !module) throw new Error('SplatPass: 内部错误——绘制管线布局 / 模块未创建');
    const blend: GPUBlendState = {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };
    const pipeline = this._context.device.createRenderPipeline({
      label: 'Splat.draw',
      layout: layouts.pipelineDraw,
      vertex: { module, entryPoint: 'vs_main' },
      fragment: {
        module,
        entryPoint: 'fs_main',
        targets: [{ format: this._outputFormat, blend }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' },
    });
    this._drawPipelines.set(key, pipeline);
    return pipeline;
  }

  debugStats(): { visibleModels: number; visibleSplats: number; capacity: number } {
    const visible = this._collection.visible();
    let visibleSplats = 0;
    for (const model of visible) visibleSplats += model.splatCount;
    return { visibleModels: visible.length, visibleSplats, capacity: this._capacity };
  }

  /**
   * 调试探针（Task 18）：按 keys.length 备好帧缓冲、跑「压缩 + 三趟基数排序 + write_draw_args」，回读排序结果。
   * 正常渲染不走。keys 写进 Splat.keysRaw，frame.flags.y = keys.length（其余帧参数取当前值 / 缺省值，
   * 核内以 flags.y 定边界）；在独立 encoder 上编码与 execute 同一段排序内核，把 sortedKeys / order /
   * splatCount 拷进 MAP_READ 暂存，一次 submit 后 mapAsync。返回的 keys / values 是整段回读
   * （长度 = 容量），只有前 count 个有效。
   * 副作用（显式声明）：覆盖帧路径的 keysRaw / cKeys / cValues / sortedKeys / order / splatCount /
   * dispatchArgs / drawArgs / frameParams。静态短路指纹在入口与返回前各标脏一次：入口那次让 submit
   * 之后插进来的帧不拿旧指纹直接画；返回前那次是因为等回读的这几帧会重算并把指纹重新置成有效
   * （它们算的是测试键），不再标脏的话画面会一直停在这份结果上，直到相机 / 模型集变化。
   */
  async debugSort(keys: Uint32Array): Promise<{ keys: Uint32Array; values: Uint32Array; count: number }> {
    this._assertDebuggable('debugSort');
    const n = keys.length;
    // N = 0 也要有帧缓冲（压缩内核按容量块数空转、写出 count = 0）：容量至少一块。
    this._ensureResources(Math.max(n, 1), 1);
    const buffers = this._buffers;
    if (!buffers) throw new Error('SplatPass: 内部错误——debugSort 帧缓冲未创建');
    this._fingerprint = null;
    this._writeFrameParams(buffers, n);
    // 拷一份再上传：入参可能是 SharedArrayBuffer 上的视图（queue.writeBuffer 不收），类型上也收口成
    // ArrayBuffer 视图（同 SplatModel.asBufferSource 的理由）。
    const input = new Uint32Array(n);
    input.set(keys);
    this._context.writeBuffer(buffers.keysRaw, 0, input);

    const encoder = this._context.device.createCommandEncoder({ label: 'Splat.debugSort' });
    const pass = encoder.beginComputePass({ label: 'Splat.Compute.debugSort' });
    this._encodeSort(pass, n);
    this._encodeDrawArgs(pass);
    pass.end();
    const [sortedKeys, order, splatCount] = await this._submitReadback(encoder, [
      { buffer: buffers.sortedKeys, bytes: this._capacity * SORT_BYTES_PER_SPLAT },
      { buffer: buffers.order, bytes: this._capacity * SORT_BYTES_PER_SPLAT },
      { buffer: buffers.splatCount, bytes: 4 },
    ]);
    this._fingerprint = null;
    return { keys: sortedKeys, values: order, count: splatCount[0] };
  }

  /**
   * 调试探针（Task 18）：对当前可见模型与当前相机编码一次投影，回读投影字与排序键（长度 = 容量）。
   * 正常渲染不走。帧参数与每块参数走 execute 的同一段代码（同一次调用里 debugModelFrames 给出的
   * 就是写进 chunkParams 的那一份），独立 encoder 上只编码投影段，把 Splat.words / Splat.keysRaw
   * 整个容量拷进 MAP_READ 暂存，一次 submit 后 mapAsync。被剔除的高斯只写无效键，投影字保持原值。
   * 副作用（显式声明）：覆盖帧路径的 words / keysRaw / frameParams / chunkParams——同相机下内容与
   * 正常帧相同，但静态短路指纹同样在入口与返回前各标脏一次（口径同 debugSort），下一帧 execute 重算。
   * 没有可见模型 / 未 updateCamera 时抛错。
   */
  async debugProject(): Promise<{ words: Uint32Array; keys: Uint32Array }> {
    this._assertDebuggable('debugProject');
    const visible = this._collection.visible();
    const { splats: visibleSplats, chunks: chunkCount } = SplatPass._visibleTotals(visible);
    if (visibleSplats === 0) throw new Error('SplatPass: debugProject 没有可见的高斯模型');
    const camera = this._camera;
    if (!camera) throw new Error('SplatPass: debugProject 需要 updateCamera 过的相机（Scene 每帧会调）');
    this._ensureResources(visibleSplats, chunkCount);
    const buffers = this._buffers;
    if (!buffers) throw new Error('SplatPass: 内部错误——debugProject 帧缓冲未创建');
    this._fingerprint = null;

    this._writeFrameParams(buffers, visibleSplats);
    const chunkFrames = this._buildChunkFrames(visible, camera);
    this._writeChunkParams(chunkFrames, buffers);
    this._chunkFrames = chunkFrames;

    const encoder = this._context.device.createCommandEncoder({ label: 'Splat.debugProject' });
    const pass = encoder.beginComputePass({ label: 'Splat.Compute.debugProject' });
    this._encodeProject(pass, visible);
    pass.end();
    const [words, keys] = await this._submitReadback(encoder, [
      { buffer: buffers.words, bytes: this._capacity * WORDS_BYTES_PER_SPLAT },
      { buffer: buffers.keysRaw, bytes: this._capacity * SORT_BYTES_PER_SPLAT },
    ]);
    this._fingerprint = null;
    return { words, keys };
  }

  /**
   * 调试探针（Task 18）：本帧 CPU 侧给各可见块算出的模型参数（与写进 chunkParams 的值逐位一致），供 P2 构造参考输入。
   * 原样取出最近一次 execute / debugProject 写 chunkParams 用的那份中间结果（f32 落值，不重算）：
   * a / ainv 是行主序 3×3（a = 数据单位 → 米，ainv = a⁻¹），offsetM 单位米。还没有算过任何一帧
   * 的参数（未 updateCamera）时返回空数组。
   */
  debugModelFrames(): Array<{
    base: number;
    count: number;
    shDegree: number;
    a: number[];
    ainv: number[];
    offsetM: [number, number, number];
  }> {
    const rows = (m: readonly [Float32Array, Float32Array, Float32Array]): number[] => [
      ...m[0].subarray(0, 3), ...m[1].subarray(0, 3), ...m[2].subarray(0, 3),
    ];
    return (this._chunkFrames ?? []).map((frame) => ({
      base: frame.base,
      count: frame.count,
      shDegree: frame.shDegree,
      a: rows(frame.a),
      ainv: rows(frame.n),
      offsetM: [frame.offset[0], frame.offset[1], frame.offset[2]],
    }));
  }

  /** 调试探针的前置：destroy / 设备丢失后不可用（execute 是静默早退，探针要明确报错）。 */
  private _assertDebuggable(label: string): void {
    if (this._destroyed || this._context.deviceLost) {
      throw new Error(`SplatPass: ${label} 在 destroy / 设备丢失之后不可用`);
    }
  }

  /**
   * 调试回读（Task 18；正常渲染不走）：把若干缓冲段各拷进一块 MAP_READ 暂存，finish + 一次 submit，
   * mapAsync 后拷出成新的 Uint32Array（暂存随即销毁）。调用方只管往 encoder 里编码。
   */
  private _submitReadback(
    encoder: GPUCommandEncoder,
    copies: readonly { buffer: GPUBuffer; bytes: number }[],
  ): Promise<Uint32Array[]> {
    const device = this._context.device;
    const stagings = copies.map((copy) => {
      const size = Math.ceil(copy.bytes / 4) * 4;
      const staging = device.createBuffer({
        label: 'Splat.debugReadback',
        size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      encoder.copyBufferToBuffer(copy.buffer, 0, staging, 0, size);
      return staging;
    });
    device.queue.submit([encoder.finish()]);
    return Promise.all(stagings.map(async (staging) => {
      await staging.mapAsync(GPUMapMode.READ);
      const out = new Uint32Array(staging.getMappedRange().slice(0));
      staging.unmap();
      staging.destroy();
      return out;
    }));
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._destroyBuffers();
    this._bindGroups = null;
    this._pipelines = null;
    this._layouts = null;
    this._drawPipelines.clear();
    this._drawModule = null;
    // 容量与静态短路指纹一起归零：destroy 是终态（debugStats 报 0）。
    this._capacity = 0;
    this._chunkParamCapacity = 0;
    this._fingerprint = null;
    this._fingerprintVersion = -1;
    this._fingerprintCapacity = -1;
    this._chunkFrames = null;
    this._reclaimLowFrames = 0;
    this._chunkBindGroups = null;
  }

  /** 可见模型的分块数（就绪模型带 GPU 分块；没有时按 SPLAT_CHUNK 推算）。 */
  private static _chunkCountOf(model: SplatModel): number {
    return model.gpu?.chunks.length ?? Math.ceil(model.splatCount / SPLAT_CHUNK);
  }

  /** 可见总数与总分块数（execute 与 debugProject 共用；两处都必须按同一口径备资源）。 */
  private static _visibleTotals(visible: readonly SplatModel[]): { splats: number; chunks: number } {
    let splats = 0;
    let chunks = 0;
    for (const model of visible) {
      splats += model.splatCount;
      chunks += SplatPass._chunkCountOf(model);
    }
    return { splats, chunks };
  }

  /**
   * 容量只增不减（缺省）：同一可见规模直接复用；增长时先校验上限再重建缓冲与绑定组。
   * 开启 O4 容量回收后，连续 `stableFrames` 帧可见规模 ≤ 容量 × `shrinkRatio` 时把容量缩到
   * 当前需求并整组重建（容量变化会让静态短路指纹失效，下一帧重算）。
   */
  private _ensureResources(visibleSplats: number, chunkCount: number): void {
    const needed = Math.ceil(visibleSplats / SPLAT_SORT_BLOCK) * SPLAT_SORT_BLOCK;
    let capacity = Math.max(this._capacity, needed);
    let chunkParamCapacity = Math.max(this._chunkParamCapacity, chunkCount, 1);
    const fits = this._buffers !== null
      && capacity === this._capacity
      && chunkParamCapacity === this._chunkParamCapacity;
    if (fits) {
      const reclaim = this._reclaim;
      if (!reclaim.enabled || needed > this._capacity * reclaim.shrinkRatio) {
        this._reclaimLowFrames = 0;
        return;
      }
      this._reclaimLowFrames++;
      if (this._reclaimLowFrames < reclaim.stableFrames) return;
      // 回收：缩到当前需求（needed ≤ 容量 × shrinkRatio < 容量，必然触发重建）。
      this._reclaimLowFrames = 0;
      capacity = needed;
      chunkParamCapacity = Math.max(chunkCount, 1);
    } else {
      this._reclaimLowFrames = 0;
    }

    this._validateCapacity(capacity);
    this._capacity = capacity;
    this._chunkParamCapacity = chunkParamCapacity;
    // 布局与管线分开守卫：布局成功、管线失败时不留下「有布局但 _pipelines 为 null」的半状态。
    if (!this._layouts) this._createLayouts();
    if (!this._pipelines) this._createPipelines();
    this._destroyBuffers();
    this._createBuffers();
    this._createBindGroups();
  }

  /** 缓冲不变量与设备上限（R34）：容量是块大小的整数倍；words ≤ maxStorageBufferBindingSize。 */
  private _validateCapacity(capacity: number): void {
    if (!Number.isInteger(capacity) || capacity <= 0 || capacity % SPLAT_SORT_BLOCK !== 0) {
      throw new Error(`SplatPass: 帧缓冲容量 ${capacity} 不是 ${SPLAT_SORT_BLOCK} 的正整数倍`);
    }
    const wordsBytes = capacity * WORDS_BYTES_PER_SPLAT;
    const limit = this._context.device.limits.maxStorageBufferBindingSize;
    if (wordsBytes > limit) {
      throw new Error(
        `SplatPass: 帧缓冲 words ${wordsBytes} B 超过设备上限 ${limit} B（maxStorageBufferBindingSize）`,
      );
    }
  }

  /**
   * 建布局（R26 / R34 按类裁剪）：
   *  组 0 相机（V·F·C 可见）；组 1 三变体（compact / sort / project）+ 绘制只读变体；
   *  组 2 四变体（compact / radix / blockScan / args）；组 3 分块（仅投影，三个动态偏移）。
   *  排序管线不带组 3；投影布局是唯一的 4 槽布局（组 2 放空 BGL）。
   */
  private _createLayouts(): void {
    const device = this._context.device;
    const C = GPUShaderStage.COMPUTE;
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;

    const uniform = (
      binding: number,
      visibility: GPUShaderStageFlags,
      dynamic = false,
    ): GPUBindGroupLayoutEntry => ({
      binding,
      visibility,
      buffer: dynamic ? { type: 'uniform', hasDynamicOffset: true } : { type: 'uniform' },
    });
    const storage = (
      binding: number,
      type: GPUBufferBindingType,
      visibility: GPUShaderStageFlags = C,
      dynamic = false,
    ): GPUBindGroupLayoutEntry => ({
      binding,
      visibility,
      buffer: dynamic ? { type, hasDynamicOffset: true } : { type },
    });

    const cameraEntries = [uniform(0, VF | C)];
    const emptyEntries: GPUBindGroupLayoutEntry[] = [];
    // 组 1：压缩类（frame / keysRaw / splatCount）、排序与参数类（frame / splatCount）、
    // 投影类（frame / words / keysRaw——投影不读 splatCount，需要 words）。
    const g1CompactEntries = [uniform(0, C), storage(2, 'storage'), storage(4, 'storage')];
    const g1SortEntries = [uniform(0, C), storage(4, 'storage')];
    const g1ProjectEntries = [uniform(0, C), storage(1, 'storage'), storage(2, 'storage')];
    // 绘制组 1：同组 1 号位，但三个存储全部只读（bind group 类型与 compute 的可写组不兼容）。
    const g1DrawEntries = [
      uniform(0, VF),
      storage(1, 'read-only-storage', VF),
      storage(3, 'read-only-storage', VF),
      storage(4, 'read-only-storage', VF),
    ];
    // 组 2：压缩（0/1 占位 → 不可写别名；2/3 是 cKeys/cValues；6 blockOffsets）。
    const g2CompactEntries = [
      storage(0, 'storage'), storage(1, 'storage'), storage(2, 'storage'),
      storage(3, 'storage'), storage(6, 'storage'),
    ];
    // 组 2：排序（0–5 读写 + 7 只读 passShift；不含 8/9——间接参数缓冲不能同绑可写）。
    const g2RadixEntries = [
      storage(0, 'storage'), storage(1, 'storage'), storage(2, 'storage'),
      storage(3, 'storage'), storage(4, 'storage'), storage(5, 'storage'),
      storage(7, 'read-only-storage'),
    ];
    const g2BlockScanEntries = [storage(4, 'storage'), storage(5, 'storage'), storage(6, 'storage')];
    const g2ArgsEntries = [storage(8, 'storage'), storage(9, 'storage')];
    // 组 3：投影的分块数据（statics / sh 只读 + chunk uniform，三个绑定都带动态偏移）。
    const g3ChunkEntries = [
      storage(0, 'read-only-storage', C, true),
      storage(1, 'read-only-storage', C, true),
      uniform(2, C, true),
    ];

    const bgl = (label: string, entries: GPUBindGroupLayoutEntry[]): GPUBindGroupLayout =>
      device.createBindGroupLayout({ label, entries });
    const camera = bgl('Splat.BG.Camera', cameraEntries);
    const empty = bgl('Splat.BG.Empty', emptyEntries);
    const g1Compact = bgl('Splat.BG.G1.compact', g1CompactEntries);
    const g1Sort = bgl('Splat.BG.G1.sort', g1SortEntries);
    const g1Project = bgl('Splat.BG.G1.project', g1ProjectEntries);
    const g1Draw = bgl('Splat.BG.G1.draw', g1DrawEntries);
    const g2Compact = bgl('Splat.BG.G2.compact', g2CompactEntries);
    const g2Radix = bgl('Splat.BG.G2.radix', g2RadixEntries);
    const g2BlockScan = bgl('Splat.BG.G2.blockScan', g2BlockScanEntries);
    const g2Args = bgl('Splat.BG.G2.args', g2ArgsEntries);
    const g3Chunk = bgl('Splat.BG.G3.chunk', g3ChunkEntries);

    const layout = (
      label: string,
      layouts: GPUBindGroupLayout[],
      entries: GPUBindGroupLayoutEntry[][],
    ): GPUPipelineLayout => {
      this._assertStageLimits(label, entries);
      if (layouts.length > 4) {
        throw new Error(`SplatPass: 管线布局 ${label} 有 ${layouts.length} 个组槽（上限 4，R26）`);
      }
      return device.createPipelineLayout({ label, bindGroupLayouts: layouts });
    };

    this._layouts = {
      camera, empty, g1Compact, g1Sort, g1Project, g1Draw,
      g2Compact, g2Radix, g2BlockScan, g2Args, g3Chunk,
      pipelineProject: layout('Splat.PipelineLayout.project',
        [camera, g1Project, empty, g3Chunk],
        [cameraEntries, g1ProjectEntries, emptyEntries, g3ChunkEntries]),
      pipelineCompact: layout('Splat.PipelineLayout.compact',
        [camera, g1Compact, g2Compact],
        [cameraEntries, g1CompactEntries, g2CompactEntries]),
      pipelineRadix: layout('Splat.PipelineLayout.radix',
        [camera, g1Sort, g2Radix],
        [cameraEntries, g1SortEntries, g2RadixEntries]),
      pipelineBlockScan: layout('Splat.PipelineLayout.blockScan',
        [camera, g1Sort, g2BlockScan],
        [cameraEntries, g1SortEntries, g2BlockScanEntries]),
      pipelineArgs: layout('Splat.PipelineLayout.args',
        [camera, g1Sort, g2Args],
        [cameraEntries, g1SortEntries, g2ArgsEntries]),
      pipelineDraw: layout('Splat.PipelineLayout.draw',
        [camera, g1Draw],
        [cameraEntries, g1DrawEntries]),
    };
  }

  /** 每条管线每阶段存储缓冲合计 ≤ 8（R34；createPipelineLayout 在真机也会再查一次）。 */
  private _assertStageLimits(
    label: string,
    groups: readonly (readonly GPUBindGroupLayoutEntry[])[],
  ): void {
    let total = 0;
    for (const entries of groups) {
      for (const entry of entries) {
        const type = entry.buffer?.type;
        if (type === 'storage' || type === 'read-only-storage') total++;
      }
    }
    if (total > MAX_STORAGE_PER_STAGE) {
      throw new Error(
        `SplatPass: 管线布局 ${label} 每阶段存储缓冲 ${total} 个超过上限 ${MAX_STORAGE_PER_STAGE}`,
      );
    }
  }

  /** 9 条 compute 管线（投影 + 压缩 3 + 基数排序 3 + 参数 2）+ 绘制着色器模块（管线按格式懒建）。 */
  private _createPipelines(): void {
    const layouts = this._layouts;
    if (!layouts) throw new Error('SplatPass: 内部错误——布局未创建');
    const device = this._context.device;
    const projectModule = device.createShaderModule({
      label: 'Splat.ProjectModule', code: SPLAT_PROJECT_WGSL,
    });
    const sortModule = device.createShaderModule({
      label: 'Splat.SortModule', code: SPLAT_SORT_WGSL,
    });
    this._drawModule = device.createShaderModule({
      label: 'Splat.DrawModule', code: SPLAT_DRAW_WGSL,
    });
    const compute = (
      label: string,
      module: GPUShaderModule,
      entryPoint: string,
      layout: GPUPipelineLayout,
    ): GPUComputePipeline => device.createComputePipeline({
      label: `Splat.${label}`, layout, compute: { module, entryPoint },
    });

    this._pipelines = {
      project: compute('project', projectModule, 'project_main', layouts.pipelineProject),
      compactCounts: compute('compact_counts', sortModule, 'compact_counts', layouts.pipelineCompact),
      compactScan: compute('compact_scan', sortModule, 'compact_scan', layouts.pipelineCompact),
      compactScatter: compute('compact_scatter', sortModule, 'compact_scatter', layouts.pipelineCompact),
      radixHistogram: compute('radix_histogram', sortModule, 'radix_histogram', layouts.pipelineRadix),
      radixBlockScan: compute('radix_block_scan', sortModule, 'radix_block_scan', layouts.pipelineBlockScan),
      radixScatter: compute('radix_scatter', sortModule, 'radix_scatter', layouts.pipelineRadix),
      writeDispatchArgs: compute('write_dispatch_args', sortModule, 'write_dispatch_args', layouts.pipelineArgs),
      writeDrawArgs: compute('write_draw_args', sortModule, 'write_draw_args', layouts.pipelineArgs),
    };
  }

  /** 建帧缓冲：容量相关的大缓冲 + 常驻小缓冲（参数 / 索引 / 占位）；标签是测试与真机调试的锚点。 */
  private _createBuffers(): void {
    const capacity = this._capacity;
    const blockCount = Math.ceil(capacity / SPLAT_SORT_BLOCK);
    const sortUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const debugUsage = sortUsage | GPUBufferUsage.COPY_SRC;
    const indirectUsage = sortUsage | GPUBufferUsage.INDIRECT;
    const uniformUsage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

    const words = this._createBuffer('Splat.words', capacity * WORDS_BYTES_PER_SPLAT, debugUsage);
    const keysRaw = this._createBuffer('Splat.keysRaw', capacity * SORT_BYTES_PER_SPLAT, debugUsage);
    const cKeys = this._createBuffer('Splat.cKeys', capacity * SORT_BYTES_PER_SPLAT, sortUsage);
    const cValues = this._createBuffer('Splat.cValues', capacity * SORT_BYTES_PER_SPLAT, sortUsage);
    // sortedKeys 带 COPY_SRC：三趟排序的最终落点，调试回读（debugSort）要拷出来。
    const sortedKeys = this._createBuffer('Splat.sortedKeys', capacity * SORT_BYTES_PER_SPLAT, debugUsage);
    const order = this._createBuffer('Splat.order', capacity * SORT_BYTES_PER_SPLAT, debugUsage);
    const blockHistograms = this._createBuffer('Splat.blockHistograms', 256 * blockCount * 4, sortUsage);
    const digitTotals = this._createBuffer('Splat.digitTotals', 256 * 4, sortUsage);
    const blockOffsets = this._createBuffer('Splat.blockOffsets', blockCount * 4, sortUsage);
    const splatCount = this._createBuffer('Splat.splatCount', 4, debugUsage);
    const dispatchArgs = this._createBuffer('Splat.dispatchArgs', 16, indirectUsage);
    const drawArgs = this._createBuffer('Splat.drawArgs', 20, indirectUsage);

    // 缓冲不变量（R34）：块数由容量独立反推；blockHistograms 与 blockOffsets 是跨缓冲关系
    // （每块 256 个 u32）——原来两边用同一表达式，断言恒真。
    const blockCeil = Math.ceil(capacity / SPLAT_SORT_BLOCK);
    if (blockOffsets.size !== blockCeil * 4) {
      throw new Error(
        `SplatPass: 缓冲 Splat.blockOffsets 尺寸 ${blockOffsets.size} B ≠ ceil(容量 / ${SPLAT_SORT_BLOCK}) × 4 = ${blockCeil * 4} B`,
      );
    }
    if (blockHistograms.size !== blockOffsets.size * 256) {
      throw new Error(
        `SplatPass: 缓冲 Splat.blockHistograms 尺寸 ${blockHistograms.size} B ≠ blockOffsets × 256 = ${blockOffsets.size * 256} B`,
      );
    }

    // 三趟排序的移位常量（只读 storage 绑定；Task 16 每趟挑一块）。
    const passShift: [GPUBuffer, GPUBuffer, GPUBuffer] = [
      this._createBuffer('Splat.passShift0', 4, sortUsage),
      this._createBuffer('Splat.passShift8', 4, sortUsage),
      this._createBuffer('Splat.passShift16', 4, sortUsage),
    ];
    for (let i = 0; i < passShift.length; i++) {
      this._context.writeBuffer(passShift[i], 0, new Uint32Array([i * 8]));
    }

    // 四边形索引：1024 个四边形 × [0,1,2,2,1,3]（每实例 6144 个 u16）。
    const quadIndex = this._createBuffer('Splat.quadIndex', QUAD_INDEX_COUNT * 2,
      GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
    const index = new Uint16Array(QUAD_INDEX_COUNT);
    for (let q = 0; q < SPLAT_QUADS_PER_INSTANCE; q++) {
      const base = q * 4;
      const o = q * 6;
      index[o] = base; index[o + 1] = base + 1; index[o + 2] = base + 2;
      index[o + 3] = base + 2; index[o + 4] = base + 1; index[o + 5] = base + 3;
    }
    this._context.writeBuffer(quadIndex, 0, index);

    const frameParams = this._createBuffer('Splat.frameParams', FRAME_PARAMS_BYTES, uniformUsage);
    const chunkParams = this._createBuffer(
      'Splat.chunkParams',
      Math.max(1, this._chunkParamCapacity) * SPLAT_CHUNK_PARAM_BYTES,
      uniformUsage,
    );
    // 两块独立的 4 B 占位：压缩组 2 的 0 / 1 号各绑一块（同一块绑两处可写会被真机拒绝）。
    const placeholder: [GPUBuffer, GPUBuffer] = [
      this._createBuffer('Splat.placeholder', 4, sortUsage),
      this._createBuffer('Splat.placeholder', 4, sortUsage),
    ];

    this._buffers = {
      words, keysRaw, cKeys, cValues, sortedKeys, order,
      blockHistograms, digitTotals, blockOffsets, splatCount,
      dispatchArgs, drawArgs, passShift, quadIndex, frameParams, chunkParams, placeholder,
    };
  }

  private _createBuffer(label: string, size: number, usage: number): GPUBuffer {
    const buffer = this._context.device.createBuffer({ label, size, usage });
    this._bufferList.push(buffer);
    return buffer;
  }

  /**
   * 建常驻绑定组（相机 / 组 1 四个变体 / 组 2 五个），缓冲换新时整体重建。
   * 组 3 的分块绑定组按分块对象缓存在 _chunkBindGroups（随本方法换新而作废）。
   */
  private _createBindGroups(): void {
    const b = this._buffers;
    const l = this._layouts;
    if (!b || !l) throw new Error('SplatPass: 内部错误——缓冲或布局未创建');
    const device = this._context.device;
    const bg = (
      label: string,
      layout: GPUBindGroupLayout,
      entries: GPUBindGroupEntry[],
    ): GPUBindGroup => device.createBindGroup({ label, layout, entries });

    const camera = bg('Splat.BG.Camera', l.camera, [
      { binding: 0, resource: { buffer: this._cameraBuffer } },
    ]);
    // 投影布局的组 2 是空 BGL：dispatch 前必须绑一个空绑定组（entries 为空）。
    const empty = bg('Splat.BG.Empty', l.empty, []);
    const g1Compact = bg('Splat.BG.G1.compact', l.g1Compact, [
      { binding: 0, resource: { buffer: b.frameParams } },
      { binding: 2, resource: { buffer: b.keysRaw } },
      { binding: 4, resource: { buffer: b.splatCount } },
    ]);
    const g1Sort = bg('Splat.BG.G1.sort', l.g1Sort, [
      { binding: 0, resource: { buffer: b.frameParams } },
      { binding: 4, resource: { buffer: b.splatCount } },
    ]);
    const g1Project = bg('Splat.BG.G1.project', l.g1Project, [
      { binding: 0, resource: { buffer: b.frameParams } },
      { binding: 1, resource: { buffer: b.words } },
      { binding: 2, resource: { buffer: b.keysRaw } },
    ]);
    const g1Draw = bg('Splat.BG.G1.draw', l.g1Draw, [
      { binding: 0, resource: { buffer: b.frameParams } },
      { binding: 1, resource: { buffer: b.words } },
      { binding: 3, resource: { buffer: b.order } },
      { binding: 4, resource: { buffer: b.splatCount } },
    ]);
    const g2Compact = bg('Splat.BG.G2.compact', l.g2Compact, [
      { binding: 0, resource: { buffer: b.placeholder[0] } },
      { binding: 1, resource: { buffer: b.placeholder[1] } },
      { binding: 2, resource: { buffer: b.cKeys } },
      { binding: 3, resource: { buffer: b.cValues } },
      { binding: 6, resource: { buffer: b.blockOffsets } },
    ]);

    const radixEntries = (
      srcKeys: GPUBuffer,
      srcValues: GPUBuffer,
      dstKeys: GPUBuffer,
      dstValues: GPUBuffer,
      shift: GPUBuffer,
    ): GPUBindGroupEntry[] => [
      { binding: 0, resource: { buffer: srcKeys } },
      { binding: 1, resource: { buffer: srcValues } },
      { binding: 2, resource: { buffer: dstKeys } },
      { binding: 3, resource: { buffer: dstValues } },
      { binding: 4, resource: { buffer: b.blockHistograms } },
      { binding: 5, resource: { buffer: b.digitTotals } },
      { binding: 7, resource: { buffer: shift } },
    ];
    // 三趟：cKeys/cValues → sortedKeys/order → cKeys/cValues → sortedKeys/order。
    const g2Radix: [GPUBindGroup, GPUBindGroup, GPUBindGroup] = [
      bg('Splat.BG.G2.radix0', l.g2Radix,
        radixEntries(b.cKeys, b.cValues, b.sortedKeys, b.order, b.passShift[0])),
      bg('Splat.BG.G2.radix8', l.g2Radix,
        radixEntries(b.sortedKeys, b.order, b.cKeys, b.cValues, b.passShift[1])),
      bg('Splat.BG.G2.radix16', l.g2Radix,
        radixEntries(b.cKeys, b.cValues, b.sortedKeys, b.order, b.passShift[2])),
    ];
    const g2BlockScan = bg('Splat.BG.G2.blockScan', l.g2BlockScan, [
      { binding: 4, resource: { buffer: b.blockHistograms } },
      { binding: 5, resource: { buffer: b.digitTotals } },
      { binding: 6, resource: { buffer: b.blockOffsets } },
    ]);
    const g2Args = bg('Splat.BG.G2.args', l.g2Args, [
      { binding: 8, resource: { buffer: b.dispatchArgs } },
      { binding: 9, resource: { buffer: b.drawArgs } },
    ]);

    this._bindGroups = {
      camera, empty, g1Compact, g1Sort, g1Project, g1Draw, g2Compact, g2Radix, g2BlockScan, g2Args,
    };
    // chunkParams 已随缓冲换新：组 3 分块绑定组缓存作废（防引用已销毁的 chunkParams）。
    this._chunkBindGroups = new WeakMap();
  }

  private _destroyBuffers(): void {
    for (const buffer of this._bufferList) buffer.destroy();
    this._bufferList.length = 0;
    this._buffers = null;
    this._chunkBindGroups = null;
  }
}

export default SplatPass;

// SplatPass：3D 高斯泼溅渲染 pass——资源、布局、缓冲与生命周期（波 2，Task 14 骨架）。
// 本任务只建资源：execute 在有可见模型时确保帧缓冲 / 布局 / 管线 / 绑定组就绪，
// 投影与绘制的编码由 Task 15 追加、压缩与基数排序的编码由 Task 16 追加。
//
// 硬约束（真机实测 / 评审裁定）：
//  · R26：本机适配器 maxBindGroups = 4，所有 compute 管线布局最多 4 个组槽，空槽放空 BGL。
//  · R34：不申请 maxStorageBuffersPerShaderStage；布局按内核类裁剪（组 1 两个变体 + 投影专用
//    变体、组 2 四个变体、排序管线不带组 3，每阶段存储 ≤ 8）。绘制用单独的只读组 1。
//  · 帧缓冲容量 = 可见总数向上取整到 SPLAT_SORT_BLOCK；只增不减；words 超设备上限即抛错。

import type { Context } from '../../renderer/Context';
import type { Camera } from '../Camera';
import type { GBufferPass } from './GBufferPass';
import type { IPass } from './IPass';
import type { TargetFormatAware } from '../../effect/EffectManager';
import type { SplatCollection } from '../../splats/SplatCollection';
import type { SplatModel } from '../../splats/SplatModel';
import { SPLAT_CHUNK } from '../../splats/SplatData';
import {
  SPLAT_CHUNK_PARAM_BYTES,
  SPLAT_QUADS_PER_INSTANCE,
  SPLAT_SORT_BLOCK,
} from '../../splats/SplatParams';
import { SPLAT_PROJECT_WGSL } from '../../shaders/SplatProjectShader';
import { SPLAT_SORT_WGSL } from '../../shaders/SplatSortShader';

/** 每高斯投影字（4 × vec4<u32> = 16 B）与排序键 / 下标（4 B）的字节数。 */
const WORDS_BYTES_PER_SPLAT = 16;
const SORT_BYTES_PER_SPLAT = 4;
/** 四边形索引：每个实例 1024 个四边形 × 6 个 u16 索引。 */
const QUAD_INDEX_COUNT = SPLAT_QUADS_PER_INSTANCE * 6;
/** 每帧参数 uniform 的字节数。 */
const FRAME_PARAMS_BYTES = 64;
/** 每阶段存储缓冲上限（缺省设备；R34 不提高）。 */
const MAX_STORAGE_PER_STAGE = 8;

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
  /** 每帧相机（updateCamera 注入，Task 15 写每帧参数用）。 */
  protected _camera: Camera | null = null;

  private _layouts: SplatLayouts | null = null;
  /** Task 15 / 16 编码时消费；本任务只建。 */
  protected _pipelines: SplatPipelines | null = null;
  protected _bindGroups: SplatBindGroups | null = null;
  private _buffers: SplatFrameBuffers | null = null;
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

  /** 记录本帧相机（Task 15 写每帧参数时读取；相机 UBO 由 Scene 统一上传）。 */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /** 场景目标格式下发；Task 15 会在此失效按「格式 × 线性」缓存的绘制管线。 */
  setTargetFormat(format: GPUTextureFormat): void {
    if (format === this._outputFormat) return;
    this._outputFormat = format;
  }

  /** 「线性输出」开关（HDR 离屏 + 有色调映射）；Task 15 写 flags.x 的 bit0。 */
  setToneMapped(toneMapped: boolean): void {
    this._toneMapped = toneMapped;
  }

  /**
   * @inheritdoc IPass
   * 首行判 destroyed / 设备丢失 / 可见总数为 0：对 encoder 零命令、不建资源。
   * 有可见模型时确保帧缓冲就绪（容量只增不减）；编码留给 Task 15 / 16。
   */
  execute(_encoder: GPUCommandEncoder, _target: GPUTextureView, _time: number): void {
    if (this._destroyed || this._context.deviceLost) return;

    const visible = this._collection.visible();
    let visibleSplats = 0;
    let chunkCount = 0;
    for (const model of visible) {
      visibleSplats += model.splatCount;
      chunkCount += SplatPass._chunkCountOf(model);
    }
    if (visibleSplats === 0) return;

    this._ensureResources(visibleSplats, chunkCount);
  }

  debugStats(): { visibleModels: number; visibleSplats: number; capacity: number } {
    const visible = this._collection.visible();
    let visibleSplats = 0;
    for (const model of visible) visibleSplats += model.splatCount;
    return { visibleModels: visible.length, visibleSplats, capacity: this._capacity };
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._destroyBuffers();
    this._bindGroups = null;
    this._pipelines = null;
    this._layouts = null;
  }

  /** 可见模型的分块数（就绪模型带 GPU 分块；没有时按 SPLAT_CHUNK 推算）。 */
  private static _chunkCountOf(model: SplatModel): number {
    return model.gpu?.chunks.length ?? Math.ceil(model.splatCount / SPLAT_CHUNK);
  }

  /** 容量只增不减：同一可见规模直接复用；增长时先校验上限再重建缓冲与绑定组。 */
  private _ensureResources(visibleSplats: number, chunkCount: number): void {
    const capacity = Math.max(
      this._capacity,
      Math.ceil(visibleSplats / SPLAT_SORT_BLOCK) * SPLAT_SORT_BLOCK,
    );
    const chunkParamCapacity = Math.max(this._chunkParamCapacity, chunkCount, 1);
    if (this._buffers && capacity === this._capacity && chunkParamCapacity === this._chunkParamCapacity) {
      return;
    }

    this._validateCapacity(capacity);
    this._capacity = capacity;
    this._chunkParamCapacity = chunkParamCapacity;
    if (!this._layouts) {
      this._createLayouts();
      this._createPipelines();
    }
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

  /** 9 条 compute 管线（投影 + 压缩 3 + 基数排序 3 + 参数 2）；绘制管线由 Task 15 按格式缓存。 */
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
    const sortedKeys = this._createBuffer('Splat.sortedKeys', capacity * SORT_BYTES_PER_SPLAT, sortUsage);
    const order = this._createBuffer('Splat.order', capacity * SORT_BYTES_PER_SPLAT, debugUsage);
    const blockHistograms = this._createBuffer('Splat.blockHistograms', 256 * blockCount * 4, sortUsage);
    const digitTotals = this._createBuffer('Splat.digitTotals', 256 * 4, sortUsage);
    const blockOffsets = this._createBuffer('Splat.blockOffsets', blockCount * 4, sortUsage);
    const splatCount = this._createBuffer('Splat.splatCount', 4, debugUsage);
    const dispatchArgs = this._createBuffer('Splat.dispatchArgs', 16, indirectUsage);
    const drawArgs = this._createBuffer('Splat.drawArgs', 20, indirectUsage);

    // 缓冲不变量（R34）：blockOffsets = ceil(容量 / 2048) × 4；blockHistograms = 256 × 块数 × 4。
    const blockCeil = Math.ceil(capacity / SPLAT_SORT_BLOCK);
    this._assertBufferSize('Splat.blockOffsets', blockOffsets, blockCeil * 4);
    this._assertBufferSize('Splat.blockHistograms', blockHistograms, 256 * blockCeil * 4);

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

  private _assertBufferSize(label: string, buffer: GPUBuffer, expected: number): void {
    if (buffer.size !== expected) {
      throw new Error(`SplatPass: 缓冲 ${label} 尺寸 ${buffer.size} B ≠ 不变量 ${expected} B`);
    }
  }

  /**
   * 建常驻绑定组（相机 / 组 1 四个变体 / 组 2 五个），缓冲换新时整体重建。
   * 组 3 的分块绑定组依赖每帧可见分块，由 Task 15 在编码时按块建。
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

    this._bindGroups = { camera, g1Compact, g1Sort, g1Project, g1Draw, g2Compact, g2Radix, g2BlockScan, g2Args };
  }

  private _destroyBuffers(): void {
    for (const buffer of this._bufferList) buffer.destroy();
    this._bufferList.length = 0;
    this._buffers = null;
  }
}

export default SplatPass;

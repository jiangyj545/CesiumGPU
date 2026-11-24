import type { Context } from '../renderer/Context';
import { Primitive } from '../scene/Primitive';
import { ExtrudedGeometry } from './ExtrudedGeometry';
import type { ExtrudedGeometryBuffers, LonLatPoint } from './ExtrudedGeometry';
import { GeometryPipeline } from './GeometryPipeline';
import { allocatePickInstanceIds } from '../picking/InstanceIdPool';

export interface CityBlockBuilderOptions {
  /**
   * 单个分块的顶点+索引缓冲预算（字节）。累计到此阈值即 flush 成独立的
   * Primitive（合并 buffer 路径下一块 = 一次 draw）。默认 128MB，留足
   * 余量避开 WebGPU `maxBufferSize` 上限（主流实现 256MB）。
   */
  maxChunkBytes?: number;
  /**
   * 地表放置分支（透传 `ExtrudedGeometry.flattened`，默认 false）。引擎自
   * 2026-10-22 起为 TRUE WGS84 椭球参数化：两分支地表同面（不再有「默认系
   * 城市悬在影像上空 ~13km」），仅高度施加方式不同（径向缩放 vs 沿法线，
   * 约 3 mm/m 楼高）。既有页面传 true 仍然有效，选项保留以兼容。
   */
  flattenedWorld?: boolean;
  /**
   * RTC 几何中心：真 WGS84 归一化 ECEF [x,y,z]（f64，通常 = 城市锚点的
   * fromDegreesNormalized 值）。透传 `ExtrudedGeometry.origin` 与产出的
   * `Primitive.origin`——顶点相对中心存储（f32 量化亚毫米），深度走
   * encoded-camera 精确路径。缺省 undefined = 绝对世界坐标（旧行为）。
   */
  origin?: [number, number, number];
}

/** 一个分块的纯数据结果（无 GPU 依赖，可直接测试 / 离线检查）。 */
export interface CityBlockChunk {
  /** 合并后的几何（8 float 交错 + 索引），`Primitive` 直接消费。 */
  geometry: ExtrudedGeometryBuffers;
  /**
   * 每顶点实例 id（u32，F12）——builder 内全局唯一的建筑序号（1 起，
   * < 0x800000）。pick 管线把 `0x800000 | instanceId` 渲染进 id 平面，
   * 消费侧（SensorCam / bbox-from-seg）按 bit23 判别实例像素，实现
   * 逐楼 bbox。语义类别仍走 `geometry.semanticIds`（类别 → 调色板）。
   */
  instanceIds: Uint32Array;
  /** 该分块包含的楼栋数。 */
  buildingCount: number;
}

/**
 * CityBlockBuilder - 城市建筑白模批量合批构建器。
 *
 * ## 为什么是合并 buffer 而不是 GPU instancing
 *
 * 每栋建筑 footprint 顶点数不同（矩形 4 点 / L 形 6 点 / 任意多边形），
 * instanced 要求各实例共享同一份顶点布局，不适用。改为把 N 栋楼的顶点
 * 直接拼进一个大 vertex/index buffer：一个 `Primitive` 一次
 * `drawIndexed` 画完整个街区，CPU 侧只有每楼一次 `ExtrudedGeometry.create`
 * + 一次 typed array 拷贝。
 *
 * ## semanticId（F3 分割 pass 铺路）
 *
 * 每顶点 u32 语义 ID 随几何一起合并（`ExtrudedGeometryBuffers.semanticIds`）。
 * 类别 id 不唯一——F12 起 builder 另分配每建筑唯一实例 id（`instanceIds`，
 * builder 内 1 起递增），经 `Primitive` 的第二顶点缓冲进 pick 管线：
 * 类别给调色板、实例给 bbox（见 `CityBlockChunk.instanceIds`）。
 *
 * ## 分块（WebGPU buffer size 上限）
 *
 * 单 buffer 超 `maxBufferSize`（主流 256MB）会创建失败；累计字节数到
 * `maxChunkBytes`（默认 128MB）自动 flush 成独立 chunk → 独立 Primitive。
 */
export class CityBlockBuilder {
  /** 默认分块阈值：128MB（顶点+索引），低于 WebGPU maxBufferSize 上限。 */
  static readonly DEFAULT_MAX_CHUNK_BYTES = 128 * 1024 * 1024;

  private readonly _maxChunkBytes: number;
  /** 地表放置分支（透传 ExtrudedGeometry.flattened；两分支同属 TRUE WGS84 椭球系）。 */
  private readonly _flattenedWorld: boolean;
  /** RTC 几何中心（透传 ExtrudedGeometry/Primitive）；null = 绝对坐标。 */
  private readonly _origin: [number, number, number] | null;

  /** 实例 id 分配上限（23-bit）：pick shader 输出 `0x800000 | id`，bit23 为实例标记位。 */
  static readonly MAX_INSTANCE_ID = 0x7FFFFF;

  /** 当前未 flush 分块的累积段（typed array 切片列表，flush 时拼接）。 */
  private _vertSegs: Float32Array[] = [];
  private _idxSegs: number[] = [];        // 已含分块内顶点基址偏移
  private _semanticSegs: Uint32Array[] = [];
  private _instanceSegs: Uint32Array[] = [];
  // F12 实例 id 经进程级共享分配器领取（与 TilesetPickRegistry 等 0x800000
  // 实例拾取生产方互不相交，见 picking/InstanceIdPool.ts）。
  private _chunkVertFloats = 0;           // 当前分块 vertices 总 float 数
  private _chunkBytes = 0;                // 当前分块 顶点+索引 字节数
  private _chunkBuildings = 0;
  private _chunkVertexBase = 0;           // 当前分块首顶点序号（索引偏移用）

  /** 已 flush 的分块。 */
  private _chunks: CityBlockChunk[] = [];

  private _buildingCount = 0;
  private _triangleCount = 0;

  constructor(options: CityBlockBuilderOptions = {}) {
    this._maxChunkBytes = options.maxChunkBytes ?? CityBlockBuilder.DEFAULT_MAX_CHUNK_BYTES;
    this._flattenedWorld = options.flattenedWorld ?? false;
    this._origin = options.origin ?? null;
  }

  /** 累计楼栋总数。 */
  get buildingCount(): number { return this._buildingCount; }

  /** 累计三角形总数（含所有未 flush 分块）。 */
  get triangleCount(): number { return this._triangleCount; }

  /** 已完成 flush 的分块数 + 当前累积中的 1 块（空 builder 为 0）。 */
  get chunkCount(): number { return this._chunks.length + (this._chunkBuildings > 0 ? 1 : 0); }

  /**
   * 添加一栋建筑（footprint 经纬度环 + 高度米 + 语义 ID）。
   * 空/退化 footprint 静默跳过（与 `ExtrudedGeometry.create` 空缓冲约定一致）。
   * @returns this，支持链式调用
   */
  addBuilding(ring: LonLatPoint[], heightM: number, semanticId = 0): this {
    const g = ExtrudedGeometry.create({
      ring, heightM, semanticId, flattened: this._flattenedWorld,
      ...(this._origin ? { origin: this._origin } : {}),
    });
    if (g.indexCount === 0) return this;

    // F12 实例 id：进程级唯一建筑序号（共享 23-bit 分配器，防跨系统串扰）。
    // semanticId 是类别 id（palette 查表用），不唯一；实例分离靠本 id。
    const instanceId = allocatePickInstanceIds(1);

    // 分块预算：顶点(32B/顶点) + 索引(4B/索引)。放不下且当前块非空 → 先 flush
    const bytes = g.vertices.byteLength + g.indices.byteLength;
    if (this._chunkBuildings > 0 && this._chunkBytes + bytes > this._maxChunkBytes) {
      this._flushChunk();
    }

    this._vertSegs.push(g.vertices);
    this._chunkVertFloats += g.vertices.length;
    this._chunkBytes += bytes;
    this._semanticSegs.push(g.semanticIds);

    const buildingInstances = new Uint32Array(g.vertexCount).fill(instanceId);
    this._instanceSegs.push(buildingInstances);

    const base = this._chunkVertexBase;
    for (let i = 0; i < g.indices.length; i++) {
      this._idxSegs.push(base + g.indices[i]);
    }
    this._chunkVertexBase += g.vertexCount;
    this._chunkBuildings++;
    this._buildingCount++;
    this._triangleCount += g.indexCount / 3;
    return this;
  }

  /**
   * 输出所有分块的纯数据（无 GPU 依赖）。
   * 调用后 builder 仍可继续 addBuilding（后续进入新分块）。
   */
  buildChunks(): CityBlockChunk[] {
    if (this._chunkBuildings > 0) this._flushChunk();
    return this._chunks;
  }

  /**
   * 构建 `Primitive` 列表（每分块一个，一次 `drawIndexed` 画一块）。
   * 白模默认：`Color.WHITE` 基色（Primitive 缺省）+ 标准光照管线，
   * 顶点直接烘焙在归一化 ECEF 世界系（modelMatrix 恒等）。
   *
   * 注意：返回的 Primitive 必须经 `scene.addPrimitive(p)` 入场 —— 该方法
   * 会补建 opaque bind group；直接 `scene.primitives.add(p)` 会因缺
   * bind group 被 `Primitive.drawOpaque` 静默跳过（不渲染、不报错）。
   * @param context WebGPU 上下文（`viewer.context`）
   */
  build(context: Context): Primitive[] {
    const chunks = this.buildChunks();
    const out: Primitive[] = [];
    for (const c of chunks) {
      // WebGPU 禁止零尺寸 buffer（空几何块跳过）
      if (c.geometry.indexCount === 0 || c.geometry.vertices.byteLength === 0) continue;
      out.push(new Primitive(context, {
        vertices: c.geometry.vertices,
        indices:  c.geometry.indices,
        instanceIds: c.instanceIds,
        ...(this._origin ? { origin: this._origin } : {}),
      }));
    }
    return out;
  }

  /** 拼接当前累积段为独立分块，重置累积状态。 */
  private _flushChunk(): void {
    const vertices = new Float32Array(this._chunkVertFloats);
    let off = 0;
    for (const seg of this._vertSegs) { vertices.set(seg, off); off += seg.length; }

    const semanticIds = new Uint32Array(vertices.length / GeometryPipeline.VERTEX_STRIDE);
    off = 0;
    for (const seg of this._semanticSegs) { semanticIds.set(seg, off); off += seg.length; }

    const instanceIds = new Uint32Array(vertices.length / GeometryPipeline.VERTEX_STRIDE);
    off = 0;
    for (const seg of this._instanceSegs) { instanceIds.set(seg, off); off += seg.length; }

    const chunk: CityBlockChunk = {
      geometry: {
        vertices,
        indices: Uint32Array.from(this._idxSegs),
        vertexCount: vertices.length / GeometryPipeline.VERTEX_STRIDE,
        indexCount: this._idxSegs.length,
        semanticIds,
      },
      instanceIds,
      buildingCount: this._chunkBuildings,
    };
    this._chunks.push(chunk);

    this._vertSegs = [];
    this._idxSegs = [];
    this._semanticSegs = [];
    this._instanceSegs = [];
    this._chunkVertFloats = 0;
    this._chunkBytes = 0;
    this._chunkBuildings = 0;
    this._chunkVertexBase = 0;
  }
}

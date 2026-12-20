import { Context } from '../renderer/Context';
import { validateSseScale } from '../core/AutoQuality';
import { Primitive, type TerrainPipelines } from './Primitive';
import {
  DRAPE_PARAMS_OFFSETS,
  DRAPE_PARAMS_UBO_SIZE,
  DRAPE_SLOT_COUNT,
  DRAPE_TEXTURE_COUNT,
} from '../shaders/GBufferShader';
import { EllipsoidGeometry } from './EllipsoidGeometry';
import { Camera } from './Camera';
import { ImageryLayerCollection } from '../imagery/ImageryLayerCollection';
import { ImageryLayer } from '../imagery/ImageryLayer';
import type { TileTextureCache } from '../imagery/TileTextureCache';
import { TileKey } from '../imagery/TileKey';
import { Color } from '../math/Color';
import { Matrix4 } from '../math/Matrix4';
import { Cartesian3 } from '../math/Cartesian3';
import { TerrainLayer } from '../terrain/TerrainLayer';
import type { TerrainRenderTile } from '../terrain/TerrainLayer';
import type { TerrainProvider, TerrainMeshData, TerrainTilingScheme } from '../terrain/TerrainProvider';
import { geographicTileBounds, webmercatorTileBounds } from '../terrain/TerrainProvider';
import {
  clipTerrainMeshForCoverage,
  terrainCoverageByTile,
  type TerrainCoverage,
} from './terrainCoverageClip';

export interface GlobeOptions {
  /** Number of longitude partitions. Default: 128 */
  stackPartitions?: number;
  /** Number of latitude partitions. Default: 64 */
  slicePartitions?: number;
  /** Base ocean/land color (used when no imagery is loaded). */
  baseColor?: Color;
  /**
   * 地形多纹理披覆的选层阈值（像素/纹素，缺省 0.5）：每块 webmercator 地形瓦片的
   * 绑定层级 = clamp(按影像层同一 SSE 公式、此阈值算出的层级, 地形层级, 地形层级 + 2)。
   * 见 {@link Globe.terrainDrapingScreenSpaceError}。Default: 0.5
   */
  terrainDrapingScreenSpaceError?: number;
}

/** {@link Globe.terrainDrapeStats} 的返回值（只读统计，供检查 agent / HUD 用）。 */
export interface TerrainDrapeStats {
  /**
   * 走多纹理披覆的地形条目数。按条目计：webmercator 一块地形一个条目；geographic
   * 跨 mercator 行界的块拆成 `#n` / `#s` 两个条目各算一个（未拆的整块算一个）。
   */
  tiles: number;
  /**
   * 按地形方案的条目数：`webmercator`（ArcGIS LERC / Terrarium）/ `geographic`
   * （7777 量化网格）。同一时刻 Globe 只挂一个地形层，所以其中一项恒为 tiles、
   * 另一项为 0——分两项是为了 HUD / 检查脚本不必再去读 provider。
   */
  byScheme: { webmercator: number; geographic: number };
  /**
   * 按「绑定层级 L − 地形层级 z」的**条目**直方图（键 = 差值 0/1/2）。口径：L 是网格
   * 层级——这块地形想要多细（SSE 规则 + 滞回的结果），按条目计；它不反映槽位此刻
   * 实际绑到的纹理层级，流送期槽位可能还落在祖先上。实际到位的清晰度看
   * {@link bySlotLevelDelta} / {@link ownSlots}。
   */
  byLevelDelta: Record<number, number>;
  /** 已绑定的槽位总数（含兜底 1×1 的槽）。 */
  slots: number;
  /** 绑到了真实影像纹理的槽数（自己的或祖先的）。 */
  realSlots: number;
  /** 绑到子瓦片自己纹理（ancestorLevels = 0，分辨率真正到位）的槽数。 */
  ownSlots: number;
  /** 绑 1×1 兜底色的槽数。 */
  fallbackSlots: number;
  /**
   * 按「槽位实际绑定纹理层级 − 地形层级」的**槽**直方图（只数真实纹理槽，兜底槽见
   * {@link fallbackSlots}）。验收「绑定层级 ≥ z+1 的占比」按条目用 byLevelDelta、
   * 按实际纹理用本表，两种口径都算得出来。
   */
  bySlotLevelDelta: Record<number, number>;
  /**
   * 同一块地形同时有整块条目与段条目的块数。keep 集精确到当前模式后，只在拆段 / 整块
   * 模式切换的 keep-stale 宽限帧（≤ TERRAIN_STALE_GRACE_FRAMES 帧）内短暂 > 0；
   * 稳定画面里持续 > 0 就是异常（两种几何重叠着画 → 深度打架 / 暗带）。geographic 以外恒 0。
   */
  overlappingTiles: number;
}

/**
 * Globe - Renders the Earth as a WGS84 ellipsoid.
 * Matches Cesium's Globe API.
 */
export class Globe {
  /** Show/hide the globe. */
  show: boolean = true;

  /**
   * Sun-light shading on the globe surface (CesiumJS `globe.enableLighting`
   * semantics). 默认 `true`（与 CesiumJS `globe.enableLighting = true` 的默认
   * 一致）：球面（底座椭球 + 影像瓦片 + 地形瓦片 + 极地填充）走 globe 专用
   * 管线（GBufferShader 的 fs_globe 入口，法线 w 通道写地表标记），光照 pass
   * 据标记处理地表像素——地表照常走光照循环 / CSSM 阴影 / 云影 / AP 雾 / limb
   * haze（与模型同口径），只有三处地表特例：镜面项置零（gGlobeSpecScale = 0）+
   * 循环后总系数下限 ≥ 反照率×0.3（GLOBE_AMBIENT_FLOOR，夜面 / 阴影内不再黑成洞）
   * + LDR 尾段跳过 Reinhard/gamma（影像是 sRGB 显示色数据，正对光的平地画面 ≈
   * 反照率原样，±10% 曝光校准，见 LightingShader 地表特例与 globeShade 纯函数）。
   *
   * 设为 `false`：球面整体走 unlit 管线输出原始反照率（全球均匀亮，排查光照
   * 问题 / 想要纯影像底图时用）。原默认 false 的理由——固定太阳把背光半球压到
   * `ambient × albedo`（≈5%），与太空背景分不清黑成洞——已由夜面下限解决。
   */
  enableLighting = true;

  /**
   * 地形多纹理披覆的选层阈值（像素/纹素，缺省 0.5，可运行时改）。
   *
   * **大白话**：挂了地形后，每块地形瓦片不再只贴一张「能完整盖住它的最低层」影像
   * （z12 地形 ≈ 33 米/像素，L15–L18 的细节用不上），而是最多叠 16 张更细的影像
   * 子瓦片，看着哪块地面就掏哪张。贴多细由这个阈值定：按影像层四叉树的**同一个**
   * SSE 公式（一个纹素在屏幕上占几个像素）、在瓦片中心算出「选层会停下的层级」
   * L_sse，再夹到 [地形层级 z, z + 2]——子瓦片数恰好 1 / 4 / 16，上限 = WebGPU
   * 片元阶段采样纹理的默认限制 16（组 1 一张 + 组 2 十五张），不申请额外设备限制。
   *
   * **术语**：SSE（screen space error）= 纹素的屏幕投影像素数；阈值 1.0 = 纹素与
   * 像素 1:1。0.5 = 推荐缺省（近场 +1/+2 级、远场自然落回 z 级一张，显存可控）；
   * 0.25 = CesiumJS 对齐档（近场几乎全部顶到 z+2，显存约 ×2；评估报告里 9 km 机位
   * 预测 258 → 576 张）；再小没有收益——子瓦片数已被 z+2 封顶。作用于接入地形管线
   * 后的全部地形（webmercator：ArcGIS LERC / Terrarium；geographic：7777 量化网格，
   * 拆段各按段矩形算）；未接入地形管线时两种方案都走单纹理路径，本值不参与。
   */
  terrainDrapingScreenSpaceError: number;

  /** Base colour (ocean/land) shown when no imagery layer is loaded. */
  baseColor: Color;

  /**
   * Imagery layers composited onto the globe surface. When the collection is
   * empty the globe renders the legacy single-texture path (procedural /
   * world.jpg); otherwise per-tile primitives surface the topmost visible
   * layer's tiles (the legacy texture stays visible underneath as fallback).
   */
  readonly layers = new ImageryLayerCollection();

  private _context: Context;
  private _primitive: Primitive | null = null;
  private _options: Required<GlobeOptions>;
  private _imageryTexture: GPUTexture | null = null;
  /**
   * 旧版单纹理底图（{@link loadImageryTexture} / {@link generateProceduralTexture}）的重放回调：
   * `device.lost` 原地恢复时 {@link disposeGpu} 销毁 `_imageryTexture`，{@link initialize} 重建
   * 底座图元后据此重新生成同样的纹理。null = 未使用旧版底图（走影像层路径）。正常首建时为 null。
   */
  private _legacyImageryReplay: (() => void) | null = null;

  // ── Tile rendering state (active when layers exist) ────────────────────────
  private _opaquePipeline: GPURenderPipeline | null = null;
  private _tileSampler: GPUSampler | null = null;
  /** Live tile primitives, keyed by tile key. */
  private _tilePrimitives = new VersionedMap<TilePrimitiveEntry>();
  /**
   * 影像瓦片的绘制顺序缓存（按 tile key 升序，见 {@link _sortedImagery}）；null = 需重排。
   * `_tilePrimitives` 的任何增删（都在 {@link _syncTilePrimitives} / {@link _clearTilePrimitives}
   * 里）把它置空。
   */
  private _imageryDrawOrder: Array<[string, TilePrimitiveEntry]> | null = null;
  /** {@link _imageryDrawOrder} 对应的 `_tilePrimitives.version`（版本相同即集合逐项同一）。 */
  private _imageryDrawOrderVersion = -1;
  /**
   * 影像 / 地形绘制集合发生变化的无符号计数（只增不减；对外见 {@link contentVersion}）。
   * 只做计数，不参与任何绘制决策。计数点：`_syncTilePrimitives`（影像增删 / 重建）、
   * `update`（地形集合变化）、`_syncTerrainDrapeTile`（披覆只换绑定）。
   */
  private _contentVersion = 0;
  /**
   * 影像壳当前的径向缩放量（归一化半径比例；1.0 = 与椭球面重合）。影像瓦片、
   * 极地填充与底座椭球的几何恒按 h=0 基面生成，挂地形后由
   * {@link Globe._applyImageryShellScale} 把这三类图元的 `modelMatrix` 原地写成
   * 「缩放量 × 单位阵」（向地心的均匀径向缩放）——下沉量不再烘进顶点，挂 / 卸
   * 地形零几何重建、零缓存失效。挂地形 = `IMAGERY_SHELL_SCALE_WITH_TERRAIN`
   * （整壳压到地形壳以下），不挂 = 1.0（模型落地、拾取回到地表）。
   */
  private _imageryShellScale = 1.0;
  /**
   * Polar fill patches (north + south): Web Mercator imagery has no coverage
   * poleward of ±85.0511°, and pole-row tiles from common providers carry
   * near-black filler pixels in their top rows — smearing them poleward
   * paints the caps black with a hard dark circle at 85.05°. CesiumJS fills
   * imagery-less regions with a flat colour; each pole gets one flat
   * ice-white segment per ROOT column, edge-shared with the pole row tiles
   * (same radius) plus a short skirt tucked underneath (see
   * {@link Globe._syncPolarFills}).
   */
  private _polarFills: { north: TilePrimitiveEntry[] | null; south: TilePrimitiveEntry[] | null } = {
    north: null,
    south: null,
  };
  /** Flat 1×1 ice-white texture shared by all polar fill segments. */
  private _iceTexture: GPUTexture | null = null;
  /** ROOT column count the current fill segments were built for. */
  private _polarFillColumns = -1;
  /** CPU geometry cache keyed by `"<tileKey>#<ancestorLevels>"`. */
  private _geometryCache = new Map<string, CachedTileGeometry>();
  /**
   * Disposable 1×1 texture swapped onto a tile primitive right before its
   * destruction: `Primitive.destroy()` destroys the texture the primitive
   * currently holds, which for tile primitives is a texture shared via the
   * layer's LRU cache (ancestor-fallback textures are referenced by several
   * primitives). Without the swap, destroying one tile's primitive would
   * destroy a texture other primitives still bind → "Destroyed texture used
   * in a submit" → the whole command buffer is dropped (black frame).
   */
  private _detachTexture: GPUTexture | null = null;

  // ── Terrain rendering state (active when a provider is attached) ──────────
  /** Terrain streaming layer (null until setTerrainProvider is called). */
  private _terrainLayer: TerrainLayer | null = null;
  /**
   * 全局 SSE 缩放系数（自动画质用，缺省 1）。本类是地形 + 影像 + 披覆阈值的唯一扇出点：
   * 写入即下发到当前地形层、全部影像成员层与合成层（合成层不是集合成员，单独下发），
   * 两处披覆阈值读点按 `terrainDrapingScreenSpaceError × _sseScale` 取值。
   * 系数为 1 时 `x × 1` 精确——缺省路径逐位不变，且 `update` 首行的重下发不执行。
   */
  private _sseScale = 1;
  /** Live terrain tile primitives, keyed by rendered tile key. */
  private _terrainPrimitives = new VersionedMap<TilePrimitiveEntry>();
  /**
   * 地形图元绘制顺序缓存（按 tile key 升序，见 {@link _sortedTerrain}）；取用前按 Map 版本自校验。
   * `null` = 需重排。
   */
  private _terrainDrawOrder: Array<[string, TilePrimitiveEntry]> | null = null;
  /** {@link _terrainDrawOrder} 对应的 `_terrainPrimitives.version`（版本相同 ⇒ 集合逐项同一）。 */
  private _terrainDrawOrderVersion = -1;
  /** 上次 update 看到的地形绘制顺序数组（按数组身份判断地形集合是否变过，见 update）。 */
  private _terrainOrderSeen: Array<[string, TilePrimitiveEntry]> | null = null;
  /** CPU geometry cache for terrain meshes, keyed `terrain:<key>#<levels>`. */
  private _terrainGeometryCache = new Map<string, CachedTileGeometry>();
  /** 1×1 earthy texture bound to terrain tiles with no resolvable imagery. */
  private _terrainFallbackTexture: GPUTexture | null = null;
  /**
   * 地形多纹理披覆管线（{@link Scene.initialize} 经 {@link setTerrainPipelines} 交来；
   * null = 未接入——webmercator 地形退回单纹理路径，与接入前逐字节一致）。
   */
  private _terrainPipelines: TerrainPipelines | null = null;
  /**
   * 披覆子瓦片的请求清单（key → 子瓦片 + 优先级 = 地形瓦片相机距离）：每次整批
   * 重新解析 drape 槽位时清空重填，再整批交给 `ImageryLayer.ensureTiles`；整帧跳过
   * 解析的帧原样沿用，请求照常推进。无地形时清空。
   */
  private _drapeRequests = new Map<string, { tile: TileKey; priority: number }>();
  /**
   * 整帧跳过逐瓦片 drape 解析的依据（都没变 → 每槽解析结果必然与上帧相同）：
   * 相机（位置 / fov / 视口高）、选层阈值、地形层身份与渲染集版本、影像纹理缓存
   * 代数，外加「还有条目的层级滞回候选没落定」（候选要逐帧推进，不能跳）。
   */
  private _drapeCamX = NaN;
  private _drapeCamY = NaN;
  private _drapeCamZ = NaN;
  private _drapeFov = NaN;
  private _drapeViewportHeight = -1;
  private _drapeImageryLayer: ImageryLayer | null = null;
  private _drapeTerrainLayer: TerrainLayer | null = null;
  private _drapeRenderVersion = -1;
  private _drapeCacheGeneration = -1;
  private _drapeThreshold = NaN;
  private _drapePendingSwitches = 0;
  /**
   * 纹理 pin 的持有数表（key → 记录了该 pinKey 的条目数），每帧开头按当前条目重建
   * 一次；条目在帧内创建 +1、销毁 −1，减到 0 才真正 `unpin`。替代了原先每次
   * unpin 都对两个条目 Map 做 O(N) 扫描找共享持有者——多纹理后每块地形最多 16 个
   * 槽位键，rebind 又频繁，O(16·N²) 不可接受；每帧重建则计数不会漂移。
   */
  private _pinHolders = new Map<string, number>();
  /**
   * `_pinHolders` 是否需要在新帧开头全量重建（第三波 C T2）：条目几何 / 绑定键的任何
   * 增删都先经 {@link _addPinHolder} / {@link _releasePinHolder} 把这里标脏；无 pin 增删
   * 的稳态帧跳过 O(条目×槽位) 的全量重建（表与当前条目逐项一致）。
   */
  private _pinHoldersDirty = true;
  /** {@link _rebuildPinHolders} 进行中（其内部计数不应把表标脏）。 */
  private _rebuildingPinHolders = false;
  /**
   * 地形覆盖表缓存：`terrainCoverageByTile` 的输出只依赖 renderTiles 的**坐标集**与切片
   * 方案，而坐标集变化必经 `renderSetVersion`（成员键集变化）——版本不变直接复用。
   */
  private _coverageCache: {
    layer: TerrainLayer;
    scheme: TerrainTilingScheme;
    version: number;
    map: Map<string, TerrainCoverage>;
  } | null = null;
  /** 影像瓦片 key 集版本（`_tilePrimitives` 增删时 +1）；影像抑制集合签名缓存的失效依据。 */
  private _tilePrimitivesRev = 0;
  /** 地形图元内容版本（`_terrainPrimitives` 新建 / 替换 / 退役 / 重绑时 +1）；同上。 */
  private _terrainPrimitivesRev = 0;
  /** 上次计算影像抑制签名时的地形 / 影像版本（都没变 → ready 集与签名必然不变，跳过重算）。 */
  private _imagerySkipTerrainRev = -1;
  private _imagerySkipImageryRev = -1;
  /** {@link _syncTerrainPrimitives} 稳态快路径快照（null = 尚无可用快照）。 */
  private _terrainSyncSnapshot: TerrainSyncSnapshot | null = null;
  /** {@link _syncTilePrimitives} 稳态快路径快照（null = 尚无可用快照）。 */
  private _tileSyncSnapshot: TileSyncSnapshot | null = null;
  /**
   * Imagery flat tiles to SUPPRESS in {@link drawTiles}: keys whose mercator
   * rectangle is FULLY covered by the terrain tile union (tile-exact — a
   * mesh-free gap keeps its imagery, no black holes). Rebuilt by
   * {@link _syncTerrainPrimitives} only when the terrain/imagery key
   * signature or draping readiness changes (see postmortem in drawTiles).
   */
  private _imagerySkipKeys = new Set<string>();
  /** Last signature the skip-set was computed for ('' = never). */
  private _imagerySkipSig = '';
  /**
   * Retired tile primitives awaiting their in-flight grace window before
   * GPU destruction (see `_destroyTilePrimitive`: `Primitive.destroy()`
   * frees vertex/index buffers IMMEDIATELY, which invalidates still-
   * executing submits → per-tile black frames during upgrade streams).
   * 多纹理条目的参数 UBO 随图元一起延迟销毁（组 2 还被在途 submit 引用）。
   */
  private _retiredPrimitives: Array<{ primitive: Primitive; frame: number; drapeBuffer: GPUBuffer | null }> = [];
  private _frameIndex = 0;

  /** Scale factor: globe radius in normalised units = 1.0 */
  static readonly RADIUS = 1.0;

  constructor(context: Context, options: GlobeOptions = {}) {
    this._context = context;
    this._options = {
      stackPartitions: options.stackPartitions ?? 128,
      slicePartitions: options.slicePartitions ?? 64,
      baseColor:       options.baseColor ?? new Color(0.1, 0.35, 0.6, 1.0),
      terrainDrapingScreenSpaceError: options.terrainDrapingScreenSpaceError ?? DEFAULT_TERRAIN_DRAPE_SSE,
    };
    this.baseColor = this._options.baseColor;
    this.terrainDrapingScreenSpaceError = this._options.terrainDrapingScreenSpaceError;
  }

  /**
   * Build the globe geometry and upload it to the GPU.
   * Call once during scene initialization.
   */
  initialize(): Primitive {
    const geom = new EllipsoidGeometry({
      radii:           new Cartesian3(6378137.0, 6378137.0, 6356752.3142),
      stackPartitions: this._options.stackPartitions,
      slicePartitions: this._options.slicePartitions,
    });

    const { vertices, indices } = geom.createInterleavedBuffer();

    this._primitive = new Primitive(this._context, {
      vertices,
      indices,
      color:       this.baseColor,
      translucent: false,
    });

    // Scale model matrix: the geometry is built on a unit sphere, scale by EARTH_SCALE
    // so the globe fills the normalised space (radius = 1).
    // Since EllipsoidGeometry normalises radii to 1.0, the model matrix is identity
    // — except for the imagery-shell radial scale below.
    // 底座椭球是影像壳的一部分：挂地形后随壳整体径向下沉（_imageryShellScale，
    // 未挂地形时即单位阵），与影像瓦片 / 极地填充同一缩放量。
    Matrix4.fromUniformScale(this._imageryShellScale, this._primitive.modelMatrix);

    // 恢复路径（device.lost 后重跑 initialize）：旧版单纹理底图按原来源重放（正常首建时为 null）
    const replay = this._legacyImageryReplay;
    if (replay !== null) replay();

    return this._primitive;
  }

  get primitive(): Primitive | null { return this._primitive; }

  /**
   * 影像壳当前的径向缩放量（归一化半径比例）：`1.0` = 与椭球面重合（未挂
   * 地形），挂地形后为 `IMAGERY_SHELL_SCALE_WITH_TERRAIN`（< 1，整壳压到地形
   * 壳以下）。影像瓦片 / 极地填充 / 底座椭球图元的 `modelMatrix` 即
   * 「该值 × 单位阵」（矩阵按 f32 存储）；地形瓦片图元恒为单位阵，不在此列。
   */
  get imageryShellRadiusScale(): number { return this._imageryShellScale; }

  /**
   * Terrain streaming layer, or `null` while no provider is attached (the
   * flat-ellipsoid path is used). Consumed by terrain-aware picking via
   * `Camera.pickGlobe` / `Measure.clampToTerrain` / draw handlers.
   */
  get terrainLayer(): TerrainLayer | null { return this._terrainLayer; }

  /**
   * 影像 / 地形绘制集合发生变化的无符号计数（只增不减）：TAA 用它限制历史权重——
   * `Scene.render` 发现它变了就调 `taa.notifyContentChange()`，新到位的瓦片按短历史采纳。
   * 无影像层 / 无地形的页面它恒为 0（不进任何计数点）。
   */
  get contentVersion(): number { return this._contentVersion; }

  /**
   * 全局 SSE 缩放系数（自动画质用）：地形、影像（含合成层）与地形披覆选层阈值的**唯一**
   * 扇出点。写入即下发到当前地形层、全部影像成员层与合成层；地形多纹理披覆的选层阈值
   * 同步放大（实际阈值 = `terrainDrapingScreenSpaceError × 本系数`）。> 1 选更粗；
   * 缺省 1 = 各层构造期阈值。幂等：值不变不下发。
   * 3D Tiles / OSGB 不在本属性覆盖范围内——它们经 `Scene.registerLodSource` 登记，
   * 由自动画质运行时另行分发。
   * @throws RangeError 写入非有限或 ≤ 0 的值。
   */
  get sseScale(): number { return this._sseScale; }
  set sseScale(v: number) {
    const s = validateSseScale(v);
    if (s === this._sseScale) return;
    this._sseScale = s;
    this._pushSseScale();
  }

  /**
   * 把当前系数下发到全部选层源。{@link update} 首行在系数 ≠ 1 时每帧调一次（各源的
   * `setSseScale` 值不变即早退，常态只是几次浮点比较）：这样换地形 provider
   * （{@link setTerrainProvider} 会新建 TerrainLayer）、增删影像层、可见集变化导致合成层
   * 重建之后都不需要额外钩子——新建的层在下一次 update 选层之前就拿到系数。
   * 系数为 1 时不走这里：新层缺省就是 1，且不去访问 `layers.renderLayer`
   * （≥2 个可见层时该 getter 会顺手创建合成层）。
   */
  private _pushSseScale(): void {
    this._terrainLayer?.setSseScale(this._sseScale);
    for (const layer of this.layers) layer.setSseScale(this._sseScale);
    // 合成层不是集合成员，单独下发（单可见层时 renderLayer 就是那个成员，重复下发幂等）
    this.layers.renderLayer?.setSseScale(this._sseScale);
  }

  /**
   * True while the imagery quadtree owns the globe surface (any layer in the
   * collection, visible or hidden — hidden layers warm their roots too, so
   * the pinned L2 roots always cover the planet). In that state GBufferPass
   * skips the base sphere entirely (CesiumJS architecture: the tile quadtree
   * IS the globe surface; a second sphere underneath would only compete in
   * the depth buffer and force lift offsets at every seam). The base sphere
   * still draws for the legacy single-texture / procedural path (no layers).
   */
  get surfaceIsQuadtree(): boolean {
    return this.layers.length > 0;
  }

  /**
   * Attach (or detach with `null`) a terrain provider. While attached the
   * globe streams terrain meshes each frame and renders displaced tile
   * geometry instead of the flat per-tile regions.
   */
  setTerrainProvider(provider: TerrainProvider | null): void {
    // 影像壳缩放是运行时状态：挂地形 → 整壳压到地形壳以下；卸载 → 回到椭球面
    // （模型落地、拾取回到地表）。必须放在下面 `if (!provider) return` 之前——
    // 卸载路径走不到它之后的代码。判据与该早退同一写法（真值而非 `!== null`），
    // 两条分支取到的缩放量才始终一致；值不变即不重写（重复挂 / 卸载幂等）。
    const shellScale = provider ? IMAGERY_SHELL_SCALE_WITH_TERRAIN : 1.0;
    if (shellScale !== this._imageryShellScale) {
      this._imageryShellScale = shellScale;
      this._applyImageryShellScale();
    }

    this._clearTerrainPrimitives();
    this._terrainGeometryCache.clear();
    // 地形没了 / 换了：稳态快路径快照与覆盖表缓存一并作废。
    this._terrainSyncSnapshot = null;
    this._coverageCache = null;
    // 地形没了 / 换了：上一批披覆子瓦片请求作废（新地形层的首次同步会整批重填）。
    this._clearDrapeRequests(this.layers.renderLayer);
    if (this._terrainLayer !== null) {
      this._terrainLayer.destroy();
      this._terrainLayer = null;
    }
    if (!provider) return;

    this._terrainLayer = new TerrainLayer({
      provider,
      // A tile mesh arrived: drop its cached geometry (it may have been built
      // from a parent-mesh fallback) so the primitive rebuilds from real
      // terrain on the next sync.
      onTileReady: (z, x, y) => {
        const prefix = `terrain:${z}/${x}/${y}`;
        for (const cacheKey of this._terrainGeometryCache.keys()) {
          if (cacheKey.startsWith(prefix)) this._terrainGeometryCache.delete(cacheKey);
        }
        const stale = this._terrainPrimitives.get(`${z}/${x}/${y}`);
        if (stale !== undefined) {
          this._destroyTilePrimitive(stale);
          this._terrainPrimitives.delete(`${z}/${x}/${y}`);
          this._terrainPrimitivesRev++;
        }
        // 第十案：拆段条目 key 带 #n/#s 段后缀——真网格到达时与整块条目
        // 同语义失效（parent-mesh fallback 几何必须重建）。
        for (const segKey of [`${z}/${x}/${y}#n`, `${z}/${x}/${y}#s`]) {
          const staleSeg = this._terrainPrimitives.get(segKey);
          if (staleSeg !== undefined) {
            this._destroyTilePrimitive(staleSeg);
            this._terrainPrimitives.delete(segKey);
            this._terrainPrimitivesRev++;
          }
        }
      },
    });
  }

  /**
   * Load a texture from an HTMLImageElement and apply it to the globe.
   */
  loadImageryTexture(image: HTMLImageElement): void {
    if (!this._primitive) return;
    const device = this._context.device;
    // 恢复路径重放：同一张已加载的 HTMLImageElement 可再次 createImageBitmap
    this._legacyImageryReplay = () => this.loadImageryTexture(image);

    createImageBitmap(image).then(bitmap => {
      // 异步解码期间设备被 recreate() 换掉 / 底座图元被 disposeGpu() 释放：丢弃结果，
      // 不用旧 device 建纹理（W3 审查 V2）。纹理创建前同步检查，不存在竞态窗口。
      if (device !== this._context.device || !this._primitive) {
        bitmap.close();
        return;
      }
      const texture = device.createTexture({
        label:  'Globe.Imagery',
        size:   { width: bitmap.width, height: bitmap.height },
        format: 'rgba8unorm',
        usage:  GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
        mipLevelCount: 1,
      });

      device.queue.copyExternalImageToTexture(
        { source: bitmap },
        { texture },
        { width: bitmap.width, height: bitmap.height }
      );

      // TODO: generate mipmaps if needed

      // WebGPU requires mipmapFilter:'linear' whenever maxAnisotropy > 1.
      // mipLevelCount is 1 so mipmapFilter has no visual effect, but the
      // validator enforces the constraint and rejects 'nearest' (the default).
      const sampler = device.createSampler({
        minFilter:    'linear',
        magFilter:    'linear',
        mipmapFilter: 'linear',
        addressModeU: 'repeat',
        addressModeV: 'clamp-to-edge',
        // 2026-11-28 对齐 CesiumJS（默认硬件上限）从 4 提到 16，依据 eval-vs-cesium + drape-resolution-design 第零步；仍 ≤ WebGPU 上限 16。
        maxAnisotropy: 16,
      });

      this._imageryTexture?.destroy();
      this._imageryTexture = texture;
      this._primitive?.setTexture(texture, sampler);
      bitmap.close();
    }).catch(err => console.error('Globe: failed to create texture bitmap:', err));
  }

  /**
   * Generate and apply a procedural Earth-like texture entirely in the browser.
   * Uses a 2D canvas with trig-based continent approximation, ocean gradients
   * and polar ice caps. No network request needed.
   */
  generateProceduralTexture(): void {
    if (!this._primitive) return;
    // 恢复路径重放：程序化底图无需外部输入，直接重新生成
    this._legacyImageryReplay = () => this.generateProceduralTexture();

    const W = 1024, H = 512;
    const canvas = document.createElement('canvas');
    canvas.width  = W;
    canvas.height = H;
    const ctx = canvas.getContext('2d')!;
    const imgData = ctx.createImageData(W, H);
    const data = imgData.data;

    for (let py = 0; py < H; py++) {
      // lat in [-π/2, π/2], lon in [-π, π]
      const lat = (0.5 - (py + 0.5) / H) * Math.PI; // py=0 → +π/2 (north pole), py=H-1 → -π/2 (south pole)
      const absLat = Math.abs(lat);

      for (let px = 0; px < W; px++) {
        const lon = ((px + 0.5) / W - 0.5) * 2 * Math.PI;
        const i = (py * W + px) * 4;

        // ── Polar ice caps ────────────────────────────────────────────────
        if (absLat > 1.22) { // > ~70°
          const blend = Math.min(1, (absLat - 1.22) / 0.35);
          data[i]   = Math.round(210 + 45 * blend);
          data[i+1] = Math.round(225 + 30 * blend);
          data[i+2] = Math.round(235 + 20 * blend);
          data[i+3] = 255;
          continue;
        }

        // ── Continent mask (trig-based approximation) ─────────────────────
        // Weighted sum of harmonics: positive → land, negative → ocean
        const n =
          0.4 * Math.sin(lon * 1.5 - 0.4) * Math.cos(lat * 2.2) +
          0.3 * Math.sin(lon * 3.0 + 1.0) * Math.cos(lat * 1.8 + 0.3) +
          0.2 * Math.sin(lon * 2.5 + 2.5) * Math.cos(lat * 3.5 - 0.5) +
          0.15 * Math.cos(lon * 4.0 - 1.0) * Math.sin(lat * 2.0 + 1.0);
        const land = n > 0.08;

        // ── Ocean: dark blue → lighter blue by latitude ───────────────────
        if (!land) {
          const depthShade = 0.6 + 0.4 * Math.cos(lat);
          data[i]   = Math.round(15  + 25  * depthShade);
          data[i+1] = Math.round(60  + 55  * depthShade);
          data[i+2] = Math.round(130 + 70  * depthShade);
          data[i+3] = 255;
        } else {
          // ── Land: green lowlands → brownish highlands ─────────────────
          const elevation = Math.max(0, n - 0.08);
          const highFactor = Math.min(1, elevation * 5);
          const r = Math.round(40  + 100 * highFactor + 20 * (1 - highFactor));
          const g = Math.round(110 - 30  * highFactor + 30 * (1 - highFactor));
          const b = Math.round(30  + 20  * highFactor);
          // Snow line on high terrain
          if (elevation > 0.18) {
            const snowBlend = Math.min(1, (elevation - 0.18) / 0.10);
            data[i]   = Math.round(r + (220 - r) * snowBlend);
            data[i+1] = Math.round(g + (225 - g) * snowBlend);
            data[i+2] = Math.round(b + (230 - b) * snowBlend);
          } else {
            data[i]   = r;
            data[i+1] = g;
            data[i+2] = b;
          }
          data[i+3] = 255;
        }
      }
    }

    ctx.putImageData(imgData, 0, 0);

    createImageBitmap(canvas).then(bitmap => {
      const device = this._context.device;
      // 异步解码期间底座图元被释放（disposeGpu / destroy）：丢弃结果，不建孤儿纹理（W3 审查 V2）。
      if (!this._primitive) {
        bitmap.close();
        return;
      }
      const texture = device.createTexture({
        label:         'Globe.ProceduralEarth',
        size:          { width: bitmap.width, height: bitmap.height },
        format:        'rgba8unorm',
        usage:         GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
        mipLevelCount: 1,
      });
      device.queue.copyExternalImageToTexture(
        { source: bitmap },
        { texture },
        { width: bitmap.width, height: bitmap.height }
      );
      bitmap.close();

      const sampler = device.createSampler({
        minFilter:    'linear',
        magFilter:    'linear',
        addressModeU: 'repeat',
        addressModeV: 'clamp-to-edge',
      });

      this._imageryTexture?.destroy();
      this._imageryTexture = texture;
      this._primitive?.setTexture(texture, sampler);
    }).catch(console.error);
  }

  /**
   * Load imagery from a URL.
   */
  async loadImageryFromUrl(url: string): Promise<void> {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    await new Promise<void>((resolve, reject) => {
      img.onload  = () => resolve();
      img.onerror = () => reject(new Error(`Failed to load imagery: ${url}`));
      img.src     = url;
    });
    this.loadImageryTexture(img);
  }

  // ── Imagery tile rendering (T1.1) ───────────────────────────────────────────

  /**
   * Give the globe the shared opaque pipeline so tile primitives can build
   * their bind groups. Called once by {@link Scene.initialize}.
   */
  setOpaquePipeline(pipeline: GPURenderPipeline): void {
    this._opaquePipeline = pipeline;
  }

  /**
   * 交给地形多纹理披覆管线（{@link Scene.initialize} 调一次，晚于
   * {@link setOpaquePipeline}）：接入后 webmercator 地形走「逐地形瓦片多纹理绑定」
   * 路径（见 {@link terrainDrapingScreenSpaceError}）；未接入时退回单纹理路径。
   * 已按旧路径建好的地形条目会在下一次同步时按新路径重建（条目无 drape 记录 →
   * terrainRebuildPlan 判 rebuild）。
   */
  setTerrainPipelines(pipelines: TerrainPipelines): void {
    this._terrainPipelines = pipelines;
  }

  /**
   * 地形多纹理披覆的只读统计（供检查 agent / HUD）：走多纹理路径的条目数（按方案分
   * `byScheme`；geographic 拆段的 `#n` / `#s` 各算一个条目）、按「绑定层级 − 地形层级」
   * 的条目直方图（想要多细）、槽位总数与其中绑到真实影像 / 子瓦片自己纹理 / 兜底的槽数，
   * 以及按「槽位实际绑定纹理层级 − 地形层级」的槽直方图（实际到位多少）。两种口径的
   * 含义见 `TerrainDrapeStats`。
   */
  terrainDrapeStats(): TerrainDrapeStats {
    const byLevelDelta: Record<number, number> = {};
    const bySlotLevelDelta: Record<number, number> = {};
    let tiles = 0;
    let slots = 0;
    let realSlots = 0;
    let ownSlots = 0;
    let fallbackSlots = 0;
    const byScheme = { webmercator: 0, geographic: 0 };
    const wholeBases = new Set<string>();
    const segmentBases = new Set<string>();
    for (const [key, entry] of this._terrainPrimitives) {
      const drape = entry.drape;
      if (drape === undefined) continue;
      tiles++;
      byScheme[drape.scheme]++;
      const hash = key.indexOf('#');
      if (hash === -1) wholeBases.add(key); else segmentBases.add(key.slice(0, hash));
      const delta = drape.level - drape.terrainLevel;
      byLevelDelta[delta] = (byLevelDelta[delta] ?? 0) + 1;
      slots += drape.slots.length;
      for (const slot of drape.slots) {
        if (slot.key === undefined) {
          fallbackSlots++;
          continue;
        }
        realSlots++;
        if (slot.ancestorLevels === 0) ownSlots++;
        // 缓存 key 形如 "z/x/y"：首段就是实际绑定的纹理层级
        const textureLevel = Number(slot.key.slice(0, slot.key.indexOf('/')));
        const slotDelta = textureLevel - drape.terrainLevel;
        bySlotLevelDelta[slotDelta] = (bySlotLevelDelta[slotDelta] ?? 0) + 1;
      }
    }
    let overlappingTiles = 0;
    for (const base of wholeBases) if (segmentBases.has(base)) overlappingTiles++;
    return {
      tiles, byScheme, byLevelDelta, slots, realSlots, ownSlots, fallbackSlots, bySlotLevelDelta, overlappingTiles,
    };
  }

  /**
   * Per-frame tile update: run the active layer's quadtree selection, then
   * synchronise this globe's per-tile primitives with the selected set.
   * No-op while `layers` is empty (legacy single-texture path keeps drawing).
   */
  update(camera: Camera): void {
    // 系数 ≠ 1 时每帧重下发一次（各源幂等早退）：换地形层 / 增删影像层 / 合成层重建之后，
    // 新层要在本帧下面的选层之前拿到系数；系数为 1 时零成本（新层缺省即 1）。
    if (this._sseScale !== 1) this._pushSseScale();
    // pin 持有数表每帧开头按当前条目重建一次（见 _pinHolders）——本帧内的创建 / 销毁
    // 在它上面加减，减到 0 才真正 unpin。T2：只有上一帧/帧间发生过 pin 增删（标脏）才
    // 重建；稳态帧持有数表与当前条目逐项一致，跳过 O(条目×槽位) 的全量重数。
    if (this._pinHoldersDirty) this._rebuildPinHolders();
    if (!this._opaquePipeline) {
      this._clearTilePrimitives();
      this._clearTerrainPrimitives();
      // Keep advancing the grace window even without a pipeline — otherwise
      // resources retired here would never be destroyed.
      this._frameIndex++;
      this._flushRetiredPrimitives();
      return;
    }

    // Retired-primitive grace window: free GPU resources only once the
    // submits referencing them have completed (2 frames — same policy as
    // TileTextureCache's deferred texture destruction).
    this._frameIndex++;
    this._flushRetiredPrimitives();

    // P3 多图层合成：单可见层 = 原 activeLayer 原样（零改动路径）；≥2 可见
    // 层 = 集合的合成层（CompositeImageryProvider 逐瓦片叠加）。
    const layer = this.layers.renderLayer;
    if (layer === null) {
      this._clearTilePrimitives();
    } else {
      layer.update(this._context.device, camera, this._context.drawingBufferHeight);
      this._syncTilePrimitives(layer);
      this._syncPolarFills(layer);
    }

    // Hidden layers still tick `update` — ImageryLayer uses the hidden branch
    // only to warm its root tiles (16 fetches, one-time), so flipping a layer
    // visible never starts from an empty cache (no full-screen hole).
    // Composite members are skipped: the composite layer drives their
    // providers directly（合成层已取瓦片，避免成员层再跑一套四叉树双份拉取）.
    // 单层集合：唯一那层就是 renderLayer（可见）或隐藏层——跳过 `compositedMembers()`
    // 的 filter 分配；多层时按 `includes` 判成员（成员数 = 可见层数，个位数），不再每帧 `new Set`。
    const layerCount = this.layers.length;
    const members = layerCount > 1 ? this.layers.compositedMembers() : null;
    for (let i = 0; i < layerCount; i++) {
      const hidden = this.layers.get(i);
      if (hidden === layer) continue;
      if (members !== null && members.includes(hidden)) continue;
      hidden.update(this._context.device, camera, this._context.drawingBufferHeight);
    }

    // Terrain streaming runs alongside imagery: meshes arrive asynchronously
    // and displace the per-tile geometry once resident (see drawTiles).
    if (this._terrainLayer !== null) {
      this._terrainLayer.update(camera, this._context.drawingBufferHeight);
      this._syncTerrainPrimitives(layer, camera);
    } else {
      this._clearTerrainPrimitives();
      // 没有地形就没有披覆：上一批子瓦片请求作废（影像层不再为它发请求）。
      this._clearDrapeRequests(layer);
    }

    // 内容版本（TAA 用，只计数）：地形绘制集合变了 → +1。判据 = 顺序缓存数组的身份——
    // `_sortedTerrain` 在集合没变时返回同一个数组，变了才重排换新数组。只换绑定、不换条目
    // 的 rebind 在 `_syncTerrainDrapeTile` 里单独计数。没挂地形时不进这里。
    if (this._terrainLayer !== null) {
      const order = this._sortedTerrain();
      if (order !== this._terrainOrderSeen) {
        this._terrainOrderSeen = order;
        this._contentVersion++;
      }
    }
  }

  /**
   * Draw all live tile primitives in the G-Buffer pass. Terrain meshes and
   * flat imagery tiles are drawn TOGETHER and the depth test arbitrates:
   * elevated terrain sticks out above the flat imagery shell (sunk ~300 m
   * below the ellipsoid WHILE TERRAIN IS ATTACHED — see IMAGERY_LIFT and
   * Globe.imageryShellRadiusScale), while regions the terrain service does
   * not cover (geographic terrain only spans its dataset bounds — e.g. the
   * 7777 Hubei set) keep their flat imagery instead of a black hole.
   *
   * 2026-10-23 postmortem: a "single-layer" variant that skipped flat tiles
   * inside the terrain coverage union-rect was reverted the same day — the
   * union-rect of the live meshes contains mesh-free gaps (L-shaped tile
   * distributions, failed/unloaded tiles), and skipping imagery there opened
   * BLACK HOLES, strictly worse than the flicker it aimed to fix. The flicker
   * root cause (depth alternation between the two shells at far distances)
   * needs a tile-exact coverage test + cached skip-set, not a bounding rect.
   * That v2 now lives here: `_imagerySkipKeys` (tile-exact, gap-safe,
   * signature-cached) suppresses the flat shell only where terrain FULLY
   * covers it. 抑制集合随地形图元清空而失效（见
   * `_resetImagerySuppression`）：卸载地形后没有东西再盖住这些瓦片，
   * 继续跳过就是一条黑带。
   *
   * 多纹理披覆的地形条目（有条目级 drape 记录）走地形管线：`surfacePipeline`
   * 给出时（G-Buffer 主通道）地形段 `setPipeline(地形管线)`、每块
   * `setBindGroup(2, drape 绑定组)` 后再 `drawOpaque`（它设组 0/1；组 0 = 相机绑定组，
   * 同一管线段内只由首条图元绑一次，之后经 `drawOpaque` 第三参复用），画完恢复
   * `surfacePipeline` 再画平面影像瓦片与极地填充（它们继续走原管线）。按
   * `enableLighting` 选 lit / unlit 变体，与 GBufferPass 选球面管线的判据一致。
   * 没给 `surfacePipeline`（拾取等不经此处的调用方）或未接入地形管线的条目
   * （geographic 地形 / 未接入）照旧走调用方当前管线。
   */
  drawTiles(
    pass: GPURenderPassEncoder,
    cameraBindGroup: GPUBindGroup,
    surfacePipeline?: GPURenderPipeline,
  ): void {
    const pipelines = this._terrainPipelines;
    const terrainPipeline = surfacePipeline !== undefined && pipelines !== null
      ? (this.enableLighting ? pipelines.lit : pipelines.unlit)
      : null;
    let onTerrainPipeline = false;
    // 组 0（相机）每段管线只绑一次（P5b）：`drawOpaque` 第三参告知「组 0 已绑」，返回值
    // 回报「调用后组 0 是否仍绑着」（图元早退未绘制 → 回传调用前的状态）。保守口径：
    // 每次 `setPipeline` 切换后重置为未绑，下一条图元重绑一次组 0（同一管线下已绑定的
    // bind group 不会被后续 draw 重置，绑定对象与旧实现逐次设的是同一个）。
    let cameraBound = false;
    for (const [, entry] of this._sortedTerrain()) {
      const bindGroup = entry.drape !== undefined ? entry.drape.bindGroup : null;
      if (terrainPipeline !== null && bindGroup !== null) {
        if (!onTerrainPipeline) {
          pass.setPipeline(terrainPipeline);
          onTerrainPipeline = true;
          cameraBound = false;
        }
        pass.setBindGroup(2, bindGroup);
      } else if (onTerrainPipeline) {
        pass.setPipeline(surfacePipeline as GPURenderPipeline);
        onTerrainPipeline = false;
        cameraBound = false;
      }
      cameraBound = entry.primitive.drawOpaque(pass, cameraBindGroup, cameraBound) === true;
    }
    if (onTerrainPipeline) {
      pass.setPipeline(surfacePipeline as GPURenderPipeline);
      cameraBound = false;
    }
    const skip = this._imagerySkipKeys;
    for (const [imageryKey, entry] of this._sortedImagery()) {
      if (skip.has(imageryKey)) continue;
      cameraBound = entry.primitive.drawOpaque(pass, cameraBindGroup, cameraBound) === true;
    }
    // Polar fills ride along with the flat imagery path.
    for (const which of POLAR_SIDES) {
      const entries = this._polarFills[which];
      if (entries === null) continue;
      for (const entry of entries) {
        cameraBound = entry.primitive.drawOpaque(pass, cameraBindGroup, cameraBound) === true;
      }
    }
  }

  /** Number of live tile primitives (for spike HUDs). */
  get tilePrimitiveCount(): number {
    return this._tilePrimitives.size;
  }

  /**
   * Snapshot of the live tile primitives (for GPU picking: the pick pass
   * re-draws the same set the G-Buffer pass draws). Allocated per call —
   * only invoked when a pick is pending, never per rendered frame.
   *
   * 与 {@link Globe.drawTiles} 真正同源：地形图元 + 未被 `_imagerySkipKeys`
   * 抑制的影像瓦片 + 极地填充，顺序也一致。主通道不画的瓦片拾取通道同样不画——
   * 此前 getter 把被抑制的影像瓦片也交给了拾取通道：拾取 id 有效，但世界坐标
   * 是从主通道的世界坐标纹理回读的，主通道没画这块 → 读回零向量。现在这类像素
   * 的命中落到盖住它的地形图元上。
   */
  get tilePrimitives(): Primitive[] {
    const out: Primitive[] = [];
    for (const [, entry] of this._sortedTerrain()) out.push(entry.primitive);
    const skip = this._imagerySkipKeys;
    for (const [imageryKey, entry] of this._sortedImagery()) {
      if (skip.has(imageryKey)) continue;
      out.push(entry.primitive);
    }
    for (const which of POLAR_SIDES) {
      const entries = this._polarFills[which];
      if (entries === null) continue;
      for (const entry of entries) out.push(entry.primitive);
    }
    return out;
  }

  /**
   * 影像瓦片的确定性绘制顺序（按 tile key 升序）。
   *
   * P2-21 根因：`_tilePrimitives` 是 Map，迭代顺序 = 插入顺序 = 瓦片纹理上传完成的
   * 先后（网络时序）。相邻瓦片四边形在公共边上有亚像素级的重叠，落在像素中心的
   * 那个像素由「谁后画谁赢」决定——于是 grid 时钟 + 完成门下仍会按上传时序出现两种
   * 稳定画面，表现为固定位置（接缝列）的 1 px 差；同页重渲染逐位确定，人为重排
   * 绘制顺序可任意翻转该像素（实测）。渲染结果不应依赖加载时序：绘制顺序固定为
   * key 升序后，同一视锥下两次运行逐位一致。{@link tilePrimitives}（拾取重绘）同序。
   * 缓存只在集合变化时重排（置 null），每帧零排序开销。
   */
  private _sortedImagery(): Array<[string, TilePrimitiveEntry]> {
    // 长度不等 / 版本不同都视为过期：版本由 `_tilePrimitives` 的 set/delete/clear 自增
    // （换对象、增删 key 都算），绕过 sync 直接注入（测试替身就会这么干）同样会自愈。
    const cached = this._imageryDrawOrder;
    if (cached !== null && cached.length === this._tilePrimitives.size &&
        this._imageryDrawOrderVersion === this._tilePrimitives.version) {
      return cached;
    }
    this._imageryDrawOrder = [...this._tilePrimitives.entries()].sort((a, b) => compareTileKeys(a[0], b[0]));
    this._imageryDrawOrderVersion = this._tilePrimitives.version;
    return this._imageryDrawOrder;
  }

  /**
   * 地形图元的确定性绘制顺序（按 tile key 升序；`#n` / `#s` 段后缀一并参与排序）。
   *
   * P2-22 根因与 P2-21（影像，见 {@link _sortedImagery}）同类：`_terrainPrimitives`
   * 是 Map，迭代顺序 = 插入顺序 = 网格上传完成的先后。实测近处 / 天底视角下重排
   * 不改变画面，但远场像素上实测到两块相邻地形瓦片写出逐位相同的 depth32float 值
   * （7 km 高度、俯角 35° 的斜视里，约 17 km 处上下相邻的两块 z12 瓦片在 (358, 76)；
   * 成因未定），深度测试分不出先后——地形与拾取管线都是 `depthCompare: 'less'`，深度
   * 相同则后到的片元被拒、先画的赢——于是 RGB / 拾取 id / 法向都随上传时序变。
   * 固定为 key 升序后，同一视锥下逐位一致。{@link tilePrimitives}（拾取重绘）同序。
   * （天底视角为何没有观测到平局，机制未完全定清；修复针对「结果依赖加载时序」
   * 这一确定事实，不依赖该机制。）
   *
   * 缓存**按 Map 版本自校验**（P3）：`_terrainPrimitives` 的 set / delete / clear（含异步
   * onTileReady、退役循环、先建后拆的原子换画与测试替身直接注入）都会把 `version` +1——
   * 版本与缓存一致即「长度相等且每个缓存条目仍是该 key 在 Map 里的当前值」，O(1) 复核，
   * 无需逐 key 哈希查找；集合没变时不重排（返回同一数组），稳态零排序开销。
   */
  private _sortedTerrain(): Array<[string, TilePrimitiveEntry]> {
    const map = this._terrainPrimitives;
    const cached = this._terrainDrawOrder;
    if (cached !== null && cached.length === map.size && this._terrainDrawOrderVersion === map.version) {
      return cached;
    }
    const sorted = [...map.entries()].sort((a, b) => compareTileKeys(a[0], b[0]));
    this._terrainDrawOrder = sorted;
    this._terrainDrawOrderVersion = map.version;
    return sorted;
  }

  /** Reconcile tile primitives with the layer's selected set. */
  private _syncTilePrimitives(layer: ImageryLayer): void {
    // T2 稳态快路径：选择集（key 序列）/ 纹理缓存（身份 + 代数）/ 条目 Map 都与上次同步
    // 结束时逐项相同 ⇒ 本函数必然零动作，直接返回（见 _canSkipTileSync）。
    if (this._canSkipTileSync(layer)) return;
    let mutated = false;
    // 内容版本：记下进入时的顺序缓存；循环里的增删 / 重建会把它置空（函数末尾据此计数）。
    const orderBefore = this._imageryDrawOrder;
    const selected = layer.selectedTiles;
    const keep     = new Set<string>();
    for (const tile of selected) keep.add(tile.key);

    // Remove primitives for tiles no longer selected (frees GPU buffers).
    for (const [key, entry] of this._tilePrimitives) {
      if (!keep.has(key)) {
        this._destroyTilePrimitive(entry);
        this._tilePrimitives.delete(key);
        this._imageryDrawOrder = null;
        mutated = true;
      }
    }

    // Create / retexture primitives for selected tiles.
    for (const tile of selected) {
      const resolved = layer.resolveTexture(tile);
      if (resolved === null) {
        // 2026-10-30 no-void-window invariant. The old rule (delete the
        // stale primitive) exposed raw void — quadtree mode has no base
        // sphere underneath, so CDP caught whole space-colour strips (e.g.
        // a [0,0,13] region) for 2-12 s while the selected set swapped
        // faster than textures loaded. Two-tier backstop instead:
        // - keep-stale: the stale primitive STAYS bound. Eviction protection
        //   (renderProtectionKeys) holds the selected∪ancestor chain
        //   resident (0 evictions measured), so the binding is almost
        //   always still valid — and while it is, the bound texture's cache
        //   key is PINNED (TileTextureCache.pin) for the retention's whole
        //   lifetime, so an LRU burst can never destroy a texture a live
        //   primitive still draws ("Destroyed texture used in a submit").
        //   A binding whose texture the cache already lost (evicted before
        //   the pin landed, or replaced by a put() re-upload) is DOOMED —
        //   it is retired immediately (v1 semantics for exactly that
        //   extreme) and the 1×1 placeholder bottoms the region out instead.
        // - create-fallback: nothing stale either → bottom out on the 1×1
        //   earth-colour placeholder (full [0,1] UV, ancestorLevels 0) so
        //   every selected region draws SOME surface every frame.
        const keepStale =
          tilePrimitiveAction(false, this._tilePrimitives.has(tile.key)) === 'keep-stale';
        if (keepStale) {
          const stale = this._tilePrimitives.get(tile.key);
          if (stale !== undefined && staleTextureLive(stale.pinKey, stale.texture, layer.textureCache)) {
            // Retention pin: idempotent Set membership, held until the entry
            // retires / rebuilds (single unpin site: _destroyTilePrimitive).
            if (stale.pinKey !== undefined) layer.textureCache.pin(stale.pinKey);
            continue;
          }
          // Doomed binding: the cache no longer holds the bound texture for
          // its key — the texture is queued for deferred destruction and must
          // not be drawn. Retire the stale primitive and bottom out on the
          // placeholder (never leave the region void NOR draw a dead texture).
          if (stale !== undefined) this._destroyTilePrimitive(stale);
          this._tilePrimitives.delete(tile.key);
        }
        this._tilePrimitives.set(
          tile.key,
          this._createTilePrimitive(tile, this._getTerrainFallbackTexture(), 0)
        );
        this._imageryDrawOrder = null;
        mutated = true;
        continue;
      }

      let entry = this._tilePrimitives.get(tile.key);
      if (entry !== undefined && entry.texture !== resolved.texture) {
        // Bound texture changed (e.g. own texture replaced the parent's) →
        // rebuild with geometry whose UVs match the new texture's sub-rect.
        this._destroyTilePrimitive(entry);
        entry = undefined;
        this._tilePrimitives.delete(tile.key);
        this._imageryDrawOrder = null;
        mutated = true;
      }
      if (entry === undefined) {
        entry = this._createTilePrimitive(tile, resolved.texture, resolved.ancestorLevels);
        // Record the cache key of the bound texture (own key, or the ancestor
        // the fallback chain picked): the keep-stale retention pins THIS key
        // when the tile later hangs on this entry without a live resolution.
        entry.pinKey = resolvedTextureKey(tile, resolved.ancestorLevels);
        entry.pinCache = layer.textureCache;
        // 记入 pin 持有数表（影像条目只在 keep-stale 帧真正 pin，但共享键的地形
        // 条目退役时要据它判断「还有人在用」——见 _unpinEntryTexture）。
        this._addPinHolder(entry.pinKey);
        this._tilePrimitives.set(tile.key, entry);
        this._imageryDrawOrder = null;
        mutated = true;
      }
    }
    // 绘制集合变了（顺序缓存被置空）→ 内容版本 +1。进入时缓存本就为空的（首帧填充 /
    // 清空后重建）不计：那批内容对 TAA 是首帧，或已由开 TAA 时的 reset 兜底。
    if (orderBefore !== null && this._imageryDrawOrder === null) this._contentVersion++;
    if (mutated) this._tilePrimitivesRev++;
    this._recordTileSyncSnapshot(layer);
  }

  /**
   * `_syncTilePrimitives` 稳态快路径守卫（T2）：只对真实 {@link ImageryLayer} 启用——其
   * `resolveTexture` 只读纹理缓存（内容变化必经 `TileTextureCache.generation`）与 tile key，
   * 所以「选择集坐标序列 + 缓存身份/代数 + 条目 Map 逐项同一」足以证明本函数零动作。
   * keep-stale 条目的 pin 是 `Set` 成员、只会经 `_destroyTilePrimitive` 释放，缓存代数不变
   * 时 `staleTextureLive` 结论不变，跳过重申等价。测试替身层（非 ImageryLayer 实例）恒走
   * 慢路径。选择集按 level/x/y 数值比较、条目集按 Map 版本核对（P3：`_tilePrimitives`
   * 的任何增删 / 换对象都让 `version` +1，版本与快照一致即逐项同一——不拼 key 字符串、
   * 不逐项哈希查找，稳态零分配）。
   */
  private _canSkipTileSync(layer: ImageryLayer): boolean {
    const snap = this._tileSyncSnapshot;
    if (snap === null || snap.layer !== layer || !(layer instanceof ImageryLayer)) return false;
    const cache = layer.textureCache;
    if (snap.cache !== cache || snap.cacheGeneration !== cache.generation) return false;
    // 零分配比较（selectedTiles getter 每帧 map 新数组）：ImageryLayer 内部直接比 _selected。
    if (!layer.selectedTilesMatch(snap.selectedCoords)) return false;
    return this._tilePrimitives.version === snap.mapVersion;
  }

  /**
   * `_syncTilePrimitives` 末尾记录快照：每块选中瓦片都有条目、且 Map 里没有多余条目时
   * 才可复用（否则置 null，下一帧照常全量）。
   */
  private _recordTileSyncSnapshot(layer: ImageryLayer): void {
    const previous = this._tileSyncSnapshot;
    this._tileSyncSnapshot = null;
    if (!(layer instanceof ImageryLayer)) return;
    const selected = layer.selectedTiles;
    const map = this._tilePrimitives;
    if (map.size !== selected.length) return;
    const cache = layer.textureCache;
    for (const tile of selected) {
      const entry = map.get(tile.key);
      if (entry === undefined) return;
      if (entry.pinCache !== undefined && entry.pinCache !== cache) return;
    }
    // 复用上一份快照对象与数组（稳态外的慢帧也不每帧新建）。
    const snap: TileSyncSnapshot = previous ?? {
      layer, cache, cacheGeneration: 0,
      selectedCoords: new Int32Array(0), mapVersion: -1,
    };
    snap.layer = layer;
    snap.cache = cache;
    snap.cacheGeneration = cache.generation;
    snap.mapVersion = map.version;
    if (snap.selectedCoords.length !== selected.length * 3) snap.selectedCoords = new Int32Array(selected.length * 3);
    for (let i = 0; i < selected.length; i++) {
      const tile = selected[i];
      snap.selectedCoords[i * 3] = tile.level;
      snap.selectedCoords[i * 3 + 1] = tile.x;
      snap.selectedCoords[i * 3 + 2] = tile.y;
    }
    this._tileSyncSnapshot = snap;
  }

  /**
   * 把当前影像壳缩放量（{@link Globe.imageryShellRadiusScale}）写到全部影像壳
   * 图元的 `modelMatrix`：影像瓦片、极地填充、底座椭球——三者同属一个壳，只有
   * 同一缩放量才能在 ±85.05° 共边处无缝，并与拾取归一同源（PickPass 按图元
   * `modelMatrix` 的对角元把命中点换算回数学地表）。
   *
   * 原地写入、保留矩阵对象身份（不 new 新矩阵赋过去）：`Primitive` 每次绘制
   * 都从 `modelMatrix.values` 重新上传模型 UBO，包围球 getter 也按它实时变换，
   * 所以改完下一帧即生效。地形瓦片图元不在其列（恒单位阵，网格自带真实高程）。
   *
   * 已知限制（不处理）：`?waRtcTiles=1`（缺省关、已知坏）下着色器的 RTC 分支
   * 不乘 modelMatrix，本缩放对走 RTC 的影像瓦片不生效。
   */
  private _applyImageryShellScale(): void {
    const scale = this._imageryShellScale;
    if (this._primitive !== null) {
      Matrix4.fromUniformScale(scale, this._primitive.modelMatrix);
    }
    for (const entry of this._tilePrimitives.values()) {
      Matrix4.fromUniformScale(scale, entry.primitive.modelMatrix);
    }
    for (const which of POLAR_SIDES) {
      const entries = this._polarFills[which];
      if (entries === null) continue;
      for (const entry of entries) {
        Matrix4.fromUniformScale(scale, entry.primitive.modelMatrix);
      }
    }
  }

  /**
   * Keep the two polar fill patches in step with the active layer (CesiumJS
   * imagery-gap semantics — regions without imagery coverage render a flat
   * fill colour instead of smeared edge pixels).
   *
   * Pole-row tiles from common providers (Tianditu, Gaode) carry near-black
   * filler rows at their top edge; the historical pole-stretch approach
   * smeared those rows over the caps, painting them black with a hard dark
   * circle at 85.05°. Each pole is instead covered by `n` flat ice-white
   * segments — one per ROOT column — whose edge row sits exactly ON the
   * 85.0511° latitude circle at the same radius as the bordering pole-row
   * tiles (edge-shared, no lift → no depth conflict), plus one skirt row
   * slightly below the surface that hides any T-junction slivers where a
   * refined tile's denser boundary vertices meet the segment edge.
   *
   * The fills are texture-independent (flat colour), so unlike the retired
   * cap patches they exist from the first frame — no load-order seams.
   */
  private _syncPolarFills(layer: ImageryLayer): void {
    const rootLevel = Math.min(ImageryLayer.ROOT_LEVEL, layer.provider.maximumLevel);
    const n = 2 ** rootLevel;
    if (n === this._polarFillColumns && this._polarFills.north !== null) return;
    this._clearPolarFills();
    this._polarFillColumns = n;

    const ice = this._getIceTexture();
    for (const which of POLAR_SIDES) {
      const isNorth = which === 'north';
      const entries: TilePrimitiveEntry[] = [];
      for (let x = 0; x < n; x++) {
        const west = -Math.PI + (x / n) * 2 * Math.PI;
        const east = -Math.PI + ((x + 1) / n) * 2 * Math.PI;
        const geometry = this._buildPolarFillGeometry(west, east, isNorth);
        const primitive = new Primitive(this._context, {
          vertices:    geometry.vertices,
          indices:     geometry.indices,
          translucent: false,
        });
        // 极地填充是影像壳的一部分：与影像瓦片同一径向缩放量（共边处才无缝）。
        Matrix4.fromUniformScale(this._imageryShellScale, primitive.modelMatrix);
        primitive.setTexture(ice, this._getTileSampler());
        primitive.buildOpaqueBindGroup(this._opaquePipeline as GPURenderPipeline);
        entries.push({ primitive, texture: ice });
      }
      this._polarFills[which] = entries;
    }
  }

  /**
   * Flat grid over one ROOT-column slice of a polar cap (85.0511° → pole),
   * same vertex layout as {@link EllipsoidGeometry.createRegion} ([pos(3),
   * normal(3), uv(2)]; positions on the true WGS84 ellipsoid — the geodetic
   * parameterisation N = 1 / √(1 − e²·sin²(lat)) with equatorial radius 1).
   * Rows run pole → 85.0511° at r = 1 (edge-shared with the
   * pole-row tiles), then one skirt row past the boundary at r slightly
   * below 1 (hidden under the neighbouring tiles, closes T-junction gaps).
   */
  private _buildPolarFillGeometry(
    west: number,
    east: number,
    isNorth: boolean
  ): { vertices: Float32Array; indices: Uint32Array } {
    const stacks = POLAR_FILL_STACKS;
    const slices = POLAR_FILL_SLICES;
    const pole   = isNorth ? Math.PI / 2 : -Math.PI / 2;
    const edge   = isNorth ? MERCATOR_EDGE : -MERCATOR_EDGE;
    // Skirt latitude: one step further past the boundary (toward the equator).
    const skirtLat = edge + (edge - pole) / stacks * 0.5;

    const rows = stacks + 2; // main surface rows (stacks+1) + skirt row
    const vertexCount = rows * (slices + 1);
    const vertices = new Float32Array(vertexCount * 8);
    const ratio = WGS84_POLAR_RATIO;
    const ratioSq = ratio * ratio;

    let vi = 0;
    for (let stack = 0; stack <= stacks + 1; stack++) {
      const isSkirt = stack === stacks + 1;
      const lat = isSkirt
        ? skirtLat
        : pole + (edge - pole) * (stack / stacks);
      const r = isSkirt ? POLAR_FILL_SKIRT_RADIUS : 1.0;
      const cosLat = Math.cos(lat);
      const sinLat = Math.sin(lat);
      // 真椭球映射（与 EllipsoidGeometry.createRegion 同式同源，见彼处注释）——
      // 极区填充与瓦片在 ±85.0511° 共边，两映射必须一致才无缝。
      const nLat = 1 / Math.sqrt(1 - (1 - ratio * ratio) * sinLat * sinLat);
      const zn = nLat * ratio * ratio;
      for (let slice = 0; slice <= slices; slice++) {
        const lon = west + (east - west) * (slice / slices);
        const nx = cosLat * Math.cos(lon);
        const ny = cosLat * Math.sin(lon);
        const nz = sinLat;

        vertices[vi++] = r * nLat * nx;
        vertices[vi++] = r * nLat * ny;
        vertices[vi++] = r * zn * nz;

        const ny2 = ny / ratioSq;
        const nz2 = nz / ratioSq;
        const nLen = Math.sqrt(nx * nx + ny2 * ny2 + nz2 * nz2);
        vertices[vi++] = nx / nLen;
        vertices[vi++] = ny2 / nLen;
        vertices[vi++] = nz2 / nLen;

        vertices[vi++] = 0; // uv unused (flat 1×1 texture)
        vertices[vi++] = 0;
      }
    }

    const indices = new Uint32Array((stacks + 1) * slices * 6);
    let idx = 0;
    const stride = slices + 1;
    for (let stack = 0; stack <= stacks; stack++) {
      for (let slice = 0; slice < slices; slice++) {
        const a = stack * stride + slice;
        const b = a + stride;
        const c = b + 1;
        const d = a + 1;
        // Rows run pole → 85.05°: in the north that matches createRegion's
        // north → south row order (front faces outward), but in the south it
        // is reversed — the same index pattern would face inward there and be
        // backface-culled entirely (south cap rendered as a hole). Flip the
        // winding for the south cap so both caps face outward.
        if (isNorth) {
          indices[idx++] = a;
          indices[idx++] = b;
          indices[idx++] = d;
          indices[idx++] = b;
          indices[idx++] = c;
          indices[idx++] = d;
        } else {
          indices[idx++] = a;
          indices[idx++] = d;
          indices[idx++] = b;
          indices[idx++] = b;
          indices[idx++] = d;
          indices[idx++] = c;
        }
      }
    }
    return { vertices, indices };
  }

  /** Lazily created shared 1×1 ice-white texture (polar fill colour). */
  private _getIceTexture(): GPUTexture {
    if (this._iceTexture !== null) return this._iceTexture;
    const texture = this._context.device.createTexture({
      label: 'Globe.PolarIceFill',
      size:  { width: 1, height: 1 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    // Ice white (matches the retired procedural base-globe polar ice tone).
    this._context.device.queue.writeTexture(
      { texture },
      new Uint8Array([238, 243, 248, 255]),
      {},
      { width: 1, height: 1 },
    );
    this._iceTexture = texture;
    return texture;
  }

  /** Destroy both polar fill patches (the shared ice texture stays). */
  private _clearPolarFills(): void {
    for (const which of POLAR_SIDES) {
      const entries = this._polarFills[which];
      if (entries === null) continue;
      for (const entry of entries) this._destroyTilePrimitive(entry);
      this._polarFills[which] = null;
    }
    this._polarFillColumns = -1;
  }

  /** Build one per-tile primitive (region geometry + tile texture). */
  private _createTilePrimitive(
    tile: TileKey,
    texture: GPUTexture,
    ancestorLevels: number
  ): TilePrimitiveEntry {
    const geometry = this._getTileGeometry(tile, ancestorLevels, this._edgeLiftFor(tile));
    const primitive = new Primitive(this._context, {
      vertices:    geometry.vertices,
      indices:     geometry.indices,
      translucent: false,
      origin:      tileRTCEnabled() ? tileRTCOrigin(tile) : undefined,
    });
    // Geometry is generated directly in normalised ECEF (EllipsoidGeometry
    // convention, Earth radius = 1) on the h = 0 base surface, like the base
    // globe. The imagery shell's sink lives in the model matrix as a uniform
    // radial scale (`_imageryShellScale` < 1 while terrain is attached,
    // identity otherwise), so a freshly built tile picks up the CURRENT scale
    // — no rebuild on attach / detach.
    Matrix4.fromUniformScale(this._imageryShellScale, primitive.modelMatrix);
    primitive.setTexture(texture, this._getTileSampler());
    primitive.buildOpaqueBindGroup(this._opaquePipeline as GPURenderPipeline);
    return { primitive, texture };
  }

  /**
   * Edge lifts pinning this tile's north/south boundary rows to a live
   * neighbour tile's lift when that neighbour is coarser (its larger lift
   * would otherwise show as a radial step on the shared latitude circle —
   * the seam continuity rule).
   *
   * Neighbour rows only: with the pole-stretch architecture the top/bottom
   * rows are ordinary tiles (no separate cap mesh at the poles), so no
   * special case is needed there.
   */
  private _edgeLiftFor(tile: TileKey): { north?: number; south?: number } | undefined {
    const own = tileRadiusScale(tile.level);
    const rows = 2 ** tile.level;
    const edge: { north?: number; south?: number } = {};
    // Neighbour rows only (see doc comment).
    for (const key of this._tilePrimitives.keys()) {
      const parts = key.split('/');
      const lvl = parseInt(parts[0], 10);
      const y = parseInt(parts[2], 10);
      const lift = tileRadiusScale(lvl);
      if (lift <= own) continue;
      const vStart = y * rows / 2 ** lvl;
      const vEnd = (y + 1) * rows / 2 ** lvl;
      if (tile.y > 0 && vEnd >= tile.y && vStart < tile.y) {
        edge.north = Math.max(edge.north ?? 0, lift);
      }
      if (tile.y < rows - 1 && vEnd >= tile.y + 1 && vStart < tile.y + 1) {
        edge.south = Math.max(edge.south ?? 0, lift);
      }
    }
    return edge.north !== undefined || edge.south !== undefined ? edge : undefined;
  }

  /** Cached (or newly generated) interleaved geometry for a tile. */
  private _getTileGeometry(
    tile: TileKey,
    ancestorLevels: number,
    edgeLift?: { north?: number; south?: number }
  ): CachedTileGeometry {
    // skirtDepth 编入 key：裙边改变几何内容，旧缓存条目（无裙边）不可复用。
    const cacheKey = `${tile.key}#${ancestorLevels}#${edgeLift?.north ?? '-'}#${edgeLift?.south ?? '-'}#${TILE_SKIRT_DEPTH}`;
    const cached = this._geometryCache.get(cacheKey);
    if (cached) return cached;

    const rect = tile.rectangle();
    // When rendering from an ancestor texture, remap the region's UVs into
    // that texture's sub-rect (upsampling fallback, no shader change needed).
    let uvRect: { u0: number; v0: number; u1: number; v1: number } | undefined;
    if (ancestorLevels > 0) {
      const n = 2 ** ancestorLevels;
      const inv = 1.0 / n;
      const u0 = (tile.x % n) * inv;
      const v0 = (tile.y % n) * inv;
      uvRect = { u0, v0, u1: u0 + inv, v1: v0 + inv };
    }

    const geometry = EllipsoidGeometry.createRegion(
      rect.west,
      rect.south,
      rect.east,
      rect.north,
      TILE_PARTITIONS,
      // Mercator tiles distribute pixel rows in Mercator-y; a linear v
      // offsets every row's content northward (≈7.7° mid-latitude) —
      // the "map squeezed into the Arctic" defect.
      {
        uvRect,
        radiusScale: tileRadiusScale(tile.level),
        edgeLift,
        mercatorV: true,
        skirtDepth: TILE_SKIRT_DEPTH,
        origin: tileRTCEnabled() ? tileRTCOrigin(tile) : undefined,
      }
    );

    if (this._geometryCache.size >= TILE_GEOMETRY_CACHE_CAPACITY) {
      this._geometryCache.clear();
    }
    this._geometryCache.set(cacheKey, geometry);
    return geometry;
  }

  // ── Terrain tile rendering (Wave2-A) ────────────────────────────────────────

  /**
   * Synchronise terrain primitives with the layer's render set (selected
   * tiles backed by an own or ancestor mesh). Mirrors the imagery sync.
   *
   * 多纹理披覆（2026-11-28 webmercator；2026-11-29 第二步起 geographic 同样）：接入
   * 地形管线后每个条目（webmercator 整块；geographic 整块或 `#n`/`#s` 段）用自己的
   * 矩形走 drape 路径，见 {@link _syncTerrainDrapeTile}。未接入地形管线时两种方案
   * 都保持下面的单纹理路径（现状）：条目只有一张纹理、UV 随所绑纹理的子矩形变、
   * 纹理换了就重建几何。
   */
  private _syncTerrainPrimitives(layer: ImageryLayer | null, camera: Camera): void {
    const terrainLayer = this._terrainLayer;
    if (terrainLayer === null) return;
    // T2 稳态快路径：地形层 / 影像层 / 相机 / 缓存代数 / 渲染集内容 / 条目集都与上次同步
    // 结束时逐项相同（且无宽限 / 无未决 drape 滞回）⇒ 本函数必然零动作，直接返回。
    if (this._canSkipTerrainSync(terrainLayer, layer, camera)) return;

    // 第十案（按行拆段）：geographic 地形块跨 mercator 行界时拆 2 段 sub-primitive，
    // 条目 key 带 `#n`/`#s` 段后缀。keep 集**精确**到当前模式（2026-11-29）：拆不拆
    // 不只由网格数学决定，还取决于当前渲染的网格——稀疏网格闸门 shouldSplitTerrainSegments
    // 对祖先回退网格（密）和自己的网格（稀，河面 / 平原 4~6 顶点）结论不同，同一块地形
    // 在两种网格间切换（祖先链落地 / 换代）时会从拆段变整块或反过来。此前 keep 集无条件
    // 放入三个 key，另一种模式的旧条目永远不会退役，与新条目重叠着画（几何不同 → 深度
    // 打架）。现在对每块 renderTile 按同步循环同一个判定算 segments：拆段时只 keep 两个段
    // key，整块时只 keep 基 key；另一种模式的旧条目走既有 keep-stale → 宽限 → 退役通道。
    // 网格在选中与同步之间被逐出（mesh === null）时无法判定 → 三个 key 全 keep（保守，
    // 与旧行为一致；下一帧会有结论）。
    const keep = new Set<string>();
    const geoSplit = layer !== null && terrainLayer.provider.tilingScheme === 'geographic';
    /** 每块 renderTile 的段表（按基 key），同步循环直接复用——与 keep 集同一判定。 */
    const segmentsByTile = new Map<string, TerrainDrapingSegment[]>();
    // 祖先回退重叠裁剪（2026-11-30，算法与实测见 terrainCoverageClip.ts）：渲染集里
    // 有更细子瓦片落在其矩形内的瓦片（典型 = 没 mesh 的选中瓦片的整块祖先回退，z6
    // 280 km 块压在几百块 z12 子孙下面），几何只画未被盖住的部分——粗插值面不再从
    // 谷底穿出压住细地形。覆盖表按本帧渲染集算一次，子瓦片签名编入几何 key。
    // T2：输出只依赖 renderTiles 的坐标集 + 切片方案，坐标集变化必推 renderSetVersion
    //（成员键集变化）⇒ 按 (地形层, 方案, renderSetVersion) 复用，版本不变不重建。
    const scheme = terrainLayer.provider.tilingScheme;
    const coverageCache = this._coverageCache;
    let coverageByTile: Map<string, TerrainCoverage>;
    if (
      coverageCache !== null &&
      coverageCache.layer === terrainLayer &&
      coverageCache.scheme === scheme &&
      coverageCache.version === terrainLayer.renderSetVersion
    ) {
      coverageByTile = coverageCache.map;
    } else {
      coverageByTile = terrainCoverageByTile(terrainLayer.renderTiles, scheme);
      this._coverageCache = {
        layer: terrainLayer,
        scheme,
        version: terrainLayer.renderSetVersion,
        map: coverageByTile,
      };
    }
    for (const tile of terrainLayer.renderTiles) {
      const baseKey = `${tile.z}/${tile.x}/${tile.y}`;
      const mesh = terrainLayer.getMesh(tile.z, tile.x, tile.y);
      if (mesh === null) {
        keep.add(baseKey);
        keep.add(`${baseKey}#n`);
        keep.add(`${baseKey}#s`);
        segmentsByTile.set(baseKey, []);
        continue;
      }
      const segments = geoSplit && shouldSplitTerrainSegments(mesh)
        ? terrainDrapingSegments(tile.z, tile.x, tile.y)
        : [];
      segmentsByTile.set(baseKey, segments);
      if (segments.length > 0) {
        keep.add(`${baseKey}#n`);
        keep.add(`${baseKey}#s`);
      } else {
        keep.add(baseKey);
      }
    }

    for (const [key, entry] of this._terrainPrimitives) {
      const action = terrainPrimitiveAction(keep.has(key), entry.staleFrames ?? 0, TERRAIN_STALE_GRACE_FRAMES);
      if (action === 'keep') {
        entry.staleFrames = 0;
        continue;
      }
      if (action === 'keep-stale') {
        entry.staleFrames = (entry.staleFrames ?? 0) + 1;
        // 多纹理条目 = 全部槽位纹理仍存活才算活（任一槽位的缓存槽被逐出 / 替换
        // 都不能再画）；单纹理条目语义不变。
        if (!staleEntryTextureLive(entry, entry.pinCache ??
            (layer !== null ? layer.textureCache : null)))
        {
          // The cache slot for the pinned key no longer holds the bound
          // texture — a put() re-upload (re-composite / refetch) REPLACES a
          // key's texture regardless of pins, and the old texture is queued
          // for deferred destruction. Retire now instead of drawing a dead
          // texture; _destroyTilePrimitive releases the retention pin.
          this._destroyTilePrimitive(entry);
          this._terrainPrimitives.delete(key);
          this._terrainPrimitivesRev++;
          continue;
        }
        // Hold the last primitive through brief render-set membership flaps
        // (mesh LRU evict→refetch rotations). Its texture stays pin-protected
        // (re-asserted every grace frame — idempotent) and its region stays
        // in the imagery skip set, so no hole renders.
        if (layer !== null) this._reassertEntryPins(entry, layer.textureCache);
        continue;
      }
      // Retire: _destroyTilePrimitive unpins the entry's texture key (single
      // release site — grace retire and normal retire balance identically).
      this._destroyTilePrimitive(entry);
      this._terrainPrimitives.delete(key);
      this._terrainPrimitivesRev++;
    }

    // ── 多纹理披覆：本帧是否整批重新解析 ──────────────────────────────────
    // 相机 / 影像层 / 地形层 / 渲染集版本 / 纹理缓存代数都没变、且没有滞回候选
    // 待落定 → 已有条目直接沿用上帧的槽位解析（静止机位 O(1)），只有需要
    // （重）建的条目单独解析。接入地形管线即启用（webmercator 与 geographic 都走，
    // 第二步 2026-11-29 起）；未接入时两种方案都退回下面的单纹理路径。
    const drapeEnabled = this._terrainPipelines !== null && layer !== null;
    let drapeResolve = false;
    if (drapeEnabled && layer !== null) {
      const camPos = camera.position;
      // 指纹取纵向视场角（随 aspectRatio 变；Cesium 规则下 frustum.fov 本身不含宽高比信息）
      const fov = camera.frustum.fovy;
      const viewportHeight = this._context.drawingBufferHeight;
      // 阈值乘全局 SSE 系数（自动画质；缺省 1 → 乘积不变、指纹不变）：系数变化也走
      // 这枚指纹 → 已有条目整批重新解析披覆槽位（新阈值下绑定层级会变）
      const threshold = this.terrainDrapingScreenSpaceError * this._sseScale;
      drapeResolve =
        camPos.x !== this._drapeCamX || camPos.y !== this._drapeCamY || camPos.z !== this._drapeCamZ ||
        fov !== this._drapeFov || viewportHeight !== this._drapeViewportHeight ||
        threshold !== this._drapeThreshold ||
        layer !== this._drapeImageryLayer || terrainLayer !== this._drapeTerrainLayer ||
        terrainLayer.renderSetVersion !== this._drapeRenderVersion ||
        layer.textureCache.generation !== this._drapeCacheGeneration ||
        this._drapePendingSwitches > 0;
      if (drapeResolve) {
        this._drapeCamX = camPos.x;
        this._drapeCamY = camPos.y;
        this._drapeCamZ = camPos.z;
        this._drapeFov = fov;
        this._drapeViewportHeight = viewportHeight;
        this._drapeThreshold = threshold;
        this._drapeImageryLayer = layer;
        this._drapeTerrainLayer = terrainLayer;
        this._drapeRenderVersion = terrainLayer.renderSetVersion;
        this._drapeCacheGeneration = layer.textureCache.generation;
        this._drapePendingSwitches = 0;
        this._drapeRequests.clear();
      }
    }

    for (const tile of terrainLayer.renderTiles) {
      const mesh = terrainLayer.getMesh(tile.z, tile.x, tile.y);
      if (mesh === null) continue; // evicted between selection and sync

      // 第十案拆段（只对 geographic）：跨 mercator 行界的块沿行界切成南 / 北两个
      // 子矩形，每段各自解析纹理；稀疏网格（真顶点数 < 8）不拆段走整块（见下方长注）。
      // 段表来自上面 keep 集的同一判定（同一帧内网格不变）。
      const segments = segmentsByTile.get(`${tile.z}/${tile.x}/${tile.y}`) ?? [];
      // 本块被更细渲染子瓦片盖住的矩形（无则 undefined = 几何原路径逐字节不变）
      const coverage = coverageByTile.get(`${tile.z}/${tile.x}/${tile.y}`);

      if (drapeEnabled && layer !== null) {
        // 多纹理披覆：每个条目（段或整块）用自己的矩形走层级 / 子瓦片枚举。
        // webmercator 网格与影像 1:1 对齐、永不拆段（geoSplit 为假）→ 整块矩形；
        // geographic 整块矩形 = geographicTileBounds，段矩形 = 块的经度范围 × 段纬度范围。
        const tileRect = terrainLayer.provider.tilingScheme === 'geographic'
          ? geographicTileBounds(tile.z, tile.x, tile.y)
          : webmercatorTileBounds(tile.z, tile.x, tile.y);
        for (const seg of segments.length === 0 ? NO_SEGMENT : segments) {
          const rect: DrapeGeoRect = seg === null
            ? tileRect
            : { west: tileRect.west, east: tileRect.east, south: seg.south, north: seg.north };
          this._syncTerrainDrapeTile(layer, tile, mesh, camera, drapeResolve, seg, rect, coverage);
        }
        continue;
      }

      // ── 以下为未接入地形管线的单纹理路径（两种方案；现状保留）──────────────
      // Textures: the webmercator terrain grid aligns 1:1 with imagery
      // TileKeys, so tile textures are reused there. Geographic terrain
      // (EPSG:4326 TMS) drapes WEB-MERCATOR imagery through a reference
      // tile: vertex UVs are the mercator projection of each vertex's
      // lon/lat relative to that tile. The reference must FULLY contain the
      // geographic block — a block spans several mercator ROWS at its own
      // level (linear-latitude rows vs non-linear mercator rows: measured
      // 58-88% straddle, up to ~0.28 row of overshoot), and clamping the
      // overshoot to the texture edge smears the edge texel row into solid
      // vertical bars (2026-10-30 stripe case: periodic texel-width stripes
      // at mid/low altitude). mercatorDrapingRef walks up to the LOWEST
      // fully-covering mercator ancestor (CesiumJS draping coverage
      // semantics); blocks already covered at their own level keep it.
      //
      // 第十案（2026-11-01 根治淡绿色块）：跨行块的降级深度服从 ν₂ 网格
      // 定律（drop = ν₂(b)+1，神农架 b=840 → 强制 z7，16 倍模糊=整行淡绿
      // 带），单瓦片方案数学上无解。根治 = 按行拆 2 段：把块沿跨过的
      // mercator 行界切成南/北两个子矩形，每段各自 mercatorDrapingRef——
      // 每段在自己层级被单张瓦片完整覆盖（第九案闸门 6：|lat|≤60° 跨界
      // ≤1 条），多数段回到自身层级零降级。几何按三角形重心纬度整片归
      // 段（两段三角形集合互补、顶点位置共享），并集严格等于原面——拆
      // 分零缝。条目 key 带 `#n`/`#s` 后缀，天然独立 keep-stale/pin/
      // retire/destroy。webmercator 网格 1:1 对齐永不拆；跨 ≥2 行界（极
      // 带）防御性退回单块现状。
      // 稀疏网格不拆段：GDAL 对平坦区（河面/平原）把瓦片坍缩到 4~6 个角点
      // （z12 湖北实测 vcount 4/6，面积高程跨度仅数米），这类瓦片的三角形
      // 跨全瓦片——按段矩形 refMerc 归一 UV 时远角 UV 越界被钳到 0/1，影像
      // 拖影成大暗楔（18 页河弯撕裂实证：4/6 顶点瓦片恰跨行界 → 拆段后河面
      // 出现 4-5 个暗色大三角）。整块路径 refMerc 覆盖全瓦片，渲染正确。
      // 阈值：真顶点数（裙边副本除外）≥ 8 才拆；密集瓦片不受影响。
      for (const seg of segments.length === 0 ? NO_SEGMENT : segments) {
        let texture: GPUTexture;
        let textureLevels = -1; // -1 → fallback texture, full [0,1] uv
        let refMerc: { z: number; x: number; y: number } | undefined;
        let pinKey: string | undefined;
        if (layer !== null && terrainLayer.provider.tilingScheme === 'webmercator') {
          const resolved = layer.resolveTexture(new TileKey(tile.z, tile.x, tile.y));
          if (resolved !== null) {
            texture = resolved.texture;
            textureLevels = resolved.ancestorLevels;
            pinKey = `${tile.z - resolved.ancestorLevels}/${tile.x >> resolved.ancestorLevels}/${tile.y >> resolved.ancestorLevels}`;
          } else {
            texture = this._getTerrainFallbackTexture();
          }
        } else if (layer !== null) {
          const rect = geographicTileBounds(tile.z, tile.x, tile.y);
          const ref = seg === null
            ? mercatorDrapingRef(tile.z, rect.west, rect.east, rect.south, rect.north)
            : mercatorDrapingRef(tile.z, rect.west, rect.east, seg.south, seg.north);
          const resolved = layer.resolveTexture(ref);
          if (resolved !== null) {
            texture = resolved.texture;
            textureLevels = resolved.ancestorLevels;
            refMerc = {
              z: ref.level - resolved.ancestorLevels,
              x: ref.x >> resolved.ancestorLevels,
              y: ref.y >> resolved.ancestorLevels,
            };
            pinKey = `${refMerc.z}/${refMerc.x}/${refMerc.y}`;
          } else {
            texture = this._getTerrainFallbackTexture();
          }
        } else {
          texture = this._getTerrainFallbackTexture();
        }

        // The geometry cache key folds in the stitch signature: when the
        // rendered neighbourhood changes (e.g. a coarse fallback neighbour is
        // replaced by finer tiles) the stitched edge positions change and the
        // primitive must rebuild even though its texture did not.
        // T2 keep 路径：按几何键输入分量比较，分量全同 ⇒ 几何键必同 ⇒ 跳过拼键。
        const geometryInputs = this._terrainGeometryInputs(tile, textureLevels, refMerc, seg?.id, coverage?.signature);
        const key = seg === null ? `${tile.z}/${tile.x}/${tile.y}` : `${tile.z}/${tile.x}/${tile.y}#${seg.id}`;
        const entry = this._terrainPrimitives.get(key);
        if (
          entry !== undefined &&
          entry.texture === texture &&
          this._terrainGeometryMatches(entry, geometryInputs)
        ) {
          continue; // plan === 'keep'（terrainRebuildPlan 真值表：同纹理 + 同几何键）
        }
        const geometryKey = this._terrainGeometryKey(tile, textureLevels, refMerc, seg?.id, coverage?.signature);
        const plan = terrainRebuildPlan(
          entry !== undefined,
          entry !== undefined && entry.texture === texture,
          entry !== undefined && entry.geometryKey === geometryKey,
        );
        if (plan !== 'keep') {
          // 先建后拆（2026-11-04，无空洞帧——契约见 terrainRebuildPlan）：
          // 新 primitive 完整构建后才换画，期间旧条目仍在 `_terrainPrimitives`
          // 里持续入画；随后同帧原子换画（set 即刻新入画），旧条目推入既有
          // `_retiredPrimitives` 通道延迟 RETIRE_GRACE_FRAMES 帧销毁 GPU 资源
          // ——任何帧 `_terrainPrimitives` 里该 key 恰有一个可画条目，不存在
          // 「重建完成前旧 primitive 已被毁」的空洞帧。texture 未变的 rebuild
          // （stitch 签名变化场景）新条目先 pin、旧条目 unpin 对账时扫描到
          // 同 pinKey 的新持有者 → 不真 unpin，纹理槽全程受保护。
          const rebuilt = this._createTerrainPrimitive(tile, mesh, texture, textureLevels, geometryKey, refMerc, pinKey, seg ?? undefined, undefined, coverage);
          if (rebuilt === null) continue; // 三角形全被非有限位置守卫跳过：保留原条目（无则由平面影像壳垫底）
          rebuilt.geometryInputs = geometryInputs;
          if (rebuilt.pinKey !== undefined && layer !== null) {
            layer.textureCache.pin(rebuilt.pinKey); // bind-time pin (flicker fix)
            rebuilt.pinCache = layer.textureCache;
            this._addPinHolder(rebuilt.pinKey); // 持有数表 +1（旧条目随后对账 −1）
          }
          this._terrainPrimitives.set(key, rebuilt); // atomic swap: the new entry draws from this frame
          this._terrainPrimitivesRev++;
          if (entry !== undefined) this._destroyTilePrimitive(entry); // old leaves the draw set; GPU buffers die on the retire queue
        }
      }
    }

    if (drapeEnabled && layer !== null && drapeResolve) {
      // 整批重新解析过 → 把本帧想要的子瓦片整批交给影像层（未解析的帧沿用上一批）。
      layer.ensureTiles(this._drapeRequests.values());
    }

    // Tile-exact imagery suppression (flicker fix v2, 2026-10-23): inside
    // regions FULLY covered by terrain tiles the flat imagery shell is
    // skipped — at far view distances the two shells (tens of metres apart)
    // degenerate the depth test into frame-by-frame alternation. Tile-exact
    // means a mesh-free gap KEEPS its imagery (the union-rect variant was
    // reverted for opening black holes). 2026-10-30 per-tile readiness: the
    // former GLOBAL drapingReady flag went false the moment ANY mesh draped
    // the 1×1 fallback, emptying the whole skip set (measured 4↔73
    // oscillation — every generation restored every flat tile for a frame or
    // two, then re-skipped). Now only tiles with a REAL draping texture
    // contribute coverage ({@link readyTerrainSkipKeys}); a fallback block
    // merely leaves its own region's imagery unsuppressed, backstopped by
    // that flat shell. Signature-cached: rebuilt only when the ready-key /
    // imagery key sets change, never per stable frame.
    // T2：ready 集只依赖地形条目的纹理 / 槽位（变化必经 `_terrainPrimitivesRev`），影像 key
    // 集变化必推 `_tilePrimitivesRev`——两者都没变 ⇒ ready 集与签名必然不变，跳过排序/拼接。
    if (
      this._imagerySkipTerrainRev !== this._terrainPrimitivesRev ||
      this._imagerySkipImageryRev !== this._tilePrimitivesRev
    ) {
      const ready = readyTerrainSkipKeys(this._terrainPrimitives, this._terrainFallbackTexture);
      const sig = [...ready].sort().join('|') + '#' + [...this._tilePrimitives.keys()].sort().join('|');
      this._imagerySkipTerrainRev = this._terrainPrimitivesRev;
      this._imagerySkipImageryRev = this._tilePrimitivesRev;
      if (sig !== this._imagerySkipSig) {
        this._imagerySkipSig = sig;
        this._imagerySkipKeys = computeImagerySkipKeys(ready, this._tilePrimitives.keys());
      }
    }

    this._recordTerrainSyncSnapshot(terrainLayer, layer, camera, keep);
  }

  /**
   * `_syncTerrainPrimitives` 稳态快路径守卫（T2，2026-12-19）：上次全量同步结束时的
   * 全部输入与结果条目是否与本次逐项相同、且当时已无宽限通道 / 未决 drape 滞回。
   * 成立时本函数直接返回（不重算覆盖表 / segments / keep / 几何键 / 槽位解析 / 抑制签名）。
   *
   * 守卫字段清单（任一变化都不得跳过）：
   * - 地形层 / 影像层 / 地形管线引用（管线接入与否切换单纹理 ↔ 多纹理路径）；
   * - `terrainLayer.renderSetVersion`（成员坐标集）、`terrainLayer.meshGeneration`（网格新增 /
   *   替换 / 逐出 / 高度修改器几何变化）；renderTiles 逐块 `z/x/y/ancestorLevels/
   *   stitchSignature/stitchedPositions`（版本号不变时祖先层级与缝合结果仍可变）；
   * - 影像层存在时：`layer instanceof ImageryLayer`（替身层不启用）、`layer.textureCache`
   *   身份与 `generation`（`resolveTexture` 的全部输入）；`_tilePrimitivesRev`（影像 key 集
   *   变化会改影像抑制走查集）；
   * - `_terrainPrimitives` 与上次快照逐 key 同一对象、数量相等且 `staleFrames` 归零
   *   （宽限通道必须逐帧推进 / 退役）；
   * - 多纹理路径：相机位置、`frustum.fovy`、`drawingBufferHeight`、披覆阈值
   *   `terrainDrapingScreenSpaceError × sseScale`（与既有 `_drape*` 指纹同源）、
   *   `_drapePendingSwitches === 0`（层级滞回候选必须逐帧推进）。
   */
  private _canSkipTerrainSync(
    terrainLayer: TerrainLayer,
    layer: ImageryLayer | null,
    camera: Camera,
  ): boolean {
    const snap = this._terrainSyncSnapshot;
    if (snap === null || snap.terrainLayer !== terrainLayer || snap.layer !== layer) return false;
    if (snap.pipelines !== this._terrainPipelines) return false;
    if (this._tilePrimitivesRev !== snap.tilePrimitivesRev) return false;
    if (terrainLayer.meshGeneration !== snap.meshGeneration) return false;
    if (terrainLayer.renderSetVersion !== snap.renderSetVersion) return false;
    if (terrainLayer.provider.tilingScheme !== snap.scheme) return false;
    if (layer !== null) {
      if (layer.textureCache !== snap.cache || layer.textureCache.generation !== snap.cacheGeneration) {
        return false;
      }
    }
    const tiles = terrainLayer.renderTiles;
    if (tiles.length !== snap.tileCount) return false;
    const coords = snap.tileCoords;
    const sigs = snap.tileStitchSig;
    const stitched = snap.tileStitched;
    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      const o = i * 4;
      if (
        t.z !== coords[o] ||
        t.x !== coords[o + 1] ||
        t.y !== coords[o + 2] ||
        t.ancestorLevels !== coords[o + 3]
      ) {
        return false;
      }
      if (t.stitchSignature !== sigs[i] || t.stitchedPositions !== stitched[i]) return false;
    }
    // 条目集核对（P3）：Map 版本一致即「key → 条目对象」逐项同一（任何增删 / 换对象
    // 都会让 version +1），比逐 key `map.get` 省掉 O(n) 字符串哈希查找。宽限计数仍逐项
    // 过一遍（纯字段读）：快照只在全 0 时记录，这里兜住将来新增的原地写计数点。
    const map = this._terrainPrimitives;
    const entries = snap.entries;
    if (map.size !== entries.length || map.version !== snap.mapVersion) return false;
    for (let i = 0; i < entries.length; i++) {
      if ((entries[i].staleFrames ?? 0) !== 0) return false;
    }
    if (this._terrainPipelines !== null && layer !== null) {
      const p = camera.position;
      if (p.x !== snap.camX || p.y !== snap.camY || p.z !== snap.camZ) return false;
      if (camera.frustum.fovy !== snap.fovy) return false;
      if (this._context.drawingBufferHeight !== snap.viewportHeight) return false;
      if (this.terrainDrapingScreenSpaceError * this._sseScale !== snap.threshold) return false;
      if (this._drapePendingSwitches !== 0) return false;
    }
    return true;
  }

  /**
   * `_syncTerrainPrimitives` 末尾记录快路径快照。只有真实 {@link TerrainLayer}（有可靠
   * `meshGeneration`）且影像层为 null 或真实 {@link ImageryLayer}、并且全部现存地形条目都
   * 在 keep 集里（宽限计数已归零）、多纹理路径无未决层级候选时才记录；否则置 null。
   */
  private _recordTerrainSyncSnapshot(
    terrainLayer: TerrainLayer,
    layer: ImageryLayer | null,
    camera: Camera,
    keep: ReadonlySet<string>,
  ): void {
    const previous = this._terrainSyncSnapshot;
    this._terrainSyncSnapshot = null;
    if (!(terrainLayer instanceof TerrainLayer)) return;
    if (layer !== null && !(layer instanceof ImageryLayer)) return;
    for (const [key, entry] of this._terrainPrimitives) {
      if (!keep.has(key) || (entry.staleFrames ?? 0) !== 0) return;
    }
    if (this._terrainPipelines !== null && layer !== null && this._drapePendingSwitches !== 0) return;

    const tiles = terrainLayer.renderTiles;
    // 复用上一份快照对象与数组（稳态外的慢帧也不每帧新建）。
    const snap: TerrainSyncSnapshot = previous ?? {
      terrainLayer,
      layer,
      pipelines: this._terrainPipelines,
      scheme: terrainLayer.provider.tilingScheme,
      cache: null,
      cacheGeneration: -1,
      meshGeneration: 0,
      renderSetVersion: 0,
      tilePrimitivesRev: 0,
      camX: 0,
      camY: 0,
      camZ: 0,
      fovy: 0,
      viewportHeight: -1,
      threshold: NaN,
      tileCount: 0,
      tileCoords: new Int32Array(0),
      tileStitchSig: [],
      tileStitched: [],
      mapVersion: -1,
      entries: [],
    };
    this._terrainSyncSnapshot = snap;
    snap.terrainLayer = terrainLayer;
    snap.layer = layer;
    snap.pipelines = this._terrainPipelines;
    snap.scheme = terrainLayer.provider.tilingScheme;
    snap.cache = layer !== null ? layer.textureCache : null;
    snap.cacheGeneration = layer !== null ? layer.textureCache.generation : -1;
    snap.meshGeneration = terrainLayer.meshGeneration;
    snap.renderSetVersion = terrainLayer.renderSetVersion;
    snap.tilePrimitivesRev = this._tilePrimitivesRev;
    const p = camera.position;
    snap.camX = p.x;
    snap.camY = p.y;
    snap.camZ = p.z;
    snap.fovy = camera.frustum.fovy;
    snap.viewportHeight = this._context.drawingBufferHeight;
    snap.threshold = this.terrainDrapingScreenSpaceError * this._sseScale;
    snap.tileCount = tiles.length;
    if (snap.tileCoords.length !== tiles.length * 4) snap.tileCoords = new Int32Array(tiles.length * 4);
    snap.tileStitchSig.length = tiles.length;
    snap.tileStitched.length = tiles.length;
    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      const o = i * 4;
      snap.tileCoords[o] = t.z;
      snap.tileCoords[o + 1] = t.x;
      snap.tileCoords[o + 2] = t.y;
      snap.tileCoords[o + 3] = t.ancestorLevels;
      snap.tileStitchSig[i] = t.stitchSignature;
      snap.tileStitched[i] = t.stitchedPositions;
    }
    snap.mapVersion = this._terrainPrimitives.version;
    snap.entries.length = 0;
    for (const entry of this._terrainPrimitives.values()) {
      snap.entries.push(entry);
    }
  }

  /**
   * Release an entry's texture-eviction pins (see TileTextureCache._pins).
   * Called from {@link _destroyTilePrimitive} — the SINGLE unpin site, so
   * every retirement path (render-set retire, keep-stale grace retire,
   * keep-stale doomed retire, rebuild, rebind, teardown) balances its pins by
   * construction. No-op for entries that never pinned (fallback textures).
   *
   * 多纹理条目释放全部槽位键（单纹理条目仍是那一个 pinKey）。共享 pinKey 守卫
   * （第十案）：拆段后同块两段、地形 / 影像条目之间都可能绑同一缓存槽；`_pins`
   * 是无引用计数的 Set（keep-stale 每宽限帧重申 pin 依赖其幂等性），故仅在最后
   * 一个持有者退役时才真正 unpin——提前 unpin 会让仍在绘制的另一段失去逐出保护
   * （"Destroyed texture used in a submit"）。持有数按 `_pinHolders`（每帧重建、
   * 帧内加减）对账，不再对两个条目 Map 做 O(N) 扫描。
   */
  private _unpinEntryTexture(entry: TilePrimitiveEntry): void {
    const cache = entry.pinCache;
    for (const key of entryPinKeys(entry)) this._releasePinHolder(key, cache);
    entry.pinKey = undefined;
    entry.pinCache = undefined;
  }

  /**
   * 每帧开头按当前条目重建 pin 持有数表（见 `_pinHolders`）。T2：只在标脏时调用
   * （`_pinHoldersDirty`）——重建过程中的内部计数不标脏，重建后清脏。
   */
  private _rebuildPinHolders(): void {
    this._pinHolders.clear();
    this._rebuildingPinHolders = true;
    for (const entry of this._terrainPrimitives.values()) {
      for (const key of entryPinKeys(entry)) this._addPinHolder(key);
    }
    for (const entry of this._tilePrimitives.values()) {
      for (const key of entryPinKeys(entry)) this._addPinHolder(key);
    }
    this._rebuildingPinHolders = false;
    this._pinHoldersDirty = false;
  }

  private _addPinHolder(key: string): void {
    this._pinHolders.set(key, (this._pinHolders.get(key) ?? 0) + 1);
    if (!this._rebuildingPinHolders) this._pinHoldersDirty = true;
  }

  /** 持有数 −1；减到 0（或表里本就没有——帧外退役）才真正 unpin。 */
  private _releasePinHolder(key: string, cache: TileTextureCache | undefined): void {
    this._pinHoldersDirty = true;
    const remaining = (this._pinHolders.get(key) ?? 1) - 1;
    if (remaining <= 0) {
      this._pinHolders.delete(key);
      cache?.unpin(key);
    } else {
      this._pinHolders.set(key, remaining);
    }
  }

  /** 条目绑定时 pin 全部槽位键并记入持有数表（单纹理条目 = 那一个 pinKey）。 */
  private _pinEntryKeys(entry: TilePrimitiveEntry, cache: TileTextureCache): void {
    for (const key of entryPinKeys(entry)) {
      cache.pin(key);
      this._addPinHolder(key);
    }
  }

  /** keep-stale 宽限帧重申全部槽位键的 pin（幂等；持有数表不动）。 */
  private _reassertEntryPins(entry: TilePrimitiveEntry, cache: TileTextureCache): void {
    for (const key of entryPinKeys(entry)) cache.pin(key);
  }

  /** 无地形 / 换地形：上一批披覆子瓦片请求作废。 */
  private _clearDrapeRequests(layer: ImageryLayer | null): void {
    if (this._drapeRequests.size === 0) return;
    this._drapeRequests.clear();
    layer?.ensureTiles(EMPTY_DRAPE_REQUESTS);
  }

  // ── 多纹理披覆：逐地形瓦片的解析 / 绑定（webmercator 地形）────────────────

  /**
   * 一个地形条目（webmercator 整块，或 geographic 的整块 / 拆段）的同步（见
   * {@link _syncTerrainPrimitives} 头注）：
   *  - 整帧跳过帧：条目已有 drape 且几何键没变 → 直接沿用；
   *  - 否则用条目自己的矩形 `rect` 解析（层级 / 子瓦片 / 逐槽纹理 / 签名），按
   *    {@link terrainRebuildPlan}：keep / rebind（只换槽位、参数 UBO、组 2）/
   *    create·rebuild（先建后换画，契约与单纹理路径相同：新条目完整构建 → set 即刻
   *    入画 → 旧条目延迟销毁）。条目 key：段 = `z/x/y#n|s`，整块 = `z/x/y`。
   */
  private _syncTerrainDrapeTile(
    layer: ImageryLayer,
    tile: TerrainRenderTile,
    mesh: TerrainMeshData,
    camera: Camera,
    resolve: boolean,
    seg: TerrainDrapingSegment | null,
    rect: DrapeGeoRect,
    coverage?: TerrainCoverage,
  ): void {
    const key = seg === null ? `${tile.z}/${tile.x}/${tile.y}` : `${tile.z}/${tile.x}/${tile.y}#${seg.id}`;
    const entry = this._terrainPrimitives.get(key);
    // 已有 drape 记录的条目才算多纹理条目（旧路径建的条目无 drape → 走 create/rebuild 换掉）
    const prior = entry !== undefined && entry.drape !== undefined ? entry.drape : undefined;
    // T2 keep 路径：按几何键的输入分量比较（不拼字符串）；分量全同 ⇒ 几何键必相同。
    const geometryInputs = this._terrainGeometryInputs(tile, null, undefined, seg?.id, coverage?.signature);
    if (!resolve && entry !== undefined && prior !== undefined && this._terrainGeometryMatches(entry, geometryInputs)) return;

    const geometryKey = this._terrainGeometryKey(tile, null, undefined, seg?.id, coverage?.signature);
    const resolution = this._resolveTerrainDrape(layer, tile, camera, prior, rect);
    // keep / rebind 的最终判定以**每个槽位的纹理对象身份**为准（sig 串只是快速路径）：
    // TileTextureCache.put 对已存在的 key 是替换（旧纹理排队销毁、新纹理入缓存），此时
    // key / 祖先层数 / sig 都不变、只有纹理对象变了——不比身份就会把已销毁的旧纹理留在
    // 组 2 里提交（"Destroyed texture used in a submit"，2026-11-29 真机 sanity 实锤）。
    const plan = terrainRebuildPlan(
      entry !== undefined && prior !== undefined,
      entry !== undefined && prior !== undefined && entry.texture === resolution.slots[0].texture,
      entry !== undefined && prior !== undefined && entry.geometryKey === geometryKey,
      entry !== undefined && prior !== undefined && prior.sig === resolution.sig &&
        drapeSlotsMatch(prior.slots, resolution.slots),
    );
    if (plan === 'keep') return;
    if (plan === 'rebind' && entry !== undefined && prior !== undefined) {
      this._contentVersion++; // 只换了槽位纹理（条目对象不变，顺序缓存发现不了）：画面内容变了
      this._rebindTerrainDrape(entry, layer, resolution);
      return;
    }
    const slot0 = resolution.slots[0];
    const rebuilt = this._createTerrainPrimitive(
      tile, mesh, slot0.texture, null, geometryKey, undefined, slot0.key, seg ?? undefined, true, coverage);
    if (rebuilt === null) return; // 三角形全被非有限位置守卫跳过：保留原条目（无则由平面影像壳垫底）
    rebuilt.geometryInputs = geometryInputs;
    this._applyDrape(rebuilt, this._createDrapeBinding(resolution), layer);
    this._terrainPrimitives.set(key, rebuilt); // atomic swap: the new entry draws from this frame
    this._terrainPrimitivesRev++;
    if (entry !== undefined) this._destroyTilePrimitive(entry); // old leaves the draw set; GPU buffers die on the retire queue
  }

  /**
   * 解析一个条目的披覆：层级（影像层同一 SSE 公式在 `rect` 中心 + 2 帧滞回）→ 子瓦片
   * （`rect` 在该层级下相交的 mercator 瓦片，≤16）→ 逐槽 resolveTexture（复用祖先链；
   * null → 1×1 兜底）→ 槽位签名。想要而未驻留的子瓦片按「父块未驻留不请求子块」折算
   * 成渐进请求目标，记入 `_drapeRequests`。
   *
   * L_sse 的「瓦片中心」= 影像四叉树里包含 `rect` 中心、层级与地形相同（低于树根则
   * 抬到树根）的那块 mercator 瓦片——`mercatorDrapingKey` 对 webmercator 地形正好
   * 就是 1:1 对齐的同号瓦片，对 geographic 地形 / 段则是含中心点的 mercator 瓦片。
   */
  private _resolveTerrainDrape(
    layer: ImageryLayer,
    tile: TerrainRenderTile,
    camera: Camera,
    prior: TerrainDrapeBinding | undefined,
    rect: DrapeGeoRect,
  ): DrapeResolution {
    // 滞回状态直接记在条目的 drape 记录上（它本身就是 DrapeLevelTracker 的形状）：
    // keep 帧也要推进候选计数，否则层级永远切不过去。
    const tracker: DrapeLevelTracker = prior ?? { level: tile.z, candidate: tile.z, candidateFrames: 0 };
    const sseTile = mercatorDrapingKey(tile.z, (rect.west + rect.east) / 2, (rect.south + rect.north) / 2);
    const sseLevel = layer.screenSpaceErrorLevel(
      sseTile, camera, this._context.drawingBufferHeight, this.terrainDrapingScreenSpaceError * this._sseScale);
    const level = trackDrapeLevel(tracker, drapeLevel(sseLevel, tile.z));
    if (tracker.candidateFrames > 0) this._drapePendingSwitches++;

    const grid = drapeSubTiles(rect, level);
    const cache = layer.textureCache;
    const fallback = this._getTerrainFallbackTexture();
    const priority = rectCenterDistance(rect, camera);
    const slots: DrapeSlot[] = [];
    const sigParts: string[] = [String(level)];
    for (const subTile of grid.tiles) {
      const resolved = layer.resolveTexture(subTile);
      if (resolved !== null && resolved.ancestorLevels === 0) {
        // 自己的纹理已在
        slots.push({
          texture: resolved.texture, key: subTile.key, ancestorLevels: 0,
          originU: subTile.x - grid.baseX, originV: subTile.y - grid.baseY,
        });
        sigParts.push(`0:${subTile.key}`);
        continue;
      }
      // 兜底（null）或祖先回退：都还想要自己的纹理 → 渐进请求目标（父块未驻留不请求子块）
      const target = drapeRequestTarget(subTile, cache);
      if (target !== null && !this._drapeRequests.has(target.key)) {
        this._drapeRequests.set(target.key, { tile: target, priority });
      }
      if (resolved === null) {
        // 兜底：绑 1×1 土色，子矩形 = 自己那格（任意 uv 采到同一色）
        slots.push({
          texture: fallback, ancestorLevels: 0,
          originU: subTile.x - grid.baseX, originV: subTile.y - grid.baseY,
        });
        sigParts.push('-');
        continue;
      }
      const a = resolved.ancestorLevels;
      const key = resolvedTextureKey(subTile, a);
      slots.push({
        texture: resolved.texture, key, ancestorLevels: a,
        originU: ((subTile.x >> a) << a) - grid.baseX,
        originV: ((subTile.y >> a) << a) - grid.baseY,
      });
      sigParts.push(`${a}:${key}`);
    }
    return {
      scheme: (this._terrainLayer as TerrainLayer).provider.tilingScheme,
      level,
      terrainLevel: tile.z,
      candidate: tracker.candidate,
      candidateFrames: tracker.candidateFrames,
      grid,
      slots,
      sig: sigParts.join('|'),
    };
  }

  /** 新建 drape 记录：参数 UBO + 组 2（槽位纹理视图 + UBO）。 */
  private _createDrapeBinding(resolution: DrapeResolution): TerrainDrapeBinding {
    const params = this._context.device.createBuffer({
      label: 'Globe.TerrainDrapeParams',
      size:  DRAPE_PARAMS_UBO_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const drape: TerrainDrapeBinding = {
      scheme:         resolution.scheme,
      level:          resolution.level,
      terrainLevel:   resolution.terrainLevel,
      candidate:      resolution.candidate,
      candidateFrames: resolution.candidateFrames,
      grid:           resolution.grid,
      slots:          resolution.slots,
      sig:            resolution.sig,
      params,
      bindGroup:      null as unknown as GPUBindGroup,
    };
    this._writeDrapeParams(params, drape);
    drape.bindGroup = this._createDrapeBindGroup(drape.slots, params);
    return drape;
  }

  /**
   * rebind（几何不变、槽位变）：只换槽位——释放旧槽位 pin → 槽 0 变了换组 1 纹理
   * → 更新 drape 记录 + 参数 UBO + 组 2 → pin 新槽位。图元与顶点缓冲原样不动。
   */
  private _rebindTerrainDrape(
    entry: TilePrimitiveEntry,
    layer: ImageryLayer,
    resolution: DrapeResolution,
  ): void {
    const drape = entry.drape as TerrainDrapeBinding;
    this._unpinEntryTexture(entry);
    const slot0 = resolution.slots[0];
    if (entry.texture !== slot0.texture) {
      entry.primitive.setTexture(slot0.texture, this._getTileSampler());
      entry.texture = slot0.texture;
    }
    drape.level = resolution.level;
    drape.candidate = resolution.candidate;
    drape.candidateFrames = resolution.candidateFrames;
    drape.grid = resolution.grid;
    drape.slots = resolution.slots;
    drape.sig = resolution.sig;
    this._writeDrapeParams(drape.params, drape);
    drape.bindGroup = this._createDrapeBindGroup(drape.slots, drape.params);
    entry.pinKey = slot0.key;
    entry.pinCache = layer.textureCache;
    this._pinEntryKeys(entry, layer.textureCache);
    this._terrainPrimitivesRev++; // 槽位变了：ready 集可能变（抑制签名缓存依据）
  }

  /** 把 drape 记录挂到（新建的）条目上并 pin 全部槽位键。 */
  private _applyDrape(entry: TilePrimitiveEntry, drape: TerrainDrapeBinding, layer: ImageryLayer): void {
    entry.drape = drape;
    entry.pinKey = drape.slots[0].key;
    entry.pinCache = layer.textureCache;
    this._pinEntryKeys(entry, layer.textureCache);
  }

  /**
   * 写 DrapeParams UBO（布局单一来源 DRAPE_PARAMS_OFFSETS，与着色器 struct
   * DrapeParams 对齐）：rect (u0,v0,u1,v1) → grid (nx,ny,baseX,baseY) → 16 槽
   * (originU, originV, size = 2^祖先层数, valid = 真纹理)。全 f32，72 个数 = 288 B。
   */
  private _writeDrapeParams(buffer: GPUBuffer, drape: TerrainDrapeBinding): void {
    const data = new Float32Array(DRAPE_PARAMS_UBO_SIZE / 4);
    const r = drape.grid.rect;
    data.set([r.u0, r.v0, r.u1, r.v1], DRAPE_PARAMS_OFFSETS.rect / 4);
    data.set([drape.grid.nx, drape.grid.ny, drape.grid.baseX, drape.grid.baseY], DRAPE_PARAMS_OFFSETS.grid / 4);
    const slotBase = DRAPE_PARAMS_OFFSETS.slots / 4;
    for (let i = 0; i < DRAPE_SLOT_COUNT; i++) {
      const slot = drape.slots[i];
      if (slot === undefined) continue; // 未用槽位保持 0（片元索引钳在网格内，不会采到）
      data[slotBase + i * 4]     = slot.originU;
      data[slotBase + i * 4 + 1] = slot.originV;
      data[slotBase + i * 4 + 2] = 2 ** slot.ancestorLevels;
      data[slotBase + i * 4 + 3] = slot.key !== undefined ? 1 : 0;
    }
    this._context.writeBuffer(buffer, 0, data);
  }

  /** 组 2：槽 1..15 的纹理视图（未用槽绑兜底 1×1）+ @binding(15) 参数 UBO。 */
  private _createDrapeBindGroup(slots: readonly DrapeSlot[], params: GPUBuffer): GPUBindGroup {
    const fallback = this._getTerrainFallbackTexture();
    const entries: GPUBindGroupEntry[] = [];
    for (let i = 1; i < DRAPE_SLOT_COUNT; i++) {
      const slot = slots[i];
      entries.push({ binding: i - 1, resource: (slot !== undefined ? slot.texture : fallback).createView() });
    }
    entries.push({ binding: DRAPE_TEXTURE_COUNT, resource: { buffer: params } });
    return this._context.device.createBindGroup({
      label:  'Globe.TerrainDrapeBG',
      layout: (this._terrainPipelines as TerrainPipelines).drapeBindGroupLayout,
      entries,
    });
  }

  /**
   * 记录一个地形条目的几何键输入分量（与 {@link _terrainGeometryKey} 的入参一一对应）。
   * keep 路径用 {@link _terrainGeometryMatches} 按分量比较，避免每帧拼几何键字符串。
   */
  private _terrainGeometryInputs(
    tile: TerrainRenderTile,
    textureLevels: number | null,
    refMerc: { z: number; x: number; y: number } | undefined,
    segId: string | undefined,
    coverageSignature: string | undefined,
  ): TerrainGeometryInputs {
    return {
      tileZ: tile.z,
      tileX: tile.x,
      tileY: tile.y,
      ancestorLevels: tile.ancestorLevels,
      stitchSignature: tile.stitchSignature,
      textureLevels,
      refMerc: refMerc === undefined ? undefined : { z: refMerc.z, x: refMerc.x, y: refMerc.y },
      segId,
      coverageSignature,
    };
  }

  /** 条目记录的几何输入分量是否与本次完全相同（⇒ {@link _terrainGeometryKey} 必然相同）。 */
  private _terrainGeometryMatches(entry: TilePrimitiveEntry, inputs: TerrainGeometryInputs): boolean {
    const stored = entry.geometryInputs;
    if (stored === undefined) return false;
    if (
      stored.tileZ !== inputs.tileZ ||
      stored.tileX !== inputs.tileX ||
      stored.tileY !== inputs.tileY ||
      stored.ancestorLevels !== inputs.ancestorLevels ||
      stored.stitchSignature !== inputs.stitchSignature ||
      stored.textureLevels !== inputs.textureLevels ||
      stored.segId !== inputs.segId ||
      stored.coverageSignature !== inputs.coverageSignature
    ) {
      return false;
    }
    const a = stored.refMerc;
    const b = inputs.refMerc;
    if (a === undefined || b === undefined) return a === b;
    return a.z === b.z && a.x === b.x && a.y === b.y;
  }

  /**
   * Geometry cache key for a terrain render tile (includes the stitch signature).
   *
   * 多纹理披覆（`textureLevels === null`）：顶点 UV 是条目矩形（webmercator 瓦片 /
   * geographic 整块 / geographic 段）相对的 mercator 归一化坐标，与所绑纹理无关 →
   * key 只含 tile / ancestorLevels / stitchSignature / 段号，纹理流送不再重建几何。
   * 单纹理路径（未接入地形管线）UV 随所绑纹理的子矩形变，仍把 textureLevels / refMerc
   * 编进 key。
   * `coverageSignature`（祖先回退重叠裁剪）：本块被更细渲染子瓦片盖住的子瓦片集合签名，
   * 有则编入 key——子瓦片每落地一块，被裁的粗块就得重建（见 terrainCoverageClip.ts）。
   */
  private _terrainGeometryKey(
    tile: TerrainRenderTile,
    textureLevels: number | null,
    refMerc?: { z: number; x: number; y: number },
    segId?: string,
    coverageSignature?: string,
  ): string {
    // 段后缀编入 key：同块两段的三角形集合与 refMerc UV 互不相同，绝不可
    // 共享缓存条目（即使两段解析到同一参考瓦片）。
    const texture = textureLevels === null
      ? 'drape'
      : `${textureLevels}#${refMerc ? `m${refMerc.z}/${refMerc.x}/${refMerc.y}` : 'l'}`;
    return `terrain:${tile.z}/${tile.x}/${tile.y}#${tile.ancestorLevels}#${texture}` +
      `#${tile.stitchSignature}` +
      (segId !== undefined ? `#seg${segId}` : '') +
      (coverageSignature !== undefined ? `#cov[${coverageSignature}]` : '');
  }

  /**
   * Build one terrain primitive (displaced mesh geometry + tile texture).
   * `mercatorUv` = 多纹理披覆路径：顶点 UV 按瓦片矩形相对的 mercator 坐标生成
   * （与所绑纹理无关），`texture` 只是槽 0（组 1）的纹理。
   * 返回 null = 几何里一个三角形都没剩（全部顶点位置非有限被跳过，或地表全被更细
   * 子瓦片盖住被裁掉）：不建图元、不建零长索引缓冲，调用方保留原条目不动（没有原条目
   * 则该块由平面影像壳垫底）。`cover` = 本块被更细渲染子瓦片盖住的矩形（见
   * terrainCoverageClip.ts）。
   */
  private _createTerrainPrimitive(
    tile: TerrainRenderTile,
    mesh: TerrainMeshData,
    texture: GPUTexture,
    textureLevels: number | null,
    geometryKey: string,
    refMerc?: { z: number; x: number; y: number },
    pinKey?: string,
    seg?: TerrainDrapingSegment,
    mercatorUv: boolean = false,
    coverage?: TerrainCoverage,
  ): TilePrimitiveEntry | null {
    // uvRect（线性子矩形）仅用于 webmercator 同网格的单纹理路径；geographic 地形
    // 走 refMerc 的逐顶点 mercator 投影 UV；多纹理披覆路径 UV 与纹理无关。
    const uvRect = !mercatorUv && refMerc === undefined && textureLevels !== null && textureLevels > 0
      ? this._tileUvRect(tile.x, tile.y, textureLevels)
      : undefined;
    const geometry = this._getTerrainGeometry(tile, mesh, uvRect, textureLevels, refMerc, seg, mercatorUv, coverage);
    if (geometry.indices.length === 0) return null;
    const primitive = new Primitive(this._context, {
      vertices:    geometry.vertices,
      indices:     geometry.indices,
      translucent: false,
    });
    // Mesh positions are already normalised ECEF at true height — identity
    // model matrix and NO imagery-shell sink (that is imagery-only, carried
    // by the imagery primitives' modelMatrix; see _imageryShellScale).
    Matrix4.identity(primitive.modelMatrix);
    primitive.setTexture(texture, this._getTileSampler());
    primitive.buildOpaqueBindGroup(this._opaquePipeline as GPURenderPipeline);
    return { primitive, texture, geometryKey, pinKey };
  }

  /**
   * Cached (or newly generated) interleaved geometry for a terrain mesh.
   *
   * Positions come from the layer's crack-stitched snapshot when present
   * (edge vertices snapped onto the actually-rendered coarse neighbours —
   * see `TerrainLayer._stitchRenderSet`), otherwise verbatim from the mesh
   * (normalised ECEF, height folded in). Normals are accumulated from face
   * non-skirt face crosses (skirt triangles are excluded, see accumulateSurfaceNormals); zero-length sums fall back to the radial
   * direction. UVs map each vertex's lon/lat linearly across the tile bounds
   * — the same mapping `EllipsoidGeometry.createRegion` uses, so tile
   * textures line up. The cache key includes the stitch signature, so a
   * changed rendered neighbourhood rebuilds instead of reusing stale edges.
   *
   * `mercatorUv`（多纹理披覆路径）：UV 改为瓦片矩形相对的 mercator 归一化坐标
   * `u = (lon − west)/(east − west)`、`v = (V(lat) − V(north))/(V(south) − V(north))`
   * （V 与 mercatorDrapingRef 同式）——与所绑纹理层级无关；f32 精度：相对 [0,1]
   * 的 6e-8 × 瓦片跨度，对 2^16 纹素/瓦片仍是亚纹素。
   */
  private _getTerrainGeometry(
    tile: TerrainRenderTile,
    mesh: TerrainMeshData,
    uvRect: { u0: number; v0: number; u1: number; v1: number } | undefined,
    textureLevels: number | null,
    refMerc?: { z: number; x: number; y: number },
    seg?: TerrainDrapingSegment,
    mercatorUv: boolean = false,
    coverage?: TerrainCoverage,
  ): CachedTileGeometry {
    // 第十案拆段路径：按段生成独立几何（不同 refMerc / 段矩形 → 不同 UV，必须
    // 分开缓存/上传）；不拆段走原有整块路径，逐字节零变化。
    if (seg !== undefined) {
      return this._getSplitTerrainGeometry(tile, mesh, textureLevels, refMerc, seg, mercatorUv, coverage);
    }
    const cacheKey = this._terrainGeometryKey(tile, textureLevels, refMerc, undefined, coverage?.signature);
    const cached = this._terrainGeometryCache.get(cacheKey);
    if (cached) return cached;

    const terrainLayer = this._terrainLayer as TerrainLayer;
    const rect = terrainLayer.provider.tilingScheme === 'geographic'
      ? geographicTileBounds(tile.z, tile.x, tile.y)
      : webmercatorTileBounds(tile.z, tile.x, tile.y);

    // 非有限位置守卫（见 guardTerrainPositions）：缝合瞬态的 NaN 顶点回退到原网格位置，
    // 原位置也非有限的顶点所在三角形跳过。
    // 祖先回退重叠裁剪（2026-11-30）：被更细渲染子瓦片盖住的地表三角形不画；无覆盖时
    // clipTerrainMeshForCoverage 原数组直通，几何与此前逐字节一致。
    const guarded = guardTerrainPositions(tile, mesh);
    const clipped = clipTerrainMeshForCoverage(
      guarded.positions, mesh.indices, mesh.skirtVertexStart, guarded.invalid, coverage?.rects, rect.west, mesh.normals);
    const positions = clipped.positions;
    const indices   = clipped.indices;
    const skirtVertexStart = clipped.skirtVertexStart;
    const invalid   = clipped.invalid;
    const vertexCount = positions.length / 3;
    const vertices    = new Float32Array(vertexCount * 8); // [pos(3), normal(3), uv(2)]
    const normals     = clipped.normals ?? new Float32Array(vertexCount * 3);
    const rad         = 180.0 / Math.PI;

    // Pass 1: 面法线累积——跳过裙边三角形：裙边是防露缝的竖直墙，面积是地表三角形
    // 的十几倍且朝向水平，参与累积会把边缘一排顶点的法线拉成水平 → 地表光照下每条
    // 瓦片边界一条暗带（14 页 7777 实证，见 accumulateSurfaceNormals 注释）。裙边副本
    // 顶点累积为 0 → 下方逐顶点循环走「零长度 → 径向」回退。
    // octvertexnormals：解码器法线是全网格逐顶点平滑结果（边界顶点同样保平滑），直接
    // 透传；无扩展瓦片 normals 为 undefined → 照旧累积，与此前逐字节一致。
    if (clipped.normals === undefined) {
      accumulateSurfaceNormals(positions, indices, skirtVertexStart, normals);
    }

    const u0 = uvRect ? uvRect.u0 : 0;
    const v0 = uvRect ? uvRect.v0 : 0;
    const du = uvRect ? uvRect.u1 - uvRect.u0 : 1;
    const dv = uvRect ? uvRect.v1 - uvRect.v0 : 1;
    const lonSpan = rect.east - rect.west;
    const latSpan = rect.north - rect.south;
    // 多纹理披覆的 v 归一化基准：瓦片南北边的 mercator v（与 mercatorDrapingRef 同式）
    const vNorth = mercatorUv ? mercatorVOf(rect.north) : 0;
    const vSouth = mercatorUv ? mercatorVOf(rect.south) : 1;

    for (let i = 0; i < vertexCount; i++) {
      // 无效顶点（原位置也非有限，所在三角形已跳过）：交错缓冲里对应槽位整体置 0——
      // 顶点数与下标不变，只清内容，保证上传的缓冲全有限（没有任何三角形引用它）。
      if (invalid !== null && invalid[i] === 1) {
        vertices.fill(0, i * 8, i * 8 + 8);
        continue;
      }
      // True-ellipsoid inverse (matches ecefFromLonLatHeight, 2026-10-22):
      // x = n·nx·s, y = n·ny·s, z = n(1−e²)·nz·s → n cancels, closed form
      // tanφ = z / ((1−e²)·hypot(x, y)). Legacy `y/ρ, z/ρ` undo belonged to
      // the retired squash convention and mis-projected draping UVs.
      const x = positions[i * 3];
      const y = positions[i * 3 + 1];
      const z = positions[i * 3 + 2];
      const e2 = 1.0 - WGS84_POLAR_RATIO * WGS84_POLAR_RATIO;

      const lon = Math.atan2(y, x) * rad;
      const lat = Math.atan2(z / (1.0 - e2), Math.hypot(x, y)) * rad;
      // Geographic terrain draping: vertex lon/lat → web-mercator imagery tile
      // UV. v is NON-linear in latitude (mercator y); u is linear in lon.
      let u: number;
      let v: number;
      if (refMerc !== undefined) {
        const mn = 2 ** refMerc.z;
        u = ((lon + 180) / 360) * mn - refMerc.x;
        const m = (1 - Math.log(Math.tan(Math.PI / 4 + lat / rad / 2)) / Math.PI) / 2;
        v = m * mn - refMerc.y;
        // The reference tile fully contains this block (mercatorDrapingRef),
        // so u/v land in [0,1] by construction; the clamp only trims float
        // epsilon (and the z0/z1 far-view centre fallback, where no covering
        // root tile exists — see mercatorDrapingRef). Before that upgrade a
        // straddling block clamped up to ~0.28 mercator row here, smearing
        // the texture's edge texel row into solid vertical bars.
        if (u < 0) u = 0; else if (u > 1) u = 1;
        if (v < 0) v = 0; else if (v > 1) v = 1;
      } else if (mercatorUv) {
        // 多纹理披覆：瓦片矩形相对的 mercator 归一化坐标（行 0 = 北边），与所绑
        // 纹理层级无关。顶点本就落在瓦片矩形内，钳制只修浮点残差（同 refMerc 分支）；
        // 非有限值守卫：NaN 不得进着色器（见 clampUnitUv）。
        u = clampUnitUv((lon - rect.west) / lonSpan);
        v = clampUnitUv((mercatorVOf(lat) - vNorth) / (vSouth - vNorth));
      } else {
        u = u0 + du * (lon - rect.west) / lonSpan;
        v = v0 + dv * (rect.north - lat) / latSpan; // row 0 = north edge
      }

      let nx = normals[i * 3];
      let ny = normals[i * 3 + 1];
      let nz = normals[i * 3 + 2];
      const nLen = Math.hypot(nx, ny, nz);
      if (nLen < 1e-12) { nx = x; ny = y; nz = z; } // degenerate → radial
      const invLen = 1.0 / (nLen < 1e-12 ? Math.hypot(x, y, z) : nLen);

      const vi = i * 8;
      vertices[vi]     = x;
      vertices[vi + 1] = positions[i * 3 + 1];
      vertices[vi + 2] = positions[i * 3 + 2];
      vertices[vi + 3] = nx * invLen;
      vertices[vi + 4] = ny * invLen;
      vertices[vi + 5] = nz * invLen;
      vertices[vi + 6] = u;
      vertices[vi + 7] = v;
    }

    const geometry: CachedTileGeometry = { vertices, indices };
    if (this._terrainGeometryCache.size >= TILE_GEOMETRY_CACHE_CAPACITY) {
      this._terrainGeometryCache.clear();
    }
    this._terrainGeometryCache.set(cacheKey, geometry);
    return geometry;
  }

  /**
   * 第十案拆段几何（geographic 块跨 mercator 行界 → 每段一个 sub-primitive）。
   *
   * 三角形按**重心纬度**整片归段（`≥ splitLat` 归北段，否则南段）——两段
   * 的三角形集合互补，顶点位置取自同一份（缝合后的）mesh，并集严格等于
   * 原面，段界处相邻三角形共享顶点且法线来自同一份全网格面法线累积，故
   * 拆分零缝、光照连续。顶点按段压缩（引用了才上传）：两段各自绑定不同
   * 的 refMerc UV，必须独立顶点缓冲。UV 映射与整块路径同公式；refMerc
   * 缺省（fallback 纹理）时线性映射按**段矩形**归一。
   *
   * `mercatorUv`（多纹理披覆路径，2026-11-29 第二步）：UV 改为**段矩形**相对的
   * mercator 归一化坐标——经度按块的经度范围、纬度按段的纬度范围 [seg.south,
   * seg.north] 归一（行 0 = 段的北边）。段界两侧的相邻三角形各自落在自己的段矩形里，
   * 界线上的点在北段是南边 v = 1、在南段是北边 v = 0，对应同一行影像 → 影像内容跨界
   * 连续；按重心纬度归段时个别顶点会略越过段界（所在三角形跨界的另一侧），与整块
   * 路径同样钳到 [0,1]。
   */
  private _getSplitTerrainGeometry(
    tile: TerrainRenderTile,
    mesh: TerrainMeshData,
    textureLevels: number | null,
    refMerc: { z: number; x: number; y: number } | undefined,
    seg: TerrainDrapingSegment,
    mercatorUv: boolean = false,
    coverage?: TerrainCoverage,
  ): CachedTileGeometry {
    const cacheKey = this._terrainGeometryKey(tile, textureLevels, refMerc, seg.id, coverage?.signature);
    const cached = this._terrainGeometryCache.get(cacheKey);
    if (cached) return cached;

    const rect = geographicTileBounds(tile.z, tile.x, tile.y);
    // 非有限位置守卫（见 guardTerrainPositions）：与整块路径同一处理
    // 祖先回退重叠裁剪：先对整块网格裁（见整块路径注释），再按段拆分。
    const guarded = guardTerrainPositions(tile, mesh);
    const clipped = clipTerrainMeshForCoverage(
      guarded.positions, mesh.indices, mesh.skirtVertexStart, guarded.invalid, coverage?.rects, rect.west, mesh.normals);
    const positions = clipped.positions;
    const indices   = clipped.indices;
    const skirtVertexStart = clipped.skirtVertexStart;
    const invalid   = clipped.invalid;
    const vertexCount = positions.length / 3;
    const rad = 180.0 / Math.PI;
    const e2 = 1.0 - WGS84_POLAR_RATIO * WGS84_POLAR_RATIO;

    // Pass 1: face-normal accumulation over the FULL mesh — boundary
    // vertices keep their unsplit smooth normals (lighting continuous
    // across the segment seam, identical to the whole-block path).
    // 裙边三角形不参与法线（同整块路径，见 accumulateSurfaceNormals 注释）；
    // 裙边副本顶点累积为 0 → 径向回退（见下方逐顶点循环）。
    // octvertexnormals 有扩展时直接透传解码器法线；无扩展瓦片照旧面法线累积。

    const normals = clipped.normals ?? new Float32Array(vertexCount * 3);
    if (clipped.normals === undefined) {
      accumulateSurfaceNormals(positions, indices, skirtVertexStart, normals);
    }

    // Pass 2: per-vertex lon/lat (same true-ellipsoid inverse as above).
    const lons = new Float32Array(vertexCount);
    const lats = new Float32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) {
      const x = positions[i * 3];
      const y = positions[i * 3 + 1];
      const z = positions[i * 3 + 2];
      lons[i] = Math.atan2(y, x) * rad;
      lats[i] = Math.atan2(z / (1.0 - e2), Math.hypot(x, y)) * rad;
    }

    // Pass 3: triangle assignment by centroid latitude; referenced-vertex mask.
    const isNorth = seg.id === 'n';
    const kept: number[] = [];
    const used = new Uint8Array(vertexCount);
    for (let i = 0; i < indices.length; i += 3) {
      const a = indices[i];
      const b = indices[i + 1];
      const c = indices[i + 2];
      const centroidLat = (lats[a] + lats[b] + lats[c]) / 3;
      if ((centroidLat >= seg.splitLat) !== isNorth) continue;
      kept.push(a, b, c);
      used[a] = 1; used[b] = 1; used[c] = 1;
    }

    // Pass 4: compact referenced vertices with this segment's UV mapping.
    const outCount = kept.length;
    const outIndices = new Uint32Array(outCount);
    let usedCount = 0;
    for (let i = 0; i < vertexCount; i++) if (used[i]) usedCount++;
    const vertices = new Float32Array(usedCount * 8); // [pos(3), normal(3), uv(2)]
    const remap = new Int32Array(vertexCount).fill(-1);
    let w = 0;
    const lonSpan = rect.east - rect.west;
    const segLatSpan = seg.north - seg.south;
    // 多纹理披覆的 v 归一化基准：段南北边的 mercator v（与 mercatorDrapingRef 同式）
    const vSegNorth = mercatorUv ? mercatorVOf(seg.north) : 0;
    const vSegSouth = mercatorUv ? mercatorVOf(seg.south) : 1;
    let mn = 0;
    if (refMerc !== undefined) mn = 2 ** refMerc.z;
    for (let i = 0; i < vertexCount; i++) {
      // 无效顶点（原位置也非有限）所在三角形已被跳过 → 不会被任何段引用；这里再显式
      // 排除一次，保证写进交错缓冲的内容全有限。
      if (!used[i] || (invalid !== null && invalid[i] === 1)) continue;
      remap[i] = w++;
      const vi = remap[i] * 8;
      vertices[vi]     = positions[i * 3];
      vertices[vi + 1] = positions[i * 3 + 1];
      vertices[vi + 2] = positions[i * 3 + 2];

      let nx = normals[i * 3];
      let ny = normals[i * 3 + 1];
      let nz = normals[i * 3 + 2];
      const nLen = Math.hypot(nx, ny, nz);
      if (nLen < 1e-12) { nx = positions[i * 3]; ny = positions[i * 3 + 1]; nz = positions[i * 3 + 2]; }
      const invLen = 1.0 / (nLen < 1e-12 ? Math.hypot(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]) : nLen);
      vertices[vi + 3] = nx * invLen;
      vertices[vi + 4] = ny * invLen;
      vertices[vi + 5] = nz * invLen;

      let u: number;
      let v: number;
      if (refMerc !== undefined) {
        u = ((lons[i] + 180) / 360) * mn - refMerc.x;
        const m = (1 - Math.log(Math.tan(Math.PI / 4 + lats[i] / rad / 2)) / Math.PI) / 2;
        v = m * mn - refMerc.y;
        if (u < 0) u = 0; else if (u > 1) u = 1;
        if (v < 0) v = 0; else if (v > 1) v = 1;
      } else if (mercatorUv) {
        // 多纹理披覆：段矩形相对的 mercator 归一化坐标（经度按块、纬度按段），与所绑
        // 纹理层级无关；略越界的顶点钳到 [0,1]，非有限值守卫见 clampUnitUv（见函数头注）。
        u = clampUnitUv((lons[i] - rect.west) / lonSpan);
        v = clampUnitUv((mercatorVOf(lats[i]) - vSegNorth) / (vSegSouth - vSegNorth));
      } else {
        // Fallback 1×1 texture: linear normalisation across the SEGMENT rect
        // (uniform colour regardless, kept consistent with the whole path).
        u = (lons[i] - rect.west) / lonSpan;
        v = (seg.north - lats[i]) / segLatSpan;
      }
      vertices[vi + 6] = u;
      vertices[vi + 7] = v;
    }
    for (let k = 0; k < outCount; k++) outIndices[k] = remap[kept[k]];

    const geometry: CachedTileGeometry = { vertices, indices: outIndices };
    if (this._terrainGeometryCache.size >= TILE_GEOMETRY_CACHE_CAPACITY) {
      this._terrainGeometryCache.clear();
    }
    this._terrainGeometryCache.set(cacheKey, geometry);
    return geometry;
  }

  /** UV sub-rect of an ancestor tile texture covering this tile (imagery path convention). */
  private _tileUvRect(x: number, y: number, ancestorLevels: number) {
    const n   = 2 ** ancestorLevels;
    const inv = 1.0 / n;
    const u0  = (x % n) * inv;
    const v0  = (y % n) * inv;
    return { u0, v0, u1: u0 + inv, v1: v0 + inv };
  }

  /** Lazily created 1×1 earthy texture for terrain without resolvable imagery. */
  private _getTerrainFallbackTexture(): GPUTexture {
    if (this._terrainFallbackTexture === null) {
      const device = this._context.device;
      const texture = device.createTexture({
        label: 'Globe.TerrainFallback',
        size:  { width: 1, height: 1 },
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      device.queue.writeTexture(
        { texture },
        new Uint8Array([137, 124, 104, 255]),
        { bytesPerRow: 4, rowsPerImage: 1 },
        { width: 1, height: 1 }
      );
      this._terrainFallbackTexture = texture;
    }
    return this._terrainFallbackTexture;
  }

  /**
   * 地形图元清空 ⇒ 影像抑制集合必须一起失效。抑制集合（被地形完全覆盖的影像瓦片）
   * 只在 _syncTerrainPrimitives() 末尾重算，而它只在有地形层时运行——地形卸载后
   * 残留的集合会让 drawTiles 继续跳过这些影像瓦片，地形又没了，画面就是一整条黑带
   * （18 页实测近黑像素 28.5%）；修复前拾取快照不过滤这个集合，照画这些瓦片，
   * 但世界坐标是从主通道纹理回读的 → 拾取 id 有效、世界坐标却是零向量。
   * 签名一并重置：否则重新挂地形且 ready / 影像 key 集合恰好与残留签名相同时
   * 不会重算，抑制会一直空着（回到两壳闪烁）。
   */
  private _resetImagerySuppression(): void {
    if (this._imagerySkipKeys.size === 0 && this._imagerySkipSig === '') return;
    this._imagerySkipKeys.clear();
    this._imagerySkipSig = '';
    // 重置签名后强制下一次地形同步重算（版本缓存依据一并作废）。
    this._imagerySkipTerrainRev = -1;
    this._imagerySkipImageryRev = -1;
  }

  /** Destroy all terrain primitives (used when no provider is attached). */
  private _clearTerrainPrimitives(): void {
    // 必须在下面 size === 0 的早退之前调用：地形图元已经清空的后续帧（update()
    // 无地形分支每帧都调这里）走早退时，抑制集合仍可能残留。
    this._resetImagerySuppression();
    // 释放顺序缓存对条目的引用（正确性不靠它——缓存取用前自校验——只是不多持有一份）。
    // 放在下面 size === 0 的早退之前：Map 已空时缓存可能还是上一帧的数组。
    this._terrainDrawOrder = null;
    if (this._terrainPrimitives.size === 0) return;
    for (const entry of this._terrainPrimitives.values()) {
      this._destroyTilePrimitive(entry);
    }
    this._terrainPrimitives.clear();
    this._terrainPrimitivesRev++;
    this._terrainSyncSnapshot = null;
  }

  /** Lazily created shared tile sampler (driven by the active layer). */
  private _getTileSampler(): GPUSampler {
    if (this._tileSampler === null) {
      this._tileSampler = this._context.device.createSampler({
        minFilter:     'linear',
        magFilter:     'linear',
        mipmapFilter:  'linear',
        addressModeU:  'clamp-to-edge',
        addressModeV:  'clamp-to-edge',
        // 2026-11-28 对齐 CesiumJS（默认硬件上限）从 4 提到 16，依据 eval-vs-cesium + drape-resolution-design 第零步；仍 ≤ WebGPU 上限 16。
        maxAnisotropy: 16,
      });
    }
    return this._tileSampler;
  }

  /**
   * Destroy a tile primitive without touching the shared LRU-cached texture
   * it renders from: the primitive is first re-bound to a disposable
   * sentinel texture, so `Primitive.destroy()` destroys the sentinel instead
   * (see {@link Globe._detachTexture}).
   */
  private _destroyTilePrimitive(entry: TilePrimitiveEntry): void {
    // Release the entry's texture pin first — every retirement path funnels
    // through here, so pin/unpin stay balanced by construction.
    this._unpinEntryTexture(entry);
    if (this._detachTexture === null) {
      this._detachTexture = this._context.device.createTexture({
        label: 'Globe.TilePrimitiveDetach',
        size:  { width: 1, height: 1 },
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING,
      });
    }
    // Detach the shared tile texture first: the eventual destroy() destroys
    // whatever texture is bound — the sentinel, never the shared imagery
    // texture still referenced by the cache / other primitives.
    entry.primitive.setTexture(this._detachTexture);
    // DEFERRED destroy (flicker fix): Primitive.destroy() frees vertex/index
    // buffers immediately, but the previous frame's render pass may still be
    // executing on the GPU and referencing them — destroying now invalidates
    // that submit and the tile's screen region turns black for a frame (the
    // clear↔black flicker during tile upgrade streams). Retire instead;
    // _flushRetiredPrimitives destroys after the 2-frame grace window.
    // 多纹理条目的 DrapeParams UBO 同样被在途 submit 的组 2 引用 → 一起延迟销毁。
    this._retiredPrimitives.push({
      primitive:   entry.primitive,
      frame:       this._frameIndex,
      drapeBuffer: entry.drape !== undefined ? entry.drape.params : null,
    });
  }

  /** Destroy retired primitives whose in-flight grace window has elapsed. */
  private _flushRetiredPrimitives(): void {
    if (this._retiredPrimitives.length === 0) return;
    const deadline = this._frameIndex - RETIRE_GRACE_FRAMES;
    let write = 0;
    for (let read = 0; read < this._retiredPrimitives.length; read++) {
      const item = this._retiredPrimitives[read];
      if (item.frame <= deadline) {
        item.primitive.destroy();          // consumes the detach sentinel
        item.drapeBuffer?.destroy();
        this._detachTexture = null;        // sentinel destroyed with it — recreated on next retire
      } else {
        this._retiredPrimitives[write++] = item;
      }
    }
    this._retiredPrimitives.length = write;
  }

  /** Destroy all tile primitives including the polar fills (no layer active). */
  private _clearTilePrimitives(): void {
    if (this._tilePrimitives.size === 0) {
      this._clearPolarFills();
      return;
    }
    for (const entry of this._tilePrimitives.values()) {
      this._destroyTilePrimitive(entry);
    }
    this._tilePrimitives.clear();
    this._imageryDrawOrder = null;
    this._tilePrimitivesRev++;
    this._tileSyncSnapshot = null;
    this._clearPolarFills();
  }

  /**
   * 释放全部 GPU 资源、保留 CPU 状态（`layers` 与 `_terrainLayer` 对象、provider、几何 / 网格
   * 缓存以外的配置、`_imageryShellScale`、`_sseScale`、旧版底图重放回调），供 `device.lost`
   * 原地恢复（`Scene.recover()`）后重跑 {@link initialize}。
   *
   * 与 {@link destroy} 的差异：不销毁 `layers` 与 `_terrainLayer`（只释放各影像层的 GPU 纹理并
   * 作废选层状态）；停帧后无在途 submit，图元 / 纹理直接销毁（不经过
   * `_destroyTilePrimitive` 的「换哨兵纹理 + 延迟退役」——那会按当前 `context.device`（恢复时
   * 已是新设备）重建 bind group 并依赖旧管线布局，且共享纹理本就随 `layers.disposeGpu()` 释放）。
   */
  disposeGpu(): void {
    // 影像瓦片图元 + 极地填充：直接销毁（纹理是共享的，destroy 幂等）
    for (const entry of this._tilePrimitives.values()) entry.primitive.destroy();
    this._tilePrimitives.clear();
    this._imageryDrawOrder = null;
    this._tilePrimitivesRev++;
    this._tileSyncSnapshot = null;
    for (const which of POLAR_SIDES) {
      const entries = this._polarFills[which];
      if (entries === null) continue;
      for (const entry of entries) entry.primitive.destroy();
      this._polarFills[which] = null;
    }
    this._polarFillColumns = -1;

    // 地形图元：直接销毁（含多纹理披覆的参数 UBO）
    this._resetImagerySuppression();
    this._terrainDrawOrder = null;
    for (const entry of this._terrainPrimitives.values()) {
      entry.primitive.destroy();
      entry.drape?.params.destroy();
    }
    this._terrainPrimitives.clear();
    this._terrainPrimitivesRev++;
    this._terrainSyncSnapshot = null;
    this._terrainOrderSeen = null;

    // 已退役（延迟销毁）图元：停帧后立即销毁
    for (const item of this._retiredPrimitives) {
      item.primitive.destroy();
      item.drapeBuffer?.destroy();
    }
    this._retiredPrimitives.length = 0;
    this._pinHolders.clear();
    this._pinHoldersDirty = true;

    this._drapeRequests.clear();
    // 披覆「整帧跳过」判据作废：恢复后首帧必须重新解析每块地形的 drape 槽位
    this._drapeImageryLayer = null;
    this._drapeTerrainLayer = null;
    this._drapeRenderVersion = -1;
    this._drapeCacheGeneration = -1;
    this._drapePendingSwitches = 0;
    this._terrainGeometryCache.clear();
    this._geometryCache.clear();
    this._coverageCache = null;

    this._terrainFallbackTexture?.destroy();
    this._terrainFallbackTexture = null;
    this._detachTexture?.destroy();
    this._detachTexture = null;
    this._iceTexture?.destroy();
    this._iceTexture = null;
    this._tileSampler = null;
    this._opaquePipeline = null;
    this._terrainPipelines = null;
    this._primitive?.destroy();
    this._primitive = null;
    this._imageryTexture?.destroy();
    this._imageryTexture = null;

    // 影像层 / 合成层：只释放 GPU 纹理与选层状态（层对象、provider、配置保留）
    this.layers.disposeGpu();
  }

  destroy(): void {
    this._clearTilePrimitives();
    this._clearTerrainPrimitives();
    // Teardown: no further frames will reference the retired resources —
    // destroy them all immediately (bypasses the grace window).
    for (const item of this._retiredPrimitives) {
      item.primitive.destroy();
      item.drapeBuffer?.destroy();
    }
    this._retiredPrimitives.length = 0;
    this._drapeRequests.clear();
    this._terrainGeometryCache.clear();
    this._terrainSyncSnapshot = null;
    this._tileSyncSnapshot = null;
    this._coverageCache = null;
    if (this._terrainLayer !== null) {
      this._terrainLayer.destroy();
      this._terrainLayer = null;
    }
    this._terrainFallbackTexture?.destroy();
    this._terrainFallbackTexture = null;
    this._geometryCache.clear();
    this._detachTexture?.destroy();
    this._detachTexture = null;
    this._iceTexture?.destroy();
    this._iceTexture = null;
    this.layers.destroy();
    this._primitive?.destroy();
    this._imageryTexture?.destroy();
    this._legacyImageryReplay = null;
  }
}

/**
 * 条目 Map（key → 条目对象）带「内容版本」：只要 key→条目对象的对应关系变了（新 key、同 key
 * 换成别的对象、删掉已有 key、清空非空表）`version` 就 +1；同 key 重设同一对象不算。稳态
 * 守卫与绘制顺序缓存据此 O(1) 判「集合没变」，不必每帧逐 key 哈希查找核对。任何写入路径
 * ——包括异步回调与测试替身直接 `map.set / delete`——都会经过这三个方法，版本不会漏记。
 */
class VersionedMap<V> extends Map<string, V> {
  version = 0;

  override set(key: string, value: V): this {
    if (super.get(key) !== value) this.version++;
    super.set(key, value);
    return this;
  }

  override delete(key: string): boolean {
    if (super.has(key)) this.version++;
    return super.delete(key);
  }

  override clear(): void {
    if (this.size > 0) this.version++;
    super.clear();
  }
}

/** 极地填充的两个方向（模块常量：每帧 / 每次清空不再新建数组字面量）。 */
const POLAR_SIDES = ['north', 'south'] as const;

/** @internal Live tile primitive plus the texture currently bound to it. */
interface TilePrimitiveEntry {
  primitive: Primitive;
  /** Texture reference used to detect bind-group-invalidating changes. */
  texture: GPUTexture;
  /**
   * Terrain only: geometry cache key the primitive was built from (detects
   * stitch-signature changes that require a rebuild).
   */
  geometryKey?: string;
  /**
   * Terrain only（T2）：`geometryKey` 的输入分量快照——keep 路径按分量比较，避免每帧
   * 重拼几何键字符串（分量全同 ⇒ `geometryKey` 必然相同）。
   */
  geometryInputs?: TerrainGeometryInputs;
  /**
   * Imagery cache key of the texture this entry binds (own tile key, or the
   * ancestor the fallback chain resolved to). Terrain entries pin it at
   * bind time (flicker fix); imagery entries pin it while a keep-stale
   * retention draws the texture without a live resolution — evicting a
   * bound texture destroys it under the live bind group ("Destroyed
   * texture used in a submit"). Released by `_destroyTilePrimitive` (the
   * single unpin site).
   */
  pinKey?: string;
  /**
   * The cache that holds this entry's pin — pins must be released against
   * the same cache that took them (imagery vs composite caches differ).
   */
  pinCache?: TileTextureCache;
  /**
   * Terrain only: consecutive frames this entry spent outside the render set
   * while held by the keep-stale grace (see {@link terrainPrimitiveAction}).
   */
  staleFrames?: number;
  /**
   * Terrain only（多纹理披覆，webmercator 地形）：条目级 drape 记录——有它就走
   * 地形管线（组 2 多纹理采样）；`texture` / `pinKey` 对应槽 0。
   */
  drape?: TerrainDrapeBinding;
}

/** @internal {@link Globe._terrainGeometryKey} 的输入分量（T2 keep 路径比较用）。 */
interface TerrainGeometryInputs {
  tileZ: number;
  tileX: number;
  tileY: number;
  ancestorLevels: number;
  stitchSignature: string;
  textureLevels: number | null;
  refMerc: { z: number; x: number; y: number } | undefined;
  segId: string | undefined;
  coverageSignature: string | undefined;
}

/** @internal `Globe._syncTilePrimitives` 稳态快路径快照（T2）。 */
interface TileSyncSnapshot {
  layer: ImageryLayer;
  cache: TileTextureCache;
  cacheGeneration: number;
  /** 选中瓦片坐标（每块 3 个整数：level, x, y；与 `selectedTiles` 同序）。 */
  selectedCoords: Int32Array;
  /** 快照时 `_tilePrimitives.version`：相同即条目 Map 逐 key 同一对象（见 VersionedMap）。 */
  mapVersion: number;
}

/** @internal `Globe._syncTerrainPrimitives` 稳态快路径快照（T2）。 */
interface TerrainSyncSnapshot {
  terrainLayer: TerrainLayer;
  layer: ImageryLayer | null;
  pipelines: TerrainPipelines | null;
  scheme: TerrainTilingScheme;
  cache: TileTextureCache | null;
  cacheGeneration: number;
  meshGeneration: number;
  renderSetVersion: number;
  tilePrimitivesRev: number;
  /** 多纹理路径的相机 / 阈值指纹（单纹理路径不读，但同样记录）。 */
  camX: number;
  camY: number;
  camZ: number;
  fovy: number;
  viewportHeight: number;
  threshold: number;
  tileCount: number;
  /** 每块 renderTile 4 个整数：z, x, y, ancestorLevels。 */
  tileCoords: Int32Array;
  tileStitchSig: string[];
  tileStitched: Array<Float32Array | null>;
  /** 快照时 `_terrainPrimitives.version`：相同即条目 Map 逐 key 同一对象（见 VersionedMap）。 */
  mapVersion: number;
  /** 快照时的条目对象（按 Map 迭代序；宽限计数逐项读）。 */
  entries: TilePrimitiveEntry[];
}

/** @internal 多纹理披覆的一个槽位：所绑纹理 + 它在绑定层级网格里的位置。 */
interface DrapeSlot {
  /** 所绑纹理（真影像，或 Globe 自有的 1×1 兜底）。 */
  texture: GPUTexture;
  /** 所绑纹理的缓存 key（祖先回退 = 祖先 key）；兜底纹理 undefined → 不 pin。 */
  key?: string;
  /** 祖先层数（0 = 子瓦片自己的纹理）。 */
  ancestorLevels: number;
  /** 所绑纹理的原点（相对网格基点 base，绑定层级 L 的瓦片单位）。 */
  originU: number;
  originV: number;
}

/** @internal 条目级 drape 记录：解析结果 + GPU 资源（参数 UBO、组 2）。 */
interface TerrainDrapeBinding {
  /** 所属地形方案（统计 byScheme 用）。 */
  scheme: TerrainTilingScheme;
  /** 当前绑定层级（含滞回）。 */
  level: number;
  /** 地形瓦片层级（统计用：绑定层级 − 地形层级）。 */
  terrainLevel: number;
  /** 滞回候选层级与它已连续成立的帧数（见 trackDrapeLevel）。 */
  candidate: number;
  candidateFrames: number;
  /** 绑定层级下的子瓦片网格（含 rect）。 */
  grid: DrapeGrid;
  /** 槽 0..15（槽 0 = 组 1 纹理）。 */
  slots: DrapeSlot[];
  /** 槽位身份签名：层级 + 每槽 (祖先层数:缓存 key | 兜底)；变了才 rebind。 */
  sig: string;
  /** DrapeParams UBO（288 B）。 */
  params: GPUBuffer;
  /** 组 2（槽 1..15 纹理视图 + UBO）；槽位变了须重建（绑定组不可变）。 */
  bindGroup: GPUBindGroup;
}

/** @internal 一帧解析出的 drape 结果（未触 GPU）。 */
interface DrapeResolution {
  scheme: TerrainTilingScheme;
  level: number;
  terrainLevel: number;
  candidate: number;
  candidateFrames: number;
  grid: DrapeGrid;
  slots: DrapeSlot[];
  sig: string;
}

/** @internal Cached interleaved geometry for a tile (+ UV variant). */
interface CachedTileGeometry {
  vertices: Float32Array;
  indices: Uint32Array;
}

/**
 * 影像瓦片 key（`z/x/y`）的确定性全序（字典序）。只要求稳定、与加载时序无关，
 * 不要求地理含义——任何固定的全序都能让绘制结果不随上传顺序变化（P2-21）。
 */
export function compareTileKeys(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

/** Subdivisions per axis for tile geometry (a tile is small on screen). */
const TILE_PARTITIONS = 8;

/**
 * 影像瓦片裙边深度（归一化半径比例）。跨 level 相邻瓦片共边处，粗层边缘是
 * 弦线、细层中点顶点浮在弧上，最大楔形缝深 ≈0.0048（TILE_PARTITIONS=8、
 * L2 边段 11.25°）——0.005 留出裕量，裙边面从外侧遮住缝隙
 * （CesiumJS skirt 同款语义，见 EllipsoidGeometry.createRegion）。
 */
const TILE_SKIRT_DEPTH = 0.005;

/**
 * 瓦片几何的半径基准：恒 1.0。影像瓦片几何恒建在真椭球面 h=0（CesiumJS 架构：
 * 四叉树即地球表面，瓦片之下没有另一个参与深度竞争的底座球）。影像壳的下沉
 * 不烘进顶点，改由图元 `modelMatrix` 的均匀径向缩放承载、且仅挂地形时生效
 * （见 {@link Globe.imageryShellRadiusScale} 与 IMAGERY_LIFT 注释）。好处：
 * - 各层瓦片同半径，任意相邻瓦片共边处构造上无缝。历史上的 1.008/1.02 分层
 *   抬升（及分层混排所需的 edgeLift 钉边）只服务于已退役的「瓦片之下另画
 *   底座球」架构，`edgeLift` 保持 no-op；
 * - 几何缓存键不含半径（见 _getTileGeometry），挂 / 卸地形无需清缓存或重建。
 * 保留本函数（而非在调用点内联常量）以减少改动面：调用点语义仍是「取瓦片
 * 半径基准」。
 */
function tileRadiusScale(_level: number): number {
  return 1.0;
}

/**
 * 影像壳下沉量（归一化半径比例，负值 = 向地心；约 300 m）。
 *
 * **仅挂地形时生效**：地形 mesh 与平面影像壳同帧绘制、深度裁决，影像壳必须压
 * 到地形壳以下至少 10 个深度量化步长——对最低地形块（h≈17 m）仍有 ≥317 m
 * 稳定隔离，任何视距的深度测试都可分辨；h<-300 m 的水面/河床由影像覆盖
 * （语义正确），其余区域地形 draping 自带纹理。**不挂地形时影像壳 = 椭球面**
 * （模型落地、拾取回到地表）——没有竞争壳，也就不需要隔离。
 *
 * 生效方式（2026-11-26 运行时化）：挂 / 卸地形时 `Globe._applyImageryShellScale`
 * 把影像瓦片 / 极地填充 / 底座椭球图元的 `modelMatrix` 整体写成
 * `(1 + IMAGERY_LIFT) × 单位阵`（向地心的均匀径向缩放，所有绘制通道的非 RTC
 * 路径都先乘它），瓦片几何恒为 h=0 基面、零重建。此前下沉量无条件烘进每块
 * 瓦片的缓存顶点：想按「是否挂地形」开关就得清缓存重建全部瓦片，而且不挂
 * 地形的页面上模型悬空 300 m、拾取点落在地下 300 m。矩阵按 f32 存储，GPU 实际
 * 缩放量 = fround(本值)，渲染位置与旧实现「f64 预乘后存 f32 顶点」相差不超过
 * 约 1 m（推算），远小于 317 m 隔离。
 *
 * 历史：+50 m 抬升让平面壳刚好浮在零高程地形之上（影像得以覆盖水面 / 平原），
 * 但对低地只有 ~33 m 隔离——拉远视距深度测试分不出几十米，两壳逐帧交替
 * （「一层涟漪、一层平面」的闪烁，2026-10-23 修复）。改为下沉 −300 m 后对湖北
 * 最低瓦片有 ≥317 m 隔离，各视距稳定；低于 −300 m 的地形（河谷 / 湖床）按
 * 水面语义由影像覆盖，其余由地形 draping 承载纹理。
 *
 * 2026-11-04 下沉量公式化（防回归联动，不再允许裸魔法数）：下沉量按下限式
 * lift = max(300, 10×Δz_design) 推导——保证设计视距内「影像壳比地形壳至少
 * 低 10 个深度量化步长」。Δz = z²·2⁻²⁴/near 是标准 Z（depthCompare:'less'）
 * depth32float 24bit 定点窗的量化步长：z_design=3 取全球机位（alt≈2、
 * |p|=3）两壳竞争的壳深中值，near_cap=0.15 与 Camera._updateProjMatrix 的
 * near 上限耦合（2026-11-04 同日由 0.005 抬升——正是为了把 Δz 压进本式
 * 的十分之一预算）→ Δz_design ≈ 22.8 m → 10×Δz = 228 < 300，公式恰好落
 * 在 300 m 原地板上，缩放量数值逐位不变、纯防回归固化。耦合规则：Camera
 * near 上限若再调小，Δz_design 变大，本式自动要求更深的下沉；上限同时受
 * 地形裙边 MIN_SKIRT_DEPTH=400 m（QuantizedMeshDecoder，noVoidWindow.spec
 * 钉 skirt>300）覆盖约束，下沉量勿超 380。取「near 上限×壳深设计值」的有界
 * 最坏情形而非逐帧值：下沉量只在挂 / 卸地形时切换，不随视距逐帧联动。
 *
 * 已知限制（不在本方案处理）：`?waRtcTiles=1`（缺省关、已知坏）下着色器的
 * RTC 分支不乘 modelMatrix——该模式下影像壳不随本量下沉，挂地形时的两壳
 * 闪烁会复现，PickPass 按同一矩阵做的拾取归一也与实际几何不符。
 */
const IMAGERY_LIFT_DZ_DESIGN_M = ((3.0 * 3.0 * 2 ** -24) / 0.15) * 6378137;
const IMAGERY_LIFT = -Math.max(300, 10 * IMAGERY_LIFT_DZ_DESIGN_M) / 6378137;

/**
 * 挂地形时影像壳的径向缩放量 = `1 + IMAGERY_LIFT`（< 1：把整壳压向地心）。
 * 写进影像瓦片 / 极地填充 / 底座椭球图元的 `modelMatrix`，由
 * {@link Globe.setTerrainProvider} 切换（见 {@link Globe.imageryShellRadiusScale}）。
 * 导出仅供 spec 钉数值与公式互锁（tests/scene/globeImageryLift.spec.ts）。
 */
export const IMAGERY_SHELL_SCALE_WITH_TERRAIN = 1.0 + IMAGERY_LIFT;

/**
 * tile 的 RTC 几何中心：tile 矩形中心点的真 WGS84 归一化 ECEF（与
 * ImageryLayer.surfacePosition / Cartesian3.fromDegrees÷a 同式，f64）。
 * 顶点相对它存储（f32 量化亚毫米），深度走 encoded-camera 精确路径
 * （掠射瓦片量化残差根除，2026-10-18）。
 */
/**
 * 瓦片 RTC 开关：**缺省关**（2026-10-21 回归修复）。b40bea4 起缺省开的主渲
 * 染路径在真机 GPU 上把全球瓦片 mesh 变换错位——视锥/深度只放过 L2 顶行
 * （85°N~66.5°N ≈ 北极圈），画面即"只渲染北极圈"（?waRtcTiles=0 对照 A/B
 * 实证：关=完整地球，开=北极圈；纹理/上传/合成管线全部无辜）。深度收益主
 * 体本是城市墙掠射（瓦片为陡角入射几乎不放大），关闭瓦片 RTC 不损
 * verify-depth 结论；矩阵 bug 修复后可恢复缺省开。?waRtcTiles=1 显式开。
 */
function tileRTCEnabled(): boolean {
  if (typeof location === 'undefined') return false;
  return new URLSearchParams(location.search).get('waRtcTiles') === '1';
}

/**
 * Tile-exact imagery suppression set (flicker fix v2, 2026-10-23): imagery
 * mercator keys whose rectangle is FULLY covered by the union of terrain
 * geographic tiles. The depth test between the terrain shell and the flat
 * imagery shell degenerates into frame-by-frame alternation at far view
 * distances ("one rippled layer, one flat layer" flicker); suppressing the
 * flat shell where terrain FULLY covers it removes the competitor while any
 * mesh-free gap keeps its imagery — tile-exactness is what the reverted
 * union-rect variant lacked (it opened black holes).
 *
 * Coverage test: an 8×8 sample grid over the imagery rectangle; a sample is
 * covered when the geographic tile containing it (at ANY terrain zoom level
 * present in the set — meshes mix levels during refinement) is in
 * `terrainKeys`. Miss-direction-safe: an undetected sub-1/8-tile gap merely
 * keeps the flat shell drawn (status-quo flicker), never a hole.
 *
 * Grids: terrain = geographicTileBounds (cols 2^(z+1), rows 2^z, south-up
 * linear latitudes); imagery = webmercatorTileBounds (cols 2^z, mercator
 * latitudes) — both axis-aligned rectangles in lon/lat space.
 */
/**
 * Mercator imagery TileKey covering a geographic terrain tile's centre —
 * the draping texture reference. The query level is CLAMPED to the imagery
 * quadtree root ({@link ImageryLayer.ROOT_LEVEL}): terrain tiles coarser
 * than the root (z0/z1 far-view fallbacks) have no imagery counterpart at
 * their own level, so an unclamped lookup is structurally null and the
 * draping primitive sticks on the 1×1 fallback forever (permanent
 * flesh-coloured block, fourth flicker case 2026-10-23). A z0/z1 terrain
 * tile resolves to the z2 tile containing its centre; the straddle across
 * two z2 tiles degrades to clamp-to-edge sampling like any other
 * cross-column tile.
 */
export function mercatorDrapingKey(z: number, lonDeg: number, latDeg: number): TileKey {
  const rz = Math.max(z, ImageryLayer.ROOT_LEVEL);
  const n = 2 ** rz;
  const x = Math.min(n - 1, Math.max(0, Math.floor(((lonDeg + 180) / 360) * n)));
  const mercN = (1 - Math.log(Math.tan(Math.PI / 4 + (latDeg * Math.PI / 180) / 2)) / Math.PI) / 2;
  const y = Math.min(n - 1, Math.max(0, Math.floor(mercN * n)));
  return new TileKey(rz, x, y);
}

/**
 * Lowest FULLY-COVERING mercator draping reference for a geographic terrain
 * block. {@link mercatorDrapingKey} pins the single mercator tile containing
 * the block CENTRE, which only matches the block when one mercator tile
 * covers it; vertices outside clamp to the texture edge and the edge texel
 * row smears across the overshoot (2026-10-30 stripe case: periodic
 * texel-width vertical bars at mid/low altitude — mercator v is non-linear
 * in latitude, so a linear-latitude geographic row straddles 1+ mercator
 * rows at its own level; measured 58-88% of blocks, up to ~0.28 row of
 * overshoot).
 *
 * Coverage-first semantics (CesiumJS draping): starting from the query level
 * `max(z, ROOT_LEVEL)` the block's lon/lat rectangle is tested in mercator
 * tile units, keeping the FINEST level whose single tile contains it. The
 * fit test is monotone in level — a block crossing a tile boundary at level
 * L crosses a (scaled) boundary at every finer level — so the first miss
 * ends the scan. Blocks covered at their own level keep it (zero resolution
 * loss); straddlers bind the lowest covering ancestor instead (0-3 levels
 * coarser around the Hubei set: slightly blurrier, never striped).
 *
 * EPS guards the float residue of the `(west+180)` round-trip — a true
 * boundary lands within ~1e-9 tile units while a real straddle misses by
 * ≥ 0.5 tile. A block wider than a root tile (z0/z1 far-view fallbacks,
 * ≥ 90° lon span) has NO covering tile: falls back to the documented
 * centre-tile clamp behaviour of {@link mercatorDrapingKey}.
 *
 * 第九案 (2026-10-31 神农架淡绿色块/条纹): the scan walks DOWN from the
 * block's own level and returns the FIRST fit — the nearest covering
 * ancestor by construction (fit is monotone: a tile boundary at level L
 * still exists at every finer level, so fits(L) ⊆ fits(L+1)). The drop
 * depth of a straddler is grid law, not scan order: a block crossing
 * mercator row boundary index b at its own level keeps straddling while
 * b/2^k stays integral, so drop = ν₂(b)+1 (b=840=2³·105 → 4 levels, the
 * probe's z7 row-band; b=209 → 1 level). 57% of mid-latitude blocks
 * straddle at their own level (measured 585-block scan, ≤1-row crossings
 * only), so ~12% land ≥3 levels coarse — the row-wide pale patches.
 * Closing that needs per-row sub-primitive splitting (each half then
 * covers at its OWN level; `drapingStraddleRef.spec.ts` 第九案闸门 pins
 * the ≤1-crossing precondition) — deliberately NOT relaxable here: any
 * cross-row acceptance re-clamps up to half a block onto the texture
 * edge (the eighth case's stripe bug at equal magnitude).
 */
export function mercatorDrapingRef(
  z: number,
  west: number,
  east: number,
  south: number,
  north: number
): TileKey {
  const EPS = 1e-6;
  const uMin = (west + 180) / 360;
  const uMax = (east + 180) / 360;
  const rad = Math.PI / 180;
  const vTop = (1 - Math.log(Math.tan(Math.PI / 4 + (north * rad) / 2)) / Math.PI) / 2;
  const vBot = (1 - Math.log(Math.tan(Math.PI / 4 + (south * rad) / 2)) / Math.PI) / 2;
  const fitsAt = (L: number): boolean => {
    const n = 2 ** L;
    return Math.floor(uMin * n + EPS) === Math.floor(uMax * n - EPS) &&
           Math.floor(vTop * n + EPS) === Math.floor(vBot * n - EPS);
  };
  if (!fitsAt(ImageryLayer.ROOT_LEVEL)) {
    return mercatorDrapingKey(z, (west + east) / 2, (south + north) / 2);
  }
  const rz = Math.max(z, ImageryLayer.ROOT_LEVEL);
  // Nearest-covering scan: own level downward, first fit wins (monotone —
  // identical result to the old root-upward last-fit, one probe block 64/64).
  for (let L = rz; L > ImageryLayer.ROOT_LEVEL; L--) {
    if (fitsAt(L)) {
      const n = 2 ** L;
      return new TileKey(
        L,
        Math.min(n - 1, Math.max(0, Math.floor(uMin * n + EPS))),
        Math.min(n - 1, Math.max(0, Math.floor(vTop * n + EPS)))
      );
    }
  }
  const n = 2 ** ImageryLayer.ROOT_LEVEL;
  return new TileKey(
    ImageryLayer.ROOT_LEVEL,
    Math.min(n - 1, Math.max(0, Math.floor(uMin * n + EPS))),
    Math.min(n - 1, Math.max(0, Math.floor(vTop * n + EPS)))
  );
}

/**
 * 第十案拆段子段描述：geographic 块跨 mercator 行界时沿该行界切成南/北
 * 两个纬度子矩形，每段各自解析 draping 参考瓦片（{@link mercatorDrapingRef}）
 * 并生成独立 sub-primitive（条目 key `${z}/${x}/${y}#${id}`）。
 */
export interface TerrainDrapingSegment {
  /** 段号：'n' = 行界以北，'s' = 行界以南。 */
  id: 'n' | 's';
  /** 段纬度下界（度）。 */
  south: number;
  /** 段纬度上界（度）。 */
  north: number;
  /** 行界纬度：三角形重心纬度 ≥ splitLat 归北段（几何拆分判据）。 */
  splitLat: number;
}

/**
 * 拆段的最少真顶点数（裙边副本除外）。GDAL 对平坦区（河面/平原）会把
 * 瓦片坍缩到 4~6 个角点，这类瓦片的三角形跨全瓦片——按段矩形 refMerc
 * 归一 UV 时远角 UV 越界被钳到 0/1，影像拖影成大暗楔（18 页河弯撕裂
 * 实证：4/6 顶点瓦片恰跨行界 → 拆段后河面出现 4-5 个暗色大三角）。
 * 整块路径 refMerc 覆盖全瓦片，渲染正确；阈值 8 只排除坍缩瓦片。
 */
export const MIN_SPLIT_MESH_VERTICES = 8;

/**
 * 拆段闸门（18 页河弯撕裂根因修复的纯函数化）：真顶点数（`skirtVertexStart`
 * 之前的顶点，裙边副本除外）≥ {@link MIN_SPLIT_MESH_VERTICES} 才允许按行
 * 拆段。`skirtVertexStart` 缺省（无裙边 mesh）时回退到总顶点数。
 */
export function shouldSplitTerrainSegments(mesh: {
  skirtVertexStart?: number;
  positions: Float32Array;
}): boolean {
  return (mesh.skirtVertexStart ?? mesh.positions.length / 3) >= MIN_SPLIT_MESH_VERTICES;
}

/**
 * 不拆段时的单元素迭代表（避免热路径每帧分配空数组字面量）。
 */
const NO_SEGMENT: readonly (TerrainDrapingSegment | null)[] = [null];

/** mercator v（0=北极，1=南极）——与 mercatorDrapingRef 同式。 */
function mercatorVOf(latDeg: number): number {
  return (1 - Math.log(Math.tan(Math.PI / 4 + (latDeg * Math.PI / 180) / 2)) / Math.PI) / 2;
}

/**
 * 多纹理披覆 UV 的 [0,1] 钳制 + 非有限值守卫：±∞ → 最近端 0 / 1；NaN 无方向 → 落到
 * 矩形中心 0.5。普通的 `if (v < 0) … else if (v > 1) …` 对 NaN 两边都不成立、原样放进
 * 顶点缓冲，片元插值出一串 NaN → textureSampleGrad 坐标 NaN → 多数 GPU 返回 0 → 整个
 * 三角形采黑（2026-11-29 一次性黑带现象的候选来源，与 guardTerrainPositions 配套）。
 */
function clampUnitUv(v: number): number {
  if (v !== v) return 0.5;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** 非有限位置守卫的结果：可直接用于几何构建的位置数组 + 无效顶点掩码（null = 全部有效）。 */
interface GuardedPositions {
  positions: Float32Array;
  /** 1 = 缝合位置与原网格位置都非有限（所在三角形须跳过）；null = 全部有效。 */
  invalid: Uint8Array | null;
}

/** 已报过「非有限位置」警告的地形块（console.warn 合并同类项，不逐帧刷）；超限整体清空。 */
const NONFINITE_POSITION_WARNED = new Set<string>();

/**
 * 非有限位置守卫（2026-11-29）：地形几何取 `tile.stitchedPositions ?? mesh.positions`。
 * 缝合瞬态（邻域半加载）可能给出 NaN 顶点：位置 NaN → 经纬度 NaN → UV NaN → 稀疏瓦片
 * 仅有的两个大三角形整块采黑。处理：
 *  - 缝合位置非有限 → 用 mesh.positions 同下标的原位置（缝合本身只是亚米级几何修正）；
 *  - 原位置也非有限 → 该顶点无效，所在三角形由 dropInvalidTriangles 跳过，
 *    console.warn 每块地形只报一次（合并同类项）。
 * 全部有限时原数组直接返回（不拷贝，常规路径零开销）。
 */
function guardTerrainPositions(tile: TerrainRenderTile, mesh: TerrainMeshData): GuardedPositions {
  const effective = tile.stitchedPositions ?? mesh.positions;
  const raw = mesh.positions;
  let firstBad = -1;
  for (let i = 0; i < effective.length; i++) {
    if (!Number.isFinite(effective[i])) { firstBad = i; break; }
  }
  if (firstBad === -1) return { positions: effective, invalid: null };
  const positions = Float32Array.from(effective);
  const vertexCount = positions.length / 3;
  const invalid = new Uint8Array(vertexCount);
  let invalidCount = 0;
  const finiteAt = (array: Float32Array, o: number): boolean =>
    o + 2 < array.length && Number.isFinite(array[o]) && Number.isFinite(array[o + 1]) && Number.isFinite(array[o + 2]);
  for (let v = 0; v < vertexCount; v++) {
    const o = v * 3;
    if (finiteAt(positions, o)) continue;
    if (finiteAt(raw, o)) {
      positions[o] = raw[o];
      positions[o + 1] = raw[o + 1];
      positions[o + 2] = raw[o + 2];
    } else {
      invalid[v] = 1;
      invalidCount++;
    }
  }
  if (invalidCount > 0) {
    const key = `terrain:${tile.z}/${tile.x}/${tile.y}`;
    if (!NONFINITE_POSITION_WARNED.has(key)) {
      NONFINITE_POSITION_WARNED.add(key);
      if (NONFINITE_POSITION_WARNED.size > 256) NONFINITE_POSITION_WARNED.clear();
      console.warn(`Globe: terrain tile ${tile.z}/${tile.x}/${tile.y}: ${invalidCount} vertex/vertices have non-finite positions (mesh and stitch); their triangles are skipped`);
    }
  }
  return { positions, invalid: invalidCount > 0 ? invalid : null };
}

// 无效三角形过滤已并入 terrainCoverageClip.clipTerrainMeshForCoverage（两处几何构建
// 都先过它：丢无效三角形 → 按覆盖表裁剪）。
/**
 * 面积加权面法线累积（两处地形几何构建共用的 Pass 1）：遍历全部三角形，把面法线
 * （跨积，模长 = 2×三角形面积）累加到三个顶点的法线槽；调用方最后归一化，零长度和
 * （= 全部相邻三角形都被跳过的顶点，如裙边副本）由调用方（Globe.ts 两处几何构建）
 * 的「零长度 → 径向」回退兜底。
 *
 * **跳过裙边三角形**：含裙边副本顶点（index ≥ skirtStart）的三角形整面跳过。裙边是
 * 防露缝的竖直墙（深 max(400, hMax−hMin)，山地 z12 ≈ 1000 m，面积是地表三角形的十几倍），
 * 参与累积会把边缘一排顶点的法线拉成水平（相对径向倾角中位 79–84°，只按地表算 18–24°），
 * 地表光照（92b89e7）下每条 z12 瓦片边界一条亮度只有正常 29% 的暗带（14 页 7777 实证；
 * LERC / Terrarium 规则网格无裙边不受影响）。裙边三角形照常绘制（索引不动），只是不
 * 参与法线。skirtStart 为 undefined / 非有限（无裙边网格）→ 不跳过，与逐三角形累加逐位一致。
 */
export function accumulateSurfaceNormals(
  positions: ArrayLike<number>,
  indices: ArrayLike<number>,
  skirtStart: number | undefined,
  normals: Float32Array
): void {
  // undefined / NaN / ±∞ → 不跳过（`index >= Infinity` 恒假等效不跳过）。
  const limit = skirtStart !== undefined && Number.isFinite(skirtStart)
    ? skirtStart
    : Number.POSITIVE_INFINITY;
  for (let i = 0; i < indices.length; i += 3) {
    const ia = indices[i];
    const ib = indices[i + 1];
    const ic = indices[i + 2];
    if (ia >= limit || ib >= limit || ic >= limit) continue; // 含裙边顶点 → 整面跳过
    const a = ia * 3;
    const b = ib * 3;
    const c = ic * 3;
    const e0x = positions[b]     - positions[a];
    const e0y = positions[b + 1] - positions[a + 1];
    const e0z = positions[b + 2] - positions[a + 2];
    const e1x = positions[c]     - positions[a];
    const e1y = positions[c + 1] - positions[a + 1];
    const e1z = positions[c + 2] - positions[a + 2];
    const nx = e0y * e1z - e0z * e1y;
    const ny = e0z * e1x - e0x * e1z;
    const nz = e0x * e1y - e0y * e1x;
    normals[a] += nx; normals[a + 1] += ny; normals[a + 2] += nz;
    normals[b] += nx; normals[b + 1] += ny; normals[b + 2] += nz;
    normals[c] += nx; normals[c + 1] += ny; normals[c + 2] += nz;
  }
}

/**
 * 第十案（按行拆段根治淡绿色降级块）：geographic 块在自己层级跨过的
 * mercator 行界数 >0 且 ≤1 时（第九案闸门 6：|lat|≤60° 全层级成立），返回
 * 南/北两段——每段在自己层级被单张 mercator 瓦片完整覆盖，draping 参考
 * 回到自身层级，ν₂ 深降级（drop = ν₂(b)+1）消除。跨 ≥2 行界（极带纬向
 * 拉伸域，现覆盖范围外）或未跨界的块返回空表 = 单块原路径（防御性回退，
 * 行为与第十案之前逐字节一致）。
 *
 * 行界经纬由 v=(rTop+1)/2^z 反解：lat = 2·atan(exp(π(1−2v)))·180/π − 90。
 */
export function terrainDrapingSegments(
  z: number,
  x: number,
  y: number
): TerrainDrapingSegment[] {
  const r = geographicTileBounds(z, x, y);
  const n = 2 ** z;
  const EPS = 1e-9;
  const rTop = Math.floor(mercatorVOf(r.north) * n + EPS);
  const rBot = Math.floor(mercatorVOf(r.south) * n - EPS);
  if (rBot - rTop !== 1) return []; // 未跨界（含跨 ≥2 行的极带防御回退）
  const vBoundary = (rTop + 1) / n;
  const boundaryLat =
    2 * Math.atan(Math.exp(Math.PI * (1 - 2 * vBoundary))) * (180 / Math.PI) - 90;
  // 浮点边界防御：行界必须严格落在块内才有拆分意义。
  if (!(boundaryLat > r.south && boundaryLat < r.north)) return [];
  return [
    { id: 'n', south: boundaryLat, north: r.north, splitLat: boundaryLat },
    { id: 's', south: r.south, north: boundaryLat, splitLat: boundaryLat },
  ];
}

// ── 多纹理披覆：层级 / 子瓦片 / 请求目标（纯函数，可单测）─────────────────────

/**
 * 绑定层级相对地形层级的上限：+2 级 = 4×4 = 16 张子瓦片 = WebGPU 片元阶段采样
 * 纹理默认上限（组 1 一张 + 组 2 十五张），不申请额外设备限制。
 */
export const MAX_DRAPE_LEVEL_DELTA = 2;

/** 层级滞回：新层级须连续这么多帧成立才切换（防相机慢移时整块清晰度来回跳）。 */
export const DRAPE_LEVEL_HYSTERESIS_FRAMES = 2;

/** Globe.terrainDrapingScreenSpaceError 的缺省值（像素/纹素）。 */
export const DEFAULT_TERRAIN_DRAPE_SSE = 0.5;

/**
 * 地形瓦片的影像绑定层级：`L = clamp(L_sse, z, z + MAX_DRAPE_LEVEL_DELTA)`。
 *
 * **大白话**：影像层按"一个纹素占几个像素"自己选层，在瓦片中心算出它想贴到多细
 * （L_sse）；但每块地形最多只能叠 16 张（+2 级），也不能比地形自己还粗（< z 就没
 * 有子瓦片能盖住整块），所以夹一下。远场 L_sse 自然落回 ≤ z（只贴 1 张），近场
 * 自动 +1 / +2。
 */
export function drapeLevel(sseLevel: number, terrainLevel: number): number {
  if (!Number.isFinite(sseLevel)) return terrainLevel;
  return Math.min(Math.max(sseLevel, terrainLevel), terrainLevel + MAX_DRAPE_LEVEL_DELTA);
}

/** 层级滞回跟踪状态（每条目一份，随 drape 记录存活）。 */
export interface DrapeLevelTracker {
  /** 当前生效层级。 */
  level: number;
  /** 候选层级（与当前不同、正在数帧）。 */
  candidate: number;
  /** 候选已连续成立的帧数。 */
  candidateFrames: number;
}

/**
 * 推进一步层级滞回：目标层级与当前相同 → 清候选；不同 → 候选连续
 * {@link DRAPE_LEVEL_HYSTERESIS_FRAMES} 帧成立才切换（中途变了重新数）。
 * 原地更新 `tracker`，返回生效层级。
 */
export function trackDrapeLevel(tracker: DrapeLevelTracker, target: number): number {
  if (target === tracker.level) {
    tracker.candidate = target;
    tracker.candidateFrames = 0;
    return tracker.level;
  }
  if (target !== tracker.candidate) {
    tracker.candidate = target;
    tracker.candidateFrames = 1;
    return tracker.level;
  }
  tracker.candidateFrames++;
  if (tracker.candidateFrames >= DRAPE_LEVEL_HYSTERESIS_FRAMES) {
    tracker.level = target;
    tracker.candidateFrames = 0;
  }
  return tracker.level;
}

/** 绑定层级下的子瓦片网格（见 {@link drapeSubTiles}）。 */
export interface DrapeGrid {
  /** 实际枚举层级（> 16 张时降过级）。 */
  level: number;
  /** 子瓦片（行主序：y 从北到南、x 从西到东）。 */
  tiles: TileKey[];
  /** 列数 / 行数。 */
  nx: number;
  ny: number;
  /** 整数基点（最西北子瓦片的 x / y）：rect 与槽位 origin 都相对它。 */
  baseX: number;
  baseY: number;
  /** 地形矩形在 L 级「瓦片单位」下相对 base 的 (u0, v0, u1, v1)。 */
  rect: { u0: number; v0: number; u1: number; v1: number };
}

/** mercator 瓦片的经纬度矩形（度）。 */
export interface DrapeGeoRect { west: number; east: number; south: number; north: number }

/**
 * 枚举 `level` 级下与经纬度矩形相交的全部 mercator 瓦片（列 floor(u_w·n+ε)…
 * floor(u_e·n−ε)，行同理——ε 只吃掉经度往返的浮点残差，真跨界差 ≥ 0.5 瓦片）；
 * 张数 > DRAPE_SLOT_COUNT（16）则降一级重枚举。webmercator 地形 1:1 对齐时恰为
 * 1 / 4 / 16 张（z+0 / z+1 / z+2）；geographic 地形（第二步）按矩形实交枚举。
 */
export function drapeSubTiles(rect: DrapeGeoRect, level: number): DrapeGrid {
  const EPS = 1e-6;
  const uMin = (rect.west + 180) / 360;
  const uMax = (rect.east + 180) / 360;
  const vTop = mercatorVOf(rect.north);
  const vBot = mercatorVOf(rect.south);
  let L = Math.max(0, Math.floor(level));
  for (;;) {
    const n = 2 ** L;
    const baseX = Math.min(n - 1, Math.max(0, Math.floor(uMin * n + EPS)));
    const baseY = Math.min(n - 1, Math.max(0, Math.floor(vTop * n + EPS)));
    const nx = Math.min(n - baseX, Math.max(1, Math.floor(uMax * n - EPS) - baseX + 1));
    const ny = Math.min(n - baseY, Math.max(1, Math.floor(vBot * n - EPS) - baseY + 1));
    if (nx * ny <= DRAPE_SLOT_COUNT || L <= 0) {
      const tiles: TileKey[] = [];
      for (let y = baseY; y < baseY + ny; y++) {
        for (let x = baseX; x < baseX + nx; x++) tiles.push(new TileKey(L, x, y));
      }
      return {
        level: L,
        tiles,
        nx,
        ny,
        baseX,
        baseY,
        rect: {
          u0: uMin * n - baseX,
          v0: vTop * n - baseY,
          u1: uMax * n - baseX,
          v1: vBot * n - baseY,
        },
      };
    }
    L--;
  }
}

/**
 * 渐进请求目标（"父块未驻留不请求子块"）：从子瓦片沿父链上溯到**最高的非驻留
 * 祖先**——它的父块已驻留（或已是影像树根）。请求它而非子瓦片本身：16 个子块
 * 各自到达前槽位显示祖先，而先取一张父块就能让全部 16 个槽同时清晰一级。
 * 子瓦片自己已驻留 → null（不用请求）。
 */
export function drapeRequestTarget(
  subTile: TileKey,
  cache: { has(key: string): boolean },
): TileKey | null {
  if (cache.has(subTile.key)) return null;
  let target = subTile;
  while (target.level > ImageryLayer.ROOT_LEVEL) {
    const parent = target.parent();
    if (parent === null || cache.has(parent.key)) break;
    target = parent;
  }
  return target;
}

/** 无地形时交给 ImageryLayer.ensureTiles 的空清单（避免每次分配）。 */
const EMPTY_DRAPE_REQUESTS: ReadonlyArray<{ tile: TileKey; priority: number }> = [];

/**
 * 两组槽位是否绑着**同一批纹理对象**（逐槽身份比较，不看 key）：缓存对同一 key
 * 重传（put 替换）后 key / 祖先层数不变但纹理对象变了，必须判「不同」→ rebind。
 * 兜底槽绑的是同一个 Globe 自有 1×1 对象，天然相等。
 */
export function drapeSlotsMatch(
  prior: ReadonlyArray<{ texture: GPUTexture }> | undefined,
  next: ReadonlyArray<{ texture: GPUTexture }>,
): boolean {
  if (prior === undefined || prior.length !== next.length) return false;
  for (let i = 0; i < next.length; i++) {
    if (prior[i].texture !== next[i].texture) return false;
  }
  return true;
}

/**
 * Per-tile reconciliation policy for the imagery primitive sync
 * (`Globe._syncTilePrimitives`) when `resolveTexture(tile)` returns null.
 *
 * 2026-10-30 渲染集无空窗不变量 (no-void-window invariant): the retired
 * "delete the stale primitive on null" rule left the region with NO surface
 * for one or more frames — quadtree mode has no base sphere, so this read
 * as whole space-colour voids during zoom generations (CDP: [0,0,13] strip,
 * 2-12 s). Instead:
 * - 'keep-stale' — a stale entry exists: keep it bound. Its texture is
 *   protected from eviction by renderProtectionKeys (selected ∪ ancestor
 *   chain; 0 evictions measured), and the truly-evicted extreme is
 *   backstopped by the RETIRE_GRACE_FRAMES retired queue until the next
 *   generation replaces the entry.
 * - 'create-fallback' — no stale entry: build a 1×1 earth-colour
 *   placeholder (full [0,1] UV, ancestorLevels 0) so every selected region
 *   draws SOME surface every frame.
 * A non-null resolution always proceeds to the normal bind-or-rebuild path.
 */
export function tilePrimitiveAction(
  resolved: boolean,
  hasStale: boolean
): 'keep-stale' | 'create-fallback' | 'bind-or-rebuild' {
  if (!resolved) return hasStale ? 'keep-stale' : 'create-fallback';
  return 'bind-or-rebuild';
}

/**
 * Whether a keep-stale primitive may KEEP drawing its bound texture.
 *
 * 2026-10-30 "Destroyed texture [Imagery.Tile.*] used in a submit" fix: a
 * retained stale primitive draws a texture the render-set protection no
 * longer guarantees (its tile resolved null ⇒ nothing in the selected∪chain
 * set vouches for that exact cache slot any more). The binding stays legal
 * ONLY while the cache still holds the bound texture for its recorded key:
 * - key evicted (LRU) or replaced (put() re-upload — replacement ignores
 *   pins) ⇒ the OLD texture is queued for deferred destruction and will be
 *   `destroy()`ed within DEFERRED_DESTROY_FRAMES ⇒ drawing it past that
 *   point is an engine-level uncaptured error. Retire the entry instead.
 * - `pinKey === undefined` ⇒ the entry binds a Globe-owned fallback texture
 *   (1×1 placeholder / ice), which lives as long as the Globe — always keep.
 * - no cache to ask (imagery layer gone while a stale terrain entry
 *   lingers) ⇒ cannot vouch ⇒ retire (fail-closed; a 1-2 frame hole is
 *   strictly better than a failed submit that blanks the WHOLE frame).
 */
export function staleTextureLive(
  pinKey: string | undefined,
  boundTexture: GPUTexture,
  cache: { get(key: string): GPUTexture | null } | null
): boolean {
  if (pinKey === undefined) return true;
  if (cache === null) return false;
  return cache.get(pinKey) === boundTexture;
}

/**
 * 多纹理条目的 keep-stale 保活判据（2026-11-28）：**全部槽位**的纹理仍存活
 * （各槽按 {@link staleTextureLive} 的同一裁决：兜底槽恒活、有 key 而缓存不可达
 * → fail-closed、缓存槽被逐出 / 替换 → 假）。任一槽位死了都不能再画——组 2 还
 * 引用着那张（排队销毁的）纹理。
 */
export function staleDrapeTextureLive(
  slots: ReadonlyArray<{ key?: string; texture: GPUTexture }>,
  cache: { get(key: string): GPUTexture | null } | null
): boolean {
  for (const slot of slots) {
    if (!staleTextureLive(slot.key, slot.texture, cache)) return false;
  }
  return true;
}

/** 条目的 keep-stale 保活判据：多纹理条目看全部槽位，单纹理条目看那一张。 */
function staleEntryTextureLive(
  entry: TilePrimitiveEntry,
  cache: { get(key: string): GPUTexture | null } | null
): boolean {
  return entry.drape !== undefined
    ? staleDrapeTextureLive(entry.drape.slots, cache)
    : staleTextureLive(entry.pinKey, entry.texture, cache);
}

/** 条目记录的全部 pin 键：多纹理条目 = 各槽位缓存 key（去兜底），单纹理 = pinKey。 */
function entryPinKeys(entry: TilePrimitiveEntry): string[] {
  if (entry.drape !== undefined) {
    const keys: string[] = [];
    for (const slot of entry.drape.slots) if (slot.key !== undefined) keys.push(slot.key);
    return keys;
  }
  return entry.pinKey !== undefined ? [entry.pinKey] : [];
}

/**
 * Cache key of the texture a resolved tile binds: the tile's own key at
 * `ancestorLevels === 0`, otherwise the ancestor key the fallback chain
 * walked to. Recorded on the entry at bind time so a later keep-stale
 * retention can pin exactly the cache slot whose texture it draws (see
 * {@link staleTextureLive}).
 */
export function resolvedTextureKey(tile: TileKey, ancestorLevels: number): string {
  let key = tile;
  for (let i = 0; i < ancestorLevels; i++) {
    const parent = key.parent();
    if (parent === null) break; // beyond the root: caller's liveness check retires safely
    key = parent;
  }
  return key.key;
}

/**
 * Terrain primitives allowed to contribute imagery-skip coverage: only
 * tiles whose draping texture is REAL — not the lazily-created 1×1
 * earth-colour fallback (matched by reference, plus a width ≤ 1 guard that
 * also catches any other 1-px placeholder).
 *
 * 2026-10-30 per-tile readiness (replaces the global drapingReady flag):
 * one fallback-draped mesh used to un-ready the ENTIRE planet, emptying the
 * skip set and restoring every flat tile for a frame or two until the next
 * mesh arrived — the measured 4↔73 skip-set oscillation. Excluding only the
 * fallback block keeps its own region backstopped by the imagery shell
 * while every real mesh keeps suppressing as before.
 *
 * 多纹理披覆条目（有 drape 记录）："任一槽位为真纹理即 ready"——槽 0 可能还是
 * 兜底而别的槽已到；语义只会比单纹理更宽（多抑制不会少抑制，不会开洞）。
 */
export function readyTerrainSkipKeys(
  terrainEntries: ReadonlyMap<string, TerrainReadyEntry>,
  fallbackTexture: GPUTexture | null
): Set<string> {
  const ready = new Set<string>();
  // 第十案：拆段条目 key 带 `#n`/`#s` 段后缀，而 computeImagerySkipKeys 的
  // 覆盖查询按整块 key（z/x/y）做 has() —— 聚合到剥掉 `#` 后缀的基 key，
  // 且该块的**全部段**都 ready 才贡献覆盖（任一段挂 fallback → 整块退回
  // 影像壳垫底，与逐瓦片就绪语义一致）。无后缀 key 行为不变（noVoidWindow
  // 闸门 ② 回归点）。
  const baseReady = new Map<string, boolean>();
  for (const [key, entry] of terrainEntries) {
    const drape = entry.drape;
    const isReady = drape !== undefined
      ? drape.slots.some((slot) => isRealDrapeTexture(slot.texture, fallbackTexture))
      : isRealDrapeTexture(entry.texture, fallbackTexture);
    const hash = key.indexOf('#');
    const base = hash === -1 ? key : key.slice(0, hash);
    const prev = baseReady.get(base);
    baseReady.set(base, prev === undefined ? isReady : prev && isReady);
  }
  for (const [base, ok] of baseReady) {
    if (ok) ready.add(base);
  }
  return ready;
}

/** 真实 draping 纹理：非空、不是 1×1 兜底（按引用 + 宽 ≤ 1 守卫一并排除其它 1 px 占位）。 */
function isRealDrapeTexture(texture: GPUTexture | null, fallbackTexture: GPUTexture | null): boolean {
  return texture !== null &&
    !(fallbackTexture !== null && texture === fallbackTexture) &&
    texture.width > 1;
}

/** readyTerrainSkipKeys 读的条目面：单纹理的 `texture`，或多纹理条目的槽位。 */
export interface TerrainReadyEntry {
  texture: GPUTexture | null;
  drape?: { slots: ReadonlyArray<{ texture: GPUTexture | null }> };
}

/**
 * Per-frame reconciliation policy for a TERRAIN primitive against the current
 * render set (`Globe._syncTerrainPrimitives`).
 *
 * 2026-10-30 no-void-window invariant, terrain half. The terrain mesh LRU can
 * drop a render tile at frame rate under cache pressure — measured: a
 * view-centre cluster rotated evict→refetch every ~3 frames because the
 * render set touched nearest-first, making the NEAREST tiles the LRU-oldest
 * and every mesh arrival evicted one of them. Destroying the primitive on the
 * first frame out of the render set then opened clear-colour voids: the flat
 * imagery shell sits hundreds of metres BELOW the elevated terrain and is
 * occluded by the surrounding relief, so it cannot backstop a terrain hole
 * (the imagery keep-stale rule from the same day does not reach here).
 * - 'keep' — in the render set: reset the flap counter.
 * - 'keep-stale' — briefly out: hold the last primitive. Its texture stays
 *   pin-protected and its region stays in the imagery skip set, so a 1-3
 *   frame residency flap renders no hole at all.
 * - 'retire' — out for longer than `graceFrames`: free GPU resources as
 *   before (a genuinely departed tile lingers at most a few frames).
 */
export function terrainPrimitiveAction(
  inKeep: boolean,
  staleFrames: number,
  graceFrames: number
): 'keep' | 'keep-stale' | 'retire' {
  if (inKeep) return 'keep';
  return staleFrames < graceFrames ? 'keep-stale' : 'retire';
}

/**
 * Per-frame rebuild decision for one TERRAIN primitive in
 * `Globe._syncTerrainPrimitives` (bound texture or stitch signature drift).
 *
 * 2026-11-04 no-void-window contract for rebuilds ("先建→换画→延迟拆"):
 * 'rebuild' means the CALLER first fully constructs the replacement
 * primitive (the old entry keeps drawing in `_terrainPrimitives` during
 * construction), then atomically swaps (`map.set(key, rebuilt)` — the new
 * entry draws from the same frame), and only then retires the old entry via
 * `_destroyTilePrimitive`, which parks its GPU buffers on the
 * `_retiredPrimitives` queue for RETIRE_GRACE_FRAMES. Therefore at every
 * instant exactly one drawable entry exists under the key — there is no
 * frame where the old primitive is already destroyed but the replacement is
 * not built yet.
 * - 'keep' — same texture AND same geometryKey: leave the entry untouched.
 * - 'create' — no entry yet: build and insert (nothing to retire).
 * - 'rebuild' — bound texture or geometryKey differs: build-then-swap above.
 * - 'rebind' — 多纹理披覆条目（传了 `drapeSigMatches`）几何不变、只是纹理槽位
 *   变了：顶点 UV 与所绑纹理无关，只换槽位 / 参数 UBO / 组 2，不重建图元。
 *   单纹理路径（不传 `drapeSigMatches`）UV 随纹理变，纹理变了仍须 rebuild。
 */
export function terrainRebuildPlan(
  hasEntry: boolean,
  textureMatches: boolean,
  geometryMatches: boolean,
  /**
   * 多纹理披覆路径专用：传入 = 该条目走 drape 路径，值为「槽位签名与当前解析
   * 一致」。缺省 undefined = 单纹理路径（geographic / 未接入地形管线）。
   */
  drapeSigMatches?: boolean,
): 'keep' | 'create' | 'rebuild' | 'rebind' {
  if (!hasEntry) return 'create';
  if (!geometryMatches) return 'rebuild';
  if (textureMatches && drapeSigMatches !== false) return 'keep';
  return drapeSigMatches === undefined ? 'rebuild' : 'rebind';
}

export function computeImagerySkipKeys(
  terrainKeys: ReadonlySet<string>,
  imageryKeys: Iterable<string>
): Set<string> {
  const skip = new Set<string>();
  if (terrainKeys.size === 0) return skip;
  const levels: number[] = [];
  for (const key of terrainKeys) {
    const slash = key.indexOf('/');
    if (slash <= 0) continue;
    const z = Number(key.slice(0, slash));
    if (Number.isFinite(z) && !levels.includes(z)) levels.push(z);
  }
  if (levels.length === 0) return skip;
  const SAMPLES = 8;
  for (const ikey of imageryKeys) {
    const m = ikey.match(/^(\d+)\/(\d+)\/(\d+)$/);
    if (m === null) continue;
    const iz = +m[1];
    const ix = +m[2];
    const iy = +m[3];
    const n = 2 ** iz;
    const west  = (ix / n) * 360 - 180;
    const east  = ((ix + 1) / n) * 360 - 180;
    const north = (Math.atan(Math.sinh(Math.PI * (1 - (2 * iy) / n))) * 180) / Math.PI;
    const south = (Math.atan(Math.sinh(Math.PI * (1 - (2 * (iy + 1)) / n))) * 180) / Math.PI;
    if (!Number.isFinite(north) || !Number.isFinite(south)) continue;
    let covered = true;
    scan:
    for (let sy = 0; sy < SAMPLES && covered; sy++) {
      const lat = south + ((sy + 0.5) / SAMPLES) * (north - south);
      for (let sx = 0; sx < SAMPLES; sx++) {
        const lon = west + ((sx + 0.5) / SAMPLES) * (east - west);
        let hit = false;
        for (const zl of levels) {
          const cols = 2 ** (zl + 1);
          const rows = 2 ** zl;
          const tx = Math.min(cols - 1, Math.max(0, Math.floor(((lon + 180) / 360) * cols)));
          const ty = Math.min(rows - 1, Math.max(0, Math.floor(((lat + 90) / 180) * rows)));
          if (terrainKeys.has(zl + '/' + tx + '/' + ty)) { hit = true; break; }
        }
        if (!hit) { covered = false; break scan; }
      }
    }
    if (covered) skip.add(ikey);
  }
  return skip;
}

function tileRTCOrigin(tile: TileKey): [number, number, number] {
  const rect = tile.rectangle();
  const lat = (rect.north + rect.south) / 2;
  const lon = (rect.west + rect.east) / 2;
  return unitEcefOfLatLon(lat, lon);
}

/** 真 WGS84 归一化 ECEF 上的地表点（纬度 / 经度为弧度；与 tileRTCOrigin 同式）。 */
function unitEcefOfLatLon(lat: number, lon: number): [number, number, number] {
  const ratio = WGS84_POLAR_RATIO;
  const e2 = 1 - ratio * ratio;
  const sinLat = Math.sin(lat);
  const n = 1 / Math.sqrt(1 - e2 * sinLat * sinLat);
  const cosLat = Math.cos(lat);
  return [
    n * cosLat * Math.cos(lon),
    n * cosLat * Math.sin(lon),
    n * (1 - e2) * sinLat,
  ];
}

/**
 * 相机到经纬度矩形中心（真 WGS84 归一化 ECEF）的距离——多纹理披覆子瓦片请求的
 * 排序优先级。对 webmercator 瓦片矩形即瓦片中心；对 geographic 块 / 段是各自矩形的
 * 中心（段用段中心，不再借用同号 mercator 瓦片——那在别处）。
 */
function rectCenterDistance(rect: DrapeGeoRect, camera: Camera): number {
  const c = unitEcefOfLatLon(
    ((rect.north + rect.south) / 2) * Math.PI / 180,
    ((rect.east + rect.west) / 2) * Math.PI / 180);
  const p = camera.position;
  return Math.hypot(c[0] - p.x, c[1] - p.y, c[2] - p.z);
}

/** WGS84 polar / equatorial ratio (matches EllipsoidGeometry normalisation). */
const WGS84_POLAR_RATIO = 6356752.3142 / 6378137.0;

/** Web Mercator domain edge: ±atan(sinh π) ≈ ±85.0511° (CesiumJS semantics). */
const MERCATOR_EDGE = Math.atan(Math.sinh(Math.PI));

/** Latitude × longitude subdivisions of one polar fill segment. */
const POLAR_FILL_STACKS = 8;
const POLAR_FILL_SLICES = 8;

/**
 * Skirt radius for the polar fill boundary row — a hair below the surface
 * (≈0.05% ≈ 3.2 km) so the row is depth-occluded by the bordering pole-row
 * tiles and only becomes visible through T-junction slivers it must fill.
 */
const POLAR_FILL_SKIRT_RADIUS = 0.9995;

/** Max cached tile geometries (CPU arrays only; ~4 KB each at 8×8). */
const TILE_GEOMETRY_CACHE_CAPACITY = 1024;

/**
 * Frames a retired tile primitive waits before its GPU resources are
 * destroyed (same policy as TileTextureCache.DEFERRED_DESTROY_FRAMES):
 * submits referencing its buffers must have completed — destroying earlier
 * invalidates the submit and the tile's region flashes black for a frame.
 */
const RETIRE_GRACE_FRAMES = 2;

/**
 * Frames a terrain primitive survives outside the render set before retiring
 * (see {@link terrainPrimitiveAction}). 6 covers the measured 3-frame
 * mesh-LRU evict→refetch rotation plus scheduling jitter, while a genuinely
 * departed tile lingers for only ~0.1 s. 拆段 / 整块模式切换时另一种模式的旧条目
 * 也走这条宽限（见 _syncTerrainPrimitives 的 keep 集）。导出供 spec 钉宽限帧数。
 */
export const TERRAIN_STALE_GRACE_FRAMES = 6;

export default Globe;

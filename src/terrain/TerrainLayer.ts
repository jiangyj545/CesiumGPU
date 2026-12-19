import { Camera } from '../scene/Camera';
import { Cartesian3 } from '../math/Cartesian3';
import { validateSseScale } from '../core/AutoQuality';
import {
  type TerrainProvider,
  type TerrainMeshData,
  geographicTileBounds,
  webmercatorTileBounds,
  TERRAIN_FAILED_RETRY_MS,
  terrainFailedExpiry,
} from './TerrainProvider';

/**
 * TerrainLayer - Streams terrain meshes for one {@link TerrainProvider} and
 * exposes them to the renderer / height sampling (Wave2-A).
 *
 * Parallel to `ImageryLayer`:
 * per update (called once per frame by `Globe.update`)
 * 1. Quadtree selection from the scheme's root grid: geographic tiling has
 *    `2^(z+1)` columns / `2^z` rows (z0 = 2×1, TMS south-up — see
 *    `QuantizedMeshDecoder` notes); webmercator is the standard north-up XYZ
 *    grid. Tiles are refined while their screen-space error exceeds
 *    `maximumScreenSpaceError`, view-frustum + horizon culled.
 * 2. Bounded, distance-ordered `requestTileGeometry` fetches (deduped; the
 *    provider's own failure cache prevents re-requesting missing tiles).
 * 3. Ready meshes land in an LRU sized to the selection cap (default 1024 =
 *    2×DEFAULT_MAX_SELECTED_TILES). Tiles whose own mesh is missing render with the
 *    nearest loaded ancestor mesh (parent fallback); the z≤PINNED_COARSE_LEVEL
 *    ancestors of the selection are fetched proactively (coarse-shell round
 *    in `_launchRequests`) so the fallback chain is never empty.
 * 4. `onTileReady` fires once per arrived mesh so the globe can rebuild the
 *    corresponding primitive.
 *
 * {@link sampleHeight} reads the loaded meshes directly: the tile containing
 * the query point (finest level first) is interpolated with barycentric
 * coordinates over its triangles. Returns `0` when nothing is loaded.
 * {@link sampleRenderedHeight} interpolates the same way but only over the
 * tiles that are actually being rendered (highest surface wins), for clamping
 * geometry onto the surface the viewer sees.
 *
 * 高度修改器（{@link setHeightModifier}）：挂载后缓存里每块瓦片的顶点按
 * `(lon, lat, 原始高程) => 修改后高程` 重算——位置沿地心径向缩放到新高程
 * （经纬度不动），采样 / 缝合 / 渲染全部读修改后的几何。实现上缓存条目同时
 * 持有 provider 的原始网格（`sourceMesh`，其逆变换 `llh` 永不改动）与生效网格
 * （`mesh` + 高程覆盖层 `modifiedHeights`）；未挂修改器（缺省）时两者是同一个
 * 对象、覆盖层为 `null`，所有缓冲与查询走原路径，逐字节等于未接入修改器。
 */
export class TerrainLayer {
  /** The terrain source backing this layer. */
  readonly provider: TerrainProvider;

  private readonly _maximumScreenSpaceError: number;
  /**
   * 全局 SSE 缩放系数（自动画质用）：选层比较阈值 = `_maximumScreenSpaceError × _sseScale`。
   * 只放大比较阈值、不动 SSE 本身——系数为 1 时 `x × 1` 精确，缺省路径逐位不变；
   * > 1 选更粗。由 {@link import('../scene/Globe').Globe.sseScale} 下发（换地形层后每帧
   * 重下发），本层不自己决定何时变。
   */
  private _sseScale = 1;
  private readonly _maximumLevel: number;
  private readonly _rootLevel: number;
  private readonly _cacheCapacity: number;
  private readonly _maxConcurrentRequests: number;
  /** 每帧细分操作预算（选项 maxSelectedTiles，缺省 512；预算满后 sse>1
   *  块直选进选中集，选择集可超此值——keep-remaining 无空洞语义）。 */
  private readonly _maxSelectedTiles: number;
  private readonly _onTileReady: TerrainLayerOptions['onTileReady'];
  /** 渲染集变化日志容量（条），见 {@link _renderChanges}。 */
  private readonly _renderChangeCapacity: number;

  /** LRU mesh cache keyed by `"{z}/{x}/{y}"` (insertion order = recency). */
  private readonly _meshes = new Map<string, TerrainCacheEntry>();

  /**
   * Stitch results keyed by tile key, reused while the neighbour-set
   * signature is unchanged (see {@link _stitchRenderSet}).
   */
  private readonly _stitchCache = new Map<string, StitchCacheEntry>();

  /** Keys with a fetch in progress (dedup guard). */
  private readonly _inflight = new Set<string>();

  /**
   * 案十一（2026-11-01）：失败键 → 失败时间戳（ms），退避
   * {@link TERRAIN_FAILED_RETRY_MS} 后可重试。此前是永久 Set——瞬态失败
   * （并发限流/超时/连接中断）与真实无数据同等永久标死，`_failed` 随视角
   * 切换单调累积（实测 351→1062），selected 需要的粗层 own-or-ancestor
   * 全 miss → renderTiles 崩到 3 → 6 帧 grace 后地形壳消失（视角性地形
   * 消失根因）。curl 反证：被标死块服务端全 200。语义对齐 ImageryLayer
   * 的 `_failed: Map<key, 失败时间戳>` + FAILED_TILE_RETRY_MS。成功落地
   * 即清账（见 `_launchRequests` / `ensureRegion`）。
   *
   * 第十二案（2026-11-08）：存储值语义改为「过期时刻」，经
   * {@link terrainFailedExpiry} 写入（TTL × 0.75~1.25 抖动）——平退避下
   * 同刻失败的 key 群会在同一时刻齐发重试（实测每 5s 一波→再 429，自持
   * 风暴），抖动打散重试相位。读侧 `_isFailed` 同步改读过期时刻。
   */
  private readonly _failed = new Map<string, number>();

  /**
   * 分析用途的瓦片 pin 集合（{@link pinRegion} 登记）。LRU 驱逐会跳过
   * 这些键，保证淹没/水深分析期间采样网格不被视锥调度挤出缓存。
   */
  private readonly _pinnedTiles = new Set<string>();

  /** 分析预载（{@link ensureRegion}）在途的请求，按键去重并可等待。 */
  private readonly _analysisInflight = new Map<string, Promise<void>>();

  /** Selection result of the last update (sorted near → far). */
  private _selected: SelectedTerrainTile[] = [];

  /**
   * Render set derived from the selection: tiles with a usable mesh.
   */
  private _renderTiles: TerrainRenderTile[] = [];

  /**
   * 渲染集成员版本号：`_buildRenderSet` 发现成员键集合变化（LOD 切换、粗层
   * 回退块进出）时 +1，`destroy` 清空时也 +1；成员相同、只是缝合位置 /
   * ancestorLevels 变化不加。供「按被渲染面贴地」的采样方（见
   * {@link sampleRenderedHeight}）判断是否要重贴地——只看采样值不够：LOD
   * 换层后探针处的高程可能恰好落在同一分桶里。
   */
  private _renderSetVersion = 0;

  /**
   * 渲染集变化日志（按版本升序）：每次 `_renderSetVersion` 递增记一条——本次
   * 新增 + 移出的渲染瓦片的经纬度范围（清空时记全球）。供贴地方按范围判定
   * 「这次变化是否涉及我」（{@link renderChangesSince}）。只按版本号判定的话，
   * 渲染集任何一块瓦片进出（哪怕在地球另一头）都会让全部贴地实体重贴地——
   * 相机移动时同一条线 15 秒内被重建 24 次、每次屏幕位移都是 0 像素。
   * 超过 {@link RENDER_CHANGE_LOG_CAPACITY} 条移除最旧的。
   */
  private _renderChanges: RenderSetChange[] = [];

  /**
   * Render-set membership (same keys as `_renderTiles`), consulted by
   * `_putMesh`'s eviction scan. Root-cause fix for the stitch-signature
   * oscillation (2026-11-04): with `_cacheCapacity` equal to the render-set
   * size there is zero headroom, so EVERY mesh arrival evicted a rendered
   * tile (farthest-first touch makes the far-edge members the LRU-oldest) —
   * the tile flipped to ancestor fallback next frame, its neighbours'
   * stitch signatures flipped with it, and Globe rebuilt the affected
   * primitives at frame rate (measured: renderTiles flapping 28..64 per
   * frame while selection / mesh count / camera / in-flight count all stayed
   * constant). Exempting the current render set from eviction pins
   * membership, so the neighbourhood decision in `_resolveStitchNeighbour`
   * reads only stable state.
   */
  private readonly _renderKeys = new Set<string>();

  /**
   * Tiles with a mesh fetch in flight (or just landed): their meshes must not
   * be evicted either. Without this exemption a mesh that lands between two
   * frames is the ONLY non-member in the pool, so the next arrival's eviction
   * scan picks it — the tile never reaches the render set, gets re-requested,
   * lands again and is evicted again (self-sustaining evict→refetch loop).
   */
  private readonly _requestedKeys = new Set<string>();

  /**
   * Render-set membership hysteresis state (2026-11-04): the tiles that are
   * actually rendered, plus how long each has been missing from the candidate
   * set. Membership must hold for {@link RENDER_MEMBERSHIP_HYSTERESIS_FRAMES}
   * consecutive frames before a tile enters or leaves the render set, so a
   * one-frame flap (LRU eviction, a mesh landing one frame late, an SSE
   * borderline) can no longer swap the rendered set back and forth. State is
   * per tile, so one flapping tile never holds back its neighbours.
   */
  private readonly _membership = new Map<string, MembershipEntry>();

  /** Consecutive frames a candidate has been waiting to enter the render set. */
  private readonly _enterFrames = new Map<string, number>();

  /** CPU-side tile bounding volumes, keyed by tile key. */
  private readonly _volumes = new Map<string, TerrainTileVolume>();

  /** Frustum planes (a, b, c, d) × 6, normalised, refreshed per update. */
  private readonly _frustumPlanes = new Float32Array(24);

  /**
   * 高度修改器；`null`（缺省）= 不修改。非 `null` 时缓存条目的生效网格
   * `mesh` 是原始网格按修改后高程径向缩放的副本（见 {@link setHeightModifier}）；
   * 卸载后全部恢复为原始网格对象。
   */
  private _heightModifier: TerrainHeightModifier | null = null;

  /**
   * 上一帧渲染集各瓦片的缓存条目，与 {@link _renderTiles} 同序（{@link _buildRenderSet}
   * 末尾按当前成员解析一次）。{@link sampleRenderedHeight} 每次查询都要扫全部渲染
   * 瓦片，原先逐块拼 `"z/x/y"` 键再查 Map——600 块渲染瓦片下单次查询 68 μs，其中
   * 自用时几乎全是这一圈字符串拼接（2026-12-04 真机 profile：贴地折线一次重建
   * 16.1 万次查询 = 11 s）。渲染集成员在下一帧之前不会被逐出（`_renderKeys`
   * 豁免），直接持有条目等价于每块都命中 Map。
   */
  private readonly _renderEntries: TerrainCacheEntry[] = [];

  /**
   * 高度修改器刷新后待通知 Globe 的瓦片键（有序去重，先排先发）。一次刷新改动几百块
   * 时若同步全部通知，Globe 下一帧要一次性重建几百个地形图元（每块约 1 ms），
   * 单帧阻塞近秒；改为只同步通知最前面的 {@link MODIFIER_NOTIFY_SYNC_LIMIT} 块，
   * 其余排在这里，由之后每次 {@link update} 取 {@link MODIFIER_NOTIFY_PER_UPDATE}
   * 块（见 {@link _drainPendingNotify}）。未挂修改器时恒为空。
   */
  private readonly _pendingNotify = new Map<string, true>();

  private _destroyed = false;

  // ── 稳态快路径状态（2026-12-19，第三波 C T1）──────────────────────────────
  /**
   * 网格缓存代数（只增）：{@link _putMesh} 入库（含其触发的逐出）与高度修改器引起的
   * 几何变更（{@link refreshHeightModifier} 有瓦片变化时）+1。稳态快路径守卫字段——
   * 代数不变 ⇒ 缓存条目集合与几何都没动，选层 / 渲染集 / 缝合的输入逐位不变。
   */
  private _meshGen = 0;
  /** 失败表代数（只增）：`_failed` 任意写入 / 删除（含 {@link _isFailed} 惰性过期删除）+1。 */
  private _failedGen = 0;
  /** 上一次全量 update 末尾是否满足稳态可跳过条件（见 {@link _recordSteady}）。 */
  private _steadyReady = false;
  /**
   * 稳态下仍处于失败退避窗的候选瓦片的最早过期时刻（ms；Infinity = 无）。守卫到达该
   * 时刻即放行慢路径，保证 TTL 到期当帧与原路径同帧重试。
   */
  private _steadyFailedExpiry = Infinity;
  /** 上一次全量 update 的输入指纹（相机矩阵 / 位置 / 视场 / 视口 / 系数 / provider / 代际）。 */
  private readonly _fpMatrix = new Float32Array(16);
  private _fpValid = false;
  private _fpPosX = NaN;
  private _fpPosY = NaN;
  private _fpPosZ = NaN;
  private _fpFov = NaN;
  private _fpAspect = NaN;
  private _fpViewportHeight = -1;
  private _fpSseScale = NaN;
  private _fpProvider: TerrainProvider | null = null;
  private _fpProviderMaxLevel = NaN;
  private _fpProviderSamples = NaN;
  private _fpScheme = '';
  private _fpCoverageFn: ((z: number, x: number, y: number) => boolean) | null = null;
  private _fpMeshGen = -1;
  private _fpFailedGen = -1;
  /** 上一次缝合计算是否留下未决候选签名（缝合滞回计数需逐帧推进 → 不可跳过）。 */
  private _stitchPending = false;
  /**
   * 上一次渲染集构建里是否有候选瓦片尚未成为成员（进入侧滞回计数须逐帧推进 → 不可跳过）。
   * 不用 `_enterFrames.size`：那张表只在瓦片成为成员时删除，会残留早已不是候选的旧计数。
   */
  private _candidatePending = false;
  /** 选层优先队列 / 相机方向 scratch（P2：稳态外也不再每帧新建，见 {@link _selectTiles}）。 */
  private readonly _selectQueue = new SelectQueue();
  private readonly _camDir = new Cartesian3();

  constructor(options: TerrainLayerOptions) {
    this.provider                 = options.provider;
    this._maximumScreenSpaceError = options.maximumScreenSpaceError ?? DEFAULT_MAXIMUM_SSE;
    this._maximumLevel            = options.maximumLevel ?? this.provider.maximumLevel;
    this._rootLevel               = options.rootLevel ?? TerrainLayer.ROOT_LEVEL;
    this._cacheCapacity           = options.cacheCapacity ?? DEFAULT_CACHE_CAPACITY;
    // 层侧并发缺省抬到 max(10, provider 并发)：公网源 provider 并发 12 →
    // 层侧 12；provider 未暴露并发（旧桩 provider）→ 保持 10。
    this._maxConcurrentRequests   =
      options.maxConcurrentRequests ??
      Math.max(10, options.provider.requestLimits?.maxConcurrentRequests ?? 10);
    this._maxSelectedTiles        = options.maxSelectedTiles ?? DEFAULT_MAX_SELECTED_TILES;
    this._onTileReady             = options.onTileReady;
    this._renderChangeCapacity    = options.renderChangeLogCapacity ?? RENDER_CHANGE_LOG_CAPACITY;
  }

  /** Root level the quadtree selection starts from. */
  static readonly ROOT_LEVEL = 1;

  /**
   * 高度修改器刷新时**同步**通知 Globe 的瓦片数上限（缺省 16）：不超过它时行为与
   * 分帧机制引入前完全相同（全部当场通知）；超过时只有前这么多块当场通知，其余进
   * `_pendingNotify` 分帧。Globe 在下一帧为每块重建地形图元约 1–1.5 ms（65×65
   * 网格：交错顶点 + 法线 + UV + 4 个 GPU 缓冲），16 块 ≈ 20 ms。
   */
  static readonly MODIFIER_NOTIFY_SYNC_LIMIT = 16;

  /**
   * 之后每次 {@link update} 从 `_pendingNotify` 取出并通知的瓦片数上限（缺省 24）。
   * 真机（1600×900、约 770 块渲染瓦片）实测：48 块/帧时 Globe 每帧重建 50–70 ms、
   * 整帧 75–156 ms，连续十几帧首尾相接，页面对外表现为 340 ms 的连续忙；24 块/帧时
   * 每帧重建约 30 ms，帧间留出空隙。770 块的全量刷新约 32 帧（1 s 量级，期间帧率
   * 下降但可交互）内更新完。
   */
  static readonly MODIFIER_NOTIFY_PER_UPDATE = 24;

  /** 还在排队、等后续 update() 分帧通知 Globe 的瓦片数（诊断 / 测试用；未挂修改器恒为 0）。 */
  get pendingModifierNotifications(): number {
    return this._pendingNotify.size;
  }

  /** Aggregate counters for HUD/debug. */
  get stats(): TerrainLayerStats {
    return {
      selectedTiles:    this._selected.length,
      renderTiles:      this._renderTiles.length,
      cachedMeshes:     this._meshes.size,
      inFlightRequests: this._inflight.size,
      failedTiles:      this._failed.size,
    };
  }

  /** P2-5：已缓存网格数（按需渲染指纹——地形瓦片到达即变化）。 */
  get meshCount(): number {
    return this._meshes.size;
  }

  /**
   * 网格几何代际（只增）：缓存网格新增 / 替换 / 逐出、或高度修改器改变了几何时 +1。
   * 供 Globe 的地形同步快路径判断「网格输入是否可能与上一帧不同」（见 `_meshGen`）。
   */
  get meshGeneration(): number {
    return this._meshGen;
  }

  /** 全局 SSE 缩放系数（自动画质用）。只放大细分阈值：> 1 选更粗；1 = 构造期阈值（缺省）。 */
  get sseScale(): number { return this._sseScale; }

  /**
   * 设定全局 SSE 缩放系数（自动画质用）。只放大细分阈值：> 1 选更粗；1 = 构造期阈值
   * （缺省）。幂等——值不变不写：Globe 每帧重下发，绝大多数帧系数没变。
   * 下一次 {@link update} 重选即生效（选层每次调用无条件重算，不需要额外失效逻辑）。
   * @throws RangeError 非有限或 ≤ 0。
   */
  setSseScale(v: number): void {
    const s = validateSseScale(v); // 非有限或 ≤ 0 → RangeError
    if (s !== this._sseScale) this._sseScale = s;
  }

  /** Tiles selected for rendering by the last {@link update}. */
  get renderTiles(): readonly TerrainRenderTile[] {
    return this._renderTiles;
  }

  /** 渲染集成员版本号（见 `_renderSetVersion`）：成员集合每变化一次 +1。 */
  get renderSetVersion(): number {
    return this._renderSetVersion;
  }

  /**
   * 自版本 `sinceVersion` 之后每一次成员变化涉及到的瓦片范围（合并成一个数组）。
   * 返回 `null` = 日志已被淘汰、无法断定「没受影响」，调用方按「可能受影响」处理。
   * `sinceVersion` 等于当前版本 → 空数组。
   *
   * 每次版本递增都记一条，所以保留下来的最早一条若不紧接在 `sinceVersion` 之后，
   * 中间必有被淘汰的变化 → `null`。负数 / 非有限 / 大于当前版本（不是本层给过的
   * 版本号，例如地形层被换过）同样 `null`。
   */
  renderChangesSince(sinceVersion: number): TerrainTileBounds[] | null {
    if (!Number.isFinite(sinceVersion) || sinceVersion < 0 || sinceVersion > this._renderSetVersion) {
      return null;
    }
    const log = this._renderChanges;
    let start = 0;
    while (start < log.length && log[start].version <= sinceVersion) start++;
    if (start === log.length) {
      // 日志里没有 sinceVersion 之后的条目：sinceVersion 就是当前版本 → 没有变化；
      // 否则（日志为空而版本号已前进）说明条目已被淘汰，无法断定。
      return sinceVersion === this._renderSetVersion ? [] : null;
    }
    // 被淘汰的条目只可能是日志开头之前的历史：保留下来的最早一条必须紧接在
    // sinceVersion 之后（start > 0 时前面还有更早的条目，自然满足）。
    if (start === 0 && log[0].version > sinceVersion + 1) return null;
    const merged: TerrainTileBounds[] = [];
    for (let i = start; i < log.length; i++) {
      const bounds = log[i].bounds;
      for (let j = 0; j < bounds.length; j++) merged.push(bounds[j]);
    }
    return merged;
  }

  /** 记一条渲染集变化（调用方已递增 `_renderSetVersion`）；超过容量移除最旧的。 */
  private _recordRenderChange(bounds: TerrainTileBounds[]): void {
    this._renderChanges.push({ version: this._renderSetVersion, bounds });
    while (this._renderChanges.length > this._renderChangeCapacity) this._renderChanges.shift();
  }

  /**
   * One frame of work: reselect tiles, launch bounded mesh requests and
   * rebuild the render set (selected tiles with own-or-ancestor meshes).
   *
   * @param viewportHeight drawing-buffer height in pixels (SSE scaling);
   *   defaults to 1080 when the caller cannot supply it.
   */
  update(camera: Camera, viewportHeight: number = 1080): void {
    if (this._destroyed) return;
    // 先把上一批排队的修改器通知发掉（按上一帧的渲染集重算缝合并通知，Globe 在本帧
    // 同步里重建这批图元）；队列为空时是一次 Map.size 判断，不影响原路径。
    const hadPending = this._pendingNotify.size > 0;
    this._drainPendingNotify();
    // 排过修改器通知 = 本帧刚改过缝合位置并通知过 Globe：强制走一次全量路径（与原行为一致）。
    if (hadPending) this._steadyReady = false;
    if (this._canSkipUpdate(camera, viewportHeight)) return;
    this._selectTiles(camera, viewportHeight);
    this._launchRequests();
    this._buildRenderSet();
    this._recordSteady(camera, viewportHeight);
  }

  /**
   * 稳态快路径守卫（2026-12-19，第三波 C T1）：上一次全量 update 结束时记下的全部输入
   * 是否与本次逐位相同、且当时已处于「重算结果必然不变」的状态；成立时 {@link update}
   * 直接返回（跳过选层 / 发射 / 渲染集构建），`_selected` / `_renderTiles` / 缝合缓存
   * 原样沿用——几何输入逐位不变 ⇒ 输出逐位不变。任何一项不成立都退回原全量路径
   * （零行为回归）。
   *
   * 守卫字段清单（任一变化都不得跳过）：
   * - 相机：`viewProjectionMatrix` 16×f32、`position` xyz、`frustum.fov`、`frustum.aspectRatio`；
   * - 视口高、全局 SSE 系数（`sseScale`）；`maximumScreenSpaceError` / `maximumLevel` /
   *   `rootLevel` / `maxSelectedTiles` 构造期只读，不参与指纹；
   * - provider 引用、切片方案、`maximumLevel`、`tileSampleCount`（缺省按 TERRAIN_TILE_SIZE）、
   *   `isTileInCoverage` 函数引用；
   * - 缓存 / 失败表代际（`_meshGen` / `_failedGen`）、无在途请求、无待发修改器通知；
   * - 滞回静默：`_candidatePending` 为假（本帧每个候选都已是成员）、全部成员
   *   `missingFrames === 0`、缝合滞回无未决候选（`_stitchPending`）；
   * - 请求静默：全部选中瓦片自有网格已缓存、其全部 z≤PINNED_COARSE_LEVEL 祖先已缓存或
   *   处于失败退避窗内（后者按 `_steadyFailedExpiry` 在到期帧放行慢路径，与原路径同帧
   *   重试）；provider 未处于限流冷却（冷却期发射轮整体跳过，保守走慢路径不做 `_failed`
   *   惰性清理）；
   * - 覆盖剪枝随 provider 覆盖元数据异步就绪而变（无版本号）：逐块复核当前选中瓦片仍
   *   全部在覆盖内——覆盖区间按层级嵌套（见 LocalQuantizedMeshProvider 注释），任何会
   *   改变选择的剪枝必先剪到某个当前选中瓦片。
   */
  private _canSkipUpdate(camera: Camera, viewportHeight: number): boolean {
    if (!this._steadyReady || !this._fpValid) return false;
    if (this._meshGen !== this._fpMeshGen || this._failedGen !== this._fpFailedGen) return false;
    if (this._inflight.size !== 0 || this._pendingNotify.size !== 0) return false;
    if (this._sseScale !== this._fpSseScale) return false;
    if (viewportHeight !== this._fpViewportHeight) return false;
    const provider = this.provider;
    if (
      provider !== this._fpProvider ||
      provider.maximumLevel !== this._fpProviderMaxLevel ||
      provider.tilingScheme !== this._fpScheme ||
      (provider.tileSampleCount ?? TERRAIN_TILE_SIZE) !== this._fpProviderSamples ||
      (provider.isTileInCoverage ?? null) !== this._fpCoverageFn
    ) {
      return false;
    }
    const camPos = camera.position;
    if (camPos.x !== this._fpPosX || camPos.y !== this._fpPosY || camPos.z !== this._fpPosZ) return false;
    const frustum = camera.frustum;
    if (frustum.fov !== this._fpFov || frustum.aspectRatio !== this._fpAspect) return false;
    const matrix = camera.viewProjectionMatrix.values;
    for (let i = 0; i < 16; i++) {
      if (matrix[i] !== this._fpMatrix[i]) return false;
    }
    const coverage = provider.isTileInCoverage;
    if (coverage !== undefined) {
      for (let i = 0; i < this._selected.length; i++) {
        const t = this._selected[i];
        if (coverage.call(provider, t.z, t.x, t.y) === false) return false;
      }
    }
    if (this._steadyFailedExpiry !== Infinity && performance.now() >= this._steadyFailedExpiry) return false;
    return true;
  }

  /**
   * 全量 update 末尾：记录本次输入指纹，并计算「下一帧可跳过」的稳态结论
   * （见 {@link _canSkipUpdate}）。条件不满足时 `_steadyReady = false`（下一帧照常全量）。
   */
  private _recordSteady(camera: Camera, viewportHeight: number): void {
    const matrix = camera.viewProjectionMatrix.values;
    for (let i = 0; i < 16; i++) this._fpMatrix[i] = matrix[i];
    const camPos = camera.position;
    this._fpPosX = camPos.x;
    this._fpPosY = camPos.y;
    this._fpPosZ = camPos.z;
    this._fpFov = camera.frustum.fov;
    this._fpAspect = camera.frustum.aspectRatio;
    this._fpViewportHeight = viewportHeight;
    this._fpSseScale = this._sseScale;
    const provider = this.provider;
    this._fpProvider = provider;
    this._fpProviderMaxLevel = provider.maximumLevel;
    this._fpProviderSamples = provider.tileSampleCount ?? TERRAIN_TILE_SIZE;
    this._fpScheme = provider.tilingScheme;
    this._fpCoverageFn = provider.isTileInCoverage ?? null;
    this._fpValid = true;

    let steady = this._inflight.size === 0 &&
      this._pendingNotify.size === 0 &&
      !this._candidatePending &&
      !this._stitchPending &&
      provider.isRateLimited?.() !== true;
    if (steady) {
      for (const member of this._membership.values()) {
        if (member.missingFrames !== 0) {
          steady = false;
          break;
        }
      }
    }
    let failedExpiry = Infinity;
    if (steady) {
      // 选中瓦片须全部自有网格已缓存（否则细节轮要请求）；其 z≤PINNED_COARSE_LEVEL 祖先
      // 链须全部已缓存或处于失败退避窗内（否则粗层轮会请求 / 到期重试）。
      for (let i = 0; i < this._selected.length; i++) {
        const s = this._selected[i];
        if (!this._meshes.has(s.key)) {
          steady = false;
          break;
        }
        let z = s.z;
        let x = s.x;
        let y = s.y;
        while (z > 0) {
          z -= 1;
          x >>= 1;
          y >>= 1;
          if (z > PINNED_COARSE_LEVEL) continue;
          const key = `${z}/${x}/${y}`;
          if (this._meshes.has(key)) continue;
          if (!this._isFailed(key)) {
            steady = false;
            break;
          }
          const expiry = this._failed.get(key);
          if (expiry !== undefined && expiry < failedExpiry) failedExpiry = expiry;
        }
        if (!steady) break;
      }
    }
    this._fpMeshGen = this._meshGen;
    this._fpFailedGen = this._failedGen;
    this._steadyReady = steady;
    this._steadyFailedExpiry = failedExpiry;
  }

  /**
   * Cached mesh for a tile, or `null` (LRU recency refreshed on hit). 挂了高度
   * 修改器时返回的是套用修改器后的生效网格（原始网格的径向缩放副本）。
   */
  getMesh(z: number, x: number, y: number): TerrainMeshData | null {
    const entry = this._touch(`${z}/${x}/${y}`);
    return entry ? entry.mesh : null;
  }

  /**
   * Terrain elevation (metres) at a geodetic position, interpolated over the
   * finest loaded tile mesh covering the point. Returns `0` when no loaded
   * tile covers it (consumers treat that as "clamp to the base ellipsoid").
   *
   * `level` (optional) restricts the search to tiles at or below that level.
   * 挂了高度修改器时返回的是修改后几何上的高程（压平 / 开挖 / 夸张一并生效）。
   */
  sampleHeight(lon: number, lat: number, level?: number): number {
    if (this._destroyed) return 0;

    let best: TerrainCacheEntry | null = null;
    for (const entry of this._meshes.values()) {
      if (level !== undefined && entry.z > level) continue;
      if (lon < entry.bounds.west || lon > entry.bounds.east) continue;
      if (lat < entry.bounds.south || lat > entry.bounds.north) continue;
      if (best === null || entry.z > best.z) best = entry;
    }
    if (best === null) return 0;

    this._touch(best.key); // sampling keeps the tile resident
    return this._interpolateHeight(best, lon, lat);
  }

  /**
   * 被渲染面上的高程（米）：在上一帧的渲染集（{@link renderTiles}）里找范围
   * 覆盖该点的地形图元，取各自网格在该点插值高程的**最大值**。回退图元按
   * 祖先自己的坐标登记，`renderTileKey` 就是 LRU 缓存里那份网格的键。
   *
   * 为什么取最大：对在地形上方的相机，「粗面高于细面」处（山谷——粗网格把
   * 几公里宽的谷整个跨过去）粗面之下看不见细面，可见面就是最高的那张；
   * 山脊处细面高于粗面时最大值仍是细面。而 {@link sampleHeight} 取「缓存里
   * 最细的一级」——细瓦片没到时引擎把最近的祖先整块画出来，贴到细地形上的
   * 线 / 面就真的落在被画出来的面之下（14 页 60 km 斜视实测粗面高出
   * 80–315 m，深度偏置盖不住）。
   *
   * - 点在图元 bounds 内却落在网格三角形之外（`_sampleMeshHeight` 返回
   *   `null`）的图元不参与：未命中的 0 不是高程，不能把结果压低；
   * - 没有任何图元命中（渲染集为空：首帧 / 已清空 / 没跑过 update；或点在
   *   所有渲染图元范围之外）→ 退回 {@link sampleHeight}（缓存里最细的）；
   * - 不 `_touch`：采样不改变 LRU 顺序（与缝合 pass 一样只用 `Map.get`）。
   *
   * 遍历的是 `_renderEntries`（上一帧渲染集的条目，`_buildRenderSet` 解析一次），
   * 不在每次查询里逐块拼键查 Map——逐块的判定与命中顺序和直接 `Map.get` 完全一致。
   */
  sampleRenderedHeight(lon: number, lat: number): number {
    let best: number | null = null;
    const entries = this._renderEntries;
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i];
      if (lon < entry.bounds.west || lon > entry.bounds.east) continue;
      if (lat < entry.bounds.south || lat > entry.bounds.north) continue;
      const h = this._sampleMeshHeight(entry, lon, lat, null, SAMPLE_BARYCENTRIC_EPSILON);
      if (h === null) continue; // bounds 内、三角形外：未命中不是高程 0
      if (best === null || h > best) best = h;
    }
    return best === null ? this.sampleHeight(lon, lat) : best;
  }

  // ── 高度修改器（开挖 / 压平 / 地形夸张）────────────────────────────────────

  /** 当前高度修改器；`null` = 未挂（地形为 provider 原始网格）。 */
  get heightModifier(): TerrainHeightModifier | null {
    return this._heightModifier;
  }

  /**
   * 挂载 / 替换 / 卸载高度修改器。
   *
   * 修改器必须是 `(经度, 纬度, 原始高程)` 的**纯函数**：相邻瓦片对同一经纬度要给出
   * 同一高程，缝合与裙边才不开裂（裙边顶点随它的地表副本一起移动，裙深保持）。
   * 挂载后：
   * - 缓存里的全部瓦片立刻按新修改器重建（{@link refreshHeightModifier} 的全量形态，
   *   耗时 ∝ 缓存瓦片数 × 顶点数；只改局部时请改用带 bounds 的 refresh）；
   * - 之后到达的瓦片入库时直接套用；
   * - {@link sampleHeight} / {@link sampleRenderedHeight} / {@link getMesh} /
   *   渲染集的缝合位置全部是修改后的几何；法线由 Globe 按修改后的位置重算
   *   （几何变化的瓦片经 `onTileReady` 通知 Globe 重建图元）。
   *
   * 传 `null` 卸载：所有瓦片恢复为 provider 原始网格对象，采样回到原始高程，
   * 逐字节等于从未挂过。入参是非 `null` 的非函数抛 `TypeError`（挂载前校验，
   * 不动任何缓存）。与当前修改器是同一个引用时为无操作（纯函数 ⇒ 结果已一致）。
   */
  setHeightModifier(modifier: TerrainHeightModifier | null): number {
    if (modifier !== null && typeof modifier !== 'function') {
      throw new TypeError('TerrainLayer.setHeightModifier: modifier 必须是函数或 null');
    }
    if (modifier === this._heightModifier) return 0;
    this._heightModifier = modifier;
    return this.refreshHeightModifier();
  }

  /**
   * 按当前修改器重建已缓存瓦片的派生数据，返回本次几何发生变化的瓦片数（0 = 没有
   * 任何变化）。
   *
   * - 不传 `bounds`：重建缓存里的全部瓦片；传 `bounds`（度）只重建与之相交的
   *   瓦片——修改器只在其内部起了变化时用它（例如滑杆改某个压平区的目标高程：
   *   `refreshHeightModifier(collectModifierBounds(regions))`），未挂修改器时为无操作。
   *   相交判定按瓦片矩形闭区间（贴着 bounds 的瓦片也算）。
   * - 解码网格缓存保留：只在已有顶点上重算，不重新请求网络。
   * - 一块瓦片的新位置与当前几何逐元素相同时不重建、不通知——同一修改器重复
   *   调用零开销（幂等）；与原始网格相同则回到未修改态（丢弃副本）。
   * - 缝合缓存：被重建的瓦片、以及以它们为粗邻居的瓦片的缝合结果作废并**立即**
   *   重算（渲染集上的 `stitchedPositions` 同步更新），缝合位置发生变化的邻居
   *   同样经 `onTileReady` 通知 Globe。
   * - 通知分帧：变化瓦片不超过 {@link MODIFIER_NOTIFY_SYNC_LIMIT}（缺省 32）块时全部
   *   当场通知（行为与引入分帧前完全相同）；超过时只当场通知最前面的那么多块（细层级
   *   优先——相机近处多为细瓦片），其余按 {@link MODIFIER_NOTIFY_PER_UPDATE}（缺省
   *   48）块/次在后续每次 {@link update} 里通知——Globe 为每块重建图元约 1 ms，几百块
   *   一次性通知会让下一帧阻塞近秒。排队期间那些瓦片的 `getMesh` / 采样已是新几何，
   *   只是图元还画着旧几何（{@link pendingModifierNotifications} 为剩余块数）。
   * - 修改器返回非有限值（或算出非正缩放系数）的顶点保持原高程，每次调用最多
   *   `console.warn` 一条（给出瓦片与顶点计数），不让 NaN 进位置缓冲。
   *
   * bounds 含非有限数或 west > east / south > north（跨 180° 经线的 bounds 不支持）时
   * 抛错，抛错前不改任何缓存。
   */
  refreshHeightModifier(bounds?: TerrainTileBounds): number {
    if (this._destroyed) return 0;
    if (bounds !== undefined) validateRefreshBounds(bounds);

    const modifier = this._heightModifier;
    const changed = new Set<string>();
    let nonFinite = 0;
    let firstNonFiniteKey = '';
    for (const entry of this._meshes.values()) {
      if (bounds !== undefined && !tileBoundsIntersect(entry.bounds, bounds)) continue;
      const result = modifier === null
        ? { changed: this._restoreEntry(entry, true), nonFinite: 0 }
        : this._applyModifierToEntry(entry, modifier);
      if (result.nonFinite > 0) {
        nonFinite += result.nonFinite;
        if (firstNonFiniteKey === '') firstNonFiniteKey = entry.key;
      }
      if (result.changed) changed.add(entry.key);
    }
    if (nonFinite > 0) {
      console.warn(
        `TerrainLayer: 高度修改器对 ${nonFinite} 个顶点返回了非有限高程（或算出非正的缩放系数，` +
        `首次见于瓦片 ${firstNonFiniteKey}），这些顶点保持原始高程`
      );
    }
    if (changed.size === 0) return 0;
    // 几何变化：推网格代际（稳态守卫 / Globe 同步快路径据此失效）。
    this._meshGen++;

    const ordered = [...changed];
    const syncLimit = TerrainLayer.MODIFIER_NOTIFY_SYNC_LIMIT;
    if (ordered.length > syncLimit) {
      // 细层级在前；超出同步上限的排进分帧队列（有序去重：已在队列里的不重复排）。
      ordered.sort((a, b) => levelOfKey(b) - levelOfKey(a));
      for (let i = syncLimit; i < ordered.length; i++) this._pendingNotify.set(ordered[i], true);
      ordered.length = syncLimit;
    }
    this._commitStitchAndNotify(new Set(ordered));
    return changed.size;
  }

  /**
   * 把一批「几何已变」的瓦片落实到位：作废它们与以它们为粗邻居的瓦片的缝合缓存、
   * 立即重算缝合（渲染集上的 `stitchedPositions` 同步更新），再经 `onTileReady` 通知
   * Globe 重建——本批瓦片 + 缝合位置发生变化的邻居。{@link refreshHeightModifier} 的
   * 同步部分与 {@link _drainPendingNotify} 的每帧批次都走这里。
   */
  private _commitStitchAndNotify(keys: ReadonlySet<string>): void {
    // 缝合缓存作废：自身重建的瓦片 + 生效 / 候选签名里引用了它们的瓦片
    // （细瓦片的边缘贴在粗邻居表面上，粗邻居几何变了它的缝合结果就得重算）。
    for (const key of keys) this._stitchCache.delete(key);
    for (const [key, cached] of this._stitchCache) {
      if (
        signatureReferences(cached.signature, keys) ||
        (cached.pendingSignature !== null && signatureReferences(cached.pendingSignature, keys))
      ) {
        this._stitchCache.delete(key);
      }
    }

    // 立即重算缝合，使渲染集上的 stitchedPositions 与新几何同步（不等下一帧）。
    const renderTiles = this._renderTiles;
    const before: (Float32Array | null)[] = [];
    for (const tile of renderTiles) before.push(tile.stitchedPositions);
    this._stitchRenderSet(renderTiles);

    // 通知 Globe 重建：几何变化的瓦片 + 缝合位置变化的邻居。
    for (const key of keys) {
      const entry = this._meshes.get(key);
      if (entry === undefined) continue; // 排队期间被逐出：已不在缓存，无需重建
      this._onTileReady?.(entry.z, entry.x, entry.y, entry.mesh);
    }
    for (let i = 0; i < renderTiles.length; i++) {
      const tile = renderTiles[i];
      const key = renderTileKey(tile.z, tile.x, tile.y);
      if (keys.has(key)) continue;
      if (samePositions(tile.stitchedPositions, before[i])) continue;
      const entry = this._meshes.get(key);
      if (entry === undefined) continue;
      this._onTileReady?.(entry.z, entry.x, entry.y, entry.mesh);
    }
  }

  /**
   * 取一批排队中的修改器通知（{@link MODIFIER_NOTIFY_PER_UPDATE} 块）落实：
   * 按上一帧的渲染集重算缝合并通知，Globe 在本帧的同步里只为这一批重建图元。
   * 队列为空时立即返回。
   */
  private _drainPendingNotify(): void {
    if (this._pendingNotify.size === 0) return;
    const batch = new Set<string>();
    for (const key of this._pendingNotify.keys()) {
      batch.add(key);
      this._pendingNotify.delete(key);
      if (batch.size >= TerrainLayer.MODIFIER_NOTIFY_PER_UPDATE) break;
    }
    this._commitStitchAndNotify(batch);
  }

  /** Release everything and abort activity. In-flight fetches drain to no-ops. */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._meshes.clear();
    this._stitchCache.clear();
    this._inflight.clear();
    this._failed.clear();
    this._pinnedTiles.clear();
    this._analysisInflight.clear();
    this._renderKeys.clear();
    this._requestedKeys.clear();
    this._membership.clear();
    this._enterFrames.clear();
    this._selected = [];
    this._renderTiles = [];
    this._renderEntries.length = 0;
    this._pendingNotify.clear();
    this._steadyReady = false;
    this._steadyFailedExpiry = Infinity;
    // 清空 = 渲染集成员变了：版本号同样 +1（贴地轮询据此重贴地，此时采样
    // 退回 sampleHeight 的 0）。范围记全球：任何实体都可能受影响。
    this._renderSetVersion++;
    this._recordRenderChange([GLOBAL_TILE_BOUNDS]);
    this._volumes.clear();
  }

  // ── 区域预载与 pin（淹没 / 水深等离线分析用途）─────────────────────────────

  /**
   * 确保 `boundsDeg`（度）覆盖的全部 `level` 级瓦片网格都已进入 LRU 缓存。
   *
   * 绕过视锥选择（`_selectTiles`）直接按 bounds 反算瓦片范围，缺的
   * 瓦片走 `_maxConcurrentRequests` 并发上限逐个
   * `provider.requestTileGeometry` → `_putMesh` 入缓存。全部 settle 后返回：
   * - 请求 reject（网络/解码失败）→ 收集后抛带完整清单的错（不静默）；
   * - provider 返回 `null`（该瓦片无数据，如边界外）→ 记入失败缓存并
   *   `console.warn`，不算失败（与渲染调度同语义）。
   *
   * 幂等：已在缓存/在途的瓦片不会重复请求。完成后由调用方决定是否
   * {@link pinRegion} 钉住这些瓦片（防 LRU 挤出）。
   */
  async ensureRegion(
    boundsDeg: { west: number; south: number; east: number; north: number },
    level: number
  ): Promise<void> {
    if (this._destroyed) throw new Error('TerrainLayer.ensureRegion: 层已销毁');
    const z = Math.min(level, this._maximumLevel, this.provider.maximumLevel);
    const tiles = this._tilesInBounds(boundsDeg, z);
    if (tiles.length === 0) return;

    const failures: { key: string; reason: string }[] = [];
    const missing: string[] = [];
    let cursor = 0;
    const limit = Math.max(1, Math.min(this._maxConcurrentRequests, tiles.length));

    const fetchOne = async (tile: TerrainTileRef): Promise<void> => {
      const key = tile.key;
      // 与渲染调度（_launchRequests）在途的同一瓦片合并等待，避免双份请求。
      const pending = this._analysisInflight.get(key);
      if (pending) { await pending; return; }

      const task = (async (): Promise<void> => {
        if (this._meshes.has(key)) return;
        // 第十二案第三轮：冷却期静默跳过（missing，不发 HTTP、不标失败——
        // 与 _launchRequests 的发射轮整体跳过同语义）。
        if (this.provider.isRateLimited?.()) { missing.push(key); return; }
        if (this._isFailed(key)) { missing.push(key); return; }
        if (!this.provider.getTileDataAvailable(tile.z, tile.x, tile.y)) {
          // 第十二案第四轮：false 有两种来源——覆盖过滤（永久拒绝，60s 也
          // 不会重查成功）与 provider 瞬态失败窗（5s 即恢复）。层侧 TTL 必须保持
          // 5s：瞬态源在 provider 恢复后应尽快重发（第三案教训：瞬态失败被
          // 长窗标死=切视角地形消失）；覆盖源只是每 5s 一次廉价内存复查同
          // false，零 HTTP 代价。
          this._markFailed(key);
          missing.push(key);
          return;
        }
        try {
          const mesh = await this.provider.requestTileGeometry(tile.z, tile.x, tile.y);
          if (this._destroyed) return;
          if (mesh !== null) {
            this._clearFailed(key); // 案十一：成功落地清账
            this._putMesh(tile.z, tile.x, tile.y, mesh);
          } else {
            // 第十二案：TTL 写入含 ±25% 抖动（过期时刻语义），provider 声明无数据，与渲染调度同语义
            this._markFailed(key);
            missing.push(key);
          }
        } catch (error) {
          failures.push({ key, reason: String((error as Error)?.message ?? error) });
        }
      })();

      this._analysisInflight.set(key, task);
      try {
        await task;
      } finally {
        this._analysisInflight.delete(key);
      }
    };

    const workers = Array.from({ length: limit }, async () => {
      while (cursor < tiles.length) {
        const tile = tiles[cursor++];
        await fetchOne(tile);
      }
    });
    await Promise.all(workers);

    if (missing.length > 0) {
      console.warn(
        `TerrainLayer.ensureRegion: ${missing.length}/${tiles.length} 瓦片无数据 ` +
        `（z=${z}）→ ${missing.join(', ')}`
      );
    }
    if (failures.length > 0) {
      throw new Error(
        `TerrainLayer.ensureRegion: ${failures.length}/${tiles.length} 瓦片请求失败 ` +
        `→ ${failures.map((f) => `${f.key}: ${f.reason}`).join('; ')}`
      );
    }
  }

  /**
   * 把 `boundsDeg` 覆盖的 `level` 级瓦片登记进 pin 集合（LRU 驱逐跳过）。
   * 返回当前 pin 总数。幂等（重复登记同一瓦片不重复计数）。
   *
   * 前置校验（防分析数据挤占渲染瓦片池）：`level <= 10` 且 pin 总数
   * `<= 256`，超限抛错。
   */
  pinRegion(
    boundsDeg: { west: number; south: number; east: number; north: number },
    level: number
  ): number {
    if (level > MAX_PIN_LEVEL) {
      throw new Error(`TerrainLayer.pinRegion: level ${level} 超过上限 ${MAX_PIN_LEVEL}（防挤占渲染瓦片）`);
    }
    const merged = new Set(this._pinnedTiles);
    for (const tile of this._tilesInBounds(boundsDeg, level)) merged.add(tile.key);
    if (merged.size > MAX_PINNED_TILES) {
      throw new Error(
        `TerrainLayer.pinRegion: pin 总数 ${merged.size} 超过上限 ${MAX_PINNED_TILES}（防挤占渲染瓦片）`
      );
    }
    for (const key of merged) this._pinnedTiles.add(key);
    return this._pinnedTiles.size;
  }

  /** 解除全部分析 pin（LRU 恢复正常驱逐）。 */
  unpinAll(): void {
    this._pinnedTiles.clear();
  }

  /**
   * 解除 `boundsDeg` 覆盖的 `level` 级瓦片 pin（只删这些键，不动其它
   * 分析 pin；{@link sampleTerrain} 采样周期专用，避免 unpinAll 误伤
   * 淹没/水深等长周期 pin）。
   */
  unpinRegion(
    boundsDeg: { west: number; south: number; east: number; north: number },
    level: number
  ): void {
    for (const tile of this._tilesInBounds(boundsDeg, level)) {
      this._pinnedTiles.delete(tile.key);
    }
  }

  // ── Private ────────────────────────────────────────────────────────────────

  /**
   * `ensureRegion` 实际加载的层级（`level` 钳制到 layer / provider 最大值）。
   * 采样 pin 需与预载层级对齐（见 sampleTerrain）。
   */
  effectiveLevel(level: number): number {
    return Math.min(level, this._maximumLevel, this.provider.maximumLevel);
  }

  /**
   * Quadtree selection with view-frustum and horizon culling, traversed by a
   * max-heap priority queue (SSE 降序出队：误差最大的块先细分、先占名额，
   * 根遍历顺序不再决定结果；同误差按插入先后 FIFO 平局打破，确定性)。
   * Grid geometry depends on the provider's tiling scheme:
   * geographic = `2^(z+1)` × `2^z` (TMS, y south-up), webmercator = standard
   * `2^z` × `2^z` XYZ (y north-up). Children of (z, x, y) are
   * (z+1, 2x..2x+1, 2y..2y+1) in both.
   */
  private _selectTiles(camera: Camera, viewportHeight: number): void {
    const planes  = this._extractFrustumPlanes(camera.viewProjectionMatrix.values);
    const camPos  = camera.position;
    // P2 复用：相机方向与优先队列不再每帧新建（reset 后与原「每帧新队列」语义一致）。
    const camDir  = Cartesian3.normalize(camPos, this._camDir);
    const camDist = Cartesian3.magnitude(camPos);

    // Horizon cone: surface points P stay visible while
    // dot(normalize(P), camDir) >= cos(θh), with cos(θh) = R / |cam|, R = 1.
    const horizonCos = Math.min(1.0, 1.0 / Math.max(camDist, 1.000001));
    const horizonSin = Math.sqrt(Math.max(0.0, 1.0 - horizonCos * horizonCos));

    const maxLevel   = Math.min(this._maximumLevel, this.provider.maximumLevel);
    const rootLevel  = Math.min(this._rootLevel, maxLevel);
    // 纵向半视场角（Cesium 规则：frustum.fov 作用于宽高较大边，宽屏下是横向角）
    const tanHalfFov = Camera.tanHalfFovXY(camera.frustum.fov, camera.frustum.aspectRatio).y;

    const selected: SelectedTerrainTile[] = [];
    const queue = this._selectQueue;
    queue.reset();
    // 细分预算计数器（每帧重置）：PQ 下祖先块 SSE 恒大于深层块（同位置
    // 祖先 = 2× 子块），出队顺序天然「粗层先」，`selected.length` 门控会
    // 失效（选中事件都在细分阶段之后）——名额必须直接计细分操作：误差最大
    // 的块先细分、先占名额；预算满后出队的 sse>1 块直选进选中集
    // （keep-remaining：叶子与 z==maximumLevel 强制选中不受预算影响，
    // 选择集可超 maxSelectedTiles——与旧实现「预算满后直选」语义一致）。
    let expanded = 0;

    const rootCols = this._columnsAtLevel(rootLevel);
    const rootRows = 2 ** rootLevel;
    const pushEntry = (tile: TerrainTileRef): void => {
      // 剪枝与 SSE 都在入队时算（每节点一次，决策等价）：视锥/地平线/覆盖
      // 剪枝是瓦片几何的纯函数，与遍历顺序无关；SSE 在入队时定死，出队时
      // 只做「细分 or 选中」判定。剪掉的节点不进队列。
      const volume = this._getVolume(tile);
      let outside = false;
      for (let i = 0; i < 6; i++) {
        const o = i * 4;
        const d = planes[o]     * volume.center.x +
                  planes[o + 1] * volume.center.y +
                  planes[o + 2] * volume.center.z +
                  planes[o + 3];
        if (d < -volume.radius) {
          outside = true;
          break;
        }
      }
      if (outside) return;
      const centerLen = Cartesian3.magnitude(volume.center);
      const facingDot = Cartesian3.dot(volume.center, camDir) / Math.max(centerLen, 1e-9);
      const sinAngle  = Math.min(0.99, volume.radius);
      const cosAngle  = Math.sqrt(Math.max(0.0, 1.0 - sinAngle * sinAngle));
      if (facingDot < horizonCos * cosAngle - horizonSin * sinAngle) return;
      // ── 覆盖子树剪枝（第十二案第五轮，选择级）────────────────────────
      // `=== false` 三值判定——undefined（provider 无覆盖数据）→ 不剪，
      // 零回归。available[] 范围按层级嵌套（z6 湖北盒 ⊂ z5 盒），节点无数据
      // ⇒ 全部后代无数据，return = 剪枝整个子树（子结点不会被入队）：省外
      // 子树不进选择集、不占 maxSelectedTiles 名额。刻意不用
      // getTileDataAvailable：它混入瞬态失败窗（TTL），用于选择剪枝会把瞬态
      // 失败的子树剪掉——地形塌 5s 后又弹回。空窗不变式不受影响：视口无任何
      // 覆盖时选择集为空 → 影像壳兜底（既有语义）。
      if (this.provider.isTileInCoverage?.(tile.z, tile.x, tile.y) === false) return;

      const distance = Math.max(Cartesian3.distance(camPos, volume.center), 1e-3);
      // SSE 的「texel 尺寸」分母按 provider 实际格网取值（缺省 65）：
      // LERC 257 格网按 65 算会把几何误差高估约 4 倍、多细分约 2 级。
      const sse =
        (volume.worldSize / (this.provider.tileSampleCount ?? TERRAIN_TILE_SIZE)) *
        (viewportHeight / (distance * 2.0 * tanHalfFov));
      queue.push(tile, sse, distance);
    };

    for (let y = 0; y < rootRows; y++) {
      for (let x = 0; x < rootCols; x++) {
        pushEntry({ z: rootLevel, x, y, key: `${rootLevel}/${x}/${y}` });
      }
    }

    while (queue.size > 0) {
      const entry = queue.pop();
      if (!entry) break;
      const tile = entry.tile;
      if (
        // 比较阈值乘全局系数（自动画质；缺省 1 → `x × 1` 精确不变）
        entry.sse > this._maximumScreenSpaceError * this._sseScale &&
        tile.z < maxLevel &&
        expanded < this._maxSelectedTiles
      ) {
        expanded++;
        const z = tile.z + 1;
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            pushEntry({
              z,
              x: tile.x * 2 + dx,
              y: tile.y * 2 + dy,
              key: `${z}/${tile.x * 2 + dx}/${tile.y * 2 + dy}`,
            });
          }
        }
      } else {
        selected.push({ z: tile.z, x: tile.x, y: tile.y, key: tile.key, distance: entry.distance });
      }
    }

    // Near → far so request ordering and render-set dedup favour close tiles.
    selected.sort((a, b) => a.distance - b.distance);
    this._selected = selected;
  }

  /**
   * Launch mesh fetches in two rounds sharing one in-flight quota:
   *
   * 1. Coarse-shell round (2026-11-05): ancestors (`z≤PINNED_COARSE_LEVEL`)
   *    of this frame's selection that have no mesh yet. Before this channel
   *    existed, the engine never requested tiles below the selected level —
   *    `_buildRenderSet`'s ancestor fallback only consumed already-cached
   *    meshes (`_touch(key) === null` → miss), so a starved fine selection
   *    had an empty fallback chain and the far field rendered as the flat
   *    imagery shell only (the "distant terrain shows no relief" defect).
   *    Coarse tiles are few (the view's z≤PINNED_COARSE_LEVEL ancestors
   *    number in the dozens), small, and eviction-exempt
   *    (`_isCoarseLevel`), so one fetch serves forever.
   * 2. Detail round: the selection itself, nearest-first (the previous
   *    logic). If the coarse round consumes the whole quota this frame, the
   *    detail round simply continues next frame.
   *
   * Both rounds are deduped against cached / in-flight / failed sets (see
   * {@link _launchBatch}); the provider applies its own failure cache and
   * concurrency cap on top.
   *
   * 案十一：失败跳过条件是「距上次失败 < TERRAIN_FAILED_RETRY_MS 才跳过」
   * （见 {@link _isFailed}）——瞬态失败（限流/超时）退避后自动重试，不再
   * 会话级永久标死。第十二案：TTL 写入即含 ±25% 抖动（过期时刻语义，
   * {@link terrainFailedExpiry}），同刻失败的 key 群不再齐发重试波。
   * 第十二案第三轮：冷却状态上浮到发射轮——provider 处于限流冷却时本方法
   * 首行整体返回（零标记、零 null、零重发射），替代「逐 key 冷却 null →
   * 标失败 → 重发射」洪水；发送侧为共享桶保守份额（突发 120 + 3.0/s 涓流）。
   */
  private _launchRequests(): void {
    // 第十二案第三轮：冷却期发射轮整体跳过——零标记、零 null、零重发射。
    // 此前冷却期逐 key 静默 null 会被下方发送门逐 key 标 5s 失败 → 逐 key
    // 重发射 → 再撞冷却闸的 null 洪水（实测 5826 次解析、恢复仅涓流）。
    // isRateLimited 为接口可选方法：无冷却态的桩 provider 零改动。
    if (this.provider.isRateLimited?.()) return;
    // 收集本帧 selected 的祖先链（z/x/y 随 z 右移爬到 z0），只保留
    // z≤PINNED_COARSE_LEVEL 的层，按 key 去重（多个 selected 共享祖先）；
    // z≤ROOT_COARSE_LEVEL 进根兜底轮，其余进中间层轮（与细节轮交错）。
    // 祖先链集合每帧重算：O(selected×levels) ≈ 数千次整数移位，可忽略；
    // 链路收敛性保证「某层 key 已收集 ⇒ 更浅祖先也已收集」，可提前停走。
    // 2026-11-30：祖先链分两档——z≤ROOT_COARSE_LEVEL 仍是先发的根兜底轮；
    // ROOT<z≤PINNED_COARSE_LEVEL 的中间层祖先与细节轮 1:1 交错发出（下面 interleave），
    // 既不让几十上百块中间层饿死细节瓦片，又让没 mesh 的选中瓦片尽快有近祖可回退
    // （回退到 z6 插值面会把山谷盖住，见 PINNED_COARSE_LEVEL 注释）。
    const coarse: FetchCandidate[] = [];
    const mid: FetchCandidate[] = [];
    const seen = new Set<string>();
    for (const entry of this._selected) {
      let z = entry.z;
      let x = entry.x;
      let y = entry.y;
      while (z > 0) {
        z -= 1;
        x >>= 1;
        y >>= 1;
        if (z > PINNED_COARSE_LEVEL) continue;
        const key = `${z}/${x}/${y}`;
        if (seen.has(key)) break;
        seen.add(key);
        (z <= ROOT_COARSE_LEVEL ? coarse : mid).push({ z, x, y, key });
      }
    }
    this._launchBatch(coarse);                          // 根兜底轮先发（优先占配额）
    this._launchBatch(interleave(mid, this._selected)); // 中间层祖先 ↔ 细节轮 1:1，近→远
  }

  /**
   * Fetch candidates in order, bounded by the in-flight cap: skip cached /
   * in-flight / inside-failure-window keys; providers declaring no data are
   * failed immediately (no request). On landing the mesh enters the LRU
   * (`_putMesh`) and the tile stays eviction-exempt until it reaches the
   * render set (`_requestedKeys`).
   */
  private _launchBatch(entries: readonly FetchCandidate[]): void {
    for (const entry of entries) {
      if (this._inflight.size >= this._maxConcurrentRequests) break;

      const key = entry.key;
      if (this._meshes.has(key)) continue;
      if (this._inflight.has(key)) continue;
      if (this._isFailed(key)) continue;
      if (!this.provider.getTileDataAvailable(entry.z, entry.x, entry.y)) {
        // 第十二案：TTL 写入含 ±25% 抖动（过期时刻语义）。第四轮修正：false
        // 有两种来源——覆盖过滤（永久拒绝）与 provider 瞬态失败窗（5s 恢复）；
        // 层侧 TTL 保持 5s，让瞬态源恢复后尽快重发（第三案教训），覆盖源只是
        // 每 5s 廉价内存复查同 false，零 HTTP 代价。
        this._markFailed(key);
        continue;
      }

      this._inflight.add(key);
      // 豁免在途瓦片：mesh 落地后下一帧才进入 render set（豁免集），这个
      // 窗口里它是缓存中唯一的非成员——下一个到达的 put 会把它当逐出候选，
      // 「落地即被逐→重请求→再落地」自持循环（2026-11-04 复测残留振荡的
      // 根因之一）。see _requestedKeys 注释。
      this._requestedKeys.add(key);
      void this.provider.requestTileGeometry(entry.z, entry.x, entry.y).then(mesh => {
        this._inflight.delete(key);
        if (this._destroyed) return;
        if (mesh !== null) {
          this._clearFailed(key); // 案十一：重试成功即清账
          this._putMesh(entry.z, entry.x, entry.y, mesh);
        } else {
          // Provider has no data here (or provider-side failure window);
          // ancestor fallback renders instead — retry after the TTL window.
          // 第十二案：TTL 写入含 ±25% 抖动（过期时刻语义），打散重试相位。
          this._markFailed(key);
          this._requestedKeys.delete(key);
        }
      }).catch((error: unknown) => {
        this._inflight.delete(key);
        this._markFailed(key);
        this._requestedKeys.delete(key);
        console.warn(`TerrainLayer: request for tile ${key} failed`, error);
      });
    }
  }

  /** 记一条失败退避（写入含抖动的过期时刻）并推失败表代数（稳态守卫用）。 */
  private _markFailed(key: string): void {
    this._failed.set(key, terrainFailedExpiry(TERRAIN_FAILED_RETRY_MS));
    this._failedGen++;
  }

  /** 清失败记录（成功落地 / 惰性过期删除）并推失败表代数。 */
  private _clearFailed(key: string): void {
    if (this._failed.delete(key)) this._failedGen++;
  }

  /**
   * A key counts as failed only before its stored expiry (mirrors ImageryLayer;
   * 第十二案：存储值是含 ±25% 抖动的「过期时刻」——经 terrainFailedExpiry
   * 写入，读侧只比较 now > expiry，不再减去固定 RETRY_MS).
   */
  private _isFailed(key: string): boolean {
    const expiry = this._failed.get(key);
    if (expiry === undefined) return false;
    if (performance.now() > expiry) {
      this._clearFailed(key);
      return false;
    }
    return true;
  }


  /**
   * Render set: each selected tile with its own mesh, or the nearest loaded
   * ancestor mesh (parent fallback). Ancestor tiles shared by several
   * selected children render once (dedup by key).
   */
  private _buildRenderSet(): void {
    const candidates: TerrainRenderTile[] = [];
    const seen = new Set<string>();

    // 2026-10-30 LRU touch order: `_selected` is nearest-first, and touching
    // in that order made the NEAREST render tiles the LRU-oldest entries, so
    // every mesh arrival evicted a near tile — a self-sustaining evict→refetch
    // rotation over the view-centre cluster (measured: 6 tiles flap-resident
    // on a ~3-frame cycle; each flap destroyed its primitive and opened a
    // clear-colour void). Touch farthest-first so the most visible (near)
    // tiles stay most-recently used and eviction eats periphery tiles first.
    for (let i = this._selected.length - 1; i >= 0; i--) {
      const entry = this._selected[i];
      if (this._touch(entry.key) !== null) {
        if (!seen.has(entry.key)) {
          seen.add(entry.key);
          candidates.push(emptyRenderTile(entry.z, entry.x, entry.y, 0));
        }
        continue;
      }

      let z = entry.z;
      let x = entry.x;
      let y = entry.y;
      for (let levels = 1; levels <= MAX_FALLBACK_LEVELS && z > 0; levels++) {
        z -= 1;
        x >>= 1;
        y >>= 1;
        const key = `${z}/${x}/${y}`;
        if (this._touch(key) === null) continue;
        if (!seen.has(key)) {
          seen.add(key);
          candidates.push(emptyRenderTile(z, x, y, levels));
        }
        break;
      }
    }

    // ── 成员资格滞回（2026-11-04）────────────────────────────────────────
    // 候选集逐帧可能因「mesh 落地晚一帧 / LRU 逐出 / SSE 临界」而抖动，
    // 渲染集随之换人（实测静止机位仍 90 次/s 互斥进出）。渲染集进与出都
    // 需连续 RENDER_MEMBERSHIP_HYSTERESIS_FRAMES 帧一致才生效：
    //   - 退出侧：候选集里缺席达 K 帧才真正离开渲染集（期间沿用旧条目，
    //     几何与豁免都保持不变 → 像素零变化）；
    //   - 进入侧：候选集里连续出现达 K 帧才进入渲染集（防止「进一帧出
    //     一帧」的抖动把豁免资格反复翻转，也防止进入后立刻退出造成
    //     豁免泄漏）。冷启动（渲染集为空）直接全量接受，避免开局空地形。
    const candidateKeys = new Set<string>();
    for (const tile of candidates) candidateKeys.add(renderTileKey(tile.z, tile.x, tile.y));
    this._candidatePending = false;

    // 渲染集版本号 / 变化范围用：下方滞回会就地增删 `_membership`（并就地改写
    // 留任成员的 tile），先快照本帧生效前的成员（键 → 渲染瓦片），末尾与新集合
    // 比较（变了才递增 `_renderSetVersion`）；移出瓦片的范围也从这份快照取。
    const previousMembers = new Map<string, TerrainRenderTile>();
    for (const [key, member] of this._membership) previousMembers.set(key, member.tile);

    // 退出侧：缺席计数
    for (const [key, member] of this._membership) {
      if (candidateKeys.has(key)) {
        member.missingFrames = 0;
        continue;
      }
      member.missingFrames++;
      if (member.missingFrames >= RENDER_MEMBERSHIP_HYSTERESIS_FRAMES) {
        this._membership.delete(key);
        this._enterFrames.delete(key);
      }
    }

    // 进入侧：候选集里出现的瓦片
    const coldStart = this._membership.size === 0;
    for (const tile of candidates) {
      const key = renderTileKey(tile.z, tile.x, tile.y);
      const member = this._membership.get(key);
      if (member !== undefined) {
        // 已在渲染集：用本帧候选刷新（ancestorLevels 等可能变化），
        // 缝合几何随后统一重算。
        member.tile = tile;
        this._enterFrames.delete(key);
        continue;
      }
      const frames = coldStart
        ? RENDER_MEMBERSHIP_HYSTERESIS_FRAMES
        : (this._enterFrames.get(key) ?? 0) + 1;
      if (frames >= RENDER_MEMBERSHIP_HYSTERESIS_FRAMES) {
        this._membership.set(key, { tile, missingFrames: 0 });
        this._enterFrames.delete(key);
      } else {
        this._enterFrames.set(key, frames);
        this._candidatePending = true; // 本帧有候选尚未成为成员（进入侧滞回计数须逐帧推进）
      }
    }

    const renderTiles: TerrainRenderTile[] = [];
    for (const member of this._membership.values()) renderTiles.push(member.tile);

    // 缝合邻域判定读「实际渲染集」（生效集），不是候选集——否则滞留成员
    // 的邻居解析会与它当前绘制的内容不一致。
    this._stitchRenderSet(renderTiles);
    this._renderTiles = renderTiles;
    // 渲染集各瓦片的缓存条目快照（sampleRenderedHeight 用）：成员都在缓存里（候选
    // 集只收 own-or-ancestor 有网格的瓦片，且成员在下一帧前不被逐出），逐块解析一次
    // 等价于每次查询时对同一批瓦片做 Map.get。
    this._renderEntries.length = 0;
    for (const tile of renderTiles) {
      const entry = this._meshes.get(renderTileKey(tile.z, tile.x, tile.y));
      if (entry !== undefined) this._renderEntries.push(entry);
    }
    // Publish membership BEFORE any later `_putMesh` (fetch callbacks fire
    // between frames) so the eviction scan sees the set this frame decided.
    this._renderKeys.clear();
    for (const tile of renderTiles) this._renderKeys.add(renderTileKey(tile.z, tile.x, tile.y));
    // 成员键集合变了才递增版本号：只换缝合位置 / ancestorLevels（键相同）不算
    // ——贴地采样只关心「哪些网格在被画」，不关心它们怎么被缝合。
    let membershipChanged = renderTiles.length !== previousMembers.size;
    if (!membershipChanged) {
      for (const tile of renderTiles) {
        if (!previousMembers.has(renderTileKey(tile.z, tile.x, tile.y))) {
          membershipChanged = true;
          break;
        }
      }
    }
    if (membershipChanged) {
      this._renderSetVersion++;
      // 本次变化涉及的范围 = 本帧新增（在新集合、不在快照）+ 本帧移出（在快照、
      // 不在新集合——`_renderKeys` 刚按 renderTiles 重建，就是新集合）的瓦片。
      // 范围按 provider 的切片方案算（与采样命中判定用的 entry.bounds 同源）。
      const changedBounds: TerrainTileBounds[] = [];
      for (const tile of renderTiles) {
        if (!previousMembers.has(renderTileKey(tile.z, tile.x, tile.y))) {
          changedBounds.push(this._boundsOf(tile.z, tile.x, tile.y));
        }
      }
      for (const [key, tile] of previousMembers) {
        if (!this._renderKeys.has(key)) changedBounds.push(this._boundsOf(tile.z, tile.x, tile.y));
      }
      this._recordRenderChange(changedBounds);
    }
    // 成员豁免已接管在途瓦片 → 清理在途豁免集（防无界增长）。
    for (const key of [...this._requestedKeys]) {
      if (this._renderKeys.has(key)) this._requestedKeys.delete(key);
    }
  }

  // ── Crack stitching (T-junction removal across LOD borders) ───────────────

  /**
   * Snap the rendered positions of every tile in the render set onto the
   * actually-rendered neighbour surfaces.
   *
   * Adjacent tiles at different LODs do not share edge vertices: the fine
   * tile's edge carries more samples than the coarse neighbour's edge grid,
   * and the mismatching heights open hairline (T-junction) cracks between
   * the triangle rows. For every rendered tile each of the four edges is
   * matched against the *rendered* neighbour (same level first, then the
   * nearest rendered ancestor — render-set fallbacks are indexed under the
   * ancestor's own coordinates). A coarser neighbour means this tile is the
   * fine side: its edge vertices are re-sampled from the neighbour's mesh
   * surface, so the fine edge polyline lies exactly on the coarse surface
   * and the two grids meet watertight.
   *
   * Same-level neighbours are skipped: their boundary vertices come from the
   * same quantised grid edge and coincide by construction. Results are kept
   * in {@link _stitchCache} keyed by a signature of the resolved
   * coarse-neighbour set, so stitching recomputes only when the rendered
   * neighbourhood actually changes — never per frame at a stable LOD.
   */
  private _stitchRenderSet(renderTiles: TerrainRenderTile[]): void {
    const rendered = new Map<string, TerrainRenderTile>();
    this._stitchPending = false;
    for (const tile of renderTiles) {
      rendered.set(renderTileKey(tile.z, tile.x, tile.y), tile);
    }

    for (const tile of renderTiles) {
      // Render-set entries are guaranteed resident (see _buildRenderSet);
      // plain `get` avoids churning the LRU order from the stitch pass.
      const self = this._meshes.get(renderTileKey(tile.z, tile.x, tile.y));
      if (self === undefined) continue;

      const west  = this._resolveStitchNeighbour(rendered, self, 'west');
      const east  = this._resolveStitchNeighbour(rendered, self, 'east');
      const south = this._resolveStitchNeighbour(rendered, self, 'south');
      const north = this._resolveStitchNeighbour(rendered, self, 'north');
      const part  = (n: StitchNeighbour): string => (n.entry === null ? '-' : n.entry.key);
      const signature = `${part(west)}|${part(east)}|${part(south)}|${part(north)}`;

      const cached = this._stitchCache.get(self.key);
      const state: StitchHysteresisState = cached === undefined
        ? { effective: null, pendingSignature: null, pendingFrames: 0 }
        : {
          effective: cached.signature,
          pendingSignature: cached.pendingSignature,
          pendingFrames: cached.pendingFrames,
        };
      // Hysteresis gate (2026-11-04): a CHANGED signature must hold for
      // STITCH_HYSTERESIS_FRAMES consecutive frames before it replaces the
      // effective one; until then the tile keeps reporting its effective
      // signature and geometry, so Globe's geometryKey stays stable and the
      // primitive is not rebuilt. The gate state is per tile, so one
      // flapping tile never holds back its neighbours.
      const step = stitchHysteresisStep(state, signature);
      if (step.state.pendingFrames > 0) this._stitchPending = true;
      const positions = step.recompute
        ? this._stitchTile(self, west, east, south, north)
        : (cached === undefined ? null : cached.positions);
      tile.stitchedPositions = positions;
      tile.stitchSignature = step.signature;

      if (cached === undefined) {
        const stitchCap = Math.max(STITCH_CACHE_CAPACITY, renderTiles.length * 2);
        if (this._stitchCache.size >= stitchCap) {
          for (const oldKey of this._stitchCache.keys()) {
            if (!rendered.has(oldKey)) {
              this._stitchCache.delete(oldKey);
              if (this._stitchCache.size < stitchCap) break;
            }
          }
          if (this._stitchCache.size >= stitchCap) {
            const firstKey = this._stitchCache.keys().next().value;
            if (firstKey !== undefined) this._stitchCache.delete(firstKey);
          }
        }
        this._stitchCache.set(self.key, {
          signature: step.signature,
          positions,
          pendingSignature: step.state.pendingSignature,
          pendingFrames: step.state.pendingFrames,
        });
      } else {
        if (step.recompute) {
          cached.signature = step.signature;
          cached.positions = positions;
        }
        cached.pendingSignature = step.state.pendingSignature;
        cached.pendingFrames = step.state.pendingFrames;
      }
    }
  }

  /**
   * Walk up from the adjacent tile coordinates until a *rendered* tile is
   * found (the render set indexes parent-fallback tiles under the ancestor's
   * own coordinates, so the first hit is what is actually drawn across the
   * edge). Returns `null` when nothing renders there.
   */
  private _findRenderedNeighbour(
    rendered: Map<string, TerrainRenderTile>,
    z: number,
    x: number,
    y: number
  ): TerrainRenderTile | null {
    if (y < 0 || y >= 2 ** z) return null; // no neighbour across the poles
    const cols = this._columnsAtLevel(z);
    x = ((x % cols) + cols) % cols;        // antimeridian wrap
    for (; z >= 0; z--, x >>= 1, y >>= 1) {
      const hit = rendered.get(renderTileKey(z, x, y));
      if (hit !== undefined) return hit;
    }
    return null;
  }

  /**
   * Resolve what to stitch against across one edge of `self`.
   *
   * Same-level neighbours (and missing ones) yield `entry: null` — their
   * boundary grid coincides with this tile's by construction. A coarser
   * neighbour yields its cache entry plus the neighbour boundary facing the
   * edge, or `side: null` when the coarse mesh spans beyond the shared line
   * (ancestor-fallback overlap draws the coarse mesh under this tile) and
   * the full neighbour mesh must be scanned instead of just its edge strip.
   */
  private _resolveStitchNeighbour(
    rendered: Map<string, TerrainRenderTile>,
    self: TerrainCacheEntry,
    dir: EdgeDirection
  ): StitchNeighbour {
    const neighbour = this._findRenderedNeighbour(
      rendered,
      self.z,
      self.x + (dir === 'west' ? -1 : dir === 'east' ? 1 : 0),
      self.y + (dir === 'south' ? -1 : dir === 'north' ? 1 : 0)
    );
    if (neighbour === null || neighbour.z >= self.z) return NO_STITCH_NEIGHBOUR;

    const entry = this._meshes.get(renderTileKey(neighbour.z, neighbour.x, neighbour.y));
    if (entry === undefined) return NO_STITCH_NEIGHBOUR; // evicted; nothing to sample

    const b = self.bounds;
    const n = entry.bounds;
    const eps = 1e-6; // degrees; tile bounds are exact powers of two
    let side: EdgeDirection | null = null;
    if (dir === 'west'  && Math.abs(b.west  - n.east)  < eps) side = 'east';
    else if (dir === 'east'  && Math.abs(b.east  - n.west)  < eps) side = 'west';
    else if (dir === 'south' && Math.abs(b.south - n.north) < eps) side = 'north';
    else if (dir === 'north' && Math.abs(b.north - n.south) < eps) side = 'south';
    return { entry, side };
  }

  /**
   * Snap `self`'s edge vertices onto the resolved coarse neighbour surfaces.
   *
   * Returns a render-only copy of the mesh positions with the snapped
   * heights folded in as a radial rescale (the engine folds height into the
   * position magnitude: new|p| = |p| × (1 + h_new / 6378137)), or `null`
   * when nothing was snapped. The cached mesh is never touched —
   * {@link sampleHeight} and picking keep reading the raw geometry.
   *
   * Edge vertices are grouped by quantised position: a grid rim vertex and
   * its skirt copies share lon/lat but not height, and the whole group moves
   * with one radial factor so the skirt keeps its depth below the snapped
   * rim (residual-seam coverage is preserved).
   *
   * 高度修改器（{@link setHeightModifier}）：`llh` 是原始网格的逆变换，顶点的
   * 生效高程经 {@link _vertexHeight} 取（有修改时读高程覆盖层），采样的粗邻居
   * 表面同样是修改后的几何——细瓦片边缘贴到的是「修改后的粗面」。
   */
  private _stitchTile(
    self: TerrainCacheEntry,
    west: StitchNeighbour,
    east: StitchNeighbour,
    south: StitchNeighbour,
    north: StitchNeighbour
  ): Float32Array | null {
    if (self.llh === null) self.llh = this._buildVertexLonLatHeight(self.sourceMesh);
    const llh     = self.llh;
    const b       = self.bounds;
    const lonEps  = (b.east - b.west) * EDGE_EPSILON;
    const latEps  = (b.north - b.south) * EDGE_EPSILON;
    const snapped = new Uint8Array(llh.length / 3); // a corner abuts two edges but snaps once
    const out     = new Float32Array(self.mesh.positions); // render-only copy
    let changed   = false;

    const edges = [
      ['west', west], ['east', east], ['south', south], ['north', north],
    ] as const;

    for (const [dir, neighbour] of edges) {
      if (neighbour.entry === null) continue;

      // Group this edge's vertices by representative position (linear scan —
      // an edge holds ~grid-size groups; the tolerance sits far below the
      // grid spacing and far above float32 lon/lat roundoff).
      const groups: { lon: number; lat: number; rim: number; members: number[] }[] = [];
      for (let i = 0; i < llh.length; i += 3) {
        const vi = i / 3;
        if (snapped[vi]) continue;
        const lon = llh[i];
        const lat = llh[i + 1];
        const onEdge =
          (dir === 'west'  && Math.abs(lon - b.west)  <= lonEps) ||
          (dir === 'east'  && Math.abs(lon - b.east)  <= lonEps) ||
          (dir === 'south' && Math.abs(lat - b.south) <= latEps) ||
          (dir === 'north' && Math.abs(lat - b.north) <= latEps);
        if (!onEdge) continue;

        let gi = -1;
        for (let g = 0; g < groups.length; g++) {
          if (Math.abs(lon - groups[g].lon) <= lonEps && Math.abs(lat - groups[g].lat) <= latEps) {
            gi = g;
            break;
          }
        }
        if (gi < 0) {
          groups.push({ lon, lat, rim: vi, members: [] });
          gi = groups.length - 1;
        }
        const group = groups[gi];
        group.members.push(vi);
        if (this._vertexHeight(self, vi) > this._vertexHeight(self, group.rim)) group.rim = vi; // rim = surface copy
      }
      if (groups.length === 0) continue;

      // A boundary-abutting neighbour only needs its edge strip scanned, and
      // the sample sits exactly on the neighbour boundary (projection kills
      // the float32 lon/lat roundoff of the duplicated vertices); a coarse
      // mesh spanning the edge line is scanned in full.
      const triangles = neighbour.side === null
        ? null
        : this._edgeTriangles(neighbour.entry)[neighbour.side];

      for (const group of groups) {
        let sampleLon = group.lon;
        let sampleLat = group.lat;
        if (neighbour.side === 'east')       sampleLon = neighbour.entry.bounds.east;
        else if (neighbour.side === 'west')  sampleLon = neighbour.entry.bounds.west;
        else if (neighbour.side === 'north') sampleLat = neighbour.entry.bounds.north;
        else if (neighbour.side === 'south') sampleLat = neighbour.entry.bounds.south;

        const newH = this._sampleMeshHeight(
          neighbour.entry, sampleLon, sampleLat, triangles, STITCH_BARYCENTRIC_EPSILON
        );
        if (newH === null) continue; // no coarse coverage → keep heights (skirt still hides the seam)

        // Radial rescale folding the sampled height in; applied to the whole
        // group so rim + skirt copies translate together.
        const factor = (1 + newH / WGS84_SEMI_MAJOR) /
          (1 + this._vertexHeight(self, group.rim) / WGS84_SEMI_MAJOR);
        if (!Number.isFinite(factor) || factor <= 0) continue;
        for (const vi of group.members) {
          snapped[vi] = 1;
          out[vi * 3]     *= factor;
          out[vi * 3 + 1] *= factor;
          out[vi * 3 + 2] *= factor;
        }
        changed = true;
      }
    }

    return changed ? out : null;
  }

  /**
   * Per-side lists of triangle start indices touching each tile boundary
   * (built lazily per mesh). Boundary stitching only needs these: a sample
   * on the boundary falls into a triangle that has a vertex on that same
   * boundary, which shrinks one edge's scan from the full grid (~8k
   * triangles) to the edge strip (~2·grid-size).
   */
  private _edgeTriangles(entry: TerrainCacheEntry): EdgeTriangleLists {
    if (entry.edgeTris !== null) return entry.edgeTris;
    if (entry.llh === null) entry.llh = this._buildVertexLonLatHeight(entry.sourceMesh);

    const llh    = entry.llh;
    const b      = entry.bounds;
    const lonEps = (b.east - b.west) * EDGE_EPSILON;
    const latEps = (b.north - b.south) * EDGE_EPSILON;
    const lists: EdgeTriangleLists = { west: [], east: [], south: [], north: [] };
    const indices = entry.mesh.indices;

    for (let i = 0; i < indices.length; i += 3) {
      let west = false, east = false, south = false, north = false;
      for (let k = 0; k < 3; k++) {
        const v = indices[i + k] * 3;
        const lon = llh[v];
        const lat = llh[v + 1];
        if (Math.abs(lon - b.west)  <= lonEps) west = true;
        if (Math.abs(lon - b.east)  <= lonEps) east = true;
        if (Math.abs(lat - b.south) <= latEps) south = true;
        if (Math.abs(lat - b.north) <= latEps) north = true;
      }
      if (west)  lists.west.push(i);
      if (east)  lists.east.push(i);
      if (south) lists.south.push(i);
      if (north) lists.north.push(i);
    }
    entry.edgeTris = lists;
    return lists;
  }

  /** LRU get: refreshes recency and evicts the oldest entry past capacity. */
  private _touch(key: string): TerrainCacheEntry | null {
    const entry = this._meshes.get(key);
    if (entry === undefined) return null;
    this._meshes.delete(key);
    this._meshes.set(key, entry); // re-insert = most recently used
    return entry;
  }

  /** Insert a freshly fetched mesh (evicting the least recently used). */
  private _putMesh(z: number, x: number, y: number, mesh: TerrainMeshData): void {
    const key = `${z}/${x}/${y}`;
    while (this._meshes.size >= this._cacheCapacity) {
      // 分析 pin 的瓦片不参与驱逐（见 pinRegion）；z≤PINNED_COARSE_LEVEL 的
      // 粗层兜底链同样容量豁免（案十一次修：z12 细节层曾把粗层挤出 LRU，
      // 拉远/切视角时父级兜底链断裂放大 renderTiles 崩塌）；全部驻留被
      // pin 时允许缓存临时超限——兜底链完整性优先于缓存上限。
      // 2026-11-04 stitch 振荡断源：当前 render-set 成员同样豁免——容量恰
      // 等于 render-set 大小时零余量，每个新 mesh 到达必逐出一个渲染成员
      // （最远优先 touch 使远端成员成为 LRU 最旧），成员下一帧翻到祖先回退，
      // 邻居 stitch 签名随之翻转 → Globe 按帧率毁+重建（实测 rt 28..64 逐帧
      // 摆动而 sel/msh/cam/inflight 恒定）。豁免使邻域判定只读稳定状态；
      // 超限容纳不设硬顶——增长上界由各豁免集自身界定（分析 pin≤
      // MAX_PINNED_TILES、渲染成员=选中集（细分≤maxSelectedTiles + 预算满后
      // 直选块，可超 cap；见 _selectTiles 头注释）、粗层≤全局 z≤
      // PINNED_COARSE_LEVEL 片数、在途≤并发上限）；强制硬顶去逐最旧成员
      // 会重新打开 W5 振荡（被逐成员下一帧翻到祖先回退 → 缝合签名翻转）。
      // 在途请求的瓦片同样豁免（_requestedKeys）：mesh 落地到进渲染集之间
      // 有 1 帧窗口，它此时是缓存中唯一的非成员——不豁免就会「落地即被逐
      // →重请求→再落地」自持循环（2026-11-04 复测残留振荡的第二根因）。
      let evicted = false;
      for (const candidate of this._meshes.keys()) {
        if (this._pinnedTiles.has(candidate)) continue;
        if (this._isCoarseLevel(candidate)) continue;
        if (this._renderKeys.has(candidate)) continue;
        if (this._requestedKeys.has(candidate)) continue;
        this._meshes.delete(candidate);
        evicted = true;
        break;
      }
      if (!evicted) break; // 全员 pin/粗层/渲染成员/在途 → 允许超限容纳
    }
    const entry: TerrainCacheEntry = {
      key,
      z, x, y,
      mesh,
      sourceMesh: mesh,
      bounds: this._boundsOf(z, x, y),
      llh: null,       // built lazily by sampleHeight / stitching（恒取 sourceMesh 的逆变换）
      edgeTris: null,  // built lazily by the stitch pass
      modifiedHeights: null,
      llhOwnedByModifier: false,
      skirtPartners: null,
    };
    this._meshes.set(key, entry);
    // 缓存网格集合 / 几何变了：推网格代际（稳态守卫 / Globe 同步快路径据此失效）。
    this._meshGen++;
    // 已挂高度修改器：入库即套用，Globe 首次拿到的就是修改后的几何。未挂时不进
    // 此分支——入库路径（mesh 即 provider 对象、onTileReady 收到同一个对象）与未
    // 接入修改器时逐字节一致。同 key 的旧缝合缓存条目（瓦片曾被逐出又回来）按旧
    // 修改器算过，一并作废。
    if (this._heightModifier !== null) {
      this._stitchCache.delete(key);
      this._applyModifierToEntry(entry, this._heightModifier);
    }
    this._onTileReady?.(z, x, y, entry.mesh);
  }

  /**
   * 把一块瓦片恢复为原始网格（卸载修改器，或修改器在它上面恰好是恒等）：丢弃径向
   * 缩放副本与高程覆盖层。返回「几何是否变化」（此前确实是修改态才变化）。
   *
   * `releaseLlh`：是否连同「只为求修改器而建」的 `llh` 一起释放——卸载修改器时传
   * `true`（之后不再逐顶点求值，下次用到时按原路径惰性重建，内存回到未挂修改器时的
   * 水位）；修改器仍挂着的局部刷新里传 `false`（与 bounds 相交却没被改动的瓦片下次
   * 刷新还要再求值一遍，留着省一次逆变换）。
   */
  private _restoreEntry(entry: TerrainCacheEntry, releaseLlh: boolean): boolean {
    const wasModified = entry.mesh !== entry.sourceMesh;
    entry.mesh = entry.sourceMesh;
    entry.modifiedHeights = null;
    if (releaseLlh && entry.llhOwnedByModifier) {
      entry.llh = null;
      entry.llhOwnedByModifier = false;
    }
    return wasModified;
  }

  /**
   * 把高度修改器套到一块缓存瓦片上，返回「几何是否变化」与非有限高程的顶点数。
   *
   * 逐顶点求值（纯函数）后：
   * 1. **地表顶点**（index < skirtVertexStart）：`h' = modifier(lon, lat, h)`，位置沿
   *    地心径向缩放到新高程——`p' = p × (1 + h'/a) / (1 + h/a)`，经纬度不动（贴地
   *    UV、缝合分组、采样所依赖的经纬度列都不变）。修改器返回非有限值或算出非正
   *    缩放系数的顶点保持原高程（不让 NaN 进位置缓冲），只计数、由调用方告警。
   * 2. **裙边顶点**：跟随它的地表副本（{@link _skirtPartners}）用同一个径向系数，
   *    裙深随副本平移而保持——若直接对裙边求值，「压到目标高程」会把裙边也压到
   *    地表高度，裙深归零，瓦片边界露缝。找不到副本的裙边顶点保持原样。
   * 3. 新位置与当前生效几何逐元素相同 → 不重建（只刷新高程覆盖层里的 f64 值），
   *    同一修改器重复 refresh 零通知；与原始网格相同 → 回到未修改态（丢弃副本）。
   *
   * 修改后的高程写进 `entry.modifiedHeights`（采样 / 缝合读它）；`entry.llh` 永远
   * 是原始网格的逆变换，不为求值而建过时在此建一次。
   */
  private _applyModifierToEntry(
    entry: TerrainCacheEntry,
    modifier: TerrainHeightModifier
  ): { changed: boolean; nonFinite: number } {
    const source = entry.sourceMesh;
    const srcPos = source.positions;
    const vertexCount = srcPos.length / 3;
    if (vertexCount === 0) return { changed: false, nonFinite: 0 };
    if (entry.llh === null) {
      entry.llh = this._buildVertexLonLatHeight(source);
      entry.llhOwnedByModifier = true;
    }
    const llh = entry.llh;
    const skirtStart = skirtStartOf(source, vertexCount);
    const current = entry.mesh === source ? null : entry.mesh.positions;
    const heights = new Float64Array(vertexCount);
    const out = new Float32Array(srcPos.length);
    let sameAsSource = true;
    let sameAsCurrent = current !== null;
    let minHeight = Number.POSITIVE_INFINITY;
    let maxHeight = Number.NEGATIVE_INFINITY;
    let nonFinite = 0;

    // 地表顶点：求值 + 径向缩放 + 与原始 / 当前几何逐元素比较，一趟做完。
    for (let i = 0; i < skirtStart; i++) {
      const o = i * 3;
      const base = llh[o + 2];
      const modified = modifier(llh[o], llh[o + 1], base);
      let height = base;
      let factor = 1;
      if (Number.isFinite(modified)) {
        const f = (1 + modified / WGS84_SEMI_MAJOR) / (1 + base / WGS84_SEMI_MAJOR);
        if (Number.isFinite(f) && f > 0) {
          height = modified;
          factor = f;
        }
      } else if (Number.isFinite(base)) {
        nonFinite++; // 原始位置本就非有限的顶点不算修改器的错
      }
      heights[i] = height;
      if (height < minHeight) minHeight = height;
      if (height > maxHeight) maxHeight = height;
      // 先舍入到 f32 再存、再比：比较对象是 Float32Array 里已舍入的值，拿未舍入的
      // 乘积去比会在每个非平凡缩放的顶点上误判为「有变化」。
      const x = Math.fround(srcPos[o] * factor);
      const y = Math.fround(srcPos[o + 1] * factor);
      const z = Math.fround(srcPos[o + 2] * factor);
      out[o] = x;
      out[o + 1] = y;
      out[o + 2] = z;
      if (sameAsSource) {
        sameAsSource = sameFloat(x, srcPos[o]) && sameFloat(y, srcPos[o + 1]) && sameFloat(z, srcPos[o + 2]);
      }
      if (current !== null && sameAsCurrent) {
        sameAsCurrent = sameFloat(x, current[o]) && sameFloat(y, current[o + 1]) && sameFloat(z, current[o + 2]);
      }
    }

    // 裙边顶点：与地表副本同一个径向系数（由副本的生效高程反算，与地表顶点的系数逐位相同）。
    if (skirtStart < vertexCount) {
      const partners = this._skirtPartners(entry);
      for (let j = skirtStart; j < vertexCount; j++) {
        const o = j * 3;
        const base = llh[o + 2];
        const partner = partners[j - skirtStart];
        let height = base;
        let factor = 1;
        if (partner >= 0) {
          factor = (1 + heights[partner] / WGS84_SEMI_MAJOR) / (1 + llh[partner * 3 + 2] / WGS84_SEMI_MAJOR);
          height = ((1 + base / WGS84_SEMI_MAJOR) * factor - 1) * WGS84_SEMI_MAJOR;
        }
        heights[j] = height;
        const x = Math.fround(srcPos[o] * factor);
        const y = Math.fround(srcPos[o + 1] * factor);
        const z = Math.fround(srcPos[o + 2] * factor);
        out[o] = x;
        out[o + 1] = y;
        out[o + 2] = z;
        if (sameAsSource) {
          sameAsSource = sameFloat(x, srcPos[o]) && sameFloat(y, srcPos[o + 1]) && sameFloat(z, srcPos[o + 2]);
        }
        if (current !== null && sameAsCurrent) {
          sameAsCurrent = sameFloat(x, current[o]) && sameFloat(y, current[o + 1]) && sameFloat(z, current[o + 2]);
        }
      }
    }

    if (sameAsSource) {
      // 结果就是原始网格：回到未修改态（已是则无事可做）；修改器还挂着，llh 留着。
      return { changed: this._restoreEntry(entry, false), nonFinite };
    }
    if (sameAsCurrent) {
      // f32 位置与当前修改态相同：只刷新覆盖层里的 f64 高程，不触发任何重建。
      entry.modifiedHeights = heights;
      return { changed: false, nonFinite };
    }

    if (!Number.isFinite(minHeight) || !Number.isFinite(maxHeight)) {
      minHeight = source.minHeight;
      maxHeight = source.maxHeight;
    }
    const mesh: TerrainMeshData = {
      positions: out,
      indices: source.indices,
      minHeight,
      maxHeight,
      center: source.center,
    };
    if (source.skirtVertexStart !== undefined) mesh.skirtVertexStart = source.skirtVertexStart;
    if (source.heightGrid !== undefined) mesh.heightGrid = source.heightGrid;
    entry.mesh = mesh;
    entry.modifiedHeights = heights;
    return { changed: true, nonFinite };
  }

  /**
   * 顶点的生效高程（米）：挂了修改器的瓦片读高程覆盖层，其余读 `llh` 的高程列
   * （两处读取同一套数值，未挂修改器时与直接读 `llh` 逐位相同）。
   */
  private _vertexHeight(entry: TerrainCacheEntry, vertex: number): number {
    const modified = entry.modifiedHeights;
    return modified !== null ? modified[vertex] : (entry.llh as Float64Array)[vertex * 3 + 2];
  }

  /**
   * 裙边顶点 → 地表副本 的映射（每块网格建一次，挂在缓存条目上）：下标
   * `j - skirtVertexStart` 处是裙边顶点 j 的地表副本下标，-1 = 找不到。
   */
  private _skirtPartners(entry: TerrainCacheEntry): Int32Array {
    if (entry.skirtPartners !== null) return entry.skirtPartners;
    const partners = buildSkirtPartners(entry.llh as Float64Array, entry.sourceMesh, entry.bounds);
    entry.skirtPartners = partners;
    return partners;
  }

  /**
   * 粗层网格判定（key = "z/x/y"）：z≤PINNED_COARSE_LEVEL 的瓦片在 LRU 驱逐
   * 中豁免。与第六案「最远优先 touch」协同：pin 层不依赖 touch 序——即使
   * 粗层在 `_buildRenderSet` 里被最先 touch（最老），也照样不被逐。
   * 参照 ImageryLayer TileTextureCache._isPinned 的 PIN_LEVEL=4 同款语义。
   */
  private _isCoarseLevel(key: string): boolean {
    const slash = key.indexOf('/');
    if (slash <= 0) return false;
    const level = Number(key.slice(0, slash));
    return Number.isFinite(level) && level <= PINNED_COARSE_LEVEL;
  }

  /** Barycentric height over the tile's triangles (0 when nothing covers the point). */
  private _interpolateHeight(entry: TerrainCacheEntry, lonDeg: number, latDeg: number): number {
    // SAMPLE_BARYCENTRIC_EPSILON (not the strict -1e-6 default): vertex
    // lon/lat are back-solved from float32 positions, jittering boundary
    // vertices ~4e-6 of a grid cell outside their own edge triangles — the
    // strict tolerance rejects every edge triangle and sampleHeight returns 0
    // on tile-border nodes (consumers then clamp to the base ellipsoid,
    // hundreds of metres off). Same remedy as the stitch path.
    return this._sampleMeshHeight(entry, lonDeg, latDeg, null, SAMPLE_BARYCENTRIC_EPSILON) ?? 0;
  }

  /**
   * Barycentric height interpolation over one tile's triangles; `null` when
   * the point misses every non-degenerate triangle (outside the mesh, or
   * inside a skirt seam). `triangles` optionally restricts the scan to
   * pre-selected triangle start indices (edge lists, see
   * {@link _edgeTriangles}); `epsilon` widens the barycentric tolerance for
   * stitch samples sitting on (or a float32 hair outside) a boundary.
   *
   * Vertex lon/lat/height are derived from the normalised ECEF positions by
   * the TRUE WGS84 ellipsoid inverse (matches `ecefFromLonLatHeight`, since
   * 2026-10-22; the legacy `y, z × polar ratio` squash undo is gone): lon =
   * atan2(y, x), tanφ = z / ((1−e²)·hypot(x, y)), then height =
   * (hypot(x, y) / (n·cosφ) − 1) × 6378137 with n the normalised prime
   * vertical radius of curvature. Skirt triangles project to (near-)degenerate
   * 2D triangles and are rejected by the denominator test.
   *
   * 2026-11-28 起有两条路径，结果逐位相同（同一个三角形的判定是同一份算术，见
   * {@link barycentricMeshHeight}）：
   * - **规则格网直查**：网格带 `heightGrid`（LERC / Terrarium）且 `triangles === null`
   *   时，由 (lon, lat) 算出所在格，只按索引顺序测它及 8 邻格的三角形
   *   （{@link _sampleHeightGrid}），命中即返回——不再对整块网格（LERC 257×257 =
   *   13 万个三角形）线性扫描，单次采样从 0.2–2.5 毫秒降到微秒级；
   * - **线性扫描**（TIN、缝合路径的边三角形表、直查未命中时的兜底）：按索引顺序
   *   扫全部（或 `triangles` 限定的）非裙边三角形，返回第一个含该点的。
   *
   * 高度修改器（{@link setHeightModifier}）：经纬度仍读 `llh`（原始网格的逆变换，
   * 径向缩放不改经纬度），高程读生效值——{@link barycentricMeshHeight} 的 `heights`
   * 参数取 `entry.modifiedHeights`，未修改的瓦片为 `null` ⇒ 读 `llh` 高程列，与未
   * 接入修改器时逐位相同。
   */
  private _sampleMeshHeight(
    entry: TerrainCacheEntry,
    lonDeg: number,
    latDeg: number,
    triangles: ArrayLike<number> | null,
    epsilon: number = -1e-6
  ): number | null {
    if (entry.llh === null) entry.llh = this._buildVertexLonLatHeight(entry.sourceMesh);
    const llh     = entry.llh;
    const heights = entry.modifiedHeights;
    const indices = entry.mesh.indices;
    // 裙边排除（几何级）：含裙边顶点（index ≥ skirtVertexStart）的三角形
    // 是贴边墙，插值出的高度是裙深伪高程（可比真实地形低数百米）。
    // 宽松的重心容差会让贴边查询点落进这些 2D 退化窄条，须直接跳过。
    const skirtStart = entry.mesh.skirtVertexStart ?? indices.length;

    // Work in tile-local coordinates: absolute lon/lat near ±180 have huge
    // magnitude where the squared-area denominators lose precision (a
    // z12 tile spans only ~0.04° while the coordinates sit at ~100°).
    const ox = entry.bounds.west;
    const oy = entry.bounds.south;
    const px = lonDeg - ox;
    const py = latDeg - oy;

    // 规则格网直查：命中即返回；未命中（点在格网之外 / 行列算出非有限值）退回线性扫描。
    const grid = entry.mesh.heightGrid;
    if (triangles === null && grid !== undefined) {
      const hit = this._sampleHeightGrid(
        entry, grid, lonDeg, latDeg, px, py, epsilon, llh, heights, indices, skirtStart, ox, oy,
      );
      if (hit !== null) return hit;
    }

    const triCount = triangles === null ? indices.length / 3 : triangles.length;
    for (let t = 0; t < triCount; t++) {
      const i = triangles === null ? t * 3 : triangles[t];
      const h = barycentricMeshHeight(llh, heights, indices, skirtStart, i, ox, oy, px, py, epsilon);
      if (h !== null) return h;
    }
    return null; // point fell in a skirt seam / outside the mesh
  }

  /**
   * 规则格网直查（{@link _sampleMeshHeight} 的快路径）：由 (lon, lat) 算出所在格，
   * 只测它及 8 邻格的三角形，按格索引升序（= 线性扫描的索引顺序）返回第一个命中的
   * 高程；都没命中返回 `null`（调用方退回线性扫描）。
   *
   * 行列公式与 `triangulateHeightGrid` 相同：顶点 lon = west + (east − west)·c/(cols − 1)、
   * lat = north + (south − north)·r/(rows − 1)（r = 行，0 行 =北边），反解后向下取整并
   * 夹到 [0, cols/rows − 2]；格 (r, c) 的两个三角形从索引 `(r·(cols − 1) + c)·6` 起，
   * 先 `(a, b, d)` 再 `(b, e, d)`。
   *
   * 为什么是 9 格而不是 1 格：重心容差（sampleHeight 用 −2e-3）把每个三角形的命中区
   * 向外扩约 0.2%，点落在格边 / 格点附近时可能被索引更靠前的邻格先命中——线性扫描
   * 返回的就是那个；邻格之外的三角形离点至少一格，不可能命中。所以按格索引升序
   * 扫 9 格与全扫描的第一个命中完全一致，含瓦片边缘与格点上的点。
   */
  private _sampleHeightGrid(
    entry: TerrainCacheEntry,
    grid: { rows: number; cols: number },
    lonDeg: number,
    latDeg: number,
    px: number,
    py: number,
    epsilon: number,
    llh: Float64Array,
    heights: Float64Array | null,
    indices: ArrayLike<number>,
    skirtStart: number,
    ox: number,
    oy: number,
  ): number | null {
    const rows = grid.rows;
    const cellsPerRow = grid.cols - 1;
    if (rows < 2 || cellsPerRow < 1) return null;
    const b = entry.bounds;
    const cf = ((lonDeg - b.west) / (b.east - b.west)) * cellsPerRow;
    const rf = ((latDeg - b.north) / (b.south - b.north)) * (rows - 1);
    if (!Number.isFinite(cf) || !Number.isFinite(rf)) return null;
    const c = Math.min(Math.max(Math.floor(cf), 0), cellsPerRow - 1);
    const r = Math.min(Math.max(Math.floor(rf), 0), rows - 2);
    for (let rr = r - 1; rr <= r + 1; rr++) {
      if (rr < 0 || rr > rows - 2) continue;
      for (let cc = c - 1; cc <= c + 1; cc++) {
        if (cc < 0 || cc > cellsPerRow - 1) continue;
        const i = (rr * cellsPerRow + cc) * 6;
        const first = barycentricMeshHeight(llh, heights, indices, skirtStart, i, ox, oy, px, py, epsilon);
        if (first !== null) return first;
        const second = barycentricMeshHeight(llh, heights, indices, skirtStart, i + 3, ox, oy, px, py, epsilon);
        if (second !== null) return second;
      }
    }
    return null;
  }

  /** Per-vertex [lonDeg, latDeg, heightM] triplets derived from positions. */
  private _buildVertexLonLatHeight(mesh: TerrainMeshData): Float64Array {
    const positions = mesh.positions;
    const count     = positions.length / 3;
    const llh       = new Float64Array(count * 3);
    const rad       = 180.0 / Math.PI;

    for (let i = 0; i < count; i++) {
      // True-ellipsoid inverse (matches ecefFromLonLatHeight, 2026-10-22):
      // x = n·nx·s, y = n·ny·s, z = n(1−e²)·nz·s → tanφ = z/((1−e²)·hypot(x,y))
      // (n cancels), scale = hypot(x,y)/(n·cosφ).
      const x = positions[i * 3];
      const y = positions[i * 3 + 1];
      const z = positions[i * 3 + 2];
      const e2 = 1.0 - WGS84_POLAR_RATIO * WGS84_POLAR_RATIO;

      const lon = Math.atan2(y, x);
      const lat = Math.atan2(z / (1.0 - e2), Math.hypot(x, y));
      const sinLat = Math.sin(lat);
      const cosLat = Math.cos(lat);
      const n = 1.0 / Math.sqrt(1.0 - e2 * sinLat * sinLat);
      const scale = Math.hypot(x, y) / (n * cosLat);
      const height = (scale - 1.0) * WGS84_SEMI_MAJOR;

      llh[i * 3]     = lon * rad;
      llh[i * 3 + 1] = lat * rad;
      llh[i * 3 + 2] = height;
    }
    return llh;
  }

  /** Tile longitude/latitude bounds (degrees) per the provider's scheme. */
  private _boundsOf(z: number, x: number, y: number): TerrainTileBounds {
    return this.provider.tilingScheme === 'geographic'
      ? geographicTileBounds(z, x, y)
      : webmercatorTileBounds(z, x, y);
  }

  /** Tile columns at a level (geographic doubles the longitude axis). */
  private _columnsAtLevel(level: number): number {
    return this.provider.tilingScheme === 'geographic' ? 2 ** (level + 1) : 2 ** level;
  }

  /**
   * Bounds（度）覆盖的 `level` 级瓦片列表（供 {@link ensureRegion} /
   * {@link pinRegion} 反算范围）。坐标换算与各 tiling scheme 的 bounds
   * 公式互逆：geographic 为 TMS 南起（`geographicTileBounds` 反解），
   * webmercator 为标准 XYZ 北起（`webmercatorTileBounds` 反解）。
   * 越界经纬度 clamp 到该层有效瓦片范围。
   */
  private _tilesInBounds(
    boundsDeg: { west: number; south: number; east: number; north: number },
    level: number
  ): TerrainTileRef[] {
    const cols = this._columnsAtLevel(level);
    const rows = 2 ** level;
    const clampI = (v: number, max: number): number => Math.min(max - 1, Math.max(0, v));

    const x0 = clampI(Math.floor(((boundsDeg.west + 180.0) / 360.0) * cols), cols);
    const x1 = clampI(Math.floor(((boundsDeg.east + 180.0) / 360.0) * cols), cols);

    let y0: number;
    let y1: number;
    if (this.provider.tilingScheme === 'geographic') {
      y0 = clampI(Math.floor(((boundsDeg.south + 90.0) / 180.0) * rows), rows);
      y1 = clampI(Math.floor(((boundsDeg.north + 90.0) / 180.0) * rows), rows);
    } else {
      // Web Mercator 反解：lat → y（北起），越极纬度 clamp 到投影边界。
      const MAX_LAT = 85.05112878;
      const latToY = (lat: number): number => {
        const clamped = Math.min(MAX_LAT, Math.max(-MAX_LAT, lat));
        const rad = (clamped * Math.PI) / 180.0;
        return ((1.0 - Math.asinh(Math.tan(rad)) / Math.PI) / 2.0) * rows;
      };
      y0 = clampI(Math.floor(latToY(boundsDeg.north)), rows); // 北 → 小 y
      y1 = clampI(Math.floor(latToY(boundsDeg.south)), rows);
    }

    const tiles: TerrainTileRef[] = [];
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        tiles.push({ z: level, x, y, key: `${level}/${x}/${y}` });
      }
    }
    return tiles;
  }

  /** Bounding sphere + world size for a tile (computed once, then cached). */
  private _getVolume(tile: TerrainTileRef): TerrainTileVolume {
    const cached = this._volumes.get(tile.key);
    if (cached) return cached;

    const rect      = this._boundsOf(tile.z, tile.x, tile.y);
    const centerLon = (rect.west + rect.east) / 2.0;
    const centerLat = (rect.south + rect.north) / 2.0;
    const center    = new Cartesian3();
    ecefSurfacePoint(centerLon, centerLat, center);

    let radius = 0.0;
    for (const [lat, lon] of [
      [rect.north, rect.west],
      [rect.north, rect.east],
      [rect.south, rect.west],
      [rect.south, rect.east],
    ] as const) {
      const d = Cartesian3.distance(center, ecefSurfacePoint(lon, lat, new Cartesian3()));
      if (d > radius) radius = d;
    }
    radius *= 1.15; // margin for the plane / horizon tests + terrain relief

    const rad       = Math.PI / 180.0;
    const widthDeg  = (rect.east - rect.west) * rad;
    const heightDeg = (rect.north - rect.south) * rad;
    const worldSize = Math.max(
      widthDeg * Math.cos(centerLat * rad),
      heightDeg
    ) * WGS84_POLAR_RATIO;

    const volume: TerrainTileVolume = { center, radius, worldSize };
    if (this._volumes.size > MAX_VOLUMES) this._volumes.clear();
    this._volumes.set(tile.key, volume);
    return volume;
  }

  /**
   * Extract the 6 view-frustum planes from the viewProj matrix (WebGPU
   * clip space: x,y ∈ [-w, w], z ∈ [0, w]). `values` is column-major, so
   * matrix row `r` is `[v[r], v[4+r], v[8+r], v[12+r]]`.
   */
  private _extractFrustumPlanes(values: Float32Array): Float32Array {
    const p  = this._frustumPlanes;
    const a0 = values[0], a1 = values[4], a2 = values[8],  a3 = values[12]; // row 0
    const b0 = values[1], b1 = values[5], b2 = values[9],  b3 = values[13]; // row 1
    const c0 = values[2], c1 = values[6], c2 = values[10], c3 = values[14]; // row 2
    const d0 = values[3], d1 = values[7], d2 = values[11], d3 = values[15]; // row 3

    const set = (i: number, x: number, y: number, z: number, w: number): void => {
      const len = Math.hypot(x, y, z) || 1.0;
      p[i * 4]     = x / len;
      p[i * 4 + 1] = y / len;
      p[i * 4 + 2] = z / len;
      p[i * 4 + 3] = w / len;
    };

    set(0, d0 + a0, d1 + a1, d2 + a2, d3 + a3); // left   ( x >= -w)
    set(1, d0 - a0, d1 - a1, d2 - a2, d3 - a3); // right  ( x <=  w)
    set(2, d0 + b0, d1 + b1, d2 + b2, d3 + b3); // bottom ( y >= -w)
    set(3, d0 - b0, d1 - b1, d2 - b2, d3 - b3); // top    ( y <=  w)
    set(4, c0,      c1,      c2,      c3     ); // near   ( z >=  0)
    set(5, d0 - c0, d1 - c1, d2 - c2, d3 - c3); // far    ( z <=  w)

    return p;
  }
}

/** @internal Internal quadtree cursor (grid differs from imagery TileKey). */
interface TerrainTileRef {
  z: number;
  x: number;
  y: number;
  key: string;
}

/** @internal Selected tile plus the camera distance used for ordering. */
interface SelectedTerrainTile {
  z: number;
  x: number;
  y: number;
  key: string;
  distance: number;
}

/** @internal _selectTiles 优先队列条目：瓦片引用 + 入队时的 SSE 与距离 + 插入序号。 */
interface SelectQueueEntry {
  tile: TerrainTileRef;
  sse: number;
  distance: number;
  /** 同 SSE 平局打破：按插入先后（FIFO），保证确定性。 */
  seq: number;
}

/**
 * @internal _selectTiles 用的二叉最大堆优先队列：SSE 降序出队，同误差按
 * 插入先后（FIFO）平局比较（同误差谁先入队谁先出队），保证确定性。
 */
class SelectQueue {
  private _a: SelectQueueEntry[] = [];
  private _seq = 0;

  /** 复用前清空（堆数组长度归零、插入序号归零——与每帧新队列的平局顺序逐位一致）。 */
  reset(): void {
    this._a.length = 0;
    this._seq = 0;
  }

  get size(): number {
    return this._a.length;
  }

  /** SSE 降序 + FIFO 平局：a 是否排在 b 前（先出队）。 */
  private _before(a: SelectQueueEntry, b: SelectQueueEntry): boolean {
    return a.sse > b.sse || (a.sse === b.sse && a.seq < b.seq);
  }

  push(tile: TerrainTileRef, sse: number, distance: number): void {
    const e: SelectQueueEntry = { tile, sse, distance, seq: this._seq++ };
    this._a.push(e);
    // 上浮：与父节点比较，父小则换。
    let i = this._a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this._before(e, this._a[p])) {
        this._a[i] = this._a[p];
        i = p;
      } else {
        break;
      }
    }
    this._a[i] = e;
  }

  /** 取出 SSE 最大的条目（队列空返回 undefined）。 */
  pop(): SelectQueueEntry | undefined {
    const top = this._a[0];
    const last = this._a.pop();
    if (this._a.length === 0 || top === last) return top;
    this._a[0] = last as SelectQueueEntry;
    // 下沉：hole 写法（与 push 上浮对称），选更大的孩子换位。
    const e = last as SelectQueueEntry;
    let i = 0;
    for (;;) {
      const l = 2 * i + 1;
      const r = l + 1;
      let m = i;
      if (l < this._a.length && this._before(this._a[l], this._a[m])) m = l;
      if (r < this._a.length && this._before(this._a[r], this._a[m])) m = r;
      if (m === i) break;
      this._a[i] = this._a[m];
      i = m;
    }
    this._a[i] = e;
    // 漏 return 会让所有走下沉路径的 pop（队列剩 ≥2 元素）返回 undefined，
    // 主循环第一轮就退出、选中集恒空——主工作区实测 36 条失败的根因。
    return top;
  }
}

/**
 * 交替合并两个候选表：a0, b0, a1, b1, …，短表耗尽后接长表余下部分（2026-11-30 中间层
 * 祖先与细节轮 1:1 交错发请求用）。`_launchBatch` 按顺序消费到在途上限。
 */
function interleave<T>(a: readonly T[], b: readonly T[]): T[] {
  const out: T[] = [];
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) {
    if (i < a.length) out.push(a[i]);
    if (i < b.length) out.push(b[i]);
  }
  return out;
}

/** @internal Fetch candidate (a selected tile or a coarse-shell ancestor). */
interface FetchCandidate {
  z: number;
  x: number;
  y: number;
  key: string;
}

/**
 * 网格上一个三角形的重心插值高——`_sampleMeshHeight` 的单三角形判定，线性扫描与
 * 格网直查共用这一份算术，两条路径对同一三角形的结果逐位相同。
 *
 * 返回 `null`：裙边墙（含裙边顶点）/ 退化（分母 ≈ 0）/ 点不在容差扩大后的三角形内 /
 * 插值高程非有限。坐标都在瓦片局部（减去 bounds 西南角）。
 *
 * 高程取自 `heights`（高度修改器写入的逐顶点生效高程）；`null` = 未修改，读 `llh`
 * 的高程列——同一套算术，未挂修改器时与直接读 `llh` 逐位相同。
 */
function barycentricMeshHeight(
  llh: Float64Array,
  heights: Float64Array | null,
  indices: ArrayLike<number>,
  skirtStart: number,
  i: number,
  ox: number,
  oy: number,
  px: number,
  py: number,
  epsilon: number,
): number | null {
  const ia = indices[i], ib = indices[i + 1], ic = indices[i + 2];
  if (ia >= skirtStart || ib >= skirtStart || ic >= skirtStart) return null; // skirt wall
  const a = ia * 3;
  const b = ib * 3;
  const c = ic * 3;

  const ax = llh[a] - ox, ay = llh[a + 1] - oy;
  const e0x = llh[b] - ox - ax, e0y = llh[b + 1] - oy - ay;
  const e1x = llh[c] - ox - ax, e1y = llh[c + 1] - oy - ay;
  const v0x = px - ax,          v0y = py - ay;

  const d00 = e0x * e0x + e0y * e0y;
  const d01 = e0x * e1x + e0y * e1y;
  const d11 = e1x * e1x + e1y * e1y;
  const d20 = v0x * e0x + v0y * e0y;
  const d21 = v0x * e1x + v0y * e1y;

  const denom = d00 * d11 - d01 * d01;
  const denomAbs = Math.abs(denom);
  if (denomAbs < 1e-18) return null; // degenerate (skirt wall / pole pinch)

  const u = (d11 * d20 - d01 * d21) / denom;
  const v = (d00 * d21 - d01 * d20) / denom;
  if (u < epsilon || v < epsilon || u + v > 1 - epsilon) return null;

  const ha = heights !== null ? heights[ia] : llh[a + 2];
  const hb = heights !== null ? heights[ib] : llh[b + 2];
  const hc = heights !== null ? heights[ic] : llh[c + 2];
  const h = ha + u * (hb - ha) + v * (hc - ha);
  return Number.isFinite(h) ? h : null;
}

/**
 * 裙边起始下标的防御读取：`skirtVertexStart` 为 [0, vertexCount] 内的整数才采信，
 * 其余（缺省 / NaN / 越界）视为无裙边。
 */
function skirtStartOf(mesh: TerrainMeshData, vertexCount: number): number {
  const start = mesh.skirtVertexStart;
  if (start === undefined || !Number.isInteger(start) || start < 0 || start > vertexCount) {
    return vertexCount;
  }
  return start;
}

/** 两个位置分量相同（NaN 与 NaN 视为相同：源位置非有限的顶点两边都不变）。 */
function sameFloat(a: number, b: number): boolean {
  return a === b || (a !== a && b !== b);
}

/** 两个位置缓冲逐元素相同（NaN 与 NaN 视为相同：源位置非有限的顶点两边都不变）。 */
function samePositions(a: Float32Array | null, b: Float32Array | null): boolean {
  if (a === b) return true;
  if (a === null || b === null || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (!sameFloat(a[i], b[i])) return false;
  }
  return true;
}

/** 瓦片键 `"z/x/y"` 的层级（非法键 → NaN，排序时视作最靠后）。 */
function levelOfKey(key: string): number {
  return Number(key.slice(0, key.indexOf('/')));
}

/** 缝合签名（`"west|east|south|north"`，`-` = 无粗邻居）是否引用了给定瓦片键之一。 */
function signatureReferences(signature: string, keys: ReadonlySet<string>): boolean {
  const parts = signature.split('|');
  for (const part of parts) {
    if (part !== '-' && keys.has(part)) return true;
  }
  return false;
}

/** 两个经纬度矩形（度）是否相交——闭区间，贴边也算。 */
function tileBoundsIntersect(a: TerrainTileBounds, b: TerrainTileBounds): boolean {
  return a.west <= b.east && a.east >= b.west && a.south <= b.north && a.north >= b.south;
}

/** {@link TerrainLayer.refreshHeightModifier} 的 bounds 入参校验（改缓存之前）。 */
function validateRefreshBounds(bounds: TerrainTileBounds): void {
  const { west, south, east, north } = bounds;
  if (
    !Number.isFinite(west) || !Number.isFinite(south) ||
    !Number.isFinite(east) || !Number.isFinite(north)
  ) {
    throw new TypeError(
      `TerrainLayer.refreshHeightModifier: bounds 含非有限数 (west=${west}, south=${south}, east=${east}, north=${north})`
    );
  }
  if (west > east || south > north) {
    throw new RangeError(
      `TerrainLayer.refreshHeightModifier: bounds 需满足 west<=east 且 south<=north ` +
        `(跨 180° 经线的范围请拆成两段)，收到 (west=${west}, south=${south}, east=${east}, north=${north})`
    );
  }
}

/**
 * 裙边顶点 → 地表副本 的映射（{@link TerrainLayer._skirtPartners} 的纯计算部分）：
 * 返回长度 = 裙边顶点数 的数组，`j - skirtStart` 处是裙边顶点 j 的地表副本下标，
 * -1 = 找不到。无裙边的网格返回空数组。
 *
 * 裙边副本 = 地表顶点沿径向下压后的 float32 位置，经纬度与副本只差 float32 舍入
 * （≤ 1e-7 rad ≈ 6e-6°）。候选只取贴边的地表顶点（裙边只可能是它们的副本），每个
 * 裙边顶点在候选里取 (lon, lat) 最近者，且距离须在容差内：容差 = max(瓦片跨度的
 * EDGE_EPSILON 倍, 绝对下限 {@link SKIRT_PARTNER_MIN_TOLERANCE_DEG})——深层级瓦片
 * 跨度很小，相对容差会低于 float32 舍入本身，绝对下限兜住。「最近者」保证密网格下
 * 不会认错邻居（邻居至少隔一个格距，远大于舍入）。复杂度 O(裙边数 × 贴边顶点数)，
 * 65 格网约 6.5 万次、每块网格只算一次。
 */
function buildSkirtPartners(
  llh: Float64Array,
  mesh: TerrainMeshData,
  bounds: TerrainTileBounds
): Int32Array {
  const vertexCount = mesh.positions.length / 3;
  const skirtStart = skirtStartOf(mesh, vertexCount);
  const partners = new Int32Array(vertexCount - skirtStart).fill(-1);
  if (skirtStart >= vertexCount) return partners;

  const tol = Math.max(
    EDGE_EPSILON * Math.max(bounds.east - bounds.west, bounds.north - bounds.south),
    SKIRT_PARTNER_MIN_TOLERANCE_DEG
  );
  const candidates: number[] = [];
  for (let i = 0; i < skirtStart; i++) {
    const lon = llh[i * 3];
    const lat = llh[i * 3 + 1];
    if (
      Math.abs(lon - bounds.west) <= tol || Math.abs(lon - bounds.east) <= tol ||
      Math.abs(lat - bounds.south) <= tol || Math.abs(lat - bounds.north) <= tol
    ) {
      candidates.push(i);
    }
  }
  const tolSq = tol * tol;
  for (let j = skirtStart; j < vertexCount; j++) {
    const lon = llh[j * 3];
    const lat = llh[j * 3 + 1];
    if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;
    let best = -1;
    let bestDistSq = tolSq;
    for (let k = 0; k < candidates.length; k++) {
      const c = candidates[k] * 3;
      const dLon = llh[c] - lon;
      const dLat = llh[c + 1] - lat;
      const distSq = dLon * dLon + dLat * dLat;
      if (distSq <= bestDistSq) {
        bestDistSq = distSq;
        best = candidates[k];
      }
    }
    partners[j - skirtStart] = best;
  }
  return partners;
}

/** @internal Cached mesh plus the metadata height sampling needs. */
interface TerrainCacheEntry {
  key: string;
  z: number;
  x: number;
  y: number;
  /**
   * 生效网格（渲染 / 采样 / 拾取读它）：未挂高度修改器或修改器没改动这块瓦片时
   * 就是 `sourceMesh` 本身；否则是原始网格按修改后高程径向缩放的副本（索引、
   * 裙边起点、格网信息与原始网格共享）。
   */
  mesh: TerrainMeshData;
  /** provider 交付的原始网格（不可变；卸载修改器时 `mesh` 回到它）。 */
  sourceMesh: TerrainMeshData;
  /** Tile bounds in degrees (fast containment test for sampleHeight). */
  bounds: TerrainTileBounds;
  /**
   * Lazily built per-vertex [lonDeg, latDeg, heightM] triplets —— 恒为 `sourceMesh`
   * 的逆变换（经纬度与原始高程），不随修改器改动；修改后的高程在 `modifiedHeights`。
   */
  llh: Float64Array | null;
  /** Lazily built per-boundary triangle lists (crack stitching). */
  edgeTris: EdgeTriangleLists | null;
  /**
   * 高度修改器写入的逐顶点生效高程（米，含裙边）；`null` = 这块瓦片未被修改
   * （采样 / 缝合读 `llh` 的高程列）。
   */
  modifiedHeights: Float64Array | null;
  /**
   * `llh` 是为求修改器而建、此外没人用过：卸载修改器时释放它（下次用到时按原
   * 路径惰性重建），避免只为套修改器给全部缓存瓦片常驻一份逆变换。
   */
  llhOwnedByModifier: boolean;
  /** 裙边顶点 → 地表副本 的映射（惰性、每块网格一次，见 `buildSkirtPartners`）。 */
  skirtPartners: Int32Array | null;
}

/** @internal CPU-side tile bounds used by the culling / LOD tests. */
interface TerrainTileVolume {
  /** Surface point at the tile centre (normalised ECEF, radius ≈ 1). */
  center: Cartesian3;
  /** Bounding-sphere radius around `center` (normalised units). */
  radius: number;
  /** Largest tile edge length (normalised units) for the SSE test. */
  worldSize: number;
}

/** @internal Tile edge names (both schemes count y northward). */
type EdgeDirection = 'west' | 'east' | 'south' | 'north';

/** @internal Resolved stitch source for one tile edge. */
interface StitchNeighbour {
  /** Neighbour mesh to sample heights from; `null` = nothing to stitch against. */
  entry: TerrainCacheEntry | null;
  /**
   * Neighbour boundary facing the edge (edge-strip scan), or `null` when the
   * coarse mesh spans past the shared line (full-mesh scan).
   */
  side: EdgeDirection | null;
}

/** @internal Per-tile stitch result, reused until the neighbour signature changes. */
/**
 * @internal Render-set membership entry (2026-11-04): a tile that is
 * actually rendered, kept through RENDER_MEMBERSHIP_HYSTERESIS_FRAMES of
 * candidate-set absence before it really leaves the render set.
 */
interface MembershipEntry {
  /** The render tile last produced for this key (frozen while missing). */
  tile: TerrainRenderTile;
  /** Consecutive frames this tile has been absent from the candidate set. */
  missingFrames: number;
}

/** @internal Per-tile stitch result, reused until the neighbour signature changes. */
interface StitchCacheEntry {
  signature: string;
  positions: Float32Array | null;
  /**
   * Hysteresis gate state (2026-11-04): the signature currently being
   * counted toward acceptance and how many consecutive frames it has held.
   * Per-tile, so one flapping tile never holds back its neighbours.
   */
  pendingSignature: string | null;
  pendingFrames: number;
}

/** @internal Per-boundary triangle start indices along a tile's four edges. */
interface EdgeTriangleLists {
  west: number[];
  east: number[];
  south: number[];
  north: number[];
}

/** Tile bounds in degrees. */
export interface TerrainTileBounds {
  west: number;
  south: number;
  east: number;
  north: number;
}

/**
 * 地形高度修改器：`(lonDeg, latDeg, baseHeightM) => 修改后高程（米）`。
 *
 * - `lonDeg` / `latDeg`：顶点的经纬度（度，由 provider 网格位置按真 WGS84 椭球逆算）；
 * - `baseHeightM`：provider 网格在该顶点的原始高程（米）；
 * - 返回值：修改后的高程（米）。返回非有限值的顶点保持原始高程（引擎侧有防护，
 *   但那说明修改器有 bug——每次刷新会 `console.warn` 一条计数）。
 *
 * **必须是 (经度, 纬度, 原始高程) 的纯函数**：相邻瓦片在共享边上对同一经纬度要给出
 * 同一高程，缝合与裙边才不开裂；不要在里面积累状态或依赖调用顺序。
 *
 * 挂到 {@link TerrainLayer.setHeightModifier}；现成实现见
 * `src/terrain/TerrainHeightModifier.ts`（压平 / 开挖 / 夸张及其组合）。
 */
export type TerrainHeightModifier = (
  lonDeg: number,
  latDeg: number,
  baseHeightM: number
) => number;

/** 渲染集一次成员变化涉及到的瓦片范围（新增 + 移除，经纬度、度）。 */
export interface RenderSetChange { version: number; bounds: TerrainTileBounds[] }

/**
 * Tile selected for rendering (own mesh, or an ancestor's — see
 * `ancestorLevels`), plus the crack-stitching result for this frame's
 * rendered neighbourhood.
 */
export interface TerrainRenderTile {
  z: number;
  x: number;
  y: number;
  /** Levels between this tile and the mesh actually rendered (0 = own mesh). */
  ancestorLevels: number;
  /**
   * Render positions with edge vertices snapped onto the actually-rendered
   * coarser neighbours (crack stitching). `null` = nothing was snapped; use
   * the mesh positions verbatim. Always a copy — the cached mesh in the LRU
   * is never modified (sampleHeight / picking keep the raw geometry).
   */
  stitchedPositions: Float32Array | null;
  /**
   * Signature of the resolved coarse-neighbour set the stitched positions
   * were computed from (`"westKey|eastKey|southKey|northKey"`, `-` = no
   * coarse neighbour on that edge). Consumers must fold this into geometry
   * cache keys so a changed neighbourhood rebuilds the primitive.
   */
  stitchSignature: string;
}

export interface TerrainLayerOptions {
  /** The terrain source for this layer. */
  provider: TerrainProvider;
  /** Refine tiles while their SSE exceeds this. Default: 2 */
  maximumScreenSpaceError?: number;
  /** Highest level to refine to. Default: provider.maximumLevel */
  maximumLevel?: number;
  /** Quadtree root level. Default: 1 */
  rootLevel?: number;
  /** LRU mesh pool capacity. Default: 2×DEFAULT_MAX_SELECTED_TILES (= 1024) */
  cacheCapacity?: number;
  /** Concurrent fetch cap for this layer. Default: max(10, provider 并发) */
  maxConcurrentRequests?: number;
  /** 每帧细分操作预算（SSE 降序优先队列下，预算满后剩余块直选）。Default: 512（DEFAULT_MAX_SELECTED_TILES） */
  maxSelectedTiles?: number;
  /** Invoked once when a tile mesh arrives (globe rebuilds its primitive). */
  onTileReady?: (z: number, x: number, y: number, mesh: TerrainMeshData) => void;
  /**
   * 渲染集变化日志容量（条），缺省 256（`RENDER_CHANGE_LOG_CAPACITY`）。
   * 只为测试淘汰逻辑而设；生产不要调小——日志被淘汰后贴地方只能按「可能受
   * 影响」重建。
   */
  renderChangeLogCapacity?: number;
}

export interface TerrainLayerStats {
  /** Tiles selected by the last update. */
  selectedTiles: number;
  /** Tiles with a usable (own or ancestor) mesh. */
  renderTiles: number;
  /** Meshes resident in the LRU pool. */
  cachedMeshes: number;
  /** Fetches currently in flight. */
  inFlightRequests: number;
  /** Tiles currently inside the failure retry window (TTL jittered, see terrainFailedExpiry). */
  failedTiles: number;
}

/**
 * SSE 公式「texel 尺寸」分母的缺省采样数：quantized-mesh 的 65×65 格网。
 * 有 tileSampleCount 的 provider（如 LERC 257 格网）按 provider 值取；此常量
 * 作缺省值保留：LocalQuantizedMeshProvider 不声明 → 行为逐位不变。
 */
const TERRAIN_TILE_SIZE = 65;

/** maxSelectedTiles 选项的缺省值（每帧细分预算，防 SSE 爆炸兜底）。 */
const DEFAULT_MAX_SELECTED_TILES = 512;

/**
 * Default LRU mesh pool capacity: 2× the selection cap + 1024. The old value
 * (64) sat far below a full selection (measured: 413 selected tiles at a far
 * camera), so fine tiles were evicted while still selected and re-downloaded
 * — request starvation stretching the render-set climb into tens of seconds of
 * mosaic/void after a camera move. Meshes are CPU vertex data (KB–tens of KB
 * per tile): 2048 entries ≈ 20-100 MB. 2026-11-30：`PINNED_COARSE_LEVEL` 6→10
 * 后免驱逐的中间层祖先多出上百块，容量相应抬高，别让它们挤掉选中瓦片。The working
 * set is guarded by the eviction exemptions in `_putMesh` (render members,
 * in-flight tiles, coarse shells, analysis pins), so raising capacity only
 * widens the evictable tail and cannot reintroduce the 2026-11-04 eviction
 * oscillation.
 */
const DEFAULT_CACHE_CAPACITY = 2 * DEFAULT_MAX_SELECTED_TILES + 1024;

/**
 * Default SSE refine threshold — same "screen pixels per texel" semantics as
 * ImageryLayer (1.0 = texel/pixel parity). Keeps imagery and terrain LOD
 * depth consistent; 2.0 froze selection at the coarse mosaic levels.
 */
const DEFAULT_MAXIMUM_SSE = 1.0;

/** Ancestor levels walked for the parent-mesh fallback. */
const MAX_FALLBACK_LEVELS = 6;

/**
 * 渲染集变化日志容量（条）：每次成员变化记一条，超过后移除最旧的。贴地方按
 * 「自某版本以来的变化范围」判定是否重贴地（{@link TerrainLayer.renderChangesSince}）；
 * 实体每 500 ms 轮询一次，256 条覆盖远超轮询间隔的一段历史，日志被淘汰时
 * 返回 null（按「可能受影响」重建一次），不会漏。
 */
const RENDER_CHANGE_LOG_CAPACITY = 256;

/** 清空渲染集时记下的变化范围：全球（经纬度、度）——任何实体都可能受影响。 */
const GLOBAL_TILE_BOUNDS: TerrainTileBounds = { west: -180, south: -90, east: 180, north: 90 };

/**
 * 案十一（2026-11-01）粗层 mesh pin 层级：z≤PINNED_COARSE_LEVEL 的网格在 LRU 驱逐中
 * 容量豁免（见 `_putMesh`）并被主动预取（见 `_launchRequests` 兜底轮）。
 *
 * 2026-11-30 由 6 抬到 10：此前只有 z≤6 常驻，没 mesh 的 z12 选中瓦片走「最近已缓存
 * 祖先」回退时 z11…z7 祖先在 LRU 抖动下多半不在缓存，回退总落到 z6（280 km 宽、
 * 17×17 点的插值面）——整块画在几百块 z12 子孙下面，山谷被它穿出盖住（14 页中键旋转
 * 实测 24% 像素变化，几何侧已由 terrainCoverageClip 裁掉被盖住的部分）。抬到 z10 后
 * 未被盖住的补丁也是 ~250-500 m 格距的近祖，看着像真地形；z≤10 祖先一个 24 km 机位
 * 约 150-400 块（z6 为几十块），每块几 KB。{@link ROOT_COARSE_LEVEL} = 6 仍是最先发的
 * 根兜底轮（保证任意选中瓦片的 own-or-ancestor 链常驻）。
 */
const PINNED_COARSE_LEVEL = 10;

/** 根兜底轮层级：z≤6 先于一切请求发出（与 MAX_FALLBACK_LEVELS = 6 协调）。 */
const ROOT_COARSE_LEVEL = 6;

/** Cap on the CPU bounding-volume cache. */
const MAX_VOLUMES = 8192;

/**
 * Edge / vertex-group tolerance as a fraction of the tile span. Float32
 * position roundoff puts a vertex ~1e-5 of a span off its exact boundary
 * while the grid spacing is ~1/64 of the span, so anything in between
 * classifies cleanly.
 */
const EDGE_EPSILON = 2e-3;

/**
 * Barycentric tolerance for stitch samples: boundary vertices may sit a
 * float32 hair outside the neighbour's edge triangles, so the stitch scan
 * tolerates points ~0.2 % beyond a triangle (heights extrapolate linearly;
 * the error is negligible). Plain {@link sampleHeight} keeps the strict
 * default of `-1e-6`.
 */
const STITCH_BARYCENTRIC_EPSILON = -2e-3;

/**
 * Barycentric tolerance for plain {@link sampleHeight} queries. Identical
 * rationale as {@link STITCH_BARYCENTRIC_EPSILON}: tile-border vertices
 * back-solved from float32 positions jitter just outside their own edge
 * triangles, so the strict `-1e-6` default made sampleHeight return 0 on
 * border grid nodes (measured on a 65×65 tile: up to 24 nodes per edge).
 * Consumers treat 0 as "no terrain" and clamp to the base ellipsoid —
 * hundreds of metres of error. Heights extrapolate linearly over the tiny
 * tolerance, so interior queries are unaffected.
 */
const SAMPLE_BARYCENTRIC_EPSILON = -2e-3;

/**
 * 裙边 → 地表副本 匹配的绝对容差下限（度）。裙边副本与地表顶点的经纬度只差
 * float32 位置舍入（≤ 约 6e-6°）；容差随瓦片跨度按 {@link EDGE_EPSILON} 缩放，
 * 深层级（z≥16，跨度 < 0.01°）会缩到舍入量级以下，这里兜住。仍远小于任何实际
 * 格网的格距（z17 的 65 格网约 4e-5°）。
 */
const SKIRT_PARTNER_MIN_TOLERANCE_DEG = 3e-5;

/** Cap on the stitch-result cache. */
const STITCH_CACHE_CAPACITY = 512;

/**
 * render-set 成员资格滞回帧数（2026-11-04 复测修复）。渲染集的进与出都
 * 需连续 K 帧一致才生效：mesh 落地晚一帧 / LRU 逐出 / SSE 临界等单帧扰动
 * 不再换人。与 {@link STITCH_HYSTERESIS_FRAMES} 同取 3（实测翻转周期
 * 10-18 ms = 1-2 帧，K=3 覆盖 ≥2 个振荡周期）；真变化（LOD 升降/新瓦片）
 * 只延迟 3 帧 ≈ 50 ms，无感。冷启动（渲染集为空）不滞回，避免开局空地形。
 */
const RENDER_MEMBERSHIP_HYSTERESIS_FRAMES = 3;

/**
 * 缝合签名滞回帧数（2026-11-04）。
 *
 * 一帧 = 一次 render-set 计算。实测（.omc/tmp/probe/framelog_B2.json，静止
 * 机位）：签名在两态间以 10-18 ms 周期翻转，即 1-2 帧就完成一次
 * 「有新候选 → 撤回」。K=3 意味着候选必须连续存活 3 帧才被接受——覆盖至少
 * 2 个完整振荡周期，任何 1-2 帧的瞬态翻转都到不了「接受」这一步。
 *
 * 正常路径的代价：新瓦片到达 / LOD 真切换时签名稳定不变，滞回只延迟 3 帧
 * ≈ 50 ms（60 fps），肉眼无感；首次进入 render-set 的瓦片不受滞回约束
 * （无生效签名可沿用，直接生效）。
 */
const STITCH_HYSTERESIS_FRAMES = 3;

/**
 * 滞回门状态（每个瓦片一份，挂在 `_stitchCache` 条目上）。 */
export interface StitchHysteresisState {
  /** 当前生效的签名；`null` = 该瓦片尚无生效签名（首次进入渲染集）。 */
  effective: string | null;
  /** 正在累计等待接受的候选签名。 */
  pendingSignature: string | null;
  /** 该候选已连续命中的帧数。 */
  pendingFrames: number;
}

/** 滞回门单步的结果。 */
export interface StitchHysteresisStep {
  /** 本帧应上报的生效签名（滞回期间 = 旧签名）。 */
  signature: string;
  /** 是否需要按新签名重算缝合几何。 */
  recompute: boolean;
  /** 更新后的门状态（供下一帧继续累计）。 */
  state: StitchHysteresisState;
}

/**
 * 缝合签名滞回门的一步判定（纯函数，生产路径与单测共用）。
 *
 * - 首次出现（无生效签名）→ 立即接受并要求重算；
 * - 签名未变 → 维持生效签名，清空候选计数，不重算；
 * - 签名变了 → 候选计数 +1；连续命中达到 `frames` 帧才接受（重算），
 *   否则沿用旧生效签名（不重算 → Globe geometryKey 不变 → 不重建 primitive）。
 *
 * 状态由调用方持有（每瓦片一份），因此一个抖动的瓦片不会拖住其它瓦片。
 */
export function stitchHysteresisStep(
  state: StitchHysteresisState,
  frameSignature: string,
  frames: number = STITCH_HYSTERESIS_FRAMES
): StitchHysteresisStep {
  if (state.effective === null) {
    return {
      signature: frameSignature,
      recompute: true,
      state: { effective: frameSignature, pendingSignature: null, pendingFrames: 0 },
    };
  }
  if (state.effective === frameSignature) {
    return {
      signature: state.effective,
      recompute: false,
      state: { effective: state.effective, pendingSignature: null, pendingFrames: 0 },
    };
  }
  const pendingFrames = state.pendingSignature === frameSignature ? state.pendingFrames + 1 : 1;
  if (pendingFrames >= frames) {
    return {
      signature: frameSignature,
      recompute: true,
      state: { effective: frameSignature, pendingSignature: null, pendingFrames: 0 },
    };
  }
  return {
    signature: state.effective,
    recompute: false,
    state: { effective: state.effective, pendingSignature: frameSignature, pendingFrames },
  };
}

/**
 * 分析 pin 允许的最高瓦片层级（pinRegion 前置校验）。粗层 pin 才不会把
 * 渲染视锥需要的精细瓦片挤出缓存池。2026-11-30：PINNED_COARSE_LEVEL 抬到 10 后
 * 「可逐」的层只剩 z≥11，上限同步放到 12（pin 总数另有 MAX_PINNED_TILES 封顶）。
 */
export const MAX_PIN_LEVEL = 12;

/** 分析 pin 的瓦片总数上限（pinRegion 前置校验）。 */
const MAX_PINNED_TILES = 256;

/** Shared "nothing to stitch against" resolution. */
const NO_STITCH_NEIGHBOUR: StitchNeighbour = { entry: null, side: null };

/** `"{z}/{x}/{y}"` render-tile key (same format as the mesh cache keys). */
function renderTileKey(z: number, x: number, y: number): string {
  return `${z}/${x}/${y}`;
}

/** Render-set entry before its stitch result is computed for this frame. */
function emptyRenderTile(z: number, x: number, y: number, ancestorLevels: number): TerrainRenderTile {
  return { z, x, y, ancestorLevels, stitchedPositions: null, stitchSignature: '' };
}

/** WGS84 polar / equatorial ratio (matches EllipsoidGeometry normalisation). */
const WGS84_POLAR_RATIO = 6356752.3142 / 6378137.0;


/** WGS84 semi-major axis (metres). */
const WGS84_SEMI_MAJOR = 6378137.0;

/**
 * Surface point (normalised ECEF, TRUE WGS84 ellipsoid — same formula as
 * `EllipsoidGeometry.createRegion` / `ecefFromLonLatHeight` at h=0:
 * x = n·cosφcosλ, y = n·cosφsinλ, z = n(1−e²)·sinφ).
 */
function ecefSurfacePoint(lonDeg: number, latDeg: number, result: Cartesian3): Cartesian3 {
  const rad    = Math.PI / 180.0;
  const cosLat = Math.cos(latDeg * rad);
  const sinLat = Math.sin(latDeg * rad);
  const e2     = 1.0 - WGS84_POLAR_RATIO * WGS84_POLAR_RATIO;
  const n      = 1.0 / Math.sqrt(1.0 - e2 * sinLat * sinLat);
  result.x = n * cosLat * Math.cos(lonDeg * rad);
  result.y = n * cosLat * Math.sin(lonDeg * rad);
  result.z = n * (1.0 - e2) * sinLat;
  return result;
}

export default TerrainLayer;

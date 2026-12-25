import { TileKey } from './TileKey';
import { ImageryProvider, PLACEHOLDER_TILE } from './ImageryProvider';
import { TileTextureCache, TileTextureCacheStats } from './TileTextureCache';
import { analyseTopRows, readBitmapRowMeans, cropTopRows, MIN_CROP_LEAD_ROWS, CanvasSurface } from './TopRowBlackFill';
import { MipmapGenerator } from '../renderer/MipmapGenerator';
import { Camera } from '../scene/Camera';
import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';
import { validateSseScale } from '../core/AutoQuality';

/**
 * ImageryLayer - One imagery source composited onto the globe, owning the
 * quadtree tile selection for T1.1.
 *
 * Per update (called once per frame by {@link Globe.update}):
 * 1. Quadtree selection from z = {@link ImageryLayer.ROOT_LEVEL} roots:
 *    `sse = (tileWorldSize / tileSize) * viewportHeight / (distance * 2 tan(fov/2))`;
 *    subdivide while `sse > maximumScreenSpaceError` and below max level.
 *    距离不再设公里级下限：`distance` 取相机到瓦片中心的真实距离，只保留
 *    1e-9（≈ 6.4 mm）的防零下限——贴地机位一路细分到 max level，细分只受
 *    `maxLevel` 与 `MAX_SELECTED_TILES` 约束（见 `_selectTiles`）。
 * 2. View-frustum culling (6 planes extracted from the viewProj rows) and
 *    simplified horizon culling (tiles beyond the horizon cone are dropped).
 * 3. Request queue for selected-but-unloaded tiles: deduped, sorted by
 *    distance, bounded in-flight fetches; at most `uploadsPerFrame` texture
 *    uploads per frame (see docs/decisions/0001-tile-texture-pool.md).
 * 4. Ready textures land in the `TileTextureCache`; while a tile's own
 *    texture is missing the caller renders with an ancestor tile's texture
 *    (upsampled via the UV sub-rect).
 * 5. 影像源可能返回 `PLACEHOLDER_TILE`（「此级别下无影像」占位图）：这块
 *    瓦片不上传、不进缓存、不重试，它的父块停止细分（见 `_recordPlaceholder`），
 *    画面停在最后一层真实影像上。
 */
export class ImageryLayer {
  /** Show/hide this layer. */
  show: boolean = true;

  /**
   * Layer opacity in [0, 1]. Reserved for future group-uniform compositing;
   * the current opaque G-Buffer path always renders at full opacity.
   */
  alpha: number = 1.0;

  /** The imagery source backing this layer. */
  readonly provider: ImageryProvider;

  /** Root level the quadtree selection starts from. */
  static readonly ROOT_LEVEL = 2;

  /**
   * Eviction-protection keys for a frame: every selected tile plus its full
   * ancestor chain down to the quadtree root. `resolveTexture` walks exactly
   * that chain for upsampling fallbacks (and terrain draping binds coarse
   * chain members directly at the terrain tile's own level), so a chain
   * member being evicted is every bit as visible as losing a selected tile
   * — see the fourth flicker case (2026-10-23) in `_selectTiles`.
   */
  static renderProtectionKeys(tiles: readonly TileKey[]): Set<string> {
    const keys = new Set<string>();
    for (const tile of tiles) {
      keys.add(tile.key);
      for (let anc = tile.parent(); anc !== null && anc.level >= ImageryLayer.ROOT_LEVEL; anc = anc.parent()) {
        keys.add(anc.key);
      }
    }
    return keys;
  }

  /** Aggregate counters for HUD/debug (selected tiles, cache, queue). */
  get stats(): ImageryLayerStats {
    return {
      selectedTiles:    this._selected.length,
      inFlightRequests: this._inflight.size,
      pendingUploads:   this._uploadQueue.length,
      failedTiles:      this._failed.size,
      placeholderTiles: this._placeholderTiles.size,
      cache:            this._cache.stats,
    };
  }

  /**
   * 选中集合的完成度（P2-18）：每块选中瓦片以自身纹理出图（`own`）、用祖先纹理
   * 凑数（`fallback`）还是无纹理可用（`missing`），加上会改变画面的在途工作计数，
   * 以及汇总判据 `settled`。字段语义见 {@link ImageryLayerCompleteness}。
   *
   * 用途是「完成门」：数据采集 / 回归对拍等到 `settled === true` 再开录，而不是等
   * 「安静」——失败瓦片的 30 s 冷却窗口里没有任何请求发出，静默判据会把还没到位的
   * 瓦片集合误判为加载完成，两次运行凑数的像素不同即留下非确定的纹理差。
   */
  get completeness(): ImageryLayerCompleteness {
    let own = 0;
    let fallback = 0;
    let missing = 0;
    let fallbackLevels = 0;
    for (const entry of this._selected) {
      if (this._cache.has(entry.tile.key)) {
        own++;
        continue;
      }
      const levels = this._fallbackLevels(entry.tile);
      if (levels === 0) {
        missing++;
      } else {
        fallback++;
        fallbackLevels += levels;
      }
    }
    let drapePending = 0;
    for (const key of this._drapeRequests.keys()) {
      if (!this._cache.has(key) && !this._placeholderTiles.has(key)) drapePending++;
    }
    const inFlight = this._inflight.size;
    const pendingUploads = this._uploadQueue.length;
    // 冷却窗口内的失败数：`_failed` 的条目只在再次被请求时才惰性过期，直接取 size
    // 会把早已过期的也算进来（瓦片离开视野后再不被请求，条目就一直在）。
    let failed = 0;
    const nowMs = performance.now();
    for (const failedAt of this._failed.values()) {
      if (nowMs - failedAt <= FAILED_TILE_RETRY_MS) failed++;
    }
    return {
      selected:        this._selected.length,
      own,
      fallback,
      missing,
      fallbackLevels,
      inFlight,
      pendingUploads,
      failed,
      drapePending,
      settled: fallback === 0 && missing === 0 && inFlight === 0 && pendingUploads === 0 && drapePending === 0,
    };
  }

  /** The LRU texture pool backing this layer (exposed for debugging). */
  get textureCache(): TileTextureCache {
    return this._cache;
  }

  /** 全局 SSE 缩放系数（自动画质用）。只放大细分阈值：> 1 选更粗；1 = 构造期阈值（缺省）。 */
  get sseScale(): number { return this._sseScale; }

  /**
   * 设定全局 SSE 缩放系数（自动画质用）。只放大细分阈值：> 1 选更粗；1 = 构造期阈值
   * （缺省）。幂等——值不变不写（Globe 每帧重下发，含合成层重建后的重下发）。
   * 下一次 {@link update} 重选即生效（选层每次调用无条件重算，不需要额外失效逻辑）。
   * 注意 {@link screenSpaceErrorLevel} 的阈值是调用方入参（地形披覆传
   * `Globe.terrainDrapingScreenSpaceError × 本系数`），不受本字段直接影响。
   * @throws RangeError 非有限或 ≤ 0。
   */
  setSseScale(v: number): void {
    const s = validateSseScale(v); // 非有限或 ≤ 0 → RangeError
    if (s !== this._sseScale) this._sseScale = s;
  }

  private readonly _cache: TileTextureCache;
  /**
   * 栅格 → 纹理 mip 链生成器（内部按 device 缓存 blit 管线 / 采样器）。`disposeGpu()` 时整体换新，
   * 丢掉旧 device 的缓存条目（否则旧 GPUDevice 及其管线被 Map 的强引用留住）。
   */
  private _mipmapGenerator = new MipmapGenerator();
  private readonly _maximumScreenSpaceError: number;
  /**
   * 全局 SSE 缩放系数（自动画质用）：选层比较阈值 = `_maximumScreenSpaceError × _sseScale`。
   * 只放大比较阈值、不动 SSE 本身——系数为 1 时 `x × 1` 精确，缺省路径逐位不变；
   * > 1 选更粗。由 {@link import('../scene/Globe').Globe.sseScale} 下发（含成员层与
   * 合成层），本层不自己决定何时变。
   */
  private _sseScale = 1;
  private readonly _maximumLevel: number;
  private readonly _uploadsPerFrame: number;
  private readonly _maxConcurrentRequests: number;

  /** Last selection result with camera distance (for request ordering). */
  private _selected: SelectedTile[] = [];

  /** Keys with a fetch in progress (dedup guard). */
  private _inflight = new Set<string>();

  /** Bitmaps fetched but not yet uploaded to the GPU, upload-ordered. */
  private _uploadQueue: UploadItem[] = [];
  /**
   * `_uploadQueue` 里位图所属的 key（请求去重用）。位图落地后 key 已离开 `_inflight`
   * 但还没进缓存（要等 `_flushUploads`），而 `update()` 里 `_launchRequests` 先于
   * `_flushUploads` 跑——不按它去重，每块瓦片都会在排队期间被再请求一次，第二张位图
   * 上传时 `put(key, 新纹理)` 替换第一张（旧纹理排队销毁）：流送期每块瓦片都白请求
   * 一次、换一次纹理（2026-11-29 地形多纹理 "Destroyed texture used in a submit"
   * 排查时定位；多纹理侧已另按纹理身份 rebind，这里把重复请求本身堵掉）。
   */
  private _uploadQueueKeys = new Set<string>();

  /** Keys whose fetch failed, → failure timestamp (ms); retried after FAILED_TILE_RETRY_MS. */
  private _failed = new Map<string, number>();

  /**
   * 影像源返回过 {@link PLACEHOLDER_TILE} 的瓦片 key：不上传、不进缓存、不再
   * 请求（占位是数据事实，不是重试就能恢复的瞬时故障）。见 `_recordPlaceholder`。
   */
  private _placeholderTiles = new Set<string>();

  /**
   * 「往下没有数据」的父瓦片 key：至少一个子块返回过占位哨兵，`_selectTiles`
   * 不再细分它们——画面用的是父块自己的纹理（或更上一级祖先的）。
   */
  private _noDataBeyond = new Set<string>();

  /** CPU-side tile bounding volumes, keyed by tile key. */
  private _volumes = new Map<string, TileVolume>();

  /**
   * 地形多纹理披覆想要的子瓦片（见 {@link ensureTiles}）：key → 子瓦片与优先级。
   * 整批替换；`_launchRequests` 每帧从中发射，驻留 / 占位后剔除。
   */
  private _drapeRequests = new Map<string, { tile: TileKey; priority: number }>();

  /** Frustum planes (a, b, c, d) × 6, normalised, refreshed per update. */
  private readonly _frustumPlanes = new Float32Array(24);

  // ── 稳态快路径守卫（P1）与逐帧复用缓冲（P2，2026-12-19）──────────────────
  //
  // 快路径（`update` 开头）：相机/配置指纹、纹理缓存代数、状态版本号、失败冷却表
  // 都不变时，选层结果、保护集、请求发射全部可以证明是空操作——整段跳过（连字符串
  // 都不拼）。守卫任何一项不成立都回落到与旧实现逐位等价的慢路径。守卫完整性
  // 红-proof 与保护集对拍见 tests/imagery/imageryLayerFastPath.spec.ts。

  /** 指纹：上一帧的 viewProjectionMatrix（16×f32，列主序）。 */
  private readonly _fpViewProj = new Float32Array(16);
  /**
   * 指纹：上一帧的相机位置（x/y/z，f64）。选层用 f64 相机位置算距离/地平线，
   * f32 的 viewProjection 盖不住它的末位差异，所以单独取 f64 快照。
   */
  private readonly _fpCamPos = new Float64Array(3);
  /** 指纹：上一帧的视口高度（SSE 的像素高度项）。 */
  private _fpViewportHeight = Number.NaN;
  /** 指纹：上一帧的纵向半视场角正切（`Camera.tanHalfFovXY(...).y`，SSE 的 fov 项）。 */
  private _fpTanHalfFovY = Number.NaN;
  /** 指纹：上一帧的全局 SSE 系数（`setSseScale`，缩放细分比较阈值）。 */
  private _fpSseScale = Number.NaN;
  /** 指纹：上一帧的构造期细分阈值（只读字段，纳入指纹是防未来改为可变字段的护栏）。 */
  private _fpMaxSse = Number.NaN;
  /** 指纹：上一帧的层级上限（只读字段，同上）。 */
  private _fpMaximumLevel = Number.NaN;
  /** 指纹：上一帧的 provider 引用。 */
  private _fpProvider: ImageryProvider | null = null;
  /** 指纹：上一帧的 provider.tileSize 取值（provider 内部可变时也能察觉）。 */
  private _fpProviderTileSize = Number.NaN;
  /** 指纹：上一帧的 provider.maximumLevel 取值（同上）。 */
  private _fpProviderMaxLevel = Number.NaN;

  /**
   * 状态版本号：会被选层 / 请求 / 上传路径读取的异步状态（`_inflight`、
   * `_uploadQueueKeys`、`_failed`、`_placeholderTiles`、`_noDataBeyond`、
   * `_drapeRequests`）在**任何位置**发生增删改就 +1（含 `requestTile` 的异步回调、
   * 隐藏层预热路径、销毁清表）。单调递增——两次 update 之间值不变即「状态逐位未变」。
   */
  private _stateVersion = 0;
  /** 选层相关状态版本号（`_placeholderTiles` / `_noDataBeyond`）：变了才重选层与保护集。 */
  private _noDataVersion = 0;
  /** 慢路径上次结束时观察到的 `_stateVersion`（初始 -1：首帧必走慢路径）。 */
  private _stateSeen = -1;
  /** 慢路径上次结束时观察到的纹理缓存代数（`TileTextureCache.generation`；初始 -1）。 */
  private _generationSeen = -1;
  /** 慢路径上次结束时观察到的 `_noDataVersion`（初始 -1）。 */
  private _noDataSeen = -1;

  /** 相机方向 scratch（`_selectTiles` 复用，避免每帧 `new Cartesian3()`）。 */
  private readonly _camDir = new Cartesian3();
  /** `_selectTiles` 的显式栈（P2：数组原地复用，`length = 0` 重填）。 */
  private readonly _stack: TileKey[] = [];
  /** 四叉树根块（按 rootLevel 缓存：`TileKey` 不可变，坐标确定）。 */
  private _roots: TileKey[] | null = null;
  /** `_roots` 对应的 rootLevel。 */
  private _rootsLevel = -1;
  /** `tile.children()` 结果按 key 缓存（P2：子块坐标由父块确定，与重算逐位等价）。 */
  private readonly _children = new Map<string, TileKey[]>();
  /** `_launchRequests` 的请求队列与去重集（P2：实例字段原地复用）。 */
  private readonly _requestQueue: SelectedTile[] = [];
  private readonly _requestSeen = new Set<string>();
  /**
   * 保护集缓存（P1：保护域 = selected ∪ 各自到 `ROOT_LEVEL` 的祖先链，只依赖
   * `_selected`）。选层重算时原地重填；选层不变的帧沿用同一 Set 实例且不再调用
   * `TileTextureCache.protectRenderSet`（缓存里的 `_renderProtected` 仍是同一份键集）。
   */
  private readonly _protectionKeys = new Set<string>();

  private _sampler: GPUSampler | null = null;
  private _destroyed = false;

  constructor(options: ImageryLayerOptions) {
    this.provider                 = options.provider;
    this.show                     = options.show ?? true;
    this.alpha                    = options.alpha ?? 1.0;
    this._maximumScreenSpaceError = options.maximumScreenSpaceError ?? DEFAULT_MAXIMUM_SSE;
    this._maximumLevel            = options.maximumLevel ?? options.provider.maximumLevel;
    this._uploadsPerFrame         = options.uploadsPerFrame ?? UPLOADS_PER_FRAME;
    this._maxConcurrentRequests   = options.maxConcurrentRequests ?? 10;
    this._cache                   = new TileTextureCache({ capacity: options.textureCacheCapacity ?? 200 });
  }

  /**
   * One frame of work: reselect tiles, launch bounded requests, upload at
   * most `uploadsPerFrame` textures.
   *
   * 稳态快路径（P1，2026-12-19）：相机/配置指纹、纹理缓存代数
   * （`TileTextureCache.generation`）、异步状态版本号（`_stateVersion`）都没变、
   * 且失败冷却表为空时，选层 / 渲染集保护 / 请求发射全部可以证明是空操作——
   * 整段跳过（零分配），只保留逐帧必做的 `onFrameEnd` 与 `_flushUploads`。
   * 守卫任何一项不成立（相机 / 视口 / SSE 系数 / provider 变化、纹理进出缓存、
   * 请求 / 占位 / 披覆 / 失败状态变化）都回落慢路径：重选层与重发射请求与旧
   * 实现逐位等价。隐藏层不走快路径（`!show` 分支原样保留）。
   */
  update(device: GPUDevice, camera: Camera, viewportHeight: number): void {
    // Drain the deferred texture-destroy queue first: entries have now been
    // untouched for 2 full frames (their referencing command buffers have all
    // been submitted), so destroying them here — before this frame's encode —
    // can no longer invalidate a submit.
    this._cache.onFrameEnd();

    if (this._destroyed) return;

    if (!this.show) {
      // Hidden layers stay warm at the root level: without this a layer that
      // has been hidden since page load owns zero textures, so the moment it
      // becomes visible the entire globe is a hole until its first tiles
      // arrive (a slow provider shows a full-screen hole for seconds).
      this._warmRootTiles();
      this._flushUploads(device);
      return;
    }

    // ── 稳态快路径守卫 ────────────────────────────────────────────────────
    // 选层输出只依赖指纹 + `_noDataBeyond`（占位停细分集）；请求发射还依赖缓存
    // 驻留（generation）与在途 / 排队 / 占位 / 失败 / 披覆状态（`_stateVersion`）。
    // 失败冷却表非空时不能跳：30 s 重试窗口是时间相关的，过期与重试必须由慢路径
    // 的 `_isFailed` 惰性判定驱动（见 `_purgeExpiredFailed`）。
    const fingerprintChanged = this._fingerprintChanged(camera, viewportHeight);
    const generationChanged = this._cache.generation !== this._generationSeen;
    const stateChanged = this._stateVersion !== this._stateSeen;
    if (!fingerprintChanged && !generationChanged && !stateChanged && this._failed.size === 0) {
      // 可证明无操作：`_selected` / `_protectionKeys` / 请求发射全部沿用上帧结果。
      // 排队中的位图仍按上传预算推进（上传进缓存会 bump generation，下一帧自动转慢路径）。
      this._flushUploads(device);
      return;
    }

    // ── 慢路径（与旧实现逐位等价）─────────────────────────────────────────
    // 失败冷却表簿记：清出已过期的条目（语义透明——过期条目在任何检查里都表现为
    // 「未失败」，见 `_isFailed`；同时让冷却全部结束后的稳态能重新命中快路径）。
    if (this._failed.size > 0) this._purgeExpiredFailed();

    const noDataChanged = this._noDataVersion !== this._noDataSeen;
    if (fingerprintChanged || noDataChanged) {
      this._selectTiles(camera, viewportHeight);

      // Render-set eviction guard (2026-10-22 flicker fix): a wide view can
      // select more tiles than the texture-cache capacity — without protection
      // every incoming texture evicts a SELECTED tile, whose primitive is then
      // dropped (or terrain draping falls back to the 1×1 placeholder) until
      // refetch lands: an endless evict→refetch→rebuild flicker loop.
      //
      // 2026-10-23 (fourth flicker case): the guard must ALSO cover each
      // selected tile's ancestor chain — terrain draping binds coarse tiles at
      // the terrain tile's own level, which drops out of `selected` once the
      // camera zooms past it. On texture pressure those sources were evicted
      // continuously (~0.5 evictions/frame measured) and the draping primitive
      // flashed the 1×1 placeholder through every refetch window. Selected
      // tiles + their chains are budget-exempt; capacity still bounds prefetch.
      //
      // P1：保护集只依赖 `_selected`，选层重算时原地重填；选层不变的帧
      // （仅缓存代数 / 请求状态在变）缓存里的 `_renderProtected` 仍是同一份
      // 键集，跳过这次整表替换（语义不变，省掉每帧 ~1 万次 Set 写）。
      this._rebuildProtectionKeys();
      this._cache.protectRenderSet(this._protectionKeys);
      this._noDataSeen = this._noDataVersion;
    }

    this._launchRequests();
    this._flushUploads(device);

    this._stateSeen = this._stateVersion;
    this._generationSeen = this._cache.generation;
  }

  /** The tiles selected by the last {@link update} (unsorted, culled set). */
  get selectedTiles(): readonly TileKey[] {
    return this._selected.map(entry => entry.tile);
  }

  /**
   * Zero-allocation comparison: whether the selected tiles match the flat
   * coordinate array `coords` (3 numbers per tile: level, x, y; same order as
   * {@link selectedTiles}). Used by Globe's per-frame steady-state guard so it
   * does not allocate a mapped array every frame.
   */
  selectedTilesMatch(coords: ArrayLike<number>): boolean {
    const sel = this._selected;
    if (sel.length * 3 !== coords.length) return false;
    for (let i = 0; i < sel.length; i++) {
      const tile = sel[i].tile;
      const o = i * 3;
      if (tile.level !== coords[o] || tile.x !== coords[o + 1] || tile.y !== coords[o + 2]) return false;
    }
    return true;
  }

  /**
   * Best available texture for a tile: its own, or the nearest loaded
   * ancestor's (upsampling fallback). The returned `ancestorLevels` tells the
   * caller which UV sub-rect of the texture covers this tile
   * (`u = x / 2^ancestorLevels … (x+1) / 2^ancestorLevels`).
   */
  resolveTexture(tile: TileKey): ResolvedTileTexture | null {
    if (this._destroyed) return null;

    // `has()` first so the per-frame polling of not-yet-loaded tiles does
    // not pollute the cache hit/miss statistics; `get()` on a hit refreshes
    // LRU recency (keeping selected tiles resident).
    const ownKey = tile.key;
    if (this._cache.has(ownKey)) {
      const own = this._cache.get(ownKey);
      if (own) return { texture: own, ancestorLevels: 0 };
    }

    // P2：祖先链游走改用坐标算术拼父键（`"{level}/{x}/{y}"`，父块
    // `(level-1, x>>1, y>>1)`，与 `TileKey.parent()` 逐位一致），不分配 `TileKey`
    // 对象；步数上限与旧实现同式（`MAX_FALLBACK_LEVELS` 与到 `ROOT_LEVEL` 的级差取大）。
    const maxLevels = Math.max(MAX_FALLBACK_LEVELS, tile.level - ImageryLayer.ROOT_LEVEL);
    let level = tile.level - 1;
    let x = tile.x >> 1;
    let y = tile.y >> 1;
    for (let levels = 1; level >= 0 && levels <= maxLevels; levels++, level--, x >>= 1, y >>= 1) {
      const ancestorKey = `${level}/${x}/${y}`;
      if (this._cache.has(ancestorKey)) {
        const texture = this._cache.get(ancestorKey);
        if (texture) return { texture, ancestorLevels: levels };
      }
    }
    return null;
  }

  /**
   * 按本层四叉树的**同一 SSE 公式**与阈值 `threshold`，`tile` 中心处「选层会停下的
   * 叶子层级」：`tile` 自身的 SSE 记 sse₀，每往下一级纹素尺寸减半（SSE 减半），
   * 停在首个 sse₀ / 2^k ≤ threshold 的层级 = tile.level + ceil(log2(sse₀ / threshold))；
   * sse₀ ≤ threshold 时就是 tile.level。上限 = 本层 maximumLevel（与 `_selectTiles` 同）。
   *
   * 地形多纹理披覆用它判定每块地形的绑定层级（Globe.drapeLevel 再夹到
   * [地形层级, 地形层级 + 2]）——与平面影像壳同一公式（`tileScreenSpaceError`），
   * 不另抄一份。`threshold` = Globe.terrainDrapingScreenSpaceError（缺省 0.5 像素/纹素）。
   * 不做视锥 / 地平线裁剪，也不看 `_noDataBeyond`（占位图哨兵由请求侧处理）。
   */
  screenSpaceErrorLevel(tile: TileKey, camera: Camera, viewportHeight: number, threshold: number): number {
    const volume = this._getVolume(tile);
    const distance = Math.max(Cartesian3.distance(camera.position, volume.center), 1e-9);
    const sse = tileScreenSpaceError(
      volume.worldSize, this.provider.tileSize, distance, viewportHeight,
      Camera.tanHalfFovXY(camera.frustum.fov, camera.frustum.aspectRatio).y);
    const maxLevel = Math.min(this._maximumLevel, this.provider.maximumLevel);
    // `!(sse > threshold)`：sse 非有限时也落回自身层级，不产生 NaN 层级
    if (!(sse > threshold)) return Math.min(tile.level, maxLevel);
    const k = Math.ceil(Math.log2(sse / threshold));
    return Math.min(tile.level + k, maxLevel);
  }

  /**
   * 地形多纹理披覆的子瓦片请求（Globe 每次重新解析 drape 槽位后调一次，整批替换）：
   * 进入与平面壳同一套请求队列 `_launchRequests`——去重 / 在途上限 / 失败退避 /
   * 占位哨兵全部沿用；排序优先级 = `priority`（地形瓦片的相机距离）+
   * DRAPE_REQUEST_PENALTY，排在平面壳自身选择与祖先链之后，彼此按距离近→远。
   * 未重新解析的帧沿用上一批（Globe 静止时整帧跳过解析，请求照常推进）；
   * 已驻留 / 占位的键在下一次发射时剔除（终态），失败键留到退避窗口过后重试。
   */
  ensureTiles(requests: Iterable<{ tile: TileKey; priority: number }>): void {
    this._drapeRequests.clear();
    for (const item of requests) {
      if (!this._drapeRequests.has(item.tile.key)) {
        this._drapeRequests.set(item.tile.key, { tile: item.tile, priority: item.priority });
      }
    }
    // 整批替换 = 请求状态变化：下一帧必须走慢路径让 `_launchRequests` 看到新清单
    this._stateVersion++;
  }

  /** Shared clamp-to-edge trilinear sampler for this layer's tile textures. */
  getSampler(device: GPUDevice): GPUSampler {
    if (this._sampler === null) {
      this._sampler = device.createSampler({
        minFilter:     'linear',
        magFilter:     'linear',
        mipmapFilter:  'linear',
        addressModeU:  'clamp-to-edge',
        addressModeV:  'clamp-to-edge',
        // 2026-11-28 对齐 CesiumJS（默认硬件上限）从 4 提到 16，依据 eval-vs-cesium + drape-resolution-design 第零步；仍 ≤ WebGPU 上限 16。
        maxAnisotropy: 16,
      });
    }
    return this._sampler;
  }

  /** Release GPU textures and stop all activity. In-flight fetches drain to no-ops. */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._cache.clear();
    for (const item of this._uploadQueue) {
      if ('close' in item.bitmap) item.bitmap.close();
    }
    this._uploadQueue.length = 0;
    this._uploadQueueKeys.clear();
    this._selected = [];
    this._inflight.clear();
    this._failed.clear();
    this._placeholderTiles.clear();
    this._noDataBeyond.clear();
    this._volumes.clear();
    this._drapeRequests.clear();
    // 清表 = 状态变化（销毁后 update 提前返回；版本号 + 清复用缓冲是卫生护栏）
    this._stateVersion++;
    this._noDataVersion++;
    this._children.clear();
    this._stack.length = 0;
    this._requestQueue.length = 0;
    this._requestSeen.clear();
    this._protectionKeys.clear();
  }

  /**
   * 释放本层全部 GPU 资源与失效状态、但保留 CPU 配置与 provider（`device.lost` 原地恢复用，
   * 见 `Scene.recover()`）：销毁纹理缓存（含延迟销毁队列）、关闭并清空待上传位图队列、
   * 清空选层 / 在途请求 / 披覆请求 / 采样器，并让指纹与缓存代数失效——恢复后首次 `update`
   * 必走慢路径重新选层、从 provider 重新拉取瓦片。
   *
   * 不置 `_destroyed`：本层对象在恢复后继续工作。CPU 派生的缓存（`_volumes` / `_roots` /
   * `_children`）与 provider 数据事实（`_placeholderTiles` / `_noDataBeyond` / `_failed`）
   * 保留。
   */
  disposeGpu(): void {
    if (this._destroyed) return;
    this._cache.clear();
    for (const item of this._uploadQueue) {
      if ('close' in item.bitmap) item.bitmap.close();
    }
    this._uploadQueue.length = 0;
    this._uploadQueueKeys.clear();
    this._selected = [];
    this._inflight.clear();
    this._drapeRequests.clear();
    this._protectionKeys.clear();
    this._sampler = null;
    this._mipmapGenerator = new MipmapGenerator();
    // 指纹失效（provider 恒非 null → 下次 update 必判定为变化）：`_selected` 已清空，必须重选
    // 层，不能靠「指纹未变」沿用快路径 / 慢路径的选层未变早退。
    this._fpProvider = null;
    this._stateVersion++;
    this._noDataVersion++;
    this._stateSeen = -1;
    this._generationSeen = -1;
    this._noDataSeen = -1;
  }

  // ── Private ────────────────────────────────────────────────────────────────

  /**
   * 相机 / 配置指纹比对（P1 守卫）：与上一帧保存的指纹逐项比较，有任一差异即把
   * 新值写回指纹并返回 true（慢路径重选层）。`viewProjectionMatrix` / 相机位置 /
   * 纵向半视场角决定视锥裁剪、地平线裁剪与 SSE；`viewportHeight` / `sseScale` /
   * 细分阈值 / 层级上限 / provider（引用 + `tileSize` 与 `maximumLevel` 标量快照）
   * 决定细分与请求元数据。NaN 与任何值不等（含自身）→ 首帧或异常输入必走慢路径。
   */
  private _fingerprintChanged(camera: Camera, viewportHeight: number): boolean {
    const m = camera.viewProjectionMatrix.values;
    const fp = this._fpViewProj;
    let changed = false;
    for (let i = 0; i < 16; i++) {
      if (fp[i] !== m[i]) {
        changed = true;
        break;
      }
    }
    if (changed) fp.set(m);

    const p = camera.position;
    const fpPos = this._fpCamPos;
    if (fpPos[0] !== p.x || fpPos[1] !== p.y || fpPos[2] !== p.z) {
      changed = true;
      fpPos[0] = p.x;
      fpPos[1] = p.y;
      fpPos[2] = p.z;
    }

    const tanHalfFovY = Camera.tanHalfFovXY(camera.frustum.fov, camera.frustum.aspectRatio).y;
    if (tanHalfFovY !== this._fpTanHalfFovY) {
      changed = true;
      this._fpTanHalfFovY = tanHalfFovY;
    }

    if (viewportHeight !== this._fpViewportHeight) {
      changed = true;
      this._fpViewportHeight = viewportHeight;
    }

    if (this._sseScale !== this._fpSseScale) {
      changed = true;
      this._fpSseScale = this._sseScale;
    }

    if (this._maximumScreenSpaceError !== this._fpMaxSse) {
      changed = true;
      this._fpMaxSse = this._maximumScreenSpaceError;
    }

    if (this._maximumLevel !== this._fpMaximumLevel) {
      changed = true;
      this._fpMaximumLevel = this._maximumLevel;
    }

    if (this.provider !== this._fpProvider) {
      changed = true;
      this._fpProvider = this.provider;
    }

    if (this.provider.tileSize !== this._fpProviderTileSize) {
      changed = true;
      this._fpProviderTileSize = this.provider.tileSize;
    }

    if (this.provider.maximumLevel !== this._fpProviderMaxLevel) {
      changed = true;
      this._fpProviderMaxLevel = this.provider.maximumLevel;
    }

    return changed;
  }

  /**
   * 清出 `_failed` 里已过 `FAILED_TILE_RETRY_MS` 冷却窗口的条目（慢路径开头调）。
   * 语义透明：过期条目在任何检查里都表现为「未失败」——`_isFailed` 命中过期会删掉
   * 并返回 false，`completeness.failed` 也只数窗口内的（`stats.failedTiles` 仍是整张
   * 表大小，只是清表时机提前到下一帧慢路径）。作用有二：未再被选中的过期条目不会
   * 永久残留在表里；冷却全部结束后稳态能重新命中快路径（守卫要求 `_failed.size === 0`）。
   */
  private _purgeExpiredFailed(): void {
    const nowMs = performance.now();
    for (const [key, failedAt] of this._failed) {
      if (nowMs - failedAt > FAILED_TILE_RETRY_MS) {
        // 迭代中删除当前条目对 JS Map 是安全的（规范保证）
        this._failed.delete(key);
        this._stateVersion++;
      }
    }
  }

  /** 四叉树根块（按 rootLevel 缓存；`TileKey` 不可变，与逐帧 `new` 逐位等价）。 */
  private _rootsFor(rootLevel: number): readonly TileKey[] {
    if (this._roots !== null && this._rootsLevel === rootLevel) return this._roots;
    const roots: TileKey[] = [];
    const rootCount = 2 ** rootLevel;
    for (let y = 0; y < rootCount; y++) {
      for (let x = 0; x < rootCount; x++) {
        roots.push(new TileKey(rootLevel, x, y));
      }
    }
    this._roots = roots;
    this._rootsLevel = rootLevel;
    return roots;
  }

  /**
   * `tile.children()` 的按 key 缓存（P2）：子块坐标由父块确定，缓存与重算逐位
   * 等价；条目上限沿用 `MAX_VOLUMES`，超限整表清空（与 `_getVolume` 同策略）。
   */
  private _childrenOf(tile: TileKey): readonly TileKey[] {
    const cached = this._children.get(tile.key);
    if (cached !== undefined) return cached;
    const kids = tile.children();
    if (this._children.size > MAX_VOLUMES) this._children.clear();
    this._children.set(tile.key, kids);
    return kids;
  }

  /**
   * 重填保护集缓存 `_protectionKeys`：每个选中瓦片自身 + 一直到 `ROOT_LEVEL`
   * （含）的祖先链——与公开静态 {@link ImageryLayer.renderProtectionKeys} 逐键
   * 等价（单测对拍）。这里用坐标算术拼父键（`"{level}/{x}/{y}"`，父块
   * `(level-1, x>>1, y>>1)`，与 `TileKey.parent()` 逐位一致），不分配 `TileKey`，
   * 并复用同一个 Set 实例（选层不变的帧零分配）。
   */
  private _rebuildProtectionKeys(): void {
    const keys = this._protectionKeys;
    keys.clear();
    for (const entry of this._selected) {
      const tile = entry.tile;
      keys.add(tile.key);
      let level = tile.level - 1;
      let x = tile.x >> 1;
      let y = tile.y >> 1;
      for (; level >= ImageryLayer.ROOT_LEVEL; level--, x >>= 1, y >>= 1) {
        keys.add(`${level}/${x}/${y}`);
      }
    }
  }

  /**
   * 选中瓦片的祖先链（到 `ROOT_LEVEL` 含）是否全部已驻留（P2 早退）：
   * `_launchRequests` 的祖先预取循环只在「未缓存且可请求」的祖先入队，全部缓存时
   * 逐级 `has()` 后什么也不做——先用坐标算术拼父键确认「全部缓存」，是则整段跳过
   * （不分配 `TileKey`）；否则走原循环。
   */
  private _ancestorsAllCached(tile: TileKey): boolean {
    let level = tile.level - 1;
    let x = tile.x >> 1;
    let y = tile.y >> 1;
    for (; level >= ImageryLayer.ROOT_LEVEL; level--, x >>= 1, y >>= 1) {
      if (!this._cache.has(`${level}/${x}/${y}`)) return false;
    }
    return true;
  }

  /**
   * Quadtree selection with view-frustum and horizon culling, iterative
   * (explicit stack) so depth never blows the call stack at high levels.
   *
   * SSE semantics here are "screen pixels covered by one texel":
   * `(worldSize / tileSize) · viewportHeight / (2·distance·tan(fov/2))`.
   * A value of 1.0 = texel-per-pixel parity, so the refine threshold of
   * DEFAULT_MAXIMUM_SSE refines until tiles are sampled at 1:1 density.
   */
  private _selectTiles(camera: Camera, viewportHeight: number): void {
    const planes  = this._extractFrustumPlanes(camera.viewProjectionMatrix.values);
    const camPos  = camera.position;
    const camDir  = Cartesian3.normalize(camPos, this._camDir);
    const camDist = Cartesian3.magnitude(camPos);

    // Horizon cone: surface points P stay visible while
    // dot(normalize(P), camDir) >= cos(θh), with cos(θh) = R / |cam|.
    // R is the LOCAL ellipsoid-surface radius at the camera's latitude, not
    // the equatorial 1.0: at mid-latitude the WGS84 surface norm is < 1
    // (0.99914 at lat 30.5°), so with R = 1 a low-altitude camera (|cam|
    // below 1.0 + ε) collapsed the cone to a razor sliver and culled every
    // tile beyond ~one tile width of the camera's nadir — the entire ground
    // vanished from low-altitude oblique views (W4 SensorCam depth defect:
    // ground pixels read the depth clear value / skirt walls).
    Cartesian3.multiplyByScalar(camPos, Cartographic.EARTH_SCALE, _scratchEcefM);
    const camHeight = Cartographic.fromCartesian(_scratchEcefM, _scratchCarto).height;
    const heightEff = Math.max(camHeight, 1e-7);
    const surfaceR = Math.max(camDist - heightEff, 0.9);
    const horizonCos = Math.min(1.0, surfaceR / Math.max(camDist, surfaceR));
    const horizonSin = Math.sqrt(Math.max(0.0, 1.0 - horizonCos * horizonCos));

    const maxLevel   = Math.min(this._maximumLevel, this.provider.maximumLevel);
    const rootLevel  = Math.min(ImageryLayer.ROOT_LEVEL, maxLevel);
    // 纵向半视场角（Cesium 规则：frustum.fov 作用于宽高较大边，宽屏下是横向角）
    const tanHalfFov = Camera.tanHalfFovXY(camera.frustum.fov, camera.frustum.aspectRatio).y;

    // P2 复用：`_selected` 原地清空重填（外部只经 `selectedTiles` 拷贝读）；
    // 显式栈与根块数组同样复用 / 缓存（`TileKey` 不可变，坐标确定）。
    const selected = this._selected;
    selected.length = 0;
    const stack = this._stack;
    stack.length = 0;

    for (const root of this._rootsFor(rootLevel)) stack.push(root);

    while (stack.length > 0) {
      const tile   = stack.pop() as TileKey;
      const volume = this._getVolume(tile);

      // ── View-frustum culling (6 planes) ────────────────────────────────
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
      if (outside) continue;

      // ── Horizon culling (simplified cone test with tile angular margin) ─
      const centerLen = Cartesian3.magnitude(volume.center);
      const facingDot = Cartesian3.dot(volume.center, camDir) / Math.max(centerLen, 1e-9);
      const sinAngle  = Math.min(0.99, volume.radius);
      const cosAngle  = Math.sqrt(Math.max(0.0, 1.0 - sinAngle * sinAngle));
      if (facingDot < horizonCos * cosAngle - horizonSin * sinAngle) continue;

      // ── Screen-space error refinement ──────────────────────────────────
      // 距离下限只防零 / 防无穷大：1e-9（归一化，≈ 6.4 mm）。旧值 1e-3
      // （≈ 6.4 km，2026-09-03 首版 22a83eb 起沿用）让相机贴近地面时每个
      // 瓦片都按「6.4 km 外」算 SSE，选层被钉死在 ~L14（720 px 视口）/
      // L15（1080 px 视口）——35 页 7 m 机位地面一片模糊。现在距离多近都
      // 按真实距离算，细分只受 maxLevel 与 MAX_SELECTED_TILES 约束；sse
      // 上界 ~5e9（1080 px 视口、L2 瓦片 worldSize≈1.31、距离 1e-9），恒为
      // 有限值。
      const distance = Math.max(Cartesian3.distance(camPos, volume.center), 1e-9);
      const sse = tileScreenSpaceError(
        volume.worldSize, this.provider.tileSize, distance, viewportHeight, tanHalfFov);

      // 父瓦片在 _noDataBeyond 里 = 它至少一个子块被影像源判为占位图（这一层级
      // 往下没有数据）→ 不再细分，自己入选；画面用它的纹理（或更上一级的祖先
      // 回退），即「占位图处保留最后一层真实影像」。
      if (
        // 比较阈值乘全局系数（自动画质；缺省 1 → `x × 1` 精确不变）
        sse > this._maximumScreenSpaceError * this._sseScale &&
        tile.level < maxLevel &&
        selected.length < MAX_SELECTED_TILES &&
        !this._noDataBeyond.has(tile.key)
      ) {
        for (const child of this._childrenOf(tile)) stack.push(child);
      } else {
        selected.push({ tile, distance });
      }
    }

    // 渲染集逐出保护（2026-10-22 / 2026-10-23 两案）已上移到 `update()` 的慢路径：
    // 保护集缓存 `_protectionKeys` 原地重填后交由 `TileTextureCache.protectRenderSet`，
    // 选层不变的帧整段跳过（见 update 慢路径注释）。
  }

  /**
   * Enqueue fetches for selected tiles missing a texture: deduped against
   * in-flight/failed sets, nearest-first, bounded in-flight count.
   *
   * Ancestor tiles of each selection are enqueued too (lowest priority):
   * the upsampling fallback in {@link resolveTexture} walks up the ancestor
   * chain, and those levels are rarely selected on their own once the camera
   * has zoomed past them — without prefetching them the chain breaks and the
   * base globe bleeds through while a leaf loads.
   */
  private _launchRequests(): void {
    // P2 复用：队列与去重集是实例字段，原地清空重填（旧条目只被本帧引用）
    const queue = this._requestQueue;
    queue.length = 0;
    const seen = this._requestSeen;
    seen.clear();
    for (const entry of this._selected) {
      const tile = entry.tile;
      const key = tile.key;
      // 排队待上传的位图也算「在途」：见 _uploadQueueKeys
      if (this._cache.has(key) || this._inflight.has(key) || this._uploadQueueKeys.has(key)) continue;
      if (this._isFailed(key) || this._placeholderTiles.has(key)) continue;
      if (!seen.has(key)) { seen.add(key); queue.push(entry); }

      // Prefetch the fallback chain. Ancestors request BEFORE leaves (negative
      // penalty): the chain is the display guarantee — once loaded, coarse
      // levels are pinned in the cache and every descendant can fall back to
      // them, so a missing ancestor is a hole while a missing leaf is merely
      // blur. Few and small, one-time cost (parent-first, as CesiumJS does).
      // P2 早退：祖先链全部已驻留时整段跳过（见 `_ancestorsAllCached`）
      if (this._ancestorsAllCached(tile)) continue;
      let ancestor = tile.parent();
      while (ancestor !== null && ancestor.level >= ImageryLayer.ROOT_LEVEL) {
        const aKey = ancestor.key;
        if (!this._cache.has(aKey) && !this._inflight.has(aKey) && !this._uploadQueueKeys.has(aKey)
            && !this._isFailed(aKey) && !this._placeholderTiles.has(aKey)
            && !seen.has(aKey)) {
          seen.add(aKey);
          queue.push({ tile: ancestor, distance: entry.distance - ANCESTOR_REQUEST_PENALTY });
        }
        ancestor = ancestor.parent();
      }
    }

    // 地形多纹理披覆的子瓦片：排在平面壳自身选择与祖先链之后（+DRAPE_REQUEST_PENALTY），
    // 彼此按地形瓦片距离近→远。已驻留 / 占位的键是终态 → 剔除；其余交给下面同一套
    // 去重 / 在途上限 / 失败退避判定（与平面壳选中块同一处发射）。
    for (const [drapeKey, item] of this._drapeRequests) {
      if (this._cache.has(drapeKey) || this._placeholderTiles.has(drapeKey)) {
        this._drapeRequests.delete(drapeKey);
        this._stateVersion++; // 剔除终态条目 = 请求状态变化
        continue;
      }
      if (this._uploadQueueKeys.has(drapeKey)) continue; // 位图排队待上传：先不重复请求，留着以防上传被丢弃
      if (seen.has(drapeKey)) continue;
      seen.add(drapeKey);
      queue.push({ tile: item.tile, distance: item.priority + DRAPE_REQUEST_PENALTY });
    }
    queue.sort((a, b) => a.distance - b.distance);

    for (const item of queue) {
      if (this._inflight.size >= this._maxConcurrentRequests) break;

      const key  = item.tile.key;
      const tile = item.tile;
      this._inflight.add(key);
      this._stateVersion++;

      void this.provider.requestTile(tile).then(bitmap => {
        this._inflight.delete(key);
        this._stateVersion++;
        // 占位图哨兵不是位图（没有 close）：必须先于下面的 destroy 分支判断——
        // 那里对结果做 `'close' in`，对 Symbol 会抛 TypeError。
        if (bitmap === PLACEHOLDER_TILE) {
          if (!this._destroyed) this._recordPlaceholder(key, tile);
          return;
        }
        if (this._destroyed) {
          if (bitmap && 'close' in bitmap) bitmap.close();
          return;
        }
        if (bitmap !== null) {
          // Bound the backlog: drop (and free) the oldest entries when the
          // camera has outrun the uploader.
          while (this._uploadQueue.length >= MAX_UPLOAD_QUEUE) {
            {
        const dropped = this._uploadQueue.shift();
        if (dropped) {
          // 被丢弃的位图不会再上传：从去重集移走，让这块瓦片可以被重新请求
          this._uploadQueueKeys.delete(dropped.key);
          this._stateVersion++;
          if ('close' in dropped.bitmap) dropped.bitmap.close();
        }
      }
          }
          this._uploadQueue.push({ key, bitmap, distance: item.distance });
          this._uploadQueueKeys.add(key);
          this._stateVersion++;
        } else {
          // Record the failure with a timestamp — rate-limited / transient
          // errors must become retryable (a 429 is not "tile does not exist").
          this._failed.set(key, performance.now());
          this._stateVersion++;
        }
      }).catch((error: unknown) => {
        this._inflight.delete(key);
        this._failed.set(key, performance.now());
        this._stateVersion++;
        console.warn(`ImageryLayer: request for tile ${key} failed`, error);
      });
    }
  }

  /** A key counts as failed only inside the retry window. */
  private _isFailed(key: string): boolean {
    const failedAt = this._failed.get(key);
    if (failedAt === undefined) return false;
    if (performance.now() - failedAt > FAILED_TILE_RETRY_MS) {
      this._failed.delete(key);
      return false;
    }
    return true;
  }

  /**
   * 回退链层数：自身纹理缺失的 `tile` 到最近一块有纹理的祖先相差几级；
   * 0 = 回退链上没有任何纹理（与 {@link resolveTexture} 的祖先游走范围一致）。
   * 只查 `has()`，不刷新 LRU——供只读的 {@link completeness} 使用。
   */
  private _fallbackLevels(tile: TileKey): number {
    let ancestor = tile.parent();
    let levels   = 1;
    while (ancestor !== null && levels <= Math.max(MAX_FALLBACK_LEVELS, tile.level - ImageryLayer.ROOT_LEVEL)) {
      if (this._cache.has(ancestor.key)) return levels;
      ancestor = ancestor.parent();
      levels++;
    }
    return 0;
  }

  /**
   * 占位图落地记账（影像源返回 {@link PLACEHOLDER_TILE}）：这块瓦片不再请求；
   * 它的父瓦片记进 `_noDataBeyond`，选层从此不再细分该父块——画面用父块纹理，
   * 即「保留最后一层真实影像」。不上传、不进缓存、不计失败（占位是数据事实，
   * 不是重试就能恢复的瞬时故障，所以不进 `_failed`）。
   *
   * 取舍：一个父块下 4 个子块可能只有 1~2 个在视锥里被请求到——只要有一个
   * 被判为占位，就把父块记为「往下无数据」。同源同层级的占位是整片区域性的
   * （服务端按层级 × 覆盖范围决定有没有影像），按单个子块精确到四叉树每一支
   * 既省不了几次请求，又会让相邻支一块清晰一块灰。
   *
   * 根层级瓦片（L2）的父块是 L1，不在选层范围内，记进去也不会被查到；L0 的
   * 父块不存在（null），直接跳过。
   *
   * 两个集合只增不减。增长有界：父块一旦入集，它的整棵子树不再被选中和
   * 请求，条目数 ≈ 访问过的无数据父块数 × 5。保险起见设 MAX_PLACEHOLDER_TILES
   * 上限，超限时两个集合一起清空（只清一个会留下「子块记得、父块忘了」的
   * 半截状态）——当前视野内的占位瓦片会被重新请求一次并重新记账，期间走
   * 祖先回退，画面不变。
   */
  private _recordPlaceholder(key: string, tile: TileKey): void {
    if (this._placeholderTiles.size >= MAX_PLACEHOLDER_TILES) {
      this._placeholderTiles.clear();
      this._noDataBeyond.clear();
    }
    this._placeholderTiles.add(key);
    const parent = tile.parent();
    if (parent !== null) this._noDataBeyond.add(parent.key);
    // 占位账本变化：影响选层（父块停止细分）与请求去重 → 两条版本号都推进
    this._noDataVersion++;
    this._stateVersion++;
  }

  /**
   * Hidden-layer warm-up: request the ROOT_LEVEL grid (16 tiles at L2) when
   * missing, reusing the same fetch/upload machinery as the visible path.
   * Bounded to the quadtree roots so the per-frame cost of a hidden layer is
   * negligible; the pinned coarse level (see TileTextureCache) keeps them
   * resident, so any layer flipped visible renders a blurry-but-complete
   * globe instantly instead of a full-screen hole.
   */
  private _warmRootTiles(): void {
    const rootLevel = Math.min(ImageryLayer.ROOT_LEVEL, this._maximumLevel, this.provider.maximumLevel);
    // P2：根块 TileKey 不可变，按 rootLevel 缓存复用（原为每帧 2^rootLevel 次 new）
    for (const tile of this._rootsFor(rootLevel)) {
      const key = tile.key;
      if (this._cache.has(key) || this._inflight.has(key) || this._uploadQueueKeys.has(key)
          || this._isFailed(key) || this._placeholderTiles.has(key)) continue;
      if (this._inflight.size >= this._maxConcurrentRequests) return;
      this._inflight.add(key);
      this._stateVersion++;
      void this.provider.requestTile(tile).then(bitmap => {
        this._inflight.delete(key);
        this._stateVersion++;
        // 与可见路径同款：哨兵先于 destroy 分支判断（见 _launchRequests）。
        // 隐藏层每帧都走这里，占位瓦片不记账就会被无限重请求。
        if (bitmap === PLACEHOLDER_TILE) {
          if (!this._destroyed) this._recordPlaceholder(key, tile);
          return;
        }
        if (this._destroyed) {
          if (bitmap && 'close' in bitmap) bitmap.close();
          return;
        }
        if (bitmap !== null) {
          this._uploadQueue.push({ key, bitmap, distance: 0 });
          this._uploadQueueKeys.add(key);
          this._stateVersion++;
        } else {
          this._failed.set(key, performance.now());
          this._stateVersion++;
        }
      }).catch((error: unknown) => {
        // Same bookkeeping as the visible-path fetch failure (no silent
        // swallow): record for TTL retry and log once.
        this._inflight.delete(key);
        this._failed.set(key, performance.now());
        this._stateVersion++;
        console.warn(`ImageryLayer: warm-up request for tile ${key} failed`, error);
      });
    }
  }

  /** Upload at most `uploadsPerFrame` fetched bitmaps to the GPU per frame. */
  private _flushUploads(device: GPUDevice): void {
    if (this._uploadQueue.length === 0) return;
    this._uploadQueue.sort((a, b) => a.distance - b.distance);

    let uploaded = 0;
    while (uploaded < this._uploadsPerFrame && this._uploadQueue.length > 0) {
      const item   = this._uploadQueue.shift() as UploadItem;
      // 出队即退出去重集：整张黑 → 不上传的路径仍可被重新请求（与去重前行为一致）
      this._uploadQueueKeys.delete(item.key);
      this._stateVersion++; // 去重集变化 = 请求状态变化（快路径下帧须重跑发射）
      // 顶行"深蓝黑填充数据"治理：整张黑 → null（不建纹理、不进缓存，
      // resolveTexture 的祖先回退链自动生效）；部分黑 → 裁剪重绘画布。
      const source = this._prepareTopRowTile(item.key, item.bitmap);
      if (source !== null) {
        this._cache.put(item.key, this._createTileTexture(device, item.key, source));
      }
      // 位图统一在此释放（create/canvas 绘制均为同步操作，关闭安全；
      // 整张黑路径也已跳过上传，同样需要释放）。canvas 源无 close，
      // 交给 GC（无 GPU 资源持有）。
      if ('close' in item.bitmap) item.bitmap.close();
      uploaded++;
    }
  }

  /**
   * 顶行瓦片（y === 0）"深蓝黑填充数据"治理（数据事实见
   * TopRowBlackFill.ts 文件头：天地图/高德卫星 85.05°N 以上无影像，
   * 顶行顶部带 10~15 亮度的深蓝黑行；z4 顶行 11/16、z5 顶行 32/32 整张黑）。
   * 返回值：
   * - `null`      整张黑 → 调用方跳过上传，缓存无此 key 时祖先回退链生效；
   * - 裁剪画布    顶部连续黑行 ≥ MIN_CROP_LEAD_ROWS → 有效区域已拉伸到整幅，
   *               语义为 83°~85.05°N 显示 83° 处影像的拉伸（与天地图官网
   *               "极区不可见"观感一致）；
   * - 原位图      正常影像（含检测环境不可用、黑行不足 8 的情况）→ 现状路径。
   * 南极底行（y === 2^z - 1）数据完全干净，不做任何处理。
   * 开销：仅 y === 0 瓦片上传时各执行一次（每级 2^z 张），逐行隔列采样。
   */
  private _prepareTopRowTile(key: string, bitmap: ImageBitmap | CanvasSurface): ImageBitmap | CanvasSurface | null {
    if (TileKey.fromKey(key).y !== 0) return bitmap;

    const rowMeans = readBitmapRowMeans(bitmap);
    if (rowMeans === null) return bitmap; // node / 无 canvas 环境：按现状路径放行

    const { leadBlackRows, allBlack } = analyseTopRows(rowMeans);
    if (allBlack) {
      console.debug(`ImageryLayer: tile ${key} no-data (all black)`);
      return null; // 不建纹理、不进缓存 → 祖先回退链生效（位图由调用方释放）
    }
    if (leadBlackRows >= MIN_CROP_LEAD_ROWS) {
      const cropped = cropTopRows(bitmap, leadBlackRows);
      if (cropped !== null) return cropped; // 画布创建失败（无 canvas）则回退原位图
    }
    return bitmap;
  }

  /**
   * Create a mipmapped rgba8unorm texture from a decoded tile bitmap
   * （或顶行裁剪重绘产生的画布源——canvas 是合法的 CanvasImageSource，
   * copyExternalImageToTexture 与 mip 生成路径完全一致）。
   * 位图的释放由调用方（_flushUploads）统一负责。
   */
  private _createTileTexture(device: GPUDevice, key: string, source: ImageBitmap | CanvasSurface): GPUTexture {
    const width  = source.width;
    const height = source.height;
    const texture = device.createTexture({
      label:  `Imagery.Tile.${key.replace(/\//g, '_')}`,
      size:   { width, height },
      format: 'rgba8unorm',
      usage:  GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      mipLevelCount: MipmapGenerator.requiredMipLevelCount(width, height),
    });
    device.queue.copyExternalImageToTexture(
      { source },
      { texture },
      { width, height }
    );
    this._mipmapGenerator.generateMips(device, texture, 'rgba8unorm');
    return texture;
  }

  /** Bounding sphere + world size for a tile (computed once, then cached). */
  private _getVolume(tile: TileKey): TileVolume {
    const cached = this._volumes.get(tile.key);
    if (cached) return cached;

    const rect      = tile.rectangle();
    const centerLat = (rect.north + rect.south) / 2.0;
    const centerLon = (rect.west + rect.east) / 2.0;
    const center    = surfacePosition(centerLat, centerLon, new Cartesian3());

    let radius = 0.0;
    const corners: Array<[number, number]> = [
      [rect.north, rect.west],
      [rect.north, rect.east],
      [rect.south, rect.west],
      [rect.south, rect.east],
    ];
    const scratch = _scratchCorner;
    for (const [lat, lon] of corners) {
      const d = Cartesian3.distance(center, surfacePosition(lat, lon, scratch));
      if (d > radius) radius = d;
    }
    radius *= 1.05; // margin for the plane / horizon tests

    const width  = (rect.east - rect.west) * Math.cos(centerLat) * WGS84_POLAR_RATIO;
    const height = (rect.north - rect.south) * WGS84_POLAR_RATIO;

    const volume: TileVolume = {
      center,
      radius,
      worldSize: Math.max(width, height),
    };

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

/** @internal Selected tile plus the camera distance used for ordering. */
interface SelectedTile {
  tile: TileKey;
  distance: number;
}

/** @internal Fetched bitmap/canvas awaiting its frame-budgeted GPU upload. */
interface UploadItem {
  key: string;
  /** Canvas 源来自合成层（见 CompositeImageryProvider.requestTile 注）。 */
  bitmap: ImageBitmap | CanvasSurface;
  distance: number;
}

/** @internal CPU-side tile bounds used by the culling / LOD tests. */
interface TileVolume {
  /** Surface point at the tile centre (normalised ECEF, radius ≈ 1). */
  center: Cartesian3;
  /** Bounding-sphere radius around `center` (normalised units). */
  radius: number;
  /** Largest tile edge length (normalised units) for the SSE test. */
  worldSize: number;
}

/** Texture resolved for rendering: own tile texture or an ancestor's. */
export interface ResolvedTileTexture {
  texture: GPUTexture;
  /** Levels between the tile and the texture's level (0 = own texture). */
  ancestorLevels: number;
}

export interface ImageryLayerStats {
  /** Tiles selected by the last update. */
  selectedTiles: number;
  /** Fetches currently in flight. */
  inFlightRequests: number;
  /** Fetched bitmaps waiting for their upload frame budget. */
  pendingUploads: number;
  /** Tiles whose fetch failed (not retried). */
  failedTiles: number;
  /** 影像源返回占位图的瓦片数（不上传、不重试）。 */
  placeholderTiles: number;
  /** LRU texture pool counters. */
  cache: TileTextureCacheStats;
}

/**
 * 选中集合的完成度快照（P2-18 渲染确定性：瓦片加载信号）。回答的是「此刻这一帧
 * 的影像是不是最终态」——选中的每块瓦片以什么纹理出图，以及还有没有会改变画面的
 * 在途工作。只读：用 `TileTextureCache.has()` 判定驻留，不刷新 LRU 时间戳
 * （`resolveTexture` 走 `get()` 是为了让选中瓦片保持驻留，两者刻意不同）。
 */
export interface ImageryLayerCompleteness {
  /** 最近一次 {@link ImageryLayer.update} 的选中瓦片数（= `stats.selectedTiles`）。 */
  selected: number;
  /** 以自身纹理出图的选中瓦片数。 */
  own: number;
  /**
   * 自身纹理未驻留、正用祖先纹理上采样「凑数」的选中瓦片数。成因：请求在途、
   * 位图排队待上传，或请求失败处于冷却窗口（{@link ImageryLayer} 的
   * `FAILED_TILE_RETRY_MS`，30 s 内不重试——这段时间没有任何网络请求发出）。
   */
  fallback: number;
  /** 自身与回退链上全部祖先都没有纹理的选中瓦片数（露底球 / 清空后的空洞）。 */
  missing: number;
  /** fallback 瓦片到其凑数祖先的层级差总和（越大画面越糊；0 = 没有回退）。 */
  fallbackLevels: number;
  /** 在途请求数（= `stats.inFlightRequests`）。 */
  inFlight: number;
  /** 已取回、排队等 GPU 上传的位图数（= `stats.pendingUploads`）。 */
  pendingUploads: number;
  /**
   * 冷却窗口内的失败瓦片数。这些瓦片在窗口内不发请求，所以「没有新请求」不等于
   * 「加载完成」；被选中的失败瓦片计入 `fallback`/`missing`。与 `stats.failedTiles`
   * 的区别：这里只数仍在窗口内的（过期条目惰性清理前不计）。
   */
  failed: number;
  /** 地形多纹理披覆想要的、尚未驻留也未被占位哨兵终结的子瓦片请求数。 */
  drapePending: number;
  /**
   * 「完成」：选中集合每块都以自身纹理出图（`fallback === 0 && missing === 0`），
   * 且没有任何会改变画面的在途工作（在途请求 / 待上传位图 / 披覆子瓦片请求）。
   * 空选中集（隐藏层、销毁后）平凡为 true。已知例外：顶行「整张黑」瓦片
   * （`_prepareTopRowTile` 返回 null）不进缓存也不记失败，会被反复请求，
   * 含这类瓦片的视野 `settled` 永不成立。
   */
  settled: boolean;
}

export interface ImageryLayerOptions {
  /** The imagery source for this layer. */
  provider: ImageryProvider;
  /** Initial visibility. Default: true */
  show?: boolean;
  /** Initial opacity in [0, 1] (reserved; see {@link ImageryLayer.alpha}). Default: 1 */
  alpha?: number;
  /** Refine tiles while their SSE exceeds this. Default: 2 */
  maximumScreenSpaceError?: number;
  /** Highest level to refine to. Default: provider.maximumLevel */
  maximumLevel?: number;
  /** Texture uploads per frame. Default: 10 (see decision 0001) */
  uploadsPerFrame?: number;
  /** Concurrent fetch cap. Default: 10 */
  maxConcurrentRequests?: number;
  /** LRU texture pool capacity. Default: 200 */
  textureCacheCapacity?: number;
}

/** Upload budget per frame (docs/decisions/0001-tile-texture-pool.md). */
const UPLOADS_PER_FRAME = 10;

/** Fetch backlog cap; older bitmaps are closed when the camera outruns upload. */
const MAX_UPLOAD_QUEUE = 256;

/** Ancestor levels walked for the upsampling fallback. */
const MAX_FALLBACK_LEVELS = 6;

/**
 * Sort distance subtracted for ancestor-prefetch requests: fallback-chain
 * ancestors issue BEFORE the leaf tiles they back (a missing ancestor means
 * a hole; a missing leaf only means blur — see _launchRequests).
 */
const ANCESTOR_REQUEST_PENALTY = 1.0;

/**
 * 地形多纹理披覆子瓦片的排序距离加项：相机到瓦片的距离以归一化地心距计（≤ 几个
 * 地球半径），+10 把它们整体排到平面壳自身选择与祖先链之后，彼此仍按距离排序。
 */
const DRAPE_REQUEST_PENALTY = 10.0;

/**
 * 瓦片 SSE（「一个纹素在屏幕上占几个像素」）——影像四叉树选层（`_selectTiles`）与
 * 地形多纹理披覆的层级判定（`screenSpaceErrorLevel`）共用的唯一公式：
 * `sse = (worldSize / tileSize) · viewportHeight / (2·distance·tan(fovy/2))`；
 * `tanHalfFov` 是**纵向**半视场角正切（`Camera.tanHalfFovXY(...).y`）。
 */
function tileScreenSpaceError(
  worldSize: number,
  tileSize: number,
  distance: number,
  viewportHeight: number,
  tanHalfFov: number
): number {
  return (worldSize / tileSize) * (viewportHeight / (distance * 2.0 * tanHalfFov));
}

/** Failed fetches become retryable after this window (rate limits are transient). */
const FAILED_TILE_RETRY_MS = 30_000;

/**
 * 占位记账集合（`_placeholderTiles` + `_noDataBeyond`）的条目上限，超限时两者
 * 一起清空（见 `_recordPlaceholder`）。取值让正常会话碰不到：每块见过的占位
 * 瓦片一条，贴地机位每访问一个无数据父块约 5 条。
 */
const MAX_PLACEHOLDER_TILES = 16_384;

/**
 * Default SSE refine threshold. The SSE formula yields "screen pixels per
 * texel" (see {@link ImageryLayer._selectTiles}), where 1.0 = texel/pixel
 * parity — the pixel-density match point. The old default of 2.0 let every
 * tile refine at well under 2 px/texel even at L2 from 9000 km, freezing
 * the whole globe at L2/L3 mosaic ("blurry broken imagery").
 */
const DEFAULT_MAXIMUM_SSE = 1.0;

/** Safety cap on the selected set (guards against SSE blowups). */
const MAX_SELECTED_TILES = 512;

/** Scratch ECEF (metres) for the geodetic-height read in `_selectTiles`. */
const _scratchEcefM = new Cartesian3();
/** Scratch cartographic result for `_selectTiles` (height normalised). */
const _scratchCarto = new Cartographic();
/** Scratch corner point for `_getVolume`（同步调用，无重入）。 */
const _scratchCorner = new Cartesian3();

/** Cap on the CPU bounding-volume cache. */
const MAX_VOLUMES = 8192;

/** WGS84 polar / equatorial ratio (matches EllipsoidGeometry normalisation). */
const WGS84_POLAR_RATIO = 6356752.3142 / 6378137.0;

/**
 * Surface point (normalised ECEF, EllipsoidGeometry convention:
 * x = cos(lat)·cos(lon), y and z scaled by the polar ratio).
 */
function surfacePosition(latitude: number, longitude: number, result: Cartesian3): Cartesian3 {
  // 真 WGS84 归一化映射（与 EllipsoidGeometry.createRegion、fromDegrees ÷a
  // 同式）——瓦片选择中心必须与渲染几何/采集相机同系：旧压扁系中心在 30.5°N
  // 与真椭球差 22.7km，斜视采集视锥下近场瓦片整体被视锥裁掉（W-A 深度残差）。
  const ratio = WGS84_POLAR_RATIO;
  const e2 = 1 - ratio * ratio;
  const cosLat = Math.cos(latitude);
  const sinLat = Math.sin(latitude);
  const n = 1 / Math.sqrt(1 - e2 * sinLat * sinLat);
  result.x = n * cosLat * Math.cos(longitude);
  result.y = n * cosLat * Math.sin(longitude);
  result.z = n * (1 - e2) * sinLat;
  return result;
}

export default ImageryLayer;

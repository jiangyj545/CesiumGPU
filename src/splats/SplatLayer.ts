// SplatLayer：3DGS 分块 LOD / 流送层（第二波 · perf-splat-lod · T4）。
// 一份高斯数据 → 若干空间块（SplatTiles.partitionSplatsIntoChunks 或 manifest）→ 每块一个
// SplatModel（块级重定心）拼进同一个 SplatCollection，复用 SplatPass 既有的多模型合并路径
// （一次全局排序 + 一次间接绘制，零着色器改动）。
// 每帧（SplatPass 在 visible() 之前调 update）：
//   ① selectSplatTiles 纯函数选块（视锥 / 相机后 / 亚像素剔除 + score 排序 + 预算 + 滞后）；
//   ② 只对状态变化的块模型翻 show（块集变化 → 集合 version++ → SplatPass 重算；不变则静态短路）；
//   ③ manifest 源：选中块交给 LruTileCache（SplatTileCache.ts：并发上限 / 失败重试 / 退避 /
//      onError）按需加载；真实块模型在 loader / onResident / onEvict 回调里建与销毁（LRU 驱逐）。
// 运行时切块（fromDataAsync）全部块立即常驻，没有 ③ 的加载（也没有驱逐）。

import { Matrix4 } from '../math/Matrix4';
import { Camera } from '../scene/Camera';
import { fetchArrayBuffer } from '../loader/fetchWithGzip';
import { decodeSplatBuffer } from './SplatLoader';
import { resolveAxisFix, SplatModel, type SplatSceneHost } from './SplatModel';
import type { SplatLayerLike, SplatViewport } from './SplatCollection';
import type { SplatData, SplatShDegree } from './SplatData';
import { partitionSplatsIntoChunks, type SplatTileDescriptor } from './SplatTiles';
import {
  selectSplatTiles,
  type SplatTileSelectionResult,
  type SplatTileSelectorOptions,
} from './SplatTileSelector';
import { parseSplatManifest, resolveChunkUrl, type SplatManifest } from './SplatManifest';
import { LruTileCache, type SplatTileCacheEntry, type SplatTileState } from './SplatTileCache';

export type { SplatTileState } from './SplatTileCache';

/** 块文件 / manifest 字节获取器（缺省 fetchArrayBuffer；测试与自定义传输经 options.fetchTile 注入）。 */
export type SplatTileFetcher = (url: string, init?: { signal?: AbortSignal }) => Promise<ArrayBuffer>;

export interface SplatLayerOptions {
  /** 传 `viewer.scene`；块模型自动加入 `scene.splats`，层自身挂到集合的 update 挂点。 */
  scene: SplatSceneHost;
  /** 源局部坐标 → 归一化世界；全部块共用（与 SplatModel.modelMatrix 同义）。 */
  modelMatrix?: Matrix4;
  /** 均匀缩放（归一化单位 / 数据单位）；缺省 1 / EARTH_SCALE（1 数据单位 = 1 米）。 */
  scale?: number;
  /**
   * 坐标系修正：`auto` 按源坐标系（运行时切块取数据记录；manifest 取
   * `source.coordinateSystem`）；显式 `y-up` / `y-down` 覆盖。
   */
  axis?: 'auto' | 'y-up' | 'y-down';
  /** 球谐阶封顶（透传给块模型；缺省与 SplatModel 相同）。 */
  maxShDegree?: SplatShDegree;
  /** 层可见性；false 时隐藏全部块并暂停选块 / 新加载（缺省 true）。 */
  show?: boolean;
  /** 运行时切块每块目标高斯数（正整数，缺省 65,536；manifest 源忽略）。 */
  tileTarget?: number;
  /** 每帧参与排序 / 绘制的高斯预算（正整数或 Infinity；缺省 Infinity = 只裁剪不丢内容）。 */
  maxVisibleSplats?: number;
  /** 投影半径（px）小于它的块整块剔除（有限数 ≥ 0，缺省 1）。 */
  minProjectedRadiusPx?: number;
  /** 上一帧选中块的 score 倍率（有限数 ≥ 0，缺省 1.25；1 = 关闭滞后）。 */
  hysteresis?: number;
  /** 常驻高斯上限（正整数或 Infinity；缺省 max(2 × 预算, 2_000_000)，预算 Infinity 时为 Infinity）。 */
  maxResidentSplats?: number;
  /** 同时加载的块数上限（正整数，缺省 4；仅 manifest 源）。 */
  maxConcurrentLoads?: number;
  /** 每块加载失败重试次数（非负整数，缺省 2；退避 250·2^k ms，耗尽转 failed 并回调 onTileError）。 */
  loadRetries?: number;
  /** 块最终失败的回调（不吞错：没有回调时也记入 stats.failedTiles）。 */
  onTileError?: (tile: SplatTileDescriptor, err: Error) => void;
  /** 可选注入：按 URL 取字节（缺省 fetchArrayBuffer）。 */
  fetchTile?: SplatTileFetcher;
}

/** fromDataAsync 的输入三选一：已解码数据 / 已拿到的字节 / URL（整份下载后运行时切块）。 */
export type SplatLayerSource =
  | { data: SplatData; buffer?: undefined; fileName?: undefined; url?: undefined }
  | { buffer: ArrayBuffer; fileName?: string; data?: undefined; url?: undefined }
  | { url: string; data?: undefined; buffer?: undefined; fileName?: undefined };

/** fromManifestAsync 的输入：manifest URL 或已解析的 manifest 对象。 */
export type SplatLayerManifestSource =
  | { url: string; manifest?: undefined }
  | { manifest: SplatManifest; url?: undefined };

/** 块的只读视图（`SplatLayer.tiles`）。 */
export interface SplatTile {
  readonly descriptor: SplatTileDescriptor;
  readonly state: SplatTileState;
  readonly model: SplatModel | null;
  /** 最近一次 update 是否被选中（层 `show` 为 false 时恒 false）。 */
  readonly selected: boolean;
}

/** `SplatLayer.stats()`：块数 / 高斯数 / 丢块原因 / 选块耗时（最近一次 update 的口径）。 */
export interface SplatLayerStats {
  tileCount: number;
  visibleTiles: number;
  visibleSplats: number;
  residentTiles: number;
  residentSplats: number;
  loadingTiles: number;
  pendingTiles: number;
  failedTiles: number;
  droppedByFrustum: number;
  droppedByBudget: number;
  droppedByTiny: number;
  /** 累计被 LRU 驱逐的块数（层生命周期内）。 */
  evictedTiles: number;
  /** 最近一次 update 的选块 CPU 耗时（毫秒）。 */
  selectionMs: number;
}

/** 缺省值（设计稿 §2.6）。 */
export const SPLAT_LAYER_DEFAULTS = Object.freeze({
  tileTarget: 65_536,
  minProjectedRadiusPx: 1,
  hysteresis: 1.25,
  maxConcurrentLoads: 4,
  loadRetries: 2,
  /** 失败重试的退避基数（ms）：第 k 次重试等待 base · 2^(k−1)（与 LruTileCache.retryDelayMs 同口径）。 */
  retryBackoffMs: 250,
  /** 常驻上限缺省：max(2 × 预算, 2_000_000)（预算 Infinity → Infinity）。 */
  minResidentSplats: 2_000_000,
  /** 块数护栏：超过时告警（每帧 CPU 开销随可见块数线性涨），不拒绝。 */
  maxTilesWarn: 512,
});

/** 内部块条目（层私有；对外经 SplatTile 只读视图暴露）。 */
interface SplatTileEntry {
  descriptor: SplatTileDescriptor;
  /** 运行时切块的常驻状态（流送源从 LruTileCache 实时读取，不读这里）。 */
  state: SplatTileState;
  model: SplatModel | null;
  selected: boolean;
  /** 最近一次被选中的帧序号（LRU 驱逐键经 cache.markSelected/touch 维护；这里只做调试留档）。 */
  lastSelectedFrame: number;
}

/** 校验与数据无关的层选项；非法直接抛错（fail fast，不等第一次 update）。 */
function validateLayerOptions(options: SplatLayerOptions): {
  maxVisibleSplats: number;
  maxResidentSplats: number;
  maxConcurrentLoads: number;
  loadRetries: number;
} {
  const tileTarget = options.tileTarget ?? SPLAT_LAYER_DEFAULTS.tileTarget;
  if (!Number.isSafeInteger(tileTarget) || tileTarget < 1) {
    throw new Error(`SplatLayer: tileTarget 须为正整数，实际 ${String(tileTarget)}`);
  }
  const maxVisibleSplats = options.maxVisibleSplats ?? Infinity;
  if (maxVisibleSplats !== Infinity && (!Number.isSafeInteger(maxVisibleSplats) || maxVisibleSplats < 1)) {
    throw new Error(`SplatLayer: maxVisibleSplats 须为正整数或 Infinity，实际 ${String(maxVisibleSplats)}`);
  }
  const maxResidentSplats = options.maxResidentSplats
    ?? (Number.isFinite(maxVisibleSplats)
      ? Math.max(2 * maxVisibleSplats, SPLAT_LAYER_DEFAULTS.minResidentSplats)
      : Infinity);
  if (maxResidentSplats !== Infinity
    && (!Number.isSafeInteger(maxResidentSplats) || maxResidentSplats < 1)) {
    throw new Error(`SplatLayer: maxResidentSplats 须为正整数或 Infinity，实际 ${String(maxResidentSplats)}`);
  }
  const maxConcurrentLoads = options.maxConcurrentLoads ?? SPLAT_LAYER_DEFAULTS.maxConcurrentLoads;
  if (!Number.isSafeInteger(maxConcurrentLoads) || maxConcurrentLoads < 1) {
    throw new Error(`SplatLayer: maxConcurrentLoads 须为正整数，实际 ${String(maxConcurrentLoads)}`);
  }
  const loadRetries = options.loadRetries ?? SPLAT_LAYER_DEFAULTS.loadRetries;
  if (!Number.isSafeInteger(loadRetries) || loadRetries < 0) {
    throw new Error(`SplatLayer: loadRetries 须为非负整数，实际 ${String(loadRetries)}`);
  }
  // minProjectedRadiusPx / hysteresis 由 selectSplatTiles 每帧校验；这里也先查一次，配置错误在构造期暴露。
  const minPx = options.minProjectedRadiusPx ?? SPLAT_LAYER_DEFAULTS.minProjectedRadiusPx;
  if (!Number.isFinite(minPx) || minPx < 0) {
    throw new Error(`SplatLayer: minProjectedRadiusPx 须为有限非负数，实际 ${String(minPx)}`);
  }
  const hysteresis = options.hysteresis ?? SPLAT_LAYER_DEFAULTS.hysteresis;
  if (!Number.isFinite(hysteresis) || hysteresis < 0) {
    throw new Error(`SplatLayer: hysteresis 须为有限非负数，实际 ${String(hysteresis)}`);
  }
  return { maxVisibleSplats, maxResidentSplats, maxConcurrentLoads, loadRetries };
}

/** 高斯数据来源（fromDataAsync）的判别：恰好提供 data / buffer / url 之一。 */
function sourceKind(source: SplatLayerSource): 'data' | 'buffer' | 'url' {
  const s = source as { data?: unknown; buffer?: unknown; url?: unknown };
  if (s.data !== undefined) return 'data';
  if (s.buffer !== undefined) return 'buffer';
  if (s.url !== undefined) return 'url';
  throw new Error('SplatLayer.fromDataAsync: 须提供 data、buffer 或 url 之一');
}

/** 单调时钟（选块耗时统计）；Node 与浏览器都有 performance.now。 */
function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

/** 把 unknown 错误收口成 Error（保留原消息）。 */
function toError(err: unknown): Error {
  return err instanceof Error ? err : new Error(typeof err === 'string' ? err : String(err));
}

/** 空选块结果（show 为 false 时不跑选择器；丢块计数全 0，不是裁剪决定）。 */
function hiddenSelection(): SplatTileSelectionResult {
  return {
    visible: [], visibleTiles: 0, visibleSplats: 0, totalTiles: 0, totalSplats: 0,
    dropped: 0, droppedByFrustum: 0, droppedByTiny: 0, droppedByBudget: 0,
  };
}

/** 轴修正矩阵是否为「恒等」（RUB / y-up）。 */
function isIdentityAxis(axisFix: readonly number[]): boolean {
  return axisFix[0] === 1 && axisFix[1] === 0 && axisFix[2] === 0
    && axisFix[3] === 0 && axisFix[4] === 1 && axisFix[5] === 0
    && axisFix[6] === 0 && axisFix[7] === 0 && axisFix[8] === 1;
}

/** 缺省字节获取器：fetchArrayBuffer（支持 AbortSignal 透传）。 */
function defaultFetchTile(url: string, init?: { signal?: AbortSignal }): Promise<ArrayBuffer> {
  return fetchArrayBuffer(url, init?.signal ? { init: { signal: init.signal } } : undefined);
}

/** 把 fetch 到的字节（manifest JSON 或块文件）按 UTF-8 解成文本。 */
function decodeUtf8(buffer: ArrayBuffer): string {
  return new TextDecoder().decode(new Uint8Array(buffer));
}

/**
 * 解析 manifest 块 URL（相对 manifest URL）：
 * 根相对 manifest（`/a/manifest.json`）下 resolveChunkUrl 的哑基拼接可能产出 `//a/x.ply`
 * （浏览器会当协议相对 URL 解析到主机 `a`），这里折叠回 `/a/x.ply`；绝对 / 正常相对结果原样透传。
 */
function resolveManifestTileUrl(manifestUrl: string, tileUrl: string): string {
  const resolved = resolveChunkUrl(manifestUrl, tileUrl);
  if (manifestUrl.startsWith('/') && !manifestUrl.startsWith('//') && resolved.startsWith('//')) {
    return resolved.slice(1);
  }
  return resolved;
}

/**
 * 3DGS 分块 LOD / 流送层：一份高斯数据的空间块集合 + 每帧选块 / show 翻转 / 按需加载 / LRU 驱逐。
 * 构造走 {@link SplatLayer.fromDataAsync}（单机数据，运行时切块）或
 * {@link SplatLayer.fromManifestAsync}（manifest + 按需 fetch 块文件）。
 */
export class SplatLayer implements SplatLayerLike {
  /** 就绪 promise（解析为层自身）。 */
  readonly readyPromise: Promise<SplatLayer>;
  /** 均匀缩放（归一化单位 / 数据单位；与 SplatModel.scale 同义）。 */
  readonly scale: number;
  /** 源局部坐标 → 归一化世界；外部改写后调 `applyModelMatrix()`。 */
  modelMatrix: Matrix4;

  private readonly _scene: SplatSceneHost;
  private readonly _axis: 'auto' | 'y-up' | 'y-down';
  /** 流送块模型的 axis：PLY 块按 manifest.source 推得的显式方向；SPZ 块（无 manifest 坐标系记录时）透传层的 axis（含 auto）。 */
  private _tileAxis: 'auto' | 'y-up' | 'y-down' = 'auto';
  private readonly _maxShDegree: SplatShDegree | undefined;
  private readonly _tileTarget: number;
  private readonly _maxVisibleSplats: number;
  private readonly _minProjectedRadiusPx: number;
  private readonly _hysteresis: number;
  private readonly _onTileError: ((tile: SplatTileDescriptor, err: Error) => void) | undefined;
  private readonly _fetchTile: SplatTileFetcher;
  /** 流送缓存（仅 manifest 源；加载队列 / 重试 / LRU 驱逐都在 LruTileCache 里）。 */
  private readonly _cache: LruTileCache<SplatModel> | null;

  private _tiles: SplatTileEntry[] = [];
  private readonly _byId = new Map<string, SplatTileEntry>();
  private readonly _byUrl = new Map<string, SplatTileEntry>();
  private _descriptors: SplatTileDescriptor[] = [];
  private _axisFix: readonly number[] = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  private _previous: SplatTileSelectionResult | null = null;
  private _frame = 0;
  private _show: boolean;
  private _isReady = false;
  private _destroyed = false;
  private _evictedTiles = 0;
  private _lastSelection: SplatTileSelectionResult = hiddenSelection();
  private _lastSelectionMs = 0;
  /** 初始化阶段（manifest / 整份 url 下载）的取消控制器；destroy 时 abort。 */
  private _initAbort: AbortController | null = null;

  private constructor(
    options: SplatLayerOptions,
    streaming: boolean,
    init: (layer: SplatLayer) => Promise<void>,
  ) {
    const resolved = validateLayerOptions(options);
    this._scene = options.scene;
    this._axis = options.axis ?? 'auto';
    this._maxShDegree = options.maxShDegree;
    this._tileTarget = options.tileTarget ?? SPLAT_LAYER_DEFAULTS.tileTarget;
    this._maxVisibleSplats = resolved.maxVisibleSplats;
    this._minProjectedRadiusPx = options.minProjectedRadiusPx ?? SPLAT_LAYER_DEFAULTS.minProjectedRadiusPx;
    this._hysteresis = options.hysteresis ?? SPLAT_LAYER_DEFAULTS.hysteresis;
    this._onTileError = options.onTileError;
    this._fetchTile = options.fetchTile ?? defaultFetchTile;
    this._show = options.show ?? true;
    this.scale = options.scale ?? 1 / Camera.EARTH_SCALE;
    this.modelMatrix = options.modelMatrix ? options.modelMatrix.clone() : Matrix4.identity();
    // 流送缓存：loader / 回调都只在本层就绪后的异步流程里触发，可安全引用 this。
    this._cache = streaming
      ? new LruTileCache<SplatModel>({
        maxResidentSplats: resolved.maxResidentSplats,
        maxConcurrentLoads: resolved.maxConcurrentLoads,
        loadRetries: resolved.loadRetries,
        retryDelayMs: SPLAT_LAYER_DEFAULTS.retryBackoffMs,
        loader: (cacheEntry, signal) => this._loadTileModel(cacheEntry, signal),
        onResident: (cacheEntry) => this._handleTileResident(cacheEntry),
        onEvict: (cacheEntry) => this._handleTileEvict(cacheEntry),
        onError: (cacheEntry, error) => this._handleTileError(cacheEntry, error),
      })
      : null;
    this.readyPromise = init(this).then(() => this);
  }

  /**
   * 运行时切块路径：整份数据（已解码 `data` / 已拿到 `buffer` / 整份下载 `url`）先在内存里
   * 解码，再按 `tileTarget` 空间分区（`partitionSplatsIntoChunks`），每块建一个 `SplatModel`
   * 全部常驻 GPU。就绪后自动挂接到 `scene.splats` 的 update 挂点。
   */
  static fromDataAsync(options: SplatLayerOptions & SplatLayerSource): Promise<SplatLayer> {
    // 参数校验失败走 rejected promise（与 SplatModel.fromBufferAsync 的风格一致）。
    try {
      return new SplatLayer(options, false, (layer) => layer._initFromData(options)).readyPromise;
    } catch (err) {
      return Promise.reject(toError(err));
    }
  }

  /**
   * manifest 流送路径：读 `url`（JSON）或已解析的 `manifest`，按块清单建层并挂接；
   * 首屏只下载 manifest，块文件（`.ply` / `.spz`）在 `update` 选中时才按需 fetch
   * （并发上限、失败重试、LRU 驱逐由 LruTileCache 承担）。
   */
  static fromManifestAsync(options: SplatLayerOptions & SplatLayerManifestSource): Promise<SplatLayer> {
    try {
      return new SplatLayer(options, true, (layer) => layer._initFromManifest(options)).readyPromise;
    } catch (err) {
      return Promise.reject(toError(err));
    }
  }

  /** 数据 / manifest 已就绪且未销毁。 */
  get isReady(): boolean {
    return this._isReady;
  }

  /** 层可见性；false 时隐藏全部块并暂停选块 / 新加载。 */
  get show(): boolean {
    return this._show;
  }

  set show(value: boolean) {
    if (this._show === value) return;
    this._show = value;
    if (this._destroyed) return;
    if (!value) {
      // 隐藏：全部块模型 show=false、清选中态与滞后记忆；下一次 update 不选块也不入队新加载。
      // 恢复 show=true 时不在 setter 里直接显示（选中态已清）——由下一次 update（SplatPass 每帧调用）
      // 按当前相机重新选块并点亮对应块。
      for (const entry of this._tiles) {
        entry.selected = false;
        if (entry.model && entry.model.show) entry.model.show = false;
      }
      this._previous = null;
      this._lastSelection = hiddenSelection();
    }
  }

  /** 当前块描述 + 状态只读视图（每次调用新建数组；descriptor / model 是内部对象引用）。 */
  get tiles(): readonly SplatTile[] {
    return this._tiles.map((entry) => ({
      descriptor: entry.descriptor,
      state: this._stateOf(entry),
      model: entry.model,
      selected: entry.selected,
    }));
  }

  /** 外部改写 modelMatrix 后调用：同步到全部块模型，让集合版本递增并通知 TAA。 */
  applyModelMatrix(): void {
    if (this._destroyed) return;
    for (const entry of this._tiles) {
      const model = entry.model;
      if (!model) continue;
      model.modelMatrix = this.modelMatrix.clone();
      model.applyModelMatrix();
    }
  }

  /**
   * 每帧选块（SplatPass 在 `visible()` 之前自动调用；手动调用亦安全、可重复）：
   *   ① `selectSplatTiles` 选块（show=false 时跳过选择器，全部隐藏）；
   *   ② 只对 `show` 要变的块模型赋值（每变一块集合版本 +1）；
   *   ③ manifest 源：把选中块的 url 登记为保护集并入队加载（已 resident / loading 的自动去重），
   *      `cache.evict()` 按 LRU 驱逐超额常驻块。
   * 相机静止且块集不变时 ①②③ 不产生任何版本变化 → SplatPass 静态短路照常生效。
   */
  update(camera: Camera, viewport: SplatViewport): void {
    if (this._destroyed || !this._isReady || this._tiles.length === 0) return;
    const t0 = nowMs();
    this._frame++;
    let result: SplatTileSelectionResult;
    if (this._show) {
      const selectorOptions: SplatTileSelectorOptions = {
        modelMatrix: this.modelMatrix,
        scale: this.scale,
        axisFix: this._axisFix,
        maxVisibleSplats: this._maxVisibleSplats,
        minProjectedRadiusPx: this._minProjectedRadiusPx,
        hysteresis: this._hysteresis,
        previous: this._previous,
      };
      result = selectSplatTiles(this._descriptors, camera, viewport, selectorOptions);
    } else {
      result = hiddenSelection();
    }

    const selectedIds = new Set<string>();
    for (const sel of result.visible) selectedIds.add(sel.id);
    for (const entry of this._tiles) {
      const selected = selectedIds.has(entry.descriptor.id);
      entry.selected = selected;
      if (selected) entry.lastSelectedFrame = this._frame;
      const model = entry.model;
      if (model) {
        const want = this._show && selected;
        if (model.show !== want) model.show = want;
      }
    }

    const cache = this._cache;
    if (cache !== null && this._show) {
      const urls: string[] = [];
      for (const sel of result.visible) {
        const entry = this._byId.get(sel.id);
        if (entry !== undefined && entry.descriptor.url !== undefined) urls.push(entry.descriptor.url);
      }
      cache.markSelected(urls, this._frame);
      for (const url of urls) {
        const entry = this._byUrl.get(url) as SplatTileEntry;
        // 只在缓存里没有条目（首次选中 / 被驱逐后重新选中）时 acquire；退避等待中的条目即使再
        // acquire 也不会绕过退避（LruTileCache.acquire 保证），failed 条目须显式 retryTile。
        if (!cache.has(url)) cache.acquire(url, entry.descriptor.count);
        cache.touch(url, this._frame); // 新入队的条目也在本帧打时间戳（影响后续 LRU 顺序）
      }
      cache.evict();
    }

    this._previous = result;
    this._lastSelection = result;
    this._lastSelectionMs = nowMs() - t0;
  }

  /** 块数 / 高斯数 / 丢块原因 / 选块耗时（最近一次 update 的口径；按需重算，不缓存计数）。 */
  stats(): SplatLayerStats {
    let residentTiles = 0;
    let residentSplats = 0;
    let loadingTiles = 0;
    let pendingTiles = 0;
    let failedTiles = 0;
    for (const entry of this._tiles) {
      const state = this._stateOf(entry);
      if (state === 'resident') {
        residentTiles++;
        residentSplats += entry.descriptor.count;
      } else if (state === 'loading') {
        loadingTiles++;
      } else if (state === 'pending') {
        pendingTiles++;
      } else {
        failedTiles++;
      }
    }
    const sel = this._lastSelection;
    const shown = this._show;
    return {
      tileCount: this._tiles.length,
      visibleTiles: shown ? sel.visibleTiles : 0,
      visibleSplats: shown ? sel.visibleSplats : 0,
      residentTiles,
      residentSplats,
      loadingTiles,
      pendingTiles,
      failedTiles,
      droppedByFrustum: shown ? sel.droppedByFrustum : 0,
      droppedByBudget: shown ? sel.droppedByBudget : 0,
      droppedByTiny: shown ? sel.droppedByTiny : 0,
      evictedTiles: this._evictedTiles,
      selectionMs: this._lastSelectionMs,
    };
  }

  /**
   * 重置失败块（块 `id` 或块 `url`）：交回 LruTileCache.retry 重新入队加载；对非 failed 块是空操作。
   */
  retryTile(idOrUrl: string): void {
    if (this._destroyed) return;
    const cache = this._cache;
    if (cache === null) return;
    const entry = this._byId.get(idOrUrl) ?? this._byUrl.get(idOrUrl);
    if (entry === undefined || entry.descriptor.url === undefined) return;
    const url = entry.descriptor.url;
    const cacheEntry = cache.get(url);
    if (cacheEntry === undefined || cacheEntry.state !== 'failed') return;
    if (cache.retry(url)) {
      entry.model = null;
      entry.state = 'pending';
    }
  }

  /** 取消在途加载、销毁全部块模型、移出集合与挂点；幂等。销毁后 `stats()` 全 0。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._initAbort?.abort();
    if (this._cache !== null) this._cache.destroy(); // abort 在途 + 清定时器；此后迟到结果被忽略
    for (const entry of this._tiles) {
      const model = entry.model;
      entry.model = null;
      entry.state = 'pending';
      if (model) model.destroy(); // destroy 幂等（若模型已被移出集合也是安全的）
    }
    this._tiles = [];
    this._descriptors = [];
    this._byId.clear();
    this._byUrl.clear();
    // 选块记忆与最近一次统计一起归零：否则 stats() 在销毁后仍会报销毁前的 visible / dropped。
    this._previous = null;
    this._lastSelection = hiddenSelection();
    this._lastSelectionMs = 0;
    this._isReady = false;
    this._scene.splats.removeLayer(this);
  }

  // ── 初始化 ────────────────────────────────────────────────────────────────

  /** fromDataAsync：取数据 → 分区 → 逐块建模型（全部常驻）→ 挂接。 */
  private async _initFromData(source: SplatLayerSource): Promise<void> {
    const kind = sourceKind(source);
    let data: SplatData;
    if (kind === 'data') {
      data = (source as { data: SplatData }).data;
    } else if (kind === 'buffer') {
      const s = source as { buffer: ArrayBuffer; fileName?: string };
      data = await decodeSplatBuffer(s.buffer, { maxShDegree: this._maxShDegree, url: s.fileName });
    } else {
      const url = (source as { url: string }).url;
      let buffer: ArrayBuffer;
      try {
        buffer = await this._fetchTile(url, { signal: this._abortSignal() });
      } catch (err) {
        if (this._destroyed) return; // 初始化期间被销毁：取消导致的失败静默收尾（同 SplatModel）
        throw err;
      }
      if (this._destroyed) return;
      data = await decodeSplatBuffer(buffer, { maxShDegree: this._maxShDegree, url });
    }
    if (this._destroyed) return;

    // 坐标系修正先算（不支持的坐标系在此抛错，早于建任何模型）。
    this._axisFix = resolveAxisFix(this._axis, data.coordinateSystem);
    const chunks = partitionSplatsIntoChunks(data, { tileTarget: this._tileTarget });
    this._warnIfTooManyTiles(chunks.length);
    try {
      for (const chunk of chunks) {
        if (this._destroyed) return;
        const descriptor: SplatTileDescriptor = {
          id: chunk.id,
          count: chunk.count,
          center: chunk.center,
          radius: chunk.radius,
          level: chunk.level,
          bbox: chunk.bounds,
        };
        const entry = this._addEntry(descriptor);
        const model = await SplatModel.fromDataAsync({
          data: chunk.data,
          scene: this._scene,
          modelMatrix: this.modelMatrix,
          scale: this.scale,
          axis: this._axis,
          maxShDegree: this._maxShDegree,
          show: false, // 等 update 选块后按选中态显示
        });
        if (this._destroyed) {
          model.destroy();
          return;
        }
        entry.model = model;
        entry.state = 'resident';
      }
    } catch (err) {
      // 中途失败（如某块超设备上限）：回滚已建块模型，否则 show=false 的模型留在 scene.splats 占显存。
      this._rollbackInit();
      throw err;
    }
    this._finishInit();
  }

  /** fromManifestAsync：取 / 读 manifest → 注册块（pending，按需加载）→ 挂接。 */
  private async _initFromManifest(source: SplatLayerManifestSource): Promise<void> {
    let manifest: SplatManifest;
    let manifestUrl = '';
    if (source.manifest !== undefined) {
      // 已解析对象也过同一校验器（归一化 + 拒绝非法字段 / 重复 id / 非有限数）。
      manifest = parseSplatManifest(source.manifest);
    } else {
      const url = source.url;
      if (url === undefined) throw new Error('SplatLayer.fromManifestAsync: 须提供 url 或 manifest');
      manifestUrl = url;
      let buffer: ArrayBuffer;
      try {
        buffer = await this._fetchTile(url, { signal: this._abortSignal() });
      } catch (err) {
        if (this._destroyed) return; // 初始化期间被销毁：取消导致的失败静默收尾
        throw err;
      }
      if (this._destroyed) return;
      manifest = parseSplatManifest(decodeUtf8(buffer));
    }
    if (this._destroyed) return;

    // 块模型的 axis：
    //  · PLY 块恒按 RDF 报告坐标系 → 用 manifest.source.coordinateSystem 推显式方向，防 RUB 源切出的
    //    PLY 块被二次翻转；
    //  · SPZ 块自带坐标系记录（无记录 = RUB）且 manifest 未声明坐标系时 → 透传层的 axis
    //    （auto = 读每个 .spz 自己的记录，不被强制 y-down 丢掉 RUB），选块器的朝向估计按 SPZ 缺省
    //    RUB（恒等）对齐。
    if (manifest.source.format === 'spz' && manifest.source.coordinateSystem === null) {
      this._tileAxis = this._axis;
      this._axisFix = resolveAxisFix(this._axis === 'auto' ? 'y-up' : this._axis, null);
    } else {
      this._axisFix = resolveAxisFix(this._axis, manifest.source.coordinateSystem);
      this._tileAxis = isIdentityAxis(this._axisFix) ? 'y-up' : 'y-down';
    }
    this._warnIfTooManyTiles(manifest.tiles.length);
    try {
      for (const tile of manifest.tiles) {
        const url = manifestUrl.length > 0 ? resolveManifestTileUrl(manifestUrl, tile.url) : tile.url;
        const descriptor: SplatTileDescriptor = {
          id: tile.id,
          count: tile.count,
          center: tile.center,
          radius: tile.radius,
          level: tile.level,
          ...(tile.bbox !== undefined ? { bbox: tile.bbox } : {}),
          url,
        };
        this._addEntry(descriptor);
      }
    } catch (err) {
      this._rollbackInit();
      throw err;
    }
    this._finishInit();
  }

  /** 初始化失败时回滚：销毁已建块模型（移出集合、释放 GPU）并清空内部表；层不挂接。 */
  private _rollbackInit(): void {
    for (const entry of this._tiles) {
      const model = entry.model;
      entry.model = null;
      entry.state = 'pending';
      if (model) model.destroy();
    }
    this._tiles = [];
    this._descriptors = [];
    this._byId.clear();
    this._byUrl.clear();
  }

  /** 共同收尾：就绪、挂接集合挂点。 */
  private _finishInit(): void {
    if (this._destroyed) return;
    this._isReady = true;
    if (!this._show) this._lastSelection = hiddenSelection();
    this._scene.splats.addLayer(this);
  }

  private _warnIfTooManyTiles(count: number): void {
    if (count > SPLAT_LAYER_DEFAULTS.maxTilesWarn) {
      console.warn(
        `SplatLayer: 块数 ${count} 超过 ${SPLAT_LAYER_DEFAULTS.maxTilesWarn}；每帧 CPU 开销随可见块数线性增长，`
        + `建议增大 tileTarget（当前 ${this._tileTarget}）`,
      );
    }
  }

  private _addEntry(descriptor: SplatTileDescriptor): SplatTileEntry {
    if (this._byId.has(descriptor.id)) {
      throw new Error(`SplatLayer: 块 id 重复（${descriptor.id}）`);
    }
    const entry: SplatTileEntry = {
      descriptor,
      state: 'pending',
      model: null,
      selected: false,
      lastSelectedFrame: 0,
    };
    this._tiles.push(entry);
    this._byId.set(descriptor.id, entry);
    this._descriptors.push(descriptor);
    if (descriptor.url !== undefined) this._byUrl.set(descriptor.url, entry);
    return entry;
  }

  /** 初始化阶段取数用的 AbortSignal（destroy 时 abort，避免初始化途中继续下载）。 */
  private _abortSignal(): AbortSignal {
    if (this._initAbort === null) this._initAbort = new AbortController();
    return this._initAbort.signal;
  }

  // ── 流送回调（LruTileCache 驱动；仅 manifest 源）────────────────────────────

  /** cache.loader：取块字节 → 解码 → count 校验 → 建块模型（show=false，待 onResident 后按选中态显示）。 */
  private async _loadTileModel(
    cacheEntry: SplatTileCacheEntry<SplatModel>,
    signal: AbortSignal,
  ): Promise<SplatModel> {
    const url = cacheEntry.url;
    const tileEntry = this._byUrl.get(url);
    const expectedCount = tileEntry?.descriptor.count ?? cacheEntry.count;
    const expectedId = tileEntry?.descriptor.id ?? url;
    const buffer = await this._fetchTile(url, { signal });
    if (signal.aborted || this._destroyed) throw new Error('SplatLayer: 块加载已取消');
    const data = await decodeSplatBuffer(buffer, { maxShDegree: this._maxShDegree, url });
    if (signal.aborted || this._destroyed) throw new Error('SplatLayer: 块加载已取消');
    if (data.count !== expectedCount) {
      throw new Error(
        `SplatLayer: 块 ${expectedId} 解码得到 ${data.count} 个高斯，与 manifest 的 count=${expectedCount} 不符`,
      );
    }
    const model = await SplatModel.fromDataAsync({
      data,
      scene: this._scene,
      modelMatrix: this.modelMatrix,
      scale: this.scale,
      axis: this._tileAxis,
      show: false,
    });
    if (signal.aborted || this._destroyed) {
      model.destroy(); // 取消 / 销毁后才就绪：新模型就地释放，不进集合
      throw new Error('SplatLayer: 块加载已取消');
    }
    return model;
  }

  /** cache.onResident：登记块模型，并按当前选中态显示。 */
  private _handleTileResident(cacheEntry: SplatTileCacheEntry<SplatModel>): void {
    const tileEntry = this._byUrl.get(cacheEntry.url);
    if (tileEntry === undefined) return;
    tileEntry.model = cacheEntry.value;
    tileEntry.state = 'resident';
    tileEntry.lastSelectedFrame = cacheEntry.lastSelectedFrame;
    if (this._show && tileEntry.selected && cacheEntry.value && !cacheEntry.value.show) {
      cacheEntry.value.show = true;
    }
  }

  /** cache.onEvict：销毁块模型（释放 GPU + 移出集合）；条目回到 pending（再选中时重新加载）。 */
  private _handleTileEvict(cacheEntry: SplatTileCacheEntry<SplatModel>): void {
    const tileEntry = this._byUrl.get(cacheEntry.url);
    const model = tileEntry?.model ?? cacheEntry.value;
    if (tileEntry !== undefined) {
      tileEntry.model = null;
      tileEntry.state = 'pending';
    }
    this._evictedTiles++;
    if (model) model.destroy();
  }

  /** cache.onError：重试耗尽 → failed；回调调用方 onTileError（不吞错）。 */
  private _handleTileError(cacheEntry: SplatTileCacheEntry<SplatModel>, error: Error): void {
    const tileEntry = this._byUrl.get(cacheEntry.url);
    if (tileEntry !== undefined) {
      tileEntry.state = 'failed';
      tileEntry.model = null;
    }
    const descriptor = tileEntry?.descriptor ?? {
      id: cacheEntry.url, count: cacheEntry.count, center: [0, 0, 0] as const,
      radius: 0, level: 0, url: cacheEntry.url,
    };
    this._onTileError?.(descriptor, error);
  }

  /** 条目的权威状态：流送源实时读 LruTileCache，运行时源看是否已建模型。 */
  private _stateOf(entry: SplatTileEntry): SplatTileState {
    const cache = this._cache;
    if (cache === null) return entry.model !== null ? 'resident' : entry.state;
    const url = entry.descriptor.url;
    if (url === undefined) return 'pending';
    const cacheEntry = cache.get(url);
    return cacheEntry === undefined ? 'pending' : cacheEntry.state;
  }
}


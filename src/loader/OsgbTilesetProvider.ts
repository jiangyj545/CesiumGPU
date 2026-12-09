/**
 * OsgbTileset – OSGB 倾斜摄影目录的懒加载树调度器（API 仿 Tileset3D）。
 *
 * ── 目录约定（ContextCapture / Smart3D）───────────────────────────────────
 *   <root>/Tile_+000_+000.osgb          根 PagedLOD：RangeList + FileNameList（无几何）
 *   <root>/Tile_+000_+000_L0_0.osgb     每个瓦片文件 = 一个 PagedLOD：
 *                                        ├─ 本文件内的几何（MatrixTransform → Geode，粗模）
 *                                        └─ FileNameList 中的外部子块（更细 LOD）
 *   RangeList[i] 对应 FileNameList[i]：文件名非空 = 外部子块；空 = 第 i 个 range 的
 *   子节点在本文件内（即该文件自己的粗模）。DISTANCE_FROM_EYE_POINT 模式下，
 *   视点到 LOD 中心距离落在 [min, max) 时显示第 i 个子节点。
 *
 * ── 每帧 update(camera, viewportHeight) 三段 ──────────────────────────────
 *   1. _selectTiles   视锥 6 平面剔除 + SSE 细分（RangeList 换算成几何误差后交给
 *                     computeTileSse / shouldRefine：DISTANCE 模式 sse > 阈值 ⇔ 距离 < range.max，
 *                     PIXEL_SIZE 模式 ⇔ 屏幕像素尺寸 > range.min）；
 *   2. _launchRequests 选中的未驻留瓦片按距离入队，并发上限；
 *   3. _buildRenderSet REPLACE：选中且已加载 → 显示；选中未加载 → 回退到最近的
 *                     「已加载且有几何」祖先（粗模顶上，子块就绪后自动隐藏）。
 *
 * ── 两段式延迟销毁（WebGPU 约束）─────────────────────────────────────────
 *   LRU 驱逐只把条目移入墓碑并 show=false；下一次 update() 开头才真正
 *   scene.primitives.remove（销毁仍被未提交 command buffer 引用的资源是违规的）。
 *   被驱逐瓦片留在树上置回「未加载」态（再次可见时重新请求，分支不会卡死在粗模）；
 *   它的后代随子树摘除（alive=false，在途请求完成后自弃）。recency 用单调 tick，
 *   选层时先点自己再点祖先 → 祖先恒比后代新，容量压力下总是后代先被驱逐。
 *
 * ── 放置矩阵 ─────────────────────────────────────────────────────────────
 *   每个文件自带绝对放置（MatrixTransform 把局部米制 ENU 顶点变到米制 ECEF，CC 约定）；
 *   `relativeChildTransforms: true` 时改为按「父瓦片矩阵 × 本文件矩阵」累计。
 *
 * ── 已知局限 ─────────────────────────────────────────────────────────────
 *   - 子块包围球在子块文件加载前沿用父块（OSGB 父文件不携带子块球）；
 *   - 懒树只能逐级下潜（每级一次请求往返）；
 *   - 外部子块范围不同时取并集阈值近似。
 */

import { Cartesian3 } from '../math/Cartesian3';
import { validateSseScale } from '../core/AutoQuality';
import type { Context } from '../renderer/Context';
import type { Scene } from '../scene/Scene';
import type { SseScaledSource } from '../scene/SseScaledSource';
import type { Camera } from '../scene/Camera';
import type { Primitive } from '../scene/Primitive';
import { TILESET_EARTH_SCALE } from '../tileset/TilesetContentLoader';
import { computeTileSse, shouldRefine } from '../tileset/Tileset3D';
import { fetchArrayBuffer } from './fetchWithGzip';
import {
  OSGB_RANGE_MODE,
  OsgbError,
} from './OsgbBinary';
import type { OsgbLodInfo, OsgbMeshEntry } from './OsgbData';
import {
  buildPrimitiveFromOsgb,
  computeOsgbMeshBounds,
  defaultOsgbTextureLoader,
  defaultOrigin,
  extractOsgbScene,
  loadOsgbTexture,
  osgbMatrixMaxScale,
  osgbMatrixMultiply,
  osgbMatrixTransformPoint,
  osgbToNormalized,
  parseOsgb,
} from './OsgbData';
import type { OsgbTextureLoader } from './OsgbData';
import type { OsgbVec3 } from './OsgbBinary';

/** 失败瓦片的重试窗口（限流 429 不是"瓦片不存在"）。 */
const FAILED_RETRY_MS = 30_000;
/** 单帧最多选中的瓦片数（防失控树打爆请求队列）。 */
const MAX_SELECTED_TILES = 256;
/** PagedLOD 中表示「无限远」的范围上界（≥ 此值视为恒细化）。 */
const FAR_RANGE = 1e20;

/** 文件取数函数签名（默认 fetchArrayBuffer；测试可注入）。 */
export type OsgbFetch = (url: string, init?: RequestInit) => Promise<ArrayBuffer>;

export interface OsgbTilesetOptions {
  /** 根 .osgb 的 URL（如 `/data/osgb/sample/Tile_+000_+000/Tile_+000_+000.osgb`）。 */
  url: string;
  /** 宿主场景（Primitive 注册目的地；Context 经私有字段取得）。 */
  scene: Scene;
  /** 细分屏幕误差阈值（像素）。默认 16。 */
  maximumSseError?: number;
  /** 允许加载的最高 OSGB 层级（L 序号；根文件无层级）。默认 Infinity。 */
  maximumLevel?: number;
  /** LRU 容量（驻留瓦片文件数，根不计）。默认 64。 */
  cacheCapacity?: number;
  /** 并发请求上限。默认 8。 */
  requestConcurrency?: number;
  /** 附加到 .osgb 与纹理请求的 HTTP 头。 */
  headers?: Record<string, string>;
  /**
   * 子瓦片文件内的 MatrixTransform 是否相对父瓦片矩阵累计。
   * 默认 false：每个文件自带绝对 ECEF 放置（ContextCapture / Smart3D 约定）。
   */
  relativeChildTransforms?: boolean;
  /** 纹理加载器覆盖；null = 不加载纹理（材质色）。默认 = OsgbData.defaultOsgbTextureLoader。 */
  textureLoader?: OsgbTextureLoader | null;
  /** 测试缝：替换文件取数。生产代码勿传。 */
  _fetch?: OsgbFetch;
}

export interface OsgbTilesetStats {
  /** 最近一次 update 选中的瓦片数。 */
  selected: number;
  /** 当前在途请求数。 */
  requested: number;
  /** LRU 驻留瓦片数（含根）。 */
  cached: number;
  /** 累计失败瓦片数。 */
  failed: number;
  /** 最近一次 update 实际可见瓦片数。 */
  drawn: number;
  /** 可见瓦片的三角形总数。 */
  triangles: number;
  /** 当前调度树上的节点总数（含未加载；被驱逐的子树摘掉后不再计入）。 */
  knownTiles: number;
  /** 当前可见的最高 OSGB 层级（无可见瓦片 = -1）。 */
  maxVisibleLevel: number;
}

/** 调度树节点（一个 .osgb 文件）。 */
export interface OsgbTileNode {
  /** 文件 URL（LRU key）。 */
  url: string;
  /** OSGB 层级：根文件 = -1，L0 = 0，… */
  level: number;
  parent: OsgbTileNode | null;
  children: OsgbTileNode[];
  /** 世界（归一化 ECEF）包围球——视锥剔除与 SSE 距离用。 */
  sphere: { center: Cartesian3; radius: number };
  /** 父 PagedLOD 的 range 模式；本节点加载后改为其自身外部子块范围的并集阈值（见 refineMin/refineMax）。 */
  rangeMode: number;
  /** 本节点「细化到外部子块」的距离下限 / 上限（DISTANCE 模式：米；PIXEL 模式 refineMin = 像素）。 */
  refineMin: number;
  refineMax: number;
  /** 到本瓦片 PagedLOD 的累计米制矩阵（relativeChildTransforms 模式下传给子块）。 */
  matrix: Float64Array | null;
  /** 已取回并组装完成。 */
  loaded: boolean;
  /** 节点仍在树中（被驱逐卸载的子树置 false，在途请求完成后自弃）。 */
  alive: boolean;
  /** 文件内网格（加载后填充）。 */
  meshes: OsgbMeshEntry[];
}

interface SelectedTile {
  node: OsgbTileNode;
  distance: number;
}

interface CacheEntry {
  url: string;
  node: OsgbTileNode;
  primitives: Primitive[];
  textures: GPUTexture[];
  triangles: number;
  /** 最近一次 recency tick（越大越新；选层时先点自己再点祖先 → 祖先恒比后代新）。 */
  lastTick: number;
}

/**
 * 瓦片 LRU（范式同 TilesetTileCache）：tick 序 = 新鲜度，驱逐进墓碑，
 * 下一次 flushDestroyed 才交还调度层真正销毁。根瓦片钉住不驱逐。
 */
class OsgbTileCache {
  private readonly _entries = new Map<string, CacheEntry>();
  private readonly _graveyard = new Map<string, { entry: CacheEntry; frame: number }>();
  private readonly _capacity: number;

  constructor(capacity: number) {
    this._capacity = Math.max(1, capacity);
  }

  get size(): number { return this._entries.size; }
  get pendingDestroy(): number { return this._graveyard.size; }

  has(url: string): boolean { return this._entries.has(url); }
  peek(url: string): CacheEntry | null { return this._entries.get(url) ?? null; }

  /** 刷新 recency（已驻留才生效）。 */
  touch(url: string, tick: number): void {
    const entry = this._entries.get(url);
    if (!entry) return;
    entry.lastTick = tick;
    this._entries.delete(url);
    this._entries.set(url, entry);
  }

  insert(entry: CacheEntry): void {
    this._entries.delete(entry.url);
    this._entries.set(entry.url, entry);
  }

  /** 立即移出驻留区并放进墓碑（不销毁）。返回条目（未驻留则 null）。 */
  retire(url: string, frame: number): CacheEntry | null {
    const entry = this._entries.get(url);
    if (!entry) return null;
    this._entries.delete(url);
    for (const p of entry.primitives) p.show = false;
    this._graveyard.set(url, { entry, frame });
    return entry;
  }

  /**
   * 驱逐超容量的最旧非根条目；对每个被驱逐条目调用 `onEvict`。
   * 软上限：tick ≥ `freshTick`（本帧选中链上）的条目不驱逐——全部都新鲜时允许
   * 暂时超容，避免「可见瓦片数 > 容量」时反复加载/驱逐的乒乓。
   */
  evictOverflow(freshTick: number, frame: number, onEvict: (entry: CacheEntry) => void): void {
    while (this._entries.size > this._capacity) {
      let oldestUrl: string | null = null;
      let oldestTick = Infinity;
      for (const [url, entry] of this._entries) {
        if (entry.node.level < 0 || entry.lastTick >= freshTick) continue;
        if (entry.lastTick < oldestTick) { oldestTick = entry.lastTick; oldestUrl = url; }
      }
      if (oldestUrl === null) break;
      const evicted = this.retire(oldestUrl, frame);
      if (!evicted) break;
      onEvict(evicted);
    }
  }

  forEach(cb: (entry: CacheEntry) => void): void {
    for (const entry of this._entries.values()) cb(entry);
  }

  /** 返回到期待销毁的墓碑条目并移出。 */
  flushDestroyed(frame: number): CacheEntry[] {
    const ready: CacheEntry[] = [];
    for (const [url, record] of this._graveyard) {
      if (frame - record.frame >= 1) {
        this._graveyard.delete(url);
        ready.push(record.entry);
      }
    }
    return ready;
  }

  /** 清空（驻留 + 墓碑）并返回全部条目，调用方负责销毁。 */
  destroyAll(): CacheEntry[] {
    const all = [...this._entries.values(), ...[...this._graveyard.values()].map((r) => r.entry)];
    this._entries.clear();
    this._graveyard.clear();
    return all;
  }
}

export class OsgbTileset {
  private readonly _url: string;
  private readonly _scene: Scene;
  private readonly _maximumSseError: number;
  /**
   * 全局 SSE 缩放系数（自动画质用）：细分**比较**阈值 = `_maximumSseError × _sseScale`。
   * 只放大比较阈值、不动 RangeList → geometricError 的换算（换算里的 `_maximumSseError`
   * 与阈值里的同时乘会完全抵消，选层纹丝不动——见 `_shouldRefine`）。
   * 系数为 1 时 `x × 1` 精确，缺省路径逐位不变；> 1 选更粗。
   * 构造时把自己登记进 Scene 的 LOD 源注册表，由自动画质运行时统一分发。
   */
  private _sseScale = 1;
  private readonly _maximumLevel: number;
  private readonly _requestConcurrency: number;
  private readonly _headers: Record<string, string> | undefined;
  private readonly _relativeChildTransforms: boolean;
  private readonly _textureLoader: OsgbTextureLoader | null;
  private readonly _fetch: OsgbFetch;
  private readonly _cache: OsgbTileCache;

  private _root: OsgbTileNode | null = null;
  private _readyPromise: Promise<void> | null = null;
  private _destroyed = false;
  private _frame = 0;
  /** 全局单调递增的 recency tick（选层时先点自己再点祖先 → 祖先恒比后代新，后代先被驱逐）。 */
  private _tick = 0;
  /** 本帧选层开始时的 tick：lastTick ≥ 它的条目属于本帧选中链（不驱逐）。 */
  private _frameTickBase = 0;
  private _selected: SelectedTile[] = [];
  private _drawn = 0;
  private _triangles = 0;
  private _maxVisibleLevel = -1;
  private readonly _inflight = new Map<string, Promise<void>>();
  private readonly _failed = new Map<string, number>();
  private _failedTotal = 0;
  /** 视锥 6 平面复用缓冲（24 floats）。 */
  private readonly _frustumPlanes = new Float32Array(24);

  constructor(options: OsgbTilesetOptions) {
    this._url = options.url;
    this._scene = options.scene;
    this._maximumSseError = options.maximumSseError ?? 16;
    this._maximumLevel = options.maximumLevel ?? Number.POSITIVE_INFINITY;
    this._requestConcurrency = Math.max(1, options.requestConcurrency ?? 8);
    this._headers = options.headers;
    this._relativeChildTransforms = options.relativeChildTransforms ?? false;
    this._textureLoader = options.textureLoader === undefined
      ? defaultTextureLoaderFor(this._context)
      : options.textureLoader;
    this._fetch = options._fetch ?? ((url, init) => fetchArrayBuffer(url, { init }));
    this._cache = new OsgbTileCache(options.cacheCapacity ?? 64);
    // 登记为 Scene 的 LOD 源（自动画质经注册表下发 SSE 系数）。可选调用：集成测试的
    // 假 scene 没有这个方法，不能因此让构造失败。
    (this._scene as Scene & { registerLodSource?: (s: SseScaledSource) => void }).registerLodSource?.(this);
  }

  /** 根瓦片节点（ready 前为 null）。 */
  get rootNode(): OsgbTileNode | null { return this._root; }

  /** 全局 SSE 缩放系数（自动画质用）。只放大细分比较阈值：> 1 选更粗；1 = 构造期阈值（缺省）。 */
  get sseScale(): number { return this._sseScale; }

  /**
   * 设定全局 SSE 缩放系数（自动画质用）。只放大细分比较阈值：> 1 选更粗；1 = 构造期
   * 阈值（缺省）。幂等——值不变不写。下一次 {@link update} 重选即生效（选层每次调用
   * 无条件重算，不需要额外失效逻辑）。
   * @throws RangeError 非有限或 ≤ 0。
   */
  setSseScale(v: number): void {
    const s = validateSseScale(v); // 非有限或 ≤ 0 → RangeError
    if (s !== this._sseScale) this._sseScale = s;
  }

  /** 就绪 = 根文件已取回解析并完成子块发现。幂等（重复调用同 Promise）。 */
  ready(): Promise<void> {
    if (!this._readyPromise) {
      this._readyPromise = this._loadRoot();
    }
    return this._readyPromise;
  }

  /** 最近一次 update 的统计快照。 */
  get stats(): OsgbTilesetStats {
    return {
      selected: this._selected.length,
      requested: this._inflight.size,
      cached: this._cache.size,
      failed: this._failedTotal,
      drawn: this._drawn,
      triangles: this._triangles,
      knownTiles: this._root ? countNodes(this._root) : 0,
      maxVisibleLevel: this._maxVisibleLevel,
    };
  }

  /** 遍历驻留瓦片（不刷新 recency）。 */
  forEachCachedTile(cb: (node: OsgbTileNode, primitives: Primitive[]) => void): void {
    this._cache.forEach((entry) => cb(entry.node, entry.primitives));
  }

  /** 每帧调度入口（Viewer.preRender 中调用）。ready 前调用是安全的 no-op。 */
  update(camera: Camera, viewportHeight: number = 1080): void {
    if (this._destroyed || this._root === null) return;

    this._frame++;
    // 两段式销毁第 2 段：上一帧驱逐的条目此刻才真正 remove/destroy
    this._flushDestroyed();

    this._selectTiles(camera, viewportHeight);
    this._evictStale();
    this._launchRequests();
    this._buildRenderSet();
  }

  /** 销毁：卸载全部 Primitive/纹理，清空调度状态；在途请求完成后自弃。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    // 先从 Scene 的 LOD 源注册表注销：此后自动画质不再向一个已销毁的瓦片集下发系数。
    // 可选调用的理由同构造里的登记（假 scene 没有这个方法）。
    (this._scene as Scene & { unregisterLodSource?: (s: SseScaledSource) => void }).unregisterLodSource?.(this);
    for (const entry of this._cache.destroyAll()) this._disposeEntry(entry);
    this._inflight.clear();
    this._failed.clear();
    this._selected = [];
    this._drawn = 0;
    this._triangles = 0;
    this._maxVisibleLevel = -1;
  }

  // ── 根加载 ────────────────────────────────────────────────────────────────

  private get _context(): Context {
    return (this._scene as unknown as { _context: Context })._context;
  }

  private async _loadRoot(): Promise<void> {
    const buffer = await this._fetch(this._url, this._headers ? { headers: this._headers } : undefined);
    if (this._destroyed) return;
    // 根文件先占位（球 = 整球），_loadTile 内按 PagedLOD Center/Radius 换成真实球
    const rootNode: OsgbTileNode = {
      url: this._url,
      level: -1,
      parent: null,
      children: [],
      sphere: { center: new Cartesian3(0, 0, 0), radius: 1 },
      rangeMode: OSGB_RANGE_MODE.DISTANCE_FROM_EYE_POINT,
      refineMin: 0,
      refineMax: Number.POSITIVE_INFINITY,
      matrix: null,
      loaded: false,
      alive: true,
      meshes: [],
    };
    this._root = rootNode;
    // 根文件的几何（通常没有）与子块发现走同一条加载路径
    await this._loadTile(rootNode, buffer);
  }

  // ── 1. 选择 ───────────────────────────────────────────────────────────────

  private _selectTiles(camera: Camera, viewportHeight: number): void {
    const planes = extractFrustumPlanes(camera.viewProjectionMatrix.values, this._frustumPlanes);
    const camPos = camera.position;
    const fovY = camera.frustum.fovy;

    const selected: SelectedTile[] = [];
    const stack: OsgbTileNode[] = [this._root as OsgbTileNode];
    while (stack.length > 0) {
      const node = stack.pop() as OsgbTileNode;
      const sphere = node.sphere;

      let outside = false;
      for (let i = 0; i < 6; i++) {
        const o = i * 4;
        const d = planes[o] * sphere.center.x + planes[o + 1] * sphere.center.y + planes[o + 2] * sphere.center.z + planes[o + 3];
        if (d < -sphere.radius) { outside = true; break; }
      }
      if (outside) continue;

      const distance = Math.max(Cartesian3.distance(camPos, sphere.center), 1e-9);
      if (this._shouldRefine(node, distance, viewportHeight, fovY) && selected.length < MAX_SELECTED_TILES) {
        for (let i = node.children.length - 1; i >= 0; i--) stack.push(node.children[i]);
      } else {
        selected.push({ node, distance });
      }
    }

    // LRU recency：先点选中的瓦片、再沿祖先链逐级刷新 → 祖先的 tick 恒大于后代
    this._frameTickBase = this._tick;
    for (const { node } of selected) {
      let cursor: OsgbTileNode | null = node;
      while (cursor !== null) {
        this._cache.touch(cursor.url, ++this._tick);
        cursor = cursor.parent;
      }
    }
    this._selected = selected;
  }

  /** 细分决策：RangeList 换算几何误差 → computeTileSse / shouldRefine（level = OSGB 层级）。 */
  private _shouldRefine(node: OsgbTileNode, distance: number, viewportHeight: number, fovY: number): boolean {
    const hasChildren = node.children.length > 0;
    if (!hasChildren) return false;

    const distanceMeters = distance * TILESET_EARTH_SCALE;
    // 记基准阈值 S0 = _maximumSseError、全局系数 k = _sseScale。下面两处换算**刻意只用
    // S0**：S0 在换算后的 sse 与比较阈值里各出现一次，若连换算一起乘 k 会两边同乘、
    // 完全抵消（改了系数选层却不变）；系数只乘在末尾 shouldRefine 的比较阈值上。
    let geometricError: number;
    if (node.rangeMode === OSGB_RANGE_MODE.PIXEL_SIZE_ON_SCREEN) {
      // 球的屏幕像素尺寸 px = 2r_m·vh/(d_m·2tan)；取 ge = 2r_m·S0/rangeMin
      // → sse(ge) = px·S0/rangeMin → sse > S0·k ⇔ px > rangeMin·k
      const diameterMeters = 2 * node.sphere.radius * TILESET_EARTH_SCALE;
      geometricError = node.refineMin > 0 ? (diameterMeters * this._maximumSseError) / node.refineMin : Number.POSITIVE_INFINITY;
    } else {
      // sse(ge) = ge·vh/(d_m·2tan)；取 ge = refineMax·2tan·S0/vh
      // → sse > S0·k ⇔ d_m < refineMax/k（k = 1 时与视口 / fov 无关地等价于 OSG 距离范围判定）
      geometricError = node.refineMax >= FAR_RANGE
        ? Number.POSITIVE_INFINITY
        : (node.refineMax * 2 * Math.tan(fovY * 0.5) * this._maximumSseError) / viewportHeight;
    }
    const sse = computeTileSse(geometricError, distance, viewportHeight, fovY);
    const refined = shouldRefine(sse, this._maximumSseError * this._sseScale, node.level, this._maximumLevel, hasChildren);
    if (!refined) return false;
    if (node.rangeMode === OSGB_RANGE_MODE.DISTANCE_FROM_EYE_POINT && distanceMeters < node.refineMin) return false;
    return true;
  }

  /**
   * 容量压力下驱逐陈旧瓦片（选层刷新 recency 之后：本帧选中链上的条目不驱逐，
   * 见 OsgbTileCache.evictOverflow 的软上限）。被驱逐瓦片的子树一并脱离。
   */
  private _evictStale(): void {
    this._cache.evictOverflow(this._frameTickBase, this._frame, (entry) => this._unloadTile(entry.node));
  }

  // ── 2. 请求 ───────────────────────────────────────────────────────────────

  private _launchRequests(): void {
    const queue: SelectedTile[] = [];
    for (const item of this._selected) {
      const node = item.node;
      // 本帧选层后被驱逐（已从树上摘掉）的节点不再请求
      if (!node.alive || node.loaded || this._inflight.has(node.url) || this._isFailed(node.url)) continue;
      queue.push(item);
    }
    queue.sort((a, b) => a.distance - b.distance);
    for (const item of queue) {
      if (this._inflight.size >= this._requestConcurrency) break;
      this._startRequest(item.node);
    }
  }

  private _startRequest(node: OsgbTileNode): void {
    const task = this._loadTile(node);
    this._inflight.set(node.url, task);
    void task
      .catch((error: unknown) => {
        // 单瓦片失败不炸整树：计数 + console.error + 30s 重试窗口
        this._failed.set(node.url, performance.now());
        this._failedTotal++;
        console.error(`OsgbTileset: 瓦片加载失败 ${node.url}`, error);
      })
      .finally(() => {
        this._inflight.delete(node.url);
      });
  }

  private _isFailed(url: string): boolean {
    const failedAt = this._failed.get(url);
    if (failedAt === undefined) return false;
    if (performance.now() - failedAt > FAILED_RETRY_MS) {
      this._failed.delete(url);
      return false;
    }
    return true;
  }

  /** 取回并解析一个瓦片文件：发现子块 → 更新包围球 → 组装 Primitive + 纹理 → 入缓存。 */
  private async _loadTile(node: OsgbTileNode, prefetched?: ArrayBuffer): Promise<void> {
    const buffer = prefetched ?? await this._fetch(node.url, this._headers ? { headers: this._headers } : undefined);
    if (this._destroyed || !node.alive) return;

    const root = parseOsgb(buffer);
    const scene = extractOsgbScene(root);
    if (this._destroyed || !node.alive) return;

    const context = this._context;
    const primitives: Primitive[] = [];
    const textures: GPUTexture[] = [];
    let triangles = 0;
    let perMeshTextures: Array<GPUTexture | null> = [];
    try {
      for (const mesh of scene.meshes) {
        const origin = defaultOrigin(mesh);
        // 纹理由本调度器显式加载并持有（瓦片驱逐时可在途释放；不交给 Primitive 自行挂接）
        const primitive = buildPrimitiveFromOsgb(context, mesh, { origin: [origin[0], origin[1], origin[2]], textureLoader: null });
        primitives.push(primitive);
        triangles += mesh.geometry.indices.length / 3;
      }
    } catch (error) {
      for (const p of primitives) p.destroy();
      throw error;
    }
    // 几何组装成功后才把子块挂上树、更新包围球（失败的瓦片保持"未知叶子"，不污染调度树）
    this._attachChildren(node, scene.lods);
    this._updateSphere(node, scene.lods, scene.meshes);

    try {
      const textureJobs = scene.meshes.map((mesh) => (mesh.texture && this._textureLoader
        ? loadOsgbTexture(context, this._textureLoader, mesh.texture, node.url)
          .catch((error: unknown) => {
            // 纹理失败降级为材质色：记录（不静默）但不让整块瓦片失败
            console.warn(`OsgbTileset: 纹理加载失败（${node.url}）`, error);
            return null;
          })
        : Promise.resolve(null)));
      perMeshTextures = await Promise.all(textureJobs);
      for (const tex of perMeshTextures) if (tex) textures.push(tex);
    } catch (error) {
      for (const p of primitives) p.destroy();
      for (const tex of textures) tex.destroy();
      throw error;
    }

    // 等待纹理期间被驱逐 / 销毁：释放，不上屏
    if (this._destroyed || !node.alive) {
      this._disposeResources(primitives, textures);
      return;
    }

    // 逐 Primitive 注册（show=false 入场，显隐由渲染集统一决定）
    scene.meshes.forEach((_mesh, i) => {
      const tex = perMeshTextures[i];
      if (tex) primitives[i].setTexture(tex);
      primitives[i].show = false;
      this._scene.addPrimitive(primitives[i]);
    });
    node.loaded = true;
    node.meshes = scene.meshes;
    this._cache.insert({ url: node.url, node, primitives, textures, triangles, lastTick: this._tick });
  }

  // ── 3. 渲染集（REPLACE + 祖先回退）───────────────────────────────────────

  private _buildRenderSet(): void {
    const selectedSet = new Set<OsgbTileNode>();
    const fallback = new Set<OsgbTileNode>();
    for (const { node } of this._selected) {
      selectedSet.add(node);
      if (!node.loaded) {
        for (let a = node.parent; a !== null; a = a.parent) {
          const entry = this._cache.peek(a.url);
          if (entry && entry.primitives.length > 0) { fallback.add(a); break; }
        }
      }
    }

    let drawn = 0;
    let triangles = 0;
    let maxLevel = -1;
    this._cache.forEach((entry) => {
      const node = entry.node;
      const visible = (selectedSet.has(node) && node.loaded) || fallback.has(node);
      for (const primitive of entry.primitives) primitive.show = visible;
      if (visible && entry.primitives.length > 0) {
        drawn++;
        triangles += entry.triangles;
        if (node.level > maxLevel) maxLevel = node.level;
      }
    });
    this._drawn = drawn;
    this._triangles = triangles;
    this._maxVisibleLevel = maxLevel;
  }

  // ── 子块发现 / 包围球 ─────────────────────────────────────────────────────

  private _attachChildren(node: OsgbTileNode, lods: OsgbLodInfo[]): void {
    // 本节点自己的细化阈值 = 其 PagedLOD 全部外部子块范围的并集
    let refineMin = Number.POSITIVE_INFINITY;
    let refineMax = Number.NEGATIVE_INFINITY;
    let rangeMode = node.rangeMode;
    for (const lod of lods) {
      const matrix = this._relativeChildTransforms && node.matrix
        ? osgbMatrixMultiply(node.matrix, lod.matrix)
        : lod.matrix;
      const lodSphere = lodSphereWorld(lod, matrix);
      for (let i = 0; i < lod.ranges.length; i++) {
        const fileName = lod.fileNames[i] ?? '';
        if (!fileName) continue; // 空 = 该 range 的子节点在本文件内（即本瓦片自身几何）
        const url = resolveOsgbTileUrl(fileName, node.url, lod.databasePath);
        const [lo, hi] = lod.ranges[i];
        if (lo < refineMin) refineMin = lo;
        if (hi > refineMax) refineMax = hi;
        rangeMode = lod.rangeMode;
        if (node.children.some((c) => c.url === url)) continue;
        const child: OsgbTileNode = {
          url,
          level: node.level + 1,
          parent: node,
          children: [],
          // 子块自身包围球要等其文件加载后才知道：先沿用父 PagedLOD 的球
          sphere: lodSphere ?? node.sphere,
          rangeMode: lod.rangeMode,
          refineMin: 0,
          refineMax: Number.POSITIVE_INFINITY,
          matrix,
          loaded: false,
          alive: true,
          meshes: [],
        };
        node.children.push(child);
      }
    }
    if (refineMax > Number.NEGATIVE_INFINITY) {
      node.refineMin = refineMin;
      node.refineMax = refineMax;
      node.rangeMode = rangeMode;
    }
  }

  /** 用瓦片自己的 PagedLOD Center/Radius（或几何包围盒）替换继承自父块的球。 */
  private _updateSphere(node: OsgbTileNode, lods: OsgbLodInfo[], meshes: OsgbMeshEntry[]): void {
    let best: { center: Cartesian3; radius: number } | null = null;
    for (const lod of lods) {
      if (!lod.center || !(lod.radius > 0)) continue;
      const matrix = this._relativeChildTransforms && node.matrix ? osgbMatrixMultiply(node.matrix, lod.matrix) : lod.matrix;
      const sphere = sphereFromLodCenter(lod.center, lod.radius, matrix);
      if (!best || sphere.radius > best.radius) best = sphere;
    }
    if (!best && meshes.length > 0) {
      const min: [number, number, number] = [Infinity, Infinity, Infinity];
      const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
      for (const mesh of meshes) {
        const b = computeOsgbMeshBounds(mesh);
        for (let k = 0; k < 3; k++) {
          if (b.min[k] < min[k]) min[k] = b.min[k];
          if (b.max[k] > max[k]) max[k] = b.max[k];
        }
      }
      const center: [number, number, number] = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];
      best = {
        center: new Cartesian3(...osgbToNormalized(center)),
        radius: (0.5 * Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2])) / TILESET_EARTH_SCALE,
      };
    }
    if (best) node.sphere = best;
  }

  // ── 延迟销毁 / 卸载 ───────────────────────────────────────────────────────

  /** 两段式第 2 段：墓碑条目真正从场景移除并销毁。 */
  private _flushDestroyed(): void {
    for (const entry of this._cache.flushDestroyed(this._frame)) this._disposeEntry(entry);
  }

  /**
   * 驱逐某瓦片：自身留在树上但置回「未加载」态（父节点仍知道它的存在，再次可见时
   * 重新请求），条目退休（Primitive 下一帧销毁）；它的后代随子树一并退休并摘除
   * （alive=false，在途请求完成后自弃）。
   */
  private _unloadTile(node: OsgbTileNode): void {
    node.loaded = false;
    node.meshes = [];
    for (const child of node.children) this._detachSubtree(child);
    node.children = [];
    this._cache.retire(node.url, this._frame);
  }

  /** 摘除整棵子树：节点从调度树消失（alive=false），驻留条目退休。 */
  private _detachSubtree(node: OsgbTileNode): void {
    node.alive = false;
    node.loaded = false;
    node.meshes = [];
    for (const child of node.children) this._detachSubtree(child);
    node.children = [];
    node.parent = null;
    this._cache.retire(node.url, this._frame);
  }

  /** 从场景卸载并销毁一个瓦片的全部 GPU 资源。 */
  private _disposeEntry(entry: CacheEntry): void {
    for (const primitive of entry.primitives) {
      if (this._scene.primitives.contains(primitive)) this._scene.primitives.remove(primitive); // 内部 destroy()
      else primitive.destroy();
    }
    for (const texture of entry.textures) texture.destroy();
  }

  private _disposeResources(primitives: Primitive[], textures: GPUTexture[]): void {
    for (const p of primitives) p.destroy();
    for (const tex of textures) tex.destroy();
  }
}

// ── 纯函数辅助 ───────────────────────────────────────────────────────────────

/** 当前树上的节点总数（深度优先计数，含未加载）。 */
function countNodes(node: OsgbTileNode): number {
  let count = 1;
  for (const child of node.children) count += countNodes(child);
  return count;
}

/** 缺省纹理加载器（绑定宿主 Context）。 */
function defaultTextureLoaderFor(context: Context): OsgbTextureLoader {
  return (ref, baseUrl) => defaultOsgbTextureLoader(context, ref, baseUrl);
}

/** 从 viewProj（列主序）抽 6 平面（Gribb/Hartmann），法向归一化。 */
function extractFrustumPlanes(values: Float32Array, p: Float32Array): Float32Array {
  const a0 = values[0], a1 = values[4], a2 = values[8], a3 = values[12];
  const b0 = values[1], b1 = values[5], b2 = values[9], b3 = values[13];
  const c0 = values[2], c1 = values[6], c2 = values[10], c3 = values[14];
  const d0 = values[3], d1 = values[7], d2 = values[11], d3 = values[15];
  setPlane(p, 0, d0 + a0, d1 + a1, d2 + a2, d3 + a3);
  setPlane(p, 1, d0 - a0, d1 - a1, d2 - a2, d3 - a3);
  setPlane(p, 2, d0 + b0, d1 + b1, d2 + b2, d3 + b3);
  setPlane(p, 3, d0 - b0, d1 - b1, d2 - b2, d3 - b3);
  setPlane(p, 4, d0 + c0, d1 + c1, d2 + c2, d3 + c3);
  setPlane(p, 5, d0 - c0, d1 - c1, d2 - c2, d3 - c3);
  return p;
}

function setPlane(p: Float32Array, slot: number, a: number, b: number, c: number, d: number): void {
  const len = Math.hypot(a, b, c) || 1;
  const o = slot * 4;
  p[o] = a / len; p[o + 1] = b / len; p[o + 2] = c / len; p[o + 3] = d / len;
}

/** PagedLOD 的 Center/Radius（局部米制）经矩阵映射为世界（归一化）球；无 Center 时 null。 */
function lodSphereWorld(lod: OsgbLodInfo, matrix: Float64Array): { center: Cartesian3; radius: number } | null {
  if (!lod.center || !(lod.radius > 0)) return null;
  return sphereFromLodCenter(lod.center, lod.radius, matrix);
}

function sphereFromLodCenter(center: OsgbVec3, radius: number, matrix: Float64Array): { center: Cartesian3; radius: number } {
  const c: [number, number, number] = [0, 0, 0];
  osgbMatrixTransformPoint(matrix, center[0], center[1], center[2], c);
  return {
    center: new Cartesian3(...osgbToNormalized(c)),
    radius: Math.max((radius * osgbMatrixMaxScale(matrix)) / TILESET_EARTH_SCALE, 1e-9),
  };
}

/**
 * 外部子块 URL：`databasePath + fileName` 相对父 .osgb 所在目录。
 * 兼容 Windows 产出的反斜杠与绝对路径（只取文件名部分），非法输入抛 OsgbError。
 */
export function resolveOsgbTileUrl(fileName: string, parentUrl: string, databasePath = ''): string {
  let name = fileName.replace(/\\/g, '/').trim();
  if (!name) throw new OsgbError('OsgbTileset: PagedLOD 的外部子块文件名为空');
  // 绝对路径（盘符 / UNC / 前导 /）：只取basename，按相对父目录解析
  if (/^[a-zA-Z]:/.test(name) || name.startsWith('//')) name = name.slice(name.lastIndexOf('/') + 1);
  else if (name.startsWith('/')) name = name.slice(1);
  const base = databasePath.replace(/\\/g, '/');
  const joined = base && !name.startsWith(base) ? (base.endsWith('/') ? base : base + '/') + name : name;
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(joined)) return joined;
  const slash = parentUrl.lastIndexOf('/');
  const dir = slash >= 0 ? parentUrl.slice(0, slash + 1) : '';
  return dir + joined;
}

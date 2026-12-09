/**
 * Tileset3D – 3DTiles 树调度器（P3 主类，仿 TerrainLayer 三段式）。
 *
 * 每帧 `update(camera, viewportHeight)` 三段：
 *   1. _selectTiles      —— 树遍历（显式栈）：视锥 6 平面剔除 +
 *                          SSE 细分（geometricError 直接进屏幕误差公式）
 *                          + maxLevel/数量上限（地平线剔除 TODO，见下）；
 *   2. _launchRequests   —— 选中但未驻留的 content 入队：去重（驻留/在途/
 *                          失败窗口）、近者优先、祖先优先、并发上限 8；
 *   3. _buildRenderSet   —— 渲染集状态机（REPLACE/ADD，见下）逐 Primitive
 *                          设 show；上一帧驱逐的墓碑条目此刻真正销毁。
 *
 * ── REPLACE / ADD 渲染集状态机 ─────────────────────────────────────────
 * 记 selected = 本帧 SSE 选中的最深节点集合，loaded = 内容在 LRU 驻留：
 *   - 选中且 loaded                     → 渲染（REPLACE/ADD 同）；
 *   - 选中且未 loaded                   → 自身不画，向上回退：最近的
 *     「有 content 且 loaded」祖先标记为 fallback 渲染（REPLACE 祖先
 *     因此在子未就绪期间保持可见，子全就绪后自动隐藏）；
 *   - 未选中、refine=ADD、是某选中节点的祖先且 loaded → 常驻渲染；
 *   - 未选中、refine=REPLACE、loaded、无未就绪选中后代     → show=false。
 * 祖先 content 加载优先于叶子（_launchRequests 中祖先以
 * `distance - ANCESTOR_PRIORITY` 入队排前）——没有粗层父级，回退链就断了。
 *
 * ── 延迟销毁（两段式）────────────────────────────────────────────────
 * LRU 驱逐先隐藏（show=false，当帧不再提交），下一帧 update() 开头
 * flushDestroyed 后才 scene.primitives.remove（WebGPU 不允许销毁仍被
 * 未提交 command buffer 引用的资源）。
 *
 * ── TODO ──────────────────────────────────────────────────────────────
 * - 地平线剔除未实现（地形/影像层的锥测依赖瓦片贴地假设；3DTiles 内容
 *   可离地，直接套用会误剔高空瓦片）。当前只有视锥 + MAX_SELECTED 兜底。
 * - 3DTiles 1.1 多内容（contents[]）只取第一个。
 * - pnts 点云未支持：console.warn 后计入 failed（不发起网络请求）。
 */

import { Cartesian3 } from '../math/Cartesian3';
import { Context } from '../renderer/Context';
import type { Scene } from '../scene/Scene';
import type { SseScaledSource } from '../scene/SseScaledSource';
import type { Camera } from '../scene/Camera';
import { validateSseScale } from '../core/AutoQuality';
import {
  fetchTilesetJson,
  parseTileset,
  TILESET_EARTH_SCALE,
} from './TilesetContentLoader';
import type { TileNode, TileUrlDecorator } from './TilesetContentLoader';
import { TilesetTileCache } from './TilesetTileCache';
import type { TileCacheEntry, TileCacheEntryExtras } from './TilesetTileCache';
import { loadTileContent, applyVertexProcessorToInterleaved } from './TilesetPrimitive';
import type {
  BuiltTileContent,
  TileContentLoader,
  TilesetVertexProcessor,
} from './TilesetPrimitive';
import {
  Cesium3DTileFeature,
  tilesetPickRegistry,
} from './Cesium3DTileFeature';
import { TilesetFlattenModifier } from './TilesetModifier';
import type { TilesetFlattenRegion } from './TilesetModifier';

/** 失败瓦片的重试窗口（限流 429 不是"瓦片不存在"，窗口过后可重试）。 */
const FAILED_RETRY_MS = 30_000;
/** 单帧最多选中的瓦片数（防失控树打爆请求队列）。 */
const MAX_SELECTED_TILES = 256;
/** 祖先 content 请求的排序加成（比叶子先入队）。 */
const ANCESTOR_PRIORITY = 1e6;
/** 压平重算每帧时间预算（毫秒）；超出部分留到后续 update 分片处理。 */
const FLATTEN_FRAME_BUDGET_MS = 6;

export interface Tileset3DOptions {
  /** tileset.json URL（相对页面基址解析）。 */
  url: string;
  /** 宿主场景（Primitive 注册目的地；Context 经私有字段取得）。 */
  scene: Scene;
  /** 细分屏幕误差阈值（像素）。默认 16。 */
  maximumSseError?: number;
  /** 最大树深（根 = 0）。默认 Infinity。 */
  maximumLevel?: number;
  /** LRU 容量（content 条目数）。默认 64。 */
  cacheCapacity?: number;
  /** 并发请求上限。默认 8。 */
  requestConcurrency?: number;
  /** 每请求 URL 加工钩子（Google key 注入）。 */
  urlDecorator?: TileUrlDecorator;
  /** 附加到 tileset.json 与 content 请求的 HTTP 头（P1-F 认证）。 */
  headers?: Record<string, string>;
  /**
   * 顶点处理钩子（压平 / 自定义改写）：组装时对新瓦片、`setFlattenRegions`
   * 对已驻留瓦片均会调用。返回新数组 = 替换位置分量（法线 / UV 不动）；
   * 返回 null = 不处理。可选，不传时与历史行为一致。
   */
  vertexProcessor?: TilesetVertexProcessor | null;
  /**
   * 测试缝：替换 content 加载（集成测试注入假 Primitive，不触网）。
   * 生产代码勿传。
   */
  _contentLoader?: TileContentLoader;
}

export interface Tileset3DStats {
  /** 最近一次 update 选中的瓦片数。 */
  selected: number;
  /** 当前在途请求数。 */
  requested: number;
  /** LRU 驻留 content 数。 */
  cached: number;
  /** 累计失败 content 数（pnts 不支持也计入）。 */
  failed: number;
  /** 最近一次 update 实际可见瓦片数（渲染集）。 */
  drawn: number;
}

// ── SSE 纯函数（tests/tileset/sse.spec.ts 直接覆盖）─────────────────────────

/**
 * 屏幕空间误差（像素）。geometricError 是 3DTiles 原始米制值，先 /R
 * 归一化再进公式（与 ImageryLayer 的 sse = worldSize × vh / (d·2tan(fovy/2))
 * 同构，这里 worldSize 即 geometricError/R）。`fovRadians` 是**纵向**视场角
 * （`camera.frustum.fovy`；Cesium 规则下 `frustum.fov` 在宽屏下是横向角）。
 */
export function computeTileSse(
  geometricErrorMeters: number,
  distanceNormalized: number,
  viewportHeight: number,
  fovRadians: number,
  earthScale: number = TILESET_EARTH_SCALE
): number {
  const dist = Math.max(distanceNormalized, 1e-9);
  return (
    (geometricErrorMeters / earthScale) *
    (viewportHeight / (dist * 2.0 * Math.tan(fovRadians * 0.5)))
  );
}

/** 细分决策：sse 超阈值 且 有子级 且 未到最大深度。 */
export function shouldRefine(
  sse: number,
  maximumSseError: number,
  level: number,
  maximumLevel: number,
  hasChildren: boolean
): boolean {
  return hasChildren && level < maximumLevel && sse > maximumSseError;
}

// ── 主类 ─────────────────────────────────────────────────────────────────────

interface SelectedTile {
  node: TileNode;
  distance: number;
}

export class Tileset3D {
  private readonly _url: string;
  private readonly _scene: Scene;
  private readonly _maximumSseError: number;
  /**
   * 全局 SSE 缩放系数（自动画质用）：细分比较阈值 = `_maximumSseError × _sseScale`。
   * 只放大比较阈值、不动 SSE 本身——系数为 1 时 `x × 1` 精确，缺省路径逐位不变；
   * > 1 选更粗。构造时把自己登记进 Scene 的 LOD 源注册表，由自动画质运行时统一分发。
   */
  private _sseScale = 1;
  private readonly _maximumLevel: number;
  private readonly _requestConcurrency: number;
  private readonly _urlDecorator?: TileUrlDecorator;
  private readonly _headers: Record<string, string> | undefined;
  private readonly _loadContent: TileContentLoader;

  private readonly _cache: TilesetTileCache;
  /** 在途 content 请求（key = resolvedUrl）。 */
  private readonly _inflight = new Map<string, Promise<void>>();
  /** 失败表：key → 失败时刻（performance.now()），窗口内不重试。 */
  private readonly _failed = new Map<string, number>();
  private _failedTotal = 0;

  private _root: TileNode | null = null;
  private _readyPromise: Promise<void> | null = null;
  private _destroyed = false;

  private _frame = 0;
  private _selected: SelectedTile[] = [];
  private _drawn = 0;
  /** 视锥 6 平面复用缓冲（24 floats）。 */
  private readonly _frustumPlanes = new Float32Array(24);

  // ── 顶点处理 / 压平 / 单体高亮 ─────────────────────────────────────────
  private _vertexProcessor: TilesetVertexProcessor | null;
  /** 内置压平器：regions 由 setFlattenRegions 管理，在 _recomputeEntry 里施加。 */
  private readonly _flatten = new TilesetFlattenModifier();
  private _flattenActive = false;
  /** 待重算压平的驻留瓦片 key 队列（setFlattenRegions / clearFlattenRegions 填入）。 */
  private readonly _flattenPending = new Set<string>();
  private readonly _flattenOrder: string[] = [];
  /** 压平统计（QA 探针 / 面板）。 */
  private _appliedTileCount = 0;
  private _appliedVertexCount = 0;
  /** 瓦片加载完成回调（TilesetClassificationManager.attach 订阅）。 */
  private readonly _tileLoadedListeners = new Set<(entry: TileCacheEntry) => void>();

  constructor(options: Tileset3DOptions) {
    this._url                = options.url;
    this._scene              = options.scene;
    this._maximumSseError    = options.maximumSseError ?? 16;
    this._maximumLevel       = options.maximumLevel ?? Number.POSITIVE_INFINITY;
    this._requestConcurrency = Math.max(1, options.requestConcurrency ?? 8);
    this._urlDecorator       = options.urlDecorator;
    this._headers            = options.headers;
    this._loadContent        = options._contentLoader ?? loadTileContent;
    this._cache              = new TilesetTileCache({ capacity: options.cacheCapacity ?? 64 });
    this._vertexProcessor    = options.vertexProcessor ?? null;
    // 登记为 Scene 的 LOD 源（自动画质经注册表下发 SSE 系数）。可选调用：集成测试的
    // 假 scene 没有这个方法，不能因此让构造失败（同 _requestRenderIfNeeded 的先例）。
    (this._scene as Scene & { registerLodSource?: (s: SseScaledSource) => void }).registerLodSource?.(this);
  }

  /** 根节点（ready 前为 null）。 */
  get root(): TileNode | null { return this._root; }

  /** 当前顶点处理钩子（null = 未设置）。 */
  get vertexProcessor(): TilesetVertexProcessor | null { return this._vertexProcessor; }

  /** 全局 SSE 缩放系数（自动画质用）。只放大细分阈值：> 1 选更粗；1 = 构造期阈值（缺省）。 */
  get sseScale(): number { return this._sseScale; }

  /**
   * 设定全局 SSE 缩放系数（自动画质用）。只放大细分阈值：> 1 选更粗；1 = 构造期阈值
   * （缺省）。幂等——值不变不写。下一次 {@link update} 重选即生效（选层每次调用无条件
   * 重算，不需要额外失效逻辑）。
   * @throws RangeError 非有限或 ≤ 0。
   */
  setSseScale(v: number): void {
    const s = validateSseScale(v); // 非有限或 ≤ 0 → RangeError
    if (s !== this._sseScale) this._sseScale = s;
  }

  /** 压平统计：已施加压平的驻留瓦片数（clear 后归零）。 */
  get appliedTileCount(): number { return this._appliedTileCount; }

  /** 压平统计：本次压平修改的顶点总数。 */
  get appliedVertexCount(): number { return this._appliedVertexCount; }

  /** 待重算压平的驻留瓦片数（分片未处理完时 > 0）。 */
  get flattenPendingCount(): number { return this._flattenPending.size; }

  /** 遍历驻留瓦片（不刷新 LRU recency）。 */
  forEachCachedTile(cb: (entry: TileCacheEntry) => void): void {
    this._cache.forEach(cb);
  }

  /**
   * 订阅瓦片加载完成事件（Primitive 已注册、缓存条目已插入后同步触发）。
   * 返回取消订阅函数。
   */
  onTileLoaded(listener: (entry: TileCacheEntry) => void): () => void {
    this._tileLoadedListeners.add(listener);
    return () => { this._tileLoadedListeners.delete(listener); };
  }

  /**
   * 替换顶点处理钩子。传 null 撤销自定义处理器（内置压平仍按当前压平区生效）。
   * 已驻留瓦片会从 `sourceVertices` 重算（分片，每帧 ≤ FLATTEN_FRAME_BUDGET_MS）。
   */
  setVertexProcessor(fn: TilesetVertexProcessor | null): void {
    this._vertexProcessor = fn;
    this._queueAllResidentForRecompute();
    this._requestRenderIfNeeded();
  }

  /**
   * 设置压平区（整体替换）。对已驻留瓦片分片重算压平（不重新下载），
   * 新加载瓦片自动套用当前压平区 + 处理器。
   */
  setFlattenRegions(regions: TilesetFlattenRegion[]): void {
    this._flatten.clear();
    for (const r of regions) this._flatten.addRegion(r);
    // 只有存在「激活」区域才真正重算；全部 enabled:false 等价于清除。
    this._flattenActive = regions.some((r) => r.enabled !== false);
    this._queueAllResidentForRecompute();
    this._requestRenderIfNeeded();
  }

  /** 清除压平区并分片恢复全部驻留瓦片的原始顶点。 */
  clearFlattenRegions(): void {
    this._flatten.clear();
    this._flattenActive = false;
    this._queueAllResidentForRecompute();
    this._requestRenderIfNeeded();
  }

  /**
   * requestRenderMode 宿主：顶点写回只改 GPU buffer，不产生其它脏源，须显式
   * 请求重绘，否则屏幕要等下一次无关脏事件才刷新（独立检查 A-3）。
   * 非 requestRenderMode 下 Scene 每帧都渲染，此调用是无副作用的 no-op。
   */
  private _requestRenderIfNeeded(): void {
    (this._scene as Scene & { requestRender?: () => void }).requestRender?.();
  }

  /**
   * 抽样校验驻留瓦片「最近一次上传的顶点」与 `sourceVertices` 逐位一致（QA 探针）。
   * 跨瓦片 / 跨 Primitive 累计抽满 `sample` 个浮点数；队列未排空时返回 false。
   * 每个带顶点快照的条目至少抽 1 个浮点（预算在条目间均分），避免只扫到缓存
   * 迭代顺序最前的未修改瓦片而漏掉真正被压平过的条目（独立检查 A-1）。
   */
  verifyRestored(sample: number = 64): boolean {
    if (this._flattenPending.size > 0) return false;
    const entries: TileCacheEntry[] = [];
    this._cache.forEach((entry) => {
      if (entry.sourceVertices && entry.currentVertices) entries.push(entry);
    });
    if (entries.length === 0) return false;
    const perEntry = Math.max(1, Math.floor(sample / entries.length));
    let checked = 0;
    for (const entry of entries) {
      const sources = entry.sourceVertices as Float32Array[];
      const currents = entry.currentVertices as Float32Array[];
      let entryChecked = 0;
      for (let p = 0; p < currents.length && entryChecked < perEntry; p++) {
        const cur = currents[p];
        const src = sources[p];
        if (!cur || !src || cur.length !== src.length) return false;
        const step = Math.max(1, Math.floor(cur.length / perEntry));
        for (let k = 0; k < cur.length && entryChecked < perEntry; k += step) {
          if (!Object.is(cur[k], src[k])) return false;
          entryChecked++;
          checked++;
        }
      }
    }
    return checked > 0;
  }

  /** 就绪即 tileset.json 已取回并解析成树。幂等（重复调用同 Promise）。 */
  ready(): Promise<void> {
    if (!this._readyPromise) {
      this._readyPromise = this._loadRoot();
    }
    return this._readyPromise;
  }

  /** 最近一次 update 的统计快照。 */
  get stats(): Tileset3DStats {
    return {
      selected: this._selected.length,
      requested: this._inflight.size,
      cached: this._cache.size,
      failed: this._failedTotal,
      drawn: this._drawn,
    };
  }

  /** 每帧调度入口（Viewer.preRender 中调用）。ready 前调用是安全的 no-op。 */
  update(camera: Camera, viewportHeight: number = 1080): void {
    if (this._destroyed || this._root === null) return;

    this._frame++;
    // 两段式销毁第 2 段：上一帧驱逐的条目此刻才真正 remove/destroy
    this._flushDestroyed();

    this._selectTiles(camera, viewportHeight);
    this._launchRequests();
    this._buildRenderSet();
    this._pumpFlattenRecompute();
  }

  /** 销毁：卸载全部 Primitive/纹理，清空调度状态；在途请求完成后自弃。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;

    // 先从 Scene 的 LOD 源注册表注销：此后自动画质不再向一个已销毁的瓦片集下发系数。
    // 可选调用的理由同构造里的登记（假 scene 没有这个方法）。
    (this._scene as Scene & { unregisterLodSource?: (s: SseScaledSource) => void }).unregisterLodSource?.(this);

    const all = this._cache.destroyAll();
    for (const entry of all) this._removeEntry(entry);

    this._inflight.clear();
    this._failed.clear();
    this._selected = [];
    this._drawn = 0;
  }

  // ── 根加载 ────────────────────────────────────────────────────────────────

  private async _loadRoot(): Promise<void> {
    const { json, finalUrl } = await fetchTilesetJson(this._url, {
      urlDecorator: this._urlDecorator,
      headers: this._headers,
    });
    // content uri 的相对基准 = 加工后的 tileset.json URL
    const rootNode = parseTileset(json, finalUrl, { urlDecorator: this._urlDecorator });
    if (this._destroyed) return;
    this._root = rootNode;
  }

  // ── 1. 选择 ───────────────────────────────────────────────────────────────

  private _selectTiles(camera: Camera, viewportHeight: number): void {
    const planes = this._extractFrustumPlanes(camera.viewProjectionMatrix.values);
    const camPos = camera.position;
    // 纵向视场角（Cesium 规则：frustum.fov 作用于宽高较大边，宽屏下是横向角）
    const fovY = camera.frustum.fovy;
    // TODO(地平线剔除)：3DTiles 内容可离地，Terrain/Imagery 的锥测
    // （dot(P, camDir) 对地心锥）会误剔高空瓦片；待引入每 tile 离地
    // 高度估计后再启用。当前仅视锥 + MAX_SELECTED 上限兜底。

    const selected: SelectedTile[] = [];
    const stack: TileNode[] = [this._root as TileNode];

    while (stack.length > 0) {
      const node = stack.pop() as TileNode;
      const sphere = node.sphere;

      // ── 视锥剔除（6 平面，Gribb/Hartmann）────────────────────────────
      let outside = false;
      for (let i = 0; i < 6; i++) {
        const o = i * 4;
        const d = planes[o]     * sphere.center.x +
                  planes[o + 1] * sphere.center.y +
                  planes[o + 2] * sphere.center.z +
                  planes[o + 3];
        if (d < -sphere.radius) { outside = true; break; }
      }
      if (outside) continue;

      // ── SSE 细分 ─────────────────────────────────────────────────────
      const distance = Math.max(Cartesian3.distance(camPos, sphere.center), 1e-9);
      const sse = computeTileSse(node.geometricError, distance, viewportHeight, fovY);

      if (
        shouldRefine(
          sse,
          // 比较阈值乘全局系数（自动画质；缺省 1 → `x × 1` 精确不变）
          this._maximumSseError * this._sseScale,
          node.depth,
          this._maximumLevel,
          node.children.length > 0
        ) &&
        selected.length < MAX_SELECTED_TILES
      ) {
        for (const child of node.children) stack.push(child);
      } else {
        selected.push({ node, distance });
      }
    }

    this._selected = selected;
  }

  // ── 2. 请求 ───────────────────────────────────────────────────────────────

  private _launchRequests(): void {
    // 入队：选中的叶子 + 沿途祖先（有 content 才需要加载）
    interface QueueItem { node: TileNode; distance: number; }
    const queue: QueueItem[] = [];
    const seen = new Set<string>();

    const enqueue = (node: TileNode, distance: number): void => {
      const content = node.content;
      if (!content) return;
      const key = content.resolvedUrl;
      if (seen.has(key)) return;

      // pnts 点云本版不支持：warn 一次、计入 failed、不发请求
      if (content.kind === 'pnts') {
        if (!this._failed.has(key)) {
          this._failed.set(key, performance.now());
          this._failedTotal++;
          console.warn(`Tileset3D: point cloud not supported yet（${content.uri} 已跳过）`);
        }
        return;
      }

      if (this._cache.has(key) || this._inflight.has(key) || this._isFailed(key)) return;
      seen.add(key);
      queue.push({ node, distance });
    };

    for (const item of this._selected) {
      enqueue(item.node, item.distance);
      // 祖先链预取（回退保证）：排前（ANCESTOR_PRIORITY 注释）
      let ancestor = item.node.parent;
      while (ancestor !== null) {
        enqueue(ancestor, Math.max(0, item.distance - ANCESTOR_PRIORITY));
        ancestor = ancestor.parent;
      }
    }

    queue.sort((a, b) => a.distance - b.distance);

    for (const item of queue) {
      if (this._inflight.size >= this._requestConcurrency) break;
      this._startRequest(item.node);
    }
  }

  private _startRequest(node: TileNode): void {
    const content = node.content as NonNullable<TileNode['content']>;
    const key = content.resolvedUrl;
    const context = (this._scene as unknown as { _context: Context })._context;

    const task = (async () => {
      const built = await this._loadContent(
        context, content, node.transform,
        this._headers ? { init: { headers: this._headers } } : undefined,
        this._vertexProcessor ?? undefined,
        node
      );
      if (this._destroyed) {
        this._disposeBuilt(built); // 在途期间被销毁：直接释放，不上屏
        return;
      }
      // 逐 Primitive 注册（show=false 入场，显隐由渲染集状态机统一决定）
      for (const primitive of built.primitives) {
        primitive.show = false;
        if (primitive.translucent) this._scene.addTransparentPrimitive(primitive);
        else this._scene.addPrimitive(primitive);
      }
      // 顶点快照 / 当前顶点 / 材质原色随条目入缓存（测试缝假 loader 不返回 → 用当前顶点兜底）
      const entryExtras = this._buildEntryExtras(built);
      this._cache.insert(key, node, built.primitives, this._frame, entryExtras);
      // P1-E：向拾取注册表登记 primitive → feature（批次级或 tile 级降级）
      if (built.batch && built.batch.count > 0) {
        const feature = new Cesium3DTileFeature(this, undefined, built.batch.table);
        for (const primitive of built.primitives) {
          tilesetPickRegistry.registerInstanceRange(
            primitive,
            built.batch.base,
            built.batch.count,
            feature
          );
        }
      } else {
        const tileFeature = new Cesium3DTileFeature(this, undefined, null);
        for (const primitive of built.primitives) {
          tilesetPickRegistry.registerTilePrimitive(primitive, tileFeature);
        }
      }
      // 新加载瓦片套用当前压平区（若有）：已在 _loadContent 阶段经 vertexProcessor
      // 施加自定义处理；压平在入缓存后分片重算，保证「新瓦片自动压平」。
      if (this._flattenActive) {
        const entry = this._cache.get(key);
        if (entry) this._queueEntryForRecompute(entry);
      }
      const loadedEntry = this._cache.peek(key);
      if (loadedEntry) {
        for (const listener of this._tileLoadedListeners) listener(loadedEntry);
      }
    })();

    this._inflight.set(key, task);
    void task
      .catch((error: unknown) => {
        // 单瓦片失败不炸整树：计数 + console.error + 30s 重试窗口
        this._failed.set(key, performance.now());
        this._failedTotal++;
        console.error(`Tileset3D: content 加载失败 ${content.uri}`, error);
      })
      .finally(() => {
        this._inflight.delete(key);
      });
  }

  /** 失败窗口内的 key 不重试（限流 429 ≠ 瓦片不存在）。 */
  private _isFailed(key: string): boolean {
    const failedAt = this._failed.get(key);
    if (failedAt === undefined) return false;
    if (performance.now() - failedAt > FAILED_RETRY_MS) {
      this._failed.delete(key);
      return false;
    }
    return true;
  }

  // ── 3. 渲染集（REPLACE/ADD 状态机）───────────────────────────────────────

  private _buildRenderSet(): void {
    const selectedSet = new Set<TileNode>();
    // 选中节点的祖先链：ADD 常驻的判定域
    const ancestorsOfSelected = new Set<TileNode>();
    // 需要回退渲染的祖先：从「选中但未就绪」的节点向上，最近 loaded 祖先
    const fallbackVisible = new Set<TileNode>();

    for (const { node } of this._selected) {
      selectedSet.add(node);
      for (let a = node.parent; a !== null; a = a.parent) {
        ancestorsOfSelected.add(a);
      }
      if (!this._isNodeLoaded(node)) {
        for (let a = node.parent; a !== null; a = a.parent) {
          if (a.content !== null && this._isNodeLoaded(a)) {
            fallbackVisible.add(a);
            break;
          }
        }
      }
    }

    let drawn = 0;
    this._cache.forEach((entry) => {
      const node = entry.tile;
      const visible =
        selectedSet.has(node) ||
        (node.refine === 'ADD' && ancestorsOfSelected.has(node)) ||
        fallbackVisible.has(node);

      for (const primitive of entry.primitives) primitive.show = visible;
      if (visible) drawn++;
    });

    this._drawn = drawn;
  }

  private _isNodeLoaded(node: TileNode): boolean {
    return node.content !== null && this._cache.has(node.content.resolvedUrl);
  }

  // ── 顶点处理 / 压平重算 ───────────────────────────────────────────────────

  /**
   * 组装缓存条目附加字段：sourceVertices 来自 loader 返回（真 loader 必带）；
   * 测试缝假 loader 不返回时整体省略（条目不带快照 → 永不进入重算队列，零回归）。
   */
  private _buildEntryExtras(built: BuiltTileContent): TileCacheEntryExtras {
    if (!built.sourceVertices || built.sourceVertices.length === 0) {
      return { baseColors: built.baseColors };
    }
    const sourceVertices: Float32Array[] = [];
    const currentVertices: Float32Array[] = [];
    built.primitives.forEach((_prim, i) => {
      const src = built.sourceVertices?.[i] ?? null;
      const cur = built.currentVertices?.[i] ?? src;
      sourceVertices.push(src ?? new Float32Array(0));
      currentVertices.push(cur ?? new Float32Array(0));
    });
    return {
      sourceVertices,
      currentVertices,
      baseColors: built.baseColors,
    };
  }

  /** 把全部驻留瓦片排入重算队列，并清零本轮统计。 */
  private _queueAllResidentForRecompute(): void {
    this._appliedTileCount = 0;
    this._appliedVertexCount = 0;
    this._cache.forEach((entry) => this._queueEntryForRecompute(entry));
  }

  private _queueEntryForRecompute(entry: TileCacheEntry): void {
    // 无顶点快照的条目（测试缝假 Primitive）无法重算，直接跳过。
    if (!entry.sourceVertices || entry.sourceVertices.length === 0) return;
    if (this._flattenPending.has(entry.key)) return;
    this._flattenPending.add(entry.key);
    this._flattenOrder.push(entry.key);
  }

  /**
   * 分片重算：每帧最多 FLATTEN_FRAME_BUDGET_MS 毫秒，剩余留到下帧。
   * 对每个待处理瓦片：原始顶点 → [自定义处理器] → [内置压平] → updateVertices。
   */
  private _pumpFlattenRecompute(): void {
    if (this._flattenPending.size === 0) return;
    const start = performance.now();
    while (this._flattenOrder.length > 0) {
      const key = this._flattenOrder[0];
      const entry = this._cache.peek(key);
      // 已被驱逐的 key 直接丢弃
      if (!entry) {
        this._flattenOrder.shift();
        this._flattenPending.delete(key);
        continue;
      }
      const modified = this._recomputeEntry(entry);
      this._flattenOrder.shift();
      this._flattenPending.delete(key);
      // 只统计真正有顶点被压平改动的瓦片（区域外瓦片 modified=0 不计入）
      if (this._flattenActive && modified > 0) {
        this._appliedTileCount++;
        this._appliedVertexCount += modified;
      }
      if (performance.now() - start > FLATTEN_FRAME_BUDGET_MS) break;
    }
    // 本帧有顶点写回 → requestRenderMode 宿主需要重绘才能上屏（A-3）
    this._requestRenderIfNeeded();
  }

  /** 单瓦片重算：原始交错顶点 → 处理器 → 压平 → 写回 GPU。返回被压平修改的顶点数。 */
  private _recomputeEntry(entry: TileCacheEntry): number {
    const sources = entry.sourceVertices;
    if (!sources) return 0;
    let modifiedTotal = 0;
    for (let i = 0; i < entry.primitives.length; i++) {
      const prim = entry.primitives[i];
      const src = sources[i];
      if (!src || src.length === 0) continue;
      let next: Float32Array<ArrayBuffer> | null = null;

      // ① 自定义处理器（传入紧密 pos3 数组，返回新数组即替换位置分量）
      const processor = this._vertexProcessor;
      if (processor) {
        const processed = applyVertexProcessorToInterleaved(src, processor, prim.modelMatrix, entry.tile);
        if (processed !== null) next = processed;
      }

      // ② 内置压平：局部 → 世界(归一化 ECEF) → 经纬高判定 → 逆变换回局部。
      //    始终基于原始 src 求压平（压平是绝对的、与处理器产物无关），再把被压平
      //    改动的顶点位置覆盖到处理器产物上（法线 / UV 逐位保留）。
      if (this._flattenActive) {
        const packed = new Float32Array(src.length / 8 * 3);
        for (let v = 0; v * 8 < src.length; v++) {
          packed[v * 3]     = src[v * 8];
          packed[v * 3 + 1] = src[v * 8 + 1];
          packed[v * 3 + 2] = src[v * 8 + 2];
        }
        const flat = this._flatten.flattenLocalPositions(packed, prim.modelMatrix);
        if (flat.modifiedVertexCount > 0) {
          const base = next ?? src;
          const merged = new Float32Array(base);
          for (let v = 0; v < flat.totalVertexCount; v++) {
            const s = v * 8;
            const p = v * 3;
            if (
              flat.positions[p] !== src[s] ||
              flat.positions[p + 1] !== src[s + 1] ||
              flat.positions[p + 2] !== src[s + 2]
            ) {
              merged[s]     = flat.positions[p];
              merged[s + 1] = flat.positions[p + 1];
              merged[s + 2] = flat.positions[p + 2];
            }
          }
          next = merged;
          modifiedTotal += flat.modifiedVertexCount;
        }
      }

      const finalData: Float32Array<ArrayBuffer> = next ?? new Float32Array(src);
      prim.updateVertices(finalData);
      if (entry.currentVertices) entry.currentVertices[i] = finalData;
    }
    return modifiedTotal;
  }

  // ── 延迟销毁 ──────────────────────────────────────────────────────────────

  /** 两段式第 2 段：墓碑条目真正从场景移除（Primitive.destroy）。 */
  private _flushDestroyed(): void {
    for (const entry of this._cache.flushDestroyed(this._frame)) {
      this._removeEntry(entry);
    }
  }

  /** 从场景卸载并销毁一个 content 的全部 GPU 资源。 */
  private _removeEntry(entry: TileCacheEntry): void {
    for (const primitive of entry.primitives) {
      tilesetPickRegistry.unregister(primitive);
      this._scene.primitives.remove(primitive); // 内部调用 primitive.destroy()
    }
  }

  private _disposeBuilt(built: BuiltTileContent): void {
    for (const primitive of built.primitives) {
      tilesetPickRegistry.unregister(primitive);
      primitive.destroy();
    }
    for (const texture of built.textures) texture.destroy();
  }

  // ── 视锥平面（Gribb/Hartmann，WebGPU 列主序）─────────────────────────────

  /**
   * 从 viewProj 矩阵抽取 6 平面（left/right/bottom/top/near/far），
   * 每平面 4 floats [a,b,c,d]，法向已归一化。列主序布局下
   * 行 i = values[i], values[i+4], values[i+8], values[i+12]。
   */
  private _extractFrustumPlanes(values: Float32Array): Float32Array {
    const p = this._frustumPlanes;
    const a0 = values[0], a1 = values[4], a2 = values[8],  a3 = values[12]; // row 0
    const b0 = values[1], b1 = values[5], b2 = values[9],  b3 = values[13]; // row 1
    const c0 = values[2], c1 = values[6], c2 = values[10], c3 = values[14]; // row 2
    const d0 = values[3], d1 = values[7], d2 = values[11], d3 = values[15]; // row 3

    // left = row3 + row0, right = row3 - row0
    setPlane(p, 0,  d0 + a0, d1 + a1, d2 + a2, d3 + a3);
    setPlane(p, 1,  d0 - a0, d1 - a1, d2 - a2, d3 - a3);
    // bottom = row3 + row1, top = row3 - row1
    setPlane(p, 2,  d0 + b0, d1 + b1, d2 + b2, d3 + b3);
    setPlane(p, 3,  d0 - b0, d1 - b1, d2 - b2, d3 - b3);
    // near = row3 + row2, far = row3 - row2
    setPlane(p, 4,  d0 + c0, d1 + c1, d2 + c2, d3 + c3);
    setPlane(p, 5,  d0 - c0, d1 - c1, d2 - c2, d3 - c3);
    return p;
  }
}

/** 归一化后写入平面缓冲。 */
function setPlane(
  p: Float32Array, slot: number,
  a: number, b: number, c: number, d: number
): void {
  const len = Math.hypot(a, b, c) || 1;
  const o = slot * 4;
  p[o] = a / len; p[o + 1] = b / len; p[o + 2] = c / len; p[o + 3] = d / len;
}

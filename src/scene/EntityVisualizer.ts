import { Context } from '../renderer/Context';
import { Primitive, PrimitiveCollection } from './Primitive';
import { PolygonGeometry } from '../geometry/PolygonGeometry';
import type { PolygonGeometryOptions } from '../geometry/PolygonGeometry';
import { PolylineGeometry } from '../geometry/PolylineGeometry';
import { GeometryPipeline, type InterleavedGeometryBuffers } from '../geometry/GeometryPipeline';
import { Color } from '../math/Color';
import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';
import { isNearGround } from './groundDepthBias';
import type {
  Entity,
  PolygonGraphics,
  PolylineGraphics,
} from '../dataSource/Entity';
import { EntityCollection } from '../dataSource/EntityCollection';
import { CylinderGeometry } from '../geometry/CylinderGeometry';
import { Measure } from '../analysis/Measure';
import { composeEntityFrameMatrix } from './EntityModelMatrix';
import { isProperty, resolveProperty } from '../dataSource/CallbackProperty';
import { applyHeightReference, depthTestDisabled } from '../dataSource/BillboardStyle';
import { Model } from './Model';
import { composeEntityModelMatrix, resolveMinimumPixelScale } from './EntityModelMatrix';
import { FlowArrowPolyline } from '../effect/FlowArrowPolyline';
import type { FlowArrowPolylineMaterial } from '../effect/FlowArrowMath';
import type { Camera } from './Camera';
import { PathHistory, sampleLeadPositions } from './PathHistory';

/**
 * Host capability the visualizer needs from the Scene.  `Scene` satisfies
 * this structurally; the indirection avoids a circular module dependency.
 */
export interface EntityVisualizerHost {
  readonly primitives: PrimitiveCollection;
  /** Route an opaque primitive through the G-Buffer path. */
  addPrimitive(primitive: Primitive): void;
  /** Route a translucent primitive through the WBOIT transparent path. */
  addTransparentPrimitive(primitive: Primitive): void;
  /** Camera used for `model.minimumPixelSize` distance scaling. */
  readonly camera: { position: Cartesian3; frustum: { fov: number } };
  /** CSS-pixel viewport height for `minimumPixelSize`. */
  readonly viewportHeightPx: number;
  /**
   * Terrain height sampler (degrees → metres): entity HeightReference (P2-4)
   * and the default sampler for polyline / polygon
   * `heightReference: 'clampToGround'`; optional.
   */
  readonly sampleTerrainHeight?: (lon: number, lat: number) => number;
  /** EffectManager-shaped mount point for FlowArrow polylines (P2-6); optional. */
  readonly effects?: { add(effect: unknown): unknown; remove(effect: unknown): boolean };
  /** Scene depth view provider for depth-tested entity effects (FlowArrow occlusion); optional. */
  readonly sceneDepthView?: () => GPUTextureView | null;
}

/** Rebuild threshold for path polyline updates (normalised units, ~6 cm). */
const PATH_EPSILON = 1e-8;

/** 地形高程采样回调（度 → 米）：图形级 `sampleHeight` 与场景缺省采样器同形。 */
type TerrainSampler = (lon: number, lat: number) => number;

/**
 * 两个几何工厂选项里与贴地有关的同名字段：按 `PolygonGeometryOptions` 取，
 * `PolylineGeometryOptions` 里这三个字段同名同义（两个接口没有公共基类）。
 * `_buildInto` 只写出图形上已定义的字段再展开进各自的选项对象——不带贴地
 * 字段的实体传给几何的选项与旧实现逐键相同。
 */
type ClampGeometryOptions = Pick<
  PolygonGeometryOptions,
  'heightReference' | 'sampleHeight' | 'maxEdgeLength'
>;

/** 贴地实体的地形轮询间隔（秒）：每个实体最多每 500 ms 重采一次探针。 */
const CLAMP_POLL_INTERVAL_SEC = 0.5;
/** 地形签名的高程分桶（米）：同桶内的高程变化不触发重建。 */
const CLAMP_HEIGHT_BUCKET_M = 0.5;
/** 地形签名的最大采样点数：输入顶点更多时按步长抽稀到不超过这个数。 */
const CLAMP_MAX_SAMPLES = 64;
/**
 * 采样回调抛异常时记下的签名：与任何有效签名（数字 / 逗号 / 'x'）都不相等。
 * 建几何时记下它，采样器恢复后下一次轮询的签名必然不同 → 重建一次。
 */
const CLAMP_SIGNATURE_FAILED = '!';
/**
 * 地表判定的最大抽查顶点数：顶点缓冲更长时按步长抽稀（每次建几何的判定开销封顶，
 * 与 {@link CLAMP_MAX_SAMPLES} 同值但用途不同——那个管地形轮询的采样次数）。
 */
const GROUND_MAX_SAMPLES = 64;

/**
 * 地形轮询探针：上次建几何时某个贴地图形用到的采样器 + 输入顶点（polygon
 * 的外环 + 洞，或 polyline 的 positions）。轮询只对这些固定的点重采，所以
 * 签名只反映地形变化，不受之后某帧图形 / 位置解析结果的影响。
 */
interface ClampProbe {
  sample: TerrainSampler;
  rings: readonly (readonly Cartesian3[])[];
}

/**
 * 输入顶点处的地形高程签名：各环顶点按顺序展开成一个序列，超过
 * {@link CLAMP_MAX_SAMPLES} 个时按步长抽稀（每轮询的采样调用次数封顶）；
 * 每个采样点的高程按 {@link CLAMP_HEIGHT_BUCKET_M} 分桶取整，以 ',' 拼接。
 *
 * 经纬度与 `Measure.clampToTerrain` 同式（lon = atan2(y, x)、
 * tanφ = z / ((1−e²)·hypot(x, y))，单位向量在 atan2 里约掉，输出度）——
 * 签名的采样点就是几何贴地时实际采样的点。非有限高程同样按 0 记，零向量
 * 不采样（记 'x'）。`sample` 抛出的异常原样上抛，由调用方按「不变」处理。
 */
function terrainSignature(
  rings: readonly (readonly Cartesian3[])[],
  sample: TerrainSampler,
): string {
  let total = 0;
  for (const ring of rings) total += ring.length;
  const stride = Math.max(1, Math.ceil(total / CLAMP_MAX_SAMPLES));
  const e2 = 1.0 - Measure.POLAR_RATIO * Measure.POLAR_RATIO;
  const buckets: string[] = [];
  let index = 0;
  for (const ring of rings) {
    for (const p of ring) {
      const i = index++;
      if (i % stride !== 0) continue;
      const magnitude = Cartesian3.magnitude(p);
      if (magnitude < 1e-15) {
        buckets.push('x'); // clampToTerrain 对零向量原样返回、不采样
        continue;
      }
      const lonDeg = (Math.atan2(p.y, p.x) * 180) / Math.PI;
      const latDeg = (Math.atan2(p.z / (1.0 - e2), Math.hypot(p.x, p.y)) * 180) / Math.PI;
      const height = sample(lonDeg, latDeg);
      buckets.push(String(Math.round((Number.isFinite(height) ? height : 0) / CLAMP_HEIGHT_BUCKET_M)));
    }
  }
  return buckets.join(',');
}

/**
 * 几何是否贴着地表：抽查输出顶点（归一化 ECEF；每顶点 `GeometryPipeline.VERTEX_STRIDE`
 * 个 f32，位置在 0..2），全部满足 {@link isNearGround}（|大地高| ≤ 100 m）才算。
 * 超过 {@link GROUND_MAX_SAMPLES} 个顶点时按步长抽稀；任一抽查点超限或坐标非有限
 * 即判「不是」，空顶点缓冲同样判「不是」。
 *
 * 非贴地的多边形 / 折线，输出顶点就在输入位置上（半径 = 1 + height 的单位球面）：
 * 中纬度的大地高约 +5~7 km，在这里被排除——它们本来就浮在影像上方几公里，不需要
 * 深度偏置；真椭球高度 0 的输入（`Cartesian3.fromDegreesNormalized`）才落在 100 m 内。
 */
function geometryHugsGround(vertices: Float32Array): boolean {
  const vertexCount = Math.floor(vertices.length / GeometryPipeline.VERTEX_STRIDE);
  const stride = Math.max(1, Math.ceil(vertexCount / GROUND_MAX_SAMPLES));
  // 复用对象：逐点只改分量，不反复分配。
  const position = new Cartesian3();
  const cartographic = new Cartographic();
  for (let v = 0; v < vertexCount; v += stride) {
    const o = v * GeometryPipeline.VERTEX_STRIDE;
    position.x = vertices[o];
    position.y = vertices[o + 1];
    position.z = vertices[o + 2];
    if (!isNearGround(position, cartographic)) return false;
  }
  return vertexCount > 0;
}

/**
 * FlowArrow 实例的重建签名：材质**内容**（不比对象引用）+ 线宽。页面每帧新建
 * material 对象但字段取值相同时签名不变；任一字段变化（含原地改写、颜色数组改
 * 元素）即换签名 → `_updateFlowArrow` 销毁旧实例重建。颜色按分量逐个比较，
 * 未给定的字段记为空串。
 */
function flowArrowSignature(material: FlowArrowPolylineMaterial, width: number): string {
  const rgba = (c: readonly number[] | undefined): string => (c ? c.join(',') : '');
  return [
    rgba(material.color),
    rgba(material.arrowColor),
    material.speed ?? '',
    material.repeatCount ?? '',
    material.gap ?? '',
    width,
  ].join('|');
}

/** Per-entity GPU resources owned by the visualizer. */
interface EntityPrimitives {
  primitives: Primitive[];
  /** Listener registered on the entity's definitionChanged (for removal). */
  definitionListener: (entity: Entity, property: string) => void;
  /** Loaded glTF model (entity.model); destroyed and reloaded when `model.uri` changes. */
  model: Model | null;
  /**
   * uri of {@link model} while it is loading or loaded（旧实现加载完成即清空，
   * 之后换 uri 不会重载）。`null` = 无待处理模型；加载失败时也清空，下一帧重试。
   */
  modelUri: string | null;
  /** Trail sampler for entity.path. */
  history: PathHistory;
  /** Last trail polyline primitive (rebuilt when the buffer changes). */
  pathPrimitive: Primitive | null;
  /** Last sampled polyline positions (dynamic Property change detection). */
  lastPolylinePositions: Cartesian3[] | null;
  /** Polyline primitives only (disableDepthTestDistance per-frame flag). */
  polylinePrimitives: Primitive[];
  /** Polygon primitives only (entity.show per-frame gate in {@link EntityVisualizer.update}). */
  polygonPrimitives: Primitive[];
  /** FlowArrow 特效实例 + 版本 + 构建时的材质 / 线宽签名（P2-6；material.type==='flow' 时启用）。 */
  flowArrow: FlowArrowPolyline | null;
  flowArrowVersion: number;
  flowArrowSignature: string;
  /** Last rebuilt path point count / newest point (rebuild detection). */
  lastPathCount: number;
  lastPathEnd: Cartesian3;
  /** Cylinder primitive + last rebuild signature (dynamic radius/length). */
  cylinderPrimitive: Primitive | null;
  cylinderSignature: string | null;
  /**
   * Pose cache: last position / orientation pushed to {@link cylinderPrimitive}.
   * 必须与图元同生共死——每次移除柱体、每次新建柱体都清空，否则重建那一帧
   * `posMoved` 为 false，新图元拿不到 modelMatrix、停在单位阵（地心）。
   */
  cylinderLastPos: Cartesian3 | null;
  cylinderLastOrient: string | null;
  /**
   * 实体级贴地（polyline / polygon 的 `heightReference: 'clampToGround'`）的地形
   * 轮询探针（见 `ClampProbe`），建几何时记下。null = 没有可轮询的贴地图形
   *（非贴地，或没有可用采样器）→ 不轮询、不重建。
   */
  clampProbes: ClampProbe[] | null;
  /** 探针处的地形高程签名（见 `terrainSignature`）：建几何时记初值，轮询到不同值即 `_rebuild`。 */
  clampSignature: string | null;
  /** 上次地形轮询的时刻（秒）；-Infinity = 尚未轮询（建几何后下一帧即轮询）。 */
  clampLastPoll: number;
  /** 采样回调抛异常时是否已警告过（每个实体只警告一次）。 */
  clampWarned: boolean;
}

/**
 * EntityVisualizer - Bridges `EntityCollection` to the render scene.
 *
 * Rendering routing per visual type:
 * - **polygon** → `PolygonGeometry` → `Primitive`; alpha < 1 goes to the
 *   translucent (WBOIT) queue, otherwise it is opaque and rendered into the
 *   G-Buffer (receives lighting).
 * - **polyline** → `PolylineGeometry` (`screenSpaceWidth` centreline mode)
 *   → `Primitive`, always translucent (ribbons hug the surface and are
 *   usually semi-transparent); the transparent pipeline expands the ribbon
 *   to a constant on-screen pixel width (CesiumJS semantics).
 * - **model** → `Model.fromGltfAsync` loaded per uri (destroyed and reloaded
 *   when `entity.model.uri` changes), then re-transformed every frame from
 *   `entity.position` + `entity.orientation` (see
 *   `composeEntityModelMatrix`). `model.scale` / `minimumPixelSize` are
 *   carried by that frame matrix alone — the `Model` is loaded with scale 1
 *   (it multiplies its own scale into every sub-primitive as well).
 * - **path** → past positions kept in a `PathHistory` ring buffer
 *   (`trailTime` window) plus lead samples evaluated from a dynamic position
 *   Property (`leadTime`), rendered as a translucent polyline.
 * - **point / label** → NOT rendered here: billboards must keep a constant
 *   pixel size, which world-space meshes cannot express.  They are drawn by
 *   `OverlayPass` in screen space instead.
 *
 * Every visual type honours the entity-level `show` switch: polygon / polyline /
 * path / cylinder gate the primitive's `show` flag once per frame in
 * {@link EntityVisualizer.update} (independent of the `_rebuild` that the
 * `Entity.show` setter also triggers), while model / FlowArrow forward it to
 * their own `show`.
 *
 * Per-frame updater edge rules (tests/scene/entityUpdaterEdgeCases.spec.ts):
 * a frame whose position resolves to nothing hides a loaded model or an
 * existing path trail (kept, history retained) instead of freezing it visible
 * at its last pose; a `type: 'flow'` material is compared by content and its
 * FlowArrow instance rebuilt only when the signature changes; a cylinder whose
 * resolved `length` is ≤ 0 or non-finite is removed from the scene.
 *
 * 图形级贴地（`polyline.heightReference` / `polygon.heightReference` =
 * `'clampToGround'`，2026-11-26）：`heightReference` / `maxEdgeLength` 原样透传
 * 给几何工厂，`sampleHeight` 只在贴地模式下给出（缺省取
 * host.sampleTerrainHeight；没有可用采样器时按 `'none'`）。地形异步流送，
 * `update` 对贴地实体做 500 ms 节流轮询（只采建几何时的输入顶点、高程按
 * 0.5 m 分桶成签名），签名变化即 `_rebuild`
 * （tests/scene/entityClampToGround.spec.ts）。
 *
 * 地表深度偏置（2026-11-26）：贴着地表的 polygon / polyline / path 图元开
 * `Primitive.groundDepthBias`——顶点着色器把裁剪深度朝相机挪几个量化步长，不动
 * 几何；与回到 0 的影像壳同层时深度测试（depthCompare 'less'）一定赢，不再被吃掉
 * 或闪烁。判定：图形级贴地模式（`_clampOptions` 给出了采样器），或输出顶点全部贴着
 * 椭球面（{@link geometryHugsGround}）。柱体不在此判定；模型由 `Model` 按原点自行
 * 判定；flow 材质折线走 FlowArrowPolyline 自带管线、不经 Primitive，不覆盖
 * （tests/scene/entityGroundDepthBias.spec.ts）。
 *
 * Entity positions and polygon heights are consumed **as-is** in the
 * normalised ECEF convention documented on `Entity` (Earth radius = 1).
 *
 * The visualizer listens to `collectionChanged` (add/remove entities) and to
 * each entity's `definitionChanged` (property edits) and rebuilds only the
 * affected entity's primitives; removed entities have their primitives
 * recycled via `PrimitiveCollection.remove` (which destroys GPU buffers).
 * Non-constant Properties (`CallbackProperty`) are polled once per frame in
 * {@link EntityVisualizer.update}, which `Scene.render` invokes with the
 * frame clock.
 */
export class EntityVisualizer {
  /** True when the last update() mutated GPU state（P2-5 按需渲染脏源）。 */
  private _changed = true;
  /** Last CSS→device pixel ratio pushed into screen-space ribbon primitives. */
  private _lastScreenDpr = -1;


  /** Consume（读并清零）「上次 update 后场景内容有变」标记（P2-5 脏源）。 */
  consumeChange(): boolean {
    const changed = this._changed;
    this._changed = false;
    return changed;
  }

  private _context: Context;
  private _entities: EntityCollection;
  private _host: EntityVisualizerHost;
  private _visuals = new Map<Entity, EntityPrimitives>();

  private _collectionListener = (
    added: readonly Entity[],
    removed: readonly Entity[],
    _moved: readonly Entity[]
  ): void => {
    for (const entity of added)   this._track(entity);
    for (const entity of removed) this._untrack(entity);
  };

  constructor(context: Context, entities: EntityCollection, host: EntityVisualizerHost) {
    this._context  = context;
    this._entities = entities;
    this._host     = host;

    entities.collectionChanged.addListener(this._collectionListener);

    // Pick up entities that were added before this visualizer attached.
    for (const entity of entities.values) this._track(entity);
  }

  /** Release all primitives and event listeners. */
  destroy(): void {
    this._entities.collectionChanged.removeCallback(this._collectionListener);
    for (const entity of Array.from(this._visuals.keys())) this._untrack(entity);
  }

  /** Number of entities currently holding GPU primitives (diagnostics). */
  get visualCount(): number {
    return this._visuals.size;
  }

  /**
   * Per-frame dynamic update: poll non-constant Properties (position /
   * orientation / polyline.positions), advance model transforms and path
   * trail buffers. `Scene.render` calls this once per frame with the frame
   * time in seconds.
   */
  update(nowSec: number): void {
    // 脏标记不在此清零：由 consumeChange() 消费时清零，保证 update 窗口外
    //（definitionChanged → _rebuild / collectionChanged）的变更不被吞掉。

    // Screen-space polyline width: CSS→device pixel factor (canvas resize /
    // display moves). Pushed into ribbon primitives only when it changed.
    const screenDpr = this._screenDpr();
    if (screenDpr !== this._lastScreenDpr) {
      this._lastScreenDpr = screenDpr;
      for (const entry of this._visuals.values()) {
        for (const prim of entry.polylinePrimitives) prim.setScreenSpaceDpr(screenDpr);
        entry.pathPrimitive?.setScreenSpaceDpr(screenDpr);
      }
    }

    for (const [entity, entry] of this._visuals) {
      const raw = resolveProperty(entity.position);
      // P2-5：带动态 Property 的实体视为持续变化（OverlayPass 的
      // point/label 每帧消费解析值，无 visualizer 侧突变点可捕）。
      if (
        isProperty(entity.position) ||
        isProperty(entity.orientation) ||
        isProperty(entity.label?.text)
      ) {
        this._changed = true;
      }
      // 全部动态消费方（billboard 走 OverlayPass 自己的同款逻辑）。
      const position = raw
        ? applyHeightReference(
            raw,
            entity.heightReference,
            this._host.sampleTerrainHeight
              ? { sampleHeight: this._host.sampleTerrainHeight }
              : null
          )
        : undefined;

      // Dynamic polyline positions → rebuild geometry when the sample changes.
      const positions = resolveProperty(entity.polyline?.positions);
      if (positions && positions !== entry.lastPolylinePositions) {
        if (isProperty(entity.polyline?.positions)) {
          entry.lastPolylinePositions = positions;
          this._rebuild(entity);
          this._changed = true;
        } else {
          entry.lastPolylinePositions = positions;
        }
      }

      // 实体级贴地：地形异步流送——实体比地形先到时贴地结果停在高度 0，地形
      // 到了之后线 / 面被埋在山下。节流轮询建几何时记下的探针处的高程签名，
      // 变化即重建（只重建 polygon / polyline，见 _rebuild）；同帧新图元继续
      // 走下方的显隐 / 距离门控。
      this._pollTerrainClamp(entity, entry, nowSec);

      this._updateModel(entity, entry, position, nowSec);
      this._updatePath(entity, entry, position, nowSec);
      this._updateCylinder(entity, entry, position);
      this._updateFlowArrow(entity, entry);

      // P2-4：polyline disableDepthTestDistance（穿深）+ distanceDisplayCondition
      //（窗外 prim.show=false）——同款相机距离轮询。
      const polylineDdc = resolveProperty(entity.polyline?.distanceDisplayCondition);
      const disableDepth = entity.polyline?.disableDepthTestDistance;
      // 实体总开关（CesiumJS Entity.show 默认 true）与 DDC 合成门控
      const polylineShow = entity.show !== false;
      // 距离锚点：有实体 position 用它（原行为）；折线实体通常只有
      // polyline.positions（GeoJSON LineString、航线等）而没有 position，此时
      // 取折线第一个位置——整条折线按该点到相机的距离判定，属近似（长线远端
      // 可能与整体判定不一致）。复用本帧已解析的 positions，不额外采样 Property。
      const distanceAnchor = position ?? positions?.[0];
      // 门控不以 position 为前提：entity.show 对无 position 的折线同样生效。
      if (polylineDdc || disableDepth !== undefined || !polylineShow) {
        if (distanceAnchor) {
          const dist = Cartesian3.distance(this._host.camera.position, distanceAnchor) * 6378137.0;
          const disabled = depthTestDisabled(disableDepth, dist);
          for (const prim of entry.polylinePrimitives) {
            prim.alwaysPassDepth = disabled;
            const visible = polylineShow && (!polylineDdc || polylineDdc.isVisible(dist));
            if (prim.show !== visible) { prim.show = visible; this._changed = true; }
          }
        } else {
          // 无锚点（连 positions 都没有）：距离相关逻辑跳过（维持现状），只同步
          // 实体总开关。
          for (const prim of entry.polylinePrimitives) {
            if (prim.show !== polylineShow) { prim.show = polylineShow; this._changed = true; }
          }
        }
      }

      // 实体总开关对 polygon 图元逐帧生效（与 polyline / path / cylinder 同款
      // 门控）：_buildInto 只在建/重建时产出图元，show 的变化在这里同步到
      // prim.show，不依赖 Entity.show setter 触发的 _rebuild。polygon 无
      // distanceDisplayCondition，仅受 entity.show 门控（不依赖 position）。
      const polygonShow = entity.show !== false;
      for (const prim of entry.polygonPrimitives) {
        if (prim.show !== polygonShow) { prim.show = polygonShow; this._changed = true; }
      }
    }
  }

  /**
   * CSS→device pixel ratio of the render surface (drawing buffer height over
   * CSS viewport height). Guards against unsized canvases / stub contexts —
   * falls back to 1.
   */
  private _screenDpr(): number {
    const device = Number(this._context.drawingBufferHeight) || 0;
    return Math.max(1, device / Math.max(1, this._host.viewportHeightPx));
  }

  // ── Private ─────────────────────────────────────────────────────────────────

  /** Subscribe to an entity and build its initial visuals. */
  private _track(entity: Entity): void {
    if (this._visuals.has(entity)) return;

    const primitives: Primitive[] = [];
    const definitionListener = (e: Entity, _property: string): void => {
      this._rebuild(e);
    };
    const entry: EntityPrimitives = {
      primitives,
      definitionListener,
      model: null,
      modelUri: null,
      history: new PathHistory(),
      pathPrimitive: null,
      lastPolylinePositions: null,
      lastPathCount: -1,
      lastPathEnd: new Cartesian3(),
      cylinderPrimitive: null,
      cylinderSignature: null,
      cylinderLastPos: null,
      cylinderLastOrient: null,
      clampProbes: null,
      clampSignature: null,
      clampLastPoll: Number.NEGATIVE_INFINITY,
      clampWarned: false,
      polylinePrimitives: [],
      polygonPrimitives: [],
      flowArrow: null,
      flowArrowVersion: -1,
      flowArrowSignature: '',
    };
    entity.definitionChanged.addListener(definitionListener);
    this._visuals.set(entity, entry);
    this._buildInto(
      entity, entry, primitives, entry.polylinePrimitives, entry.polygonPrimitives
    );
    entry.lastPolylinePositions = resolveProperty(entity.polyline?.positions) ?? null;
  }

  /** Destroy an entity's primitives and detach its listener. */
  private _untrack(entity: Entity): void {
    const entry = this._visuals.get(entity);
    if (!entry) return;
    entity.definitionChanged.removeCallback(entry.definitionListener);
    for (const primitive of entry.primitives) {
      this._host.primitives.remove(primitive); // destroys GPU buffers
    }
    entry.model?.destroy();
    if (entry.flowArrow) {
      this._host.effects?.remove(entry.flowArrow);
      entry.flowArrow.destroy();
      entry.flowArrow = null;
    }
    if (entry.pathPrimitive) this._host.primitives.remove(entry.pathPrimitive);
    // 柱体图元由 _updateCylinder 直接挂进 host.primitives（不在 entry.primitives
    // 里），须在此单独移除；方式与 _updateCylinder 重建时一致。
    if (entry.cylinderPrimitive) {
      this._host.primitives.remove(entry.cylinderPrimitive);
      entry.cylinderPrimitive = null;
    }
    this._visuals.delete(entity);
    this._changed = true;
  }

  /** Rebuild one entity's visuals after a definitionChanged. */
  private _rebuild(entity: Entity): void {
    const entry = this._visuals.get(entity);
    if (!entry) return;
    // 只重建 polygon / polyline（_buildInto 的产物）。柱体 / 轨迹 / 模型 /
    // FlowArrow 由各自的 _update* 逐帧自管增删，不在此移除——柱体尤其不能：
    // cylinderSignature 未变则 _updateCylinder 不会重建，移除后柱体整段消失。
    for (const primitive of entry.primitives) {
      this._host.primitives.remove(primitive);
    }
    entry.primitives.length = 0;
    entry.polylinePrimitives.length = 0;
    entry.polygonPrimitives.length = 0;
    this._buildInto(
      entity, entry, entry.primitives, entry.polylinePrimitives, entry.polygonPrimitives
    );
    this._changed = true;
  }

  /**
   * Build polygon / polyline visuals for an entity into `out`.  Polyline
   * primitives are additionally listed in `outPolyline`, polygon primitives in
   * `outPolygon` (both consumed by the per-frame gates in {@link update}).
   *
   * 图形级贴地选项（`heightReference` / `sampleHeight` / `maxEdgeLength`）透传给
   * 两个几何工厂；建完后把贴地图形的采样器 + 输入顶点记成探针，并记下探针处的
   * 地形签名（地形轮询的初值）。
   */
  private _buildInto(
    entity: Entity,
    entry: EntityPrimitives,
    out: Primitive[],
    outPolyline: Primitive[],
    outPolygon: Primitive[],
  ): void {
    const probes: ClampProbe[] = [];
    const polygon = entity.polygon;
    const hierarchy = resolveProperty(polygon?.hierarchy);
    if (polygon && hierarchy && hierarchy.positions.length >= 3) {
      const clamp = this._clampOptions(polygon);
      const buffers = this._buildGeometry(entity, entry, clamp, (options) =>
        PolygonGeometry.fromCartesianPositions(hierarchy.positions, {
          height: polygon.height ?? 0,
          holes:  hierarchy.holes ?? [],
          ...options,
        })
      );
      if (clamp.sampleHeight) {
        probes.push({ sample: clamp.sampleHeight, rings: [hierarchy.positions, ...(hierarchy.holes ?? [])] });
      }
      // 地表图元 → 开深度偏置：贴地模式（给出了采样器）直接算，否则抽查输出顶点。
      const polygonPrimitive = this._addPrimitive(
        buffers, polygon.color ?? Color.CYAN, out, undefined, undefined, undefined,
        clamp.sampleHeight !== undefined || geometryHugsGround(buffers.vertices),
      );
      // 新建即对齐实体总开关（隐藏实体的重建不闪现一帧）；逐帧同步见 update()。
      if (polygonPrimitive) {
        polygonPrimitive.show = entity.show !== false;
        outPolygon.push(polygonPrimitive);
      }
    }

    const positions = resolveProperty(entity.polyline?.positions);
    // flow 材质改走 FlowArrowPolyline 特效（Entity.material 契约：不再
    // 走普通 ribbon 图元），此处跳过避免双线渲染。
    const isFlow = entity.polyline?.material?.type === 'flow';
    // FlowArrow 自带管线、不经 Primitive：地表深度偏置不覆盖 flow 线。
    if (positions && positions.length >= 2 && !isFlow) {
      const width = resolveProperty(entity.polyline?.width) ?? 1;
      // width is in pixels (CesiumJS semantics): centreline ribbon, expanded
      // to a constant on-screen width by the transparent pipeline.
      const clamp = this._clampOptions(entity.polyline);
      const buffers = this._buildGeometry(
        entity, entry, clamp,
        (options) => PolylineGeometry.fromCartesianPositions(positions, { screenSpaceWidth: true, ...options })
      );
      if (clamp.sampleHeight) probes.push({ sample: clamp.sampleHeight, rings: [positions] });
      // Ribbons hug the globe → usually semi-transparent, WBOIT queue.
      // 地表图元（贴地模式，或输出顶点贴着椭球面）→ 开深度偏置，同上方多边形。
      const prim = this._addPrimitive(
        buffers, entity.polyline?.color ?? Color.WHITE, out, true, outPolyline, width / 2,
        clamp.sampleHeight !== undefined || geometryHugsGround(buffers.vertices),
      );
      void prim;
    }

    // 地形轮询的探针与签名初值；没有贴地图形的实体记 null → 不轮询。
    if (probes.length === 0) {
      entry.clampProbes = null;
      entry.clampSignature = null;
      return;
    }
    entry.clampProbes = probes;
    entry.clampSignature = this._probeSignature(entity, entry, probes);
  }

  /**
   * 图形级贴地选项 → 几何工厂选项子集：只写出已定义的字段。`heightReference`
   * 原样透传；采样器见 {@link _clampSampler}（仅 `'clampToGround'` 模式给出，
   * `'none'` 下采样器无意义、不传）；`maxEdgeLength` 不写则不传（用几何类默认值）。
   */
  private _clampOptions(
    graphics: PolylineGraphics | PolygonGraphics | undefined,
  ): ClampGeometryOptions {
    const sample = this._clampSampler(graphics);
    return {
      ...(graphics?.heightReference !== undefined ? { heightReference: graphics.heightReference } : {}),
      ...(sample ? { sampleHeight: sample } : {}),
      ...(graphics?.maxEdgeLength !== undefined ? { maxEdgeLength: graphics.maxEdgeLength } : {}),
    };
  }

  /**
   * 图形级贴地采样器：只在 `heightReference === 'clampToGround'` 时给出，取
   * `graphics.sampleHeight`，缺省回落到场景地形层（host.sampleTerrainHeight）；
   * undefined = 没有可用采样器——`'clampToGround'` 按 `'none'` 处理，与几何类
   * 「没有采样器等同 none」的既有行为一致，不抛错。
   */
  private _clampSampler(
    graphics: PolylineGraphics | PolygonGraphics | undefined,
  ): TerrainSampler | undefined {
    if (!graphics || graphics.heightReference !== 'clampToGround') return undefined;
    const sample = graphics.sampleHeight ?? this._host.sampleTerrainHeight;
    return typeof sample === 'function' ? sample : undefined;
  }

  /**
   * 构建带贴地选项的几何。采样回调抛异常时按「没有可用采样器」的既有语义退回
   * `'none'` 再建一次（不贴地总比整帧渲染中断好），并 console.warn（每实体
   * 一次）；非贴地构建的异常原样抛出。
   */
  private _buildGeometry(
    entity: Entity,
    entry: EntityPrimitives,
    clamp: ClampGeometryOptions,
    build: (clamp: ClampGeometryOptions) => InterleavedGeometryBuffers,
  ): InterleavedGeometryBuffers {
    if (!clamp.sampleHeight) return build(clamp);
    try {
      return build(clamp);
    } catch (error) {
      this._warnClampSampler(entity, entry, error);
      return build({
        heightReference: 'none',
        ...(clamp.maxEdgeLength !== undefined ? { maxEdgeLength: clamp.maxEdgeLength } : {}),
      });
    }
  }

  /**
   * 探针处的地形签名：每个贴地图形一段、以 ';' 拼接（建几何与轮询共用同一
   * 实现）。采样回调抛异常的图形记失败哨兵 {@link CLAMP_SIGNATURE_FAILED}
   * 并（每实体一次）警告——轮询据此按「不变」处理。
   */
  private _probeSignature(
    entity: Entity,
    entry: EntityPrimitives,
    probes: readonly ClampProbe[],
  ): string {
    const parts: string[] = [];
    for (const { sample, rings } of probes) {
      try {
        parts.push(terrainSignature(rings, sample));
      } catch (error) {
        this._warnClampSampler(entity, entry, error);
        parts.push(CLAMP_SIGNATURE_FAILED);
      }
    }
    return parts.join(';');
  }

  /** 采样回调抛异常的告警：每个实体只警告一次（轮询每 500 ms 一次，否则刷屏）。 */
  private _warnClampSampler(entity: Entity, entry: EntityPrimitives, error: unknown): void {
    if (entry.clampWarned) return;
    entry.clampWarned = true;
    console.warn(
      '[EntityVisualizer] terrain sampleHeight callback threw; ' +
        'clampToGround falls back to unclamped / unchanged geometry. entity:',
      entity.id,
      error
    );
  }

  /**
   * 贴地实体的地形变化轮询：每实体最多每 {@link CLAMP_POLL_INTERVAL_SEC} 一次，
   * 重采建几何时记下的探针并比较签名，不同即 `_rebuild`（内部重录签名并置脏，
   * 故不会连续重建）。非贴地 / 无采样器的实体（clampProbes === null）直接返回；
   * 采样回调抛异常按「不变」处理（见 {@link _probeSignature}），不让一帧的
   * 异常中断整个场景渲染。
   *
   * 前提：`update` 每个 tick 都被调用。按需渲染（requestRenderMode）下场景
   * 空闲时 Viewer 跳过的只是 `Scene.render`，`Scene.updateDynamicEntities` 仍在
   * 渲染决策之前每 tick 执行（Viewer._pollDirtySources），所以空闲场景的轮询
   * 不会被饿死；轮询触发重建后 `consumeChange()` 置脏 → 调度器出一帧。若今后
   * 空闲时不再推进 `update`，这里的轮询必须改由定时器 / 地形层变更事件驱动。
   */
  private _pollTerrainClamp(
    entity: Entity,
    entry: EntityPrimitives,
    nowSec: number,
  ): void {
    const probes = entry.clampProbes;
    if (!probes) return;
    if (nowSec - entry.clampLastPoll < CLAMP_POLL_INTERVAL_SEC) return;
    entry.clampLastPoll = nowSec;
    const signature = this._probeSignature(entity, entry, probes);
    if (signature === entry.clampSignature || signature.includes(CLAMP_SIGNATURE_FAILED)) return;
    this._rebuild(entity);
  }


  /**
   * Wrap built buffers in a Primitive and register it with the scene.
   * `groundDepthBias`（缺省 false）= 地表图元深度偏置开关，由调用方判定（`_buildInto`：
   * 贴地模式或输出顶点贴着椭球面）；轨迹 / 柱体 / 模型不经此处。
   */
  private _addPrimitive(
    buffers: InterleavedGeometryBuffers,
    color: Color,
    out: Primitive[],
    translucentOverride?: boolean,
    outPolyline?: Primitive[],
    screenHalfWidthCssPx?: number,
    groundDepthBias = false,
  ): Primitive | null {
    // WebGPU forbids zero-sized buffers (degenerate/empty geometry).
    if (buffers.indexCount === 0 || buffers.vertices.byteLength === 0) return null;

    const translucent = translucentOverride ?? color.alpha < 1;
    const primitive = new Primitive(this._context, {
      vertices:    buffers.vertices,
      indices:     buffers.indices,
      color,
      translucent,
      alpha:       color.alpha,
      screenSpaceHalfWidthCssPx: screenHalfWidthCssPx ?? 0,
      groundDepthBias,
    });
    primitive.setScreenSpaceDpr(this._screenDpr());

    if (translucent) {
      this._host.addTransparentPrimitive(primitive);
    } else {
      this._host.addPrimitive(primitive);
    }
    out.push(primitive);
    outPolyline?.push(primitive);
    return primitive;
  }

  /**
   * Load `entity.model` — reloading whenever `model.uri` changes — and
   * refresh its world transform from the resolved position / orientation
   * (minimum-pixel-size aware).
   */
  private _updateModel(
    entity: Entity,
    entry: EntityPrimitives,
    position: Cartesian3 | undefined,
    _nowSec: number
  ): void {
    const model = entity.model;
    if (!model) {
      // Model removed since last frame → release GPU resources.
      if (entry.model) {
        entry.model.destroy();
        entry.model = null;
      }
      entry.modelUri = null;
      return;
    }
    // uri 在发起加载时定格：页面可能原地改写 model.uri，回调里再读 model.uri
    // 会拿到改后的值（迟到回调的「uri 又变了就丢弃」与失败判断就失准了）。
    const uri = model.uri;
    if (entry.modelUri !== uri) {
      // uri 变化（或上次加载失败后的重试）：销毁旧模型，按新 uri 重新加载。
      if (entry.model) {
        entry.model.destroy();
        entry.model = null;
      }
      entry.modelUri = uri;
      Model.fromGltfAsync({
        url: uri,
        scene: this._host,
        // 有效缩放只经框架矩阵下发（下方 composeEntityModelMatrix 每帧重算 +
        // applyModelMatrix）。Model 内部会把自己的 `_scale` 再乘一次
        //（_combinedMatrix = modelMatrix × scale × nodeMatrix）：这里也传
        // model.scale 就被乘两次——米制模型 (1/6378137)² 缩到肉眼不可见。
        scale: 1.0,
      })
        .then((loaded) => {
          // Entity may have been untracked / model swapped while loading.
          if (this._visuals.get(entity) !== entry || entity.model?.uri !== uri) {
            loaded.destroy();
            return;
          }
          entry.model = loaded;
          this._changed = true;
        })
        .catch((err: unknown) => {
          console.error('[EntityVisualizer] model load failed:', uri, err);
          // 失败：清掉记录，下一帧重试。迟到的失败（期间 uri 又变了）不动新 uri
          // 的记录，否则下一帧会对新 uri 重复发起加载。
          if (entry.modelUri === uri) entry.modelUri = null;
        });
      return;
    }
    if (!entry.model) return;

    // show 同步先于 position 判断：position 本帧解析为空时模型隐藏在最后位姿
    //（不清位姿），恢复后继续跟随；不再把模型留在原地可见。
    if (!position) {
      if (entry.model.show) {
        entry.model.show = false;
        this._changed = true;
      }
      return;
    }

    const orientation = resolveProperty(entity.orientation);
    const distanceMetres =
      Cartesian3.distance(this._host.camera.position, position) * 6378137.0;
    const scale = resolveMinimumPixelScale(
      model.scale ?? 1.0,
      model.minimumPixelSize,
      distanceMetres,
      this._host.camera.frustum.fov,
      this._host.viewportHeightPx
    );
    entry.model.modelMatrix = composeEntityModelMatrix(position, orientation, scale);
    entry.model.applyModelMatrix();
    entry.model.show = entity.show;
    this._changed = true;
  }

  /**
   * Sample the entity position into the trail buffer and rebuild the path
   * polyline when the (trail + lead) point set changes.
   */
  private _updatePath(
    entity: Entity,
    entry: EntityPrimitives,
    position: Cartesian3 | undefined,
    nowSec: number
  ): void {
    const path = entity.path;
    if (!path || !position) {
      if (entry.pathPrimitive && !path) {
        this._host.primitives.remove(entry.pathPrimitive);
        entry.pathPrimitive = null;
        entry.history.clear();
      } else if (entry.pathPrimitive) {
        // path 还在而 position 本帧解析为空：隐藏已有轨迹（不移除、不清历史），
        // 否则旧轨迹既不隐藏也不再跟随 entity.show；恢复后由下方逻辑继续。
        if (entry.pathPrimitive.show) this._changed = true;
        entry.pathPrimitive.show = false;
      }
      return;
    }

    entry.history.push(nowSec, position);
    const trail = entry.history.trail(path.trailTime ?? Infinity, nowSec);
    const points: Cartesian3[] = trail.map((s) => s.position);
    // Lead segment (future positions) from a dynamic position Property.
    if (path.leadTime && isProperty(entity.position)) {
      points.push(...sampleLeadPositions(entity.position, nowSec, path.leadTime, path.resolution));
    }

    // Rebuild only when the sample count or the newest point moved.
    const newest = points[points.length - 1];
    const changed =
      !entry.pathPrimitive ||
      entry.lastPathCount !== points.length ||
      Cartesian3.distance(newest, entry.lastPathEnd) > PATH_EPSILON;
    if (points.length >= 2 && changed) {
      if (entry.pathPrimitive) this._host.primitives.remove(entry.pathPrimitive);
      const buffers = PolylineGeometry.fromCartesianPositions(points, {
        screenSpaceWidth: true,
      });
      if (buffers.indexCount > 0 && buffers.vertices.byteLength > 0) {
        const color = path.color ?? Color.YELLOW;
        const primitive = new Primitive(this._context, {
          vertices: buffers.vertices,
          indices: buffers.indices,
          color,
          translucent: true,
          alpha: color.alpha,
          screenSpaceHalfWidthCssPx: (path.width ?? 2) / 2,
          // 轨迹与折线同一地表判定：贴地的开深度偏置，空中轨迹（顶点大地高超限）不开。
          groundDepthBias: geometryHugsGround(buffers.vertices),
        });
        primitive.setScreenSpaceDpr(this._screenDpr());
        this._host.addTransparentPrimitive(primitive);
        entry.pathPrimitive = primitive;
        entry.lastPathCount = points.length;
        entry.lastPathEnd = new Cartesian3(newest.x, newest.y, newest.z);
        this._changed = true;
      }
    }

    // P2-4 打回：path distanceDisplayCondition —— 窗外 prim.show=false。
    // 放在重建之后：新构建的 prim 同帧即被门控（首帧窗外即隐藏）。
    const pathDdc = resolveProperty(entity.path?.distanceDisplayCondition);
    // 实体总开关 entity.show（CesiumJS 默认 true）与 DDC 合成门控
    if (entry.pathPrimitive) {
      const dist = Cartesian3.distance(this._host.camera.position, position) * 6378137.0;
      const visible = entity.show !== false && (!pathDdc || pathDdc.isVisible(dist));
      if (entry.pathPrimitive.show !== visible) this._changed = true;
      entry.pathPrimitive.show = visible;
    }
  }


  /**
   * FlowArrow 流动箭头线（P2-6）：material.type === 'flow' 时经 EffectManager
   * 挂载 FlowArrowPolyline；每帧 setPositions（动态 Property 引用变化即
   * 重建），重建（version 变化）置 P2-5 脏标记。材质参数 / 线宽按内容签名
   * 比较，变化即销毁旧实例重建（FlowArrowPolyline 只在构造时读材质）。
   */
  private _updateFlowArrow(entity: Entity, entry: EntityPrimitives): void {
    const material = entity.polyline?.material;
    if (material?.type !== 'flow' || !this._host.effects) {
      if (entry.flowArrow) {
        this._host.effects?.remove(entry.flowArrow);
        entry.flowArrow.destroy();
        entry.flowArrow = null;
        entry.flowArrowVersion = -1;
        entry.flowArrowSignature = '';
        this._changed = true;
      }
      return;
    }

    const width = resolveProperty(entity.polyline?.width) ?? 6;
    const signature = flowArrowSignature(material, width);
    if (entry.flowArrow && entry.flowArrowSignature !== signature) {
      // 仍是 flow 材质但参数 / 线宽变了：旧实例不重建新参数就不生效。
      this._host.effects.remove(entry.flowArrow);
      entry.flowArrow.destroy();
      entry.flowArrow = null;
    }
    if (!entry.flowArrow) {
      const flow = new FlowArrowPolyline(this._context, {
        material,
        width,
        depthView: () => this._host.sceneDepthView?.() ?? null,
      });
      flow.setCamera(this._host.camera as unknown as Camera);
      this._host.effects.add(flow);
      entry.flowArrow = flow;
      entry.flowArrowVersion = flow.version;
      entry.flowArrowSignature = signature;
      this._changed = true;
    }

    const positions = resolveProperty(entity.polyline?.positions);
    if (positions) entry.flowArrow.setPositions(positions);
    entry.flowArrow.show = entity.show;
    if (entry.flowArrow.version !== entry.flowArrowVersion) {
      entry.flowArrowVersion = entry.flowArrow.version;
      this._changed = true; // 几何重建（动态 positions）→ 按需渲染脏源
    }
  }

  /**
   * Cylinder / cone graphics: rebuild the geometry only when the resolved
   * length / radii signature changes (dynamic Property polling); the world
   * matrix follows position + orientation every frame (no rebuild).
   */
  private _updateCylinder(
    entity: Entity,
    entry: EntityPrimitives,
    position: Cartesian3 | undefined
  ): void {
    const cylinder = entity.cylinder;
    if (!cylinder || !position) {
      if (entry.cylinderPrimitive) {
        this._host.primitives.remove(entry.cylinderPrimitive);
        entry.cylinderPrimitive = null;
        entry.cylinderSignature = null;
        entry.cylinderLastPos = null; // 位姿缓存随图元失效（恢复后同帧下发）
        entry.cylinderLastOrient = null;
      }
      return;
    }

    const length = resolveProperty(cylinder.length) ?? 0;
    const topRadius = resolveProperty(cylinder.topRadius) ?? 0;
    const bottomRadius = resolveProperty(cylinder.bottomRadius) ?? 0;
    if (!Number.isFinite(length) || length <= 0) {
      // 长度 ≤ 0 / 非有限：柱体不可见，已有图元移除并清签名（否则旧柱体留在
      // 场景里）；清了签名，长度改回原值时才会重建。
      if (entry.cylinderPrimitive) {
        this._host.primitives.remove(entry.cylinderPrimitive);
        entry.cylinderPrimitive = null;
        entry.cylinderSignature = null;
        entry.cylinderLastPos = null; // 位姿缓存随图元失效（重建后同帧下发）
        entry.cylinderLastOrient = null;
        this._changed = true;
      }
      return;
    }

    const signature = CylinderGeometry.signature({ length, topRadius, bottomRadius });
    if (signature !== entry.cylinderSignature) {
      if (entry.cylinderPrimitive) this._host.primitives.remove(entry.cylinderPrimitive);
      const buffers = CylinderGeometry.createGeometry({ length, topRadius, bottomRadius });
      if (buffers.indexCount === 0 || buffers.vertices.byteLength === 0) return;
      const color = cylinder.color ?? cylinder.material ?? Color.CYAN;
      const primitive = new Primitive(this._context, {
        vertices: buffers.vertices,
        indices: buffers.indices,
        color,
        translucent: true,
        alpha: color.alpha,
      });
      this._host.addTransparentPrimitive(primitive);
      entry.cylinderPrimitive = primitive;
      entry.cylinderSignature = signature;
      // 新图元从单位阵开始：位姿缓存失效，下方同帧把 modelMatrix 下发给它
      //（位置 / 朝向没变时 posMoved 否则为 false——既有「改长度重建」路径同病）。
      entry.cylinderLastPos = null;
      entry.cylinderLastOrient = null;
      this._changed = true;
    }

    // Transform follows position / orientation every frame (cheap, no rebuild).
    const orientation = resolveProperty(entity.orientation);
    const orientKey = orientation
      ? `${orientation.x},${orientation.y},${orientation.z},${orientation.w}`
      : '';
    const posMoved =
      !entry.cylinderLastPos ||
      Cartesian3.distance(position, entry.cylinderLastPos) > 0 ||
      orientKey !== entry.cylinderLastOrient;
    if (entry.cylinderPrimitive && posMoved) {
      entry.cylinderPrimitive.modelMatrix = composeEntityFrameMatrix(position, orientation);
      entry.cylinderLastPos = new Cartesian3(position.x, position.y, position.z);
      entry.cylinderLastOrient = orientKey;
      this._changed = true;
    }

    // P2-4 打回：cylinder distanceDisplayCondition —— 窗外 prim.show=false。
    const cylinderDdc = resolveProperty(entity.cylinder?.distanceDisplayCondition);
    // 实体总开关 entity.show（CesiumJS 默认 true）与 DDC 合成门控
    if (entry.cylinderPrimitive) {
      const dist = Cartesian3.distance(this._host.camera.position, position) * 6378137.0;
      const visible = entity.show !== false && (!cylinderDdc || cylinderDdc.isVisible(dist));
      if (entry.cylinderPrimitive.show !== visible) this._changed = true;
      entry.cylinderPrimitive.show = visible;
    }
  }
}

export default EntityVisualizer;

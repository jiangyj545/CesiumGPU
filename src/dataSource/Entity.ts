import { Cartesian3 } from '../math/Cartesian3';
import { Color } from '../math/Color';
import { Quaternion } from '../math/Quaternion';
import { Event } from './Event';
import type { PropertyOrValue } from './CallbackProperty';
import { Cartesian2 } from '../math/Cartesian2';
import type {
  DistanceDisplayCondition,
  HeightReference,
  HorizontalOrigin,
  LabelStyle,
  VerticalOrigin,
} from './BillboardStyle';
import type { FlowArrowPolylineMaterial } from '../effect/FlowArrowMath';
import type { JulianDate } from '../math/JulianDate';
import { TimeIntervalCollection } from './TimeIntervalCollection';
/**
 * Point graphics. `pixelSize` is expressed in screen pixels; the render
 * layer (T2.2) converts it to world units.
 */
export interface PointGraphics {
  color?: Color;
  pixelSize?: number;
  /** Billboard anchoring against the projected position (default CENTER/CENTER). */
  horizontalOrigin?: HorizontalOrigin;
  verticalOrigin?: VerticalOrigin;
  /** Visibility window in metres (skip rendering outside near..far). */
  distanceDisplayCondition?: DistanceDisplayCondition;
  /** Ignore depth occlusion within this camera distance (metres; Infinity = always). */
  disableDepthTestDistance?: number;
  /** Per-pixel offset added on top of the anchor offset (Cesium pixelOffset). */
  pixelOffset?: PropertyOrValue<Cartesian2>;
}

/** Polyline graphics. Positions are normalised ECEF (see {@link Entity.position}); `positions` may be a dynamic Property. */
export interface PolylineGraphics {
  positions?: PropertyOrValue<Cartesian3[]>;
  /** Ignore depth occlusion within this camera distance (metres; Infinity = always). */
  disableDepthTestDistance?: number;
  /** Ribbon width in CSS pixels (屏幕空间恒定；visualizer 换算设备像素)。 */
  width?: number;
  color?: Color;
  /** Visibility window in metres (skip rendering outside near..far; may be a Property). */
  distanceDisplayCondition?: PropertyOrValue<DistanceDisplayCondition>;
  /**
   * FlowArrow 流动箭头材质（P2-6）：type 'flow' 判别；设置后该 polyline
   * 改由 FlowArrowPolyline 特效渲染（不再走普通 ribbon 图元）。
   */
  material?: FlowArrowPolylineMaterial;
  /**
   * 顶点高度模式（图形级；与实体级 {@link Entity.heightReference} 无关——那个
   * 数字枚举只管点 / 标注的 position）：
   * - `'none'`（默认）：顶点按输入位置原样使用；
   * - `'clampToGround'`：每个顶点贴到地形表面（经 {@link sampleHeight} 采样），
   *   每段按既有规则沿线加密（至少 32 步、每步不超过 2°），不受
   *   {@link maxEdgeLength} 影响。没有可用采样器时按 `'none'` 处理（不抛错）。
   */
  heightReference?: 'none' | 'clampToGround';
  /**
   * 地形高程采样回调 `(lonDeg, latDeg) => 高程（米）`。缺省时用场景地形层
   * （`Scene.sampleTerrainHeight`）；只在 `heightReference: 'clampToGround'`
   * 时使用。地形是异步流送的：可视化器会在地形变化后自动重建贴地折线。
   */
  sampleHeight?: (lon: number, lat: number) => number;
  /**
   * 沿地表加密的最长边（米），原样透传给 `PolylineGeometry`；不写则用几何类
   * 的默认值，0 关闭加密。仅在 `heightReference` 为 `'none'`（默认；贴地但
   * 没有可用采样器时同样按 `'none'`）时生效；贴地模式下沿线加密走既有规则，
   * 不受本选项影响。
   */
  maxEdgeLength?: number;
  /**
   * 压顶混合（缺省 false，逐像素不变）：true = 这条折线不进半透明加权平均（WBOIT），改在全部
   * 半透明层合成之后以本色（普通 alpha 混合）画在最上面；深度仍按地形 / 不透明物测试
   * （`disableDepthTestDistance` 照常生效）。给压在半透明面填充（集水区 / 分区 / 格网）之上的
   * 矢量线用——否则 WBOIT 按 α² 加权平均，线色被填充色冲淡（α 0.95 的线压在 α 0.5 的面上约掺
   * 22% 面色；119 页河流线）。契约：声明压顶 = 断言这条线在所有半透明层之上（水下的线、被
   * 半透明体积包住的线不要开）。完整说明见 `Primitive.blendOnTop`。
   */
  blendOnTop?: boolean;
}

/** Polygon contour: outer `positions` ring plus optional `holes` rings. */
export interface PolygonHierarchy {
  positions: Cartesian3[];
  holes?: Cartesian3[][];
}

/**
 * Polygon graphics. `height` is expressed in normalised units
 * (1.0 = `EARTH_SCALE` metres, matching the position convention) and is used
 * by the render layer for extrusion / draping decisions.
 */
export interface PolygonGraphics {
  hierarchy?: PolygonHierarchy;
  height?: number;
  color?: Color;
  /**
   * 顶点高度模式（图形级；与实体级 {@link Entity.heightReference} 无关——那个
   * 数字枚举只管点 / 标注的 position）：
   * - `'none'`（默认）：顶点落在 `1 + height` 的平壳上；
   * - `'clampToGround'`：外环与洞的每个顶点贴到地形表面（经
   *   {@link sampleHeight} 采样），此时 {@link height} 被忽略；加密粒度见
   *   {@link maxEdgeLength}。没有可用采样器时按 `'none'` 处理（不抛错）。
   */
  heightReference?: 'none' | 'clampToGround';
  /**
   * 地形高程采样回调 `(lonDeg, latDeg) => 高程（米）`。缺省时用场景地形层
   * （`Scene.sampleTerrainHeight`）；只在 `heightReference: 'clampToGround'`
   * 时使用。地形是异步流送的：可视化器会在地形变化后自动重建贴地多边形。
   */
  sampleHeight?: (lon: number, lat: number) => number;
  /**
   * 沿地表加密的最长边（米），原样透传给 `PolygonGeometry`；不写则用几何类
   * 的默认值（贴地多边形缺省按面的尺寸自适应，5–50 公里——内部三角要跟住
   * 地形起伏，面越大越粗；不贴地缺省 50000 米），0 关闭加密。
   */
  maxEdgeLength?: number;
  /**
   * 逐顶点保留各自的半径（Cesium `perPositionHeight` 语义，2026-12-06）：多边形跟随
   * 顶点自身携带的高度，不再被放回 `1 + height` 的平壳（`height` 被忽略）。
   * 缺省 `false`（旧契约不变）。顶点本来就在真椭球面上（`Cartesian3.fromDegrees` /
   * 地形拾取）而没写 `height` / `heightReference` 的多边形，缺省会被抬到半径 `1`——
   * 纬度 30.5° 处高出地表约 5.5 km、斜视时整片悬空；写 `perPositionHeight: true` 即贴回
   * 顶点所在面（输出顶点贴着地表时可视化器自动开 `groundDepthBias`）。
   * `heightReference: 'clampToGround'` 且有采样器时本项被忽略。
   */
  perPositionHeight?: boolean;
}

/** Label graphics rendered by the render layer (T2.2). `text` may be a dynamic Property. */
export interface LabelGraphics {
  text?: PropertyOrValue<string>;
  font?: string;
  fillColor?: Color;
  show?: boolean;
  /** Outline colour / width and FILL vs OUTLINE composition (P2-4). */
  outlineColor?: Color;
  outlineWidth?: number;
  style?: LabelStyle;
  /** Billboard anchoring against the projected position (default legacy: bottom + lift). */
  horizontalOrigin?: HorizontalOrigin;
  verticalOrigin?: VerticalOrigin;
  /** Visibility window in metres (skip rendering outside near..far). */
  distanceDisplayCondition?: DistanceDisplayCondition;
  /** Ignore depth occlusion within this camera distance (metres; Infinity = always). */
  disableDepthTestDistance?: number;
  /** Per-pixel offset added on top of the anchor offset (Cesium pixelOffset). */
  pixelOffset?: PropertyOrValue<Cartesian2>;
}

/**
 * glTF model graphics. The visualizer loads `uri` (reloading when it changes)
 * and re-positions the model every frame from `entity.position` +
 * `entity.orientation`. `scale` and `minimumPixelSize` are both applied by the
 * model's frame matrix each frame; the `Model` itself is loaded with scale 1.
 */
export interface ModelGraphics {
  /** glTF / GLB URL. Changing it destroys the loaded model and reloads. */
  uri: string;
  /**
   * Uniform scale with the same meaning as `Model.scale`: metres per glTF
   * unit, expressed in normalised ECEF units (Earth radius = 1) —「每 glTF
   * 单位多少米（归一化 ECEF）」. A model authored in metres passes
   * `1 / 6378137`; the default `1` maps one glTF unit to one normalised unit
   * (≈ 6378 km).
   */
  scale?: number;
  /**
   * Minimum on-screen size in CSS pixels: the model is scaled up so it never
   * renders smaller than this when the camera is far (the larger of the
   * derived scale and `scale` wins).
   */
  minimumPixelSize?: number;
}

/**
 * Path (track) graphics: samples `entity.position` over time and renders the
 * recent history as a polyline.
 * - `trailTime` — seconds of past positions kept on screen.
 * - `leadTime` — seconds of future positions sampled from a dynamic position
 *   Property (evaluated at `now + t`), rendered ahead of the entity.
 * - `resolution` — sampling step in seconds (default 1).
 */
export interface PathGraphics {
  leadTime?: number;
  trailTime?: number;
  width?: number;
  color?: Color;
  resolution?: number;
  /** Visibility window in metres (skip rendering outside near..far; may be a Property). */
  distanceDisplayCondition?: PropertyOrValue<DistanceDisplayCondition>;
}

/**
 * Cylinder / cone graphics: `length` / `topRadius` / `bottomRadius` in
 * metres along the entity local +Z axis (identity orientation = vertical;
 * a nose cone is `topRadius: 0` with the entity oriented along the flight
 * direction). All numeric fields accept dynamic Properties (P0-A chain).
 */
export interface CylinderGraphics {
  length: PropertyOrValue<number>;
  topRadius: PropertyOrValue<number>;
  bottomRadius: PropertyOrValue<number>;
  color?: Color;
  /** Alias of `color` (Cesium material colour parity). */
  material?: Color;
  /** Visibility window in metres (skip rendering outside near..far; may be a Property). */
  distanceDisplayCondition?: PropertyOrValue<DistanceDisplayCondition>;
}

/** Vertex height mode for the wall graphics (see {@link WallGraphics.heightReference}). */
export type WallHeightReference = 'none' | 'clampToGround';

/**
 * Wall graphics (W3): a vertical curtain spanning `minimumHeights` ..
 * `maximumHeights` along `positions`. All heights are in **metres** above the
 * WGS84 ellipsoid; `positions` are normalised ECEF like every Entity position.
 *
 * - `minimumHeights` / `maximumHeights` — a single number or one entry per
 *   position. Omitted sides fall back to each position's own geodetic height.
 * - `heightReference: 'clampToGround'` — heights become **terrain-relative**:
 *   the sampled terrain height at every position is added to the given
 *   heights (omitted sides start at the terrain surface). Falls back to
 *   `'none'` when no terrain sampler is available.
 * - `closed: true` — connect the last position back to the first.
 * - `doubleSided` — walls render from both sides via duplicated reversed
 *   faces (default true).
 * - `color` / `material` (alias) — tint (default `Color.CYAN`).
 *
 * Static graphics: changing fields requires reassigning `entity.wall`
 * (dynamic height Properties are deferred to W4).
 */
export interface WallGraphics {
  positions?: Cartesian3[];
  minimumHeights?: number | number[];
  maximumHeights?: number | number[];
  color?: Color;
  /** Alias of `color` (Cesium material colour parity). */
  material?: Color;
  closed?: boolean;
  /** `'none'` (default, heights absolute) or `'clampToGround'` (heights relative to terrain). */
  heightReference?: WallHeightReference;
  /** Terrain height sampler `(lonDeg, latDeg) => metres`; defaults to the scene terrain when clamping. */
  sampleHeight?: (lon: number, lat: number) => number;
}

/** Corridor graphics (W3): a ribbon of constant `width` (metres) centred on `positions`. */
export interface CorridorGraphics {
  /** Centre line in normalised ECEF. */
  positions?: Cartesian3[];
  /** Full width in metres (> 0). */
  width?: number;
  /** Surface height in metres above the WGS84 ellipsoid; omitted = each position's own height. */
  height?: number;
  color?: Color;
  /** Alias of `color`. */
  material?: Color;
  /** Corner join style; W3 implements `'miter'` only. */
  cornerType?: 'miter';
}

/** Geographic rectangle coordinates in **degrees** (west < east, south < north). */
export interface RectangleCoordinates {
  west: number;
  south: number;
  east: number;
  north: number;
}

/**
 * Rectangle graphics (W3): a lat/lon patch. `coordinates` are in **degrees**
 * (unlike Cesium's radians `Rectangle`); `height` is in metres above the
 * ellipsoid. `extrudedHeight` is accepted for Cesium compatibility but
 * **ignored** (a one-time warning is logged).
 */
export interface RectangleGraphics {
  coordinates?: RectangleCoordinates;
  /** Height above the WGS84 ellipsoid in metres (default 0). */
  height?: number;
  /** Extruded side walls — not supported in W3 (ignored with a warning). */
  extrudedHeight?: number;
  color?: Color;
  /** Alias of `color`. */
  material?: Color;
}

/**
 * Ellipsoid graphics (W3): a triaxial ellipsoid centred on the entity
 * position, oriented by the entity `orientation` (local X/Y/Z = east/north/up
 * under the identity orientation).
 */
export interface EllipsoidGraphics {
  /** Semi-axes in metres along the local X / Y / Z axes. */
  radii?: Cartesian3;
  color?: Color;
  /** Alias of `color`. */
  material?: Color;
}

/**
 * Box graphics (W3): an axis-aligned box centred on the entity position,
 * oriented by the entity `orientation` (local X/Y/Z = east/north/up under
 * the identity orientation).
 */
export interface BoxGraphics {
  /** Full extents along the local X / Y / Z axes in metres. */
  dimensions?: Cartesian3;
  color?: Color;
  /** Alias of `color`. */
  material?: Color;
}

/**
 * Billboard graphics (W3): a screen-space image anchored at the entity
 * position, drawn by `OverlayPass` at a constant pixel size.
 *
 * `image` is a URL or data URI; the texture is fetched lazily and cached per
 * URL. `width` / `height` (pixels) override the image's native dimensions
 * before `scale` is applied; `color` tints the image (default white).
 */
export interface BillboardGraphics {
  /** Image URL or data URI. */
  image?: string;
  /** Uniform scale applied to the image size (default 1). */
  scale?: number;
  /** Quad width in pixels before `scale`; defaults to the image's native width. */
  width?: number;
  /** Quad height in pixels before `scale`; defaults to the image's native height. */
  height?: number;
  /** Tint colour multiplied into the image (default white). */
  color?: Color;
  /** Per-billboard visibility switch (default true). */
  show?: boolean;
  /** Billboard anchoring against the projected position (default CENTER/CENTER). */
  horizontalOrigin?: HorizontalOrigin;
  verticalOrigin?: VerticalOrigin;
  /** Per-pixel offset added on top of the anchor offset (Cesium pixelOffset). */
  pixelOffset?: PropertyOrValue<Cartesian2>;
  /** Visibility window in metres (skip rendering outside near..far). */
  distanceDisplayCondition?: DistanceDisplayCondition;
  /** Ignore depth occlusion within this camera distance (metres; Infinity = always). */
  disableDepthTestDistance?: number;
}

/** Constructor options for {@link Entity}. */
export interface EntityOptions {
  id?: string;
  name?: string;
  show?: boolean;
  showPointOnTop?: boolean;
  /** Entity-level height semantics against terrain (NONE / CLAMP_TO_GROUND / RELATIVE_TO_GROUND). */
  heightReference?: HeightReference;
  position?: PropertyOrValue<Cartesian3>;
  /** Orientation quaternion in the local ENU frame at `position` (or a Property). */
  orientation?: PropertyOrValue<Quaternion>;
  point?: PointGraphics;
  polyline?: PolylineGraphics;
  polygon?: PolygonGraphics;
  label?: LabelGraphics;
  model?: ModelGraphics;
  path?: PathGraphics;
  cylinder?: CylinderGraphics;
  wall?: WallGraphics;
  corridor?: CorridorGraphics;
  rectangle?: RectangleGraphics;
  ellipsoid?: EllipsoidGraphics;
  box?: BoxGraphics;
  billboard?: BillboardGraphics;
  /**
   * Time intervals during which the entity is shown (Cesium `Entity.availability`).
   * An empty / missing collection means "always available". Only evaluated
   * when a time is supplied (`entity.isAvailable(time)` returns true without one).
   */
  availability?: TimeIntervalCollection;
  /** Free-form attribute bag (CZML / KML properties); not rendered. */
  properties?: Record<string, unknown>;
}

/**
 * Create a RFC4122 v4 uuid without external dependencies.
 */
function createUuid(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  // Fallback for environments without crypto.randomUUID.
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
    const r = (Math.random() * 16) | 0;
    const v = c === 'x' ? r : (r & 0x3) | 0x8;
    return v.toString(16);
  });
}

/**
 * Entity - a unit of geographic data, semantically aligned with Cesium's
 * `Entity` (subset).
 *
 * Unit convention: {@link Entity.position} and all graphics positions are
 * **normalised ECEF** — the engine's world space where Earth's equatorial
 * radius = 1.0 (1 unit = `EARTH_SCALE` = 6378137 m). `Cartesian3.fromDegrees`
 * returns metres, so callers must normalise (divide by `EARTH_SCALE`, then
 * normalise to unit length) before assigning. `GeoJsonDataSource.load` does
 * this conversion for you.
 */
export class Entity {
  readonly id: string;

  /**
   * Raised when a property is reassigned.
   * Listeners receive `(entity, propertyName)`.
   */
  readonly definitionChanged: Event<[Entity, string]> = new Event();

  private _name: string | undefined;
  private _show: boolean;
  private _showPointOnTop: boolean;
  private _heightReference: HeightReference | undefined;
  private _position: PropertyOrValue<Cartesian3> | undefined;
  private _orientation: PropertyOrValue<Quaternion> | undefined;
  private _point: PointGraphics | undefined;
  private _polyline: PolylineGraphics | undefined;
  private _polygon: PolygonGraphics | undefined;
  private _label: LabelGraphics | undefined;
  private _model: ModelGraphics | undefined;
  private _path: PathGraphics | undefined;
  private _cylinder: CylinderGraphics | undefined;
  private _wall: WallGraphics | undefined;
  private _corridor: CorridorGraphics | undefined;
  private _rectangle: RectangleGraphics | undefined;
  private _ellipsoid: EllipsoidGraphics | undefined;
  private _box: BoxGraphics | undefined;
  private _billboard: BillboardGraphics | undefined;
  private _availability: TimeIntervalCollection | undefined;
  private _properties: Record<string, unknown> | undefined;
  constructor(options: EntityOptions = {}) {
    this.id = options.id ?? createUuid();
    this._name = options.name;
    this._show = options.show ?? true;
    this._showPointOnTop = options.showPointOnTop ?? false;
    this._heightReference = options.heightReference;
    this._position = options.position;
    this._orientation = options.orientation;
    this._point = options.point;
    this._polyline = options.polyline;
    this._polygon = options.polygon;
    this._label = options.label;
    this._model = options.model;
    this._path = options.path;
    this._cylinder = options.cylinder;
    this._wall = options.wall;
    this._corridor = options.corridor;
    this._rectangle = options.rectangle;
    this._ellipsoid = options.ellipsoid;
    this._box = options.box;
    this._billboard = options.billboard;
    this._availability = options.availability;
    this._properties = options.properties;
  }

  /** A human readable name (may be undefined). */
  get name(): string | undefined {
    return this._name;
  }

  set name(value: string | undefined) {
    if (this._name === value) return;
    this._name = value;
    this.definitionChanged.raiseEvent(this, 'name');
  }

  /** Whether the entity is shown. Hidden entities are skipped by the render layer. */
  get show(): boolean {
    return this._show;
  }

  set show(value: boolean) {
    if (this._show === value) return;
    this._show = value;
    this.definitionChanged.raiseEvent(this, 'show');
  }

  /**
   * When true, the point is rendered without depth-testing against the globe
   * surface so it is not occluded by terrain. Interpreted by the render layer.
   */
  get showPointOnTop(): boolean {
    return this._showPointOnTop;
  }

  set showPointOnTop(value: boolean) {
    if (this._showPointOnTop === value) return;
    this._showPointOnTop = value;
    this.definitionChanged.raiseEvent(this, 'showPointOnTop');
  }

  /**
   * Entity-level height semantics against the terrain surface (P2-4):
   * CLAMP_TO_GROUND / RELATIVE_TO_GROUND re-scale the entity position against
   * the sampled terrain height before rendering (billboards via OverlayPass,
   * geometry via EntityVisualizer).
   */
  get heightReference(): HeightReference | undefined {
    return this._heightReference;
  }

  set heightReference(value: HeightReference | undefined) {
    if (this._heightReference === value) return;
    this._heightReference = value;
    this.definitionChanged.raiseEvent(this, 'heightReference');
  }

  /**
   * Entity position in **normalised ECEF** (Earth equatorial radius = 1.0),
   * or a Property (`CallbackProperty`, ...) sampled once per frame by the
   * render layer. Assign `Cartesian3.fromDegrees(...)` results only after
   * dividing by `EARTH_SCALE` and normalising to unit length.
   */
  get position(): PropertyOrValue<Cartesian3> | undefined {
    return this._position;
  }

  set position(value: PropertyOrValue<Cartesian3> | undefined) {
    if (this._position === value) return;
    this._position = value;
    this.definitionChanged.raiseEvent(this, 'position');
  }

  /**
   * Orientation in the local ENU frame at `position`, as a quaternion
   * (e.g. `Transforms.headingPitchRollQuaternion(...)`). Dynamic Properties
   * are polled every frame. Consumed by the model graphics.
   */
  get orientation(): PropertyOrValue<Quaternion> | undefined {
    return this._orientation;
  }

  set orientation(value: PropertyOrValue<Quaternion> | undefined) {
    if (this._orientation === value) return;
    this._orientation = value;
    this.definitionChanged.raiseEvent(this, 'orientation');
  }

  get point(): PointGraphics | undefined {
    return this._point;
  }

  set point(value: PointGraphics | undefined) {
    if (this._point === value) return;
    this._point = value;
    this.definitionChanged.raiseEvent(this, 'point');
  }

  get polyline(): PolylineGraphics | undefined {
    return this._polyline;
  }

  set polyline(value: PolylineGraphics | undefined) {
    if (this._polyline === value) return;
    this._polyline = value;
    this.definitionChanged.raiseEvent(this, 'polyline');
  }

  get polygon(): PolygonGraphics | undefined {
    return this._polygon;
  }

  set polygon(value: PolygonGraphics | undefined) {
    if (this._polygon === value) return;
    this._polygon = value;
    this.definitionChanged.raiseEvent(this, 'polygon');
  }

  get label(): LabelGraphics | undefined {
    return this._label;
  }

  set label(value: LabelGraphics | undefined) {
    if (this._label === value) return;
    this._label = value;
    this.definitionChanged.raiseEvent(this, 'label');
  }

  get model(): ModelGraphics | undefined {
    return this._model;
  }

  set model(value: ModelGraphics | undefined) {
    if (this._model === value) return;
    this._model = value;
    this.definitionChanged.raiseEvent(this, 'model');
  }

  get path(): PathGraphics | undefined {
    return this._path;
  }

  set path(value: PathGraphics | undefined) {
    if (this._path === value) return;
    this._path = value;
    this.definitionChanged.raiseEvent(this, 'path');
  }

  get cylinder(): CylinderGraphics | undefined {
    return this._cylinder;
  }

  set cylinder(value: CylinderGraphics | undefined) {
    if (this._cylinder === value) return;
    this._cylinder = value;
    this.definitionChanged.raiseEvent(this, 'cylinder');
  }

  get wall(): WallGraphics | undefined {
    return this._wall;
  }

  set wall(value: WallGraphics | undefined) {
    if (this._wall === value) return;
    this._wall = value;
    this.definitionChanged.raiseEvent(this, 'wall');
  }

  get corridor(): CorridorGraphics | undefined {
    return this._corridor;
  }

  set corridor(value: CorridorGraphics | undefined) {
    if (this._corridor === value) return;
    this._corridor = value;
    this.definitionChanged.raiseEvent(this, 'corridor');
  }

  get rectangle(): RectangleGraphics | undefined {
    return this._rectangle;
  }

  set rectangle(value: RectangleGraphics | undefined) {
    if (this._rectangle === value) return;
    this._rectangle = value;
    this.definitionChanged.raiseEvent(this, 'rectangle');
  }

  get ellipsoid(): EllipsoidGraphics | undefined {
    return this._ellipsoid;
  }

  set ellipsoid(value: EllipsoidGraphics | undefined) {
    if (this._ellipsoid === value) return;
    this._ellipsoid = value;
    this.definitionChanged.raiseEvent(this, 'ellipsoid');
  }

  get box(): BoxGraphics | undefined {
    return this._box;
  }

  set box(value: BoxGraphics | undefined) {
    if (this._box === value) return;
    this._box = value;
    this.definitionChanged.raiseEvent(this, 'box');
  }

  get billboard(): BillboardGraphics | undefined {
    return this._billboard;
  }

  set billboard(value: BillboardGraphics | undefined) {
    if (this._billboard === value) return;
    this._billboard = value;
    this.definitionChanged.raiseEvent(this, 'billboard');
  }

  /**
   * Time intervals during which the entity is available. Empty / undefined
   * means "always available". See {@link Entity.isAvailable}.
   */
  get availability(): TimeIntervalCollection | undefined {
    return this._availability;
  }

  set availability(value: TimeIntervalCollection | undefined) {
    if (this._availability === value) return;
    this._availability = value;
    this.definitionChanged.raiseEvent(this, 'availability');
  }

  /**
   * Free-form attribute bag (CZML / KML properties). Not interpreted by the
   * render layer.
   */
  get properties(): Record<string, unknown> | undefined {
    return this._properties;
  }

  set properties(value: Record<string, unknown> | undefined) {
    if (this._properties === value) return;
    this._properties = value;
    this.definitionChanged.raiseEvent(this, 'properties');
  }

  /**
   * Whether the entity is available at `time` (Cesium `Entity.isAvailable`).
   *
   * - No `availability`, or an empty collection → always `true`.
   * - Availability set but `time` omitted → `true` ("no time to judge by"):
   *   static evaluation without a bound clock shows the entity.
   * - Otherwise → `availability.contains(time)` (left-closed, right-open by
   *   default — see {@link TimeInterval}).
   */
  isAvailable(time?: JulianDate): boolean {
    const availability = this._availability;
    if (!availability || availability.isEmpty()) return true;
    if (!time) return true;
    return availability.contains(time);
  }
}

export default Entity;

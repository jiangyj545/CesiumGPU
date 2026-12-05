/**
 * WidgetsExt - `Widgets.ts` 的扩展控件套件（零框架依赖，纯 DOM/CSS/Canvas2D；Node/SSR 构造安全）。
 *
 * 9 个控件，全部 `mount(container): HTMLElement` + 回调，样式内联 cssText 深蓝面板：
 *  1. CompassWidget        — 圆形罗盘（指针随 camera.heading 转，点击回正北）
 *  2. CompassBarWidget     — 顶部滚动刻度条罗盘（N/E/S/W + 度数）
 *  3. ScaleBarWidget       — 比例尺（按地面分辨率自动选 1/2/5×10ⁿ 米整数刻度）
 *  4. LocationBarWidget    — 底部信息栏（鼠标经纬高 + 相机高度 + 帧率）
 *  5. ZoomControllerWidget — 右侧 +/−/主页 三按钮
 *  6. LoadingMaskWidget    — 全屏加载遮罩 show(msg) / hide()
 *  7. TooltipWidget        — 跟随鼠标的浮动提示 bind(el, text)
 *  8. LayerSwipeWidget     — 卷帘分割线（裁剪由第二画布的 CSS clip-path 完成，见类注释）
 *  9. HawkEyeWidget        — 右下角鹰眼小地图（简化地球 + 当前视域多边形 / 缩略主画布）
 * 10. TourRecorderWidget   — 导览录制（位姿采样到数组）/ 回放（逐帧线性插值 setView）
 *
 * 相机依赖全部走结构化类型 {@link CameraLike}（引擎 `Camera` 直接满足；单测用普通对象即可），
 * 本模块只 import 轻量数学库，不依赖 Scene / WebGPU。
 *
 * 约定（与引擎一致）：相机 position 是归一化 ECEF（赤道半径 = 1）；经纬度**度**、高度**米**、
 * heading/pitch/roll **弧度**（heading 0 = 大地北、顺时针为正；pitch 0 = 当地地平线、负 = 俯视）。
 */

import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';
import { CesiumMath } from '../math/CesiumMath';

// ── 结构化类型 ────────────────────────────────────────────────────────────────

/** 任意 {x,y,z} 向量（`Cartesian3` 满足）。 */
export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

/** 经纬度（度）。 */
export interface LonLat {
  lon: number;
  lat: number;
}

/** 经纬高（度 / 度 / 米）。 */
export interface LonLatHeight extends LonLat {
  height: number;
}

/** 三轴角（弧度）：heading 0 = 大地北、顺时针为正；pitch 0 = 当地地平线、负 = 俯视。 */
export interface OrientationRad {
  heading: number;
  pitch: number;
  roll: number;
}

/** 相机位姿：经纬高 + 三轴角（弧度）。 */
export interface GeodeticPose extends LonLatHeight, OrientationRad {}

/** 导览关键帧：位姿 + 采样时刻（秒，相对录制起点，单调不减）。 */
export interface CameraPose extends GeodeticPose {
  t: number;
}

export interface OrientationLike {
  heading?: number;
  pitch?: number;
  roll?: number;
}

export interface SetViewLikeOptions {
  /**
   * 米制 ECEF（`Cartesian3.fromDegrees`）或 `{ lon, lat, height }`（度 / 米）——与引擎
   * `Camera.setView` 的 `Destination` 兼容（`Camera` 可直接赋给 {@link CameraLike}）。
   */
  destination: Cartesian3 | { lon: number; lat: number; height?: number };
  orientation?: OrientationLike;
}

/**
 * 控件所需的相机结构化视图——引擎 `Camera`（`src/scene/Camera.ts`）直接满足。
 * `pickGlobe(ndcX, ndcY)` 是同步的「射线 ∩ 椭球/地形」拾取（Cesium `pickEllipsoid` 语义）。
 */
export interface CameraLike {
  position: Vec3Like;
  direction: Vec3Like;
  up: Vec3Like;
  right: Vec3Like;
  pickGlobe?(ndcX: number, ndcY: number): Vec3Like | null;
  setView?(options: SetViewLikeOptions): void;
  flyTo?(options: SetViewLikeOptions & { duration?: number }): void;
  zoom?(delta: number): void;
}

/** 必带同步拾取的相机视图（{@link CameraLike.pickGlobe} 的必选版本）。 */
export interface PickGlobeLike {
  pickGlobe(ndcX: number, ndcY: number): Vec3Like | null;
}

// ── 样式常量（与 Widgets.ts 同色系）──────────────────────────────────────────

const CSS_PANEL =
  'background:rgba(10,18,30,.88);border:1px solid rgba(120,180,255,.3);border-radius:8px;color:#d8e8ff;font:12px/1.4 system-ui,sans-serif;';
const CSS_BUTTON =
  'padding:4px 8px;border-radius:5px;border:1px solid rgba(120,190,255,.4);background:rgba(40,100,180,.4);color:#fff;cursor:pointer;font:12px system-ui,sans-serif;';
const CSS_BUTTON_ACTIVE =
  'padding:4px 8px;border-radius:5px;border:1px solid #9fd0ff;background:rgba(90,180,255,.55);color:#fff;cursor:pointer;font:12px system-ui,sans-serif;';
const CSS_TEXT_SHADOW = 'text-shadow:0 0 3px #000,0 0 2px #000,0 1px 1px #000;';

function createElement(tag: string, className: string, cssText: string, text?: string): HTMLElement {
  const el = document.createElement(tag);
  el.className = className;
  el.style.cssText = cssText;
  if (text !== undefined) el.textContent = text;
  return el;
}

function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function devicePixelRatio(): number {
  return typeof globalThis.devicePixelRatio === 'number' && globalThis.devicePixelRatio > 0
    ? globalThis.devicePixelRatio
    : 1;
}

// ── 纯函数：地理 / 角度 ───────────────────────────────────────────────────────

/** WGS84 半长轴（米），与 `Cartographic.EARTH_SCALE` / `Camera.EARTH_SCALE` 同值。 */
export const EARTH_RADIUS_M = 6378137.0;

/** 经度归一到 [−180, 180]。 */
export function normalizeLon(lon: number): number {
  return ((((lon + 180) % 360) + 360) % 360) - 180;
}

/** 航向归一到 [0, 360)。 */
export function normalizeHeadingDeg(deg: number): number {
  return ((deg % 360) + 360) % 360;
}

/** 度数差归到 (−180, 180]（跨 180° 经线走短弧）。 */
function wrapDeltaDeg(delta: number): number {
  return ((delta + 540) % 360) - 180;
}

/** `114.3000°E 30.5000°N`（4 位小数；E/W、N/S 按符号）。 */
export function formatLonLat(lon: number, lat: number): string {
  if (!Number.isFinite(lon) || !Number.isFinite(lat)) {
    throw new RangeError(`formatLonLat: lon/lat must be finite — got ${lon}, ${lat}`);
  }
  const lonN = normalizeLon(lon);
  const latN = CesiumMath.clamp(lat, -90, 90);
  return (
    `${Math.abs(lonN).toFixed(4)}°${lonN < 0 ? 'W' : 'E'} ` +
    `${Math.abs(latN).toFixed(4)}°${latN < 0 ? 'S' : 'N'}`
  );
}

/** 高度：|米| ≥ 10000 用 `12.3 km`，否则 `456 m`（保留符号；|值| < 半单位不输出 "-0"）。 */
export function formatHeight(m: number): string {
  if (!Number.isFinite(m)) return '—';
  if (Math.abs(m) >= 10000) {
    const km = m / 1000;
    return `${Math.abs(km) < 0.05 ? 0 : km.toFixed(1)} km`;
  }
  return `${Math.abs(m) < 0.5 ? 0 : m.toFixed(0)} m`;
}

function fmtNumber(v: number): string {
  return Number.isInteger(v) ? String(v) : v.toFixed(2).replace(/\.?0+$/, '');
}

/** 16 方位名（索引 = round(度 / 22.5) % 16，0 = 北、顺时针）。 */
export const COMPASS16: readonly string[] = [
  'N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
  'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW',
];

/** 航向（度，0 = 北、顺时针）→ 16 方位缩写；恰好落在两方位正中时取顺时针侧（round half up）。 */
export function headingToCompass16(deg: number): string {
  if (!Number.isFinite(deg)) {
    throw new RangeError(`headingToCompass16: heading must be a finite number of degrees — got ${deg}`);
  }
  const idx = Math.round(normalizeHeadingDeg(deg) / 22.5) % 16;
  return COMPASS16[idx];
}

/** 比例尺刻度规格。 */
export interface ScaleBarSpec {
  /** 刻度代表的地面长度（米），恒为 1/2/5×10ⁿ。 */
  meters: number;
  unit: 'm' | 'km';
  /** 如 `500 m` / `2 km`。 */
  label: string;
  /** 细分刻度步长（米）：1 → /2、2 → /4、5 → /5。 */
  minorM: number;
}

/**
 * 在 ≤ `targetM` 的 1/2/5×10ⁿ 整数刻度里取最大者（刻度条不会超过目标宽度）。
 * ≥ 1000 m 用 km 标注。非正 / 非有限输入抛 RangeError。
 */
export function formatScaleBar(targetM: number): ScaleBarSpec {
  if (!Number.isFinite(targetM) || targetM <= 0) {
    throw new RangeError(`formatScaleBar: target must be a positive finite number of metres — got ${targetM}`);
  }
  const exp = Math.floor(Math.log10(targetM));
  const f = targetM / Math.pow(10, exp);
  const nice = f >= 5 ? 5 : f >= 2 ? 2 : 1;
  const meters = nice * Math.pow(10, exp);
  const unit: 'm' | 'km' = meters >= 1000 ? 'km' : 'm';
  const shown = unit === 'km' ? meters / 1000 : meters;
  return {
    meters,
    unit,
    label: `${fmtNumber(shown)} ${unit}`,
    minorM: nice === 1 ? meters / 2 : nice === 2 ? meters / 4 : meters / 5,
  };
}

/**
 * 相机正下方地面分辨率（米/像素）：`2·h·tan(fovy/2) / H`（与 `Camera.orbitSensitivity` 同式）。
 * `fovy` 是纵向视场角（`camera.frustum.fovy`，宽屏下不是 `frustum.fov`）；高度下限 1 m 防贴地归零。
 */
export function groundResolutionM(heightM: number, fovyRad: number, viewportHeightPx: number): number {
  if (!Number.isFinite(viewportHeightPx) || viewportHeightPx <= 0) {
    throw new RangeError(`groundResolutionM: viewport height must be a positive number of pixels — got ${viewportHeightPx}`);
  }
  if (!Number.isFinite(heightM)) {
    throw new RangeError(`groundResolutionM: height must be finite — got ${heightM}`);
  }
  const h = Math.max(heightM, 1);
  return (2 * h * Math.tan(fovyRad * 0.5)) / viewportHeightPx;
}

// ── 纯函数：相机位姿 ─────────────────────────────────────────────────────────

function dot(a: Vec3Like, b: Vec3Like): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function cross(a: Vec3Like, b: Vec3Like): Vec3Like {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

/** Rodrigues 旋转：v 绕单位轴 axis 转 angle（弧度）。 */
function rotateAxis(v: Vec3Like, axis: Vec3Like, angle: number): Vec3Like {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const d = dot(v, axis);
  const cr = cross(axis, v);
  return {
    x: v.x * c + cr.x * s + axis.x * d * (1 - c),
    y: v.y * c + cr.y * s + axis.y * d * (1 - c),
    z: v.z * c + cr.z * s + axis.z * d * (1 - c),
  };
}

/** 点的大地 ENU 单位基（东 / 北 / 大地法线）——与 `Camera.geodeticEastNorthUp` 同式。 */
export function geodeticEastNorthUp(p: Vec3Like): { east: Vec3Like; north: Vec3Like; up: Vec3Like } {
  const carto = Cartographic.fromCartesian(
    new Cartesian3(p.x * EARTH_RADIUS_M, p.y * EARTH_RADIUS_M, p.z * EARTH_RADIUS_M),
  );
  const sinLat = Math.sin(carto.latitude);
  const cosLat = Math.cos(carto.latitude);
  const sinLon = Math.sin(carto.longitude);
  const cosLon = Math.cos(carto.longitude);
  return {
    east: { x: -sinLon, y: cosLon, z: 0 },
    north: { x: -sinLat * cosLon, y: -sinLat * sinLon, z: cosLat },
    up: { x: cosLat * cosLon, y: cosLat * sinLon, z: sinLat },
  };
}

/** 归一化 ECEF → 经纬高（度 / 度 / 米）。 */
export function ecefToLonLatHeight(p: Vec3Like): LonLatHeight {
  const carto = Cartographic.fromCartesian(
    new Cartesian3(p.x * EARTH_RADIUS_M, p.y * EARTH_RADIUS_M, p.z * EARTH_RADIUS_M),
  );
  return {
    lon: CesiumMath.toDegrees(carto.longitude),
    lat: CesiumMath.toDegrees(carto.latitude),
    height: carto.height * EARTH_RADIUS_M,
  };
}

/**
 * 由相机向量反推 heading / pitch / roll（弧度）——`Camera._applyOrientation` 的精确逆：
 * - pitch = asin(dot(direction, up))，heading = atan2(东分量, 北分量)；
 * - 天顶 / 天底（方向 ≈ ±法线）时航向由「屏幕上方」给出（看天底时 up = 航向方向，看天顶时取反）；
 * - roll = 实际 right 相对无滚转 right（east 绕 up 转 −heading）绕 direction 的有符号角。
 */
export function orientationOf(cam: {
  position: Vec3Like;
  direction: Vec3Like;
  up: Vec3Like;
  right: Vec3Like;
}): OrientationRad {
  const { east, north, up } = geodeticEastNorthUp(cam.position);
  const d = cam.direction;
  const de = dot(d, east);
  const dn = dot(d, north);
  const du = dot(d, up);
  const pitch = Math.asin(CesiumMath.clamp(du, -1, 1));
  let heading: number;
  if (Math.hypot(de, dn) > 1e-9) {
    heading = Math.atan2(de, dn);
  } else {
    const sign = pitch < 0 ? 1 : -1;
    heading = Math.atan2(dot(cam.up, east) * sign, dot(cam.up, north) * sign);
  }
  const rightH = rotateAxis(east, up, -heading);
  const cr = cross(rightH, cam.right);
  const roll = Math.atan2(dot(cr, d), dot(rightH, cam.right));
  return { heading: CesiumMath.negativePiToPi(heading), pitch, roll };
}

/** 相机当前位姿（经纬高 + 三轴角；角度弧度）。 */
export function cameraPoseOf(cam: {
  position: Vec3Like;
  direction: Vec3Like;
  up: Vec3Like;
  right: Vec3Like;
}): GeodeticPose {
  const geo = ecefToLonLatHeight(cam.position);
  const o = orientationOf(cam);
  return { lon: geo.lon, lat: geo.lat, height: geo.height, heading: o.heading, pitch: o.pitch, roll: o.roll };
}

// ── 纯函数：鼠标 → 经纬度 ────────────────────────────────────────────────────

/** 画布 CSS 像素坐标（左上原点）→ NDC（x 右正、y 上正，[−1, 1]）。 */
export function mouseToNdc(cssX: number, cssY: number, cssW: number, cssH: number): { x: number; y: number } {
  if (!(cssW > 0) || !(cssH > 0)) {
    throw new RangeError(`mouseToNdc: canvas size must be positive — got ${cssW}×${cssH}`);
  }
  return { x: (cssX / cssW) * 2 - 1, y: 1 - (cssY / cssH) * 2 };
}

/** 画布 CSS 像素坐标 → 地表经纬高（射线未命中地球返回 null）。 */
export function mouseToLonLat(
  camera: PickGlobeLike,
  cssX: number,
  cssY: number,
  cssW: number,
  cssH: number,
): LonLatHeight | null {
  const ndc = mouseToNdc(cssX, cssY, cssW, cssH);
  const hit = camera.pickGlobe(ndc.x, ndc.y);
  return hit ? ecefToLonLatHeight(hit) : null;
}

// ── 纯函数：导览路径插值 ─────────────────────────────────────────────────────

/**
 * 按 `t`（秒）在关键帧序列上线性插值：经度跨 180° 经线取短弧、航向取最短角差、
 * 纬度 / 高度 / 俯仰 / 滚转直接线性。`t` 早于首帧或晚于末帧分别钳到端点；空序列返回 null。
 * 序列须按 `t` 单调不减（录制顺序）。
 */
export function interpolateCameraPath(poses: readonly CameraPose[], t: number): CameraPose | null {
  if (poses.length === 0) return null;
  if (!Number.isFinite(t)) {
    throw new RangeError(`interpolateCameraPath: t must be a finite number of seconds — got ${t}`);
  }
  const first = poses[0];
  const last = poses[poses.length - 1];
  const tc = Math.min(Math.max(t, first.t), last.t);
  if (tc <= first.t) return { ...first, t: tc };
  if (tc >= last.t) return { ...last, t: tc };
  let lo = 0;
  let hi = poses.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (poses[mid].t <= tc) lo = mid;
    else hi = mid;
  }
  const a = poses[lo];
  const b = poses[hi];
  const span = b.t - a.t;
  const s = span > 0 ? (tc - a.t) / span : 1;
  return {
    t: tc,
    lon: normalizeLon(a.lon + wrapDeltaDeg(b.lon - a.lon) * s),
    lat: CesiumMath.lerp(a.lat, b.lat, s),
    height: CesiumMath.lerp(a.height, b.height, s),
    heading: CesiumMath.negativePiToPi(a.heading + CesiumMath.negativePiToPi(b.heading - a.heading) * s),
    pitch: CesiumMath.lerp(a.pitch, b.pitch, s),
    roll: CesiumMath.lerp(a.roll, b.roll, s),
  };
}

const TOUR_JSON_VERSION = 1;

/** 导览序列 → JSON 字符串（`{ version, poses }`）。 */
export function serializeTour(poses: readonly CameraPose[]): string {
  return JSON.stringify({ version: TOUR_JSON_VERSION, poses });
}

/** JSON → 导览序列：校验每个关键帧 7 个数值字段有限且 `t` 单调不减，否则抛 Error。 */
export function parseTour(json: string): CameraPose[] {
  let raw: unknown;
  try {
    raw = JSON.parse(json);
  } catch (error) {
    throw new Error(`parseTour: invalid JSON — ${(error as Error).message}`);
  }
  const root = raw as { poses?: unknown } | null;
  if (!root || typeof root !== 'object' || !Array.isArray(root.poses)) {
    throw new Error('parseTour: expected { version, poses: CameraPose[] }');
  }
  const out: CameraPose[] = [];
  const keys = ['t', 'lon', 'lat', 'height', 'heading', 'pitch', 'roll'] as const;
  for (const item of root.poses as unknown[]) {
    const p = item as Record<string, unknown>;
    if (!p || typeof p !== 'object') throw new Error('parseTour: pose is not an object');
    for (const k of keys) {
      if (typeof p[k] !== 'number' || !Number.isFinite(p[k])) {
        throw new Error(`parseTour: pose field "${k}" must be a finite number`);
      }
    }
    const pose = p as unknown as CameraPose;
    const prev = out[out.length - 1];
    if (prev && pose.t < prev.t) throw new Error('parseTour: pose times must be non-decreasing');
    out.push({ t: pose.t, lon: pose.lon, lat: pose.lat, height: pose.height, heading: pose.heading, pitch: pose.pitch, roll: pose.roll });
  }
  return out;
}

// ── 纯函数：鹰眼地图投影 ─────────────────────────────────────────────────────

/** 鹰眼刻度网格候选间距（度）。 */
const GRID_STEPS_DEG: readonly number[] = [0.25, 0.5, 1, 2, 5, 10, 15, 30, 45, 90];

/** 取 ≥ `minDeg` 的最小候选间距；都不到则 90°。 */
export function niceGridStepDeg(minDeg: number): number {
  const m = Number.isFinite(minDeg) ? Math.max(minDeg, 0) : 0;
  for (const step of GRID_STEPS_DEG) {
    if (step >= m) return step;
  }
  return 90;
}

/** 局部 ENU 单位基（x 东 / y 北 / z 法线）。 */
export interface EnuFrame {
  east: Vec3Like;
  north: Vec3Like;
  up: Vec3Like;
}

/**
 * 正射投影（球面简化地球）：经纬点 → 以 `frame` 原点为中心的单位球坐标，
 * x 东、y 北、z 朝观测者；`visible = z > 0`（在地平线这一侧）。屏幕坐标 = 中心 + (x, −y)·scale。
 */
export function orthoProject(p: LonLat, frame: EnuFrame): { x: number; y: number; z: number; visible: boolean } {
  const lon = CesiumMath.toRadians(p.lon);
  const lat = CesiumMath.toRadians(p.lat);
  const cosLat = Math.cos(lat);
  const u: Vec3Like = { x: cosLat * Math.cos(lon), y: cosLat * Math.sin(lon), z: Math.sin(lat) };
  const x = dot(u, frame.east);
  const y = dot(u, frame.north);
  const z = dot(u, frame.up);
  return { x, y, z, visible: z > 0 };
}

/**
 * 当前视域落在地表的多边形顶点（经纬度）：沿屏幕 NDC 外框（±0.98）每条边 `perEdge` 段采样，
 * `camera.pickGlobe` 命中的点按顺序返回（未命中 = 天空，跳过）。共 4·perEdge 个采样。
 */
export function viewFootprint(camera: PickGlobeLike, perEdge = 6): LonLat[] {
  const pts: LonLat[] = [];
  const n = Math.max(1, Math.floor(perEdge));
  const push = (ndcX: number, ndcY: number): void => {
    const hit = camera.pickGlobe(ndcX, ndcY);
    if (hit) pts.push(ecefToLonLatHeight(hit));
  };
  for (let i = 0; i <= n; i++) push(-0.98 + (1.96 * i) / n, 0.98);
  for (let i = 1; i <= n; i++) push(0.98, 0.98 - (1.96 * i) / n);
  for (let i = 1; i <= n; i++) push(0.98 - (1.96 * i) / n, -0.98);
  for (let i = 1; i < n; i++) push(-0.98, -0.98 + (1.96 * i) / n);
  return pts;
}

/**
 * GeoJSON（FeatureCollection / Feature / Polygon / MultiPolygon）→ 经纬度环数组
 * （外环 + 内环都返回；坐标非有限数的顶点跳过；不足 2 点的环丢弃）。
 */
export function extractGeoJsonRings(geojson: unknown): LonLat[][] {
  const rings: LonLat[][] = [];

  const pushPosition = (pos: unknown, ring: LonLat[]): void => {
    if (!Array.isArray(pos) || pos.length < 2) return;
    const lon = pos[0];
    const lat = pos[1];
    if (typeof lon === 'number' && typeof lat === 'number' && Number.isFinite(lon) && Number.isFinite(lat)) {
      ring.push({ lon, lat });
    }
  };

  const visitPolygon = (poly: unknown): void => {
    if (!Array.isArray(poly)) return;
    for (const ringCoords of poly) {
      if (!Array.isArray(ringCoords)) continue;
      const ring: LonLat[] = [];
      for (const pos of ringCoords) pushPosition(pos, ring);
      if (ring.length >= 2) rings.push(ring);
    }
  };

  const visitGeometry = (geom: unknown): void => {
    if (!geom || typeof geom !== 'object') return;
    const g = geom as { type?: unknown; coordinates?: unknown };
    if (g.type === 'Polygon') visitPolygon(g.coordinates);
    else if (g.type === 'MultiPolygon' && Array.isArray(g.coordinates)) {
      for (const poly of g.coordinates) visitPolygon(poly);
    }
  };

  const visitFeatureLike = (f: unknown): void => {
    if (!f || typeof f !== 'object') return;
    const o = f as { type?: unknown; geometry?: unknown };
    if (o.type === 'Feature') visitGeometry(o.geometry);
    else visitGeometry(o);
  };

  if (geojson && typeof geojson === 'object') {
    const g = geojson as { type?: unknown; features?: unknown };
    if (g.type === 'FeatureCollection' && Array.isArray(g.features)) {
      for (const f of g.features) visitFeatureLike(f);
    } else {
      visitFeatureLike(geojson);
    }
  }
  return rings;
}

// ── 1. 圆形罗盘 ──────────────────────────────────────────────────────────────

const COMPASS_LABELS: ReadonlyArray<{ text: string; css: string }> = [
  { text: 'N', css: 'top:3px;left:50%;transform:translateX(-50%);color:#8ee6ff;font-weight:700;' },
  { text: 'E', css: 'right:5px;top:50%;transform:translateY(-50%);' },
  { text: 'S', css: 'bottom:3px;left:50%;transform:translateX(-50%);' },
  { text: 'W', css: 'left:5px;top:50%;transform:translateY(-50%);' },
];

/** 圆形罗盘：指针指向地理北（随航向反向旋转），点击回正北。 */
export class CompassWidget {
  private _el: HTMLElement | null = null;
  private _needle: HTMLElement | null = null;
  private _label: HTMLElement | null = null;
  private _headingDeg = 0;
  /** 点击罗盘回调；`bind(camera)` 之后缺省 = 航向归零（保持位置与俯仰）。 */
  onReset?: () => void;

  get element(): HTMLElement | null { return this._el; }
  get headingDeg(): number { return this._headingDeg; }

  /** 绑定相机：提供缺省的「回正北」实现（已设置的 onReset 不覆盖）。 */
  bind(camera: CameraLike): void {
    if (this.onReset === undefined) {
      this.onReset = () => {
        if (!camera.setView) return;
        const p = cameraPoseOf(camera);
        camera.setView({
          destination: Cartesian3.fromDegrees(p.lon, p.lat, p.height),
          orientation: { heading: 0, pitch: p.pitch, roll: 0 },
        });
      };
    }
  }

  mount(container: HTMLElement): HTMLElement {
    const root = createElement(
      'div',
      'cg-widget-compass',
      'position:absolute;top:64px;right:16px;width:84px;height:84px;border-radius:50%;' +
        'background:radial-gradient(circle at 50% 38%,rgba(48,84,140,.9),rgba(10,18,30,.94) 70%);' +
        'border:1px solid rgba(120,180,255,.4);box-shadow:0 2px 12px rgba(0,0,0,.55);cursor:pointer;user-select:none;z-index:9000;',
    );
    root.title = '点击：视角回正北';
    root.onclick = () => this.onReset?.();

    for (const l of COMPASS_LABELS) {
      root.appendChild(
        createElement('span', 'cg-widget-compass-tick', `position:absolute;font:11px/1 system-ui,sans-serif;color:#cfe3ff;${l.css}`, l.text),
      );
    }

    const needle = createElement(
      'div',
      'cg-widget-compass-needle',
      'position:absolute;left:50%;top:50%;width:12px;height:60px;margin:-30px 0 0 -6px;transform-origin:50% 50%;will-change:transform;',
    );
    needle.appendChild(
      createElement(
        'div',
        'cg-widget-compass-needle-north',
        'position:absolute;left:1px;top:1px;width:0;height:0;border-left:5px solid transparent;border-right:5px solid transparent;border-bottom:28px solid #ff5a5a;',
      ),
    );
    needle.appendChild(
      createElement(
        'div',
        'cg-widget-compass-needle-south',
        'position:absolute;left:1px;bottom:1px;width:0;height:0;border-left:5px solid transparent;border-right:5px solid transparent;border-top:28px solid rgba(207,227,255,.75);',
      ),
    );
    needle.appendChild(
      createElement('div', 'cg-widget-compass-pivot', 'position:absolute;left:50%;top:50%;width:8px;height:8px;margin:-4px 0 0 -4px;border-radius:50%;background:#d8e8ff;border:1px solid #4a6a94;'),
    );
    root.appendChild(needle);

    const label = createElement(
      'div',
      'cg-widget-compass-label',
      `position:absolute;top:88px;left:50%;transform:translateX(-50%);white-space:nowrap;font:11px/1.3 system-ui,sans-serif;color:#d8e8ff;${CSS_TEXT_SHADOW}`,
      '000° N',
    );
    root.appendChild(label);

    container.appendChild(root);
    this._el = root;
    this._needle = needle;
    this._label = label;
    this.update(0);
    return root;
  }

  /** `headingRad`：相机航向（弧度，0 = 北、顺时针为正）。 */
  update(headingRad: number): void {
    this._headingDeg = normalizeHeadingDeg(CesiumMath.toDegrees(headingRad));
    if (this._needle) this._needle.style.transform = `rotate(${(-this._headingDeg).toFixed(2)}deg)`;
    if (this._label) {
      this._label.textContent = `${this._headingDeg.toFixed(0).padStart(3, '0')}° ${headingToCompass16(this._headingDeg)}`;
    }
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
    this._needle = null;
    this._label = null;
  }
}

// ── 2. 顶部刻度条罗盘 ────────────────────────────────────────────────────────

const BAR_SPAN_DEG = 140;
const BAR_CSS_W = 360;
const BAR_CSS_H = 40;
/** 刻度条左缘下限（CSS 像素）：让出示例页左上 `.cg-panel`（左 12 + 最宽 460 + 内边距 28 + 边框 2）。 */
export const BAR_MIN_LEFT_PX = 504;

/** 顶部滚动刻度条罗盘：每 5° 一刻度、30° 一标注、中央读数。 */
export class CompassBarWidget {
  private _el: HTMLElement | null = null;
  private _canvas: HTMLCanvasElement | null = null;
  private _ctx: CanvasRenderingContext2D | null = null;
  private _readout: HTMLElement | null = null;
  private _headingDeg = 0;
  private _cssW = BAR_CSS_W;
  private _cssH = BAR_CSS_H;
  private _dpr = 1;

  get element(): HTMLElement | null { return this._el; }
  get headingDeg(): number { return this._headingDeg; }

  mount(container: HTMLElement): HTMLElement {
    // 左缘不小于示例页左上 .cg-panel 的右缘（左 12 + 最宽 460 内容 + 28 内边距 + 2 边框 ≈ 502）：
    // 视口 ≥ ~1370 px 时仍水平居中；更窄时整体右移，不压到面板上
    const root = createElement(
      'div',
      'cg-widget-compass-bar',
      `position:absolute;top:12px;left:max(50%, ${BAR_MIN_LEFT_PX}px);transform:translateX(-50%);width:${BAR_CSS_W}px;height:${BAR_CSS_H}px;overflow:hidden;z-index:9000;${CSS_PANEL}`,
    );
    const canvas = createElement(
      'canvas',
      'cg-widget-compass-bar-canvas',
      `display:block;width:${BAR_CSS_W}px;height:${BAR_CSS_H}px;`,
    ) as HTMLCanvasElement;
    root.appendChild(canvas);
    root.appendChild(
      createElement(
        'div',
        'cg-widget-compass-bar-marker',
        'position:absolute;left:50%;top:0;width:0;height:0;margin-left:-6px;border-left:6px solid transparent;border-right:6px solid transparent;border-top:8px solid #8ee6ff;',
      ),
    );
    const readout = createElement(
      'div',
      'cg-widget-compass-bar-readout',
      'position:absolute;left:50%;bottom:1px;transform:translateX(-50%);padding:0 8px;border-radius:3px;background:rgba(8,16,28,.75);font:bold 11px/16px system-ui,sans-serif;color:#fff;white-space:nowrap;',
      '000° N',
    );
    root.appendChild(readout);

    container.appendChild(root);
    this._el = root;
    this._canvas = canvas;
    this._readout = readout;
    this._ctx = canvas.getContext('2d');
    this.update(0);
    return root;
  }

  /** 画布 2D 上下文是否可用（Node 桩为 false，此时 update 只记录航向）。 */
  get isDrawable(): boolean { return this._ctx !== null; }

  private _ensureSize(): void {
    const canvas = this._canvas;
    if (!canvas) return;
    const cssW = canvas.clientWidth || BAR_CSS_W;
    const cssH = canvas.clientHeight || BAR_CSS_H;
    const dpr = devicePixelRatio();
    const w = Math.max(1, Math.round(cssW * dpr));
    const h = Math.max(1, Math.round(cssH * dpr));
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    this._cssW = cssW;
    this._cssH = cssH;
    this._dpr = dpr;
  }

  private _draw(): void {
    const ctx = this._ctx;
    if (!ctx) return;
    this._ensureSize();
    const W = this._cssW;
    const H = this._cssH;
    ctx.setTransform(this._dpr, 0, 0, this._dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const heading = this._headingDeg;
    const pxPerDeg = W / BAR_SPAN_DEG;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.lineWidth = 1;
    const start = Math.ceil((heading - BAR_SPAN_DEG / 2) / 5) * 5;
    for (let d = start; d <= heading + BAR_SPAN_DEG / 2; d += 5) {
      const x = W / 2 + (d - heading) * pxPerDeg;
      const norm = normalizeHeadingDeg(d);
      const cardinal = norm % 90 === 0;
      const major = norm % 15 === 0;
      ctx.strokeStyle = major ? '#cfe6ff' : 'rgba(207,230,255,.5)';
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, cardinal ? 12 : major ? 9 : 6);
      ctx.stroke();
      if (norm % 30 === 0) {
        const idx = norm / 90;
        const label = idx === 0 || idx === 1 || idx === 2 || idx === 3 ? COMPASS16[idx * 4] : String(norm);
        ctx.fillStyle = cardinal ? '#8ee6ff' : '#d8e8ff';
        ctx.font = cardinal ? 'bold 11px system-ui,sans-serif' : '10px system-ui,sans-serif';
        ctx.fillText(label, x, 13);
      }
    }
    // 上下渐隐，读数区可读
    const fade = ctx.createLinearGradient(0, H - 18, 0, H);
    fade.addColorStop(0, 'rgba(10,18,30,0)');
    fade.addColorStop(1, 'rgba(10,18,30,.85)');
    ctx.fillStyle = fade;
    ctx.fillRect(0, H - 18, W, 18);
  }

  /** `headingRad`：相机航向（弧度）。 */
  update(headingRad: number): void {
    this._headingDeg = normalizeHeadingDeg(CesiumMath.toDegrees(headingRad));
    if (this._readout) {
      this._readout.textContent = `${this._headingDeg.toFixed(0).padStart(3, '0')}° ${headingToCompass16(this._headingDeg)}`;
    }
    this._draw();
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
    this._canvas = null;
    this._ctx = null;
    this._readout = null;
  }
}

// ── 3. 比例尺 ────────────────────────────────────────────────────────────────

/** 比例尺目标像素宽度：刻度条实际宽度落在 [TARGET×0.4, TARGET] px。 */
export const SCALE_BAR_TARGET_PX = 110;

/** 比例尺：输入地面分辨率（米/像素），自动选整数刻度。 */
export class ScaleBarWidget {
  private _el: HTMLElement | null = null;
  private _bar: HTMLElement | null = null;
  private _label: HTMLElement | null = null;
  private _spec: ScaleBarSpec | null = null;
  private _px = 0;
  private _resolution = Number.NaN;

  get element(): HTMLElement | null { return this._el; }
  get spec(): ScaleBarSpec | null { return this._spec; }
  get barPx(): number { return this._px; }
  get resolution(): number { return this._resolution; }

  mount(container: HTMLElement): HTMLElement {
    const root = createElement(
      'div',
      'cg-widget-scale-bar',
      'position:absolute;bottom:40px;left:12px;padding:6px 10px;z-index:9000;user-select:none;pointer-events:none;',
    );
    const label = createElement(
      'div',
      'cg-widget-scale-bar-label',
      `margin-bottom:3px;font:12px/1.2 system-ui,sans-serif;color:#fff;${CSS_TEXT_SHADOW}`,
      '—',
    );
    const bar = createElement(
      'div',
      'cg-widget-scale-bar-bar',
      'height:5px;width:0;border:1px solid #fff;border-radius:1px;background:linear-gradient(90deg,#fff 0 50%,#101820 50% 100%);box-shadow:0 0 3px rgba(0,0,0,.8);',
    );
    root.append(label, bar);
    container.appendChild(root);
    this._el = root;
    this._bar = bar;
    this._label = label;
    return root;
  }

  /** `resolutionM`：地面分辨率（米/像素，见 {@link groundResolutionM}）；非有限数时隐藏刻度。 */
  update(resolutionM: number): void {
    this._resolution = resolutionM;
    if (!this._bar || !this._label) return;
    if (!Number.isFinite(resolutionM) || resolutionM <= 0) {
      this._spec = null;
      this._px = 0;
      this._bar.style.display = 'none';
      this._label.textContent = '—';
      return;
    }
    const spec = formatScaleBar(resolutionM * SCALE_BAR_TARGET_PX);
    this._spec = spec;
    this._px = spec.meters / resolutionM;
    this._bar.style.display = 'block';
    this._bar.style.width = `${this._px.toFixed(1)}px`;
    this._label.textContent = spec.label;
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
    this._bar = null;
    this._label = null;
  }
}

// ── 4. 底部信息栏 ────────────────────────────────────────────────────────────

export interface LocationBarState {
  cameraHeightM: number | null;
  pitchRad?: number | null;
  fps?: number | null;
}

/** 底部信息栏：鼠标经纬高（canvas mousemove + pickGlobe）+ 相机高度 / 俯仰 + 帧率。 */
export class LocationBarWidget {
  private _el: HTMLElement | null = null;
  private _mouseSeg: HTMLElement | null = null;
  private _camSeg: HTMLElement | null = null;
  private _fpsSeg: HTMLElement | null = null;
  private _mouse: LonLatHeight | null = null;
  private _state: LocationBarState = { cameraHeightM: null };

  get element(): HTMLElement | null { return this._el; }
  get mouse(): LonLatHeight | null { return this._mouse; }

  mount(container: HTMLElement): HTMLElement {
    const root = createElement(
      'div',
      'cg-widget-location-bar',
      'position:absolute;left:0;right:300px;bottom:0;height:26px;display:flex;align-items:center;gap:16px;padding:0 12px;' +
        'background:rgba(8,16,28,.82);border-top:1px solid rgba(120,180,255,.25);color:#cfe3ff;font:12px/1 system-ui,sans-serif;white-space:nowrap;overflow:hidden;z-index:8900;pointer-events:none;',
    );
    const mouseSeg = createElement('span', 'cg-widget-location-bar-mouse', 'flex:0 1 auto;overflow:hidden;text-overflow:ellipsis;', '鼠标 —');
    const camSeg = createElement('span', 'cg-widget-location-bar-camera', 'flex:0 1 auto;overflow:hidden;text-overflow:ellipsis;', '相机高度 —');
    const fpsSeg = createElement('span', 'cg-widget-location-bar-fps', 'flex:0 0 auto;margin-left:auto;color:#9fd0ff;', '— FPS');
    root.append(mouseSeg, camSeg, fpsSeg);
    container.appendChild(root);
    this._el = root;
    this._mouseSeg = mouseSeg;
    this._camSeg = camSeg;
    this._fpsSeg = fpsSeg;
    return root;
  }

  /** 监听画布 mousemove / mouseleave：鼠标处经纬高（`camera.pickGlobe`，未命中 = null）。 */
  bind(canvas: HTMLCanvasElement, camera: PickGlobeLike): void {
    canvas.onmousemove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      const w = rect.width || canvas.clientWidth;
      const h = rect.height || canvas.clientHeight;
      this._mouse = mouseToLonLat(camera, e.clientX - rect.left, e.clientY - rect.top, w, h);
    };
    canvas.onmouseleave = () => {
      this._mouse = null;
    };
  }

  /** 直接设置鼠标处经纬高（测试 / 页面自绘拾取用）；null = 鼠标不在画布上。 */
  setMouse(p: LonLatHeight | null): void {
    this._mouse = p;
  }

  update(state: LocationBarState): void {
    this._state = state;
    if (this._mouseSeg) {
      const m = this._mouse;
      this._mouseSeg.textContent = m
        ? `鼠标 ${formatLonLat(m.lon, m.lat)} 高程 ${formatHeight(m.height)}`
        : '鼠标 —';
    }
    if (this._camSeg) {
      const h = state.cameraHeightM;
      const pitch = state.pitchRad;
      const pitchText = pitch !== undefined && pitch !== null && Number.isFinite(pitch)
        ? ` · 俯仰 ${CesiumMath.toDegrees(pitch).toFixed(0)}°`
        : '';
      this._camSeg.textContent = `相机高度 ${h !== null && Number.isFinite(h) ? formatHeight(h) : '—'}${pitchText}`;
    }
    if (this._fpsSeg) {
      const fps = state.fps;
      this._fpsSeg.textContent = `${fps !== undefined && fps !== null && Number.isFinite(fps) ? Math.round(fps) : '—'} FPS`;
    }
  }

  get state(): LocationBarState { return this._state; }

  destroy(): void {
    this._el?.remove();
    this._el = null;
    this._mouseSeg = null;
    this._camSeg = null;
    this._fpsSeg = null;
  }
}

// ── 5. 缩放控制器 ────────────────────────────────────────────────────────────

/** 右侧 +/−/主页：缺省 + = 距离 ×0.5、− = ×2（`camera.zoom(±ln2)`，引擎滚轮同款带贴地钳制）。 */
export class ZoomControllerWidget {
  private _el: HTMLElement | null = null;
  onZoom?: (direction: 1 | -1) => void;
  onHome?: () => void;

  get element(): HTMLElement | null { return this._el; }

  mount(container: HTMLElement): HTMLElement {
    const root = createElement(
      'div',
      'cg-widget-zoom',
      'position:absolute;right:16px;top:50%;transform:translateY(-50%);display:flex;flex-direction:column;gap:4px;z-index:9000;',
    );
    const make = (text: string, cls: string, title: string, onClick: () => void): HTMLButtonElement => {
      const btn = createElement(
        'button',
        cls,
        'width:30px;height:30px;padding:0;border-radius:6px;border:1px solid rgba(120,180,255,.35);' +
          'background:rgba(30,65,110,.6);color:#dff0ff;cursor:pointer;font:700 16px/1 system-ui,sans-serif;box-shadow:0 2px 8px rgba(0,0,0,.4);',
        text,
      ) as HTMLButtonElement;
      btn.type = 'button';
      btn.title = title;
      btn.onclick = onClick;
      root.appendChild(btn);
      return btn;
    };
    make('+', 'cg-widget-zoom-in', '放大', () => this.onZoom?.(1));
    make('−', 'cg-widget-zoom-out', '缩小', () => this.onZoom?.(-1));
    make('⌂', 'cg-widget-zoom-home', '回到初始视角', () => this.onHome?.());
    container.appendChild(root);
    this._el = root;
    return root;
  }

  /**
   * 绑定相机：+ / − 走 `camera.zoom(∓ln2)`；主页飞回 `home`（缺省 = 绑定时的位姿，1.2 s 飞行）。
   */
  bind(camera: CameraLike, home?: GeodeticPose): void {
    const homePose = home ?? cameraPoseOf(camera);
    this.onZoom = (direction) => {
      camera.zoom?.(-direction * Math.LN2);
    };
    this.onHome = () => {
      const options = {
        destination: Cartesian3.fromDegrees(homePose.lon, homePose.lat, homePose.height),
        orientation: { heading: homePose.heading, pitch: homePose.pitch, roll: homePose.roll },
      };
      if (camera.flyTo) camera.flyTo({ ...options, duration: 1.2 });
      else camera.setView?.(options);
    };
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
  }
}

// ── 6. 加载遮罩 ──────────────────────────────────────────────────────────────

const SPIN_KEYFRAMES_ID = 'cg-widgets-ext-keyframes';

/** 一次性注入旋转动画 keyframes（浏览器有 document.head 时；Node 桩跳过）。 */
function injectKeyframesOnce(): void {
  const head = document.head;
  if (!head || document.getElementById(SPIN_KEYFRAMES_ID)) return;
  const style = createElement('style', '', '', '@keyframes cg-ext-spin{to{transform:rotate(360deg)}}');
  style.id = SPIN_KEYFRAMES_ID;
  head.appendChild(style);
}

/** 全屏加载遮罩：`show(msg, progress?)` / `hide()`；progress 省略时不定长（转圈）。 */
export class LoadingMaskWidget {
  private _el: HTMLElement | null = null;
  private _msgEl: HTMLElement | null = null;
  private _track: HTMLElement | null = null;
  private _fill: HTMLElement | null = null;
  private _visible = false;
  private _message = '';
  private _progress: number | null = null;

  get element(): HTMLElement | null { return this._el; }
  get visible(): boolean { return this._visible; }
  get message(): string { return this._message; }
  get progress(): number | null { return this._progress; }

  mount(container: HTMLElement): HTMLElement {
    injectKeyframesOnce();
    const root = createElement(
      'div',
      'cg-widget-loading-mask',
      'position:fixed;inset:0;display:none;align-items:center;justify-content:center;background:rgba(3,8,16,.72);z-index:9700;',
    );
    const box = createElement(
      'div',
      'cg-widget-loading-box',
      `${CSS_PANEL}min-width:260px;padding:18px 24px;text-align:center;display:flex;flex-direction:column;align-items:center;gap:10px;box-shadow:0 8px 32px rgba(0,0,0,.6);`,
    );
    const spinner = createElement(
      'div',
      'cg-widget-loading-spinner',
      'width:28px;height:28px;border-radius:50%;border:3px solid rgba(120,180,255,.25);border-top-color:#8ee6ff;animation:cg-ext-spin .9s linear infinite;',
    );
    const msg = createElement('div', 'cg-widget-loading-msg', 'font-size:13px;color:#e6f4ff;', '加载中…');
    const track = createElement(
      'div',
      'cg-widget-loading-track',
      'width:220px;height:4px;border-radius:2px;background:rgba(120,180,255,.18);overflow:hidden;',
    );
    const fill = createElement('div', 'cg-widget-loading-fill', 'width:100%;height:100%;background:#8ee6ff;border-radius:2px;opacity:.35;');
    track.appendChild(fill);
    box.append(spinner, msg, track);
    root.appendChild(box);
    container.appendChild(root);
    this._el = root;
    this._msgEl = msg;
    this._track = track;
    this._fill = fill;
    return root;
  }

  show(message = '加载中…', progress?: number | null): void {
    this._visible = true;
    this._message = message;
    this._applyProgress(progress ?? null);
    if (this._el) this._el.style.display = 'flex';
    if (this._msgEl) this._msgEl.textContent = message;
  }

  hide(): void {
    this._visible = false;
    if (this._el) this._el.style.display = 'none';
  }

  /** 更新进度（0..1；null = 不定长）。未 show 时不改变可见性。 */
  setProgress(progress: number | null): void {
    this._applyProgress(progress);
  }

  private _applyProgress(progress: number | null): void {
    this._progress = progress;
    if (this._fill) {
      if (progress === null || !Number.isFinite(progress)) {
        this._fill.style.width = '100%';
        this._fill.style.opacity = '.35';
      } else {
        this._fill.style.width = `${(CesiumMath.clamp(progress, 0, 1) * 100).toFixed(1)}%`;
        this._fill.style.opacity = '1';
      }
    }
    if (this._track) this._track.style.display = 'block';
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
    this._msgEl = null;
    this._track = null;
    this._fill = null;
    this._visible = false;
  }
}

// ── 7. 浮动提示 ──────────────────────────────────────────────────────────────

/** 跟随鼠标的浮动提示：`bind(el, text)` 后鼠标悬停显示、移动跟随、离开隐藏；返回解绑函数。 */
export class TooltipWidget {
  private _el: HTMLElement | null = null;
  private _visible = false;
  private _text = '';
  private readonly _viewport: () => { width: number; height: number };
  /** 提示框相对鼠标的偏移（CSS 像素）。 */
  offsetX = 14;
  offsetY = 18;

  constructor(options: { viewport?: () => { width: number; height: number } } = {}) {
    this._viewport = options.viewport ?? (() => {
      const w = typeof window !== 'undefined' ? window.innerWidth : 1280;
      const h = typeof window !== 'undefined' ? window.innerHeight : 720;
      return { width: w || 1280, height: h || 720 };
    });
  }

  get element(): HTMLElement | null { return this._el; }
  get visible(): boolean { return this._visible; }
  get text(): string { return this._text; }

  mount(container: HTMLElement): HTMLElement {
    const el = createElement(
      'div',
      'cg-widget-tooltip',
      'position:fixed;left:0;top:0;display:none;pointer-events:none;z-index:9500;padding:4px 8px;background:rgba(8,16,28,.94);' +
        'border:1px solid rgba(92,207,255,.55);border-radius:4px;color:#e6f4ff;font:12px/1.4 system-ui,sans-serif;white-space:nowrap;box-shadow:0 2px 8px rgba(0,0,0,.5);',
    );
    container.appendChild(el);
    this._el = el;
    return el;
  }

  /** 绑定元素；`text` 可为静态字符串或每次悬停时求值的函数。返回解绑函数。 */
  bind(el: HTMLElement, text: string | (() => string)): () => void {
    const resolve = (): string => (typeof text === 'function' ? text() : text);
    el.onmouseenter = () => this.show(resolve());
    el.onmousemove = (e: MouseEvent) => this.moveTo(e.clientX, e.clientY);
    el.onmouseleave = () => this.hide();
    return () => {
      el.onmouseenter = null;
      el.onmousemove = null;
      el.onmouseleave = null;
      if (this._visible) this.hide();
    };
  }

  show(text: string, clientX?: number, clientY?: number): void {
    this._text = text;
    this._visible = true;
    if (this._el) {
      this._el.textContent = text;
      this._el.style.display = 'block';
    }
    if (clientX !== undefined && clientY !== undefined) this.moveTo(clientX, clientY);
  }

  hide(): void {
    this._visible = false;
    if (this._el) this._el.style.display = 'none';
  }

  /** 定位到鼠标右下，按视口尺寸防溢出。 */
  moveTo(clientX: number, clientY: number): void {
    if (!this._el) return;
    const vp = this._viewport();
    const w = this._el.offsetWidth || 160;
    const h = this._el.offsetHeight || 22;
    const left = CesiumMath.clamp(clientX + this.offsetX, 4, Math.max(4, vp.width - w - 4));
    const top = CesiumMath.clamp(clientY + this.offsetY, 4, Math.max(4, vp.height - h - 4));
    this._el.style.left = `${left}px`;
    this._el.style.top = `${top}px`;
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
    this._visible = false;
  }
}

// ── 8. 卷帘分割线 ────────────────────────────────────────────────────────────

/**
 * 卷帘对比——引擎 `ImageryLayer` 没有 `rectangle` / `splitDirection`，无法在单画布内按经纬矩形裁剪
 * 某一影像层。本控件采用「双画布」页面级实现：主画布显示影像 A；第二张同尺寸画布（第二个 Viewer，
 * 影像 B）叠在主画布上，用 CSS `clip-path: inset(0 0 0 X%)` 只保留分割线右侧；两相机逐帧同步
 * （{@link LayerSwipeWidget.applyClip}）。本控件只负责分割线 / 拖动 / 开关与回调。
 */
export class LayerSwipeWidget {
  private _el: HTMLElement | null = null;
  private _line: HTMLElement | null = null;
  private _handle: HTMLElement | null = null;
  private _chipLeft: HTMLElement | null = null;
  private _chipRight: HTMLElement | null = null;
  private _ratio = 0.5;
  private _enabled = false;
  private _dragging = false;
  /** 分割线位置变化（0..1，容器宽度占比）。 */
  onRatioChange?: (ratio: number) => void;
  onToggle?: (enabled: boolean) => void;

  get element(): HTMLElement | null { return this._el; }
  get enabled(): boolean { return this._enabled; }
  get ratio(): number { return this._ratio; }
  get dragging(): boolean { return this._dragging; }

  /**
   * 对叠加元素应用裁剪：保留分割线右侧（`ratio` 为容器宽度占比）；`null` = 不裁剪。
   * 纯 CSS 字符串操作，供页面直接用于第二画布。
   */
  static applyClip(el: HTMLElement, ratio: number | null): void {
    el.style.clipPath = ratio === null ? 'none' : `inset(0 0 0 ${(ratio * 100).toFixed(3)}%)`;
  }

  /** 分割线位置的 CSS `left` 值（百分比字符串）。 */
  static ratioToCssLeft(ratio: number): string {
    return `${(CesiumMath.clamp(ratio, 0, 1) * 100).toFixed(3)}%`;
  }

  mount(container: HTMLElement): HTMLElement {
    const root = createElement(
      'div',
      'cg-widget-swipe',
      'position:absolute;inset:0;pointer-events:none;z-index:9400;display:none;',
    );
    const line = createElement(
      'div',
      'cg-widget-swipe-line',
      'position:absolute;top:0;bottom:0;width:14px;margin-left:-7px;background:transparent;pointer-events:auto;cursor:ew-resize;' +
        'border-left:2px solid #8ee6ff;box-sizing:border-box;filter:drop-shadow(0 0 4px rgba(142,230,255,.9));',
    );
    const handle = createElement(
      'div',
      'cg-widget-swipe-handle',
      'position:absolute;top:50%;left:0;width:28px;height:28px;margin:-14px 0 0 -14px;border-radius:50%;background:rgba(10,18,30,.92);' +
        'border:1px solid #8ee6ff;color:#8ee6ff;font:12px/26px system-ui,sans-serif;text-align:center;cursor:ew-resize;pointer-events:auto;user-select:none;box-shadow:0 0 8px rgba(142,230,255,.6);',
      '◂▸',
    );
    const chipLeft = createElement(
      'div',
      'cg-widget-swipe-chip cg-widget-swipe-chip-left',
      'position:absolute;top:64px;font:11px/1.4 system-ui,sans-serif;padding:2px 8px;border-radius:10px;background:rgba(10,18,30,.88);border:1px solid rgba(120,180,255,.4);color:#d8e8ff;white-space:nowrap;pointer-events:none;transform:translateX(calc(-100% - 12px));',
      'A',
    );
    const chipRight = createElement(
      'div',
      'cg-widget-swipe-chip cg-widget-swipe-chip-right',
      'position:absolute;top:64px;font:11px/1.4 system-ui,sans-serif;padding:2px 8px;border-radius:10px;background:rgba(10,18,30,.88);border:1px solid rgba(142,230,255,.6);color:#e6f4ff;white-space:nowrap;pointer-events:none;transform:translateX(12px);',
      'B',
    );
    root.append(line, handle, chipLeft, chipRight);
    container.appendChild(root);
    this._el = root;
    this._line = line;
    this._handle = handle;
    this._chipLeft = chipLeft;
    this._chipRight = chipRight;

    for (const target of [line, handle]) {
      target.onpointerdown = (e: PointerEvent) => {
        e.preventDefault();
        this._dragging = true;
        if (typeof target.setPointerCapture === 'function') {
          try {
            target.setPointerCapture(e.pointerId);
          } catch (error) {
            // 合成事件（自动化脚本 dispatchEvent）没有活动指针，捕获会抛 NotFoundError；
            // 不影响拖动——move 事件仍派发到分割线自身。
            console.debug('[LayerSwipeWidget] setPointerCapture failed (no active pointer?)', error);
          }
        }
        this._moveTo(e.clientX);
      };
      target.onpointermove = (e: PointerEvent) => {
        if (this._dragging) this._moveTo(e.clientX);
      };
      target.onpointerup = () => {
        this._dragging = false;
      };
      target.onpointercancel = () => {
        this._dragging = false;
      };
    }
    this._applyRatio();
    return root;
  }

  private _moveTo(clientX: number): void {
    if (!this._el) return;
    const rect = this._el.getBoundingClientRect();
    if (!(rect.width > 0)) return;
    this.setRatio((clientX - rect.left) / rect.width);
  }

  private _applyRatio(): void {
    const left = LayerSwipeWidget.ratioToCssLeft(this._ratio);
    if (this._line) this._line.style.left = left;
    if (this._handle) this._handle.style.left = left;
    if (this._chipLeft) this._chipLeft.style.left = left;
    if (this._chipRight) this._chipRight.style.left = left;
  }

  /** 设置分割线位置（0..1，自动钳到该范围）；`emit` 为 true 时触发 onRatioChange。 */
  setRatio(ratio: number, emit = true): void {
    if (!Number.isFinite(ratio)) {
      throw new RangeError(`LayerSwipeWidget.setRatio: ratio must be finite — got ${ratio}`);
    }
    this._ratio = CesiumMath.clamp(ratio, 0, 1);
    this._applyRatio();
    if (emit) this.onRatioChange?.(this._ratio);
  }

  setEnabled(enabled: boolean): void {
    this._enabled = enabled;
    if (this._el) this._el.style.display = enabled ? 'block' : 'none';
    this.onToggle?.(enabled);
  }

  /** 左右两侧标签（分割线左侧 = A、右侧 = B）。 */
  setLabels(left: string, right: string): void {
    if (this._chipLeft) this._chipLeft.textContent = left;
    if (this._chipRight) this._chipRight.textContent = right;
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
    this._line = null;
    this._handle = null;
    this._chipLeft = null;
    this._chipRight = null;
    this._dragging = false;
  }
}

// ── 9. 鹰眼小地图 ────────────────────────────────────────────────────────────

export type HawkEyeMode = 'map' | 'thumbnail';

const HAWK_CSS_W = 176;
const HAWK_CSS_H = 116;
/** 视域拟合角距下限 / 上限（弧度）。 */
const HAWK_MIN_ANGULAR = CesiumMath.toRadians(0.5);
const HAWK_MAX_ANGULAR = CesiumMath.toRadians(100);

/**
 * 鹰眼小地图（右下角）：
 * - `map`（缺省）：正射投影的简化地球（海面圆盘 + 自适应经纬网 + 可选陆地轮廓 `setLandOutlines`）
 *   + 当前视域在地表的多边形（屏幕外框射线 `pickGlobe`）+ 星下点十字；缩放随视域自适应。
 * - `thumbnail`：缩略主画布（画中画，4 Hz）。引擎主画布是只配了 `RENDER_ATTACHMENT` 用途的 WebGPU
 *   画布，`drawImage` / `createImageBitmap` 读出来全黑（2026-12-05 Chrome 实测），所以走合成器路径：
 *   `canvas.captureStream(4)` → `MediaStreamTrackProcessor`（Chrome）→ `VideoFrame` → `drawImage(frame)`；
 *   无该 API 时退回 `drawImage(canvas)`（见 {@link HawkEyeWidget.thumbnailSource}）。
 */
export class HawkEyeWidget {
  private _el: HTMLElement | null = null;
  private _canvas: HTMLCanvasElement | null = null;
  private _ctx: CanvasRenderingContext2D | null = null;
  private _camera: CameraLike | null = null;
  private _mode: HawkEyeMode = 'map';
  private _rings: LonLat[][] = [];
  private _thumbSrc: HTMLCanvasElement | null = null;
  private _track: MediaStreamTrack | null = null;
  private _reader: ReadableStreamDefaultReader<VideoFrame> | null = null;
  private _reading = false;
  private _thumbSource: 'stream' | 'drawImage' | 'none' = 'none';
  private _lastDrawMs = -Infinity;
  private _lastThumbMs = -Infinity;
  private _cssW = HAWK_CSS_W;
  private _cssH = HAWK_CSS_H;
  private _dpr = 1;
  private _footprintCount = 0;
  private _spanKm = 0;

  /** 重绘最小间隔（毫秒）。 */
  minIntervalMs = 100;
  /** 缩略图刷新间隔（毫秒，4 Hz）。 */
  thumbnailIntervalMs = 250;

  get element(): HTMLElement | null { return this._el; }
  get mode(): HawkEyeMode { return this._mode; }
  get isDrawable(): boolean { return this._ctx !== null; }
  /** 缩略模式当前取帧路径：`stream`（captureStream + MediaStreamTrackProcessor）/ `drawImage`（退回）/ `none`。 */
  get thumbnailSource(): 'stream' | 'drawImage' | 'none' { return this._thumbSource; }
  /** 最近一次绘制的诊断：视域多边形顶点数、地图横向跨度（公里）。 */
  get lastInfo(): { footprintPoints: number; spanKm: number } {
    return { footprintPoints: this._footprintCount, spanKm: this._spanKm };
  }

  mount(container: HTMLElement): HTMLElement {
    const root = createElement(
      'div',
      'cg-widget-hawk-eye',
      `position:absolute;right:12px;bottom:72px;width:${HAWK_CSS_W + 8}px;height:${HAWK_CSS_H + 8}px;padding:4px;z-index:9000;${CSS_PANEL}`,
    );
    const canvas = createElement(
      'canvas',
      'cg-widget-hawk-eye-canvas',
      `display:block;width:${HAWK_CSS_W}px;height:${HAWK_CSS_H}px;border-radius:4px;background:#060e1a;`,
    ) as HTMLCanvasElement;
    root.appendChild(canvas);
    container.appendChild(root);
    this._el = root;
    this._canvas = canvas;
    this._ctx = canvas.getContext('2d');
    this.update();
    return root;
  }

  setCamera(camera: CameraLike): void {
    this._camera = camera;
  }

  setMode(mode: HawkEyeMode): void {
    if (this._mode === mode) return;
    this._mode = mode;
    this._lastDrawMs = -Infinity;
    this._lastThumbMs = -Infinity;
    if (mode !== 'thumbnail') this._stopTrack();
  }

  /** 陆地轮廓（经纬度环；页面可用 {@link extractGeoJsonRings} 从 GeoJSON 提取）。 */
  setLandOutlines(rings: LonLat[][]): void {
    this._rings = rings;
    this._lastDrawMs = -Infinity;
  }

  /** 缩略模式的数据源（主画布）。 */
  setThumbnailSource(canvas: HTMLCanvasElement | null): void {
    this._stopTrack();
    this._thumbSrc = canvas;
    this._lastThumbMs = -Infinity;
  }

  /** 每帧调用；内部按 `minIntervalMs` / `thumbnailIntervalMs` 节流。 */
  update(now = nowMs()): void {
    if (!this._ctx || !this._canvas) return;
    if (this._mode === 'thumbnail') {
      if (now - this._lastThumbMs < this.thumbnailIntervalMs) return;
      this._lastThumbMs = now;
      this._pumpThumbnail();
      return;
    }
    if (now - this._lastDrawMs < this.minIntervalMs) return;
    this._lastDrawMs = now;
    this._drawMap();
  }

  /** 启动 captureStream 取帧流（Chrome）；API 缺失时退回 drawImage。 */
  private _ensureReader(): void {
    const src = this._thumbSrc;
    if (!src || this._reader) return;
    const Ctor = (globalThis as unknown as {
      MediaStreamTrackProcessor?: new (init: { track: MediaStreamTrack }) => { readable: ReadableStream<VideoFrame> };
    }).MediaStreamTrackProcessor;
    if (typeof Ctor !== 'function' || typeof src.captureStream !== 'function') {
      this._thumbSource = 'drawImage';
      return;
    }
    try {
      const track = src.captureStream(4).getVideoTracks()[0];
      if (!track) {
        this._thumbSource = 'drawImage';
        return;
      }
      this._track = track;
      this._reader = new Ctor({ track }).readable.getReader();
      this._thumbSource = 'stream';
    } catch (error) {
      this._thumbSource = 'drawImage';
      console.warn('[HawkEyeWidget] captureStream unavailable, falling back to drawImage', error);
    }
  }

  private _stopTrack(): void {
    const reader = this._reader;
    this._reader = null;
    this._track?.stop();
    this._track = null;
    this._thumbSource = 'none';
    if (reader) {
      reader.cancel().catch(() => undefined);
    }
  }

  /** 取一帧并画；正在取（上一帧未到）时本次跳过。 */
  private _pumpThumbnail(): void {
    this._ensureReader();
    const reader = this._reader;
    if (!reader) {
      this._drawThumbnail(null);
      return;
    }
    if (this._reading) return;
    this._reading = true;
    reader.read().then(
      (result) => {
        this._reading = false;
        if (this._reader !== reader) {
          // 已切走 / 换源：这帧作废
          result.value?.close();
          return;
        }
        this._drawThumbnail(result.value ?? null);
      },
      (error: unknown) => {
        this._reading = false;
        this._thumbSource = 'drawImage';
        this._reader = null;
        this._track?.stop();
        this._track = null;
        console.warn('[HawkEyeWidget] VideoFrame read failed, falling back to drawImage', error);
      },
    );
  }

  private _ensureSize(): void {
    const canvas = this._canvas;
    if (!canvas) return;
    const cssW = canvas.clientWidth || HAWK_CSS_W;
    const cssH = canvas.clientHeight || HAWK_CSS_H;
    const dpr = devicePixelRatio();
    const w = Math.max(1, Math.round(cssW * dpr));
    const h = Math.max(1, Math.round(cssH * dpr));
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    this._cssW = cssW;
    this._cssH = cssH;
    this._dpr = dpr;
  }

  private _begin(): CanvasRenderingContext2D | null {
    const ctx = this._ctx;
    if (!ctx) return null;
    this._ensureSize();
    ctx.setTransform(this._dpr, 0, 0, this._dpr, 0, 0);
    ctx.fillStyle = '#060e1a';
    ctx.fillRect(0, 0, this._cssW, this._cssH);
    return ctx;
  }

  private _drawThumbnail(frame: VideoFrame | null): void {
    const ctx = this._begin();
    if (!ctx) return;
    const src = this._thumbSrc;
    const W = this._cssW;
    const H = this._cssH;
    if (frame) {
      ctx.drawImage(frame, 0, 0, W, H);
      frame.close();
    } else if (src && src.width > 0 && src.height > 0) {
      ctx.drawImage(src, 0, 0, W, H);
    } else {
      ctx.fillStyle = '#9fb8d8';
      ctx.font = '11px system-ui,sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('无主画布', W / 2, H / 2);
    }
    this._label(ctx, `主画布缩略${this._thumbSource === 'stream' ? '' : '（退回 drawImage）'}`, 4, H - 5, 'left');
  }

  private _label(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, align: CanvasTextAlign): void {
    ctx.font = '10px system-ui,sans-serif';
    ctx.textAlign = align;
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = 'rgba(0,0,0,.75)';
    ctx.fillText(text, x + 1, y + 1);
    ctx.fillStyle = '#d8e8ff';
    ctx.fillText(text, x, y);
  }

  private _drawMap(): void {
    const ctx = this._begin();
    if (!ctx) return;
    const cam = this._camera;
    const W = this._cssW;
    const H = this._cssH;
    if (!cam || !cam.pickGlobe) {
      ctx.fillStyle = '#9fb8d8';
      ctx.font = '11px system-ui,sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('未绑定相机', W / 2, H / 2);
      return;
    }
    const pickGlobe: PickGlobeLike = { pickGlobe: cam.pickGlobe.bind(cam) };
    const pose = cameraPoseOf(cam);
    const pts = viewFootprint(pickGlobe, 6);
    this._footprintCount = pts.length;

    // 中心 = 视域各顶点单位向量的均值（不足 3 点退回星下点）
    let cx = 0, cy = 0, cz = 0;
    for (const p of pts) {
      const lon = CesiumMath.toRadians(p.lon);
      const lat = CesiumMath.toRadians(p.lat);
      const cl = Math.cos(lat);
      cx += cl * Math.cos(lon);
      cy += cl * Math.sin(lon);
      cz += Math.sin(lat);
    }
    const hasCenter = pts.length >= 3 && Math.hypot(cx, cy, cz) > 1e-9;
    if (!hasCenter) {
      const lon = CesiumMath.toRadians(pose.lon);
      const lat = CesiumMath.toRadians(pose.lat);
      const cl = Math.cos(lat);
      cx = cl * Math.cos(lon);
      cy = cl * Math.sin(lon);
      cz = Math.sin(lat);
    }
    const m = Math.hypot(cx, cy, cz);
    const frame: EnuFrame = geodeticEastNorthUp({ x: (cx / m) * EARTH_RADIUS_M, y: (cy / m) * EARTH_RADIUS_M, z: (cz / m) * EARTH_RADIUS_M });

    let maxAng = 0;
    const projected: Array<{ x: number; y: number; z: number; visible: boolean }> = [];
    for (const p of pts) {
      const o = orthoProject(p, frame);
      projected.push(o);
      if (o.visible) maxAng = Math.max(maxAng, Math.acos(CesiumMath.clamp(o.z, -1, 1)));
    }
    const angular = CesiumMath.clamp(maxAng * 1.3, HAWK_MIN_ANGULAR, HAWK_MAX_ANGULAR);
    this._spanKm = (2 * angular * EARTH_RADIUS_M) / 1000;
    const scale = (Math.min(W, H) * 0.46) / Math.sin(angular);
    const ox = W / 2;
    const oy = H / 2;
    const toScreen = (o: { x: number; y: number }): [number, number] => [ox + o.x * scale, oy - o.y * scale];

    // 球体圆盘（海面）
    ctx.save();
    ctx.beginPath();
    ctx.arc(ox, oy, scale, 0, Math.PI * 2);
    ctx.clip();
    ctx.fillStyle = '#0b2444';
    ctx.fillRect(0, 0, W, H);

    // 经纬网
    const minStepRad = 22 / scale;
    const stepDeg = niceGridStepDeg(CesiumMath.toDegrees(Math.asin(Math.min(1, minStepRad))));
    ctx.strokeStyle = 'rgba(120,160,210,.38)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let lon = -180; lon < 180; lon += stepDeg) {
      let pen = false;
      for (let lat = -90; lat <= 90; lat += 2) {
        const o = orthoProject({ lon, lat }, frame);
        if (!o.visible) { pen = false; continue; }
        const [sx, sy] = toScreen(o);
        if (pen) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy);
        pen = true;
      }
    }
    for (let lat = -90; lat <= 90; lat += stepDeg) {
      let pen = false;
      for (let lon = -180; lon <= 180; lon += 2) {
        const o = orthoProject({ lon, lat }, frame);
        if (!o.visible) { pen = false; continue; }
        const [sx, sy] = toScreen(o);
        if (pen) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy);
        pen = true;
      }
    }
    ctx.stroke();

    // 陆地轮廓
    if (this._rings.length > 0) {
      ctx.strokeStyle = 'rgba(111,168,111,.9)';
      ctx.beginPath();
      for (const ring of this._rings) {
        let pen = false;
        for (const p of ring) {
          const o = orthoProject(p, frame);
          if (!o.visible) { pen = false; continue; }
          const [sx, sy] = toScreen(o);
          if (pen) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy);
          pen = true;
        }
      }
      ctx.stroke();
    }
    ctx.restore();

    // 地平线圆
    ctx.strokeStyle = 'rgba(142,230,255,.55)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(ox, oy, scale, 0, Math.PI * 2);
    ctx.stroke();

    // 视域多边形
    if (projected.length >= 3) {
      ctx.beginPath();
      let pen = false;
      for (const o of projected) {
        if (!o.visible) { pen = false; continue; }
        const [sx, sy] = toScreen(o);
        if (pen) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy);
        pen = true;
      }
      ctx.closePath();
      ctx.fillStyle = 'rgba(142,230,255,.28)';
      ctx.fill();
      ctx.strokeStyle = '#8ee6ff';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    } else {
      ctx.fillStyle = '#ffd34d';
      ctx.beginPath();
      ctx.arc(ox, oy, 3, 0, Math.PI * 2);
      ctx.fill();
    }

    // 星下点十字
    ctx.strokeStyle = '#ffd34d';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(ox - 6, oy);
    ctx.lineTo(ox + 6, oy);
    ctx.moveTo(ox, oy - 6);
    ctx.lineTo(ox, oy + 6);
    ctx.stroke();

    this._label(ctx, `相机 ${formatHeight(pose.height)}`, 4, 12, 'left');
    this._label(ctx, `宽 ≈ ${this._spanKm < 10 ? this._spanKm.toFixed(1) : this._spanKm.toFixed(0)} km`, 4, H - 5, 'left');
    if (projected.length < 3) this._label(ctx, '视域未落在地表', W - 4, 12, 'right');
  }

  destroy(): void {
    this._stopTrack();
    this._el?.remove();
    this._el = null;
    this._canvas = null;
    this._ctx = null;
    this._camera = null;
    this._thumbSrc = null;
  }
}

// ── 10. 导览录制 / 回放 ──────────────────────────────────────────────────────

export type TourState = 'idle' | 'recording' | 'playing';

/**
 * 导览录制：录制期间按 `sampleIntervalMs` 采样相机位姿（`CameraPose[]`）；
 * 回放用 {@link interpolateCameraPath} 逐帧 `setView`（不串 `flyTo`，避免衔接卡顿）。
 * 需要页面每帧调用 {@link tick}（如放在 `viewer.preRender`）。
 */
export class TourRecorderWidget {
  private _el: HTMLElement | null = null;
  private _slider: HTMLInputElement | null = null;
  private _label: HTMLElement | null = null;
  private _btnRec: HTMLButtonElement | null = null;
  private _btnPlay: HTMLButtonElement | null = null;
  private _camera: CameraLike | null = null;
  private _poses: CameraPose[] = [];
  private _state: TourState = 'idle';
  private _t0Ms = 0;
  private _lastSampleMs = -Infinity;
  private _playStartMs = 0;
  private _playOffsetSec = 0;
  private _seekSec = 0;

  /** 采样最小间隔（毫秒，≤ 20 Hz）。 */
  sampleIntervalMs = 50;
  /** 回放倍速。 */
  speed = 1;
  onStateChange?: (state: TourState) => void;

  get element(): HTMLElement | null { return this._el; }
  get state(): TourState { return this._state; }
  get isRecording(): boolean { return this._state === 'recording'; }
  get isPlaying(): boolean { return this._state === 'playing'; }
  get poses(): readonly CameraPose[] { return this._poses; }
  get frameCount(): number { return this._poses.length; }
  get durationSec(): number {
    return this._poses.length === 0 ? 0 : this._poses[this._poses.length - 1].t - this._poses[0].t;
  }
  /** 回放 / 拖动进度（秒）。 */
  get playheadSec(): number { return this._seekSec; }

  mount(container: HTMLElement): HTMLElement {
    const root = createElement(
      'div',
      'cg-widget-tour',
      `display:flex;flex-direction:column;gap:6px;margin-top:8px;padding:8px;${CSS_PANEL}`,
    );
    const row = createElement('div', 'cg-widget-tour-buttons', 'display:flex;gap:4px;');
    const makeBtn = (text: string, cls: string, title: string, onClick: () => void): HTMLButtonElement => {
      const btn = createElement('button', cls, `${CSS_BUTTON}flex:1;`, text) as HTMLButtonElement;
      btn.type = 'button';
      btn.title = title;
      btn.onclick = onClick;
      row.appendChild(btn);
      return btn;
    };
    this._btnRec = makeBtn('● 录制', 'cg-widget-tour-rec', '开始录制相机路径', () => {
      if (this.isRecording) this.stopRecording();
      else this.startRecording();
    });
    this._btnPlay = makeBtn('▶ 回放', 'cg-widget-tour-play', '回放已录制的路径', () => {
      if (this.isPlaying) {
        this.stopPlayback();
      } else if (this._poses.length === 0) {
        if (this._label) this._label.textContent = '尚未录制路径';
      } else {
        this.startPlayback();
      }
    });
    makeBtn('■ 停止', 'cg-widget-tour-stop', '停止录制 / 回放', () => this.stop());
    makeBtn('✕ 清空', 'cg-widget-tour-clear', '清空已录路径', () => this.clear());
    root.appendChild(row);

    const slider = createElement('input', 'cg-widget-tour-slider', 'width:100%;') as HTMLInputElement;
    slider.type = 'range';
    slider.min = '0';
    slider.max = '1';
    slider.step = '0.001';
    slider.value = '0';
    slider.oninput = () => {
      const v = Number(slider.value);
      this.seek((Number.isFinite(v) ? v : 0) * this.durationSec);
    };
    root.appendChild(slider);

    const label = createElement('div', 'cg-widget-tour-label', 'font-size:11px;color:#9fb8d8;', '0 帧 · 0.0 s');
    root.appendChild(label);

    container.appendChild(root);
    this._el = root;
    this._slider = slider;
    this._label = label;
    this._refreshButtons();
    return root;
  }

  bind(camera: CameraLike): void {
    this._camera = camera;
  }

  /** 用现成序列替换（页面导入 / 测试）；字段非有限或 `t` 递减时抛错。 */
  setPoses(poses: readonly CameraPose[]): void {
    this.stop();
    const keys: ReadonlyArray<keyof CameraPose> = ['t', 'lon', 'lat', 'height', 'heading', 'pitch', 'roll'];
    let prevT = -Infinity;
    for (const p of poses) {
      for (const k of keys) {
        if (typeof p[k] !== 'number' || !Number.isFinite(p[k])) {
          throw new Error(`TourRecorderWidget.setPoses: pose field "${k}" must be a finite number`);
        }
      }
      if (p.t < prevT) throw new Error('TourRecorderWidget.setPoses: pose times must be non-decreasing');
      prevT = p.t;
    }
    this._poses = poses.map((p) => ({ ...p }));
    this._seekSec = 0;
    this._refreshUi();
  }

  startRecording(now = nowMs()): void {
    if (this.isPlaying) this._setIdle();
    this._poses = [];
    this._seekSec = 0;
    this._t0Ms = now;
    this._lastSampleMs = -Infinity;
    this._setIdle();
    this._state = 'recording';
    this.onStateChange?.(this._state);
    this._refreshButtons();
    this.tick(now);
  }

  stopRecording(): void {
    if (this.isRecording) this._setIdle();
  }

  startPlayback(now = nowMs()): void {
    if (this._poses.length === 0) {
      throw new Error('TourRecorderWidget.startPlayback: no recorded poses');
    }
    if (this.isRecording) this._setIdle();
    if (this._seekSec >= this.durationSec) this._seekSec = 0;
    this._state = 'playing';
    this._playStartMs = now;
    this._playOffsetSec = this._seekSec;
    this.onStateChange?.(this._state);
    this._refreshButtons();
  }

  stopPlayback(): void {
    if (this.isPlaying) this._setIdle();
  }

  /** 停止录制 / 回放（保留已录路径）。 */
  stop(): void {
    this._setIdle();
  }

  clear(): void {
    this._setIdle();
    this._poses = [];
    this._seekSec = 0;
    this._refreshUi();
  }

  /** 跳到 `tSec`（秒，钳到 [0, duration]）；回放中从新位置继续，否则相机立即定位到该帧。 */
  seek(tSec: number, now = nowMs()): void {
    if (!Number.isFinite(tSec)) return;
    this._seekSec = CesiumMath.clamp(tSec, 0, this.durationSec);
    if (this.isPlaying) {
      this._playOffsetSec = this._seekSec;
      this._playStartMs = now;
    }
    this._applyAt(this._seekSec);
    this._refreshUi();
  }

  /** 每帧调用：录制时采样位姿；回放时按墙钟推进并 setView。 */
  tick(now = nowMs()): void {
    if (this._state === 'recording') {
      if (now - this._lastSampleMs >= this.sampleIntervalMs) {
        this._lastSampleMs = now;
        const cam = this._camera;
        if (cam) this._poses.push({ t: Math.max(0, (now - this._t0Ms) / 1000), ...cameraPoseOf(cam) });
        this._refreshUi();
      }
    } else if (this._state === 'playing') {
      const t = this._playOffsetSec + ((now - this._playStartMs) / 1000) * this.speed;
      if (!this._applyAt(t) || t >= this.durationSec) {
        this._seekSec = this.durationSec;
        this._setIdle();
        this._refreshUi();
      }
    }
  }

  /** 导出 JSON（见 {@link serializeTour}）。 */
  exportJson(): string {
    return serializeTour(this._poses);
  }

  private _applyAt(tSec: number): boolean {
    const pose = interpolateCameraPath(this._poses, tSec);
    if (!pose) return false;
    this._seekSec = pose.t;
    const cam = this._camera;
    if (cam && cam.setView) {
      cam.setView({
        destination: Cartesian3.fromDegrees(pose.lon, pose.lat, pose.height),
        orientation: { heading: pose.heading, pitch: pose.pitch, roll: pose.roll },
      });
    }
    this._refreshUi();
    return true;
  }

  private _setIdle(): void {
    if (this._state === 'idle') return;
    this._state = 'idle';
    this.onStateChange?.(this._state);
    this._refreshUi();
  }

  private _refreshButtons(): void {
    if (this._btnRec) {
      this._btnRec.style.cssText = `${this.isRecording ? CSS_BUTTON_ACTIVE : CSS_BUTTON}flex:1;`;
    }
    if (this._btnPlay) {
      this._btnPlay.style.cssText = `${this.isPlaying ? CSS_BUTTON_ACTIVE : CSS_BUTTON}flex:1;`;
    }
  }

  private _refreshUi(): void {
    const total = this.durationSec;
    if (this._slider) this._slider.value = String(total > 0 ? this._seekSec / total : 0);
    if (this._label) {
      this._label.textContent = `${this._poses.length} 帧 · ${this._seekSec.toFixed(1)} / ${total.toFixed(1)} s${
        this._state === 'recording' ? ' · 录制中' : this._state === 'playing' ? ' · 回放中' : ''
      }`;
    }
    this._refreshButtons();
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
    this._slider = null;
    this._label = null;
    this._btnRec = null;
    this._btnPlay = null;
    this._camera = null;
  }
}

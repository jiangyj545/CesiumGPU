/**
 * MilitaryPlot - 态势军标标绘几何生成与编辑管理引擎（纯几何/纯数据，无 DOM 硬绑定）。
 *
 * 支持 15 类标准态势标绘：
 * - 箭头类：straight_arrow / attack_arrow / pincer_arrow / swallowtail_arrow / curve_arrow / right_angle_arrow
 * - 区域类：staging_area / bow / sector / round_rectangle / regular_polygon
 * - 曲线类：bezier_curve
 * - 旗标类：flag_rectangle / flag_triangle / flag_curve
 *
 * 内置整体平移/旋转/缩放（含 cos(lat) 经纬校正）、控制点增删改与 GeoJSON 无损往返。
 */

export type LonLat = [number, number];

export type MilitaryPlotType =
  | 'straight_arrow'
  | 'attack_arrow'
  | 'pincer_arrow'
  | 'swallowtail_arrow'
  | 'curve_arrow'
  | 'right_angle_arrow'
  | 'staging_area'
  | 'bow'
  | 'sector'
  | 'round_rectangle'
  | 'regular_polygon'
  | 'bezier_curve'
  | 'flag_rectangle'
  | 'flag_triangle'
  | 'flag_curve';

export const PLOT_MIN_POINTS: Record<MilitaryPlotType, number> = {
  straight_arrow: 2,
  attack_arrow: 2,
  pincer_arrow: 4,
  swallowtail_arrow: 2,
  curve_arrow: 2,
  right_angle_arrow: 3,
  staging_area: 3,
  bow: 3,
  sector: 3,
  round_rectangle: 2,
  regular_polygon: 2,
  bezier_curve: 2,
  flag_rectangle: 2,
  flag_triangle: 2,
  flag_curve: 2,
};

export const ALL_PLOT_TYPES: readonly MilitaryPlotType[] = [
  'straight_arrow',
  'attack_arrow',
  'pincer_arrow',
  'swallowtail_arrow',
  'curve_arrow',
  'right_angle_arrow',
  'staging_area',
  'bow',
  'sector',
  'round_rectangle',
  'regular_polygon',
  'bezier_curve',
  'flag_rectangle',
  'flag_triangle',
  'flag_curve',
];

export interface PlotGeometry {
  kind: 'polygon' | 'polyline';
  coordinates: LonLat[];
}

export interface PlotGeometryOptions {
  /** regular_polygon 边数（默认 6，范围 [3, 64]）。 */
  sides?: number;
  /** 曲线每段采样数（默认 16，范围 [4, 64]）。 */
  samplesPerSegment?: number;
}

export interface PlotTransformOptions {
  translateLon?: number;
  translateLat?: number;
  /** 逆时针旋转角（度）。 */
  rotateDeg?: number;
  /** 缩放系数（> 0）。 */
  scale?: number;
  anchor?: LonLat;
}

export interface MilitaryPlotItem {
  id: string;
  type: MilitaryPlotType;
  controlPoints: LonLat[];
  options?: PlotGeometryOptions;
  properties?: Record<string, unknown>;
}

export interface MilitaryPlotGeoJsonFeature {
  type: 'Feature';
  id: string;
  geometry: {
    type: 'Polygon' | 'LineString';
    coordinates: LonLat[][] | LonLat[];
  };
  properties: Record<string, unknown>;
}

export interface MilitaryPlotGeoJsonCollection {
  type: 'FeatureCollection';
  features: MilitaryPlotGeoJsonFeature[];
}

type Vec2 = [number, number];

interface LocalFrame {
  lon0: number;
  lat0: number;
  mLon: number;
  mLat: number;
}

const DEG2RAD = Math.PI / 180;
const M_PER_DEG = 111320;

function isValidPt(p: unknown): p is LonLat {
  return Array.isArray(p) && p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]);
}

function createFrame(pts: readonly LonLat[]): LocalFrame {
  let sLon = 0;
  let sLat = 0;
  for (const p of pts) {
    sLon += p[0];
    sLat += p[1];
  }
  const lon0 = sLon / pts.length;
  const lat0 = sLat / pts.length;
  const cosLat = Math.max(1e-5, Math.cos(lat0 * DEG2RAD));
  return { lon0, lat0, mLon: M_PER_DEG * cosLat, mLat: M_PER_DEG };
}

function toLocal(f: LocalFrame, p: LonLat): Vec2 {
  return [(p[0] - f.lon0) * f.mLon, (p[1] - f.lat0) * f.mLat];
}

function toGeo(f: LocalFrame, v: Vec2): LonLat {
  return [f.lon0 + v[0] / f.mLon, f.lat0 + v[1] / f.mLat];
}

function add(a: Vec2, b: Vec2): Vec2 { return [a[0] + b[0], a[1] + b[1]]; }
function sub(a: Vec2, b: Vec2): Vec2 { return [a[0] - b[0], a[1] - b[1]]; }
function mul(a: Vec2, s: number): Vec2 { return [a[0] * s, a[1] * s]; }
function len(a: Vec2): number { return Math.hypot(a[0], a[1]); }
function dist(a: Vec2, b: Vec2): number { return Math.hypot(a[0] - b[0], a[1] - b[1]); }
function unit(a: Vec2): Vec2 {
  const l = len(a);
  return l > 1e-12 ? [a[0] / l, a[1] / l] : [1, 0];
}
function perpLeft(a: Vec2): Vec2 { return [-a[1], a[0]]; }

/** Catmull-Rom 平滑曲线采样。 */
function sampleCatmullRom(pts: readonly Vec2[], samplesPerSeg: number, closed: boolean = false): Vec2[] {
  if (pts.length < 2) return [...pts];
  const out: Vec2[] = [];
  const n = pts.length;
  const segCount = closed ? n : n - 1;
  const get = (i: number): Vec2 => {
    if (closed) return pts[((i % n) + n) % n];
    return pts[Math.max(0, Math.min(n - 1, i))];
  };
  for (let i = 0; i < segCount; i++) {
    const p0 = get(i - 1);
    const p1 = get(i);
    const p2 = get(i + 1);
    const p3 = get(i + 2);
    for (let s = 0; s < samplesPerSeg; s++) {
      const t = s / samplesPerSeg;
      const t2 = t * t;
      const t3 = t2 * t;
      const x =
        0.5 *
        ((2 * p1[0]) +
          (-p0[0] + p2[0]) * t +
          (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
          (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3);
      const y =
        0.5 *
        ((2 * p1[1]) +
          (-p0[1] + p2[1]) * t +
          (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
          (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3);
      out.push([x, y]);
    }
  }
  if (!closed) out.push(pts[n - 1]);
  return out;
}

/** 沿折线骨架构建带箭头多边形（通用进攻/直线/燕尾/曲线/直角箭头生成器）。 */
function buildSpineArrow(
  spine: readonly Vec2[],
  opts: {
    tailHalfW: number;
    neckHalfW: number;
    headHalfW: number;
    headLen: number;
    swallowtailDepth?: number;
  },
): Vec2[] {
  if (spine.length < 2) return [];
  const tip = spine[spine.length - 1];
  const prev = spine[spine.length - 2];
  const tipDir = unit(sub(tip, prev));
  const tipLeft = perpLeft(tipDir);

  // 截取箭头颈部之前的骨干点
  const cum: number[] = [0];
  for (let i = 1; i < spine.length; i++) {
    cum.push(cum[i - 1] + dist(spine[i - 1], spine[i]));
  }
  const totalLen = cum[cum.length - 1];
  if (totalLen < 1e-6) return [];

  const neckDist = Math.max(totalLen * 0.15, totalLen - opts.headLen);
  const bodyPts: Vec2[] = [];
  for (let i = 0; i < spine.length; i++) {
    if (cum[i] < neckDist) {
      bodyPts.push(spine[i]);
    } else {
      const i0 = Math.max(0, i - 1);
      const seg = Math.max(1e-9, cum[i] - cum[i0]);
      const frac = Math.max(0, Math.min(1, (neckDist - cum[i0]) / seg));
      bodyPts.push([
        spine[i0][0] + (spine[i][0] - spine[i0][0]) * frac,
        spine[i0][1] + (spine[i][1] - spine[i0][1]) * frac,
      ]);
      break;
    }
  }
  if (bodyPts.length < 2) bodyPts.push(sub(tip, mul(tipDir, Math.min(totalLen * 0.3, opts.headLen))));

  const leftSide: Vec2[] = [];
  const rightSide: Vec2[] = [];
  const nb = bodyPts.length;
  for (let i = 0; i < nb; i++) {
    const t = i / (nb - 1);
    const halfW = opts.tailHalfW + (opts.neckHalfW - opts.tailHalfW) * t;
    const d =
      i === 0
        ? unit(sub(bodyPts[1], bodyPts[0]))
        : i === nb - 1
          ? unit(sub(bodyPts[nb - 1], bodyPts[nb - 2]))
          : unit(sub(bodyPts[i + 1], bodyPts[i - 1]));
    const l = perpLeft(d);
    leftSide.push(add(bodyPts[i], mul(l, halfW)));
    rightSide.push(sub(bodyPts[i], mul(l, halfW)));
  }

  const neckCenter = bodyPts[nb - 1];
  const headLeft = add(neckCenter, mul(tipLeft, opts.headHalfW));
  const headRight = sub(neckCenter, mul(tipLeft, opts.headHalfW));

  const ring: Vec2[] = [...leftSide, headLeft, tip, headRight, ...rightSide.reverse()];
  if (opts.swallowtailDepth && opts.swallowtailDepth > 0) {
    const startDir = unit(sub(bodyPts[1], bodyPts[0]));
    ring.push(add(bodyPts[0], mul(startDir, opts.swallowtailDepth)));
  }
  return ring;
}

function closeRing(coords: LonLat[]): LonLat[] {
  if (coords.length < 3) return coords;
  const f = coords[0];
  const l = coords[coords.length - 1];
  if (Math.abs(f[0] - l[0]) > 1e-12 || Math.abs(f[1] - l[1]) > 1e-12) {
    return [...coords, [f[0], f[1]]];
  }
  return coords;
}

/**
 * 生成指定类型态势标绘的二维地理几何（支持全部 15 类军标，异常/退化输入优雅降级不抛错）。
 */
export function generatePlotGeometry(
  type: MilitaryPlotType,
  controlPoints: readonly LonLat[],
  options?: PlotGeometryOptions,
): PlotGeometry {
  if (!Array.isArray(controlPoints) || controlPoints.length === 0) {
    return { kind: 'polyline', coordinates: [] };
  }
  const clean: LonLat[] = [];
  for (const pt of controlPoints) {
    if (!isValidPt(pt)) return { kind: 'polyline', coordinates: [] };
    clean.push([pt[0], pt[1]]);
  }

  const minPts = PLOT_MIN_POINTS[type] ?? 2;
  if (clean.length < minPts) {
    return { kind: 'polyline', coordinates: clean };
  }

  const frame = createFrame(clean);
  const pts = clean.map((p) => toLocal(frame, p));
  let totalSpan = 0;
  for (let i = 1; i < pts.length; i++) totalSpan += dist(pts[i - 1], pts[i]);
  if (totalSpan < 1e-6) {
    return { kind: 'polyline', coordinates: [] };
  }

  const samples = Math.max(4, Math.min(64, Math.floor(options?.samplesPerSegment ?? 16)));
  const sides = Math.max(3, Math.min(64, Math.floor(options?.sides ?? 6)));

  let localOut: Vec2[] = [];
  let kind: 'polygon' | 'polyline' = 'polygon';

  switch (type) {
    case 'straight_arrow': {
      const L = dist(pts[0], pts[pts.length - 1]);
      localOut = buildSpineArrow([pts[0], pts[pts.length - 1]], {
        tailHalfW: L * 0.04,
        neckHalfW: L * 0.06,
        headHalfW: L * 0.14,
        headLen: L * 0.24,
      });
      break;
    }
    case 'attack_arrow': {
      const spine = pts.length >= 3 ? sampleCatmullRom(pts, samples) : pts;
      localOut = buildSpineArrow(spine, {
        tailHalfW: totalSpan * 0.11,
        neckHalfW: totalSpan * 0.045,
        headHalfW: totalSpan * 0.12,
        headLen: totalSpan * 0.22,
      });
      break;
    }
    case 'swallowtail_arrow': {
      const spine = pts.length >= 3 ? sampleCatmullRom(pts, samples) : pts;
      localOut = buildSpineArrow(spine, {
        tailHalfW: totalSpan * 0.11,
        neckHalfW: totalSpan * 0.05,
        headHalfW: totalSpan * 0.13,
        headLen: totalSpan * 0.22,
        swallowtailDepth: totalSpan * 0.12,
      });
      break;
    }
    case 'curve_arrow': {
      const spine = sampleCatmullRom(pts, samples);
      localOut = buildSpineArrow(spine, {
        tailHalfW: totalSpan * 0.035,
        neckHalfW: totalSpan * 0.045,
        headHalfW: totalSpan * 0.11,
        headLen: totalSpan * 0.18,
      });
      break;
    }
    case 'right_angle_arrow': {
      // 折角直角转折路径
      const p0 = pts[0];
      const p1 = pts[1];
      const p2 = pts[pts.length - 1];
      const dir01 = unit(sub(p1, p0));
      const proj = (p2[0] - p0[0]) * dir01[0] + (p2[1] - p0[1]) * dir01[1];
      const corner = add(p0, mul(dir01, proj));
      localOut = buildSpineArrow([p0, corner, p2], {
        tailHalfW: totalSpan * 0.04,
        neckHalfW: totalSpan * 0.05,
        headHalfW: totalSpan * 0.12,
        headLen: totalSpan * 0.18,
      });
      break;
    }
    case 'pincer_arrow': {
      // 钳击双箭头：底边 p0-p1，左右两翼分别弧形包抄指向 p2 与 p3
      const [p0, p1, p2, p3] = pts;
      const baseMid = mul(add(p0, p1), 0.5);
      const wingLeftMid = add(mul(add(p0, p2), 0.5), mul(perpLeft(unit(sub(p2, p0))), dist(p0, p2) * 0.18));
      const wingRightMid = sub(mul(add(p1, p3), 0.5), mul(perpLeft(unit(sub(p3, p1))), dist(p1, p3) * 0.18));
      const leftCurve = sampleCatmullRom([p0, wingLeftMid, p2], samples);
      const rightCurve = sampleCatmullRom([p1, wingRightMid, p3], samples);
      const innerCurve = sampleCatmullRom([p2, baseMid, p3], samples);
      const lw = dist(p0, p2) * 0.07;
      const rw = dist(p1, p3) * 0.07;
      const lTipDir = unit(sub(p2, wingLeftMid));
      const rTipDir = unit(sub(p3, wingRightMid));
      localOut = [
        ...leftCurve,
        add(sub(p2, mul(lTipDir, lw * 2)), mul(perpLeft(lTipDir), lw)),
        ...innerCurve,
        sub(sub(p3, mul(rTipDir, rw * 2)), mul(perpLeft(rTipDir), rw)),
        ...rightCurve.reverse(),
      ];
      break;
    }
    case 'staging_area': {
      localOut = sampleCatmullRom(pts, samples, true);
      break;
    }
    case 'bow': {
      const [center, start, end] = pts;
      const r = dist(center, start);
      const a0 = Math.atan2(start[1] - center[1], start[0] - center[0]);
      let a1 = Math.atan2(end[1] - center[1], end[0] - center[0]);
      if (a1 <= a0) a1 += Math.PI * 2;
      for (let i = 0; i <= samples; i++) {
        const a = a0 + (a1 - a0) * (i / samples);
        localOut.push([center[0] + Math.cos(a) * r, center[1] + Math.sin(a) * r]);
      }
      break;
    }
    case 'sector': {
      const [center, start, end] = pts;
      const r = dist(center, start);
      const a0 = Math.atan2(start[1] - center[1], start[0] - center[0]);
      let a1 = Math.atan2(end[1] - center[1], end[0] - center[0]);
      if (a1 <= a0) a1 += Math.PI * 2;
      localOut.push(center);
      for (let i = 0; i <= samples; i++) {
        const a = a0 + (a1 - a0) * (i / samples);
        localOut.push([center[0] + Math.cos(a) * r, center[1] + Math.sin(a) * r]);
      }
      break;
    }
    case 'round_rectangle': {
      const x0 = Math.min(pts[0][0], pts[1][0]);
      const x1 = Math.max(pts[0][0], pts[1][0]);
      const y0 = Math.min(pts[0][1], pts[1][1]);
      const y1 = Math.max(pts[0][1], pts[1][1]);
      const r = Math.min(x1 - x0, y1 - y0) * 0.2;
      const corners: Array<[number, number, number, number]> = [
        [x1 - r, y0 + r, -Math.PI / 2, 0],
        [x1 - r, y1 - r, 0, Math.PI / 2],
        [x0 + r, y1 - r, Math.PI / 2, Math.PI],
        [x0 + r, y0 + r, Math.PI, Math.PI * 1.5],
      ];
      for (const [cx, cy, aStart, aEnd] of corners) {
        for (let i = 0; i <= 6; i++) {
          const a = aStart + (aEnd - aStart) * (i / 6);
          localOut.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
        }
      }
      break;
    }
    case 'regular_polygon': {
      const center = pts[0];
      const edgePt = pts[1];
      const r = dist(center, edgePt);
      const baseAngle = Math.atan2(edgePt[1] - center[1], edgePt[0] - center[0]);
      for (let i = 0; i < sides; i++) {
        const a = baseAngle + (i / sides) * Math.PI * 2;
        localOut.push([center[0] + Math.cos(a) * r, center[1] + Math.sin(a) * r]);
      }
      break;
    }
    case 'bezier_curve': {
      kind = 'polyline';
      localOut = sampleCatmullRom(pts, samples, false);
      break;
    }
    case 'flag_rectangle':
    case 'flag_triangle':
    case 'flag_curve': {
      const base = pts[0];
      const top = pts[1];
      const pole = sub(top, base);
      const poleLen = len(pole);
      const u = unit(pole);
      const right = [-u[1], u[0]] as Vec2;
      const fh = poleLen * 0.45;
      const fw = poleLen * 0.65;
      const topFly = add(top, mul(right, fw));
      const botPole = sub(top, mul(u, fh));
      const botFly = add(botPole, mul(right, fw));

      if (type === 'flag_rectangle') {
        localOut = [base, top, topFly, botFly, botPole];
      } else if (type === 'flag_triangle') {
        const midTip = add(sub(top, mul(u, fh * 0.5)), mul(right, fw));
        localOut = [base, top, midTip, botPole];
      } else {
        const ctrl = add(mul(add(topFly, botFly), 0.5), mul(right, fw * 0.2));
        localOut = [base, top, topFly];
        for (let k = 1; k <= 8; k++) {
          const t = k / 8;
          const mt = 1 - t;
          localOut.push([
            mt * mt * topFly[0] + 2 * mt * t * ctrl[0] + t * t * botFly[0],
            mt * mt * topFly[1] + 2 * mt * t * ctrl[1] + t * t * botFly[1],
          ]);
        }
        localOut.push(botPole);
      }
      break;
    }
  }

  const geoCoords = localOut.map((v) => toGeo(frame, v));
  return {
    kind,
    coordinates: kind === 'polygon' ? closeRing(geoCoords) : geoCoords,
  };
}

/**
 * 整体平移、绕锚点旋转与缩放控制点（考虑 `cos(lat)` 经纬尺度校正）。
 */
export function transformControlPoints(
  points: readonly LonLat[],
  opts: PlotTransformOptions,
): LonLat[] {
  if (points.length === 0) return [];
  const dLon = Number.isFinite(opts.translateLon) ? opts.translateLon! : 0;
  const dLat = Number.isFinite(opts.translateLat) ? opts.translateLat! : 0;
  const rotRad = (Number.isFinite(opts.rotateDeg) ? opts.rotateDeg! : 0) * DEG2RAD;
  const scale = Number.isFinite(opts.scale) && opts.scale! > 0 ? opts.scale! : 1;

  let anchorLon = opts.anchor?.[0];
  let anchorLat = opts.anchor?.[1];
  if (anchorLon === undefined || anchorLat === undefined) {
    anchorLon = points.reduce((s, p) => s + p[0], 0) / points.length;
    anchorLat = points.reduce((s, p) => s + p[1], 0) / points.length;
  }

  const cosA = Math.max(1e-6, Math.cos(anchorLat * DEG2RAD));
  const mLon = M_PER_DEG * cosA;
  const mLat = M_PER_DEG;
  const cr = Math.cos(rotRad);
  const sr = Math.sin(rotRad);

  return points.map(([lon, lat]) => {
    const lx = (lon - anchorLon!) * mLon * scale;
    const ly = (lat - anchorLat!) * mLat * scale;
    const rx = lx * cr - ly * sr;
    const ry = lx * sr + ly * cr;
    return [anchorLon! + rx / mLon + dLon, anchorLat! + ry / mLat + dLat];
  });
}

/** 态势标绘对象管理器：支持增删改、控制点编辑、整体变换与 GeoJSON 无损导入导出。 */
export class MilitaryPlotManager {
  private readonly _items = new Map<string, MilitaryPlotItem>();

  addPlot(item: MilitaryPlotItem): MilitaryPlotItem {
    if (!item || !item.id) {
      throw new Error('MilitaryPlotManager: item.id is required');
    }
    const copy: MilitaryPlotItem = {
      id: item.id,
      type: item.type,
      controlPoints: item.controlPoints.map((p) => [p[0], p[1]] as LonLat),
      options: item.options ? { ...item.options } : undefined,
      properties: item.properties ? { ...item.properties } : undefined,
    };
    this._items.set(item.id, copy);
    return copy;
  }

  removePlot(id: string): boolean {
    return this._items.delete(id);
  }

  getPlot(id: string): MilitaryPlotItem | undefined {
    return this._items.get(id);
  }

  listPlots(): MilitaryPlotItem[] {
    return Array.from(this._items.values());
  }

  updateControlPoint(id: string, index: number, newPoint: LonLat): boolean {
    const item = this._items.get(id);
    if (!item || index < 0 || index >= item.controlPoints.length) return false;
    item.controlPoints[index] = [newPoint[0], newPoint[1]];
    return true;
  }

  insertControlPoint(id: string, index: number, newPoint: LonLat): boolean {
    const item = this._items.get(id);
    if (!item || index < 0 || index > item.controlPoints.length) return false;
    item.controlPoints.splice(index, 0, [newPoint[0], newPoint[1]]);
    return true;
  }

  removeControlPoint(id: string, index: number): boolean {
    const item = this._items.get(id);
    if (!item || item.controlPoints.length <= (PLOT_MIN_POINTS[item.type] ?? 2)) return false;
    if (index < 0 || index >= item.controlPoints.length) return false;
    item.controlPoints.splice(index, 1);
    return true;
  }

  transformPlot(id: string, opts: PlotTransformOptions): boolean {
    const item = this._items.get(id);
    if (!item) return false;
    item.controlPoints = transformControlPoints(item.controlPoints, opts);
    return true;
  }

  getGeometry(id: string): PlotGeometry | null {
    const item = this._items.get(id);
    if (!item) return null;
    return generatePlotGeometry(item.type, item.controlPoints, item.options);
  }

  exportGeoJson(): MilitaryPlotGeoJsonCollection {
    const features: MilitaryPlotGeoJsonFeature[] = [];
    for (const item of this._items.values()) {
      const geom = generatePlotGeometry(item.type, item.controlPoints, item.options);
      features.push({
        type: 'Feature',
        id: item.id,
        geometry:
          geom.kind === 'polygon'
            ? { type: 'Polygon', coordinates: [geom.coordinates] }
            : { type: 'LineString', coordinates: geom.coordinates },
        properties: {
          ...(item.properties ?? {}),
          plotType: item.type,
          controlPoints: item.controlPoints.map((p) => [p[0], p[1]]),
          plotOptions: item.options ?? {},
        },
      });
    }
    return { type: 'FeatureCollection', features };
  }

  importGeoJson(fc: MilitaryPlotGeoJsonCollection): number {
    if (!fc || fc.type !== 'FeatureCollection' || !Array.isArray(fc.features)) {
      throw new Error('MilitaryPlotManager.importGeoJson: invalid GeoJSON FeatureCollection');
    }
    let imported = 0;
    for (const f of fc.features) {
      const props = f.properties ?? {};
      const plotType = props.plotType as MilitaryPlotType;
      const ctrl = props.controlPoints as LonLat[];
      if (!plotType || !Array.isArray(ctrl)) continue;
      this.addPlot({
        id: String(f.id ?? `plot-${imported + 1}`),
        type: plotType,
        controlPoints: ctrl.map((p) => [p[0], p[1]] as LonLat),
        options: props.plotOptions as PlotGeometryOptions | undefined,
        properties: { ...props },
      });
      imported++;
    }
    return imported;
  }
}

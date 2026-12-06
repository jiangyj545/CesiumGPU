/**
 * RegionClip —— 研究区（经纬度矩形）裁剪（纯函数模块，无 GPU / DOM 依赖）。
 *
 * - {@link clipPolylineToBox}：逐段 Liang–Barsky 参数化裁剪，离开研究区的段被切断，结果可能是多段。
 * - {@link clipPolygonToBox}：Sutherland–Hodgman 依次对西 / 东 / 南 / 北四条边裁剪（输入环可带闭合重复点，
 *   输出不带）。凹多边形在裁剪边上可能产生零宽度退化边，面积不受影响（耳切 / earcut 类三角化可处理）。
 * - {@link clipGeoJson}：对 FeatureCollection / Feature / Geometry 递归裁剪，保留 properties，
 *   空几何的要素被丢弃，并返回「要素数 / 顶点数 / 部件数」前后统计。
 *
 * 坐标为经纬度（度）。研究区要求 west < east、south < north（不跨反子午线；跨 180° 的区域请先平移坐标）。
 */

/** 经纬度矩形（度）。 */
export interface BoundingBox {
  west: number;
  south: number;
  east: number;
  north: number;
}

/** 经纬度点。 */
export type LonLat = [number, number];

/** {@link clipGeoJson} 的前后统计。 */
export interface ClipStats {
  featuresBefore: number;
  featuresAfter: number;
  /** 所有坐标串（含环的闭合重复点）里的坐标总数。 */
  verticesBefore: number;
  verticesAfter: number;
  /** 部件数：多边形个数 + 线段条数 + 点个数。 */
  partsBefore: number;
  partsAfter: number;
}

export interface ClipResult {
  clipped: GeoJsonFeatureCollection;
  stats: ClipStats;
}

// ── 最小 GeoJSON 类型（结构化子集，避免依赖 @types/geojson）──────────────────
export interface GeoJsonPosition {
  0: number;
  1: number;
  length: number;
  [k: number]: number;
}
export interface GeoJsonPoint { type: 'Point'; coordinates: GeoJsonPosition }
export interface GeoJsonMultiPoint { type: 'MultiPoint'; coordinates: GeoJsonPosition[] }
export interface GeoJsonLineString { type: 'LineString'; coordinates: GeoJsonPosition[] }
export interface GeoJsonMultiLineString { type: 'MultiLineString'; coordinates: GeoJsonPosition[][] }
export interface GeoJsonPolygon { type: 'Polygon'; coordinates: GeoJsonPosition[][] }
export interface GeoJsonMultiPolygon { type: 'MultiPolygon'; coordinates: GeoJsonPosition[][][] }
export interface GeoJsonGeometryCollection { type: 'GeometryCollection'; geometries: GeoJsonGeometry[] }
export type GeoJsonGeometry =
  | GeoJsonPoint | GeoJsonMultiPoint | GeoJsonLineString | GeoJsonMultiLineString
  | GeoJsonPolygon | GeoJsonMultiPolygon | GeoJsonGeometryCollection;
export interface GeoJsonFeature { type: 'Feature'; geometry: GeoJsonGeometry; properties?: unknown; id?: unknown; [k: string]: unknown }
export interface GeoJsonFeatureCollection { type: 'FeatureCollection'; features: GeoJsonFeature[] }

function finite(v: number, name: string): number {
  if (!Number.isFinite(v)) throw new RangeError(`${name} 须为有限数，收到 ${v}`);
  return v;
}

/** 校验研究区：有限数、west < east、south < north、经纬度范围合法。 */
export function validateBox(box: BoundingBox): void {
  if (!box || typeof box !== 'object') throw new TypeError('BoundingBox 不能为空');
  const w = finite(box.west, 'box.west'), e = finite(box.east, 'box.east');
  const s = finite(box.south, 'box.south'), n = finite(box.north, 'box.north');
  if (w >= e) throw new RangeError(`box.west (${w}) 须小于 box.east (${e})`);
  if (s >= n) throw new RangeError(`box.south (${s}) 须小于 box.north (${n})`);
  if (w < -180 || e > 180 || s < -90 || n > 90) throw new RangeError(`box 超出经纬度范围：${JSON.stringify(box)}`);
}

function readPoint(p: unknown, where: string): LonLat {
  if (!p || typeof p !== 'object' || (p as ArrayLike<number>).length < 2) {
    throw new TypeError(`${where} 须为 [lon, lat] 数组`);
  }
  const lon = (p as ArrayLike<number>)[0], lat = (p as ArrayLike<number>)[1];
  finite(lon, `${where}[0]`);
  finite(lat, `${where}[1]`);
  return [lon, lat];
}

function inside(p: LonLat, box: BoundingBox): boolean {
  return p[0] >= box.west && p[0] <= box.east && p[1] >= box.south && p[1] <= box.north;
}

/**
 * 折线裁剪：逐段 Liang–Barsky。返回若干段（每段 ≥ 2 点、全部在框内），段间因离开研究区而断开。
 * @param positions `[lon, lat]`（或 `{lon, lat}`）数组，按顺序连线
 */
export function clipPolylineToBox(positions: ReadonlyArray<unknown>, box: BoundingBox): LonLat[][] {
  if (!Array.isArray(positions)) throw new TypeError('clipPolylineToBox: positions 须为数组');
  validateBox(box);
  const pts = positions.map((p, i) => readPoint(p && typeof p === 'object' && !Array.isArray(p) ? [((p as { lon: number }).lon), ((p as { lat: number }).lat)] : p, `positions[${i}]`));
  const parts: LonLat[][] = [];
  let cur: LonLat[] = [];
  for (let i = 1; i < pts.length; i++) {
    const [x0, y0] = pts[i - 1];
    const [x1, y1] = pts[i];
    // Liang–Barsky：求 t ∈ [0,1] 使点在框内的区间
    let t0 = 0, t1 = 1;
    const dx = x1 - x0, dy = y1 - y0;
    const clip = (p: number, q: number): boolean => {
      if (p === 0) return q >= 0;
      const r = q / p;
      if (p < 0) { if (r > t1) return false; if (r > t0) t0 = r; }
      else { if (r < t0) return false; if (r < t1) t1 = r; }
      return true;
    };
    if (!clip(-dx, x0 - box.west)) continue;
    if (!clip(dx, box.east - x0)) continue;
    if (!clip(-dy, y0 - box.south)) continue;
    if (!clip(dy, box.north - y0)) continue;
    const a: LonLat = [x0 + t0 * dx, y0 + t0 * dy];
    const b: LonLat = [x0 + t1 * dx, y0 + t1 * dy];
    if (a[0] === b[0] && a[1] === b[1]) continue; // 裁剪后零长度（框边上擦过）：不产生线段
    const joins = cur.length > 0 && cur[cur.length - 1][0] === a[0] && cur[cur.length - 1][1] === a[1];
    if (!joins) { if (cur.length >= 2) parts.push(cur); cur = [a]; }
    cur.push(b);
  }
  if (cur.length >= 2) parts.push(cur);
  return parts;
}

/** 去掉环的闭合重复点；< 3 点返回 null。 */
function openRing(ring: ReadonlyArray<unknown>): LonLat[] | null {
  if (!Array.isArray(ring)) throw new TypeError('clipPolygonToBox: ring 须为数组');
  const pts = ring.map((p, i) => readPoint(p, `ring[${i}]`));
  if (pts.length >= 2) {
    const a = pts[0], b = pts[pts.length - 1];
    if (a[0] === b[0] && a[1] === b[1]) pts.pop();
  }
  return pts.length >= 3 ? pts : null;
}

/**
 * 多边形环裁剪（Sutherland–Hodgman，依次对西 / 东 / 南 / 北边）。返回不闭合的顶点环；完全在框外返回 []。
 */
export function clipPolygonToBox(ring: ReadonlyArray<unknown>, box: BoundingBox): LonLat[] {
  validateBox(box);
  let pts = openRing(ring);
  if (!pts) return [];
  const edges: Array<{ axis: 0 | 1; value: number; keepGreater: boolean }> = [
    { axis: 0, value: box.west, keepGreater: true },
    { axis: 0, value: box.east, keepGreater: false },
    { axis: 1, value: box.south, keepGreater: true },
    { axis: 1, value: box.north, keepGreater: false },
  ];
  for (const e of edges) {
    const insideEdge = (p: LonLat): boolean => (e.keepGreater ? p[e.axis] >= e.value : p[e.axis] <= e.value);
    const intersect = (a: LonLat, b: LonLat): LonLat => {
      const t = (e.value - a[e.axis]) / (b[e.axis] - a[e.axis]);
      return e.axis === 0 ? [e.value, a[1] + t * (b[1] - a[1])] : [a[0] + t * (b[0] - a[0]), e.value];
    };
    const out: LonLat[] = [];
    for (let i = 0; i < pts.length; i++) {
      const cur = pts[i];
      const prev = pts[(i + pts.length - 1) % pts.length];
      const cin = insideEdge(cur), pin = insideEdge(prev);
      if (cin) {
        if (!pin) out.push(intersect(prev, cur));
        out.push(cur);
      } else if (pin) {
        out.push(intersect(prev, cur));
      }
    }
    // 去掉相邻重复点（裁剪边上可能产生）
    const dedup: LonLat[] = [];
    for (const p of out) {
      const l = dedup[dedup.length - 1];
      if (!l || l[0] !== p[0] || l[1] !== p[1]) dedup.push(p);
    }
    if (dedup.length >= 2) {
      const f = dedup[0], l = dedup[dedup.length - 1];
      if (f[0] === l[0] && f[1] === l[1]) dedup.pop();
    }
    pts = dedup;
    if (pts.length < 3) return [];
  }
  return pts;
}

function countPartsAndVertices(g: GeoJsonGeometry | null): { parts: number; vertices: number } {
  if (!g) return { parts: 0, vertices: 0 };
  switch (g.type) {
    case 'Point': return { parts: 1, vertices: 1 };
    case 'MultiPoint': return { parts: g.coordinates.length, vertices: g.coordinates.length };
    case 'LineString': return { parts: 1, vertices: g.coordinates.length };
    case 'MultiLineString': return { parts: g.coordinates.length, vertices: g.coordinates.reduce((s, l) => s + l.length, 0) };
    case 'Polygon': return { parts: 1, vertices: g.coordinates.reduce((s, r) => s + r.length, 0) };
    case 'MultiPolygon': return { parts: g.coordinates.length, vertices: g.coordinates.reduce((s, p) => s + p.reduce((t, r) => t + r.length, 0), 0) };
    case 'GeometryCollection': return g.geometries.reduce((acc, x) => { const c = countPartsAndVertices(x); return { parts: acc.parts + c.parts, vertices: acc.vertices + c.vertices }; }, { parts: 0, vertices: 0 });
    default: return { parts: 0, vertices: 0 };
  }
}

/** 单几何裁剪；结果为空返回 null。 */
export function clipGeometry(geometry: GeoJsonGeometry, box: BoundingBox): GeoJsonGeometry | null {
  if (!geometry || typeof geometry !== 'object' || typeof geometry.type !== 'string') throw new TypeError('clipGeometry: geometry 不能为空');
  const kind: string = geometry.type;
  switch (geometry.type) {
    case 'Point': {
      const p = readPoint(geometry.coordinates, 'Point.coordinates');
      return inside(p, box) ? { type: 'Point', coordinates: [p[0], p[1]] } : null;
    }
    case 'MultiPoint': {
      if (!Array.isArray(geometry.coordinates)) throw new TypeError('MultiPoint.coordinates 须为数组');
      const kept = geometry.coordinates.map((c, i) => readPoint(c, `MultiPoint[${i}]`)).filter((p) => inside(p, box));
      return kept.length ? { type: 'MultiPoint', coordinates: kept } : null;
    }
    case 'LineString':
    case 'MultiLineString': {
      const lines = geometry.type === 'LineString' ? [geometry.coordinates] : geometry.coordinates;
      if (!Array.isArray(lines)) throw new TypeError(`${geometry.type}.coordinates 须为数组`);
      const parts = lines.flatMap((l) => clipPolylineToBox(l as unknown[], box));
      if (parts.length === 0) return null;
      return parts.length === 1 ? { type: 'LineString', coordinates: parts[0] } : { type: 'MultiLineString', coordinates: parts };
    }
    case 'Polygon':
    case 'MultiPolygon': {
      const polys = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
      if (!Array.isArray(polys)) throw new TypeError(`${geometry.type}.coordinates 须为数组`);
      const outPolys: LonLat[][][] = [];
      for (const poly of polys) {
        if (!Array.isArray(poly) || poly.length === 0) throw new TypeError('Polygon 坐标须为环数组');
        const outer = clipPolygonToBox(poly[0] as unknown[], box);
        if (outer.length < 3) continue;
        const rings: LonLat[][] = [outer];
        for (let k = 1; k < poly.length; k++) {
          const hole = clipPolygonToBox(poly[k] as unknown[], box);
          if (hole.length >= 3) rings.push(hole);
        }
        outPolys.push(rings);
      }
      if (outPolys.length === 0) return null;
      return outPolys.length === 1 ? { type: 'Polygon', coordinates: outPolys[0] } : { type: 'MultiPolygon', coordinates: outPolys };
    }
    case 'GeometryCollection': {
      if (!Array.isArray(geometry.geometries)) throw new TypeError('GeometryCollection.geometries 须为数组');
      const kept = geometry.geometries.map((g) => clipGeometry(g, box)).filter((g): g is GeoJsonGeometry => g !== null);
      return kept.length ? { type: 'GeometryCollection', geometries: kept } : null;
    }
    default:
      throw new TypeError(`clipGeometry: 不支持的几何类型 ${kind}`);
  }
}

/** 把 FeatureCollection / Feature / Geometry 统一成要素列表。 */
function toFeatures(input: unknown): GeoJsonFeature[] {
  if (!input || typeof input !== 'object' || typeof (input as { type?: unknown }).type !== 'string') {
    throw new TypeError('clipGeoJson: 入参须为 GeoJSON 对象');
  }
  const t = (input as { type: string }).type;
  if (t === 'FeatureCollection') {
    if (!Array.isArray((input as GeoJsonFeatureCollection).features)) throw new TypeError('FeatureCollection.features 须为数组');
    return (input as GeoJsonFeatureCollection).features;
  }
  if (t === 'Feature') return [input as GeoJsonFeature];
  return [{ type: 'Feature', geometry: input as GeoJsonGeometry, properties: {} }];
}

/**
 * GeoJSON 裁剪到研究区。空结果的要素被丢弃；properties / id 原样保留。
 */
export function clipGeoJson(input: unknown, box: BoundingBox): ClipResult {
  validateBox(box);
  const features = toFeatures(input);
  const out: GeoJsonFeature[] = [];
  const stats: ClipStats = { featuresBefore: features.length, featuresAfter: 0, verticesBefore: 0, verticesAfter: 0, partsBefore: 0, partsAfter: 0 };
  for (const f of features) {
    if (!f || typeof f !== 'object' || f.type !== 'Feature') throw new TypeError('clipGeoJson: features[] 须为 Feature');
    if (f.geometry === null) continue;
    const before = countPartsAndVertices(f.geometry);
    stats.verticesBefore += before.vertices;
    stats.partsBefore += before.parts;
    const g = clipGeometry(f.geometry, box);
    if (!g) continue;
    const after = countPartsAndVertices(g);
    stats.verticesAfter += after.vertices;
    stats.partsAfter += after.parts;
    const nf: GeoJsonFeature = { type: 'Feature', geometry: g };
    if ('properties' in f) nf.properties = f.properties;
    if ('id' in f) nf.id = f.id;
    out.push(nf);
  }
  stats.featuresAfter = out.length;
  return { clipped: { type: 'FeatureCollection', features: out }, stats };
}

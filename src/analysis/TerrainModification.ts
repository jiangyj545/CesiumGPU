import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import { Measure } from './Measure';

/** 经纬度点 `[lonDeg, latDeg]`。 */
export type LonLatCoord = readonly [number, number];

/** 地理包围盒（度）。 */
export interface TerrainBoundsDeg {
  west: number;
  south: number;
  east: number;
  north: number;
}

/** 通用高程采样器 `(lonDeg, latDeg) => meters`。 */
export type TerrainHeightSamplerFn = (lonDeg: number, latDeg: number) => number;

/** 地形开挖生成的三维网格数据（归一化 ECEF 坐标）。 */
export interface ExcavationMeshResult {
  /** 归一化 ECEF 顶点坐标 `[x, y, z, ...]`。 */
  positions: Float32Array;
  /** 单位法线 `[nx, ny, nz, ...]`。 */
  normals: Float32Array;
  /** 纹理坐标 `[u, v, ...]`。 */
  uvs: Float32Array;
  /** 三角形索引。 */
  indices: Uint32Array;
  /** 侧壁三角形数量。 */
  wallTriangleCount: number;
  /** 底面三角形数量。 */
  bottomTriangleCount: number;
  /** 估算开挖投影面积（m²）。 */
  areaM2: number;
  /** 估算开挖土方体积（m³）。 */
  volumeM3: number;
  /** 开挖底面高程（米）。 */
  bottomHeightMeters: number;
}

export interface ExcavationOptions {
  /**
   * 固定底面绝对高程（米）。若指定则覆盖 `depthMeters` 相对深度语义。
   */
  absoluteBottomHeight?: number;
  /** 沿边细分步数（每条多边形边拆成几段以更好贴合起伏地形）。Default: 1 */
  edgeSubdivisions?: number;
}

/** 单个地形压平区域定义。 */
export interface TerrainFlattenRegion {
  id: string;
  polygon: LonLatCoord[];
  /** 目标压平绝对高程（米）。 */
  targetHeight: number;
  /** 区域外过渡羽化宽度（米），0 表示硬边界。Default: 0 */
  featherMeters?: number;
  enabled?: boolean;
}

/** 压平表面可视网格数据。 */
export interface FlattenedSurfaceMesh {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  nx: number;
  ny: number;
}

/** 土方填挖方分析选项。 */
export interface CutFillOptions {
  /** 采样网格边长（默认 48，范围 [4, 256]）。 */
  gridN?: number;
}

/** 土方填挖方分析结果。 */
export interface CutFillResult {
  /** 挖方体积（地形高于目标面的部分，m³）。 */
  cutVolumeM3: number;
  /** 填方体积（地形低于目标面的部分，m³）。 */
  fillVolumeM3: number;
  /** 净土方 = cutVolumeM3 - fillVolumeM3（正值表示余土外运，负值表示需借土回填，m³）。 */
  netVolumeM3: number;
  /** 挖方区面积（m²）。 */
  cutAreaM2: number;
  /** 填方区面积（m²）。 */
  fillAreaM2: number;
  /** 总多边形有效采样面积（m²）。 */
  totalAreaM2: number;
  minHeight: number;
  maxHeight: number;
  meanHeight: number;
  targetHeight: number;
  sampleCount: number;
  bounds: TerrainBoundsDeg;
  gridN: number;
  /** 每格网点高程差（`terrainHeight - targetHeight`，区域外为 NaN）。 */
  diffGrid: Float32Array;
}

/** 地形衍生因子计算结果（行主序，长度均为 `nx * ny`，行 0 = south，列 0 = west）。 */
export interface TerrainFactorsResult {
  nx: number;
  ny: number;
  bounds: TerrainBoundsDeg;
  heights: Float32Array;
  /** 坡度（度，0..90）。 */
  slopeDeg: Float32Array;
  /** 坡向（度，0..360 顺时针正北起；平地为 -1）。 */
  aspectDeg: Float32Array;
  /** 3×3 局部地形粗糙度（局部高程极差，米）。 */
  roughness: Float32Array;
  /** 地形崎岖率 TRI（Terrain Ruggedness Index，8 邻域均方根高差，米）。 */
  tri: Float32Array;
  /** 地形湿润指数 TWI = ln(a / tan(slope))。 */
  twi: Float32Array;
  /** 局部曲率（正值=山脊凸起，负值=山谷凹陷）。 */
  curvature: Float32Array;
  /** 山脊/山谷分类掩膜：1 = 山脊，-1 = 山谷，0 = 一般坡面。 */
  ridgeValleyMask: Int8Array;
}

/** 单条等高线高程层结果。 */
export interface ContourLevel {
  elevation: number;
  /** 原始 Marching Squares 线段集合。 */
  segments: Array<[LonLatCoord, LonLatCoord]>;
  /** 拼接后的连续等高线折线集合。 */
  polylines: Array<LonLatCoord[]>;
}

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const MEAN_RADIUS_M = Measure.MEAN_RADIUS;

/**
 * 已清洗环的缓存（按**入参数组对象**的身份）：`pointInPolygon2D` /
 * `distanceToPolygonEdgeMeters` 每次调用都过一遍 `sanitizeRing`，而逐顶点套用
 * 地形高度修改器时同一个多边形会被判定成千上万次——缓存把重复的逐点校验与
 * 小数组分配（每个顶点一组 `[lon, lat]`）省掉。只缓存清洗结果，返回的是同一个
 * 数组对象（调用方只读）；入参数组之后请勿原地修改，否则拿到的是旧结果。
 * 校验失败的入参不缓存（每次照旧抛错）。
 */
const sanitizedRingCache = new WeakMap<readonly LonLatCoord[], LonLatCoord[]>();

function sanitizeRing(polygon: readonly LonLatCoord[]): LonLatCoord[] {
  if (!Array.isArray(polygon)) {
    throw new Error('TerrainModification: polygon must be an array of [lon, lat] points');
  }
  const cached = sanitizedRingCache.get(polygon);
  if (cached !== undefined) return cached;
  const clean: LonLatCoord[] = [];
  for (const pt of polygon) {
    if (!pt || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
      throw new Error('TerrainModification: polygon contains non-finite coordinates');
    }
    const prev = clean[clean.length - 1];
    if (!prev || Math.abs(prev[0] - pt[0]) > 1e-12 || Math.abs(prev[1] - pt[1]) > 1e-12) {
      clean.push([pt[0], pt[1]]);
    }
  }
  if (clean.length >= 2) {
    const first = clean[0];
    const last = clean[clean.length - 1];
    if (Math.abs(first[0] - last[0]) <= 1e-12 && Math.abs(first[1] - last[1]) <= 1e-12) {
      clean.pop();
    }
  }
  sanitizedRingCache.set(polygon, clean);
  return clean;
}

/**
 * 射线法判定点是否在任意简单（凸或凹）多边形内部（含边界容差）。
 */
export function pointInPolygon2D(lon: number, lat: number, polygon: readonly LonLatCoord[]): boolean {
  if (!Number.isFinite(lon) || !Number.isFinite(lat) || polygon.length < 3) {
    return false;
  }
  const ring = sanitizeRing(polygon);
  const n = ring.length;
  if (n < 3) return false;

  let inside = false;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];

    // 边界点判定
    const dx = xj - xi;
    const dy = yj - yi;
    const lenSq = dx * dx + dy * dy;
    if (lenSq > 0) {
      const t = ((lon - xi) * dx + (lat - yi) * dy) / lenSq;
      if (t >= -1e-12 && t <= 1 + 1e-12) {
        const px = xi + Math.max(0, Math.min(1, t)) * dx;
        const py = yi + Math.max(0, Math.min(1, t)) * dy;
        if ((lon - px) * (lon - px) + (lat - py) * (lat - py) <= 1e-22) {
          return true;
        }
      }
    }

    const intersect =
      yi > lat !== yj > lat &&
      lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

/** 计算点到多边形边界的最短水平距离（米）。 */
export function distanceToPolygonEdgeMeters(
  lon: number,
  lat: number,
  polygon: readonly LonLatCoord[],
): number {
  const ring = sanitizeRing(polygon);
  const n = ring.length;
  if (n < 2) return Infinity;

  const cosLat = Math.max(1e-6, Math.cos(lat * DEG2RAD));
  const mPerDegLat = MEAN_RADIUS_M * DEG2RAD;
  const mPerDegLon = mPerDegLat * cosLat;

  let minDistSq = Infinity;
  for (let i = 0; i < n; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    const ax = (a[0] - lon) * mPerDegLon;
    const ay = (a[1] - lat) * mPerDegLat;
    const bx = (b[0] - lon) * mPerDegLon;
    const by = (b[1] - lat) * mPerDegLat;

    const abx = bx - ax;
    const aby = by - ay;
    const abLenSq = abx * abx + aby * aby;
    let t = 0;
    if (abLenSq > 1e-12) {
      t = Math.max(0, Math.min(1, -(ax * abx + ay * aby) / abLenSq));
    }
    const cx = ax + t * abx;
    const cy = ay + t * aby;
    const dSq = cx * cx + cy * cy;
    if (dSq < minDistSq) minDistSq = dSq;
  }
  return Math.sqrt(minDistSq);
}

/** 计算多边形地理包围盒（度）。 */
export function computePolygonBounds(polygon: readonly LonLatCoord[]): TerrainBoundsDeg {
  const ring = sanitizeRing(polygon);
  if (ring.length === 0) {
    throw new Error('TerrainModification: cannot compute bounds for empty polygon');
  }
  let west = Infinity;
  let east = -Infinity;
  let south = Infinity;
  let north = -Infinity;
  for (const [lon, lat] of ring) {
    if (lon < west) west = lon;
    if (lon > east) east = lon;
    if (lat < south) south = lat;
    if (lat > north) north = lat;
  }
  return { west, south, east, north };
}

function signedArea2D(pts: readonly [number, number][]): number {
  let area = 0;
  for (let i = 0, n = pts.length; i < n; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    area += a[0] * b[1] - b[0] * a[1];
  }
  return area * 0.5;
}

function cross2D(ax: number, ay: number, bx: number, by: number, cx: number, cy: number): number {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

function pointInTriangle2D(
  px: number, py: number,
  ax: number, ay: number,
  bx: number, by: number,
  cx: number, cy: number,
): boolean {
  const c1 = cross2D(ax, ay, bx, by, px, py);
  const c2 = cross2D(bx, by, cx, cy, px, py);
  const c3 = cross2D(cx, cy, ax, ay, px, py);
  return c1 >= -1e-12 && c2 >= -1e-12 && c3 >= -1e-12;
}

/**
 * 耳切法（Ear-Clipping）对任意简单凸/凹多边形做二维三角剖分。
 * 返回逆时针绕序的三角形索引三元组数组 `[i0, i1, i2, ...]`。
 */
export function triangulatePolygon2D(polygon: readonly LonLatCoord[]): number[] {
  const ring = sanitizeRing(polygon);
  const n = ring.length;
  if (n < 3) return [];

  // 投影到局部切平面（米制），避免高纬纵横比扭曲
  let avgLon = 0;
  let avgLat = 0;
  for (const [lon, lat] of ring) {
    avgLon += lon;
    avgLat += lat;
  }
  avgLon /= n;
  avgLat /= n;
  const cosLat = Math.max(1e-6, Math.cos(avgLat * DEG2RAD));
  const mLat = MEAN_RADIUS_M * DEG2RAD;
  const mLon = mLat * cosLat;

  const pts: [number, number][] = ring.map(([lon, lat]) => [
    (lon - avgLon) * mLon,
    (lat - avgLat) * mLat,
  ]);

  const idxList: number[] = [];
  for (let i = 0; i < n; i++) idxList.push(i);
  if (signedArea2D(pts) < 0) {
    idxList.reverse();
  }

  const triangles: number[] = [];
  let guard = n * n + 10;

  while (idxList.length > 3 && guard-- > 0) {
    let earFound = false;
    const len = idxList.length;
    for (let i = 0; i < len; i++) {
      const prevIdx = idxList[(i - 1 + len) % len];
      const currIdx = idxList[i];
      const nextIdx = idxList[(i + 1) % len];

      const a = pts[prevIdx];
      const b = pts[currIdx];
      const c = pts[nextIdx];

      // 必须是凸角（CCW 左转）
      if (cross2D(a[0], a[1], b[0], b[1], c[0], c[1]) <= 1e-10) {
        continue;
      }

      let containsOther = false;
      for (let k = 0; k < len; k++) {
        const testIdx = idxList[k];
        if (testIdx === prevIdx || testIdx === currIdx || testIdx === nextIdx) continue;
        const p = pts[testIdx];
        if (pointInTriangle2D(p[0], p[1], a[0], a[1], b[0], b[1], c[0], c[1])) {
          containsOther = true;
          break;
        }
      }
      if (!containsOther) {
        triangles.push(prevIdx, currIdx, nextIdx);
        idxList.splice(i, 1);
        earFound = true;
        break;
      }
    }
    if (!earFound) {
      // 退化/微自交多边形兜底：切最大凸角避免死循环
      triangles.push(idxList[0], idxList[1], idxList[2]);
      idxList.splice(1, 1);
    }
  }

  if (idxList.length === 3) {
    triangles.push(idxList[0], idxList[1], idxList[2]);
  }
  return triangles;
}

/** 计算简单（凸或凹）多边形局部平面面积（m²）。 */
export function computePolygonAreaM2(polygon: readonly LonLatCoord[]): number {
  const ring = sanitizeRing(polygon);
  if (ring.length < 3) return 0;
  let avgLon = 0;
  let avgLat = 0;
  for (const [lon, lat] of ring) {
    avgLon += lon;
    avgLat += lat;
  }
  avgLon /= ring.length;
  avgLat /= ring.length;
  const cosLat = Math.max(1e-6, Math.cos(avgLat * DEG2RAD));
  const mLat = MEAN_RADIUS_M * DEG2RAD;
  const mLon = mLat * cosLat;
  const pts: [number, number][] = ring.map(([lon, lat]) => [
    (lon - avgLon) * mLon,
    (lat - avgLat) * mLat,
  ]);
  return Math.abs(signedArea2D(pts));
}

function safeSample(sampler: TerrainHeightSamplerFn, lon: number, lat: number): number {
  const h = sampler(lon, lat);
  return Number.isFinite(h) ? h : 0;
}

function normalize3(x: number, y: number, z: number): [number, number, number] {
  const len = Math.hypot(x, y, z);
  if (len < 1e-15) return [0, 0, 1];
  return [x / len, y / len, z / len];
}

function ecefPoint(lon: number, lat: number, heightMeters: number): { x: number; y: number; z: number } {
  const out: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight(lon, lat, heightMeters, out);
  return { x: out[0], y: out[1], z: out[2] };
}

/**
 * 构建凹/凸多边形地形开挖三维网格（侧壁 + 底部），并返回估算开挖面积与体积。
 */
export function buildExcavationMesh(
  polygon: readonly LonLatCoord[],
  depthMeters: number,
  sampleHeight: TerrainHeightSamplerFn,
  options?: ExcavationOptions,
): ExcavationMeshResult {
  if (typeof sampleHeight !== 'function') {
    throw new Error('buildExcavationMesh: sampleHeight callback is required');
  }
  if (!Number.isFinite(depthMeters) || depthMeters < 0) {
    throw new Error(`buildExcavationMesh: depthMeters must be finite and >= 0, got ${depthMeters}`);
  }
  const baseRing = sanitizeRing(polygon);
  if (baseRing.length < 3) {
    throw new Error('buildExcavationMesh: polygon requires at least 3 distinct vertices');
  }

  // 保证底面环按 CCW 排列，便于法线一致朝上/朝内
  let avgLon = 0;
  let avgLat = 0;
  for (const [lon, lat] of baseRing) {
    avgLon += lon;
    avgLat += lat;
  }
  avgLon /= baseRing.length;
  avgLat /= baseRing.length;
  const cosLat = Math.max(1e-6, Math.cos(avgLat * DEG2RAD));
  const mLat = MEAN_RADIUS_M * DEG2RAD;
  const mLon = mLat * cosLat;
  const local2d: [number, number][] = baseRing.map(([lon, lat]) => [
    (lon - avgLon) * mLon,
    (lat - avgLat) * mLat,
  ]);
  const ccwRing: LonLatCoord[] = signedArea2D(local2d) < 0 ? [...baseRing].reverse() : [...baseRing];

  const subdiv = Math.max(1, Math.floor(options?.edgeSubdivisions ?? 1));
  const ring: LonLatCoord[] = [];
  for (let i = 0; i < ccwRing.length; i++) {
    const a = ccwRing[i];
    const b = ccwRing[(i + 1) % ccwRing.length];
    for (let s = 0; s < subdiv; s++) {
      const t = s / subdiv;
      ring.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
    }
  }

  const ringTopHeights = ring.map(([lon, lat]) => safeSample(sampleHeight, lon, lat));
  const minSurface = Math.min(...ringTopHeights);
  const bottomHeight =
    options?.absoluteBottomHeight !== undefined && Number.isFinite(options.absoluteBottomHeight)
      ? options.absoluteBottomHeight
      : minSurface - depthMeters;

  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  // 1) 侧壁网格（每条边独立 4 顶点，法线指向坑内）
  const edgeLenM: number[] = [];
  let perimeter = 0;
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % ring.length];
    const len = Math.hypot((b[0] - a[0]) * mLon, (b[1] - a[1]) * mLat);
    edgeLenM.push(len);
    perimeter += len;
  }
  const safePerim = perimeter > 1e-6 ? perimeter : 1;

  let accU = 0;
  let wallTriCount = 0;
  for (let i = 0; i < ring.length; i++) {
    const next = (i + 1) % ring.length;
    const [lonA, latA] = ring[i];
    const [lonB, latB] = ring[next];
    const hTopA = Math.max(ringTopHeights[i], bottomHeight);
    const hTopB = Math.max(ringTopHeights[next], bottomHeight);

    const pTopA = ecefPoint(lonA, latA, hTopA);
    const pTopB = ecefPoint(lonB, latB, hTopB);
    const pBotA = ecefPoint(lonA, latA, bottomHeight);
    const pBotB = ecefPoint(lonB, latB, bottomHeight);

    // 边切向与坑底向下向量的叉积 → 指向坑内侧法线
    const ex = pTopB.x - pTopA.x;
    const ey = pTopB.y - pTopA.y;
    const ez = pTopB.z - pTopA.z;
    const dx = pBotA.x - pTopA.x;
    const dy = pBotA.y - pTopA.y;
    const dz = pBotA.z - pTopA.z;
    const [nx, ny, nz] = normalize3(
      ey * dz - ez * dy,
      ez * dx - ex * dz,
      ex * dy - ey * dx,
    );

    const u0 = accU / safePerim;
    accU += edgeLenM[i];
    const u1 = accU / safePerim;

    const base = positions.length / 3;
    positions.push(
      pTopA.x, pTopA.y, pTopA.z,
      pTopB.x, pTopB.y, pTopB.z,
      pBotB.x, pBotB.y, pBotB.z,
      pBotA.x, pBotA.y, pBotA.z,
    );
    for (let k = 0; k < 4; k++) normals.push(nx, ny, nz);
    uvs.push(u0, 1, u1, 1, u1, 0, u0, 0);

    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    wallTriCount += 2;
  }

  // 2) 底面网格（支持任意凹多边形耳切剖分）
  const bounds = computePolygonBounds(ring);
  const spanLon = Math.max(1e-9, bounds.east - bounds.west);
  const spanLat = Math.max(1e-9, bounds.north - bounds.south);
  const bottomBase = positions.length / 3;
  for (const [lon, lat] of ring) {
    const p = ecefPoint(lon, lat, bottomHeight);
    positions.push(p.x, p.y, p.z);
    const [nx, ny, nz] = normalize3(p.x, p.y, p.z);
    normals.push(nx, ny, nz);
    uvs.push((lon - bounds.west) / spanLon, (lat - bounds.south) / spanLat);
  }
  const bottomTris = triangulatePolygon2D(ring);
  for (let i = 0; i < bottomTris.length; i += 3) {
    indices.push(
      bottomBase + bottomTris[i],
      bottomBase + bottomTris[i + 1],
      bottomBase + bottomTris[i + 2],
    );
  }

  // 3) 面积与土方估算
  const cutFill = computeCutFill(ccwRing, bottomHeight, sampleHeight, { gridN: 32 });
  const areaM2 = computePolygonAreaM2(ccwRing);

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint32Array(indices),
    wallTriangleCount: wallTriCount,
    bottomTriangleCount: bottomTris.length / 3,
    areaM2,
    volumeM3: cutFill.cutVolumeM3,
    bottomHeightMeters: bottomHeight,
  };
}

/**
 * 地形压平管理器：维护多个压平多边形区并支持带平滑羽化的高程覆写与网格生成。
 */
export class TerrainFlattenManager {
  private readonly _regions = new Map<string, TerrainFlattenRegion>();

  /**
   * 区域表成员变化计数（`addRegion` / `removeRegion` / `clear` 各 +1；只改参数的
   * `setTargetHeight` / `setEnabled` 不计）。供按区域缓存派生数据的使用方（如
   * `terrain/TerrainHeightModifier` 的包围盒预筛表）判断缓存是否过期。
   */
  private _version = 0;

  /** 区域表成员变化计数（见 `_version`），只读。 */
  get version(): number {
    return this._version;
  }

  addRegion(region: TerrainFlattenRegion): void {
    if (!region || !region.id) {
      throw new Error('TerrainFlattenManager: region.id is required');
    }
    if (!Number.isFinite(region.targetHeight)) {
      throw new Error(`TerrainFlattenManager: targetHeight must be finite, got ${region.targetHeight}`);
    }
    const ring = sanitizeRing(region.polygon);
    if (ring.length < 3) {
      throw new Error('TerrainFlattenManager: polygon requires at least 3 vertices');
    }
    const feather = region.featherMeters ?? 0;
    if (!Number.isFinite(feather) || feather < 0) {
      throw new Error(`TerrainFlattenManager: featherMeters must be >= 0, got ${feather}`);
    }
    this._regions.set(region.id, {
      id: region.id,
      polygon: ring,
      targetHeight: region.targetHeight,
      featherMeters: feather,
      enabled: region.enabled ?? true,
    });
    this._version++;
  }

  removeRegion(id: string): boolean {
    const removed = this._regions.delete(id);
    if (removed) this._version++;
    return removed;
  }

  setTargetHeight(id: string, targetHeight: number): boolean {
    const r = this._regions.get(id);
    if (!r) return false;
    if (!Number.isFinite(targetHeight)) {
      throw new Error(`TerrainFlattenManager: targetHeight must be finite, got ${targetHeight}`);
    }
    r.targetHeight = targetHeight;
    return true;
  }

  setEnabled(id: string, enabled: boolean): boolean {
    const r = this._regions.get(id);
    if (!r) return false;
    r.enabled = enabled;
    return true;
  }

  listRegions(): TerrainFlattenRegion[] {
    return Array.from(this._regions.values());
  }

  clear(): void {
    if (this._regions.size > 0) this._version++;
    this._regions.clear();
  }

  /**
   * 结合全部激活压平区域计算修改后高程：
   * - 位于压平多边形内部：直接返回 `targetHeight`；
   * - 位于外部但距离边界 `< featherMeters`：采用 Hermite Smoothstep 与原始高程平滑混合；
   * - 区域外：原样返回 `baseSampler(lon, lat)`。
   */
  sampleModifiedHeight(
    lonDeg: number,
    latDeg: number,
    baseSampler: TerrainHeightSamplerFn,
  ): number {
    const baseH = safeSample(baseSampler, lonDeg, latDeg);
    let h = baseH;
    for (const r of this._regions.values()) {
      if (r.enabled === false) continue;
      if (pointInPolygon2D(lonDeg, latDeg, r.polygon)) {
        h = r.targetHeight;
        continue;
      }
      const feather = r.featherMeters ?? 0;
      if (feather > 0) {
        const dist = distanceToPolygonEdgeMeters(lonDeg, latDeg, r.polygon);
        if (dist < feather) {
          const t = Math.max(0, Math.min(1, dist / feather));
          const smooth = t * t * (3 - 2 * t);
          h = r.targetHeight + (h - r.targetHeight) * smooth;
        }
      }
    }
    return h;
  }

  /** 为指定区域生成带羽化过渡的压平地形表面网格（归一化 ECEF）。 */
  buildFlattenedSurfaceMesh(
    regionId: string,
    baseSampler: TerrainHeightSamplerFn,
    gridResolution: number = 24,
  ): FlattenedSurfaceMesh {
    const region = this._regions.get(regionId);
    if (!region) {
      throw new Error(`TerrainFlattenManager: region "${regionId}" not found`);
    }
    const n = Math.max(2, Math.min(128, Math.floor(gridResolution)));
    const rawBounds = computePolygonBounds(region.polygon);
    const padDeg = ((region.featherMeters ?? 0) * 1.2) / (MEAN_RADIUS_M * DEG2RAD);
    const bounds: TerrainBoundsDeg = {
      west: rawBounds.west - padDeg,
      east: rawBounds.east + padDeg,
      south: rawBounds.south - padDeg,
      north: rawBounds.north + padDeg,
    };

    const positions = new Float32Array(n * n * 3);
    const normals = new Float32Array(n * n * 3);
    const uvs = new Float32Array(n * n * 2);
    const indices = new Uint32Array((n - 1) * (n - 1) * 6);

    for (let iy = 0; iy < n; iy++) {
      const v = iy / (n - 1);
      const lat = bounds.south + (bounds.north - bounds.south) * v;
      for (let ix = 0; ix < n; ix++) {
        const u = ix / (n - 1);
        const lon = bounds.west + (bounds.east - bounds.west) * u;
        const h = this.sampleModifiedHeight(lon, lat, baseSampler);
        const p = ecefPoint(lon, lat, h);
        const idx = iy * n + ix;
        positions[idx * 3] = p.x;
        positions[idx * 3 + 1] = p.y;
        positions[idx * 3 + 2] = p.z;
        const [nx, ny, nz] = normalize3(p.x, p.y, p.z);
        normals[idx * 3] = nx;
        normals[idx * 3 + 1] = ny;
        normals[idx * 3 + 2] = nz;
        uvs[idx * 2] = u;
        uvs[idx * 2 + 1] = v;
      }
    }

    let pIdx = 0;
    for (let iy = 0; iy < n - 1; iy++) {
      for (let ix = 0; ix < n - 1; ix++) {
        const a = iy * n + ix;
        const b = a + 1;
        const c = (iy + 1) * n + ix;
        const d = c + 1;
        indices[pIdx++] = a;
        indices[pIdx++] = b;
        indices[pIdx++] = d;
        indices[pIdx++] = a;
        indices[pIdx++] = d;
        indices[pIdx++] = c;
      }
    }

    return { positions, normals, uvs, indices, nx: n, ny: n };
  }
}

/**
 * 土方填挖方分析（Cut & Fill）：在凹/凸多边形内精细网格积分计算挖方、填方与净土方体积。
 */
export function computeCutFill(
  polygon: readonly LonLatCoord[],
  targetHeight: number,
  sampleHeight: TerrainHeightSamplerFn,
  options?: CutFillOptions,
): CutFillResult {
  if (!Number.isFinite(targetHeight)) {
    throw new Error(`computeCutFill: targetHeight must be finite, got ${targetHeight}`);
  }
  if (typeof sampleHeight !== 'function') {
    throw new Error('computeCutFill: sampleHeight callback is required');
  }
  const ring = sanitizeRing(polygon);
  if (ring.length < 3) {
    throw new Error('computeCutFill: polygon requires at least 3 distinct vertices');
  }

  const gridN = Math.max(4, Math.min(256, Math.floor(options?.gridN ?? 48)));
  const bounds = computePolygonBounds(ring);
  const dLon = (bounds.east - bounds.west) / gridN;
  const dLat = (bounds.north - bounds.south) / gridN;
  const diffGrid = new Float32Array(gridN * gridN);
  diffGrid.fill(Number.NaN);

  const mPerDegLat = MEAN_RADIUS_M * DEG2RAD;
  const cellHeightM = Math.abs(dLat) * mPerDegLat;

  let cutVolumeM3 = 0;
  let fillVolumeM3 = 0;
  let cutAreaM2 = 0;
  let fillAreaM2 = 0;
  let totalAreaM2 = 0;
  let minH = Infinity;
  let maxH = -Infinity;
  let sumH = 0;
  let count = 0;

  for (let iy = 0; iy < gridN; iy++) {
    const lat = bounds.south + (iy + 0.5) * dLat;
    const cellWidthM = Math.abs(dLon) * mPerDegLat * Math.max(1e-6, Math.cos(lat * DEG2RAD));
    const cellAreaM2 = cellWidthM * cellHeightM;

    for (let ix = 0; ix < gridN; ix++) {
      const lon = bounds.west + (ix + 0.5) * dLon;
      if (!pointInPolygon2D(lon, lat, ring)) continue;

      const h = safeSample(sampleHeight, lon, lat);
      const diff = h - targetHeight;
      diffGrid[iy * gridN + ix] = diff;

      count++;
      sumH += h;
      if (h < minH) minH = h;
      if (h > maxH) maxH = h;
      totalAreaM2 += cellAreaM2;

      if (diff > 0) {
        cutAreaM2 += cellAreaM2;
        cutVolumeM3 += diff * cellAreaM2;
      } else if (diff < 0) {
        fillAreaM2 += cellAreaM2;
        fillVolumeM3 += -diff * cellAreaM2;
      }
    }
  }

  return {
    cutVolumeM3,
    fillVolumeM3,
    netVolumeM3: cutVolumeM3 - fillVolumeM3,
    cutAreaM2,
    fillAreaM2,
    totalAreaM2,
    minHeight: count > 0 ? minH : 0,
    maxHeight: count > 0 ? maxH : 0,
    meanHeight: count > 0 ? sumH / count : 0,
    targetHeight,
    sampleCount: count,
    bounds,
    gridN,
    diffGrid,
  };
}

/**
 * 地形衍生因子全景计算：
 * 坡度（Horn 3×3）、坡向、局部粗糙度、地形崎岖率（TRI）、地形湿润指数（TWI）、曲率与山脊/山谷线提取。
 */
export function computeTerrainFactors(
  bounds: TerrainBoundsDeg,
  nx: number,
  ny: number,
  sampleHeight: TerrainHeightSamplerFn,
): TerrainFactorsResult {
  if (!Number.isFinite(nx) || !Number.isFinite(ny) || nx < 3 || ny < 3) {
    throw new Error(`computeTerrainFactors: nx and ny must be >= 3, got (${nx}, ${ny})`);
  }
  if (bounds.east <= bounds.west || bounds.north <= bounds.south) {
    throw new Error('computeTerrainFactors: invalid bounds (east<=west or north<=south)');
  }
  const cols = Math.floor(nx);
  const rows = Math.floor(ny);
  const total = cols * rows;

  const heights = new Float32Array(total);
  const slopeDeg = new Float32Array(total);
  const aspectDeg = new Float32Array(total);
  const roughness = new Float32Array(total);
  const tri = new Float32Array(total);
  const twi = new Float32Array(total);
  const curvature = new Float32Array(total);
  const ridgeValleyMask = new Int8Array(total);

  const dLon = (bounds.east - bounds.west) / (cols - 1);
  const dLat = (bounds.north - bounds.south) / (rows - 1);

  for (let iy = 0; iy < rows; iy++) {
    const lat = bounds.south + iy * dLat;
    for (let ix = 0; ix < cols; ix++) {
      const lon = bounds.west + ix * dLon;
      heights[iy * cols + ix] = safeSample(sampleHeight, lon, lat);
    }
  }

  const mPerDegLat = MEAN_RADIUS_M * DEG2RAD;
  const dyM = Math.max(1e-3, dLat * mPerDegLat);

  const hAt = (x: number, y: number): number => {
    const cx = Math.max(0, Math.min(cols - 1, x));
    const cy = Math.max(0, Math.min(rows - 1, y));
    return heights[cy * cols + cx];
  };

  // D8 汇流累积量（从高到低拓扑排序，用于 TWI）
  const order = new Int32Array(total);
  for (let i = 0; i < total; i++) order[i] = i;
  order.sort((a, b) => heights[b] - heights[a]);
  const flowAcc = new Float32Array(total);
  flowAcc.fill(1);

  const nbrDx = [-1, 0, 1, -1, 1, -1, 0, 1];
  const nbrDy = [-1, -1, -1, 0, 0, 1, 1, 1];
  const nbrDist = [Math.SQRT2, 1, Math.SQRT2, 1, 1, Math.SQRT2, 1, Math.SQRT2];

  for (let k = 0; k < total; k++) {
    const idx = order[k];
    const ix = idx % cols;
    const iy = (idx - ix) / cols;
    const hc = heights[idx];
    let bestDrop = 0;
    let bestTarget = -1;
    for (let d = 0; d < 8; d++) {
      const tx = ix + nbrDx[d];
      const ty = iy + nbrDy[d];
      if (tx < 0 || tx >= cols || ty < 0 || ty >= rows) continue;
      const tIdx = ty * cols + tx;
      const drop = (hc - heights[tIdx]) / nbrDist[d];
      if (drop > bestDrop) {
        bestDrop = drop;
        bestTarget = tIdx;
      }
    }
    if (bestTarget >= 0) {
      flowAcc[bestTarget] += flowAcc[idx];
    }
  }

  for (let iy = 0; iy < rows; iy++) {
    const lat = bounds.south + iy * dLat;
    const dxM = Math.max(1e-3, dLon * mPerDegLat * Math.max(1e-6, Math.cos(lat * DEG2RAD)));

    for (let ix = 0; ix < cols; ix++) {
      const idx = iy * cols + ix;
      const z1 = hAt(ix - 1, iy + 1); // NW
      const z2 = hAt(ix, iy + 1);     // N
      const z3 = hAt(ix + 1, iy + 1); // NE
      const z4 = hAt(ix - 1, iy);     // W
      const z5 = hAt(ix, iy);         // C
      const z6 = hAt(ix + 1, iy);     // E
      const z7 = hAt(ix - 1, iy - 1); // SW
      const z8 = hAt(ix, iy - 1);     // S
      const z9 = hAt(ix + 1, iy - 1); // SE

      // Horn 3×3 梯度（x 向东正，y 向北正）
      const dzdx = ((z3 + 2 * z6 + z9) - (z1 + 2 * z4 + z7)) / (8 * dxM);
      const dzdy = ((z1 + 2 * z2 + z3) - (z7 + 2 * z8 + z9)) / (8 * dyM);
      const grad = Math.hypot(dzdx, dzdy);
      const slopeRad = Math.atan(grad);
      slopeDeg[idx] = slopeRad * RAD2DEG;

      // 坡向：最陡下坡方向 (-dzdx, -dzdy)，顺时针正北 0° → 东 90° → 南 180° → 西 270°
      if (grad < 1e-8) {
        aspectDeg[idx] = -1;
      } else {
        let az = Math.atan2(-dzdx, -dzdy) * RAD2DEG;
        if (az < 0) az += 360;
        aspectDeg[idx] = az;
      }

      // 粗糙度 & TRI（8 邻域均方根高差）
      const ring8 = [z1, z2, z3, z4, z6, z7, z8, z9];
      let minV = z5;
      let maxV = z5;
      let sumSq = 0;
      for (let i = 0; i < 8; i++) {
        const v = ring8[i];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
        const diff = v - z5;
        sumSq += diff * diff;
      }
      roughness[idx] = maxV - minV;
      tri[idx] = Math.sqrt(sumSq / 8);

      // TWI = ln( specificCatchmentArea / max(tan(slope), 1e-3) )
      const cellSize = Math.sqrt(dxM * dyM);
      const specificArea = flowAcc[idx] * cellSize;
      const tanSlope = Math.max(1e-3, grad);
      twi[idx] = Math.log(specificArea / tanSlope);

      // 局部拉普拉斯曲率（正=凸起山脊，负=凹陷山谷）
      const d2x = (z4 - 2 * z5 + z6) / (dxM * dxM);
      const d2y = (z8 - 2 * z5 + z2) / (dyM * dyM);
      const curv = -(d2x + d2y);
      curvature[idx] = curv;
    }
  }

  // 根据曲率标准差动态阈值提取山脊(1) / 山谷(-1)
  let sumCurvSq = 0;
  for (let i = 0; i < total; i++) sumCurvSq += curvature[i] * curvature[i];
  const rmsCurv = Math.sqrt(sumCurvSq / total);
  const thresh = Math.max(1e-7, rmsCurv * 0.65);
  for (let i = 0; i < total; i++) {
    if (curvature[i] > thresh) ridgeValleyMask[i] = 1;
    else if (curvature[i] < -thresh) ridgeValleyMask[i] = -1;
    else ridgeValleyMask[i] = 0;
  }

  return {
    nx: cols,
    ny: rows,
    bounds,
    heights,
    slopeDeg,
    aspectDeg,
    roughness,
    tri,
    twi,
    curvature,
    ridgeValleyMask,
  };
}

/**
 * Marching Squares 等高线提取器：从规则高程格网提取指定高程间距的等高线线段与连续折线。
 */
export function extractContours(
  heights: ArrayLike<number>,
  nx: number,
  ny: number,
  bounds: TerrainBoundsDeg,
  intervalMeters: number,
): ContourLevel[] {
  if (!Number.isFinite(intervalMeters) || intervalMeters <= 0) {
    throw new Error(`extractContours: intervalMeters must be > 0, got ${intervalMeters}`);
  }
  const cols = Math.floor(nx);
  const rows = Math.floor(ny);
  if (cols < 2 || rows < 2 || heights.length < cols * rows) {
    throw new Error('extractContours: invalid grid dimensions or height buffer');
  }

  let minH = Infinity;
  let maxH = -Infinity;
  for (let i = 0; i < cols * rows; i++) {
    const v = heights[i];
    if (!Number.isFinite(v)) continue;
    if (v < minH) minH = v;
    if (v > maxH) maxH = v;
  }
  if (!Number.isFinite(minH) || maxH <= minH) return [];

  const dLon = (bounds.east - bounds.west) / (cols - 1);
  const dLat = (bounds.north - bounds.south) / (rows - 1);
  const startLevel = Math.ceil(minH / intervalMeters) * intervalMeters;
  const levels: ContourLevel[] = [];

  // 16 种 Marching Squares 边对表：0=底(SW-SE), 1=右(SE-NE), 2=顶(NE-NW), 3=左(NW-SW)
  const TABLE: ReadonlyArray<ReadonlyArray<[number, number]>> = [
    [],
    [[3, 0]],
    [[0, 1]],
    [[3, 1]],
    [[1, 2]],
    [[3, 2], [0, 1]],
    [[0, 2]],
    [[3, 2]],
    [[2, 3]],
    [[0, 2]],
    [[0, 3], [1, 2]],
    [[1, 2]],
    [[1, 3]],
    [[0, 1]],
    [[3, 0]],
    [],
  ];

  const interpEdge = (
    edge: number,
    ix: number,
    iy: number,
    vSW: number,
    vSE: number,
    vNE: number,
    vNW: number,
    level: number,
  ): LonLatCoord => {
    const lon0 = bounds.west + ix * dLon;
    const lon1 = bounds.west + (ix + 1) * dLon;
    const lat0 = bounds.south + iy * dLat;
    const lat1 = bounds.south + (iy + 1) * dLat;
    const frac = (a: number, b: number) => {
      const denom = b - a;
      if (Math.abs(denom) < 1e-12) return 0.5;
      return Math.max(0, Math.min(1, (level - a) / denom));
    };
    switch (edge) {
      case 0: return [lon0 + (lon1 - lon0) * frac(vSW, vSE), lat0];
      case 1: return [lon1, lat0 + (lat1 - lat0) * frac(vSE, vNE)];
      case 2: return [lon0 + (lon1 - lon0) * frac(vNW, vNE), lat1];
      case 3: return [lon0, lat0 + (lat1 - lat0) * frac(vSW, vNW)];
      default: return [lon0, lat0];
    }
  };

  for (let elev = startLevel; elev < maxH; elev += intervalMeters) {
    const segments: Array<[LonLatCoord, LonLatCoord]> = [];
    for (let iy = 0; iy < rows - 1; iy++) {
      for (let ix = 0; ix < cols - 1; ix++) {
        const vSW = heights[iy * cols + ix];
        const vSE = heights[iy * cols + (ix + 1)];
        const vNW = heights[(iy + 1) * cols + ix];
        const vNE = heights[(iy + 1) * cols + (ix + 1)];
        const code =
          (vSW >= elev ? 1 : 0) |
          (vSE >= elev ? 2 : 0) |
          (vNE >= elev ? 4 : 0) |
          (vNW >= elev ? 8 : 0);
        const pairs = TABLE[code];
        for (let p = 0; p < pairs.length; p++) {
          const [e0, e1] = pairs[p];
          const p0 = interpEdge(e0, ix, iy, vSW, vSE, vNE, vNW, elev);
          const p1 = interpEdge(e1, ix, iy, vSW, vSE, vNE, vNW, elev);
          segments.push([p0, p1]);
        }
      }
    }
    if (segments.length > 0) {
      levels.push({
        elevation: Math.round(elev * 1e6) / 1e6,
        segments,
        polylines: stitchSegments(segments),
      });
    }
  }
  return levels;
}

function stitchSegments(segments: ReadonlyArray<[LonLatCoord, LonLatCoord]>): Array<LonLatCoord[]> {
  const used = new Uint8Array(segments.length);
  const epsSq = 1e-16;
  const same = (a: LonLatCoord, b: LonLatCoord) =>
    (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) <= epsSq;

  const chains: Array<LonLatCoord[]> = [];
  for (let i = 0; i < segments.length; i++) {
    if (used[i]) continue;
    used[i] = 1;
    const chain: LonLatCoord[] = [segments[i][0], segments[i][1]];

    let extended = true;
    while (extended) {
      extended = false;
      const head = chain[0];
      const tail = chain[chain.length - 1];
      for (let j = 0; j < segments.length; j++) {
        if (used[j]) continue;
        const [a, b] = segments[j];
        if (same(tail, a)) {
          chain.push(b);
          used[j] = 1;
          extended = true;
          break;
        }
        if (same(tail, b)) {
          chain.push(a);
          used[j] = 1;
          extended = true;
          break;
        }
        if (same(head, b)) {
          chain.unshift(a);
          used[j] = 1;
          extended = true;
          break;
        }
        if (same(head, a)) {
          chain.unshift(b);
          used[j] = 1;
          extended = true;
          break;
        }
      }
    }
    chains.push(chain);
  }
  return chains;
}

/**
 * 地形高程夸张变换：`referenceHeight + (height - referenceHeight) * exaggeration`。
 */
export function applyTerrainExaggeration(
  heightMeters: number,
  exaggeration: number,
  referenceHeight: number = 0,
): number {
  if (!Number.isFinite(heightMeters)) return 0;
  if (!Number.isFinite(exaggeration) || exaggeration < 0) {
    throw new Error(`applyTerrainExaggeration: exaggeration must be finite and >= 0, got ${exaggeration}`);
  }
  const ref = Number.isFinite(referenceHeight) ? referenceHeight : 0;
  return ref + (heightMeters - ref) * exaggeration;
}

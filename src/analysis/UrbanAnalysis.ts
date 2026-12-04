import { SunPosition } from '../scene/SunPosition';
import { JulianDate } from '../math/JulianDate';
import { Measure } from './Measure';
import { pointInPolygon2D, type LonLatCoord } from './TerrainModification';

export interface GeoPoint3D {
  lon: number;
  lat: number;
  height: number;
}

export interface BearingResult {
  /** 正北顺时针初始方位角（0..360°）。 */
  azimuthDeg: number;
  /** 反向方位角（0..360°）。 */
  reverseAzimuthDeg: number;
  quadrant: 'NE' | 'SE' | 'SW' | 'NW';
  /** 球面大圆距离（米）。 */
  distanceMeters: number;
}

export interface TriangleMeasureResult {
  /** 空间斜距（米）。 */
  slopeDistanceM: number;
  /** 水平投影距离（米）。 */
  horizontalDistanceM: number;
  /** 高差 p2.height - p1.height（米）。 */
  heightDiffM: number;
  /** 仰角/俯角（度，向上为正）。 */
  pitchDeg: number;
}

export interface LineOfSightSample {
  lon: number;
  lat: number;
  terrainHeight: number;
  rayHeight: number;
  distanceM: number;
  ratio: number;
  occluded: boolean;
}

export interface LineOfSightResult {
  visible: boolean;
  totalDistanceM: number;
  firstObstruction: {
    lon: number;
    lat: number;
    height: number;
    distanceM: number;
    ratio: number;
  } | null;
  visibleSegments: Array<[GeoPoint3D, GeoPoint3D]>;
  occludedSegments: Array<[GeoPoint3D, GeoPoint3D]>;
  profile: LineOfSightSample[];
}

export interface BuildingFootprintRecord {
  id: string;
  lon: number;
  lat: number;
  baseHeight: number;
  topHeight: number;
}

export interface HeightRestrictionViolation {
  id: string;
  topHeight: number;
  exceedMeters: number;
}

export interface HeightRestrictionResult {
  limitHeightMeters: number;
  totalChecked: number;
  passCount: number;
  violations: HeightRestrictionViolation[];
}

export interface SunshineOptions {
  /** 起始当地时间小时（0..24）。Default: 8 */
  startHour?: number;
  /** 结束当地时间小时（0..24）。Default: 16 */
  endHour?: number;
  /** 采样步长（分钟）。Default: 30 */
  stepMinutes?: number;
  /** 障碍物遮挡回调：给定测点与局部 ENU 太阳单位向量 `(east, north, up)`，返回是否被遮挡。 */
  isOccluded?: (point: GeoPoint3D, sunEnu: [number, number, number]) => boolean;
}

export interface SunshinePointResult {
  point: GeoPoint3D;
  sunlitHours: number;
  totalHours: number;
  sunlitRatio: number;
}

export interface OpennessOptions {
  /** 方位角采样数（默认 16）。 */
  azimuthSteps?: number;
  /** 仰角采样数（默认 9，从 5° 到 85°）。 */
  elevationSteps?: number;
}

export interface OpennessResult {
  /** 天空开敞度 SVF ∈ [0, 1]（1 = 全无遮挡，0 = 完全封顶）。 */
  svf: number;
  /** 可见天空射线占比 ∈ [0, 1]。 */
  visibleSkyRatio: number;
  /** 各方位角的最大遮挡仰角（度，长度 = azimuthSteps）。 */
  horizonProfileDeg: number[];
}

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const MEAN_RADIUS_M = Measure.MEAN_RADIUS;

/**
 * 方位角与大圆距离量测（0°=正北、90°=正东、180°=正南、270°=正西）。
 */
export function computeBearing(from: LonLatCoord, to: LonLatCoord): BearingResult {
  const lat1 = from[1] * DEG2RAD;
  const lat2 = to[1] * DEG2RAD;
  const dLat = (to[1] - from[1]) * DEG2RAD;
  const dLon = (to[0] - from[0]) * DEG2RAD;

  const y = Math.sin(dLon) * Math.cos(lat2);
  const x = Math.cos(lat1) * Math.sin(lat2) - Math.sin(lat1) * Math.cos(lat2) * Math.cos(dLon);
  const azimuthDeg = (Math.atan2(y, x) * RAD2DEG + 360) % 360;
  const reverseAzimuthDeg = (azimuthDeg + 180) % 360;

  let quadrant: 'NE' | 'SE' | 'SW' | 'NW' = 'NE';
  if (azimuthDeg >= 0 && azimuthDeg < 90) quadrant = 'NE';
  else if (azimuthDeg >= 90 && azimuthDeg < 180) quadrant = 'SE';
  else if (azimuthDeg >= 180 && azimuthDeg < 270) quadrant = 'SW';
  else quadrant = 'NW';

  const h =
    Math.sin(dLat * 0.5) ** 2 +
    Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLon * 0.5) ** 2;
  const distanceMeters = 2 * MEAN_RADIUS_M * Math.asin(Math.min(1, Math.sqrt(h)));

  return { azimuthDeg, reverseAzimuthDeg, quadrant, distanceMeters };
}

/**
 * 三角量测：同步解算两点空间斜距、水平距、高差与仰俯角（严格满足勾股定理）。
 */
export function computeTriangleMeasure(p1: GeoPoint3D, p2: GeoPoint3D): TriangleMeasureResult {
  const { distanceMeters: horizontalDistanceM } = computeBearing([p1.lon, p1.lat], [p2.lon, p2.lat]);
  const heightDiffM = p2.height - p1.height;
  const slopeDistanceM = Math.hypot(horizontalDistanceM, heightDiffM);
  const pitchDeg = slopeDistanceM > 1e-9 ? Math.atan2(heightDiffM, horizontalDistanceM) * RAD2DEG : 0;
  return { slopeDistanceM, horizontalDistanceM, heightDiffM, pitchDeg };
}

/**
 * 两点通视分析（Line of Sight）：沿视线采样地形高程，返回通视结论、首个遮挡点及绿/红分段。
 */
export function computeLineOfSight(
  observer: GeoPoint3D,
  target: GeoPoint3D,
  sampleHeight: (lonDeg: number, latDeg: number) => number,
  options?: { samples?: number; curvatureCorrection?: boolean },
): LineOfSightResult {
  const n = Math.max(4, Math.min(1024, Math.floor(options?.samples ?? 64)));
  const useCurv = options?.curvatureCorrection ?? false;
  const totalDistanceM = computeBearing([observer.lon, observer.lat], [target.lon, target.lat]).distanceMeters;

  const profile: LineOfSightSample[] = [];
  let firstObstruction: LineOfSightResult['firstObstruction'] = null;
  let blocked = false;

  for (let i = 0; i <= n; i++) {
    const ratio = i / n;
    const lon = observer.lon + (target.lon - observer.lon) * ratio;
    const lat = observer.lat + (target.lat - observer.lat) * ratio;
    const distM = totalDistanceM * ratio;
    let rayHeight = observer.height + (target.height - observer.height) * ratio;
    if (useCurv && totalDistanceM > 1) {
      // 地球曲率下沉修正
      const d1 = distM;
      const d2 = totalDistanceM - distM;
      rayHeight -= (d1 * d2) / (2 * MEAN_RADIUS_M);
    }

    const rawH = sampleHeight(lon, lat);
    const terrainHeight = Number.isFinite(rawH) ? rawH : 0;
    const hitNow = i > 0 && i < n && terrainHeight > rayHeight + 1e-4;
    if (hitNow && !blocked) {
      blocked = true;
      firstObstruction = { lon, lat, height: terrainHeight, distanceM: distM, ratio };
    }

    profile.push({
      lon,
      lat,
      terrainHeight,
      rayHeight,
      distanceM: distM,
      ratio,
      occluded: blocked,
    });
  }

  const visibleSegments: Array<[GeoPoint3D, GeoPoint3D]> = [];
  const occludedSegments: Array<[GeoPoint3D, GeoPoint3D]> = [];
  if (!firstObstruction) {
    visibleSegments.push([observer, target]);
  } else {
    const hitPt: GeoPoint3D = {
      lon: firstObstruction.lon,
      lat: firstObstruction.lat,
      height: firstObstruction.height,
    };
    visibleSegments.push([observer, hitPt]);
    occludedSegments.push([hitPt, target]);
  }

  return {
    visible: !firstObstruction,
    totalDistanceM,
    firstObstruction,
    visibleSegments,
    occludedSegments,
    profile,
  };
}

/**
 * 城市规划控高分析：检测指定区域内所有超出限高面的建筑及超限高度。
 */
export function computeHeightRestriction(
  buildings: readonly BuildingFootprintRecord[],
  limitHeightMeters: number,
  polygon?: readonly LonLatCoord[],
): HeightRestrictionResult {
  if (!Number.isFinite(limitHeightMeters)) {
    throw new Error(`computeHeightRestriction: limitHeightMeters must be finite, got ${limitHeightMeters}`);
  }
  let totalChecked = 0;
  let passCount = 0;
  const violations: HeightRestrictionViolation[] = [];

  for (const b of buildings) {
    if (polygon && polygon.length >= 3 && !pointInPolygon2D(b.lon, b.lat, polygon)) {
      continue;
    }
    totalChecked++;
    if (b.topHeight > limitHeightMeters) {
      violations.push({
        id: b.id,
        topHeight: b.topHeight,
        exceedMeters: b.topHeight - limitHeightMeters,
      });
    } else {
      passCount++;
    }
  }

  return { limitHeightMeters, totalChecked, passCount, violations };
}

/** 将太阳 ECEF 方向（`SunPosition.computeSunDirection` 返回 `[x,y,z]` 太阳→地球）转换为指定经纬度的局部 ENU 单位向量。 */
function sunDirectionToLocalEnu(lonDeg: number, latDeg: number, date: Date): [number, number, number] {
  const jd = JulianDate.fromDate(date);
  // SunPosition.computeSunDirection 返回 [x, y, z] 太阳→地球 方向，取反得到 地表→太阳 向量
  const [s2eX, s2eY, s2eZ] = SunPosition.computeSunDirection(jd);
  const sx = -s2eX;
  const sy = -s2eY;
  const sz = -s2eZ;
  const mag = Math.hypot(sx, sy, sz) || 1;
  const ux = sx / mag;
  const uy = sy / mag;
  const uz = sz / mag;

  const lon = lonDeg * DEG2RAD;
  const lat = latDeg * DEG2RAD;
  const east = -Math.sin(lon) * ux + Math.cos(lon) * uy;
  const north =
    -Math.sin(lat) * Math.cos(lon) * ux -
    Math.sin(lat) * Math.sin(lon) * uy +
    Math.cos(lat) * uz;
  const up =
    Math.cos(lat) * Math.cos(lon) * ux +
    Math.cos(lat) * Math.sin(lon) * uy +
    Math.sin(lat) * uz;
  return [east, north, up];
}

/**
 * 日照时长与阴影覆盖分析：在给定日期的时间窗口内逐时段采样太阳高度角与障碍物遮挡。
 */
export function computeSunshineAnalysis(
  points: readonly GeoPoint3D[],
  dateUtc: Date,
  options?: SunshineOptions,
): SunshinePointResult[] {
  const startH = Math.max(0, Math.min(23.5, options?.startHour ?? 8));
  const endH = Math.max(startH + 0.5, Math.min(24, options?.endHour ?? 16));
  const stepMin = Math.max(5, Math.min(120, options?.stepMinutes ?? 30));
  const stepHours = stepMin / 60;
  const isOccluded = options?.isOccluded ?? (() => false);

  const year = dateUtc.getUTCFullYear();
  const month = dateUtc.getUTCMonth();
  const day = dateUtc.getUTCDate();
  const totalHours = endH - startH;

  return points.map((pt) => {
    // 经度近似地方时偏移（东八区 120°E 减 8 小时转 UTC）
    const tzOffsetHours = pt.lon / 15;
    let sunlitHours = 0;

    for (let h = startH + stepHours * 0.5; h < endH; h += stepHours) {
      const utcHour = h - tzOffsetHours;
      const sampleMs = Date.UTC(year, month, day, 0, 0, 0) + utcHour * 3600_000;
      const sunEnu = sunDirectionToLocalEnu(pt.lon, pt.lat, new Date(sampleMs));
      // 太阳在地平线以上且无障碍遮挡即计入有效日照
      if (sunEnu[2] > 0.02 && !isOccluded(pt, sunEnu)) {
        sunlitHours += stepHours;
      }
    }

    const clampedSun = Math.min(totalHours, sunlitHours);
    return {
      point: pt,
      sunlitHours: clampedSun,
      totalHours,
      sunlitRatio: totalHours > 0 ? clampedSun / totalHours : 0,
    };
  });
}

/**
 * 天空开敞度（Sky View Factor, SVF）分析：
 * 按方位角 × 仰角半球立体角加权采样，评估建筑峡谷或广场的天空可见比例。
 */
export function computeOpenness(
  observer: GeoPoint3D,
  isRayBlocked: (observer: GeoPoint3D, rayEnu: [number, number, number]) => boolean,
  options?: OpennessOptions,
): OpennessResult {
  const azSteps = Math.max(4, Math.min(72, Math.floor(options?.azimuthSteps ?? 16)));
  const elSteps = Math.max(3, Math.min(36, Math.floor(options?.elevationSteps ?? 9)));

  let visibleWeight = 0;
  let totalWeight = 0;
  let visibleCount = 0;
  const totalRays = azSteps * elSteps;
  const horizonProfileDeg: number[] = [];

  for (let ia = 0; ia < azSteps; ia++) {
    const az = (ia / azSteps) * Math.PI * 2;
    let maxBlockedElDeg = 0;

    for (let ie = 0; ie < elSteps; ie++) {
      const el = ((ie + 0.5) / elSteps) * (Math.PI * 0.5);
      const cosEl = Math.cos(el);
      const sinEl = Math.sin(el);
      const rayEnu: [number, number, number] = [
        Math.sin(az) * cosEl,
        Math.cos(az) * cosEl,
        sinEl,
      ];
      // 朗伯余弦加权立体角权重 sin(el) * cos(el)
      const w = Math.max(1e-4, sinEl * cosEl);
      totalWeight += w;
      if (isRayBlocked(observer, rayEnu)) {
        const deg = el * RAD2DEG;
        if (deg > maxBlockedElDeg) maxBlockedElDeg = deg;
      } else {
        visibleWeight += w;
        visibleCount++;
      }
    }
    horizonProfileDeg.push(maxBlockedElDeg);
  }

  return {
    svf: totalWeight > 0 ? visibleWeight / totalWeight : 1,
    visibleSkyRatio: totalRays > 0 ? visibleCount / totalRays : 1,
    horizonProfileDeg,
  };
}

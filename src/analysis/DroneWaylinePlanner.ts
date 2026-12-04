import { Measure } from './Measure';

/** 经纬度点 `[lonDeg, latDeg]`。 */
export type WaylineLonLat = readonly [number, number];

/** 无人机航测相机规格。 */
export interface DroneCameraSpec {
  name: string;
  sensorWidthMm: number;
  sensorHeightMm: number;
  focalLengthMm: number;
  imageWidthPx: number;
  imageHeightPx: number;
}

/** 常用行业无人机相机预设。 */
export const DRONE_CAMERA_PRESETS: Record<'M3E' | 'P1_35mm' | 'P1_24mm', DroneCameraSpec> = {
  M3E: {
    name: 'Mavic 3 Enterprise (4/3 CMOS)',
    sensorWidthMm: 17.3,
    sensorHeightMm: 13.0,
    focalLengthMm: 12.29,
    imageWidthPx: 5280,
    imageHeightPx: 3956,
  },
  P1_35mm: {
    name: 'Zenmuse P1 35mm',
    sensorWidthMm: 35.9,
    sensorHeightMm: 24.0,
    focalLengthMm: 35.0,
    imageWidthPx: 8192,
    imageHeightPx: 5460,
  },
  P1_24mm: {
    name: 'Zenmuse P1 24mm',
    sensorWidthMm: 35.9,
    sensorHeightMm: 24.0,
    focalLengthMm: 24.0,
    imageWidthPx: 8192,
    imageHeightPx: 5460,
  },
};

export interface FootprintSpacingResult {
  footprintWidthM: number;
  footprintHeightM: number;
  /** 旁向航带间距（米）。 */
  sideSpacingM: number;
  /** 航向拍照间距（米）。 */
  forwardSpacingM: number;
  /** 地面采样距离 GSD（cm/px）。 */
  gsdCmPerPx: number;
}

export interface WaylinePoint {
  index: number;
  lon: number;
  lat: number;
  height: number;
  headingDeg: number;
  gimbalPitchDeg: number;
  speedMs: number;
  action: 'takePhoto' | 'none';
  stripIndex: number;
}

export interface WaylineMission {
  id: string;
  name: string;
  waypoints: WaylinePoint[];
  totalDistanceM: number;
  estimatedDurationSec: number;
  photoCount: number;
  gsdCmPerPx: number;
  areaM2: number;
  stripsCount: number;
  sideSpacingM: number;
  forwardSpacingM: number;
}

export interface OrthoWaylineOptions {
  /** 相对起飞点航高（米）。Default: 100 */
  heightM?: number;
  /** 相机规格。Default: M3E */
  camera?: DroneCameraSpec;
  /** 航向重叠率（0.1..0.95）。Default: 0.8 */
  forwardOverlap?: number;
  /** 旁向重叠率（0.1..0.95）。Default: 0.7 */
  sideOverlap?: number;
  /** 主航线方向角（度，0=正北，90=正东）。Default: 90 */
  headingDeg?: number;
  /** 飞行速度（m/s）。Default: 8 */
  speedMs?: number;
  /** 云台俯仰角（度，-90 为垂直向下）。Default: -90 */
  gimbalPitchDeg?: number;
  /** 航区外扩边距（米，用于倾斜摄影边角补偿）。Default: 0 */
  marginMeters?: number;
  missionId?: string;
  missionName?: string;
}

export interface ObliqueWaylineOptions extends OrthoWaylineOptions {
  /** 倾斜摄影俯仰角（度，范围 -80..-20）。Default: -45 */
  obliquePitchDeg?: number;
}

export interface PartitionedWaylineOptions extends OrthoWaylineOptions {
  /** 单架次最大航程（米）。Default: 3500 */
  maxRangeMeters?: number;
  /** 单架次最大续航时长（秒）。Default: 900 */
  maxDurationSec?: number;
  /** 起降点（可选，不传默认取航区首点）。 */
  homePoint?: WaylineLonLat;
}

export interface WpmlExportOptions {
  author?: string;
  takeOffSecurityHeightM?: number;
  finishAction?: 'goHome' | 'noAction' | 'autoLand';
}

export interface WpmlExportResult {
  templateKml: string;
  waylinesWpml: string;
}

const DEG2RAD = Math.PI / 180;
const MEAN_RADIUS_M = Measure.MEAN_RADIUS;

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function sanitizePolygon(polygon: readonly WaylineLonLat[]): WaylineLonLat[] {
  if (!Array.isArray(polygon) || polygon.length < 3) {
    throw new Error('DroneWaylinePlanner: polygon requires at least 3 [lon, lat] points');
  }
  const clean: WaylineLonLat[] = [];
  for (const pt of polygon) {
    if (!pt || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
      throw new Error('DroneWaylinePlanner: polygon contains non-finite coordinate');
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
  if (clean.length < 3) {
    throw new Error('DroneWaylinePlanner: polygon requires at least 3 distinct points');
  }
  return clean;
}

/**
 * 计算指定航高与相机参数下的地面覆盖宽高、航带间距、拍照间距与 GSD（cm/px）。
 */
export function computeFootprintAndSpacing(
  heightM: number,
  camera: DroneCameraSpec = DRONE_CAMERA_PRESETS.M3E,
  forwardOverlap: number = 0.8,
  sideOverlap: number = 0.7,
): FootprintSpacingResult {
  if (!Number.isFinite(heightM) || heightM <= 0) {
    throw new Error(`computeFootprintAndSpacing: heightM must be > 0, got ${heightM}`);
  }
  const fOverlap = clamp(Number.isFinite(forwardOverlap) ? forwardOverlap : 0.8, 0.05, 0.95);
  const sOverlap = clamp(Number.isFinite(sideOverlap) ? sideOverlap : 0.7, 0.05, 0.95);

  const footprintWidthM = (heightM * camera.sensorWidthMm) / camera.focalLengthMm;
  const footprintHeightM = (heightM * camera.sensorHeightMm) / camera.focalLengthMm;
  const sideSpacingM = footprintWidthM * (1 - sOverlap);
  const forwardSpacingM = footprintHeightM * (1 - fOverlap);
  const gsdCmPerPx = (footprintWidthM / camera.imageWidthPx) * 100;

  return {
    footprintWidthM,
    footprintHeightM,
    sideSpacingM,
    forwardSpacingM,
    gsdCmPerPx,
  };
}

function polygonAreaLocal(pts: readonly [number, number][]): number {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const q = pts[(i + 1) % pts.length];
    a += p[0] * q[1] - q[0] * p[1];
  }
  return Math.abs(a) * 0.5;
}

/**
 * 水平扫描线 `y = yLine` 与任意凸/凹多边形求交，返回排序后的 `[xStart, xEnd]` 区间对。
 */
function intersectHorizontalLine(
  poly: readonly [number, number][],
  yLine: number,
): Array<[number, number]> {
  const xs: number[] = [];
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % n];
    if ((a[1] <= yLine && b[1] > yLine) || (b[1] <= yLine && a[1] > yLine)) {
      const t = (yLine - a[1]) / (b[1] - a[1]);
      xs.push(a[0] + t * (b[0] - a[0]));
    }
  }
  xs.sort((u, v) => u - v);
  const segs: Array<[number, number]> = [];
  for (let i = 0; i + 1 < xs.length; i += 2) {
    segs.push([xs[i], xs[i + 1]]);
  }
  return segs;
}

/**
 * 面状区域正射航测航线规划（支持任意凸/凹多边形，自动生成弓字形往返航带）。
 */
export function planOrthoWayline(
  polygon: readonly WaylineLonLat[],
  options?: OrthoWaylineOptions,
): WaylineMission {
  const ring = sanitizePolygon(polygon);
  const heightM = options?.heightM ?? 100;
  const camera = options?.camera ?? DRONE_CAMERA_PRESETS.M3E;
  const forwardOverlap = options?.forwardOverlap ?? 0.8;
  const sideOverlap = options?.sideOverlap ?? 0.7;
  const headingDeg = ((options?.headingDeg ?? 90) % 360 + 360) % 360;
  const speedMs = Math.max(0.5, options?.speedMs ?? 8);
  const gimbalPitchDeg = clamp(options?.gimbalPitchDeg ?? -90, -90, 30);
  const marginM = Math.max(0, options?.marginMeters ?? 0);

  const spacing = computeFootprintAndSpacing(heightM, camera, forwardOverlap, sideOverlap);

  // 局部 ENU 原点（米制）
  let cx = 0;
  let cy = 0;
  for (const [lon, lat] of ring) {
    cx += lon;
    cy += lat;
  }
  cx /= ring.length;
  cy /= ring.length;

  const cosLat = Math.max(1e-6, Math.cos(cy * DEG2RAD));
  const mPerDegLat = MEAN_RADIUS_M * DEG2RAD;
  const mPerDegLon = mPerDegLat * cosLat;

  const enuPoly: [number, number][] = ring.map(([lon, lat]) => [
    (lon - cx) * mPerDegLon,
    (lat - cy) * mPerDegLat,
  ]);
  const areaM2 = polygonAreaLocal(enuPoly);

  // 将主航向旋转到 +X 轴：headingDeg 为顺时针正北角，方向向量 (sinH, cosH)
  const hRad = headingDeg * DEG2RAD;
  const dirX = Math.sin(hRad);
  const dirY = Math.cos(hRad);
  // 垂直于主航向的扫掠轴 (+Y')
  const perpX = -dirY;
  const perpY = dirX;

  const rotPoly: [number, number][] = enuPoly.map(([ex, ey]) => [
    ex * dirX + ey * dirY,
    ex * perpX + ey * perpY,
  ]);

  let minY = Infinity;
  let maxY = -Infinity;
  for (const [, ry] of rotPoly) {
    if (ry < minY) minY = ry;
    if (ry > maxY) maxY = ry;
  }

  // 外扩（用于倾斜边角补偿）
  const scanStartY = minY - marginM + spacing.sideSpacingM * 0.5;
  const scanEndY = maxY + marginM;

  const toLonLat = (rx: number, ry: number): [number, number] => {
    const ex = rx * dirX + ry * perpX;
    const ey = rx * dirY + ry * perpY;
    return [cx + ex / mPerDegLon, cy + ey / mPerDegLat];
  };

  const waypoints: WaylinePoint[] = [];
  let stripIdx = 0;
  let totalDistanceM = 0;
  let prevRx = 0;
  let prevRy = 0;
  let hasPrev = false;

  const yValues: number[] = [];
  if (scanStartY > scanEndY) {
    yValues.push((minY + maxY) * 0.5);
  } else {
    for (let y = scanStartY; y <= scanEndY + 1e-6; y += spacing.sideSpacingM) {
      yValues.push(y);
    }
  }

  for (const y of yValues) {
    // 扫描线若因 margin 超出原多边形，则回落到夹紧后的 y 找交点
    const queryY = clamp(y, minY + 1e-4, maxY - 1e-4);
    const segs = intersectHorizontalLine(rotPoly, queryY);
    if (segs.length === 0) continue;

    const reverse = stripIdx % 2 === 1;
    const orderedSegs = reverse ? [...segs].reverse() : segs;
    const stripHeading = reverse ? (headingDeg + 180) % 360 : headingDeg;

    for (const [x0, x1] of orderedSegs) {
      const startX = (reverse ? x1 : x0) + (reverse ? marginM : -marginM);
      const endX = (reverse ? x0 : x1) + (reverse ? -marginM : marginM);
      const segLen = Math.abs(endX - startX);
      const photoSteps = Math.max(1, Math.ceil(segLen / spacing.forwardSpacingM));

      for (let s = 0; s <= photoSteps; s++) {
        const t = s / photoSteps;
        const rx = startX + (endX - startX) * t;
        if (hasPrev) {
          totalDistanceM += Math.hypot(rx - prevRx, y - prevRy);
        }
        prevRx = rx;
        prevRy = y;
        hasPrev = true;

        const [lon, lat] = toLonLat(rx, y);
        waypoints.push({
          index: waypoints.length,
          lon,
          lat,
          height: heightM,
          headingDeg: stripHeading,
          gimbalPitchDeg,
          speedMs,
          action: 'takePhoto',
          stripIndex: stripIdx,
        });
      }
    }
    stripIdx++;
  }

  return {
    id: options?.missionId ?? 'ortho-01',
    name: options?.missionName ?? '正射航测航线',
    waypoints,
    totalDistanceM,
    estimatedDurationSec: totalDistanceM / speedMs + stripIdx * 3.5,
    photoCount: waypoints.filter((w) => w.action === 'takePhoto').length,
    gsdCmPerPx: spacing.gsdCmPerPx,
    areaM2,
    stripsCount: stripIdx,
    sideSpacingM: spacing.sideSpacingM,
    forwardSpacingM: spacing.forwardSpacingM,
  };
}

/**
 * 五向倾斜摄影航线规划：1 组正射（-90°）+ 4 组东南西北倾斜航线（默认 -45° 并自动外扩补偿）。
 */
export function planObliqueWayline(
  polygon: readonly WaylineLonLat[],
  options?: ObliqueWaylineOptions,
): WaylineMission[] {
  const baseHeading = ((options?.headingDeg ?? 0) % 360 + 360) % 360;
  const heightM = options?.heightM ?? 100;
  const obliquePitch = clamp(options?.obliquePitchDeg ?? -45, -80, -20);
  const obliqueRad = Math.abs(obliquePitch) * DEG2RAD;
  const autoMargin = heightM / Math.tan(obliqueRad);

  const directions: Array<{ id: string; name: string; heading: number; pitch: number; margin: number }> = [
    { id: 'oblique-nadir', name: '正射(-90°)', heading: baseHeading, pitch: -90, margin: 0 },
    { id: 'oblique-north', name: '倾斜-北向', heading: baseHeading, pitch: obliquePitch, margin: autoMargin },
    { id: 'oblique-east', name: '倾斜-东向', heading: (baseHeading + 90) % 360, pitch: obliquePitch, margin: autoMargin },
    { id: 'oblique-south', name: '倾斜-南向', heading: (baseHeading + 180) % 360, pitch: obliquePitch, margin: autoMargin },
    { id: 'oblique-west', name: '倾斜-西向', heading: (baseHeading + 270) % 360, pitch: obliquePitch, margin: autoMargin },
  ];

  return directions.map((d) =>
    planOrthoWayline(polygon, {
      ...options,
      headingDeg: d.heading,
      gimbalPitchDeg: d.pitch,
      marginMeters: d.margin,
      missionId: d.id,
      missionName: d.name,
    }),
  );
}

function haversineMeters(a: WaylineLonLat, b: WaylineLonLat): number {
  const dLat = (b[1] - a[1]) * DEG2RAD;
  const dLon = (b[0] - a[0]) * DEG2RAD;
  const lat1 = a[1] * DEG2RAD;
  const lat2 = b[1] * DEG2RAD;
  const s =
    Math.sin(dLat * 0.5) ** 2 +
    Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLon * 0.5) ** 2;
  return 2 * MEAN_RADIUS_M * Math.asin(Math.min(1, Math.sqrt(s)));
}

/**
 * 多边形覆盖多架次分块航线规划：按单架次最大航程或最大续航时长自动切分为多个安全子架次。
 */
export function planPartitionedWayline(
  polygon: readonly WaylineLonLat[],
  options?: PartitionedWaylineOptions,
): WaylineMission[] {
  const full = planOrthoWayline(polygon, options);
  if (full.waypoints.length === 0) return [];

  const speedMs = Math.max(0.5, options?.speedMs ?? 8);
  const maxRangeByDist = Math.max(200, options?.maxRangeMeters ?? 3500);
  const maxRangeByTime = Math.max(200, (options?.maxDurationSec ?? 900) * speedMs);
  const maxDistPerSortie = Math.min(maxRangeByDist, maxRangeByTime);

  const sorties: WaylineMission[] = [];
  let currentPts: WaylinePoint[] = [];
  let currentDist = 0;

  const flush = () => {
    if (currentPts.length === 0) return;
    const idx = sorties.length + 1;
    const reindexed = currentPts.map((pt, i) => ({ ...pt, index: i }));
    const strips = new Set(reindexed.map((p) => p.stripIndex)).size;
    sorties.push({
      id: `sortie-${idx}`,
      name: `分块架次 #${idx}`,
      waypoints: reindexed,
      totalDistanceM: currentDist,
      estimatedDurationSec: currentDist / speedMs + strips * 3.5,
      photoCount: reindexed.filter((p) => p.action === 'takePhoto').length,
      gsdCmPerPx: full.gsdCmPerPx,
      areaM2: full.areaM2 * (reindexed.length / full.waypoints.length),
      stripsCount: strips,
      sideSpacingM: full.sideSpacingM,
      forwardSpacingM: full.forwardSpacingM,
    });
    currentPts = [];
    currentDist = 0;
  };

  for (let i = 0; i < full.waypoints.length; i++) {
    const wp = full.waypoints[i];
    const prev = currentPts[currentPts.length - 1];
    const segDist = prev ? haversineMeters([prev.lon, prev.lat], [wp.lon, wp.lat]) : 0;
    if (currentPts.length >= 2 && currentDist + segDist > maxDistPerSortie) {
      flush();
      currentPts.push(wp);
      currentDist = 0;
    } else {
      currentPts.push(wp);
      currentDist += segDist;
    }
  }
  flush();
  return sorties;
}

function escapeXml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

/**
 * 导出符合大疆 WPML 1.0.2 规范的 `template.kml` 与 `waylines.wpml` XML 字符串。
 */
export function exportWpml(
  mission: WaylineMission,
  options?: WpmlExportOptions,
): WpmlExportResult {
  if (!mission || !Array.isArray(mission.waypoints) || mission.waypoints.length === 0) {
    throw new Error('exportWpml: mission must contain at least 1 waypoint');
  }
  const author = escapeXml(options?.author ?? 'CesiumGPU');
  const safeHeight = Number.isFinite(options?.takeOffSecurityHeightM)
    ? Math.max(10, options!.takeOffSecurityHeightM!)
    : Math.max(20, mission.waypoints[0].height);
  const finishAction = options?.finishAction ?? 'goHome';
  const nowMs = Date.now();
  const speed = mission.waypoints[0].speedMs;

  const placemarks = mission.waypoints
    .map(
      (wp) => `      <Placemark>
        <Point><coordinates>${wp.lon.toFixed(7)},${wp.lat.toFixed(7)}</coordinates></Point>
        <wpml:index>${wp.index}</wpml:index>
        <wpml:executeHeight>${wp.height.toFixed(2)}</wpml:executeHeight>
        <wpml:waypointSpeed>${wp.speedMs.toFixed(2)}</wpml:waypointSpeed>
        <wpml:waypointHeadingParam>
          <wpml:waypointHeadingMode>smoothTransition</wpml:waypointHeadingMode>
          <wpml:waypointHeadingAngle>${wp.headingDeg.toFixed(1)}</wpml:waypointHeadingAngle>
        </wpml:waypointHeadingParam>
        <wpml:waypointGimbalHeadingParam>
          <wpml:waypointGimbalPitchAngle>${wp.gimbalPitchDeg.toFixed(1)}</wpml:waypointGimbalPitchAngle>
        </wpml:waypointGimbalHeadingParam>${
          wp.action === 'takePhoto'
            ? `
        <wpml:actionGroup>
          <wpml:actionGroupId>${wp.index}</wpml:actionGroupId>
          <wpml:action><wpml:actionId>0</wpml:actionId><wpml:actionActuatorFunc>takePhoto</wpml:actionActuatorFunc></wpml:action>
        </wpml:actionGroup>`
            : ''
        }
      </Placemark>`,
    )
    .join('\n');

  const missionConfig = `    <wpml:missionConfig>
      <wpml:flyToWaylineMode>safely</wpml:flyToWaylineMode>
      <wpml:finishAction>${finishAction}</wpml:finishAction>
      <wpml:exitOnRCLost>executeLostAction</wpml:exitOnRCLost>
      <wpml:takeOffSecurityHeight>${safeHeight.toFixed(1)}</wpml:takeOffSecurityHeight>
      <wpml:globalTransitionalSpeed>${speed.toFixed(2)}</wpml:globalTransitionalSpeed>
    </wpml:missionConfig>`;

  const templateKml = `<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="http://www.dji.com/wpmz/1.0.2">
  <Document>
    <wpml:author>${author}</wpml:author>
    <wpml:createTime>${nowMs}</wpml:createTime>
    <wpml:updateTime>${nowMs}</wpml:updateTime>
${missionConfig}
    <Folder>
      <wpml:templateType>waypoint</wpml:templateType>
      <wpml:templateId>0</wpml:templateId>
      <wpml:autoFlightSpeed>${speed.toFixed(2)}</wpml:autoFlightSpeed>
      <name>${escapeXml(mission.name)}</name>
${placemarks}
    </Folder>
  </Document>
</kml>`;

  const waylinesWpml = `<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="http://www.dji.com/wpmz/1.0.2">
  <Document>
${missionConfig}
    <Folder>
      <wpml:templateId>0</wpml:templateId>
      <wpml:waylineId>0</wpml:waylineId>
      <wpml:executeHeightMode>relativeToStartPoint</wpml:executeHeightMode>
      <wpml:distance>${mission.totalDistanceM.toFixed(2)}</wpml:distance>
      <wpml:duration>${mission.estimatedDurationSec.toFixed(1)}</wpml:duration>
      <wpml:autoFlightSpeed>${speed.toFixed(2)}</wpml:autoFlightSpeed>
${placemarks}
    </Folder>
  </Document>
</kml>`;

  return { templateKml, waylinesWpml };
}

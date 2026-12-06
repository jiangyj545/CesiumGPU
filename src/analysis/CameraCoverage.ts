/**
 * CameraCoverage —— 云台 / 相机视锥的地面足迹与多机位覆盖并集（纯函数模块，无 GPU / DOM 依赖）。
 *
 * - {@link frustumFootprintRays}：图像四角 + 四边中点（NDC (±1,±1) / (0,±1) / (±1,0)）的视线射线。
 *   视场角按引擎约定作用于**宽高中较大的一边**（`Camera.tanHalfFovXY`：aspect ≥ 1 时 fov 是横向角，
 *   纵向 fovy = 2·atan(tan(fov/2)/aspect)），姿态角按引擎相机同一套旋转链（大地 ENU：heading 绕 up、
 *   pitch 绕 right、roll 绕 dir）。
 * - {@link footprintOnSphere} / {@link footprintOnTerrain}：射线与 WGS84 椭球（h = 0）求交；
 *   地形版注入 `sampleHeight(lonDeg, latDeg) → 米`，对「按高程做相似缩放的椭球」做定点迭代。
 * - {@link coverageUnion}：把各足迹的八边形边界栅格化（格心点在多边形内判定），按纬度逐行算
 *   单元格面积，得到单机位面积、并集面积与重叠面积。
 *
 * 坐标：射线原点 / 方向为米制 ECEF（WGS84），输出足迹为经纬度（度）+ 高程（米）。
 */

/** 云台机位参数（经纬度为度、高度米、姿态角度制；pitch 0 = 地平线、负 = 向下、−90 = 正俯视）。 */
export interface CameraPoseParams {
  lon: number;
  lat: number;
  heightM: number;
  /** 缺省 0（北）。 */
  headingDeg?: number;
  /** 缺省 −90（正俯视）。 */
  pitchDeg?: number;
  /** 缺省 0。 */
  rollDeg?: number;
}

/** 视线射线（米制 ECEF，方向单位向量）。 */
export interface Ray3 {
  origin: [number, number, number];
  dir: [number, number, number];
  ndcX: number;
  ndcY: number;
}

/** 经纬度 + 高程。 */
export interface LonLatHeight {
  lon: number;
  lat: number;
  heightM: number;
}

/** 视锥的 8 条边界射线 + 中心射线。 */
export interface FrustumRays {
  /** 顺序：TL, TR, BR, BL, 上边中点, 右边中点, 下边中点, 左边中点。 */
  rays: Ray3[];
  center: Ray3;
  tanHalfFovX: number;
  tanHalfFovY: number;
  fovxDeg: number;
  fovyDeg: number;
}

/** 地面足迹。 */
export interface Footprint {
  /** 四角（TL, TR, BR, BL）；未命中为 null。 */
  corners: Array<LonLatHeight | null>;
  /** 四边中点（上, 右, 下, 左）；未命中为 null。 */
  edgeMids: Array<LonLatHeight | null>;
  /** 八边形边界（按 TL→上→TR→右→BR→下→BL→左 顺序，只含命中的点，≥ 3 才有效）。 */
  boundary: LonLatHeight[];
  /** 中心视线落点。 */
  center: LonLatHeight | null;
  /** 四角与中心全部命中椭球 / 地形。 */
  valid: boolean;
  /** 中心视线斜距（米）。 */
  slantRangeM: number;
  /** 中心视线地面距离（米，水平）。 */
  groundRangeM: number;
  /** 八边形面积的切平面估计（米²）。 */
  areaM2: number;
  /** 机位参数（回显）。 */
  pose: CameraPoseParams;
}

/** {@link coverageUnion} 结果。 */
export interface CoverageUnion {
  /** 并集面积（米²）。 */
  areaM2: number;
  /** 各足迹单独面积（米²，同一栅格口径）。 */
  perFootprintM2: number[];
  /** 重叠面积 = Σ 单机位 − 并集（米²）。 */
  overlapM2: number;
  nx: number;
  ny: number;
  bounds: { west: number; south: number; east: number; north: number };
  /** 每格被几个足迹覆盖。 */
  cover: Uint8Array;
}

const WGS84_A = 6378137.0;
const WGS84_B = 6356752.3142;
const DEG = Math.PI / 180;
const RAD = 180 / Math.PI;

type V3 = [number, number, number];

function fin(v: number, name: string): number {
  if (!Number.isFinite(v)) throw new RangeError(`${name} 须为有限数，收到 ${v}`);
  return v;
}

function validatePose(pose: CameraPoseParams): Required<CameraPoseParams> {
  if (!pose || typeof pose !== 'object') throw new TypeError('CameraPoseParams 不能为空');
  return {
    lon: fin(pose.lon, 'pose.lon'),
    lat: fin(pose.lat, 'pose.lat'),
    heightM: fin(pose.heightM, 'pose.heightM'),
    headingDeg: pose.headingDeg === undefined ? 0 : fin(pose.headingDeg, 'pose.headingDeg'),
    pitchDeg: pose.pitchDeg === undefined ? -90 : fin(pose.pitchDeg, 'pose.pitchDeg'),
    rollDeg: pose.rollDeg === undefined ? 0 : fin(pose.rollDeg, 'pose.rollDeg'),
  };
}

function validateFov(fovDeg: number, aspect: number): void {
  fin(fovDeg, 'fovDeg');
  fin(aspect, 'aspect');
  if (fovDeg <= 0 || fovDeg >= 180) throw new RangeError(`fovDeg 须在 (0, 180)，收到 ${fovDeg}`);
  if (aspect <= 0) throw new RangeError(`aspect 须 > 0，收到 ${aspect}`);
}

const dot = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function norm(a: V3): V3 {
  const m = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / m, a[1] / m, a[2] / m];
}
/** Rodrigues：v 绕单位轴 k 旋转 angle。 */
function rot(v: V3, k: V3, angle: number): V3 {
  const c = Math.cos(angle), s = Math.sin(angle);
  const kx = cross(k, v);
  const d = dot(k, v) * (1 - c);
  return [v[0] * c + kx[0] * s + k[0] * d, v[1] * c + kx[1] * s + k[1] * d, v[2] * c + kx[2] * s + k[2] * d];
}

/** 大地经纬高 → 米制 ECEF（真 WGS84）。 */
export function ecefFromLonLatHeightM(lonDeg: number, latDeg: number, hM: number, out: V3): V3 {
  const e2 = 1 - (WGS84_B * WGS84_B) / (WGS84_A * WGS84_A);
  const s = Math.sin(latDeg * DEG);
  const n = WGS84_A / Math.sqrt(1 - e2 * s * s);
  const c = Math.cos(latDeg * DEG) * (n + hM);
  out[0] = c * Math.cos(lonDeg * DEG);
  out[1] = c * Math.sin(lonDeg * DEG);
  out[2] = (n * (1 - e2) + hM) * s;
  return out;
}

/** 米制 ECEF → 大地经纬度（度）+ 高程（米），Bowring 初值 + Newton 迭代。 */
export function lonLatHeightFromEcef(p: V3, out: LonLatHeight): LonLatHeight {
  const e2 = 1 - (WGS84_B * WGS84_B) / (WGS84_A * WGS84_A);
  const ep2 = (WGS84_A * WGS84_A - WGS84_B * WGS84_B) / (WGS84_B * WGS84_B);
  const [x, y, z] = p;
  const rr = Math.hypot(x, y);
  out.lon = Math.atan2(y, x) * RAD;
  if (rr < 1e-6) {
    out.lat = z >= 0 ? 90 : -90;
    out.heightM = Math.abs(z) - WGS84_B;
    return out;
  }
  const th = Math.atan2(z * WGS84_A, rr * WGS84_B);
  let lat = Math.atan2(z + ep2 * WGS84_B * Math.sin(th) ** 3, rr - e2 * WGS84_A * Math.cos(th) ** 3);
  for (let i = 0; i < 8; i++) {
    const n = WGS84_A / Math.sqrt(1 - e2 * Math.sin(lat) ** 2);
    const next = Math.atan2(z + e2 * n * Math.sin(lat), rr);
    if (Math.abs(next - lat) < 1e-15) { lat = next; break; }
    lat = next;
  }
  const n = WGS84_A / Math.sqrt(1 - e2 * Math.sin(lat) ** 2);
  out.lat = lat * RAD;
  out.heightM = rr / Math.cos(lat) - n;
  return out;
}

/**
 * 视锥的 8 条边界射线 + 中心射线（米制 ECEF）。
 * @param pose 机位（经纬高 + 姿态，角度制）
 * @param fovDeg 视场角（度）——按引擎约定作用于宽高中较大的一边
 * @param aspect 宽 / 高
 */
export function frustumFootprintRays(pose: CameraPoseParams, fovDeg: number, aspect: number): FrustumRays {
  const p = validatePose(pose);
  validateFov(fovDeg, aspect);
  const tanHalf = Math.tan(fovDeg * DEG * 0.5);
  const tanHalfFovY = aspect >= 1 ? tanHalf / aspect : tanHalf;
  const tanHalfFovX = tanHalfFovY * aspect;
  const origin = ecefFromLonLatHeightM(p.lon, p.lat, p.heightM, [0, 0, 0]);
  const la = p.lat * DEG, lo = p.lon * DEG;
  const up: V3 = [Math.cos(la) * Math.cos(lo), Math.cos(la) * Math.sin(lo), Math.sin(la)];
  const east: V3 = [-Math.sin(lo), Math.cos(lo), 0];
  const north: V3 = [-Math.sin(la) * Math.cos(lo), -Math.sin(la) * Math.sin(lo), Math.cos(la)];
  // 引擎相机旋转链：heading 绕 up（−heading）、pitch 绕 rightH、roll 绕 dir
  const lookH = rot(north, up, -p.headingDeg * DEG);
  const rightH = rot(east, up, -p.headingDeg * DEG);
  const dir = norm(rot(lookH, rightH, p.pitchDeg * DEG));
  const camUp = rot(up, rightH, p.pitchDeg * DEG);
  let right = norm(cross(dir, camUp));
  let camUpF = cross(right, dir);
  if (p.rollDeg !== 0) {
    right = norm(rot(right, dir, p.rollDeg * DEG));
    camUpF = norm(rot(camUpF, dir, p.rollDeg * DEG));
  }
  const mk = (ndcX: number, ndcY: number): Ray3 => {
    const d: V3 = [
      dir[0] + ndcX * tanHalfFovX * right[0] + ndcY * tanHalfFovY * camUpF[0],
      dir[1] + ndcX * tanHalfFovX * right[1] + ndcY * tanHalfFovY * camUpF[1],
      dir[2] + ndcX * tanHalfFovX * right[2] + ndcY * tanHalfFovY * camUpF[2],
    ];
    return { origin: [origin[0], origin[1], origin[2]], dir: norm(d), ndcX, ndcY };
  };
  // TL, TR, BR, BL, 上, 右, 下, 左
  const rays = [mk(-1, 1), mk(1, 1), mk(1, -1), mk(-1, -1), mk(0, 1), mk(1, 0), mk(0, -1), mk(-1, 0)];
  return {
    rays,
    center: mk(0, 0),
    tanHalfFovX,
    tanHalfFovY,
    fovxDeg: 2 * Math.atan(tanHalfFovX) * RAD,
    fovyDeg: 2 * Math.atan(tanHalfFovY) * RAD,
  };
}

/** 射线与「按高程 h 做相似缩放的椭球」的最近正交点参数 t；未命中 null。 */
function intersectEllipsoid(origin: V3, dir: V3, hM: number): number | null {
  const k = 1 + hM / WGS84_A;
  const invA2 = 1 / (WGS84_A * WGS84_A * k * k);
  const invB2 = 1 / (WGS84_B * WGS84_B * k * k);
  const A = dir[0] * dir[0] * invA2 + dir[1] * dir[1] * invA2 + dir[2] * dir[2] * invB2;
  const B = 2 * (origin[0] * dir[0] * invA2 + origin[1] * dir[1] * invA2 + origin[2] * dir[2] * invB2);
  const C = origin[0] * origin[0] * invA2 + origin[1] * origin[1] * invA2 + origin[2] * origin[2] * invB2 - 1;
  const disc = B * B - 4 * A * C;
  if (disc < 0) return null;
  const sq = Math.sqrt(disc);
  const t1 = (-B - sq) / (2 * A);
  if (t1 > 1e-9) return t1;
  const t2 = (-B + sq) / (2 * A);
  return t2 > 1e-9 ? t2 : null;
}

const scratchLlh: LonLatHeight = { lon: 0, lat: 0, heightM: 0 };

/** 单条射线求交；sampleHeight 给出时做地形定点迭代（≤ 12 次，收敛阈值 1 mm）。 */
function hitRay(ray: Ray3, sampleHeight?: (lonDeg: number, latDeg: number) => number): LonLatHeight | null {
  let t = intersectEllipsoid(ray.origin, ray.dir, 0);
  if (t === null) return null;
  if (sampleHeight) {
    for (let i = 0; i < 12; i++) {
      const p: V3 = [ray.origin[0] + t * ray.dir[0], ray.origin[1] + t * ray.dir[1], ray.origin[2] + t * ray.dir[2]];
      lonLatHeightFromEcef(p, scratchLlh);
      const h = sampleHeight(scratchLlh.lon, scratchLlh.lat);
      const hh = Number.isFinite(h) ? h : 0;
      const tn = intersectEllipsoid(ray.origin, ray.dir, hh);
      if (tn === null) break;
      const dt = tn - t;
      t = tn;
      if (Math.abs(dt) < 1e-3) break;
    }
  }
  const q: V3 = [ray.origin[0] + t * ray.dir[0], ray.origin[1] + t * ray.dir[1], ray.origin[2] + t * ray.dir[2]];
  const out: LonLatHeight = { lon: 0, lat: 0, heightM: 0 };
  lonLatHeightFromEcef(q, out);
  // 高程按引擎径向缩放约定回算（与 sampleHeight 同口径）：p 落在 (1 + h/a)·椭球 上 →
  // h = a·(√(x²/a² + y²/a² + z²/b²) − 1)；页面用 ecefFromLonLatHeight(lon, lat, h) 可复现该点
  out.heightM = WGS84_A * (Math.hypot(q[0] / WGS84_A, q[1] / WGS84_A, q[2] / WGS84_B) - 1);
  return out;
}

function buildFootprint(fr: FrustumRays, pose: CameraPoseParams, sampleHeight?: (lonDeg: number, latDeg: number) => number): Footprint {
  const hits = fr.rays.map((r) => hitRay(r, sampleHeight));
  const center = hitRay(fr.center, sampleHeight);
  const corners = [hits[0], hits[1], hits[2], hits[3]];
  const edgeMids = [hits[4], hits[5], hits[6], hits[7]];
  const boundary: LonLatHeight[] = [];
  for (const k of [0, 4, 1, 5, 2, 6, 3, 7]) if (hits[k]) boundary.push(hits[k] as LonLatHeight);
  const valid = center !== null && corners.every((c) => c !== null) && edgeMids.every((c) => c !== null);
  const origin = fr.rays[0].origin;
  const slantRangeM = center ? distanceM(origin, center) : 0;
  const groundRangeM = center ? distanceM(ecefFromLonLatHeightM(pose.lon, pose.lat, center.heightM, [0, 0, 0]), center) : 0;
  return {
    corners, edgeMids, boundary, center, valid, slantRangeM, groundRangeM,
    areaM2: center ? planarAreaM2(boundary, center) : 0,
    pose: { lon: pose.lon, lat: pose.lat, heightM: pose.heightM, headingDeg: pose.headingDeg ?? 0, pitchDeg: pose.pitchDeg ?? -90, rollDeg: pose.rollDeg ?? 0 },
  };
}

function distanceM(a: V3, b: LonLatHeight): number {
  const e = ecefFromLonLatHeightM(b.lon, b.lat, b.heightM, [0, 0, 0]);
  return Math.hypot(a[0] - e[0], a[1] - e[1], a[2] - e[2]);
}

/** 八边形面积：以 center 为原点投到局部东—北切平面（米）后鞋带公式。 */
export function planarAreaM2(ring: ReadonlyArray<LonLatHeight>, center: LonLatHeight): number {
  if (ring.length < 3) return 0;
  const la = center.lat * DEG;
  const e2 = 1 - (WGS84_B * WGS84_B) / (WGS84_A * WGS84_A);
  const n = WGS84_A / Math.sqrt(1 - e2 * Math.sin(la) ** 2);
  const m = (WGS84_A * (1 - e2)) / Math.pow(1 - e2 * Math.sin(la) ** 2, 1.5);
  const pts = ring.map((p) => [(p.lon - center.lon) * DEG * (n + center.heightM) * Math.cos(la), (p.lat - center.lat) * DEG * (m + center.heightM)]);
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const [x0, y0] = pts[i];
    const [x1, y1] = pts[(i + 1) % pts.length];
    a += x0 * y1 - x1 * y0;
  }
  return Math.abs(a) * 0.5;
}

/** 视锥足迹（与 h = 0 椭球面求交）。 */
export function footprintOnSphere(pose: CameraPoseParams, fovDeg: number, aspect: number): Footprint {
  return buildFootprint(frustumFootprintRays(pose, fovDeg, aspect), pose);
}

/**
 * 视锥足迹（与地形面求交）：`sampleHeight(lonDeg, latDeg) → 米`，未加载 / 无数据区域返回 0 即可。
 */
export function footprintOnTerrain(
  pose: CameraPoseParams,
  fovDeg: number,
  aspect: number,
  sampleHeight: (lonDeg: number, latDeg: number) => number,
): Footprint {
  if (typeof sampleHeight !== 'function') throw new TypeError('footprintOnTerrain: sampleHeight 须为 (lonDeg, latDeg) => 米 的函数');
  return buildFootprint(frustumFootprintRays(pose, fovDeg, aspect), pose, sampleHeight);
}

function pointInRing(lon: number, lat: number, ring: ReadonlyArray<LonLatHeight>): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const a = ring[i], b = ring[j];
    if ((a.lat > lat) !== (b.lat > lat) && lon < ((b.lon - a.lon) * (lat - a.lat)) / (b.lat - a.lat) + a.lon) inside = !inside;
  }
  return inside;
}

/**
 * 多机位覆盖并集：所有足迹八边形的包围盒内铺米制格网（格距 cellSizeM），格心落在任一足迹内即覆盖；
 * 单元格面积按所在纬度的子午圈 / 卯酉圈曲率半径逐行计算。
 * 格心采样栅格化的离散误差上界 ≈ 周长 × 格距 / 2（3 km 正俯视 6.75 km² 足迹：10 m 格 −0.05%、
 * 40 m 格 +1%）；足迹部分越出地平线（valid = false）时按已命中的边界点参与。
 */
export function coverageUnion(footprints: ReadonlyArray<Footprint>, cellSizeM = 25): CoverageUnion {
  if (!Array.isArray(footprints) || footprints.length === 0) throw new RangeError('coverageUnion: 至少 1 个足迹');
  fin(cellSizeM, 'cellSizeM');
  if (cellSizeM <= 0) throw new RangeError(`cellSizeM 须 > 0，收到 ${cellSizeM}`);
  const rings = footprints.filter((f) => f.boundary.length >= 3).map((f) => f.boundary);
  if (rings.length === 0) throw new RangeError('coverageUnion: 没有有效足迹');
  let west = Infinity, south = Infinity, east = -Infinity, north = -Infinity;
  for (const r of rings) for (const p of r) { west = Math.min(west, p.lon); east = Math.max(east, p.lon); south = Math.min(south, p.lat); north = Math.max(north, p.lat); }
  const e2 = 1 - (WGS84_B * WGS84_B) / (WGS84_A * WGS84_A);
  const radiusNs = (latDeg: number): number => WGS84_A / Math.sqrt(1 - e2 * Math.sin(latDeg * DEG) ** 2);
  const radiusM = (latDeg: number): number => (WGS84_A * (1 - e2)) / Math.pow(1 - e2 * Math.sin(latDeg * DEG) ** 2, 1.5);
  const dLat = (cellSizeM / radiusM((south + north) / 2)) * RAD;
  const dLon = (cellSizeM / (radiusNs((south + north) / 2) * Math.cos(((south + north) / 2) * DEG))) * RAD;
  const nx = Math.max(1, Math.ceil((east - west) / dLon));
  const ny = Math.max(1, Math.ceil((north - south) / dLat));
  const cover = new Uint8Array(nx * ny);
  const perM2 = new Array<number>(rings.length).fill(0);
  const rowArea = (lat: number): number => (dLat * DEG * radiusM(lat)) * (dLon * DEG * radiusNs(lat) * Math.cos(lat * DEG));
  let area = 0;
  for (let iy = 0; iy < ny; iy++) {
    const lat = south + (iy + 0.5) * dLat;
    const ra = rowArea(lat);
    for (let ix = 0; ix < nx; ix++) {
      const lon = west + (ix + 0.5) * dLon;
      let c = 0;
      for (let k = 0; k < rings.length; k++) {
        if (pointInRing(lon, lat, rings[k])) { perM2[k] += ra; c++; }
      }
      cover[iy * nx + ix] = c;
      if (c > 0) area += ra;
    }
  }
  const sum = perM2.reduce((s, v) => s + v, 0);
  return { areaM2: area, perFootprintM2: perM2, overlapM2: Math.max(0, sum - area), nx, ny, bounds: { west, south, east, north }, cover };
}

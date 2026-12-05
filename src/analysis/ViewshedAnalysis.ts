import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import { Color } from '../math/Color';

/**
 * ViewshedAnalysis —— 可视域分析（Viewshed / 可见性栅格），纯计算 + 贴地网格构建。
 *
 * 大白话：站在观察点往四周看，把分析范围内每一小块地面标成「看得见 / 被挡住」。
 * 专业说法：以观察点为中心建规则网格（局部切平面，米制格距），对每个格点沿视线做
 * DDA 采样（R2 / R3C 族「参考平面推进」的逐视线形式）：任何中间采样点的仰角 ≥ 终点仰角，
 * 终点即被地形遮挡。
 *
 * - `heightAt(lon, lat)` 由调用方提供（页面用 `terrainLayer.sampleHeight` /
 *   `sampleTerrainMostDetailed`，测试给解析高度场）；返回 `null` = 无数据。
 * - `observer.heightM` 是**绝对高程**（米，椭球高，与 `UrbanAnalysis.GeoPoint3D.height` 同约定）；
 *   页面里「离地高度」请先加地表高程再传入。
 * - 不做地球曲率 / 大气折光修正（分析半径通常 ≤ 数公里，d²/2R 在 3 km 处约 0.7 m）。
 * - `maxCells`（缺省 400）限制网格每边格点数，半径大时格距自动放大，防失控。
 */

/** 观察点（经纬度 + 绝对高程，米）。 */
export interface ViewshedObserver {
  lon: number;
  lat: number;
  heightM: number;
}

/** {@link computeViewshed} 的入参。 */
export interface ViewshedOptions {
  observer: ViewshedObserver;
  /** 分析半径（米，> 0）：圆形范围。 */
  radiusM: number;
  /** 地形高程采样器 `(lonDeg, latDeg) => 米 | null`。 */
  heightAt: (lonDeg: number, latDeg: number) => number | null;
  /**
   * 水平视场角（度，(0, 360]）。缺省 360（全圆）。小于 360 时以 {@link azimuthDeg} 为视轴，
   * 只保留方位角落在 `[azimuthDeg − hFov/2, azimuthDeg + hFov/2]` 的格点。
   */
  horizontalFovDeg?: number;
  /**
   * 垂直视场角（度，(0, 180]）。缺省不裁剪。给定时以 {@link pitchDeg} 为视轴，
   * 只保留「观察点 → 格点」仰角落在 `[pitchDeg − vFov/2, pitchDeg + vFov/2]` 的格点。
   */
  verticalFovDeg?: number;
  /** 视轴方位角（度，正北 0°、顺时针）。缺省 0。 */
  azimuthDeg?: number;
  /** 视轴俯仰角（度，向上为正）。缺省 0。 */
  pitchDeg?: number;
  /** 格距（米，> 0）。缺省 10。 */
  cellSizeM?: number;
  /** 网格每边格点数上限（整数 ≥ 8）。缺省 400（即最多 400×400）。 */
  maxCells?: number;
}

/** 可视域网格的地理范围（度）。 */
export interface ViewshedGrid {
  west: number;
  south: number;
  east: number;
  north: number;
  /** 南北向格距（度）。 */
  cellSizeDeg: number;
  cellSizeLatDeg: number;
  /** 东西向格距（度）= cellSizeLatDeg · cos(lat)。 */
  cellSizeLonDeg: number;
}

/** {@link computeViewshed} 的结果。 */
export interface ViewshedResult {
  /** 每边格点数（nx = ny = n）。 */
  nx: number;
  ny: number;
  /**
   * 可见掩码（长度 nx·ny，行主序 `visible[iy * nx + ix]`，行 0 = 南、列 0 = 西）：
   * 1 = 可见，0 = 不可见 / 不在分析域内 / 无数据。
   */
  visible: Uint8Array;
  /**
   * 分析域掩码（同布局）：1 = 半径内 ∧ 视场内 ∧ 有数据。`visibleRatio` 的分母只数这些格点。
   */
  inDomain: Uint8Array;
  /** 格点处地形高程（米；无数据为 NaN）。 */
  heights: Float32Array;
  grid: ViewshedGrid;
  /** 实际格距（米；被 maxCells 放大后可能大于入参）。 */
  cellSizeM: number;
  observer: ViewshedObserver;
  radiusM: number;
  /** 可见格点数 / 域内格点数；域内为空时为 0。 */
  visibleRatio: number;
  visibleCount: number;
  domainCount: number;
  /** 每条视线的中间采样数规则：`clamp(ceil(D / cell), 8, 32)`（随距离自适应）。 */
  samplesMin: number;
  samplesMax: number;
  /** 入参里的高程采样器（{@link buildViewshedMesh} 默认复用它采四角高程）。 */
  heightAt: (lonDeg: number, latDeg: number) => number | null;
}

/** 一组四边形的交错顶点 `[pos(3), normal(3), uv(2)]`（pos 相对 {@link ViewshedMesh.origin}）。 */
export interface ViewshedMeshPart {
  vertices: Float32Array;
  indices: Uint32Array;
  color: Color;
  /** 四边形数（= 三角形数 / 2）。 */
  quadCount: number;
}

/** {@link buildViewshedMesh} 的结果：可见 / 不可见各一组贴地四边形，共用 RTC 中心。 */
export interface ViewshedMesh {
  /** RTC 中心：观察点的归一化 ECEF（h = 0）。 */
  origin: [number, number, number];
  visible: ViewshedMeshPart | null;
  hidden: ViewshedMeshPart | null;
  /** 顶点抬离地表的高度（米）。 */
  liftM: number;
}

const MEAN_RADIUS_M = 6371008.8;
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const DEFAULT_CELL_M = 10;
const DEFAULT_MAX_CELLS = 400;
const SAMPLES_MIN = 8;
const SAMPLES_MAX = 32;
/** 仰角比较容差（弧度，≈ 1e-5°）：中间采样仰角高于终点仰角超过它才算遮挡（掠射 = 可见）。 */
const OCCLUDE_EPS_RAD = 1e-7;

function requireFinite(value: number, what: string): number {
  if (!Number.isFinite(value)) {
    throw new Error(`ViewshedAnalysis: ${what} 必须是有限数，收到 ${value}`);
  }
  return value;
}

function angDiffDeg(a: number, b: number): number {
  return ((a - b + 540) % 360) - 180;
}

/**
 * 计算可视域栅格。
 *
 * 算法：对域内每个格点 T（水平距离 D，高程 h_T），终点仰角 θ_T = atan2(h_T − h_O, D)；
 * 沿 O→T 取 K 个中间采样（K = clamp(ceil(D / cell), 8, 32)），任一采样仰角 > θ_T + ε 即判定
 * T 被遮挡。观察点所在格点恒可见。
 */
export function computeViewshed(opts: ViewshedOptions): ViewshedResult {
  const observer = opts?.observer;
  if (!observer) {
    throw new Error('ViewshedAnalysis.computeViewshed: observer 不能为空');
  }
  requireFinite(observer.lon, 'observer.lon');
  requireFinite(observer.lat, 'observer.lat');
  requireFinite(observer.heightM, 'observer.heightM');
  if (typeof opts.heightAt !== 'function') {
    throw new Error('ViewshedAnalysis.computeViewshed: heightAt 回调是必填项');
  }
  const radiusM = requireFinite(opts.radiusM, 'radiusM');
  if (radiusM <= 0) {
    throw new Error(`ViewshedAnalysis.computeViewshed: radiusM 必须 > 0，收到 ${radiusM}`);
  }
  const cellWant = requireFinite(opts.cellSizeM ?? DEFAULT_CELL_M, 'cellSizeM');
  if (cellWant <= 0) {
    throw new Error(`ViewshedAnalysis.computeViewshed: cellSizeM 必须 > 0，收到 ${cellWant}`);
  }
  const maxCells = Math.floor(opts.maxCells ?? DEFAULT_MAX_CELLS);
  if (!Number.isFinite(maxCells) || maxCells < 8) {
    throw new Error(`ViewshedAnalysis.computeViewshed: maxCells 必须是 >= 8 的整数，收到 ${opts.maxCells}`);
  }
  const hFov = opts.horizontalFovDeg ?? 360;
  if (!(hFov > 0 && hFov <= 360)) {
    throw new Error(`ViewshedAnalysis.computeViewshed: horizontalFovDeg 必须在 (0, 360]，收到 ${hFov}`);
  }
  const vFov = opts.verticalFovDeg;
  if (vFov !== undefined && !(vFov > 0 && vFov <= 180)) {
    throw new Error(`ViewshedAnalysis.computeViewshed: verticalFovDeg 必须在 (0, 180]，收到 ${vFov}`);
  }
  const axisAz = requireFinite(opts.azimuthDeg ?? 0, 'azimuthDeg');
  const axisPitch = requireFinite(opts.pitchDeg ?? 0, 'pitchDeg');
  const halfH = hFov / 2;
  const halfV = vFov === undefined ? Infinity : vFov / 2;

  // ── 网格：观察点居中、边长 2R 的正方形，格点数受 maxCells 限制 ──
  const n = Math.max(3, Math.min(maxCells, Math.ceil((2 * radiusM) / cellWant) + 1));
  const cell = (2 * radiusM) / (n - 1);
  const mPerDegLat = MEAN_RADIUS_M * DEG2RAD;
  const mPerDegLon = mPerDegLat * Math.max(1e-9, Math.cos(observer.lat * DEG2RAD));
  const dLon = cell / mPerDegLon;
  const dLat = cell / mPerDegLat;
  const west = observer.lon - radiusM / mPerDegLon;
  const south = observer.lat - radiusM / mPerDegLat;
  const grid: ViewshedGrid = {
    west,
    south,
    east: west + dLon * (n - 1),
    north: south + dLat * (n - 1),
    cellSizeDeg: dLat,
    cellSizeLatDeg: dLat,
    cellSizeLonDeg: dLon,
  };

  const total = n * n;
  const visible = new Uint8Array(total);
  const inDomain = new Uint8Array(total);
  const heights = new Float32Array(total);
  heights.fill(Number.NaN);
  const hObs = observer.heightM;
  let visibleCount = 0;
  let domainCount = 0;

  for (let iy = 0; iy < n; iy++) {
    const lat = south + iy * dLat;
    const dN = (lat - observer.lat) * mPerDegLat;
    for (let ix = 0; ix < n; ix++) {
      const lon = west + ix * dLon;
      const dE = (lon - observer.lon) * mPerDegLon;
      const D = Math.hypot(dE, dN);
      if (D > radiusM) continue;
      const raw = opts.heightAt(lon, lat);
      if (raw === null || raw === undefined || !Number.isFinite(raw)) continue;
      const idx = iy * n + ix;
      heights[idx] = raw;
      // 视场裁剪
      const azDeg = Math.atan2(dE, dN) * RAD2DEG;
      if (hFov < 360 && Math.abs(angDiffDeg(azDeg, axisAz)) > halfH) continue;
      const elevRad = Math.atan2(raw - hObs, D);
      if (vFov !== undefined && Math.abs(elevRad * RAD2DEG - axisPitch) > halfV) continue;
      inDomain[idx] = 1;
      domainCount++;

      // 观察点自身恒可见
      if (D < cell * 0.5) {
        visible[idx] = 1;
        visibleCount++;
        continue;
      }
      const elevTarget = elevRad + OCCLUDE_EPS_RAD;
      const K = Math.max(SAMPLES_MIN, Math.min(SAMPLES_MAX, Math.ceil(D / cell)));
      let blocked = false;
      for (let k = 1; k < K; k++) {
        const f = k / K;
        const hk = opts.heightAt(
          observer.lon + (lon - observer.lon) * f,
          observer.lat + (lat - observer.lat) * f,
        );
        if (hk === null || hk === undefined || !Number.isFinite(hk)) continue;
        if (Math.atan2(hk - hObs, D * f) > elevTarget) {
          blocked = true;
          break;
        }
      }
      if (!blocked) {
        visible[idx] = 1;
        visibleCount++;
      }
    }
  }

  return {
    nx: n,
    ny: n,
    visible,
    inDomain,
    heights,
    grid,
    cellSizeM: cell,
    observer: { lon: observer.lon, lat: observer.lat, heightM: hObs },
    radiusM,
    visibleRatio: domainCount > 0 ? visibleCount / domainCount : 0,
    visibleCount,
    domainCount,
    samplesMin: SAMPLES_MIN,
    samplesMax: SAMPLES_MAX,
    heightAt: opts.heightAt,
  };
}

/**
 * 把可视域栅格做成贴地四边形网格：每个域内格点一个边长 `cellSizeM` 的正方形（格点居中），
 * 四角高程 = `heightAt + liftM`，可见格点归 `visible`、不可见归 `hidden`，各带传入的颜色。
 * 顶点相对 {@link ViewshedMesh.origin}（RTC），法线取径向，绕序从上往下看逆时针。
 */
export function buildViewshedMesh(
  result: ViewshedResult,
  colorVisible: Color,
  colorHidden: Color,
  options?: { liftM?: number; heightAt?: (lonDeg: number, latDeg: number) => number | null },
): ViewshedMesh {
  const liftM = options?.liftM ?? 2;
  if (!Number.isFinite(liftM)) {
    throw new Error(`ViewshedAnalysis.buildViewshedMesh: liftM 必须是有限数，收到 ${liftM}`);
  }
  const { nx, ny, grid, observer } = result;
  const dLon = grid.cellSizeLonDeg;
  const dLat = grid.cellSizeLatDeg;
  // 四角高程采样：优先本次传入的采样器，其次结果里记的那一个；都没有只能用相邻格点高程均值
  const sampler: ((lonDeg: number, latDeg: number) => number | null) | undefined =
    options?.heightAt ?? result.heightAt;
  const sampleOr = (lon: number, lat: number, fallback: number): number => {
    if (sampler) {
      const h = sampler(lon, lat);
      if (h !== null && h !== undefined && Number.isFinite(h)) return h;
    }
    return fallback;
  };

  // 四角高程 (nx+1)·(ny+1)：四角 = 格点向四周各半格；无数据时退回相邻格点高程均值
  const cn = nx + 1;
  const cm = ny + 1;
  const cornerH = new Float32Array(cn * cm);
  for (let cy = 0; cy < cm; cy++) {
    for (let cx = 0; cx < cn; cx++) {
      const lon = grid.west + (cx - 0.5) * dLon;
      const lat = grid.south + (cy - 0.5) * dLat;
      let sum = 0;
      let cnt = 0;
      for (const [ox, oy] of CORNER_NEIGHBOURS) {
        const ix = cx + ox;
        const iy = cy + oy;
        if (ix < 0 || ix >= nx || iy < 0 || iy >= ny) continue;
        const h = result.heights[iy * nx + ix];
        if (Number.isFinite(h)) {
          sum += h;
          cnt++;
        }
      }
      cornerH[cy * cn + cx] = sampleOr(lon, lat, cnt > 0 ? sum / cnt : Number.NaN);
    }
  }

  const origin: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight(observer.lon, observer.lat, 0, origin);
  const tmp: [number, number, number] = [0, 0, 0];
  const domainCount = result.domainCount;
  const visVerts = new Float32Array(domainCount * 4 * 8);
  const hidVerts = new Float32Array(domainCount * 4 * 8);
  const visIdx = new Uint32Array(domainCount * 6);
  const hidIdx = new Uint32Array(domainCount * 6);
  let visQuads = 0;
  let hidQuads = 0;

  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const idx = iy * nx + ix;
      if (!result.inDomain[idx]) continue;
      // 四角：SW、SE、NE、NW
      const h0 = cornerH[iy * cn + ix];
      const h1 = cornerH[iy * cn + ix + 1];
      const h2 = cornerH[(iy + 1) * cn + ix + 1];
      const h3 = cornerH[(iy + 1) * cn + ix];
      if (!Number.isFinite(h0 + h1 + h2 + h3)) continue;
      const isVisible = result.visible[idx] === 1;
      const verts = isVisible ? visVerts : hidVerts;
      const indices = isVisible ? visIdx : hidIdx;
      const quad = isVisible ? visQuads : hidQuads;
      const base = quad * 4;
      const corners: [number, number, number][] = [
        [ix - 0.5, iy - 0.5, h0],
        [ix + 0.5, iy - 0.5, h1],
        [ix + 0.5, iy + 0.5, h2],
        [ix - 0.5, iy + 0.5, h3],
      ];
      for (let c = 0; c < 4; c++) {
        const [cx, cy, h] = corners[c];
        ecefFromLonLatHeight(grid.west + cx * dLon, grid.south + cy * dLat, h + liftM, tmp);
        const len = Math.hypot(tmp[0], tmp[1], tmp[2]) || 1;
        const o = (base + c) * 8;
        verts[o] = tmp[0] - origin[0];
        verts[o + 1] = tmp[1] - origin[1];
        verts[o + 2] = tmp[2] - origin[2];
        verts[o + 3] = tmp[0] / len;
        verts[o + 4] = tmp[1] / len;
        verts[o + 5] = tmp[2] / len;
        verts[o + 6] = (c === 1 || c === 2) ? 1 : 0;
        verts[o + 7] = c >= 2 ? 1 : 0;
      }
      const ii = quad * 6;
      indices[ii] = base;
      indices[ii + 1] = base + 1;
      indices[ii + 2] = base + 2;
      indices[ii + 3] = base;
      indices[ii + 4] = base + 2;
      indices[ii + 5] = base + 3;
      if (isVisible) visQuads++;
      else hidQuads++;
    }
  }

  const part = (verts: Float32Array, indices: Uint32Array, quads: number, color: Color): ViewshedMeshPart | null =>
    quads > 0
      ? { vertices: verts.subarray(0, quads * 32), indices: indices.subarray(0, quads * 6), color, quadCount: quads }
      : null;
  return {
    origin,
    visible: part(visVerts, visIdx, visQuads, colorVisible),
    hidden: part(hidVerts, hidIdx, hidQuads, colorHidden),
    liftM,
  };
}

/** 四角高程无数据时参考的相邻格点偏移（左下、右下、右上、左上）。 */
const CORNER_NEIGHBOURS: ReadonlyArray<readonly [number, number]> = [[-1, -1], [0, -1], [0, 0], [-1, 0]];

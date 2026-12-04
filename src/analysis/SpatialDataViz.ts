import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';

/**
 * SpatialDataViz - 地理大数据空间分析纯计算库（无 GPU、无外部依赖）。
 *
 * 提供地理大数据可视化的**数据生成**算法，渲染由调用方组合 `Primitive` /
 * `Entity` 完成（public/examples/111 页即参考用法）：
 *
 * | 函数 | 用途 |
 * | --- | --- |
 * | {@link computeKdeGrid} | KDE 核密度估计连续场（热力图数据） |
 * | {@link computeIdwGrid} | IDW 反距离加权插值场 |
 * | {@link buildLiftedSurfaceMesh} | 标量格网 → 3D 抬升曲面网格（归一化 ECEF） |
 * | {@link computeDelaunay} | Bowyer-Watson 德劳内三角剖分 |
 * | {@link computeVoronoi} / {@link findNearestSite} | 泰森多边形与最近邻查询 |
 * | {@link computeScreenGridAggregate} | 屏幕像素网格聚合 |
 * | {@link computeSpiderfyOffsets} | 聚类气泡爆炸展开偏移 |
 * | {@link generateRiverFlowField} | 河道流场（水面网格 + 流速查询器） |
 *
 * ## 坐标约定
 * - 输入经纬度为**度**；格网输出行主序 `grid[iy * nx + ix]`（lon 西→东、
 *   lat 南→北，含边界——格点落在 bounds 四角上，同 `FloodAnalysis.heightGrid`）。
 * - 顶点换算一律经 {@link ecefFromLonLatHeight}（引擎单一来源，归一化
 *   WGS84 ECEF，赤道半径 = 1；禁止手写坐标换算是项目铁律）。
 * - 所有函数为纯函数；输入校验严格：空点集 / 非法 bounds / 非正带宽直接
 *   抛 `Error`；德劳内的重复点 / 共线点按去重过滤语义处理（见各函数文档）。
 */

// ─────────────────────────────────────────────────────────────────────────────
// 公共类型
// ─────────────────────────────────────────────────────────────────────────────

/** 经纬度包围盒（度）。不支持跨反子午线（要求 west < east、south < north）。 */
export interface GeoBounds {
  west: number;
  south: number;
  east: number;
  north: number;
}

/** KDE 输入点：经纬度（度）+ 可选权重（缺省 1，须 ≥ 0）。 */
export interface WeightedGeoPoint {
  lon: number;
  lat: number;
  weight?: number;
}

/** IDW 输入样本：经纬度（度）+ 标量值（任意有限值，可为负）。 */
export interface ScalarSample {
  lon: number;
  lat: number;
  value: number;
}

/** KDE / IDW 共用的归一化格网形状。 */
export interface ScalarGrid {
  /** 行主序格网 `grid[iy * nx + ix]`，归一化 [0,1]（max == min 时全 0）。 */
  grid: Float32Array;
  /** 格网列数（经度方向，≥ 2）。 */
  nx: number;
  /** 格网行数（纬度方向，≥ 2）。 */
  ny: number;
  bounds: GeoBounds;
}

/** {@link computeKdeGrid} 的结果。 */
export interface KdeGridResult extends ScalarGrid {
  /** 归一化格网最小值（有密度差异时 = 0）。 */
  min: number;
  /** 归一化格网最大值（有密度差异时 = 1）。 */
  max: number;
  /** 原始核密度最小值（度空间加权和，无量纲）。 */
  rawMin: number;
  /** 原始核密度最大值（图例标注峰值密度用）。 */
  rawMax: number;
  /** 峰值格点经度（度，argmax 格点坐标）。 */
  peakLon: number;
  /** 峰值格点纬度（度）。 */
  peakLat: number;
}

/** {@link computeIdwGrid} 的结果。 */
export interface IdwGridResult extends ScalarGrid {
  /** 归一化格网最小值。 */
  min: number;
  /** 归一化格网最大值。 */
  max: number;
  /** 原始插值最小值（图例标注用）。 */
  rawMin: number;
  /** 原始插值最大值（图例标注用）。 */
  rawMax: number;
}

/** 顶点色带采样函数：t ∈ [0,1] → {r,g,b} ∈ [0,1]（缺省 {@link sampleHeatRamp}）。 */
export type ColorRampFn = (t: number) => { r: number; g: number; b: number };

/** {@link buildLiftedSurfaceMesh} 的可选参数。 */
export interface LiftedSurfaceOptions {
  /** 曲面基座高度（米，整个曲面抬到此高度之上）。Default: `0` */
  baseHeightM?: number;
  /** 值 0 → 1 映射的抬升幅度（米）。必须 ≥ 0。Default: `0`（纯平面） */
  heightScaleM?: number;
  /** 顶点色带（缺省 {@link sampleHeatRamp}）。 */
  colorRamp?: ColorRampFn;
}

/** {@link buildLiftedSurfaceMesh} 输出的曲面网格（可直接喂 Primitive）。 */
export interface LiftedSurfaceMesh {
  /** 归一化 ECEF 顶点（3 floats/顶点，高度已折入）。 */
  positions: Float32Array;
  /** 平滑法线（3 floats/顶点，面法线面积加权累加后归一化）。 */
  normals: Float32Array;
  /** 格网 UV（2 floats/顶点：u 沿经度 0→1、v 沿纬度 0→1）。 */
  uvs: Float32Array;
  /** 顶点色（4 floats/顶点 rgba，色带 t = 归一化值）。 */
  colors: Float32Array;
  /** 三角形索引（上方看 CCW 为正面，同引擎 GeometryPipeline 约定）。 */
  indices: Uint32Array;
  /** 顶点数（= nx × ny）。 */
  vertexCount: number;
  /** 索引数（= (nx−1) × (ny−1) × 6）。 */
  indexCount: number;
  /** 包围盒中心归一化 ECEF（调用方做 RTC 减中心时用）。 */
  center: [number, number, number];
  bounds: GeoBounds;
  nx: number;
  ny: number;
  /** 实际生效的抬升幅度（米）。 */
  heightScaleM: number;
  /** 实际生效的基座高度（米）。 */
  baseHeightM: number;
}

/** {@link computeDelaunay} 结果。索引指向 {@link DelaunayResult.points}。 */
export interface DelaunayResult {
  /** 去重后实际参与剖分的点（保持输入顺序，重复点只保留首个）。 */
  points: Array<[number, number]>;
  /** 三角形顶点索引（每 3 个一条；全共线/有效点 < 3 时为空）。 */
  triangles: Uint32Array;
  /** 无向边去重列表（每条 `[a, b]` 满足 a < b）。 */
  edges: Array<[number, number]>;
}

/** 单个泰森多边形单元（站点最近邻影响域，已裁剪到 bounds 内）。 */
export interface VoronoiCell {
  /** 站点在去重后点表（`delaunay.points`）中的下标。 */
  site: number;
  /** 有序闭合凸多边形环（度，CCW，不重复首尾点）。 */
  polygon: Array<[number, number]>;
}

/** {@link computeVoronoi} 结果。 */
export interface VoronoiResult {
  /** 与去重后站点一一对应的单元列表。 */
  cells: VoronoiCell[];
  /** 内部实际使用的德劳内结果（demo 复用画三角网）。 */
  delaunay: DelaunayResult;
}

/** 屏幕像素网格聚合的输入点。 */
export interface ScreenPixelPoint {
  /** 屏幕像素坐标（CSS px，原点左上）。 */
  x: number;
  y: number;
  /** 聚合标量（点击数、权重等），缺省 0。 */
  value?: number;
}

/** 单个聚合单元格。 */
export interface ScreenGridCell {
  /** 列（`floor(x / cellSizePx)`，x 向右增）。 */
  col: number;
  /** 行（`floor(y / cellSizePx)`，y 向下增）。 */
  row: number;
  /** 落入该格的点数。 */
  count: number;
  /** 该格 value 之和。 */
  sum: number;
  /** 该格 value 均值（= sum / count）。 */
  mean: number;
  /** mean / maxMean（全空时 0），用于按格渲染强度。 */
  norm: number;
}

/** {@link computeScreenGridAggregate} 结果。 */
export interface ScreenGridResult {
  /** 实际生效的格边长（像素）。 */
  cellSizePx: number;
  /** 非空单元格，按 (row, col) 字典序。 */
  cells: ScreenGridCell[];
  /** 最大格均值（norm 归一化基准；全空时 0）。 */
  maxMean: number;
}

/** {@link computeSpiderfyOffsets} 的单个展开点。 */
export interface SpiderfyOffset {
  /** 展开后像素坐标（相对屏幕，同输入中心坐标系）。 */
  x: number;
  y: number;
  /** 展开腿方位角（弧度 ∈ [0, 2π)，从中心指向该点）。 */
  legAngle: number;
}

/** 河道流场可选参数。 */
export interface RiverFlowFieldOptions {
  /** 水面高度（米，缺省 0 = 椭球面）。 */
  baseHeightM?: number;
}

/** {@link generateRiverFlowField.sampleRiverVelocity} 的返回。 */
export interface RiverVelocitySample {
  /** 东向流速（m/s）。 */
  vx: number;
  /** 北向流速（m/s）。 */
  vy: number;
  /** 河岸距离系数 ∈ [0,1]：中心 1、岸边 0（泊肃叶抛物分布 1 − t²）。 */
  bankFactor: number;
  /** 合成流速（m/s，= baseSpeedMs × bankFactor）。 */
  speedMs: number;
  /** 到最近岸的距离占比 ∈ [0,1]（1 = 正中）。 */
  acrossRatio: number;
}

/**
 * {@link generateRiverFlowField} 的结果：带状水面网格 + 流速查询器。
 *
 * 网格顶点布局：每个中心线站点 2 个顶点（左/右岸），`indices` 为 CCW
 * （上方看为正面）三角形条带；`velocityX/Y`、`bankFactor` 与顶点一一对应。
 */
export interface RiverFlowField {
  /** 归一化 ECEF 水面顶点（3 floats/顶点，2 × stationCount 个）。 */
  positions: Float32Array;
  /** 法线（3 floats/顶点，径向朝上）。 */
  normals: Float32Array;
  /** UV（2 floats/顶点：u = 沿程归一化弧长 0→1，v = 横向左 1/右 0）。 */
  uvs: Float32Array;
  /** 顶点东向流速（m/s，1/顶点）。 */
  velocityX: Float32Array;
  /** 顶点北向流速（m/s，1/顶点）。 */
  velocityY: Float32Array;
  /** 顶点河岸距离系数（1/顶点，∈ [0,1]）。 */
  bankFactor: Float32Array;
  /** 三角形索引（(stationCount − 1) × 6 条）。 */
  indices: Uint32Array;
  /** 中心线站点数（= 去重后 centerline 长度，≥ 2）。 */
  stationCount: number;
  /** 河半宽（米）。 */
  halfWidthMeters: number;
  /** 基础流速（m/s，中心线处最大流速）。 */
  baseSpeedMs: number;
  /** 包围中心归一化 ECEF（RTC 用）。 */
  center: [number, number, number];
  /** 平滑切向站点表（东/北单位切向，调试/渲染箭头用）。 */
  stations: Array<{ lon: number; lat: number; tx: number; ty: number }>;
  /** 输入中心线副本（度）。 */
  centerline: Array<[number, number]>;
  /**
   * 流速查询器：查询 (lon, lat) 处流速。河道外返回 `null`；
   * 精确在中心线上（跨向 0）返回满速。
   */
  sampleRiverVelocity: (lon: number, lat: number) => RiverVelocitySample | null;
}

// ─────────────────────────────────────────────────────────────────────────────
// 内部工具
// ─────────────────────────────────────────────────────────────────────────────

const DEG2RAD = Math.PI / 180.0;
/** 纬度方向每度米数（WGS84 子午线弧长近似）。 */
export const METERS_PER_DEG_LAT = 111320.0;
/** IDW「与样本重合」判定阈值（度²，≈ 1e-5 米级地面距离的平方）。 */
const IDW_COINCIDE_EPS2 = 1e-20;

/** 校验 bounds 有限且 west < east、south < north（不支持跨反子午线）。 */
function _validateBounds(b: GeoBounds, fnName: string): void {
  if (
    !Number.isFinite(b.west) || !Number.isFinite(b.south) ||
    !Number.isFinite(b.east) || !Number.isFinite(b.north)
  ) {
    throw new Error(`${fnName}: bounds 含非有限值`);
  }
  if (b.west >= b.east) {
    throw new Error(`${fnName}: bounds.west (${b.west}) 必须 < east (${b.east})，不支持跨反子午线`);
  }
  if (b.south >= b.north) {
    throw new Error(`${fnName}: bounds.south (${b.south}) 必须 < north (${b.north})`);
  }
}

/** 校验 nx/ny ≥ 2（非整数向下取整）。 */
function _validateGridN(v: number, name: string, fnName: string): number {
  if (!Number.isFinite(v) || v < 2) {
    throw new Error(`${fnName}: ${name} 必须 >= 2，收到 ${v}`);
  }
  return Math.floor(v);
}

/** 校验单点经纬度有限。 */
function _validatePoint(lon: number, lat: number, fnName: string, i: number): void {
  if (!Number.isFinite(lon) || !Number.isFinite(lat)) {
    throw new Error(`${fnName}: 第 ${i} 个点经纬度非有限（lon=${lon}, lat=${lat}）`);
  }
}

/**
 * 归一化格网到 [0,1]：span > 0 时输出 (v−min)/(max−min) 且 min=0/max=1；
 * 全等值时格网全 0（min=max=0）——不产 NaN。
 */
function _normalizeGrid(raw: Float32Array): { grid: Float32Array; min: number; max: number } {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < raw.length; i++) {
    const v = raw[i];
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const grid = new Float32Array(raw.length);
  const span = max - min;
  if (span > 0) {
    const inv = 1.0 / span;
    for (let i = 0; i < raw.length; i++) {
      grid[i] = (raw[i] - min) * inv;
    }
    return { grid, min: 0, max: 1 };
  }
  return { grid, min: 0, max: 0 };
}

/** 格点经纬度（含边界，同 FloodAnalysis.heightGrid）。 */
function _nodeLonLat(
  bounds: GeoBounds, nx: number, ny: number, ix: number, iy: number,
): [number, number] {
  return [
    bounds.west + ((bounds.east - bounds.west) * ix) / (nx - 1),
    bounds.south + ((bounds.north - bounds.south) * iy) / (ny - 1),
  ];
}

/**
 * 热力色带（deep blue → cyan → green → yellow → red）。
 * 供 {@link buildLiftedSurfaceMesh} 顶点色与 111 页纹理/图例同源使用。
 */
export function sampleHeatRamp(t: number): { r: number; g: number; b: number } {
  const stops: Array<[number, number, number, number]> = [
    // [t, r, g, b]
    [0.0, 0.03, 0.07, 0.35],
    [0.25, 0.05, 0.55, 0.8],
    [0.5, 0.25, 0.75, 0.3],
    [0.75, 0.95, 0.78, 0.15],
    [1.0, 0.85, 0.16, 0.12],
  ];
  const x = Number.isFinite(t) ? (t < 0 ? 0 : t > 1 ? 1 : t) : 0;
  for (let i = 1; i < stops.length; i++) {
    if (x <= stops[i][0]) {
      const span = stops[i][0] - stops[i - 1][0];
      const f = span > 0 ? (x - stops[i - 1][0]) / span : 0;
      return {
        r: stops[i - 1][1] + (stops[i][1] - stops[i - 1][1]) * f,
        g: stops[i - 1][2] + (stops[i][2] - stops[i - 1][2]) * f,
        b: stops[i - 1][3] + (stops[i][3] - stops[i - 1][3]) * f,
      };
    }
  }
  const last = stops[stops.length - 1];
  return { r: last[1], g: last[2], b: last[3] };
}

// ─────────────────────────────────────────────────────────────────────────────
// KDE 核密度估计
// ─────────────────────────────────────────────────────────────────────────────

/**
 * KDE（核密度估计）连续场：高斯核在 nx×ny 格点上求和。
 *
 * density(x) = Σᵢ wᵢ · exp(−dᵢ² / (2h²))。dᵢ 为「度空间」距离——经度差按
 * bounds 平均纬度的 cos 折算（≈ 地面等距），带宽 `bandwidthDeg` 语义为折算
 * 后的各向同性带宽（度）。dᵢ > 3h 的点对跳过（exp 系数 < 0.011，O(n·格点)
 * 的有效剪枝，密度语义差异可忽略）。
 *
 * 输出 `grid` 归一化 [0,1]（max == min 时全 0——含全零权重、单点粗网格都
 * 不会崩），`min/max` 为归一化格网极值，`rawMin/rawMax` 为原始密度极值，
 * `peakLon/peakLat` 为 argmax 格点坐标（对称单簇时即簇心）。
 *
 * @param points - 事件点集（≥ 1；权重缺省 1，负/非有限权重抛错）
 * @param bounds - 分析区（度）
 * @param nx - 经度方向格点数（≥ 2）
 * @param ny - 纬度方向格点数（≥ 2）
 * @param bandwidthDeg - 高斯核带宽（度，> 0；量级 ≈ 簇直径的 1/3 ~ 1/2）
 */
export function computeKdeGrid(
  points: WeightedGeoPoint[],
  bounds: GeoBounds,
  nx: number,
  ny: number,
  bandwidthDeg: number,
): KdeGridResult {
  if (!points || points.length === 0) {
    throw new Error('computeKdeGrid: points 不能为空');
  }
  _validateBounds(bounds, 'computeKdeGrid');
  const NX = _validateGridN(nx, 'nx', 'computeKdeGrid');
  const NY = _validateGridN(ny, 'ny', 'computeKdeGrid');
  if (!Number.isFinite(bandwidthDeg) || bandwidthDeg <= 0) {
    throw new Error(`computeKdeGrid: bandwidthDeg 必须 > 0，收到 ${bandwidthDeg}`);
  }

  const weights = new Float64Array(points.length);
  let weightSum = 0;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    _validatePoint(p.lon, p.lat, 'computeKdeGrid', i);
    const w = p.weight ?? 1.0;
    if (!Number.isFinite(w) || w < 0) {
      throw new Error(`computeKdeGrid: 第 ${i} 个点权重非法（须 ≥ 0 且有限），收到 ${w}`);
    }
    weights[i] = w;
    weightSum += w;
  }
  if (weightSum === 0) {
    throw new Error('computeKdeGrid: 所有点权重之和为 0，密度场无定义');
  }

  const cosLat = Math.cos(((bounds.south + bounds.north) / 2) * DEG2RAD);
  const inv2h2 = 1.0 / (2.0 * bandwidthDeg * bandwidthDeg);
  const cutoff = 3.0 * bandwidthDeg;

  const raw = new Float32Array(NX * NY);
  let rawMin = Infinity;
  let rawMax = -Infinity;
  for (let iy = 0; iy < NY; iy++) {
    for (let ix = 0; ix < NX; ix++) {
      const [gx, gy] = _nodeLonLat(bounds, NX, NY, ix, iy);
      let sum = 0;
      for (let i = 0; i < points.length; i++) {
        const dx = (points[i].lon - gx) * cosLat;
        const dy = points[i].lat - gy;
        const d2 = dx * dx + dy * dy;
        if (d2 > cutoff * cutoff) continue; // 3σ 剪枝
        sum += weights[i] * Math.exp(-d2 * inv2h2);
      }
      raw[iy * NX + ix] = sum;
      if (sum < rawMin) rawMin = sum;
      if (sum > rawMax) rawMax = sum;
    }
  }

  const { grid, min, max } = _normalizeGrid(raw);

  let peakIdx = 0;
  for (let i = 1; i < grid.length; i++) {
    if (grid[i] > grid[peakIdx]) peakIdx = i;
  }
  const [peakLon, peakLat] = _nodeLonLat(bounds, NX, NY, peakIdx % NX, Math.floor(peakIdx / NX));

  return { grid, nx: NX, ny: NY, bounds, min, max, rawMin, rawMax, peakLon, peakLat };
}

// ─────────────────────────────────────────────────────────────────────────────
// IDW 反距离加权
// ─────────────────────────────────────────────────────────────────────────────

/**
 * IDW（反距离加权）插值场：value(x) = Σ(vᵢ/dᵢᵖ) / Σ(1/dᵢᵖ)。
 *
 * **精确插值**：格点与某样本重合（距离² < 1e-20 度²，≈ 1e-5 米级）时直接
 * 取该样本值——既杜绝 0^−p 除零产 NaN，也保证样本处逐位还原。幂指数
 * `power` 须 > 0（缺省 2）。两等值样本连线中点按对称性取均值。
 *
 * 输出同 {@link computeKdeGrid}：`grid` 归一化 [0,1]，`min/max` 为归一化
 * 极值，`rawMin/rawMax` 为原始插值极值。
 *
 * @param samples - 采样点（≥ 1；值任意有限标量，可为负）
 */
export function computeIdwGrid(
  samples: ScalarSample[],
  bounds: GeoBounds,
  nx: number,
  ny: number,
  power = 2.0,
): IdwGridResult {
  if (!samples || samples.length === 0) {
    throw new Error('computeIdwGrid: samples 不能为空');
  }
  _validateBounds(bounds, 'computeIdwGrid');
  const NX = _validateGridN(nx, 'nx', 'computeIdwGrid');
  const NY = _validateGridN(ny, 'ny', 'computeIdwGrid');
  if (!Number.isFinite(power) || power <= 0) {
    throw new Error(`computeIdwGrid: power 必须 > 0，收到 ${power}`);
  }
  const cosLat = Math.cos(((bounds.south + bounds.north) / 2) * DEG2RAD);
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    _validatePoint(s.lon, s.lat, 'computeIdwGrid', i);
    if (!Number.isFinite(s.value)) {
      throw new Error(`computeIdwGrid: 第 ${i} 个样本 value 非有限`);
    }
  }

  const raw = new Float32Array(NX * NY);
  let rawMin = Infinity;
  let rawMax = -Infinity;
  for (let iy = 0; iy < NY; iy++) {
    for (let ix = 0; ix < NX; ix++) {
      const [gx, gy] = _nodeLonLat(bounds, NX, NY, ix, iy);
      let wSum = 0;
      let vSum = 0;
      let hitIdx = -1;
      for (let i = 0; i < samples.length; i++) {
        const dx = (samples[i].lon - gx) * cosLat;
        const dy = samples[i].lat - gy;
        const d2 = dx * dx + dy * dy;
        if (d2 < IDW_COINCIDE_EPS2) {
          hitIdx = i; // 与样本重合：精确还原，杜绝除零
          break;
        }
        const w = 1.0 / Math.pow(d2, power / 2.0); // d^−p（用 d² 幂等价，省 sqrt）
        wSum += w;
        vSum += samples[i].value * w;
      }
      const v = hitIdx >= 0 ? samples[hitIdx].value : vSum / wSum;
      raw[iy * NX + ix] = v;
      if (v < rawMin) rawMin = v;
      if (v > rawMax) rawMax = v;
    }
  }

  const { grid, min, max } = _normalizeGrid(raw);
  return { grid, nx: NX, ny: NY, bounds, min, max, rawMin, rawMax };
}

// ─────────────────────────────────────────────────────────────────────────────
// 3D 抬升曲面
// ─────────────────────────────────────────────────────────────────────────────

/**
 * 标量格网 → 3D 抬升曲面网格：每个格点抬升到 `baseHeightM + value ×
 * heightScaleM`（米），经 {@link ecefFromLonLatHeight} 投影为归一化 ECEF，
 * 附平滑法线、格网 UV、热力顶点色与 CCW 三角形索引。输出经
 * `GeometryPipeline.interleave(positions, normals, uvs)` 后可直接构造
 * `Primitive`（顶点色/UV 供自定义 shader 或格网值贴图映射）。
 *
 * @param field - {@link computeKdeGrid} / {@link computeIdwGrid} 的返回
 *                （或任何 `{ grid, nx≥2, ny≥2, bounds }`；值超出 [0,1] 按
 *                clamp 处理）
 * @param heightScaleM - 值 0→1 的抬升幅度（米，≥ 0）
 * @param options - `baseHeightM`（基座高度，缺省 0）/ `colorRamp`（顶点色带）
 */
export function buildLiftedSurfaceMesh(
  field: ScalarGrid,
  heightScaleM: number,
  options?: LiftedSurfaceOptions,
): LiftedSurfaceMesh {
  if (!field || !field.grid || !(field.nx >= 2) || !(field.ny >= 2) || !field.bounds) {
    throw new Error('buildLiftedSurfaceMesh: field 须含 grid/nx≥2/ny≥2/bounds');
  }
  if (!Number.isFinite(heightScaleM) || heightScaleM < 0) {
    throw new Error(`buildLiftedSurfaceMesh: heightScaleM 必须 >= 0，收到 ${heightScaleM}`);
  }
  const baseHeightM = options?.baseHeightM ?? 0;
  if (!Number.isFinite(baseHeightM)) {
    throw new Error(`buildLiftedSurfaceMesh: baseHeightM 非有限：${baseHeightM}`);
  }
  const ramp = options?.colorRamp ?? sampleHeatRamp;
  const { grid, nx, ny, bounds } = field;
  _validateBounds(bounds, 'buildLiftedSurfaceMesh');

  const vertexCount = nx * ny;
  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const colors = new Float32Array(vertexCount * 4);
  const indices = new Uint32Array((nx - 1) * (ny - 1) * 6);

  const tmp: [number, number, number] = [0, 0, 0];
  let sumX = 0;
  let sumY = 0;
  let sumZ = 0;
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const i = iy * nx + ix;
      const t = grid[i] < 0 ? 0 : grid[i] > 1 ? 1 : grid[i];
      const h = baseHeightM + t * heightScaleM;
      const [lon, lat] = _nodeLonLat(bounds, nx, ny, ix, iy);
      ecefFromLonLatHeight(lon, lat, h, tmp);
      positions[i * 3] = tmp[0];
      positions[i * 3 + 1] = tmp[1];
      positions[i * 3 + 2] = tmp[2];
      uvs[i * 2] = ix / (nx - 1);
      uvs[i * 2 + 1] = iy / (ny - 1);
      const c = ramp(t);
      colors[i * 4] = c.r;
      colors[i * 4 + 1] = c.g;
      colors[i * 4 + 2] = c.b;
      colors[i * 4 + 3] = 1.0;
      sumX += tmp[0];
      sumY += tmp[1];
      sumZ += tmp[2];
    }
  }
  const invV = 1.0 / vertexCount;
  const center: [number, number, number] = [sumX * invV, sumY * invV, sumZ * invV];

  // 索引：上方看 CCW。A=(ix,iy)，B=+x，C=+y，D=(+x,+y)：
  // (A,B,D) 与 (A,D,C)（cross(B−A, D−A) > 0，同引擎正面约定）
  let ii = 0;
  for (let iy = 0; iy < ny - 1; iy++) {
    for (let ix = 0; ix < nx - 1; ix++) {
      const a = iy * nx + ix;
      const b = a + 1;
      const c = a + nx;
      const d = a + nx + 1;
      indices[ii++] = a;
      indices[ii++] = b;
      indices[ii++] = d;
      indices[ii++] = a;
      indices[ii++] = d;
      indices[ii++] = c;
    }
  }

  // 平滑法线：面法线（未归一化叉积 = 面积加权）累加后归一化
  for (let t = 0; t < indices.length; t += 3) {
    const ia = indices[t] * 3;
    const ib = indices[t + 1] * 3;
    const ic = indices[t + 2] * 3;
    const ax = positions[ia], ay = positions[ia + 1], az = positions[ia + 2];
    const bx = positions[ib], by = positions[ib + 1], bz = positions[ib + 2];
    const cx2 = positions[ic], cy2 = positions[ic + 1], cz2 = positions[ic + 2];
    const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const e2x = cx2 - ax, e2y = cy2 - ay, e2z = cz2 - az;
    const fx = e1y * e2z - e1z * e2y;
    const fy = e1z * e2x - e1x * e2z;
    const fz = e1x * e2y - e1y * e2x;
    normals[ia] += fx; normals[ia + 1] += fy; normals[ia + 2] += fz;
    normals[ib] += fx; normals[ib + 1] += fy; normals[ib + 2] += fz;
    normals[ic] += fx; normals[ic + 1] += fy; normals[ic + 2] += fz;
  }
  for (let i = 0; i < vertexCount; i++) {
    const nxc = normals[i * 3];
    const nyc = normals[i * 3 + 1];
    const nzc = normals[i * 3 + 2];
    const mag = Math.hypot(nxc, nyc, nzc);
    if (mag > 1e-20) {
      normals[i * 3] = nxc / mag;
      normals[i * 3 + 1] = nyc / mag;
      normals[i * 3 + 2] = nzc / mag;
    }
  }

  return {
    positions, normals, uvs, colors, indices,
    vertexCount, indexCount: indices.length,
    center, bounds, nx, ny,
    heightScaleM, baseHeightM,
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// Delaunay 三角剖分（Bowyer-Watson）
// ─────────────────────────────────────────────────────────────────────────────

/** 剖分过程的可变三角形记录（输出前过滤超级顶点/退化）。 */
interface _TriWork {
  v0: number;
  v1: number;
  v2: number;
  bad: boolean;
}

/** 无向边 (a,b) 是否为三角形的一条边。 */
function _triHasEdge(t: _TriWork, a: number, b: number): boolean {
  return (
    (t.v0 === a && t.v1 === b) || (t.v1 === a && t.v0 === b) ||
    (t.v1 === a && t.v2 === b) || (t.v2 === a && t.v1 === b) ||
    (t.v2 === a && t.v0 === b) || (t.v0 === a && t.v2 === b)
  );
}

/**
 * Delaunay 三角剖分（完整 Bowyer-Watson：超级三角形 + 逐点插入 +
 * 空外接圆性质）。
 *
 * **重复点**（相对包围尺度 < 1e-9）去重（保留首个，输出 `points` 即去重
 * 后的点，索引均指向它）；**退化三角形**（零面积，含共线情形）在建网中
 * 被识别替换并在输出前再过滤——全共线输入返回空 `triangles`/`edges`
 * （无 crash、无退化三角形泄漏）。
 *
 * 输出三角形严格满足**空外接圆性质**（任何其他点不严格落入任一三角形
 * 外接圆内；四点共圆的临界情形按尺度相对容差处理）。
 *
 * @param points - 点集（任意 2D 平面单位；≥ 3 个非共线点才有三角形）
 */
export function computeDelaunay(points: Array<[number, number]>): DelaunayResult {
  if (!points || points.length === 0) {
    return { points: [], triangles: new Uint32Array(0), edges: [] };
  }
  for (let i = 0; i < points.length; i++) {
    _validatePoint(points[i][0], points[i][1], 'computeDelaunay', i);
  }

  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of points) {
    if (p[0] < minX) minX = p[0];
    if (p[0] > maxX) maxX = p[0];
    if (p[1] < minY) minY = p[1];
    if (p[1] > maxY) maxY = p[1];
  }
  const extent = Math.max(maxX - minX, maxY - minY, 1e-12);
  const dupEps2 = (extent * 1e-9) * (extent * 1e-9);

  // 去重（保留首个）
  const kept: Array<[number, number]> = [];
  for (const p of points) {
    let dup = false;
    for (let j = 0; j < kept.length; j++) {
      const dx = kept[j][0] - p[0];
      const dy = kept[j][1] - p[1];
      if (dx * dx + dy * dy <= dupEps2) {
        dup = true;
        break;
      }
    }
    if (!dup) kept.push([p[0], p[1]]);
  }

  const edgesOut: Array<[number, number]> = [];
  if (kept.length < 3) {
    return { points: kept, triangles: new Uint32Array(0), edges: edgesOut };
  }

  const n = kept.length;
  const areaEps = extent * extent * 1e-13; // 零面积（退化）判定
  const cerEps = extent * extent * 1e-12; // 外接圆「严格内部」判定

  // 超级三角形（全输入点 × 31 倍裕量，外接圆必盖住全部点）
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const dM = extent * 31;
  const verts: Array<[number, number]> = kept.slice();
  verts.push([cx - dM, cy - dM], [cx + dM, cy - dM], [cx, cy + dM]);
  const S0 = n; // 超级顶点下标基址

  let tris: _TriWork[] = [{ v0: S0, v1: S0 + 1, v2: S0 + 2, bad: false }];

  for (let pi = 0; pi < n; pi++) {
    const px = kept[pi][0];
    const py = kept[pi][1];

    // 1) 收集 bad 三角形（点严格在外接圆内，或三角形自身退化）
    const badList: _TriWork[] = [];
    for (const tri of tris) {
      const ax = verts[tri.v0][0], ay = verts[tri.v0][1];
      const bx = verts[tri.v1][0], by = verts[tri.v1][1];
      const cx3 = verts[tri.v2][0], cy3 = verts[tri.v2][1];
      const area2 = (bx - ax) * (cy3 - ay) - (by - ay) * (cx3 - ax);
      if (area2 * area2 < areaEps) {
        tri.bad = true; // 退化：无条件替换
        badList.push(tri);
        continue;
      }
      // 提升（lifted）行列式：> 0 ⇔ p 严格在 CCW 三角形外接圆内
      const adx = ax - px, ady = ay - py;
      const bdx = bx - px, bdy = by - py;
      const cdx = cx3 - px, cdy = cy3 - py;
      const alift = adx * adx + ady * ady;
      const blift = bdx * bdx + bdy * bdy;
      const clift = cdx * cdx + cdy * cdy;
      const ab = adx * bdy - bdx * ady;
      const bc = bdx * cdy - cdx * bdy;
      const ca = cdx * ady - adx * cdy;
      const det = ab * clift + bc * alift + ca * blift;
      tri.bad = det > cerEps;
      if (tri.bad) badList.push(tri);
    }
    if (badList.length === 0) {
      continue; // 理论不可达（超级三角形外接圆覆盖全输入域）；防御性跳过
    }

    // 2) 多边形洞边界：bad 集合的有向边中不被其他 bad 三角形共享的边
    const poly: Array<[number, number]> = [];
    for (const tri of badList) {
      const es: Array<[number, number]> = [
        [tri.v0, tri.v1], [tri.v1, tri.v2], [tri.v2, tri.v0],
      ];
      for (const [a, b] of es) {
        let shared = false;
        for (const other of badList) {
          if (other !== tri && _triHasEdge(other, a, b)) {
            shared = true;
            break;
          }
        }
        if (!shared) poly.push([a, b]);
      }
    }

    // 3) 移除 bad，扇形重剖洞边界
    tris = tris.filter((t) => !t.bad);
    for (const [a, b] of poly) {
      tris.push({ v0: a, v1: b, v2: pi, bad: false });
    }
  }

  // 输出：去超级顶点 + 去退化
  const finalTris: number[] = [];
  for (const tri of tris) {
    if (tri.v0 >= S0 || tri.v1 >= S0 || tri.v2 >= S0) continue;
    const ax = verts[tri.v0][0], ay = verts[tri.v0][1];
    const bx = verts[tri.v1][0], by = verts[tri.v1][1];
    const cx3 = verts[tri.v2][0], cy3 = verts[tri.v2][1];
    const area2 = (bx - ax) * (cy3 - ay) - (by - ay) * (cx3 - ax);
    if (area2 * area2 < areaEps) continue; // 共线退化不泄漏
    finalTris.push(tri.v0, tri.v1, tri.v2);
  }
  const triangles = new Uint32Array(finalTris);

  const seen = new Set<string>();
  for (let i = 0; i < triangles.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const a = triangles[i + k];
      const b = triangles[i + ((k + 1) % 3)];
      const key = a < b ? `${a}_${b}` : `${b}_${a}`;
      if (!seen.has(key)) {
        seen.add(key);
        edgesOut.push(a < b ? [a, b] : [b, a]);
      }
    }
  }

  return { points: kept, triangles, edges: edgesOut };
}

// ─────────────────────────────────────────────────────────────────────────────
// Voronoi 泰森多边形
// ─────────────────────────────────────────────────────────────────────────────

/** 外心（外接圆心）：非退化三角形（d = 4·2·area ≠ 0）返回有限值。 */
function _circumcenter(
  ax: number, ay: number,
  bx: number, by: number,
  cx: number, cy: number,
): [number, number] {
  const d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
  const a2 = ax * ax + ay * ay;
  const b2 = bx * bx + by * by;
  const c2 = cx * cx + cy * cy;
  return [
    (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d,
    (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d,
  ];
}

/**
 * Sutherland–Hodgman 多边形 × CCW 凸裁剪窗：逐边 half-plane「保留内侧」
 * 裁剪，边界穿越点线性求交补入。输入输出均 CCW。
 */
function _clipPolyByConvex(
  poly: Array<[number, number]>,
  clipper: Array<[number, number]>,
): Array<[number, number]> {
  let out = poly;
  const m = clipper.length;
  for (let e = 0; e < m && out.length > 0; e++) {
    const ax = clipper[e][0];
    const ay = clipper[e][1];
    const dx = clipper[(e + 1) % m][0] - ax;
    const dy = clipper[(e + 1) % m][1] - ay;
    const next: Array<[number, number]> = [];
    const k = out.length;
    for (let i = 0; i < k; i++) {
      const cur = out[i];
      const nxt = out[(i + 1) % k];
      const cCur = dx * (cur[1] - ay) - dy * (cur[0] - ax);
      const cNxt = dx * (nxt[1] - ay) - dy * (nxt[0] - ax);
      if (cCur >= 0) next.push(cur);
      if ((cCur > 0 && cNxt < 0) || (cCur < 0 && cNxt > 0)) {
        const t = cCur / (cCur - cNxt);
        next.push([cur[0] + (nxt[0] - cur[0]) * t, cur[1] + (nxt[1] - cur[1]) * t]);
      }
    }
    out = next;
  }
  return out;
}

/** 直线 half-plane 裁剪（保留 n·p ≤ c 侧）。 */
function _clipPolyByHalfPlane(
  poly: Array<[number, number]>,
  nx: number, ny: number, c: number,
): Array<[number, number]> {
  const out: Array<[number, number]> = [];
  const k = poly.length;
  for (let i = 0; i < k; i++) {
    const cur = poly[i];
    const nxt = poly[(i + 1) % k];
    const cCur = nx * cur[0] + ny * cur[1] - c;
    const cNxt = nx * nxt[0] + ny * nxt[1] - c;
    if (cCur <= 0) out.push(cur);
    if ((cCur < 0 && cNxt > 0) || (cCur > 0 && cNxt < 0)) {
      const t = cCur / (cCur - cNxt);
      out.push([cur[0] + (nxt[0] - cur[0]) * t, cur[1] + (nxt[1] - cur[1]) * t]);
    }
  }
  return out;
}

/** 矩形 CCW 顶点序列（裁剪窗/补角用）。 */
function _rectClipper(b: GeoBounds): Array<[number, number]> {
  return [[b.west, b.south], [b.east, b.south], [b.east, b.north], [b.west, b.north]];
}

/** 矩形边界上一点的 CCW 周长参数（∈ [0,4)：下→右→上→左，(w,s) 角为 0）。 */
function _rectPerimeterParam(b: GeoBounds, p: [number, number]): number {
  const w = b.west, s = b.south, e = b.east, n = b.north;
  const eps = Math.max(e - w, n - s) * 1e-9;
  if (Math.abs(p[1] - s) <= eps && p[0] >= w - eps && p[0] <= e + eps) {
    return (p[0] - w) / Math.max(e - w, 1e-30);
  }
  if (Math.abs(p[0] - e) <= eps && p[1] >= s - eps && p[1] <= n + eps) {
    return 1 + (p[1] - s) / Math.max(n - s, 1e-30);
  }
  if (Math.abs(p[1] - n) <= eps && p[0] >= w - eps && p[0] <= e + eps) {
    return 2 + (e - p[0]) / Math.max(e - w, 1e-30);
  }
  return 3 + (n - p[1]) / Math.max(n - s, 1e-30);
}

/**
 * 射线 × 矩形求交（slab 法，t ≥ 0）：起点在矩形内时 t = 0（返回起点）。
 * 无交（起点外且背离）/ 方向零向量返回 null。
 */
function _rayRectIntersect(
  ox: number, oy: number,
  dx: number, dy: number,
  b: GeoBounds,
): [number, number] | null {
  if (dx === 0 && dy === 0) return null;
  const w = b.west, s = b.south, e = b.east, n = b.north;
  let tMin = 0;
  let tMax = Infinity;
  if (dx !== 0) {
    let t1 = (w - ox) / dx;
    let t2 = (e - ox) / dx;
    if (t1 > t2) { const tt = t1; t1 = t2; t2 = tt; }
    tMin = Math.max(tMin, t1);
    tMax = Math.min(tMax, t2);
  } else if (ox < w || ox > e) {
    return null;
  }
  if (dy !== 0) {
    let t1 = (s - oy) / dy;
    let t2 = (n - oy) / dy;
    if (t1 > t2) { const tt = t1; t1 = t2; t2 = tt; }
    tMin = Math.max(tMin, t1);
    tMax = Math.min(tMax, t2);
  } else if (oy < s || oy > n) {
    return null;
  }
  if (tMax < tMin) return null;
  const t = tMin;
  return [ox + t * dx, oy + t * dy];
}

/** 站点 i 处三角形 t 的扇形角平分方向辐角（两条 i-边单位向量和）。 */
function _wedgeBisectorAngle(
  pts: Array<[number, number]>,
  triangles: Uint32Array,
  site: number,
  t: number,
): number {
  const a = triangles[t * 3];
  const b = triangles[t * 3 + 1];
  const c = triangles[t * 3 + 2];
  const sx = pts[site][0];
  const sy = pts[site][1];
  const others = a === site ? [b, c] : b === site ? [a, c] : [a, b];
  const ux = pts[others[0]][0] - sx, uy = pts[others[0]][1] - sy;
  const vx = pts[others[1]][0] - sx, vy = pts[others[1]][1] - sy;
  const mu = Math.hypot(ux, uy) || 1e-30;
  const mv = Math.hypot(vx, vy) || 1e-30;
  return Math.atan2(uy / mu + vy / mv, ux / mu + vx / mv);
}

/**
 * 开链端收口射线：端三角形内指定 i-边界边（邻居 u）的中垂线方向，取
 * 「背离对顶点 v」一侧（v 为三角形中除 site、u 外的第三个顶点）。
 */
function _bisectorRayDir(
  pts: Array<[number, number]>,
  triangles: Uint32Array,
  t: number,
  site: number,
  u: number,
  ccx: number, ccy: number,
): [number, number] {
  const a = triangles[t * 3];
  const b = triangles[t * 3 + 1];
  const c = triangles[t * 3 + 2];
  const others = a === site ? [b, c] : b === site ? [a, c] : [a, b];
  const v = others[0] === u ? others[1] : others[0]; // 对顶点（非 site、非 u）
  const sx = pts[site][0];
  const sy = pts[site][1];
  const ux = pts[u][0] - sx;
  const uy = pts[u][1] - sy;
  let dx = -uy;
  let dy = ux;
  const mag = Math.hypot(dx, dy) || 1e-30;
  dx /= mag;
  dy /= mag;
  if (dx * (pts[v][0] - ccx) + dy * (pts[v][1] - ccy) > 0) {
    dx = -dx;
    dy = -dy;
  }
  return [dx, dy];
}

/** 端三角形内「重数 1」的 i-边邻居列表（0/1/2 个）。 */
function _boundaryUsOfTri(
  triangles: Uint32Array,
  t: number,
  site: number,
  iEdgeCount: Map<number, number>,
): number[] {
  const a = triangles[t * 3];
  const b = triangles[t * 3 + 1];
  const c = triangles[t * 3 + 2];
  const us = a === site ? [b, c] : b === site ? [a, c] : [a, b];
  const out: number[] = [];
  for (const u of us) {
    if ((iEdgeCount.get(u) ?? 0) === 1) out.push(u);
  }
  return out;
}

/**
 * Voronoi 泰森多边形：德劳内对偶（外心链）构造每个站点的有序凸多边形，
 * 边界站点的开链以「边界边中垂线射线 ∩ bounds」收口并按矩形周长补角，
 * 最后统一 Sutherland–Hodgman 裁剪到 bounds；装配退化（射线无交 / 顶点
 * 不足）的单元回退到「矩形 × 全部德劳内邻居中垂线半平面」的同一 SH 裁剪
 * （数学上等价的精确单元）。
 *
 * 输出每单元为 CCW 闭合环（不重复首尾点）、全部顶点 ∈ bounds。
 *
 * @param points - 站点（度；去重语义同 {@link computeDelaunay}，`cells[i].site`
 *                 对应 `result.delaunay.points`）
 * @param bounds - 裁剪窗（度）
 */
export function computeVoronoi(
  points: Array<[number, number]>,
  bounds: GeoBounds,
): VoronoiResult {
  _validateBounds(bounds, 'computeVoronoi');
  const dl = computeDelaunay(points);
  const pts = dl.points;
  const n = pts.length;
  const cells: VoronoiCell[] = [];
  if (n === 0) return { cells, delaunay: dl };

  const neighbors: Set<number>[] = new Array(n);
  const incident: number[][] = new Array(n);
  for (let i = 0; i < n; i++) {
    neighbors[i] = new Set<number>();
    incident[i] = [];
  }
  const triCount = dl.triangles.length / 3;
  const centers: Array<[number, number]> = new Array(triCount);
  for (let t = 0; t < triCount; t++) {
    const a = dl.triangles[t * 3];
    const b = dl.triangles[t * 3 + 1];
    const c = dl.triangles[t * 3 + 2];
    neighbors[a].add(b); neighbors[a].add(c);
    neighbors[b].add(a); neighbors[b].add(c);
    neighbors[c].add(a); neighbors[c].add(b);
    incident[a].push(t);
    incident[b].push(t);
    incident[c].push(t);
    centers[t] = _circumcenter(pts[a][0], pts[a][1], pts[b][0], pts[b][1], pts[c][0], pts[c][1]);
  }

  const iEdgeCount = new Map<number, number>();
  const rect = _rectClipper(bounds);

  for (let i = 0; i < n; i++) {
    const inc = incident[i];
    let polygon: Array<[number, number]> | null = null;

    if (inc.length > 0) {
      iEdgeCount.clear();
      for (const t of inc) {
        const a = dl.triangles[t * 3];
        const b = dl.triangles[t * 3 + 1];
        const c = dl.triangles[t * 3 + 2];
        const us = a === i ? [b, c] : b === i ? [a, c] : [a, b];
        for (const u of us) {
          iEdgeCount.set(u, (iEdgeCount.get(u) ?? 0) + 1);
        }
      }

      const sorted = inc.slice().sort(
        (t1, t2) =>
          _wedgeBisectorAngle(pts, dl.triangles, i, t1) -
          _wedgeBisectorAngle(pts, dl.triangles, i, t2),
      );
      const chain: Array<[number, number]> = sorted.map((t) => centers[t]);

      let hasBoundary = false;
      for (const cnt of iEdgeCount.values()) {
        if (cnt === 1) {
          hasBoundary = true;
          break;
        }
      }

      if (!hasBoundary) {
        // 内部站点：外心链自成闭合凸环
        polygon = chain;
      } else {
        // 开链收口：两端边界边中垂线射线 ∩ bounds（k == 1 时两端取同
        // 一三角形的两条不同边界边）
        const t1 = sorted[0];
        const tk = sorted[sorted.length - 1];
        const b1 = _boundaryUsOfTri(dl.triangles, t1, i, iEdgeCount);
        const bk = _boundaryUsOfTri(dl.triangles, tk, i, iEdgeCount);
        if (b1.length > 0 && bk.length > 0) {
          const u1 = b1[0];
          const uk = bk[bk.length - 1];
          const c1 = chain[0];
          const ck = chain[chain.length - 1];
          const r1 = _bisectorRayDir(pts, dl.triangles, t1, i, u1, c1[0], c1[1]);
          const rk = _bisectorRayDir(pts, dl.triangles, tk, i, uk, ck[0], ck[1]);
          const q1 = _rayRectIntersect(c1[0], c1[1], r1[0], r1[1], bounds);
          const qk = _rayRectIntersect(ck[0], ck[1], rk[0], rk[1], bounds);
          if (q1 !== null && qk !== null) {
            polygon = chain.slice();
            polygon.push(qk);
            // 矩形周长 CCW 补角：param(qk) → param(q1) 途经的角点
            const paramK = _rectPerimeterParam(bounds, qk);
            const param1 = _rectPerimeterParam(bounds, q1);
            const wrap = param1 >= paramK ? param1 - paramK : param1 - paramK + 4;
            for (const cp of [0, 1, 2, 3]) {
              const diff = cp >= paramK ? cp - paramK : cp - paramK + 4;
              if (diff > 1e-9 && diff < wrap - 1e-9) polygon.push(rect[cp]);
            }
            polygon.push(q1);
          }
        }
      }
    }

    if (polygon === null) {
      // 回退：矩形 × 全部邻居（无邻居时 = 全部其他站点）中垂线半平面
      const nbrs = neighbors[i].size > 0
        ? Array.from(neighbors[i])
        : Array.from({ length: n - 1 }, (_, k) => (k < i ? k : k + 1));
      polygon = rect.slice();
      const ix = pts[i][0];
      const iy = pts[i][1];
      for (const j of nbrs) {
        const jx = pts[j][0];
        const jy = pts[j][1];
        // 保留 |p − i|² ≤ |p − j|² ⇔ 2p·(j−i) ≤ |j|² − |i|²
        const nx2 = jx - ix;
        const ny2 = jy - iy;
        const cc = 0.5 * (jx * jx + jy * jy - ix * ix - iy * iy);
        polygon = _clipPolyByHalfPlane(polygon, nx2, ny2, cc);
        if (polygon.length < 3) break;
      }
    }

    const clipped = _clipPolyByConvex(polygon, rect);
    cells.push({ site: i, polygon: clipped.length >= 3 ? clipped : polygon });
  }

  return { cells, delaunay: dl };
}

/**
 * 最近邻查询：点 (x, y) 的最近站点下标（欧氏距离；并列取最小下标）。
 * 空表返回 −1。
 */
export function findNearestSite(
  points: Array<[number, number]>,
  x: number,
  y: number,
): number {
  if (!points || points.length === 0) return -1;
  let best = 0;
  let bestD2 = Infinity;
  for (let i = 0; i < points.length; i++) {
    const dx = points[i][0] - x;
    const dy = points[i][1] - y;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestD2) {
      bestD2 = d2;
      best = i;
    }
  }
  return best;
}

// ─────────────────────────────────────────────────────────────────────────────
// 屏幕像素网格聚合
// ─────────────────────────────────────────────────────────────────────────────

/**
 * 动态屏幕像素网格聚合：把屏幕像素点按 `cellSizePx` 方格分箱（col =
 * floor(x/cell)，row = floor(y/cell)，原点左上），输出非空格的
 * `count/sum/mean/norm`（norm = mean/maxMean，全空时 0）。
 *
 * @param points - 屏幕像素点（可为空 → 空 cells）
 * @param cellSizePx - 格边长（像素，> 0）
 */
export function computeScreenGridAggregate(
  points: ScreenPixelPoint[],
  cellSizePx: number,
): ScreenGridResult {
  if (!Number.isFinite(cellSizePx) || cellSizePx <= 0) {
    throw new Error(`computeScreenGridAggregate: cellSizePx 必须 > 0，收到 ${cellSizePx}`);
  }
  const cells: ScreenGridCell[] = [];
  if (!points || points.length === 0) {
    return { cellSizePx, cells, maxMean: 0 };
  }
  const bins = new Map<string, { col: number; row: number; count: number; sum: number }>();
  let maxMean = 0;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) {
      throw new Error(`computeScreenGridAggregate: 第 ${i} 个点坐标非有限（x=${p.x}, y=${p.y}）`);
    }
    const v = p.value ?? 0;
    if (!Number.isFinite(v)) {
      throw new Error(`computeScreenGridAggregate: 第 ${i} 个点 value 非有限`);
    }
    const col = Math.floor(p.x / cellSizePx);
    const row = Math.floor(p.y / cellSizePx);
    const key = `${col}_${row}`;
    const bin = bins.get(key);
    if (bin) {
      bin.count += 1;
      bin.sum += v;
    } else {
      bins.set(key, { col, row, count: 1, sum: v });
    }
  }
  const sorted = Array.from(bins.values()).sort(
    (a, b) => a.row - b.row || a.col - b.col,
  );
  for (const b of sorted) {
    const mean = b.sum / b.count;
    if (mean > maxMean) maxMean = mean;
    cells.push({ col: b.col, row: b.row, count: b.count, sum: b.sum, mean, norm: 0 });
  }
  if (maxMean > 0) {
    for (const c of cells) c.norm = c.mean / maxMean;
  }
  return { cellSizePx, cells, maxMean };
}

// ─────────────────────────────────────────────────────────────────────────────
// 聚类气泡爆炸展开
// ─────────────────────────────────────────────────────────────────────────────

/**
 * 聚类气泡爆炸展开偏移：给定集群中心像素与成员数 n，生成 n 个互不重叠的
 * 展开点。
 *
 * - n ≤ 8：**圆形展开**——半径 r = minSpacing / (2·sin(π/n))（相邻弦距恰
 *   为 minSpacing），从正上方起顺时针均布；
 * - n > 8：**阿基米德螺旋**——θ 逐点按「弧长步长 = minSpacing」推进、
 *   r = b·θ（每圈径向增长 1.5×minSpacing，圈间不叠），任意相邻两展开点
 *   距离 ≥ minSpacing。
 *
 * n = 1 时返回中心点自身（legAngle = 0）。n < 1 或 minSpacing ≤ 0 抛错。
 *
 * @param cx - 集群中心像素 x
 * @param cy - 集群中心像素 y
 * @param n - 成员数（≥ 1）
 * @param minSpacingPx - 相邻两展开点的最小像素间距（> 0）
 */
export function computeSpiderfyOffsets(
  cx: number,
  cy: number,
  n: number,
  minSpacingPx: number,
): SpiderfyOffset[] {
  if (!Number.isFinite(n) || n < 1) {
    throw new Error(`computeSpiderfyOffsets: n 必须 >= 1，收到 ${n}`);
  }
  if (!Number.isFinite(minSpacingPx) || minSpacingPx <= 0) {
    throw new Error(`computeSpiderfyOffsets: minSpacingPx 必须 > 0，收到 ${minSpacingPx}`);
  }
  const count = Math.floor(n);
  const out: SpiderfyOffset[] = [];
  if (count === 1) {
    out.push({ x: cx, y: cy, legAngle: 0 });
    return out;
  }

  const normAngle = (a: number): number => {
    const twoPi = 2 * Math.PI;
    let r = a % twoPi;
    if (r < 0) r += twoPi;
    return r;
  };

  if (count <= 8) {
    const r = minSpacingPx / (2 * Math.sin(Math.PI / count));
    for (let k = 0; k < count; k++) {
      const ang = -Math.PI / 2 + (2 * Math.PI * k) / count;
      out.push({
        x: cx + r * Math.cos(ang),
        y: cy + r * Math.sin(ang),
        legAngle: normAngle(ang + Math.PI / 2), // 半径方向（中心→点）
      });
    }
    return out;
  }

  // 阿基米德螺旋：r = b·θ，b 使每圈增长 1.5×minSpacing；θ 步长让弧长 ≥ minSpacing
  const b = (1.5 * minSpacingPx) / (2 * Math.PI);
  const r0 = minSpacingPx / 2;
  let theta = r0 / b; // r(theta) = b·theta = r0
  let r = r0;
  for (let k = 0; k < count; k++) {
    if (k > 0) {
      theta += minSpacingPx / Math.max(r, 1e-6); // 弧长步长 r·Δθ = minSpacing
      r = b * theta;
    }
    const ang = normAngle(theta);
    out.push({
      x: cx + r * Math.cos(theta),
      y: cy + r * Math.sin(theta),
      legAngle: ang,
    });
  }
  return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// 河道流场 FlowMap 生成器
// ─────────────────────────────────────────────────────────────────────────────

/**
 * 河道流场 FlowMap 生成器：给定河道中心线折线（度）、河半宽（米）、基础
 * 流速（m/s），生成——
 *
 * 1. 沿河道切向对齐的**带状水面网格**（归一化 ECEF 顶点、法线、UV），
 *    顶点附带流向速度向量 `velocityX/Y`（m/s，东/北）与河岸距离系数
 *    `bankFactor`（中心 1、岸边 0，泊肃叶抛物分布 1 − t²）；
 * 2. 可直接用于流线粒子平流的 **`sampleRiverVelocity(lon, lat)` 查询器**
 *    （最近线段投影 + 跨向距离 → 抛物分布流速；河道外返回 null）。
 *
 * 切向平滑：每站点切向取相邻线段方向的平均（单位化），零长度线段
 * （重复中心线点）去重；站点 < 2 / 半宽或流速 ≤ 0 抛错。
 *
 * @param centerline - 河道中心线折线（[lon, lat] 度，≥ 2 个点）
 * @param halfWidthMeters - 河半宽（米，> 0；水面带宽 = 2 × halfWidth）
 * @param baseSpeedMs - 基础流速（m/s，> 0；中心线处最大）
 * @param options - `baseHeightM`（水面高度，缺省 0 = 椭球面）
 */
export function generateRiverFlowField(
  centerline: Array<[number, number]>,
  halfWidthMeters: number,
  baseSpeedMs: number,
  options?: RiverFlowFieldOptions,
): RiverFlowField {
  if (!centerline || centerline.length < 2) {
    throw new Error(`generateRiverFlowField: centerline 至少 2 个点，收到 ${centerline?.length ?? 0}`);
  }
  if (!Number.isFinite(halfWidthMeters) || halfWidthMeters <= 0) {
    throw new Error(`generateRiverFlowField: halfWidthMeters 必须 > 0，收到 ${halfWidthMeters}`);
  }
  if (!Number.isFinite(baseSpeedMs) || baseSpeedMs <= 0) {
    throw new Error(`generateRiverFlowField: baseSpeedMs 必须 > 0，收到 ${baseSpeedMs}`);
  }
  const baseHeightM = options?.baseHeightM ?? 0;
  if (!Number.isFinite(baseHeightM)) {
    throw new Error(`generateRiverFlowField: baseHeightM 非有限：${baseHeightM}`);
  }
  for (let i = 0; i < centerline.length; i++) {
    _validatePoint(centerline[i][0], centerline[i][1], 'generateRiverFlowField', i);
  }

  // 去重（零长度线段）
  const line: Array<[number, number]> = [centerline[0].slice() as [number, number]];
  for (let i = 1; i < centerline.length; i++) {
    const prev = line[line.length - 1];
    const dx = (centerline[i][0] - prev[0]) * Math.cos(((centerline[i][1] + prev[1]) / 2) * DEG2RAD);
    const dy = centerline[i][1] - prev[1];
    if (dx * dx + dy * dy > 1e-16) line.push(centerline[i].slice() as [number, number]);
  }
  if (line.length < 2) {
    throw new Error('generateRiverFlowField: centerline 去重后不足 2 个点');
  }

  // ── 局部米制平面（中心纬度等距折算）：east = Δlon·cosLat·M_PER_DEG 等 ──
  let latSum = 0;
  for (const p of line) latSum += p[1];
  const lat0 = latSum / line.length;
  const cosLat0 = Math.cos(lat0 * DEG2RAD);
  const mPerDegLon = METERS_PER_DEG_LAT * cosLat0;
  const nSt = line.length;

  // 站点米制坐标
  const mx = new Float64Array(nSt);
  const my = new Float64Array(nSt);
  for (let i = 0; i < nSt; i++) {
    mx[i] = (line[i][0] - line[0][0]) * mPerDegLon;
    my[i] = (line[i][1] - line[0][1]) * METERS_PER_DEG_LAT;
  }

  // 平滑切向（相邻线段方向平均，单位化）+ 弧长
  const tx = new Float64Array(nSt);
  const ty = new Float64Array(nSt);
  const arc = new Float64Array(nSt);
  const segLen = new Float64Array(nSt - 1);
  for (let i = 0; i < nSt - 1; i++) {
    const dx = mx[i + 1] - mx[i];
    const dy = my[i + 1] - my[i];
    const len = Math.hypot(dx, dy);
    segLen[i] = len;
    arc[i + 1] = arc[i] + len;
  }
  const segTx = new Float64Array(nSt - 1);
  const segTy = new Float64Array(nSt - 1);
  for (let i = 0; i < nSt - 1; i++) {
    const dx = mx[i + 1] - mx[i];
    const dy = my[i + 1] - my[i];
    const len = segLen[i];
    segTx[i] = len > 1e-9 ? dx / len : 1;
    segTy[i] = len > 1e-9 ? dy / len : 0;
  }
  for (let i = 0; i < nSt; i++) {
    if (i === 0) {
      tx[i] = segTx[0];
      ty[i] = segTy[0];
    } else if (i === nSt - 1) {
      tx[i] = segTx[nSt - 2];
      ty[i] = segTy[nSt - 2];
    } else {
      let ax = segTx[i - 1] + segTx[i];
      let ay = segTy[i - 1] + segTy[i];
      const mag = Math.hypot(ax, ay);
      if (mag < 1e-12) {
        // 折返段切向抵消：退回前段切向
        ax = segTx[i - 1];
        ay = segTy[i - 1];
      } else {
        ax /= mag;
        ay /= mag;
      }
      tx[i] = ax;
      ty[i] = ay;
    }
  }
  const totalArc = arc[nSt - 1];

  // ── 带状网格（每站点左/右两顶点，CCW 上方看为正面）──────────────────────
  const vertexCount = nSt * 2;
  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const velocityX = new Float32Array(vertexCount);
  const velocityY = new Float32Array(vertexCount);
  const bankFactors = new Float32Array(vertexCount);
  const indices = new Uint32Array((nSt - 1) * 6);
  const stations: RiverFlowField['stations'] = [];

  const tmp: [number, number, number] = [0, 0, 0];
  let sumX = 0;
  let sumY = 0;
  let sumZ = 0;
  for (let i = 0; i < nSt; i++) {
    // 左法向（切向逆时针 90°：东→北）
    const nxE = -ty[i];
    const nyN = tx[i];
    const halfLon = halfWidthMeters / mPerDegLon;
    const halfLat = halfWidthMeters / METERS_PER_DEG_LAT;
    stations.push({ lon: line[i][0], lat: line[i][1], tx: tx[i], ty: ty[i] });

    for (let side = 0; side < 2; side++) {
      const sgn = side === 0 ? 1 : -1; // 左 / 右
      const t = sgn; // 跨向参数 ∈ [-1, 1]
      const bankF = 1.0 - t * t; // 泊肃叶抛物分布：岸边 0、中心 1
      const lon = line[i][0] + nxE * sgn * halfLon;
      const lat = line[i][1] + nyN * sgn * halfLat;
      ecefFromLonLatHeight(lon, lat, baseHeightM, tmp);
      const vi = i * 2 + side;
      positions[vi * 3] = tmp[0];
      positions[vi * 3 + 1] = tmp[1];
      positions[vi * 3 + 2] = tmp[2];
      const mag = Math.hypot(tmp[0], tmp[1], tmp[2]) || 1;
      normals[vi * 3] = tmp[0] / mag;
      normals[vi * 3 + 1] = tmp[1] / mag;
      normals[vi * 3 + 2] = tmp[2] / mag;
      uvs[vi * 2] = totalArc > 0 ? arc[i] / totalArc : 0;
      uvs[vi * 2 + 1] = side === 0 ? 1 : 0;
      const sp = baseSpeedMs * bankF;
      velocityX[vi] = tx[i] * sp;
      velocityY[vi] = ty[i] * sp;
      bankFactors[vi] = bankF;
      sumX += tmp[0];
      sumY += tmp[1];
      sumZ += tmp[2];
    }
  }
  const invV = 1.0 / vertexCount;
  const center: [number, number, number] = [sumX * invV, sumY * invV, sumZ * invV];

  // 索引：站点 i 顶点 A=左(2i) B=右(2i+1)，下一站 C=左(2i+2) D=右(2i+3)。
  // 上方看 CCW：(A,B,D) 与 (A,D,C)（T=东时 N=北，cross(B−A, D−A) > 0）
  let ii = 0;
  for (let i = 0; i < nSt - 1; i++) {
    const a = i * 2;
    const b = a + 1;
    const c = a + 2;
    const d = a + 3;
    indices[ii++] = a;
    indices[ii++] = b;
    indices[ii++] = d;
    indices[ii++] = a;
    indices[ii++] = d;
    indices[ii++] = c;
  }

  // ── 流速查询器（最近线段投影 + 跨向抛物分布）───────────────────────────
  const sampleRiverVelocity = (lon: number, lat: number): RiverVelocitySample | null => {
    if (!Number.isFinite(lon) || !Number.isFinite(lat)) return null;
    const qx = (lon - line[0][0]) * mPerDegLon;
    const qy = (lat - line[0][1]) * METERS_PER_DEG_LAT;
    let bestSeg = -1;
    let bestT = 0;
    let bestD2 = Infinity;
    for (let i = 0; i < nSt - 1; i++) {
      const ex = mx[i + 1] - mx[i];
      const ey = my[i + 1] - my[i];
      const len2 = segLen[i] * segLen[i];
      let t = len2 > 1e-12 ? ((qx - mx[i]) * ex + (qy - my[i]) * ey) / len2 : 0;
      if (t < 0) t = 0;
      else if (t > 1) t = 1;
      const px = mx[i] + t * ex;
      const py = my[i] + t * ey;
      const ddx = qx - px;
      const ddy = qy - py;
      const d2 = ddx * ddx + ddy * ddy;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestSeg = i;
        bestT = t;
      }
    }
    if (bestSeg < 0) return null;
    // 跨向符号：点积左法向（−ty, tx）
    const segIx = mx[bestSeg] + bestT * (mx[bestSeg + 1] - mx[bestSeg]);
    const segIy = my[bestSeg] + bestT * (my[bestSeg + 1] - my[bestSeg]);
    const toQx = qx - segIx;
    const toQy = qy - segIy;
    const nLx = -segTy[bestSeg];
    const nLy = segTx[bestSeg];
    let across = toQx * nLx + toQy * nLy;
    let tangentX = segTx[bestSeg];
    let tangentY = segTy[bestSeg];
    // 站点平滑切向按插值混合（比段切向更贴近网格顶点语义）
    const si = Math.min(nSt - 1, Math.max(0, Math.round(bestSeg + bestT)));
    const sPrev = Math.max(0, si - 1);
    const sNext = Math.min(nSt - 1, si + 1);
    const midX = tx[sPrev] * 0.25 + tx[si] * 0.5 + tx[sNext] * 0.25;
    const midY = ty[sPrev] * 0.25 + ty[si] * 0.5 + ty[sNext] * 0.25;
    const midMag = Math.hypot(midX, midY);
    if (midMag > 1e-12) {
      tangentX = midX / midMag;
      tangentY = midY / midMag;
      // 跨向符号改用平滑切向的左法向，保证与网格顶点方向一致
      across = toQx * (-tangentY) + toQy * tangentX;
    }
    const ratio = Math.sqrt(Math.max(0, bestD2)) / halfWidthMeters;
    if (ratio > 1) return null; // 河道外
    const tClamped = Math.max(-1, Math.min(1, across / halfWidthMeters));
    const bankFactor = 1.0 - tClamped * tClamped;
    const speed = baseSpeedMs * bankFactor;
    return {
      vx: tangentX * speed,
      vy: tangentY * speed,
      bankFactor,
      speedMs: speed,
      acrossRatio: 1 - Math.min(1, Math.abs(across) / halfWidthMeters),
    };
  };

  return {
    positions, normals, uvs, velocityX, velocityY, bankFactor: bankFactors, indices,
    stationCount: nSt, halfWidthMeters, baseSpeedMs, center,
    stations, centerline: line, sampleRiverVelocity,
  };
}

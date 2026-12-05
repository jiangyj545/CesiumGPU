/**
 * WeightedOverlay —— 栅格加权叠加分析（重分类 / NoData 传播 / 加权求和 / 归一化 / 分级）与
 * 欧氏距离变换，纯计算、确定性。
 *
 * 大白话：把几张同尺寸的「格子图」（坡度、离河多远、高程……）各自先打分（重分类：比如坡度
 * 0–6° 记 5 分、6–15° 记 4 分……），再按重要程度加权平均得到一张综合分，最后按分档上色。
 * 任何一张图在某个格子没有数据（NaN），综合分在那个格子也没有数据（NoData 传播）。
 *
 * 专业术语：
 * - **重分类**（reclassification）：`[from, to, score)` 半开区间打分，`to = Infinity` 的区间
 *   闭到正无穷；规则按书写顺序取首个命中；无规则命中 → NoData。
 * - **NoData 传播**：权重 > 0 的任一图层在该格为 NaN → 输出 NaN；权重 0 的图层被忽略（其 NaN 不传播）。
 * - **加权求和**：score = Σ wₖ·rₖ / Σ wₖ（rₖ 为重分类后的分），所有权重归一，所以 scale 与权重单位无关。
 * - **归一化**：min–max 到 [0, 1]，min / max 取 score 的有限最小 / 最大值（全部 NaN 时 normalized 也全 NaN）。
 * - **分级**（classify）：升序断点 `breaks`，class = 断点中 ≤ 值的个数（0..breaks.length）；NaN → `NODATA_CLASS`。
 * - **欧氏距离变换**（EDT，Felzenszwalb & Huttenlocher 2012）：每格到最近「目标格」（mask > 0）
 *   的精确欧氏距离，可分离抛物线包络，O(n)。
 *
 * 栅格约定同 {@link HydroAnalysis}（行主序 `raster[iy·nx + ix]`）。
 */

/** 重分类规则 `[from, to, score)`：半开区间 → 分值。 */
export type ReclassRule = readonly [from: number, to: number, score: number];

/** 参与叠加的一层栅格。 */
export interface OverlayLayer {
  raster: ArrayLike<number>;
  /** 权重（≥ 0 的有限数；0 = 忽略该层）。 */
  weight: number;
  /** 重分类规则（缺省 = 原值直接参与）。 */
  reclass?: readonly ReclassRule[];
}

/** {@link weightedOverlay} 结果。 */
export interface OverlayResult {
  /** 加权平均分（NoData = NaN）。 */
  score: Float32Array;
  /** min–max 归一化到 [0, 1]（NoData = NaN）。 */
  normalized: Float32Array;
  /** score 的有限最小值（无有效格时 NaN）。 */
  min: number;
  /** score 的有限最大值（无有效格时 NaN）。 */
  max: number;
  validCount: number;
  noDataCount: number;
}

/** `classify` 给 NoData 格的等级码。 */
export const NODATA_CLASS = 255;

function validateShape(nx: number, ny: number, what: string): number {
  if (!Number.isInteger(nx) || nx < 1 || !Number.isInteger(ny) || ny < 1) {
    throw new RangeError(`${what}: nx / ny 须为 ≥ 1 的整数，收到 ${nx} × ${ny}`);
  }
  return nx * ny;
}

function validateRules(rules: readonly ReclassRule[] | undefined, what: string): void {
  if (rules === undefined) return;
  if (!Array.isArray(rules) || rules.length === 0) {
    throw new RangeError(`${what}: reclass 须为非空规则数组`);
  }
  for (const r of rules) {
    if (!r || !Number.isFinite(r[0]) || !(Number.isFinite(r[1]) || r[1] === Number.POSITIVE_INFINITY) || !Number.isFinite(r[2])) {
      throw new RangeError(`${what}: 规则须为 [有限 from, to, 有限 score]，收到 ${JSON.stringify(r)}`);
    }
    if (!(r[0] < r[1])) throw new RangeError(`${what}: 规则须 from < to，收到 ${JSON.stringify(r)}`);
  }
}

/**
 * 重分类：按书写顺序取首个满足 `from ≤ value < to` 的规则（`to = Infinity` 的区间闭到正无穷）。
 * NaN 入参或无规则命中 → NaN。
 */
export function reclassify(value: number, rules: readonly ReclassRule[]): number {
  validateRules(rules, 'reclassify');
  if (!Number.isFinite(value)) return Number.NaN;
  for (const [from, to, score] of rules) {
    if (value >= from && (value < to || to === Number.POSITIVE_INFINITY)) return score;
  }
  return Number.NaN;
}

/**
 * 多图层加权叠加：各层先重分类（可选），再按权重求平均；权重 > 0 的层 NaN 传播。
 * 至少一层权重 > 0，否则抛错。
 */
export function weightedOverlay(layers: readonly OverlayLayer[], nx: number, ny: number): OverlayResult {
  const n = validateShape(nx, ny, 'weightedOverlay');
  if (!Array.isArray(layers) || layers.length === 0) {
    throw new RangeError('weightedOverlay: layers 不能为空');
  }
  let weightSum = 0;
  for (const layer of layers) {
    if (!layer || !layer.raster || layer.raster.length < n) {
      throw new RangeError(`weightedOverlay: 每层栅格至少 ${n} 个值，收到 ${layer && layer.raster ? layer.raster.length : 0}`);
    }
    if (!Number.isFinite(layer.weight) || layer.weight < 0) {
      throw new RangeError(`weightedOverlay: weight 须为 ≥ 0 的有限数，收到 ${layer.weight}`);
    }
    validateRules(layer.reclass, 'weightedOverlay');
    weightSum += layer.weight;
  }
  if (!(weightSum > 0)) throw new RangeError('weightedOverlay: 至少一层权重 > 0');

  const score = new Float32Array(n);
  const active = layers.filter((l) => l.weight > 0);
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let validCount = 0;
  for (let i = 0; i < n; i++) {
    let sum = 0;
    let nodata = false;
    for (const layer of active) {
      const v = layer.reclass ? reclassify(layer.raster[i], layer.reclass) : layer.raster[i];
      if (!Number.isFinite(v)) {
        nodata = true;
        break;
      }
      sum += layer.weight * v;
    }
    if (nodata) {
      score[i] = Number.NaN;
      continue;
    }
    const s = sum / weightSum;
    score[i] = s;
    validCount++;
    if (s < min) min = s;
    if (s > max) max = s;
  }
  const normalized = new Float32Array(n);
  if (validCount > 0) {
    const span = max - min;
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(score[i])) {
        normalized[i] = Number.NaN;
      } else {
        normalized[i] = span > 0 ? (score[i] - min) / span : 0;
      }
    }
  } else {
    normalized.fill(Number.NaN);
    min = Number.NaN;
    max = Number.NaN;
  }
  return { score, normalized, min, max, validCount, noDataCount: n - validCount };
}

/**
 * 分级：`breaks` 升序断点，class = 断点中 ≤ 值的个数（0..breaks.length）；NaN → {@link NODATA_CLASS}。
 */
export function classify(raster: ArrayLike<number>, breaks: readonly number[]): Uint8Array {
  if (!raster) throw new TypeError('classify: raster 不能为空');
  if (!Array.isArray(breaks) || breaks.length === 0 || breaks.length >= NODATA_CLASS) {
    throw new RangeError(`classify: breaks 须为 1–${NODATA_CLASS - 1} 个断点，收到 ${breaks ? breaks.length : 0}`);
  }
  for (let k = 0; k < breaks.length; k++) {
    if (!Number.isFinite(breaks[k]) || (k > 0 && !(breaks[k] > breaks[k - 1]))) {
      throw new RangeError(`classify: breaks 须为严格递增的有限数，收到 ${JSON.stringify(breaks)}`);
    }
  }
  const out = new Uint8Array(raster.length);
  for (let i = 0; i < raster.length; i++) {
    const v = raster[i];
    if (!Number.isFinite(v)) {
      out[i] = NODATA_CLASS;
      continue;
    }
    let cls = 0;
    while (cls < breaks.length && v >= breaks[cls]) cls++;
    out[i] = cls;
  }
  return out;
}

/** 一维平方距离变换（Felzenszwalb & Huttenlocher 2012）：`f` 长 n，结果写 `d`。 */
function edt1d(f: Float64Array, n: number, d: Float64Array, v: Int32Array, z: Float64Array): void {
  const INF = 1e12;
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
  }
}

/**
 * 欧氏距离变换：每格到最近目标格（`mask > 0`）的精确距离（米）；网格内无目标格 → Infinity。
 * 目标格自身为 0。NaN mask 按「非目标」处理。
 */
export function euclideanDistanceTransform(
  mask: ArrayLike<number>,
  nx: number,
  ny: number,
  cellSizeM: number,
): Float32Array {
  const n = validateShape(nx, ny, 'euclideanDistanceTransform');
  if (!mask || mask.length < n) {
    throw new RangeError(`euclideanDistanceTransform: mask 至少 ${n} 个值，收到 ${mask ? mask.length : 0}`);
  }
  if (!Number.isFinite(cellSizeM) || cellSizeM <= 0) {
    throw new RangeError(`euclideanDistanceTransform: cellSizeM 须为 > 0 的有限数，收到 ${cellSizeM}`);
  }
  const INF = 1e12;
  const grid = new Float64Array(n);
  let hasTarget = false;
  for (let i = 0; i < n; i++) {
    if (mask[i] > 0) {
      grid[i] = 0;
      hasTarget = true;
    } else {
      grid[i] = INF;
    }
  }
  const out = new Float32Array(n);
  if (!hasTarget) {
    out.fill(Number.POSITIVE_INFINITY);
    return out;
  }
  const m = Math.max(nx, ny);
  const f = new Float64Array(m);
  const d = new Float64Array(m);
  const v = new Int32Array(m);
  const z = new Float64Array(m + 1);
  // 第一遍：逐列（沿 y）
  for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) f[iy] = grid[iy * nx + ix];
    edt1d(f, ny, d, v, z);
    for (let iy = 0; iy < ny; iy++) grid[iy * nx + ix] = d[iy];
  }
  // 第二遍：逐行（沿 x）
  for (let iy = 0; iy < ny; iy++) {
    const row = iy * nx;
    for (let ix = 0; ix < nx; ix++) f[ix] = grid[row + ix];
    edt1d(f, nx, d, v, z);
    for (let ix = 0; ix < nx; ix++) out[row + ix] = d[ix] >= INF / 2 ? Number.POSITIVE_INFINITY : Math.sqrt(d[ix]) * cellSizeM;
  }
  return out;
}

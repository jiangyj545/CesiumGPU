import type { TerrainBoundsDeg } from './TerrainModification';
import type { LonLat } from './BufferAnalysis';

/**
 * HydroAnalysis —— 栅格水文分析（D8 流向 / Priority-Flood 填洼 / 汇流累积 / 河流矢量化 /
 * 集水区 / 流程 / 坡度 / 地形湿润指数），纯计算、不渲染、确定性（同输入逐位同输出）。
 *
 * 大白话：把一块地形切成方格，假设每格的水只往周围 8 格里「下坡最陡」的那格流，就能算出
 * 每格最后有多少水流过（汇流累积）——水多的地方连成线就是河；顺水流往回追，就得到某条河
 * 的集水区；把地形高低取反再算一遍，「汇水线」就变成了山脊线（见 RidgeValley）。
 *
 * 专业术语：
 * - **D8**（八方向单流算法，O'Callaghan & Mark 1984）：每格向 8 邻域中**下坡坡度**最大
 *   （高差 ÷ 距离，对角距离 √2·格距）的邻居排水。编码 1=NE 2=E 3=SE 4=S 5=SW 6=W 7=NW 8=N，
 *   **0 = 无出流**（出口 / 汇点 / 向网格外排水 / NoData）。
 * - **Priority-Flood**（Barnes, Lehman & Mulla 2014）：边界格入最小优先队列，按高程最低优先
 *   出队，向未访问邻格「灌水」——邻格高程抬到来水格的水位。一次扫描填平全部洼地，O(n log n)。
 *   `maxFillDepthM` 限定：最大填深超过它的**整片**洼地保持原状（真实湖泊 / 反向 DEM 里的主峰）。
 * - **平底解析**（flat resolution）：填平后出现的平坦区（无更低邻居）用多源 BFS 指向「已分配
 *   方向的邻居」——同水位的非平底格（已有出流）为种子，平底格逐层指回来向格。出流路径上
 *   「BFS 距离严格递减 → 种子处严格下降」，因此全程无环，且不靠 ε 抬升（填平高程保持真实水位）。
 * - **汇流累积**（flow accumulation）：每格初始 1，沿流向把累积量传给下游（入度队列 = Kahn
 *   拓扑排序，出流不成环）。出口格（dir = 0）累积之和恒等于格数（守恒）。
 * - **集水区**（watershed）：逆流 BFS 收集所有「水流会经过某格」的上游格。
 * - **流程**（flow length）：到出口的沿流程长度 / 自分水岭起的最长沿流程长度。
 * - **TWI**（Topographic Wetness Index）= ln(a / tanβ)，a = 单位等高线宽度上的汇水面积
 *   = 累积格数 × 格距（m²/m），tanβ = 坡度正切（下限 0.001，与 TerrainModification 同约定）。
 *
 * 栅格约定（**单元格面积约定**，与 `createFireMesh` / 影像瓦片一致）：`dem[iy·nx + ix]`，
 * 行 0 = 南边、列 0 = 西边；格 (ix, iy) 覆盖经度 [west + ix·dLon, west + (ix+1)·dLon]、纬度
 * [south + iy·dLat, south + (iy+1)·dLat]，dLon = (east − west)/nx、dLat = (north − south)/ny，
 * 格中心在半格偏移处。正方形格距 `cellSizeM`（米）用于坡度 / 长度换算。
 * NoData（NaN）格不参与汇流：不排水、不被排入、方向 0。
 */

/** 规则栅格定义（单元格面积约定，见文件头）。 */
export interface RasterGrid {
  /** 列数（西 → 东）。 */
  nx: number;
  /** 行数（南 → 北）。 */
  ny: number;
  /** 正方形格距（米）。 */
  cellSizeM: number;
  /** 分析区（度）；`nx × ny` 个格子恰好铺满它。 */
  bounds: TerrainBoundsDeg;
}

/** D8 编码 d 的列偏移（索引 0 占位）。 */
export const D8_DX: readonly number[] = [0, 1, 1, 1, 0, -1, -1, -1, 0];
/** D8 编码 d 的行偏移（索引 0 占位；行号向南起算，+1 = 向北）。 */
export const D8_DY: readonly number[] = [0, 1, 0, -1, -1, -1, 0, 1, 1];
/** 与编码 d 相反的方向：NE↔SW、E↔W、SE↔NW、S↔N。 */
export const D8_OPP: readonly number[] = [0, 5, 6, 7, 8, 1, 2, 3, 4];
/** 编码 d 的像元步长系数（对角 √2）。 */
const D8_DIST: readonly number[] = [0, Math.SQRT2, 1, Math.SQRT2, 1, Math.SQRT2, 1, Math.SQRT2, 1];
/** TWI 用的坡度正切下限（与 `computeTerrainFactors` 同值）。 */
const TAN_BETA_FLOOR = 1e-3;

// ── 入参校验 ─────────────────────────────────────────────────────────────────

/** 校验栅格形状（nx / ny ≥ 2 的整数、长度 ≥ nx·ny），返回格数。 */
export function validateRasterShape(raster: ArrayLike<number> | undefined, nx: number, ny: number, what: string): number {
  if (!Number.isInteger(nx) || nx < 2 || !Number.isInteger(ny) || ny < 2) {
    throw new RangeError(`${what}: nx / ny 须为 ≥ 2 的整数，收到 ${nx} × ${ny}`);
  }
  const n = nx * ny;
  if (!raster || raster.length < n) {
    throw new RangeError(`${what}: 栅格至少 ${n} 个值，收到 ${raster ? raster.length : 0}`);
  }
  return n;
}

function validateCellSize(cellSizeM: number, what: string): void {
  if (!Number.isFinite(cellSizeM) || cellSizeM <= 0) {
    throw new RangeError(`${what}: cellSizeM 须为 > 0 的有限数，收到 ${cellSizeM}`);
  }
}

/** 校验网格定义，返回格数。 */
export function validateGrid(grid: RasterGrid, what: string): number {
  if (!grid || typeof grid !== 'object') throw new TypeError(`${what}: grid 必须是 RasterGrid 对象`);
  const b = grid.bounds;
  if (!b || ![b.west, b.south, b.east, b.north].every(Number.isFinite)) {
    throw new RangeError(`${what}: bounds 须为有限数，收到 ${JSON.stringify(b)}`);
  }
  if (b.west >= b.east || b.south >= b.north) {
    throw new RangeError(`${what}: bounds 须 west < east 且 south < north，收到 ${JSON.stringify(b)}`);
  }
  if (b.west < -180 || b.east > 180 || b.south < -90 || b.north > 90) {
    throw new RangeError(`${what}: bounds 超出经纬度范围，收到 ${JSON.stringify(b)}`);
  }
  validateCellSize(grid.cellSizeM, what);
  return validateRasterShape(new Float64Array(grid.nx * grid.ny), grid.nx, grid.ny, what);
}

/** 校验 `dir` 编码并返回格 c 的下游格下标（0 = 无出流，返回 −1）。 */
function flowTarget(c: number, nx: number, ny: number, dir: ArrayLike<number>): number {
  const d = dir[c];
  if (d === 0) return -1;
  if (!Number.isInteger(d) || d < 0 || d > 8) {
    throw new RangeError(`流向编码须在 0–8，格 ${c} 为 ${d}`);
  }
  const ix = (c % nx) + D8_DX[d];
  const iy = ((c / nx) | 0) + D8_DY[d];
  if (ix < 0 || iy < 0 || ix >= nx || iy >= ny) {
    throw new RangeError(`格 ${c} 的流向 ${d} 指向网格外`);
  }
  return iy * nx + ix;
}

// ── Priority-Flood 填洼 ──────────────────────────────────────────────────────

/**
 * 二叉最小堆：键 = 高程，同键按入队先后（FIFO）——对应 Barnes 2014 的「普通优先队列」变体，
 * 结果确定。预分配定型数组，不产生 GC 压力。
 */
class ElevationHeap {
  private readonly _key: Float64Array;
  private readonly _val: Int32Array;
  private readonly _seq: Int32Array;
  private _size = 0;
  private _next = 0;

  constructor(capacity: number) {
    this._key = new Float64Array(capacity);
    this._val = new Int32Array(capacity);
    this._seq = new Int32Array(capacity);
  }

  get size(): number {
    return this._size;
  }

  push(key: number, val: number): void {
    let i = this._size++;
    this._key[i] = key;
    this._val[i] = val;
    this._seq[i] = this._next++;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this._less(p, i)) break;
      this._swap(p, i);
      i = p;
    }
  }

  /** 弹出最小键的下标。 */
  pop(): number {
    const top = this._val[0];
    const last = --this._size;
    if (last > 0) {
      this._key[0] = this._key[last];
      this._val[0] = this._val[last];
      this._seq[0] = this._seq[last];
      this._down(0);
    }
    return top;
  }

  private _less(a: number, b: number): boolean {
    const ka = this._key[a];
    const kb = this._key[b];
    return ka < kb || (ka === kb && this._seq[a] < this._seq[b]);
  }

  private _swap(a: number, b: number): void {
    const k = this._key[a];
    this._key[a] = this._key[b];
    this._key[b] = k;
    const v = this._val[a];
    this._val[a] = this._val[b];
    this._val[b] = v;
    const s = this._seq[a];
    this._seq[a] = this._seq[b];
    this._seq[b] = s;
  }

  private _down(i: number): void {
    for (;;) {
      const l = 2 * i + 1;
      const r = l + 1;
      let m = i;
      if (l < this._size && this._less(l, m)) m = l;
      if (r < this._size && this._less(r, m)) m = r;
      if (m === i) return;
      this._swap(i, m);
      i = m;
    }
  }
}

/** {@link fillDepressions} 选项。 */
export interface FillDepressionsOptions {
  /**
   * 最大填洼深度（米）。最大填深**超过**它的整片连通洼地保持原状不填（内部成为内流汇点，
   * 方向 0）；缺省 `Infinity` = 全部填平。反向 DEM 取山脊时用它表达「山峰突出度」。
   */
  maxFillDepthM?: number;
}

/** {@link fillDepressions} 结果。 */
export interface FillResult {
  /** 填洼后的高程（f32；NoData 保持 NaN）。 */
  filled: Float32Array;
  /** 各格填深（米，≥ 0；未填 / NoData 为 0）。 */
  fillDepth: Float32Array;
  /** 1 = 该格被填高。 */
  filledMask: Uint8Array;
  /** 被填高的格数。 */
  filledCellCount: number;
  /** 最大填深（米）。 */
  maxFillM: number;
  /** 填洼前连通洼地数（8 连通，含被 `maxFillDepthM` 保留的）。 */
  depressionCount: number;
  /** 因最大填深超过 `maxFillDepthM` 而保留原状的洼地数。 */
  keptDepressionCount: number;
}

/**
 * Priority-Flood 填洼（Barnes et al. 2014）：边界格全部入队，按高程最低优先出队，向未访问
 * 邻格「灌水」到出队格水位。O(n log n)，确定性（同高程 FIFO）。
 *
 * `maxFillDepthM` 有限时：先全量填平，再给被填格做 8 连通标记；某片洼地的最大填深超过限度
 * 就整片恢复原高程（而不是只填到「底 + 限度」——那会在主峰顶削出一块平台，反向 DEM 取山脊
 * 时平台上的平底解析会制造假山脊）。
 */
export function fillDepressions(
  dem: ArrayLike<number>,
  nx: number,
  ny: number,
  options?: FillDepressionsOptions,
): FillResult {
  const n = validateRasterShape(dem, nx, ny, 'fillDepressions');
  const limit = options?.maxFillDepthM ?? Number.POSITIVE_INFINITY;
  if ((limit !== Number.POSITIVE_INFINITY && !Number.isFinite(limit)) || limit < 0) {
    throw new RangeError(`fillDepressions: maxFillDepthM 须为 ≥ 0 的有限数或 Infinity，收到 ${limit}`);
  }

  const filled = new Float32Array(n);
  const flooded = new Uint8Array(n);
  const visited = new Uint8Array(n);
  const heap = new ElevationHeap(n);
  for (let i = 0; i < n; i++) {
    const h = dem[i];
    if (!Number.isFinite(h)) {
      filled[i] = Number.NaN;
      visited[i] = 1;
      continue;
    }
    filled[i] = h;
    const ix = i % nx;
    const iy = (i - ix) / nx;
    // 边界格入队即标记已访问：每格恰好入队一次（否则被邻格「灌水」时二次入队会撑破容量 = 格数的堆）
    if (ix === 0 || iy === 0 || ix === nx - 1 || iy === ny - 1) {
      visited[i] = 1;
      heap.push(h, i);
    }
  }
  while (heap.size > 0) {
    const c = heap.pop();
    const level = filled[c];
    const ix = c % nx;
    const iy = (c - ix) / nx;
    for (let d = 1; d <= 8; d++) {
      const jx = ix + D8_DX[d];
      const jy = iy + D8_DY[d];
      if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
      const j = jy * nx + jx;
      if (visited[j]) continue;
      visited[j] = 1;
      if (dem[j] < level) {
        filled[j] = level; // 真正被填高（严格低于来水格水位）；同高只是平底，不算填洼
        flooded[j] = 1;
      } else {
        filled[j] = dem[j];
      }
      heap.push(filled[j], j);
    }
  }

  const fillDepth = new Float32Array(n);
  const filledMask = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (!flooded[i]) continue;
    filledMask[i] = 1;
    fillDepth[i] = Math.max(0, filled[i] - dem[i]);
  }

  // 连通洼地标记 + 深度限度
  const label = new Int32Array(n).fill(-1);
  const queue = new Int32Array(n);
  let qt = 0;
  let depressionCount = 0;
  let keptDepressionCount = 0;
  for (let i = 0; i < n; i++) {
    if (!filledMask[i] || label[i] >= 0) continue;
    const id = depressionCount++;
    const start = qt;
    let read = qt;
    let maxDepth = 0;
    label[i] = id;
    queue[qt++] = i;
    while (read < qt) {
      const c = queue[read++];
      if (fillDepth[c] > maxDepth) maxDepth = fillDepth[c];
      const ix = c % nx;
      const iy = (c - ix) / nx;
      for (let d = 1; d <= 8; d++) {
        const jx = ix + D8_DX[d];
        const jy = iy + D8_DY[d];
        if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
        const j = jy * nx + jx;
        if (!filledMask[j] || label[j] >= 0) continue;
        label[j] = id;
        queue[qt++] = j;
      }
    }
    // queue[start..qt) 就是这片洼地的全部格（qt 只增不减，切片保留）
    if (maxDepth > limit) {
      keptDepressionCount++;
      for (let k = start; k < qt; k++) {
        const c = queue[k];
        filled[c] = dem[c];
        fillDepth[c] = 0;
        filledMask[c] = 0;
      }
    }
  }

  let filledCellCount = 0;
  let maxFillM = 0;
  for (let i = 0; i < n; i++) {
    if (!filledMask[i]) continue;
    filledCellCount++;
    if (fillDepth[i] > maxFillM) maxFillM = fillDepth[i];
  }

  return { filled, fillDepth, filledMask, filledCellCount, maxFillM, depressionCount, keptDepressionCount };
}

// ── D8 流向 ──────────────────────────────────────────────────────────────────

/**
 * 平底解析：平底格 = 无更低邻居的有效格（dir = 0）。种子 = ① 边界平底格（向网格外排水，
 * 方向保持 0）；② 与「同水位的非平底格」相邻的平底格（指向那格）。多源 BFS：每个平底格指向
 * BFS 来向格，距离逐层 +1，直到种子处严格下降——路径上「距离严格递减 → 严格下降」必无环。
 */
function resolveFlats(surface: ArrayLike<number>, dir: Uint8Array, nx: number, ny: number): void {
  const n = nx * ny;
  const isFlat = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (dir[i] === 0 && Number.isFinite(surface[i])) isFlat[i] = 1;
  }
  const dist = new Int32Array(n).fill(-1);
  const queue = new Int32Array(n);
  let qt = 0;
  for (let c = 0; c < n; c++) {
    if (!isFlat[c]) continue;
    const ix = c % nx;
    const iy = (c - ix) / nx;
    if (ix === 0 || iy === 0 || ix === nx - 1 || iy === ny - 1) {
      dist[c] = 0;
      queue[qt++] = c;
      continue;
    }
    const hc = surface[c];
    for (let d = 1; d <= 8; d++) {
      const jx = ix + D8_DX[d];
      const jy = iy + D8_DY[d];
      if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
      const j = jy * nx + jx;
      if (!isFlat[j] && surface[j] === hc) {
        dir[c] = d;
        dist[c] = 0;
        queue[qt++] = c;
        break;
      }
    }
  }
  let qh = 0;
  while (qh < qt) {
    const c = queue[qh++];
    const ix = c % nx;
    const iy = (c - ix) / nx;
    const dc = dist[c];
    for (let d = 1; d <= 8; d++) {
      const jx = ix + D8_DX[d];
      const jy = iy + D8_DY[d];
      if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
      const j = jy * nx + jx;
      if (!isFlat[j] || dist[j] >= 0) continue;
      dir[j] = D8_OPP[d];
      dist[j] = dc + 1;
      queue[qt++] = j;
    }
  }
}

/**
 * 在「已填洼」的表面上算 D8 流向：每格指向 8 邻域中下坡坡度（高差 ÷ 距离）最大的有效格
 * （平局取编码小者，结果确定）；无更低邻居的格再做平底解析。NoData 格方向 0。
 * 若传入未填洼的原始 DEM，真实洼地底部会成为汇点（方向 0）。
 *
 * @returns `Uint8Array(nx·ny)`，编码 0–8（见文件头）
 */
export function computeFlowDirectionD8OnFilled(
  filled: ArrayLike<number>,
  nx: number,
  ny: number,
  cellSizeM: number,
): Uint8Array {
  const n = validateRasterShape(filled, nx, ny, 'computeFlowDirectionD8OnFilled');
  validateCellSize(cellSizeM, 'computeFlowDirectionD8OnFilled');
  const dir = new Uint8Array(n);
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const c = iy * nx + ix;
      const hc = filled[c];
      if (!Number.isFinite(hc)) continue;
      let best = 0;
      let bestSlope = 0;
      for (let d = 1; d <= 8; d++) {
        const jx = ix + D8_DX[d];
        const jy = iy + D8_DY[d];
        if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
        const hn = filled[jy * nx + jx];
        if (!(hn < hc)) continue; // NaN / 更高 / 同高都不选
        const slope = (hc - hn) / (cellSizeM * D8_DIST[d]);
        if (slope > bestSlope) {
          bestSlope = slope;
          best = d;
        }
      }
      dir[c] = best;
    }
  }
  resolveFlats(filled, dir, nx, ny);
  return dir;
}

/**
 * 便捷入口：Priority-Flood 填洼 → D8 流向（平底已解析）。
 * @returns `Uint8Array(nx·ny)`，编码 0–8（见文件头）
 */
export function computeFlowDirectionD8(
  dem: ArrayLike<number>,
  nx: number,
  ny: number,
  cellSizeM: number,
): Uint8Array {
  const result = fillDepressions(dem, nx, ny);
  return computeFlowDirectionD8OnFilled(result.filled, nx, ny, cellSizeM);
}

// ── 拓扑序 / 汇流累积 ────────────────────────────────────────────────────────

/**
 * 流向场的拓扑序（入度队列 / Kahn）：上游格排在前、下游格排在后；出口（方向 0）散布其中。
 * 存在环时抛错（D8 结果不应出现）。
 */
export function flowTopologicalOrder(dir: ArrayLike<number>, nx: number, ny: number): Int32Array {
  const n = validateRasterShape(dir, nx, ny, 'flowTopoOrder');
  const indeg = new Int32Array(n);
  for (let c = 0; c < n; c++) {
    const t = flowTarget(c, nx, ny, dir);
    if (t >= 0) indeg[t]++;
  }
  const order = new Int32Array(n);
  let qh = 0;
  let qt = 0;
  for (let c = 0; c < n; c++) if (indeg[c] === 0) order[qt++] = c;
  while (qh < qt) {
    const c = order[qh++];
    const t = flowTarget(c, nx, ny, dir);
    if (t >= 0 && --indeg[t] === 0) order[qt++] = t;
  }
  if (qt !== n) {
    throw new Error(`流向存在环：${n - qt} 格无法拓扑排序（D8 结果不应出现，请检查 dir 输入）`);
  }
  return order;
}

/**
 * 汇流累积：每格初始 1，按拓扑序把累积量传给下游格。出口格（方向 0）累积之和 = 格数。
 * @returns `Float64Array(nx·ny)`，单位「格」（× cellSizeM² 得面积 m²）
 */
export function computeFlowAccumulation(dir: ArrayLike<number>, nx: number, ny: number): Float64Array {
  const order = flowTopologicalOrder(dir, nx, ny);
  const acc = new Float64Array(order.length).fill(1);
  for (let k = 0; k < order.length; k++) {
    const c = order[k];
    const t = flowTarget(c, nx, ny, dir);
    if (t >= 0) acc[t] += acc[c];
  }
  return acc;
}

/** {@link computeFlowLength} 结果（米）。 */
export interface FlowLength {
  /** 沿流程到出口（方向 0 的格）的长度；出口自身为 0。 */
  toOutletM: Float32Array;
  /** 自分水岭（无入流格）起、沿最长上游路径到本格的长度；源头为 0。 */
  fromDivideM: Float32Array;
}

/** 流程长度：逆拓扑序累加到出口长度，正拓扑序取最长上游路径。 */
export function computeFlowLength(
  dir: ArrayLike<number>,
  nx: number,
  ny: number,
  cellSizeM: number,
): FlowLength {
  validateCellSize(cellSizeM, 'computeFlowLength');
  const order = flowTopologicalOrder(dir, nx, ny);
  const n = order.length;
  const toOutletM = new Float32Array(n);
  const fromDivideM = new Float32Array(n);
  for (let k = n - 1; k >= 0; k--) {
    const c = order[k];
    const d = dir[c];
    if (d === 0) continue;
    const t = flowTarget(c, nx, ny, dir);
    toOutletM[c] = cellSizeM * D8_DIST[d] + toOutletM[t];
  }
  for (let k = 0; k < n; k++) {
    const c = order[k];
    const d = dir[c];
    if (d === 0) continue;
    const t = flowTarget(c, nx, ny, dir);
    const cand = fromDivideM[c] + cellSizeM * D8_DIST[d];
    if (cand > fromDivideM[t]) fromDivideM[t] = cand;
  }
  return { toOutletM, fromDivideM };
}

/** 逆邻接（CSR）：`upstream of c = targets[offsets[c] .. offsets[c + 1])`。 */
interface ReverseFlow {
  offsets: Int32Array;
  targets: Int32Array;
}

function buildReverseFlow(dir: ArrayLike<number>, nx: number, ny: number): ReverseFlow {
  const n = validateRasterShape(dir, nx, ny, 'buildReverseFlow');
  const offsets = new Int32Array(n + 1);
  for (let c = 0; c < n; c++) {
    const t = flowTarget(c, nx, ny, dir);
    if (t >= 0) offsets[t + 1]++;
  }
  for (let i = 0; i < n; i++) offsets[i + 1] += offsets[i];
  const targets = new Int32Array(offsets[n]);
  const cursor = offsets.slice(0, n);
  for (let c = 0; c < n; c++) {
    const t = flowTarget(c, nx, ny, dir);
    if (t >= 0) targets[cursor[t]++] = c;
  }
  return { offsets, targets };
}

/**
 * 集水区掩膜：所有「水流会流经 `outletIdx`」的格（含出口自身）。逆流 BFS，O(n)。
 * 出口不必是方向 0 的格——取河道上任意格即得其上游子流域。
 * @returns `Uint8Array(nx·ny)`，1 = 在集水区内
 */
export function computeWatershed(dir: ArrayLike<number>, nx: number, ny: number, outletIdx: number): Uint8Array {
  const n = validateRasterShape(dir, nx, ny, 'computeWatershed');
  if (!Number.isInteger(outletIdx) || outletIdx < 0 || outletIdx >= n) {
    throw new RangeError(`computeWatershed: outletIdx 须为 [0, ${n}) 内的整数，收到 ${outletIdx}`);
  }
  const { offsets, targets } = buildReverseFlow(dir, nx, ny);
  const mask = new Uint8Array(n);
  const stack = new Int32Array(n);
  let sp = 0;
  mask[outletIdx] = 1;
  stack[sp++] = outletIdx;
  while (sp > 0) {
    const c = stack[--sp];
    for (let k = offsets[c]; k < offsets[c + 1]; k++) {
      const u = targets[k];
      if (!mask[u]) {
        mask[u] = 1;
        stack[sp++] = u;
      }
    }
  }
  return mask;
}

/**
 * 主河道（最长 / 最大汇流支）：从出口逆流而上，每步选汇流累积最大的入流格，直到源头。
 * @returns `Int32Array`，格下标 **源头 → 出口**（含两端）
 */
export function traceMainStem(
  dir: ArrayLike<number>,
  acc: ArrayLike<number>,
  nx: number,
  ny: number,
  outletIdx: number,
): Int32Array {
  const n = validateRasterShape(dir, nx, ny, 'traceMainStem');
  validateRasterShape(acc, nx, ny, 'traceMainStem');
  if (!Number.isInteger(outletIdx) || outletIdx < 0 || outletIdx >= n) {
    throw new RangeError(`traceMainStem: outletIdx 须为 [0, ${n}) 内的整数，收到 ${outletIdx}`);
  }
  const reverse: number[] = [];
  let cur = outletIdx;
  reverse.push(cur);
  for (let guard = 0; guard < n; guard++) {
    const ix = cur % nx;
    const iy = (cur - ix) / nx;
    let best = -1;
    let bestAcc = 0;
    for (let d = 1; d <= 8; d++) {
      const jx = ix + D8_DX[d];
      const jy = iy + D8_DY[d];
      if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
      const j = jy * nx + jx;
      if (flowTarget(j, nx, ny, dir) !== cur) continue;
      if (best < 0 || acc[j] > bestAcc) {
        best = j;
        bestAcc = acc[j];
      }
    }
    if (best < 0) break;
    cur = best;
    reverse.push(cur);
  }
  reverse.reverse();
  return Int32Array.from(reverse);
}

// ── 坡度 / TWI ───────────────────────────────────────────────────────────────

/** {@link computeSlope} 结果。 */
export interface SlopeResult {
  /** 坡度正切 tanβ（无量纲；NoData 为 NaN）。 */
  tanBeta: Float32Array;
  /** 坡度角（度，0–90；NoData 为 NaN）。 */
  slopeDeg: Float32Array;
}

/** 中心差分坡度（边界单侧差分；邻格 NoData 时退化为单侧）。 */
export function computeSlope(dem: ArrayLike<number>, nx: number, ny: number, cellSizeM: number): SlopeResult {
  const n = validateRasterShape(dem, nx, ny, 'computeSlope');
  validateCellSize(cellSizeM, 'computeSlope');
  const tanBeta = new Float32Array(n);
  const slopeDeg = new Float32Array(n);
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const c = iy * nx + ix;
      const hc = dem[c];
      if (!Number.isFinite(hc)) {
        tanBeta[c] = Number.NaN;
        slopeDeg[c] = Number.NaN;
        continue;
      }
      const w = ix > 0 ? dem[c - 1] : Number.NaN;
      const e = ix < nx - 1 ? dem[c + 1] : Number.NaN;
      const s = iy > 0 ? dem[c - nx] : Number.NaN;
      const nn = iy < ny - 1 ? dem[c + nx] : Number.NaN;
      let dzdx: number;
      if (Number.isFinite(w) && Number.isFinite(e)) dzdx = (e - w) / (2 * cellSizeM);
      else if (Number.isFinite(e)) dzdx = (e - hc) / cellSizeM;
      else if (Number.isFinite(w)) dzdx = (hc - w) / cellSizeM;
      else dzdx = 0;
      let dzdy: number;
      if (Number.isFinite(s) && Number.isFinite(nn)) dzdy = (nn - s) / (2 * cellSizeM);
      else if (Number.isFinite(nn)) dzdy = (nn - hc) / cellSizeM;
      else if (Number.isFinite(s)) dzdy = (hc - s) / cellSizeM;
      else dzdy = 0;
      const t = Math.hypot(dzdx, dzdy);
      tanBeta[c] = t;
      slopeDeg[c] = Math.atan(t) * (180 / Math.PI);
    }
  }
  return { tanBeta, slopeDeg };
}

/**
 * 地形湿润指数 TWI = ln(a / max(tanβ, 1e-3))，a = 累积格数 × 格距（单位等高线宽度的汇水面积）。
 * 坡度取自填洼后表面（避免汇点处坡度无意义）；NoData 为 NaN。
 */
export function computeTopographicWetnessIndex(
  acc: ArrayLike<number>,
  filled: ArrayLike<number>,
  nx: number,
  ny: number,
  cellSizeM: number,
): Float32Array {
  const n = validateRasterShape(acc, nx, ny, 'computeTopographicWetnessIndex');
  validateRasterShape(filled, nx, ny, 'computeTopographicWetnessIndex');
  const { tanBeta } = computeSlope(filled, nx, ny, cellSizeM);
  const twi = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = acc[i];
    const t = tanBeta[i];
    twi[i] = Number.isFinite(a) && Number.isFinite(t) ? Math.log((a * cellSizeM) / Math.max(t, TAN_BETA_FLOOR)) : Number.NaN;
  }
  return twi;
}

// ── 矢量化 ───────────────────────────────────────────────────────────────────

/** {@link vectorizeMask} 选项。 */
export interface VectorizeOptions {
  /** 丢弃短于它的链（格数，含端点）。缺省 1（不丢）。 */
  minLenCells?: number;
}

/**
 * 连通格掩膜 → 折线链（格下标序列）。8 连通。
 * - 端点 = 度 1 的格；交叉点 = 度 ≥ 3 的格。链在交叉点处**断开**（交叉点作为相邻各链的端点
 *   出现），因此每条链内部全是度 2 的格，输出互不重叠；
 * - 没有端点也没有交叉点的连通分量是闭环：从最小下标起走一圈，首尾同一格；
 * - 每条边恰好走一次。结果只取决于掩膜，确定。
 * @returns 链数组（`Int32Array`，长度 < `minLenCells` 的已丢弃）
 */
export function vectorizeMask(
  mask: ArrayLike<number>,
  nx: number,
  ny: number,
  options?: VectorizeOptions,
): Int32Array[] {
  const n = validateRasterShape(mask, nx, ny, 'vectorizeMask');
  const minLen = options?.minLenCells ?? 1;
  if (!Number.isInteger(minLen) || minLen < 1) {
    throw new RangeError(`vectorizeMask: minLenCells 须为 ≥ 1 的整数，收到 ${minLen}`);
  }
  const inMask = new Uint8Array(n);
  for (let i = 0; i < n; i++) if (mask[i] > 0) inMask[i] = 1;

  const nb = (c: number, d: number): number => {
    const ix = (c % nx) + D8_DX[d];
    const iy = ((c / nx) | 0) + D8_DY[d];
    return ix < 0 || iy < 0 || ix >= nx || iy >= ny ? -1 : iy * nx + ix;
  };
  const degree = new Uint8Array(n);
  for (let c = 0; c < n; c++) {
    if (!inMask[c]) continue;
    let k = 0;
    for (let d = 1; d <= 8; d++) {
      const m = nb(c, d);
      if (m >= 0 && inMask[m]) k++;
    }
    degree[c] = k;
  }

  // used[c] 第 (d−1) 位 = 格 c 朝方向 d 的边已走过（两端都标记）
  const used = new Uint8Array(n);
  const edgeUsed = (c: number, d: number): boolean => ((used[c] >> (d - 1)) & 1) !== 0;
  const markEdge = (c: number, d: number): void => {
    used[c] |= 1 << (d - 1);
    const m = nb(c, d);
    if (m >= 0) used[m] |= 1 << (D8_OPP[d] - 1);
  };
  const hasUnused = (c: number): boolean => {
    for (let d = 1; d <= 8; d++) {
      const m = nb(c, d);
      if (m >= 0 && inMask[m] && !edgeUsed(c, d)) return true;
    }
    return false;
  };
  const walk = (start: number): number[] => {
    const chain = [start];
    let cur = start;
    for (let guard = 0; guard <= n; guard++) {
      if (degree[cur] >= 3 && cur !== start) break; // 到交叉点止
      let next = -1;
      for (let d = 1; d <= 8; d++) {
        const m = nb(cur, d);
        if (m < 0 || !inMask[m] || edgeUsed(cur, d)) continue;
        markEdge(cur, d);
        next = m;
        break;
      }
      if (next < 0) break;
      chain.push(next);
      cur = next;
      if (cur === start) break; // 闭环回到起点
    }
    return chain;
  };

  const chains: number[][] = [];
  for (let c = 0; c < n; c++) {
    if (!inMask[c]) continue;
    if (degree[c] === 0) chains.push([c]);
    else if (degree[c] === 1 && hasUnused(c)) chains.push(walk(c));
  }
  for (let c = 0; c < n; c++) {
    if (!inMask[c] || degree[c] < 3) continue;
    while (hasUnused(c)) chains.push(walk(c));
  }
  for (let c = 0; c < n; c++) {
    if (!inMask[c] || degree[c] !== 2) continue;
    if (hasUnused(c)) chains.push(walk(c));
  }

  const out: Int32Array[] = [];
  for (const chain of chains) {
    if (chain.length >= minLen) out.push(Int32Array.from(chain));
  }
  return out;
}

/** 格下标 → 格中心经纬度 `[lonDeg, latDeg]`（不校验入参，供热循环使用）。 */
export function cellToLonLat(idx: number, grid: RasterGrid): LonLat {
  const ix = idx % grid.nx;
  const iy = (idx - ix) / grid.nx;
  const b = grid.bounds;
  return [b.west + ((b.east - b.west) * (ix + 0.5)) / grid.nx, b.south + ((b.north - b.south) * (iy + 0.5)) / grid.ny];
}

/** 经纬度 → 格下标；落在分析区外返回 −1。 */
export function lonLatToCell(lon: number, lat: number, grid: RasterGrid): number {
  const b = grid.bounds;
  if (!Number.isFinite(lon) || !Number.isFinite(lat) || lon < b.west || lon > b.east || lat < b.south || lat > b.north) return -1;
  const ix = Math.min(grid.nx - 1, Math.floor(((lon - b.west) / (b.east - b.west)) * grid.nx));
  const iy = Math.min(grid.ny - 1, Math.floor(((lat - b.south) / (b.north - b.south)) * grid.ny));
  return iy * grid.nx + ix;
}

/** 格下标链 → 经纬度折线（格中心）。 */
export function chainsToLonLat(chains: readonly (readonly number[])[], grid: RasterGrid): LonLat[][] {
  validateGrid(grid, 'chainsToLonLat');
  return chains.map((chain) => Array.from(chain, (idx) => cellToLonLat(idx, grid)));
}

/** {@link streamCells} / {@link extractStreams} 的河道判定选项。 */
export interface StreamOptions extends VectorizeOptions {
  /**
   * 河岸判据（给出 `dir` 与 `dem` 两者时生效）：流向两侧（±90°）的邻格都**不低于**本格、且
   * 至少一侧**严格更高**，才算河道。用来剔除 D8 在均匀坡面上的「片流」——平行流路各自累积
   * 超过阈值却并无谷底（两岸同高）。格网边界处无法取两岸 → 不算河道。
   */
  dir?: ArrayLike<number>;
  /** 原始 DEM（米；河岸判据用原始地形而非填洼面——填平的湖底是平的）。 */
  dem?: ArrayLike<number>;
}

/** 与流向 d 垂直的两个方向（±90°）：流向 E → 两岸 N / S。 */
const D8_BANKS: ReadonlyArray<readonly [number, number]> = [
  [0, 0],
  [7, 3], // NE → NW / SE
  [8, 4], // E → N / S
  [1, 5], // SE → NE / SW
  [2, 6], // S → E / W
  [3, 7], // SW → SE / NW
  [4, 8], // W → S / N
  [5, 1], // NW → SW / NE
  [6, 2], // N → W / E
];

/**
 * 河流格掩膜：汇流面积（累积格数 × 格距²）≥ 阈值的格；给出 `dir` + `dem` 时再过河岸判据。
 * @param thresholdKm2 阈值（km²）
 */
export function streamCells(
  acc: ArrayLike<number>,
  grid: RasterGrid,
  thresholdKm2: number,
  options?: StreamOptions,
): Uint8Array {
  const n = validateRasterShape(acc, grid.nx, grid.ny, 'streamCells');
  validateGrid(grid, 'streamCells');
  if (!Number.isFinite(thresholdKm2) || thresholdKm2 < 0) {
    throw new RangeError(`streamCells: thresholdKm2 须为 ≥ 0 的有限数，收到 ${thresholdKm2}`);
  }
  const thresholdCells = (thresholdKm2 * 1e6) / (grid.cellSizeM * grid.cellSizeM);
  const useBanks = options?.dir !== undefined && options?.dem !== undefined;
  if (options?.dir !== undefined) validateRasterShape(options.dir, grid.nx, grid.ny, 'streamCells');
  if (options?.dem !== undefined) validateRasterShape(options.dem, grid.nx, grid.ny, 'streamCells');
  const dir = options?.dir;
  const dem = options?.dem;
  const { nx, ny } = grid;
  const mask = new Uint8Array(n);
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const i = iy * nx + ix;
      if (acc[i] < thresholdCells) continue;
      if (useBanks && dir !== undefined && dem !== undefined && dir[i] !== 0) {
        const b = D8_BANKS[dir[i]];
        const ix1 = ix + D8_DX[b[0]];
        const iy1 = iy + D8_DY[b[0]];
        const ix2 = ix + D8_DX[b[1]];
        const iy2 = iy + D8_DY[b[1]];
        if (ix1 < 0 || iy1 < 0 || ix1 >= nx || iy1 >= ny || ix2 < 0 || iy2 < 0 || ix2 >= nx || iy2 >= ny) continue;
        const h1 = dem[iy1 * nx + ix1];
        const h2 = dem[iy2 * nx + ix2];
        if (!(Math.min(h1, h2) >= dem[i] && Math.max(h1, h2) > dem[i])) continue;
      }
      mask[i] = 1;
    }
  }
  return mask;
}

/**
 * 河流矢量线：汇流累积 ≥ 阈值的格连通成链 → 折线（**上游 → 下游**，按累积大小定向）。
 * @returns `LonLat[][]`，每条线是一段「源头 / 交叉点 → 交叉点 / 出口」的河段
 */
export function extractStreams(
  acc: ArrayLike<number>,
  grid: RasterGrid,
  thresholdKm2: number,
  options?: StreamOptions,
): LonLat[][] {
  const mask = streamCells(acc, grid, thresholdKm2, options);
  const chains = vectorizeMask(mask, grid.nx, grid.ny, options);
  return chains.map((chain) => {
    const cells = chain.length >= 2 && acc[chain[0]] > acc[chain[chain.length - 1]] ? chain.slice().reverse() : chain;
    return Array.from(cells, (idx) => cellToLonLat(idx, grid));
  });
}

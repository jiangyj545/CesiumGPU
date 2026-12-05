import type { LonLat } from './BufferAnalysis';
import type { TerrainBoundsDeg } from './TerrainModification';
import {
  D8_DX,
  D8_DY,
  computeFlowAccumulation,
  computeFlowDirectionD8OnFilled,
  extractStreams,
  fillDepressions,
  flowTopologicalOrder,
  streamCells,
  validateGrid,
  validateRasterShape,
  type RasterGrid,
  type StreamOptions,
} from './HydroAnalysis';

/**
 * RidgeValley —— 山脊线 / 山谷线提取（基于 D8 流向），纯计算、确定性。
 *
 * 大白话：山谷线就是「水汇到一起的地方」——汇流累积够大、且两岸比河底高的格连成线。
 * 山脊线是「水各奔东西的地方」：先按河段把全区切成一个个小流域（每段河一个子流域），
 * 相邻子流域的分界线就是山脊——线两侧的格子，水流向不同的河段。
 *
 * 专业术语：
 * - **山谷线（valley line）** = 汇流累积 ≥ 阈值且满足**河岸判据**（流向两侧邻格都不低于本格、
 *   至少一侧更高）的连通格链，矢量化成折线（`extractStreams`）。河岸判据剔除 D8 在均匀坡面上
 *   的「片流」假河（平行流路各自累积超阈值却没有谷底）。
 * - **子流域（sub-basin）**：以「河段」为单位划流域——河段 = 两条河流链之间（源头 → 交汇点、
 *   交汇点 → 交汇点、交汇点 → 出口）的一串河段格；每格归属于它的水流**首先**进入的河段。
 *   按汇流面积阈值 ≥ `minCatchmentKm2` 取河段，子流域粒度随之可调。
 * - **山脊线（ridge line）** = 相邻子流域的**分界线**（任务书「流向发散——邻居排向不同上游」
 *   的分水岭格）。描边用 marching-squares 式**格边边界**：标签不同的两个相邻格之间的格边是一段
 *   边界，边界段在格角处相连（阶梯状标签边界由此变成直线，而不是像 8 连通链那样被大量
 *   伪交叉点切碎）；三个及以上子流域在格角相遇为交叉点，链在此断开。
 *   为什么不用「反向 DEM 汇流」的经典做法：D8 把均匀坡面的平行流路周期性汇并成假水道，
 *   取负后表现为假山脊（128 格合成山地自检实证：山脊格 0% 落在对向两侧更低的位置）。
 * - **突出度（prominence）**：一条山脊链上最高点 − 最低点（峰顶 → 鞍部 / 汇合点的高差），
 *   小于 `prominenceM` 的链丢弃（滤掉平缓地带的无意义分界）。
 *
 * 栅格约定同 {@link HydroAnalysis}（单元格面积约定，行 0 = 南，NoData = NaN）。
 */

/** {@link extractRidgeLines} 选项。 */
export interface RidgeLinesOptions {
  /** 分析区（度），用于把格坐标映射成经纬度。 */
  bounds: TerrainBoundsDeg;
  /** 丢弃短于它的链（线段数）。缺省 3。 */
  minLenCells?: number;
  /**
   * 山脊链最小起伏（米）：链上最高点 − 最低点低于它的链丢弃。缺省 10；0 = 不滤。
   */
  prominenceM?: number;
  /**
   * 子流域粒度：汇流面积 ≥ 它的格算河段（再过河岸判据），每段河一个子流域（km²）。
   * 越大山脊网越稀疏（只留大分水岭）。缺省 0.08。
   */
  minCatchmentKm2?: number;
}

/** {@link extractValleyLines} 选项。 */
export interface ValleyLinesOptions {
  /** 分析区（度）。 */
  bounds: TerrainBoundsDeg;
  /** 山谷格的最小汇流面积（km²）。缺省 0.05。 */
  thresholdKm2?: number;
  /** 丢弃短于它的链（格数）。缺省 2。 */
  minLenCells?: number;
}

function makeGrid(nx: number, ny: number, cellSizeM: number, bounds: TerrainBoundsDeg, what: string): RasterGrid {
  if (!bounds || ![bounds.west, bounds.south, bounds.east, bounds.north].every(Number.isFinite)) {
    throw new RangeError(`${what}: bounds 须为有限数，收到 ${JSON.stringify(bounds)}`);
  }
  const grid: RasterGrid = {
    nx,
    ny,
    cellSizeM,
    bounds: { west: bounds.west, south: bounds.south, east: bounds.east, north: bounds.north },
  };
  validateGrid(grid, what);
  return grid;
}

/** {@link labelSubBasins} 结果。 */
export interface SubBasinResult {
  /** 每格所属子流域标签（= 该河段最后一格的下标；−1 = NoData）。 */
  basin: Int32Array;
  /** 河段格掩膜（已过阈值 + 河岸判据）。 */
  isStream: Uint8Array;
  /** 河段（子流域）数。 */
  basinCount: number;
  /** 子流域粒度阈值换算成的格数。 */
  thresholdCells: number;
}

/**
 * 子流域标签：逆拓扑序（下游先定）。河段 = 止于交汇点（≥ 2 股河段流入）或出口的一串河段格；
 * 标签取河段「最后一格」的下标（流入交汇点的那格 / 出口格本身）；同河段的上游格继承它；
 * 非河段格继承下游格；水流到不了任何河段格的出口格自成一个小流域（标签 = 自身）。
 * @param dir 原始 DEM 的 D8 流向（应来自填洼后表面）
 * @param acc 对应的汇流累积（格）
 */
export function labelSubBasins(
  dem: ArrayLike<number>,
  dir: ArrayLike<number>,
  acc: ArrayLike<number>,
  nx: number,
  ny: number,
  cellSizeM: number,
  minCatchmentKm2 = 0.08,
): SubBasinResult {
  const n = validateRasterShape(dem, nx, ny, 'labelSubBasins');
  validateRasterShape(dir, nx, ny, 'labelSubBasins');
  validateRasterShape(acc, nx, ny, 'labelSubBasins');
  if (!Number.isFinite(cellSizeM) || cellSizeM <= 0) {
    throw new RangeError(`labelSubBasins: cellSizeM 须为 > 0 的有限数，收到 ${cellSizeM}`);
  }
  if (!Number.isFinite(minCatchmentKm2) || minCatchmentKm2 <= 0) {
    throw new RangeError(`labelSubBasins: minCatchmentKm2 须为 > 0 的有限数，收到 ${minCatchmentKm2}`);
  }
  const grid: RasterGrid = {
    nx,
    ny,
    cellSizeM,
    bounds: { west: 0, south: 0, east: nx * cellSizeM * 1e-5, north: ny * cellSizeM * 1e-5 },
  };
  const isStream = streamCells(acc, grid, minCatchmentKm2, { dir, dem });

  const target = (c: number): number => {
    const d = dir[c];
    if (d === 0) return -1;
    const ix = (c % nx) + D8_DX[d];
    const iy = ((c / nx) | 0) + D8_DY[d];
    if (ix < 0 || iy < 0 || ix >= nx || iy >= ny) throw new RangeError(`labelSubBasins: 格 ${c} 的流向 ${d} 指向网格外`);
    return iy * nx + ix;
  };

  // 河段交汇点：有 ≥ 2 个河段格流入的河段格
  const streamInflow = new Int32Array(n);
  for (let c = 0; c < n; c++) {
    if (!isStream[c] || dir[c] === 0) continue;
    const t = target(c);
    if (isStream[t]) streamInflow[t]++;
  }

  const order = flowTopologicalOrder(dir, nx, ny);
  const basin = new Int32Array(n).fill(-1);
  for (let k = n - 1; k >= 0; k--) {
    const c = order[k];
    if (!Number.isFinite(dem[c])) continue;
    if (isStream[c]) {
      const t = target(c);
      basin[c] = t < 0 || (isStream[t] && streamInflow[t] >= 2) ? c : basin[t];
    } else if (dir[c] !== 0) {
      basin[c] = basin[target(c)];
    } else {
      basin[c] = c;
    }
  }
  let basinCount = 0;
  for (let c = 0; c < n; c++) if (basin[c] === c) basinCount++;
  return { basin, isStream, basinCount, thresholdCells: (minCatchmentKm2 * 1e6) / (cellSizeM * cellSizeM) };
}

/** 子流域边界链（格边描边）。 */
export interface BasinBoundaryChain {
  /** 顶点坐标（格单位 `[x0,y0,x1,y1,...]`）：x ∈ [0,nx]、y ∈ [0,ny]，格中心在 +0.5。 */
  coords: Float32Array;
  /** 各顶点处的脊高（米）：边中点取两侧格较高者，格角中心取四格最高者。 */
  heights: Float32Array;
  /** 线段数 = 顶点数 − 1（≥ 1）。 */
  segmentCount: number;
  /** 起伏（米）= heights 最大 − 最小。 */
  reliefM: number;
}

/**
 * 子流域标签图 → 边界折线（marching-squares 式格边描边）：标签不同的两个相邻格之间的格边是
 * 一段边界；边界段在格角处按「直线 / 转角 / 三叉（连到格角中心）/ 棋盘（让较高的一对同标签格
 * 保持连通）/ 四叉」连接，再串成链——交叉点（度 ≥ 3）处断开，闭环单独成链。O(n)、确定性。
 * @returns 链数组（坐标为格单位，调用方按 bounds 换算经纬度）
 */
export function traceBasinBoundaries(
  basin: ArrayLike<number>,
  dem: ArrayLike<number>,
  nx: number,
  ny: number,
): BasinBoundaryChain[] {
  validateRasterShape(basin, nx, ny, 'traceBasinBoundaries');
  validateRasterShape(dem, nx, ny, 'traceBasinBoundaries');

  // 节点：格边中点 H(ix,iy) = (ix+0.5, iy)（行 iy−1 与 iy 之间）、V(ix,iy) = (ix, iy+0.5)（列 ix−1 与 ix 之间）、格角 C(ix,iy)
  const HN = nx * (ny + 1);
  const VN = (nx + 1) * ny;
  const nodeCount = HN + VN + (nx + 1) * (ny + 1);
  const hId = (ix: number, iy: number): number => iy * nx + ix;
  const vId = (ix: number, iy: number): number => HN + iy * (nx + 1) + ix;
  const cId = (ix: number, iy: number): number => HN + VN + iy * (nx + 1) + ix;
  const nodeX = (id: number): number => (id < HN ? (id % nx) + 0.5 : (id - HN) % (nx + 1));
  const nodeY = (id: number): number =>
    id < HN
      ? (id / nx) | 0
      : id < HN + VN
        ? (((id - HN) / (nx + 1)) | 0) + 0.5
        : ((id - HN - VN) / (nx + 1)) | 0;

  const inRange = (ix: number, iy: number): boolean => ix >= 0 && iy >= 0 && ix < nx && iy < ny;
  const label = (ix: number, iy: number): number => (inRange(ix, iy) ? basin[iy * nx + ix] : -1);
  const maxH = (...cells: Array<[number, number]>): number => {
    let m = Number.NEGATIVE_INFINITY;
    for (const [x, y] of cells) {
      if (!inRange(x, y)) continue;
      const v = dem[y * nx + x];
      if (Number.isFinite(v) && v > m) m = v;
    }
    return m;
  };

  // 节点高程：边中点 = 两侧格较高者；格角 = 四格最高者
  const nodeHeight = new Float32Array(nodeCount);
  for (let iy = 0; iy <= ny; iy++) {
    for (let ix = 0; ix < nx; ix++) nodeHeight[hId(ix, iy)] = maxH([ix, iy - 1], [ix, iy]);
  }
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix <= nx; ix++) nodeHeight[vId(ix, iy)] = maxH([ix - 1, iy], [ix, iy]);
  }
  for (let iy = 0; iy <= ny; iy++) {
    for (let ix = 0; ix <= nx; ix++) nodeHeight[cId(ix, iy)] = maxH([ix - 1, iy - 1], [ix, iy - 1], [ix - 1, iy], [ix, iy]);
  }

  // 逐格角生成边界段
  const segA: number[] = [];
  const segB: number[] = [];
  const add = (a: number, b: number): void => {
    segA.push(a);
    segB.push(b);
  };
  for (let iy = 0; iy <= ny; iy++) {
    for (let ix = 0; ix <= nx; ix++) {
      const sw = label(ix - 1, iy - 1);
      const se = label(ix, iy - 1);
      const nw = label(ix - 1, iy);
      const ne = label(ix, iy);
      const bS = sw >= 0 && se >= 0 && sw !== se;
      const bN = nw >= 0 && ne >= 0 && nw !== ne;
      const bW = sw >= 0 && nw >= 0 && sw !== nw;
      const bE = se >= 0 && ne >= 0 && se !== ne;
      const k = (bS ? 1 : 0) + (bN ? 1 : 0) + (bW ? 1 : 0) + (bE ? 1 : 0);
      if (k === 0) continue;
      const s = vId(ix, iy - 1);
      const nn = vId(ix, iy);
      const w = hId(ix - 1, iy);
      const e = hId(ix, iy);
      if (k === 1) {
        // 只可能出现在图幅边界（内部的边界边必在两侧格角各延续一次）：半段连到边界格角，线正好伸到图幅边
        const c = cId(ix, iy);
        if (bS) add(s, c);
        else if (bN) add(nn, c);
        else if (bW) add(w, c);
        else add(e, c);
        continue;
      }
      if (k === 2) {
        if (bS && bN) add(s, nn);
        else if (bW && bE) add(w, e);
        else if (bS && bW) add(s, w);
        else if (bS && bE) add(s, e);
        else if (bN && bW) add(nn, w);
        else add(nn, e);
      } else if (k === 3) {
        const c = cId(ix, iy);
        if (bS) add(s, c);
        if (bN) add(nn, c);
        if (bW) add(w, c);
        if (bE) add(e, c);
      } else {
        const distinct = new Set([sw, se, nw, ne]);
        if (distinct.size === 2) {
          // 棋盘：让较高的一对对角格保持连通（山脊从高处穿过格角）
          const pairSwNe = maxH([ix - 1, iy - 1], [ix, iy]);
          const pairNwSe = maxH([ix - 1, iy], [ix, iy - 1]);
          if (pairSwNe >= pairNwSe) {
            add(s, e);
            add(nn, w);
          } else {
            add(s, w);
            add(nn, e);
          }
        } else {
          const c = cId(ix, iy);
          add(s, c);
          add(nn, c);
          add(w, c);
          add(e, c);
        }
      }
    }
  }

  const segCount = segA.length;
  if (segCount === 0) return [];
  const degree = new Int32Array(nodeCount);
  for (let k = 0; k < segCount; k++) {
    degree[segA[k]]++;
    degree[segB[k]]++;
  }
  const offsets = new Int32Array(nodeCount + 1);
  for (let id = 0; id < nodeCount; id++) offsets[id + 1] = offsets[id] + degree[id];
  // 每段在两个端点各出现一次 → 邻接表长度 = 度之和 = 2 × 段数
  const entries = new Int32Array(offsets[nodeCount]);
  const cursor = offsets.slice(0, nodeCount);
  for (let k = 0; k < segCount; k++) {
    entries[cursor[segA[k]]++] = k;
    entries[cursor[segB[k]]++] = k;
  }

  const used = new Uint8Array(segCount);
  const chains: BasinBoundaryChain[] = [];
  const walk = (startNode: number, firstSeg: number): void => {
    const pts: number[] = [startNode];
    let cur = startNode;
    let seg = firstSeg;
    for (let guard = 0; guard <= segCount; guard++) {
      used[seg] = 1;
      const other = segA[seg] === cur ? segB[seg] : segA[seg];
      pts.push(other);
      if (other === startNode || degree[other] !== 2) break;
      let nextSeg = -1;
      for (let k = offsets[other]; k < offsets[other + 1]; k++) {
        if (!used[entries[k]]) {
          nextSeg = entries[k];
          break;
        }
      }
      if (nextSeg < 0) break;
      seg = nextSeg;
      cur = other;
    }
    const count = pts.length;
    const coords = new Float32Array(count * 2);
    const heights = new Float32Array(count);
    let lo = Number.POSITIVE_INFINITY;
    let hi = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < count; i++) {
      const id = pts[i];
      coords[i * 2] = nodeX(id);
      coords[i * 2 + 1] = nodeY(id);
      const h = nodeHeight[id];
      heights[i] = h;
      if (h < lo) lo = h;
      if (h > hi) hi = h;
    }
    chains.push({ coords, heights, segmentCount: count - 1, reliefM: hi - lo });
  };
  const startUnusedAt = (id: number): number => {
    for (let k = offsets[id]; k < offsets[id + 1]; k++) if (!used[entries[k]]) return entries[k];
    return -1;
  };
  // 先从交叉点 / 死端出发（链在交叉点断开），再收闭环
  for (let id = 0; id < nodeCount; id++) {
    if (degree[id] === 2) continue;
    for (let seg = startUnusedAt(id); seg >= 0; seg = startUnusedAt(id)) walk(id, seg);
  }
  for (let k = 0; k < segCount; k++) if (!used[k]) walk(segA[k], k);
  return chains;
}

/**
 * 山脊线：填洼 → D8 → 汇流累积 → 河段子流域标签 → 格边描边 → 按长度 / 起伏过滤。
 * 链按「低 → 高」（指向峰顶）定向。
 * @returns `LonLat[][]`，每条链是一段分水岭（交叉点处断开）
 */
export function extractRidgeLines(
  dem: ArrayLike<number>,
  nx: number,
  ny: number,
  cellSizeM: number,
  options: RidgeLinesOptions,
): LonLat[][] {
  validateRasterShape(dem, nx, ny, 'extractRidgeLines');
  if (!options || typeof options !== 'object') throw new TypeError('extractRidgeLines: options 必须提供（含 bounds）');
  const grid = makeGrid(nx, ny, cellSizeM, options.bounds, 'extractRidgeLines');
  const prominenceM = options.prominenceM ?? 10;
  if (!Number.isFinite(prominenceM) || prominenceM < 0) {
    throw new RangeError(`extractRidgeLines: prominenceM 须为 ≥ 0 的有限数，收到 ${prominenceM}`);
  }
  const minLen = options.minLenCells ?? 3;
  if (!Number.isInteger(minLen) || minLen < 1) {
    throw new RangeError(`extractRidgeLines: minLenCells 须为 ≥ 1 的整数，收到 ${minLen}`);
  }

  const fill = fillDepressions(dem, nx, ny);
  const dir = computeFlowDirectionD8OnFilled(fill.filled, nx, ny, cellSizeM);
  const acc = computeFlowAccumulation(dir, nx, ny);
  const { basin } = labelSubBasins(dem, dir, acc, nx, ny, cellSizeM, options.minCatchmentKm2 ?? 0.08);
  const chains = traceBasinBoundaries(basin, dem, nx, ny);

  const b = grid.bounds;
  const dLon = (b.east - b.west) / nx;
  const dLat = (b.north - b.south) / ny;
  const lines: LonLat[][] = [];
  for (const chain of chains) {
    if (chain.segmentCount < minLen || chain.reliefM < prominenceM) continue;
    const count = chain.coords.length / 2;
    const reverse = chain.heights[count - 1] < chain.heights[0];
    const line: LonLat[] = new Array<LonLat>(count);
    for (let i = 0; i < count; i++) {
      const j = reverse ? count - 1 - i : i;
      line[i] = [b.west + chain.coords[j * 2] * dLon, b.south + chain.coords[j * 2 + 1] * dLat];
    }
    lines.push(line);
  }
  return lines;
}

/**
 * 山谷线：填洼 → D8 → 汇流累积 ≥ `thresholdKm2` 且满足河岸判据的格连通成折线（**上游 → 下游**）。
 * @returns `LonLat[][]`
 */
export function extractValleyLines(
  dem: ArrayLike<number>,
  nx: number,
  ny: number,
  cellSizeM: number,
  options: ValleyLinesOptions,
): LonLat[][] {
  validateRasterShape(dem, nx, ny, 'extractValleyLines');
  if (!options || typeof options !== 'object') throw new TypeError('extractValleyLines: options 必须提供（含 bounds）');
  const grid = makeGrid(nx, ny, cellSizeM, options.bounds, 'extractValleyLines');
  const thresholdKm2 = options.thresholdKm2 ?? 0.05;
  if (!Number.isFinite(thresholdKm2) || thresholdKm2 < 0) {
    throw new RangeError(`extractValleyLines: thresholdKm2 须为 ≥ 0 的有限数，收到 ${thresholdKm2}`);
  }
  const fill = fillDepressions(dem, nx, ny);
  const dir = computeFlowDirectionD8OnFilled(fill.filled, nx, ny, cellSizeM);
  const acc = computeFlowAccumulation(dir, nx, ny);
  const streamOptions: StreamOptions = { minLenCells: options.minLenCells ?? 2, dir, dem };
  return extractStreams(acc, grid, thresholdKm2, streamOptions);
}

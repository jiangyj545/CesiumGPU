// SplatTiles：3DGS 运行时空间分块（确定性纯函数，无 GPU / 无 DOM 依赖）。
// 算法（设计稿 §2.1）：按绝对位置的包围盒取均匀网格（各轴格数 ≈ 立方且格数 ≈ N / tileTarget，
// 每轴 1..64）→ 格心 10 bit/轴 Morton 码 → 格按 Morton 升序贪心装箱成块（每块 ≥ tileTarget，
// 尾部不足一块的格子并入最后一块）→ 计数排序把高斯分到块 → 每块以 f64 重算包围盒中心与半径，
// 高斯位置改为相对块中心的 f32、SH 字流按 SPLAT_SH_WORDS[阶] 切片。
// 坐标约定：SplatData.center 与 statics 位置相对量都在「源数据坐标系」（与 SplatModel.modelMatrix
// 同系）；本模块输出的块 center / bounds 同样是源数据坐标系 —— 选块器再用 modelMatrix / scale /
// axisFix 变换到引擎归一化世界坐标。守恒：Σ块数 = N、每高斯恰属一块、块中心 + 块内相对位置
// 还原原绝对位置（f32 舍入误差内）；纯函数、确定性、不改输入。

import {
  SPLAT_SH_WORDS,
  SPLAT_STATIC_FLOATS,
  buildSplatData,
  type SplatData,
  type SplatRawInput,
} from './SplatData';

/** 源数据坐标系下的轴对齐包围盒（min ≤ max 逐轴）。 */
export interface SplatBounds {
  min: [number, number, number];
  max: [number, number, number];
}

/**
 * 块描述（manifest 与运行时共用，设计稿 §2.2）。
 * `center` / `radius` 是包围球，均在源数据坐标系；`bbox` 可选 AABB；`url` 仅 manifest 块有。
 */
export interface SplatTileDescriptor {
  /** 块唯一标识（manifest 内唯一；运行时为 `${idPrefix}-${序号}`）。 */
  id: string;
  /** 块内高斯数（正整数）。 */
  count: number;
  /** 块包围球中心（源数据坐标系，f64 值）。 */
  center: readonly [number, number, number];
  /** 块包围球半径（源数据单位；块内点到 center 的最大距离）。 */
  radius: number;
  /** LOD 级别（W1 恒 0；为多级简化预留）。 */
  level: number;
  /** 可选轴对齐包围盒（源数据坐标系）。 */
  bbox?: SplatBounds;
  /** 可选块文件 URL（manifest 块有；运行时切块无）。 */
  url?: string;
}

/** 运行时切块产物：既是 {@link SplatTileDescriptor}，也带可直接上传 GPU 的重定心 {@link SplatData}。 */
export interface SplatChunk extends SplatTileDescriptor {
  /** 块序号（按 Morton 装箱顺序 0..K-1；也是 id 的数字后缀）。 */
  chunkIndex: number;
  /** 块首格的 Morton 码（装箱顺序键，严格递增）。 */
  mortonCode: number;
  /** 块首格的网格坐标（各轴 0..n-1）。 */
  cell: [number, number, number];
  /** 块内高斯的轴对齐包围盒（源数据坐标系，min ≤ max 逐轴）。 */
  bounds: SplatBounds;
  /** 原始输入中的高斯下标（块内按原索引升序；所有块合起来是 0..N-1 的排列）。 */
  splatIndices: Uint32Array;
  /** 重定心后的块数据：可直接作为 SplatModel 的数据源 / uploadSplatData 的输入。 */
  data: SplatData;
  /** 块内信息统计：每高斯三轴尺度算术均值再对块内求平均（非有限值跳过；空块为 0）。 */
  avgScale: number;
  /** 块内信息统计：不透明度均值（非有限值跳过；空块为 0）。 */
  avgOpacity: number;
}

/** 原始字段输入：解析器原始数组 + 计数 + 可选元信息（内部先走 buildSplatData）。 */
export interface SplatRawDataInput extends SplatRawInput {
  /** 高斯数（原始数组长度按它校验）。 */
  count: number;
  /** 源坐标系名（缺省 null = PLY 缺省 RDF 口径）。 */
  coordinateSystem?: string | null;
  /** 来源描述（缺省 `{ format: 'ply' }`）。 */
  source?: SplatData['source'];
}

/** partitionSplatsIntoChunks 可接受的输入：已解码 SplatData 或原始字段输入。 */
export type SplatPartitionInput = SplatData | SplatRawDataInput;

/** 分区选项。 */
export interface SplatPartitionOptions {
  /** 目标块大小（高斯数，正整数，缺省 65_536）。贪心装箱在累计 ≥ 该值时收块。 */
  tileTarget?: number;
  /** 显式网格各轴格数（整数 1..64 或三元组；缺省按包围盒范围自动选近立方网格）。 */
  gridSize?: number | readonly [number, number, number];
  /** 运行时块 id 前缀（非空字符串，缺省 `'tile'`；id = `${prefix}-${补零 4 位的块序号}`）。 */
  idPrefix?: string;
}

/** 缺省目标块大小（高斯数）。 */
export const SPLAT_TILE_TARGET = 65_536;
/** Morton 编码每轴位数（3 轴共 30 bit，落在 u32 内）。 */
export const SPLAT_MORTON_BITS = 10;
/** 自动/显式网格每轴格数上限（设计稿 §2.1：每轴 1..64）。 */
export const SPLAT_MAX_GRID_AXIS = 64;

/**
 * 三维 Morton 编码（Z-order）：坐标 x / y / z 的第 i 位依次放到第 3i / 3i+1 / 3i+2 位。
 * 坐标须为 [0, 2^bits − 1] 内整数；bits ∈ [1, 10]（3×10 = 30 bit ≤ 32 位）。返回无符号整数。
 */
export function mortonEncode(x: number, y: number, z: number, bits: number = SPLAT_MORTON_BITS): number {
  if (!Number.isInteger(bits) || bits < 1 || bits > SPLAT_MORTON_BITS) {
    throw new Error(`SplatTiles: mortonEncode bits 须为 1..${SPLAT_MORTON_BITS} 的整数，实际 ${bits}`);
  }
  const limit = 1 << bits;
  if (!Number.isInteger(x) || x < 0 || x >= limit) {
    throw new Error(`SplatTiles: mortonEncode x=${x} 须为 [0, ${limit - 1}] 内的整数`);
  }
  if (!Number.isInteger(y) || y < 0 || y >= limit) {
    throw new Error(`SplatTiles: mortonEncode y=${y} 须为 [0, ${limit - 1}] 内的整数`);
  }
  if (!Number.isInteger(z) || z < 0 || z >= limit) {
    throw new Error(`SplatTiles: mortonEncode z=${z} 须为 [0, ${limit - 1}] 内的整数`);
  }
  let code = 0;
  for (let i = 0; i < bits; i++) {
    code |= ((x >>> i) & 1) << (3 * i);
    code |= ((y >>> i) & 1) << (3 * i + 1);
    code |= ((z >>> i) & 1) << (3 * i + 2);
  }
  return code >>> 0;
}

function isSplatData(input: SplatPartitionInput): input is SplatData {
  return (input as SplatData).statics instanceof Float32Array;
}

/** 校验并归一化选项（不依赖输入数据）。 */
function validateOptions(options: SplatPartitionOptions | undefined): {
  tileTarget: number;
  gridSize: readonly [number, number, number] | null;
  idPrefix: string;
} {
  const tileTarget = options?.tileTarget ?? SPLAT_TILE_TARGET;
  if (!Number.isSafeInteger(tileTarget) || tileTarget < 1) {
    throw new Error(`SplatTiles: tileTarget 须为正安全整数，实际 ${String(tileTarget)}`);
  }
  let gridSize: readonly [number, number, number] | null = null;
  const rawGrid = options?.gridSize;
  if (rawGrid !== undefined) {
    const axes: readonly number[] = typeof rawGrid === 'number' ? [rawGrid, rawGrid, rawGrid] : rawGrid;
    if (axes.length !== 3) {
      throw new Error(`SplatTiles: gridSize 三元组须有 3 个分量，实际 ${axes.length}`);
    }
    for (let i = 0; i < 3; i++) {
      const n = axes[i];
      if (!Number.isInteger(n) || n < 1 || n > SPLAT_MAX_GRID_AXIS) {
        throw new Error(
          `SplatTiles: gridSize[${i}]=${String(n)} 须为 1..${SPLAT_MAX_GRID_AXIS} 的整数`,
        );
      }
    }
    gridSize = [axes[0], axes[1], axes[2]];
  }
  const idPrefix = options?.idPrefix ?? 'tile';
  if (typeof idPrefix !== 'string' || idPrefix.length === 0) {
    throw new Error('SplatTiles: idPrefix 须为非空字符串');
  }
  return { tileTarget, gridSize, idPrefix };
}

/**
 * 选自动网格各轴格数：在 [1, 64] 内选格子近立方、格数乘积最接近 targetCells（对数距离最小）的组合。
 * 某轴范围为 0 时该轴固定 1 格（所有点落在第 0 格）。
 */
function chooseGridDims(
  extents: readonly [number, number, number],
  targetCells: number,
): [number, number, number] {
  const dims: [number, number, number] = [1, 1, 1];
  const active: number[] = [];
  for (let a = 0; a < 3; a++) {
    if (extents[a] > 0) active.push(a);
  }
  if (active.length === 0) return dims;
  let product = 1;
  for (const a of active) product *= extents[a];
  const k = active.length;
  const rootCells = Math.pow(targetCells, 1 / k);
  const rootExtent = Math.pow(product, 1 / k);
  let cells = 1;
  for (const a of active) {
    const ideal = rootCells * (extents[a] / rootExtent);
    dims[a] = Math.min(SPLAT_MAX_GRID_AXIS, Math.max(1, Math.round(ideal)));
    cells *= dims[a];
  }
  // 逐步增减单轴格数，把格数乘积拉到离 targetCells 最近（对数距离）；平局取轴号小者、先减后增。
  const goal = Math.min(targetCells, Math.pow(SPLAT_MAX_GRID_AXIS, k));
  for (let iter = 0; iter < 256; iter++) {
    if (cells === goal) break;
    let bestAxis = -1;
    let bestNext = 0;
    let bestErr = Math.abs(Math.log(cells / goal));
    for (const step of [-1, 1] as const) {
      for (const a of active) {
        const d = dims[a];
        const next = d + step;
        if (next < 1 || next > SPLAT_MAX_GRID_AXIS) continue;
        const errNext = Math.abs(Math.log(((cells / d) * next) / goal));
        if (errNext < bestErr - 1e-12) {
          bestErr = errNext;
          bestAxis = a;
          bestNext = next;
        }
      }
    }
    if (bestAxis < 0) break;
    cells = (cells / dims[bestAxis]) * bestNext;
    dims[bestAxis] = bestNext;
  }
  return dims;
}

interface CellRecord {
  cellIndex: number;
  morton: number;
  x: number;
  y: number;
  z: number;
  count: number;
}

interface PackedChunk {
  cells: CellRecord[];
  count: number;
  morton: number;
  cell: [number, number, number];
}

/**
 * 把解码后的高斯按空间网格 + Morton 顺序切成若干块（确定性纯函数，不改输入）。
 *
 * - 输入：{@link SplatData} 或 {@link SplatRawDataInput}（原始字段，先经 buildSplatData 归一化）。
 * - 输出：按 Morton 顺序排列的 {@link SplatChunk} 数组；每块的 `data` 是重定心后的独立
 *   SplatData（center / boundsRadius 以 f64 重算，statics 位置为相对块中心的 f32，SH 字流按
 *   高斯逐字切片），可直接上传 / 建 SplatModel。每块 `id` 为 `${idPrefix}-${序号}`、`level = 0`。
 * - 守恒：所有块 `splatIndices` 合起来恰是 0..N-1 的排列，Σ`count` = N；每块 `bounds` 包住块内
 *   所有绝对位置；块 `center` + 块内相对位置还原原绝对位置（f32 舍入误差内）。
 * - 边界：N = 0 → 返回 []；N = 1 或全部同点 → 单块（半径 0）；`tileTarget` 极大 → 单块；
 *   `tileTarget` = 1 时每个占用的格子各自成块（上限 64³ 格）。
 * - 错误（`SplatTiles: ...`）：输入结构/长度不匹配、位置含非有限数、选项非法、N 超出 u32。
 */
export function partitionSplatsIntoChunks(
  input: SplatPartitionInput,
  options?: SplatPartitionOptions,
): SplatChunk[] {
  const { tileTarget, gridSize, idPrefix } = validateOptions(options);

  let data: SplatData;
  if (isSplatData(input)) {
    data = input;
  } else {
    if (!Number.isSafeInteger(input.count) || input.count < 0) {
      throw new Error(`SplatTiles: 原始字段输入 count 须为非负安全整数，实际 ${String(input.count)}`);
    }
    data = buildSplatData(input.count, input, {
      coordinateSystem: input.coordinateSystem ?? null,
      source: input.source ?? { format: 'ply' },
    });
  }

  const count = data.count;
  if (!Number.isSafeInteger(count) || count < 0 || count > 0xffffffff) {
    throw new Error(`SplatTiles: count 须为 [0, 2^32−1] 内的整数，实际 ${String(count)}`);
  }
  const degree = data.maxShDegree;
  if (!Number.isInteger(degree) || degree < 0 || degree > 4) {
    throw new Error(`SplatTiles: maxShDegree 须为 0..4 的整数，实际 ${String(degree)}`);
  }
  if (data.statics.length !== count * SPLAT_STATIC_FLOATS) {
    throw new Error(
      `SplatTiles: statics 长度 ${data.statics.length} 与 count=${count} 不符（应为 ${count * SPLAT_STATIC_FLOATS}）`,
    );
  }
  const shStride = SPLAT_SH_WORDS[degree];
  if (data.sh.length !== count * shStride) {
    throw new Error(
      `SplatTiles: sh 长度 ${data.sh.length} 与 count=${count}、阶 ${degree}（每高斯 ${shStride} 字）不符`,
    );
  }
  const center = data.center;
  if (center.length !== 3 || !Number.isFinite(center[0]) || !Number.isFinite(center[1]) || !Number.isFinite(center[2])) {
    throw new Error(`SplatTiles: data.center 须为 3 个有限数，实际 [${center.join(', ')}]`);
  }
  if (count === 0) return [];

  const statics = data.statics;
  const relX = (s: number): number => statics[s * SPLAT_STATIC_FLOATS];
  const relY = (s: number): number => statics[s * SPLAT_STATIC_FLOATS + 1];
  const relZ = (s: number): number => statics[s * SPLAT_STATIC_FLOATS + 2];

  // 第 1 趟：校验位置有限并统计绝对位置包围盒（f64：center + 相对量）。
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let s = 0; s < count; s++) {
    const ax = center[0] + relX(s);
    const ay = center[1] + relY(s);
    const az = center[2] + relZ(s);
    if (!Number.isFinite(ax) || !Number.isFinite(ay) || !Number.isFinite(az)) {
      throw new Error(`SplatTiles: 高斯 #${s} 的位置非有限（[${ax}, ${ay}, ${az}]）`);
    }
    if (ax < minX) minX = ax;
    if (ax > maxX) maxX = ax;
    if (ay < minY) minY = ay;
    if (ay > maxY) maxY = ay;
    if (az < minZ) minZ = az;
    if (az > maxZ) maxZ = az;
  }
  const extX = maxX - minX;
  const extY = maxY - minY;
  const extZ = maxZ - minZ;

  // 网格各轴格数：显式 gridSize 优先；否则按范围比例选近立方网格，格数 ≈ N / tileTarget。
  const targetCells = Math.max(1, Math.round(count / tileTarget));
  const dims: [number, number, number] = gridSize !== null
    ? [gridSize[0], gridSize[1], gridSize[2]]
    : chooseGridDims([extX, extY, extZ], targetCells);
  const nx = dims[0], ny = dims[1], nz = dims[2];
  const nCells = nx * ny * nz;

  const cellOf = (s: number): number => {
    const cx = extX > 0 ? Math.min(nx - 1, Math.floor(((center[0] + relX(s) - minX) / extX) * nx)) : 0;
    const cy = extY > 0 ? Math.min(ny - 1, Math.floor(((center[1] + relY(s) - minY) / extY) * ny)) : 0;
    const cz = extZ > 0 ? Math.min(nz - 1, Math.floor(((center[2] + relZ(s) - minZ) / extZ) * nz)) : 0;
    return (cz * ny + cy) * nx + cx;
  };

  // 第 2 趟：格计数（稠密 Int32Array；gridSize ≤ 64/轴 → 格数 ≤ 262,144）。
  const cellCounts = new Int32Array(nCells);
  const occupied: number[] = [];
  for (let s = 0; s < count; s++) {
    const ci = cellOf(s);
    if (cellCounts[ci] === 0) occupied.push(ci);
    cellCounts[ci]++;
  }

  const cells: CellRecord[] = occupied.map((cellIndex) => {
    const cx = cellIndex % nx;
    const cy = Math.floor(cellIndex / nx) % ny;
    const cz = Math.floor(cellIndex / (nx * ny));
    return {
      cellIndex,
      morton: mortonEncode(cx, cy, cz),
      x: cx,
      y: cy,
      z: cz,
      count: cellCounts[cellIndex],
    };
  });
  cells.sort((a, b) => a.morton - b.morton); // Morton 码在网格内唯一，无需次键

  // 贪心装箱：格按 Morton 升序累加，累计 ≥ tileTarget 即收块；尾部不足一块并入最后一块。
  const packed: PackedChunk[] = [];
  let open: CellRecord[] = [];
  let openCount = 0;
  const closeOpen = (): void => {
    if (open.length === 0) return;
    packed.push({
      cells: open,
      count: openCount,
      morton: open[0].morton,
      cell: [open[0].x, open[0].y, open[0].z],
    });
    open = [];
    openCount = 0;
  };
  for (const cell of cells) {
    open.push(cell);
    openCount += cell.count;
    if (openCount >= tileTarget) closeOpen();
  }
  if (open.length > 0) {
    if (packed.length === 0) {
      closeOpen();
    } else {
      // 尾部并入最后一块：保证「N ≥ tileTarget 时每块 ≥ tileTarget」。
      const last = packed[packed.length - 1];
      for (const cell of open) last.cells.push(cell);
      last.count += openCount;
      open = [];
      openCount = 0;
    }
  }

  const chunkCount = packed.length;
  const cellChunk = new Int32Array(nCells);
  cellChunk.fill(-1);
  for (let k = 0; k < chunkCount; k++) {
    for (const cell of packed[k].cells) cellChunk[cell.cellIndex] = k;
  }

  // 每块输出缓冲（按块分配，最终直接成为各块 SplatData 的数组）。
  const staticsChunks: Float32Array[] = [];
  const shChunks: Uint32Array[] = [];
  const idxChunks: Uint32Array[] = [];
  for (let k = 0; k < chunkCount; k++) {
    const c = packed[k].count;
    staticsChunks.push(new Float32Array(c * SPLAT_STATIC_FLOATS));
    shChunks.push(degree > 0 ? new Uint32Array(c * shStride) : new Uint32Array(0));
    idxChunks.push(new Uint32Array(c));
  }
  const writePos = new Int32Array(chunkCount); // 每块已写入个数（同时是 splatIndices 游标）
  const bMinX = new Float64Array(chunkCount).fill(Infinity);
  const bMinY = new Float64Array(chunkCount).fill(Infinity);
  const bMinZ = new Float64Array(chunkCount).fill(Infinity);
  const bMaxX = new Float64Array(chunkCount).fill(-Infinity);
  const bMaxY = new Float64Array(chunkCount).fill(-Infinity);
  const bMaxZ = new Float64Array(chunkCount).fill(-Infinity);
  const sumScale = new Float64Array(chunkCount);
  const sumOpacity = new Float64Array(chunkCount);
  const nScale = new Int32Array(chunkCount);
  const nOpacity = new Int32Array(chunkCount);

  // 第 3 趟：按原始索引升序把高斯写到所属块（块内索引升序、稳定），并统计块包围盒与均值。
  for (let s = 0; s < count; s++) {
    const k = cellChunk[cellOf(s)];
    const j = writePos[k]++;
    idxChunks[k][j] = s;
    const ax = center[0] + relX(s);
    const ay = center[1] + relY(s);
    const az = center[2] + relZ(s);
    if (ax < bMinX[k]) bMinX[k] = ax;
    if (ax > bMaxX[k]) bMaxX[k] = ax;
    if (ay < bMinY[k]) bMinY[k] = ay;
    if (ay > bMaxY[k]) bMaxY[k] = ay;
    if (az < bMinZ[k]) bMinZ[k] = az;
    if (az > bMaxZ[k]) bMaxZ[k] = az;
    const o = s * SPLAT_STATIC_FLOATS;
    const sx = statics[o + 4], sy = statics[o + 5], sz = statics[o + 6];
    if (Number.isFinite(sx) && Number.isFinite(sy) && Number.isFinite(sz)) {
      sumScale[k] += (sx + sy + sz) / 3;
      nScale[k]++;
    }
    const op = statics[o + 3];
    if (Number.isFinite(op)) {
      sumOpacity[k] += op;
      nOpacity[k]++;
    }
  }

  // 每块重定心：f64 包围盒中心 → 半径 → 相对块中心的 f32 位置 + 原样拷贝其余字段与 SH 切片。
  const chunks: SplatChunk[] = [];
  const sh = data.sh;
  for (let k = 0; k < chunkCount; k++) {
    const pk = packed[k];
    const c = pk.count;
    const cx = (bMinX[k] + bMaxX[k]) / 2;
    const cy = (bMinY[k] + bMaxY[k]) / 2;
    const cz = (bMinZ[k] + bMaxZ[k]) / 2;
    const dstStatics = staticsChunks[k];
    const dstSh = shChunks[k];
    const idx = idxChunks[k];
    let r2Max = 0;
    for (let j = 0; j < c; j++) {
      const s = idx[j];
      const so = s * SPLAT_STATIC_FLOATS;
      const doff = j * SPLAT_STATIC_FLOATS;
      const ax = center[0] + statics[so];
      const ay = center[1] + statics[so + 1];
      const az = center[2] + statics[so + 2];
      const rx = ax - cx;
      const ry = ay - cy;
      const rz = az - cz;
      dstStatics[doff] = rx;
      dstStatics[doff + 1] = ry;
      dstStatics[doff + 2] = rz;
      const r2 = rx * rx + ry * ry + rz * rz;
      if (r2 > r2Max) r2Max = r2;
      // 其余 13 个 f32 原样拷贝（不透明度、尺度、0、归一四元数、rgb、0）。
      for (let f = 3; f < SPLAT_STATIC_FLOATS; f++) dstStatics[doff + f] = statics[so + f];
      if (shStride > 0) {
        const srcBase = s * shStride;
        const dstBase = j * shStride;
        for (let w = 0; w < shStride; w++) dstSh[dstBase + w] = sh[srcBase + w];
      }
    }
    const radius = Math.sqrt(r2Max);
    const bounds: SplatBounds = {
      min: [bMinX[k], bMinY[k], bMinZ[k]],
      max: [bMaxX[k], bMaxY[k], bMaxZ[k]],
    };
    const chunkCenter: [number, number, number] = [cx, cy, cz];
    const chunkData: SplatData = {
      count: c,
      maxShDegree: degree,
      statics: dstStatics,
      sh: dstSh,
      center: chunkCenter,
      boundsRadius: radius,
      coordinateSystem: data.coordinateSystem,
      source: { ...data.source },
    };
    chunks.push({
      id: `${idPrefix}-${String(k).padStart(4, '0')}`,
      count: c,
      center: chunkCenter,
      radius,
      level: 0,
      chunkIndex: k,
      mortonCode: pk.morton,
      cell: pk.cell,
      bounds,
      splatIndices: idx,
      data: chunkData,
      avgScale: nScale[k] > 0 ? sumScale[k] / nScale[k] : 0,
      avgOpacity: nOpacity[k] > 0 ? sumOpacity[k] / nOpacity[k] : 0,
    });
  }
  return chunks;
}

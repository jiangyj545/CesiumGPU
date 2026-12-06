/**
 * H3 六边形层级索引 —— 与官方 H3 编号兼容的原创 TypeScript 实现（运行时零依赖）。
 *
 * 出处与许可证
 * - 算法依据 H3（h3js/h3，Uber Technologies, Inc.，Apache-2.0）公开的设计与规范常量：64 位索引布局、
 *   二十面体分面（FaceIJK）坐标、七孔径（aperture 7）逐级细分与奇数分辨率的 Class III 旋转、
 *   基础单元邻接/旋转表、五边形修正、跨面溢出修正等。本文件为独立实现，未拷贝 h3 的 C/JS 源文件。
 * - 文末「H3 公开规范常量」为公开常量表的转录（数值与 h3-js 4.5.0 / H3 core 4.5.0 一致）：
 *   来源 https://github.com/uber/h3 （h3lib/lib/baseCells.c、faceijk.c、h3Index.c、h3Api.c），Apache-2.0。
 *
 * 坐标与单位约定
 * - 经纬度单位为「度」；`latLngToCell(lat, lon, res)` 与官方 h3 v4 一致（纬度在前）。
 * - 内部球面向量 (x, y, z)：x 指向 (0°, 0°)，y 指向 (0°, 90°E)，z 指向北极，单位球。
 * - cell 为 15 位十六进制字符串（官方 h3-js 的输出形式；输入也接受带前导 0 的 16 位）。
 *   位布局（v4）：bit63 保留；bit59–62 模式（cell = 1）；bit56–58 保留；bit52–55 分辨率；
 *   bit45–51 基础单元；bit0–44 为 15 个 3 位数字（数字 1 在 bit42–44，数字 15 在 bit0–2），
 *   分辨率 res 之后的未用数字全为 7，中心数字为 0。
 *
 * 与官方 API 的差异（有意为之；2026-12-06 第二轮独立检查后补全）
 * - 非法入参一律抛 `RangeError`/`TypeError`（官方返回 null 或空数组）：分辨率越界、k 越界、非法 cell、
 *   经纬度越界（官方把 181° 卷绕、把纬度 91° 钳到极点）、`uncompactCells` 的分辨率低于集合内单元等。
 * - `polygonToCells` 是官方结果的**超集**：官方只取「中心在内 + Bresenham 判定的边穿越格」，本实现另含
 *   「任一顶点在多边形内 / 单元边与多边形边相交」的格（多边形越小、周长面积比越大，多出占比越高）；
 *   中心在多边形内的格与官方逐一相同。跨反子午线的多边形按「各顶点间最短经度步长」展开，官方对这类
 *   多边形（如 [[170,20],[-170,20],[-170,30],[170,30]] @res5 的 8109 格）的结果 ⊆ 本实现；官方对某些
 *   绕序 / 很宽的跨线多边形返回空集，本实现仍给出结果（展开后面积为 0 的退化环除外，同样返回空集）。
 * - `polygonToCells` 没有尺寸上限（小多边形单 k 盘、大多边形由粗到细枚举，见函数注释）；只有保护性上限：
 *   按包围盒面积估计的格数超过 5000 万时抛 `RangeError`。`2°×2°@[110,112]×[30,32]@res9`（官方 450,550 格）
 *   约 3–5 s（约 46 万候选）。
 * - `compactCells`：保留输入顺序与重复项、单个「祖先 + 后代」原样返回、「父单元 + 全部子单元」抛错——
 *   这三条与官方一致；**混合分辨率**输入上官方在「粗分辨率在前」等情形行为不稳定（可能把更粗的
 *   祖先并入输出），本实现只在同一分辨率内做兄弟合并，不保证与官方逐位一致。
 * - `gridDistance`（同分辨率）：逐环扩张数出的真实距离；距离 > `GRID_DISTANCE_MAX_STEPS`（512；逐环路径上
 *   有五边形时 `GRID_DISTANCE_PENTAGON_MAX_STEPS` = 128）时抛 `RangeError`。官方用坐标公式，离得远或在
 *   五边形两侧时会报「算不出距离」，本实现在上限内总能给出。
 * - 子单元位置：`cellToChildPos(cell, parentRes)` / `childPosToCell(childPos, parent, childRes)` 与官方同名、
 *   同语义（序号是参考分辨率 parentRes 的祖先的全部子单元里的七进制序号，五边形祖先只有 6 个子单元）；
 *   `childPosToCell` 也接受 `(parent, childRes, childPos)` 的参数顺序。越界一律抛 `RangeError`（官方抛
 *   H3Error）。
 * - 有向边（官方 v4 命名）：`cellsToDirectedEdge` / `getDirectedEdgeOrigin` / `getDirectedEdgeDestination` /
 *   `isValidDirectedEdge` / `directedEdgeToCells` / `originToDirectedEdges` / `directedEdgeToBoundary` /
 *   `reverseDirectedEdge`。索引 = 起点单元 + 模式 2（bit 60，替换单元的模式位）+ 方向 1..6（bit 56–58，从
 *   起点看去的数字方向：1 = K … 6 = IJ）；五边形没有 K 向边。
 * - 未实现 `gridDiskDistances`、`gridPathCells`、`cellToLocalIj`/`localIjToCell`、顶点 API、
 *   `polygonToCellsExperimental`、`cellsToMultiPolygon`（见交接文档「遗留」）。
 */

// ── 类型 ─────────────────────────────────────────────────────────────────────
/** 经纬度（度）。 */
export interface H3LatLng {
  lat: number;
  lon: number;
}
/** 经纬度边界顶点对 `[lat, lon]`（度），与官方 `cellToBoundary` 的元素形式一致。 */
export type H3LatLonPair = [lat: number, lon: number];
/** 点聚合输入点：经纬度为源头（度），`value` 为可选权重（缺省 1）。 */
export interface H3Point {
  lon: number;
  lat: number;
  value?: number;
}
/** 聚合结果行（按 cell 升序）。 */
export interface H3Aggregate {
  cell: string;
  count: number;
  sum: number;
  mean: number;
  max: number;
}
/** 多边形：外环 + 可选内环（洞）。环为 `[lon, lat][]`（GeoJSON 顺序），首尾点可不闭合。 */
export interface H3Polygon {
  outer: Array<[number, number]>;
  holes?: Array<Array<[number, number]>>;
}
/** GeoJSON Polygon / MultiPolygon 坐标（经度在前）。 */
export type H3GeoJsonPolygon = number[][][] | number[][][][];
/** 经纬度（度）→ 齐次/三维坐标的回调（例如引擎的 `ecefFromLonLatHeight` 包装）。 */
export type LonLatToXyz = (lon: number, lat: number, out: number[]) => void;
/** 合并去重后的线段列表：`positions` 为每段 6 个数（xyz xyz），`count` 为段数。 */
export interface H3LineSegments {
  positions: Float64Array;
  count: number;
}

// ── 常量 ─────────────────────────────────────────────────────────────────────
const EARTH_RADIUS_KM = 6371.007180918;
const TWO_PI = 6.283185307179586;
const SQRT3_2 = 0.8660254037844386;
const SQRT7 = 2.6457513110645907;
const PHI_SQUARED = 2.618033988749896;
const CLASS_III_ROTATION = 0.3334731722518321;
const INVALID_BASE_CELL = 127;
const NUM_BASE_CELLS = 122;
const ALL_DIGITS_SEVEN = 0x1fffffffffffn; // 45 位全 1（15 个数字均为 7）
const HEX_RE = /^(?:0x)?([0-9a-fA-F]{15,16})$/;

/** 12 个五边形基础单元编号（公开常量）。 */
const PENTAGON_BASE_CELLS: ReadonlySet<number> = new Set([4, 14, 24, 38, 49, 58, 63, 72, 83, 97, 107, 117]);
/** 方向 1..6 对应的 ijk 单位向量（K、J、JK、I、IK、IJ）。 */
const DIGIT_OFFSET: ReadonlyArray<readonly [number, number, number]> = [
  [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0],
];
/** 数字逆时针旋转 60° 的映射：1→5, 2→3, 3→1, 4→6, 5→4, 6→2。 */
const DIGIT_ROTATE_CCW: ReadonlyArray<number> = [0, 5, 3, 1, 6, 4, 2, 7];
/** 数字顺时针旋转 60° 的映射：1→3, 2→6, 3→2, 4→5, 5→1, 6→4。 */
const DIGIT_ROTATE_CW: ReadonlyArray<number> = [0, 3, 6, 2, 5, 1, 4, 7];
/** 六边形顶点偏移（相对单元中心，单位为该分辨率格距）：[Class III][Class II]。 */
const HEX_VERTEX_OFFSETS: ReadonlyArray<ReadonlyArray<readonly [number, number, number]>> = [
  // Class III（奇数分辨率，孔径 3 尺度）
  [[5, 4, 0], [1, 5, 0], [0, 5, 4], [0, 1, 5], [4, 0, 5], [5, 0, 1]],
  // Class II（偶数分辨率）
  [[2, 1, 0], [1, 2, 0], [0, 2, 1], [0, 1, 2], [1, 0, 2], [2, 0, 1]],
];
/** 五边形顶点偏移：[Class III][Class II]。 */
const PENTAGON_VERTEX_OFFSETS: ReadonlyArray<ReadonlyArray<readonly [number, number, number]>> = [
  [[5, 4, 0], [1, 5, 0], [0, 5, 4], [0, 1, 5], [4, 0, 5]],
  [[2, 1, 0], [1, 2, 0], [0, 2, 1], [0, 1, 2], [1, 0, 2]],
];
/** 环游（spiral ring）各边的推进方向。 */
const RING_DIRECTIONS: ReadonlyArray<number> = [2, 3, 1, 5, 4, 6];
const EPSILON_POINT = 1.1920928955078125e-7;

// ── ijk 坐标小工具（Int32Array(3)，i+j+k 归一化后最小分量为 0） ─────────────
type IJK = Int32Array;

/** 把 (i, j, k) 化为「无负分量且最小分量为 0」的规范形式（等价于加减 (1,1,1) 与跨轴旋转）。 */
function fixNeg(i: number, j: number, k: number, out: IJK): IJK {
  if (i < 0) {
    j -= i;
    k -= i;
    i = 0;
  }
  if (j < 0) {
    const t = i - j;
    i = t;
    k = k - j;
    j = 0;
  }
  if (k < 0) {
    i -= k;
    j -= k;
    k = 0;
  }
  const m = Math.min(i, j, k);
  if (m > 0) {
    i -= m;
    j -= m;
    k -= m;
  }
  out[0] = i;
  out[1] = j;
  out[2] = k;
  return out;
}

/** C 语义的 round（半值远离零）；本文件内被 round 的量不会恰好落在 .5，故与 Math.round 等价。 */
function roundHalfAway(x: number): number {
  return x < 0 ? -Math.round(-x) : Math.round(x);
}

function isBaseCellPentagon(baseCell: number): boolean {
  return PENTAGON_BASE_CELLS.has(baseCell);
}

// ── 索引位运算（bigint，64 位无符号语义） ────────────────────────────────────
function parseCell(cell: string): bigint {
  if (typeof cell !== 'string') throw new TypeError('H3: cell 必须是十六进制字符串');
  const m = HEX_RE.exec(cell);
  if (!m) throw new RangeError(`H3: 无效的 cell 字符串「${cell}」`);
  return BigInt('0x' + m[1]);
}
function requireValidCell(cell: string): bigint {
  const v = parseCell(cell);
  if (!isValidIndex(v)) throw new RangeError(`H3: 非法的 H3 索引「${cell}」`);
  return v;
}
function formatCell(v: bigint): string {
  return v.toString(16);
}
function resOf(v: bigint): number {
  return Number((v >> 52n) & 15n);
}
function baseCellOf(v: bigint): number {
  return Number((v >> 45n) & 127n);
}
function digitOf(v: bigint, digit: number): number {
  return Number((v >> BigInt(3 * (15 - digit))) & 7n);
}
function setDigit(v: bigint, digit: number, value: number): bigint {
  const shift = BigInt(3 * (15 - digit));
  return (v & ~(7n << shift)) | (BigInt(value) << shift);
}
function withBaseCell(v: bigint, baseCell: number): bigint {
  return (v & ~(127n << 45n)) | (BigInt(baseCell) << 45n);
}
function withResolution(v: bigint, res: number): bigint {
  return (v & ~(15n << 52n)) | (BigInt(res) << 52n);
}
/** 第一个非零数字（全部为 0 时返回 0；遇到 7 返回 7）。 */
function leadingDigit(v: bigint, res: number): number {
  if (res === 0) return 0;
  for (let d = 1; d <= res; d++) {
    const x = digitOf(v, d);
    if (x !== 0) return x;
  }
  return 0;
}
/** 把分辨率 1..res 的数字整体旋转若干次 60°。 */
function rotateDigits(v: bigint, res: number, map: ReadonlyArray<number>, times: number): bigint {
  for (let t = 0; t < times; t++) {
    for (let d = res; d >= 1; d--) {
      const x = digitOf(v, d);
      if (x >= 1 && x <= 6) v = setDigit(v, d, map[x]);
    }
  }
  return v;
}
/**
 * 基础单元朝向修正用的逆时针旋转：若旋转后首个非零数字为 K 向（1），再转一次
 * （官方对所有基础单元都这样做；对五边形是必须的，因为其 K 向不存在）。
 */
function rotateDigitsSkippingK(v: bigint, res: number, times: number): bigint {
  for (let t = 0; t < times; t++) {
    v = rotateDigits(v, res, DIGIT_ROTATE_CCW, 1);
    if (leadingDigit(v, res) === 1) v = rotateDigits(v, res, DIGIT_ROTATE_CCW, 1);
  }
  return v;
}
/** 基础单元的「家面」是否为五边形的顺时针偏移面（公开表 baseCellData 的第 5/6 列）。 */
function isPentagonClockwiseFace(baseCell: number, face: number): boolean {
  const o = baseCell * 7;
  return BASE_CELL_DATA[o + 5] === face || BASE_CELL_DATA[o + 6] === face;
}

function isValidIndex(v: bigint): boolean {
  if (((v >> 56n) & 0xffn) !== 0x08n) return false; // 模式 = 1，bit56–63 其余为 0
  const res = resOf(v);
  const baseCell = baseCellOf(v);
  if (baseCell >= NUM_BASE_CELLS) return false;
  for (let d = 1; d <= 15; d++) {
    const x = digitOf(v, d);
    if (d <= res ? x === 7 : x !== 7) return false;
  }
  if (isBaseCellPentagon(baseCell) && leadingDigit(v, res) === 1) return false;
  return true;
}

// ── 校验 ─────────────────────────────────────────────────────────────────────
/** 是否为合法的 H3 cell 索引（模式、基础单元、未用数字为 7、无前导 7、五边形无 K 向数字）。 */
export function isValidCell(cell: string): boolean {
  if (typeof cell !== 'string' || !HEX_RE.test(cell)) return false;
  return isValidIndex(BigInt('0x' + (HEX_RE.exec(cell) as RegExpExecArray)[1]));
}
/** 分辨率是否为 Class III（奇数，子单元相对父单元旋转 60°）。 */
export function isResClassIII(res: number): boolean {
  if (!Number.isInteger(res) || res < 0 || res > 15) throw new RangeError(`H3: 分辨率越界 ${res}`);
  return res % 2 === 1;
}
function requireRes(res: number): void {
  if (!Number.isInteger(res) || res < 0 || res > 15) throw new RangeError(`H3: 分辨率越界 ${res}`);
}
function requireLatLon(lat: number, lon: number): void {
  if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) {
    throw new RangeError(`H3: 经纬度越界 (${lat}, ${lon})`);
  }
}

// ── 基础访问器 ───────────────────────────────────────────────────────────────
export function getResolution(cell: string): number {
  return resOf(requireValidCell(cell));
}
export function getBaseCellNumber(cell: string): number {
  return baseCellOf(requireValidCell(cell));
}
/** 是否为五边形单元（五边形基础单元且 res 以内的数字全为 0）。 */
export function isPentagon(cell: string): boolean {
  const v = requireValidCell(cell);
  return isBaseCellPentagon(baseCellOf(v)) && leadingDigit(v, resOf(v)) === 0;
}

// ── 球面 → FaceIJK ───────────────────────────────────────────────────────────
const DEG = Math.PI / 180;
const RAD = 180 / Math.PI;

function posAngle(a: number): number {
  const b = a < 0 ? a + TWO_PI : a;
  return a >= TWO_PI ? b - TWO_PI : b;
}

/** 把面的局部平面坐标 (x, y) 取整为 ijk（第一象限取整 + 按 x/y 符号镜像 + 规范化）。 */
function hex2dToIjk(x: number, y: number, out: IJK): IJK {
  const h1 = Math.abs(y) * 1.1547005383792515;
  const i1 = Math.abs(x) + h1 * 0.5;
  const a1 = Math.trunc(i1);
  const a2 = Math.trunc(h1);
  const b1 = i1 - a1;
  const b2 = h1 - a2;
  let i: number;
  let j: number;
  if (b1 < 0.5) {
    if (b1 < 0.3333333333333333) {
      i = a1;
      j = b2 < (b1 + 1) * 0.5 ? a2 : a2 + 1;
    } else {
      const e = 1 - b1;
      j = b2 >= e ? a2 + 1 : a2;
      i = e <= b2 && b2 < 2 * b1 ? a1 + 1 : a1;
    }
  } else if (b1 >= 0.6666666666666666) {
    i = a1 + 1;
    j = b2 < b1 * 0.5 ? a2 : a2 + 1;
  } else if (b2 < 1 - b1) {
    j = a2;
    i = 2 * b1 - 1 < b2 ? a1 : a1 + 1;
  } else {
    j = a2 + 1;
    i = a1 + 1;
  }
  if (x < 0) i = j - i;
  if (y < 0) {
    i -= Math.trunc((2 * j + 1) / 2);
    j = -j;
  }
  return fixNeg(i, j, 0, out);
}

/**
 * 单位球面向量 → 指定分辨率的 FaceIJK（面号 + 该面心射/方位等距平面上的 ijk）。
 * out: Int32Array(4) = [face, i, j, k]
 */
function geoToFaceIjk(x: number, y: number, z: number, res: number, out: Int32Array): void {
  // 1. 最近的面心（等价于最大点积；平局取面号小者）
  let face = 0;
  let best = 5;
  for (let f = 0; f < 20; f++) {
    const c = FACE_CENTERS[f];
    const dx = c[0] - x;
    const dy = c[1] - y;
    const dz = c[2] - z;
    const d = dx * dx + dy * dy + dz * dz;
    if (d < best) {
      face = f;
      best = d;
    }
  }
  out[0] = face;
  const theta = Math.acos(1 - best * 0.5); // 点到面心的球心角
  if (theta < 1e-16) {
    out[1] = 0;
    out[2] = 0;
    out[3] = 0;
    return;
  }
  // 2. 以面心为极点的方位角：az = atan2(东分量, 北分量)（自真北顺时针），减去面 i 轴方位
  const c = FACE_CENTERS[face];
  // 面心处指北的切向量：n − (n·c)c，n = (0,0,1)
  let nx = -c[2] * c[0];
  let ny = -c[2] * c[1];
  let nz = 1 - c[2] * c[2];
  let s = 1 / Math.sqrt(nz * nz + (nx * nx + ny * ny));
  nx *= s;
  ny *= s;
  nz *= s;
  // 点在面心切平面上的投影（归一化）
  const d = -(x * c[0] + y * c[1] + z * c[2]);
  const tx = x + c[0] * d;
  const ty = y + c[1] * d;
  const tz = z + c[2] * d;
  s = 1 / Math.sqrt(tz * tz + (tx * tx + ty * ty));
  const vx = tx * s;
  const vy = ty * s;
  const vz = tz * s;
  const east = vz * (c[1] * nx - c[0] * ny) + (vx * (c[2] * ny - c[1] * nz) + vy * (c[0] * nz - c[2] * nx));
  const north = nz * vz + nx * vx + ny * vy;
  let az = posAngle(FACE_AXIS_AZIMUTH[face] - posAngle(Math.atan2(east, north)));
  if (res % 2 === 1) az = posAngle(az - CLASS_III_ROTATION);
  // 3. 心射尺度：r = tan(θ)·φ²·7^(res/2)，逐次乘 √7 以保持与官方逐位一致
  let r = Math.tan(theta) * PHI_SQUARED;
  for (let a = 0; a < res; a++) r *= SQRT7;
  hex2dToIjk(Math.cos(az) * r, Math.sin(az) * r, out.subarray(1) as IJK);
}

// ── FaceIJK → 索引（逐级提取数字 + 基础单元查表 + 五边形数字修正） ──────────
const scratch: IJK = new Int32Array(3);
const scratchB: IJK = new Int32Array(3);

/** FaceIJK（分辨率 res）→ 64 位索引。坐标绝对值超过查表范围时抛错（不应发生）。 */
function faceIjkToIndex(face: number, i: number, j: number, k: number, res: number): bigint {
  let digits = ALL_DIGITS_SEVEN;
  for (let level = res; level > 0; level--) {
    const a = i - k;
    const e = j - k;
    let ni: number;
    let nj: number;
    if (level % 2 === 0) {
      ni = roundHalfAway(((2 * a + e) / 7));
      nj = roundHalfAway((3 * e - a) / 7);
    } else {
      ni = roundHalfAway((3 * a - e) / 7);
      nj = roundHalfAway((2 * e + a) / 7);
    }
    fixNeg(ni, nj, 0, scratch);
    ni = scratch[0];
    nj = scratch[1];
    const nk = scratch[2];
    // 父单元中心在子单元坐标系中的位置
    let p: number;
    let q: number;
    let r: number;
    if (level % 2 === 0) {
      p = nk + 3 * ni;
      q = 3 * nj + ni;
      r = 3 * nk + nj;
    } else {
      p = 3 * ni + nj;
      q = 3 * nj + nk;
      r = 3 * nk + ni;
    }
    fixNeg(p, q, r, scratchB);
    fixNeg(i - scratchB[0], j - scratchB[1], k - scratchB[2], scratchB);
    const ri = scratchB[0];
    const rj = scratchB[1];
    const rk = scratchB[2];
    // 残差 (i, j, k) → 数字：0=(0,0,0)，1=(0,0,1)，2=(0,1,0)，3=(0,1,1)，4=(1,0,0)，5=(1,0,1)，6=(1,1,0)
    let digit = 7;
    if (ri === 0) {
      if (rj === 0) digit = rk === 0 ? 0 : rk === 1 ? 1 : 7;
      else if (rj === 1) digit = rk === 0 ? 2 : rk === 1 ? 3 : 7;
    } else if (ri === 1) {
      if (rj === 0) digit = rk === 0 ? 4 : rk === 1 ? 5 : 7;
      else if (rj === 1) digit = rk === 0 ? 6 : 7;
    }
    const shift = BigInt(3 * (15 - level));
    digits = (digits & ~(7n << shift)) | (BigInt(digit) << shift);
    i = ni;
    j = nj;
    k = nk;
  }
  // 基础单元查表：按官方的线性内存布局读取（下标 29 + face·27 + i·9 + j·3 + k）。
  // 二十面体顶点（五边形）附近 res-0 坐标会出现 ±2，落到相邻面的槽或表后的溢出槽里（官方同样如此）。
  const slot = 29 + face * 27 + i * 9 + j * 3 + k;
  const baseCell = FACE_IJK_TO_BASE_CELL[slot];
  const rotation = FACE_IJK_TO_BC_ROT[slot];
  if (baseCell === undefined || baseCell < 0 || baseCell >= NUM_BASE_CELLS) {
    throw new RangeError('H3: FaceIJK 超出基础单元查找表范围');
  }
  let v = (1n << 59n) | (BigInt(res) << 52n) | (BigInt(baseCell) << 45n) | digits;
  if (!isBaseCellPentagon(baseCell)) {
    if (rotation > 0) v = rotateDigits(v, res, DIGIT_ROTATE_CCW, rotation);
  } else {
    // 五边形基础单元：第一个非零数字为 K 向（1）时整体旋转一次（方向取决于该面是否为顺时针偏移面）
    const first = leadingDigit(v, res);
    if (first === 1) v = rotateDigits(v, res, isPentagonClockwiseFace(baseCell, face) ? DIGIT_ROTATE_CW : DIGIT_ROTATE_CCW, 1);
    if (rotation > 0) v = rotateDigitsSkippingK(v, res, rotation);
  }
  return v;
}

/** 经纬度（度）→ 单位球向量。 */
function latLonToVec3(lat: number, lon: number, out: Float64Array): void {
  const phi = lat * DEG;
  const lam = lon * DEG;
  out[0] = Math.cos(phi) * Math.cos(lam);
  out[1] = Math.cos(phi) * Math.sin(lam);
  out[2] = Math.sin(phi);
}

const vecScratch = new Float64Array(3);
const fijkScratch = new Int32Array(4);

// ── 索引 → FaceIJK（含五边形数字反旋转、沿数字上采样、Class III 旋转、跨面溢出修正） ──
/**
 * 跨面溢出修正：若 i+j+k 超过该分辨率的面容量，则把坐标平移/旋转到相邻面。
 * 返回 0 = 未修正；pentagonMode 下返回 1 表示恰好到达面角；否则 2 = 已修正。
 */
function adjustFaceOverflow(f: Int32Array, res: number, flag: boolean, pentagonMode: boolean): number {
  const limit = MAX_COORD_SUM[res] * (pentagonMode ? 3 : 1);
  let i = f[1];
  let j = f[2];
  let k = f[3];
  const total = i + j + k;
  if (pentagonMode && total === limit) return 1;
  if (total <= limit) return 0;
  let entry: number;
  if (k > 0) {
    if (j > 0) {
      entry = 15;
    } else {
      entry = 10;
      if (flag) {
        // 五边形首数字为 I 向时的特殊平移：对 (i+j−limit, j+k, k+i−limit) 规范化，再把 limit 加回首分量
        fixNeg(i + j - limit, j + k, k + i - limit, scratch);
        i = scratch[0] + limit;
        j = scratch[1];
        k = scratch[2];
      }
    }
  } else {
    entry = 5;
  }
  const base = f[0] * 20 + entry;
  const scale = SCALE_BY_RES[res] * (pentagonMode ? 3 : 1);
  for (let r = 0; r < FACE_NEIGHBOR_TABLE[base + 4]; r++) {
    fixNeg(i + k, i + j, j + k, scratch);
    i = scratch[0];
    j = scratch[1];
    k = scratch[2];
  }
  fixNeg(FACE_NEIGHBOR_TABLE[base + 1] * scale + i, FACE_NEIGHBOR_TABLE[base + 2] * scale + j, FACE_NEIGHBOR_TABLE[base + 3] * scale + k, scratch);
  f[0] = FACE_NEIGHBOR_TABLE[base];
  f[1] = scratch[0];
  f[2] = scratch[1];
  f[3] = scratch[2];
  return pentagonMode ? (f[1] + f[2] + f[3] === limit ? 1 : 2) : 2;
}

/** 64 位索引 → FaceIJK（out = [face, i, j, k]，坐标尺度与该分辨率一致）。 */
function indexToFaceIjk(v: bigint, out: Int32Array): void {
  const baseCell = baseCellOf(v);
  const res = resOf(v);
  if (baseCell >= NUM_BASE_CELLS) throw new RangeError('H3: 基础单元号越界');
  let w = v;
  if (isBaseCellPentagon(baseCell) && res > 0) {
    // 第一个非零数字为 5 时，把数字整体反向旋转一次（抵消建索引时的五边形修正）
    let rotate = false;
    for (let d = 1; d <= res; d++) {
      const x = digitOf(w, d);
      if (x === 5) {
        rotate = true;
        break;
      }
      if (x !== 0) break;
    }
    if (rotate) w = rotateDigits(w, res, DIGIT_ROTATE_CW, 1);
  }
  const o = baseCell * 7;
  out[0] = BASE_CELL_DATA[o];
  let i = BASE_CELL_DATA[o + 1];
  let j = BASE_CELL_DATA[o + 2];
  let k = BASE_CELL_DATA[o + 3];
  if (!isBaseCellPentagon(baseCell) && res === 0) {
    out[1] = i;
    out[2] = j;
    out[3] = k;
    return;
  }
  // 沿数字逐级上采样（×7，奇数级带旋转），再加数字对应的偏移
  for (let l = 1; l <= res; l++) {
    if (l % 2 === 0) fixNeg(3 * i + k, 3 * j + i, 3 * k + j, scratch);
    else fixNeg(3 * i + j, 3 * j + k, 3 * k + i, scratch);
    i = scratch[0];
    j = scratch[1];
    k = scratch[2];
    const dig = digitOf(w, l);
    if (dig >= 1 && dig <= 6) {
      const u = DIGIT_OFFSET[dig];
      fixNeg(i + u[0], j + u[1], k + u[2], scratch);
      i = scratch[0];
      j = scratch[1];
      k = scratch[2];
    }
  }
  out[1] = i;
  out[2] = j;
  out[3] = k;
  // Class III 单元：坐标按孔径 3 旋转，溢出判断用 res+1 的容量
  let effRes = res;
  const bi = i;
  const bj = j;
  const bk = k;
  if (res % 2 === 1) {
    fixNeg(3 * i + k, 3 * j + i, 3 * k + j, scratch);
    out[1] = scratch[0];
    out[2] = scratch[1];
    out[3] = scratch[2];
    effRes = res + 1;
  }
  // 五边形：第一个非零数字为 I 向（4）时溢出修正要额外平移
  let pentFlag = false;
  if (isBaseCellPentagon(baseCell)) {
    for (let d = 1; d <= res; d++) {
      const x = digitOf(w, d);
      if (x !== 0) {
        pentFlag = x === 4;
        break;
      }
    }
  }
  const rc = adjustFaceOverflow(out, effRes, pentFlag, false);
  if (rc === 0) {
    if (effRes !== res) {
      out[1] = bi;
      out[2] = bj;
      out[3] = bk;
    }
  } else {
    if (isBaseCellPentagon(baseCell)) {
      // 五边形附近可能连续跨越多个面：持续修正直到落在面容量之内（上限 8 次防御）
      for (let guard = 0; adjustFaceOverflow(out, effRes, false, false) !== 0; guard++) {
        if (guard >= 8) throw new Error('H3: 跨面溢出修正未收敛');
      }
    }
    if (effRes !== res) {
      // 撤销 Class III 旋转
      const a = out[1] - out[3];
      const e = out[2] - out[3];
      fixNeg(roundHalfAway((2 * a + e) / 7), roundHalfAway((3 * e - a) / 7), 0, out.subarray(1) as IJK);
    }
  }
}

// ── FaceIJK → 球面 ───────────────────────────────────────────────────────────
/**
 * 面局部平面坐标 (x, y) → 单位球向量。
 * flags = 0 为单元中心；flags = 1 为顶点（Class II 取 1/3、Class III 取 1/(3√7) 的心射尺度）。
 */
function hex2dToGeo(x: number, y: number, face: number, res: number, flags: number, out: Float64Array): void {
  let r = Math.sqrt(x * x + y * y);
  if (r < 1e-16) {
    const c = FACE_CENTERS[face];
    out[0] = c[0];
    out[1] = c[1];
    out[2] = c[2];
    return;
  }
  let az = Math.atan2(y, x);
  for (let a = 0; a < res; a++) r *= 0.37796447300922725;
  const third = r / 3;
  if (flags === 0) {
    r = Math.atan(r * 0.381966011250105);
    if (res % 2 === 1) az = posAngle(az + CLASS_III_ROTATION);
  } else {
    r = Math.atan((res % 2 === 0 ? third : third * 0.37796447300922725) * 0.381966011250105);
  }
  az = posAngle(FACE_AXIS_AZIMUTH[face] - az);
  const c = FACE_CENTERS[face];
  // 面心处的指北切向量与东切向量
  let nx = -c[2] * c[0];
  let ny = -c[2] * c[1];
  let nz = 1 - c[2] * c[2];
  const s = 1 / Math.sqrt(nz * nz + (nx * nx + ny * ny));
  nx *= s;
  ny *= s;
  nz *= s;
  const ex = ny * c[2] - nz * c[1];
  const ey = nz * c[0] - nx * c[2];
  const ez = nx * c[1] - ny * c[0];
  const cr = Math.cos(r);
  const sr = Math.sin(r);
  const ca = Math.cos(az);
  const sa = Math.sin(az);
  const vx = cr * c[0] + sr * (ca * nx + sa * ex);
  const vy = cr * c[1] + sr * (ca * ny + sa * ey);
  const vz = cr * c[2] + sr * (ca * nz + sa * ez);
  const n = 1 / Math.sqrt(vx * vx + (vy * vy + vz * vz));
  out[0] = vx * n;
  out[1] = vy * n;
  out[2] = vz * n;
}

/** FaceIJK 的中心（分辨率 res）→ 经纬度（度）。 */
function faceIjkToLatLng(f: Int32Array, res: number, out: Float64Array): void {
  const j = f[2] - f[3];
  hex2dToGeo(f[1] - f[3] - j * 0.5, j * SQRT3_2, f[0], res, 0, geoOut);
  out[0] = Math.asin(geoOut[2]) * RAD;
  out[1] = Math.atan2(geoOut[1], geoOut[0]) * RAD;
}

// ── 公开 API：点 ↔ 单元 ─────────────────────────────────────────────────────
/** 经纬度（度）→ 指定分辨率的 cell。 */
export function latLngToCell(lat: number, lon: number, res: number): string {
  requireRes(res);
  requireLatLon(lat, lon);
  latLonToVec3(lat, lon, vecScratch);
  geoToFaceIjk(vecScratch[0], vecScratch[1], vecScratch[2], res, fijkScratch);
  return formatCell(faceIjkToIndex(fijkScratch[0], fijkScratch[1], fijkScratch[2], fijkScratch[3], res));
}
/** cell 中心 → 经纬度（度）。 */
export function cellToLatLng(cell: string): H3LatLng {
  const v = requireValidCell(cell);
  indexToFaceIjk(v, fijkScratch);
  faceIjkToLatLng(fijkScratch, resOf(v), vecScratch);
  return { lat: vecScratch[0], lon: vecScratch[1] };
}

// ── 层级 ─────────────────────────────────────────────────────────────────────
function cellToParentBig(v: bigint, parentRes: number): bigint {
  const res = resOf(v);
  if (!Number.isInteger(parentRes) || parentRes < 0 || parentRes > res) throw new RangeError(`H3: 父分辨率越界 ${parentRes}`);
  let w = withResolution(v, parentRes);
  for (let d = parentRes + 1; d <= res; d++) w = setDigit(w, d, 7);
  return w;
}
/** 子单元数量：六边形 7^n，五边形 (5·7^n + 1)/6。 */
function childrenCount(pentagon: boolean, depth: number): number {
  return pentagon ? (5 * Math.pow(7, depth) + 1) / 6 : Math.pow(7, depth);
}
function childrenBig(v: bigint, childRes: number): bigint[] {
  const res = resOf(v);
  if (!Number.isInteger(childRes) || childRes > 15 || childRes <= res) throw new RangeError(`H3: 子分辨率越界 ${childRes}`);
  // 只有本身是五边形（基础单元为五边形且数字全 0）的单元才缺少 K 向子单元
  const pentagon = isBaseCellPentagon(baseCellOf(v)) && leadingDigit(v, res) === 0;
  const depth = childRes - res;
  const total = childrenCount(pentagon, depth);
  const out = new Array<bigint>(total);
  let w = withResolution(v, childRes);
  for (let d = res + 1; d <= 15; d++) w = setDigit(w, d, d <= childRes ? 0 : 7);
  // 按数字字典序枚举：每层数字 0..6；若本单元是五边形且到此为止全是 0，则跳过 K 向数字 1
  const digits = new Uint8Array(depth + 1);
  let n = 0;
  out[n++] = w;
  while (n < total) {
    // 进位
    let level = depth;
    while (level >= 1 && digits[level] === 6) {
      w = setDigit(w, res + level, 0);
      digits[level] = 0;
      level--;
    }
    if (level === 0) break;
    let next = digits[level] + 1;
    if (pentagon && next === 1) {
      let allZero = true;
      for (let q = 1; q < level; q++) if (digits[q] !== 0) { allZero = false; break; }
      if (allZero) next = 2;
    }
    digits[level] = next;
    w = setDigit(w, res + level, next);
    out[n++] = w;
  }
  return out;
}
/** 父单元（分辨率 parentRes，须不高于本单元分辨率）。 */
export function cellToParent(cell: string, parentRes: number): string {
  return formatCell(cellToParentBig(requireValidCell(cell), parentRes));
}
/** 全部子单元（分辨率 childRes，须高于本单元分辨率），按索引升序。 */
export function cellToChildren(cell: string, childRes: number): string[] {
  return childrenBig(requireValidCell(cell), childRes).map(formatCell);
}
/** 位于父单元中心的子单元。 */
export function cellToCenterChild(cell: string, childRes: number): string {
  const v = requireValidCell(cell);
  const res = resOf(v);
  if (!Number.isInteger(childRes) || childRes > 15 || childRes <= res) throw new RangeError(`H3: 子分辨率越界 ${childRes}`);
  let w = withResolution(v, childRes);
  for (let d = 1; d <= 15; d++) w = setDigit(w, d, d <= res ? digitOf(v, d) : d <= childRes ? 0 : 7);
  return formatCell(w);
}

// ── 子单元位置（官方 cellToChildPos / childPosToCell） ───────────────────────
/**
 * 单元在「分辨率 parentRes 的祖先的全部子单元」这个有序列表里的序号（七进制；与官方一致）。
 * parentRes 须不高于本单元分辨率（相等时返回 0）。五边形祖先只有 6 个子单元：沿「中心链」
 * （数字全为 0 的那一支，仍是五边形）的后代数是 (5·7^k + 1)/6 而不是 7^k，所以中心子单元之后的
 * 各支序号整体前移 (7^k − 1)/6。res 15 的序号最大 7^15 − 1 ≈ 4.7e12，在安全整数范围内。
 */
export function cellToChildPos(cell: string, parentRes: number): number {
  const v = requireValidCell(cell);
  const res = resOf(v);
  if (!Number.isInteger(parentRes) || parentRes < 0 || parentRes > 15) throw new RangeError(`H3: 参考父分辨率越界 ${parentRes}`);
  if (parentRes > res) throw new RangeError(`H3: cellToChildPos 的参考分辨率 ${parentRes} 高于单元分辨率 ${res}`);
  // 位置 parentRes 的祖先是否为五边形（五边形基础单元且到此为止数字全为 0）
  let pentagonParent = isBaseCellPentagon(baseCellOf(v)) && leadingDigit(v, parentRes) === 0;
  let pos = 0;
  for (let i = parentRes + 1; i <= res; i++) {
    const d = digitOf(v, i);
    const m = Math.pow(7, res - i);
    if (pentagonParent) {
      // 位置 i−1 的父单元是五边形：数字 0（中心子单元）占前 (5m+1)/6 个序号，数字 d ≥ 2 的子树从 c + (d−2)·m 开始
      if (d !== 0) pos += (5 * m + 1) / 6 + (d - 2) * m;
    } else {
      pos += d * m;
    }
    if (d !== 0) pentagonParent = false;
  }
  return pos;
}
/**
 * 父单元在分辨率 childRes 的全部子单元中序号为 childPos 的那个（cellToChildPos 的逆）。
 * 兼容两种参数顺序：官方 `childPosToCell(childPos, parent, childRes)` 与本文件早先文档里的
 * `childPosToCell(parent, childRes, childPos)`（按首个参数是否为字符串区分）。
 */
export function childPosToCell(childPos: number, parent: string, childRes: number): string;
export function childPosToCell(parent: string, childRes: number, childPos: number): string;
export function childPosToCell(a: number | string, b: string | number, c: number): string {
  const pos = typeof a === 'string' ? c : (a as number);
  const parentStr = typeof a === 'string' ? a : (b as string);
  const childRes = typeof a === 'string' ? (b as number) : c;
  const v = requireValidCell(parentStr);
  const res = resOf(v);
  if (!Number.isInteger(childRes) || childRes > 15 || childRes < res) throw new RangeError(`H3: 子分辨率越界 ${childRes}`);
  if (!Number.isInteger(pos) || pos < 0) throw new RangeError(`H3: 子单元位置越界 ${pos}`);
  const pentagon = isBaseCellPentagon(baseCellOf(v)) && leadingDigit(v, res) === 0;
  const total = childrenCount(pentagon, childRes - res);
  if (pos >= total) throw new RangeError(`H3: 子单元位置 ${pos} 超出范围（该单元在分辨率 ${childRes} 共 ${total} 个子单元）`);
  let w = withResolution(v, childRes);
  for (let d = 1; d <= 15; d++) w = setDigit(w, d, d <= res ? digitOf(v, d) : d <= childRes ? 0 : 7);
  let p = pos;
  let pentagonParent = pentagon;
  for (let i = res + 1; i <= childRes; i++) {
    const m = Math.pow(7, childRes - i);
    let dig: number;
    if (pentagonParent) {
      const center = (5 * m + 1) / 6;
      if (p < center) {
        dig = 0;
      } else {
        p -= center;
        dig = 2 + Math.floor(p / m);
        p %= m;
      }
    } else {
      dig = Math.floor(p / m);
      p %= m;
    }
    w = setDigit(w, i, dig);
    if (dig !== 0) pentagonParent = false;
  }
  return formatCell(w);
}

// ── 邻域 ─────────────────────────────────────────────────────────────────────
const NEIGHBOR_ORDER: ReadonlyArray<number> = [2, 3, 1, 5, 4, 6];

/**
 * 单步邻居（官方算法的数字旋转法）。rot 为入出参数：进入前按其值把方向逆时针旋转，
 * 离开时写入本次步进产生的旋转量，供后续步进使用。
 * 返回 0 成功（结果写入 out），9 = 五边形缺失该方向的邻居，其余为错误码。
 */
function neighborStep(origin: bigint, dirIn: number, rot: { value: number }, out: { cell: bigint }): number {
  if (dirIn > 6) return 1;
  let rotv = rot.value % 6;
  let dir = dirIn;
  for (let g = 0; g < rotv; g++) dir = DIGIT_ROTATE_CCW[dir];
  const baseCell = baseCellOf(origin);
  if (baseCell >= NUM_BASE_CELLS) return 5;
  const lead = leadingDigit(origin, resOf(origin));
  const res = resOf(origin);
  let w = origin;
  let rotation = 0;
  let reachedBase = res === 0;
  if (res > 0) {
    let level = res;
    for (;;) {
      const dig = digitOf(w, level);
      if (dig === 7) return 5;
      const classII = level % 2 === 0;
      const table = classII ? DIGIT_NEIGHBOR_CW : DIGIT_NEIGHBOR_CCW;
      const newDigit = table[dig * 7 + dir];
      rotation = table[dig * 7 + dir + 49];
      w = setDigit(w, level, newDigit);
      dir = rotation;
      if (rotation === 0) break;
      level--;
      if (level === 0) {
        reachedBase = true;
        break;
      }
    }
  }
  if (reachedBase) {
    let newBase = BASE_CELL_NEIGHBORS[baseCell * 7 + dir];
    w = withBaseCell(w, newBase);
    rotation = BASE_CELL_NEIGHBOR_ROT[baseCell * 7 + dir];
    if (newBase === INVALID_BASE_CELL) {
      // 五边形没有该方向的邻居：改走 IK 向（5），并把数字逆时针旋转一次
      newBase = BASE_CELL_NEIGHBORS[baseCell * 7 + 5];
      w = withBaseCell(w, newBase);
      rotation = BASE_CELL_NEIGHBOR_ROT[baseCell * 7 + 5];
      w = rotateDigits(w, res, DIGIT_ROTATE_CCW, 1);
      rotv++;
    }
  }
  const newBaseCell = baseCellOf(w);
  let flag = false;
  if (!isBaseCellPentagon(newBaseCell)) {
    if (rotation > 0) w = rotateDigits(w, res, DIGIT_ROTATE_CCW, rotation);
  } else {
    let h = false;
    if (leadingDigit(w, res) === 1) {
      if (baseCell !== newBaseCell) {
        // 跨基础单元进入五边形的 K 向：按该面是否为顺时针偏移面反向旋转一次，即完成
        if (!isPentagonClockwiseFace(newBaseCell, BASE_CELL_DATA[baseCell * 7])) throw new Error('H3: 五边形邻居旋转断言失败');
        w = rotateDigits(w, res, DIGIT_ROTATE_CW, 1);
        h = true;
      } else if (lead === 3) {
        w = rotateDigits(w, res, DIGIT_ROTATE_CCW, 1);
        rotv++;
      } else if (lead === 5) {
        w = rotateDigits(w, res, DIGIT_ROTATE_CW, 1);
        rotv += 5;
      } else if (lead === 0) {
        return 9;
      } else {
        return 1;
      }
    }
    flag = h;
    if (rotation > 0) w = rotateDigitsSkippingK(w, res, rotation);
    if (baseCell !== newBaseCell) {
      if (newBaseCell !== 4 && newBaseCell !== 117) {
        if (!flag && leadingDigit(w, res) === 5) rotv++;
      } else if (baseCell !== 8 && baseCell !== 118 && leadingDigit(w, res) !== 3) {
        rotv++;
      }
    }
  }
  rot.value = (rotv + rotation) % 6;
  out.cell = w;
  return 0;
}

/** 环游法生成 k 环（起点须非五边形；途中遇到五边形返回 null，调用方回退到广度法）。 */
function gridRingBySpiral(origin: bigint, k: number): bigint[] | null {
  const out: bigint[] = [origin];
  const rot = { value: 0 };
  const holder = { cell: 0n };
  let cur = origin;
  let ring = 1;
  let step = 0;
  let side = 0;
  while (true) {
    if (step === 0 && side === 0) {
      if (neighborStep(cur, 4, rot, holder) !== 0) return null;
      cur = holder.cell;
    }
    if (neighborStep(cur, RING_DIRECTIONS[side], rot, holder) !== 0) return null;
    cur = holder.cell;
    out.push(cur);
    const nextStep = step + 1;
    const sideDone = nextStep === ring;
    const nextSide = side + 1;
    const wrapped = nextSide === 6;
    if (isBaseCellPentagon(baseCellOf(cur)) && leadingDigit(cur, resOf(cur)) === 0) return null;
    if (wrapped && sideDone) ring++;
    if (ring > k) break;
    step = sideDone ? 0 : nextStep;
    side = sideDone ? (wrapped ? 0 : nextSide) : side;
  }
  return out;
}

/** 广度优先（FIFO，带距离表）生成 k 盘——五边形起点（或环游途中有五边形）时的回退方法。 */
function gridDiskBySearch(origin: bigint, k: number): bigint[] {
  const dist = new Map<bigint, number>([[origin, 0]]);
  const out: bigint[] = [origin];
  const rot = { value: 0 };
  const holder = { cell: 0n };
  // FIFO 队列保证首次到达即最短距离，每个格只扩展一次
  for (let head = 0; head < out.length; head++) {
    const cell = out[head];
    const d = dist.get(cell) as number;
    if (d >= k) continue;
    for (const dir of NEIGHBOR_ORDER) {
      rot.value = 0;
      const code = neighborStep(cell, dir, rot, holder);
      if (code === 9) continue;
      if (code !== 0) throw new Error(`H3: 邻居计算失败（${code}）`);
      if (dist.has(holder.cell)) continue;
      dist.set(holder.cell, d + 1);
      out.push(holder.cell);
    }
  }
  return out;
}

/** k 盘：到 origin 网格距离 ≤ k 的全部单元（含自身；六边形 3k(k+1)+1 个）。 */
export function gridDisk(cell: string, k: number): string[] {
  const origin = requireValidCell(cell);
  if (!Number.isInteger(k) || k < 0) throw new RangeError(`H3: k 越界 ${k}`);
  if (k === 0) return [formatCell(origin)];
  if (k > 14615234) throw new RangeError('H3: k 过大');
  let cells: bigint[] | null = null;
  if (leadingDigit(origin, resOf(origin)) !== 0 || !isBaseCellPentagon(baseCellOf(origin))) {
    cells = gridRingBySpiral(origin, k);
  }
  if (cells === null) cells = gridDiskBySearch(origin, k);
  return cells.map(formatCell);
}

/** 两单元是否相邻（同分辨率且网格距离为 1）。 */
export function areNeighborCells(a: string, b: string): boolean {
  const origin = requireValidCell(a);
  const dest = requireValidCell(b);
  if (origin === dest) return false;
  const res = resOf(origin);
  if (res !== resOf(dest)) throw new RangeError('H3: areNeighborCells 要求两单元分辨率相同');
  if (res > 1) {
    const op = cellToParentBig(origin, res - 1);
    const dp = cellToParentBig(dest, res - 1);
    if (op === dp) {
      const od = digitOf(origin, res);
      const dd = digitOf(dest, res);
      if (od === 0 || dd === 0) return true;
      if (od === 7) throw new RangeError('H3: 非法数字');
      if (isBaseCellPentagon(baseCellOf(op)) && leadingDigit(op, res - 1) === 0) {
        // 五边形的子单元没有 K(1) 向：五个外子单元首尾相接成环 J(2)–JK(3)–IK(5)–I(4)–IJ(6)–J，
        // 与六边形数字邻接表的差别只有「3 与 4 不相邻、3 与 5 相邻」
        if (od === 1 || dd === 1) throw new RangeError('H3: 五边形不允许 K 向数字');
        if (od === 3 && dd === 4) return false;
        if (od === 4 && dd === 3) return false;
        if (od === 3 && dd === 5) return true;
        if (od === 5 && dd === 3) return true;
      }
      return DIGIT_NEIGHBOR_A[od] === dd || DIGIT_NEIGHBOR_B[od] === dd;
    }
  }
  return gridDiskBySearch(origin, 1).includes(dest);
}

// ── 网格距离 ─────────────────────────────────────────────────────────────────
/**
 * `gridDistance` 的性能上限：两单元的网格距离超过该值时抛 `RangeError`。距离是逐环扩张数出来的
 * （O(k²) 次邻居步进：128 步约 50 ms、512 步约 0.7 s），不是坐标公式，所以五边形附近
 * （「五边形两侧」官方算不出来的那些对）也能给出真实距离。
 */
export const GRID_DISTANCE_MAX_STEPS = 512;
/**
 * 起点到终点的逐环路径上遇到五边形时（环游法要求全程无五边形）改用广度优先，其上限较低：
 * 广度优先每个格要做 6 次邻居步进外加访问表，是环游法的约 10 倍开销。
 */
export const GRID_DISTANCE_PENTAGON_MAX_STEPS = 128;

/**
 * 环游法从 origin 逐环扩张（最多 maxK 环），返回 target 所在的环号；途中遇到五边形返回 −1，超出 maxK 返回 −2。
 */
function spiralDistance(origin: bigint, target: bigint, maxK: number): number {
  if (isPentagonBig(origin)) return -1;
  const rot = { value: 0 };
  const holder = { cell: 0n };
  let cur = origin;
  let ring = 0;
  let step = 0;
  let side = 0;
  while (true) {
    if (step === 0 && side === 0) {
      // 进入新一环：先沿 I 向（4）走出去一格。走出来的格是五边形时，后续方向折算全错（环游法要求环上无五边形），
      // 原始的环游法要绕一圈回到它才发现，这里立刻放弃改走广度优先
      ring++;
      if (ring > maxK) return -2;
      if (neighborStep(cur, 4, rot, holder) !== 0) return -1;
      cur = holder.cell;
      if (isPentagonBig(cur)) return -1;
    }
    if (neighborStep(cur, RING_DIRECTIONS[side], rot, holder) !== 0) return -1;
    cur = holder.cell;
    // 到达五边形之前（含五边形本身）走过的环上格都是对的；之后方向折算会错，所以非目标即放弃
    if (cur === target) return ring;
    if (isPentagonBig(cur)) return -1;
    const nextStep = step + 1;
    const sideDone = nextStep === ring;
    const nextSide = side + 1;
    const wrapped = nextSide === 6;
    step = sideDone ? 0 : nextStep;
    side = sideDone ? (wrapped ? 0 : nextSide) : side;
  }
}

/** 广度优先（FIFO，首次到达即最短距离）：返回 target 的距离；超出 maxK 返回 −1。 */
function bfsDistance(origin: bigint, target: bigint, maxK: number): number {
  const dist = new Map<bigint, number>([[origin, 0]]);
  const queue: bigint[] = [origin];
  const rot = { value: 0 };
  const holder = { cell: 0n };
  for (let head = 0; head < queue.length; head++) {
    const cell = queue[head];
    const d = dist.get(cell) as number;
    if (d >= maxK) break;
    for (const dir of NEIGHBOR_ORDER) {
      rot.value = 0;
      const code = neighborStep(cell, dir, rot, holder);
      if (code === 9) continue;
      if (code !== 0) throw new Error(`H3: 邻居计算失败（${code}）`);
      if (holder.cell === target) return d + 1;
      if (dist.has(holder.cell)) continue;
      dist.set(holder.cell, d + 1);
      queue.push(holder.cell);
    }
  }
  return -1;
}

/** 两个单元中心的大圆距离（km）。 */
function centerDistanceKm(a: bigint, b: bigint): number {
  indexToFaceIjk(a, fijkScratch);
  faceIjkToLatLng(fijkScratch, resOf(a), vecScratch);
  const latA = vecScratch[0] * DEG;
  const lonA = vecScratch[1] * DEG;
  indexToFaceIjk(b, fijkScratch);
  faceIjkToLatLng(fijkScratch, resOf(b), vecScratch);
  const latB = vecScratch[0] * DEG;
  const lonB = vecScratch[1] * DEG;
  const cosA = Math.cos(latA);
  const cosB = Math.cos(latB);
  const dot = Math.min(1, Math.max(-1, cosA * Math.cos(lonA) * cosB * Math.cos(lonB) + cosA * Math.sin(lonA) * cosB * Math.sin(lonB) + Math.sin(latA) * Math.sin(latB)));
  return Math.acos(dot) * EARTH_RADIUS_KM;
}

/**
 * 两单元的网格距离（同分辨率；相邻为 1，自身为 0）= 从 origin 走到 destination 所需的最少邻居步数。
 * 与官方 `gridDistance` 的差别：官方用坐标公式，离得远或在五边形两侧时抛「算不出距离」；
 * 本实现逐环扩张，结果恒为真实距离，但距离 > `GRID_DISTANCE_MAX_STEPS`（512；逐环路径上有五边形时
 * `GRID_DISTANCE_PENTAGON_MAX_STEPS` = 128）时抛 `RangeError`——更远的距离请先 `cellToParent` 到粗分辨率再算。
 */
export function gridDistance(origin: string, destination: string): number {
  const a = requireValidCell(origin);
  const b = requireValidCell(destination);
  if (resOf(a) !== resOf(b)) throw new RangeError('H3: gridDistance 要求两单元分辨率相同');
  if (a === b) return 0;
  const res = resOf(a);
  // 快速路径：同一父单元的子单元两两距离 ≤ 2（中心子单元与其余全部相邻；外圈子单元彼此相邻或隔中心子单元一步）
  if (res > 0) {
    const ap = cellToParentBig(a, res - 1);
    if (ap === cellToParentBig(b, res - 1)) return areNeighborCells(formatCell(a), formatCell(b)) ? 1 : 2;
  }
  const maxK = GRID_DISTANCE_MAX_STEPS;
  // 相邻单元中心距 ≤ 2 个外接半径 < 7 个平均边长（实际不到 2.4 倍）：中心的大圆距离折算的步数下界超过上限时直接抛错，
  // 不必白跑一遍逐环扩张
  if (centerDistanceKm(a, b) / (7 * AVG_EDGE_LENGTH_KM[res]) > maxK) {
    throw new RangeError(`H3: gridDistance 超过 ${maxK} 步（性能上限），请降低分辨率后再计算`);
  }
  let d = spiralDistance(a, b, maxK);
  if (d === -2) throw new RangeError(`H3: gridDistance 超过 ${maxK} 步（性能上限），请降低分辨率后再计算`);
  if (d < 0) d = bfsDistance(a, b, GRID_DISTANCE_PENTAGON_MAX_STEPS);
  if (d < 0) throw new RangeError(`H3: gridDistance 超过性能上限（${maxK} 步；逐环路径上有五边形时 ${GRID_DISTANCE_PENTAGON_MAX_STEPS} 步），请降低分辨率后再计算`);
  return d;
}

// ── 压缩 / 解压 ─────────────────────────────────────────────────────────────
/** 把集合压缩为能覆盖同一区域的更少、更粗的单元（结果为规范集，顺序不保证）。 */
export function compactCells(cells: ReadonlyArray<string>): string[] {
  // 与官方语义一致：保留输入顺序与重复项；单个「祖先 + 后代」原样返回；
  // 仅当一组完整的兄弟单元被压缩成父单元、而该父单元已在输入中时抛错（官方 E_DUPLICATE_INPUT）
  const remaining: bigint[] = [];
  let maxRes = 0;
  for (const c of cells) {
    const v = requireValidCell(c);
    remaining.push(v);
    const r = resOf(v);
    if (r > maxRes) maxRes = r;
  }
  const count = new Map<bigint, number>();
  for (const v of remaining) count.set(v, (count.get(v) ?? 0) + 1);
  const removeOne = (v: bigint): void => {
    const n = count.get(v);
    if (n === undefined || n <= 0) throw new Error('H3: compactCells 内部计数错误');
    if (n === 1) count.delete(v);
    else count.set(v, n - 1);
    const p = remaining.indexOf(v);
    if (p < 0) throw new Error('H3: compactCells 内部索引错误');
    remaining.splice(p, 1);
  };
  for (let res = maxRes; res > 0; res--) {
    for (let i = 0; i < remaining.length; i++) {
      const idx = remaining[i];
      if (resOf(idx) !== res) continue;
      const parent = cellToParentBig(idx, res - 1);
      const kids = childrenBig(parent, res);
      let all = true;
      for (const c of kids) {
        if (!count.has(c)) {
          all = false;
          break;
        }
      }
      if (!all) continue;
      if (count.has(parent)) throw new RangeError('H3: compactCells 压缩出的父单元已在输入中（官方 Duplicate input）');
      for (const c of kids) removeOne(c);
      remaining.push(parent);
      count.set(parent, 1);
      i = -1; // 从头再扫（新父单元可能与其它兄弟单元进一步合并）
    }
  }
  return remaining.map(formatCell);
}
/** 把压缩集合展开到分辨率 res（res 低于集合内任一单元分辨率时抛错）。 */
export function uncompactCells(compacted: ReadonlyArray<string>, res: number): string[] {
  requireRes(res);
  const out: string[] = [];
  for (const c of compacted) {
    const v = requireValidCell(c);
    const r = resOf(v);
    if (r === res) out.push(formatCell(v));
    else if (r < res) for (const w of childrenBig(v, res)) out.push(formatCell(w));
    else throw new RangeError('H3: uncompactCells 的分辨率低于集合内单元的分辨率');
  }
  return out;
}

// ── 边界 ─────────────────────────────────────────────────────────────────────
const h2dA = new Float64Array(2);
const h2dB = new Float64Array(2);
const h2dC = new Float64Array(2);

/** 两线段所在直线的交点（p1→p2 与 p3→p4）。 */
function lineIntersection(p1: Float64Array, p2: Float64Array, p3: Float64Array, p4: Float64Array, out: Float64Array): void {
  const x1 = p1[0], y1 = p1[1];
  const dx12 = p2[0] - x1;
  const dy12 = p2[1] - y1;
  const x3 = p3[0], y3 = p3[1];
  const dx34 = p4[0] - x3;
  const dy34 = p4[1] - y3;
  const t = (dx34 * (y1 - y3) - (x1 - x3) * dy34) / (dx12 * dy34 - dy12 * dx34);
  out[0] = x1 + dx12 * t;
  out[1] = y1 + dy12 * t;
}
function pointsApproxEq(a: Float64Array, b: Float64Array): boolean {
  return Math.abs(a[0] - b[0]) < EPSILON_POINT && Math.abs(a[1] - b[1]) < EPSILON_POINT;
}

/** 单元的 5/6 个顶点（FaceIJK，坐标尺度为 Class II: res、Class III: res+1）。返回有效分辨率。 */
function cellVertices(f: Int32Array, res: number, pentagon: boolean, out: Int32Array): number {
  // 中心放大到顶点坐标尺度：先 (2i+j, 2j+k, 2k+i)，再 (2i+k, 2j+i, 2k+j)
  fixNeg(2 * f[1] + f[2], 2 * f[2] + f[3], 2 * f[3] + f[1], scratch);
  fixNeg(2 * scratch[0] + scratch[2], 2 * scratch[1] + scratch[0], 2 * scratch[2] + scratch[1], scratchB);
  let ci = scratchB[0];
  let cj = scratchB[1];
  let ck = scratchB[2];
  let effRes = res;
  if (res % 2 === 1) {
    fixNeg(3 * ci + ck, 3 * cj + ci, 3 * ck + cj, scratch);
    ci = scratch[0];
    cj = scratch[1];
    ck = scratch[2];
    effRes = res + 1;
  }
  const offsets = (pentagon ? PENTAGON_VERTEX_OFFSETS : HEX_VERTEX_OFFSETS)[res % 2 === 0 ? 1 : 0];
  const n = offsets.length;
  for (let v = 0; v < n; v++) {
    const u = offsets[v];
    fixNeg(ci + u[0], cj + u[1], ck + u[2], scratch);
    out[v * 4] = f[0];
    out[v * 4 + 1] = scratch[0];
    out[v * 4 + 2] = scratch[1];
    out[v * 4 + 3] = scratch[2];
  }
  return effRes;
}

const vertFijk = new Int32Array(4);
const prevAdj = new Int32Array(4);
const geoOut = new Float64Array(3);
const isect = new Float64Array(2);
const cornerF = new Float64Array(2);
const cornerG = new Float64Array(2);
const cornerH = new Float64Array(2);
const pentMapped = new Int32Array(4);

/** 顶点（或任意 FaceIJK，顶点尺度）→ 经纬度（弧度；顶点尺度：Class II 取 1/3、Class III 取 1/(3√7)）。 */
function vertexToLatLonRad(x: number, y: number, face: number, effRes: number): H3LatLonPair {
  hex2dToGeo(x, y, face, effRes, 1, geoOut);
  return [Math.asin(geoOut[2]), Math.atan2(geoOut[1], geoOut[0])];
}
function ijkToHex2d(i: number, j: number, k: number, o: Float64Array): void {
  const jj = j - k;
  o[0] = i - k - jj * 0.5;
  o[1] = jj * SQRT3_2;
}
/** 二十面体面在局部平面上的三个顶点（尺度 q）。 */
function faceCorners(q: number): void {
  cornerF[0] = q * 3;
  cornerF[1] = 0;
  cornerG[0] = q * -1.5;
  cornerG[1] = q * 2.598076211353316;
  cornerH[0] = q * -1.5;
  cornerH[1] = q * -2.598076211353316;
}
function pickCornerPair(which: number): [Float64Array, Float64Array] {
  if (which === 1) return [cornerG, cornerF];
  if (which === 3) return [cornerH, cornerG];
  return [cornerF, cornerH];
}

/**
 * cell 边界顶点 `[lat, lon][]`（逆时针；五边形 5 个顶点，Class III 单元跨二十面体棱时含额外顶点）。
 * 与官方 `cellToBoundary` 的顶点集合一致（起点/绕序可能不同）。
 */
export function cellToBoundary(cell: string): H3LatLonPair[] {
  return cellToBoundaryRadians(cell).map(([lat, lon]) => [lat * RAD, lon * RAD]);
}

/**
 * 单元各边的顶点序列（弧度）：第 i 段从顶点 i 到顶点 i+1（模顶点数），跨二十面体棱的边在中间
 * 插入棱与边的交点。共 5（五边形）/ 6（六边形）段，顶点顺序与官方 `cellToBoundary` 相同。
 */
function cellBoundarySegmentsRadians(v: bigint): H3LatLonPair[][] {
  const res = resOf(v);
  const isPent = isBaseCellPentagon(baseCellOf(v)) && leadingDigit(v, res) === 0;
  indexToFaceIjk(v, fijkScratch);
  const face = fijkScratch[0];
  const verts = new Int32Array(6 * 4);
  const effRes = cellVertices(fijkScratch, res, isPent, verts);
  const nVerts = isPent ? 5 : 6;
  // 真顶点（弧度）与「每个顶点之前插入的交点」（下标 1..nVerts，nVerts 表示末顶点 → 首顶点那条边）
  const corners: H3LatLonPair[] = [];
  const extras: H3LatLonPair[][] = [];
  for (let i = 0; i <= nVerts; i++) extras.push([]);
  const classIII = res % 2 === 1;
  let prevFace = -1;
  let prevCode = 0;
  // 共 nVerts + 1 轮：最后一轮回到第 0 个顶点，只为补上「末顶点 → 首顶点」这条边的额外顶点（不再输出顶点本身）
  for (let idx = 0; idx <= nVerts; idx++) {
    const vi = idx % nVerts;
    vertFijk.set(verts.subarray(vi * 4, vi * 4 + 4));
    // 顶点溢出修正：把它映射到所在的面（五边形模式下反复直到不再跨面）
    let code = adjustFaceOverflow(vertFijk, effRes, false, true);
    if (isPent) {
      for (let guard = 0; code === 2; guard++) {
        if (guard >= 8) throw new Error('H3: 顶点跨面溢出修正未收敛');
        code = adjustFaceOverflow(vertFijk, effRes, false, true);
      }
    }
    if (!isPent && classIII && idx > 0 && prevCode !== 1 && vertFijk[0] !== prevFace) {
      // 六边形的边跨过二十面体棱：用未修正的相邻两顶点求棱与边的交点，插入额外顶点
      const pv = verts.subarray(((idx + 5) % 6) * 4, ((idx + 5) % 6) * 4 + 4);
      ijkToHex2d(pv[1], pv[2], pv[3], h2dA);
      ijkToHex2d(verts[vi * 4 + 1], verts[vi * 4 + 2], verts[vi * 4 + 3], h2dB);
      faceCorners(MAX_COORD_SUM[effRes]);
      const which = FACE_NEIGHBORS_INDEX[face * 20 + (prevFace === face ? vertFijk[0] : prevFace)];
      if (which !== 1 && which !== 2 && which !== 3) throw new Error('H3: 面邻接分组号非法');
      const [c2, c1] = pickCornerPair(which);
      lineIntersection(h2dA, h2dB, c2, c1, isect);
      if (!pointsApproxEq(h2dA, isect) && !pointsApproxEq(h2dB, isect)) extras[idx].push(vertexToLatLonRad(isect[0], isect[1], face, effRes));
    }
    if (isPent && classIII && idx > 0) {
      // 五边形的跨棱修正：把当前顶点映射到「朝向前一顶点所在面」的邻面坐标系，与前一顶点连线，
      // 求其与该邻面两顶点连线的交点
      ijkToHex2d(prevAdj[1], prevAdj[2], prevAdj[3], h2dA);
      const curFace = vertFijk[0];
      const group = FACE_NEIGHBORS_INDEX[curFace * 20 + prevFace];
      const base = curFace * 20 + group * 5;
      const newFace = FACE_NEIGHBOR_TABLE[base];
      let mi = vertFijk[1];
      let mj = vertFijk[2];
      let mk = vertFijk[3];
      for (let r = 0; r < FACE_NEIGHBOR_TABLE[base + 4]; r++) {
        fixNeg(mi + mk, mi + mj, mj + mk, scratch);
        mi = scratch[0];
        mj = scratch[1];
        mk = scratch[2];
      }
      const s3 = SCALE_BY_RES[effRes] * 3;
      fixNeg(FACE_NEIGHBOR_TABLE[base + 1] * s3 + mi, FACE_NEIGHBOR_TABLE[base + 2] * s3 + mj, FACE_NEIGHBOR_TABLE[base + 3] * s3 + mk, pentMapped);
      ijkToHex2d(pentMapped[0], pentMapped[1], pentMapped[2], h2dB);
      faceCorners(MAX_COORD_SUM[effRes]);
      const which = FACE_NEIGHBORS_INDEX[newFace * 20 + curFace];
      if (which !== 1 && which !== 2 && which !== 3) throw new Error('H3: 面邻接分组号非法');
      const [c2, c1] = pickCornerPair(which);
      lineIntersection(h2dA, h2dB, c2, c1, isect);
      extras[idx].push(vertexToLatLonRad(isect[0], isect[1], newFace, effRes));
    }
    if (idx < nVerts) {
      ijkToHex2d(vertFijk[1], vertFijk[2], vertFijk[3], h2dC);
      corners.push(vertexToLatLonRad(h2dC[0], h2dC[1], vertFijk[0], effRes));
    }
    prevAdj.set(vertFijk);
    prevFace = vertFijk[0];
    prevCode = code;
  }
  const segments: H3LatLonPair[][] = [];
  for (let i = 0; i < nVerts; i++) {
    segments.push([corners[i], ...extras[i + 1], corners[(i + 1) % nVerts]]);
  }
  return segments;
}

/** cell 边界顶点（弧度）`[lat, lon][]`，内部用（面积计算避免经纬度往返舍入）。 */
function cellToBoundaryRadians(cell: string): H3LatLonPair[] {
  const segments = cellBoundarySegmentsRadians(requireValidCell(cell));
  const out: H3LatLonPair[] = [segments[0][0]];
  for (const seg of segments) {
    for (let i = 1; i < seg.length; i++) out.push(seg[i]);
  }
  // 末段的最后一个点是首顶点，去掉
  out.pop();
  return out;
}

// ── 有向边（官方 v4 命名；索引 = 起点单元 | 模式 2（bit 60）| 方向 1..6（bit 56–58）） ──
function edgeOriginBig(e: bigint): bigint {
  return (e & ~(0x1fn << 56n)) | (1n << 59n);
}
function edgeDirection(e: bigint): number {
  return Number((e >> 56n) & 7n);
}
function makeEdge(origin: bigint, dir: number): bigint {
  // 单元模式 1（bit 59）换成有向边模式 2（bit 60）
  return (origin & ~(1n << 59n)) | (1n << 60n) | (BigInt(dir) << 56n);
}
function requireDirectedEdge(edge: string): bigint {
  const e = parseCell(edge);
  if (!isValidDirectedEdgeBig(e)) throw new RangeError(`H3: 非法的有向边索引「${edge}」`);
  return e;
}
function isValidDirectedEdgeBig(e: bigint): boolean {
  if (((e >> 59n) & 0x1fn) !== 0x2n) return false; // bit 59–63 = 00010：模式 2（bit 60）
  const dir = edgeDirection(e);
  if (dir < 1 || dir > 6) return false;
  const origin = edgeOriginBig(e);
  if (!isValidIndex(origin)) return false;
  // 五边形没有 K 向（1）的边
  return !(isPentagonBig(origin) && dir === 1);
}
function isPentagonBig(v: bigint): boolean {
  return isBaseCellPentagon(baseCellOf(v)) && leadingDigit(v, resOf(v)) === 0;
}

/** 是否为合法的有向边索引（模式 3、方向 1..6、起点是合法单元、五边形无 K 向边）。 */
export function isValidDirectedEdge(edge: string): boolean {
  if (typeof edge !== 'string' || !HEX_RE.test(edge)) return false;
  return isValidDirectedEdgeBig(BigInt('0x' + (HEX_RE.exec(edge) as RegExpExecArray)[1]));
}
/** 有向边的起点单元。 */
export function getDirectedEdgeOrigin(edge: string): string {
  return formatCell(edgeOriginBig(requireDirectedEdge(edge)));
}
/** 有向边的终点单元（从起点沿该方向走一步的邻居）。 */
export function getDirectedEdgeDestination(edge: string): string {
  const e = requireDirectedEdge(edge);
  const origin = edgeOriginBig(e);
  const rot = { value: 0 };
  const holder = { cell: 0n };
  const code = neighborStep(origin, edgeDirection(e), rot, holder);
  if (code !== 0) throw new Error(`H3: 有向边终点计算失败（${code}）`);
  return formatCell(holder.cell);
}
/** 有向边的 [起点, 终点]。 */
export function directedEdgeToCells(edge: string): [string, string] {
  const e = requireDirectedEdge(edge);
  return [formatCell(edgeOriginBig(e)), getDirectedEdgeDestination(edge)];
}
/**
 * 起点单元的全部有向边（方向 1..6 升序；五边形没有 K 向，只有方向 2..6 的 5 条）。
 */
export function originToDirectedEdges(origin: string): string[] {
  const o = requireValidCell(origin);
  const out: string[] = [];
  for (let d = isPentagonBig(o) ? 2 : 1; d <= 6; d++) out.push(formatCell(makeEdge(o, d)));
  return out;
}
/** 反转有向边（终点 → 起点）。 */
export function reverseDirectedEdge(edge: string): string {
  const e = requireDirectedEdge(edge);
  return formatCell(cellsToDirectedEdgeBig(BigInt('0x' + getDirectedEdgeDestination(edge)), edgeOriginBig(e)));
}
/**
 * 两个相邻单元之间的有向边；不相邻（含自身、分辨率不同）时抛 `RangeError`（官方同样报错）。
 */
function cellsToDirectedEdgeBig(origin: bigint, dest: bigint): bigint {
  if (origin === dest || resOf(origin) !== resOf(dest)) throw new RangeError('H3: 两单元不相邻，没有有向边');
  const rot = { value: 0 };
  const holder = { cell: 0n };
  for (let d = isPentagonBig(origin) ? 2 : 1; d <= 6; d++) {
    rot.value = 0;
    const code = neighborStep(origin, d, rot, holder);
    if (code === 9) continue;
    if (code !== 0) throw new Error(`H3: 邻居计算失败（${code}）`);
    if (holder.cell === dest) return makeEdge(origin, d);
  }
  throw new RangeError('H3: 两单元不相邻，没有有向边');
}
export function cellsToDirectedEdge(origin: string, destination: string): string {
  return formatCell(cellsToDirectedEdgeBig(requireValidCell(origin), requireValidCell(destination)));
}
/** 两个顶点（弧度）是否为同一单元顶点：容差 1e-7°（≈ 1 cm，弧度 1.7e-9）；res 15 的单元约 1 m，顶点间距 ≥ 4e-6°。 */
function sameVertex(a: H3LatLonPair, b: H3LatLonPair): boolean {
  const eps = 1e-7 * DEG;
  return Math.abs(a[0] - b[0]) < eps && Math.abs(a[1] - b[1]) < eps;
}
/**
 * 有向边的边界：起点与终点共享的那条边的顶点 `[lat, lon][]`（度；按起点单元的绕序，通常 2 个点，
 * 跨二十面体棱时中间多一个交点共 3 个）。`formatAsGeoJson` 为 true 时返回 `[lon, lat]`（与官方一致）。
 */
export function directedEdgeToBoundary(edge: string, formatAsGeoJson = false): H3LatLonPair[] {
  const e = requireDirectedEdge(edge);
  const origin = edgeOriginBig(e);
  const rot = { value: 0 };
  const holder = { cell: 0n };
  const code = neighborStep(origin, edgeDirection(e), rot, holder);
  if (code !== 0) throw new Error(`H3: 有向边终点计算失败（${code}）`);
  const originSegments = cellBoundarySegmentsRadians(origin);
  const destSegments = cellBoundarySegmentsRadians(holder.cell);
  // 共享边 = 起点边界里「两端点都是终点真顶点」的那一段（与官方「取起点边界中落在终点边界上的顶点」等价）
  const destCorners = destSegments.map((seg) => seg[0]);
  const found = originSegments.filter((seg) => destCorners.some((c) => sameVertex(c, seg[0])) && destCorners.some((c) => sameVertex(c, seg[seg.length - 1])));
  if (found.length !== 1) throw new Error(`H3: 有向边边界计算失败（共享边 ${found.length} 条）`);
  const seg = found[0];
  return seg.map(([lat, lon]) => (formatAsGeoJson ? [lon * RAD, lat * RAD] : [lat * RAD, lon * RAD]) as H3LatLonPair);
}

/**
 * 球面多边形面积（顶点为弧度，结果为球面弧度²）：逐边累加 −2·atan2(sin Δλ·s, cos j₁·cos j₂ + cos Δλ·s)，
 * 其中 j = lat/2 + π/4、s = sin j₁·sin j₂；带 Kahan 补偿（结果为负时加 4π 并扣除补偿项）。
 */
function loopAreaRads2(verts: ReadonlyArray<H3LatLonPair>): number {
  const n = verts.length;
  if (n === 0) return 0;
  const QUARTER_PI = 0.7853981633974483;
  const half = (lat: number): number => lat * 0.5 + QUARTER_PI; // 输入为弧度
  const term = (a: H3LatLonPair, b: H3LatLonPair): number => {
    const ja = half(a[0]);
    const jb = half(b[0]);
    const sj = Math.sin(ja) * Math.sin(jb);
    const dl = b[1] - a[1];
    return -2 * Math.atan2(Math.sin(dl) * sj, Math.cos(ja) * Math.cos(jb) + Math.cos(dl) * sj);
  };
  let sum = term(verts[0], verts[n !== 1 ? 1 : 0]);
  let comp = 0;
  if (n > 1) {
    for (let m = 1; m < n; m++) {
      const y = term(verts[m], verts[(m + 1) % n]) - comp;
      const t = sum + y;
      comp = t - sum - y;
      sum = t;
    }
  }
  return sum < 0 ? sum + 12.566370614359172 - comp : sum;
}

/** 单元的球面面积（km²）。 */
export function cellAreaKm2(cell: string): number {
  const verts = cellToBoundaryRadians(cell);
  return loopAreaRads2(verts) * EARTH_RADIUS_KM * EARTH_RADIUS_KM;
}
/** 指定分辨率六边形的平均边长（km，公开表）。 */
export function averageHexagonEdgeLengthKm(res: number): number {
  requireRes(res);
  return AVG_EDGE_LENGTH_KM[res];
}

// ── 多边形填充 ───────────────────────────────────────────────────────────────
function pointInRing(lon: number, lat: number, ring: ReadonlyArray<readonly [number, number]>): boolean {
  // 射线法；顶点或边上视为「内」
  let inside = false;
  const n = ring.length;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = ring[i][0], yi = ring[i][1];
    const xj = ring[j][0], yj = ring[j][1];
    // 边上
    const cross = (xj - xi) * (lat - yi) - (yj - yi) * (lon - xi);
    if (Math.abs(cross) < 1e-15 && lon >= Math.min(xi, xj) - 1e-15 && lon <= Math.max(xi, xj) + 1e-15 && lat >= Math.min(yi, yj) - 1e-15 && lat <= Math.max(yi, yj) + 1e-15) return true;
    if (yi > lat !== yj > lat && lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
function segmentsIntersect(a: [number, number], b: [number, number], c: [number, number], d: [number, number]): boolean {
  const orient = (p: [number, number], q: [number, number], r: [number, number]): number => (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1]);
  const o1 = orient(a, b, c);
  const o2 = orient(a, b, d);
  const o3 = orient(c, d, a);
  const o4 = orient(c, d, b);
  if (o1 * o2 < 0 && o3 * o4 < 0) return true;
  const onSeg = (p: [number, number], q: [number, number], r: [number, number]): boolean => q[0] <= Math.max(p[0], r[0]) + 1e-15 && q[0] >= Math.min(p[0], r[0]) - 1e-15 && q[1] <= Math.max(p[1], r[1]) + 1e-15 && q[1] >= Math.min(p[1], r[1]) - 1e-15;
  return (Math.abs(o1) < 1e-15 && onSeg(a, c, b)) || (Math.abs(o2) < 1e-15 && onSeg(a, d, b)) || (Math.abs(o3) < 1e-15 && onSeg(c, a, d)) || (Math.abs(o4) < 1e-15 && onSeg(c, b, d));
}
function normalizeRing(ring: ReadonlyArray<readonly [number, number]>): Array<[number, number]> {
  if (ring.length < 3) throw new RangeError('H3: 多边形环至少需要 3 个顶点');
  const out: Array<[number, number]> = [];
  for (let i = 0; i < ring.length; i++) {
    const p = ring[i];
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) throw new RangeError('H3: 多边形顶点必须是有限数');
    let lon = p[0];
    if (i > 0) {
      // 展开反子午线：相对前一点落在 (−180, 180]
      while (lon - out[i - 1][0] > 180) lon -= 360;
      while (lon - out[i - 1][0] <= -180) lon += 360;
    }
    out.push([lon, p[1]]);
  }
  const first = out[0];
  const last = out[out.length - 1];
  if (first[0] === last[0] && first[1] === last[1]) out.pop();
  return out;
}
/** 把经度变换到以 refLon 为中心的 (refLon − 180, refLon + 180] 区间（跨反子午线的环与格坐标放进同一标架）。 */
function lonNear(lon: number, refLon: number): number {
  let x = lon;
  while (x - refLon > 180) x -= 360;
  while (x - refLon < -180) x += 360;
  return x;
}
function ringCenterLon(ring: ReadonlyArray<[number, number]>): number {
  let lo = Infinity, hi = -Infinity;
  for (const [lon] of ring) {
    if (lon < lo) lo = lon;
    if (lon > hi) hi = lon;
  }
  return (lo + hi) / 2;
}
function ringsToPolygon(rings: ReadonlyArray<number[][]>): H3Polygon {
  const normalized = rings.map((r) => normalizeRing(r as Array<[number, number]>));
  // 洞与外环放进同一经度标架（各自展开后可能相差 360°）
  const outer = normalized[0];
  const refLon = ringCenterLon(outer);
  const holes = normalized.slice(1).map((h) => {
    const delta = lonNear(ringCenterLon(h), refLon) - ringCenterLon(h);
    return delta === 0 ? h : (h.map(([lon, lat]) => [lon + delta, lat]) as Array<[number, number]>);
  });
  return { outer, holes };
}
/** GeoJSON 坐标数组 / GeoJSON 对象（Polygon、MultiPolygon）/ H3Polygon → 多边形列表。 */
function geoJsonToPolygons(geojson: H3GeoJsonPolygon | H3Polygon): H3Polygon[] {
  if (!geojson || typeof geojson !== 'object') throw new TypeError('H3: 多边形参数无效');
  const isRing = (r: unknown): r is number[][] => Array.isArray(r) && r.length > 0 && Array.isArray(r[0]) && typeof r[0][0] === 'number';
  const g = geojson as unknown;
  if (Array.isArray(g)) {
    if (g.length === 0) throw new TypeError('H3: 多边形参数无效');
    // 单个环（[lon, lat] 点数组）或环数组（外环 + 洞）
    if (typeof (g[0] as number[])[0] === 'number') return [ringsToPolygon([g as number[][]])];
    if (!isRing(g[0] as number[])) throw new TypeError('H3: 多边形参数无效');
    return [ringsToPolygon(g as number[][][])];
  }
  const obj = g as { type?: unknown; coordinates?: unknown; outer?: unknown; holes?: unknown };
  if (typeof obj.type === 'string' && Array.isArray(obj.coordinates)) {
    const coords = obj.coordinates as number[][][] | number[][][][];
    if (obj.type === 'Polygon') {
      if (!isRing((coords as number[][][])[0])) throw new TypeError('H3: Polygon 坐标无效');
      return [ringsToPolygon(coords as number[][][])];
    }
    if (obj.type === 'MultiPolygon') {
      return (coords as number[][][][]).map((poly) => {
        if (!isRing(poly[0])) throw new TypeError('H3: MultiPolygon 坐标无效');
        return ringsToPolygon(poly);
      });
    }
    throw new TypeError(`H3: 不支持的 GeoJSON 类型 ${obj.type}`);
  }
  if (!Array.isArray(obj.outer)) throw new TypeError('H3: 多边形参数无效');
  return [ringsToPolygon([obj.outer as number[][], ...((obj.holes as Array<Array<[number, number]>> | undefined) ?? [])])];
}
/** `polygonToCells` 的保护性上限：按包围盒面积 / 平均单元面积估计的格数超过它就抛错（防止无意间枚举超大范围）。 */
const POLYGON_TO_CELLS_MAX_ESTIMATE = 5e7;
/** `polygonToCells` 小多边形路径的 k 盘半径上限：不超过它时以包围盒中心格为种子展开单个 k 盘（与第五轮之前的实现逐格相同）。 */
const POLYGON_DISK_MAX_K = 707;

/**
 * 多边形填充：中心在多边形内、或任一边界顶点在多边形内、或单元边界与多边形边相交的单元（升序）。
 * 与官方的差别：官方只取「中心在内 + Bresenham 判定的边穿越格」，本实现是官方结果的超集——多边形越小、
 * 周长面积比越大，多出的边穿越格占比越高（0.02° bbox @res8 约多一倍，@res10 约多 13%）。
 * 支持凸/凹简单多边形、洞、跨反子午线的多边形（按各顶点间的最短经度步长展开，格坐标变换到环的标架后再判定）。
 * 候选集没有尺寸上限：小多边形（目标分辨率 k 盘半径 ≤ 707）仍以包围盒中心格为种子展开单个 k 盘；更大的多边形
 * 由粗到细枚举——先取「覆盖扩展包围盒的粗分辨率 k 盘（半径 ≤ 约 60）」，再逐级把候选单元展开成子单元，凡
 * 「中心离扩展包围盒（外扩 3 个单元平均边长）更远」的子树整支剪掉；两条路径最后都用相同的粗筛（中心在包围盒
 * 外扩 1.5 个单元平均边长之内）+ 精确判定。大多边形的候选数量级 ≈ 包围盒面积 / 单元面积 + 边界项
 * （2°×2° @res 9 本实现 452,180 格、官方缺省口径 450,550 格 0 缺失——独立检查 2026-12-07 实测）。保护性上限：按包围盒面积估计的格数超过 5000 万
 * （约整个湖北省 @res 12）时抛 `RangeError`，防止无意间枚举超大范围。
 * 展开后零面积（经度或纬度跨度为 0，如两端都是 ±180 的「零面积」环）的退化环返回
 * 空集，与官方一致；真实的小多边形（哪怕只有几平方米，res 14–15 的单元尺度）不受影响。
 */
export function polygonToCells(polygon: H3GeoJsonPolygon | H3Polygon, res: number): string[] {
  requireRes(res);
  const polys = geoJsonToPolygons(polygon);
  const found = new Set<bigint>();
  for (const poly of polys) {
    const outer = poly.outer;
    // 本多边形的包围盒与参考经度（环展开后的标架）
    let minLon = Infinity, maxLon = -Infinity, minLat = Infinity, maxLat = -Infinity;
    for (const [lon, lat] of outer) {
      if (lon < minLon) minLon = lon;
      if (lon > maxLon) maxLon = lon;
      if (lat < minLat) minLat = lat;
      if (lat > maxLat) maxLat = lat;
    }
    // 退化环（展开后零面积，例如两端都是 ±180 的「零面积」环 [[-180,55],[180,55],[180,65],[-180,65]]）
    // 返回空集，与官方一致（独立检查第三轮 G-I-11：修跨反子午线后这类环曾返回沿经线的一串格）。
    // 判定只认「经度跨度或纬度跨度为 0 / 鞋带面积为浮点噪声」——阈值不能取 m² 量级：res 14–15 的单元
    // 只有约 0.9–6.6 m²，真实的小多边形官方会给出所在单元（独立检查第四轮 G-I-13）。
    let ringArea2 = 0;
    for (let i = 0; i < outer.length; i++) {
      const a = outer[i];
      const d = outer[(i + 1) % outer.length];
      ringArea2 += a[0] * d[1] - d[0] * a[1];
    }
    if (maxLon - minLon === 0 || maxLat - minLat === 0 || Math.abs(ringArea2) < 1e-18) continue;
    const refLon = (minLon + maxLon) / 2;
    const centerLat = (minLat + maxLat) / 2;
    // 种子经度须落在 (−180, 180]
    const seedLon = ((refLon + 180) % 360 + 360) % 360 - 180;
    const halfDiagKm = Math.hypot((maxLat - minLat) * 111.0, (maxLon - minLon) * 111.0 * Math.cos(centerLat * DEG)) / 2;
    const holes = poly.holes ?? [];
    // 粗筛容差 ≥ 1.5 个单元外接半径（与多边形相交的格，其中心最远离多边形约一个外接半径）
    const tol = 0.01 + (1.5 * AVG_EDGE_LENGTH_KM[res]) / 111.0;
    const localMinLon = minLon - tol, localMaxLon = maxLon + tol, localMinLat = minLat - tol, localMaxLat = maxLat + tol;
    // 保护性上限：按包围盒面积估计的格数（不是算法限制，只是防止无意间枚举超大范围）
    const boxKm2 = ((maxLat - minLat) * 111.0) * ((maxLon - minLon) * 111.0 * Math.cos(centerLat * DEG));
    if (boxKm2 / AVG_HEX_AREA_KM2[res] > POLYGON_TO_CELLS_MAX_ESTIMATE) {
      throw new RangeError(`H3: polygonToCells 范围过大（res ${res} 下估计超过 ${POLYGON_TO_CELLS_MAX_ESTIMATE} 格），请降低分辨率或拆分多边形`);
    }
    // 精确判定（与 2026-12-06 第五轮之前的实现逐格相同）：粗筛后做「中心在内 / 任一顶点在内 / 边界与多边形边相交」
    const accept = (c: bigint): void => {
      const cellStr = formatCell(c);
      const center = cellToLatLng(cellStr);
      // 格中心经度变换到环的标架（跨反子午线时 ±360°）
      const clon = lonNear(center.lon, refLon);
      // 先用包围盒粗筛（跳过算边界的开销）
      if (clon < localMinLon || clon > localMaxLon || center.lat < localMinLat || center.lat > localMaxLat) return;
      const boundary = cellToBoundary(cellStr).map(([lat, lon]) => [lat, lonNear(lon, refLon)] as [number, number]);
      // 中心在多边形内、任一顶点在多边形内、或边界与多边形边相交
      let inside = pointInRing(clon, center.lat, outer);
      if (!inside) for (const b of boundary) if (pointInRing(b[1], b[0], outer)) { inside = true; break; }
      if (!inside) {
        outerLoop: for (let i = 0; i < outer.length; i++) {
          const a = outer[i];
          const d = outer[(i + 1) % outer.length];
          for (let v = 0; v < boundary.length; v++) {
            const p = boundary[v];
            const q = boundary[(v + 1) % boundary.length];
            if (segmentsIntersect([a[0], a[1]], [d[0], d[1]], [p[1], p[0]], [q[1], q[0]])) { inside = true; break outerLoop; }
          }
        }
      }
      if (!inside) return;
      // 洞：中心在洞内（且不是洞边界顶点所在格）则剔除
      for (const h of holes) {
        // 洞顶点经度先归一到 (−180, 180]（环展开后可能 > 180°）
        if (pointInRing(clon, center.lat, h) && !h.some((hv) => latLngToCell(hv[1], ((hv[0] + 180) % 360 + 360) % 360 - 180, res) === cellStr)) return;
      }
      found.add(c);
    };
    // 候选枚举。小多边形（目标分辨率的 k 盘半径 ≤ 707）：以包围盒中心格为种子展开单个 k 盘，结果与以前逐格相同。
    const diskK = Math.ceil(halfDiagKm / AVG_EDGE_LENGTH_KM[res]) + 1;
    if (diskK <= POLYGON_DISK_MAX_K) {
      for (const c of gridDisk(latLngToCell(centerLat, seedLon, res), diskK)) accept(BigInt('0x' + c));
      continue;
    }
    // 大多边形：由粗到细。单元中心（纬度、环标架下的经度）
    const centerOf = (v: bigint, level: number): [number, number] => {
      indexToFaceIjk(v, fijkScratch);
      faceIjkToLatLng(fijkScratch, level, vecScratch);
      return [vecScratch[0], lonNear(vecScratch[1], refLon)];
    };
    const inBox = (lat: number, lon: number, tolDeg: number): boolean =>
      lon >= minLon - tolDeg && lon <= maxLon + tolDeg && lat >= minLat - tolDeg && lat <= maxLat + tolDeg;
    // 中间层剪枝容差：目标层的候选（中心在包围盒外扩 tol 内）的中心都落在其祖先单元的外接圆内，
    // 祖先单元的外接半径 < 3 个该层平均边长，所以祖先中心离包围盒超过 tol + 3·边长 的整支子树都可剪掉
    const pruneTol = (level: number): number => tol + (3 * AVG_EDGE_LENGTH_KM[level]) / 111.0;
    // 粗分辨率：覆盖「扩展包围盒」的 k 盘半径（按平均边长估，×1.3 留出单元偏小处的余量）不超过 60
    const coarseDiskK = (level: number): number =>
      Math.ceil((1.3 * (halfDiagKm + 1.5 * pruneTol(level) * 111.0)) / AVG_EDGE_LENGTH_KM[level]) + 1;
    let coarse = res;
    while (coarse > 0 && coarseDiskK(coarse) > 60) coarse--;
    let level: bigint[] = [];
    for (const c of gridDisk(latLngToCell(centerLat, seedLon, coarse), coarseDiskK(coarse))) {
      const v = BigInt('0x' + c);
      const [lat, lon] = centerOf(v, coarse);
      if (inBox(lat, lon, pruneTol(coarse))) level.push(v);
    }
    // 逐级向下细化：子单元中心离扩展包围盒太远的整支剪掉；最后一层直接用目标分辨率的粗筛容差
    for (let l = coarse + 1; l <= res; l++) {
      const tolDeg = l === res ? tol : pruneTol(l);
      const next: bigint[] = [];
      for (const p of level) {
        for (const child of childrenBig(p, l)) {
          const [lat, lon] = centerOf(child, l);
          if (inBox(lat, lon, tolDeg)) next.push(child);
        }
      }
      level = next;
    }
    for (const c of level) accept(c);
  }
  return Array.from(found).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)).map(formatCell);
}

// ── 聚合与线段合并 ───────────────────────────────────────────────────────────
/**
 * 点聚合：按 cell 统计 count / sum / mean / max，结果按 cell 升序（确定性）。
 * weightFn 缺省取点的 `value`（再缺省为 1）。
 */
export function aggregatePointsH3(
  points: ReadonlyArray<H3Point>,
  res: number,
  weightFn?: (point: H3Point, index: number) => number,
): H3Aggregate[] {
  requireRes(res);
  const map = new Map<string, { count: number; sum: number; max: number }>();
  for (let idx = 0; idx < points.length; idx++) {
    const p = points[idx];
    if (!p || typeof p.lat !== 'number' || typeof p.lon !== 'number') throw new TypeError('H3: 点必须是 { lon, lat }');
    const w = weightFn ? weightFn(p, idx) : p.value ?? 1;
    if (!Number.isFinite(w)) throw new RangeError('H3: 点权重必须是有限数');
    const cell = latLngToCell(p.lat, p.lon, res);
    let rec = map.get(cell);
    if (!rec) {
      rec = { count: 0, sum: 0, max: -Infinity };
      map.set(cell, rec);
    }
    rec.count++;
    rec.sum += w;
    if (w > rec.max) rec.max = w;
  }
  return Array.from(map.keys())
    .sort()
    .map((cell) => {
      const r = map.get(cell) as { count: number; sum: number; max: number };
      return { cell, count: r.count, sum: r.sum, mean: r.sum / r.count, max: r.max };
    });
}

/**
 * 把一组单元的六边形边合并去重为线段端点对（每段 6 个数 xyz xyz），经 `lonLatToXyz` 转为场景坐标。
 * 相邻单元共享的边只输出一次；端点按 1e-7° 量化后判等。
 */
export function cellsToLineSegments(cells: ReadonlyArray<string>, lonLatToXyz: LonLatToXyz): H3LineSegments {
  if (typeof lonLatToXyz !== 'function') throw new TypeError('H3: lonLatToXyz 必须是函数');
  const seen = new Set<string>();
  const out: number[] = [];
  const a = [0, 0, 0];
  const b = [0, 0, 0];
  const key = (lat: number, lon: number): string => `${Math.round(lat * 1e7)},${Math.round(lon * 1e7)}`;
  for (const c of cells) {
    const verts = cellToBoundary(c);
    for (let i = 0; i < verts.length; i++) {
      const p = verts[i];
      const q = verts[(i + 1) % verts.length];
      const kp = key(p[0], p[1]);
      const kq = key(q[0], q[1]);
      if (kp === kq) continue;
      const edgeKey = kp < kq ? `${kp}|${kq}` : `${kq}|${kp}`;
      if (seen.has(edgeKey)) continue;
      seen.add(edgeKey);
      lonLatToXyz(p[1], p[0], a);
      lonLatToXyz(q[1], q[0], b);
      out.push(a[0], a[1], a[2], b[0], b[1], b[2]);
    }
  }
  return { positions: Float64Array.from(out), count: out.length / 6 };
}

// ── H3 公开规范常量（h3js/h3，Apache-2.0；数值与 h3-js 4.5.0 的静态数据段一致） ──────────
/** 20 个二十面体面心的单位向量 [x, y, z]。 */
export const FACE_CENTERS: ReadonlyArray<readonly [number, number, number]> = [
  [0.21993077914046061, 0.65836917802749961, 0.71984753789261824],
  [-0.21392348345014209, 0.14781718295507029, 0.9656017935214205],
  [0.1092625278784797, -0.48119515728732098, 0.86977751212872534],
  [0.74285673015867915, -0.35939416782780281, 0.56480059365170332],
  [0.81125347091409694, 0.34489532376393839, 0.47213877364139301],
  [-0.1055498149613921, 0.97944572964114129, 0.17188746100093649],
  [-0.8075407579970092, 0.15335524858988181, 0.56952619948826877],
  [-0.28461480697879071, -0.86440809726542056, 0.41447925524735391],
  [0.74056214738544823, -0.66732995645655235, -0.078983764632673703],
  [0.85123039864742933, 0.47223437885826808, -0.2289137388687808],
  [-0.74056214738544812, 0.66732995645655235, 0.078983764632673703],
  [-0.85123039864742922, -0.47223437885826819, 0.2289137388687808],
  [0.1055498149613919, -0.97944572964114129, -0.17188746100093649],
  [0.8075407579970092, -0.15335524858988189, -0.56952619948826877],
  [0.28461480697879082, 0.86440809726542045, -0.41447925524735391],
  [-0.74285673015867915, 0.3593941678278027, -0.56480059365170332],
  [-0.81125347091409705, -0.34489532376393822, -0.47213877364139301],
  [-0.21993077914046069, -0.65836917802749961, -0.71984753789261824],
  [0.213923483450142, -0.1478171829550704, -0.9656017935214205],
  [-0.10926252787847961, 0.48119515728732098, -0.86977751212872534],
];
/** 各面 i 轴（局部平面 +x）相对真北的方位角（弧度，顺时针）。 */
export const FACE_AXIS_AZIMUTH: ReadonlyArray<number> = [5.6199582685239395,5.7603390817141875,0.78021365439343004,0.43046936397999991,6.1302691233351112,2.6928777065306431,2.9829630034772441,3.5329120027901411,3.494305004259568,3.0032141694995382,5.9304729565098118,0.13837848409025486,0.44871494705915038,0.15862965011254937,5.8918659579792383,2.7111232896097932,3.2945088374342681,3.8048196922454398,3.6644388790551923,2.3613789991963632];
/** 查找表的线性内存视图：下标 29 + face·27 + i·9 + j·3 + k（坐标可为 ±2，越界槽按官方内存布局读取）→ 基础单元号。 */
export const FACE_IJK_TO_BASE_CELL: ReadonlyArray<number> = [19,0,0,0,0,0,0,18,0,0,0,2,0,-1,19,0,0,0,0,0,0,19,0,0,0,1,0,0,0,16,18,24,33,30,32,49,48,50,8,5,10,22,16,18,41,33,30,4,0,2,15,8,5,31,22,16,2,6,14,10,11,17,24,23,25,0,1,9,5,2,6,18,10,11,4,3,7,8,0,1,16,5,2,7,21,38,9,19,34,14,20,36,3,13,29,1,7,21,6,9,19,4,12,26,0,3,13,2,1,7,26,42,58,29,43,62,38,47,64,12,28,44,13,26,42,21,29,43,4,15,31,3,12,28,7,13,26,31,41,49,44,53,61,58,65,75,15,22,33,28,31,41,42,44,53,4,8,16,12,15,22,26,28,31,50,48,49,32,30,33,24,18,16,70,67,66,52,50,48,37,32,30,83,87,85,74,70,67,57,52,50,25,23,24,17,11,10,14,6,2,45,39,37,35,25,23,27,17,11,63,59,57,56,45,39,46,35,25,36,20,14,34,19,9,38,21,7,55,40,27,54,36,20,51,34,19,72,60,46,73,55,40,71,54,36,64,47,38,62,43,29,58,42,26,84,69,51,82,64,47,76,62,43,97,89,71,98,84,69,96,82,64,75,65,58,61,53,44,49,41,31,94,86,76,81,75,65,66,61,53,107,104,96,101,94,86,85,81,75,57,59,63,74,78,79,83,92,95,37,39,45,52,57,59,70,74,78,24,23,25,32,37,39,50,52,57,46,60,72,56,68,80,63,77,90,27,40,55,35,46,60,45,56,68,14,20,36,17,27,40,25,35,46,71,89,97,73,91,103,72,88,105,51,69,84,54,71,89,55,73,91,38,47,64,34,51,69,36,54,71,96,104,107,98,110,115,97,111,119,76,86,94,82,96,104,84,98,110,58,65,75,62,76,86,64,82,96,85,87,83,101,102,100,107,112,114,66,67,70,81,85,87,94,101,102,49,48,50,61,66,67,75,81,85,95,92,83,79,78,74,63,59,57,109,108,100,93,95,92,77,79,78,117,118,114,106,109,108,90,93,95,90,77,63,80,68,56,72,60,46,106,93,79,99,90,77,88,80,68,117,109,95,113,106,93,105,99,90,105,88,72,103,91,73,97,89,71,113,99,80,116,105,88,111,103,91,117,106,90,121,113,99,119,116,105,119,111,97,115,110,98,107,104,96,121,116,103,120,119,111,112,115,110,117,113,105,118,121,116,114,120,119,114,112,107,100,102,101,83,87,85,118,120,115,108,114,112,92,100,102,117,121,119,109,118,120,95,108];
/** 同一内存视图的第二列：该位置的逆时针旋转次数。 */
export const FACE_IJK_TO_BC_ROT: ReadonlyArray<number> = [0,0,0,18,1,0,0,1,1,0,19,0,1,-1,1,0,0,18,0,0,0,1,1,0,18,0,0,0,0,0,0,0,0,0,3,1,3,3,0,5,5,0,0,0,1,0,0,0,5,5,1,0,5,1,0,0,0,0,0,0,0,3,1,3,3,0,5,5,0,0,0,1,0,0,1,5,5,1,0,5,1,0,0,0,0,0,0,0,3,1,3,3,0,5,5,0,0,0,1,0,0,2,5,5,1,0,5,1,0,0,0,0,0,0,0,3,1,3,3,0,5,5,0,0,0,1,0,0,3,5,5,1,0,5,1,0,0,0,0,0,0,0,3,1,3,3,0,5,5,0,0,0,1,0,0,4,5,5,1,0,5,1,0,0,0,0,3,0,3,3,3,3,3,0,0,3,3,0,0,3,0,3,0,3,3,3,0,0,1,3,0,0,0,3,0,3,3,3,3,3,0,0,3,3,0,0,3,0,3,0,3,3,3,0,0,3,3,0,0,0,3,0,3,3,3,3,3,0,0,3,3,0,0,3,0,3,0,3,3,3,0,0,3,3,0,0,0,3,0,3,3,3,3,3,0,0,3,3,0,0,3,0,3,0,3,3,3,0,0,3,3,0,0,0,3,0,3,3,3,3,3,0,0,3,3,0,0,3,0,3,0,3,3,3,0,0,3,3,0,0,0,3,0,3,3,3,3,3,0,3,3,0,0,0,3,0,3,0,3,3,3,0,3,3,0,0,0,0,3,0,3,3,3,3,3,0,3,3,0,0,0,3,0,3,0,3,3,3,0,3,3,0,0,0,0,3,0,3,3,3,3,3,0,3,3,0,0,0,3,0,3,0,3,3,3,0,3,3,0,0,0,0,3,0,3,3,3,3,3,0,3,3,0,0,0,3,0,3,0,3,3,3,0,3,3,0,0,0,0,3,0,3,3,3,3,3,0,3,3,0,0,0,3,0,3,0,3,3,3,0,3,3,0,0,0,0,0,0,0,3,1,3,3,0,0,5,1,0,0,1,0,0,4,5,5,1,0,0,1,1,0,0,0,0,0,0,3,1,3,3,0,0,5,1,0,0,1,0,0,3,5,5,1,0,0,1,1,0,0,0,0,0,0,3,1,3,3,0,0,5,1,0,0,1,0,0,2,5,5,1,0,0,1,1,0,0,0,0,0,0,3,1,3,3,0,0,5,1,0,0,1,0,0,1,5,5,1,0,0,1,1,0,0,0,0,0,0,3,1,3,3,0,0,5,1,0,0,1,0,0,0,5,5,1,0,0,1,1];
/** 基础单元邻接表：下标 baseCell·7 + 方向（0 = 自身，1..6），127 = 五边形缺失的邻居。 */
export const BASE_CELL_NEIGHBORS: ReadonlyArray<number> = [0,1,5,2,4,3,8,1,7,6,9,0,3,2,2,6,10,11,0,1,5,3,13,1,7,4,12,0,4,127,15,8,3,0,12,5,2,18,10,8,0,16,6,14,11,17,1,9,2,7,21,9,19,3,13,1,8,5,22,16,4,0,15,9,19,14,20,1,7,6,10,11,24,23,5,2,18,11,17,23,25,2,6,10,12,28,13,26,4,15,3,13,26,21,29,3,12,7,14,127,17,27,9,20,6,15,22,28,31,4,8,12,16,18,33,30,8,5,22,17,11,14,6,35,25,27,18,24,30,32,5,10,16,19,34,20,36,7,21,9,20,14,19,9,40,27,36,21,38,19,34,13,29,7,22,16,41,33,15,8,31,23,24,11,10,39,37,25,24,127,32,37,10,23,18,25,23,17,11,45,39,35,26,42,29,43,12,28,13,27,40,35,46,14,20,17,28,31,42,44,12,15,26,29,43,38,47,13,26,21,30,32,48,50,16,18,33,31,41,44,53,15,22,28,32,30,24,18,52,50,37,33,30,49,48,22,16,41,34,19,38,21,54,36,51,35,46,45,56,17,27,25,36,20,34,19,55,40,54,37,39,52,57,24,23,32,38,127,34,51,29,47,21,39,37,25,23,59,57,45,40,27,36,20,60,46,55,41,49,53,61,22,33,31,42,58,43,62,28,44,26,43,62,47,64,26,42,29,44,53,58,65,28,31,42,45,39,35,25,63,59,56,46,60,56,68,27,40,35,47,38,43,29,69,51,64,48,49,30,33,67,66,50,49,127,61,66,33,48,41,50,48,32,30,70,67,52,51,69,54,71,38,47,34,52,57,70,74,32,37,50,53,61,65,75,31,41,44,54,71,55,73,34,51,36,55,40,54,36,72,60,73,56,68,63,77,35,46,45,57,59,74,78,37,39,52,58,127,62,76,44,65,42,59,63,78,79,39,45,57,60,72,68,80,40,55,46,61,53,49,41,81,75,66,62,43,58,42,82,64,76,63,127,56,45,79,59,77,64,47,62,43,84,69,82,65,58,53,44,86,76,75,66,67,81,85,49,48,61,67,66,50,48,87,85,70,68,56,60,46,90,77,80,69,51,64,47,89,71,84,70,67,52,50,83,87,74,71,89,73,91,51,69,54,72,127,73,55,80,60,88,73,91,72,88,54,71,55,74,78,83,92,52,57,70,75,65,61,53,94,86,81,76,86,82,96,58,65,62,77,63,68,56,93,79,90,78,74,59,57,95,92,79,79,78,63,59,93,95,77,80,68,72,60,99,90,88,81,85,94,101,61,66,75,82,96,84,98,62,76,64,83,127,74,70,100,87,92,84,69,82,64,97,89,98,85,87,101,102,66,67,81,86,76,75,65,104,96,94,87,83,102,100,67,70,85,88,72,91,73,99,80,105,89,97,91,103,69,84,71,90,77,80,68,106,93,99,91,73,89,71,105,88,103,92,83,78,74,108,100,95,93,79,90,77,109,95,106,94,86,81,75,107,104,101,95,92,79,78,109,108,93,96,104,98,110,76,86,82,97,127,98,84,103,89,111,98,110,97,111,82,96,84,99,80,105,88,106,90,113,100,102,83,87,108,114,92,101,102,107,112,81,85,94,102,101,87,85,114,112,100,103,91,97,89,116,105,111,104,107,110,115,86,94,96,105,88,103,91,113,99,116,106,93,99,90,117,109,113,107,127,101,94,115,104,112,108,100,95,92,118,114,109,109,108,93,95,117,118,106,110,98,104,96,119,111,115,111,97,110,98,116,103,119,112,107,102,101,120,115,114,113,99,116,105,117,106,121,114,112,100,102,118,120,108,115,110,107,104,120,119,112,116,103,119,111,113,105,121,117,127,109,118,113,121,106,118,120,108,114,117,121,109,119,111,115,110,121,116,120,120,115,114,112,121,119,118,121,116,120,119,117,113,118];
/** 基础单元邻接的旋转次数（与邻接表同下标）。 */
export const BASE_CELL_NEIGHBOR_ROT: ReadonlyArray<number> = [0,5,0,0,1,5,1,0,0,1,0,1,0,1,0,0,0,0,0,5,0,0,5,0,0,2,5,1,0,-1,1,0,3,4,2,0,0,1,0,1,0,1,0,0,0,3,5,5,0,0,0,0,0,0,5,0,0,5,0,0,0,5,1,0,0,1,3,0,0,1,0,0,1,3,0,0,1,0,3,3,3,0,0,0,0,5,0,0,3,5,1,0,0,1,0,1,0,1,0,-1,3,0,5,2,0,0,5,0,0,4,5,1,0,0,0,0,0,5,0,0,3,3,3,3,0,3,0,0,0,3,5,5,0,0,3,3,3,0,0,0,0,3,3,3,0,3,0,0,0,0,3,5,5,0,0,0,1,0,1,0,1,0,3,3,3,0,3,0,0,-1,3,0,5,2,0,0,0,0,3,0,0,3,0,0,0,0,0,5,0,0,3,0,0,0,3,3,0,0,1,0,1,0,1,0,0,1,3,0,0,1,0,3,3,3,0,0,0,0,0,0,0,0,5,0,0,3,3,3,3,0,3,0,0,1,3,0,0,1,0,3,3,3,3,0,3,0,0,3,0,3,0,3,0,0,0,3,0,0,3,0,3,0,0,0,3,3,0,-1,3,0,5,2,0,0,3,0,0,3,3,0,0,3,0,0,3,3,0,0,0,0,3,5,5,0,0,0,0,3,5,5,0,0,3,3,3,0,0,0,0,0,1,3,0,0,1,0,0,3,0,0,3,3,0,0,0,3,0,3,0,0,3,3,3,0,3,0,0,3,3,3,0,3,0,0,-1,3,0,5,2,0,0,0,0,3,0,0,3,0,3,0,0,0,3,3,0,0,3,0,3,0,3,0,3,3,3,0,0,0,0,0,3,0,3,0,3,0,0,3,0,0,3,3,0,3,3,3,0,0,3,0,0,0,3,0,3,0,0,-1,3,0,5,2,0,0,3,3,3,3,3,0,0,3,3,3,3,3,0,0,3,3,3,3,0,3,0,3,3,3,3,0,3,0,-1,3,0,5,2,0,0,0,0,3,0,0,3,0,3,3,3,0,3,0,0,3,0,0,0,3,3,0,3,0,0,3,3,0,0,3,3,3,0,0,0,0,3,0,0,3,3,0,0,0,3,0,0,3,3,0,0,0,3,0,3,0,0,-1,3,0,5,2,0,0,3,3,3,0,0,3,0,3,3,3,0,0,3,0,0,0,3,0,0,3,0,3,0,0,0,3,3,0,0,0,3,0,5,0,0,3,3,3,0,0,0,0,0,1,3,1,0,1,0,0,1,3,1,0,1,0,0,3,0,3,0,3,0,0,3,0,3,0,3,0,-1,3,0,5,2,0,0,0,3,0,0,3,3,0,0,0,3,0,3,0,0,3,0,0,3,3,0,0,3,3,3,3,3,0,0,0,0,3,0,5,0,0,3,3,3,3,3,0,0,0,0,0,0,0,1,0,3,3,3,0,0,0,0,0,0,3,0,5,0,0,5,0,0,5,5,0,0,0,3,0,0,3,3,0,0,0,0,0,0,1,0,0,0,3,0,3,0,0,-1,3,0,5,2,0,0,3,3,3,0,0,3,0,5,0,0,5,5,0,0,0,1,3,1,0,1,0,3,3,3,0,0,3,0,3,3,3,0,0,0,0,0,1,3,1,0,1,0,3,3,3,3,3,0,0,0,0,0,0,0,1,0,0,1,0,3,5,1,0,-1,3,0,5,2,0,0,5,0,0,5,5,0,0,0,1,0,4,5,1,0,3,3,3,0,0,0,0,0,0,3,0,5,0,0,0,0,3,0,5,0,0,0,1,0,2,5,1,0,0,0,0,0,0,1,0,0,1,3,1,0,1,0,5,0,0,5,5,0,0,-1,1,0,3,4,2,0,0,1,0,0,5,1,0,0,0,0,0,0,1,0,5,0,0,5,5,0,0,0,1,0,1,5,1];
/** 基础单元元数据 [face, i, j, k, isPentagon, cwFace, ccwFace]，下标 baseCell·7。 */
export const BASE_CELL_DATA: ReadonlyArray<number> = [1,1,0,0,0,0,0,2,1,1,0,0,0,0,1,0,0,0,0,0,0,2,1,0,0,0,0,0,0,2,0,0,1,-1,-1,1,1,1,0,0,0,0,1,0,0,1,0,0,0,2,0,0,0,0,0,0,0,1,0,0,0,0,0,2,0,1,0,0,0,0,1,0,1,0,0,0,0,1,0,1,1,0,0,0,3,1,0,0,0,0,0,3,1,1,0,0,0,0,11,2,0,0,1,2,6,4,1,0,0,0,0,0,0,0,0,0,0,0,0,6,0,1,0,0,0,0,0,0,0,1,0,0,0,2,0,1,1,0,0,0,7,0,0,1,0,0,0,2,0,0,1,0,0,0,0,1,1,0,0,0,0,6,0,0,1,0,0,0,10,2,0,0,1,1,5,6,0,0,0,0,0,0,3,0,0,0,0,0,0,11,1,0,0,0,0,0,4,1,1,0,0,0,0,3,0,1,0,0,0,0,0,0,1,1,0,0,0,4,0,0,0,0,0,0,5,0,1,0,0,0,0,0,0,1,0,0,0,0,7,0,1,0,0,0,0,11,1,1,0,0,0,0,7,0,0,0,0,0,0,10,1,0,0,0,0,0,12,2,0,0,1,3,7,6,1,0,1,0,0,0,7,1,0,1,0,0,0,4,0,0,1,0,0,0,3,0,0,1,0,0,0,3,0,1,1,0,0,0,4,0,1,0,0,0,0,6,1,0,0,0,0,0,11,0,0,0,0,0,0,8,0,0,1,0,0,0,5,0,0,1,0,0,0,14,2,0,0,1,0,9,5,0,0,0,0,0,0,12,1,0,0,0,0,0,10,1,1,0,0,0,0,4,0,1,1,0,0,0,12,1,1,0,0,0,0,7,1,0,0,0,0,0,11,0,1,0,0,0,0,10,0,0,0,0,0,0,13,2,0,0,1,4,8,10,0,0,1,0,0,0,11,0,0,1,0,0,0,9,0,1,0,0,0,0,8,0,1,0,0,0,0,6,2,0,0,1,11,15,8,0,0,0,0,0,0,9,0,0,1,0,0,0,14,1,0,0,0,0,0,5,1,0,1,0,0,0,16,0,1,1,0,0,0,8,1,0,1,0,0,0,5,1,0,0,0,0,0,12,0,0,0,0,0,0,7,2,0,0,1,12,16,12,0,1,0,0,0,0,10,0,1,0,0,0,0,9,0,0,0,0,0,0,13,1,0,0,0,0,0,16,0,0,1,0,0,0,15,0,1,1,0,0,0,15,0,1,0,0,0,0,16,0,1,0,0,0,0,14,1,1,0,0,0,0,13,1,1,0,0,0,0,5,2,0,0,1,10,19,8,1,0,0,0,0,0,14,0,0,0,0,0,0,9,1,0,1,0,0,0,14,0,0,1,0,0,0,17,0,0,1,0,0,0,12,0,0,1,0,0,0,16,0,0,0,0,0,0,17,0,1,1,0,0,0,15,0,0,1,0,0,0,16,1,0,1,0,0,0,9,1,0,0,0,0,0,15,0,0,0,0,0,0,13,0,0,0,0,0,0,8,2,0,0,1,13,17,13,0,1,0,0,0,0,17,1,0,1,0,0,0,19,0,1,0,0,0,0,14,0,1,0,0,0,0,19,0,1,1,0,0,0,17,0,1,0,0,0,0,13,0,0,1,0,0,0,17,0,0,0,0,0,0,16,1,0,0,0,0,0,9,2,0,0,1,14,18,15,1,0,1,0,0,0,15,1,0,0,0,0,0,18,0,1,1,0,0,0,18,0,0,1,0,0,0,19,0,0,1,0,0,0,17,1,0,0,0,0,0,19,0,0,0,0,0,0,18,0,1,0,0,0,0,18,1,0,1,0,0,0,19,2,0,0,1,-1,-1,19,1,0,0,0,0,0,18,0,0,0,0,0,0,19,1,0,1,0,0,0,18,1,0,0,0,0,0];
/** 跨面查找表：下标 face·20 + 组（5 / 10 / 15），每组 [新面, 平移i, 平移j, 平移k, 旋转次数]。 */
export const FACE_NEIGHBOR_TABLE: ReadonlyArray<number> = [0,0,0,0,0,4,2,0,2,1,1,2,2,0,5,5,0,2,2,3,1,0,0,0,0,0,2,0,2,1,2,2,2,0,5,6,0,2,2,3,2,0,0,0,0,1,2,0,2,1,3,2,2,0,5,7,0,2,2,3,3,0,0,0,0,2,2,0,2,1,4,2,2,0,5,8,0,2,2,3,4,0,0,0,0,3,2,0,2,1,0,2,2,0,5,9,0,2,2,3,5,0,0,0,0,10,2,2,0,3,14,2,0,2,3,0,0,2,2,3,6,0,0,0,0,11,2,2,0,3,10,2,0,2,3,1,0,2,2,3,7,0,0,0,0,12,2,2,0,3,11,2,0,2,3,2,0,2,2,3,8,0,0,0,0,13,2,2,0,3,12,2,0,2,3,3,0,2,2,3,9,0,0,0,0,14,2,2,0,3,13,2,0,2,3,4,0,2,2,3,10,0,0,0,0,5,2,2,0,3,6,2,0,2,3,15,0,2,2,3,11,0,0,0,0,6,2,2,0,3,7,2,0,2,3,16,0,2,2,3,12,0,0,0,0,7,2,2,0,3,8,2,0,2,3,17,0,2,2,3,13,0,0,0,0,8,2,2,0,3,9,2,0,2,3,18,0,2,2,3,14,0,0,0,0,9,2,2,0,3,5,2,0,2,3,19,0,2,2,3,15,0,0,0,0,16,2,0,2,1,19,2,2,0,5,10,0,2,2,3,16,0,0,0,0,17,2,0,2,1,15,2,2,0,5,11,0,2,2,3,17,0,0,0,0,18,2,0,2,1,16,2,2,0,5,12,0,2,2,3,18,0,0,0,0,19,2,0,2,1,17,2,2,0,5,13,0,2,2,3,19,0,0,0,0,15,2,0,2,1,18,2,2,0,5,14,0,2,2,3];
/** 面邻接分组号：下标 fromFace·20 + toFace（1/2/3，−1 = 不相邻）。 */
export const FACE_NEIGHBORS_INDEX: ReadonlyArray<number> = [0,2,-1,-1,1,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,0,2,-1,-1,-1,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,0,2,-1,-1,-1,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,0,2,-1,-1,-1,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,2,-1,-1,1,0,-1,-1,-1,-1,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,3,-1,-1,-1,-1,0,-1,-1,-1,-1,1,-1,-1,-1,2,-1,-1,-1,-1,-1,-1,3,-1,-1,-1,-1,0,-1,-1,-1,2,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,3,-1,-1,-1,-1,0,-1,-1,-1,2,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,3,-1,-1,-1,-1,0,-1,-1,-1,2,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,3,-1,-1,-1,-1,0,-1,-1,-1,2,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,2,-1,-1,-1,0,-1,-1,-1,-1,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,2,-1,-1,-1,0,-1,-1,-1,-1,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,2,-1,-1,-1,0,-1,-1,-1,-1,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,2,-1,-1,-1,0,-1,-1,-1,-1,3,-1,-1,-1,-1,-1,-1,2,-1,-1,-1,1,-1,-1,-1,-1,0,-1,-1,-1,-1,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,3,-1,-1,-1,-1,0,1,-1,-1,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,3,-1,-1,-1,2,0,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,3,-1,-1,-1,2,0,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,3,-1,-1,-1,2,0,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,3,1,-1,-1,2,0];
/** 各分辨率单面的坐标和容量上限（奇数分辨率项不用，Class III 按 res+1 处理）。 */
export const MAX_COORD_SUM: ReadonlyArray<number> = [2,-1,14,-1,98,-1,686,-1,4802,-1,33614,-1,235298,-1,1647086,-1,11529602];
/** 7^(res/2) 缩放系数。 */
export const SCALE_BY_RES: ReadonlyArray<number> = [1,-1,7,-1,49,-1,343,-1,2401,-1,16807,-1,117649,-1,823543,-1,5764801];
/** Class II（偶数分辨率）数字邻居表：下标 digit·7 + 方向 → 新数字；随后 49 项为对应旋转量。 */
export const DIGIT_NEIGHBOR_CW: ReadonlyArray<number> = [0,1,2,3,4,5,6,1,2,3,4,5,6,0,2,3,4,5,6,0,1,3,4,5,6,0,1,2,4,5,6,0,1,2,3,5,6,0,1,2,3,4,6,0,1,2,3,4,5,0,0,0,0,0,0,0,0,1,0,3,0,1,0,0,0,2,2,0,0,6,0,3,2,3,0,0,0,0,0,0,0,4,5,4,0,1,0,0,5,5,0,0,0,6,0,4,0,6];
/** Class III（奇数分辨率）数字邻居表，布局同上。 */
export const DIGIT_NEIGHBOR_CCW: ReadonlyArray<number> = [0,1,2,3,4,5,6,1,4,3,6,5,2,0,2,3,1,4,6,0,5,3,6,4,5,0,1,2,4,5,6,0,2,3,1,5,2,0,1,3,6,4,6,0,5,2,1,4,3,0,0,0,0,0,0,0,0,1,0,1,0,5,0,0,0,2,3,0,0,2,0,1,3,3,0,0,0,0,0,0,0,4,4,6,0,5,0,0,4,5,0,0,0,2,0,6,0,6];
/** areNeighborCells 的快速路径：同父时与数字 d 相邻的两个数字之一。 */
export const DIGIT_NEIGHBOR_A: ReadonlyArray<number> = [0,3,6,2,5,1,4];
/** 同上，另一个相邻数字。 */
export const DIGIT_NEIGHBOR_B: ReadonlyArray<number> = [0,5,3,1,6,4,2];
/** 各分辨率六边形平均面积（km²），公开数值。 */
export const AVG_HEX_AREA_KM2: ReadonlyArray<number> = [4357449.4160783831,609788.44179413316,86801.780398997202,12393.43465508816,1770.3476544913069,252.90385818194491,36.129062164412453,5.1612933597171908,0.73732759759441768,0.1053325134272067,0.01504750190766435,0.002149643129451879,0.00030709187563160602,0.000043870267947282958,0.0000062671811353243126,8.9531159076057898e-7];
/** 各分辨率六边形平均面积（m²），公开数值。 */
export const AVG_HEX_AREA_M2: ReadonlyArray<number> = [4357449416078.3901,609788441794.13391,86801780398.997314,12393434655.088181,1770347654.4913089,252903858.1819452,36129062.164412498,5161293.3597171977,737327.5975944188,105332.5134272069,15047.501907664369,2149.643129451882,307.09187563160629,43.870267947283011,6.2671811353243223,0.8953115907605802];
/** 各分辨率六边形平均边长（km），公开数值。 */
export const AVG_EDGE_LENGTH_KM: ReadonlyArray<number> = [1281.2560109999999,483.05683909999999,182.5129565,68.979221789999997,26.07175968,9.8540909899999996,3.7245326670000001,1.406475763,0.53141400999999999,0.200786148,0.075863783000000004,0.028663897000000001,0.010830187999999999,0.0040920100000000001,0.0015460999999999999,0.00058416900000000005];
/** 各分辨率六边形平均边长（m），公开数值。 */
export const AVG_EDGE_LENGTH_M: ReadonlyArray<number> = [1281256.0109999999,483056.83909999998,182512.9565,68979.221789999996,26071.759679999999,9854.0909900000006,3724.5326669999999,1406.4757629999999,531.41401010000004,200.78614759999999,75.863782869999994,28.663897479999999,10.830187840000001,4.0920104730000002,1.5460996570000001,0.58416862999999997];

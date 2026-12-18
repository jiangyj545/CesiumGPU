/**
 * ImplicitTiling – 3D Tiles 1.1 隐式瓦片（implicit tiling）纯函数：模板 URL、坐标/莫顿序、
 * 包围体细分与几何误差。
 *
 * 规范依据（CesiumGS/3d-tiles `specification/ImplicitTiling/README.adoc` 与 `AVAILABILITY.adoc`，
 * 2026-12-18 对照 main 核实）：
 * - 细分方案 `QUADTREE`（每层 4 子，仅切 x/y）或 `OCTREE`（每层 8 子，切 x/y/z）。
 * - 坐标 `(level, x, y [, z])` 从隐式根瓦片起算、0 起；box：x/y/z 沿包围盒 +x/+y/+z 半轴；
 *   region：x = 西→东（经度）、y = 南→北（纬度）、z = 下→上（高度）。
 * - `childIndex`（0..N−1）= (x & 1) | ((y & 1) << 1) | ((z & 1) << 2)；
 *   莫顿序 `interleaveBits`：2D 时 x 在偶数位、y 在奇数位；3D 时 x 在 3i、y 在 3i+1、z 在 3i+2。
 * - 可用性位下标 `levelOffset + mortonIndex`，`levelOffset = (N^level − 1) / (N − 1)`；
 *   子树内节点总数 `(N^subtreeLevels − 1)/(N − 1)`，子子树数 `N^subtreeLevels`。
 * - 模板 URI 占位符 `{level}` `{x}` `{y}`（八叉树另需 `{z}`）；规范建议**从根包围体直接按层计算**
 *   子瓦片包围体而非逐级细分以减小浮点误差（`deriveBoundingVolume` 即该口径）。
 * - 子瓦片 `geometricError` = 父 / 2；sphere 包围体不允许隐式细分（规范显式禁止）。
 */

/** 隐式细分方案。 */
export type SubdivisionScheme = 'QUADTREE' | 'OCTREE';

/** 隐式瓦片坐标（level 相对隐式根瓦片，0 起；QUADTREE 无 z）。 */
export interface TileCoordinates {
  level: number;
  x: number;
  y: number;
  z?: number;
}

/** 3D Tiles 包围体（tileset.json 原样结构）：box 12 数 / sphere 4 数 / region 6 数。 */
export interface BoundingVolume {
  box?: readonly number[];
  sphere?: readonly number[];
  region?: readonly number[];
}

/** 每个父瓦片的子瓦片数（QUADTREE = 4，OCTREE = 8）。 */
export function branchingFactor(scheme: SubdivisionScheme): number {
  if (scheme === 'QUADTREE') return 4;
  if (scheme === 'OCTREE') return 8;
  throw new Error(`ImplicitTiling: unknown subdivisionScheme ${JSON.stringify(scheme)} (expected QUADTREE or OCTREE)`);
}

function isInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value);
}

function validateScheme(scheme: unknown): asserts scheme is SubdivisionScheme {
  if (scheme !== 'QUADTREE' && scheme !== 'OCTREE') {
    throw new Error(`ImplicitTiling: unknown subdivisionScheme ${JSON.stringify(scheme)} (expected QUADTREE or OCTREE)`);
  }
}

function validateLevel(level: number, what: string): void {
  if (!isInteger(level) || level < 0) {
    throw new Error(`ImplicitTiling: ${what} level must be a non-negative integer (got ${level})`);
  }
  // 2^level 须在安全整数内：QUADTREE 坐标位宽 2×level、OCTREE 3×level，均 ≤ 52 位
  if (level > 26) {
    throw new Error(`ImplicitTiling: ${what} level ${level} is too deep to index exactly`);
  }
}

function validateCoordinates(coords: TileCoordinates, scheme: SubdivisionScheme, what: string): void {
  validateScheme(scheme);
  const { level, x, y, z } = coords;
  validateLevel(level, what);
  for (const [name, value] of [['x', x], ['y', y]] as const) {
    if (!isInteger(value) || value < 0 || value >= 2 ** level) {
      throw new Error(`ImplicitTiling: ${what} ${name}=${value} out of range for level ${level} (expected 0..${2 ** level - 1})`);
    }
  }
  if (scheme === 'OCTREE') {
    if (!isInteger(z) || z < 0 || z >= 2 ** level) {
      throw new Error(`ImplicitTiling: ${what} z=${z} out of range for level ${level} (expected 0..${2 ** level - 1})`);
    }
  }
}

/** 子树内节点总数 `(N^subtreeLevels − 1) / (N − 1)`（AVAILABILITY.adoc）。 */
export function subtreeNodeCount(subtreeLevels: number, scheme: SubdivisionScheme): number {
  const n = branchingFactor(scheme);
  if (!isInteger(subtreeLevels) || subtreeLevels < 0) {
    throw new Error(`ImplicitTiling: subtreeLevels must be a non-negative integer (got ${subtreeLevels})`);
  }
  const bits = scheme === 'OCTREE' ? 3 * subtreeLevels : 2 * subtreeLevels;
  if (bits > 53) {
    throw new Error(`ImplicitTiling: subtreeLevels ${subtreeLevels} is too large for an exact node count`);
  }
  const total = 2 ** bits; // N^subtreeLevels
  return (total - 1) / (n - 1);
}

/** 子子树根数 `N^subtreeLevels`（childSubtreeAvailability 位流长度）。 */
export function childSubtreeCount(subtreeLevels: number, scheme: SubdivisionScheme): number {
  branchingFactor(scheme); // 校验方案
  if (!isInteger(subtreeLevels) || subtreeLevels < 0) {
    throw new Error(`ImplicitTiling: subtreeLevels must be a non-negative integer (got ${subtreeLevels})`);
  }
  const bits = scheme === 'OCTREE' ? 3 * subtreeLevels : 2 * subtreeLevels;
  if (bits > 53) {
    throw new Error(`ImplicitTiling: subtreeLevels ${subtreeLevels} is too large for an exact subtree count`);
  }
  return 2 ** bits;
}

/**
 * 莫顿（Z-order）索引：2D 时 `z === undefined` → interleaveBits(x, y)；3D 传 z。
 * 规范例：quad interleaveBits(0b11, 0b00) = 0b0101；oct interleaveBits(0b001, 0b010, 0b100) = 0b100010001。
 */
export function mortonIndex(x: number, y: number, z?: number): number {
  for (const [name, value] of [['x', x], ['y', y], ['z', z]] as const) {
    if (value === undefined) continue;
    if (!isInteger(value) || value < 0) {
      throw new Error(`ImplicitTiling: mortonIndex ${name} must be a non-negative integer (got ${value})`);
    }
  }
  const dims = z === undefined ? 2 : 3;
  const maxCoord = Math.max(x, y, z ?? 0);
  const bitsNeeded = maxCoord === 0 ? 0 : Math.floor(Math.log2(maxCoord)) + 1;
  if (bitsNeeded * dims > 53) {
    throw new Error(
      `ImplicitTiling: mortonIndex coordinates are too large for an exact result ` +
        `(${dims}D interleave needs ${bitsNeeded * dims} bits)`
    );
  }
  let result = 0;
  let bitPos = 0;
  let a = x;
  let b = y;
  let c = z ?? 0;
  while (a > 0 || b > 0 || c > 0) {
    if (a % 2 === 1) result += 2 ** (dims * bitPos);
    if (b % 2 === 1) result += 2 ** (dims * bitPos + 1);
    if (dims === 3 && c % 2 === 1) result += 2 ** (dims * bitPos + 2);
    a = Math.floor(a / 2);
    b = Math.floor(b / 2);
    c = Math.floor(c / 2);
    bitPos++;
  }
  return result;
}

/**
 * 瓦片 / 内容可用性位流下标：`levelOffset + mortonIndex`，`levelOffset = (N^level − 1) / (N − 1)`。
 * 子子树可用性位流无层偏移，直接用 `mortonIndex(x, y[, z])`。
 */
export function availabilityIndex(coords: TileCoordinates, scheme: SubdivisionScheme): number {
  validateCoordinates(coords, scheme, 'availabilityIndex');
  const { level, x, y, z } = coords;
  const levelOffset = subtreeNodeCount(level, scheme);
  const morton = scheme === 'OCTREE' ? mortonIndex(x, y, z) : mortonIndex(x, y);
  return levelOffset + morton;
}

/**
 * 由父瓦片坐标与子序号（0..N−1）得到子瓦片坐标：
 * `childX = 2·parentX + (childIndex & 1)`、`childY = 2·parentY + ((childIndex >> 1) & 1)`、
 * 八叉树 `childZ = 2·parentZ + ((childIndex >> 2) & 1)`（同 CesiumJS `ImplicitTileCoordinates.getChildCoordinates`）。
 */
export function childCoordinates(
  parent: TileCoordinates,
  childIndex: number,
  scheme: SubdivisionScheme
): TileCoordinates {
  validateCoordinates(parent, scheme, 'childCoordinates');
  const n = branchingFactor(scheme);
  if (!isInteger(childIndex) || childIndex < 0 || childIndex >= n) {
    throw new Error(`ImplicitTiling: childIndex ${childIndex} out of range (expected 0..${n - 1} for ${scheme})`);
  }
  const level = parent.level + 1;
  const x = 2 * parent.x + (childIndex % 2);
  const y = 2 * parent.y + (Math.floor(childIndex / 2) % 2);
  if (scheme === 'OCTREE') {
    const z = 2 * (parent.z ?? 0) + (Math.floor(childIndex / 4) % 2);
    return { level, x, y, z };
  }
  return { level, x, y };
}

/** 子瓦片几何误差 = 父 / 2（ImplicitTiling 细分规则）。 */
export function childGeometricError(parentGeometricError: number): number {
  if (typeof parentGeometricError !== 'number' || !Number.isFinite(parentGeometricError) || parentGeometricError < 0) {
    throw new Error(`ImplicitTiling: parent geometricError must be a finite non-negative number (got ${parentGeometricError})`);
  }
  return parentGeometricError / 2;
}

/**
 * 从根包围体**直接**推导指定 (level, x, y [, z]) 的包围体（规范建议口径，避免逐级细分的浮点累积误差）。
 *
 * - box = `[cx, cy, cz, hx(3), hy(3), hz(3)]`（中心 + 三条半轴向量）：
 *   子中心 = `根中心 + hx·mx + hy·my + hz·mz`，`m_d = −1 + (2·i_d + 1)/2^level`；
 *   半轴按 `2^-level` 缩放（QUADTREE 的 z 半轴不缩）；同 CesiumJS `deriveBoundingBox`。
 * - region = `[west, south, east, north, minHeight, maxHeight]`（弧度 / 米）：
 *   经、纬各切 `2^level` 份；octree 再把高度切 `2^level` 份（quadtree 高度不变）；同 `deriveBoundingRegion`
 *   （不跨 ±π 归一化；只有根 region 跨反子午线时才会与 CesiumJS 有差异）。
 * - sphere 不支持隐式细分 → 抛错。
 */
export function deriveBoundingVolume(
  root: BoundingVolume,
  coords: TileCoordinates,
  scheme: SubdivisionScheme
): BoundingVolume {
  validateScheme(scheme);
  validateCoordinates(coords, scheme, 'deriveBoundingVolume');
  const hasBox = root.box !== undefined;
  const hasRegion = root.region !== undefined;
  const hasSphere = root.sphere !== undefined;
  if (hasSphere) {
    throw new Error('ImplicitTiling: sphere bounding volumes cannot be subdivided (spec disallows implicit tiling on spheres)');
  }
  const count = (hasBox ? 1 : 0) + (hasRegion ? 1 : 0);
  if (count !== 1) {
    throw new Error('ImplicitTiling: bounding volume must define exactly one of box / region');
  }
  const { level, x, y } = coords;
  const isOctree = scheme === 'OCTREE';
  const z = coords.z ?? 0;
  const scale = 2 ** -level;

  if (root.box !== undefined) {
    const box = root.box;
    if (box.length !== 12 || box.some((v) => typeof v !== 'number' || !Number.isFinite(v))) {
      throw new Error('ImplicitTiling: boundingVolume.box must be an array of 12 finite numbers');
    }
    const mx = -1 + (2 * x + 1) * scale;
    const my = -1 + (2 * y + 1) * scale;
    const mz = isOctree ? -1 + (2 * z + 1) * scale : 0;
    const hx0 = box[3], hx1 = box[4], hx2 = box[5];
    const hy0 = box[6], hy1 = box[7], hy2 = box[8];
    const hz0 = box[9], hz1 = box[10], hz2 = box[11];
    const zScale = isOctree ? scale : 1;
    return {
      box: [
        box[0] + hx0 * mx + hy0 * my + hz0 * mz,
        box[1] + hx1 * mx + hy1 * my + hz1 * mz,
        box[2] + hx2 * mx + hy2 * my + hz2 * mz,
        hx0 * scale, hx1 * scale, hx2 * scale,
        hy0 * scale, hy1 * scale, hy2 * scale,
        hz0 * zScale, hz1 * zScale, hz2 * zScale,
      ],
    };
  }

  const region = root.region!;
  if (region.length !== 6 || region.some((v) => typeof v !== 'number' || !Number.isFinite(v))) {
    throw new Error('ImplicitTiling: boundingVolume.region must be an array of 6 finite numbers');
  }
  const [west, south, east, north, minHeight, maxHeight] = region;
  if (west > east || south > north || minHeight > maxHeight) {
    throw new Error('ImplicitTiling: boundingVolume.region must satisfy west <= east, south <= north, minHeight <= maxHeight');
  }
  const width = (east - west) * scale;
  const height = (north - south) * scale;
  const childWest = west + x * width;
  const childSouth = south + y * height;
  let childMinHeight = minHeight;
  let childMaxHeight = maxHeight;
  if (isOctree) {
    const thickness = (maxHeight - minHeight) * scale;
    childMinHeight = minHeight + z * thickness;
    childMaxHeight = childMinHeight + thickness;
  }
  return {
    region: [childWest, childSouth, childWest + width, childSouth + height, childMinHeight, childMaxHeight],
  };
}

/**
 * 把父包围体细分到第 `childIndex` 个子瓦片（0..N−1）。
 * 等价于 `deriveBoundingVolume(parent, { level: 1, x: childIndex & 1, y: (childIndex >> 1) & 1, z: (childIndex >> 2) & 1 }, scheme)`。
 * 注意：多级深度的精确定位建议直接对根调用 `deriveBoundingVolume`（规范推荐）。
 */
export function subdivideBoundingVolume(
  parent: BoundingVolume,
  childIndex: number,
  scheme: SubdivisionScheme
): BoundingVolume {
  validateScheme(scheme);
  const n = branchingFactor(scheme);
  if (!isInteger(childIndex) || childIndex < 0 || childIndex >= n) {
    throw new Error(`ImplicitTiling: childIndex ${childIndex} out of range (expected 0..${n - 1} for ${scheme})`);
  }
  const x = childIndex % 2;
  const y = Math.floor(childIndex / 2) % 2;
  const z = scheme === 'OCTREE' ? Math.floor(childIndex / 4) % 2 : undefined;
  return deriveBoundingVolume(parent, { level: 1, x, y, z }, scheme);
}

/**
 * 模板 URL 展开：替换 `{level}` `{x}` `{y}`，`z` 有值时替换 `{z}`。
 * 规范：QUADTREE 模板不带 `{z}`；若模板里出现 `{z}` 而调用方未给 z，则原样保留（同 CesiumJS，不静默改 0）。
 * 其它占位符（如 `{feature}`）原样保留。
 */
export function expandTileTemplate(uri: string, coords: TileCoordinates): string {
  if (typeof uri !== 'string') {
    throw new Error('ImplicitTiling: template uri must be a string');
  }
  const { level, x, y, z } = coords;
  if (!isInteger(level) || level < 0) {
    throw new Error(`ImplicitTiling: template level must be a non-negative integer (got ${level})`);
  }
  if (!isInteger(x) || x < 0) {
    throw new Error(`ImplicitTiling: template x must be a non-negative integer (got ${x})`);
  }
  if (!isInteger(y) || y < 0) {
    throw new Error(`ImplicitTiling: template y must be a non-negative integer (got ${y})`);
  }
  let result = uri
    .split('{level}').join(String(level))
    .split('{x}').join(String(x))
    .split('{y}').join(String(y));
  if (z !== undefined) {
    if (!isInteger(z) || z < 0) {
      throw new Error(`ImplicitTiling: template z must be a non-negative integer (got ${z})`);
    }
    result = result.split('{z}').join(String(z));
  }
  return result;
}

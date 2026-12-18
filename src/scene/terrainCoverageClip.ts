/**
 * 祖先回退重叠裁剪（2026-11-30）。
 *
 * 背景：`TerrainLayer._buildRenderSet` 对没有 mesh 的选中瓦片走「最近已缓存祖先」整块
 * 回退（最多 `MAX_FALLBACK_LEVELS` 级），粗祖先网格（z6：280 km 宽、17×17 点）被整块
 * 画出来，而它的大部分面积已被加载好的细子瓦片覆盖。粗网格是插值面，在山谷处比细
 * 地形高几百米 → 同一 G-Buffer 深度测试让它从谷底穿出，看起来就是「一张带清晰影像的
 * 平板压住了地形」（14 页鼠标中键旋转实测：渲染集里 1 块 z6 与 ~374 块其 z12 子孙
 * 同帧在场；只删 22 块 z12 mesh 就有 10.5% 像素变化、diff 掩膜铺满整屏河谷网）。
 *
 * 修法：对渲染集里「有更细的渲染子瓦片落在其矩形内」的瓦片，几何构建时把它**地表**
 * 三角形在经纬度平面内减去子瓦片矩形的并集：
 *  - 多边形 − 矩形 = (poly ∩ {u<west}) ∪ (poly ∩ {u>east}) ∪ (poly ∩ {west≤u≤east, v<south})
 *    ∪ (poly ∩ {west≤u≤east, v>north})，四块各自是凸多边形与半平面之交（仍凸），
 *    Sutherland–Hodgman 逐半平面裁剪后扇形三角化；多个矩形依次相减。
 *  - 裁剪线上的新顶点 = 源三角形平面上的点（沿边线性插值三维位置，几何上恰在粗面上），
 *    经纬度用于 UV / 法线 / 拆段，与原顶点同一套公式。
 *  - 细子瓦片的边缘顶点由 `TerrainLayer._stitchRenderSet` 贴到粗邻面上，裁剪后的粗面
 *    边缘与之重合 → 无缝；子瓦片自己的裙边照常悬挂在边缘之下。
 *  - 裙边三角形（任一索引 ≥ skirtVertexStart）不裁（它们只在瓦片外缘，与内部子瓦片无关）。
 * 不相交时返回 `null`——调用方原数组直通，无子瓦片的瓦片几何逐字节不变。
 *
 * 网格方案：geographic（EPSG:4326）与 webmercator 瓦片的边界都是经线 / 纬线，经纬度
 * 平面内都是直线，裁剪对两种方案同样精确。经度按「相对本瓦片西界」归一到 [0, 360)，
 * 跨 180° 经线的瓦片不断开。
 */
import { geographicTileBounds, webmercatorTileBounds } from '../terrain/TerrainProvider';
import type { TerrainTilingScheme } from '../terrain/TerrainProvider';
import type { TerrainRenderTile, TerrainTileBounds } from '../terrain/TerrainLayer';

const WGS84_POLAR_RATIO = 6356752.3142 / 6378137.0;
const E2 = 1.0 - WGS84_POLAR_RATIO * WGS84_POLAR_RATIO;
const RAD = 180.0 / Math.PI;

/** 一块渲染瓦片「被更细的渲染子瓦片盖住」的矩形集合（经纬度，度）及其签名。 */
export interface TerrainCoverage {
  rects: TerrainTileBounds[];
  /** 子瓦片 key 排序拼接——编入几何缓存 key：子瓦片集合变了就重建图元。 */
  signature: string;
}

export function terrainTileKey(z: number, x: number, y: number): string {
  return `${z}/${x}/${y}`;
}

/** 按 provider 切片方案取瓦片经纬度边界。 */
export function terrainTileBoundsOf(
  scheme: TerrainTilingScheme,
  z: number,
  x: number,
  y: number,
): TerrainTileBounds {
  return scheme === 'geographic' ? geographicTileBounds(z, x, y) : webmercatorTileBounds(z, x, y);
}

/**
 * 渲染集覆盖表：每块「有更细的渲染子瓦片落在其矩形内」的瓦片 → 子瓦片矩形 + 签名。
 * 对每块渲染瓦片沿祖先链上溯，命中渲染集里的祖先就把自己的矩形记到该祖先名下
 * （O(渲染集 × 层级)，只记真正同帧绘制的子孙；祖先是否 `ancestorLevels>0` 不重要——
 * 远景自己入选的 z6 块同样不能压在近景细块下面）。
 */
export function terrainCoverageByTile(
  tiles: readonly TerrainRenderTile[],
  scheme: TerrainTilingScheme,
): Map<string, TerrainCoverage> {
  const rendered = new Set<string>(tiles.map((t) => terrainTileKey(t.z, t.x, t.y)));
  const byTile = new Map<string, { rects: TerrainTileBounds[]; keys: string[] }>();
  for (const t of tiles) {
    const rect = terrainTileBoundsOf(scheme, t.z, t.x, t.y);
    let z = t.z;
    let x = t.x;
    let y = t.y;
    while (z > 0) {
      z -= 1;
      x >>= 1;
      y >>= 1;
      const key = terrainTileKey(z, x, y);
      if (!rendered.has(key)) continue;
      let entry = byTile.get(key);
      if (entry === undefined) {
        entry = { rects: [], keys: [] };
        byTile.set(key, entry);
      }
      entry.rects.push(rect);
      entry.keys.push(terrainTileKey(t.z, t.x, t.y));
    }
  }
  const out = new Map<string, TerrainCoverage>();
  for (const [key, entry] of byTile) {
    entry.keys.sort();
    out.set(key, { rects: entry.rects, signature: entry.keys.join('|') });
  }
  return out;
}

/** 裁剪 / 无效三角形过滤后的几何（供两处地形几何构建消费）。 */
export interface ClippedTerrainMesh {
  positions: Float32Array;
  indices: Uint32Array;
  /** 新几何里第一个裙边顶点的下标（新增顶点插在原地表格点之前，裙边整体后移）。 */
  skirtVertexStart: number;
  /** 逐顶点无效标记（新顶点恒有效；原裙边段随下标平移）。`null` = 全部有效。 */
  invalid: Uint8Array | null;
  /**
   * 逐顶点法线（与 `positions` 等长，3 float/顶点）；仅当调用方传入长度匹配的
   * `normals` 时存在：无裁剪 / 未命中时原数组直通；裁剪后原顶点直通、新顶点取
   * 所在源三角形三顶点法线均值（未归一化，调用方归一化）、裙边段随
   * `addedVertexCount` 平移。缺省 = 调用方自行做面法线累积（原行为）。
   */
  normals?: Float32Array;
}

/**
 * 几何构建入口：先丢无效三角形（与原 `dropInvalidTriangles` 同语义），再按覆盖表裁剪。
 * `cover` 为空 / 未定义时与原路径逐字节一致（`indices` 是原索引的 Uint32 拷贝）。
 * 传入 `normals`（与 `positions` 等长，如 quantized-mesh octvertexnormals 解码结果）时
 * 透传到裁剪结果；长度不符视为未提供（`clipped.normals` 缺省 → 调用方回退面法线累积）。
 */
export function clipTerrainMeshForCoverage(
  positions: Float32Array,
  indices: Uint16Array | Uint32Array,
  skirtVertexStart: number | undefined,
  invalid: Uint8Array | null,
  cover: readonly TerrainTileBounds[] | undefined,
  west: number,
  normals?: Float32Array,
): ClippedTerrainMesh {
  const surfaceCount = skirtVertexStart !== undefined && Number.isFinite(skirtVertexStart)
    ? skirtVertexStart
    : positions.length / 3;
  const u32 = Uint32Array.from(indices as ArrayLike<number>);
  const valid = invalid === null ? u32 : dropInvalidTriangles(u32, invalid);
  const normalsIn = normals !== undefined && normals.length === positions.length ? normals : undefined;
  const passthrough = (): ClippedTerrainMesh => {
    const out: ClippedTerrainMesh = { positions, indices: valid, skirtVertexStart: surfaceCount, invalid };
    if (normalsIn !== undefined) out.normals = normalsIn;
    return out;
  };
  if (cover === undefined || cover.length === 0) {
    return passthrough();
  }
  const clip = clipSurfaceOutsideRects(positions, valid, surfaceCount, cover, west, normalsIn);
  if (clip === null) {
    return passthrough();
  }
  // 新顶点恒有效；原裙边段的无效标记随下标平移到新位置。
  const vertexCount = positions.length / 3;
  const extended = invalid === null ? null : new Uint8Array(clip.positions.length / 3);
  if (extended !== null) {
    extended.set(invalid!.subarray(0, surfaceCount), 0);
    extended.set(invalid!.subarray(surfaceCount, vertexCount), surfaceCount + clip.addedVertexCount);
  }
  const out: ClippedTerrainMesh = {
    positions: clip.positions,
    indices: clip.indices,
    skirtVertexStart: surfaceCount + clip.addedVertexCount,
    invalid: extended,
  };
  if (clip.normals !== undefined) out.normals = clip.normals;
  return out;
}

/** 覆盖矩形外扩量（度）：吸收 f32 位置回算经纬度的抖动，避免重合边上的薄片三角形。 */
const CLIP_RECT_EPSILON = 1e-7;

/** 丢掉引用了无效顶点的三角形（invalid === null 原样返回）。 */
function dropInvalidTriangles(indices: Uint32Array, invalid: Uint8Array): Uint32Array {
  const kept: number[] = [];
  for (let i = 0; i < indices.length; i += 3) {
    if (invalid[indices[i]] === 1 || invalid[indices[i + 1]] === 1 || invalid[indices[i + 2]] === 1) continue;
    kept.push(indices[i], indices[i + 1], indices[i + 2]);
  }
  return Uint32Array.from(kept);
}

/** 裁剪结果（仅含新数组；调用方负责与原无效标记拼接）。 */
export interface SurfaceClipResult {
  positions: Float32Array;
  indices: Uint32Array;
  addedVertexCount: number;
  removedTriangleCount: number;
  /** 逐顶点法线（仅当传入长度匹配的 `normals`）：原顶点直通、新顶点 = 源三角形三顶点法线均值、裙边段平移。 */
  normals?: Float32Array;
}

/** 多边形顶点：经纬度（相对西界的经度 u、纬度 v）+ 三维位置；`original` = 原顶点下标或 -1。 */
interface PolyVertex {
  u: number;
  v: number;
  x: number;
  y: number;
  z: number;
  original: number;
}

/**
 * 把 `indices` 里的地表三角形（三个下标都 < surfaceCount）减去 `cover` 矩形并集；
 * 其余（裙边 / 混合）三角形原样保留、下标随新增顶点平移。
 * 没有任何地表三角形与任何矩形相交 → `null`（调用方走原路径）。
 *
 * @param west 本瓦片西界（度），经度相对它归一到 [0, 360)
 * @param normals 可选逐顶点法线（与 `positions` 等长）；裁剪新增顶点的法线取所在
 *   源三角形三顶点法线均值（去重共享顶点保留首次写入值），原顶点与裙边段直通
 *   （裙边段随 `addedVertexCount` 平移）
 */
export function clipSurfaceOutsideRects(
  positions: Float32Array,
  indices: Uint32Array,
  surfaceCount: number,
  cover: readonly TerrainTileBounds[],
  west: number,
  normals?: Float32Array,
): SurfaceClipResult | null {
  // 长度与 positions 不符（不应发生）→ 视为未提供，避免越界读。
  const nrm = normals !== undefined && normals.length === positions.length ? normals : undefined;
  // 地表顶点经度：相对西界归一；只对真正越过西界的值回绕（浮点残差级的 −1e-13 保持为
  // 微小负数，否则会被推到 360 附近把三角形拉成横跨整球）。
  const normVertex = (lon: number): number => {
    let d = lon - west;
    if (d < -1e-9) d += 360;
    return d;
  };
  // 覆盖矩形：容许比本瓦片更大的矩形（整体覆盖时 west/east 越界），只在跨半球的
  // 情形回绕——矩形预期都落在本瓦片内，越界部分裁剪时自然无贡献。
  const normRect = (lon: number): number => {
    let d = lon - west;
    if (d < -180) d += 360;
    return d;
  };
  // 覆盖矩形统一成相对经度，并外扩 CLIP_RECT_EPSILON（1e-7° ≈ 1 cm）：子瓦片矩形边与
  // 粗块网格线重合时（子块首/末行列），f32 位置的经纬度回算有 ~1e-8° 抖动，不外扩会在
  // 重合边上裁出一条 ~1 cm 宽、面积却「合法」的薄片三角形并新增顶点；外扩后它整体落入
  // 矩形被减掉，代价只是粗面与子瓦片边缘间 1 cm 的缝隙（亚像素，且子瓦片边缘顶点本就
  // 贴在粗面上）。
  const rects = cover.map((r) => ({
    u0: normRect(r.west) - CLIP_RECT_EPSILON, u1: normRect(r.east) + CLIP_RECT_EPSILON,
    v0: r.south - CLIP_RECT_EPSILON, v1: r.north + CLIP_RECT_EPSILON,
  }));
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (const r of rects) {
    if (r.u0 < minU) minU = r.u0;
    if (r.u1 > maxU) maxU = r.u1;
    if (r.v0 < minV) minV = r.v0;
    if (r.v1 > maxV) maxV = r.v1;
  }

  // 地表顶点经纬度（真 WGS84 逆解，与几何构建同一公式）
  const us = new Float64Array(surfaceCount);
  const vs = new Float64Array(surfaceCount);
  for (let i = 0; i < surfaceCount; i++) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    us[i] = normVertex(Math.atan2(y, x) * RAD);
    vs[i] = Math.atan2(z / (1.0 - E2), Math.hypot(x, y)) * RAD;
  }

  const surfaceOut: number[] = [];
  const skirtOut: number[] = [];
  const added: number[] = [];     // 新顶点三维位置
  const addedNormals: number[] = []; // 新顶点法线（源三角形三顶点法线均值；无 normals 时不写）
  const addedIndex = new Map<string, number>();
  let removed = 0;
  let clippedAny = false;

  const vertexOf = (i: number): PolyVertex => ({ u: us[i], v: vs[i], x: positions[i * 3], y: positions[i * 3 + 1], z: positions[i * 3 + 2], original: i });
  const addedIndexOf = (p: PolyVertex, triN: readonly [number, number, number]): number => {
    const key = `${p.u.toFixed(9)},${p.v.toFixed(9)}`;
    const hit = addedIndex.get(key);
    if (hit !== undefined) return hit;
    const idx = surfaceCount + added.length / 3;
    added.push(p.x, p.y, p.z);
    if (nrm !== undefined) addedNormals.push(triN[0], triN[1], triN[2]);
    addedIndex.set(key, idx);
    return idx;
  };

  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i];
    const b = indices[i + 1];
    const c = indices[i + 2];
    const isSurface = a < surfaceCount && b < surfaceCount && c < surfaceCount;
    if (!isSurface) {
      skirtOut.push(a, b, c);
      continue;
    }
    const tri = [vertexOf(a), vertexOf(b), vertexOf(c)];
    // 粗略包围盒早退：三角形整体在覆盖并集包围盒之外 → 不可能相交
    const tMinU = Math.min(tri[0].u, tri[1].u, tri[2].u);
    const tMaxU = Math.max(tri[0].u, tri[1].u, tri[2].u);
    const tMinV = Math.min(tri[0].v, tri[1].v, tri[2].v);
    const tMaxV = Math.max(tri[0].v, tri[1].v, tri[2].v);
    if (tMaxU <= minU || tMinU >= maxU || tMaxV <= minV || tMinV >= maxV) {
      surfaceOut.push(a, b, c);
      continue;
    }
    const hits = rects.filter((r) => tMaxU > r.u0 && tMinU < r.u1 && tMaxV > r.v0 && tMinV < r.v1);
    if (hits.length === 0) {
      surfaceOut.push(a, b, c);
      continue;
    }
    clippedAny = true;
    removed++;
    // 裁剪新增顶点法线 = 源三角形 (a,b,c) 三顶点法线均值（a,b,c 均为原始地表顶点）。
    let triN: readonly [number, number, number] = [0, 0, 0];
    if (nrm !== undefined) {
      triN = [
        (nrm[a * 3] + nrm[b * 3] + nrm[c * 3]) / 3,
        (nrm[a * 3 + 1] + nrm[b * 3 + 1] + nrm[c * 3 + 1]) / 3,
        (nrm[a * 3 + 2] + nrm[b * 3 + 2] + nrm[c * 3 + 2]) / 3,
      ];
    }
    let pieces: PolyVertex[][] = [tri];
    for (const r of hits) {
      const next: PolyVertex[][] = [];
      for (const p of pieces) {
        for (const q of subtractRect(p, r)) next.push(q);
      }
      pieces = next;
    }
    if (pieces.length === 0) continue;
    for (const poly of pieces) emitFan(poly, surfaceOut, addedIndexOf, triN);
  }

  if (!clippedAny) return null;

  const addedVertexCount = added.length / 3;
  const vertexCount = positions.length / 3;
  const outPositions = new Float32Array((vertexCount + addedVertexCount) * 3);
  outPositions.set(positions.subarray(0, surfaceCount * 3), 0);
  outPositions.set(added, surfaceCount * 3);
  outPositions.set(positions.subarray(surfaceCount * 3), (surfaceCount + addedVertexCount) * 3);
  // 法线同构：原地表段直通 → 新增顶点均值 → 原裙边段整体后移 addedVertexCount。
  let outNormals: Float32Array | undefined;
  if (nrm !== undefined) {
    outNormals = new Float32Array((vertexCount + addedVertexCount) * 3);
    outNormals.set(nrm.subarray(0, surfaceCount * 3), 0);
    outNormals.set(addedNormals, surfaceCount * 3);
    outNormals.set(nrm.subarray(surfaceCount * 3), (surfaceCount + addedVertexCount) * 3);
  }
  // 裙边 / 混合三角形：下标 ≥ surfaceCount 的整体后移 addedVertexCount
  for (let k = 0; k < skirtOut.length; k++) {
    const idx = skirtOut[k];
    skirtOut[k] = idx >= surfaceCount ? idx + addedVertexCount : idx;
  }
  const out = new Uint32Array(surfaceOut.length + skirtOut.length);
  out.set(surfaceOut, 0);
  out.set(skirtOut, surfaceOut.length);
  const result: SurfaceClipResult = { positions: outPositions, indices: out, addedVertexCount, removedTriangleCount: removed };
  if (outNormals !== undefined) result.normals = outNormals;
  return result;
}

/** 凸多边形扇形三角化（保持原绕向）；退化（零面积）三角形跳过。 */
function emitFan(
  poly: PolyVertex[],
  out: number[],
  addedIndexOf: (p: PolyVertex, triN: readonly [number, number, number]) => number,
  triN: readonly [number, number, number],
): void {
  for (let i = 1; i + 1 < poly.length; i++) {
    const p0 = poly[0];
    const p1 = poly[i];
    const p2 = poly[i + 1];
    const area2 = (p1.u - p0.u) * (p2.v - p0.v) - (p2.u - p0.u) * (p1.v - p0.v);
    if (Math.abs(area2) < 1e-16) continue;
    out.push(p0.original >= 0 ? p0.original : addedIndexOf(p0, triN));
    out.push(p1.original >= 0 ? p1.original : addedIndexOf(p1, triN));
    out.push(p2.original >= 0 ? p2.original : addedIndexOf(p2, triN));
  }
}

/** 凸多边形 − 轴对齐矩形 = 最多四块凸多边形（见文件头注）。 */
function subtractRect(poly: PolyVertex[], r: { u0: number; u1: number; v0: number; v1: number }): PolyVertex[][] {
  const left = clipBelow(poly, 'u', r.u0);
  const rest = clipAbove(poly, 'u', r.u0);
  const right = clipAbove(rest, 'u', r.u1);
  const mid = clipBelow(rest, 'u', r.u1);
  const south = clipBelow(mid, 'v', r.v0);
  const north = clipAbove(mid, 'v', r.v1);
  const out: PolyVertex[][] = [];
  for (const q of [left, right, south, north]) if (q.length >= 3) out.push(q);
  return out;
}

/** Sutherland–Hodgman：保留 coord(axis) ≤ bound 的部分。 */
function clipBelow(poly: PolyVertex[], axis: 'u' | 'v', bound: number): PolyVertex[] {
  return clipHalfPlane(poly, axis, bound, false);
}

/** Sutherland–Hodgman：保留 coord(axis) ≥ bound 的部分。 */
function clipAbove(poly: PolyVertex[], axis: 'u' | 'v', bound: number): PolyVertex[] {
  return clipHalfPlane(poly, axis, bound, true);
}

function clipHalfPlane(poly: PolyVertex[], axis: 'u' | 'v', bound: number, keepAbove: boolean): PolyVertex[] {
  if (poly.length === 0) return poly;
  const out: PolyVertex[] = [];
  const inside = (p: PolyVertex): boolean => (keepAbove ? p[axis] >= bound : p[axis] <= bound);
  for (let i = 0; i < poly.length; i++) {
    const cur = poly[i];
    const nxt = poly[(i + 1) % poly.length];
    const curIn = inside(cur);
    const nxtIn = inside(nxt);
    if (curIn) out.push(cur);
    if (curIn !== nxtIn) out.push(intersect(cur, nxt, axis, bound));
  }
  return out;
}

/** 边 cur→nxt 与 coord(axis)=bound 的交点：经纬度与三维位置沿边线性插值。 */
function intersect(cur: PolyVertex, nxt: PolyVertex, axis: 'u' | 'v', bound: number): PolyVertex {
  const d = nxt[axis] - cur[axis];
  const t = Math.abs(d) < 1e-300 ? 0 : (bound - cur[axis]) / d;
  return {
    u: cur.u + (nxt.u - cur.u) * t,
    v: cur.v + (nxt.v - cur.v) * t,
    x: cur.x + (nxt.x - cur.x) * t,
    y: cur.y + (nxt.y - cur.y) * t,
    z: cur.z + (nxt.z - cur.z) * t,
    original: -1,
  };
}

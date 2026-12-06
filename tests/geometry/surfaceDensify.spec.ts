/**
 * surfaceDensify.spec.ts – 几何沿地表加密（`maxEdgeLength`，默认 50 公里、两端都
 * 贴地的折线段 5 公里；贴地多边形按面的大小 5–50 公里）。
 *
 * 缺陷（2026-11-26 修复）：earcut 只在环顶点之间连边、折线默认不沿弧加密，
 * 长边的弦会沉到球面下（弦高 = R·(1 − cos(θ/2))：边长 100 / 200 / 300 公里
 * 分别低 196 / 785 / 1764 米）。后果：大平面多边形的面心整片被地表深度遮挡
 * （03 页中国面约 97% 面积在地下、04 页两个约 900 公里的半透明面只剩四个角
 * 可见），长折线在远机位下整条沉到地下看不见。
 *
 * 修复：PolygonGeometry 对 earcut 输出的三角形做最长边中点细分（红绿细分，
 * 无 T 形接缝）；PolylineGeometry 默认模式沿球面弧等分加密。本 spec 钉住：
 *
 * - Polygon：任意三角形最长边 ≤ 上限、新顶点落在原半径的壳上、环顶点原样保留、
 *   法线朝外 + 绕序不变、索引合法无 NaN、网格连续（没有 T 形接缝；含一条边被
 *   邻居切出多个切点、两条 / 三条边同时被切的补切）、洞不被填上且加密前后覆盖
 *   面积一致、跨 180° 经线不绕远、三角形数 = 4^深度、关闭时逐位不变、总量安全阀
 *   生效、缺省上限随模式而定（贴地按包围盒对角线 / 48 取 5–50 公里 / 不贴地 50 公里）
 *   且显式值优先；
 * - 球面朝向校正：earcut 的针状三角形放回球面后会朝内（被背面剔除、细分还会
 *   放大成 4^深度 个后代），最终索引表上逐个三角形翻回朝外。钉住：会触发的
 *   形状在默认与关闭两种模式下朝内三角形数都是 0、顶点数 / 索引数 / 三角形数
 *   不变；没有朝内三角形的形状索引表逐位不变；
 * - Polyline：顶点数 = 4 × ceil(弧长 / 上限)、uv.u 单调且末值 ≈ 弧长、子点角度
 *   均匀 + 半径线性、地面 → 卫星跨壳段不细分、贴地模式保持现状、关闭时逐位
 *   不变、步数安全阀生效。2026-11-27 起折线缺省多一档「两端都贴地 → 5 公里」：
 *   本文件的折线夹具里赤道上的点（`alongEquator`）大地高 = 0（单位球在赤道上与
 *   椭球相切），缺省段数按 5 公里；30°N 的单位球点（`onUnitSphere`）大地高约
 *   +5.4 公里（浮空），仍按 50 公里。近地规则本身见 polylineGroundDensify.spec.ts。
 *
 * 2026-11-28 起贴地多边形 / 折线在上述细分之后还会按地形起伏自适应细分
 * （质心 / 中点偏差驱动，见 polygonClampAdaptive.spec.ts / polylineClampAdaptive.spec.ts）。
 * 本文件里用起伏采样器的贴地用例因此只在「两份构建相同」的意义上钉索引表；要钉
 * 「索引表只由 maxEdgeLength 决定」的用例改用常量采样器（平地上自适应细分不加点）。
 *
 * 纯几何路径，node 直接跑，不触 WebGPU。
 */
import { describe, expect, it, vi } from 'vitest';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Matrix4 } from '../../src/math/Matrix4';
import { Transforms } from '../../src/math/Transforms';
import { Measure } from '../../src/analysis/Measure';
import { PolygonGeometry, earcut2D } from '../../src/geometry/PolygonGeometry';
import { PolylineGeometry } from '../../src/geometry/PolylineGeometry';
import { GeometryPipeline } from '../../src/geometry/GeometryPipeline';
import type { InterleavedGeometryBuffers } from '../../src/geometry/GeometryPipeline';

const EARTH = Measure.EARTH_SCALE;             // 1 归一化单位 = 6378137 米
const LIMIT = 50_000;                          // 默认模式的缺省 maxEdgeLength（米）
const NEAR_GROUND_LIMIT = 5_000;               // 两端都贴地（|大地高| ≤ 100 m）的段的缺省上限（米）
const CLAMPED_MIN_LIMIT = 5_000;               // 贴地模式缺省 maxEdgeLength 的下限（米）
const CLAMPED_DIVISOR = 48;                    // 贴地模式缺省 maxEdgeLength = clamp(首顶点 ENU 包围盒对角线 / 48, 下限, LIMIT)
const STRIDE = GeometryPipeline.VERTEX_STRIDE; // p3 n3 uv2 = 8 float
/** 顶点坐标以 f32 存储，误差 ~1.3 m；判定「最长边 ≤ 上限」时留 1e-4 相对余量。 */
const EDGE_TOLERANCE = 1 + 1e-4;

// ── 合成数据 ─────────────────────────────────────────────────────────────────

/** 单位球上的经纬度点（|p| = 1，浮点舍入内）。 */
function onUnitSphere(lonDeg: number, latDeg: number): Cartesian3 {
  const lon = lonDeg * Math.PI / 180;
  const lat = latDeg * Math.PI / 180;
  const cosLat = Math.cos(lat);
  return new Cartesian3(cosLat * Math.cos(lon), cosLat * Math.sin(lon), Math.sin(lat));
}

/** 以 (lon, lat) 为中心、半边长 halfDeg 的方形环。 */
function squareRing(lon: number, lat: number, halfDeg: number): Cartesian3[] {
  return [
    onUnitSphere(lon - halfDeg, lat - halfDeg),
    onUnitSphere(lon + halfDeg, lat - halfDeg),
    onUnitSphere(lon + halfDeg, lat + halfDeg),
    onUnitSphere(lon - halfDeg, lat + halfDeg),
  ];
}

/** 近似等边球面三角形：a 在 (0°, 0°)，a–b 与 a–c 的角距都是 theta（弧度）。 */
function equilateralTriangle(theta: number): Cartesian3[] {
  const s = Math.sin(theta);
  return [
    new Cartesian3(1, 0, 0),
    new Cartesian3(Math.cos(theta), s, 0),
    new Cartesian3(Math.cos(theta), 0.5 * s, Math.sqrt(3) / 2 * s),
  ];
}

/** 两个方向之间的夹角（弧度）。 */
function angleBetween(a: Cartesian3, b: Cartesian3): number {
  const dot = Cartesian3.dot(
    Cartesian3.normalize(a, new Cartesian3()),
    Cartesian3.normalize(b, new Cartesian3()),
  );
  return Math.acos(dot < -1 ? -1 : dot > 1 ? 1 : dot);
}

/** 真椭球约定下由归一化 ECEF 反推大地高度（米）。 */
function heightOf(p: Cartesian3): number {
  const e2 = 1 - Measure.POLAR_RATIO * Measure.POLAR_RATIO;
  const lat = Math.atan2(p.z / (1 - e2), Math.hypot(p.x, p.y));
  const n = 1 / Math.sqrt(1 - e2 * Math.sin(lat) * Math.sin(lat));
  return (Math.hypot(p.x, p.y, p.z / (1 - e2)) / n - 1) * EARTH;
}

/** 真椭球约定下由归一化 ECEF 反推大地经纬度（度）。 */
function lonLatOf(p: Cartesian3): [number, number] {
  const e2 = 1 - Measure.POLAR_RATIO * Measure.POLAR_RATIO;
  return [
    Math.atan2(p.y, p.x) * 180 / Math.PI,
    Math.atan2(p.z / (1 - e2), Math.hypot(p.x, p.y)) * 180 / Math.PI,
  ];
}

// ── 网格读取与断言 ───────────────────────────────────────────────────────────

interface Mesh {
  buffers: InterleavedGeometryBuffers;
  pos: Cartesian3[];
  nrm: Cartesian3[];
  uv: [number, number][];
}

function meshOf(buffers: InterleavedGeometryBuffers): Mesh {
  const pos: Cartesian3[] = [];
  const nrm: Cartesian3[] = [];
  const uv: [number, number][] = [];
  for (let i = 0; i < buffers.vertexCount; i++) {
    const o = i * STRIDE;
    pos.push(new Cartesian3(buffers.vertices[o], buffers.vertices[o + 1], buffers.vertices[o + 2]));
    nrm.push(new Cartesian3(buffers.vertices[o + 3], buffers.vertices[o + 4], buffers.vertices[o + 5]));
    uv.push([buffers.vertices[o + 6], buffers.vertices[o + 7]]);
  }
  return { buffers, pos, nrm, uv };
}

/** 由属性数组 + 索引拼出交错缓冲并读回 Mesh（白盒用例用）。 */
function meshFromAttributes(
  x: number[], y: number[], z: number[],
  nx: number[], ny: number[], nz: number[],
  u: number[], v: number[],
  indices: Uint32Array,
): Mesh {
  const n = x.length;
  const pos = new Float32Array(n * 3);
  const nrm = new Float32Array(n * 3);
  const uv = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    pos[i * 3] = x[i];
    pos[i * 3 + 1] = y[i];
    pos[i * 3 + 2] = z[i];
    nrm[i * 3] = nx[i];
    nrm[i * 3 + 1] = ny[i];
    nrm[i * 3 + 2] = nz[i];
    uv[i * 2] = u[i];
    uv[i * 2 + 1] = v[i];
  }
  return meshOf({
    vertices: GeometryPipeline.interleave(pos, nrm, uv),
    indices,
    vertexCount: n,
    indexCount: indices.length,
  });
}

/** 白盒：PolygonGeometry 的细分方法（绕开 earcut，直接给定三角形表）。 */
const subdivide = (PolygonGeometry as unknown as {
  _subdivideByMaxEdge: (
    triangles: Uint32Array,
    verts: unknown,
    maxEdgeLength: number,
    midpointOf: (a: number, b: number) => Cartesian3,
    maxTriangleCount?: number,
  ) => Uint32Array;
})._subdivideByMaxEdge;

/** 单位球上的球面弧中点（白盒用例的顶点都在单位球上）。 */
const unitMidpointOf = (verts: { x: number[]; y: number[]; z: number[] }) =>
  (a: number, b: number): Cartesian3 => Cartesian3.normalize(
    new Cartesian3(
      verts.x[a] + verts.x[b],
      verts.y[a] + verts.y[b],
      verts.z[a] + verts.z[b],
    ),
    new Cartesian3(),
  );

/**
 * 单位球上的点集 → 细分用的顶点属性暂存。输入点都在单位球上，法线就是自身；
 * 必须给它们留出前 n 个法线位——细分方法是给中点**追加**法线的，下标要与顶点
 * 下标一一对齐。
 */
function vertsOf(points: Cartesian3[]): {
  x: number[]; y: number[]; z: number[];
  nx: number[]; ny: number[]; nz: number[];
  u: number[]; v: number[];
} {
  return {
    x: points.map((p) => p.x),
    y: points.map((p) => p.y),
    z: points.map((p) => p.z),
    nx: points.map((p) => p.x),
    ny: points.map((p) => p.y),
    nz: points.map((p) => p.z),
    u: points.map((_, i) => i), v: points.map(() => 0),
  };
}

// ── 球面朝向校正的辅助 ───────────────────────────────────────────────────────

/** 可复现的均匀随机数（mulberry32，固定种子）。 */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 朝内（球面朝向翻转）的三角形数：`cross(b − a, c − a) · (a + b + c) < 0`。 */
function countInward(pos: Cartesian3[], indices: ArrayLike<number>): number {
  let count = 0;
  for (let t = 0; t + 2 < indices.length; t += 3) {
    const a = pos[indices[t]];
    const b = pos[indices[t + 1]];
    const c = pos[indices[t + 2]];
    const e1 = new Cartesian3(b.x - a.x, b.y - a.y, b.z - a.z);
    const e2 = new Cartesian3(c.x - a.x, c.y - a.y, c.z - a.z);
    const n = Cartesian3.cross(e1, e2, new Cartesian3());
    const facing = Cartesian3.dot(
      n,
      new Cartesian3(a.x + b.x + c.x, a.y + b.y + c.y, a.z + b.z + c.z),
    );
    if (facing < 0) count++;
  }
  return count;
}

/**
 * 校正引入之前的索引表：按 PolygonGeometry 同样的做法（首顶点的局部东—北平面
 * 投影 + earcut2D）直接三角化，不细分、不校正。给「这个形状确实会触发朝内
 * 三角形」和「输出逐位不变」当对照。
 */
function rawEarcutTable(ring: Cartesian3[], holes: Cartesian3[][] = []): {
  table: Uint32Array;
  points: Cartesian3[];
} {
  const rings = [ring, ...holes];
  const origin = rings[0][0];
  const inv = Matrix4.inverse(Transforms.eastNorthUpToFixedFrame(origin), new Matrix4()).values;
  const flat: number[] = [];
  const holeIndices: number[] = [];
  const points: Cartesian3[] = [];
  rings.forEach((r, index) => {
    if (index > 0) holeIndices.push(flat.length / 2);
    for (const p of r) {
      flat.push(
        inv[0] * p.x + inv[4] * p.y + inv[8] * p.z + inv[12],
        inv[1] * p.x + inv[5] * p.y + inv[9] * p.z + inv[13],
      );
      points.push(p);
    }
  });
  return {
    table: earcut2D(flat, holeIndices.length > 0 ? holeIndices : undefined, 2),
    points,
  };
}

/** 第 t 个三角形的三个顶点下标。 */
function triIndices(m: Mesh, t: number): [number, number, number] {
  return [
    m.buffers.indices[t * 3],
    m.buffers.indices[t * 3 + 1],
    m.buffers.indices[t * 3 + 2],
  ];
}

/** 全部三角形里最长的那条边（米）。 */
function maxEdgeMetres(m: Mesh): number {
  let worst = 0;
  const triCount = m.buffers.indexCount / 3;
  for (let t = 0; t < triCount; t++) {
    const [ia, ib, ic] = triIndices(m, t);
    worst = Math.max(
      worst,
      Cartesian3.distance(m.pos[ia], m.pos[ib]),
      Cartesian3.distance(m.pos[ib], m.pos[ic]),
      Cartesian3.distance(m.pos[ic], m.pos[ia]),
    );
  }
  return worst * EARTH;
}

/** 三角形面积之和（单位球上的平面近似，量纲 sr）。 */
function meshArea(m: Mesh): number {
  let sum = 0;
  const triCount = m.buffers.indexCount / 3;
  for (let t = 0; t < triCount; t++) {
    const [ia, ib, ic] = triIndices(m, t);
    const a = m.pos[ia];
    const b = m.pos[ib];
    const c = m.pos[ic];
    const e1 = new Cartesian3(b.x - a.x, b.y - a.y, b.z - a.z);
    const e2 = new Cartesian3(c.x - a.x, c.y - a.y, c.z - a.z);
    sum += 0.5 * Cartesian3.magnitude(Cartesian3.cross(e1, e2, new Cartesian3()));
  }
  return sum;
}

/** 缓冲自洽：索引是三角形表、指向合法顶点、全部有限。 */
function expectValidBuffers(buffers: InterleavedGeometryBuffers): void {
  expect(buffers.indices).toBeInstanceOf(Uint32Array);
  expect(buffers.indexCount).toBe(buffers.indices.length);
  expect(buffers.indexCount % 3).toBe(0);
  expect(buffers.vertices.length).toBe(buffers.vertexCount * STRIDE);
  let maxIndex = -1;
  for (let i = 0; i < buffers.indices.length; i++) {
    maxIndex = Math.max(maxIndex, buffers.indices[i]);
  }
  expect(maxIndex).toBeLessThan(buffers.vertexCount);
  expect(buffers.vertices.every((f) => Number.isFinite(f))).toBe(true);
}

/** 法线朝外：单位长度且与顶点径向同向。 */
function expectRadialNormals(m: Mesh): void {
  let worst = 0;
  for (let i = 0; i < m.pos.length; i++) {
    const n = m.nrm[i];
    const p = m.pos[i];
    const nl = Math.hypot(n.x, n.y, n.z);
    const pl = Math.hypot(p.x, p.y, p.z);
    if (nl < 1e-9 || pl < 1e-9) {
      worst = 1;
      continue;
    }
    worst = Math.max(
      worst,
      Math.abs(nl - 1),
      Math.abs((n.x * p.x + n.y * p.y + n.z * p.z) / (nl * pl) - 1),
    );
  }
  expect(worst).toBeLessThan(1e-5);
}

/** 绕序不变：每个三角形的几何法向与质心径向同向（从球外看逆时针）。 */
function expectOutwardWinding(m: Mesh): void {
  let worst = Infinity;
  const triCount = m.buffers.indexCount / 3;
  for (let t = 0; t < triCount; t++) {
    const [ia, ib, ic] = triIndices(m, t);
    const a = m.pos[ia];
    const b = m.pos[ib];
    const c = m.pos[ic];
    const e1 = new Cartesian3(b.x - a.x, b.y - a.y, b.z - a.z);
    const e2 = new Cartesian3(c.x - a.x, c.y - a.y, c.z - a.z);
    const n = Cartesian3.cross(e1, e2, new Cartesian3());
    const centroid = new Cartesian3(
      (a.x + b.x + c.x) / 3,
      (a.y + b.y + c.y) / 3,
      (a.z + b.z + c.z) / 3,
    );
    worst = Math.min(worst, Cartesian3.dot(n, centroid));
  }
  expect(worst).toBeGreaterThan(0);
}

/** 点是否落在某个环的边界大圆弧上（f32 顶点，容差 1e-6）。 */
function onRingBoundary(p: Cartesian3, rings: Cartesian3[][]): boolean {
  const u = Cartesian3.normalize(p, new Cartesian3());
  for (const ring of rings) {
    // 环顶点本身直接放行：网格顶点是 f32、环点是双精度，两者差 ~6e-8，
    // 没必要走下面的弧内判据（那里的叉积 ≈ 0、符号随舍入随机）。
    for (const v of ring) {
      if (Cartesian3.distance(u, Cartesian3.normalize(v, new Cartesian3())) < 1e-6) return true;
    }
    for (let i = 0; i < ring.length; i++) {
      const a = Cartesian3.normalize(ring[i], new Cartesian3());
      const b = Cartesian3.normalize(ring[(i + 1) % ring.length], new Cartesian3());
      const n = Cartesian3.cross(a, b, new Cartesian3());
      if (Cartesian3.magnitude(n) < 1e-9) continue; // 退化环边
      Cartesian3.normalize(n, n);
      if (Math.abs(Cartesian3.dot(u, n)) > 1e-6) continue;   // 不在这条边的大圆上
      // 弧内判据：容差取 1e-6 —— 切点同样是 f32，离弧端很近时叉积也很小。
      if (Cartesian3.dot(Cartesian3.cross(a, u, new Cartesian3()), n) < -1e-6) continue;
      if (Cartesian3.dot(Cartesian3.cross(u, b, new Cartesian3()), n) < -1e-6) continue;
      return true;
    }
  }
  return false;
}

/**
 * 网格的边使用统计。
 *
 * 边以**原始顶点下标对**为键（lo × 2^26 + hi），不是浮点位置比较——同一个点
 * 在网格里只有一个下标（中点按「下标对」缓存），不会被算成两个。
 */
interface EdgeStats {
  /** 无向边总数。 */
  edgeCount: number;
  /** 只被 1 个三角形使用、但有一端不在环边界上的边数：T 形接缝留下的「假边界」。 */
  offBoundary: number;
  /** 被 3 个及以上三角形使用的边数（三角形重叠 / 非流形）。 */
  overUsed: number;
  /** 违规边的前几条（顶点下标对），只用于失败时定位。 */
  offenders: string[];
}

function edgeStats(m: Mesh, rings: Cartesian3[][]): EdgeStats {
  const edgeUse = new Map<number, number>();
  const triCount = m.buffers.indexCount / 3;
  for (let t = 0; t < triCount; t++) {
    const [ia, ib, ic] = triIndices(m, t);
    const edges: [number, number][] = [[ia, ib], [ib, ic], [ic, ia]];
    for (const [p, q] of edges) {
      const key = Math.min(p, q) * 0x4000000 + Math.max(p, q);
      edgeUse.set(key, (edgeUse.get(key) ?? 0) + 1);
    }
  }
  let offBoundary = 0;
  let overUsed = 0;
  const offenders: string[] = [];
  for (const [key, count] of edgeUse) {
    const hi = key % 0x4000000;
    const lo = (key - hi) / 0x4000000;
    if (count >= 3) {
      overUsed++;
      if (offenders.length < 8) offenders.push(`${lo}_${hi}×${count}`);
      continue;
    }
    if (count !== 1) continue;
    // 边界边的两个端点都必须落在环边界的大圆弧上（环顶点或环边上的切点）。
    if (!onRingBoundary(m.pos[lo], rings) || !onRingBoundary(m.pos[hi], rings)) {
      offBoundary++;
      if (offenders.length < 8) offenders.push(`${lo}_${hi}`);
    }
  }
  return { edgeCount: edgeUse.size, offBoundary, overUsed, offenders };
}

/**
 * 网格连续（没有 T 形接缝）：没有边被 3 个及以上三角形使用；只被 1 个三角形
 * 使用的边都在环边界上。T 形接缝会违反后者——被邻居切开的那条边在没切的
 * 那一侧仍是整条弦，于是它和邻居的子边都成了「只剩一侧使用」的边，切点端点
 * 不在环边界上。
 */
function expectConformingMesh(m: Mesh, rings: Cartesian3[][]): void {
  const stats = edgeStats(m, rings);
  expect(stats.edgeCount).toBeGreaterThan(0);
  expect(stats.overUsed, `被 3 个及以上三角形使用的边：${stats.offenders.join(' ')}`).toBe(0);
  expect(stats.offBoundary, `只被 1 个三角形使用且端点不在环边界上的边：${stats.offenders.join(' ')}`).toBe(0);
}

/** 2D 点在三角形内（含边界）。 */
function pointInTriangle2D(
  px: number, py: number,
  ax: number, ay: number,
  bx: number, by: number,
  cx: number, cy: number,
): boolean {
  const d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by);
  const d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy);
  const d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay);
  const hasNeg = d1 < 0 || d2 < 0 || d3 < 0;
  const hasPos = d1 > 0 || d2 > 0 || d3 > 0;
  return !(hasNeg && hasPos);
}

/** 球面点是否被网格中的某个三角形覆盖（gnomonic 投影后做 2D 判定）。 */
function coveredBy(m: Mesh, point: Cartesian3): boolean {
  const u = Cartesian3.normalize(point, new Cartesian3());
  const east = Cartesian3.cross(new Cartesian3(0, 0, 1), u, new Cartesian3());
  if (Cartesian3.magnitude(east) < 1e-9) {
    east.x = 1; east.y = 0; east.z = 0;
  } else {
    Cartesian3.normalize(east, east);
  }
  const north = Cartesian3.cross(u, east, new Cartesian3());
  const project = (p: Cartesian3): [number, number] | null => {
    const d = Cartesian3.dot(p, u);
    if (d <= 1e-6) return null; // 背面，投影无意义
    return [Cartesian3.dot(p, east) / d, Cartesian3.dot(p, north) / d];
  };
  const triCount = m.buffers.indexCount / 3;
  for (let t = 0; t < triCount; t++) {
    const [ia, ib, ic] = triIndices(m, t);
    const a = project(m.pos[ia]);
    const b = project(m.pos[ib]);
    const c = project(m.pos[ic]);
    if (!a || !b || !c) continue;
    if (pointInTriangle2D(0, 0, a[0], a[1], b[0], b[1], c[0], c[1])) return true;
  }
  return false;
}

// ── PolygonGeometry ──────────────────────────────────────────────────────────

/**
 * 贴地模式（`heightReference: 'clampToGround'` + 采样器）缺省上限的规则（白盒）：
 * `min(50000, max(5000, L / 48))`，L = 输入环顶点在首顶点东—北平面上的包围盒
 * 对角线 hypot(东西范围, 南北范围)，单位米。
 */
function clampedDefaultOf(ring: Cartesian3[]): number {
  const inv = Matrix4.inverse(
    Transforms.eastNorthUpToFixedFrame(ring[0]),
    new Matrix4(),
  ).values;
  let eastMin = Infinity, eastMax = -Infinity;
  let northMin = Infinity, northMax = -Infinity;
  for (const p of ring) {
    const east = inv[0] * p.x + inv[4] * p.y + inv[8] * p.z + inv[12];
    const north = inv[1] * p.x + inv[5] * p.y + inv[9] * p.z + inv[13];
    eastMin = Math.min(eastMin, east);
    eastMax = Math.max(eastMax, east);
    northMin = Math.min(northMin, north);
    northMax = Math.max(northMax, north);
  }
  const diagonal =
    Math.hypot(eastMax - eastMin, northMax - northMin) * EARTH;
  return Math.min(LIMIT, Math.max(CLAMPED_MIN_LIMIT, diagonal / CLAMPED_DIVISOR));
}

describe('PolygonGeometry maxEdgeLength：最长边中点细分', () => {
  it('1° 方形（边 ~100 km）：默认被细分，任意三角形最长边 ≤ 上限', () => {
    const mesh = meshOf(PolygonGeometry.fromCartesianPositions(squareRing(113.5, 28, 0.5)));
    expectValidBuffers(mesh.buffers);
    expect(mesh.buffers.vertexCount).toBeGreaterThan(4);
    expect(mesh.buffers.indexCount).toBeGreaterThan(6);
    expect(maxEdgeMetres(mesh)).toBeLessThanOrEqual(LIMIT * EDGE_TOLERANCE);
  });

  it('大四边形（8°×8°，对角线 ~1160 km）：三角形数 = 2 × 4^5 = 2048', () => {
    const mesh = meshOf(PolygonGeometry.fromCartesianPositions(squareRing(114, 33, 4)));
    // 对角线 1160 km → 深度 5（1160/16 = 72 km > 50，1160/32 = 36 km ≤ 50），
    // 每层一分为四 → 每个原三角形 4^5 = 1024 个，两个共 2048。
    expect(mesh.buffers.indexCount / 3).toBe(2 * 4 ** 5);
    expect(maxEdgeMetres(mesh)).toBeLessThanOrEqual(LIMIT * EDGE_TOLERANCE);
    expectConformingMesh(mesh, [squareRing(114, 33, 4)]);
  });

  it('孤立大三角形：三角形数 = 4^深度（深度 = ceil(log2(边长 / 上限))）', () => {
    for (const [km, depth] of [[60, 1], [150, 2], [900, 5]] as [number, number][]) {
      const ring = equilateralTriangle((km * 1000) / EARTH);
      const mesh = meshOf(PolygonGeometry.fromCartesianPositions(ring));
      expect(mesh.buffers.indexCount / 3).toBe(4 ** depth);
      expect(maxEdgeMetres(mesh)).toBeLessThanOrEqual(LIMIT * EDGE_TOLERANCE);
    }
  });

  it('带洞多边形：洞不被填上，加密前后覆盖面积一致', () => {
    const outer = squareRing(110, 30, 3);
    const hole = squareRing(110, 30, 1);
    const plain = meshOf(PolygonGeometry.fromCartesianPositions(outer, {
      holes: [hole], maxEdgeLength: 0,
    }));
    const dense = meshOf(PolygonGeometry.fromCartesianPositions(outer, { holes: [hole] }));
    expectValidBuffers(dense.buffers);
    expect(dense.buffers.indexCount).toBeGreaterThan(plain.buffers.indexCount);
    expect(maxEdgeMetres(dense)).toBeLessThanOrEqual(LIMIT * EDGE_TOLERANCE);
    expectConformingMesh(dense, [outer, hole]);
    expectRadialNormals(dense);
    expectOutwardWinding(dense);
    // 洞内的点不得被任何三角形覆盖
    for (const probe of [
      onUnitSphere(110, 30), onUnitSphere(109.5, 29.5), onUnitSphere(110.5, 30.5),
      onUnitSphere(109.5, 30.5), onUnitSphere(110.5, 29.5),
    ]) {
      expect(coveredBy(dense, probe)).toBe(false);
    }
    // 面积守恒：加密前后覆盖同一块区域，差异只来自弦高（< 1%）
    expect(Math.abs(meshArea(dense) / meshArea(plain) - 1)).toBeLessThan(0.01);
  });

  it('长短边混合的多边形：邻居细分深度不一致时补切，不留 T 形接缝', () => {
    // 西南角是两条 ~8 km 的短边 A–B–C，其余边长 670–1160 km。公共对角线两侧
    // 的三角形大小不同，细分深度也不同：深的那侧会把公共边再切出中点，浅的
    // 那侧若不补切就是 T 形接缝（中点被顶到球面弧上，那一侧仍是整条弦）。
    // 注意：这个形状的两条短边都在环边界上（没有另一侧的邻居），覆盖的是
    // 「公共边两侧细分深度不同」；「内部短边 + 细长邻居」的多切点情形见下面的
    // 风筝用例和白盒用例。
    const ring = [
      onUnitSphere(110, 30), onUnitSphere(110.08, 30.05), onUnitSphere(110.16, 30),
      onUnitSphere(118, 30), onUnitSphere(118, 36), onUnitSphere(110, 36),
    ];
    const mesh = meshOf(PolygonGeometry.fromCartesianPositions(ring));
    expectValidBuffers(mesh.buffers);
    expect(maxEdgeMetres(mesh)).toBeLessThanOrEqual(LIMIT * EDGE_TOLERANCE);
    expectConformingMesh(mesh, [ring]);
    expectRadialNormals(mesh);
    expectOutwardWinding(mesh);
    const plain = meshOf(PolygonGeometry.fromCartesianPositions(ring, { maxEdgeLength: 0 }));
    expect(Math.abs(meshArea(mesh) / meshArea(plain) - 1)).toBeLessThan(0.01);
  });

  it('一条边上有多个切点：邻居把短边切成多段时，补切按全部切点做扇形', () => {
    // 大三角形三边 40 / 300 / 300 km；短边另一侧是三边 40 / 30 / 30 km 的小三角形
    // （都 ≤ 上限，自己不细分）。大三角形要细分到第三层才停，短边在它那一侧被
    // 切成 8 段（切点在弧长 1/8 … 7/8）；小三角形若只补一个中点，短边上仍留着
    // 6 个 T 形接缝。三角形表直接给定（绕开 earcut），邻接关系是确定的。
    const thetaShort = 40_000 / EARTH;
    const half = thetaShort / 2;
    // 短边 P0–P1 在 z = 0 平面内、关于 xz 面对称；大三角形顶点在 +z 侧，小三角形顶点在 −z 侧。
    const P0 = new Cartesian3(Math.cos(half), -Math.sin(half), 0);
    const P1 = new Cartesian3(Math.cos(half), Math.sin(half), 0);
    const apexAt = (theta: number, side: number): Cartesian3 => {
      const gamma = Math.acos(Math.cos(theta) / Math.cos(half));
      return new Cartesian3(Math.cos(gamma), 0, side * Math.sin(gamma));
    };
    const P2 = apexAt(300_000 / EARTH, 1);
    const P3 = apexAt(30_000 / EARTH, -1);
    const verts = vertsOf([P0, P1, P2, P3]);
    // 大三角形 (P0, P1, P2) 与小三角形 (P1, P0, P3) 的公共边是 40 km 的短边 P0–P1。
    const indices = subdivide(new Uint32Array([0, 1, 2, 1, 0, 3]), verts, LIMIT, unitMidpointOf(verts));
    const mesh = meshFromAttributes(
      verts.x, verts.y, verts.z, verts.nx, verts.ny, verts.nz, verts.u, verts.v, indices,
    );

    expectValidBuffers(mesh.buffers);
    expectRadialNormals(mesh);
    expectOutwardWinding(mesh);
    // 每条边恰好被 1 或 2 个三角形使用；唯一的边界是两个三角形拼成的外轮廓
    expectConformingMesh(mesh, [[P2, P0, P3, P1]]);

    // 短边上的切点恰好 7 个，落在弧长的 k/8 处。短边在 z = 0 平面内，其余切点
    // （大三角形另外两条边与内部）的 z 都明显大于 0，不会被误收。
    const onShortEdge = mesh.pos
      .map((p, i) => ({ p, i }))
      .filter(({ p, i }) => i >= 4 && Math.abs(p.z) < 1e-6);
    expect(onShortEdge).toHaveLength(7);
    const order = new Map<number, number>(); // 顶点下标 → 在短边链 P0 → P1 上的段号
    order.set(0, 0);
    order.set(1, 8);
    for (const { p, i } of onShortEdge) {
      const k = Math.round((angleBetween(P0, p) / thetaShort) * 8);
      expect(k).toBeGreaterThanOrEqual(1);
      expect(k).toBeLessThanOrEqual(7);
      expect(Math.abs(angleBetween(P0, p) - (thetaShort * k) / 8)).toBeLessThan(1e-6);
      order.set(i, k);
    }
    expect(order.size).toBe(9);

    // 小三角形（顶点下标 3）沿短边切成 8 段：每条子边的两个端点是链上相邻的切点，
    // 8 段各出现一次。
    const segments = new Set<number>();
    let fanTriangles = 0;
    const triCount = mesh.buffers.indexCount / 3;
    for (let t = 0; t < triCount; t++) {
      const tri = triIndices(mesh, t);
      if (!tri.includes(3)) continue;
      fanTriangles++;
      const [x, y] = tri.filter((i) => i !== 3);
      const kx = order.get(x);
      const ky = order.get(y);
      if (kx === undefined || ky === undefined) {
        throw new Error(`扇形三角形的端点 ${x}、${y} 不在短边链上`);
      }
      expect(Math.abs(kx - ky)).toBe(1);
      segments.add(Math.min(kx, ky));
    }
    expect(fanTriangles).toBe(8);
    expect(segments.size).toBe(8);
  });

  it('两条 / 三条边同时被切出多个切点：小三角形的补切仍然连续', () => {
    // 中心是边长 40 km 的小正三角形，外侧每挂一个三边 40 / 300 / 300 km 的大三角形，
    // 小三角形就多一条带 7 个切点的边。挂两个 → 两条边被切；挂三个 → 三条边都被切。
    const side = 40_000 / EARTH;
    const rho = Math.asin(Math.sqrt((1 - Math.cos(side)) / 1.5)); // 边长对应的外接角距
    const small = [0, 1, 2].map((k) => {
      const phi = Math.PI / 2 + (k * 2 * Math.PI) / 3;
      return new Cartesian3(
        Math.cos(rho),
        Math.sin(rho) * Math.cos(phi),
        Math.sin(rho) * Math.sin(phi),
      );
    });
    const centre = new Cartesian3(1, 0, 0);
    /** 边 (i, j) 外侧、到两端角距 300 km 的顶点。 */
    const apexOutside = (i: number, j: number): Cartesian3 => {
      const mid = Cartesian3.normalize(
        new Cartesian3(small[i].x + small[j].x, small[i].y + small[j].y, small[i].z + small[j].z),
        new Cartesian3(),
      );
      // 球心在 mid 的切平面上的投影指向球心（沿大圆往回走），背离球心的方向是它的
      // 反向：(centre·mid)·mid − centre。
      const along = Cartesian3.dot(centre, mid);
      const away = Cartesian3.normalize(
        new Cartesian3(along * mid.x - centre.x, along * mid.y - centre.y, along * mid.z - centre.z),
        new Cartesian3(),
      );
      const gamma = Math.acos(Math.cos(300_000 / EARTH) / Math.cos(side / 2));
      return new Cartesian3(
        Math.cos(gamma) * mid.x + Math.sin(gamma) * away.x,
        Math.cos(gamma) * mid.y + Math.sin(gamma) * away.y,
        Math.cos(gamma) * mid.z + Math.sin(gamma) * away.z,
      );
    };
    const points = [...small, apexOutside(0, 1), apexOutside(1, 2), apexOutside(0, 2)];
    // 小三角形 (0, 1, 2) 从球外看逆时针；每条边外侧的大三角形取反序，与它共用那条边。
    const cases: [Uint32Array, Cartesian3[]][] = [
      [new Uint32Array([0, 1, 2, 1, 0, 3, 2, 1, 4]), [points[3], points[0], points[2], points[4], points[1]]],
      [
        new Uint32Array([0, 1, 2, 1, 0, 3, 2, 1, 4, 0, 2, 5]),
        [points[3], points[0], points[5], points[2], points[4], points[1]],
      ],
    ];
    for (const [table, ring] of cases) {
      // 细分方法会往 verts 里追加中点，两种情形各用一份新的。
      const verts = vertsOf(points);
      const indices = subdivide(table, verts, LIMIT, unitMidpointOf(verts));
      const mesh = meshFromAttributes(
        verts.x, verts.y, verts.z, verts.nx, verts.ny, verts.nz, verts.u, verts.v, indices,
      );
      expectValidBuffers(mesh.buffers);
      expectConformingMesh(mesh, [ring]);
      expectOutwardWinding(mesh);
    }
  });

  it.each([
    { name: '长边约 300 km', apexLat: 2.7 },
    { name: '长边约 1000 km', apexLat: 9.0 },
  ])('短边 + 细长邻居（$name）：没有内部裂缝，也没有边被 3 个以上三角形使用', ({ apexLat }) => {
    // a—b 是赤道上约 40 km 的底边；正北很远的 d 与 a、b 组成细长三角形（两条长边
    // ≈ 111 × apexLat 公里），正南近处的 c 与 a、b 组成三边都 ≤ 上限的小三角形。
    // earcut 若把 a—b 取作对角线，细长三角形会把这条短边切出很多切点，小三角形
    // 自己却不细分——这是 T 形接缝的典型来源（只补一个中点时，四分点处仍漏）。
    const a = onUnitSphere(0, 0);
    const b = onUnitSphere(0.36, 0);
    const d = onUnitSphere(0.18, apexLat);
    const c = onUnitSphere(0.18, -0.3);
    // a—b 是赤道上 0° → 0.36° 的一段：落在它内部（z ≈ 0、经度严格在内）的顶点
    // 只可能是 a—b 被取作对角线后产生的切点。
    const lonB = (0.36 * Math.PI) / 180;
    const onShortArc = (p: Cartesian3): boolean =>
      Math.abs(p.z) < 1e-9 && p.y > 1e-9 && p.y < Math.sin(lonB) - 1e-9;

    let shortArcCuts = 0;
    for (const ring of [[a, d, b, c], [a, c, b, d], [d, b, c, a]]) {
      const mesh = meshOf(PolygonGeometry.fromCartesianPositions(ring));
      expectValidBuffers(mesh.buffers);
      expect(maxEdgeMetres(mesh)).toBeLessThanOrEqual(LIMIT * EDGE_TOLERANCE);
      expectOutwardWinding(mesh);
      const stats = edgeStats(mesh, [ring]);
      expect(stats.overUsed, `被 3 个及以上三角形使用的边：${stats.offenders.join(' ')}`).toBe(0);
      expect(stats.offBoundary, `只被 1 个三角形使用且端点不在环边界上的边：${stats.offenders.join(' ')}`).toBe(0);
      shortArcCuts += mesh.pos.filter(onShortArc).length;
    }
    // 三种环顺序里至少有一种把 a—b 取作对角线，否则这个形状没有真正触发
    // 「内部短边 + 细长邻居」。
    expect(shortArcCuts).toBeGreaterThan(0);
  });

  it('跨 180° 经线的多边形：中点落在短弧上（不绕远），最长边仍 ≤ 上限', () => {
    const ring = [
      onUnitSphere(175, -10), onUnitSphere(-175, -10),
      onUnitSphere(-175, 10), onUnitSphere(175, 10),
    ];
    const mesh = meshOf(PolygonGeometry.fromCartesianPositions(ring));
    expectValidBuffers(mesh.buffers);
    expect(maxEdgeMetres(mesh)).toBeLessThanOrEqual(LIMIT * EDGE_TOLERANCE);
    for (const p of mesh.pos) {
      const lon = Math.atan2(p.y, p.x) * 180 / Math.PI;
      expect(Math.abs(lon)).toBeGreaterThan(175 - 1e-3);
    }
    expectConformingMesh(mesh, [ring]);
    expectRadialNormals(mesh);
    expectOutwardWinding(mesh);
  });

  it('新顶点落在原半径的壳上（非贴地 |p| = 1 + height）', () => {
    const height = 0.02;
    const mesh = meshOf(PolygonGeometry.fromCartesianPositions(squareRing(114, 33, 4), { height }));
    for (const p of mesh.pos) {
      expect(Math.abs(Cartesian3.magnitude(p) - (1 + height))).toBeLessThan(1e-6);
    }
  });

  it('环顶点原样保留：加密输出的前 N 个顶点与关闭加密时逐位相同', () => {
    const ring = squareRing(114, 33, 4);
    const plain = PolygonGeometry.fromCartesianPositions(ring, { maxEdgeLength: 0 });
    const dense = PolygonGeometry.fromCartesianPositions(ring);
    expect(dense.vertexCount).toBeGreaterThan(plain.vertexCount);
    for (let i = 0; i < plain.vertexCount * STRIDE; i++) {
      expect(dense.vertices[i]).toBe(plain.vertices[i]);
    }
  });

  it('法线朝外 + 绕序不变', () => {
    const mesh = meshOf(PolygonGeometry.fromCartesianPositions(squareRing(114, 33, 4)));
    expectRadialNormals(mesh);
    expectOutwardWinding(mesh);
  });

  // 贴地模式的缺省上限（2026-11-26 起按面的大小取 5–50 公里，不贴地固定 50 公里）：
  // 贴地的只有顶点，50 公里的大平面片会整片沉在起伏的地形下面。本用例不传
  // maxEdgeLength，走的就是贴地缺省——这个环的 ENU 包围盒对角线 ~598 km → 缺省
  // 约 12.5 km，切出 2 × 4^6 = 8192 个三角形，每个中点各贴一次地形。
  it('贴地模式：加密出的中点同样贴地形（每个顶点高度 = 该点 sampleHeight）', () => {
    const sampler = (lon: number, lat: number): number =>
      1500 + 800 * Math.sin(lon * 0.7) * Math.cos(lat * 0.9);
    const mesh = meshOf(PolygonGeometry.fromCartesianPositions(squareRing(110, 30, 2), {
      heightReference: 'clampToGround',
      sampleHeight: sampler,
    }));
    expect(mesh.buffers.vertexCount).toBeGreaterThan(4);
    let minH = Infinity;
    let maxH = -Infinity;
    for (const p of mesh.pos) {
      const [lon, lat] = lonLatOf(p);
      const h = heightOf(p);
      // f32 顶点存储的高度量化上限 ~0.7 m
      expect(Math.abs(h - sampler(lon, lat))).toBeLessThan(1.0);
      minH = Math.min(minH, h);
      maxH = Math.max(maxH, h);
    }
    // 高度场在同一块多边形上就有几百米起伏 → 证明中点按各自位置采样
    expect(maxH - minH).toBeGreaterThan(100);
  });

  // ── 缺省上限随模式而定：贴地按面的大小取 5–50 公里，不贴地 50 公里；显式值优先 ──

  it('贴地缺省的下限 5 公里：14 页大小的矩形不传 maxEdgeLength 时最长边 ≤ 5001 米，且与显式传 5000 逐位相同', () => {
    // 0.6°×0.4° @ 31°N（14 页那个贴地矩形的大小）：经边 ~57 km、纬边 ~45 km，ENU
    // 包围盒东西 ~57.4 km、南北 ~44.7 km → 对角线 L ≈ 72.7 km，L / 48 ≈ 1.5 km <
    // 5000 → 取下限 5000。球面对角线 ~72.6 km → 深度 4（72.6 / 8 = 9.1 km > 5，
    // 72.6 / 16 = 4.5 km ≤ 5）→ 2 × 4^4 = 512 个三角形。
    const ring = [
      onUnitSphere(110.2, 30.8), onUnitSphere(110.8, 30.8),
      onUnitSphere(110.8, 31.2), onUnitSphere(110.2, 31.2),
    ];
    const sampler = (lon: number, lat: number): number =>
      1500 + 800 * Math.sin(lon * 0.7) * Math.cos(lat * 0.9);
    expect(clampedDefaultOf(ring)).toBe(CLAMPED_MIN_LIMIT); // 自检：这个面落在下限上
    const defaults = PolygonGeometry.fromCartesianPositions(ring, {
      heightReference: 'clampToGround',
      sampleHeight: sampler,
    });
    expectValidBuffers(defaults);
    // 上限之外留的 1 米是 f32 顶点坐标的舍入余量（切完最长边 ≈ 4.5 km，离上限远）。
    expect(maxEdgeMetres(meshOf(defaults))).toBeLessThanOrEqual(CLAMPED_MIN_LIMIT + 1);
    // 缺省值就是下限 5000：索引表与显式传 5000 逐位相同。
    const explicit = PolygonGeometry.fromCartesianPositions(ring, {
      heightReference: 'clampToGround',
      sampleHeight: sampler,
      maxEdgeLength: CLAMPED_MIN_LIMIT,
    });
    expect(defaults.vertexCount).toBe(explicit.vertexCount);
    expect(Array.from(defaults.indices)).toEqual(Array.from(explicit.indices));
    // 同一个环不贴地时缺省 50 公里 → 三角形少得多：两种模式的缺省值确实不同。
    expect(defaults.indexCount).toBeGreaterThan(PolygonGeometry.fromCartesianPositions(ring).indexCount);
  });

  it('贴地缺省随面的大小放粗（包围盒对角线 / 48）：约 1000 km 见方的面只有 8192 个三角形，显式传 5000 仍以显式值为准', () => {
    const sampler = (lon: number, lat: number): number =>
      1500 + 800 * Math.sin(lon * 0.7) * Math.cos(lat * 0.9);
    // 本用例钉的是 maxEdgeLength 语义；自适应细分默认带 80 ms 墙钟上限（CLAMP_TIME_BUDGET_MS），
    // 大面两次构建会在不同的三角形处被截停 → 这里关闭时间闸保证逐位可重复。探针偏差细分
    // 也一并关掉（clampDeviationMetres: Infinity，第六轮起有这个选项）：这个起伏采样器下
    // 21 公里的三角形质心偏差约 2.4 米——旧阈值 3 米时本来就不红，第六轮起阈值收到 1 米
    // 就会再加一层，与「最长边上限决定三角形数」无关。
    const build = (ring: Cartesian3[], maxEdgeLength?: number) =>
      PolygonGeometry.fromCartesianPositions(ring, {
        heightReference: 'clampToGround',
        sampleHeight: sampler,
        clampTimeBudgetMs: Infinity,
        clampDeviationMetres: Number.POSITIVE_INFINITY,
        ...(maxEdgeLength !== undefined ? { maxEdgeLength } : {}),
      });

    // 9°×9° @ 30°N：ENU 包围盒东西 ~900 km、南北 ~1026 km → 对角线 L ≈ 1365 km，
    // L / 48 ≈ 28.4 km（在 5–50 km 之间）。earcut 三角形的最长边是球面对角线
    // ~1350 km：1350 / 32 = 42.2 km > 28.4，1350 / 64 = 21.1 km ≤ 28.4 → 深度 6
    // → 2 × 4^6 = 8192 个三角形（固定 5 公里时是深度 9、约 52 万个）。
    const ring9 = squareRing(110, 30, 4.5);
    const byRule9 = clampedDefaultOf(ring9);
    expect(byRule9).toBeGreaterThan(CLAMPED_MIN_LIMIT); // 自检：不在下限上
    expect(byRule9).toBeLessThan(LIMIT);                // 自检：也不在上限上
    const defaults9 = build(ring9);
    expectValidBuffers(defaults9);
    expect(defaults9.indexCount / 3).toBe(2 * 4 ** 6);
    expect(maxEdgeMetres(meshOf(defaults9))).toBeLessThanOrEqual(LIMIT + 1);
    // 缺省值就是规则算出的那个数：索引表与显式传「L / 48」逐位相同。
    const byExplicit9 = build(ring9, byRule9);
    expect(defaults9.vertexCount).toBe(byExplicit9.vertexCount);
    expect(Array.from(defaults9.indices)).toEqual(Array.from(byExplicit9.indices));

    // 6°×6° @ 30°N（夹具更轻，承载「显式 5000」的对照）：L ≈ 902 km → 缺省 18.8 km
    // （面更小，缺省更细）→ 球面对角线 ~871 km，871 / 64 = 13.6 km ≤ 18.8 →
    // 深度 6 → 8192 个。同一个面显式传 5000：871 / 128 = 6.8 km > 5 → 深度 8 →
    // 131072 个，以显式值为准。
    const ring6 = squareRing(110, 30, 3);
    expect(clampedDefaultOf(ring6)).toBeLessThan(byRule9);
    const defaults6 = build(ring6);
    expect(defaults6.indexCount / 3).toBe(2 * 4 ** 6);
    const fixed6 = build(ring6, CLAMPED_MIN_LIMIT);
    expect(fixed6.indexCount / 3).toBeGreaterThanOrEqual(2 * 4 ** 8);
    expect(defaults6.indexCount).toBeLessThan(fixed6.indexCount);

    // 上限 50 公里：对角线 ≥ 2400 km 的面缺省就是 50000（24°×24°，L ≈ 3673 km），
    // 与显式传 50000 逐位相同。
    const huge = squareRing(110, 30, 12);
    expect(clampedDefaultOf(huge)).toBe(LIMIT); // 自检：这个面落在上限上
    const hugeDefaults = build(huge);
    const hugeExplicit = build(huge, LIMIT);
    expect(hugeDefaults.vertexCount).toBe(hugeExplicit.vertexCount);
    expect(Array.from(hugeDefaults.indices)).toEqual(Array.from(hugeExplicit.indices));
  });

  it.each([
    { name: '50000', maxEdgeLength: LIMIT, triangles: 2 * 4 ** 5 },
    { name: '0（关闭）', maxEdgeLength: 0, triangles: 2 },
  ])('贴地模式显式传 maxEdgeLength $name 时以显式值为准：索引表与「不贴地 + 同一个值」逐位相同', ({ maxEdgeLength, triangles }) => {
    // 8°×8° 四边形：球面对角线 ~1150 km，50 公里上限下是 2 × 4^5 = 2048 个三角形
    // （见上面「大四边形」用例）；贴地缺省对这个面约 24.9 km（包围盒对角线
    // ~1197 km / 48），会切到 2 × 4^6 = 8192 个。显式的 50000 / 0 都不被贴地
    // 缺省覆盖。
    //
    // 采样器取常量（2026-11-28 起）：贴地多边形在最长边细分之后还会按地形起伏做质心
    // 偏差驱动的自适应细分（PolygonGeometry._refineByClampDeviation，阈值 3 米）——这个
    // 面按 50 公里切出的三角形在起伏采样器 1500 + 800·sin(0.7·lon)·cos(0.9·lat) 下质心
    // 偏差达 7.2 米，索引表不再只由 maxEdgeLength 决定。本用例钉的是「显式 maxEdgeLength
    // 不被贴地缺省覆盖」，所以用平地采样器把自适应细分排除在外（平地上它一个三角形都
    // 不加）；起伏采样器下的自适应细分见 polygonClampAdaptive.spec.ts。
    const ring = squareRing(114, 33, 4);
    const sampler = (): number => 1500;
    const clamped = PolygonGeometry.fromCartesianPositions(ring, {
      heightReference: 'clampToGround',
      sampleHeight: sampler,
      maxEdgeLength,
    });
    const plain = PolygonGeometry.fromCartesianPositions(ring, { maxEdgeLength });
    expect(clamped.indexCount / 3).toBe(triangles);
    expect(clamped.vertexCount).toBe(plain.vertexCount);
    expect(Array.from(clamped.indices)).toEqual(Array.from(plain.indices));
    // 确实贴了地（不是把贴地选项丢了）：首顶点是环顶点，落在采样高程上。
    const [lon0, lat0] = lonLatOf(ring[0]);
    const first = meshOf(clamped).pos[0];
    expect(Math.abs(heightOf(first) - sampler(lon0, lat0))).toBeLessThan(1.0);
    // 反证「以显式值为准」：不传的话走贴地缺省（这个面约 24.9 km），三角形数不同。
    const withoutExplicit = PolygonGeometry.fromCartesianPositions(ring, {
      heightReference: 'clampToGround',
      sampleHeight: sampler,
    });
    expect(withoutExplicit.indexCount).not.toBe(clamped.indexCount);
  });

  it('不贴地时缺省上限仍是 50 公里：8°×8° 四边形的三角形数与显式传 50000 相同', () => {
    const ring = squareRing(114, 33, 4);
    const explicit = PolygonGeometry.fromCartesianPositions(ring, { maxEdgeLength: LIMIT });
    expect(explicit.indexCount / 3).toBe(2 * 4 ** 5);
    const defaults = PolygonGeometry.fromCartesianPositions(ring);
    expect(defaults.indexCount).toBe(explicit.indexCount);
    expect(defaults.vertexCount).toBe(explicit.vertexCount);
    expect(Array.from(defaults.indices)).toEqual(Array.from(explicit.indices));
    expect(Array.from(defaults.vertices)).toEqual(Array.from(explicit.vertices));
    // 写了 'clampToGround' 但没给采样器 → 按 'none' 处理，缺省同样是 50 公里。
    const noSampler = PolygonGeometry.fromCartesianPositions(ring, { heightReference: 'clampToGround' });
    expect(noSampler.indexCount).toBe(explicit.indexCount);
    expect(Array.from(noSampler.indices)).toEqual(Array.from(explicit.indices));
  });

  it('关闭（0 / Infinity / NaN / 负数）：顶点数与索引数不变，输出逐位相同', () => {
    const ring = squareRing(114, 33, 4);
    const off = PolygonGeometry.fromCartesianPositions(ring, { maxEdgeLength: 0 });
    expect(off.vertexCount).toBe(4);
    expect(off.indexCount).toBe(6);
    for (const value of [Infinity, NaN, -1, -1e9]) {
      const other = PolygonGeometry.fromCartesianPositions(ring, { maxEdgeLength: value });
      expect(other.vertexCount).toBe(off.vertexCount);
      expect(other.indexCount).toBe(off.indexCount);
      expect(Array.from(other.vertices)).toEqual(Array.from(off.vertices));
      expect(Array.from(other.indices)).toEqual(Array.from(off.indices));
    }
  });

  it('边长小于上限的多边形：默认输出与关闭加密逐位相同（54 页热力块那种小块）', () => {
    const ring = squareRing(113.5, 28, 0.05); // ~5 km 边
    const off = PolygonGeometry.fromCartesianPositions(ring, { maxEdgeLength: 0 });
    const dense = PolygonGeometry.fromCartesianPositions(ring);
    expect(dense.vertexCount).toBe(off.vertexCount);
    expect(dense.indexCount).toBe(off.indexCount);
    expect(Array.from(dense.vertices)).toEqual(Array.from(off.vertices));
    expect(Array.from(dense.indices)).toEqual(Array.from(off.indices));
  });

  it('总量安全阀：三角形触顶后停止细分并告警一次，输出有界', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const verts = vertsOf(equilateralTriangle((900 * 1000) / EARTH));
      const indices = subdivide(new Uint32Array([0, 1, 2]), verts, LIMIT, unitMidpointOf(verts), 7);
      expect(indices.length % 3).toBe(0);
      const triangles = indices.length / 3;
      // 不触顶时这个三角形完整细分是 4^5 = 1024 个。上限取 7：叶三角形数 ≤
      // 上限 − 1 + 4 + 3 × 17（触顶前最后一次细分之后，栈上待处理的节点每个只
      // 落 1 个叶三角形），补切只是把被拒的叶子沿邻居切出的少数切点再分几刀
      // ——总数必须明显小于完整细分。
      expect(triangles).toBeGreaterThanOrEqual(4);
      expect(triangles).toBeLessThan(4 ** 5);
      expect(warn).toHaveBeenCalledTimes(1);
    } finally {
      warn.mockRestore();
    }
  });
});

// ── 球面朝向校正 ──────────────────────────────────────────────────────────────

/** 一个待检查的形状：外环 + 可选的洞，顶点都在单位球上。 */
interface Shape {
  ring: Cartesian3[];
  holes: Cartesian3[][];
}

describe('PolygonGeometry 球面朝向校正', () => {
  /**
   * 赤道细带环：首顶点在 (0°, 0°)，其余顶点沿赤道北侧、南侧各排成一条细带
   * （经度 80° → 100°，纬度带符号、大小随机 0.1°–0.6°），绕成一枚两头尖的梭子。
   *
   * PolygonGeometry 在**首顶点**的局部东—北平面上三角化，离首顶点 90° 的经度
   * 90° 是投影的地平线。细带有一半在它以东（经度 > 90°）：那一段的投影折了
   * 回来，earcut 在平面上切出的逆时针三角形放回球面后几何法向朝内。这种
   * 三角形最长边细分会把每一个放大成 4^深度 个朝内的后代。
   *
   * @param bandPoints 每一侧的带内顶点数
   * @param withHoles  在带内放 3 个很小的方洞
   */
  const lensRing = (bandPoints: number, seed: number, withHoles: boolean): Shape => {
    const rand = mulberry32(seed);
    const north: Cartesian3[] = [];
    const south: Cartesian3[] = [];
    for (let i = 0; i <= bandPoints; i++) {
      const lon = 80 + (20 * i) / bandPoints;
      north.push(onUnitSphere(lon, 0.1 + rand() * 0.5));
      south.push(onUnitSphere(lon, -(0.1 + rand() * 0.5)));
    }
    // 首顶点 → 北侧自西向东 → 南侧自东向西 → 回到首顶点
    south.reverse();
    const ring = [onUnitSphere(0, 0), ...north, ...south];
    const holes: Cartesian3[][] = [];
    if (withHoles) {
      // 半边长 0.04°、居中在赤道上：带的半宽处处 ≥ 0.1°，洞一定在带内
      for (let h = 0; h < 3; h++) {
        holes.push(squareRing(84 + h * 6 + rand(), 0, 0.04));
      }
    }
    return { ring, holes };
  };

  /** 固定种子 1..40 里第一个「校正引入之前的索引表就有朝内三角形」的形状。 */
  const firstTriggering = (
    make: (seed: number) => Shape,
  ): { shape: Shape; raw: ReturnType<typeof rawEarcutTable> } | null => {
    for (let seed = 1; seed <= 40; seed++) {
      const shape = make(seed);
      const raw = rawEarcutTable(shape.ring, shape.holes);
      if (raw.table.length > 0 && countInward(raw.points, raw.table) > 0) {
        return { shape, raw };
      }
    }
    return null;
  };

  it.each([
    { name: '约 25 顶点', bandPoints: 12, withHoles: false },
    { name: '约 60 顶点', bandPoints: 30, withHoles: false },
    { name: '约 100 顶点 + 3 个洞', bandPoints: 48, withHoles: true },
  ])('针状三角形朝内的形状（$name）：默认与关闭两种模式的朝内三角形数都是 0', ({ bandPoints, withHoles }) => {
    // 总量安全阀若触顶会 console.warn；这里不让它刷进测试输出
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const found = firstTriggering((seed) => lensRing(bandPoints, seed, withHoles));
      if (!found) {
        throw new Error('固定种子 1..40 里没有找到会触发朝内三角形的形状，夹具需要调整');
      }
      const { shape, raw } = found;
      // 前提：校正引入之前的索引表（即 earcut 的原始输出）确实有朝内的三角形
      expect(countInward(raw.points, raw.table)).toBeGreaterThan(0);

      // 关闭细分：输出就是 earcut 的原始表，校正后全部朝外；顶点数、索引数不变
      const off = meshOf(PolygonGeometry.fromCartesianPositions(shape.ring, {
        holes: shape.holes, maxEdgeLength: 0,
      }));
      expect(countInward(off.pos, off.buffers.indices)).toBe(0);
      expect(off.buffers.indexCount).toBe(raw.table.length);
      expect(off.buffers.vertexCount).toBe(raw.points.length);

      // 默认：细分把每个朝内的原始三角形放大成一片朝内的后代，校正后同样全部
      // 朝外；三角形数、顶点数与「不校正的直接细分」一致（校正只对调下标）
      const dense = meshOf(PolygonGeometry.fromCartesianPositions(shape.ring, {
        holes: shape.holes,
      }));
      expect(countInward(dense.pos, dense.buffers.indices)).toBe(0);
      const verts = vertsOf(raw.points);
      const uncorrected = subdivide(raw.table, verts, LIMIT, unitMidpointOf(verts));
      expect(dense.buffers.indexCount).toBe(uncorrected.length);
      expect(dense.buffers.vertexCount).toBe(verts.x.length);
    } finally {
      warn.mockRestore();
    }
  });

  it('没有朝内三角形的形状：索引表逐位不变（关闭 = earcut 原始表；默认 = 不校正的直接细分）', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const clean: Shape[] = [
        { ring: squareRing(114, 33, 4), holes: [] },                 // 8°×8° 大四边形
        { ring: squareRing(113.5, 28, 0.5), holes: [] },             // 1° 方形
        { ring: equilateralTriangle((900 * 1000) / EARTH), holes: [] }, // 孤立大三角形
        { ring: squareRing(110, 30, 3), holes: [squareRing(110, 30, 1)] }, // 带洞
        {
          ring: [
            onUnitSphere(175, -10), onUnitSphere(-175, -10),
            onUnitSphere(-175, 10), onUnitSphere(175, 10),
          ],
          holes: [],
        },                                                          // 跨 180° 经线
      ];
      for (const { ring, holes } of clean) {
        const raw = rawEarcutTable(ring, holes);
        // 前提：这些形状本来就没有朝内的三角形
        expect(countInward(raw.points, raw.table)).toBe(0);

        const off = PolygonGeometry.fromCartesianPositions(ring, { holes, maxEdgeLength: 0 });
        expect(Array.from(off.indices)).toEqual(Array.from(raw.table));

        const verts = vertsOf(raw.points);
        const uncorrected = subdivide(raw.table, verts, LIMIT, unitMidpointOf(verts));
        const dense = PolygonGeometry.fromCartesianPositions(ring, { holes });
        expect(Array.from(dense.indices)).toEqual(Array.from(uncorrected));
        expect(dense.vertexCount).toBe(verts.x.length);
      }
    } finally {
      warn.mockRestore();
    }
  });
});

// ── PolylineGeometry ─────────────────────────────────────────────────────────

describe('PolylineGeometry maxEdgeLength：默认模式沿球面弧加密', () => {
  /** 赤道上（半径 radius）沿 +lon 方向 distanceKm 处的点。 */
  const alongEquator = (distanceKm: number, radius = 1): Cartesian3 => {
    const theta = (distanceKm * 1000) / EARTH;
    return new Cartesian3(radius * Math.cos(theta), radius * Math.sin(theta), 0);
  };

  /** 与实现同式的地面弧长（米）：两端径向夹角 × 平均半径 × 地球半径。 */
  const groundArcMetres = (a: Cartesian3, b: Cartesian3): number => {
    const ra = Cartesian3.magnitude(a);
    const rb = Cartesian3.magnitude(b);
    const dot = Cartesian3.dot(
      Cartesian3.normalize(a, new Cartesian3()),
      Cartesian3.normalize(b, new Cartesian3()),
    );
    const angle = Math.acos(dot < -1 ? -1 : dot > 1 ? 1 : dot);
    return angle * ((ra + rb) / 2) * EARTH;
  };

  /** screenSpaceWidth 模式的中心线点序列（每子段 4 顶点 [L0, R0, L1, R1]）。 */
  const centreline = (buffers: InterleavedGeometryBuffers): Cartesian3[] => {
    const segments = buffers.indexCount / 6;
    const pts: Cartesian3[] = [];
    for (let s = 0; s < segments; s++) {
      const o = s * 4 * STRIDE;
      pts.push(new Cartesian3(buffers.vertices[o], buffers.vertices[o + 1], buffers.vertices[o + 2]));
    }
    const last = (segments - 1) * 4 * STRIDE + 2 * STRIDE;
    pts.push(new Cartesian3(
      buffers.vertices[last], buffers.vertices[last + 1], buffers.vertices[last + 2],
    ));
    return pts;
  };

  it('3012.5 公里两点线段（赤道上，大地高 = 0 → 缺省走 5 公里近地规则）：顶点数 = 4 × ceil(弧长 / 5 公里)，uv.u 单调且末值 ≈ 弧长', () => {
    // 口径（2026-11-27）：赤道上的两点大地高都是 0，两端都贴地 → 缺省上限是近地的
    // 5 公里，不再是 50 公里。线长取 3012.5 公里：/ 5 = 602.5，远离整数边界
    // （原 3010 / 5 = 602.0 恰在边界上，ceil 的结果随舍入翻 602 / 603）。
    const a = alongEquator(0);
    const b = alongEquator(3012.5);
    const buffers = PolylineGeometry.fromCartesianPositions([a, b], { screenSpaceWidth: true });
    const arc = groundArcMetres(a, b);
    const steps = Math.ceil(arc / NEAR_GROUND_LIMIT);
    expect(steps).toBe(603);
    expect(buffers.vertexCount).toBe(4 * steps);
    expect(buffers.indexCount).toBe(6 * steps);

    let prev = -Infinity;
    let lastU = 0;
    for (let i = 0; i < buffers.vertexCount; i++) {
      const u = buffers.vertices[i * STRIDE + 6];
      const v = buffers.vertices[i * STRIDE + 7];
      expect(u).toBeGreaterThanOrEqual(prev);
      expect(v === 0 || v === 1).toBe(true);
      prev = u;
      lastU = u;
    }
    // 末值 = 各子段弦长之和 ≈ 真实弧长
    expect(Math.abs(lastU / (arc / EARTH) - 1)).toBeLessThan(1e-5);
    // 对照：显式传 50 公里时不叠加近地规则 → ceil(3012.5 / 50) = 61 段
    const byLimit = PolylineGeometry.fromCartesianPositions([a, b], {
      screenSpaceWidth: true, maxEdgeLength: LIMIT,
    });
    expect(byLimit.vertexCount).toBe(4 * 61);
  });

  it('子点角度均匀、半径线性插值（1.0 → 1.08 的同壳段）', () => {
    const a = alongEquator(0, 1.0);
    const b = alongEquator(2300, 1.08);
    const buffers = PolylineGeometry.fromCartesianPositions([a, b], { screenSpaceWidth: true });
    const steps = Math.ceil(groundArcMetres(a, b) / LIMIT);
    const pts = centreline(buffers);
    expect(pts.length).toBe(steps + 1);
    const total = angleBetween(a, b);
    for (let k = 0; k <= steps; k++) {
      const p = pts[k];
      expect(Math.abs(angleBetween(a, p) - (k / steps) * total)).toBeLessThan(1e-6);
      expect(Math.abs(Cartesian3.magnitude(p) - (1 + 0.08 * (k / steps)))).toBeLessThan(1e-6);
    }
  });

  it('地面 → 卫星的跨壳段不细分（直线段保持原样）', () => {
    const ground = new Cartesian3(1, 0, 0);
    const satellite = new Cartesian3(6.6 * Math.cos(Math.PI / 3), 6.6 * Math.sin(Math.PI / 3), 0);
    const buffers = PolylineGeometry.fromCartesianPositions([ground, satellite], {
      screenSpaceWidth: true,
    });
    expect(buffers.vertexCount).toBe(4);
    expect(buffers.indexCount).toBe(6);
    const off = PolylineGeometry.fromCartesianPositions([ground, satellite], {
      screenSpaceWidth: true, maxEdgeLength: 0,
    });
    expect(Array.from(buffers.vertices)).toEqual(Array.from(off.vertices));
  });

  it('同壳判据的边界：半径差 9% 加密、12% 不加密', () => {
    const a = new Cartesian3(1, 0, 0);
    const near = new Cartesian3(1.09 * Math.cos(0.1745), 1.09 * Math.sin(0.1745), 0);
    const far = new Cartesian3(1.12 * Math.cos(0.1745), 1.12 * Math.sin(0.1745), 0);
    const densified = PolylineGeometry.fromCartesianPositions([a, near], { screenSpaceWidth: true });
    expect(densified.vertexCount).toBeGreaterThan(4);
    const untouched = PolylineGeometry.fromCartesianPositions([a, far], { screenSpaceWidth: true });
    expect(untouched.vertexCount).toBe(4);
  });

  it('贴地模式保持现状（本例 96 公里：≥ 32 步 / ≤ 2° / 每份 ≤ 5 公里三条规则里 32 最大，maxEdgeLength 不生效）', () => {
    // 口径（2026-11-27）：贴地份数 = min(4096, max(ceil(夹角 / 2°), 32, ceil(地面弧长 / 5000)))。
    // 1° 经差 @30°N（单位球，地心纬度 30°）：径向夹角 ≈ 0.866°、弧长 ≈ 96 公里 →
    // ceil(96 / 5) = 20 < 32 → 仍是 32 份（1250 公里那种长段才由 5 公里规则接管，
    // 见 polylineGroundDensify.spec.ts）。
    const a = onUnitSphere(110, 30);
    const b = onUnitSphere(111, 30);
    const clamped = PolylineGeometry.fromCartesianPositions([a, b], {
      heightReference: 'clampToGround', sampleHeight: () => 0, screenSpaceWidth: true,
    });
    expect(clamped.vertexCount).toBe(32 * 4);
    const plain = PolylineGeometry.fromCartesianPositions([a, b], {
      heightReference: 'clampToGround', sampleHeight: () => 0, screenSpaceWidth: true,
      maxEdgeLength: 0,
    });
    expect(Array.from(clamped.vertices)).toEqual(Array.from(plain.vertices));
  });

  it('关闭（0 / Infinity / NaN / 负数）：4 顶点，输出逐位相同', () => {
    const a = alongEquator(0);
    const b = alongEquator(3010);
    const off = PolylineGeometry.fromCartesianPositions([a, b], {
      screenSpaceWidth: true, maxEdgeLength: 0,
    });
    expect(off.vertexCount).toBe(4);
    for (const value of [Infinity, NaN, -1]) {
      const other = PolylineGeometry.fromCartesianPositions([a, b], {
        screenSpaceWidth: true, maxEdgeLength: value,
      });
      expect(other.vertexCount).toBe(off.vertexCount);
      expect(other.indexCount).toBe(off.indexCount);
      expect(Array.from(other.vertices)).toEqual(Array.from(off.vertices));
    }
  });

  it('短线（4 公里）默认输出与关闭加密逐位相同（赤道上的线大地高 = 0，缺省上限是近地的 5 公里）', () => {
    // 口径（2026-11-27）：这条线两端都贴地，缺省上限 5 公里（原用例的 10 公里现在会被
    // 切成 2 份）；4 公里在 5 公里以内，不加密。
    const a = alongEquator(0);
    const b = alongEquator(4);
    const off = PolylineGeometry.fromCartesianPositions([a, b], {
      screenSpaceWidth: true, maxEdgeLength: 0,
    });
    const dense = PolylineGeometry.fromCartesianPositions([a, b], { screenSpaceWidth: true });
    expect(Array.from(dense.vertices)).toEqual(Array.from(off.vertices));
  });

  it('多段折线（赤道，大地高 = 0 → 缺省 5 公里）：各段独立加密，原折线点原样出现在接缝处', () => {
    // 口径（2026-11-27）：赤道上的点两端都贴地，缺省上限 5 公里。段长取 412.5 / 732.5
    // 公里：/ 5 = 82.5 / 146.5，远离整数边界（原 410 / 730 除以 5 恰是 82 / 146）。
    const p0 = alongEquator(0);
    const p1 = alongEquator(412.5);
    const p2 = alongEquator(1145);
    const buffers = PolylineGeometry.fromCartesianPositions([p0, p1, p2], {
      screenSpaceWidth: true,
    });
    const s1 = Math.ceil(groundArcMetres(p0, p1) / NEAR_GROUND_LIMIT);
    const s2 = Math.ceil(groundArcMetres(p1, p2) / NEAR_GROUND_LIMIT);
    expect(s1).toBe(83);  // 412.5 / 5 = 82.5
    expect(s2).toBe(147); // 732.5 / 5 = 146.5
    expect(buffers.vertexCount).toBe(4 * (s1 + s2));
    const pts = centreline(buffers);
    expect(pts.length).toBe(s1 + s2 + 1);
    expect(Cartesian3.distance(pts[0], p0)).toBeLessThan(1e-6);
    expect(Cartesian3.distance(pts[s1], p1)).toBeLessThan(1e-6);
    expect(Cartesian3.distance(pts[s1 + s2], p2)).toBeLessThan(1e-6);
  });

  it('退化输入不产生 NaN（重复点 / 零向量）', () => {
    const cases: Cartesian3[][] = [
      [new Cartesian3(1, 0, 0), new Cartesian3(1, 0, 0), new Cartesian3(0, 1, 0)],
      [new Cartesian3(0, 0, 0), new Cartesian3(1, 0, 0)],
    ];
    for (const pts of cases) {
      const buffers = PolylineGeometry.fromCartesianPositions(pts, { screenSpaceWidth: true });
      expect(buffers.vertices.every((f) => Number.isFinite(f))).toBe(true);
      expect(buffers.indexCount).toBe(buffers.indices.length);
    }
  });

  it('严格对跖且步数为偶数：t = 0.5 处退化为垂直方向，不产生 NaN', () => {
    const a = new Cartesian3(1, 0, 0);
    const b = new Cartesian3(-1, 0, 0);
    // 步数为偶数由构造保证：先定 798 步，再取上限 = 弧长 / 798 + 1（弧长用与实现
    // 同式的 groundArcMetres），于是 ceil(弧长 / 上限) = ceil(798 × 弧长 / (弧长 + 798))
    // 必然是 798——不依赖「半周长除以某个手挑的上限恰好是偶数」这种前提。
    const arc = groundArcMetres(a, b);
    const steps = 798;
    const limit = arc / steps + 1;
    const buffers = PolylineGeometry.fromCartesianPositions([a, b], {
      screenSpaceWidth: true, maxEdgeLength: limit,
    });
    expect(buffers.vertexCount).toBe(4 * steps);
    expect(buffers.indexCount).toBe(6 * steps);
    expect(buffers.vertices.every((f) => Number.isFinite(f))).toBe(true);

    const pts = centreline(buffers);
    expect(pts).toHaveLength(steps + 1);
    // 偶数步一定经过 t = 0.5：第 steps / 2 个子段的末端。此时 lerp 恰为零向量，
    // 退化分支取垂直于两端径向的方向（这里是 (0, 0, 1)）。
    const middle = pts[steps / 2];
    expect(Cartesian3.distance(middle, new Cartesian3(0, 0, 1))).toBeLessThan(1e-6);
    expect(
      Math.abs(Cartesian3.dot(Cartesian3.normalize(middle, new Cartesian3()), a)),
    ).toBeLessThan(1e-6);
    expect(
      Math.abs(Cartesian3.dot(Cartesian3.normalize(middle, new Cartesian3()), b)),
    ).toBeLessThan(1e-6);
    // 其余子点落回两端（lerp 方向 ≈ ±a），整条线都在单位球上、无 NaN。
    for (const p of pts) {
      expect(Math.abs(Cartesian3.magnitude(p) - 1)).toBeLessThan(1e-6);
    }
  });

  it('单段加密步数上限（安全阀）：远离地球的坐标不会切出上亿个点', () => {
    const a = new Cartesian3(100, 0, 0);
    const b = new Cartesian3(0, 100, 0);
    const buffers = PolylineGeometry.fromCartesianPositions([a, b], { screenSpaceWidth: true });
    expect(buffers.vertexCount).toBe(4 * 4096);
  });
});

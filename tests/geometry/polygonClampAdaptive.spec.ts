/**
 * polygonClampAdaptive.spec.ts – 贴地多边形按地形起伏自适应加密（2026-11-28）。
 *
 * 缺陷：`heightReference: 'clampToGround'` 的多边形只把顶点贴到地表，顶点之间的三角形
 * 内部仍是平面片；最长边细分（贴地缺省 5–50 公里）只管三角形多大，不管地形起伏——
 * 一块平面片跨过山脊时整个面都在地形之下或之上。
 *
 * 修复：最长边细分之后做**探针偏差驱动**的红—绿细分（`PolygonGeometry._refineByClampDeviation`）：
 * 对每个贴地叶三角形 (a, b, c)（高程 ha / hb / hc 由贴地点反推，不重复采样）在 4 处探针
 * 采样（第三轮起；原只测质心）：质心方向处的 hc' 与 (ha + hb + hc) / 3 比，三条边中点处
 * 的 h 与两端高程平均比；任一偏差 > CLAMP_TRIANGLE_DEVIATION_METRES 且三角形地面
 * 尺寸（最长边的地面长度）> CLAMP_MIN_TRIANGLE_METRES 且预算未用完 → 红色一分为四，
 * 邻居按既有红—绿机制补切（无 T 形接缝）。之后只要还有叶子变红，就从当前索引表
 * 出发再跑一轮红判定 + 绿补切，直到没有叶三角形变红（轮数上限 CLAMP_TRIANGLE_MAX_ROUNDS
 * = 16，尺寸下限保证收敛）——后置条件：收敛后每个大于下限的叶三角形 4 处探针偏差 ≤ 阈值。
 * 边中点与切点同一位置、相邻三角形共享，经记忆化平均每个三角形只多约 1.5 次采样。
 *
 * 缺省值第六轮（2026-12-06）起：探针偏差 3 → **1 米**、最小三角形 150 → **60 米**（与地表
 * 图元深度偏置 1.5 米 / z12 地形网格格距约 130 米挂钩，依据见 src/math/GeodeticHeight.ts），
 * 细分改成**按层推进**（每轮每个红叶子只切一刀，预算用完时各处粗细一致）——这两条由
 * tests/geometry/clampOverTerrainRefinement.spec.ts 钉住。本 spec 的公共接口用例跟着新缺省
 * 走；白盒用例的阈值 / 下限是显式输入，仍用第三轮的数字（3 米 / 150 米，预算按它设计）。
 *
 * 预算（第三轮起）：建几何期间采样器走 `createClampSampleBudget`——按经纬度量化（1e-7°）
 * 记忆化 + 调用计数，每个多边形最多 CLAMP_MAX_POLYGON_SAMPLES（60000）次采样器调用；
 * 红判定要求剩余预算 ≥ 7（4 探针 + 最多 3 切点），用完即停止细分（剩余叶三角形保持）、
 * 单遍不重采、不告警。墙钟时间上限（第四轮起）CLAMP_TIME_BUDGET_MS = 80 毫秒与采样预算
 * 并行、谁先到谁停（每 64 次探针读一次时钟；选项 `clampTimeBudgetMs`，`Infinity` 关闭、
 * `0` = 不细分）。三角形数另有硬上限 CLAMP_MAX_TRIANGLES（120000）。不再「超预算 →
 * 阈值翻倍 → 从头来」：那种整轮重采让 14 页 0.6°×0.4° 的面首建 12 秒 / 9 万次采样、换机位
 * 后重建 480 秒。非贴地多边形逐位不变。
 *
 * 本 spec 钉住：
 *   (a) 起伏采样器、不撞预算：三角形数增加、每个 > 150 米 的叶三角形 4 处探针偏差 ≤ 阈值
 *       （独立复算：f32 顶点 → 质心 / 边中点方向 → 采样器）、网格连续（无 T 形接缝 / 重叠）、
 *       顶点仍贴地、法线朝外、绕序不变；
 *   (b) 常量采样器：三角形数与索引表和「只做最长边细分」完全相同（8°×8° 显式 50000
 *       → 2 × 4^5 = 2048，贴地缺省 → 2 × 4^6 = 8192，数字来自 surfaceDensify.spec）；
 *       不传时间上限（缺省）与关闭逐位相同；
 *   (c) 预算按采样次数 / 墙钟时间：公共接口下白噪声的采样器调用 ≤ 60000、三角形数
 *       ≤ 120000；时间闸 0 → 不细分（三角形数 = 最长边细分的 512）、1 毫秒 → 介于不细分
 *       与不限时之间；白盒（同一采样器贴地 + 细分，小预算）下调用次数 ≤ 预算、同一个量化
 *       格点不被原采样器采两次、记忆化确实命中、结果有界；时间闸 0 → 原样返回、0 次采样；
 *       预算充裕时切到 150 米尺寸下限即停；
 *   (d) 非贴地：采样器不被调用，输出与不传采样器逐位相同。
 *
 * 夹具约定（同 surfaceDensify.spec.ts）：单位球上的经纬度点用三角函数直接构造；贴地后
 * 顶点 = 椭球面点（参数纬度）× (1 + h / R)，高程按同口径闭式反推。纯几何路径，node 直接跑。
 */
import { describe, expect, it, vi } from 'vitest';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Measure } from '../../src/analysis/Measure';
import { PolygonGeometry, createClampSampleBudget } from '../../src/geometry/PolygonGeometry';
import type { ClampSampleBudget, PolygonGeometryOptions } from '../../src/geometry/PolygonGeometry';
import { GeometryPipeline } from '../../src/geometry/GeometryPipeline';
import type { InterleavedGeometryBuffers } from '../../src/geometry/GeometryPipeline';
import {
  CLAMP_MAX_POLYGON_SAMPLES,
  CLAMP_MAX_TRIANGLES,
  CLAMP_MIN_TRIANGLE_METRES,
  CLAMP_TIME_BUDGET_MS,
  CLAMP_TRIANGLE_DEVIATION_METRES,
  CLAMP_TRIANGLE_MAX_ROUNDS,
} from '../../src/math/GeodeticHeight';

const EARTH = Measure.EARTH_SCALE;             // 1 归一化单位 = 6378137 米
const STRIDE = GeometryPipeline.VERTEX_STRIDE; // p3 n3 uv2 = 8 float
const E2 = 1 - Measure.POLAR_RATIO * Measure.POLAR_RATIO;
/** 缺省的探针偏差阈值（米）——写死数字，不从实现常量抄。第六轮起 1 米（低于深度偏置 1.5 米）。 */
const DEFAULT_DEVIATION = 1.0;
/** 缺省的不再细分的三角形地面尺寸下限（米，最长边的地面长度）。第六轮起 60 米。 */
const DEFAULT_MIN_TRIANGLE = 60;
/**
 * 白盒用例的显式输入：探针偏差阈值 / 最小三角形（米）。任何合法值都行，这里沿用第三轮的
 * 数字（3 米 / 150 米）——白盒用例的采样预算（40 / 4096）是按它设计的。
 */
const DEVIATION = 3.0;
const MIN_TRIANGLE = 150;
/** 每个多边形每次建几何的采样器调用上限。 */
const MAX_POLYGON_SAMPLES = 60_000;
/** 三角形数硬上限。 */
const MAX_TRIANGLES = 120_000;
/** 红判定 + 绿补切的轮数上限。 */
const MAX_ROUNDS = 16;
/** 细分的墙钟时间上限缺省值（毫秒），第四轮起。 */
const TIME_BUDGET_MS = 80;
/** 默认模式 maxEdgeLength 的缺省值（米）。 */
const LIMIT = 50_000;

// ── 夹具 ─────────────────────────────────────────────────────────────────────

/** 单位球上的经纬度点（|p| = 1，浮点舍入内）。 */
function onUnitSphere(lonDeg: number, latDeg: number): Cartesian3 {
  const lon = lonDeg * Math.PI / 180;
  const lat = latDeg * Math.PI / 180;
  const cosLat = Math.cos(lat);
  return new Cartesian3(cosLat * Math.cos(lon), cosLat * Math.sin(lon), Math.sin(lat));
}

/** 以 (lon, lat) 为中心、半边长 halfDeg 的方形环（边长 = 2 × halfDeg）。 */
function squareRing(lon: number, lat: number, halfDeg: number): Cartesian3[] {
  return [
    onUnitSphere(lon - halfDeg, lat - halfDeg),
    onUnitSphere(lon + halfDeg, lat - halfDeg),
    onUnitSphere(lon + halfDeg, lat + halfDeg),
    onUnitSphere(lon - halfDeg, lat + halfDeg),
  ];
}

/**
 * 起伏采样器：两个方向的波长都是 0.15°（约 16 公里）、振幅 400 米的正弦栅格。
 * 曲率 ~7×10⁵ 米/度²：2.4–3.7 公里的三角形质心偏差上百米，要切 3 层（到约 0.3–0.45
 * 公里）才降到 3 米以下；150 米的三角形偏差只有 ~0.2 米。
 */
function bumpy(lon: number, lat: number): number {
  return 400 * Math.cos((2 * Math.PI * (lon - 110)) / 0.15) * Math.cos((2 * Math.PI * (lat - 30)) / 0.15);
}

/** 可复现的位置哈希白噪声（0 ~ amplitude 米）：相邻采样点的取值互不相关。 */
function noiseSampler(amplitude: number): (lon: number, lat: number) => number {
  return (lon, lat) => {
    const s = Math.sin(lon * 12.9898 + lat * 78.233) * 43758.5453;
    return amplitude * (s - Math.floor(s));
  };
}

// ── 网格读取与独立口径的几何量 ───────────────────────────────────────────────

interface Mesh {
  buffers: InterleavedGeometryBuffers;
  pos: Cartesian3[];
  nrm: Cartesian3[];
}

function meshOf(buffers: InterleavedGeometryBuffers): Mesh {
  const pos: Cartesian3[] = [];
  const nrm: Cartesian3[] = [];
  for (let i = 0; i < buffers.vertexCount; i++) {
    const o = i * STRIDE;
    pos.push(new Cartesian3(buffers.vertices[o], buffers.vertices[o + 1], buffers.vertices[o + 2]));
    nrm.push(new Cartesian3(buffers.vertices[o + 3], buffers.vertices[o + 4], buffers.vertices[o + 5]));
  }
  return { buffers, pos, nrm };
}

/** 真椭球约定下由归一化 ECEF 反推大地经纬度（度）——与 `Measure.clampToTerrain` 同式。 */
function lonLatOf(p: Cartesian3): [number, number] {
  return [
    Math.atan2(p.y, p.x) * 180 / Math.PI,
    Math.atan2(p.z / (1 - E2), Math.hypot(p.x, p.y)) * 180 / Math.PI,
  ];
}

/**
 * 贴地点的径向高（米）= (|p| / 该参数纬度的椭球面半径 − 1) × 赤道半径：正是采样器
 * 返回的高程（`clampToTerrain` 把椭球面点整体缩放 1 + h / R）。
 */
function heightMetres(p: Cartesian3): number {
  const lat = (lonLatOf(p)[1] * Math.PI) / 180;
  const sinLat = Math.sin(lat);
  const n = 1 / Math.sqrt(1 - E2 * sinLat * sinLat);
  const surfaceRadius = n * Math.sqrt(1 - E2 * (2 - E2) * sinLat * sinLat);
  return (Cartesian3.magnitude(p) / surfaceRadius - 1) * EARTH;
}

function triIndices(m: Mesh, t: number): [number, number, number] {
  return [m.buffers.indices[t * 3], m.buffers.indices[t * 3 + 1], m.buffers.indices[t * 3 + 2]];
}

/**
 * 两点的地面距离（米）：径向夹角 × 平均模长 × 地球半径。尺寸口径与实现一致（不取三维
 * 弦长——贴地点的高差会把它撑大）；f32 顶点方向的舍入折成约 0.6 米。
 */
function groundDistanceMetres(a: Cartesian3, b: Cartesian3): number {
  const dot = Cartesian3.dot(
    Cartesian3.normalize(a, new Cartesian3()),
    Cartesian3.normalize(b, new Cartesian3()),
  );
  const angle = Math.acos(dot < -1 ? -1 : dot > 1 ? 1 : dot);
  return angle * ((Cartesian3.magnitude(a) + Cartesian3.magnitude(b)) / 2) * EARTH;
}

/** 三角形的地面尺寸（米）= 最长边的地面距离。 */
function groundSizeMetres(m: Mesh, tri: [number, number, number]): number {
  const [ia, ib, ic] = tri;
  return Math.max(
    groundDistanceMetres(m.pos[ia], m.pos[ib]),
    groundDistanceMetres(m.pos[ib], m.pos[ic]),
    groundDistanceMetres(m.pos[ic], m.pos[ia]),
  );
}

/**
 * 三角形 4 个探针的偏差（米，独立复算，与实现同一判据）：质心方向 = normalize(a + b + c)
 * 处的采样高程 vs 三顶点高程平均；三条边中点方向 = normalize(p + q) 处的采样高程 vs 两端
 * 高程平均。全部用 f32 顶点 + 测试自己的采样器，不碰实现内部量。返回 4 处的最大偏差。
 */
function probeDeviations(
  m: Mesh,
  tri: [number, number, number],
  sampler: (lon: number, lat: number) => number,
): number[] {
  const [ia, ib, ic] = tri;
  const a = m.pos[ia];
  const b = m.pos[ib];
  const c = m.pos[ic];
  const heightAt = (p: Cartesian3): number => {
    const [lon, lat] = lonLatOf(p);
    return sampler(lon, lat);
  };
  const unit = (p: Cartesian3): Cartesian3 => Cartesian3.normalize(p, new Cartesian3());
  const direction = (u: Cartesian3, v: Cartesian3, w?: Cartesian3): Cartesian3 =>
    Cartesian3.normalize(
      new Cartesian3(u.x + v.x + (w?.x ?? 0), u.y + v.y + (w?.y ?? 0), u.z + v.z + (w?.z ?? 0)),
      new Cartesian3(),
    );
  const ha = heightAt(a);
  const hb = heightAt(b);
  const hc = heightAt(c);
  // 质心 = 三顶点（贴地点）方向之和；边中点 = 两端径向单位向量之和（实现的 arcMidpoint 同式）。
  return [
    Math.abs(heightAt(direction(a, b, c)) - (ha + hb + hc) / 3),
    Math.abs(heightAt(direction(unit(a), unit(b))) - (ha + hb) / 2),
    Math.abs(heightAt(direction(unit(b), unit(c))) - (hb + hc) / 2),
    Math.abs(heightAt(direction(unit(c), unit(a))) - (hc + ha) / 2),
  ];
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
      (a.x + b.x + c.x) / 3, (a.y + b.y + c.y) / 3, (a.z + b.z + c.z) / 3,
    );
    worst = Math.min(worst, Cartesian3.dot(n, centroid));
  }
  expect(worst).toBeGreaterThan(0);
}

/** 点是否落在某个环的边界大圆弧上（f32 顶点，容差 1e-6）。 */
function onRingBoundary(p: Cartesian3, rings: Cartesian3[][]): boolean {
  const u = Cartesian3.normalize(p, new Cartesian3());
  for (const ring of rings) {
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
      if (Cartesian3.dot(Cartesian3.cross(a, u, new Cartesian3()), n) < -1e-6) continue;
      if (Cartesian3.dot(Cartesian3.cross(u, b, new Cartesian3()), n) < -1e-6) continue;
      return true;
    }
  }
  return false;
}

/**
 * 网格连续（没有 T 形接缝、没有重叠）：没有无向边被 3 个及以上三角形使用；只被 1 个
 * 三角形使用的边都在环边界上。T 形接缝会让被切开的那条边在没切的一侧成为「假边界」。
 */
function expectConformingMesh(m: Mesh, rings: Cartesian3[][]): void {
  const edgeUse = new Map<number, number>();
  const offenders: string[] = [];
  const triCount = m.buffers.indexCount / 3;
  for (let t = 0; t < triCount; t++) {
    const [ia, ib, ic] = triIndices(m, t);
    for (const [p, q] of [[ia, ib], [ib, ic], [ic, ia]] as [number, number][]) {
      const key = Math.min(p, q) * 0x4000000 + Math.max(p, q);
      edgeUse.set(key, (edgeUse.get(key) ?? 0) + 1);
    }
  }
  let overUsed = 0;
  let offBoundary = 0;
  for (const [key, count] of edgeUse) {
    const hi = key % 0x4000000;
    const lo = (key - hi) / 0x4000000;
    if (count >= 3) {
      overUsed++;
      if (offenders.length < 8) offenders.push(`${lo}_${hi}×${count}`);
      continue;
    }
    if (count !== 1) continue;
    if (!onRingBoundary(m.pos[lo], rings) || !onRingBoundary(m.pos[hi], rings)) {
      offBoundary++;
      if (offenders.length < 8) offenders.push(`${lo}_${hi}`);
    }
  }
  expect(edgeUse.size).toBeGreaterThan(0);
  expect(overUsed, `被 3 个及以上三角形使用的边：${offenders.join(' ')}`).toBe(0);
  expect(offBoundary, `只被 1 个三角形使用且端点不在环边界上的边：${offenders.join(' ')}`).toBe(0);
}

/** 每个顶点都贴在采样高程上（f32 顶点：高度容差 1 米）。 */
function expectVerticesClamped(m: Mesh, sampler: (lon: number, lat: number) => number): void {
  for (let i = 0; i < m.pos.length; i++) {
    const [lon, lat] = lonLatOf(m.pos[i]);
    expect(Math.abs(heightMetres(m.pos[i]) - sampler(lon, lat)), `顶点 ${i} 的高程`).toBeLessThan(1);
  }
}

/**
 * 后置条件（独立复算）：每个地面尺寸 > 下限 + 1 米的叶三角形，4 个探针（质心 + 三条边
 * 中点）的偏差都 ≤ 阈值。1 米是 f32 顶点方向的舍入余量；容差 0.3 米 = 经纬度舍入
 * ~5e-6° × 采样器最大坡度（400·2π/0.15 ≈ 16700 米/度）≈ 0.1 米，各探针处取平均再留余量。
 * 阈值 / 下限缺省取实现的缺省值（公共接口的用例）；白盒用例传它们自己的显式输入。
 */
function expectLeavesWithinDeviation(
  m: Mesh,
  sampler: (lon: number, lat: number) => number,
  deviation: number = DEFAULT_DEVIATION,
  minTriangle: number = DEFAULT_MIN_TRIANGLE,
): { checked: number; worst: number } {
  const triCount = m.buffers.indexCount / 3;
  let checked = 0;
  let worst = 0;
  for (let t = 0; t < triCount; t++) {
    const tri = triIndices(m, t);
    const size = groundSizeMetres(m, tri);
    if (size <= minTriangle + 1) continue;
    const deviations = probeDeviations(m, tri, sampler);
    const names = ['质心', '边 ab 中点', '边 bc 中点', '边 ca 中点'];
    for (let p = 0; p < deviations.length; p++) {
      worst = Math.max(worst, deviations[p]);
      expect(
        deviations[p],
        `三角形 ${t}（地面尺寸 ${size.toFixed(0)} 米）${names[p]}的偏差`,
      ).toBeLessThanOrEqual(deviation + 0.3);
    }
    checked++;
  }
  return { checked, worst };
}

/**
 * 关闭墙钟时间上限：钉三角形数 / 采样次数的用例都显式传它，结果不随时钟波动
 * （缺省是 80 毫秒，见 CLAMP_TIME_BUDGET_MS；时间闸本身的用例在 (c) 末尾）。
 */
const TIME_OFF = { clampTimeBudgetMs: Number.POSITIVE_INFINITY };

/** 在 console.warn 监视下构建贴地多边形：返回网格与告警次数（本组用例不该有任何告警）；缺省关闭时间上限。 */
function buildClamped(
  ring: Cartesian3[],
  options: PolygonGeometryOptions,
): { mesh: Mesh; warned: number } {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
  try {
    const mesh = meshOf(PolygonGeometry.fromCartesianPositions(ring, {
      heightReference: 'clampToGround',
      ...TIME_OFF,
      ...options,
    }));
    return { mesh, warned: warn.mock.calls.length };
  } finally {
    warn.mockRestore();
  }
}

/** 白盒：PolygonGeometry 的探针偏差细分方法（绕开最长边细分，直接给定三角形表与采样预算）。 */
const refineByClampDeviation = (PolygonGeometry as unknown as {
  _refineByClampDeviation: (
    triangles: Uint32Array,
    verts: unknown,
    budget: ClampSampleBudget,
    deviationMetres: number,
    minTriangleMetres: number,
    maxTriangleCount: number,
    timeBudgetMs: number,
  ) => Uint32Array;
})._refineByClampDeviation;

/** 细分阶段的顶点属性暂存（白盒输入）。 */
interface VertexAttributes {
  x: number[]; y: number[]; z: number[];
  nx: number[]; ny: number[]; nz: number[];
  u: number[]; v: number[];
}

/** 由一组贴地点拼出细分阶段的顶点属性暂存（法线 = 径向，uv = 0）。 */
function vertsOf(points: Cartesian3[]): VertexAttributes {
  const unit = (p: Cartesian3): Cartesian3 => Cartesian3.normalize(p, new Cartesian3());
  const n = points.length;
  return {
    x: points.map((p) => p.x), y: points.map((p) => p.y), z: points.map((p) => p.z),
    nx: points.map((p) => unit(p).x), ny: points.map((p) => unit(p).y), nz: points.map((p) => unit(p).z),
    u: new Array<number>(n).fill(0), v: new Array<number>(n).fill(0),
  };
}

/** 由顶点属性 + 索引拼出交错缓冲再读回 Mesh（白盒用例的 verts 是 f64 数组，落 f32 与正式输出一致）。 */
function meshFromAttributes(verts: VertexAttributes, indices: Uint32Array): Mesh {
  const n = verts.x.length;
  const pos = new Float32Array(n * 3);
  const nrm = new Float32Array(n * 3);
  const uv = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    pos[i * 3] = verts.x[i];
    pos[i * 3 + 1] = verts.y[i];
    pos[i * 3 + 2] = verts.z[i];
    nrm[i * 3] = verts.nx[i];
    nrm[i * 3 + 1] = verts.ny[i];
    nrm[i * 3 + 2] = verts.nz[i];
    uv[i * 2] = verts.u[i];
    uv[i * 2 + 1] = verts.v[i];
  }
  return meshOf({
    vertices: GeometryPipeline.interleave(pos, nrm, uv),
    indices,
    vertexCount: n,
    indexCount: indices.length,
  });
}

// ── 常量口径 ─────────────────────────────────────────────────────────────────

describe('常量：缺省值与第六轮口径一致', () => {
  it('探针偏差 1 米 / 最小三角形 60 米 / 采样预算 60000 次 / 三角形硬上限 120000 / 轮数上限 16 / 时间上限 80 毫秒', () => {
    expect(CLAMP_TRIANGLE_DEVIATION_METRES).toBe(DEFAULT_DEVIATION);
    expect(CLAMP_MIN_TRIANGLE_METRES).toBe(DEFAULT_MIN_TRIANGLE);
    expect(CLAMP_MAX_POLYGON_SAMPLES).toBe(MAX_POLYGON_SAMPLES);
    expect(CLAMP_MAX_TRIANGLES).toBe(MAX_TRIANGLES);
    expect(CLAMP_TRIANGLE_MAX_ROUNDS).toBe(MAX_ROUNDS);
    expect(CLAMP_TIME_BUDGET_MS).toBe(TIME_BUDGET_MS);
  });
});

// ── (a) 起伏采样器 ───────────────────────────────────────────────────────────

describe('(a) 起伏采样器：三角形数增加、每个 > 60 米的叶子 4 处探针偏差 ≤ 1 米（缺省值）、网格连续', () => {
  /**
   * 约 10 公里见方（边 0.1°）：贴地缺省最长边 = 下限 5 公里，对角线 ~15 公里 →
   * 最长边细分 2 层 = 32 个三角形（每条边 2.4–3.7 公里）。起伏采样器（曲率 ~5.7×10⁻⁵ / 米）
   * 下再切到约 0.3–0.4 公里（偏差才降到 1 米以下），几千个叶子，远在 60000 预算之内——
   * 所以本组用例不该撞预算、也不该有任何告警，阈值始终是缺省的 1 米、后置条件成立。
   */
  const RING = squareRing(110, 30, 0.05);

  it('夹具自检：常量采样器下最长边细分给 32 个三角形', () => {
    const flat = PolygonGeometry.fromCartesianPositions(RING, {
      heightReference: 'clampToGround', sampleHeight: () => 1000,
    });
    expect(flat.indexCount / 3).toBe(32);
  });

  it('后置条件：每个 > 60 米的叶三角形 4 处探针（质心 + 三边中点）偏差 ≤ 1 米（含绿补切切出的叶子），且不告警', () => {
    const { mesh, warned } = buildClamped(RING, { sampleHeight: bumpy });
    const triCount = mesh.buffers.indexCount / 3;
    expect(warned, '不该有任何告警').toBe(0);
    expect(triCount).toBeGreaterThan(32);
    expect(triCount).toBeLessThanOrEqual(32 * 4 ** 5);
    expectValidBuffers(mesh.buffers);

    const { checked, worst } = expectLeavesWithinDeviation(mesh, bumpy);
    expect(checked).toBeGreaterThan(0.9 * triCount); // 自检：绝大多数叶子仍高于尺寸下限
    expect(worst).toBeGreaterThan(0.5);              // 自检：偏差量的是真东西
    // 判别力：若不细分，32 个 2.4–3.7 公里的叶子偏差上百米；只判定红三角形的后代时，
    // 父三角形偏差 ≤ 3 却因邻居变红被绿补切开，切出的 1848 米子三角形偏差 5.48 米却不再
    // 判定——现在轮询到没有叶子变红为止，所有 > 150 米的叶子都在阈值内。
  });

  it('网格连续（无 T 形接缝 / 重叠）、顶点贴地、法线朝外、绕序不变', () => {
    const { mesh, warned } = buildClamped(RING, { sampleHeight: bumpy });
    expect(warned).toBe(0);
    expectConformingMesh(mesh, [RING]);
    expectVerticesClamped(mesh, bumpy);
    expectRadialNormals(mesh);
    expectOutwardWinding(mesh);
    // 高度场在同一块面上就有几百米起伏 → 证明顶点按各自位置采样
    let minH = Infinity;
    let maxH = -Infinity;
    for (const p of mesh.pos) {
      const h = heightMetres(p);
      minH = Math.min(minH, h);
      maxH = Math.max(maxH, h);
    }
    expect(maxH - minH).toBeGreaterThan(100);
  });

  it('带洞：洞的边界同样连续，洞不被填上；不告警', () => {
    // 外环约 10 公里见方、洞 0.03° 见方：最长边细分 6 个 earcut 三角形 × 16 = 96 个叶子，
    // 起伏下再切 3 层 ≈ 6000 个，远在预算之内。
    const outer = squareRing(110, 30, 0.05);
    const hole = squareRing(110, 30, 0.015);
    const { mesh, warned } = buildClamped(outer, { holes: [hole], sampleHeight: bumpy });
    const flat = PolygonGeometry.fromCartesianPositions(outer, {
      holes: [hole], heightReference: 'clampToGround', sampleHeight: () => 1000,
    });
    expect(warned).toBe(0);
    expect(mesh.buffers.indexCount).toBeGreaterThan(flat.indexCount);
    expect(mesh.buffers.indexCount / 3).toBeLessThan(MAX_TRIANGLES / 4);
    expectValidBuffers(mesh.buffers);
    expectConformingMesh(mesh, [outer, hole]);
    expectOutwardWinding(mesh);
    expectLeavesWithinDeviation(mesh, bumpy);
    // 环顶点（外环 4 个 + 洞 4 个）原样在前
    for (let i = 0; i < 8; i++) {
      const [lon, lat] = lonLatOf(mesh.pos[i]);
      expect(Math.abs(heightMetres(mesh.pos[i]) - bumpy(lon, lat))).toBeLessThan(1);
    }
  });
});

// ── (b) 常量采样器 ───────────────────────────────────────────────────────────

describe('(b) 常量采样器：三角形数与索引表不变（一个三角形都不加）', () => {
  const RING = squareRing(114, 33, 4);

  it('夹具自检：8°×8° 四边形不贴地、显式 50000 → 2 × 4^5 = 2048 个三角形', () => {
    expect(PolygonGeometry.fromCartesianPositions(RING, { maxEdgeLength: LIMIT }).indexCount / 3)
      .toBe(2 * 4 ** 5);
  });

  it('显式 50000：索引表与不贴地逐位相同', () => {
    const clamped = PolygonGeometry.fromCartesianPositions(RING, {
      heightReference: 'clampToGround', sampleHeight: () => 1500, maxEdgeLength: LIMIT,
    });
    const plain = PolygonGeometry.fromCartesianPositions(RING, { maxEdgeLength: LIMIT });
    expect(clamped.indexCount / 3).toBe(2 * 4 ** 5);
    expect(clamped.vertexCount).toBe(plain.vertexCount);
    expect(Array.from(clamped.indices)).toEqual(Array.from(plain.indices));
    const mesh = meshOf(clamped);
    expectVerticesClamped(mesh, () => 1500);
  });

  it('贴地缺省（按面的大小自适应）→ 2 × 4^6 = 8192 个，与 surfaceDensify.spec 钉的数字相同', () => {
    const clamped = PolygonGeometry.fromCartesianPositions(RING, {
      heightReference: 'clampToGround', sampleHeight: () => 1500,
    });
    expect(clamped.indexCount / 3).toBe(2 * 4 ** 6);
    expectConformingMesh(meshOf(clamped), [RING]);
  });

  it('平地：不传时间上限（缺省 80 毫秒）与关闭时间上限输出逐位相同（本来就没有三角形变红）', () => {
    const byDefault = PolygonGeometry.fromCartesianPositions(RING, {
      heightReference: 'clampToGround', sampleHeight: () => 1500,
    });
    const timedOff = PolygonGeometry.fromCartesianPositions(RING, {
      heightReference: 'clampToGround', sampleHeight: () => 1500, ...TIME_OFF,
    });
    expect(Array.from(timedOff.vertices)).toEqual(Array.from(byDefault.vertices));
    expect(Array.from(timedOff.indices)).toEqual(Array.from(byDefault.indices));
    expect(byDefault.indexCount / 3).toBe(2 * 4 ** 6);
  });
});

// ── (c) 预算：按采样次数 ─────────────────────────────────────────────────────

describe('(c) 预算：按采样器调用次数计，单遍不重采', () => {
  /**
   * 0.5°×0.5°（约 55 公里见方）：贴地缺省 5 公里 → 最长边细分 4 层 = 512 个三角形；
   * 白噪声下每个三角形都变红，不设预算会切到尺寸下限 ≈ 512 × 4^6 ≈ 52 万个。
   */
  const RING = squareRing(110, 30, 0.25);

  it('夹具自检：常量采样器下 512 个三角形', () => {
    const flat = PolygonGeometry.fromCartesianPositions(RING, {
      heightReference: 'clampToGround', sampleHeight: () => 1000,
    });
    expect(flat.indexCount / 3).toBe(512);
  });

  it('公共接口：白噪声下采样器调用 ≤ 60000、三角形数 ≤ 120000、不告警（关闭时间上限，只看采样预算）', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const sampler = vi.fn(noiseSampler(1000));
    try {
      const buffers = PolygonGeometry.fromCartesianPositions(RING, {
        heightReference: 'clampToGround', sampleHeight: sampler, ...TIME_OFF,
      });
      expectValidBuffers(buffers);
      const triCount = buffers.indexCount / 3;
      expect(sampler.mock.calls.length).toBeLessThanOrEqual(MAX_POLYGON_SAMPLES);
      expect(sampler.mock.calls.length).toBeGreaterThan(1000); // 自检：确实切了不少
      expect(triCount).toBeGreaterThan(512);
      expect(triCount).toBeLessThanOrEqual(MAX_TRIANGLES);
      expect(warn).not.toHaveBeenCalled(); // 预算用完是预期行为：不告警
    } finally {
      warn.mockRestore();
    }
  });

  it('公共接口：时间闸 clampTimeBudgetMs: 0 → 三角形数 = 最长边细分的 512，采样次数 > 0 且 ≤ 60000', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const sampler = vi.fn(bumpy);
    try {
      const buffers = PolygonGeometry.fromCartesianPositions(RING, {
        heightReference: 'clampToGround', sampleHeight: sampler, clampTimeBudgetMs: 0,
      });
      expectValidBuffers(buffers);
      // 进入细分时已用 0 毫秒 ≥ 上限 0 → 一次红判定都不做，输出与常量采样器相同。
      expect(buffers.indexCount / 3).toBe(512);
      expect(sampler.mock.calls.length).toBeGreaterThan(0);   // 环顶点贴地 + 最长边细分的中点
      expect(sampler.mock.calls.length).toBeLessThan(1000);  // 自检：没有进入质心偏差细分
      expect(sampler.mock.calls.length).toBeLessThanOrEqual(MAX_POLYGON_SAMPLES);
      expect(warn).not.toHaveBeenCalled();
    } finally {
      warn.mockRestore();
    }
  });

  it('公共接口：时间闸 1 毫秒 → 三角形数介于「不细分」与「不限时」之间；采样次数 ≤ 60000', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const unlimited = PolygonGeometry.fromCartesianPositions(RING, {
        heightReference: 'clampToGround', sampleHeight: bumpy, ...TIME_OFF,
      });
      const timed = PolygonGeometry.fromCartesianPositions(RING, {
        heightReference: 'clampToGround', sampleHeight: bumpy, clampTimeBudgetMs: 1,
      });
      expect(unlimited.indexCount / 3).toBeGreaterThan(512);
      expect(timed.indexCount / 3).toBeGreaterThanOrEqual(512);
      expect(timed.indexCount / 3).toBeLessThanOrEqual(unlimited.indexCount / 3);
      expect(warn).not.toHaveBeenCalled();
    } finally {
      warn.mockRestore();
    }
  });

  /** 约 3 公里见方的小环（边 0.03°：东西 2.9 公里、南北 3.3 公里）：对角线 4.4 公里。 */
  const SMALL = squareRing(110, 30, 0.015);

  /**
   * 白盒输入：SMALL 环的 4 个顶点用 sampler 贴地（f64，直接调 Measure.clampToTerrain），
   * earcut 对这个方环的输出是 [0,1,2] [0,2,3]（对角线 4.4 公里 < 贴地缺省下限 5 公里，
   * 最长边细分本来也不切）。**顶点高程与质心采样必须来自同一个采样器**。
   */
  function smallClampedMesh(sampler: (lon: number, lat: number) => number): {
    verts: VertexAttributes;
    triangles: Uint32Array;
  } {
    return {
      verts: vertsOf(SMALL.map((p) => Measure.clampToTerrain(p, sampler))),
      triangles: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
  }

  /** 在 console.warn 监视下跑白盒细分（缺省关闭时间上限），返回三角形数与告警次数。 */
  function refineQuietly(
    sampler: (lon: number, lat: number) => number,
    limit: number,
    timeBudgetMs: number = Number.POSITIVE_INFINITY,
  ): { triCount: number; warned: number; budget: ClampSampleBudget } {
    const { verts, triangles } = smallClampedMesh(sampler);
    const budget = createClampSampleBudget(sampler, limit);
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const result = refineByClampDeviation(
        triangles, verts, budget, DEVIATION, MIN_TRIANGLE, MAX_TRIANGLES, timeBudgetMs,
      );
      expect(result.length % 3).toBe(0);
      return { triCount: result.length / 3, warned: warn.mock.calls.length, budget };
    } finally {
      warn.mockRestore();
    }
  }

  it('白盒（预算 40）：起伏 1000 米——用完即停，采样器调用 ≤ 40，结果有界，不告警', () => {
    // 红判定要求剩余预算 ≥ 7（4 个探针 + 最多 3 个切点），探针里质心从不会命中缓存 →
    // 每次切分至少消耗 1 次采样 → ≤ 40 次切分 → 叶子 ≤ 2 + 3 × 40，绿补切最多再乘 4
    // （实际约 14 次切分：每个红三角形约 2.5 次采样——质心 1 + 共享的边中点）。
    const { triCount, warned, budget } = refineQuietly(noiseSampler(1000), 40);
    expect(budget.callCount()).toBeLessThanOrEqual(40);
    expect(budget.callCount()).toBeGreaterThan(0);
    expect(triCount).toBeGreaterThan(2);
    expect(triCount).toBeLessThanOrEqual(4 * (2 + 3 * 40));
    expect(warned).toBe(0);
  });

  it('白盒（预算 4096）：起伏 1000 米——切到 150 米尺寸下限（4.4 公里 / 2⁵ = 139 米）即停，不触预算、不告警', () => {
    const { triCount, warned, budget } = refineQuietly(noiseSampler(1000), 4096);
    expect(triCount).toBeGreaterThan(2);
    expect(triCount).toBeLessThanOrEqual(4096);
    expect(budget.callCount()).toBeLessThanOrEqual(4096);
    expect(warned).toBe(0);
  });

  it('白盒：预算已被输入占满（预算 1 < 一次切分的 4 次采样）→ 原样返回、不采样、不告警', () => {
    const { verts, triangles } = smallClampedMesh(noiseSampler(1000));
    const budget = createClampSampleBudget(noiseSampler(1000), 1);
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      expect(refineByClampDeviation(
        triangles, verts, budget, DEVIATION, MIN_TRIANGLE, MAX_TRIANGLES, Number.POSITIVE_INFINITY,
      )).toBe(triangles);
      expect(budget.callCount()).toBe(0);
      expect(warn).not.toHaveBeenCalled();
    } finally {
      warn.mockRestore();
    }
  });

  it('白盒：时间闸 0 毫秒 → 一次红判定都不做，原样返回（2 个三角形）、采样 0 次、不告警', () => {
    const { triCount, warned, budget } = refineQuietly(noiseSampler(1000), 4096, 0);
    expect(triCount).toBe(2);
    expect(budget.callCount()).toBe(0);
    expect(warned).toBe(0);
  });

  it('白盒：时间闸 1 毫秒 → 三角形数介于「不细分」与「不限时」之间，采样次数 ≤ 预算，不告警', () => {
    const unlimited = refineQuietly(noiseSampler(1000), 4096).triCount;
    const { triCount, warned, budget } = refineQuietly(noiseSampler(1000), 4096, 1);
    expect(unlimited).toBeGreaterThan(2);
    expect(triCount).toBeGreaterThanOrEqual(2);
    expect(triCount).toBeLessThanOrEqual(unlimited);
    expect(budget.callCount()).toBeLessThanOrEqual(4096);
    expect(warned).toBe(0);
  });

  it('白盒：记忆化——同一个量化格点不被原采样器采两次，轮询复查的质心走缓存', () => {
    // 西半起伏、东半平坦（经度 110° 处一个台阶）：两个初始三角形都跨过台阶 → 变红切开；
    // 东侧的子三角形落在平坦半边不再红，却被西侧红邻居绿补切开 → 下一轮要复查全部叶子。
    // 复查到的旧质心必须命中缓存（原采样器不再被调），且原采样器对任何格点只调过一次。
    const mixed = (lon: number, lat: number): number =>
      lon < 110 ? 1000 + 400 * Math.cos((2 * Math.PI * (lon - 110)) / 0.15) * Math.cos((2 * Math.PI * (lat - 30)) / 0.15) : 1000;
    const rawKeys = new Set<string>();
    const raw = vi.fn((lon: number, lat: number): number => {
      rawKeys.add(`${Math.round((lon + 180) * 1e7)},${Math.round((lat + 90) * 1e7)}`);
      return mixed(lon, lat);
    });
    const { verts, triangles } = smallClampedMesh(raw);
    const fixtureCalls = raw.mock.calls.length; // 环顶点贴地的 4 次，不走预算
    const budget = createClampSampleBudget(raw, 4096);
    // 包一层计数：经过缓存的请求次数（含命中）vs 原采样器实际调用次数。
    const through = { count: 0 };
    const probing: ClampSampleBudget = {
      sample: (lon: number, lat: number): number => {
        through.count++;
        return budget.sample(lon, lat);
      },
      callCount: budget.callCount,
      remaining: budget.remaining,
      exhausted: budget.exhausted,
    };
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const result = refineByClampDeviation(
        triangles, verts, probing, DEVIATION, MIN_TRIANGLE, MAX_TRIANGLES, Number.POSITIVE_INFINITY,
      );
      expect(warn).not.toHaveBeenCalled();
      expect(result.length / 3).toBeGreaterThan(2);          // 确实切了
      expect(budget.callCount()).toBe(raw.mock.calls.length - fixtureCalls);
      expect(rawKeys.size).toBe(raw.mock.calls.length);     // 原采样器对同一格点只调一次
      expect(through.count).toBeGreaterThan(budget.callCount()); // 复查走了缓存
      expect(budget.callCount()).toBeLessThan(4096);
    } finally {
      warn.mockRestore();
    }
  });

  it('createClampSampleBudget：同点 / 量化格内相近点只调一次原采样器；不同的点各调一次；计数与剩余', () => {
    const raw = vi.fn((lon: number): number => 1000 + lon);
    const budget = createClampSampleBudget(raw, 3);
    expect(budget.sample(110, 30)).toBe(1110);
    expect(budget.sample(110, 30)).toBe(1110);                      // 同点：缓存
    expect(budget.sample(110 + 2e-8, 30 + 2e-8)).toBe(1110);        // 同一个 1e-7° 量化格：缓存
    expect(budget.callCount()).toBe(1);
    expect(budget.remaining()).toBe(2);
    expect(budget.sample(111, 30)).toBe(1111);                     // 不同的点：新采样
    expect(budget.sample(110, 31)).toBe(1110);                     // 纬度不同：新采样
    expect(raw).toHaveBeenCalledTimes(3);
    expect(budget.callCount()).toBe(3);
    expect(budget.remaining()).toBe(0);
    expect(budget.exhausted()).toBe(true);
    // 预算只计数不拦截：用完后再采不同的点仍会调原采样器（拦截由细分判定按 remaining 做）
    expect(budget.sample(112, 30)).toBe(1112);
    expect(budget.remaining()).toBe(0);
  });

  it('白盒（后置条件）：起伏采样器 + 预算充裕——每个 > 150 米的叶三角形 4 处探针偏差 ≤ 3 米', () => {
    // 4 个环顶点用 bumpy 贴地，再交给细分；从 2 个大三角形起切到 150 米尺寸下限
    // 最多 2 × 4⁵ = 2048 个叶子，预算 4096 绰绰有余。
    const { verts, triangles } = smallClampedMesh(bumpy);
    const budget = createClampSampleBudget(bumpy, 4096);
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const result = refineByClampDeviation(
        triangles, verts, budget, DEVIATION, MIN_TRIANGLE, MAX_TRIANGLES, Number.POSITIVE_INFINITY,
      );
      expect(warn).not.toHaveBeenCalled();
      const mesh = meshFromAttributes(verts, result);
      const triCount = result.length / 3;
      expect(triCount).toBeGreaterThan(2);
      expect(triCount).toBeLessThanOrEqual(4096);
      const { checked, worst } = expectLeavesWithinDeviation(mesh, bumpy, DEVIATION, MIN_TRIANGLE);
      expect(checked).toBeGreaterThan(0);
      expect(worst).toBeGreaterThan(0.5);
    } finally {
      warn.mockRestore();
    }
  });
});

// ── (d) 非贴地 ───────────────────────────────────────────────────────────────

describe('(d) 非贴地多边形：采样器不被调用，输出与不传采样器逐位相同', () => {
  const RING = squareRing(110, 30, 0.05);

  it.each([
    { name: '不写 heightReference', heightReference: undefined },
    { name: "显式 'none'", heightReference: 'none' as const },
    { name: "写了 'clampToGround' 但没有采样器", heightReference: 'clampToGround' as const },
  ])('$name', ({ heightReference }) => {
    const plain = PolygonGeometry.fromCartesianPositions(RING);
    const sampler = vi.fn(bumpy);
    const options: PolygonGeometryOptions = {
      ...(heightReference !== undefined ? { heightReference } : {}),
      // 'clampToGround' 那一例刻意不给采样器（没有采样器 = 按 'none' 处理）。
      ...(heightReference === 'clampToGround' ? {} : { sampleHeight: sampler }),
    };
    const buffers = PolygonGeometry.fromCartesianPositions(RING, options);
    expect(buffers.vertexCount).toBe(plain.vertexCount);
    expect(buffers.indexCount).toBe(plain.indexCount);
    expect(Array.from(buffers.vertices)).toEqual(Array.from(plain.vertices));
    expect(Array.from(buffers.indices)).toEqual(Array.from(plain.indices));
    expect(sampler).not.toHaveBeenCalled();
  });
});

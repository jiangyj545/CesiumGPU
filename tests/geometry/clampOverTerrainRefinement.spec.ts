/**
 * clampOverTerrainRefinement.spec.ts – 贴地多边形在起伏地形上的「地形戳出来」空洞（第六轮 F 清单
 * 包 B，2026-12-06）：细分阈值 / 下限与深度偏置、地形网格格距挂钩 + 细分按层推进。
 *
 * 缺陷（真机实测，合成双峰山地 z12、4 公里斜视；14 页真地形 z12、60 公里俯视）：
 *   ① 探针偏差阈值 3 米 > 地表图元深度偏置 1.5 米（`GROUND_DEPTH_BIAS_MIN_METRES`）。贴地面
 *      与地形做深度测试时，平面片比地形低的地方只有落后不超过偏置才赢得过；阈值 3 米等于
 *      允许平面片在探针处就落后 3 米，探针之间更多——地形从面里戳出一个个洞。逐点口径
 *      （顶点 5×5 邻域有着色像素）看不出来（顶点本身在地形面上，97% 可见），像素覆盖率只有
 *      0.90（合成）/ 0.76（14 页）。
 *   ② 最小三角形 150 米 ≥ z12 地形网格格距（约 130 米）：几乎每个平面片都跨好几条网格边，
 *      丘陵上落后几米。
 *   ③ 细分深度优先：一个红三角形一路切到收敛才轮到下一个，大面上采样 / 时间预算先到，索引表
 *      靠后的三角形一片都没细化（14 页 57×44 公里的面约 75% 面积仍是 5 公里的平面片）。
 *
 * 修复：
 *   - `CLAMP_TRIANGLE_DEVIATION_METRES` 3 → 1.0、`CLAMP_MIN_TRIANGLE_METRES` 150 → 60（缺省值；
 *     新增选项 `clampDeviationMetres` / `clampMinTriangleMetres` 可覆盖，与折线同名同义）；
 *   - `PolygonGeometry._refineByClampDeviation` 按层推进：每轮每个红叶子只切一刀
 *     （`_subdivideWith` 深度上限 1），判过不红的叶子不再探针。
 *
 * 本 spec 钉住：
 *   (1) 缺省值与偏置 / 格距的数值关系（阈值 + 0.5 米余量 ≤ 偏置；下限 ≤ 格距的一半）；
 *   (2) 根因：平面片在地形凸起处落后地形的最大值 ≤ 深度偏置（独立复算：f32 顶点 → 三角形
 *       内部重心网格点 → 平面片高度 vs 采样高程）；显式沿用旧值（3 米 / 150 米）时同样采样器下
 *       落后超过偏置（判别力）；
 *   (3) 按层推进：预算只够切一层多时，整个面每个基三角形都至少被切一刀、各处粗细相差不超过
 *       两层（深度优先时会留下整片没切的基三角形）；网格仍连续、后置条件仍成立；
 *   (4) 选项：`clampDeviationMetres: Infinity` / `NaN` 关闭探针细分（与时间闸 0 逐位相同）、
 *       `0` 只要偏差非零就切；`clampMinTriangleMetres` 非有限 / ≤ 0 = 不设下限；旧值显式传入时
 *       三角形数少于缺省；
 *   (5) 确定性：关闭时间闸时两次构建逐位相同。
 */
import { describe, expect, it, vi } from 'vitest';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Measure } from '../../src/analysis/Measure';
import { PolygonGeometry, createClampSampleBudget } from '../../src/geometry/PolygonGeometry';
import type { ClampSampleBudget, PolygonGeometryOptions } from '../../src/geometry/PolygonGeometry';
import { GeometryPipeline } from '../../src/geometry/GeometryPipeline';
import type { InterleavedGeometryBuffers } from '../../src/geometry/GeometryPipeline';
import {
  CLAMP_MAX_TRIANGLES,
  CLAMP_MIN_TRIANGLE_METRES,
  CLAMP_TRIANGLE_DEVIATION_METRES,
} from '../../src/math/GeodeticHeight';
import { GROUND_DEPTH_BIAS_MIN_METRES } from '../../src/scene/groundDepthBias';

const EARTH = Measure.EARTH_SCALE;
const STRIDE = GeometryPipeline.VERTEX_STRIDE;
const E2 = 1 - Measure.POLAR_RATIO * Measure.POLAR_RATIO;
/** z12 地形网格的格距（米）：quantized-mesh 与合成地形都是每瓦 65 点，z12 瓦约 8.5 公里宽。 */
const MESH_SPACING_Z12 = 130;
const TIME_OFF = { clampTimeBudgetMs: Number.POSITIVE_INFINITY };

// ── 夹具 ─────────────────────────────────────────────────────────────────────

function onUnitSphere(lonDeg: number, latDeg: number): Cartesian3 {
  const lon = (lonDeg * Math.PI) / 180;
  const lat = (latDeg * Math.PI) / 180;
  const cosLat = Math.cos(lat);
  return new Cartesian3(cosLat * Math.cos(lon), cosLat * Math.sin(lon), Math.sin(lat));
}

function squareRing(lon: number, lat: number, halfDeg: number): Cartesian3[] {
  return [
    onUnitSphere(lon - halfDeg, lat - halfDeg),
    onUnitSphere(lon + halfDeg, lat - halfDeg),
    onUnitSphere(lon + halfDeg, lat + halfDeg),
    onUnitSphere(lon - halfDeg, lat + halfDeg),
  ];
}

/** 30°N 处每度经度 / 纬度的米数。 */
const M_PER_DEG_LON = (Math.PI / 180) * EARTH * Math.cos((30 * Math.PI) / 180);
const M_PER_DEG_LAT = 110968;
/**
 * 穹顶的中心 = 环中心（地心纬度 30° 的单位球点）的**大地**经纬度：采样器收到的是引擎口径的
 * 大地经纬度（`Measure.clampToTerrain` 同式），30° 处比地心纬度高约 0.17°（≈ 19 公里）——
 * 直接拿地心坐标当中心，σ = 500 米的穹顶就落到面外 19 公里，面成了平地。
 */
const CENTER = (() => {
  const p = onUnitSphere(110, 30);
  return [
    Math.atan2(p.y, p.x) * 180 / Math.PI,
    Math.atan2(p.z / (1 - E2), Math.hypot(p.x, p.y)) * 180 / Math.PI,
  ] as const;
})();

/**
 * 陡峭的圆顶地形：主穹顶振幅 300 米、σ = 500 米（顶点曲率 300 / 500² ≈ 1.2×10⁻³ / 米），
 * 东北另有一个 σ = 350 米、振幅 160 米的小穹顶，整体再带 5% 的倾斜。
 * 平面片边长 L 在穹顶顶部的落后 ≈ 曲率 × L² / 8：L = 150 米 3.4 米、L = 60 米 0.54 米——
 * 旧缺省（3 米 / 150 米）盖不住深度偏置，新缺省（1 米 / 60 米）盖得住。
 */
function domes(lon: number, lat: number): number {
  const x = (lon - CENTER[0]) * M_PER_DEG_LON;
  const y = (lat - CENTER[1]) * M_PER_DEG_LAT;
  return (
    200 + 0.05 * x
    + 300 * Math.exp(-(x * x + y * y) / (2 * 500 * 500))
    + 160 * Math.exp(-((x - 1500) ** 2 + (y + 900) ** 2) / (2 * 350 * 350))
  );
}

/** 可复现的位置哈希白噪声（0 ~ amplitude 米）：相邻采样点互不相关 → 每个三角形都变红。 */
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
}
type Tri = [number, number, number];

function meshOf(buffers: InterleavedGeometryBuffers): Mesh {
  const pos: Cartesian3[] = [];
  for (let i = 0; i < buffers.vertexCount; i++) {
    const o = i * STRIDE;
    pos.push(new Cartesian3(buffers.vertices[o], buffers.vertices[o + 1], buffers.vertices[o + 2]));
  }
  return { buffers, pos };
}

const triIndices = (m: Mesh, t: number): Tri =>
  [m.buffers.indices[t * 3], m.buffers.indices[t * 3 + 1], m.buffers.indices[t * 3 + 2]];

/** 真椭球约定下由归一化 ECEF 反推大地经纬度（度）——与 `Measure.clampToTerrain` 同式。 */
function lonLatOf(p: Cartesian3): [number, number] {
  return [
    Math.atan2(p.y, p.x) * 180 / Math.PI,
    Math.atan2(p.z / (1 - E2), Math.hypot(p.x, p.y)) * 180 / Math.PI,
  ];
}

/** 贴地点的径向高（米）= (|p| / 该参数纬度的椭球面半径 − 1) × 赤道半径 = 采样器返回的高程。 */
function heightMetres(p: Cartesian3): number {
  const lat = (lonLatOf(p)[1] * Math.PI) / 180;
  const sinLat = Math.sin(lat);
  const n = 1 / Math.sqrt(1 - E2 * sinLat * sinLat);
  const surfaceRadius = n * Math.sqrt(1 - E2 * (2 - E2) * sinLat * sinLat);
  return (Cartesian3.magnitude(p) / surfaceRadius - 1) * EARTH;
}

/** 两点的地面距离（米）：径向夹角 × 平均模长 × 地球半径（与实现的尺寸口径一致）。 */
function groundDistanceMetres(a: Cartesian3, b: Cartesian3): number {
  const dot = Cartesian3.dot(
    Cartesian3.normalize(a, new Cartesian3()),
    Cartesian3.normalize(b, new Cartesian3()),
  );
  const angle = Math.acos(dot < -1 ? -1 : dot > 1 ? 1 : dot);
  return angle * ((Cartesian3.magnitude(a) + Cartesian3.magnitude(b)) / 2) * EARTH;
}

const groundSizeMetres = (m: Mesh, tri: Tri): number =>
  Math.max(
    groundDistanceMetres(m.pos[tri[0]], m.pos[tri[1]]),
    groundDistanceMetres(m.pos[tri[1]], m.pos[tri[2]]),
    groundDistanceMetres(m.pos[tri[2]], m.pos[tri[0]]),
  );

/**
 * 平面片在地形凸起处落后地形的最大值（米，> 0 = 地形高出平面片 = 会被深度测试吃掉）：
 * 对每个叶三角形在内部取重心网格（步长 1/4，含质心，不含顶点——顶点处恒为 0），
 * 点的方向 = normalize(λa·A + λb·B + λc·C)（f32 顶点），平面片高度 = Σ λi·hi（顶点径向高
 * 的线性插值），与该点经纬度处的采样高程比。独立复算，不碰实现内部量。
 */
function maxProtrusionMetres(m: Mesh, sampler: (lon: number, lat: number) => number): number {
  let worst = -Infinity;
  const triCount = m.buffers.indexCount / 3;
  for (let t = 0; t < triCount; t++) {
    const [ia, ib, ic] = triIndices(m, t);
    const a = m.pos[ia], b = m.pos[ib], c = m.pos[ic];
    const ha = heightMetres(a), hb = heightMetres(b), hc = heightMetres(c);
    for (let i = 1; i <= 3; i++) {
      for (let j = 1; j <= 4 - i; j++) {
        const la = i / 4, lb = j / 4, lc = 1 - la - lb;
        const p = Cartesian3.normalize(
          new Cartesian3(
            la * a.x + lb * b.x + lc * c.x,
            la * a.y + lb * b.y + lc * c.y,
            la * a.z + lb * b.z + lc * c.z,
          ),
          new Cartesian3(),
        );
        const [lon, lat] = lonLatOf(p);
        worst = Math.max(worst, sampler(lon, lat) - (la * ha + lb * hb + lc * hc));
      }
    }
  }
  return worst;
}

/** 网格连续（没有 T 形接缝、没有重叠）：没有无向边被 3 个及以上三角形使用。 */
function expectNoTJunctions(m: Mesh): void {
  const edgeUse = new Map<number, number>();
  const triCount = m.buffers.indexCount / 3;
  for (let t = 0; t < triCount; t++) {
    const [ia, ib, ic] = triIndices(m, t);
    for (const [p, q] of [[ia, ib], [ib, ic], [ic, ia]] as [number, number][]) {
      const key = Math.min(p, q) * 0x4000000 + Math.max(p, q);
      edgeUse.set(key, (edgeUse.get(key) ?? 0) + 1);
    }
  }
  let overUsed = 0;
  for (const count of edgeUse.values()) if (count >= 3) overUsed++;
  expect(overUsed, '被 3 个及以上三角形使用的边').toBe(0);
}

/** 在 console.warn 监视下构建贴地多边形（缺省关闭时间上限，结果不随时钟波动）。 */
function buildClamped(ring: Cartesian3[], options: PolygonGeometryOptions = {}): { mesh: Mesh; warned: number } {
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

/** 细分后的三角形地面尺寸（米）列表。 */
const leafSizes = (m: Mesh): number[] => {
  const out: number[] = [];
  for (let t = 0; t < m.buffers.indexCount / 3; t++) out.push(groundSizeMetres(m, triIndices(m, t)));
  return out;
};

// ── (1) 缺省值的数值关系 ─────────────────────────────────────────────────────

describe('(1) 缺省值：探针偏差低于深度偏置、最小三角形不超过地形网格格距的一半', () => {
  it('探针偏差 1 米 + 0.5 米余量 ≤ 深度偏置 1.5 米；最小三角形 60 米 ≤ z12 格距 130 米的一半', () => {
    expect(GROUND_DEPTH_BIAS_MIN_METRES).toBe(1.5);
    expect(CLAMP_TRIANGLE_DEVIATION_METRES).toBe(1.0);
    expect(CLAMP_MIN_TRIANGLE_METRES).toBe(60);
    // 余量 0.5 米 = 探针之间没量到的最大落后 + 坡向差 + 两侧顶点 f32 量化（≤ 0.33 米）。
    expect(CLAMP_TRIANGLE_DEVIATION_METRES + 0.5).toBeLessThanOrEqual(GROUND_DEPTH_BIAS_MIN_METRES);
    expect(CLAMP_MIN_TRIANGLE_METRES * 2).toBeLessThanOrEqual(MESH_SPACING_Z12);
  });
});

// ── (2) 根因：平面片落后地形不超过偏置 ───────────────────────────────────────

describe('(2) 平面片在地形凸起处落后地形的最大值 ≤ 深度偏置（缺省值）', () => {
  /** 约 6.4 × 6.7 公里：两个穹顶都在面里。 */
  const RING = squareRing(110, 30, 0.03);

  it('缺省（1 米 / 60 米）：所有叶三角形内部采样点的落后 ≤ 1.5 米；网格连续、顶点贴地', () => {
    const { mesh, warned } = buildClamped(RING, { sampleHeight: domes });
    expect(warned, '不该有任何告警').toBe(0);
    // 夹具自检：最长边细分给 8 个基三角形，穹顶确实在面里——缺省值下细分大幅加密。
    const base = PolygonGeometry.fromCartesianPositions(RING, { heightReference: 'clampToGround', sampleHeight: () => 1000 });
    expect(base.indexCount / 3).toBe(8);
    expect(mesh.buffers.indexCount).toBeGreaterThan(base.indexCount * 20);
    const worst = maxProtrusionMetres(mesh, domes);
    expect(worst, '平面片落后地形的最大值（米）').toBeLessThanOrEqual(GROUND_DEPTH_BIAS_MIN_METRES);
    expectNoTJunctions(mesh);
    let maxErr = 0;
    for (const p of mesh.pos) {
      const [lon, lat] = lonLatOf(p);
      maxErr = Math.max(maxErr, Math.abs(heightMetres(p) - domes(lon, lat)));
    }
    expect(maxErr, '顶点贴地误差（米）').toBeLessThan(1);
  });

  it('判别力：同一采样器显式沿用旧值（3 米 / 150 米）→ 落后超过偏置的平面片成片存在', () => {
    const legacy = buildClamped(RING, {
      sampleHeight: domes, clampDeviationMetres: 3.0, clampMinTriangleMetres: 150,
    }).mesh;
    expect(maxProtrusionMetres(legacy, domes), '旧值下平面片落后地形的最大值（米）')
      .toBeGreaterThan(GROUND_DEPTH_BIAS_MIN_METRES);
    // 旧值的三角形少得多（正是它在真机上被地形戳出洞的原因）。
    const current = buildClamped(RING, { sampleHeight: domes }).mesh;
    expect(legacy.buffers.indexCount).toBeLessThan(current.buffers.indexCount / 2);
  });
});

// ── (3) 按层推进 ─────────────────────────────────────────────────────────────

describe('(3) 按层推进：预算只够切一层多时，整个面每个基三角形都至少被切一刀', () => {
  /**
   * 0.5°×0.5°（约 55 公里见方）：贴地缺省 5 公里 → 最长边细分 512 个基三角形（边 2.4–3.7
   * 公里）。白盒预算 2000 次采样：一层要 512 次红判定（质心各 1 次 + 共享的边中点，约
   * 1280 次），第二层只够再切一部分。深度优先时预算会被索引表靠前的一小片吃光，后面的基
   * 三角形一片不切；按层推进后没有留下的基三角形。
   */
  const RING = squareRing(110, 30, 0.25);
  const BASE = 512;
  const SAMPLE_BUDGET = 2000;

  function refineWithBudget(ring: Cartesian3[], baseCount: number, limit: number): Mesh {
    // 基网格 = 常量采样器下的最长边细分结果；顶点属性从 f32 缓冲读回（与正式输出一致）。
    const base = PolygonGeometry.fromCartesianPositions(ring, {
      heightReference: 'clampToGround', sampleHeight: () => 1000,
    });
    expect(base.indexCount / 3).toBe(baseCount);
    const verts = { x: [] as number[], y: [] as number[], z: [] as number[],
      nx: [] as number[], ny: [] as number[], nz: [] as number[], u: [] as number[], v: [] as number[] };
    for (let v = 0; v < base.vertexCount; v++) {
      const o = v * STRIDE;
      verts.x.push(base.vertices[o]); verts.y.push(base.vertices[o + 1]); verts.z.push(base.vertices[o + 2]);
      verts.nx.push(base.vertices[o + 3]); verts.ny.push(base.vertices[o + 4]); verts.nz.push(base.vertices[o + 5]);
      verts.u.push(base.vertices[o + 6]); verts.v.push(base.vertices[o + 7]);
    }
    const budget = createClampSampleBudget(noiseSampler(1000), limit);
    const indices = refineByClampDeviation(
      base.indices, verts, budget, CLAMP_TRIANGLE_DEVIATION_METRES, CLAMP_MIN_TRIANGLE_METRES,
      CLAMP_MAX_TRIANGLES, Number.POSITIVE_INFINITY,
    );
    const n = verts.x.length;
    const pos = new Float32Array(n * 3), nrm = new Float32Array(n * 3), uv = new Float32Array(n * 2);
    for (let v = 0; v < n; v++) {
      pos[v * 3] = verts.x[v]; pos[v * 3 + 1] = verts.y[v]; pos[v * 3 + 2] = verts.z[v];
      nrm[v * 3] = verts.nx[v]; nrm[v * 3 + 1] = verts.ny[v]; nrm[v * 3 + 2] = verts.nz[v];
      uv[v * 2] = verts.u[v]; uv[v * 2 + 1] = verts.v[v];
    }
    return meshOf({ vertices: GeometryPipeline.interleave(pos, nrm, uv), indices, vertexCount: n, indexCount: indices.length });
  }

  it('最大的叶三角形 ≤ 基三角形的一半（没有没切的基三角形）；各处粗细相差不超过两层；预算确实只够切一层多', () => {
    const base = meshOf(PolygonGeometry.fromCartesianPositions(RING, { heightReference: 'clampToGround', sampleHeight: () => 1000 }));
    const baseMax = Math.max(...leafSizes(base));
    const mesh = refineWithBudget(RING, BASE, SAMPLE_BUDGET);
    const sizes = leafSizes(mesh);
    const max = Math.max(...sizes);
    const min = Math.min(...sizes);
    expect(mesh.buffers.indexCount / 3).toBeGreaterThan(BASE * 4);       // 不止一层
    expect(mesh.buffers.indexCount / 3).toBeLessThan(BASE * 8);          // 但不够两个整层
    expect(max, '没被切过的基三角形会保留 2.4–3.7 公里的边').toBeLessThanOrEqual(baseMax / 2 + 1);
    expect(max / min, '按层推进：最粗与最细的叶子相差不超过两层').toBeLessThanOrEqual(4.01);
    expectNoTJunctions(mesh);
  });

  it('收敛：预算充裕的小面切到尺寸下限即停（白噪声下每个叶子 ≤ 60 米 + 余量），预算未用完、网格连续', () => {
    // 约 5.5 公里见方：最长边细分 1 层 = 8 个基三角形（边 ≤ 3.9 公里），白噪声下切 6 层到
    // 60 米 = 8 × 4⁶ ≈ 3.3 万个叶子，约 2.7 万次采样 < 60000。
    const SMALL = squareRing(110, 30, 0.025);
    const mesh = refineWithBudget(SMALL, 8, 60_000);
    const sizes = leafSizes(mesh);
    expect(mesh.buffers.indexCount / 3).toBeGreaterThan(10_000);
    expect(Math.max(...sizes)).toBeLessThanOrEqual(CLAMP_MIN_TRIANGLE_METRES + 1);
    expectNoTJunctions(mesh);
  });
});

// ── (4) 选项 ─────────────────────────────────────────────────────────────────

describe('(4) 选项 clampDeviationMetres / clampMinTriangleMetres', () => {
  const RING = squareRing(110, 30, 0.05);
  const bumpy = (lon: number, lat: number): number =>
    400 * Math.cos((2 * Math.PI * (lon - 110)) / 0.15) * Math.cos((2 * Math.PI * (lat - 30)) / 0.15);

  it('clampDeviationMetres: Infinity / NaN → 不做探针细分，输出与时间闸 0 逐位相同', () => {
    const off = PolygonGeometry.fromCartesianPositions(RING, {
      heightReference: 'clampToGround', sampleHeight: bumpy, clampTimeBudgetMs: 0,
    });
    for (const value of [Number.POSITIVE_INFINITY, Number.NaN]) {
      const buffers = PolygonGeometry.fromCartesianPositions(RING, {
        heightReference: 'clampToGround', sampleHeight: bumpy, clampDeviationMetres: value, ...TIME_OFF,
      });
      expect(buffers.indexCount).toBe(off.indexCount);
      expect(Array.from(buffers.vertices)).toEqual(Array.from(off.vertices));
      expect(Array.from(buffers.indices)).toEqual(Array.from(off.indices));
    }
    // 自检：缺省阈值下起伏采样器确实会细分。
    const byDefault = PolygonGeometry.fromCartesianPositions(RING, {
      heightReference: 'clampToGround', sampleHeight: bumpy, ...TIME_OFF,
    });
    expect(byDefault.indexCount).toBeGreaterThan(off.indexCount);
  });

  it('clampDeviationMetres: 0 → 只要偏差非零就切，三角形数多于缺省；非贴地时选项无效', () => {
    const byDefault = PolygonGeometry.fromCartesianPositions(RING, {
      heightReference: 'clampToGround', sampleHeight: bumpy, ...TIME_OFF,
    });
    const zero = PolygonGeometry.fromCartesianPositions(RING, {
      heightReference: 'clampToGround', sampleHeight: bumpy, clampDeviationMetres: 0, ...TIME_OFF,
    });
    expect(zero.indexCount).toBeGreaterThan(byDefault.indexCount);
    const plain = PolygonGeometry.fromCartesianPositions(RING);
    const plainWithOptions = PolygonGeometry.fromCartesianPositions(RING, {
      clampDeviationMetres: 0, clampMinTriangleMetres: 0, sampleHeight: bumpy,
    });
    expect(plainWithOptions.indexCount).toBe(plain.indexCount);
  });

  it('clampMinTriangleMetres：非有限 / ≤ 0 = 不设下限（切得更细）；显式旧下限 150 米 → 三角形数少于缺省', () => {
    // 白噪声下每个三角形都变红，只有尺寸下限 / 采样预算能让它停——下限才起作用（bumpy 的
    // 曲率下 1 米阈值先于下限生效，150 与 60 结果相同）。
    const build = (minTriangleMetres: number): InterleavedGeometryBuffers =>
      PolygonGeometry.fromCartesianPositions(RING, {
        heightReference: 'clampToGround', sampleHeight: noiseSampler(1000), clampMinTriangleMetres: minTriangleMetres, ...TIME_OFF,
      });
    const byDefault = build(CLAMP_MIN_TRIANGLE_METRES);
    const legacy = build(150);
    const unboundedNan = build(Number.NaN);
    const unboundedZero = build(0);
    expect(byDefault.indexCount).toBeGreaterThan(legacy.indexCount);
    // 不设下限：缺省阈值下 60 米以内的叶子也会被切（白噪声下偏差非零），不会更少；NaN 与 0 同义。
    expect(unboundedNan.indexCount).toBeGreaterThanOrEqual(byDefault.indexCount);
    expect(Array.from(unboundedNan.indices)).toEqual(Array.from(unboundedZero.indices));
  });
});

// ── (5) 确定性 ───────────────────────────────────────────────────────────────

describe('(5) 确定性：关闭时间闸时两次构建逐位相同（按层推进的顺序不随时钟 / 机器变化）', () => {
  it('同环同采样器两次构建的顶点与索引逐位相同', () => {
    const RING = squareRing(110, 30, 0.03);
    const options: PolygonGeometryOptions = { heightReference: 'clampToGround', sampleHeight: domes, ...TIME_OFF };
    const a = PolygonGeometry.fromCartesianPositions(RING, options);
    const b = PolygonGeometry.fromCartesianPositions(RING, options);
    expect(a.vertexCount).toBe(b.vertexCount);
    expect(Array.from(a.vertices)).toEqual(Array.from(b.vertices));
    expect(Array.from(a.indices)).toEqual(Array.from(b.indices));
  });
});

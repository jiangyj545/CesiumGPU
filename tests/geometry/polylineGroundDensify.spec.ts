/**
 * polylineGroundDensify.spec.ts – 贴地 / 近地折线的加密上限：两端都贴地的段缺省 5 公里。
 *
 * 缺陷（2026-11-27 修复）：影像壳回到地面之后，画在地面上的线（两端高度都是 0、
 * 不贴地形的那种）与影像处在同一层，靠地表图元的顶点着色器深度偏置（δ_min）让线
 * 赢。可是默认模式的 maxEdgeLength 缺省 50 公里，相邻两个顶点之间是一条直线弦，弦
 * 的中点比球面低 L² / (8R)：29 公里的段低 17 米、50 公里的段低 49 米，远超偏置。
 * 于是线只在每个顶点两侧约 430 米内可见，中间整段被影像盖住（真机正俯视：3 公里
 * 机位可见 11.1%、30 公里 3.2%、300 公里 21.8%）。贴地模式同理：一段 1250 公里的
 * 线只切 32 份 = 每份 39 公里（弦高 30 米）。
 *
 * 修复：
 * - `src/math/GeodeticHeight.ts`：贴地判定（isNearGround，|大地高| ≤ 100 m）与
 *   `GROUND_CHORD_MAX_LENGTH_METRES = 5000`（弦高 0.49 m < δ_min = 1.5 m）下沉到数学层，
 *   `src/scene/groundDepthBias.ts` re-export；
 * - `PolylineGeometry.densifyAlongSurface` 增加第三个可选参数 = 两端都贴地的段的上限；
 *   `fromCartesianPositions` 未传 maxEdgeLength 时传 50000 / 5000，显式传值只按显式值；
 * - `_clampForTerrain` 的份数 = min(4096, max(ceil(夹角 / 2°), 32, ceil(地面弧长 / 5000)))。
 *
 * 本 spec 钉住：
 *   0. 常量自洽：5 公里子段的弦高 + 两侧顶点最坏 f32 量化 0.99 米 ≤ δ_min（1.5）；
 *      re-export 的是数学层的同一份；
 *   (a) 真椭球高度 0 的 59 公里线（41°N 上 0.7° 经差，独立检查量过的那条）缺省 →
 *       12 段、每段地面弧长 ≤ 5 公里、中间点大地高 ≈ 0、相邻段弦高 ≤ 0.5 米；
 *   (b) 同一条线显式 maxEdgeLength: 50000 → 2 段（与修复前相同，子段弦高 17 米）；
 *       0 → 逐位不加密；5000 与缺省逐位相同；
 *   (c) 单位球面上 30°N 的线（大地高约 +5.4 公里，浮空）缺省仍是 50 公里——近地
 *       规则没误伤浮空的线；
 *   (d) 近地规则要求两端都贴地：地面 → 高空 → 地面没有一份「两端都贴地」的子段；
 *       三个地面点 + 末尾升空：前两段按 5 公里、升空段不插值；
 *   (e) densifyAlongSurface 第三参 ≤ 0 / NaN / Infinity → 与两参调用逐位相同；
 *   (f) 贴地模式：1250 公里 → ceil(地面弧长 / 5000) = 250 份（且 ≥ 32、≥ 夹角 / 2°），
 *       相邻贴地点 ≤ 5 公里；100 公里 / 20 公里仍是 32 份（回归）。
 *
 * 夹具约定（同 tests/geometry/surfaceDensify.spec.ts、tests/effect/flowArrowDensify.spec.ts）：
 * 真椭球高度 0 的点 = `Cartesian3.fromDegrees(lon, lat, 0) / 6378137`；单位球面的点用
 * 三角函数直接构造——`Cartesian3.fromDegrees(lon, lat)` 缺省高度 0 落在**椭球面**上
 * （大地高 0），除以赤道半径得到的不是单位球点。纯几何路径，node 直接跑，不触 WebGPU。
 */
import { describe, expect, it } from 'vitest';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Measure } from '../../src/analysis/Measure';
import { PolylineGeometry } from '../../src/geometry/PolylineGeometry';
import { GeometryPipeline } from '../../src/geometry/GeometryPipeline';
import type { InterleavedGeometryBuffers } from '../../src/geometry/GeometryPipeline';
import {
  GROUND_CHORD_MAX_LENGTH_METRES,
  GROUND_HEIGHT_LIMIT_METRES,
  geodeticHeightMetres,
  isNearGround,
} from '../../src/math/GeodeticHeight';
import {
  GROUND_DEPTH_BIAS_MIN_METRES,
  GROUND_HEIGHT_LIMIT_METRES as REEXPORTED_HEIGHT_LIMIT,
  geodeticHeightMetres as reexportedGeodeticHeightMetres,
  isNearGround as reexportedIsNearGround,
} from '../../src/scene/groundDepthBias';

const EARTH = Measure.EARTH_SCALE;             // 1 归一化单位 = 6378137 米
const STRIDE = GeometryPipeline.VERTEX_STRIDE; // p3 n3 uv2 = 8 float
/** 两端都贴地的段的缺省地面弧长上限（米）——写死数字，不从实现常量抄。 */
const NEAR_GROUND_LIMIT = 5_000;
/** 其余段（浮空）的缺省上限（米）。 */
const DEFAULT_LIMIT = 50_000;
const E2 = 1 - Measure.POLAR_RATIO * Measure.POLAR_RATIO;

// ── 夹具 ─────────────────────────────────────────────────────────────────────

/**
 * 真椭球面上的点（归一化 ECEF）：`Cartesian3.fromDegrees(lon, lat, height) / 6378137`，
 * height = 大地高（米）。
 */
function onEllipsoid(lonDeg: number, latDeg: number, heightMetres = 0): Cartesian3 {
  const metres = Cartesian3.fromDegrees(lonDeg, latDeg, heightMetres);
  return new Cartesian3(metres.x / EARTH, metres.y / EARTH, metres.z / EARTH);
}

/**
 * 单位球面上的点（|p| = 1；latDeg 是地心纬度）。30°N 的大地高约 +5.4 公里——浮在
 * 影像上方，不贴地。注意 `Cartesian3.fromDegrees(lon, lat) / R` 不是单位球点：它
 * 缺省高度 0，落在椭球面上（大地高 0）。
 */
function onUnitSphere(lonDeg: number, latDeg: number): Cartesian3 {
  const lon = (lonDeg * Math.PI) / 180;
  const lat = (latDeg * Math.PI) / 180;
  const cosLat = Math.cos(lat);
  return new Cartesian3(cosLat * Math.cos(lon), cosLat * Math.sin(lon), Math.sin(lat));
}

/** 大地纬度（度）对应的地心纬度（弧度）：tan ψ = (1 − e²) · tan φ。 */
function geocentricLatitude(latDeg: number): number {
  return Math.atan((1 - E2) * Math.tan((latDeg * Math.PI) / 180));
}

/**
 * 与 (lonDeg, latDeg) 同纬度、径向夹角恰为 theta（弧度）的点，沿平行圈向东。
 * 同纬度两点的径向夹角 θ 与经差 Δλ 满足 sin(θ/2) = cos ψ · sin(Δλ/2)（ψ = 地心
 * 纬度；平行圈是小圆，θ ≠ Δλ：30° 纬度上 θ 只有 Δλ 的约 0.87 倍）。`psiRad` 传该
 * 纬度的地心纬度（单位球点就是 latDeg 本身，真椭球点用 {@link geocentricLatitude}），
 * 两端的模长才相同、夹角才精确等于 theta。
 */
function eastByCentralAngle(
  make: (lonDeg: number, latDeg: number) => Cartesian3,
  lonDeg: number,
  latDeg: number,
  psiRad: number,
  theta: number,
): Cartesian3 {
  const deltaLambda = 2 * Math.asin(Math.sin(theta / 2) / Math.cos(psiRad));
  return make(lonDeg + (deltaLambda * 180) / Math.PI, latDeg);
}

// ── 独立口径的几何量（不调实现）──────────────────────────────────────────────

function normalize(p: Cartesian3): Cartesian3 {
  return Cartesian3.normalize(p, new Cartesian3());
}

/** 两个方向之间的夹角（弧度）：用单位向量之差的弦长反算，避开 acos 在小角度下的精度损失。 */
function angleBetween(a: Cartesian3, b: Cartesian3): number {
  return 2 * Math.asin(Cartesian3.distance(normalize(a), normalize(b)) / 2);
}

/** 一段的地面弧长（米）= 两端径向夹角 × 两端平均模长 × 地球半径（实现用的同一定义）。 */
function groundArcMetres(a: Cartesian3, b: Cartesian3): number {
  return angleBetween(a, b) * ((Cartesian3.magnitude(a) + Cartesian3.magnitude(b)) / 2) * EARTH;
}

/** 一条弦的中点相对「两端所在球面」的下沉量（米），即弦高 L² / (8R)。 */
function sagMetres(a: Cartesian3, b: Cartesian3): number {
  const mid = new Cartesian3((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2);
  return ((Cartesian3.magnitude(a) + Cartesian3.magnitude(b)) / 2 - Cartesian3.magnitude(mid)) * EARTH;
}

/** 真椭球约定下由归一化 ECEF 独立反推大地高度（米）；椭球面上的点（h = 0）是精确的。 */
function heightOf(p: Cartesian3): number {
  const lat = Math.atan2(p.z / (1 - E2), Math.hypot(p.x, p.y));
  const n = 1 / Math.sqrt(1 - E2 * Math.sin(lat) * Math.sin(lat));
  return (Math.hypot(p.x, p.y, p.z / (1 - E2)) / n - 1) * EARTH;
}

/** screenSpaceWidth 模式的中心线点序列（每子段 4 顶点 [L0, R0, L1, R1]；f32 精度）。 */
function centreline(buffers: InterleavedGeometryBuffers): Cartesian3[] {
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
}

/** 缓冲里的点与给定点逐分量相等：写入 Float32Array = 舍入到最近的 f32（Math.fround）。 */
function expectFloat32Point(actual: Cartesian3, expected: Cartesian3, tag = ''): void {
  expect(actual.x, `${tag} x`).toBe(Math.fround(expected.x));
  expect(actual.y, `${tag} y`).toBe(Math.fround(expected.y));
  expect(actual.z, `${tag} z`).toBe(Math.fround(expected.z));
}

/** 两个点列逐位相同（Object.is：+0 / −0 也算不同）。 */
function expectSamePoints(actual: Cartesian3[], expected: Cartesian3[]): void {
  expect(actual.length, '点数').toBe(expected.length);
  for (let i = 0; i < expected.length; i++) {
    expect(Object.is(actual[i].x, expected[i].x), `点 ${i} 的 x`).toBe(true);
    expect(Object.is(actual[i].y, expected[i].y), `点 ${i} 的 y`).toBe(true);
    expect(Object.is(actual[i].z, expected[i].z), `点 ${i} 的 z`).toBe(true);
  }
}

// ── 共用夹具 ─────────────────────────────────────────────────────────────────

/** 独立检查在真机上量过的那条线：41°N 上 0.7° 经差，地面弧长 ≈ 59 公里，两端大地高 0。 */
const A59 = onEllipsoid(110, 41);
const B59 = onEllipsoid(110.7, 41);
/** 单位球上 30°N 的 295 公里线（295 / 50 = 5.9 → 6 段，远离整数边界）。 */
const FLOAT_A = onUnitSphere(110, 30);
const FLOAT_B = eastByCentralAngle(onUnitSphere, 110, 30, (30 * Math.PI) / 180, 295_000 / EARTH);
/** 混合折线（30°N）：地面（110°E）→ 350 公里高空（113°E）→ 地面（116°E）。 */
const MIXED = [onEllipsoid(110, 30), onEllipsoid(113, 30, 350_000), onEllipsoid(116, 30)];
/** 三个地面点（41°N，相邻约 59 公里）+ 末尾升空 350 公里。 */
const THREE_GROUND_THEN_AIR = [
  onEllipsoid(110, 41), onEllipsoid(110.7, 41), onEllipsoid(111.4, 41),
  onEllipsoid(111.9, 41, 350_000),
];

// ── 0. 常量自洽与 re-export ──────────────────────────────────────────────────

describe('0. 常量自洽：5 公里子段的弦高 + 两侧顶点最坏 f32 量化 ≤ δ_min', () => {
  it('GROUND_CHORD_MAX_LENGTH_METRES = 5000：弦高 L² / (8R) ≈ 0.49 米', () => {
    expect(GROUND_CHORD_MAX_LENGTH_METRES).toBe(NEAR_GROUND_LIMIT);
    expect((GROUND_CHORD_MAX_LENGTH_METRES ** 2) / (8 * EARTH)).toBeCloseTo(0.49, 2);
  });

  it('δ_min = 1.5 米盖得住弦高 + 0.99 米的 f32 量化；贴地判定上限 100 米', () => {
    expect(GROUND_DEPTH_BIAS_MIN_METRES).toBe(1.5);
    const sag = (GROUND_CHORD_MAX_LENGTH_METRES ** 2) / (8 * EARTH);
    expect(sag + 0.99).toBeLessThanOrEqual(GROUND_DEPTH_BIAS_MIN_METRES);
    // 旧口径（50 公里缺省）盖不住：29 / 50 公里的弦分别低约 17 / 49 米
    expect((29_400 ** 2) / (8 * EARTH)).toBeGreaterThan(GROUND_DEPTH_BIAS_MIN_METRES);
    expect((50_000 ** 2) / (8 * EARTH)).toBeGreaterThan(GROUND_DEPTH_BIAS_MIN_METRES);
    expect(GROUND_HEIGHT_LIMIT_METRES).toBe(100);
  });

  it('src/scene/groundDepthBias re-export 的就是数学层的同一份（函数同一引用）', () => {
    expect(reexportedIsNearGround).toBe(isNearGround);
    expect(reexportedGeodeticHeightMetres).toBe(geodeticHeightMetres);
    expect(REEXPORTED_HEIGHT_LIMIT).toBe(GROUND_HEIGHT_LIMIT_METRES);
  });
});

// ── (a) 默认模式：真椭球高度 0 的 59 公里线 ──────────────────────────────────

describe('(a) 默认模式：两端真椭球高度 0 的 59 公里线（41°N 上 0.7° 经差）', () => {
  it('夹具自检：两端大地高 = 0（判贴地）；地面弧长 58–60 公里；整弦的弦高约 68 米', () => {
    for (const p of [A59, B59]) {
      expect(Math.abs(heightOf(p)), '夹具端点的大地高').toBeLessThan(1e-6);
      expect(isNearGround(p), '夹具端点应判贴地').toBe(true);
    }
    const arc = groundArcMetres(A59, B59);
    expect(arc).toBeGreaterThan(58_000);
    expect(arc).toBeLessThan(60_000);
    // 58.9 / 5 = 11.8 → 12（远离整数边界）
    expect(Math.ceil(arc / NEAR_GROUND_LIMIT)).toBe(12);
    expect(sagMetres(A59, B59)).toBeGreaterThan(60);
    expect(sagMetres(A59, B59)).toBeLessThan(75);
  });

  it('不传 maxEdgeLength → 12 个子段：每段地面弧长 ≤ 5 公里，首尾 = 输入，中间点大地高 |h| ≤ 1 米', () => {
    const buffers = PolylineGeometry.fromCartesianPositions([A59, B59], { screenSpaceWidth: true });
    expect(buffers.vertexCount).toBe(4 * 12);
    expect(buffers.indexCount).toBe(6 * 12);
    const pts = centreline(buffers);
    expect(pts).toHaveLength(13);
    expectFloat32Point(pts[0], A59, '起点');
    expectFloat32Point(pts[12], B59, '终点');

    let minEdge = Infinity;
    let maxEdge = 0;
    for (let k = 0; k < 12; k++) {
      const edge = groundArcMetres(pts[k], pts[k + 1]);
      minEdge = Math.min(minEdge, edge);
      maxEdge = Math.max(maxEdge, edge);
      // 中间点仍在地面上：球面 slerp 与椭球之差 < 0.2 米，f32 顶点坐标的舍入 ≤ 0.33 米
      expect(Math.abs(heightOf(pts[k + 1])), `中间点 ${k + 1} 的大地高`).toBeLessThan(1);
    }
    expect(maxEdge).toBeLessThanOrEqual(NEAR_GROUND_LIMIT);
    expect(minEdge).toBeGreaterThan(4000); // 自检：确实切短了（整段 58.9 公里）
  });

  it('双精度复核 densifyAlongSurface(positions, 50000, 5000)：与上面的中心线逐点一致，相邻段弦高 0.4–0.5 米', () => {
    const dense = PolylineGeometry.densifyAlongSurface([A59, B59], DEFAULT_LIMIT, NEAR_GROUND_LIMIT);
    expect(dense).toHaveLength(13);
    expect(dense[0]).toBe(A59);
    expect(dense[12]).toBe(B59);
    const pts = centreline(
      PolylineGeometry.fromCartesianPositions([A59, B59], { screenSpaceWidth: true }),
    );
    for (let k = 0; k < 13; k++) expectFloat32Point(pts[k], dense[k], `点 ${k}`);

    let maxSag = 0;
    for (let k = 0; k < 12; k++) {
      const sag = sagMetres(dense[k], dense[k + 1]);
      expect(sag, `子段 ${k} 的弦高`).toBeLessThanOrEqual(0.5);
      maxSag = Math.max(maxSag, sag);
      expect(Math.abs(heightOf(dense[k + 1])), `双精度中间点 ${k + 1} 的大地高`).toBeLessThan(0.5);
    }
    expect(maxSag).toBeGreaterThan(0.4); // 自检：弦高量的是真东西（4.9 公里的弦低约 0.47 米）
  });
});

// ── (b) 显式 maxEdgeLength 优先 ──────────────────────────────────────────────

describe('(b) 显式 maxEdgeLength 优先：不叠加近地规则', () => {
  it('显式 50000 → 2 段（与修复前的缺省相同）：子段约 29.4 公里、弦高约 17 米，超过 δ_min', () => {
    const buffers = PolylineGeometry.fromCartesianPositions([A59, B59], {
      screenSpaceWidth: true, maxEdgeLength: DEFAULT_LIMIT,
    });
    expect(buffers.vertexCount).toBe(4 * 2);
    const pts = centreline(buffers);
    expect(pts).toHaveLength(3);
    // 与两参 densifyAlongSurface（不启用近地规则）逐点一致
    const two = PolylineGeometry.densifyAlongSurface([A59, B59], DEFAULT_LIMIT);
    expect(two).toHaveLength(3);
    for (let k = 0; k < 3; k++) expectFloat32Point(pts[k], two[k], `点 ${k}`);
    for (let k = 0; k < 2; k++) {
      const edge = groundArcMetres(two[k], two[k + 1]);
      const sag = sagMetres(two[k], two[k + 1]);
      expect(edge, `子段 ${k} 的地面弧长`).toBeGreaterThan(29_000);
      expect(edge, `子段 ${k} 的地面弧长`).toBeLessThan(30_000);
      // 29.4 公里的弦中点低 29.4² / (8R) ≈ 17 米：深度偏置 1.5 米盖不住——修复前被影像
      // 盖住的原因
      expect(sag, `子段 ${k} 的弦高`).toBeGreaterThan(15);
      expect(sag, `子段 ${k} 的弦高`).toBeLessThan(19);
      expect(sag, `子段 ${k} 的弦高`).toBeGreaterThan(GROUND_DEPTH_BIAS_MIN_METRES);
    }
  });

  it('显式 0 → 不加密：4 顶点 / 6 索引，中心线逐位 = 输入', () => {
    const buffers = PolylineGeometry.fromCartesianPositions([A59, B59], {
      screenSpaceWidth: true, maxEdgeLength: 0,
    });
    expect(buffers.vertexCount).toBe(4);
    expect(buffers.indexCount).toBe(6);
    const pts = centreline(buffers);
    expect(pts).toHaveLength(2);
    expectFloat32Point(pts[0], A59, '起点');
    expectFloat32Point(pts[1], B59, '终点');
  });

  it('显式 5000 与缺省逐位相同（两端都贴地的线，缺省就等于 5000）；缺省与显式 50000 不同', () => {
    const defaults = PolylineGeometry.fromCartesianPositions([A59, B59], { screenSpaceWidth: true });
    const by5000 = PolylineGeometry.fromCartesianPositions([A59, B59], {
      screenSpaceWidth: true, maxEdgeLength: NEAR_GROUND_LIMIT,
    });
    const by50000 = PolylineGeometry.fromCartesianPositions([A59, B59], {
      screenSpaceWidth: true, maxEdgeLength: DEFAULT_LIMIT,
    });
    expect(defaults.vertexCount).toBe(4 * 12);
    expect(Array.from(defaults.vertices)).toEqual(Array.from(by5000.vertices));
    expect(Array.from(defaults.indices)).toEqual(Array.from(by5000.indices));
    expect(by50000.vertexCount).toBe(4 * 2);
    expect(Array.from(defaults.vertices)).not.toEqual(Array.from(by50000.vertices));
  });
});

// ── (c) 浮空的线不误伤 ───────────────────────────────────────────────────────

describe('(c) 浮空的线不误伤：单位球面上 30°N 的线（大地高约 +5.4 公里）缺省仍是 50 公里', () => {
  it('夹具自检：|p| = 1、大地高约 +5.4 公里、不判贴地；弧长 295 公里', () => {
    for (const p of [FLOAT_A, FLOAT_B]) {
      expect(Math.abs(Cartesian3.magnitude(p) - 1)).toBeLessThan(1e-12);
      expect(heightOf(p), '单位球点的大地高').toBeGreaterThan(5000);
      expect(heightOf(p), '单位球点的大地高').toBeLessThan(6000);
      expect(isNearGround(p), '单位球点不应判贴地').toBe(false);
    }
    expect(groundArcMetres(FLOAT_A, FLOAT_B)).toBeCloseTo(295_000, 0);
  });

  it('缺省 → ceil(295 / 50) = 6 段（每段 ≈ 49.2 公里），与显式 50000 逐位相同；不是 5 公里规则的 59 段', () => {
    const defaults = PolylineGeometry.fromCartesianPositions([FLOAT_A, FLOAT_B], { screenSpaceWidth: true });
    const explicit = PolylineGeometry.fromCartesianPositions([FLOAT_A, FLOAT_B], {
      screenSpaceWidth: true, maxEdgeLength: DEFAULT_LIMIT,
    });
    expect(defaults.vertexCount).toBe(4 * 6);
    expect(Array.from(defaults.vertices)).toEqual(Array.from(explicit.vertices));
    expect(Array.from(defaults.indices)).toEqual(Array.from(explicit.indices));
    const pts = centreline(defaults);
    expect(pts).toHaveLength(7);
    for (let k = 0; k < 6; k++) {
      const edge = groundArcMetres(pts[k], pts[k + 1]);
      expect(edge, `子段 ${k} 的地面弧长`).toBeGreaterThan(45_000);
      expect(edge, `子段 ${k} 的地面弧长`).toBeLessThanOrEqual(50_000);
    }
  });
});

// ── (d) 近地规则要求两端都贴地 ───────────────────────────────────────────────

describe('(d) 近地规则要求两端都贴地', () => {
  it('地面 → 350 公里高空 → 另一地面点：没有一份「两端都贴地」的子段；两段各按 50 公里切 6 份（不是 60 份）', () => {
    const [g1, air, g2] = MIXED;
    expect(isNearGround(g1)).toBe(true);
    expect(isNearGround(air)).toBe(false);
    expect(isNearGround(g2)).toBe(true);
    // 3° 经差 @30°N：径向夹角 θ 满足 sin(θ/2) = cos ψ · sin(1.5°)；平均模长 ≈ 1.0266 →
    // 地面弧长 ≈ 297.5 公里 → ceil(297.5 / 50) = 6（若误按 5 公里 → 60）
    for (const [from, to] of [[g1, air], [air, g2]] as [Cartesian3, Cartesian3][]) {
      const arc = groundArcMetres(from, to);
      expect(arc).toBeGreaterThan(290_000);
      expect(arc).toBeLessThan(300_000);
      expect(Math.ceil(arc / DEFAULT_LIMIT)).toBe(6);
    }

    const buffers = PolylineGeometry.fromCartesianPositions(MIXED, { screenSpaceWidth: true });
    const pts = centreline(buffers);
    expect(pts).toHaveLength(6 + 6 + 1);
    expectFloat32Point(pts[0], g1, '起点');
    expectFloat32Point(pts[6], air, '空中点');
    expectFloat32Point(pts[12], g2, '终点');
    for (let k = 0; k < pts.length - 1; k++) {
      expect(isNearGround(pts[k]) && isNearGround(pts[k + 1]), `子段 ${k} 不该两端都贴地`).toBe(false);
    }
    // 与显式 50000 逐位相同：两段都只按 50 公里加密
    const explicit = PolylineGeometry.fromCartesianPositions(MIXED, {
      screenSpaceWidth: true, maxEdgeLength: DEFAULT_LIMIT,
    });
    expect(Array.from(buffers.vertices)).toEqual(Array.from(explicit.vertices));
  });

  it('三个地面点（相邻约 59 公里）+ 末尾升空 350 公里：前两段各 12 份（5 公里规则），升空段（43 公里 < 50 公里）不插值', () => {
    const [g1, g2, g3, air] = THREE_GROUND_THEN_AIR;
    for (const p of [g1, g2, g3]) expect(isNearGround(p), '地面点应判贴地').toBe(true);
    expect(isNearGround(air)).toBe(false);
    // g3 → air：0.5° 经差 @41°N，平均模长 ≈ 1.026 → 地面弧长 ≈ 43 公里 < 50 公里。
    // 两端模长只差 5.5%（同壳判定 ≤ 10%），它不加密纯粹因为「只有一端贴地 → 50 公里」。
    const liftArc = groundArcMetres(g3, air);
    expect(liftArc).toBeGreaterThan(40_000);
    expect(liftArc).toBeLessThan(50_000);

    const buffers = PolylineGeometry.fromCartesianPositions(THREE_GROUND_THEN_AIR, {
      screenSpaceWidth: true,
    });
    const pts = centreline(buffers);
    expect(pts).toHaveLength(12 + 12 + 1 + 1);
    expectFloat32Point(pts[0], g1, '起点');
    expectFloat32Point(pts[12], g2, '第 2 个地面点');
    expectFloat32Point(pts[24], g3, '第 3 个地面点');
    expectFloat32Point(pts[25], air, '升空点');
    // 前 24 份子段：两端都贴地、地面弧长 ≤ 5 公里；最后一份子段从地面直达空中点
    for (let k = 0; k < 24; k++) {
      expect(isNearGround(pts[k]) && isNearGround(pts[k + 1]), `子段 ${k} 应两端都贴地`).toBe(true);
      expect(groundArcMetres(pts[k], pts[k + 1]), `子段 ${k} 的地面弧长`).toBeLessThanOrEqual(NEAR_GROUND_LIMIT);
    }
    expect(isNearGround(pts[25])).toBe(false);
    // 对照：去掉末尾的升空点 → 25 个点（12 + 12 + 1），即升空段确实一份没插
    const groundOnly = centreline(PolylineGeometry.fromCartesianPositions([g1, g2, g3], {
      screenSpaceWidth: true,
    }));
    expect(groundOnly).toHaveLength(25);
    for (let k = 0; k < 25; k++) expectFloat32Point(pts[k], groundOnly[k], `点 ${k}`);
  });
});

// ── (e) densifyAlongSurface 第三参关闭 ───────────────────────────────────────

describe('(e) densifyAlongSurface：第三参 ≤ 0 / NaN / Infinity = 不启用，与两参调用逐位相同', () => {
  const LINES: { name: string; positions: Cartesian3[] }[] = [
    { name: '真椭球高度 0 的 59 公里线（正数第三参会触发近地规则）', positions: [A59, B59] },
    { name: '单位球上 295 公里的浮空线', positions: [FLOAT_A, FLOAT_B] },
    { name: '地面 → 高空 → 地面的混合折线', positions: MIXED },
  ];

  it.each(LINES)('$name：第一参 500 / 50000 × 第三参 {0, −1, NaN, ±Infinity} 的结果与两参调用逐位相同', ({ positions }) => {
    for (const limit of [500, DEFAULT_LIMIT]) {
      const two = PolylineGeometry.densifyAlongSurface(positions, limit);
      for (const near of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
        expectSamePoints(PolylineGeometry.densifyAlongSurface(positions, limit, near), two);
      }
    }
  });

  it('判别力：同一条 59 公里线，两参 → 3 个点，传正数第三参 5000 → 13 个点', () => {
    expect(PolylineGeometry.densifyAlongSurface([A59, B59], DEFAULT_LIMIT)).toHaveLength(3);
    expect(PolylineGeometry.densifyAlongSurface([A59, B59], DEFAULT_LIMIT, NEAR_GROUND_LIMIT)).toHaveLength(13);
  });

  it('第一个上限关闭（0 / NaN / Infinity）时整体关闭：正数第三参也不会单独启用，原样返回输入数组', () => {
    const input = [A59, B59];
    for (const limit of [0, -5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(PolylineGeometry.densifyAlongSurface(input, limit, NEAR_GROUND_LIMIT)).toBe(input);
    }
    const single = [A59];
    expect(PolylineGeometry.densifyAlongSurface(single, DEFAULT_LIMIT, NEAR_GROUND_LIMIT)).toBe(single);
  });

  it('调用方的数组不被改动', () => {
    const input = [A59, B59];
    PolylineGeometry.densifyAlongSurface(input, DEFAULT_LIMIT, NEAR_GROUND_LIMIT);
    expect(input).toEqual([A59, B59]);
    expect(input[0]).toBe(A59);
    expect(input[1]).toBe(B59);
  });
});

// ── (f) 贴地模式 ─────────────────────────────────────────────────────────────

describe("(f) 贴地模式（heightReference: 'clampToGround' + 平地采样器）：每份子段也不超过 5 公里", () => {
  /** 平地：采样高程恒 0 → 所有点贴在真椭球面上。 */
  const FLAT = (): number => 0;
  const PSI_30 = geocentricLatitude(30);
  /** 与 (110°E, 30°N) 同纬度、径向夹角恰为 theta 的另一个真椭球高度 0 点。 */
  const eastOnEllipsoid = (theta: number): Cartesian3 =>
    eastByCentralAngle(onEllipsoid, 110, 30, PSI_30, theta);
  const build = (a: Cartesian3, b: Cartesian3): InterleavedGeometryBuffers =>
    PolylineGeometry.fromCartesianPositions([a, b], {
      heightReference: 'clampToGround', sampleHeight: FLAT, screenSpaceWidth: true,
    });
  /** 份数规则（独立书写）：min(4096, max(ceil(夹角 / 2°), 32, ceil(地面弧长 / 5000)))。 */
  const ruleOf = (a: Cartesian3, b: Cartesian3): { byAngle: number; byArc: number; steps: number } => {
    const byAngle = Math.ceil((angleBetween(a, b) * 180 / Math.PI) / 2);
    const byArc = Math.ceil(groundArcMetres(a, b) / NEAR_GROUND_LIMIT);
    return { byAngle, byArc, steps: Math.min(4096, Math.max(byAngle, 32, byArc)) };
  };

  it('1250 公里：份数 = ceil(地面弧长 / 5000) = 250（且 ≥ 32、≥ ceil(夹角 / 2°) = 6），相邻贴地点 ≤ 5 公里', () => {
    const a = onEllipsoid(110, 30);
    const b = eastOnEllipsoid(1_250_000 / EARTH); // 两端径向夹角 = 1250 公里 / R
    const arc = groundArcMetres(a, b);
    // 30°N 的地表模长 ≈ 0.99917 → 地面弧长 ≈ 1249 公里；1249 / 5 = 249.8 → 250
    expect(arc).toBeGreaterThan(1_240_000);
    expect(arc).toBeLessThan(1_260_000);
    const { byAngle, byArc, steps } = ruleOf(a, b);
    expect(byAngle).toBe(6);
    expect(byArc).toBe(250);
    expect(steps).toBe(250);

    const buffers = build(a, b);
    expect(buffers.vertexCount).toBe(4 * 250);
    expect(buffers.indexCount).toBe(6 * 250);
    const pts = centreline(buffers);
    expect(pts).toHaveLength(251);
    expectFloat32Point(pts[0], a, '起点');
    expectFloat32Point(pts[250], b, '终点');
    let maxEdge = 0;
    for (let k = 0; k < 250; k++) {
      maxEdge = Math.max(maxEdge, Cartesian3.distance(pts[k], pts[k + 1]) * EARTH);
    }
    // 多出的 1 米是 f32 顶点坐标的舍入余量（每份约 4.996 公里）
    expect(maxEdge).toBeLessThanOrEqual(NEAR_GROUND_LIMIT + 1);
    expect(maxEdge).toBeGreaterThan(4000); // 自检：确实切细了（修复前每份 39 公里）
    // 全部贴在平地上（f32 顶点，大地高容差 1 米）
    for (const p of pts) expect(Math.abs(heightOf(p)), '贴地点的大地高').toBeLessThan(1);
  });

  it('100 公里：ceil(100 / 5) = 20 < 32 → 仍是 32 份；20 公里同样 32 份（回归）', () => {
    const a = onEllipsoid(110, 30);
    for (const [km, byArc] of [[100, 20], [20, 4]] as const) {
      const b = eastOnEllipsoid((km * 1000) / EARTH);
      const rule = ruleOf(a, b);
      expect(rule.byArc, `${km} 公里：按弧长的份数`).toBe(byArc);
      expect(rule.steps, `${km} 公里：份数`).toBe(32);
      expect(build(a, b).vertexCount, `${km} 公里：顶点数`).toBe(4 * 32);
    }
  });
});

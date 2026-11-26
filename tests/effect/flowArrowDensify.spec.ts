/**
 * flowArrowDensify.spec.ts – 流动箭头线（FlowArrow）中心线沿地表加密。
 *
 * 缺陷：buildFlowArrowGeometry 的中心线是输入点之间的直弦。贴着地面的长线段
 * 中点会沉到地表以下（弦高 = L² / (8R)：50 / 100 公里分别低 49 / 196 米），
 * 而 FlowArrowShader 的片元只要比场景深度大 5e-5（NDC 深度）就丢弃，折算到
 * 地面附近约为「比地表低 5e-4 × 视距」。影像层只在挂地形时才下沉之后，贴地
 * 的线单段超过约 12.8 公里，中段就会被当成被地面挡住而消失。
 *
 * 修复（2026-11-26）：buildFlowArrowGeometry 先调
 * PolylineGeometry.densifyAlongSurface(positions, 5000)——即 PolylineGeometry
 * 默认模式 maxEdgeLength 的那套规则（两端同壳才沿球面弧插值、步数 =
 * ceil(弧长 / 上限)、slerp 方向 × 线性半径、每段最多 4096 步），规则抽成
 * 公开静态方法复用。本 spec 钉住：
 *
 * - 地表上约 100 公里的两点（真椭球高度 0，三个方位）：相邻折点 ≤ 5001 米、
 *   首尾点 = 输入、角度均匀 + 半径线性插值、arcLength ≈ 大圆弧长、每子段仍是
 *   规范的 quad（side ⟂ 本段弦向且 ⟂ 起点径向）、子段弦高 ≤ 0.49 米（整弦约
 *   196 米）、加密点仍贴着椭球面；
 * - 箭头数：加密前后一致（默认密度 / 显式 gap / 显式 repeatCount）；长线上
 *   只差「弦长比弧长短」的那一点（L² / (24R²)），箭头间距不变；
 * - 不触发加密时输出与改动前**逐位相同**：短线（98 页两条航线、51 页径向
 *   标记、重复点）、跨壳段（地面 → 40000 公里高空）；
 * - 离地 80–160 米的长线（98 页航线的高度）加密后折点仍落在两端半径之间；
 * - 对跖两点（slerp 退化分支）不产生 NaN；
 * - PolylineGeometry.densifyAlongSurface：≤ 0 / 非有限 → 原样返回输入数组、
 *   与 fromCartesianPositions 走同一份规则、步数安全阀。
 *
 * 「改动前的输出」由本文件里原样冻结的旧算法 legacyGeometry 给出（中心线 =
 * 输入直弦，不加密）。纯几何路径，node 直接跑，不触 WebGPU。
 */
import { describe, expect, it } from 'vitest';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Measure } from '../../src/analysis/Measure';
import { PolylineGeometry } from '../../src/geometry/PolylineGeometry';
import {
  buildFlowArrowGeometry,
  effectiveFlowArrowGap,
  FLOW_ARROW_MAX_EDGE_LENGTH_METRES as EDGE_LIMIT,
  type FlowArrowPolylineMaterial,
} from '../../src/effect/FlowArrowMath';

const EARTH = Measure.EARTH_SCALE; // 1 归一化单位 = 6378137 米
const FLOATS = 8;                  // FlowArrow 顶点布局 [x,y,z, arc, v, side.xyz]
const STRIDE = 8;                  // PolylineGeometry 顶点布局 p3 n3 uv2

type FlowGeometry = NonNullable<ReturnType<typeof buildFlowArrowGeometry>>;

// ── 夹具 ─────────────────────────────────────────────────────────────────────

/** 真椭球面上的点（归一化 ECEF；height = 大地高，米）。 */
function surfacePoint(lonDeg: number, latDeg: number, height = 0): Cartesian3 {
  return Cartesian3.fromDegreesNormalized(lonDeg, latDeg, height);
}

/** 100 公里在赤道半径上的圆心角（弧度）。 */
const THETA_100KM = 100_000 / EARTH;

/** 线的起点：114°E / 30°N 的地表点（|p| ≈ 0.99917）。 */
const START = surfacePoint(114, 30);

/**
 * 与起点同纬度、径向夹角恰为 theta 的地表点（沿平行圈向东；height = 大地高）。
 *
 * 同纬度两点的地心纬度 ψ 相同，径向夹角 θ 与经差 Δλ 的关系是
 * sin(θ/2) = cos ψ · sin(Δλ/2)（平行圈是小圆，θ ≠ Δλ：30° 纬度上 θ 只有
 * Δλ 的约 0.87 倍）。按这个式子把 θ 换算成经差，两端的模长就相同，夹角
 * 精确等于 theta。
 */
function eastByCentralAngle(theta: number, height = 0): Cartesian3 {
  const latRad = (30 * Math.PI) / 180;
  const e2 = 1 - Measure.POLAR_RATIO * Measure.POLAR_RATIO;
  const psi = Math.atan((1 - e2) * Math.tan(latRad)); // 地心纬度
  const deltaLambda = 2 * Math.asin(Math.sin(theta / 2) / Math.cos(psi));
  return surfacePoint(114 + (deltaLambda * 180) / Math.PI, 30, height);
}

/**
 * 与起点「相距约 100 公里」的另一个地表点：球面目的地公式（按赤道半径把
 * 100 公里换成角距，把大地纬度当球面纬度用）。只用来造夹具；椭球上的真实
 * 弧长由测试按两端坐标另算（正北 99.59 公里、东北 99.84 公里）。
 */
function surfacePointAway(bearingDeg: number): Cartesian3 {
  const latRad = (30 * Math.PI) / 180;
  const bearingRad = (bearingDeg * Math.PI) / 180;
  const lat2 = Math.asin(
    Math.sin(latRad) * Math.cos(THETA_100KM) +
    Math.cos(latRad) * Math.sin(THETA_100KM) * Math.cos(bearingRad),
  );
  const lon2 = (114 * Math.PI) / 180 + Math.atan2(
    Math.sin(bearingRad) * Math.sin(THETA_100KM) * Math.cos(latRad),
    Math.cos(THETA_100KM) - Math.sin(latRad) * Math.sin(lat2),
  );
  return surfacePoint((lon2 * 180) / Math.PI, (lat2 * 180) / Math.PI);
}

// 98 页 ①：光谷 5 航点（间距 200–600 米，高 80–160 米），默认青色箭头线。
const PAGE98_ROUTE = [
  surfacePoint(114.390, 30.520, 80),
  surfacePoint(114.394, 30.523, 100),
  surfacePoint(114.398, 30.522, 120),
  surfacePoint(114.401, 30.518, 140),
  surfacePoint(114.396, 30.515, 160),
];

// 98 页 ③：动态航线 3 点（间距 ~600–700 米，高 90–150 米），逐帧重建。
const PAGE98_DYNAMIC = [
  surfacePoint(114.390, 30.520, 90),
  surfacePoint(114.396, 30.521, 120),
  surfacePoint(114.402, 30.517, 150),
];

// 98 页 ②：北京 → 武汉 → 上海，300 公里高。
const PAGE98_CITIES = [
  surfacePoint(116.4, 39.9, 300_000),
  surfacePoint(114.3, 30.6, 300_000),
  surfacePoint(121.47, 31.23, 300_000),
];

// ── 独立口径的几何量（不抄实现的公式）───────────────────────────────────────

function normalize(p: Cartesian3): Cartesian3 {
  return Cartesian3.normalize(p, new Cartesian3());
}

/** 两个方向之间的夹角（弧度）：用单位向量之差的弦长反算，避开 acos 在小角度下的精度损失。 */
function angleBetween(a: Cartesian3, b: Cartesian3): number {
  return 2 * Math.asin(Cartesian3.distance(normalize(a), normalize(b)) / 2);
}

/** 两端所在球面（半径取两端模长的平均）上的大圆弧长（米）。 */
function greatCircleArcMetres(a: Cartesian3, b: Cartesian3): number {
  return angleBetween(a, b) * ((Cartesian3.magnitude(a) + Cartesian3.magnitude(b)) / 2) * EARTH;
}

/** 一条弦的中点相对「两端所在球面」的下沉量（米），即弦高 L² / (8R)。 */
function sagMetres(a: Cartesian3, b: Cartesian3): number {
  const mid = new Cartesian3((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2);
  return ((Cartesian3.magnitude(a) + Cartesian3.magnitude(b)) / 2 - Cartesian3.magnitude(mid)) * EARTH;
}

/** 真椭球约定下由归一化 ECEF 反推大地高度（米）。椭球面上的点（h = 0）是精确的。 */
function heightOf(p: Cartesian3): number {
  const e2 = 1 - Measure.POLAR_RATIO * Measure.POLAR_RATIO;
  const lat = Math.atan2(p.z / (1 - e2), Math.hypot(p.x, p.y));
  const n = 1 / Math.sqrt(1 - e2 * Math.sin(lat) * Math.sin(lat));
  return (Math.hypot(p.x, p.y, p.z / (1 - e2)) / n - 1) * EARTH;
}

/** 球面 slerp × 线性半径（与实现同义、独立书写）：a → b 上参数 t 的加密点。 */
function slerpPoint(a: Cartesian3, b: Cartesian3, t: number): Cartesian3 {
  const ua = normalize(a);
  const ub = normalize(b);
  const omega = angleBetween(a, b);
  const k0 = Math.sin((1 - t) * omega) / Math.sin(omega);
  const k1 = Math.sin(t * omega) / Math.sin(omega);
  const radius = Cartesian3.magnitude(a) + (Cartesian3.magnitude(b) - Cartesian3.magnitude(a)) * t;
  const direction = new Cartesian3(
    ua.x * k0 + ub.x * k1,
    ua.y * k0 + ub.y * k1,
    ua.z * k0 + ub.z * k1,
  );
  return Cartesian3.multiplyByScalar(normalize(direction), radius, new Cartesian3());
}

/**
 * 线上的箭头数（FlowArrowMath 的定义）：显式 `gap` = 每归一化弧长的箭头数 →
 * floor(弧长 × gap)；否则是 hexapod 的 repeatCount 语义——整条线的箭头数，
 * 缺省 = max(1, round(线长米 / 100))，经 effectiveFlowArrowGap 换算成 gap。
 */
function arrowCount(material: Partial<FlowArrowPolylineMaterial>, arcLength: number): number {
  if (material.gap !== undefined) return Math.floor(arcLength * material.gap);
  return material.repeatCount ?? Math.max(1, Math.round((arcLength * EARTH) / 100));
}

// ── 改动前的算法（冻结的对照）与读缓冲的小工具 ───────────────────────────────

/**
 * 改动前的几何构建（2026-11-26 引入沿地表加密之前的算法，原样冻结在此当对照）：
 * 中心线 = 输入点之间的直弦，不加密。
 */
function legacyGeometry(positions: readonly Cartesian3[]): FlowGeometry | null {
  const n = positions.length;
  if (n < 2) return null;

  const segTangents: Cartesian3[] = new Array(n - 1);
  const arc = new Float64Array(n);
  for (let i = 0; i < n - 1; i++) {
    const a = positions[i];
    const b = positions[i + 1];
    const t = new Cartesian3(b.x - a.x, b.y - a.y, b.z - a.z);
    const len = Cartesian3.magnitude(t);
    segTangents[i] =
      len < 1e-12
        ? new Cartesian3(0, 0, 1)
        : new Cartesian3(t.x / len, t.y / len, t.z / len);
    arc[i + 1] = arc[i] + Cartesian3.distance(a, b);
  }

  const segSides: Cartesian3[] = new Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    const p = positions[i];
    const pr = Cartesian3.magnitude(p) || 1;
    const radial = new Cartesian3(p.x / pr, p.y / pr, p.z / pr);
    const t = segTangents[i];
    const s = new Cartesian3(
      t.y * radial.z - t.z * radial.y,
      t.z * radial.x - t.x * radial.z,
      t.x * radial.y - t.y * radial.x
    );
    const sLen = Cartesian3.magnitude(s);
    if (sLen > 1e-12) {
      segSides[i] = new Cartesian3(s.x / sLen, s.y / sLen, s.z / sLen);
    } else {
      const ax = Math.abs(t.z) < 0.9;
      const axis = ax ? new Cartesian3(0, 0, 1) : new Cartesian3(1, 0, 0);
      const f = new Cartesian3(
        t.y * axis.z - t.z * axis.y,
        t.z * axis.x - t.x * axis.z,
        t.x * axis.y - t.y * axis.x
      );
      const fLen = Cartesian3.magnitude(f);
      segSides[i] =
        fLen > 1e-12
          ? new Cartesian3(f.x / fLen, f.y / fLen, f.z / fLen)
          : new Cartesian3(1, 0, 0);
    }
  }

  const segmentCount = n - 1;
  const vertices = new Float32Array(segmentCount * 4 * FLOATS);
  const indices = new Uint32Array(segmentCount * 6);

  let vi = 0;
  let ii = 0;
  const writeCorner = (pi: number, side: Cartesian3, v: number): void => {
    const p = positions[pi];
    vertices[vi] = p.x;
    vertices[vi + 1] = p.y;
    vertices[vi + 2] = p.z;
    vertices[vi + 3] = arc[pi];
    vertices[vi + 4] = v;
    vertices[vi + 5] = side.x;
    vertices[vi + 6] = side.y;
    vertices[vi + 7] = side.z;
    vi += FLOATS;
  };
  for (let seg = 0; seg < segmentCount; seg++) {
    const side = segSides[seg];
    const base = seg * 4;
    writeCorner(seg, side, 0);
    writeCorner(seg, side, 1);
    writeCorner(seg + 1, side, 0);
    writeCorner(seg + 1, side, 1);
    indices[ii++] = base;
    indices[ii++] = base + 1;
    indices[ii++] = base + 2;
    indices[ii++] = base + 1;
    indices[ii++] = base + 3;
    indices[ii++] = base + 2;
  }
  return { vertices, indices, arcLength: arc[n - 1] };
}

/** 两个几何逐位相同：用 Object.is 连 +0 / −0 都算不同。 */
function expectBitwiseGeometry(actual: FlowGeometry, expected: FlowGeometry | null): void {
  expect(expected).not.toBeNull();
  const reference = expected!;
  expect(actual.vertices.length, '顶点数').toBe(reference.vertices.length);
  expect(actual.indices.length, '索引数').toBe(reference.indices.length);
  for (let i = 0; i < reference.vertices.length; i++) {
    expect(Object.is(actual.vertices[i], reference.vertices[i]), `顶点属性第 ${i} 个 float`).toBe(true);
  }
  for (let i = 0; i < reference.indices.length; i++) {
    expect(actual.indices[i], `索引第 ${i} 个`).toBe(reference.indices[i]);
  }
  expect(Object.is(actual.arcLength, reference.arcLength), 'arcLength').toBe(true);
}

/** 从顶点缓冲取回中心线折点（每子段 quad 的 L0 + 末子段的 L1；Float32 精度）。 */
function centrelineOf(geo: FlowGeometry): Cartesian3[] {
  const segments = geo.indices.length / 6;
  const pts: Cartesian3[] = [];
  for (let s = 0; s < segments; s++) {
    const o = s * 4 * FLOATS;
    pts.push(new Cartesian3(geo.vertices[o], geo.vertices[o + 1], geo.vertices[o + 2]));
  }
  const last = (segments - 1) * 4 * FLOATS + 2 * FLOATS;
  pts.push(new Cartesian3(geo.vertices[last], geo.vertices[last + 1], geo.vertices[last + 2]));
  return pts;
}

/** 缓冲里的点与输入逐分量相等：写入 Float32Array = 舍入到最近的 f32（Math.fround）。 */
function expectFloat32Point(actual: Cartesian3, expected: Cartesian3): void {
  expect(actual.x).toBe(Math.fround(expected.x));
  expect(actual.y).toBe(Math.fround(expected.y));
  expect(actual.z).toBe(Math.fround(expected.z));
}

/**
 * 加密后每个子段仍是规范的 quad：顶点 [L0, R0, L1, R1] = [P_s, P_s, P_{s+1},
 * P_{s+1}]（P 由独立书写的 slerp × 线性半径给出）、v ∈ {0, 1, 0, 1}、同一子段
 * 共用一个单位 side、side ⟂ 本段弦向且 ⟂ 起点径向、arc 成对相等且沿 s 严格
 * 增大。顶点属性是 f32（误差 ≤ 6e-8），side 与弧长也按 f32 精度比较。
 */
function expectQuadsAlong(geo: FlowGeometry, a: Cartesian3, b: Cartesian3): void {
  const steps = geo.indices.length / 6;
  let lastArc = -Infinity;
  for (let s = 0; s < steps; s++) {
    const p0 = slerpPoint(a, b, s / steps);
    const p1 = slerpPoint(a, b, (s + 1) / steps);
    const tangent = normalize(Cartesian3.subtract(p1, p0, new Cartesian3()));
    const first = s * 4 * FLOATS;
    const side = new Cartesian3(
      geo.vertices[first + 5],
      geo.vertices[first + 6],
      geo.vertices[first + 7],
    );
    expect(Math.abs(Cartesian3.magnitude(side) - 1)).toBeLessThan(1e-6);
    expect(Cartesian3.dot(side, tangent)).toBeCloseTo(0, 6);
    expect(Cartesian3.dot(side, normalize(p0))).toBeCloseTo(0, 6);

    const centres = [p0, p0, p1, p1];
    for (let c = 0; c < 4; c++) {
      const o = (s * 4 + c) * FLOATS;
      expect(geo.vertices[o]).toBeCloseTo(centres[c].x, 6);
      expect(geo.vertices[o + 1]).toBeCloseTo(centres[c].y, 6);
      expect(geo.vertices[o + 2]).toBeCloseTo(centres[c].z, 6);
      expect(geo.vertices[o + 4]).toBe(c % 2);
      expect(geo.vertices[o + 5]).toBe(side.x);
      expect(geo.vertices[o + 6]).toBe(side.y);
      expect(geo.vertices[o + 7]).toBe(side.z);
    }

    // arc：L0 = R0、L1 = R1；子段起点 = 上一子段终点，终点严格更大
    const arc0 = geo.vertices[first + 3];
    const arc1 = geo.vertices[first + 2 * FLOATS + 3];
    expect(geo.vertices[first + FLOATS + 3]).toBe(arc0);
    expect(geo.vertices[first + 3 * FLOATS + 3]).toBe(arc1);
    if (s > 0) {
      expect(arc0).toBe(lastArc);
    }
    expect(arc1).toBeGreaterThan(arc0);
    lastArc = arc1;
  }
  expect(Math.abs(lastArc - geo.arcLength)).toBeLessThan(1e-6);
}

// ── 地表上的长线 ─────────────────────────────────────────────────────────────

const HUNDRED_KM_CASES: { name: string; make: () => Cartesian3[] }[] = [
  {
    name: '沿平行圈向东（两端同半径）',
    make: () => [START, eastByCentralAngle(THETA_100KM)],
  },
  {
    name: '沿经线向北（两端半径不同）',
    make: () => [START, surfacePointAway(0)],
  },
  { name: '东北 45°', make: () => [START, surfacePointAway(45)] },
];

describe('地表上约 100 公里的两点（真椭球高度 0）沿球面弧加密', () => {
  it('段长上限钉值：5000 米（弦高 0.49 米，见 FlowArrowMath 文件头）', () => {
    expect(EDGE_LIMIT).toBe(5000);
    expect((EDGE_LIMIT * EDGE_LIMIT) / (8 * EARTH)).toBeCloseTo(0.49, 2);
  });

  it.each(HUNDRED_KM_CASES)(
    '$name：子段 ≤ 5001 米、首尾点 = 输入、角度均匀 + 半径线性、arcLength ≈ 大圆弧长',
    ({ make }) => {
      const [a, b] = make();
      // 夹具自检：两端的大地高都是 0；球面弧长 ≈ 100 公里（差 0.5% 以内，椭球 ≠ 球）
      expect(Math.abs(heightOf(a))).toBeLessThan(1e-3);
      expect(Math.abs(heightOf(b))).toBeLessThan(1e-3);
      const arc = greatCircleArcMetres(a, b);
      expect(Math.abs(arc / 100_000 - 1)).toBeLessThan(0.005);
      // 99.92 / 99.59 / 99.84 公里 ÷ 5 公里 = 19.98 / 19.92 / 19.97 → 都是 20 个子段
      const steps = Math.ceil(arc / EDGE_LIMIT);
      expect(steps).toBe(20);

      const input = [a, b];
      const geo = buildFlowArrowGeometry(input)!;
      expect(input).toEqual([a, b]); // 调用方的数组不被改动
      expect(geo.indices.length).toBe(6 * steps);
      expect(geo.vertices.length).toBe(4 * steps * FLOATS);

      const pts = centrelineOf(geo);
      expect(pts).toHaveLength(steps + 1);
      expectFloat32Point(pts[0], a);
      expectFloat32Point(pts[steps], b);

      // 任意相邻折点的三维距离 ≤ 5001 米（多出的 1 米是 f32 顶点坐标的舍入余量）
      let maxEdge = 0;
      for (let k = 0; k < steps; k++) {
        maxEdge = Math.max(maxEdge, Cartesian3.distance(pts[k], pts[k + 1]) * EARTH);
      }
      expect(maxEdge).toBeLessThanOrEqual(EDGE_LIMIT + 1);
      expect(maxEdge).toBeGreaterThan(4000); // 自检：确实切短了（整弦 ≈ 100 公里）

      // 每个折点：径向夹角均匀（k / steps）、半径 = 两端半径的线性插值
      const ra = Cartesian3.magnitude(a);
      const rb = Cartesian3.magnitude(b);
      const total = angleBetween(a, b);
      for (let k = 0; k <= steps; k++) {
        const t = k / steps;
        expect(Math.abs(angleBetween(a, pts[k]) - t * total)).toBeLessThan(1e-6);
        expect(Math.abs(Cartesian3.magnitude(pts[k]) - (ra + (rb - ra) * t))).toBeLessThan(1e-6);
      }

      // 返回的 arcLength = 各子段弦长之和 ≈ 大圆弧长
      expect(Math.abs((geo.arcLength * EARTH) / arc - 1)).toBeLessThan(1e-3);

      // 每个子段仍是规范的 quad
      expectQuadsAlong(geo, a, b);

      // 弦高：整弦的中点低约 196 米（L² / (8R)，L ≈ 100 公里），足以超过深度遮挡的
      // 容差；切成 ≤ 5 公里的子段后每段中点最多低 0.49 米（5000² / (8R)），视距
      // 超过约 1 公里就落在容差以内（5e-4 × 视距 ≥ 0.5 米）。
      expect(sagMetres(a, b)).toBeGreaterThan(190);
      const dense = PolylineGeometry.densifyAlongSurface([a, b], EDGE_LIMIT);
      expect(dense).toHaveLength(steps + 1);
      let maxSag = 0;
      for (let k = 0; k < steps; k++) {
        maxSag = Math.max(maxSag, sagMetres(dense[k], dense[k + 1]));
      }
      expect(maxSag).toBeGreaterThan(0.4);
      expect(maxSag).toBeLessThan(0.5);
      // 加密点仍贴着地表：与真椭球面的大地高偏差不到 2 米（球面 slerp 与椭球之差）
      for (const p of dense) {
        expect(Math.abs(heightOf(p))).toBeLessThan(2);
      }
    },
  );

  it('离地 80–160 米的长线（98 页航线的高度）：加密后各折点半径仍在两端半径之间', () => {
    const a = surfacePoint(114, 30, 80);
    const b = eastByCentralAngle(THETA_100KM, 160);
    const ra = Cartesian3.magnitude(a);
    const rb = Cartesian3.magnitude(b);
    // 两端同壳（|ra − rb| ≈ 12.5e-6 ≪ 0.1 × max）。地面弧长 = 圆心角 × 平均半径 × R：
    // 平均半径 ≈ 0.99919（30°N 的地表模长再加约 120 米高度）→ 99.92 公里 → 20 个子段
    const steps = Math.ceil((THETA_100KM * ((ra + rb) / 2) * EARTH) / EDGE_LIMIT);
    expect(steps).toBe(20);
    const geo = buildFlowArrowGeometry([a, b])!;
    expect(geo.indices.length / 6).toBe(steps);
    const pts = centrelineOf(geo);
    expect(pts).toHaveLength(steps + 1);
    // 顶点是 f32：半径的舍入误差 ≤ 1e-7（约 0.6 米），远小于两端半径之差 12.5e-6
    const tolerance = 1e-6;
    for (const p of pts) {
      const r = Cartesian3.magnitude(p);
      expect(r).toBeGreaterThanOrEqual(Math.min(ra, rb) - tolerance);
      expect(r).toBeLessThanOrEqual(Math.max(ra, rb) + tolerance);
    }
    // 自检：两端半径确实不同（高 80 → 160 米），上面的区间不是退化的
    expect(Math.abs(ra - rb)).toBeGreaterThan(1.2e-5);
    expectFloat32Point(pts[0], a);
    expectFloat32Point(pts[steps], b);
  });

  it('对跖两点（slerp 退化分支）：步数为偶数时中点取垂直方向，全部有限', () => {
    const a = new Cartesian3(1, 0, 0);
    const b = new Cartesian3(-1, 0, 0);
    // 半周长 π·R = 20037.5 公里 → ceil(20037508.3 / 5000) = 4008 步（偶数 → 经过 t = 0.5，
    // 此时 lerp 恰为零向量，退化为「垂直于 a 径向的单位方向 × 半径」= (0, 0, 1)）
    const steps = Math.ceil((Math.PI * EARTH) / EDGE_LIMIT);
    expect(steps).toBe(4008);
    const geo = buildFlowArrowGeometry([a, b])!;
    expect(geo.indices.length).toBe(6 * steps);
    expect(geo.vertices.every((f) => Number.isFinite(f))).toBe(true);
    const middle = centrelineOf(geo)[steps / 2];
    expect(Cartesian3.distance(middle, new Cartesian3(0, 0, 1))).toBeLessThan(1e-6);
  });
});

// ── 箭头数 ───────────────────────────────────────────────────────────────────

describe('箭头数在加密前后一致（相位只依赖标量弧长）', () => {
  it('100 公里线：默认密度 / 显式 gap / 显式 repeatCount 逐项相等', () => {
    const a = START;
    const b = eastByCentralAngle(THETA_100KM);
    const geo = buildFlowArrowGeometry([a, b])!;
    // 加密前的 arcLength 就是输入两点之间的直弦（比弧长短 θ²/24 ≈ 1e-5，约 1 米）
    const chord = Cartesian3.distance(a, b);
    const materials: Partial<FlowArrowPolylineMaterial>[] = [
      { type: 'flow' },
      { type: 'flow', gap: EARTH / 2500 },
      { type: 'flow', repeatCount: 37 },
    ];
    for (const material of materials) {
      const after = arrowCount(material, geo.arcLength);
      expect(after, JSON.stringify(material)).toBe(arrowCount(material, chord));
      if (material.gap === undefined) {
        // repeatCount 语义：箭头数 = 弧长 × gap（gap = repeatCount / 弧长）
        expect(Math.abs(geo.arcLength * effectiveFlowArrowGap(material, geo.arcLength) - after))
          .toBeLessThan(1e-9);
      }
    }
    // 手算的钉值：线长 ≈ 99.92 公里 → 默认密度 round(99917 / 100) = 999 支；
    // 每 2500 米一支 → floor(39.97) = 39 支（离整数边界远，弦长那 1 米差不影响）
    expect(arrowCount({}, geo.arcLength)).toBe(999);
    expect(arrowCount({ gap: EARTH / 2500 }, geo.arcLength)).toBe(39);
  });

  it('1000 公里线：箭头数跟随真实弧长，与加密前只差弦长比弧长短的那一点（约 0.1%）', () => {
    const a = START;
    const b = eastByCentralAngle(1_000_000 / EARTH);
    const geo = buildFlowArrowGeometry([a, b])!;
    // 弧长 ≈ 999.17 公里 → 999.17 / 5 = 199.83 → 200 个子段
    expect(geo.indices.length / 6).toBe(200);
    const chord = Cartesian3.distance(a, b);
    const theta = angleBetween(a, b);
    const shrink = (theta * theta) / 24; // 弦长 / 弧长 ≈ 1 − θ²/24
    const before = arrowCount({}, chord);
    const after = arrowCount({}, geo.arcLength);
    // 手算：998.1 公里 → 9981 支；999.2 公里 → 9992 支；差 11 ≤ 1 + ceil(9981 × 1.02e-3)
    expect(before).toBe(9981);
    expect(after).toBe(9992);
    expect(Math.abs(after - before)).toBeLessThanOrEqual(1 + Math.ceil(before * shrink));
    // 箭头间距仍是 100 米（每支箭头占的弧长）
    expect(Math.abs((geo.arcLength * EARTH) / after - 100)).toBeLessThan(0.1);
  });

  it('98 页 ②（北京→武汉→上海，300 公里高，repeatCount 90）：两段都被加密，箭头数仍是 90', () => {
    const geo = buildFlowArrowGeometry(PAGE98_CITIES)!;
    expect(geo.indices.length / 6).toBeGreaterThan(2); // 约 1100 / 720 公里的两段都被切
    expect(arrowCount({ repeatCount: 90 }, geo.arcLength)).toBe(90);
    expect(arrowCount({ repeatCount: 90 }, legacyGeometry(PAGE98_CITIES)!.arcLength)).toBe(90);
  });
});

// ── 不触发加密的情形：逐位不变 ───────────────────────────────────────────────

const RADIAL_HUB = surfacePoint(110, 30, 10_000);

const UNCHANGED_LINES: { name: string; positions: Cartesian3[] }[] = [
  {
    name: '同壳 4 公里短段（弧长 ≤ 上限）',
    positions: [START, eastByCentralAngle(4000 / EARTH)],
  },
  { name: '98 页 ① 光谷 5 航点', positions: PAGE98_ROUTE },
  { name: '98 页 ③ 动态航线 3 点', positions: PAGE98_DYNAMIC },
  {
    name: '51 页领航点径向短线 p → p×1.00002（同壳、夹角 0）',
    positions: [
      RADIAL_HUB,
      new Cartesian3(RADIAL_HUB.x * 1.00002, RADIAL_HUB.y * 1.00002, RADIAL_HUB.z * 1.00002),
    ],
  },
  { name: '重复点（零长段）', positions: [PAGE98_ROUTE[0], PAGE98_ROUTE[0], PAGE98_ROUTE[1]] },
];

describe('不触发沿地表加密的线：输出与改动前逐位相同', () => {
  it.each(UNCHANGED_LINES)('$name：仍是每段 4 顶点 / 6 索引，顶点 / 索引 / 弧长逐位相同', ({ positions }) => {
    const geo = buildFlowArrowGeometry(positions)!;
    // 旧公式：每段 4 顶点 / 6 索引
    expect(geo.vertices.length).toBe(4 * (positions.length - 1) * FLOATS);
    expect(geo.indices.length).toBe(6 * (positions.length - 1));
    expectBitwiseGeometry(geo, legacyGeometry(positions));
  });

  it('跨壳段（地面 → 40000 公里高空）不加密：4 顶点 / 6 索引，直线段逐位不变', () => {
    const ground = START;
    const top = surfacePoint(114.5, 30.3, 40_000_000);
    const geo = buildFlowArrowGeometry([ground, top])!;
    expect(geo.vertices.length).toBe(4 * FLOATS);
    expect(geo.indices.length).toBe(6);
    expectBitwiseGeometry(geo, legacyGeometry([ground, top]));
    // 混合折线：同壳长段照常加密、跨壳段原样保留 → 20 + 1 个子段
    const mixed = buildFlowArrowGeometry([eastByCentralAngle(THETA_100KM), ground, top])!;
    expect(mixed.indices.length).toBe(6 * 21);
    expect(mixed.vertices.length).toBe(4 * 21 * FLOATS);
  });
});

// ── PolylineGeometry.densifyAlongSurface ─────────────────────────────────────

describe('PolylineGeometry.densifyAlongSurface（公开的沿地表加密规则）', () => {
  const a = START;
  const b = eastByCentralAngle(THETA_100KM);

  it('上限 ≤ 0 / 非有限 / 输入不足 2 点：原样返回输入数组（同一引用），输入不被改动', () => {
    const input = [a, b];
    for (const limit of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(PolylineGeometry.densifyAlongSurface(input, limit)).toBe(input);
    }
    const single = [a];
    expect(PolylineGeometry.densifyAlongSurface(single, EDGE_LIMIT)).toBe(single);
    expect(input).toEqual([a, b]);
  });

  it('100 公里 → 21 个点：首尾是输入对象本身，中间点角度均匀 + 半径线性（双精度）', () => {
    const input = [a, b];
    const dense = PolylineGeometry.densifyAlongSurface(input, EDGE_LIMIT);
    expect(dense).not.toBe(input);
    expect(input).toEqual([a, b]);
    expect(dense).toHaveLength(21);
    expect(dense[0]).toBe(a);
    expect(dense[20]).toBe(b);

    const ra = Cartesian3.magnitude(a);
    const rb = Cartesian3.magnitude(b);
    const total = angleBetween(a, b);
    for (let k = 0; k <= 20; k++) {
      const t = k / 20;
      expect(Math.abs(angleBetween(a, dense[k]) - t * total)).toBeLessThan(1e-9);
      expect(Math.abs(Cartesian3.magnitude(dense[k]) - (ra + (rb - ra) * t))).toBeLessThan(1e-12);
    }
  });

  it('与 fromCartesianPositions({ maxEdgeLength }) 走同一份规则：中心线逐点相同', () => {
    const dense = PolylineGeometry.densifyAlongSurface([a, b], EDGE_LIMIT);
    const buffers = PolylineGeometry.fromCartesianPositions([a, b], {
      screenSpaceWidth: true,
      maxEdgeLength: EDGE_LIMIT,
    });
    // screenSpaceWidth 模式顶点就在中心线上：每个子段 quad 的 [L0, R0, L1, R1]。
    expect(buffers.vertexCount).toBe(4 * (dense.length - 1));
    for (let k = 0; k < dense.length; k++) {
      const vertex = k < dense.length - 1 ? k * 4 : (dense.length - 2) * 4 + 2;
      const o = vertex * STRIDE;
      expect(buffers.vertices[o]).toBe(Math.fround(dense[k].x));
      expect(buffers.vertices[o + 1]).toBe(Math.fround(dense[k].y));
      expect(buffers.vertices[o + 2]).toBe(Math.fround(dense[k].z));
    }
  });

  it('步数安全阀：单段最多 4096 步（远离地球的坐标不会切出上亿个点）', () => {
    const dense = PolylineGeometry.densifyAlongSurface(
      [new Cartesian3(100, 0, 0), new Cartesian3(0, 100, 0)],
      EDGE_LIMIT,
    );
    expect(dense).toHaveLength(4096 + 1);
  });
});

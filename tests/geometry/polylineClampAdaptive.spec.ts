/**
 * polylineClampAdaptive.spec.ts – 贴地折线按地形起伏自适应加密（2026-11-28）。
 *
 * 缺陷：`heightReference: 'clampToGround'` 的折线是「在固定间距的采样点上量地形
 * 高度、把点贴到地表、点与点之间连直线」。每段固定切 N 份（≥ 32 份、每份 ≤ 5 公里）
 * 不管地形起伏：两个点之间隔着一道山脊时，直线从山体内部穿过去，山脊把线埋掉——
 * 22 公里正俯视下，山地里的贴地线是一道明显的虚线（CesiumJS 的 clampToGround 是逐
 * 像素贴在地表上的，线永远连续）。
 *
 * 修复：均匀细分之后做递归细分（`PolylineGeometry._refineClampedMidpoints`）：对相邻
 * 贴地点 a、b（高程 ha、hb 已随点记下，不重复采样）在段上 t = 0.25 / 0.5 / 0.75 三处
 * （四分点 / 中点 / 四分之三点）各取球面 slerp 点贴地采样；若任一处的地形高程与两端
 * 高程的线性插值 (1−t)·ha + t·hb 之差 > CLAMP_DEVIATION_METRES（第三轮起 0.5 米）且段的
 * 地面长度 > CLAMP_MIN_SEGMENT_METRES（第三轮起 25 米）且递归深度 < CLAMP_MAX_DEPTH（10），
 * 就在中点插入并递归（四分点成为子段的中点探针，不重复采样）。只测中点时四分点处可以
 * 比中点大（上一版 cos² 用例整段最大弦高实测 1.72 米、真机有线比渲染面低 0.7 米的点）。
 * 每条折线最多 CLAMP_MAX_SAMPLES（16384）次采样器调用（含均匀细分），用完即停、保留较粗
 * 的结果。非贴地模式行为逐位不变。
 *
 * 本 spec 钉住：
 *   (a) 一道山脊（三角剖面、cos² 剖面、四分点尖峰三种）：点数比均匀细分多、在预算内；
 *       每一段三处探针的偏差（独立复算：f32 顶点经度 → 探针经度 → 采样器）≤ 阈值；
 *       沿线密集采样的最大弦高 ≤ 2 × 阈值（f32 顶点坐标舍入 ≤ 0.4 米另加余量）；
 *   (b) 平地 / 线性斜坡采样器：点数 = 均匀细分的点数（份数规则独立书写），一个点不加；
 *   (c) 白噪声采样器：点数 ≤ CLAMP_MAX_SAMPLES，采样器调用次数 ≤ CLAMP_MAX_SAMPLES
 *       （预算 = 采样器调用总数）；多段折线共用一个预算；
 *   (d) 非贴地模式（不写 / 'none' / 贴地但没有采样器）：采样器不被调用，输出与不传
 *       采样器时逐位相同；
 *   (e) 选项：clampDeviationMetres: Infinity = 关闭；更小的阈值 → 更多点；
 *       clampMinSegmentMetres 更大 → 更少点；NaN / Infinity 阈值下与平地一样不加点。
 *   (f) 墙钟时间上限 clampTimeBudgetMs（第四轮起，缺省 80 毫秒，与采样预算并行）：0 → 不
 *       细分（点数 / 采样次数 = 均匀细分的 33）；1 毫秒 → 点数介于不细分与不限时之间；
 *       平地不传（缺省）与关闭逐位相同。其余钉点数 / 采样次数的用例都显式关闭时间上限。
 *
 * 夹具约定：线放在赤道上（参数纬度 = 0），贴地点 = (1 + h / R)·(cos lon, sin lon, 0)，
 * 高程与经度都能从坐标闭式反推（h = (|p| − 1)·R、lon = atan2(y, x)）；采样器只依赖
 * 经度，球面中点恰是经度中点。纯几何路径，node 直接跑，不触 WebGPU。
 */
import { describe, expect, it, vi } from 'vitest';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Measure } from '../../src/analysis/Measure';
import { PolylineGeometry } from '../../src/geometry/PolylineGeometry';
import type { PolylineGeometryOptions } from '../../src/geometry/PolylineGeometry';
import { GeometryPipeline } from '../../src/geometry/GeometryPipeline';
import type { InterleavedGeometryBuffers } from '../../src/geometry/GeometryPipeline';
import {
  CLAMP_DEVIATION_METRES,
  CLAMP_MAX_DEPTH,
  CLAMP_MAX_SAMPLES,
  CLAMP_MIN_SEGMENT_METRES,
  CLAMP_TIME_BUDGET_MS,
} from '../../src/math/GeodeticHeight';

const EARTH = Measure.EARTH_SCALE;             // 1 归一化单位 = 6378137 米
const STRIDE = GeometryPipeline.VERTEX_STRIDE; // p3 n3 uv2 = 8 float
/** 探针偏差阈值（米）——写死数字，不从实现常量抄；第三轮起 0.5（独立检查：1.0 时 P4 有一点比渲染面低 0.7 米）。 */
const DEVIATION = 0.5;
/** 不再细分的最小段地面长度（米）；第三轮起 25（陡坡上 35–60 米短段的弦中点偏差仍有 1–5 米）。 */
const MIN_SEGMENT = 25;
/** 每条折线的采样预算（次，含均匀细分）。 */
const MAX_SAMPLES = 16_384;
/** 递归深度上限。 */
const MAX_DEPTH = 10;
/** 细分的墙钟时间上限缺省值（毫秒），第四轮起。 */
const TIME_BUDGET_MS = 80;
/** 均匀细分的份数规则里用到的两个数：每份 ≤ 5 公里、每份 ≤ 2°、每段 ≥ 32 份。 */
const GROUND_LIMIT = 5_000;
const STEP_DEG = 2;
const MIN_STEPS = 32;

// ── 夹具 ─────────────────────────────────────────────────────────────────────

/** 赤道上的单位方向点（输入；贴地后抬到 1 + h / R）。 */
function onEquator(lonDeg: number): Cartesian3 {
  const lon = (lonDeg * Math.PI) / 180;
  return new Cartesian3(Math.cos(lon), Math.sin(lon), 0);
}

/**
 * 一道山脊：三角剖面 h = A·max(0, 1 − |lon − lon0| / w)。lon0 取在均匀细分第 16 份
 * 的正中（0.3 + 16.5 × 0.0125），峰顶正好落在一段的中间——不切就从峰腰穿过去。
 */
const RIDGE_LON0 = 0.50625;
const ridge = (lon: number): number =>
  1000 * Math.max(0, 1 - Math.abs(lon - RIDGE_LON0) / 0.05);

/**
 * cos² 剖面的山脊 h = A·cos²(πu / 2)（|u| < 1，u = (lon − lon0) / w）：山脚处坡度为 0
 * （C¹ 光滑），峰顶曲率最大；均匀子段（0.0125°）在峰顶附近的中点偏差约 31 米，
 * 要切到约 175 米（31 → 7.7 → 1.9 → 0.48）才降到 0.5 米以下——多层细分的夹具。
 */
const bump = (lon: number): number => {
  const u = (lon - RIDGE_LON0) / 0.05;
  return Math.abs(u) >= 1 ? 0 : 800 * Math.cos((Math.PI * u) / 2) ** 2;
};

/**
 * 四分点上的尖峰：h = A·max(0, 1 − |lon − SPIKE_LON| / w)，SPIKE_LON 取第 15 份子段
 * [0.4875, 0.5] 的四分点 0.490625，半宽 0.002° → 支撑区 [0.488625, 0.492625]：该段的
 * 两端（0.4875 / 0.5）与中点（0.49375）高程都是 0，中点探针偏差 = 0——只有四分点探针
 * 看得见它。只测中点的旧判据在这条线上一分不加。
 */
const SPIKE_LON = 0.490625;
const spike = (lon: number): number =>
  80 * Math.max(0, 1 - Math.abs(lon - SPIKE_LON) / 0.002);

/** 可复现的位置哈希白噪声（0 ~ amplitude 米）：相邻采样点的取值互不相关。 */
function noiseSampler(amplitude: number): (lon: number, lat: number) => number {
  return (lon, lat) => {
    const s = Math.sin(lon * 12.9898 + lat * 78.233) * 43758.5453;
    return amplitude * (s - Math.floor(s));
  };
}

/** 44.5 公里的线（赤道上 0.3° → 0.7°），均匀细分 32 份（见 uniformSteps）。 */
const LINE = [onEquator(0.3), onEquator(0.7)];

// ── 独立口径的几何量 ─────────────────────────────────────────────────────────

/** 两个方向之间的夹角（弧度）。 */
function angleBetween(a: Cartesian3, b: Cartesian3): number {
  const dot = Cartesian3.dot(
    Cartesian3.normalize(a, new Cartesian3()),
    Cartesian3.normalize(b, new Cartesian3()),
  );
  return Math.acos(dot < -1 ? -1 : dot > 1 ? 1 : dot);
}

/** 一段的地面长度（米）= 两端径向夹角 × 两端平均模长 × 地球半径（实现用的同一定义）。 */
function groundMetres(a: Cartesian3, b: Cartesian3): number {
  return angleBetween(a, b) * ((Cartesian3.magnitude(a) + Cartesian3.magnitude(b)) / 2) * EARTH;
}

/**
 * 均匀细分的份数规则（独立书写）：
 * min(4096, max(ceil(夹角 / 2°), 32, ceil(地面弧长 / 5000)))。
 */
function uniformSteps(a: Cartesian3, b: Cartesian3): number {
  const byAngle = Math.ceil(((angleBetween(a, b) * 180) / Math.PI) / STEP_DEG);
  const byArc = Math.ceil(groundMetres(a, b) / GROUND_LIMIT);
  return Math.min(4096, Math.max(byAngle, MIN_STEPS, byArc));
}

/** 点的经度（度）：赤道上的点 atan2(y, x) 就是经度。 */
function lonOf(p: Cartesian3): number {
  return (Math.atan2(p.y, p.x) * 180) / Math.PI;
}

/** 赤道上的点相对椭球面的高度（米）：参数纬度 0 处椭球面半径为 1，h = (|p| − 1)·R。 */
function heightOnEquator(p: Cartesian3): number {
  return (Math.hypot(p.x, p.y) - 1) * EARTH;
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

/** 贴地折线的自适应选项子集（`clampedLine` 的第三参）。 */
type ClampExtras = Pick<
  PolylineGeometryOptions,
  'clampDeviationMetres' | 'clampMinSegmentMetres' | 'clampTimeBudgetMs'
>;

/**
 * 关闭墙钟时间上限：钉点数 / 采样次数的用例都显式传它，结果不随时钟波动
 * （缺省是 80 毫秒，见 CLAMP_TIME_BUDGET_MS；时间闸本身的用例在 (f)）。
 */
const TIME_OFF: ClampExtras = { clampTimeBudgetMs: Number.POSITIVE_INFINITY };

/** 贴地折线的中心线（screenSpaceWidth 模式，与 EntityVisualizer 的用法一致）；缺省关闭时间上限。 */
function clampedLine(
  positions: Cartesian3[],
  sample: (lon: number, lat: number) => number,
  extra: ClampExtras = TIME_OFF,
): Cartesian3[] {
  return centreline(PolylineGeometry.fromCartesianPositions(positions, {
    heightReference: 'clampToGround',
    sampleHeight: sample,
    screenSpaceWidth: true,
    ...extra,
  }));
}

/** 三处探针的参数：四分点、中点、四分之三点（第三轮起的细分判据）。 */
const PROBE_T = [0.25, 0.5, 0.75] as const;

/**
 * 每一段三处探针的偏差（独立复算，与实现同一判据）：探针处地形高程 vs 两端 f32 顶点处
 * 地形高程的线性插值 (1−t)·h_a + t·h_b。赤道上的球面 slerp 探针恰是经度的线性插值，
 * 直接按经度算。只对「实现一定检查过」的段断言——地面长度 > MIN_SEGMENT + 1 米（1 米是
 * f32 顶点坐标的舍入余量；更短的段按规则不再细分，偏差可以超阈值）。
 *
 * 容差 0.3 米：f32 顶点坐标的舍入（约 6e-8）折成方向误差约 5e-6°，乘以剖面最大坡度
 * （约 25000 米/度）≈ 0.12 米，三处各取一次再留余量。
 */
function expectProbesWithinDeviation(
  pts: Cartesian3[],
  terrain: (lon: number) => number,
): void {
  for (let k = 0; k + 1 < pts.length; k++) {
    const a = pts[k];
    const b = pts[k + 1];
    if (!(groundMetres(a, b) > MIN_SEGMENT + 1)) continue;
    const lonA = lonOf(a);
    const lonB = lonOf(b);
    const hA = terrain(lonA);
    const hB = terrain(lonB);
    for (const t of PROBE_T) {
      const deviation = Math.abs(terrain(lonA + (lonB - lonA) * t) - ((1 - t) * hA + t * hB));
      expect(
        deviation,
        `段 ${k}（${groundMetres(a, b).toFixed(1)} 米）t = ${t} 处的探针偏差`,
      ).toBeLessThanOrEqual(DEVIATION + 0.3);
    }
  }
}

/**
 * 沿线密集采样的最大弦高（米）：每段取 99 个内部点，弦上该点的径向高 vs 地形。
 * 弦高 ≤ 2 × 中点偏差对本夹具成立（对称凸剖面的最大误差在中点；三角剖面细分后
 * 峰顶落在顶点上），f32 顶点坐标的舍入（≤ 0.4 米）另算。
 */
function maxChordHeight(pts: Cartesian3[], terrain: (lon: number) => number): number {
  let worst = 0;
  for (let k = 0; k + 1 < pts.length; k++) {
    const a = pts[k];
    const b = pts[k + 1];
    for (let i = 1; i < 100; i++) {
      const t = i / 100;
      const c = new Cartesian3(
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
      );
      worst = Math.max(worst, Math.abs(heightOnEquator(c) - terrain(lonOf(c))));
    }
  }
  return worst;
}

/** 每个点都贴在采样高程上（f32 顶点：高度容差 1 米）、全部有限、经度单调（没有折返）。 */
function expectClampedAndMonotonic(pts: Cartesian3[], terrain: (lon: number) => number): void {
  for (let k = 0; k < pts.length; k++) {
    const p = pts[k];
    expect(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z), `点 ${k} 有限`).toBe(true);
    expect(Math.abs(p.z), `点 ${k} 在赤道上`).toBeLessThan(1e-7);
    expect(Math.abs(heightOnEquator(p) - terrain(lonOf(p))), `点 ${k} 的高度`).toBeLessThan(1);
    if (k > 0) expect(lonOf(p), `点 ${k} 的经度递增`).toBeGreaterThan(lonOf(pts[k - 1]));
  }
}

// ── 常量口径 ─────────────────────────────────────────────────────────────────

describe('常量：缺省值与任务书口径一致', () => {
  it('阈值 0.5 米 / 最小段 25 米 / 深度 10 / 预算 16384 / 时间上限 80 毫秒', () => {
    expect(CLAMP_DEVIATION_METRES).toBe(DEVIATION);
    expect(CLAMP_MIN_SEGMENT_METRES).toBe(MIN_SEGMENT);
    expect(CLAMP_MAX_DEPTH).toBe(MAX_DEPTH);
    expect(CLAMP_MAX_SAMPLES).toBe(MAX_SAMPLES);
    expect(CLAMP_TIME_BUDGET_MS).toBe(TIME_BUDGET_MS);
  });
});

// ── (a) 一道山脊 ─────────────────────────────────────────────────────────────

describe('(a) 一道山脊：均匀细分之后再按三处探针的偏差自适应细分', () => {
  it('夹具自检：均匀细分 32 份 → 33 个点，每份约 1.39 公里；不切的话峰顶那一弦的中点偏差 125 米', () => {
    expect(uniformSteps(LINE[0], LINE[1])).toBe(32);
    const spacing = 0.4 / 32;
    const left = RIDGE_LON0 - spacing / 2;
    const right = RIDGE_LON0 + spacing / 2;
    expect(ridge(RIDGE_LON0) - (ridge(left) + ridge(right)) / 2).toBeCloseTo(125, 6);
  });

  it('三角剖面：峰顶与两处山脚成为顶点，每段（> 25 米）三处探针偏差 ≤ 0.5 米，沿线最大弦高 ≤ 1 米 + f32 余量', () => {
    const pts = clampedLine(LINE, ridge);
    expect(pts.length).toBeGreaterThan(33);
    expect(pts.length).toBeLessThanOrEqual(MAX_SAMPLES);
    expectClampedAndMonotonic(pts, ridge);
    // 峰顶落在顶点上：有一个点离 lon0 不到 1e-5°（f32 顶点坐标的舍入折成经度约 5e-6°）。
    expect(Math.min(...pts.map((p) => Math.abs(lonOf(p) - RIDGE_LON0)))).toBeLessThan(1e-5);
    expectProbesWithinDeviation(pts, ridge);
    expect(maxChordHeight(pts, ridge)).toBeLessThanOrEqual(2 * DEVIATION + 0.5);
  });

  it('cos² 剖面：多层细分——点数多于三角剖面，每段（> 25 米）三处探针偏差 ≤ 0.5 米，沿线最大弦高 ≤ 1 米 + f32 余量', () => {
    const pts = clampedLine(LINE, bump);
    expect(pts.length).toBeGreaterThan(33);
    expect(pts.length).toBeLessThanOrEqual(MAX_SAMPLES);
    expect(pts.length).toBeGreaterThan(clampedLine(LINE, ridge).length);
    expectClampedAndMonotonic(pts, bump);
    expectProbesWithinDeviation(pts, bump);
    // 整段弦的最大偏差（不只探针处）：只测中点时四分点可以比中点大——上一版实测 1.72 米
    // 就是这么漏的；三处探针都压到 0.5 米以内，平滑剖面的最大偏差落在阈值附近。
    expect(maxChordHeight(pts, bump)).toBeLessThanOrEqual(2 * DEVIATION + 0.5);
    // 自检：不切的话峰顶附近那一弦的中点偏差远超阈值（否则本用例没有判别力）。
    const spacing = 0.4 / 32;
    const nearPeak = bump(RIDGE_LON0 + spacing / 2);
    expect(bump(RIDGE_LON0) - (nearPeak + nearPeak) / 2).toBeGreaterThan(20);
  });

  it('四分点探针：尖峰恰好落在某份子段的四分点上，两端与中点高程都是 0（只测中点看不见）→ 仍细分，峰顶成为顶点', () => {
    const pts = clampedLine(LINE, spike);
    // 只测中点的旧判据在这里一个点都不加（33 个点）；三处探针的判据必须细分。
    expect(pts.length).toBeGreaterThan(33);
    expect(pts.length).toBeLessThanOrEqual(MAX_SAMPLES);
    expectClampedAndMonotonic(pts, spike);
    // 峰顶（四分点）成为顶点：二分后它正是子段 [0.4875, 0.49375] 继承来的中点探针，
    // 子段因它超阈再二分，峰顶就成了顶点。
    expect(Math.min(...pts.map((p) => Math.abs(lonOf(p) - SPIKE_LON)))).toBeLessThan(1e-5);
    expectProbesWithinDeviation(pts, spike);
  });

  it('原始输入顶点保留：首尾点仍是输入的两个点（贴地后），输入数组不被修改', () => {
    const input = [onEquator(0.3), onEquator(0.7)];
    const snapshot = input.map((p) => p.clone());
    const pts = clampedLine(input, bump);
    expect(Math.abs(lonOf(pts[0]) - 0.3)).toBeLessThan(1e-5);
    expect(Math.abs(lonOf(pts[pts.length - 1]) - 0.7)).toBeLessThan(1e-5);
    expect(input[0].x).toBe(snapshot[0].x);
    expect(input[1].y).toBe(snapshot[1].y);
  });
});

// ── (b) 平地 / 线性斜坡 ──────────────────────────────────────────────────────

describe('(b) 平地 / 线性斜坡采样器：点数 = 均匀细分的点数，一个点不加', () => {
  /**
   * 约 1248 公里的线（赤道上 ±5.6°）：弧长 1248 公里 / 5 = 249.6 → 按弧长 250 份
   * （且 ≥ 32、≥ ceil(11.2° / 2°) = 6）。特意取 11.2° 而不是 11.23°（1250 公里）：
   * 后者的弧长 / 5 = 250.05，恰好跨过整数边界会切成 251 份。
   */
  const LONG = [onEquator(-5.6), onEquator(5.6)];

  it.each([
    { name: '平地（常量 1500）', positions: LINE, sampler: (): number => 1500, steps: 32 },
    { name: '线性斜坡（沿经度）', positions: LINE, sampler: (lon: number): number => 1000 + 10 * lon, steps: 32 },
    { name: '平地 1248 公里', positions: LONG, sampler: (): number => 0, steps: 250 },
    { name: '线性斜坡 1248 公里', positions: LONG, sampler: (lon: number): number => 1000 + 10 * lon, steps: 250 },
  ])('$name：点数 = 份数 + 1', ({ positions, sampler, steps }) => {
    expect(uniformSteps(positions[0], positions[1])).toBe(steps);
    const pts = clampedLine(positions, sampler);
    expect(pts).toHaveLength(steps + 1);
    expectClampedAndMonotonic(pts, sampler);
  });

  it('平地：相邻贴地点 ≤ 5 公里，中间点高度 = 常量', () => {
    const pts = clampedLine(LINE, () => 1500);
    for (let k = 0; k + 1 < pts.length; k++) {
      expect(groundMetres(pts[k], pts[k + 1])).toBeLessThanOrEqual(GROUND_LIMIT);
    }
    // f32 顶点坐标的舍入折成高度约 0.4 米：容差 5 米（toBeCloseTo 精度 −1）
    for (const p of pts) expect(heightOnEquator(p)).toBeCloseTo(1500, -1);
  });
});

// ── (c) 预算 ─────────────────────────────────────────────────────────────────

describe('(c) 预算：极端采样器下点数与采样器调用都不超过 CLAMP_MAX_SAMPLES', () => {
  /** 约 1248 公里的线（见 (b)）：均匀 250 份、每份约 5 公里。 */
  const LONG = [onEquator(-5.6), onEquator(5.6)];

  // 白噪声下三处探针的判据与单中点判据的采样数相同：实现的采样顺序是「中点优先」——中点
  // 偏差（噪声下几乎总 > 0.5 米）已超阈就直接二分、不再采四分点，子段各采自己的中点；
  // 只有中点恰好没超阈（噪声下约千分之一）时才多采两个四分点。

  it('白噪声 + 1248 公里：每份 5 公里切到 25 米要 8 层（255 个二分点 / 份），250 份远超预算 → 预算用完即停', () => {
    // 不设预算时点数 = 251 + 250 × 255 ≈ 6.4 万；预算 16384 次采样（含均匀细分 251 次）。
    const sampler = vi.fn(noiseSampler(1000));
    const pts = clampedLine(LONG, sampler);
    expect(pts.length).toBeGreaterThan(0.9 * MAX_SAMPLES); // 自检：预算确实被打满
    expect(pts.length).toBeLessThanOrEqual(MAX_SAMPLES);
    expect(sampler.mock.calls.length).toBeLessThanOrEqual(MAX_SAMPLES);
    for (const p of pts) {
      expect(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)).toBe(true);
    }
  });

  it('多段折线共用一个预算：两段各 1248 公里，总点数仍 ≤ 16384', () => {
    const sampler = vi.fn(noiseSampler(1000));
    const two = [onEquator(-5.6), onEquator(5.6), onEquator(16.8)];
    const pts = clampedLine(two, sampler);
    expect(pts.length).toBeGreaterThan(2 * 250 + 1);
    expect(pts.length).toBeLessThanOrEqual(MAX_SAMPLES);
    expect(sampler.mock.calls.length).toBeLessThanOrEqual(MAX_SAMPLES);
  });

  it('短线（44.5 公里）在白噪声下由最小段长兜底：每份 1.39 公里切到 25 米以内约 64 段，点数远在预算之内', () => {
    // 1390 → 695 → 347 → 174 → 87 → 43 → 21.5 米：6 层、每份 63 个二分点（中点优先，采样数同）。
    const pts = clampedLine(LINE, noiseSampler(1000));
    expect(pts.length).toBeGreaterThan(33);
    expect(pts.length).toBeLessThanOrEqual(33 + 32 * 63);
    expect(pts.length).toBeLessThan(0.25 * MAX_SAMPLES);
  });
});

// ── (d) 非贴地模式 ───────────────────────────────────────────────────────────

describe('(d) 非贴地模式：采样器不被调用，输出与不传采样器时逐位相同', () => {
  const plain = PolylineGeometry.fromCartesianPositions(LINE, { screenSpaceWidth: true });

  it.each([
    { name: '不写 heightReference', heightReference: undefined },
    { name: "显式 'none'", heightReference: 'none' as const },
    { name: "写了 'clampToGround' 但没有采样器", heightReference: 'clampToGround' as const },
  ])('$name', ({ heightReference }) => {
    const sampler = vi.fn(() => 0);
    const options: PolylineGeometryOptions = {
      screenSpaceWidth: true,
      ...(heightReference !== undefined ? { heightReference } : {}),
      // 'clampToGround' 那一例刻意不给采样器（没有采样器 = 按 'none' 处理）。
      ...(heightReference === 'clampToGround' ? {} : { sampleHeight: sampler, clampDeviationMetres: 0.5 }),
    };
    const buffers = PolylineGeometry.fromCartesianPositions(LINE, options);
    expect(buffers.vertexCount).toBe(plain.vertexCount);
    expect(buffers.indexCount).toBe(plain.indexCount);
    expect(Array.from(buffers.vertices)).toEqual(Array.from(plain.vertices));
    expect(Array.from(buffers.indices)).toEqual(Array.from(plain.indices));
    expect(sampler).not.toHaveBeenCalled();
  });
});

// ── (e) 选项 ─────────────────────────────────────────────────────────────────

describe('(e) 选项 clampDeviationMetres / clampMinSegmentMetres', () => {
  it('clampDeviationMetres: Infinity / NaN = 关闭自适应细分（与平地一样 33 个点），采样器仍被用于贴地', () => {
    for (const value of [Number.POSITIVE_INFINITY, Number.NaN]) {
      const sampler = vi.fn(bump);
      const pts = clampedLine(LINE, sampler, { clampDeviationMetres: value });
      expect(pts, String(value)).toHaveLength(33);
      expectClampedAndMonotonic(pts, bump);
      expect(sampler.mock.calls.length).toBeGreaterThanOrEqual(33);
    }
  });

  it('阈值更小 → 点更多；阈值更大 → 点更少（但仍多于不切）', () => {
    const byDefault = clampedLine(LINE, bump).length;
    const tighter = clampedLine(LINE, bump, { clampDeviationMetres: 0.25 }).length;
    const looser = clampedLine(LINE, bump, { clampDeviationMetres: 4 }).length;
    expect(tighter).toBeGreaterThan(byDefault);
    expect(looser).toBeLessThan(byDefault);
    expect(looser).toBeGreaterThan(33);
  });

  it('clampMinSegmentMetres：更大 → 更少点（均匀子段 1.39 公里 > 700 米只切一刀）；2000 米 → 不切', () => {
    const byDefault = clampedLine(LINE, bump).length;
    const by700 = clampedLine(LINE, bump, { clampMinSegmentMetres: 700 }).length;
    const by2000 = clampedLine(LINE, bump, { clampMinSegmentMetres: 2000 }).length;
    expect(by700).toBeLessThan(byDefault);
    expect(by700).toBeGreaterThan(33);
    expect(by2000).toBe(33);
  });

  it('显式传缺省值与不传逐位相同（时间上限两边都关掉，只比偏差 / 最小段选项）', () => {
    const defaults = PolylineGeometry.fromCartesianPositions(LINE, {
      heightReference: 'clampToGround', sampleHeight: bump, screenSpaceWidth: true,
      clampTimeBudgetMs: Number.POSITIVE_INFINITY,
    });
    const explicit = PolylineGeometry.fromCartesianPositions(LINE, {
      heightReference: 'clampToGround', sampleHeight: bump, screenSpaceWidth: true,
      clampDeviationMetres: DEVIATION, clampMinSegmentMetres: MIN_SEGMENT,
      clampTimeBudgetMs: Number.POSITIVE_INFINITY,
    });
    expect(Array.from(explicit.vertices)).toEqual(Array.from(defaults.vertices));
    expect(Array.from(explicit.indices)).toEqual(Array.from(defaults.indices));
  });
});

// ── (f) 墙钟时间上限 ─────────────────────────────────────────────────────────

describe('(f) 墙钟时间上限 clampTimeBudgetMs：与采样预算并行，谁先到谁停', () => {
  const build = (extra: ClampExtras, sampler = bump): { pts: Cartesian3[]; calls: number } => {
    const counted = vi.fn(sampler);
    const pts = clampedLine(LINE, counted, extra);
    return { pts, calls: counted.mock.calls.length };
  };

  it('0 → 不做自适应细分：点数 = 均匀细分的 33，采样次数 = 均匀细分的 33（> 0 且 ≤ 16384）', () => {
    const { pts, calls } = build({ clampTimeBudgetMs: 0 });
    expect(pts).toHaveLength(uniformSteps(LINE[0], LINE[1]) + 1);
    expect(calls).toBeGreaterThan(0);
    expect(calls).toBeLessThanOrEqual(MAX_SAMPLES);
    expect(calls).toBe(uniformSteps(LINE[0], LINE[1]) + 1); // 自适应部分一次都没采
  });

  it('1 毫秒 → 点数介于「不细分」与「不限时」之间；采样次数 ≤ 16384', () => {
    const unlimited = build({ clampTimeBudgetMs: Number.POSITIVE_INFINITY }).pts.length;
    const { pts, calls } = build({ clampTimeBudgetMs: 1 });
    expect(unlimited).toBeGreaterThan(33);
    expect(pts.length).toBeGreaterThanOrEqual(33);
    expect(pts.length).toBeLessThanOrEqual(unlimited);
    expect(calls).toBeLessThanOrEqual(MAX_SAMPLES);
  });

  it('平地：不传时间上限（缺省 80 毫秒）与关闭时间上限输出逐位相同，仍是 33 个点', () => {
    const flat = (): number => 1500;
    const byDefault = PolylineGeometry.fromCartesianPositions(LINE, {
      heightReference: 'clampToGround', sampleHeight: flat, screenSpaceWidth: true,
    });
    const timedOff = PolylineGeometry.fromCartesianPositions(LINE, {
      heightReference: 'clampToGround', sampleHeight: flat, screenSpaceWidth: true,
      clampTimeBudgetMs: Number.POSITIVE_INFINITY,
    });
    expect(Array.from(byDefault.vertices)).toEqual(Array.from(timedOff.vertices));
    expect(Array.from(byDefault.indices)).toEqual(Array.from(timedOff.indices));
    expect(centreline(byDefault)).toHaveLength(33);
  });
});

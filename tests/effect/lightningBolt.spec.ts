import { describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  BOLT_AUTO_STEP_MAX_DT,
  BOLT_BRANCH_TIP_FADE,
  BOLT_DEFAULT_BOTTOM_M,
  BOLT_MAX_DISTANCE_M,
  BOLT_MAX_DURATION_SEC,
  BOLT_MIN_DISTANCE_M,
  BOLT_MIN_DURATION_SEC,
  BOLT_MIN_HEIGHT_M,
  BOLT_PLACEMENT_SEED_SALT,
  BOLT_RETURN_GAP_MAX_SEC,
  BOLT_RETURN_GAP_MIN_SEC,
  BOLT_STROKE_TAIL_K,
  BOLT_WIDTH_SCALE_BY_LEVEL,
  LightningBolt,
  boltStrokeEnvelope,
  buildLightningBoltInstances,
  buildStrokeSchedule,
  createLightningRng,
  generateLightningBolt,
  lightningBoltFlashLevel,
  lightningPolylineLength,
  placeLightningStrike,
  type BoltSchedule,
  type LightningBoltGeometry,
  type LightningStrikeEvent,
} from '../../src/effect/LightningBolt';
import {
  LIGHTNING_BOLT_CLIP_EPS_W,
  LIGHTNING_BOLT_CORE_COLOR,
  LIGHTNING_BOLT_CORE_FALLOFF,
  LIGHTNING_BOLT_CORE_GAIN,
  LIGHTNING_BOLT_CORE_HALF_PX,
  LIGHTNING_BOLT_EARTH_SCALE_M,
  LIGHTNING_BOLT_GLOW_COLOR,
  LIGHTNING_BOLT_GLOW_FALLOFF,
  LIGHTNING_BOLT_GLOW_GAIN,
  LIGHTNING_BOLT_GLOW_HALF_PX,
  LIGHTNING_BOLT_INSTANCE_BYTES,
  LIGHTNING_BOLT_INSTANCE_FLOATS,
  LIGHTNING_BOLT_MAX_INSTANCES,
  LIGHTNING_BOLT_SHADER,
  LIGHTNING_BOLT_UBO_BYTES,
  LIGHTNING_BOLT_UBO_FLOATS,
} from '../../src/shaders/LightningBoltShader';
import { enuBasisFromNormalizedEcef } from '../../src/effect/WeatherMath';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';
import type { Context } from '../../src/renderer/Context';

// node 环境无 WebGPU 全局枚举 —— bowSpray.spec / breakSpray.spec 同款补桩（prepare 读 GPUBufferUsage / GPUShaderStage）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128 };
g.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

/**
 * LightningBolt（W6 闪电本体 · 波 D 轨 B）纯 CPU / 源码守卫（记录型桩 device，不建 GPU）：
 *  1. 几何生成：确定性、无 NaN、端点不漂移、长度随等级单调、分支范围 / 附着点 / 长度比例；
 *  2. 多闪时间表：回击次数 2–4、间隔 60–120 ms、强度递减、总时长 0.25–0.6 s、包络 / flashLevel 归零；
 *  3. 落点：视锥前方 1.5–6 km、地形高程、顶端 ≤ 云底、onStrike 同步一次带距离、rng 可注入且不共享；
 *  4. IPass 协议：惰性 prepare、flashLevel ≤ 0.001 零编码早退、只读深度附件恰为 { view, depthReadOnly }、
 *     setTargetFormat 幂等重建、show=false、destroy 幂等空操作、WGSL / 源码守卫。
 * 六属性：状态（几何 / 时间表 / 强度 / rng）；转移（strike → step / autoStep → 衰减失活；格式 / resize / destroy）；
 * 前置条件（相机 / 地形 / 参数净化，非法不抛错）；后置条件（flashLevel / lastStrikeOriginEcef / 事件载荷 / 描述符形状）；
 * 不变量（同 seed 逐位相同、端点固定、弧长单调、实例 ≤ 上限、权重归一）；活性（每次 strike 至多 0.6 s 后归零并停止编码）。
 */

const SRC = join(__dirname, '../..');
const boltSrc = readFileSync(join(SRC, 'src/effect/LightningBolt.ts'), 'utf8');
const shaderSrc = readFileSync(join(SRC, 'src/shaders/LightningBoltShader.ts'), 'utf8');

const CAM_LON = 117.66;
const CAM_LAT = 27.7;
const CAM_ALT_M = 4000;

function makeCamera(headingRad = 0.1, pitch = -0.05, altM = CAM_ALT_M): Camera {
  const cam = new Camera();
  cam.setView({
    destination: Cartesian3.fromDegrees(CAM_LON, CAM_LAT, altM),
    orientation: { heading: headingRad, pitch, roll: 0 },
  });
  cam.setNearOverrideM(8);
  return cam;
}

/** 沿折线弧长比例 t 处的点（f64 独立实现，与产品代码的 polylineAt 分开写）。 */
function arcPoint(points: Float32Array, t: number): [number, number, number] {
  const total = lightningPolylineLength(points);
  let target = Math.min(1, Math.max(0, t)) * total;
  for (let i = 0; i + 1 < points.length / 3; i++) {
    const o = i * 3;
    const dx = points[o + 3] - points[o], dy = points[o + 4] - points[o + 1], dz = points[o + 5] - points[o + 2];
    const seg = Math.hypot(dx, dy, dz);
    if (target <= seg || i + 2 === points.length / 3) {
      const u = seg > 1e-9 ? target / seg : 0;
      return [points[o] + dx * u, points[o + 1] + dy * u, points[o + 2] + dz * u];
    }
    target -= seg;
  }
  return [0, 0, 0];
}

function allFinite(a: Float32Array): boolean {
  for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i])) return false;
  return true;
}

/** 归一化 ECEF 点到地表（椭球）的 WGS84 椭球高（米）。 */
function geodeticAltM(ecef: readonly [number, number, number]): number {
  const E = Cartographic.EARTH_SCALE;
  return Cartographic.fromCartesian(new Cartesian3(ecef[0] * E, ecef[1] * E, ecef[2] * E)).height * E;
}

describe('generateLightningBolt — 中点位移几何（确定性 / 无 NaN / 端点固定 / 长度单调 / 分支范围）', () => {
  it('状态 + 不变量：同 seed 逐位相同；不同 seed 不同；缺省级数 ∈ [6,8] 且 = 7；无 NaN；主闪 2^levels 段', () => {
    const a = generateLightningBolt(20261225);
    const b = generateLightningBolt(20261225);
    expect(a.levels).toBe(7);
    expect(a.levels).toBeGreaterThanOrEqual(6);
    expect(a.levels).toBeLessThanOrEqual(8);
    expect(a.branches.length).toBe(b.branches.length);
    for (let i = 0; i < a.branches.length; i++) {
      expect(Array.from(a.branches[i].points)).toEqual(Array.from(b.branches[i].points));
      expect(Object.is(a.branches[i].lengthM, b.branches[i].lengthM)).toBe(true);
      expect(Object.is(a.branches[i].energy, b.branches[i].energy)).toBe(true);
      expect(Object.is(a.branches[i].attachT, b.branches[i].attachT)).toBe(true);
    }
    expect(Object.is(a.totalLengthM, b.totalLengthM)).toBe(true);
    const main = a.branches[0];
    expect(main.level).toBe(0);
    expect(main.parent).toBe(-1);
    expect(main.energy).toBe(1);
    expect(main.points.length).toBe((2 ** a.levels + 1) * 3);
    expect(a.segmentCount).toBe(a.branches.reduce((s, x) => s + x.points.length / 3 - 1, 0));
    // 缺省竖向跨度 = BOLT_DEFAULT_BOTTOM_M（3900）
    expect(BOLT_DEFAULT_BOTTOM_M).toBe(3900);
    expect(a.startM[2]).toBe(3900);
    // 不同 seed：至少一条折线的坐标不同
    const c = generateLightningBolt(20261226);
    let differs = c.branches.length !== a.branches.length;
    if (!differs) for (let i = 0; i < a.branches.length && !differs; i++) differs = Array.from(c.branches[i].points).some((v, k) => v !== a.branches[i].points[k]);
    expect(differs).toBe(true);
  });

  it('不变量：主闪首尾端点不漂移（points[0..2] = startM 逐位、末三点 = endM = [0,0,0]）；全程无 NaN；高度缺省 / 自定义生效', () => {
    for (const seed of [0, 1, 7, 42, 123456, 4294967295]) {
      for (const levels of [6, 7, 8]) {
        const g = generateLightningBolt(seed, { levels });
        const pts = g.branches[0].points;
        expect(allFinite(pts)).toBe(true);
        expect(pts[0]).toBe(g.startM[0]);
        expect(pts[1]).toBe(g.startM[1]);
        expect(pts[2]).toBe(g.startM[2]);
        expect(Math.hypot(g.startM[0], g.startM[1])).toBeLessThanOrEqual(3900 * 0.2 + 1e-6); // 顶端横向漂移 ≤ 高度 × 20%
        const n = pts.length;
        expect(pts[n - 3]).toBe(0);
        expect(pts[n - 2]).toBe(0);
        expect(pts[n - 1]).toBe(0);
        expect(g.endM).toEqual([0, 0, 0]);
        for (const br of g.branches) {
          expect(allFinite(br.points)).toBe(true);
          expect(Number.isFinite(br.lengthM)).toBe(true);
          expect(Number.isFinite(br.energy)).toBe(true);
          expect(Number.isFinite(br.attachT)).toBe(true);
        }
      }
    }
    const h2 = generateLightningBolt(9, { heightM: 2500 });
    expect(h2.startM[2]).toBe(2500);
    expect(h2.endM).toEqual([0, 0, 0]);
  });

  it('不变量：长度随等级单调（6 < 7 < 8 严格增；细化稳定：低级的每个顶点原样保留在高级折线的偶数位，端点不变）', () => {
    for (const seed of [1, 7, 42, 2026, 999983]) {
      const g6 = generateLightningBolt(seed, { levels: 6 });
      const g7 = generateLightningBolt(seed, { levels: 7 });
      const g8 = generateLightningBolt(seed, { levels: 8 });
      const l6 = lightningPolylineLength(g6.branches[0].points);
      const l7 = lightningPolylineLength(g7.branches[0].points);
      const l8 = lightningPolylineLength(g8.branches[0].points);
      expect(l6).toBeLessThan(l7);
      expect(l7).toBeLessThan(l8);
      expect(g6.branches[0].lengthM).toBe(l6);
      expect(g8.totalLengthM).toBeGreaterThan(g6.totalLengthM);
      // 细化稳定：levels = 6 的 65 个顶点逐位等于 levels = 7 折线的偶数位顶点（顶点 v → 顶点 2v 的三个分量）；
      // levels = 7 的 129 个顶点逐位等于 levels = 8 的偶数位顶点
      const p6 = g6.branches[0].points, p7 = g7.branches[0].points, p8 = g8.branches[0].points;
      expect(p6.length).toBe(65 * 3);
      expect(p7.length).toBe(129 * 3);
      for (let v = 0; v < 65; v++) for (let c = 0; c < 3; c++) expect(Object.is(p6[v * 3 + c], p7[v * 6 + c])).toBe(true);
      for (let v = 0; v < 129; v++) for (let c = 0; c < 3; c++) expect(Object.is(p7[v * 3 + c], p8[v * 6 + c])).toBe(true);
      // 折线主轴：顶端 z = 高度（3900）、底端 z = 0
      expect(p8[2]).toBe(3900);
      expect(p8[p8.length - 1]).toBe(0);
    }
  });

  it('状态 + 范围：一级分支 2–3 条、从主闪弧长 30–70% 处出发、长度 = 主闪 30–60%、朝下；二级分支比例 / 能量合法', () => {
    let totalPrimary = 0, totalSecondary = 0;
    for (let seed = 1; seed <= 40; seed++) {
      const g = generateLightningBolt(seed * 7919);
      const mainLen = g.branches[0].lengthM;
      const primaries = g.branches.filter((b) => b.level === 1);
      const secondaries = g.branches.filter((b) => b.level === 2);
      expect(g.branchCount).toBeGreaterThanOrEqual(2);
      expect(g.branchCount).toBeLessThanOrEqual(3);
      expect(primaries.length).toBe(g.branchCount);
      expect(secondaries.length).toBe(g.secondaryCount);
      expect(g.secondaryCount).toBeLessThanOrEqual(g.branchCount);
      expect(g.branches.length).toBe(1 + g.branchCount + g.secondaryCount);
      for (const b of primaries) {
        expect(b.parent).toBe(0);
        expect(b.attachT).toBeGreaterThanOrEqual(0.30);
        expect(b.attachT).toBeLessThanOrEqual(0.70);
        expect(b.lengthM / mainLen).toBeGreaterThanOrEqual(0.30 - 1e-9);
        expect(b.lengthM / mainLen).toBeLessThanOrEqual(0.60 + 1e-9);
        expect(Math.abs(lightningPolylineLength(b.points) - b.lengthM) / b.lengthM).toBeLessThan(1e-3);
        expect(b.energy).toBeGreaterThanOrEqual(0.42);
        expect(b.energy).toBeLessThanOrEqual(0.62);
        // 附着点：分支首点 = 主闪弧长 attachT 处的点
        const at = arcPoint(g.branches[0].points, b.attachT);
        const sx = b.points[0], sy = b.points[1], sz = b.points[2];
        expect(Math.hypot(sx - at[0], sy - at[1], sz - at[2])).toBeLessThan(1e-3 * Math.max(1, mainLen));
        // 分支朝下：末点 z < 起点 z
        expect(b.points[b.points.length - 1]).toBeLessThan(sz);
      }
      for (const b of secondaries) {
        const parent = g.branches[b.parent];
        expect(parent.level).toBe(1);
        expect(b.attachT).toBeGreaterThanOrEqual(0.25);
        expect(b.attachT).toBeLessThanOrEqual(0.60);
        expect(b.lengthM / parent.lengthM).toBeGreaterThanOrEqual(0.25 - 1e-9);
        expect(b.lengthM / parent.lengthM).toBeLessThanOrEqual(0.45 + 1e-9);
        expect(b.energy).toBeLessThan(parent.energy);
        expect(Math.abs(lightningPolylineLength(b.points) - b.lengthM) / b.lengthM).toBeLessThan(1e-3);
        const at = arcPoint(parent.points, b.attachT);
        expect(Math.hypot(b.points[0] - at[0], b.points[1] - at[1], b.points[2] - at[2])).toBeLessThan(1e-3 * Math.max(1, parent.lengthM));
      }
      totalPrimary += primaries.length;
      totalSecondary += secondaries.length;
      expect(g.totalLengthM).toBeCloseTo(g.branches.reduce((s, x) => s + x.lengthM, 0), 6);
    }
    expect(totalPrimary).toBeGreaterThan(80);
    expect(totalSecondary).toBeGreaterThan(10); // 二级分支确实会出现
    expect(totalSecondary).toBeLessThan(totalPrimary);
  });

  it('前置条件：opts 钳制（levels 1..10；branches 0..4；secondary 配额；branchLevels 2..8）；branches=0 只剩主闪', () => {
    const none = generateLightningBolt(3, { branches: 0 });
    expect(none.branches.length).toBe(1);
    expect(none.branchCount).toBe(0);
    expect(none.secondaryCount).toBe(0);
    const clamped = generateLightningBolt(3, { levels: 99, branches: 99, secondary: 0, branchLevels: 99 });
    expect(clamped.levels).toBe(10);
    expect(clamped.branchCount).toBe(4);
    expect(clamped.secondaryCount).toBe(0);
    expect(clamped.branches.filter((b) => b.level === 1).every((b) => b.points.length === (2 ** 8 + 1) * 3)).toBe(true);
    const two = generateLightningBolt(3, { levels: 0, branches: 2, secondary: 2, branchLevels: 1 });
    expect(two.levels).toBe(1);
    expect(two.branches[0].points.length).toBe(3 * 3);
    expect(two.branchCount).toBe(2);
    expect(two.secondaryCount).toBe(2);
    // 非有限 seed / opts → 不产生 NaN
    const odd = generateLightningBolt(Number.NaN, { heightM: Number.NaN, roughness: -1 });
    expect(odd.seed).toBe(0);
    expect(allFinite(odd.branches[0].points)).toBe(true);
    expect(odd.startM[2]).toBe(3900);
  });
});

describe('buildStrokeSchedule / 包络 / flashLevel — 先导弱慢 + 2–4 次强回击（间隔 60–120 ms、递减、总 0.25–0.6 s）', () => {
  it('不变量（200 个种子）：回击 2–4 道；间隔 60–120 ms；首道最强逐道递减；先导最弱最慢；总时长 ∈ [0.25, 0.6]', () => {
    expect(BOLT_RETURN_GAP_MIN_SEC).toBe(0.06);
    expect(BOLT_RETURN_GAP_MAX_SEC).toBe(0.12);
    expect(BOLT_MIN_DURATION_SEC).toBe(0.25);
    expect(BOLT_MAX_DURATION_SEC).toBe(0.6);
    const counts = [0, 0, 0, 0, 0];
    for (let seed = 0; seed < 200; seed++) {
      const s = seed * 2654435 + 17;
      const sch = buildStrokeSchedule(s);
      expect(sch.seed).toBe(s >>> 0);
      expect(sch.strokes.length).toBe(1 + sch.returnCount);
      expect(sch.returnCount).toBeGreaterThanOrEqual(2);
      expect(sch.returnCount).toBeLessThanOrEqual(4);
      counts[sch.returnCount]++;
      const lead = sch.strokes[0];
      const rets = sch.strokes.slice(1);
      expect(lead.kind).toBe('leader');
      expect(lead.t0).toBe(0);
      expect(lead.attack).toBeGreaterThanOrEqual(0.035);
      expect(lead.attack).toBeLessThanOrEqual(0.05 + 1e-12);
      expect(lead.amplitude).toBeGreaterThanOrEqual(0.10);
      expect(lead.amplitude).toBeLessThanOrEqual(0.18 + 1e-12);
      expect(rets.every((r) => r.kind === 'return')).toBe(true);
      expect(rets[0].t0).toBeGreaterThanOrEqual(0.05 - 1e-12);
      expect(rets[0].t0).toBeLessThanOrEqual(0.065 + 1e-12);
      for (let k = 0; k < rets.length; k++) {
        const r = rets[k];
        expect(r.attack).toBeGreaterThanOrEqual(0.004);
        expect(r.attack).toBeLessThanOrEqual(0.008 + 1e-12);
        expect(r.attack).toBeLessThan(lead.attack); // 回击快、先导慢
        expect(r.amplitude).toBeGreaterThan(lead.amplitude); // 回击强、先导弱
        expect(r.amplitude).toBeLessThanOrEqual(1);
        expect(r.decay).toBeGreaterThanOrEqual(0.04);
        expect(r.decay).toBeLessThanOrEqual(0.06 + 1e-12);
        if (k > 0) {
          const gap = r.t0 - rets[k - 1].t0;
          expect(gap).toBeGreaterThanOrEqual(BOLT_RETURN_GAP_MIN_SEC - 1e-12);
          expect(gap).toBeLessThanOrEqual(BOLT_RETURN_GAP_MAX_SEC + 1e-12);
          expect(r.amplitude).toBeLessThan(rets[k - 1].amplitude); // 强度递减（严格）
        }
      }
      // 总时长 = 最晚一道包络归零时刻，且落在 [0.25, 0.6]
      const end = Math.max(...sch.strokes.map((st) => st.t0 + st.attack + st.decay * BOLT_STROKE_TAIL_K));
      expect(sch.durationSec).toBeCloseTo(end, 12);
      expect(sch.durationSec).toBeGreaterThanOrEqual(BOLT_MIN_DURATION_SEC);
      expect(sch.durationSec).toBeLessThanOrEqual(BOLT_MAX_DURATION_SEC);
      expect(BOLT_STROKE_TAIL_K).toBe(3.6);
    }
    // 2 / 3 / 4 道回击都实际出现过
    expect(counts[2]).toBeGreaterThan(10);
    expect(counts[3]).toBeGreaterThan(10);
    expect(counts[4]).toBeGreaterThan(10);
  });

  it('状态：确定性（同 seed 深相等、不同 seed 不同）；非有限 / 负数 seed 归一化为 uint32；不改任何外部状态', () => {
    const a = buildStrokeSchedule(424242);
    const b = buildStrokeSchedule(424242);
    expect(a).toEqual(b);
    expect(buildStrokeSchedule(424243)).not.toEqual(a);
    expect(buildStrokeSchedule(Number.NaN).seed).toBe(0);
    expect(buildStrokeSchedule(-1).seed).toBe(4294967295);
  });

  it('包络：先导线性上升到峰值后指数衰减、尾部平滑归零；t0 前恒 0、尾部之后恒 0、attack 后单调不增', () => {
    const sch = buildStrokeSchedule(987654321);
    for (const st of sch.strokes) {
      expect(boltStrokeEnvelope(st, st.t0 - 1e-6)).toBe(0);
      expect(boltStrokeEnvelope(st, -5)).toBe(0);
      expect(boltStrokeEnvelope(st, st.t0)).toBe(0);
      expect(boltStrokeEnvelope(st, st.t0 + st.attack * 0.5)).toBeCloseTo(st.amplitude * 0.5, 12);
      expect(boltStrokeEnvelope(st, st.t0 + st.attack)).toBeCloseTo(st.amplitude, 12);
      const tail = st.decay * BOLT_STROKE_TAIL_K;
      const endT = st.t0 + st.attack + tail;
      expect(boltStrokeEnvelope(st, endT)).toBe(0);
      expect(boltStrokeEnvelope(st, endT + 10)).toBe(0);
      // 尾部渐隐：截断前一刻已很小（< 峰值的 3.5%）→ 连续归零无台阶
      expect(boltStrokeEnvelope(st, endT - 1e-6)).toBeLessThan(st.amplitude * 0.035);
      let prev = Number.POSITIVE_INFINITY;
      for (let u = 0; u <= tail; u += tail / 200) {
        const v = boltStrokeEnvelope(st, st.t0 + st.attack + u);
        expect(v).toBeGreaterThanOrEqual(0);
        expect(v).toBeLessThanOrEqual(st.amplitude + 1e-12);
        expect(v).toBeLessThanOrEqual(prev + 1e-12);
        prev = v;
      }
    }
  });

  it('状态 + 活性：flashLevel 先导峰弱而回击峰强（> 先导 + 0.3）、按 strength 线性缩放、结束后归 0、全程 ∈ [0,1] 无 NaN', () => {
    for (const seed of [1, 42, 777, 20261225, 4000000000]) {
      const sch: BoltSchedule = buildStrokeSchedule(seed);
      const leadEnd = sch.strokes[0].t0 + sch.strokes[0].attack;
      let peakLead = 0;
      for (let t = 0; t <= leadEnd + 1e-9; t += 0.00025) peakLead = Math.max(peakLead, lightningBoltFlashLevel(sch, t, 1));
      expect(peakLead).toBeGreaterThan(0.09);
      expect(peakLead).toBeLessThanOrEqual(0.2);
      let peakRet = 0;
      for (let t = 0; t <= sch.durationSec + 1e-9; t += 0.00025) {
        const v = lightningBoltFlashLevel(sch, t, 1);
        expect(Number.isFinite(v)).toBe(true);
        expect(v).toBeGreaterThanOrEqual(0);
        expect(v).toBeLessThanOrEqual(1);
        peakRet = Math.max(peakRet, v);
      }
      expect(peakRet).toBeGreaterThan(0.84); // 回击峰值强（首道回击 0.88–1.0）
      expect(peakRet).toBeGreaterThan(peakLead + 0.3); // 回击峰显著 > 先导峰
      // 归零（活性）：时间表总时长处与之后恒 0；负时刻 / 非有限时刻恒 0
      expect(lightningBoltFlashLevel(sch, sch.durationSec, 1)).toBe(0);
      expect(lightningBoltFlashLevel(sch, sch.durationSec + 0.25, 1)).toBe(0);
      expect(lightningBoltFlashLevel(sch, -0.01, 1)).toBe(0);
      expect(lightningBoltFlashLevel(sch, Number.NaN, 1)).toBe(0);
      expect(lightningBoltFlashLevel(sch, Number.POSITIVE_INFINITY, 1)).toBe(0);
      // strength：线性缩放（未钳制区间）；0 / 非有限 → 0；>1 钳到 1 等价于 1
      const tL = sch.strokes[0].attack;
      const base = lightningBoltFlashLevel(sch, tL, 1);
      expect(base).toBeGreaterThan(0.09);
      expect(lightningBoltFlashLevel(sch, tL, 0.5)).toBeCloseTo(base * 0.5, 12);
      expect(lightningBoltFlashLevel(sch, tL, 0)).toBe(0);
      expect(lightningBoltFlashLevel(sch, tL, -2)).toBe(0);
      expect(lightningBoltFlashLevel(sch, tL, Number.NaN)).toBe(0);
      expect(lightningBoltFlashLevel(sch, tL, Number.POSITIVE_INFINITY)).toBe(0);
      expect(lightningBoltFlashLevel(sch, tL, 3)).toBe(base);
    }
  });
});

// ── 记录型桩 device / encoder（不建 GPU；照 weatherFx.spec 的 W4 记录手法）──────────────────────────

interface BufferRec { label: string; size: number; usage: number; destroyed: boolean }
interface PassRec {
  desc: GPURenderPassDescriptor;
  pipeline: { label?: string } | null;
  bindGroup: [number, unknown] | null;
  vertexBuffers: { slot: number; buffer: unknown }[];
  draws: number[][];
  ended: boolean;
}
interface BoltHarness {
  ctx: Context;
  buffers: BufferRec[];
  modules: { label: string; code: string }[];
  pipelines: GPURenderPipelineDescriptor[];
  bindGroups: GPUBindGroupDescriptor[];
  writes: { label: string; f32: Float32Array }[];
}

function makeHarness(): BoltHarness {
  const h: BoltHarness = { ctx: null as unknown as Context, buffers: [], modules: [], pipelines: [], bindGroups: [], writes: [] };
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => {
      const b: BufferRec = { label: d.label ?? '', size: d.size, usage: d.usage, destroyed: false };
      h.buffers.push(b);
      return Object.assign(b, { destroy: () => { b.destroyed = true; } });
    },
    createShaderModule: (d: GPUShaderModuleDescriptor) => { h.modules.push({ label: d.label ?? '', code: d.code as string }); return { label: d.label }; },
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => ({ label: d.label, entries: d.entries }),
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => ({ label: d.label, bindGroupLayouts: d.bindGroupLayouts }),
    createBindGroup: (d: GPUBindGroupDescriptor) => { h.bindGroups.push(d); return { label: d.label }; },
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => { h.pipelines.push(d); return { label: d.label, index: h.pipelines.length - 1 }; },
  };
  h.ctx = {
    device,
    preferredFormat: 'bgra8unorm',
    drawingBufferWidth: 1280,
    drawingBufferHeight: 720,
    writeBuffer: (buffer: { label?: string }, _offset: number, data: BufferSource) => {
      h.writes.push({ label: buffer?.label ?? '', f32: new Float32Array(data as Float32Array) });
    },
    createShaderModule: (code: string, label?: string) => { h.modules.push({ label: label ?? '', code }); return { label }; },
  } as unknown as Context;
  return h;
}

function makeEncoder(): { encoder: GPUCommandEncoder; passes: PassRec[] } {
  const passes: PassRec[] = [];
  const encoder = {
    beginRenderPass: (desc: GPURenderPassDescriptor) => {
      const rec: PassRec = { desc, pipeline: null, bindGroup: null, vertexBuffers: [], draws: [], ended: false };
      passes.push(rec);
      return {
        setPipeline: (p: { label?: string }) => { rec.pipeline = p; },
        setBindGroup: (i: number, g: unknown) => { rec.bindGroup = [i, g]; },
        setVertexBuffer: (slot: number, buffer: unknown) => { rec.vertexBuffers.push({ slot, buffer }); },
        draw: (count: number, instances?: number) => { rec.draws.push([count, instances ?? 0]); },
        end: () => { rec.ended = true; },
      };
    },
  };
  return { encoder: encoder as unknown as GPUCommandEncoder, passes };
}

const TARGET = { label: 'sceneRT' } as unknown as GPUTextureView;
const DEPTH = { label: 'gbufferDepth' } as unknown as GPUTextureView;

function lastWrite(h: BoltHarness, label: string): Float32Array | undefined {
  const w = h.writes.filter((x) => x.label === label).at(-1);
  return w ? w.f32 : undefined;
}

/** 落点锚点局部 ENU 分量（米）→ 世界 ECEF 轴偏移（米）：pW = east·pE + north·pN + up·pU（basis 为单位向量）。 */
function rotToWorld(
  basis: { east: readonly number[]; north: readonly number[]; up: readonly number[] },
  p: readonly [number, number, number],
): [number, number, number] {
  return [
    basis.east[0] * p[0] + basis.north[0] * p[1] + basis.up[0] * p[2],
    basis.east[1] * p[0] + basis.north[1] * p[1] + basis.up[1] * p[2],
    basis.east[2] * p[0] + basis.north[2] * p[1] + basis.up[2] * p[2],
  ];
}

/** 与 LightningBoltShader.vs_main 同式：rel（米，世界轴）= pW − camRelW；÷ EARTH_SCALE → viewProjRel·[rel;1] → NDC。 */
function projectRelWorld(m: ArrayLike<number>, pW: readonly number[], camRelW: readonly number[]): [number, number, number, number] {
  const E = Cartographic.EARTH_SCALE;
  const v = [(pW[0] - camRelW[0]) / E, (pW[1] - camRelW[1]) / E, (pW[2] - camRelW[2]) / E, 1];
  const c = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++) c[r] = m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3];
  return [c[0] / c[3], c[1] / c[3], c[2] / c[3], c[3]];
}

/** 真机 bug 的「未修旧写法」：米直接进 viewProjRel（不 ÷ EARTH_SCALE），或 ENU 局部直投。 */
function projectRelRaw(m: ArrayLike<number>, rel: readonly [number, number, number]): [number, number, number, number] {
  const v = [rel[0], rel[1], rel[2], 1];
  const c = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++) c[r] = m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3];
  return [c[0] / c[3], c[1] / c[3], c[2] / c[3], c[3]];
}

/** NDC ∈ 视锥：w > 0、|x| ≤ 1、|y| ≤ 1、z ∈ [0, 1]（WebGPU 深度 [0,1]）。 */
function inViewFrustum(n: readonly [number, number, number, number]): boolean {
  return n[3] > 0 && Math.abs(n[0]) <= 1 && Math.abs(n[1]) <= 1 && n[2] >= 0 && n[2] <= 1;
}

describe('落点 + 公开读数（strike / flashLevel / lastStrikeOriginEcef / onStrike / 自带 rng）', () => {
  it('后置条件：strike 同步回调 onStrike 一次（带 seed / strength / distanceM / 归一化 ECEF 落点）；落点在相机前方 1.5–6 km、横向在视锥内、贴地形高 250 m', () => {
    const h = makeHarness();
    let terrainCalls = 0;
    const bolt = new LightningBolt(h.ctx, { seed: 20261225, terrain: () => { terrainCalls++; return 250; }, bottomM: 3900 });
    const cam = makeCamera(0.1);
    bolt.updateCamera(cam);
    const events: LightningStrikeEvent[] = [];
    bolt.onStrike = (ev) => events.push(ev);
    expect(bolt.lastStrikeOriginEcef).toBeNull();
    expect(bolt.flashLevel).toBe(0);
    bolt.strike({ strength: 0.75 });
    expect(h.buffers).toHaveLength(0); // strike 只做 CPU 记录：不碰 device
    expect(events).toHaveLength(1);
    const ev = events[0];
    expect(ev.strength).toBe(0.75);
    expect(Number.isInteger(ev.seed)).toBe(true);
    expect(ev.seed).toBeGreaterThanOrEqual(0);
    expect(ev.seed).toBeLessThanOrEqual(4294967295);
    expect(terrainCalls).toBeGreaterThanOrEqual(1);
    const o = ev.originEcef;
    expect(o).toHaveLength(3);
    expect(o.every((v) => Number.isFinite(v))).toBe(true);
    expect(Math.hypot(o[0], o[1], o[2])).toBeCloseTo(1, 2); // 归一化 ECEF（不是米）
    expect(ev.distanceM).toBeGreaterThanOrEqual(BOLT_MIN_DISTANCE_M - 1);
    expect(ev.distanceM).toBeLessThanOrEqual(BOLT_MAX_DISTANCE_M + 1);
    expect(bolt.lastStrikeOriginEcef).not.toBeNull();
    expect(Array.from(bolt.lastStrikeOriginEcef!)).toEqual(Array.from(o));
    // 落点高度 = 地形高程（椭球高 250 m）
    expect(geodeticAltM(o)).toBeCloseTo(250, 1);
    // distanceM = 相机 → 落点 3D 距离（米）
    const E = Cartographic.EARTH_SCALE;
    const cp = cam.position;
    const d3 = Math.hypot(o[0] - cp.x, o[1] - cp.y, o[2] - cp.z) * E;
    expect(Math.abs(ev.distanceM - d3)).toBeLessThan(1e-6 * d3);
    // 在相机前方（与视线夹角小）且距离 = 相机 → 落点 3D 距离（米）
    const dx = (o[0] - cp.x) * E, dy = (o[1] - cp.y) * E, dz = (o[2] - cp.z) * E;
    expect((dx * cam.direction.x + dy * cam.direction.y + dz * cam.direction.z) / d3).toBeGreaterThan(0.5);
    // 横向在视锥内：水平方向与水平前向的夹角 ≤ atan(0.62 · tanHalfFovX)
    const enu = enuBasisFromNormalizedEcef(cp.x, cp.y, cp.z);
    const fe = cam.direction.x * enu.east[0] + cam.direction.y * enu.east[1] + cam.direction.z * enu.east[2];
    const fn = cam.direction.x * enu.north[0] + cam.direction.y * enu.north[1] + cam.direction.z * enu.north[2];
    const oe = dx * enu.east[0] + dy * enu.east[1] + dz * enu.east[2];
    const on = dx * enu.north[0] + dy * enu.north[1] + dz * enu.north[2];
    const cosAng = (fe * oe + fn * on) / (Math.hypot(fe, fn) * Math.hypot(oe, on));
    const fov = cam.frustum.fov;
    const aspect = cam.frustum.aspectRatio;
    const tanX = aspect >= 1 ? Math.tan(fov * 0.5) : Math.tan(fov * 0.5) * aspect;
    expect(Math.acos(Math.min(1, cosAng))).toBeLessThanOrEqual(Math.atan(0.62 * tanX) + 1e-3);
  });

  it('状态：onStrike 只在 strike() 里同步触发（step / 多次 step 不重复）；strength 净化（NaN/Inf→1、负→0、>1 钳 1）；seed 指定生效', () => {
    const h = makeHarness();
    const bolt = new LightningBolt(h.ctx, { seed: 1, terrain: () => 100 });
    bolt.updateCamera(makeCamera());
    const events: LightningStrikeEvent[] = [];
    bolt.onStrike = (ev) => events.push(ev);
    bolt.strike({ seed: 111, strength: 1 });
    expect(events).toHaveLength(1);
    bolt.step(0.01); bolt.step(0.02);
    expect(events).toHaveLength(1); // step 不触发回调
    expect(bolt.flashLevel).toBeGreaterThan(0.05); // 0.03 s < 先导上升时间（35–50 ms）→ 已升到峰值的 60–86%
    bolt.strike({ seed: 5, strength: Number.NaN });
    expect(events).toHaveLength(2);
    expect(events[1].seed).toBe(5);
    expect(events[1].strength).toBe(1);
    bolt.strike({ seed: 6, strength: -3 });
    expect(events[2].strength).toBe(0);
    expect(bolt.flashLevel).toBe(0); // strength = 0 → 不发光
    bolt.step(0.1);
    expect(bolt.flashLevel).toBe(0);
    bolt.strike({ seed: 7, strength: 9 });
    expect(events[3].strength).toBe(1); // >1 钳到 1
    expect(events).toHaveLength(4); // 每次 strike 恰一次
    bolt.strike({ seed: 8, strength: Number.POSITIVE_INFINITY });
    expect(events[4].strength).toBe(1);
  });

  it('不变量：自带 rng（options.rng 可注入）：自动 seed 只从注入的 rng 抽取；与相机无关时一次 strike 恰消耗 1 个随机数；无相机 → 仍回调（distanceM 0 / origin 0）且 lastStrikeOriginEcef = null', () => {
    const h = makeHarness();
    const seq = [0.25, 0.5];
    let k = 0;
    const rng = (): number => seq[k++] ?? 0.75;
    const bolt = new LightningBolt(h.ctx, { rng });
    const events: LightningStrikeEvent[] = [];
    bolt.onStrike = (ev) => events.push(ev);
    bolt.strike();
    expect(k).toBe(1); // 只抽了 seed（无相机 → 落点不消耗 rng）
    expect(events[0].seed).toBe(Math.floor(0.25 * 4294967296));
    expect(events[0].distanceM).toBe(0);
    expect(events[0].originEcef).toEqual([0, 0, 0]);
    expect(events[0].strength).toBe(1);
    expect(bolt.lastStrikeOriginEcef).toBeNull();
    bolt.strike();
    expect(k).toBe(2);
    expect(events[1].seed).toBe(Math.floor(0.5 * 4294967296));
    // 固定 seed 的构造：自动 seed 由 mulberry32 序列给出（两个同 seed 实例首个自动 seed 相同 → 独立但可复现）
    const a = new LightningBolt(h.ctx, { seed: 77 }); const b = new LightningBolt(h.ctx, { seed: 77 });
    const sa: number[] = [], sb: number[] = [];
    a.onStrike = (e) => sa.push(e.seed); b.onStrike = (e) => sb.push(e.seed);
    a.strike(); a.strike(); b.strike(); b.strike();
    expect(sa).toEqual(sb);
    expect(sa[0]).not.toBe(sa[1]);
  });

  it('状态（多落点分布）：40 次自动闪击落点各不相同；距离恒在 [1500, 6000] m、地面高 = 地形 180 m、都在相机前方', () => {
    const h = makeHarness();
    const bolt = new LightningBolt(h.ctx, { seed: 314159, terrain: () => 180, bottomM: 3900 });
    const cam = makeCamera(0.35, 0.02, 3200);
    bolt.updateCamera(cam);
    const events: LightningStrikeEvent[] = [];
    bolt.onStrike = (ev) => events.push(ev);
    for (let i = 0; i < 40; i++) bolt.strike();
    expect(events).toHaveLength(40);
    const keys = new Set(events.map((e) => e.originEcef.join(',')));
    expect(keys.size).toBeGreaterThan(35);
    const cp = cam.position;
    for (const ev of events) {
      expect(ev.distanceM).toBeGreaterThanOrEqual(BOLT_MIN_DISTANCE_M - 1);
      expect(ev.distanceM).toBeLessThanOrEqual(BOLT_MAX_DISTANCE_M + 1);
      expect(geodeticAltM(ev.originEcef)).toBeCloseTo(180, 1);
      const o = ev.originEcef;
      expect((o[0] - cp.x) * cam.direction.x + (o[1] - cp.y) * cam.direction.y + (o[2] - cp.z) * cam.direction.z).toBeGreaterThan(0);
    }
  });

  it('后置条件：顶端 ≤ 云底（heightM = bottomM − 地形高；缺省 3900 / 函数 4200、scene.sampleTerrainHeight 650 m 生效）；地形高过云底 → 不生成几何但仍回调', () => {
    type Geom = { _geometry: LightningBoltGeometry | null };
    const h = makeHarness();
    // ① bottomM 函数 + 显式 terrain
    let bolt = new LightningBolt(h.ctx, { rng: () => 0.5, terrain: () => 250, bottomM: () => 4200 });
    bolt.updateCamera(makeCamera());
    bolt.strike({ seed: 99 });
    let geom = (bolt as unknown as Geom)._geometry;
    expect(geom).not.toBeNull();
    expect(geom!.startM[2]).toBeCloseTo(4200 - 250, 3); // 竖向跨度 = 云底 − 地面
    expect(geom!.startM[2] + 250).toBeLessThanOrEqual(4200 + 1e-6); // 顶端 ≤ 云底
    // ② 无 terrain → 地面 0、缺省云底 3900
    bolt = new LightningBolt(h.ctx, { rng: () => 0.5 });
    bolt.updateCamera(makeCamera());
    bolt.strike({ seed: 99 });
    geom = (bolt as unknown as Geom)._geometry;
    expect(geom!.startM[2]).toBe(3900);
    // ③ 无显式 terrain 时结构化读 scene.sampleTerrainHeight
    bolt = new LightningBolt(h.ctx, { rng: () => 0.5, scene: { sampleTerrainHeight: () => 650 } });
    bolt.updateCamera(makeCamera());
    bolt.strike({ seed: 99 });
    geom = (bolt as unknown as Geom)._geometry;
    expect(geom!.startM[2]).toBeCloseTo(3900 - 650, 3);
    // ④ 非有限 bottomM / 返回非有限 → 回落缺省 3900
    bolt = new LightningBolt(h.ctx, { rng: () => 0.5, terrain: () => 0, bottomM: () => Number.NaN });
    bolt.updateCamera(makeCamera());
    const err = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    try {
      bolt.strike({ seed: 99 });
      expect((bolt as unknown as Geom)._geometry!.startM[2]).toBe(3900);
      expect(err).toHaveBeenCalledTimes(1);
    } finally { err.mockRestore(); }
    // ⑤ 地形贴着云底（地面 5000 > 云底 3900）：净空 < BOLT_MIN_HEIGHT_M → 不生成几何，但回调 / 落点照常
    const events: LightningStrikeEvent[] = [];
    bolt = new LightningBolt(h.ctx, { rng: () => 0.5, terrain: () => 5000 });
    bolt.onStrike = (ev) => events.push(ev);
    bolt.updateCamera(makeCamera());
    bolt.strike({ seed: 99 });
    expect(events).toHaveLength(1);
    expect((bolt as unknown as Geom)._geometry).toBeNull();
    expect(bolt.lastStrikeOriginEcef).not.toBeNull();
    expect(bolt.flashLevel).toBe(0); // age = 0：先导尚未上升
    bolt.step(0.05);
    expect(bolt.flashLevel).toBeGreaterThan(0); // 时间表仍照常推进（云照明 / 闪白联动用）
    expect(BOLT_MIN_HEIGHT_M).toBe(80);
  });

  it('前置条件：地形回调抛错 / 显式 terrain 抛错 → 落点地面高按 0 m（console.error 只报一次，不抛错）；无相机 / 零方向相机 → null', () => {
    const h = makeHarness();
    const err = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    try {
      const bolt = new LightningBolt(h.ctx, { rng: () => 0.5, terrain: () => { throw new Error('terrain boom'); } });
      bolt.updateCamera(makeCamera());
      const events: LightningStrikeEvent[] = [];
      bolt.onStrike = (ev) => events.push(ev);
      expect(() => bolt.strike({ seed: 1 })).not.toThrow();
      expect(() => bolt.strike({ seed: 2 })).not.toThrow();
      expect(events).toHaveLength(2);
      expect(events.every((e) => e.distanceM > 0)).toBe(true);
      expect(events.every((e) => Math.abs(geodeticAltM(e.originEcef)) < 1)).toBe(true);
      expect(err).toHaveBeenCalledTimes(1);
    } finally { err.mockRestore(); }
    // 纯函数：相机缺失 / 方向退化 → null（不抛错）
    const rng = createLightningRng(1);
    expect(placeLightningStrike(null, rng)).toBeNull();
    expect(placeLightningStrike({ position: { x: 0, y: 0, z: 1 }, direction: { x: 0, y: 0, z: 0 }, up: { x: 0, y: 0, z: 1 } }, rng)).toBeNull();
    expect(placeLightningStrike({ position: { x: Number.NaN, y: 0, z: 1 }, direction: { x: 1, y: 0, z: 0 }, up: { x: 0, y: 0, z: 1 } }, rng)).toBeNull();
    // 结构化相机桩（只取真实相机的 position / direction / up 三个字段，去掉 frustum / 矩阵）：仍可定位（缺省 fov 60°、16:9）
    // 注：不能随手写归一化向量当相机（如 (0.5,0.3,0.812) 在纬度 54.5° 处离地 12 km —— 地面落点的 3D 距离几何上不可能 ≤ 6 km，
    // 实现会如实回报实际距离）；这里用离地 4 km 的真实机位，验证缺省视场与距离钳制都落在 [1500, 6000]。
    const realCam = makeCamera();
    const p = placeLightningStrike({
      position: { x: realCam.position.x, y: realCam.position.y, z: realCam.position.z },
      direction: { x: realCam.direction.x, y: realCam.direction.y, z: realCam.direction.z },
      up: { x: realCam.up.x, y: realCam.up.y, z: realCam.up.z },
    }, rng);
    expect(p).not.toBeNull();
    expect(p!.distanceM).toBeGreaterThanOrEqual(BOLT_MIN_DISTANCE_M - 1);
    expect(p!.distanceM).toBeLessThanOrEqual(BOLT_MAX_DISTANCE_M + 1);
    // 相机离地 > 6000 m 的极端情形（如离地 12 km 的写死向量）：距离如实回报实际值（不虚报 6 km 以内）
    const high = placeLightningStrike({ position: { x: 0.5, y: 0.3, z: 0.812 }, direction: { x: -0.3, y: -0.2, z: -0.9 }, up: { x: 0, y: 0, z: 1 } }, rng);
    expect(high).not.toBeNull();
    expect(high!.distanceM).toBeGreaterThan(BOLT_MAX_DISTANCE_M);
    expect(high!.distanceM).toBeGreaterThanOrEqual(12000); // ≥ 离地高 12.04 km
  });

  it('不变量（纯函数 placeLightningStrike）：同一 rng 注入 → 落点逐位可复现；相机高度低于云底时顶端恒 ≤ bottomM', () => {
    const mk = () => new LightningBolt(makeHarness().ctx, { rng: () => 0.37, terrain: () => 300, bottomM: 3900 });
    const a = mk(); const b = mk();
    const cam = makeCamera(0.1);
    a.updateCamera(cam); b.updateCamera(cam);
    const ea: LightningStrikeEvent[] = [], eb: LightningStrikeEvent[] = [];
    a.onStrike = (e) => ea.push(e); b.onStrike = (e) => eb.push(e);
    a.strike({ seed: 4242 }); b.strike({ seed: 4242 });
    expect(ea[0]).toEqual(eb[0]);
    expect(ea[0].originEcef).toEqual(eb[0].originEcef);
    const r = createLightningRng(9);
    for (let i = 0; i < 12; i++) {
      const pl = placeLightningStrike(cam, r, { terrain: () => 300, bottomM: 3900 })!;
      expect(pl.topAltM).toBeLessThanOrEqual(3900 + 1e-9);
      expect(pl.topAltM).toBeCloseTo(3900, 6);
      expect(pl.heightM).toBeCloseTo(3900 - 300, 6);
      expect(pl.groundAltM).toBe(300);
      expect(pl.camRelEnuM[2]).toBeGreaterThan(3000); // 相机在落点上方 ≈ 3700 m
    }
  });

  it('不变量（D6b 阻断修复）：显式 seed 的落点确定 —— 同 seed + 同机位两次 strike 的 originEcef / 几何 / 时间表逐位相同；穿插其它 strike 或换实例仍相同；落点流 = createLightningRng((seed ^ SALT)>>>0)；不同 seed 落点不同', () => {
    const h = makeHarness();
    const mk = () => {
      const b = new LightningBolt(h.ctx, { seed: 20261225, terrain: () => 250, bottomM: 3900 });
      b.updateCamera(makeCamera(0.1));
      return b;
    };
    const a = mk(), b = mk();
    const ea: LightningStrikeEvent[] = [], eb: LightningStrikeEvent[] = [];
    a.onStrike = (e) => ea.push(e);
    b.onStrike = (e) => eb.push(e);
    a.strike({ seed: 12345 });
    const g1 = (a as unknown as { _geometry: LightningBoltGeometry })._geometry;
    const s1 = (a as unknown as { _schedule: BoltSchedule })._schedule;
    const snapPts = g1.branches.map((br) => Array.from(br.points));
    const snapLen = g1.branches.map((br) => br.lengthM);
    const snapS = JSON.stringify(s1);
    // 同实例：穿插别的显式 strike 后再次同 seed → 落点逐位相等（不依赖实例 rng 状态）
    a.strike({ seed: 999 });
    expect(ea[1].originEcef.join(',')).not.toBe(ea[0].originEcef.join(','));
    a.strike({ seed: 12345 });
    expect(ea[2].seed).toBe(12345);
    for (let i = 0; i < 3; i++) expect(Object.is(ea[2].originEcef[i], ea[0].originEcef[i])).toBe(true);
    expect(ea[2].distanceM).toBe(ea[0].distanceM);
    // 几何（全部折线顶点 + 弧长）与时间表（回击数 / 时刻 / 幅度 / 总时长）逐位相同
    const g2 = (a as unknown as { _geometry: LightningBoltGeometry })._geometry;
    const s2 = (a as unknown as { _schedule: BoltSchedule })._schedule;
    expect(g2.branches.length).toBe(snapPts.length);
    expect(g2.levels).toBe(g1.levels);
    for (let i = 0; i < g2.branches.length; i++) {
      expect(Array.from(g2.branches[i].points)).toEqual(snapPts[i]);
      expect(Object.is(g2.branches[i].lengthM, snapLen[i])).toBe(true);
    }
    expect(JSON.stringify(s2)).toBe(snapS);
    // 不同实例（构造 seed 不同、rng 状态不同）同 strike seed → 落点 / 距离逐位相同（落点只由 seed + 相机 / 地形 / 云底决定）
    b.strike({ seed: 12345 });
    for (let i = 0; i < 3; i++) expect(Object.is(eb[0].originEcef[i], ea[0].originEcef[i])).toBe(true);
    expect(eb[0].distanceM).toBe(ea[0].distanceM);
    // 落点流 = 独立确定性子流 createLightningRng((seed ^ BOLT_PLACEMENT_SEED_SALT) >>> 0)
    expect(BOLT_PLACEMENT_SEED_SALT).toBe(0x9e3779b9);
    const direct = placeLightningStrike(makeCamera(0.1), createLightningRng((12345 ^ BOLT_PLACEMENT_SEED_SALT) >>> 0), { terrain: () => 250, bottomM: 3900 });
    expect(direct).not.toBeNull();
    for (let i = 0; i < 3; i++) expect(Object.is(direct!.originEcef[i], ea[0].originEcef[i])).toBe(true);
    // 不同 strike seed → 落点不同（固定这几个种子全部互异）
    const origins: string[] = [];
    for (const sd of [1, 2, 3, 12344, 12345, 12346, 424242]) {
      a.strike({ seed: sd });
      origins.push(ea[ea.length - 1].originEcef.map((v) => v.toFixed(9)).join(','));
    }
    expect(new Set(origins).size).toBe(7);
    // 同 seed 重复两次仍逐位一致（防止 Set 去重只是巧合）
    a.strike({ seed: 12344 });
    const o1 = ea[ea.length - 1].originEcef.map((v) => v.toFixed(12)).join(',');
    a.strike({ seed: 12344 });
    const o2 = ea[ea.length - 1].originEcef.map((v) => v.toFixed(12)).join(',');
    expect(o1).toBe(o2);
  });

  it('不变量（D6b）：显式 seed 不消耗实例 rng（注入序列 rng → 调用计数 0）；未传 seed 的自动 strike 才从实例 rng 抽 seed（1 次）+ 落点（有相机 2 次），序列可复现、每次落点不同', () => {
    const h = makeHarness();
    const seq = [0.25, 0.5, 0.75, 0.125, 0.375, 0.625, 0.875, 0.0625, 0.3125, 0.5625, 0.8125, 0.1875];
    let calls = 0;
    const rng = (): number => { calls++; return seq[(calls - 1) % seq.length]; };
    const bolt = new LightningBolt(h.ctx, { rng, terrain: () => 250 });
    bolt.updateCamera(makeCamera(0.1));
    const events: LightningStrikeEvent[] = [];
    bolt.onStrike = (e) => events.push(e);
    bolt.strike({ seed: 12345 });
    bolt.strike({ seed: 12345 });
    bolt.strike({ seed: 777 });
    expect(calls).toBe(0); // 显式 seed：seed 与落点都不读实例 rng
    expect(events[0].originEcef).toEqual(events[1].originEcef); // 同 seed 同落点（逐位）
    expect(events[0].originEcef.join(',')).not.toBe(events[2].originEcef.join(','));
    // 未传 seed：1 次抽 seed + 2 次落点（横向偏移、距离）— 与 LightningEffect 的 rng 互不相干
    bolt.strike();
    expect(calls).toBe(3);
    expect(events[3].seed).toBe(Math.floor(seq[0] * 4294967296));
    const firstAutoOrigin = events[3].originEcef.join(',');
    bolt.strike();
    expect(calls).toBe(6);
    expect(events[4].seed).toBe(Math.floor(seq[3] * 4294967296));
    expect(events[4].originEcef.join(',')).not.toBe(firstAutoOrigin); // 自然闪电每次不同
    // 固定注入 rng 的序列可复现：另一实例同序列 → 同两枚自动 seed、同两处落点
    let calls2 = 0;
    const rng2 = (): number => { calls2++; return seq[(calls2 - 1) % seq.length]; };
    const bolt2 = new LightningBolt(h.ctx, { rng: rng2, terrain: () => 250 });
    bolt2.updateCamera(makeCamera(0.1));
    const ev2: LightningStrikeEvent[] = [];
    bolt2.onStrike = (e) => ev2.push(e);
    bolt2.strike();
    bolt2.strike();
    expect(calls2).toBe(6);
    expect(ev2.map((e) => e.seed)).toEqual([events[3].seed, events[4].seed]);
    expect(ev2[0].originEcef).toEqual(events[3].originEcef);
    expect(ev2[1].originEcef).toEqual(events[4].originEcef);
  });
});

describe('LightningBolt — IPass 渲染协议（记录型桩 device / encoder）：惰性 prepare、零编码早退、只读深度、setTargetFormat、destroy', () => {
  it('活性 + 后置条件：构造不建 GPU 资源；无活闪光 execute 零编码；step 到先导上升段后录制 1 个 pass（load/store、只读深度恰 {view, depthReadOnly}、加色、draw(4, 实例数)）', () => {
    const h = makeHarness();
    const bolt = new LightningBolt(h.ctx, { seed: 1, autoStep: false, terrain: () => 250 });
    expect(bolt.label).toBe('LightningBolt');
    expect(bolt.show).toBe(true);
    expect((bolt as unknown as { taaLayer?: string }).taaLayer).toBeUndefined(); // 不声明 → EffectManager 按 'post' 层
    expect(h.buffers).toHaveLength(0); // 构造不碰 device
    const cam = makeCamera(0.1);
    bolt.updateCamera(cam);
    bolt.setDepthView(() => DEPTH);
    // 未闪击：零编码命令
    let e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 10.0);
    expect(e.passes).toHaveLength(0);
    expect(h.writes).toHaveLength(0);
    expect(h.buffers).toHaveLength(0);
    // 闪击后 age = 0（先导包络 0）→ 仍零编码
    bolt.strike({ seed: 42, strength: 1 });
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 10.0);
    expect(e.passes).toHaveLength(0);
    expect(h.writes).toHaveLength(0);
    expect(h.buffers).toHaveLength(0);
    // 推进到先导上升段
    bolt.step(0.03);
    const level1 = bolt.flashLevel;
    expect(level1).toBeGreaterThan(0.001);
    expect(level1).toBeLessThan(0.2);
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 10.0);
    expect(e.passes).toHaveLength(1);
    const rec = e.passes[0];
    // 颜色附件：load / store 叠在场景上
    const ca = Array.from(rec.desc.colorAttachments);
    expect(ca).toHaveLength(1);
    expect(ca[0]?.view).toBe(TARGET);
    expect(ca[0]?.loadOp).toBe('load');
    expect(ca[0]?.storeOp).toBe('store');
    // 只读深度附件：键恰为 ['depthReadOnly', 'view']（绝无 depthLoadOp / depthStoreOp 并存）
    const ds = rec.desc.depthStencilAttachment!;
    expect(Object.keys(ds).sort()).toEqual(['depthReadOnly', 'view']);
    expect(ds.depthReadOnly).toBe(true);
    expect(ds.view).toBe(DEPTH);
    // GPU 资源惰性创建：UBO 96 B、实例缓冲 MAX×48 B、四角 32 B、模块 1 个
    expect(h.buffers.map((b) => [b.label, b.size])).toEqual([
      ['LightningBolt.UBO', LIGHTNING_BOLT_UBO_BYTES],
      ['LightningBolt.Instances', LIGHTNING_BOLT_MAX_INSTANCES * LIGHTNING_BOLT_INSTANCE_BYTES],
      ['LightningBolt.Corners', 32],
    ]);
    expect(LIGHTNING_BOLT_UBO_BYTES).toBe(96);
    expect(LIGHTNING_BOLT_UBO_FLOATS).toBe(24);
    expect(LIGHTNING_BOLT_INSTANCE_BYTES).toBe(48);
    expect(LIGHTNING_BOLT_INSTANCE_FLOATS).toBe(12);
    expect(h.modules).toHaveLength(1);
    expect(h.modules[0].code).toContain('fn vs_main(');
    // 两条管线按目标格式建好：深度版 + 无深度版
    expect(h.pipelines).toHaveLength(2);
    const pd = h.pipelines.find((p) => p.label === 'LightningBolt.Pipeline')!;
    expect(pd.depthStencil).toEqual({ format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less' });
    expect(h.pipelines.find((p) => p.label === 'LightningBolt.PipelineNoDepth')!.depthStencil).toBeUndefined();
    expect(pd.primitive?.topology).toBe('triangle-strip');
    const target0 = Array.from(pd.fragment!.targets)[0] as GPUColorTargetState;
    expect(target0.format).toBe('bgra8unorm'); // 未下发格式 → preferredFormat
    expect(target0.blend).toEqual({
      color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
    });
    const vb = Array.from(pd.vertex!.buffers!);
    expect(vb.map((b) => [b.arrayStride, b.stepMode])).toEqual([[8, 'vertex'], [48, 'instance']]);
    expect(Array.from(vb[1].attributes!).map((a) => [a.shaderLocation, a.offset, a.format])).toEqual([
      [1, 0, 'float32x3'], [2, 12, 'float32x3'], [3, 24, 'float32'], [4, 28, 'float32'], [5, 32, 'float32x4'],
    ]);
    // 绘制：深度管线 + 绑定组 0 + 两条顶点缓冲（四角 / 实例）+ draw(4, 实例数) + end()
    expect(rec.pipeline).toEqual({ label: 'LightningBolt.Pipeline', index: h.pipelines.indexOf(pd) });
    expect(rec.bindGroup?.[0]).toBe(0);
    expect(rec.vertexBuffers.map((v) => v.slot)).toEqual([0, 1]);
    expect(rec.vertexBuffers[0].buffer).toBe(h.buffers[2]); // Corners
    expect(rec.vertexBuffers[1].buffer).toBe(h.buffers[1]); // Instances
    const inst = lastWrite(h, 'LightningBolt.Instances')!;
    expect(rec.draws).toEqual([[4, inst.length / LIGHTNING_BOLT_INSTANCE_FLOATS]]);
    expect(rec.ended).toBe(true);
    expect(inst.length % LIGHTNING_BOLT_INSTANCE_FLOATS).toBe(0);
    const nInst = inst.length / LIGHTNING_BOLT_INSTANCE_FLOATS;
    expect(nInst).toBeGreaterThan(4);
    expect(nInst).toBeLessThanOrEqual(LIGHTNING_BOLT_MAX_INSTANCES);
    expect(nInst % 2).toBe(0);
  });

  it('后置条件（UBO + 实例载荷）：viewProjRel = viewProj 但第 4 列 = [0,0,proj[14],0]；camRel = 相机相对落点的世界 ECEF 轴米坐标；w = flashLevel；视口 1280×720；实例顶点已旋到世界轴（段×{核, 辉光} 颜色 / 宽度 / 衰减）', () => {
    const h = makeHarness();
    const bolt = new LightningBolt(h.ctx, { seed: 1, autoStep: false, terrain: () => 250 });
    const cam = makeCamera(0.1);
    bolt.updateCamera(cam);
    bolt.setDepthView(() => DEPTH);
    bolt.strike({ seed: 4242, strength: 1 });
    bolt.step(0.03);
    const level = bolt.flashLevel;
    bolt.execute(makeEncoder().encoder, TARGET, 20.0);
    const u = lastWrite(h, 'LightningBolt.UBO')!;
    expect(u).toHaveLength(LIGHTNING_BOLT_UBO_FLOATS);
    const vp = cam.viewProjectionMatrix.values;
    const pm = cam.projectionMatrix.values;
    for (let i = 0; i < 12; i++) expect(u[i]).toBe(Math.fround(vp[i]));
    expect([u[12], u[13], u[14], u[15]]).toEqual([0, 0, Math.fround(pm[14]), 0]);
    expect(pm[14]).not.toBe(vp[14]); // 确实换掉了平移列
    expect(u[19]).toBeCloseTo(level, 6);
    expect(u[20]).toBe(1280); expect(u[21]).toBe(720); expect(u[22]).toBe(0); expect(u[23]).toBe(0);
    // 真机 bug 守卫（坐标系一）：camRel 是「相机相对落点的**世界 ECEF 轴**米坐标」= (cam − origin)·E，不是 ENU 投影
    const pl = (bolt as unknown as {
      _placement: {
        originEcef: readonly [number, number, number];
        camRelEnuM: readonly [number, number, number];
        basis: { east: number[]; north: number[]; up: number[] };
      };
    })._placement;
    const E = Cartographic.EARTH_SCALE;
    const camRelW = [
      (cam.position.x - pl.originEcef[0]) * E,
      (cam.position.y - pl.originEcef[1]) * E,
      (cam.position.z - pl.originEcef[2]) * E,
    ];
    expect(Math.abs(u[16] - camRelW[0])).toBeLessThan(5e-3);
    expect(Math.abs(u[17] - camRelW[1])).toBeLessThan(5e-3);
    expect(Math.abs(u[18] - camRelW[2])).toBeLessThan(5e-3);
    // 与旧的 ENU 投影值显著不同（若实现退回 ENU 轴，此断言必红）
    expect(Math.abs(u[16] - pl.camRelEnuM[0]) + Math.abs(u[17] - pl.camRelEnuM[1]) + Math.abs(u[18] - pl.camRelEnuM[2])).toBeGreaterThan(100);
    expect(Math.hypot(u[16], u[17], u[18])).toBeGreaterThan(1500);
    // 实例：每段 2 个（核：冷白 (0.92,0.96,1.0) 窄；辉光：蓝白 (0.55,0.70,1.0) 宽 ×~4.3 半宽）
    const inst = lastWrite(h, 'LightningBolt.Instances')!;
    const F = LIGHTNING_BOLT_INSTANCE_FLOATS;
    const MAIN_SEGMENTS = 2 ** 7; // 缺省 levels = 7 → 主闪 128 段；打包顺序：主闪在前，分支（宽度 ×0.82 / ×0.64）在后
    // 真机 bug 守卫（坐标系二）：实例顶点已按 placement.basis 旋到世界 ECEF 轴（米）：
    // 主闪首实例 aPos = east·pE + north·pN + up·pU = basis·startM；主闪末段 bPos = basis·endM = 0；旋转后 ≠ ENU 局部原值
    const geom = (bolt as unknown as { _geometry: LightningBoltGeometry | null })._geometry!;
    const topW = rotToWorld(pl.basis, geom.startM);
    expect(Math.abs(inst[0] - topW[0])).toBeLessThan(1e-3 * Math.max(1, Math.abs(topW[0])));
    expect(Math.abs(inst[1] - topW[1])).toBeLessThan(1e-3 * Math.max(1, Math.abs(topW[1])));
    expect(Math.abs(inst[2] - topW[2])).toBeLessThan(1e-3 * Math.max(1, Math.abs(topW[2])));
    expect(Math.abs(topW[0] - geom.startM[0]) + Math.abs(topW[1] - geom.startM[1]) + Math.abs(topW[2] - geom.startM[2])).toBeGreaterThan(100);
    const lastMainCore = (MAIN_SEGMENTS - 1) * 2 * F;
    expect(Math.abs(inst[lastMainCore + 3]) + Math.abs(inst[lastMainCore + 4]) + Math.abs(inst[lastMainCore + 5])).toBeLessThan(1e-3); // 落点 = 世界轴偏移 0
    for (let i = 0; i < inst.length; i++) expect(Number.isFinite(inst[i])).toBe(true);
    for (let k = 0; k < inst.length; k += 2 * F) {
      const mainSeg = k / (2 * F) < MAIN_SEGMENTS;
      // 核
      expect(inst[k + 8]).toBe(Math.fround(LIGHTNING_BOLT_CORE_COLOR[0]));
      expect(inst[k + 9]).toBe(Math.fround(LIGHTNING_BOLT_CORE_COLOR[1]));
      expect(inst[k + 10]).toBe(Math.fround(LIGHTNING_BOLT_CORE_COLOR[2]));
      expect(inst[k + 11]).toBe(LIGHTNING_BOLT_CORE_FALLOFF);
      if (mainSeg) expect(inst[k + 6]).toBeCloseTo(LIGHTNING_BOLT_CORE_HALF_PX, 4);
      else expect([LIGHTNING_BOLT_CORE_HALF_PX * 0.82, LIGHTNING_BOLT_CORE_HALF_PX * 0.64].some((v) => Math.abs(inst[k + 6] - v) < 1e-3)).toBe(true);
      expect(inst[k + 7]).toBeGreaterThan(0);
      expect(inst[k + 7]).toBeLessThanOrEqual(Math.fround(LIGHTNING_BOLT_CORE_GAIN)); // 实例缓冲是 f32：2.4 存成 2.4000000953674316
      // 核与辉光共享同一段端点
      for (let j = 0; j < 6; j++) expect(inst[k + F + j]).toBe(inst[k + j]);
      // 辉光
      expect(inst[k + F + 8]).toBe(Math.fround(LIGHTNING_BOLT_GLOW_COLOR[0]));
      expect(inst[k + F + 9]).toBe(Math.fround(LIGHTNING_BOLT_GLOW_COLOR[1]));
      expect(inst[k + F + 10]).toBe(Math.fround(LIGHTNING_BOLT_GLOW_COLOR[2]));
      expect(inst[k + F + 11]).toBe(LIGHTNING_BOLT_GLOW_FALLOFF);
      if (mainSeg) expect(inst[k + F + 6]).toBeCloseTo(LIGHTNING_BOLT_GLOW_HALF_PX, 4);
      else expect([LIGHTNING_BOLT_GLOW_HALF_PX * 0.82, LIGHTNING_BOLT_GLOW_HALF_PX * 0.64].some((v) => Math.abs(inst[k + F + 6] - v) < 1e-3)).toBe(true);
      expect(inst[k + F + 7]).toBeCloseTo(LIGHTNING_BOLT_GLOW_GAIN / LIGHTNING_BOLT_CORE_GAIN * inst[k + 7], 5);
      expect(inst[k + F + 7]).toBeLessThan(inst[k + 7]);
    }
    // 主闪实例（前 128 段 × 2）增益恒 = 核增益（主闪无沿枝衰减）；分支后段增益严格小于根部
    expect(inst[7]).toBeCloseTo(LIGHTNING_BOLT_CORE_GAIN, 5);
    expect(inst[F + 7]).toBeCloseTo(LIGHTNING_BOLT_GLOW_GAIN, 5);
  });

  it('转移（多帧 / 多闪段）：同一实例缓冲只上传一次；每帧只更新 UBO 且 w = flashLevel 随回击峰升高；相机移动 camRel 跟随；衰减完回到零编码；新 strike 再次上传实例', () => {
    const h = makeHarness();
    const bolt = new LightningBolt(h.ctx, { seed: 9, autoStep: false, terrain: () => 250 });
    bolt.updateCamera(makeCamera(0.1));
    bolt.setDepthView(() => DEPTH);
    bolt.strike({ seed: 31337, strength: 1 });
    const sch = (bolt as unknown as { _schedule: BoltSchedule })._schedule;
    let tPeak = 0, lvPeak = 0;
    for (let t = 0; t <= sch.durationSec; t += 0.0005) {
      const v = lightningBoltFlashLevel(sch, t, 1);
      if (v > lvPeak) { lvPeak = v; tPeak = t; }
    }
    expect(lvPeak).toBeGreaterThan(0.84);
    // 第一帧：先导上升段
    bolt.step(0.03);
    let e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 100.0);
    expect(e.passes).toHaveLength(1);
    const u1 = lastWrite(h, 'LightningBolt.UBO')!;
    expect(u1[19]).toBeLessThan(0.2);
    expect(h.writes.filter((w) => w.label === 'LightningBolt.Instances')).toHaveLength(1);
    // 推进到回击峰：UBO 的 w 升到峰值（未钳到 1 的采样值），实例缓冲不再上传
    bolt.step(tPeak - 0.03);
    expect(bolt.flashLevel).toBeCloseTo(lvPeak, 6);
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 100.016);
    expect(e.passes).toHaveLength(1);
    const u2 = lastWrite(h, 'LightningBolt.UBO')!;
    expect(u2[19]).toBeGreaterThan(u1[19] * 2);
    expect(u2[19]).toBeGreaterThan(0.8);
    expect(u2[19]).toBeCloseTo(lvPeak, 5);
    expect(h.writes.filter((w) => w.label === 'LightningBolt.Instances')).toHaveLength(1);
    expect(h.writes.filter((w) => w.label === 'LightningBolt.UBO')).toHaveLength(2);
    // 相机平移：camRel 跟随当前相机重算（闪电世界固定、实例几何不变）
    const cam2 = new Camera();
    cam2.setView({ destination: Cartesian3.fromDegrees(CAM_LON + 0.01, CAM_LAT + 0.005, CAM_ALT_M + 100), orientation: { heading: 0.2, pitch: -0.05, roll: 0 } });
    cam2.setNearOverrideM(8);
    bolt.updateCamera(cam2);
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 100.032);
    const u3 = lastWrite(h, 'LightningBolt.UBO')!;
    expect(u3[16]).not.toBe(u2[16]);
    // camRel（世界 ECEF 轴米）按新相机位置重算 = (cam2 − origin)·E（闪电落点世界固定）
    const o3 = (bolt as unknown as { _placement: { originEcef: readonly [number, number, number] } })._placement.originEcef;
    const E3 = Cartographic.EARTH_SCALE;
    const c3 = [(cam2.position.x - o3[0]) * E3, (cam2.position.y - o3[1]) * E3, (cam2.position.z - o3[2]) * E3];
    expect(Math.abs(u3[16] - c3[0])).toBeLessThan(5e-2);
    expect(Math.abs(u3[17] - c3[1])).toBeLessThan(5e-2);
    expect(Math.abs(u3[18] - c3[2])).toBeLessThan(5e-2);
    expect(Math.hypot(u3[16] - u2[16], u3[17] - u2[17], u3[18] - u2[18])).toBeGreaterThan(100);
    expect(h.writes.filter((w) => w.label === 'LightningBolt.Instances')).toHaveLength(1);
    // 推进到结束后：flashLevel = 0 → 零编码、零写入
    bolt.step(sch.durationSec);
    expect(bolt.flashLevel).toBe(0);
    const wBefore = h.writes.length;
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 100.048);
    expect(e.passes).toHaveLength(0);
    expect(h.writes.length).toBe(wBefore);
    // 新 strike：实例缓冲再次上传（新几何）
    bolt.strike({ seed: 444, strength: 1 });
    bolt.step(0.03);
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 100.064);
    expect(e.passes).toHaveLength(1);
    expect(h.writes.filter((w) => w.label === 'LightningBolt.Instances')).toHaveLength(2);
  });

  it('转移（autoStep 缺省开）：首帧 dt = 0 不推进；相邻帧 time 差推进（钳 ≤ 0.1 s）；show=false 不渲染但隐藏时钟照常推进（flashLevel 衰减归零、取消隐藏不闪旧残光）；多次步进后必然归零并停止编码', () => {
    const h = makeHarness();
    let fakeNow = 1000; // 隐藏期时钟（注入：现在 = nowSec）
    const bolt = new LightningBolt(h.ctx, { seed: 3, terrain: () => 250, nowSec: () => fakeNow }); // autoStep 缺省 true
    expect(bolt.autoStep).toBe(true);
    bolt.updateCamera(makeCamera(0.1));
    bolt.setDepthView(() => DEPTH);
    bolt.strike({ seed: 20261225, strength: 1 });
    expect(bolt.flashLevel).toBe(0);
    let e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 50.0);
    expect(e.passes).toHaveLength(0); // 首帧 dt = 0 → age 0 → 零编码
    expect(bolt.flashLevel).toBe(0);
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 50.016); // dt = 16 ms → 先导上升段
    expect(e.passes).toHaveLength(1);
    expect(bolt.flashLevel).toBeGreaterThan(0.001);
    expect(bolt.flashLevel).toBeLessThan(0.2);
    // 时间差超过上限（卡顿一大跳）：dt 钳到 0.1 s（一帧最多推进 0.1 s）
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 55.0);
    expect(e.passes).toHaveLength(1);
    expect((bolt as unknown as { _age: number })._age).toBeCloseTo(0.116, 9);
    expect(bolt.flashLevel).toBeGreaterThan(0);
    expect(BOLT_AUTO_STEP_MAX_DT).toBe(0.1);
    // show=false（D7 配合）：不渲染（零编码）但隐藏时钟照常推进 → flashLevel 继续按时间表走（不冻结）
    bolt.show = false; // 隐藏起锚 = fakeNow（1000）
    fakeNow += 0.016;
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 55.016);
    expect(e.passes).toHaveLength(0);
    expect((bolt as unknown as { _age: number })._age).toBeCloseTo(0.132, 9); // 隐藏期 16 ms 照常结算
    expect(bolt.flashLevel).toBeCloseTo(lightningBoltFlashLevel((bolt as unknown as { _schedule: BoltSchedule })._schedule, 0.132, 1), 12);
    // 隐藏状态下逐帧 +0.1 s（注入时钟同步推进）：至多 10 帧内衰减归零；隐藏期间始终零渲染
    let t = 55.016;
    let hiddenPasses = 0;
    for (let i = 0; i < 12; i++) {
      fakeNow += 0.1;
      t += 0.1;
      e = makeEncoder();
      bolt.execute(e.encoder, TARGET, t);
      hiddenPasses += e.passes.length;
    }
    expect(hiddenPasses).toBe(0);
    expect(bolt.flashLevel).toBe(0);
    // 取消隐藏：不闪旧残光（年龄已过期 → 零编码、零写入；首帧 dt=0 不把隐藏时长重算）
    bolt.show = true;
    const wHidden = h.writes.length;
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, t + 0.016);
    expect(e.passes).toHaveLength(0);
    expect(h.writes.length).toBe(wHidden);
    // 恢复可见后的新 strike 照常渲染（活性）
    bolt.strike({ seed: 777, strength: 1 });
    bolt.step(0.03);
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, t + 0.032);
    expect(e.passes).toHaveLength(1);
    expect(BOLT_AUTO_STEP_MAX_DT).toBe(0.1);
  });

  it('转移（D7 配合）：show=false 期间时间表不冻结 —— 即使 EffectManager 因 show=false 跳过 execute，读 flashLevel 也按隐藏时钟推进：从最后一道回击峰值起单调衰减到 0、全程零编码零写入；隐藏中再次 strike 亦升起后衰减归零、重新显示不闪旧残光', () => {
    const h = makeHarness();
    let fakeNow = 500; // 隐藏期时钟（注入 nowSec；模拟真实时钟随帧流逝）
    const bolt = new LightningBolt(h.ctx, { seed: 5, terrain: () => 250, nowSec: () => fakeNow }); // autoStep 缺省 true
    bolt.updateCamera(makeCamera(0.1));
    bolt.setDepthView(() => DEPTH);
    bolt.strike({ seed: 20261225, strength: 1 });
    const sch = (bolt as unknown as { _schedule: BoltSchedule })._schedule;
    const last = sch.strokes[sch.strokes.length - 1];
    // 手动推进到最后一道回击峰值刚过：此后所有道的包络都处于衰减段 → 和值单调不增
    bolt.step(last.t0 + last.attack + 0.0005);
    const lv0 = bolt.flashLevel;
    expect(lv0).toBeGreaterThan(0);
    expect(lv0).toBeCloseTo(lightningBoltFlashLevel(sch, last.t0 + last.attack + 0.0005, 1), 12);
    bolt.show = false; // 隐藏起锚 = fakeNow（500）
    const writes0 = h.writes.length;
    // 首帧（时钟未走）：隐藏零编码、flashLevel 不动
    let t = 70.0;
    let e = makeEncoder();
    bolt.execute(e.encoder, TARGET, t);
    expect(e.passes).toHaveLength(0);
    expect(bolt.flashLevel).toBeCloseTo(lv0, 12);
    // 逐帧 +0.05 s（fakeNow 推进）：偶数帧执行隐藏 execute（零编码）后再读，奇数帧**只读 flashLevel（模拟 EffectManager 跳过 execute）**；
    // 两种路径共用同一隐藏时钟锚点 → 轨迹一致：单调不增、与纯函数同轨迹、最终归零；隐藏期间零编码 / 零写入 / 不建 GPU 资源
    let prev = bolt.flashLevel;
    let sawDecay = 0;
    let frames = 0;
    const ageBase = last.t0 + last.attack + 0.0005;
    for (let i = 0; i < 16; i++) {
      fakeNow += 0.05;
      t += 0.05;
      if (i % 2 === 0) {
        e = makeEncoder();
        bolt.execute(e.encoder, TARGET, t);
        expect(e.passes).toHaveLength(0);
      }
      const lv = bolt.flashLevel;
      // 同帧 execute + getter 不得重复计时：读两次值相同
      expect(bolt.flashLevel).toBe(lv);
      expect(lv).toBeLessThanOrEqual(prev + 1e-12);
      expect(lv).toBeLessThanOrEqual(lv0 + 1e-12);
      if (lv < prev - 1e-9) sawDecay++;
      const age = (bolt as unknown as { _age: number })._age;
      if (age >= 0) {
        expect(age).toBeCloseTo(ageBase + (i + 1) * 0.05, 9);
        expect(lv).toBeCloseTo(lightningBoltFlashLevel(sch, age, 1), 12);
      }
      prev = lv;
      frames++;
    }
    expect(sawDecay).toBeGreaterThanOrEqual(2);
    expect(frames).toBe(16);
    expect(bolt.flashLevel).toBe(0);
    expect(h.writes.length).toBe(writes0);
    expect(h.buffers).toHaveLength(0); // 隐藏期间从未 prepare
    // 隐藏中再次 strike：宿主每帧只读 flashLevel（不调 execute）也能看到先导 / 回击升起并衰减归零（不会冻结）
    bolt.strike({ seed: 4242, strength: 1 });
    expect(bolt.flashLevel).toBe(0);
    let hiddenPasses = 0;
    let hiddenPeak = 0;
    let hiddenPrev = 0;
    let hiddenMono = true;
    const hsch = (bolt as unknown as { _schedule: BoltSchedule })._schedule;
    for (let i = 0; i < 12; i++) {
      fakeNow += 0.05;
      t += 0.05;
      if (i % 3 === 0) {
        e = makeEncoder();
        bolt.execute(e.encoder, TARGET, t); // 隐藏 execute：零编码
        hiddenPasses += e.passes.length;
      }
      const lv = bolt.flashLevel;
      hiddenPeak = Math.max(hiddenPeak, lv);
      // i ≥ 8（0.45 s 后）各道包络都过峰，之后只降不升
      if (i >= 9 && lv > hiddenPrev + 1e-12) hiddenMono = false;
      hiddenPrev = lv;
    }
    expect(hiddenPasses).toBe(0);
    expect(hiddenPeak).toBeGreaterThan(0.05); // 确实在隐藏中升起过（时间表在走）
    expect(hiddenMono).toBe(true);
    expect(bolt.flashLevel).toBe(0);
    expect(hsch.durationSec).toBeLessThanOrEqual(0.6);
    expect(h.writes.length).toBe(writes0);
    // 重新显示：无旧残光（零编码、零写入）；随后新 strike 才出 pass
    bolt.show = true;
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, t + 0.016);
    expect(e.passes).toHaveLength(0);
    expect(h.writes.length).toBe(writes0);
    bolt.strike({ seed: 31415, strength: 1 });
    bolt.step(0.03);
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, t + 0.032);
    expect(e.passes).toHaveLength(1);
    expect(h.buffers).toHaveLength(3); // 可见后才惰性 prepare
  });

  it('状态 → 转移（深度 / 视口 / 目标格式）：无深度 → 无深度管线且无 depthStencilAttachment；直接视图 / getter 切换；resize 更新视口并清直接视图缓存；setTargetFormat 同格式幂等、换格式下一帧重建两条管线', () => {
    const h = makeHarness();
    const bolt = new LightningBolt(h.ctx, { seed: 1, autoStep: false, terrain: () => 250 });
    bolt.updateCamera(makeCamera(0.1));
    bolt.setDepthView(null);
    bolt.strike({ seed: 7, strength: 1 });
    bolt.step(0.03);
    // ① 无深度视图 → 无深度管线、无深度附件（仍可见，但不受地形遮挡）
    let e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 30.0);
    expect(e.passes).toHaveLength(1);
    expect(e.passes[0].desc.depthStencilAttachment).toBeUndefined();
    expect(e.passes[0].pipeline?.label).toBe('LightningBolt.PipelineNoDepth');
    expect(h.pipelines.map((p) => p.label)).toEqual(['LightningBolt.Pipeline', 'LightningBolt.PipelineNoDepth']);
    // ② 直接给视图
    bolt.setDepthView(DEPTH);
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 30.016);
    expect(e.passes[0].desc.depthStencilAttachment).toEqual({ view: DEPTH, depthReadOnly: true });
    expect(e.passes[0].pipeline?.label).toBe('LightningBolt.Pipeline');
    // ③ resize：视口更新 + 直接视图缓存作废（G-Buffer 深度纹理已重建）→ 回到无深度管线
    bolt.resize(640, 360);
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 30.032);
    expect(e.passes[0].desc.depthStencilAttachment).toBeUndefined();
    let u = lastWrite(h, 'LightningBolt.UBO')!;
    expect([u[20], u[21]]).toEqual([640, 360]);
    // ④ getter：每帧解析（抗 resize）；返回 null → 无深度；返回视图 → 深度
    let cur: GPUTextureView | null = null;
    bolt.setDepthView(() => cur);
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 30.048);
    expect(e.passes[0].desc.depthStencilAttachment).toBeUndefined();
    cur = DEPTH;
    bolt.resize(1280, 720);
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 30.064);
    expect(e.passes[0].desc.depthStencilAttachment?.view).toBe(DEPTH);
    u = lastWrite(h, 'LightningBolt.UBO')!;
    expect([u[20], u[21]]).toEqual([1280, 720]);
    // ⑤ setTargetFormat：同格式（= preferredFormat）幂等；换 rgba16float → 本身不建管线，下一帧 execute 重建两条
    const nP = h.pipelines.length;
    bolt.setTargetFormat('bgra8unorm');
    bolt.execute(makeEncoder().encoder, TARGET, 30.08);
    expect(h.pipelines.length).toBe(nP);
    bolt.setTargetFormat('rgba16float');
    expect(h.pipelines.length).toBe(nP);
    e = makeEncoder();
    bolt.execute(e.encoder, TARGET, 30.096);
    expect(h.pipelines.length).toBe(nP + 2);
    const fresh = h.pipelines.slice(nP);
    expect(fresh.map((p) => p.label)).toEqual(['LightningBolt.Pipeline', 'LightningBolt.PipelineNoDepth']);
    for (const p of fresh) expect((Array.from(p.fragment!.targets)[0] as GPUColorTargetState).format).toBe('rgba16float');
    expect(e.passes[0].pipeline?.label).toBe('LightningBolt.Pipeline');
    expect((e.passes[0].pipeline as unknown as { index: number }).index).toBe(nP); // 新格式管线生效
    // 再写一次同格式 → 幂等
    bolt.setTargetFormat('rgba16float');
    bolt.execute(makeEncoder().encoder, TARGET, 30.112);
    expect(h.pipelines.length).toBe(nP + 2);
    // 切回链格式再建一次
    bolt.setTargetFormat('bgra8unorm');
    bolt.execute(makeEncoder().encoder, TARGET, 30.128);
    expect(h.pipelines.length).toBe(nP + 4);
  });

  it('后置条件：destroy 幂等——释放全部缓冲、复位状态；之后 strike 不回调不生成，execute / prepare / step / setTargetFormat / updateCamera / resize / setDepthView 均安全空操作零编码', () => {
    const h = makeHarness();
    const bolt = new LightningBolt(h.ctx, { seed: 1, autoStep: false, terrain: () => 250 });
    bolt.updateCamera(makeCamera(0.1));
    bolt.setDepthView(() => DEPTH);
    const events: LightningStrikeEvent[] = [];
    bolt.onStrike = (ev) => events.push(ev);
    bolt.strike({ seed: 8, strength: 1 });
    bolt.step(0.03);
    const e0 = makeEncoder();
    bolt.execute(e0.encoder, TARGET, 40.0);
    expect(e0.passes).toHaveLength(1);
    expect(bolt.lastStrikeOriginEcef).not.toBeNull();
    expect(h.buffers).toHaveLength(3);
    bolt.destroy();
    expect(h.buffers.every((b) => b.destroyed)).toBe(true);
    expect(() => bolt.destroy()).not.toThrow(); // 幂等
    expect(bolt.lastStrikeOriginEcef).toBeNull();
    expect(bolt.flashLevel).toBe(0);
    expect(() => bolt.setTargetFormat('rgba16float')).not.toThrow();
    expect(() => bolt.setDepthView(DEPTH)).not.toThrow();
    expect(() => bolt.resize(800, 600)).not.toThrow();
    expect(() => bolt.updateCamera(makeCamera(0.1))).not.toThrow();
    expect(() => bolt.step(0.02)).not.toThrow();
    expect(() => bolt.prepare()).not.toThrow();
    bolt.show = true;
    const w = h.writes.length;
    const nP = h.pipelines.length;
    const e1 = makeEncoder();
    expect(() => bolt.execute(e1.encoder, TARGET, 40.016)).not.toThrow();
    expect(e1.passes).toHaveLength(0);
    bolt.strike({ seed: 9, strength: 1 }); // destroy 后不生成几何、不回调
    expect(events).toHaveLength(1);
    const e2 = makeEncoder();
    bolt.execute(e2.encoder, TARGET, 40.032);
    expect(e2.passes).toHaveLength(0);
    expect(h.writes.length).toBe(w);
    expect(h.pipelines.length).toBe(nP);
    expect(h.buffers.every((b) => b.destroyed)).toBe(true);
  });
});

describe('源码守卫 — 条带常量钉值 / WGSL（无递归、无三元、仅 vec4 成员、整数数组长度）/ 只读深度 / 协议', () => {
  it('不变量：条带常量——核冷白 (0.92,0.96,1.0) FWHM 2–3 px；辉光蓝白 (0.55,0.70,1.0) FWHM ≈ ×6 核宽、低增益；打包实例数 = 段数 × 2、分支沿枝衰减', () => {
    expect(Array.from(LIGHTNING_BOLT_CORE_COLOR)).toEqual([0.92, 0.96, 1.0]);
    expect(Array.from(LIGHTNING_BOLT_GLOW_COLOR)).toEqual([0.55, 0.70, 1.0]);
    const fwhm = (half: number, k: number): number => 2 * half * Math.sqrt(Math.log(2) / k);
    const core = fwhm(LIGHTNING_BOLT_CORE_HALF_PX, LIGHTNING_BOLT_CORE_FALLOFF);
    const glow = fwhm(LIGHTNING_BOLT_GLOW_HALF_PX, LIGHTNING_BOLT_GLOW_FALLOFF);
    expect(core).toBeGreaterThanOrEqual(2);
    expect(core).toBeLessThanOrEqual(3);
    expect(glow).toBeGreaterThan(12);
    expect(glow / core).toBeGreaterThan(5.5);
    expect(glow / core).toBeLessThan(6.7);
    expect(LIGHTNING_BOLT_GLOW_GAIN).toBeLessThan(LIGHTNING_BOLT_CORE_GAIN * 0.3); // 外晕低 alpha / 低增益
    expect(LIGHTNING_BOLT_GLOW_GAIN).toBeGreaterThan(0);
    expect(LIGHTNING_BOLT_GLOW_COLOR[2]).toBeGreaterThan(LIGHTNING_BOLT_GLOW_COLOR[1]); // 蓝白：B > G > R
    expect(LIGHTNING_BOLT_GLOW_COLOR[1]).toBeGreaterThan(LIGHTNING_BOLT_GLOW_COLOR[0]);
    expect(LIGHTNING_BOLT_MAX_INSTANCES).toBe(8192);
    const g: LightningBoltGeometry = generateLightningBolt(123);
    const packed = buildLightningBoltInstances(g);
    expect(packed.count).toBe(g.segmentCount * 2);
    expect(packed.instances.length).toBe(packed.count * LIGHTNING_BOLT_INSTANCE_FLOATS);
    expect(packed.count).toBeLessThanOrEqual(LIGHTNING_BOLT_MAX_INSTANCES);
    // 一级分支沿枝衰减：首段增益 > 末段增益（约 1 − 0.45 = 0.55 倍）
    let firstBranch = -1;
    for (let b = 0; b < g.branches.length; b++) if (g.branches[b].level === 1) { firstBranch = b; break; }
    expect(firstBranch).toBeGreaterThan(0);
    let startSeg = 0;
    for (let b = 0; b < firstBranch; b++) startSeg += g.branches[b].points.length / 3 - 1;
    const segB = g.branches[firstBranch].points.length / 3 - 1;
    const F = LIGHTNING_BOLT_INSTANCE_FLOATS;
    const gainRoot = packed.instances[(startSeg * 2) * F + 7];
    const gainTip = packed.instances[((startSeg + segB - 1) * 2) * F + 7];
    expect(gainRoot).toBeGreaterThan(gainTip);
    expect(gainTip / gainRoot).toBeGreaterThan(0.4);
    expect(gainTip / gainRoot).toBeLessThan(0.7);
    expect(BOLT_BRANCH_TIP_FADE).toBe(0.45);
    expect(BOLT_WIDTH_SCALE_BY_LEVEL).toEqual([1.0, 0.82, 0.64]);
    // 实例上限钳制：超长几何（levels 10 + 4 一级 + 4 二级）仍不超过 LIGHTNING_BOLT_MAX_INSTANCES
    const huge = generateLightningBolt(5, { levels: 10, branches: 4, secondary: 4, branchLevels: 8 });
    const packedHuge = buildLightningBoltInstances(huge);
    expect(packedHuge.count).toBeLessThanOrEqual(LIGHTNING_BOLT_MAX_INSTANCES);
    expect(packedHuge.instances.length).toBe(packedHuge.count * F);
  });

  it('源码守卫（WGSL）：uniform 结构恰 3 成员且只含 mat4x4 / vec4；struct 与 var<uniform> 同模板；无递归；无三元；无保留字；无数组（数组长度必须整数字面量）', () => {
    const shader = LIGHTNING_BOLT_SHADER;
    const code = shader.replace(/\/\/[^\n]*/g, '');
    const structBody = /struct\s+BoltUniforms\s*\{([\s\S]*?)\}/.exec(code)![1];
    const members = structBody.split(',').map((s) => s.trim()).filter((s) => s.length > 0);
    expect(members).toHaveLength(3);
    expect(members[0]).toMatch(/^viewProjRel\s*:\s*mat4x4<f32>$/);
    expect(members[1]).toMatch(/^camRel\s*:\s*vec4<f32>$/);
    expect(members[2]).toMatch(/^viewport\s*:\s*vec4<f32>$/);
    expect(members.every((m) => /:\s*(vec4|mat4x4)<f32>$/.test(m))).toBe(true);
    expect(shader).toContain('@group(0) @binding(0) var<uniform> bolt : BoltUniforms;');
    expect(shader.indexOf('struct BoltUniforms')).toBeLessThan(shader.indexOf('var<uniform> bolt : BoltUniforms;'));
    expect(LIGHTNING_BOLT_UBO_FLOATS * 4).toBe(LIGHTNING_BOLT_UBO_BYTES);
    // 无三元（WGSL 用 select）
    expect(shader).not.toContain('?');
    // 无递归：入口函数体不得调用自身（WGSL 禁递归 → 中点位移在 CPU）
    const names: string[] = [];
    for (const m of shader.matchAll(/fn\s+(\w+)\s*\(/g)) names.push(m[1]);
    expect(names).toEqual(['vs_main', 'fs_main']);
    for (const name of names) {
      const at = shader.indexOf(`fn ${name}(`);
      const bodyStart = shader.indexOf('{', at); // 跳过函数签名（声明行本身不算自调用）
      const end = shader.indexOf('\n}', at);
      expect(bodyStart).toBeGreaterThan(at);
      const body = shader.slice(bodyStart + 1, end);
      expect(body.length, `${name} 函数体非空`).toBeGreaterThan(10);
      expect(body, `${name} 不得递归`).not.toMatch(new RegExp(`\\b${name}\\s*\\(`));
    }
    // 保留字（WGSL 保留 / 本项目真机踩过的 active / ref / filter / sample …）
    for (const kw of ['active', 'ref', 'filter', 'sample', 'common', 'partial', 'target', 'inline', 'resource']) {
      expect(code, `保留字 ${kw}`).not.toMatch(new RegExp(`\\b${kw}\\b`));
    }
    // 数组长度必须是整数字面量：当前条带 shader 不需要任何 array（四角走顶点缓冲）→ 若出现 array< 必须带整数字面量长度
    const arrays = [...code.matchAll(/array</g)].length;
    const literal = [...code.matchAll(/array<\s*\w+(?:<[^>]+>)?\s*,\s*\d+\s*>/g)].length;
    expect(literal).toBe(arrays);
    // 入口 / IO 属性：位置 + 插值 location 齐全；读取相机相对投影与发光强度
    expect(shader).toContain('@builtin(position) pos : vec4<f32>');
    expect(shader).toContain('@location(0) across : f32');
    expect(shader).toContain('fn fs_main(in: BoltOut) -> @location(0) vec4<f32>');
    expect(shader).toContain('let relA = (aPos - camRel) / BOLT_EARTH_SCALE_M;');
    expect(shader).toContain('let relB = (bPos - camRel) / BOLT_EARTH_SCALE_M;');
    expect(shader).toContain('let clipA = bolt.viewProjRel * vec4<f32>(relA, 1.0);');
    expect(shader).toContain('let clipB = bolt.viewProjRel * vec4<f32>(relB, 1.0);');
    expect(shader).not.toContain('vec4<f32>(aPos - camRel, 1.0)'); // 米不得直接进 viewProjRel（归一化单位换算不可省）
    // 归一化换算常量：TS 导出 = WGSL 同名 const = 地球半径（米）
    expect(shader).toContain('const BOLT_EARTH_SCALE_M: f32 = 6378137.0;');
    expect(LIGHTNING_BOLT_EARTH_SCALE_M).toBe(6378137);
    expect(LIGHTNING_BOLT_EARTH_SCALE_M).toBe(Cartographic.EARTH_SCALE);
    expect(shaderSrc).toContain('export const LIGHTNING_BOLT_EARTH_SCALE_M = 6378137;');
    // 近平面夹取阈值 epsW（**归一化 ECEF 单位**，不是米！真机真凶）：TS 导出 = WGSL 同名 const = 1e-8（≈0.064 m），
    // 必须远小于 km 级闪电的 clip.w（~1.6e-4–8.7e-4）；旧值 1e-3（= 6378 m）会把每个端点判到近平面后 → 整条退化成屏外。
    expect(shader).toContain('const BOLT_CLIP_EPS_W: f32 = 1e-8;');
    expect(shader).toContain('let epsW = BOLT_CLIP_EPS_W;');
    expect(shader).not.toContain('let epsW = 1e-3;');
    expect(shaderSrc).toContain('export const LIGHTNING_BOLT_CLIP_EPS_W = 1e-8;');
    expect(LIGHTNING_BOLT_CLIP_EPS_W).toBe(1e-8);
    expect(LIGHTNING_BOLT_CLIP_EPS_W).toBeGreaterThan(0);
    expect(LIGHTNING_BOLT_CLIP_EPS_W).toBeLessThan(1e-6); // 上界：不许回到 1e-3 量级
    expect(LIGHTNING_BOLT_CLIP_EPS_W * LIGHTNING_BOLT_EARTH_SCALE_M).toBeLessThan(1); // ≈ 0.064 m，低于相机 near（0.5–2.5 m）
    expect(shader).toContain('let behindA = clipA.w <= epsW;');
    expect(shader).toContain('let behindB = clipB.w <= epsW;');
    expect(shader).toContain('let k = profile * in.tint.a * bolt.camRel.w;');
    expect(shader).toContain('select(0.0, tNear, behindA)');
    expect(shader).toContain('select(1.0, tNear, behindB)');
    // 无裸 textureSample / discard（本 shader 不采样纹理）
    expect(code).not.toMatch(/\bdiscard\b/);
    expect(code).not.toContain('textureSample');
  });

  it('源码守卫：effect 不声明 taaLayer（缺省 post 层）；只读深度附件只写 { view, depthReadOnly: true }、绝不写 depthLoadOp / depthStoreOp；不 import WeatherFx / 不碰 LightningEffect 的 rng；无 TODO / 调试残留', () => {
    expect(boltSrc).not.toMatch(/taaLayer\s*=/);
    expect(boltSrc).toContain('depthReadOnly: true');
    expect(boltSrc).toContain('depthWriteEnabled: false');
    expect(boltSrc).toContain("depthCompare: 'less'");
    expect(boltSrc).not.toMatch(/depthLoadOp\s*:/);
    expect(boltSrc).not.toMatch(/depthStoreOp\s*:/);
    expect(boltSrc).toMatch(/setTargetFormat\s*\(\s*format\s*:\s*GPUTextureFormat\s*\)\s*:\s*void/);
    expect(boltSrc).not.toMatch(/from\s+['"][^'"]*WeatherFx['"]/);
    expect(boltSrc).not.toMatch(/LightningEffect\s*[.(]/);
    expect(shaderSrc).toContain('export const LIGHTNING_BOLT_UBO_BYTES = 96;');
    expect(shaderSrc).toContain('export const LIGHTNING_BOLT_INSTANCE_BYTES = 48;');
    for (const [name, src] of [['LightningBolt.ts', boltSrc], ['LightningBoltShader.ts', shaderSrc]] as const) {
      expect(src, name).not.toMatch(/\b(TODO|FIXME|HACK|XXX|debugger)\b/);
      expect(src, name).not.toMatch(/console\.log\s*\(/);
    }
  });
});

/**
 * 投影回归（W6 真机阻断 bug；先红后绿）：
 *  - 根因一（坐标轴）：几何点是落点局部 ENU 分量，viewProjRel 是相机世界矩阵（ECEF 轴）→ 必须用 placement.basis 旋到世界轴
 *    `pW = east·pE + north·pN + up·pU`，UBO camRel 同系 = (cam − origin)·E；两边都留在 ENU 轴会被投到相机背后（w < 0）。
 *  - 根因二（单位）：相机矩阵按归一化 ECEF 标定（col3 常量 B 是归一化单位）→ 米偏移进矩阵前必须 ÷ EARTH_SCALE；
 *    直接喂米时 x/y 比值不变但 z_ndc ≈ far/(far − near) = 1.000025 > 1 → 整条被远平面裁掉（真机：只见闪白、不见折线）。
 * 六属性：后置条件（NDC ∈ 视锥：w > 0、|x|,|y| ≤ 1、z ∈ [0,1]）；不变量（旋转保长、省略 basis 原样输出）；前置条件（真实 Camera 机位）。
 */
describe('投影回归（真机 bug）：真实 Camera + 真实东北天基 → 旋转 + 归一化后 NDC 落在视锥内；未旋转 / 未归一化的旧写法落视锥外', () => {
  it('buildLightningBoltInstances(geometry, basis)：旋转 = basis·p（世界 ECEF 轴米）、保长、省略 basis 原样 ENU（旧调用兼容）', () => {
    const cam = makeCamera(0.1, -0.55, 4000);
    const basis = enuBasisFromNormalizedEcef(cam.position.x, cam.position.y, cam.position.z);
    const g = generateLightningBolt(77, { heightM: 1200 });
    const local = buildLightningBoltInstances(g);
    const world = buildLightningBoltInstances(g, basis);
    expect(world.count).toBe(local.count);
    expect(world.instances.length).toBe(local.instances.length);
    // 省略 basis：局部 ENU 原值（首顶点 = startM）
    expect(local.instances[0]).toBe(Math.fround(g.startM[0]));
    expect(local.instances[1]).toBe(Math.fround(g.startM[1]));
    expect(local.instances[2]).toBe(Math.fround(g.startM[2]));
    // 主闪首顶点 + 某分支顶点：旋转结果 = east·pE + north·pN + up·pU
    for (const k of [0, Math.floor(local.count / 2) * LIGHTNING_BOLT_INSTANCE_FLOATS]) {
      const pLocal: [number, number, number] = [local.instances[k], local.instances[k + 1], local.instances[k + 2]];
      const exp = rotToWorld(basis, [local.instances[k], local.instances[k + 1], local.instances[k + 2]]);
      for (let c = 0; c < 3; c++) expect(Math.abs(world.instances[k + c] - exp[c])).toBeLessThan(2e-3 * Math.max(1, Math.abs(exp[c])));
      // 保长（正交基）
      const l0 = Math.hypot(pLocal[0], pLocal[1], pLocal[2]);
      const l1 = Math.hypot(world.instances[k], world.instances[k + 1], world.instances[k + 2]);
      expect(Math.abs(l1 - l0)).toBeLessThan(1e-3 * Math.max(1, l0));
    }
    // 世界轴 ≠ 局部 ENU 分量（非单位 / 非对齐基）
    expect(Math.abs(world.instances[0] - local.instances[0]) + Math.abs(world.instances[1] - local.instances[1]) + Math.abs(world.instances[2] - local.instances[2])).toBeGreaterThan(100);
    // 非位置字段（宽度 / 增益 / 颜色 / 衰减）与是否旋转无关
    expect(world.instances[6]).toBe(local.instances[6]);
    expect(world.instances[7]).toBe(local.instances[7]);
    expect(world.instances[11]).toBe(local.instances[11]);
  });

  it('后置条件（真机论断言）：3 组真实机位下，实例缓冲里的主闪顶 / 底与全部 129 个主闪顶点经 viewProjRel 投影 NDC 全在视锥内（z ≈ 0.998 < 1）；旧写法一（ENU 未旋转）w < 0、旧写法二（旋转但米直喂）z > 1 均落视锥外', () => {
    let cases = 0;
    for (const [heading, pitch, altM] of [[0.1, -0.55, 4000], [0.9, -0.45, 3500], [-0.6, -0.6, 4200]] as const) {
      const cam = makeCamera(heading, pitch, altM);
      const pl = placeLightningStrike(cam, () => 0.5, { terrain: () => 0, bottomM: 1000 });
      expect(pl, `placement h=${heading}`).not.toBeNull();
      const g = generateLightningBolt(4242, { heightM: pl!.heightM });
      const E = Cartographic.EARTH_SCALE;
      const origin = pl!.originEcef;
      const camRelW = [(cam.position.x - origin[0]) * E, (cam.position.y - origin[1]) * E, (cam.position.z - origin[2]) * E];
      // 与 LightningBolt.execute 同式构造 viewProjRel：viewProj 平移列换成投影矩阵自己的第 4 列 (0,0,B,0)
      const vp = cam.viewProjectionMatrix.values;
      const pm = cam.projectionMatrix.values;
      const M = Array.from(vp);
      M[12] = 0; M[13] = 0; M[14] = pm[14]; M[15] = 0;
      // strike 实际会上传的实例缓冲（已旋转到世界轴、米）
      const packed = buildLightningBoltInstances(g, pl!.basis);
      const F = LIGHTNING_BOLT_INSTANCE_FLOATS;
      const mainInstances = 2 ** g.levels * 2;
      const top = [packed.instances[0], packed.instances[1], packed.instances[2]];
      const lastMainCore = (2 ** g.levels - 1) * 2 * F;
      const bot = [packed.instances[lastMainCore + 3], packed.instances[lastMainCore + 4], packed.instances[lastMainCore + 5]];
      const nTop = projectRelWorld(M, top, camRelW);
      const nBot = projectRelWorld(M, bot, camRelW);
      expect(inViewFrustum(nTop), `h=${heading} top ndc ${nTop}`).toBe(true);
      expect(inViewFrustum(nBot), `h=${heading} bot ndc ${nBot}`).toBe(true);
      expect(nTop[2]).toBeGreaterThan(0.99); // 5 km 量级在深度域接近 1，但必须 < 1（在远平面之内）
      expect(nTop[2]).toBeLessThan(1);
      expect(nBot[2]).toBeLessThan(1);
      // 整条主闪：全部 128 段的两个端点 NDC 都在视锥内（该机位整条闪电入画）
      for (let k = 0; k < mainInstances * F; k += 2 * F) {
        const a = [packed.instances[k], packed.instances[k + 1], packed.instances[k + 2]];
        const b = [packed.instances[k + 3], packed.instances[k + 4], packed.instances[k + 5]];
        expect(inViewFrustum(projectRelWorld(M, a, camRelW)), `h=${heading} a@${k}`).toBe(true);
        expect(inViewFrustum(projectRelWorld(M, b, camRelW)), `h=${heading} b@${k}`).toBe(true);
      }
      // epsW 回归（真机真凶，先红后绿）：**全部**实例端点的 clip.w 必须 > BOLT_CLIP_EPS_W（归一化 ECEF 单位），
      // 且这些 km 级距离的 clip.w 全在旧阈值 1e-3（= 6378 m）之下 —— 旧 epsW 会把每个端点判成「在近平面之后」，
      // 实例退化为 vec4(0,0,2,1) 被裁掉：pass / draw 照常、零报错、零像素。同时 ≥ 90% 端点 NDC 落在视锥内（实测 100%）。
      let endpoints = 0, inCount = 0, belowOldEps = 0;
      for (let k = 0; k < packed.count * F; k += F) {
        for (const off of [0, 3]) {
          const p = [packed.instances[k + off], packed.instances[k + off + 1], packed.instances[k + off + 2]];
          const nn = projectRelWorld(M, p, camRelW);
          endpoints++;
          expect(nn[3], `h=${heading} clip.w=${nn[3]} 必须 > epsW`).toBeGreaterThan(LIGHTNING_BOLT_CLIP_EPS_W);
          if (nn[3] <= 1e-3) belowOldEps++;
          if (inViewFrustum(nn)) inCount++;
        }
      }
      expect(endpoints).toBe(packed.count * 2);
      expect(endpoints).toBeGreaterThan(500);
      expect(inCount / endpoints).toBeGreaterThanOrEqual(0.9);
      expect(belowOldEps).toBe(endpoints); // 旧 epsW=1e-3 时全部端点被误判 → 这条守卫能先红后绿
      // 旧写法一（未修根因一）：ENU 局部点 − ENU camRel 直投 viewProjRel → 整条在相机背后（w < 0），绝不可能可见
      const oldTop = projectRelRaw(M, [g.startM[0] - pl!.camRelEnuM[0], g.startM[1] - pl!.camRelEnuM[1], g.startM[2] - pl!.camRelEnuM[2]]);
      const oldBot = projectRelRaw(M, [g.endM[0] - pl!.camRelEnuM[0], g.endM[1] - pl!.camRelEnuM[1], g.endM[2] - pl!.camRelEnuM[2]]);
      expect(inViewFrustum(oldTop) || inViewFrustum(oldBot), `h=${heading} 未旋转旧写法竟在视锥内`).toBe(false);
      expect(oldTop[3]).toBeLessThan(0);
      expect(oldBot[3]).toBeLessThan(0);
      // 旧写法二（只修根因一、没修根因二）：旋转后的世界轴米直接进 viewProjRel → z_ndc = 1.000025 > 1（被远平面裁掉）
      const meterTop = projectRelRaw(M, [top[0] - camRelW[0], top[1] - camRelW[1], top[2] - camRelW[2]]);
      expect(meterTop[2]).toBeGreaterThan(1);
      expect(inViewFrustum(meterTop)).toBe(false);
      cases++;
    }
    expect(cases).toBe(3);
  });
});

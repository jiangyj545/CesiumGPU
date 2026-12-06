import { beforeAll, describe, expect, it } from 'vitest';
import {
  DEBRIS_FLOW_DEFAULTS,
  DebrisFlowGpu,
  buildDebrisFlowScenario,
  compareSnapshots,
  computeSlopeTan,
  createDebrisFlow,
  createValleyDem,
  hydrographValue,
  inflowWindow,
  parseDebrisFlowReadback,
  packDebrisFlowUniform,
  readback,
  runDebrisFlow,
  stepDebrisFlow,
  summarizeDebrisFlow,
  validateSource,
  type DebrisFlowState,
} from '../../src/analysis/DebrisFlowErosion';
import {
  DEBRIS_FLOW_CFL_WGSL,
  DEBRIS_FLOW_FLUX_WGSL,
  DEBRIS_FLOW_MAX_HYDRO_POINTS,
  DEBRIS_FLOW_UNIFORM_BYTES,
  DEBRIS_FLOW_UNIFORM_VECS,
  DEBRIS_FLOW_UPDATE_WGSL,
} from '../../src/shaders/DebrisFlowShader';
import type { Context } from '../../src/renderer/Context';
import {
  blankWgslComments,
  collectWgslDefs,
  isRuleSensitive,
  ruleSensitivity,
  structDef,
} from '../shaders/wgslUniformLayout';

/**
 * 包 J —— GPU 泥石流侵蚀：CPU 参考实现（守恒 / 确定性 / CFL / 干湿 / 侵蚀淤积 / 入参校验）、
 * 示例 DEM 与场景、WGSL 守卫（compute 入口 IO 属性 / storage 绑定数 / UBO 全 vec4）、
 * 记录型假 device 下 DebrisFlowGpu 的构造 / step / readback / destroy（范式同 tests/cfdGeoSlice.spec.ts）。
 */

const STAGE_COMPUTE = 4;
const BUF_MAP_READ = 0x01;
const BUF_COPY_SRC = 0x04;
const BUF_COPY_DST = 0x08;
const BUF_UNIFORM = 0x40;
const BUF_STORAGE = 0x80;
const BUF_QUERY_RESOLVE = 0x100;
const TEX_TEXTURE_BINDING = 0x04;
const TEX_STORAGE_BINDING = 0x08;

beforeAll(() => {
  const g = globalThis as Record<string, unknown>;
  g.GPUBufferUsage ??= { MAP_READ: BUF_MAP_READ, MAP_WRITE: 0x02, COPY_SRC: BUF_COPY_SRC, COPY_DST: BUF_COPY_DST, INDEX: 0x10, VERTEX: 0x20, UNIFORM: BUF_UNIFORM, STORAGE: BUF_STORAGE, QUERY_RESOLVE: BUF_QUERY_RESOLVE, INDIRECT: 0x200 };
  g.GPUTextureUsage ??= { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: TEX_TEXTURE_BINDING, STORAGE_BINDING: TEX_STORAGE_BINDING, RENDER_ATTACHMENT: 0x10 };
  g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: STAGE_COMPUTE };
  g.GPUMapMode ??= { READ: 1, WRITE: 2 };
});

// ── 测试用地形 ────────────────────────────────────────────────────────────────

/** 向北下倾的平面（y 越大床面越低），可叠 V 形横断面；行 0 = 南。 */
function slopedPlane(nx: number, ny: number, dx: number, slope: number, cross = 0): Float64Array<ArrayBuffer> {
  const dem = new Float64Array(new ArrayBuffer(nx * ny * 8));
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) dem[y * nx + x] = 100 - y * dx * slope + Math.abs(x - nx / 2) * dx * cross;
  }
  return dem;
}

function volume(state: DebrisFlowState): number {
  let v = 0;
  const n = state.nx * state.ny;
  for (let i = 0; i < n; i++) v += state.flow[i * 4];
  return v * state.cellSizeM * state.cellSizeM;
}

/** 泥沙 + 床面总体积 Σ(hC + z)·dx²。 */
function sedimentPlusBed(state: DebrisFlowState): number {
  let v = 0;
  const n = state.nx * state.ny;
  for (let i = 0; i < n; i++) v += state.flow[i * 4] * state.flow[i * 4 + 3] + state.bed[i * 4];
  return v * state.cellSizeM * state.cellSizeM;
}

function bedChangeVolume(state: DebrisFlowState): number {
  let v = 0;
  const n = state.nx * state.ny;
  for (let i = 0; i < n; i++) v += state.bed[i * 4] - state.bed0[i];
  return v * state.cellSizeM * state.cellSizeM;
}

function sedimentVolume(state: DebrisFlowState): number {
  let v = 0;
  const n = state.nx * state.ny;
  for (let i = 0; i < n; i++) v += state.flow[i * 4] * state.flow[i * 4 + 3];
  return v * state.cellSizeM * state.cellSizeM;
}

/** 步前独立复算 CFL：V = max(|u|,|v|) + √(g·h)（载流深度下限同模型）、S = 湿润格最大坡降 → 由 dt·(V + g·dt·S) = cfl·dx 解 dt。 */
function expectedStepDt(state: DebrisFlowState, dtRequested: number): { dt: number; courant: number } {
  const { nx, ny, cellSizeM: dx, flow, bed, options: o } = state;
  const carry = (2 * state.lastDt) / dx;
  let vMax = 0;
  let sMax = 0;
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const i = y * nx + x;
      const h = flow[i * 4];
      if (bed[i * 4 + 3] < 0.5) continue;
      const huW = x > 0 ? flow[(i - 1) * 4 + 1] : 0;
      const hvS = y > 0 ? flow[(i - nx) * 4 + 2] : 0;
      const huE = flow[i * 4 + 1];
      const hvN = flow[i * 4 + 2];
      const au = Math.abs(huW + huE) / 2 / Math.max(h, carry * (Math.abs(huW) + Math.abs(huE)));
      const av = Math.abs(hvS + hvN) / 2 / Math.max(h, carry * (Math.abs(hvS) + Math.abs(hvN)));
      vMax = Math.max(vMax, Math.max(au, av) + Math.sqrt(o.gravity * h));
      sMax = Math.max(sMax, bed[i * 4 + 2]);
    }
  }
  const a = o.gravity * sMax;
  let dt = dtRequested;
  if (a > 1e-9) dt = Math.min(dt, (-vMax + Math.sqrt(vMax * vMax + 4 * a * o.cfl * dx)) / (2 * a));
  else if (vMax > 1e-9) dt = Math.min(dt, (o.cfl * dx) / vMax);
  if (dt < 1e-4) dt = 1e-4;
  return { dt, courant: (dt * vMax) / dx };
}

// ── 1. 入参校验 ────────────────────────────────────────────────────────────────

describe('DebrisFlow 入参校验', () => {
  const dem = () => slopedPlane(8, 8, 5, 0.1);

  it('dem 含 NaN / 长度不足 / 非对象 → RangeError / TypeError', () => {
    expect(() => createDebrisFlow(null as unknown as ArrayLike<number>, 8, 8, 5)).toThrow(TypeError);
    const bad = dem();
    bad[17] = Number.NaN;
    expect(() => createDebrisFlow(bad, 8, 8, 5)).toThrow(/dem\[17\]/);
    expect(() => createDebrisFlow(dem(), 8, 9, 5)).toThrow(/至少 72/);
  });

  it('零格距 / 负格距 / NaN 格距 / 格数 < 2 → RangeError', () => {
    expect(() => createDebrisFlow(dem(), 8, 8, 0)).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8, 8, -1)).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8, 8, Number.NaN)).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8, 8, Number.POSITIVE_INFINITY)).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 1, 8, 5)).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8.5, 8, 5)).toThrow(RangeError);
  });

  it('选项越界：dtMax NaN / cfl > 0.7 / tanThetaD ≤ tanThetaW / 初始浓度 > Cmax / 非法边界 → 抛错', () => {
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { dtMax: Number.NaN })).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { dtMax: -1 })).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { cfl: 0.9 })).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { cfl: 0 })).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { theta: 0.3 })).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { manningN: -0.1 })).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { tanThetaD: 0.01 })).toThrow(/tanThetaD 须 > tanThetaW/);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { cMax: 1.2 })).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { initialConcentration: 0.9 })).toThrow(/initialConcentration/);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { boundary: 'periodic' as 'wall' })).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { erosionL: 0 })).toThrow(RangeError);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { dtMax: 'x' as unknown as number })).toThrow(TypeError);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, null as unknown as undefined)).toThrow(TypeError);
  });

  it('源项校验：类型 / 负雨强 / 入流窗越界或反序 / 过程线时间非降 / 折点 > 8', () => {
    expect(() => validateSource({ kind: 'river' } as unknown as { kind: 'none' })).toThrow(RangeError);
    expect(() => validateSource({ kind: 'rain', rateMmH: -1 })).toThrow(RangeError);
    expect(() => validateSource({ kind: 'inflow', x0: 5, x1: 3, y: 1, qM2s: 1 })).toThrow(/x1 须 ≥ x0/);
    expect(() => validateSource({ kind: 'inflow', x0: 0, x1: 1, y: 1.5, qM2s: 1 })).toThrow(/整数/);
    expect(() => validateSource({ kind: 'inflow', x0: 0, x1: 1, y: 1, qM2s: [[10, 1], [5, 2]] as Array<[number, number]> })).toThrow(/非降/);
    expect(() => validateSource({ kind: 'inflow', x0: 0, x1: 1, y: 1, qM2s: [] })).toThrow(TypeError);
    expect(() => validateSource({ kind: 'inflow', x0: 0, x1: 1, y: 1, qM2s: -2 })).toThrow(RangeError);
    const tooMany = Array.from({ length: DEBRIS_FLOW_MAX_HYDRO_POINTS + 1 }, (_, i) => [i, 1] as [number, number]);
    expect(() => validateSource({ kind: 'inflow', x0: 0, x1: 1, y: 1, qM2s: tooMany })).toThrow(/最多 8 个折点/);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { source: { kind: 'inflow', x0: 6, x1: 9, y: 1, qM2s: 1 } })).toThrow(/超出网格/);
    expect(() => validateSource(null as unknown as { kind: 'none' })).toThrow(TypeError);
  });

  it('initialDepthAt 返回负数 / NaN → RangeError；步长 dt 非法 → RangeError；runDebrisFlow 步数非法 → RangeError', () => {
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { initialDepthAt: () => -1 })).toThrow(/initialDepthAt/);
    expect(() => createDebrisFlow(dem(), 8, 8, 5, { initialDepthAt: () => Number.NaN })).toThrow(/initialDepthAt/);
    const s = createDebrisFlow(dem(), 8, 8, 5);
    expect(() => stepDebrisFlow(s, 0)).toThrow(RangeError);
    expect(() => stepDebrisFlow(s, Number.NaN)).toThrow(RangeError);
    expect(() => runDebrisFlow(s, -1)).toThrow(RangeError);
    expect(() => runDebrisFlow(s, 2.5)).toThrow(RangeError);
    expect(runDebrisFlow(s, 0)).toEqual([]);
  });
});

// ── 2. CPU 参考实现：守恒 / 确定性 / 稳定性 ──────────────────────────────────────

describe('DebrisFlow CPU 参考实现', () => {
  it('缺省选项与初态：全干、坡降 = 最陡下降、wet 标记', () => {
    const s = createDebrisFlow(slopedPlane(12, 16, 4, 0.2, 0.3), 12, 16, 4);
    expect(s.options).toEqual(DEBRIS_FLOW_DEFAULTS);
    expect(s.time).toBe(0);
    expect(s.step).toBe(0);
    expect(readback(s).wet.every((w) => w === 0)).toBe(true);
    expect(readback(s).h.every((h) => h === 0)).toBe(true);
    const slope = readback(s).slopeTan;
    // 中心线两侧：横断面 0.3 + 纵向 0.2 → 最陡下降取四邻最大落差（非北边界的行 ≥ 纵向 0.2，最大 ≈ 横向 0.3）
    for (let i = 0; i < slope.length - 12; i++) expect(slope[i]).toBeGreaterThanOrEqual(0.199);
    expect(Math.max(...Array.from(slope))).toBeCloseTo(0.3, 5);
  });

  it('质量守恒（固壁 + 降雨）：总水体积变化 = 源项注入 ± 1e-6 m³', () => {
    const s = createDebrisFlow(slopedPlane(32, 40, 6, 0.15), 32, 40, 6, { boundary: 'wall', source: { kind: 'rain', rateMmH: 120 } });
    const v0 = volume(s);
    let inflow = 0;
    for (const info of runDebrisFlow(s, 150)) inflow += info.inflowVolume + info.boundaryVolume;
    expect(Math.abs(volume(s) - v0 - inflow)).toBeLessThan(1e-6);
    expect(inflow).toBeGreaterThan(0);
  });

  it('质量守恒（开边界 + 溃口过程线）：ΔV = 入流 + 边界净流入 ± 1e-6 m³，且有净流出', () => {
    const s = createDebrisFlow(slopedPlane(24, 48, 5, 0.2, 0.35), 24, 48, 5, {
      boundary: 'open',
      source: { kind: 'inflow', x0: 11, x1: 12, y: 45, qM2s: [[0, 6], [30, 10], [120, 4], [300, 0]] },
    });
    const v0 = volume(s);
    let inflow = 0;
    let boundary = 0;
    for (const info of runDebrisFlow(s, 300)) {
      inflow += info.inflowVolume;
      boundary += info.boundaryVolume;
    }
    expect(Math.abs(volume(s) - v0 - inflow - boundary)).toBeLessThan(1e-6);
    expect(boundary).toBeLessThan(-0.5 * inflow);
  });

  it('泥沙守恒（固壁无源）：ΣΔz·dx² = −ΔΣ(hC)·dx²，Σ(hC + z)·dx² 恒定', () => {
    const s = createDebrisFlow(slopedPlane(28, 36, 5, 0.3, 0.2), 28, 36, 5, { initialDepthAt: (_x, _y, z) => (z > 70 ? 1.5 : 0), initialConcentration: 0.2 });
    const sed0 = sedimentVolume(s);
    const total0 = sedimentPlusBed(s);
    const dz0 = bedChangeVolume(s);
    expect(dz0).toBe(0);
    runDebrisFlow(s, 200);
    expect(Math.abs(bedChangeVolume(s) + (sedimentVolume(s) - sed0))).toBeLessThan(1e-9 * Math.abs(total0));
    expect(Math.abs(sedimentPlusBed(s) - total0)).toBeLessThan(1e-9 * Math.abs(total0));
  });

  it('确定性：两次同参各跑 80 步，flow / bed / 逐步信息逐位相同', () => {
    const mk = () => createDebrisFlow(slopedPlane(30, 30, 4, 0.25, 0.3), 30, 30, 4, { boundary: 'open', initialDepthAt: (_x, _y, z) => (z > 60 ? 2 : 0), initialConcentration: 0.15 });
    const a = mk();
    const b = mk();
    const ia = runDebrisFlow(a, 80);
    const ib = runDebrisFlow(b, 80);
    expect(Object.is(a.flow[7], b.flow[7])).toBe(true);
    for (let i = 0; i < a.flow.length; i++) {
      expect(Object.is(a.flow[i], b.flow[i])).toBe(true);
      expect(Object.is(a.bed[i], b.bed[i])).toBe(true);
    }
    expect(ia.map((i) => i.dt)).toEqual(ib.map((i) => i.dt));
    expect(a.time).toBe(b.time);
  });

  it('500 步无 NaN / Inf（陡 V 形沟谷溃口场景）且体积有限', () => {
    const sc = buildDebrisFlowScenario('breach', 48);
    runDebrisFlow(sc.state, 500);
    for (let i = 0; i < sc.state.flow.length; i++) {
      expect(Number.isFinite(sc.state.flow[i])).toBe(true);
      expect(Number.isFinite(sc.state.bed[i])).toBe(true);
    }
    expect(Number.isFinite(volume(sc.state))).toBe(true);
    expect(sc.state.time).toBeGreaterThan(150);
  });

  it('CFL：每步库朗数 ≤ cfl 且与独立复算一致，请求 100 s 的大步长被压小，dt 不因排空变薄的格坍缩', () => {
    const s = createDebrisFlow(slopedPlane(40, 40, 6, 0.3, 0.3), 40, 40, 6, { boundary: 'open', initialDepthAt: (_x, _y, z) => (z > 50 ? 3 : 0) });
    let minDt = Infinity;
    for (let k = 0; k < 120; k++) {
      const exp = expectedStepDt(s, 100);
      const info = stepDebrisFlow(s, 100);
      expect(info.clamped).toBe(true);
      expect(info.dtRequested).toBe(100);
      expect(info.dt).toBeCloseTo(exp.dt, 12);
      expect(info.courant).toBeCloseTo(exp.courant, 12);
      expect(info.courant).toBeLessThanOrEqual(s.options.cfl + 1e-12);
      expect(info.dt).toBeLessThanOrEqual(s.options.dtMax + 1e-12);
      minDt = Math.min(minDt, exp.dt);
    }
    // 加速项计入后 dt 仍保持在 dtMax 的 1/3 以上（没有被虚假速度压到 1e-4 下限）
    expect(minDt).toBeGreaterThan(0.05);
    // 小步长请求原样采用
    const info = stepDebrisFlow(s, 0.01);
    expect(info.dt).toBe(0.01);
    expect(info.clamped).toBe(false);
    // 全干域：dt = 请求值
    const dry = createDebrisFlow(slopedPlane(8, 8, 6, 0.3), 8, 8, 6);
    expect(stepDebrisFlow(dry, 2).dt).toBe(2);
    expect(stepDebrisFlow(dry, 100).dt).toBe(100);
  });

  it('湿润锋单调推进：源头入流后湿润格的最北行只增不减', () => {
    const s = createDebrisFlow(slopedPlane(8, 60, 5, 0.2), 8, 60, 5, {
      boundary: 'wall', source: { kind: 'inflow', x0: 3, x1: 4, y: 2, qM2s: 2 },
    });
    let front = -1;
    for (let k = 0; k < 150; k++) {
      stepDebrisFlow(s);
      let f = -1;
      for (let i = 0; i < 8 * 60; i++) if (s.bed[i * 4 + 3] >= 0.5) f = Math.max(f, Math.floor(i / 8));
      expect(f).toBeGreaterThanOrEqual(front);
      front = f;
    }
    expect(front).toBeGreaterThan(20);
  });

  it('陡坡侵蚀为正 / 缓坡淤积为正', () => {
    const steep = createDebrisFlow(slopedPlane(24, 24, 5, Math.tan((30 * Math.PI) / 180)), 24, 24, 5, { initialDepthAt: () => 2 });
    const gentle = createDebrisFlow(slopedPlane(24, 24, 5, Math.tan((2 * Math.PI) / 180)), 24, 24, 5, { initialDepthAt: () => 2, initialConcentration: 0.4 });
    const iS = runDebrisFlow(steep, 40);
    const iG = runDebrisFlow(gentle, 40);
    const sS = summarizeDebrisFlow(readback(steep));
    const sG = summarizeDebrisFlow(readback(gentle));
    expect(sS.erodedVolume).toBeGreaterThan(0);
    expect(sS.depositedVolume).toBeLessThan(0.01 * sS.erodedVolume);
    expect(sG.depositedVolume).toBeGreaterThan(0);
    expect(sG.erodedVolume).toBe(0);
    expect(iS.every((i) => i.erodedVolume >= 0 && i.depositedVolume >= 0)).toBe(true);
    expect(iG.some((i) => i.depositedVolume > 0)).toBe(true);
    expect(bedChangeVolume(steep)).toBeLessThan(0);
    expect(bedChangeVolume(gentle)).toBeGreaterThan(0);
  });

  it('干格不流动：全干域步进后仍是零流量、床面不变；低于 hDry 的初始水视作干格', () => {
    const s = createDebrisFlow(slopedPlane(16, 16, 5, 0.6), 16, 16, 5, { boundary: 'open' });
    const z0 = Float64Array.from(s.bed);
    const infos = runDebrisFlow(s, 30);
    expect(volume(s)).toBe(0);
    for (const i of infos) expect(i.wetCells).toBe(0);
    for (let i = 0; i < s.flow.length; i++) expect(s.flow[i]).toBe(0);
    for (let i = 0; i < s.bed.length; i++) expect(Object.is(s.bed[i], z0[i])).toBe(true);
    const thin = createDebrisFlow(slopedPlane(8, 8, 5, 0.6), 8, 8, 5, { initialDepthAt: () => 5e-4 });
    expect(readback(thin).wet.every((w) => w === 0)).toBe(true);
  });

  it('泥沙浓度始终在 [0, Cmax] 内，且随流输运不凭空产生（无源无坡度时 hC 守恒）', () => {
    const s = createDebrisFlow(slopedPlane(20, 20, 5, 0), 20, 20, 5, { boundary: 'wall', initialDepthAt: (x) => (x < 5 ? 1 : 0), initialConcentration: 0.5 });
    const sed0 = sedimentVolume(s);
    const dz0 = bedChangeVolume(s);
    runDebrisFlow(s, 100);
    const snap = readback(s);
    for (let i = 0; i < snap.c.length; i++) {
      expect(snap.c[i]).toBeGreaterThanOrEqual(0);
      expect(snap.c[i]).toBeLessThanOrEqual(s.options.cMax + 1e-12);
    }
    // 平底（最陡下降坡降 0 → C∞ = 0）只淤积不侵蚀：hC 减少量 = 床面抬升量
    expect(bedChangeVolume(s)).toBeGreaterThan(0);
    expect(Math.abs(bedChangeVolume(s) + (sedimentVolume(s) - sed0))).toBeLessThan(1e-9);
    expect(dz0).toBe(0);
  });
});

// ── 3. 工具函数 / 示例 DEM / 场景 ─────────────────────────────────────────────────

describe('DebrisFlow 工具函数与示例 DEM', () => {
  it('hydrographValue：两端取端值、分段线性、常数透传', () => {
    const hydro: Array<[number, number]> = [[0, 6], [30, 10], [120, 4], [300, 0]];
    expect(hydrographValue(hydro, -5)).toBe(6);
    expect(hydrographValue(hydro, 0)).toBe(6);
    expect(hydrographValue(hydro, 15)).toBe(8);
    expect(hydrographValue(hydro, 30)).toBe(10);
    expect(hydrographValue(hydro, 75)).toBe(7);
    expect(hydrographValue(hydro, 1e6)).toBe(0);
    expect(hydrographValue(3.25, 99)).toBe(3.25);
    expect(hydrographValue([[5, 1], [5, 2]], 5)).toBe(1);
    expect(hydrographValue([[5, 1], [5, 2]], 6)).toBe(2);
  });

  it('inflowWindow / 源项深度率：无 = 0，降雨 = mm/h 换 m/s，入流 = q/dx', () => {
    expect(inflowWindow({ kind: 'none' })).toEqual({ kind: 0, x0: 0, x1: 0, y: 0 });
    expect(inflowWindow({ kind: 'rain', rateMmH: 60 })).toEqual({ kind: 2, x0: 0, x1: 0, y: 0 });
    expect(inflowWindow({ kind: 'inflow', x0: 2, x1: 5, y: 7, qM2s: 1 })).toEqual({ kind: 1, x0: 2, x1: 5, y: 7 });
    const s = createDebrisFlow(slopedPlane(8, 8, 10, 0.1), 8, 8, 10, { source: { kind: 'rain', rateMmH: 360 } });
    const info = stepDebrisFlow(s, 1);
    // 360 mm/h = 1e-4 m/s；64 格 × 100 m² × 1 s = 0.64 m³
    expect(info.inflowVolume).toBeCloseTo(0.64, 9);
    const s2 = createDebrisFlow(slopedPlane(8, 8, 10, 0.1), 8, 8, 10, { source: { kind: 'inflow', x0: 3, x1: 4, y: 4, qM2s: 5 } });
    const info2 = stepDebrisFlow(s2, 2);
    // 2 格各注入 q·dt/dx·dx² = 5·2·10 = 100 m³
    expect(info2.inflowVolume).toBeCloseTo(200, 9);
    expect(s2.flow[(4 * 8 + 3) * 4]).toBeCloseTo(1, 9);
    expect(s2.flow[(4 * 8 + 2) * 4]).toBe(0);
  });

  it('computeSlopeTan：平面坡 = tan，坑底 = 0，只取下降方向', () => {
    const nx = 5, ny = 5;
    const bed = new Float64Array(new ArrayBuffer(nx * ny * 32));
    for (let i = 0; i < nx * ny; i++) bed[i * 4] = 100 - (i % nx) * 2;   // 向东每格降 2 m，dx = 4 → 0.5
    const out = new Float64Array(nx * ny);
    computeSlopeTan(bed, nx, ny, 4, out);
    expect(out[2 * nx + 2]).toBeCloseTo(0.5, 6);
    const pit = 2 * nx + 2;
    for (let i = 0; i < nx * ny; i++) bed[i * 4] = 100;
    bed[pit * 4] = 90;
    computeSlopeTan(bed, nx, ny, 4, out);
    expect(out[pit]).toBe(0);
    expect(out[pit - 1]).toBeCloseTo(2.5, 6);
  });

  it('packDebrisFlowUniform：11 个 vec4 布局与 WGSL DebrisFlowParams 逐项对应', () => {
    const s = createDebrisFlow(slopedPlane(8, 8, 5, 0.1), 8, 8, 5, {
      boundary: 'open', erosionK: 2, source: { kind: 'inflow', x0: 1, x1: 3, y: 6, qM2s: [[0, 4], [60, 8]] },
    });
    const u = packDebrisFlowUniform(s.options, 8, 8, 5, 0.25, 4);
    expect(u.length).toBe(DEBRIS_FLOW_UNIFORM_VECS * 4);
    expect(u.length * 4).toBe(DEBRIS_FLOW_UNIFORM_BYTES);
    const f32 = Math.fround;
    expect(Array.from(u.subarray(0, 4))).toEqual([8, 8, 5, 5]);
    expect(Array.from(u.subarray(4, 8))).toEqual([f32(s.options.dtMax), f32(s.options.gravity), f32(s.options.theta), f32(s.options.manningN)]);
    expect(Array.from(u.subarray(8, 12))).toEqual([f32(s.options.hDry), f32(s.options.cMax), f32(s.options.tanThetaW), f32(s.options.tanThetaD)]);
    expect(Array.from(u.subarray(12, 16))).toEqual([2, f32(s.options.erosionL), f32(s.options.maxVelocity), f32(s.options.cfl)]);
    expect(Array.from(u.subarray(16, 20))).toEqual([1, 1, 2, 0]);
    expect(Array.from(u.subarray(20, 24))).toEqual([1, 3, 6, 0]);
    expect(Array.from(u.subarray(24, 28))).toEqual([4, 0.25, 0, 0]);
    expect(Array.from(u.subarray(28, 32))).toEqual([0, 4, 60, 8]);
    expect(u.subarray(32).every((v) => v === 0)).toBe(true);
    const rain = packDebrisFlowUniform({ ...s.options, source: { kind: 'rain', rateMmH: 360 } }, 8, 8, 5, 1, 3);
    expect(Array.from(rain.subarray(16, 20))).toEqual([1, 2, 0, 0]);
    expect(rain[23]).toBe(Math.fround(360 / 3.6e6));
    const wall = packDebrisFlowUniform({ ...s.options, boundary: 'wall', source: { kind: 'none' } }, 8, 8, 5, 1, 3);
    expect(Array.from(wall.subarray(16, 20))).toEqual([0, 0, 0, 0]);
  });

  it('readback / summarizeDebrisFlow / compareSnapshots / parseDebrisFlowReadback 往返', () => {
    const s = createDebrisFlow(slopedPlane(10, 10, 5, 0.2), 10, 10, 5, { initialDepthAt: (_x, _y, z) => (z > 80 ? 2 : 0), initialConcentration: 0.3 });
    runDebrisFlow(s, 20);
    const snap = readback(s);
    expect(snap.nx).toBe(10);
    expect(snap.step).toBe(20);
    expect(snap.time).toBeCloseTo(s.time, 9);
    expect(snap.lastDt).toBe(s.lastDt);
    for (let i = 0; i < 100; i++) {
      expect(snap.h[i]).toBeCloseTo(s.flow[i * 4], 6);
      expect(snap.hu[i]).toBeCloseTo(s.flow[i * 4 + 1], 6);
      expect(snap.hv[i]).toBeCloseTo(s.flow[i * 4 + 2], 6);
      expect(snap.c[i]).toBeCloseTo(s.flow[i * 4 + 3], 6);
      expect(snap.z[i]).toBeCloseTo(s.bed[i * 4], 5);
      expect(snap.dz[i]).toBeCloseTo(s.bed[i * 4 + 1], 9);
      expect(snap.slopeTan[i]).toBeCloseTo(s.bed[i * 4 + 2], 6);
      expect(snap.wet[i]).toBe(s.bed[i * 4 + 3]);
    }
    const sum = summarizeDebrisFlow(snap);
    expect(sum.wetCells).toBeGreaterThan(0);
    expect(sum.maxDepth).toBeGreaterThan(0);
    expect(sum.netBedVolume).toBeCloseTo(sum.depositedVolume - sum.erodedVolume, 6);
    const same = compareSnapshots(snap, readback(s), 20);
    expect(same.maxDiffH).toBe(0);
    expect(same.maxDiffZ).toBe(0);
    expect(same.maxDiffC).toBe(0);
    expect(same.steps).toBe(20);
    const other = readback(s);
    other.h[0] += 0.5;
    other.z[3] -= 0.25;
    expect(compareSnapshots(snap, other).maxDiffH).toBeCloseTo(0.5, 6);
    expect(compareSnapshots(snap, other).maxDiffZ).toBeCloseTo(0.25, 6);
    other.nx = 9;
    expect(() => compareSnapshots(snap, other)).toThrow(/尺寸不一致/);
    // GPU 回读字节布局：flow n×vec4 | bed n×vec4 | ctrl vec4
    const raw = new Float32Array(new ArrayBuffer((100 * 8 + 4) * 4));
    raw.set(Float32Array.from(s.flow));
    raw.set(Float32Array.from(s.bed), 400);
    raw.set([s.lastDt, s.time - s.lastDt, 20, 1], 800);
    const parsed = parseDebrisFlowReadback(raw, 10, 10, 5);
    expect(parsed.step).toBe(20);
    expect(parsed.time).toBeCloseTo(s.time, 4);
    expect(parsed.lastDt).toBeCloseTo(s.lastDt, 6);
    expect(parsed.h[55]).toBeCloseTo(s.flow[55 * 4], 6);
    expect(parsed.z[55]).toBeCloseTo(s.bed[55 * 4], 4);
    expect(() => parseDebrisFlowReadback(raw.subarray(0, 10), 10, 10, 5)).toThrow(/至少/);
    const zero = parseDebrisFlowReadback(new Float32Array(new ArrayBuffer((100 * 8 + 4) * 4)), 10, 10, 5);
    expect(zero.step).toBe(0);
    expect(zero.time).toBe(0);
    expect(zero.lastDt).toBe(0);
  });

  it('示例 DEM：V 形沟谷两翼坡 15–30°、扇面 < 8°、高程 50–800 m、确定性、范围是正方形', () => {
    const dem = createValleyDem();
    const deg = (t: number) => (Math.atan(t) * 180) / Math.PI;
    const d1 = 45, span = 60;
    const slopeAt = (X: number, Y: number): number => {
      const toLonLat = (x: number, y: number): [number, number] => [dem.centerLon + x / dem.mPerDegLon, dem.centerLat + y / dem.mPerDegLat];
      const h = (dx: number) => { const [lo, la] = toLonLat(X + dx, Y); return dem.heightAt(lo, la); };
      // 横断面坡度：中心线东侧 45…105 m 的落差（避开 30 m 半宽平底与噪声主项）
      const xc = 90 * Math.sin(Y / 520) + 40 * Math.sin(Y / 210 + 0.7);
      const a = h(d1 + xc - X), b = h(d1 + span + xc - X);
      return deg(Math.abs(b - a) / span);
    };
    for (const Y of [1200, 600, 100]) {
      const s = slopeAt(0, Y);
      expect(s).toBeGreaterThanOrEqual(15);
      expect(s).toBeLessThanOrEqual(30);
    }
    // 扇面横断面：Y = −900 处 < 8°
    expect(slopeAt(0, -900)).toBeLessThan(8);
    // 纵剖面：沟道段 9° 量级、扇段 3.5° 量级
    const lonLat = (Y: number): [number, number] => [dem.centerLon, dem.centerLat + Y / dem.mPerDegLat];
    const zc = (Y: number): number => { const [lo, la] = lonLat(Y); return dem.heightAt(lo, la); };
    expect(deg(Math.abs(zc(1300) - zc(300)) / 1000)).toBeGreaterThan(7);
    expect(deg(Math.abs(zc(1300) - zc(300)) / 1000)).toBeLessThan(11);
    expect(deg(Math.abs(zc(-500) - zc(-1300)) / 800)).toBeLessThan(5);
    let zMin = Infinity, zMax = -Infinity;
    for (let iy = 0; iy < 64; iy++) {
      for (let ix = 0; ix < 64; ix++) {
        const lon = dem.bounds.west + ((ix + 0.5) / 64) * (dem.bounds.east - dem.bounds.west);
        const lat = dem.bounds.south + ((iy + 0.5) / 64) * (dem.bounds.north - dem.bounds.south);
        const z = dem.heightAt(lon, lat);
        if (z < zMin) zMin = z;
        if (z > zMax) zMax = z;
        expect(z).toBe(dem.heightAt(lon, lat));
      }
    }
    expect(zMin).toBeGreaterThan(50);
    expect(zMax).toBeLessThan(800);
    const w = (dem.bounds.east - dem.bounds.west) * dem.mPerDegLon;
    const hgt = (dem.bounds.north - dem.bounds.south) * dem.mPerDegLat;
    expect(Math.abs(w - 2880)).toBeLessThan(2);
    expect(Math.abs(hgt - 2880)).toBeLessThan(2);
    expect(dem.heightAt(114.305, 30.5395)).toBeCloseTo(dem.heightAt(114.305, 30.5395), 12);
    expect(() => createValleyDem(114, Number.NaN)).toThrow(RangeError);
    expect(() => createValleyDem(114, 30, 0)).toThrow(RangeError);
  });

  it('场景构造：溃口 = 源头有湖水 + 沟头入流窗；降雨 = 全干 + 雨强；非法类型抛错', () => {
    const breach = buildDebrisFlowScenario('breach', 64, { erosionK: 0.5 });
    expect(breach.state.nx).toBe(64);
    expect(breach.state.cellSizeM).toBeCloseTo(45, 9);
    expect(breach.state.options.erosionK).toBe(0.5);
    expect(breach.state.options.boundary).toBe('open');
    expect(volume(breach.state)).toBeGreaterThan(0);
    expect(breach.inflowRow).toBe(60);
    expect(breach.state.options.source).toMatchObject({ kind: 'inflow', y: 60 });
    const src = breach.state.options.source;
    if (src.kind === 'inflow') expect(src.x1 - src.x0).toBe(2);
    let lakeSouth = 0;
    for (let i = 0; i < 64 * 64; i++) if (breach.state.bed[i * 4 + 3] >= 0.5) lakeSouth = Math.max(lakeSouth, Math.floor(i / 64));
    expect(lakeSouth).toBeLessThan(63);
    expect(lakeSouth).toBeGreaterThan(50);
    const rain = buildDebrisFlowScenario('rain', 64);
    expect(volume(rain.state)).toBe(0);
    expect(rain.state.options.source).toEqual({ kind: 'rain', rateMmH: 120 });
    expect(rain.inflowRow).toBe(-1);
    expect(() => buildDebrisFlowScenario('flood' as 'breach', 64)).toThrow(RangeError);
    expect(() => buildDebrisFlowScenario('rain', 4)).toThrow(RangeError);
    // 两种场景跑 60 步都有水在动且不炸
    expect(() => buildDebrisFlowScenario('rain', 64, { initialDepthAt: (_x, _y, z) => z })).not.toThrow();
    for (const sc of [breach, rain]) {
      const infos = runDebrisFlow(sc.state, 60);
      expect(infos).toHaveLength(60);
      expect(infos[59].wetCells).toBeGreaterThan(0);
      expect(Number.isFinite(infos[59].maxDepth)).toBe(true);
    }
  });
});

// ── 4. WGSL 守卫 ─────────────────────────────────────────────────────────────────

describe('DebrisFlow WGSL 守卫', () => {
  const shaders: Array<[string, string]> = [['CFL', DEBRIS_FLOW_CFL_WGSL], ['FLUX', DEBRIS_FLOW_FLUX_WGSL], ['UPDATE', DEBRIS_FLOW_UPDATE_WGSL]];

  it.each(shaders)('%s：含 @compute 与写死的 @workgroup_size，且只声明一份 uniform 绑定', (_name, wgsl) => {
    const code = blankWgslComments(wgsl);
    expect(code).toMatch(/@compute\s+@workgroup_size\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)/);
    expect(code.match(/var<uniform>/g)).toHaveLength(1);
    expect(code).toContain('@group(0) @binding(0) var<uniform> params: DebrisFlowParams;');
    expect(code).not.toMatch(/\$\{/);
  });

  it('工作组尺寸：通量 / 更新 (8, 8, 1)，CFL 归约 (256, 1, 1)', () => {
    expect(DEBRIS_FLOW_FLUX_WGSL).toMatch(/@compute\s+@workgroup_size\(8, 8, 1\)/);
    expect(DEBRIS_FLOW_UPDATE_WGSL).toMatch(/@compute\s+@workgroup_size\(8, 8, 1\)/);
    expect(DEBRIS_FLOW_CFL_WGSL).toMatch(/@compute\s+@workgroup_size\(256, 1, 1\)/);
  });

  it('入口点 IO 守卫：三个 compute 入口的参数都带 @builtin（缺了真机编译期报错、node 侧抓不到）', () => {
    const expected: Array<[string, string, string, string]> = [
      ['CFL', DEBRIS_FLOW_CFL_WGSL, 'cs_cfl', 'local_invocation_index'],
      ['FLUX', DEBRIS_FLOW_FLUX_WGSL, 'cs_flux', 'global_invocation_id'],
      ['UPDATE', DEBRIS_FLOW_UPDATE_WGSL, 'cs_update', 'global_invocation_id'],
    ];
    for (const [name, wgsl, fn, builtin] of expected) {
      const code = blankWgslComments(wgsl);
      const m = new RegExp(`fn\\s+${fn}\\s*\\(\\s*@builtin\\((\\w+)\\)\\s+\\w+\\s*:\\s*(?:vec[23]<u32>|u32)\\s*\\)\\s*\\{`).exec(code);
      expect(m, `${name} 入口点 ${fn} 缺失或参数缺 @builtin`).not.toBeNull();
      expect(m![1], `${name} 入口点 @builtin 种类`).toBe(builtin);
      // 入口点声明紧随 @compute @workgroup_size 之后，且无返回值（compute 入口返回 IO 须为空）
      expect(code).toMatch(new RegExp(`@compute\\s+@workgroup_size\\([^)]*\\)\\s*fn\\s+${fn}\\s*\\(`));
    }
  });

  it('storage 绑定数：CFL 3（2 读 1 读写）/ 通量 5（4 读 1 读写）/ 更新 6 个缓冲 + 1 张只写 storage 纹理', () => {
    const count = (wgsl: string): { read: number; rw: number; tex: number } => {
      const code = blankWgslComments(wgsl);
      return {
        read: (code.match(/var<storage, read>/g) ?? []).length,
        rw: (code.match(/var<storage, read_write>/g) ?? []).length,
        tex: (code.match(/texture_storage_2d<rgba8unorm, write>/g) ?? []).length,
      };
    };
    expect(count(DEBRIS_FLOW_CFL_WGSL)).toEqual({ read: 2, rw: 1, tex: 0 });
    expect(count(DEBRIS_FLOW_FLUX_WGSL)).toEqual({ read: 4, rw: 1, tex: 0 });
    expect(count(DEBRIS_FLOW_UPDATE_WGSL)).toEqual({ read: 4, rw: 2, tex: 1 });
    // 绑定号连续且从 0（uniform）起
    for (const [, wgsl] of shaders) {
      const nums = Array.from(blankWgslComments(wgsl).matchAll(/@group\(0\) @binding\((\d+)\)/g)).map((m) => Number(m[1]));
      expect(nums).toEqual(nums.map((_, i) => i));
    }
    expect(DEBRIS_FLOW_UPDATE_WGSL).toContain('textureStore(colorTex');
    expect(DEBRIS_FLOW_FLUX_WGSL).toContain('0.25 * hOut * dx / dt');
    expect(DEBRIS_FLOW_UPDATE_WGSL).toContain('bed0[idx] - dzNew');
    expect(DEBRIS_FLOW_UPDATE_WGSL).toContain('normalize(vec3<f32>(-gx, -gy, 1.0))');
  });

  it('UBO 全 vec4：DebrisFlowParams 11 个成员均 vec4<f32>，两种 vec2 对齐规则下布局一致、176 B、偏移 16·i', () => {
    for (const [, wgsl] of shaders) {
      const defs = collectWgslDefs(blankWgslComments(wgsl));
      const def = structDef(defs, 'DebrisFlowParams');
      expect(def.members).toHaveLength(DEBRIS_FLOW_UNIFORM_VECS);
      for (const m of def.members) expect(m.typeText.replace(/\s+/g, '')).toBe('vec4<f32>');
      const sens = ruleSensitivity(def, defs);
      expect(isRuleSensitive(sens), JSON.stringify(sens.offsetMembers)).toBe(false);
      expect(sens.layouts.current.size).toBe(DEBRIS_FLOW_UNIFORM_BYTES);
      expect(sens.layouts.legacy.size).toBe(DEBRIS_FLOW_UNIFORM_BYTES);
      expect(sens.layouts.current.offsets).toEqual({ p0: 0, p1: 16, p2: 32, p3: 48, p4: 64, p5: 80, p6: 96, p7: 112, p8: 128, p9: 144, p10: 160 });
    }
  });
});
// ── 5. DebrisFlowGpu：记录型假 device ──────────────────────────────────────────────

interface FakeBuffer {
  label: string;
  size: number;
  usage: number;
  data: ArrayBuffer;
  destroyed: boolean;
  mapCalls: number;
  destroy(): void;
  mapAsync(mode: GPUMapModeFlags): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
}
interface FakeTexture { label: string; desc: GPUTextureDescriptor; destroyed: boolean; views: number }
interface FakePass { pipeline: unknown; bindGroups: unknown[]; dispatches: number[]; ended: boolean }
interface FakeQuerySet { label: string; desc: GPUQuerySetDescriptor; destroyed: boolean }
interface Harness {
  ctx: Context;
  buffers: FakeBuffer[];
  textures: FakeTexture[];
  querySets: FakeQuerySet[];
  modules: string[];
  bgls: { label: string | undefined; entries: GPUBindGroupLayoutEntry[] }[];
  pipelines: { label: string | undefined; desc: GPUComputePipelineDescriptor }[];
  bindGroups: { label: string | undefined; entries: GPUBindGroupEntry[] }[];
  writes: { label: string; offset: number; f32: Float32Array }[];
  submits: number;
  passes: FakePass[];
  passDescs: GPUComputePassDescriptor[];
  copies: { src: FakeBuffer; srcOffset: number; dst: FakeBuffer; dstOffset: number; size: number }[];
  resolves: { querySet: FakeQuerySet; firstQuery: number; queryCount: number }[];
  timestampQuery: boolean;
}

/** 记录型假 device：buffer 带真实字节存储（writeBuffer / copyBufferToBuffer 真拷贝），compute pass 记管线 / bind group / dispatch。 */
function makeHarness(timestampQuery = false, ticks = 20000n): Harness {
  const h: Harness = {
    ctx: null as unknown as Context, buffers: [], textures: [], querySets: [], modules: [], bgls: [], pipelines: [], bindGroups: [],
    writes: [], submits: 0, passes: [], passDescs: [], copies: [], resolves: [], timestampQuery,
  };
  const device = {
    createBuffer: (desc: GPUBufferDescriptor): GPUBuffer => {
      const b: FakeBuffer = {
        label: desc.label ?? '', size: desc.size, usage: desc.usage, data: new ArrayBuffer(desc.size), destroyed: false, mapCalls: 0,
        destroy: () => { b.destroyed = true; },
        mapAsync: () => { b.mapCalls++; return Promise.resolve(); },
        getMappedRange: () => b.data,
        unmap: () => undefined,
      };
      h.buffers.push(b);
      return b as unknown as GPUBuffer;
    },
    createTexture: (desc: GPUTextureDescriptor): GPUTexture => {
      const rec: FakeTexture = { label: desc.label ?? '', desc, destroyed: false, views: 0 };
      h.textures.push(rec);
      return {
        label: desc.label,
        createView: () => { rec.views++; return { label: `${desc.label}.View` }; },
        destroy: () => { rec.destroyed = true; },
      } as unknown as GPUTexture;
    },
    createShaderModule: (desc: GPUShaderModuleDescriptor): GPUShaderModule => {
      h.modules.push(desc.code as string);
      return { label: desc.label } as unknown as GPUShaderModule;
    },
    createBindGroupLayout: (desc: GPUBindGroupLayoutDescriptor): GPUBindGroupLayout => {
      const rec = { label: desc.label, entries: Array.from(desc.entries) };
      h.bgls.push(rec);
      return rec as unknown as GPUBindGroupLayout;
    },
    createPipelineLayout: (desc: GPUPipelineLayoutDescriptor): GPUPipelineLayout => ({ label: desc.label, getBindGroupLayout: () => Array.from(desc.bindGroupLayouts)[0] } as unknown as GPUPipelineLayout),
    createComputePipeline: (desc: GPUComputePipelineDescriptor): GPUComputePipeline => {
      h.pipelines.push({ label: desc.label, desc });
      return { label: desc.label } as unknown as GPUComputePipeline;
    },
    createBindGroup: (desc: GPUBindGroupDescriptor): GPUBindGroup => {
      const rec = { label: desc.label, entries: Array.from(desc.entries) };
      h.bindGroups.push(rec);
      return rec as unknown as GPUBindGroup;
    },
    createQuerySet: (desc: GPUQuerySetDescriptor): GPUQuerySet => {
      const rec: FakeQuerySet = { label: desc.label ?? '', desc, destroyed: false };
      h.querySets.push(rec);
      return { label: desc.label, destroy: () => { rec.destroyed = true; } } as unknown as GPUQuerySet;
    },
    createCommandEncoder: (): GPUCommandEncoder => {
      const encoder = {
        beginComputePass: (desc?: GPUComputePassDescriptor): GPUComputePassEncoder => {
          const rec: FakePass = { pipeline: null, bindGroups: [], dispatches: [], ended: false };
          h.passes.push(rec);
          if (desc) h.passDescs.push(desc);
          return {
            setPipeline: (p: unknown) => { rec.pipeline = p; },
            setBindGroup: (_i: number, bg: unknown) => { rec.bindGroups.push(bg); },
            dispatchWorkgroups: (x: number, y = 1, z = 1) => { rec.dispatches.push(x, y, z); },
            end: () => { rec.ended = true; },
          } as unknown as GPUComputePassEncoder;
        },
        resolveQuerySet: (_qs: GPUQuerySet, firstQuery: number, queryCount: number, destination: GPUBuffer, destinationOffset: number) => {
          h.resolves.push({ querySet: h.querySets[h.querySets.length - 1], firstQuery, queryCount });
          new BigUint64Array((destination as unknown as FakeBuffer).data, destinationOffset, 2).set([1000n, 1000n + ticks]);
        },
        copyBufferToBuffer: (src: GPUBuffer, srcOffset: number, dst: GPUBuffer, dstOffset: number, size: number) => {
          new Uint8Array((dst as unknown as FakeBuffer).data, dstOffset).set(new Uint8Array((src as unknown as FakeBuffer).data, srcOffset, size));
          h.copies.push({ src: src as unknown as FakeBuffer, srcOffset, dst: dst as unknown as FakeBuffer, dstOffset, size });
        },
        finish: () => ({}) as GPUCommandBuffer,
      } as unknown as GPUCommandEncoder;
      return encoder;
    },
    features: { has: (name: string) => name === 'timestamp-query' && timestampQuery },
    adapterInfo: { timestampPeriod: 0.5 },
    queue: {
      writeBuffer: (buffer: GPUBuffer, offset: number, data: BufferSource) => {
        const src = data as Float32Array;
        new Uint8Array((buffer as unknown as FakeBuffer).data, offset).set(new Uint8Array(src.buffer, src.byteOffset, src.byteLength));
        h.writes.push({ label: (buffer as unknown as FakeBuffer).label, offset, f32: new Float32Array(src as Float32Array) });
      },
      submit: () => { h.submits++; },
    },
  } as unknown as GPUDevice;
  h.ctx = { initialized: true, device, preferredFormat: 'bgra8unorm', drawingBufferWidth: 640, drawingBufferHeight: 360 } as unknown as Context;
  return h;
}

const buf = (h: Harness, label: string): FakeBuffer | undefined => h.buffers.filter((b) => b.label === label).slice(-1)[0];

describe('DebrisFlowGpu（记录型假 device）', () => {
  const mkState = (): DebrisFlowState => createDebrisFlow(slopedPlane(16, 12, 5, 0.2, 0.3), 16, 12, 5, {
    boundary: 'open', initialDepthAt: (_x, _y, z) => (z > 80 ? 1.5 : 0), initialConcentration: 0.2,
    source: { kind: 'inflow', x0: 7, x1: 8, y: 10, qM2s: [[0, 4], [60, 1]] },
  });

  it('无 device：构造 / reset / step / destroy 不抛，ready=false，step 返回 false，readback / readTiming reject', async () => {
    const g = new DebrisFlowGpu(null);
    expect(g.ready).toBe(false);
    g.reset(mkState());
    expect(g.ready).toBe(false);
    expect(g.step()).toBe(false);
    expect(g.steps).toBe(0);
    expect(g.colorTexture).toBeNull();
    expect(() => g.destroy()).not.toThrow();
    await expect(g.readback()).rejects.toThrow(/未就绪/);
    await expect(g.readTiming()).rejects.toThrow(/未就绪/);
    expect(() => g.reset(null as unknown as DebrisFlowState)).toThrow(TypeError);
  });

  it('reset 建资源（5 个状态缓冲 + ctrl + z0 + uniform + staging + 着色纹理）、3 条管线、6 个 bind group、uniform 初值', () => {
    const h = makeHarness();
    const g = new DebrisFlowGpu(h.ctx);
    const s = mkState();
    g.reset(s);
    expect(g.ready).toBe(true);
    expect(g.nx).toBe(16);
    expect(g.ny).toBe(12);
    expect(g.cellSizeM).toBe(5);
    const n = 16 * 12;
    for (const label of ['DebrisFlowGpu.Flow0', 'DebrisFlowGpu.Flow1', 'DebrisFlowGpu.Mid', 'DebrisFlowGpu.Bed0', 'DebrisFlowGpu.Bed1']) {
      expect(buf(h, label)!.size).toBe(n * 16);
    }
    expect(buf(h, 'DebrisFlowGpu.Ctrl')!.size).toBe(16);
    expect(buf(h, 'DebrisFlowGpu.Bed0Static')!.size).toBe(n * 4);
    expect(buf(h, 'DebrisFlowGpu.Uniform')!.size).toBe(DEBRIS_FLOW_UNIFORM_BYTES);
    expect(buf(h, 'DebrisFlowGpu.Staging')!.size).toBe(n * 32 + 16);
    expect(h.querySets).toHaveLength(0);
    expect(h.textures).toHaveLength(1);
    expect(h.textures[0].desc.format).toBe('rgba8unorm');
    expect(h.textures[0].desc.size).toEqual({ width: 16, height: 12 });
    expect(h.textures[0].desc.usage).toBe(TEX_TEXTURE_BINDING | TEX_STORAGE_BINDING);
    expect(h.pipelines.map((p) => p.label)).toEqual(['DebrisFlowGpu.Cfl', 'DebrisFlowGpu.Flux', 'DebrisFlowGpu.Update']);
    expect(h.pipelines.map((p) => p.desc.compute.entryPoint)).toEqual(['cs_cfl', 'cs_flux', 'cs_update']);
    expect(h.modules).toEqual([DEBRIS_FLOW_CFL_WGSL, DEBRIS_FLOW_FLUX_WGSL, DEBRIS_FLOW_UPDATE_WGSL]);
    expect(h.bgls.map((b) => b.entries.length)).toEqual([4, 6, 8]);
    expect(h.bgls[2].entries[6].storageTexture).toEqual({ format: 'rgba8unorm', access: 'write-only' });
    expect(h.bgls[2].entries[7].buffer).toEqual({ type: 'read-only-storage' });
    expect(h.bindGroups.map((b) => b.label)).toEqual([
      'DebrisFlowGpu.CflBG0', 'DebrisFlowGpu.FluxBG0', 'DebrisFlowGpu.UpdateBG0', 'DebrisFlowGpu.CflBG1', 'DebrisFlowGpu.FluxBG1', 'DebrisFlowGpu.UpdateBG1',
    ]);
    // uniform 初值：p6.y = dtMax、p6.x = 着色满量程 3
    const w = h.writes.find((x) => x.label === 'DebrisFlowGpu.Uniform')!;
    expect(w.f32[24]).toBe(3);
    expect(w.f32[25]).toBe(s.options.dtMax);
    expect(w.f32[16]).toBe(1); // 开边界
    expect(w.f32[17]).toBe(1); // 入流
    expect(w.f32[18]).toBe(2); // 两个折点
    expect(Array.from(w.f32.subarray(28, 32))).toEqual([0, 4, 60, 1]);
    // 上传的是 f32 版状态（flow0 / flow1 / mid 同值）
    const f0 = new Float32Array(buf(h, 'DebrisFlowGpu.Flow0')!.data);
    expect(f0[3]).toBeCloseTo(s.flow[3], 6);
    expect(f0.length).toBe(n * 4);
    expect(g.colorView).not.toBeNull();
    expect(g.currentFlowBuffer).toBe(h.buffers.find((b) => b.label === 'DebrisFlowGpu.Flow0'));
  });

  it('step：每步 1 个 compute pass、3 个 dispatch（1 / ⌈nx/8⌉×⌈ny/8⌉ ×2）、管线与 bind group 按 ping 轮换、每步 1 次 submit', () => {
    const h = makeHarness();
    const g = new DebrisFlowGpu(h.ctx);
    g.reset(mkState());
    expect(g.step()).toBe(true);
    expect(h.passes).toHaveLength(1);
    const p = h.passes[0];
    expect(p.dispatches).toEqual([1, 1, 1, 2, 2, 1, 2, 2, 1]);
    expect((p.pipeline as { label: string }).label).toBe('DebrisFlowGpu.Update');
    expect(p.bindGroups.map((b) => (b as { label: string }).label)).toEqual(['DebrisFlowGpu.CflBG0', 'DebrisFlowGpu.FluxBG0', 'DebrisFlowGpu.UpdateBG0']);
    expect(p.ended).toBe(true);
    expect(h.submits).toBe(1);
    expect(h.passDescs[0].timestampWrites).toBeUndefined();
    expect(g.steps).toBe(1);
    expect(g.lastEncodeMs).toBeGreaterThanOrEqual(0);
    // 每步只重写 p6（16 B @96）：dtRequested 缺省 = dtMax
    const w = h.writes.filter((x) => x.label === 'DebrisFlowGpu.Uniform');
    expect(w.slice(-1)[0].offset).toBe(96);
    expect(Array.from(w.slice(-1)[0].f32)).toEqual([3, g.options.dtMax, 0, 0]);
    g.step(0.125);
    expect(h.passes[1].bindGroups.map((b) => (b as { label: string }).label)).toEqual(['DebrisFlowGpu.CflBG1', 'DebrisFlowGpu.FluxBG1', 'DebrisFlowGpu.UpdateBG1']);
    expect(Array.from(h.writes.slice(-1)[0].f32)).toEqual([3, 0.125, 0, 0]);
    expect(h.submits).toBe(2);
    // 一步后 ping=1（当前态在 Flow1），两步后回到 Flow0
    expect(h.buffers.filter((b) => b.label === 'DebrisFlowGpu.Flow0')[0].destroyed).toBe(false);
    expect(g.currentFlowBuffer).toBe(h.buffers.filter((b) => b.label === 'DebrisFlowGpu.Flow0')[0]);
    expect(() => g.step(0)).toThrow(RangeError);
    expect(() => g.step(Number.NaN)).toThrow(RangeError);
    expect(g.steps).toBe(2);
  });

  it('readback：flow + bed + ctrl 拷进 staging（字节数 / 偏移），mapAsync 后解析为快照；并发调用串行排队', async () => {
    const h = makeHarness();
    const g = new DebrisFlowGpu(h.ctx);
    const s = mkState();
    g.reset(s);
    const p1 = g.readback();
    const p2 = g.readback();
    expect(p1).not.toBe(p2);                                          // 各拷一次、串行（staging 同一时刻只能一个映射）
    const [snap, snapB] = await Promise.all([p1, p2]);
    const n = 16 * 12;
    expect(h.copies.map((c) => [c.dstOffset, c.size])).toEqual([[0, n * 16], [n * 16, n * 16], [n * 32, 16], [0, n * 16], [n * 16, n * 16], [n * 32, 16]]);
    expect(h.copies.every((c) => c.dst.label === 'DebrisFlowGpu.Staging')).toBe(true);
    expect(buf(h, 'DebrisFlowGpu.Staging')!.mapCalls).toBe(2);
    expect(snap.h).toEqual(snapB.h);
    expect(snap.nx).toBe(16);
    expect(snap.step).toBe(0);
    expect(snap.time).toBe(0);
    expect(snap.lastDt).toBe(0);
    // 第二次拷贝排在第一次映射完成之后（第 4 次 copy 的源缓冲记录在第 1 次 mapAsync 之后）
    expect(h.copies[3].src).toBe(h.copies[0].src);
    for (let i = 0; i < n; i++) {
      expect(snap.h[i]).toBeCloseTo(s.flow[i * 4], 6);
      expect(snap.hu[i]).toBeCloseTo(s.flow[i * 4 + 1], 6);
      expect(snap.c[i]).toBeCloseTo(s.flow[i * 4 + 3], 6);
      expect(snap.z[i]).toBeCloseTo(s.bed[i * 4], 4);
      expect(snap.slopeTan[i]).toBeCloseTo(s.bed[i * 4 + 2], 6);
      expect(snap.wet[i]).toBe(s.bed[i * 4 + 3]);
    }
    // ctrl = [dt, 起始时间, 步序号, V] → time = 起始时间 + dt
    new Float32Array(buf(h, 'DebrisFlowGpu.Ctrl')!.data).set([0.5, 12, 7, 3]);
    const snap2 = await g.readback();
    expect(snap2.step).toBe(7);
    expect(snap2.time).toBe(12.5);
    expect(snap2.lastDt).toBe(0.5);
    // 换 ping 后读另一个 flow 缓冲
    g.step();
    await g.readback();
    expect(h.copies[h.copies.length - 3].src.label).toBe('DebrisFlowGpu.Flow1');
    expect(h.copies[h.copies.length - 2].src.label).toBe('DebrisFlowGpu.Bed1');
  });

  it('时间戳：无 timestamp-query 特性 → 不建 querySet、readTiming 为 null；有 → pass 带 timestampWrites、每步 resolve、读回 (end−begin)·周期', async () => {
    const h0 = makeHarness(false);
    const g0 = new DebrisFlowGpu(h0.ctx);
    g0.reset(mkState());
    expect(g0.timingSupported).toBe(false);
    g0.step();
    expect(h0.resolves).toHaveLength(0);
    expect(await g0.readTiming()).toBeNull();

    const h = makeHarness(true, 40000n);
    const g = new DebrisFlowGpu(h.ctx);
    g.reset(mkState());
    expect(g.timingSupported).toBe(true);
    expect(h.querySets).toHaveLength(1);
    expect(h.querySets[0].desc.type).toBe('timestamp');
    expect(h.querySets[0].desc.count).toBe(2);
    g.step();
    expect(h.passDescs[0].timestampWrites).toEqual({ querySet: expect.anything(), beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 });
    expect(h.resolves).toHaveLength(1);
    expect(h.resolves[0]).toMatchObject({ firstQuery: 0, queryCount: 2 });
    const t1 = g.readTiming();
    expect(g.readTiming()).toBe(t1);
    expect(await t1).toBeCloseTo((40000 * 0.5) / 1e6, 9);
    expect(buf(h, 'DebrisFlowGpu.TimestampStaging')!.mapCalls).toBe(1);
    // 再次 reset 不重建资源、步数清零
    g.reset(mkState());
    expect(h.querySets).toHaveLength(1);
    expect(g.steps).toBe(0);
  });

  it('setDepthScale：写 uniform p6.x；非法值抛错不改状态', () => {
    const h = makeHarness();
    const g = new DebrisFlowGpu(h.ctx);
    g.reset(mkState());
    g.setDepthScale(6);
    expect(g.depthScale).toBe(6);
    const w = h.writes[h.writes.length - 1];
    expect(w.label).toBe('DebrisFlowGpu.Uniform');
    expect(Array.from(w.f32)).toEqual([6, g.options.dtMax, 0, 0]);
    expect(() => g.setDepthScale(0)).toThrow(RangeError);
    expect(() => g.setDepthScale(Number.NaN)).toThrow(RangeError);
    expect(g.depthScale).toBe(6);
  });

  it('destroy 幂等：全部 buffer / 纹理 / querySet 销毁、ready=false；再次 reset 按新尺寸重建', () => {
    const h = makeHarness(true);
    const g = new DebrisFlowGpu(h.ctx);
    g.reset(mkState());
    const before = h.buffers.length;
    g.destroy();
    g.destroy();
    expect(h.buffers.every((b) => b.destroyed)).toBe(true);
    expect(h.textures.every((t) => t.destroyed)).toBe(true);
    expect(h.querySets.every((q) => q.destroyed)).toBe(true);
    expect(g.ready).toBe(false);
    expect(g.colorTexture).toBeNull();
    expect(g.step()).toBe(false);
    const big = createDebrisFlow(slopedPlane(24, 24, 5, 0.2), 24, 24, 5);
    g.reset(big);
    expect(g.ready).toBe(true);
    expect(h.buffers.length).toBe(before * 2);
    expect(buf(h, 'DebrisFlowGpu.Flow0')!.size).toBe(24 * 24 * 16);
    expect(h.pipelines).toHaveLength(6);
    g.step();
    expect(h.passes[h.passes.length - 1].dispatches).toEqual([1, 1, 1, 3, 3, 1, 3, 3, 1]);
    // 尺寸回到 16×12：再次重建
    g.reset(mkState());
    expect(h.buffers.length).toBe(before * 3);
    expect(buf(h, 'DebrisFlowGpu.Flow0')!.size).toBe(16 * 12 * 16);
    expect(g.nx).toBe(16);
    expect(g.step()).toBe(true);
    const count = h.buffers.length;
    g.reset(mkState());
    expect(h.buffers.length).toBe(count); // 同尺寸：不重建
  });
});


/**
 * weatherFx.spec.ts – P2-7 纯逻辑：
 * 雾因子随距离/高度单调、闪电包络峰值/衰减时间常数、参数钳制校验。
 */
import { beforeAll, describe, expect, it } from 'vitest';
import {
  applyHeightFalloff,
  blendFogFields,
  computeFogFactor,
  computeVisibilityFogFactor,
  enuBasisFromNormalizedEcef,
  fogExtinctionFromVisibility,
  fogFieldSigmaAt,
  fogSkyVeil,
  lightningEnvelope,
  linearToSrgb,
  sanitizeFogParams,
  sanitizeLightningParams,
  weatherFogHeightLayerM,
  weatherFogMist,
  weatherFogSigma,
  weatherFogTintFactor,
  WEATHER_FOG_ART_FACTOR,
  WEATHER_FOG_SKY_E0_RAD,
  WEATHER_FOG_VISIBILITY_EXP,
} from '../../src/effect/WeatherMath';
import {
  resolveAnchoredBox,
  Weather,
  WEATHER_DENSITY_SOFT_BAND,
  WEATHER_NEAR_GROUND_BOX,
  WEATHER_PARAMS_FLOATS,
  type AnchoredBoxContext,
  type WeatherLighting,
} from '../../src/effect/Weather';
import { WEATHER_SHADER, weatherShaderSoftParticles } from '../../src/shaders/WeatherShader';
import { Camera } from '../../src/scene/Camera';
import type { Scene } from '../../src/scene/Scene';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { FogEffect, LightningEffect } from '../../src/effect/WeatherFx';
import { WEATHER_FX_FOG_FIELD_OFFSET, WEATHER_FX_FOG_FIELDS, WEATHER_FX_SHADER, WEATHER_FX_UNIFORM_FLOATS } from '../../src/shaders/WeatherFxShader';
import { Context } from '../../src/renderer/Context';

describe('computeFogFactor（指数距离 + 高度衰减雾）', () => {
  it('距离单调递增（同高度），值域 [0,1)」，远距 → 1', () => {
    let prev = -1;
    for (const dist of [0, 1000, 10_000, 100_000, 1e6, 1e8]) {
      const f = computeFogFactor(dist, 0, 0.5, 0.12);
      expect(f).toBeGreaterThanOrEqual(prev);
      expect(f).toBeLessThanOrEqual(1);
      prev = f;
    }
    expect(computeFogFactor(0, 0, 0.5, 0.12)).toBe(0);
    expect(computeFogFactor(1e9, 0, 1, 0)).toBeCloseTo(1, 6);
  });

  it('高度单调递减（逆温层：像素海拔越高雾越薄）', () => {
    let prev = 2;
    for (const h of [0, 500, 2000, 8000, 20_000]) {
      const f = computeFogFactor(50_000, h, 0.6, 0.3);
      expect(f).toBeLessThanOrEqual(prev);
      prev = f;
    }
  });

  it('density=0 恒 0；负距离/负高度钳制安全', () => {
    expect(computeFogFactor(1e6, 100, 0, 0.5)).toBe(0);
    expect(computeFogFactor(-5, -100, 1, 1)).toBe(0);
  });
});

describe('lightningEnvelope（急升-衰减-余辉）', () => {
  const attack = 0.02, decay = 0.08, afterglow = 0.5;

  it('t<0 恒 0（未触发）；攻击段线性升至峰值 1', () => {
    expect(lightningEnvelope(-1, attack, decay, afterglow)).toBe(0);
    expect(lightningEnvelope(0, attack, decay, afterglow)).toBe(0);
    expect(lightningEnvelope(attack / 2, attack, decay, afterglow)).toBeCloseTo(0.5, 9);
    expect(lightningEnvelope(attack, attack, decay, afterglow)).toBeCloseTo(1, 9);
  });

  it('峰值恰在 t=attack；之后单调衰减；时间常数数量级正确', () => {
    const peak = lightningEnvelope(attack, attack, decay, afterglow);
    for (const t of [attack + 0.01, attack + decay, attack + 5 * decay]) {
      expect(lightningEnvelope(t, attack, decay, afterglow)).toBeLessThan(peak);
    }
    // 攻击后 1 个 decay 主衰减项 0.75→0.276 + 余辉 0.25→0.245。
    const v1 = lightningEnvelope(attack + decay, attack, decay, afterglow);
    expect(v1).toBeCloseTo(0.75 * Math.exp(-1) + 0.25 * Math.exp(-decay / afterglow), 9);
    // 长尾由 afterglow 主导：t=attack+2s 仍有可感知余辉。
    // 长尾由 afterglow 主导：t=attack+1s 仍有可感知余辉（0.25·e^-2 ≈ 0.034）。
    expect(lightningEnvelope(attack + 1.0, attack, decay, afterglow)).toBeGreaterThan(0.01);
  });
});

describe('参数钳制', () => {
  it('Fog：负 density/heightFalloff 钳 0，skyTint 钳 [0,1]，默认填充', () => {
    const p = sanitizeFogParams({ density: -1, heightFalloff: -3, skyTint: 5 });
    expect(p.density).toBe(0);
    expect(p.heightFalloff).toBe(0);
    expect(p.skyTint).toBe(1);
    expect(p.tintColor).toEqual([0.78, 0.82, 0.88, 1]);
  });

  it('Lightning：intensity/chance 钳 [0,1]，间隔钳非负', () => {
    const p = sanitizeLightningParams({ intensity: 2, doubleStrikeChance: -1, meanIntervalSec: -5 });
    expect(p.intensity).toBe(1);
    expect(p.doubleStrikeChance).toBe(0);
    expect(p.meanIntervalSec).toBe(0);
    expect(p.color).toEqual([0.85, 0.9, 1.0]);
  });
});

describe('LightningEffect 时序（GPU-free：包络/序列状态机）', () => {
  const makeEffect = (rng: () => number) =>
    new LightningEffect({} as Context, { intensity: 0.8, meanIntervalSec: 0 }, rng);

  it('strike → 包络升起衰减；未 strike 恒 0', () => {
    const fx = makeEffect(() => 0.99);
    expect(fx.currentEnvelope).toBe(0);
    fx.strike();
    expect(fx.currentEnvelope).toBe(0); // t=0 恰为 0（attack 起点）
    fx.step(0.01);
    expect(fx.currentEnvelope).toBeGreaterThan(0.4);
    fx.step(0.5);
    expect(fx.currentEnvelope).toBeLessThan(0.2);
    fx.step(5);
    expect(fx.currentEnvelope).toBeLessThan(0.01);
  });

  it('双闪：第二次 strike 在主衰减后重置包络', () => {
    const fx = makeEffect(() => 0); // rng=0 → 不触发双闪
    fx.strike();
    fx.step(1.0);
    const before = fx.currentEnvelope;
    expect(before).toBeLessThan(0.1);
    fx.strike();
    fx.step(0.01);
    expect(fx.currentEnvelope).toBeGreaterThan(before);
    expect(fx.currentEnvelope).toBeGreaterThan(0.4);
  });

  it('W1-R1 无记忆指数间隔：每步概率 = 1 − exp(−dt/mean)，与累计计时无关（旧缺陷：用累计时间当概率 → 约 320 次/分）', () => {
    // rng 恒 0.5：每步 chance = 1 − exp(−0.1/5) ≈ 0.0198 < 0.5 → 200 步 0 次主击
    const hitsA: number[] = [];
    const a = new LightningEffect({} as Context, { intensity: 0.8, meanIntervalSec: 5, doubleStrikeChance: 0.3 }, () => 0.5);
    a.onStrike = (s) => hitsA.push(s);
    for (let i = 0; i < 200; i++) a.step(0.1);
    expect(hitsA).toHaveLength(0);
    expect(a.currentEnvelope).toBe(0);
    expect(a.sinceAutoStrikeSec).toBeCloseTo(20, 9);       // 诊断量：只累计不参与概率

    // rng 恒 0.01 < 0.0198 → 每步都主击（主击 + 双闪判定各耗一次 rng；双闪不重复计 onStrike）
    const hitsB: number[] = [];
    const b = new LightningEffect({} as Context, { intensity: 0.8, meanIntervalSec: 5, doubleStrikeChance: 0.3 }, () => 0.01);
    b.onStrike = (s) => hitsB.push(s);
    for (let i = 0; i < 200; i++) b.step(0.1);
    expect(hitsB).toHaveLength(200);
    expect(b.sinceAutoStrikeSec).toBe(0);                  // 最后一步刚击过 → 归零

    // 阈值贴边：rng 恒 0.019；dt=0.1、mean=5 → chance=0.0198013 > 0.019 触发；dt=0.05 → chance=0.0099502 < 0.019 不触发
    const hitsC: number[] = [];
    const c = new LightningEffect({} as Context, { intensity: 0.8, meanIntervalSec: 5, doubleStrikeChance: 0 }, () => 0.019);
    c.onStrike = (s) => hitsC.push(s);
    c.step(0.05);
    expect(hitsC).toHaveLength(0);
    c.step(0.1);
    expect(hitsC).toHaveLength(1);
    expect(1 - Math.exp(-0.1 / 5)).toBeGreaterThan(0.019);
    expect(1 - Math.exp(-0.05 / 5)).toBeLessThan(0.019);

    // dt 钳 ≤ 0.1 s：一大步 dt=5 不会变成 chance≈0.632（那样 rng 0.5 会触发）
    const hitsD: number[] = [];
    const d = new LightningEffect({} as Context, { intensity: 0.8, meanIntervalSec: 5, doubleStrikeChance: 0 }, () => 0.5);
    d.onStrike = (s) => hitsD.push(s);
    d.step(5);
    expect(hitsD).toHaveLength(0);
    expect(d.sinceAutoStrikeSec).toBeCloseTo(0.1, 9);

    // 手动模式（meanInterval = 0）不自动触发、不计时
    const e = new LightningEffect({} as Context, { intensity: 0.8, meanIntervalSec: 0 }, () => 0);
    e.step(0.1);
    expect(e.currentEnvelope).toBe(0);
    expect(e.sinceAutoStrikeSec).toBe(0);
  });

  it('W1-R1 帧率无关性：固定种子序列下 step(0.1)×N 与 step(0.05)×2N 的主击次数一致（误差 < 15%），且接近解析期望 N·dt/mean', () => {
    const mulberry32 = (seed: number): (() => number) => {
      let s = seed >>> 0;
      return () => {
        s = (s + 0x6D2B79F5) >>> 0;
        let t = s;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    };
    const run = (dt: number, steps: number, seed: number): number => {
      let n = 0;
      const fx = new LightningEffect({} as Context, { intensity: 0.8, meanIntervalSec: 5, doubleStrikeChance: 0.35 }, mulberry32(seed));
      fx.onStrike = () => { n++; };
      for (let i = 0; i < steps; i++) fx.step(dt);
      return n;
    };
    const TOTAL_SEC = 20000;                                // 大样本：解析期望 20000/5 = 4000 次（相对标准差 ≈ 1.6%）
    const coarse = run(0.1, TOTAL_SEC / 0.1, 12345);
    const fine = run(0.05, TOTAL_SEC / 0.05, 12345);
    const expected = TOTAL_SEC / 5;                         // 泊松：平均 5 s 一次 → 4000 次
    expect(Math.abs(coarse - fine) / expected).toBeLessThan(0.15);
    expect(Math.abs(coarse - expected) / expected).toBeLessThan(0.15);
    expect(Math.abs(fine - expected) / expected).toBeLessThan(0.15);
  });
});

describe('FogEffect 参数面', () => {
  it('setDensity / setParams 钳制生效', () => {
    const fx = new FogEffect({} as Context, { density: 0.4 });
    fx.setDensity(3);
    expect(fx.density).toBe(1);
    fx.setParams({ skyTint: -1 });
    expect(fx.params.skyTint).toBe(0);
    expect(fx.params.density).toBe(1); // 未给出的字段保留
  });
});

// ── W1：FogEffect 能见度模式 / LightningEffect 自动推进与闪光联动 ──────────────
// 最小 GPU 桩（node 环境无 WebGPU 全局枚举：桩范式照 tests/shaders/uniformLayoutSweep.spec.ts）
function makeWeatherFxCtx(): { ctx: Context; writes: Float32Array[] } {
  const writes: Float32Array[] = [];
  const device = {
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
    createBindGroup: () => ({}),
    createSampler: () => ({}),
    createTexture: () => ({ createView: () => ({}), destroy: () => undefined }),
    createBuffer: () => ({ destroy: () => undefined }),
  };
  const ctx = {
    device,
    preferredFormat: 'bgra8unorm',
    createSampler: () => ({}),
    createShaderModule: () => ({}),
    writeBuffer: (_b: unknown, _o: number, data: ArrayBufferView) => { writes.push(new Float32Array(data as Float32Array)); },
  };
  return { ctx: ctx as unknown as Context, writes };
}

function makeWeatherFxEncoder(): GPUCommandEncoder {
  const pass = { setPipeline: () => undefined, setBindGroup: () => undefined, draw: () => undefined, end: () => undefined };
  return { beginRenderPass: () => pass } as unknown as GPUCommandEncoder;
}

describe('FogEffect 能见度模式（W1：1 − exp(−σ·dist)，σ = art × 3.912 / visibility）', () => {
  beforeAll(() => {
    const g = globalThis as unknown as Record<string, unknown>;
    g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
    g.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
    g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  });

  it('【后置条件】setVisibilityM 后上传 σ 与模式开关；setParams / setDensity 回到旧路径（以最后设置者为准）', () => {
    const { ctx, writes } = makeWeatherFxCtx();
    const fx = new FogEffect(ctx, { density: 0.14, skyTint: 0.35, tintColor: [0.44, 0.54, 0.7, 1] });
    fx.setScenePosView(null);
    fx.prepare();
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    // uniform 是 Float32Array：用 Math.fround(期望值) 对照，容差按 f32 精度（6 位小数）。
    expect(writes[0][4]).toBeCloseTo(Math.fround(0.14), 6);   // 旧路径：params.x = density
    expect(writes[0][7]).toBe(0);                 // 模式开关缺省 0
    expect(writes[0][6]).toBeCloseTo(Math.fround(0.35), 6);

    fx.setVisibilityM(1000);
    expect(fx.visibilityM).toBe(1000);
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    expect(writes[1][4]).toBeCloseTo(Math.fround((0.35 * 3.912) / 1000), 9); // params.x = σ（1/米）
    expect(writes[1][7]).toBe(1);

    fx.setColor([0.5, 0.6, 0.7]);
    fx.setSkyTint(0.2);
    expect(fx.visibilityM).toBe(1000);            // 改色 / 天空占比不切模式
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    expect(writes[2][4]).toBeCloseTo(Math.fround((0.35 * 3.912) / 1000), 9);
    expect(writes[2][6]).toBeCloseTo(Math.fround(0.2), 6);
    expect(writes[2][8]).toBeCloseTo(Math.fround(0.5), 6);
    expect(writes[2][9]).toBeCloseTo(Math.fround(0.6), 6);
    expect(writes[2][10]).toBeCloseTo(Math.fround(0.7), 6);

    fx.setParams({ skyTint: 0.1 });
    expect(fx.visibilityM).toBeNull();            // 回旧路径
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    expect(writes[3][4]).toBeCloseTo(Math.fround(0.14), 6);
    expect(writes[3][7]).toBe(0);

    fx.setVisibilityM(500);
    fx.setDensity(0.2);
    expect(fx.visibilityM).toBeNull();
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    expect(writes[4][4]).toBeCloseTo(Math.fround(0.2), 6);
    // 能见度模式下 density = 0 也要画（旧路径 density = 0 跳画）
    fx.setVisibilityM(300);
    fx.setParams({ density: 0, skyTint: 0.3 });
    fx.setVisibilityM(300);
    const n = writes.length;
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    expect(writes.length).toBe(n + 1);
    fx.setDensity(0);
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    expect(writes.length).toBe(n + 1);            // 旧路径 density = 0 → 跳画
  });

  it('【前置条件】非法能见度抛 RangeError 且不改状态；自定义艺术系数生效；着色器含能见度分支且旧表达式原样保留', () => {
    const { ctx } = makeWeatherFxCtx();
    const fx = new FogEffect(ctx, { density: 0.3 });
    for (const bad of [0, -5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => fx.setVisibilityM(bad)).toThrow(RangeError);
    }
    expect(fx.visibilityM).toBeNull();
    expect(fx.density).toBe(0.3);
    fx.setVisibilityM(1000, 0.2);
    expect(fx.visibilityArtFactor).toBeCloseTo(0.2, 12);
    expect(fogExtinctionFromVisibility(1000, 0.2)).toBeCloseTo((0.2 * 3.912) / 1000, 15);
    const wgsl = WEATHER_FX_SHADER;
    expect(wgsl).toContain('if (u.params.w > 0.5) {');
    // W1-R1：能见度分支改为 σ_local（高度层可选）并封顶 maxOpacity；旧 density 表达式仍在前面逐字保留。
    expect(wgsl).toContain('factor = 1.0 - exp(-sigmaLocal * dist);');
    expect(wgsl).toContain('factor = min(factor, clamp(u.cameraPos.w, 0.0, 1.0));');
    expect(wgsl).toContain('factor = 1.0 - exp(-density * 3e-5 * dist * exp(-falloff * h));');
    expect(wgsl.indexOf('factor = 1.0 - exp(-density * 3e-5 * dist * exp(-falloff * h));'))
      .toBeLessThan(wgsl.indexOf('if (u.params.w > 0.5) {'));
    // 旧路径的视觉项与平铺天空占比仍逐字保留；新天空公式只在能见度模式且 camFov.w ≥ 0 时启用。
    expect(wgsl).toContain('let a = factor * (1.0 - 0.6 * heightMix);');
    expect(wgsl).toContain('} else if (u.params.w > 0.5 && u.camFov.w >= 0.0) {');
    // R4 天空：veil = skyVeil − skyAttenB·0.75·(1 − exp(−elev/E0))；skyVeil（veilA）与 skyAttenB（veilB）各自按端点
    // 权重线性插值 → 每个仰角的雾量对进度线性（等价旧式 skyVeil·(1 − (1−mist)·K)，但不再有乘积的非线性）。
    expect(wgsl).toContain('let veilA = clamp(u.camFov.w, 0.0, 1.0);');
    expect(wgsl).toContain('let veilB = clamp(u.viewport.w, 0.0, 1.0);');
    expect(wgsl).toContain('let kExp = 0.75 * (1.0 - exp(-elev / max(u.camFov.z, 1e-6)));');
    expect(wgsl).toContain('let veil = clamp(veilA - veilB * kExp, 0.0, 1.0);');
    expect(wgsl).toContain('skyAlpha = min(veil + lift, 1.0);');
    // 高度层：几何椭球高度函数（不能用 length−1）+ 相对参考海拔 floor 的密度原函数
    expect(wgsl).toContain('fn fogAltM(p : vec3<f32>) -> f32 {');
    expect(wgsl).toContain('fn fogLayerG(h : f32, floorAlt : f32, layerH : f32) -> f32 {');
    expect(wgsl).toContain('fn fogLayerDelta(hPix : f32, hCam : f32, floorAlt : f32, layerH : f32) -> f32 {');
    // R4 端点雾场：每个端点场固定 H（H≤0 均匀场恒 σ，不进分层公式）各算一次，再按权重线性混合（不再对 σ/H 参数插值）
    expect(wgsl).toContain('fogFields : array<vec4<f32>, 3>,');
    expect(wgsl).toContain('fn fogFieldSigma(f : vec4<f32>, hPix : f32, hCam : f32, dh : f32) -> f32 {');
    expect(wgsl).toContain('sigmaLocal = (fogFieldSigma(f0, hPix, hCam, dh) + fogFieldSigma(f1, hPix, hCam, dh)');
    expect(wgsl).toContain('+ fogFieldSigma(f2, hPix, hCam, dh)) / wSum;');
    expect(wgsl).toContain('s = f.x * fogLayerDelta(hPix, hCam, f.z, f.y) / dh;');
    // R4 天空：veil = skyVeil − skyAttenB·0.75·(1 − e^{−elev/E0})，两个量各自端点线性 → 每个仰角对进度线性
    expect(wgsl).toContain('let veil = clamp(veilA - veilB * kExp, 0.0, 1.0);');
    expect(wgsl.indexOf('factor = 1.0 - exp(-density * 3e-5 * dist * exp(-falloff * h));'))
      .toBeLessThan(wgsl.indexOf('fogFieldSigma(f0, hPix')); // 旧 density 表达式仍在端点雾场求值之前
    // R3：天空雾量只受 [0,1] 钳制，不再被地形 maxOpacity 封顶（雷暴 skyVeil 1.0 可整条盖住地平带）
    expect(wgsl).toContain('skyAlpha = min(veil + lift, 1.0);');
    // 旧路径不读新追加槽位：fogFields（u.fogFields[0..2]）只在能见度分支内读取。
    expect(wgsl.indexOf('u.fogFields[0]')).toBeGreaterThan(wgsl.indexOf('if (u.params.w > 0.5) {'));
    expect(wgsl.indexOf('u.viewport.w')).toBeGreaterThan(wgsl.indexOf('} else if (u.params.w > 0.5 && u.camFov.w >= 0.0) {'));
  });

  it('【不变量 / 单调】computeVisibilityFogFactor：距离单调增、能见度单调减、值域 [0,1)、与 σ 公式同式', () => {
    expect(fogExtinctionFromVisibility(0)).toBe(0);
    expect(fogExtinctionFromVisibility(Number.NaN)).toBe(0);
    expect(fogExtinctionFromVisibility(1000)).toBeCloseTo(0.35 * 3.912 / 1000, 15);
    expect(computeVisibilityFogFactor(-5, 1000)).toBe(0);
    expect(computeVisibilityFogFactor(0, 1000)).toBe(0);
    let prev = -1;
    // 距离取到 20 km（能见度 1 km 时 σ·d ≈ 27 → 雾量 1 − e⁻²⁷ ≈ 1 − 1.3e-12，仍严格 < 1；再远会在双精度下饱和成 1.0）
    for (const d of [100, 300, 1000, 3000, 10000, 20000]) {
      const f = computeVisibilityFogFactor(d, 1000);
      expect(f).toBeGreaterThanOrEqual(prev);
      expect(f).toBeLessThan(1);
      expect(f).toBeCloseTo(1 - Math.exp(-(0.35 * 3.912 / 1000) * d), 12);
      prev = f;
    }
    let prevV = 2;
    for (const v of [300, 600, 3000, 8000, 40000]) {
      const f = computeVisibilityFogFactor(2000, v);
      expect(f).toBeLessThanOrEqual(prevV);
      prevV = f;
    }
    expect(computeVisibilityFogFactor(1000, 1000)).toBeCloseTo(1 - Math.exp(-1.3692), 12); // 能见度处 ≈ 74.5%
  });
});

describe('LightningEffect W1：autoStep / onStrike / flashLevel / strike(scale)', () => {
  beforeAll(() => {
    const g = globalThis as unknown as Record<string, unknown>;
    g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
    g.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
    g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  });

  it('【状态 / 不变量】缺省行为不变：autoStep 缺省 false，execute 不推进时间（仍由页面 step(dt) 驱动）', () => {
    const { ctx } = makeWeatherFxCtx();
    const fx = new LightningEffect(ctx, { intensity: 0.8, meanIntervalSec: 0 }, () => 0.99);
    expect(fx.autoStep).toBe(false);
    expect(fx.onStrike).toBeUndefined();
    expect(fx.flashLevel).toBe(0);
    fx.strike();
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 100);
    expect(fx.currentEnvelope).toBe(0);           // time=100 没有被用来推进
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 100.5);
    expect(fx.currentEnvelope).toBe(0);
    fx.step(0.02);
    expect(fx.currentEnvelope).toBeCloseTo(1, 9); // 页面自己 step 仍生效
    expect(fx.flashLevel).toBeCloseTo(1, 9);
  });

  it('【转移】autoStep = true：execute 按相邻两帧 time 差推进；首帧 dt = 0；大跳钳 ≤ 0.1 s', () => {
    const { ctx } = makeWeatherFxCtx();
    const fx = new LightningEffect(ctx, { intensity: 0.8, meanIntervalSec: 0 }, () => 0.99);
    fx.autoStep = true;
    fx.strike();
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 50);      // 首帧：不推进
    expect(fx.currentEnvelope).toBe(0);
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 50.01);   // dt = 0.01 → 攻击段一半
    expect(fx.currentEnvelope).toBeCloseTo(0.5, 9);
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 50.02);   // dt = 0.01 → 峰值
    expect(fx.currentEnvelope).toBeCloseTo(1, 9);
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 95);      // 大跳：只推进 0.1 s
    expect(fx.currentEnvelope).toBeCloseTo(lightningEnvelope(0.12), 12);
    // 切回 false 后 execute 不再推进；重新开启首帧 dt = 0
    fx.autoStep = false;
    const e = fx.currentEnvelope;
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 96);
    expect(fx.currentEnvelope).toBe(e);
    fx.autoStep = true;
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 1000);
    expect(fx.currentEnvelope).toBe(e);
  });

  it('【转移 / 后置条件】onStrike 只在主击起始触发（手动 / 自动序列；双闪第二击不重复计数），参数 = 峰值倍率', () => {
    const { ctx } = makeWeatherFxCtx();
    const hits: number[] = [];
    const fx = new LightningEffect(ctx, { intensity: 0.8, meanIntervalSec: 0, doubleStrikeChance: 0.3 }, () => 0); // rng=0 → 每次都双闪
    fx.onStrike = (s) => hits.push(s);
    fx.strike(0.6);
    expect(hits).toEqual([0.6]);
    expect(fx.flashLevel).toBe(0);
    fx.step(0.02);
    expect(fx.flashLevel).toBeCloseTo(0.6, 9);    // 峰值归一化：0.6 倍闪击峰值 = 0.6
    fx.step(1.0);                                  // t ≥ attack + 2·decay → 第二击（包络重置到 t = 0）
    expect(hits).toEqual([0.6]);                   // 双闪是主击的延续：不重复通知
    expect(fx.flashLevel).toBe(0);
    fx.step(0.02);
    expect(fx.flashLevel).toBeCloseTo(0.6, 9);    // 第二击同样按 0.6 倍率
    // 自动序列每次主击通知一次（双闪仍不重复）
    const autoHits: number[] = [];
    const auto = new LightningEffect(ctx, { intensity: 0.8, meanIntervalSec: 5, doubleStrikeChance: 1 }, () => 0.001);
    auto.onStrike = (s) => autoHits.push(s);
    auto.step(0.1);
    expect(autoHits).toEqual([1]);
    auto.step(0.1);
    auto.step(0.1);
    expect(autoHits).toEqual([1, 1, 1]);
  });

  it('类缺省包络不变（旧页面零回归）：attack 0.02 / decay 0.08 / afterglow 0.5', () => {
    const fx = new LightningEffect({} as Context, { intensity: 0.8, meanIntervalSec: 0 }, () => 0.99);
    expect(fx.envelope).toEqual({ attack: 0.02, decay: 0.08, afterglow: 0.5 });
  });

  it('【后置条件】strike(scale) 真正缩放屏上闪白：上传的 envelope = 包络 × intensity × scale；缺省 1 = 旧式', () => {
    const { ctx, writes } = makeWeatherFxCtx();
    const fx = new LightningEffect(ctx, { intensity: 0.8, meanIntervalSec: 0 }, () => 0.99);
    fx.prepare();
    fx.strike();
    fx.step(0.02);
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    expect(writes[0][4]).toBeCloseTo(Math.fround(0.8), 6);     // 1 × 0.8 × 1（与引入前相同；uniform 为 f32）
    fx.strike(0.5);
    fx.step(0.02);
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    expect(writes[1][4]).toBeCloseTo(Math.fround(0.4), 6);     // 1 × 0.8 × 0.5
    expect(fx.flashLevel).toBeCloseTo(0.5, 9);
    fx.strike(Number.NaN);                          // 非有限按 1
    fx.step(0.02);
    expect(fx.flashLevel).toBeCloseTo(1, 9);
    fx.strike(-3);                                  // 负值钳 0
    fx.step(0.02);
    expect(fx.flashLevel).toBe(0);
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    expect(writes.length).toBe(2);                  // 包络 0 → 不画
  });
});

// ── W1-R1：雾重做（显示域雾色 / 仰角衰减的天空占比 / 高度层 / maxOpacity）的纯函数与 uniform ──
describe('WeatherMath W1-R1 纯函数', () => {
  it('linearToSrgb【后置条件】端点 0→0、1→1；单调递增；值域 [0,1]；非正 / NaN → 0；已知点 0.5 → ≈0.7354', () => {
    expect(linearToSrgb(0)).toBe(0);
    expect(linearToSrgb(1)).toBe(1);
    expect(linearToSrgb(-2)).toBe(0);
    expect(linearToSrgb(Number.NaN)).toBe(0);
    expect(linearToSrgb(5)).toBe(1);
    expect(linearToSrgb(0.5)).toBeCloseTo(0.735357, 5);
    expect(linearToSrgb(0.001)).toBeCloseTo(0.01292, 6); // 线性段
    let prev = -1;
    for (let i = 0; i <= 50; i++) {
      const v = linearToSrgb(i / 50);
      expect(v).toBeGreaterThanOrEqual(prev);
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
      prev = v;
    }
  });

  it('fogSkyVeil【端点 / 单调 / 值域】elev=0 → skyVeil；elev=90° → ≈0.25·skyVeil；仰角越大越小；负仰角按 0', () => {
    const E0 = WEATHER_FOG_SKY_E0_RAD;
    expect(E0).toBeCloseTo(Math.PI / 18, 12); // 10°
    expect(fogSkyVeil(0, 0.8, E0)).toBeCloseTo(0.8, 12);
    expect(fogSkyVeil(Math.PI / 2, 0.8, E0)).toBeCloseTo(0.8 * 0.25, 3);
    expect(fogSkyVeil(Math.PI / 2, 0.8, E0)).toBeGreaterThan(0.8 * 0.25);
    expect(fogSkyVeil(-0.3, 0.8, E0)).toBe(fogSkyVeil(0, 0.8, E0));
    expect(fogSkyVeil(5, 0.8, E0)).toBe(fogSkyVeil(Math.PI / 2, 0.8, E0));
    let prev = 2;
    for (const deg of [0, 2, 5, 10, 20, 45, 90]) {
      const v = fogSkyVeil(deg * Math.PI / 180, 0.6, E0);
      expect(v).toBeLessThanOrEqual(prev);
      expect(v).toBeGreaterThanOrEqual(0.6 * 0.25 - 1e-9);
      expect(v).toBeLessThanOrEqual(0.6 + 1e-12);
      prev = v;
    }
    // 10° 处：0.25 + 0.75/e
    expect(fogSkyVeil(E0, 1, E0)).toBeCloseTo(0.25 + 0.75 * Math.exp(-1), 12);
    expect(fogSkyVeil(0, 7, E0)).toBe(1);       // skyVeil 钳 [0,1]
    expect(fogSkyVeil(0, Number.NaN, E0)).toBe(0);
    expect(fogSkyVeil(0, 0.5, 0)).toBe(fogSkyVeil(0, 0.5, E0)); // 非法 E0 回默认
    // R2：浓雾区权重 mist 收窄仰角衰减 —— mist=1（雾 / 暴雪）各仰角恒为 skyVeil（头顶也盖住）；mist=0 与旧式逐位相同
    for (const deg of [0, 10, 30, 60, 90]) {
      expect(fogSkyVeil(deg * Math.PI / 180, 0.9, E0, 1)).toBeCloseTo(0.9, 12);
      expect(fogSkyVeil(deg * Math.PI / 180, 0.9, E0, 0)).toBe(fogSkyVeil(deg * Math.PI / 180, 0.9, E0));
    }
    expect(fogSkyVeil(Math.PI / 2, 0.8, E0, 0.5)).toBeGreaterThan(fogSkyVeil(Math.PI / 2, 0.8, E0, 0));
    expect(fogSkyVeil(Math.PI / 2, 0.8, E0, 0.5)).toBeLessThan(fogSkyVeil(Math.PI / 2, 0.8, E0, 1));
    // 一般式：v·(1 − (1−m)·0.75·(1−e^{−elev/E0}))
    expect(fogSkyVeil(E0, 1, E0, 0.25)).toBeCloseTo(1 - 0.75 * 0.75 * (1 - Math.exp(-1)), 12);
    expect(fogSkyVeil(0, 1, E0, 0.3)).toBeCloseTo(1, 12);
    expect(fogSkyVeil(1, 0.8, E0, 7)).toBeCloseTo(0.8, 12); // mist 钳 [0,1]
  });

  it('applyHeightFalloff【状态 / 端点 / 单调】H≤0 原样；同高 → σ·e^(−hCam/H)；像素越高雾越薄；雾沉在低处', () => {
    const sigma = 1e-4;
    expect(applyHeightFalloff(sigma, 100, 100, 0)).toBe(sigma);
    expect(applyHeightFalloff(sigma, 100, 100, -5)).toBe(sigma);
    expect(applyHeightFalloff(0, 100, 200, 50)).toBe(0);
    expect(applyHeightFalloff(sigma, 500, 500, 50)).toBeCloseTo(sigma * Math.exp(-500 / 50), 15);
    let prev = Infinity;
    for (const hp of [0, 60, 200, 600, 1200, 2500]) {
      const s = applyHeightFalloff(sigma, hp, 2575, 50);
      expect(s).toBeGreaterThan(0);
      expect(s).toBeLessThanOrEqual(prev);
      prev = s;
    }
    // 相机高 2575 m、H=50 m：谷底（60 m）等效 σ 远大于山脊（600 m）
    const valley = applyHeightFalloff(sigma, 60, 2575, 50);
    const ridge = applyHeightFalloff(sigma, 600, 2575, 50);
    expect(valley).toBeGreaterThan(ridge * 100);
    // 低处雾浓：同样低于相机时，像素越低 σ 越大
    expect(applyHeightFalloff(sigma, 60, 2575, 800)).toBeGreaterThan(applyHeightFalloff(sigma, 600, 2575, 800));
    // R2：相对参考海拔 floor（盆地谷底）—— floor=0 为旧绝对式；floor>0 时参考高度及以下密度恒 1，
    // 谷底像素（h ≤ floor）比 floor=0 更浓；同高 ≤ floor 处等效 σ 就是 σ（exp(0)=1）
    const G = (h: number, F: number, H: number): number => (h <= F ? h : F + H * (1 - Math.exp(-(h - F) / H)));
    const eff = (hPix: number, hCam: number, F: number, H: number): number => sigma * (G(hPix, F, H) - G(hCam, F, H)) / (hPix - hCam);
    expect(applyHeightFalloff(sigma, 50, 2575, 100, 60)).toBeCloseTo(eff(50, 2575, 60, 100), 15);
    expect(applyHeightFalloff(sigma, 50, 2575, 100, 60)).toBeGreaterThan(applyHeightFalloff(sigma, 50, 2575, 100, 0));
    expect(applyHeightFalloff(sigma, 50, 50, 100, 60)).toBeCloseTo(sigma, 15); // 同高且在 floor 以下：密度 1（exp(0)）
    expect(applyHeightFalloff(sigma, 260, 260, 100, 60)).toBeCloseTo(sigma * Math.exp(-200 / 100), 15); // 同高且在 floor 之上
    // 谷底 vs 山脊（floor=60, H=100）：远眺相机 2575 m → 谷底 h=67 明显浓于山脊 h=420
    const v2 = applyHeightFalloff(sigma, 67, 2575, 100, 60);
    const r2 = applyHeightFalloff(sigma, 420, 2575, 100, 60);
    expect(v2).toBeGreaterThan(r2 * 2);
    expect(applyHeightFalloff(sigma, 67, 2575, 100, 60)).toBeCloseTo(eff(67, 2575, 60, 100), 15);
    // 参考海拔非有限回 0；floor 增大 → 同高度像素雾更浓（单调）
    expect(applyHeightFalloff(sigma, 67, 2575, 100, Number.NaN)).toBe(applyHeightFalloff(sigma, 67, 2575, 100, 0));
    expect(applyHeightFalloff(sigma, 200, 2575, 100, 33)).toBeLessThan(applyHeightFalloff(sigma, 200, 2575, 100, 60));
    // R3 连续端点【转移 / 不变量】：H=0 精确均匀 σ；H∈(0,30) 按 w=smoothstep(0,30,H) 在 σ 与分层 σ_layered 间混合；
    // H≥30 纯分层。旧式「H>0 直接分层」在 H→0+ 与 H=0 不等价 → 过渡末段雾幕瞬间开关（帧差 2.33×）。
    const H1 = 10, hp1 = 10, hc1 = 100;
    const lay = (H: number): number => sigma * H * (Math.exp(-hc1 / H) - Math.exp(-hp1 / H)) / (hp1 - hc1);
    const sLay10 = lay(H1);
    const tW = H1 / 30, w10 = tW * tW * (3 - 2 * tW);
    expect(applyHeightFalloff(sigma, hp1, hc1, H1)).toBeCloseTo(sigma + (sLay10 - sigma) * w10, 15);
    expect(applyHeightFalloff(sigma, hp1, hc1, 0.3)).toBeGreaterThan(0.999 * sigma);   // H 极小 → 几乎纯均匀雾
    expect(applyHeightFalloff(sigma, hp1, hc1, 0.3)).toBeLessThan(sigma);
    expect(applyHeightFalloff(sigma, hp1, hc1, 30)).toBeCloseTo(lay(30), 15);          // H=30 → w=1 纯分层
    expect(applyHeightFalloff(sigma, hp1, hc1, 60)).toBeCloseTo(lay(60), 15);          // H≥30 纯分层（同式）
    // 连续性（H ∈ [0,30]）：H 从 0 连续增大，混合值单调下降且无跳变（总变化 σ→lay(30) 平滑分摊在 30 m 内）
    let prevH = applyHeightFalloff(sigma, hp1, hc1, 0);
    expect(prevH).toBe(sigma);
    for (const H of [0.5, 2, 5, 10, 20, 30]) {
      const cur = applyHeightFalloff(sigma, hp1, hc1, H);
      expect(Number.isFinite(cur)).toBe(true);
      expect(cur).toBeGreaterThan(0);
      expect(cur).toBeLessThan(prevH);        // 分层权重越强，高机位下该像素雾越薄（单调）
      prevH = cur;
    }
  });

  it('R4 端点雾场【状态 / 端点 / 线性 / 单调】fogFieldSigmaAt 与 blendFogFields：H=0 均匀场恒 σ；H>0 固定端点 H 分层；权重线性混合逐像素线性、单调', () => {
    const sigma = 2e-5;
    // 单场：H=0 → 恒 σ（与像素位置无关）；H>0 → 与分层式同值（floor=33）
    for (const hp of [33, 100, 430, 900, 2575, 3000]) {
      expect(fogFieldSigmaAt({ sigma, heightM: 0, floorAltM: 33 }, hp, 2575)).toBe(sigma);
    }
    const H = 100, F = 33;
    for (const hp of [100, 430, 900]) {
      const lay = fogFieldSigmaAt({ sigma, heightM: H, floorAltM: F }, hp, 2575);
      expect(lay).toBeGreaterThan(0);
      expect(lay).toBeLessThan(sigma);
      expect(lay).toBeCloseTo(sigma * H * (Math.exp(-(2575 - F) / H) - Math.exp(-(hp - F) / H)) / (hp - 2575), 15);
    }
    // 高像素雾薄、低像素雾浓（分层场）
    expect(fogFieldSigmaAt({ sigma, heightM: H, floorAltM: F }, 100, 2575)).toBeGreaterThan(fogFieldSigmaAt({ sigma, heightM: H, floorAltM: F }, 900, 2575));
    // 非法输入安全退化
    expect(fogFieldSigmaAt({ sigma: 0, heightM: H, floorAltM: F }, 100, 2575)).toBe(0);
    expect(fogFieldSigmaAt({ sigma, heightM: Number.NaN, floorAltM: F }, 100, 2575)).toBe(sigma);
    // 权重线性混合：F0 均匀 σ0=1e-4（H0）、F1 分层 σ1=2e-5（H100,floor33）
    const f0 = { sigma: 1e-4, heightM: 0, floorAltM: 33 };
    const f1 = { sigma: 2e-5, heightM: 100, floorAltM: 33 };
    for (const hp of [33, 83, 300, 500, 900, 2575, 3000]) {
      const s0 = fogFieldSigmaAt(f0, hp, 2575), s1 = fogFieldSigmaAt(f1, hp, 2575);
      for (let i = 0; i <= 20; i++) {
        const tr = i / 20;
        const got = blendFogFields([{ ...f0, weight: 1 - tr }, { ...f1, weight: tr }], hp, 2575);
        expect(got).toBeCloseTo((1 - tr) * s0 + tr * s1, 15);    // 对 tr 严格线性
      }
      // 单调（s0 > s1 时随 tr 递减）；相邻步差恒定
      const seq: number[] = [];
      for (let i = 0; i <= 50; i++) seq.push(blendFogFields([{ ...f0, weight: 1 - i / 50 }, { ...f1, weight: i / 50 }], hp, 2575));
      const steps = seq.slice(1).map((v, i) => Math.abs(v - seq[i]));
      for (let i = 1; i < seq.length; i++) expect(seq[i]).toBeLessThanOrEqual(seq[i - 1] + 1e-18);
      const med = [...steps].sort((a, b) => a - b)[Math.floor(steps.length / 2)];
      if (med > 0) for (const d of steps) expect(d).toBeLessThanOrEqual(2 * med + 1e-24);
      // 三端点：权重不归一也按 Σw 归一；零权重 / 非法项忽略
      expect(blendFogFields([{ ...f0, weight: 2 }, { ...f1, weight: 2 }], hp, 2575)).toBeCloseTo(0.5 * s0 + 0.5 * s1, 15);
      expect(blendFogFields([{ ...f0, weight: 1 }, { ...f1, weight: 0 }, { sigma: 0.1, heightM: 0, floorAltM: 0, weight: Number.NaN }], hp, 2575)).toBe(s0);
      expect(blendFogFields([], hp, 2575)).toBe(0);
    }
    // 端点相等 → 混合恒定（无过冲）
    expect(blendFogFields([{ ...f1, weight: 0.3 }, { ...f1, weight: 0.7 }], 300, 2575)).toBeCloseTo(fogFieldSigmaAt(f1, 300, 2575), 15);
  });

  it('weatherFogSigma / Mist / TintFactor / HeightLayerM【不变量 / 单调 / 值域】', () => {
    expect(WEATHER_FOG_ART_FACTOR).toBeCloseTo(0.13, 12);
    expect(weatherFogSigma(0)).toBe(0);
    expect(weatherFogSigma(Number.NaN)).toBe(0);
    expect(weatherFogMist(2000)).toBe(0);
    expect(weatherFogMist(1600)).toBe(0);
    expect(weatherFogMist(500)).toBe(1);
    expect(weatherFogMist(300)).toBe(1);
    expect(weatherFogMist(1050)).toBeCloseTo(0.5, 12);
    // σ 随能见度严格递减（雾越浓 σ 越大）：从最浓的雾（V=10 m）到最晴（V=40000 m）遍历，σ 必须逐步变小
    let prev = Infinity;
    for (const v of [10, 100, 300, 600, 1000, 1600, 2000, 3000, 5000, 8000, 12000, 30000, 40000]) {
      const s = weatherFogSigma(v);
      expect(s).toBeGreaterThan(0);
      expect(s).toBeLessThan(prev);
      prev = s;
    }
    // 晴 σ 就是 art·3.912/40000；浓雾区（V=300）σ = MIST_START·3.912/300
    expect(weatherFogSigma(40000)).toBeCloseTo(0.13 * 3.912 / 40000, 15);
    // R2：MIST_START 0.83→0.10 → σ(300)=0.10·3.912/300=1.304e-3（配相对谷底高度层 H=100 与 maxOpacity 0.84）
    expect(weatherFogSigma(300)).toBeCloseTo(0.10 * 3.912 / 300, 15);
    expect(weatherFogSigma(300)).toBeGreaterThan(1.0e-3);
    expect(weatherFogSigma(300)).toBeLessThan(2.0e-3);
    expect(weatherFogSigma(12000)).toBeCloseTo(0.13 * Math.pow(0.3, WEATHER_FOG_VISIBILITY_EXP) * 3.912 / 12000, 15);
    // R1 复核后指数 0.43 → 0.60（σ ∝ V^−0.4）：雷暴 σ ≈ 4.21e-5（0.43 时 7.01e-5 会把远山带封顶成平色）
    expect(WEATHER_FOG_VISIBILITY_EXP).toBeCloseTo(0.60, 12);
    expect(weatherFogSigma(2000)).toBeCloseTo(0.13 * Math.pow(0.05, 0.60) * 3.912 / 2000, 15);
    expect(weatherFogSigma(2000)).toBeGreaterThan(4.0e-5);
    expect(weatherFogSigma(2000)).toBeLessThan(4.5e-5);
    expect(weatherFogSigma(12000)).toBeGreaterThan(2.0e-5);
    expect(weatherFogSigma(12000)).toBeLessThan(2.1e-5);
    // 艺术系数线性缩放
    expect(weatherFogSigma(5000, 0.26)).toBeCloseTo(2 * weatherFogSigma(5000, 0.13), 15);
    // 雾色亮度系数：非浓雾区 = amb；浓雾区（mist → 1）回到 0.30 + 0.70·amb（雾 / 暴雪亮灰白）；中间按 mist 平滑过渡
    expect(weatherFogTintFactor(0.6, 0)).toBeCloseTo(0.6, 12);
    expect(weatherFogTintFactor(0.4, 0)).toBeLessThan(weatherFogTintFactor(0.75, 0));
    expect(weatherFogTintFactor(0.85, 1)).toBeCloseTo(0.30 + 0.70 * 0.85, 12);
    expect(weatherFogTintFactor(0.8, 1)).toBeCloseTo(0.30 + 0.70 * 0.8, 12);
    const murkyHalf = 1 * (1 - 0.62 * 0.5),
      brightHalf = 0.30 + 0.70 * 1;
    expect(weatherFogTintFactor(1, 0.5)).toBeCloseTo((murkyHalf + brightHalf) / 2, 12);
    expect(weatherFogTintFactor(0.85, 0.999999)).toBeCloseTo(0.30 + 0.70 * 0.85, 5);
    expect(weatherFogTintFactor(0.85, 0.02)).toBeGreaterThan(0.85 * 0.98); // 接近非浓雾区仍是 amb·(1 − 0.62·mist)
    // 高度层：雾层只在浓雾区（H=100），雪层只看雪强（H=800），雷暴按闪电频率渐入（H=350）；取最大者
    expect(weatherFogHeightLayerM(0, 0)).toBe(0);
    expect(weatherFogHeightLayerM(0, 1)).toBe(100);
    expect(weatherFogHeightLayerM(0.6, 0)).toBe(800);
    expect(weatherFogHeightLayerM(1, 0)).toBe(800);
    expect(weatherFogHeightLayerM(0.4, 0)).toBeCloseTo(400, 9);
    expect(weatherFogHeightLayerM(0.2, 0)).toBe(0);
    expect(weatherFogHeightLayerM(0, 0, 12)).toBe(350);       // 雷暴
    expect(weatherFogHeightLayerM(0, 0, 0)).toBe(0);
    expect(weatherFogHeightLayerM(0, 0, 0.5)).toBe(0);       // 暴雨（heavyRain lightning 0.5）不启用
    expect(weatherFogHeightLayerM(0, 0, 2.25)).toBeGreaterThan(0);
    expect(weatherFogHeightLayerM(0, 0, 2.25)).toBeLessThan(350);
    expect(weatherFogHeightLayerM(0.6, 1, 12)).toBe(800);
  });
});

describe('FogEffect W1-R1：setExtinction / maxOpacity / skyVeil / 高度层 / 相机基（uniform 末尾追加）', () => {
  beforeAll(() => {
    const g = globalThis as unknown as Record<string, unknown>;
    g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
    g.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
    g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  });

  it('【不变量】uniform 布局：60 floats（末尾追加 fogFields[3] + W5-D1 的 4 个 vec4：scatter/sunCol/phase/flow）；新字段只在能见度模式写入；旧路径全 0', () => {
    expect(WEATHER_FX_UNIFORM_FLOATS).toBe(60);
    const { ctx, writes } = makeWeatherFxCtx();
    const fx = new FogEffect(ctx, { density: 0.14, skyTint: 0.35, tintColor: [0.44, 0.54, 0.7, 1] });
    fx.setScenePosView(null);
    fx.prepare();
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    const w0 = writes[0];
    expect(w0.length).toBe(60);
    for (let i = 16; i < 60; i++) expect(w0[i]).toBe(0);
    expect(w0[3]).toBe(0);
    expect(w0[14]).toBe(0);
    expect(w0[15]).toBe(0);
    fx.setExtinction(2.5e-5, 0.86);
    fx.setHeightScaleM(50, 33, 0.4);
    fx.setSkyVeil(0.6, 0.22);
    fx.updateCamera({
      position: { x: 0, y: 0, z: 1 },
      direction: { x: 0, y: 1, z: 0 },
      up: { x: 0, y: 0, z: 1 },
      frustum: { fov: Math.PI / 3, aspectRatio: 16 / 9 },
    });
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    const w = writes[1];
    expect(w[4]).toBeCloseTo(Math.fround(2.5e-5), 12);         // params.x = σ
    expect(w[7]).toBe(1);                                       // 能见度模式开关
    expect(w[3]).toBeCloseTo(Math.fround(0.86), 6);             // cameraPos.w = maxOpacity
    // 前向 (0,1,0)、up (0,0,1) → right = cross(f, u) = (1,0,0)；正交上向 = cross(r, f) = (0,0,1)
    expect([w[16], w[17], w[18], w[19]]).toEqual([1, 0, 0, Math.fround(50)]);
    expect([w[20], w[21], w[22], w[23]]).toEqual([0, 0, 1, Math.fround(0.22)]);
    expect([w[24], w[25], w[26]]).toEqual([0, 1, 0]);
    expect(w[27]).toBeCloseTo(Math.fround(33), 6);              // camFwd.w = 权重平均参考海拔（诊断）
    expect(w[14]).toBeCloseTo(Math.fround(0.4), 6);             // viewport.z = mist（诊断）
    expect(w[15]).toBeCloseTo(Math.fround(0.6 * (1 - 0.4)), 6); // viewport.w = skyAttenB = skyVeil·(1 − mist)
    // 单端点：setExtinction + setHeightScaleM → fogFields[0] = [σ, H, floor, 1]，其余槽位 0
    expect([w[32], w[33], w[34], w[35]]).toEqual([Math.fround(2.5e-5), Math.fround(50), Math.fround(33), 1]);
    for (let i = 36; i < 60; i++) expect(w[i]).toBe(0);
    const tanHalf = Math.tan(Math.PI / 6);
    expect(w[28]).toBeCloseTo(Math.fround(tanHalf), 6);         // tanHalfFovX
    expect(w[29]).toBeCloseTo(Math.fround(tanHalf / (16 / 9)), 6); // tanHalfFovY
    expect(w[30]).toBeCloseTo(Math.fround(WEATHER_FOG_SKY_E0_RAD), 6);
    expect(w[31]).toBeCloseTo(Math.fround(0.6), 6);             // skyVeil
    // 回到旧路径：追加槽位清零
    fx.setDensity(0.2);
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    expect(writes[2][7]).toBe(0);
    expect(writes[2][3]).toBe(0);
    expect(writes[2][14]).toBe(0);
    expect(writes[2][15]).toBe(0);
    for (let i = 16; i < 60; i++) expect(writes[2][i]).toBe(0);
  });

  it('【前置条件 / 互斥】setExtinction 非法 σ 抛 RangeError 不改状态；maxOpacity 钳 [0,1]；setVisibilityM 转调它并保留旧语义', () => {
    const { ctx } = makeWeatherFxCtx();
    const fx = new FogEffect(ctx, { density: 0.3 });
    expect(fx.extinction).toBeNull();
    expect(fx.maxOpacity).toBeNull();
    for (const bad of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => fx.setExtinction(bad, 0.5)).toThrow(RangeError);
    }
    expect(fx.extinction).toBeNull();
    expect(fx.density).toBe(0.3);
    fx.setExtinction(1e-4, 3);            // 越界钳到 1
    expect(fx.extinction).toBe(1e-4);
    expect(fx.maxOpacity).toBe(1);
    expect(fx.visibilityM).toBeNull();    // 直接给 σ → 能见度读数未知
    fx.setExtinction(1e-4, -2);
    expect(fx.maxOpacity).toBe(0);
    fx.setExtinction(1e-4, Number.NaN);
    expect(fx.maxOpacity).toBe(1);
    fx.setHeightScaleM(50, 33, 0.4); fx.setSkyVeil(0.6, 0.2);
    expect(fx.floorAltM).toBe(33); expect(fx.fogMist).toBeCloseTo(0.4, 12);
    // setVisibilityM 是旧入口：内部转调 setExtinction 并复位新附加项（不封顶、无高度层、天空旧平铺）
    fx.setVisibilityM(1000);
    expect(fx.visibilityM).toBe(1000);
    expect(fx.extinction).toBeCloseTo(0.35 * 3.912 / 1000, 15);
    expect(fx.maxOpacity).toBe(1);
    expect(fx.heightScaleM).toBe(0);
    expect(fx.floorAltM).toBe(0);
    expect(fx.fogMist).toBe(0);
    expect(fx.skyVeil).toBeNull();
    expect(fx.horizonLift).toBe(0);
    // 再 setExtinction → 以最后设置者为准（σ / 能见度读数切到新值）
    fx.setExtinction(3e-5, 0.9);
    expect(fx.extinction).toBe(3e-5);
    expect(fx.visibilityM).toBeNull();
    expect(fx.maxOpacity).toBe(0.9);
    // setDensity / setParams 回旧路径
    fx.setDensity(0.4);
    expect(fx.extinction).toBeNull();
    expect(fx.visibilityM).toBeNull();
    fx.setExtinction(1e-5, 0.8);
    fx.setParams({ skyTint: 0.2 });
    expect(fx.extinction).toBeNull();
    // setMaxOpacity / setHeightScaleM / setSkyVeil 钳制
    fx.setExtinction(1e-5, 0.8);
    fx.setMaxOpacity(5); expect(fx.maxOpacity).toBe(1);
    fx.setMaxOpacity(-1); expect(fx.maxOpacity).toBe(0);
    fx.setHeightScaleM(-50); expect(fx.heightScaleM).toBe(0); expect(fx.floorAltM).toBe(0); expect(fx.fogMist).toBe(0);
    fx.setHeightScaleM(Number.NaN); expect(fx.heightScaleM).toBe(0);
    fx.setHeightScaleM(800, 33, 3); expect(fx.heightScaleM).toBe(800); expect(fx.floorAltM).toBe(33); expect(fx.fogMist).toBe(1); // mist 钳 [0,1]
    fx.setHeightScaleM(800, Number.NaN, -2); expect(fx.floorAltM).toBe(0); expect(fx.fogMist).toBe(0);
    fx.setSkyVeil(3, -1); expect(fx.skyVeil).toBe(1); expect(fx.horizonLift).toBe(0);
    fx.setSkyVeil(0.5, 0.1); expect(fx.skyVeil).toBe(0.5); expect(fx.horizonLift).toBe(0.1);
    fx.setSkyVeil(null); expect(fx.skyVeil).toBeNull(); expect(fx.horizonLift).toBe(0);
  });

  it('【状态】缺相机基（只有 position 的测试桩）时迭代不抛错：基向量为 0、tanHalfFov 为 0、skyVeil 原样上传', () => {
    const { ctx, writes } = makeWeatherFxCtx();
    const fx = new FogEffect(ctx, { density: 0.1 });
    fx.setScenePosView(null);
    fx.prepare();
    fx.updateCamera({ position: { x: 0, y: 0, z: 1 } });
    fx.setExtinction(2e-5, 0.84);
    fx.setSkyVeil(0.55);
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    const w = writes[0];
    for (let i = 16; i < 28; i++) expect(w[i]).toBe(0);
    expect(w[28]).toBe(0); expect(w[29]).toBe(0);
    expect(w[31]).toBeCloseTo(Math.fround(0.55), 6);
    expect(Number.isFinite(w[30])).toBe(true);
    // 单端点默认场 [2e-5, 0, 0, 1]；skyAttenB 默认 = skyVeil·(1−mist)=0.55
    expect([w[32], w[33], w[34], w[35]]).toEqual([Math.fround(2e-5), 0, 0, 1]);
    expect(w[15]).toBeCloseTo(Math.fround(0.55), 6);
    for (let i = 36; i < 60; i++) expect(w[i]).toBe(0);
  });

  it('R4 setFogFields【状态 / 后置条件 / 不变量】多端点写入 fogFields[0..2]（未用槽清零）、getter 为权重平均、非法项忽略、空表回退单端点', () => {
    expect(WEATHER_FX_FOG_FIELDS).toBe(3);
    expect(WEATHER_FX_FOG_FIELD_OFFSET).toBe(32);
    const { ctx, writes } = makeWeatherFxCtx();
    const fx = new FogEffect(ctx, { density: 0.1 });
    fx.setScenePosView(null);
    fx.prepare();
    fx.setFogFields([
      { sigma: 1e-4, heightM: 0, floorAltM: 0, weight: 0.25 },
      { sigma: 2e-5, heightM: 100, floorAltM: 33, weight: 0.75 },
    ], 0.9, 0.5);
    expect(fx.extinction).toBeCloseTo(0.25 * 1e-4 + 0.75 * 2e-5, 15); // 权重平均读数
    expect(fx.heightScaleM).toBeCloseTo(75, 12);
    expect(fx.floorAltM).toBeCloseTo(24.75, 12);
    expect(fx.fogMist).toBeCloseTo(0.5, 12);
    expect(fx.maxOpacity).toBeCloseTo(0.9, 12);
    expect(fx.fogFields).toEqual([
      { sigma: 1e-4, heightM: 0, floorAltM: 0, weight: 0.25 },
      { sigma: 2e-5, heightM: 100, floorAltM: 33, weight: 0.75 },
    ]);
    fx.setSkyVeil(0.8, 0.1, 0.4);
    expect(fx.skyVeil).toBeCloseTo(0.8, 12);
    expect(fx.horizonLift).toBeCloseTo(0.1, 12);
    expect(fx.skyAttenB).toBeCloseTo(0.4, 12);
    fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
    const w = writes[0];
    expect(w[7]).toBe(1);
    expect(w[3]).toBeCloseTo(Math.fround(0.9), 6);
    expect([w[32], w[33], w[34], w[35]]).toEqual([Math.fround(1e-4), 0, 0, Math.fround(0.25)]);
    expect([w[36], w[37], w[38], w[39]]).toEqual([Math.fround(2e-5), Math.fround(100), Math.fround(33), Math.fround(0.75)]);
    for (let i = 40; i < 60; i++) expect(w[i]).toBe(0);
    expect(w[15]).toBeCloseTo(Math.fround(0.4), 6);   // 显式 skyAttenB
    // 三个端点 + 第四个被截断；非正权重 / 非有限项忽略；σ 非法按 0
    fx.setFogFields([
      { sigma: 1e-5, heightM: 0, floorAltM: 0, weight: 0.2 },
      { sigma: 2e-5, heightM: 50, floorAltM: 10, weight: 0.3 },
      { sigma: 3e-5, heightM: 100, floorAltM: 20, weight: 0.5 },
      { sigma: 9e-5, heightM: 800, floorAltM: 99, weight: 0.9 },
    ]);
    expect(fx.fogFields).toHaveLength(3);
    expect(fx.extinction).toBeCloseTo(0.2e-5 + 0.3 * 2e-5 + 0.5 * 3e-5, 15);
    fx.setFogFields([
      { sigma: 1e-5, heightM: 0, floorAltM: 0, weight: 0 },
      { sigma: Number.NaN, heightM: 50, floorAltM: 10, weight: 0.3 },
      { sigma: 2e-5, heightM: -5, floorAltM: Number.NaN, weight: 0.7 },
    ]);
    // σ 非有限按 0；heightM 50 合法保留；heightM −5 → 0；floorAltM 非有限 → 0
    expect(fx.fogFields).toEqual([{ sigma: 0, heightM: 50, floorAltM: 10, weight: 0.3 }, { sigma: 2e-5, heightM: 0, floorAltM: 0, weight: 0.7 }]);
    expect(fx.extinction).toBeCloseTo(0.7 * 2e-5, 15);
    // 空表 / 全零权重 → 回退单端点权重 1（不崩、不除零）；setDensity 回旧路径后 fogFields 为 null
    fx.setFogFields([], 0.5, 0.2);
    expect(fx.fogFields).toEqual([{ sigma: 1e-6, heightM: 0, floorAltM: 0, weight: 1 }]);
    expect(fx.extinction).toBeCloseTo(1e-6, 15);
    fx.setDensity(0.3);
    expect(fx.fogFields).toBeNull();
    expect(fx.skyAttenB).toBeNull();
    expect(() => fx.setFogFields(null as unknown as [])).toThrow(TypeError);
  });
});

/**
 * W2-R2：`FogEffect.setSkyVeilE0` —— 天空雾量仰角衰减的 e 折仰角 E0 按实例可配（全局常量不动）。
 * 六属性落点：状态 = 缺省读数与 uniform 槽位 `camFov.z`（w[30]）逐位等于 WEATHER_FOG_SKY_E0_RAD；
 * 转移 = setSkyVeilE0 后下一帧 execute 写入新值、setExtinction / setFogFields / setVisibilityM 复位回缺省、setParams / setDensity 不改；
 * 前置条件 = 非数 / 非有限 / ≤ 0 抛 RangeError 且不改状态；后置条件 = 只有 w[30] 一个槽位变化；
 * 不变量 = 与 WeatherMath.fogSkyVeil 同式（雷暴 skyVeil 0.80 的雾量表）、改回缺省后整份 uniform 逐位回到基线；
 * 活性 = setter 之后下一次 execute 即生效（不等 prepare / resize）。
 */
describe('FogEffect W2-R2：setSkyVeilE0（天空雾量仰角衰减 E0）', () => {
  beforeAll(() => {
    const g = globalThis as unknown as Record<string, unknown>;
    g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
    g.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
    g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  });
  const E0 = WEATHER_FOG_SKY_E0_RAD;
  const NEW_E0 = 0.075;
  const D2R = Math.PI / 180;
  const run = (fx: FogEffect) => fx.execute(makeWeatherFxEncoder(), {} as GPUTextureView, 0);
  /** 能见度模式 + 天空公式开启的雾（每次新 context，writes 从 0 开始）。 */
  const visFx = () => {
    const { ctx, writes } = makeWeatherFxCtx();
    const fx = new FogEffect(ctx, { density: 0.2 });
    fx.setScenePosView(null);
    fx.setExtinction(2.5e-5, 0.9);
    fx.setSkyVeil(0.8, 0.16);
    return { fx, writes };
  };

  it('【状态 / 不变量】缺省逐位不变：skyVeilE0 = WEATHER_FOG_SKY_E0_RAD（10°），camFov.z（w[30]）就是同一个 f32 常量', () => {
    const { fx, writes } = visFx();
    expect(E0).toBeCloseTo(10 * D2R, 15);
    expect(fx.skyVeilE0).toBe(E0);
    // 旧 density 路径也返回同一个缺省值（读数与模式无关）
    const raw = new FogEffect(makeWeatherFxCtx().ctx, { density: 0.1 });
    expect(raw.skyVeilE0).toBe(E0);
    run(fx);
    expect(writes[0].length).toBe(60);
    expect(writes[0][30]).toBe(Math.fround(E0));
  });

  it('【转移 / 后置条件 / 活性】setSkyVeilE0 生效：读数与下一帧 camFov.z 变为新值，其余 59 个槽位逐位不变；同值幂等；改回缺省整份 uniform 回基线', () => {
    const base = visFx();
    run(base.fx);
    const b = visFx();
    b.fx.setSkyVeilE0(NEW_E0);
    expect(b.fx.skyVeilE0).toBe(NEW_E0);
    run(b.fx);
    expect(b.writes[0][30]).toBe(Math.fround(NEW_E0));
    expect(b.writes[0][30]).not.toBe(base.writes[0][30]);
    for (let i = 0; i < 60; i++) if (i !== 30) expect(b.writes[0][i], `槽位 ${i}`).toBe(base.writes[0][i]);
    // 其它读数不受影响（不切换模式、不动 skyVeil / lift / skyAttenB）
    expect(b.fx.skyVeil).toBe(0.8);
    expect(b.fx.horizonLift).toBe(0.16);
    expect(b.fx.skyAttenB).toBe(0.8);
    expect(b.fx.extinction).toBeCloseTo(2.5e-5, 15);
    // 同值再设：uniform 不变
    b.fx.setSkyVeilE0(NEW_E0);
    run(b.fx);
    expect(b.writes[1][30]).toBe(Math.fround(NEW_E0));
    // 改回缺省 → 60 个槽位与基线逐位相同
    b.fx.setSkyVeilE0(E0);
    run(b.fx);
    for (let i = 0; i < 60; i++) expect(b.writes[2][i], `回基线 槽位 ${i}`).toBe(base.writes[0][i]);
  });

  it('【前置条件】非法值（0 / 负 / NaN / ±Infinity / 非数）抛 RangeError 且不改状态', () => {
    const { fx, writes } = visFx();
    fx.setSkyVeilE0(NEW_E0);
    const bads = [0, -0, -0.1, -1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY,
      undefined, null, '0.1', true, {}, [], Number('x')] as unknown as number[];
    for (const bad of bads) {
      expect(() => fx.setSkyVeilE0(bad), `非法值 ${String(bad)}`).toThrow(RangeError);
      expect(fx.skyVeilE0, `非法值 ${String(bad)} 后读数不变`).toBe(NEW_E0);
    }
    run(fx);
    expect(writes[0][30]).toBe(Math.fround(NEW_E0));
    // 任意有限正数都合法（含很小的 E0）
    fx.setSkyVeilE0(1e-4);
    expect(fx.skyVeilE0).toBe(1e-4);
  });

  it('【转移 / reset 语义】setExtinction / setFogFields / setVisibilityM（天空公式复位）把 E0 一并回缺省；其余 setter 与 setParams / setDensity 不改 E0', () => {
    const { fx } = visFx();
    fx.setSkyVeilE0(NEW_E0);
    // 不复位 E0 的入口
    fx.setHeightScaleM(50, 33, 0.4);
    fx.setMaxOpacity(0.5);
    fx.setSkyVeil(0.6, 0.1);
    fx.setColor([0.1, 0.2, 0.3]);
    fx.setSkyTint(0.3);
    fx.updateCamera({ position: { x: 0, y: 0, z: 1 } });
    expect(fx.skyVeilE0).toBe(NEW_E0);
    fx.setVisibilityM(5000);                        // 内部转调 setExtinction → 复位天空公式（含 E0）
    expect(fx.skyVeilE0).toBe(E0);
    fx.setSkyVeilE0(NEW_E0);
    fx.setExtinction(3e-5, 1);
    expect(fx.skyVeilE0).toBe(E0);
    fx.setSkyVeilE0(NEW_E0);
    fx.setFogFields([{ sigma: 3e-5, heightM: 0, floorAltM: 0, weight: 1 }], 1, 0);
    expect(fx.skyVeilE0).toBe(E0);
    // setParams / setDensity：切回旧路径但保留 E0（它是实例配置，回能见度模式时才由 setExtinction 复位）
    fx.setSkyVeilE0(NEW_E0);
    fx.setDensity(0.3);
    expect(fx.skyVeilE0).toBe(NEW_E0);
    fx.setParams({ skyTint: 0.5 });
    expect(fx.skyVeilE0).toBe(NEW_E0);
    // destroy 语义与其它 setter 一致：销毁后 execute 不再写 uniform；读数是纯 CPU 字段仍可读
    const d = visFx();
    d.fx.setSkyVeilE0(NEW_E0);
    d.fx.destroy();
    d.fx.destroy(); // 幂等
    expect(d.fx.skyVeilE0).toBe(NEW_E0);
    run(d.fx);
    expect(d.writes).toHaveLength(0);
  });

  it('【不变量】雷暴 skyVeil 0.80 的天空雾量表（mist = 0）：E0 = 0.075 rad ≈ 4.3°；与着色器同式；3° 以上比缺省 E0 明显更薄', () => {
    const degs = [0, 1, 2, 3, 5, 8];
    const want = [0.8, 0.675, 0.577, 0.499, 0.387, 0.293];
    const oldWant = [0.8, 0.743, 0.691, 0.644, 0.564, 0.47];
    expect(NEW_E0 / D2R).toBeCloseTo(4.3, 0);
    for (let i = 0; i < degs.length; i++) {
      const v = fogSkyVeil(degs[i] * D2R, 0.8, NEW_E0);
      expect(v, `${degs[i]}°`).toBeCloseTo(want[i], 2);
      // 着色器同式：veil = skyVeil − skyAttenB·0.75·(1 − e^{−elev/E0})，mist = 0 → skyAttenB = skyVeil
      expect(v).toBeCloseTo(0.8 - 0.8 * 0.75 * (1 - Math.exp(-(degs[i] * D2R) / NEW_E0)), 12);
      expect(fogSkyVeil(degs[i] * D2R, 0.8, E0), `缺省 ${degs[i]}°`).toBeCloseTo(oldWant[i], 2);
    }
    // 单调递减；地平线 = skyVeil；渐近 0.25·skyVeil；0–2° 仍 ≥ 0.57（地平线带保住），3° 起 ≤ 0.5、5° 起 < 0.4
    let prev = 2;
    for (let deg = 0; deg <= 90; deg += 0.5) {
      const v = fogSkyVeil(deg * D2R, 0.8, NEW_E0);
      expect(v).toBeLessThanOrEqual(prev + 1e-12);
      prev = v;
    }
    expect(fogSkyVeil(0, 0.8, NEW_E0)).toBeCloseTo(0.8, 12);
    expect(fogSkyVeil(90 * D2R, 0.8, NEW_E0)).toBeGreaterThan(0.2);
    expect(fogSkyVeil(90 * D2R, 0.8, NEW_E0)).toBeLessThan(0.2005);
    for (const deg of [3, 5, 8, 15, 30]) expect(fogSkyVeil(deg * D2R, 0.8, NEW_E0)).toBeLessThan(fogSkyVeil(deg * D2R, 0.8, E0));
    // 浓雾区 mist = 1：没有仰角衰减，E0 不影响
    for (const deg of [0, 3, 8, 30]) expect(fogSkyVeil(deg * D2R, 0.9, NEW_E0, 1)).toBeCloseTo(0.9, 12);
    // 中雨 0.60 / 阴 0.55 同一条曲线按 skyVeil 缩放
    expect(fogSkyVeil(5 * D2R, 0.6, NEW_E0)).toBeCloseTo(0.291, 2);
    expect(fogSkyVeil(5 * D2R, 0.55, NEW_E0)).toBeCloseTo(0.266, 2);
  });
});

// ── W4（波 C）：降水粒子升级 —— 世界锚定 / 连续密度 / 受光色 / 前向散射 / 软粒子 ─────────────────────
// 六属性落点：
//  - 状态：setLighting / setSoftParticles 写入后下一帧 uniform 生效；锚定模式 drift = wmod(相位 − cam, S)（W4-R2：相位按 dt 积分，见文件末尾 R2 describe）；
//  - 转移：相机平移 3 m 东 + 5 m 北，非回绕粒子的世界位置不变（≤ 1 mm）；密度权重随 intensity 连续（无跳数）；
//  - 前置条件：setLighting 非法输入抛 TypeError / RangeError 且不改状态；setSoftParticles 显式 opt-in（缺省关），有 error-scope 的
//    设备上先异步校验，校验不过（管线被拒 / 深度视图不可采样）自动退回硬件深度测试、不抛错；setSoftParticles 在 destroy 后 no-op；
//  - 后置条件：旧路径（不传 anchored / 不调 setLighting / 不开软粒子）前 64 floats 与 W2 公式逐位相同、新槽全 0、
//    旧 BGL（单 binding）/ 旧模块（=== WEATHER_SHADER）不变；软粒子绑定组按深度视图身份重建；
//  - 不变量：uniform 384 B = 96 floats；新槽只在末尾 64..95；前向散射 pow(·, 8)；旧 WGSL 表达式逐字保留；
//  - 活性：期望保留数 = maxCount·intensity（哈希期望在 ±2% 内）；切换 SoftParticles 幂等。

const W4_R = Camera.EARTH_SCALE;
const W4_POS: [number, number, number] = [0.6, 0.5, 0.62];
const W4_DIR: [number, number, number] = [-0.5, 0.3, -0.2];

function makeW4Camera(pos: readonly [number, number, number], dir: readonly [number, number, number] = W4_DIR): Camera {
  const cam = new Camera();
  cam.position = new Cartesian3(pos[0], pos[1], pos[2]);
  cam.direction = new Cartesian3(dir[0], dir[1], dir[2]);
  cam.up = new Cartesian3(0, 0, 1);
  return cam;
}

interface W4Write { label: string; f32: Float32Array }
interface W4PassInfo { pipeline: string; bindGroup: string; depthReadOnly?: boolean; depthKeys?: string[] }
interface W4Harness {
  ctx: Context;
  writes: W4Write[];
  buffers: { label: string; size: number }[];
  bgls: { label: string; entries: GPUBindGroupLayoutEntry[] }[];
  bgs: { label: string; entries: GPUBindGroupEntry[] }[];
  modules: { label?: string; code: string }[];
  pipelines: GPURenderPipelineDescriptor[];
  draws: { count: number; instances: number }[];
  /** 与 draws 一一对应：该次 draw 绑定的管线 / 绑定组标签 + 所在 pass 的深度附件标志。 */
  passes: W4PassInfo[];
  /** errorScopes 桩：每次 popErrorScope 产生一个待决 resolve（测试手动给 null = 通过 / GPUError = 失败）。 */
  scopes: Array<(e: GPUError | null) => void>;
}

function makeW4Harness(opts: { errorScopes?: boolean } = {}): W4Harness {
  const h: W4Harness = { ctx: null as unknown as Context, writes: [], buffers: [], bgls: [], bgs: [], modules: [], pipelines: [], draws: [], passes: [], scopes: [] };
  const device: Record<string, unknown> = {
    createBuffer: (d: GPUBufferDescriptor) => { h.buffers.push({ label: d.label ?? '', size: d.size }); return { label: d.label, destroy: () => undefined }; },
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => { const r = { label: d.label ?? '', entries: [...(d.entries ?? [])] }; h.bgls.push(r); return r; },
    createPipelineLayout: () => ({}),
    createBindGroup: (d: GPUBindGroupDescriptor) => { const r = { label: d.label ?? '', entries: [...(d.entries ?? [])] }; h.bgs.push(r); return r; },
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => { h.pipelines.push(d); return { label: d.label }; },
    createSampler: () => ({}),
  };
  if (opts.errorScopes) {
    device.pushErrorScope = () => undefined;
    device.popErrorScope = () => new Promise<GPUError | null>((resolve) => { h.scopes.push(resolve); });
  }
  h.ctx = {
    device, initialized: true, preferredFormat: 'bgra8unorm', drawingBufferWidth: 1280, drawingBufferHeight: 720,
    writeBuffer: (b: { label?: string }, _o: number, data: Float32Array) => { h.writes.push({ label: b?.label ?? '', f32: new Float32Array(data) }); },
    createShaderModule: (code: string, label?: string) => { h.modules.push({ label, code }); return {}; },
  } as unknown as Context;
  return h;
}

/**
 * 最近一次 beginRenderPass 的深度附件形状（真机回归守卫）：只读深度附件（depthReadOnly: true）时 WebGPU 规定
 * `depthLoadOp / depthStoreOp` 必须保持 undefined —— 实测多写 `depthLoadOp: 'load'` 会让 144 页每次 beginRenderPass
 * 校验失败、整帧 command buffer 作废。这里记录 depthStencilAttachment 的键集合，断言恰为 `['view', 'depthReadOnly']`。
 */
let w4LastDepth: { depthReadOnly?: boolean; depthKeys?: string[] } = {};
/** 跑一帧 Weather.execute（记录 uniform 写入、draw 参数、所用管线 / 绑定组 / pass 深度附件标志），返回该实例本次的 Params 快照。 */
function w4Run(h: W4Harness, w: Weather, cam: Camera, time: number, depthView: unknown = { label: 'depth' }): Float32Array {
  w.setCamera(cam);
  w.setDepthView(depthView as GPUTextureView);
  let pipe = ''; let bg = '';
  const pass = {
    setPipeline: (p: { label?: string }) => { pipe = p?.label ?? ''; },
    setVertexBuffer: () => undefined,
    setBindGroup: (_i: number, b: { label?: string }) => { bg = b?.label ?? ''; },
    draw: (count: number, instances: number) => { h.draws.push({ count, instances }); },
    end: () => undefined,
  };
  const encoder = {
    beginRenderPass: (d: GPURenderPassDescriptor) => {
      const ds = d.depthStencilAttachment;
      w4LastDepth = { depthReadOnly: ds?.depthReadOnly, depthKeys: ds ? Object.keys(ds).sort() : [] };
      return pass;
    },
  };
  w.execute(encoder as unknown as GPUCommandEncoder, { label: 'target' } as unknown as GPUTextureView, time);
  const n = h.draws.length;
  if (n > 0 && h.passes.length < n) h.passes.push({ pipeline: pipe, bindGroup: bg, ...w4LastDepth });
  const u = h.writes.filter((x) => x.label === `${w.label}.Params`).at(-1)?.f32;
  if (!u) throw new Error('no Params write');
  return u;
}

/** W2 版 Weather.execute 的 uniform 公式（旧路径参考实现，逐字照旧代码；用于逐位对新代码前 64 floats）。 */
function w4LegacyRef(
  o: { type: 'rain' | 'snow'; enhanced: boolean; sizeScale: number; windMs: number; areaM: readonly [number, number, number]; vw: number; vh: number },
  cam: Camera, time: number,
): Float32Array {
  const u = new Float32Array(64);
  const viewProj = cam.viewProjectionMatrix.values;
  u.set(viewProj, 0);
  const m2u = 1.0 / Camera.EARTH_SCALE;
  const px = cam.position.x, py = cam.position.y, pz = cam.position.z;
  let fx = cam.direction.x, fy = cam.direction.y, fz = cam.direction.z;
  let fm = Math.hypot(fx, fy, fz);
  if (fm < 1e-12) { fx = 0; fy = 0; fz = -1; fm = 1; }
  fx /= fm; fy /= fm; fz /= fm;
  let rx = fy * cam.up.z - fz * cam.up.y;
  let ry = fz * cam.up.x - fx * cam.up.z;
  let rz = fx * cam.up.y - fy * cam.up.x;
  let rm = Math.hypot(rx, ry, rz);
  if (rm < 1e-12) { rx = 1; ry = 0; rz = 0; rm = 1; }
  rx /= rm; ry /= rm; rz /= rm;
  const ux = ry * fz - rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy - ry * fx;
  const bw = o.areaM[0] * m2u, bh = o.areaM[1] * m2u, bd = o.areaM[2] * m2u;
  const halfDepth = bd * 0.5;
  const isRain = o.type === 'rain';
  const fallSpeed = (isRain ? 9.0 : 1.5) * m2u;
  const windSpeed = o.windMs * m2u;
  const streakLen = 9.0 * 0.06 * o.sizeScale * m2u;
  const thickScale = isRain && o.enhanced ? Math.min(o.sizeScale, 3.0) : o.sizeScale;
  const elementSize = (isRain ? 0.06 : 0.1) * thickScale * m2u;
  const swayAmp = isRain ? 0.0 : 3.0 * o.sizeScale * m2u;
  const alpha = isRain ? (o.enhanced ? 0.34 : 0.35) : (o.enhanced ? 0.9 : 0.8);
  u[16] = px; u[17] = py; u[18] = pz; u[19] = 0;
  u[20] = rx; u[21] = ry; u[22] = rz; u[23] = 0;
  u[24] = ux; u[25] = uy; u[26] = uz; u[27] = 0;
  u[28] = fx; u[29] = fy; u[30] = fz; u[31] = 0;
  u[32] = px + fx * halfDepth; u[33] = py + fy * halfDepth; u[34] = pz + fz * halfDepth; u[35] = 0;
  u[36] = bw; u[37] = bh; u[38] = bd; u[39] = time;
  u[40] = fallSpeed; u[41] = swayAmp; u[42] = isRain ? streakLen : 0; u[43] = windSpeed;
  u[44] = elementSize; u[45] = alpha;
  u[46] = 0; u[47] = 0;
  const tint = isRain ? [0.62, 0.72, 0.88] : [0.95, 0.97, 1.0];
  u[48] = tint[0]!; u[49] = tint[1]!; u[50] = tint[2]!; u[51] = 0;
  u[60] = o.enhanced && isRain ? o.vw : 0; u[61] = o.enhanced && isRain ? o.vh : 0; u[62] = 0; u[63] = o.enhanced && isRain ? 1 : 0;
  return u;
}

const wmodJs = (x: number, y: number): number => x - y * Math.floor(x / y);

describe('W4 降水粒子 · Weather（世界锚定 / 连续密度 / 受光 / 前向散射 / 软粒子）', () => {
  beforeAll(() => {
    const g = globalThis as Record<string, unknown>;
    g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
    g.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
    g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  });

  it('【前置条件·不变量】旧路径零回归：uniform 384 B / 96 floats；不调新 API 时前 46 floats 与 W2 公式逐位相同、新槽 64..95 全 0、旧 BGL / 旧模块不变', () => {
    expect(WEATHER_PARAMS_FLOATS).toBe(96);
    for (const type of ['rain', 'snow'] as const) {
      for (const enhanced of [false, true]) {
        const h = makeW4Harness();
        const w = new Weather(h.ctx, { type, intensity: 0.7, sizeScale: 5, maxCount: enhanced ? 4000 : undefined });
        const cam = makeW4Camera(W4_POS);
        const u = w4Run(h, w, cam, 12.5);
        expect(u.length).toBe(96);
        expect(h.buffers.find((b) => b.label === `Weather(${type}).Params`)!.size).toBe(384);
        const ref = w4LegacyRef({ type, enhanced, sizeScale: 5, windMs: type === 'rain' ? 2 : 0.8, areaM: [800, 600, 800], vw: 1280, vh: 720 }, cam, 12.5);
        // 前 16 floats = viewProj，16..45 = 旧相机 / 盒 / 运动 / 样式，46..63 = W1/W2 追加槽（默认值）—— 全部逐位一致
        for (let i = 0; i < 16; i++) expect(u[i], `viewProj[${i}]`).toBe(ref[i]!);
        for (let i = 16; i < 46; i++) expect(u[i], `slot ${i} ${type}/${enhanced}`).toBe(ref[i]!);
        // 默认 wind 槽（世界风未设 → 全 0）、look（1, 0, 0, 0）、view（增强雨 = 视口+1，其余 0）
        expect(Array.from(u.subarray(52, 56))).toEqual([0, 0, 0, 0]);
        expect(Array.from(u.subarray(56, 60))).toEqual([1, 0, 0, 0]);
        expect(Array.from(u.subarray(60, 64))).toEqual(enhanced && type === 'rain' ? [1280, 720, 0, 1] : [0, 0, 0, 0]);
        // W4 新槽 64..95：不调新 API 时每帧显式写 0（旧路径逐位不变）
        expect(Array.from(u.subarray(64)).every((v) => v === 0), `${type}/${enhanced} new slots`).toBe(true);
        // 旧路径实例数仍 = round(maxCount·intensity)
        const n = enhanced ? 4000 : (type === 'rain' ? 20000 : 8000);
        expect(h.draws.at(-1)).toEqual({ count: 4, instances: Math.round(n * 0.7) });
        // 旧路径：单条目 BGL、旧模块（无软粒子变体 / 无深度纹理绑定）
        expect(h.bgls).toHaveLength(1);
        expect(h.bgls[0]!.label).toBe(`Weather(${type}).BGL`);
        expect(h.bgls[0]!.entries).toHaveLength(1);
        expect(h.modules).toHaveLength(1);
        expect(h.modules[0]!.code).toBe(WEATHER_SHADER);
        expect(h.modules[0]!.code).not.toContain('var sceneDepth');
      }
    }
  });

  it('【状态·转移·后置条件】anchored：相机平移 3 m 东 + 5 m 北后非回绕粒子世界位置不变（≤ 2 mm）；投影列 = col3(P)；绘制数 ceil(N·(I+带宽))；旧非锚定路径仍「贴相机」', () => {
    const enu = enuBasisFromNormalizedEcef(W4_POS[0], W4_POS[1], W4_POS[2]);
    const posB: [number, number, number] = [
      W4_POS[0] + (enu.east[0] * 3 + enu.north[0] * 5) / W4_R,
      W4_POS[1] + (enu.east[1] * 3 + enu.north[1] * 5) / W4_R,
      W4_POS[2] + (enu.east[2] * 3 + enu.north[2] * 5) / W4_R,
    ];
    const camA = makeW4Camera(W4_POS), camB = makeW4Camera(posB);
    const h = makeW4Harness();
    const w = new Weather(h.ctx, { type: 'rain', intensity: 0.7, sizeScale: 16, maxCount: 8000, anchored: true });
    expect(w.anchored).toBe(true);
    w.setWind({ dirDeg: 90, speedMs: 4 });
    const uA = w4Run(h, w, camA, 30);
    const seeds = h.writes.find((x) => x.label === 'Weather(rain).Seeds')!.f32;
    const uB = w4Run(h, w, camB, 30);
    // 连续密度：绘制 ceil(8000·min(1, 0.7 + 0.04)) = 5920 个实例（其余名次由顶点软阈值裁掉）；wind.w = 绘制比例
    expect(h.draws[0]).toEqual({ count: 4, instances: Math.ceil(8000 * Math.min(1, 0.7 + WEATHER_DENSITY_SOFT_BAND)) });
    expect(uA[55]).toBeCloseTo(0.74, 6);
    expect(uA[75]).toBe(1);                                  // sunDir.w = 世界锚定 + 连续密度开关
    expect(uA[79]).toBeCloseTo(0.7, 6);                      // drift.w = intensity
    expect(uA[51]).toBe(1);                                  // tint.w = 1（速度走 wind.xyz 分支）
    // 相机相对投影：第 4 列 = 投影矩阵自己的 col3(P) = (0, 0, B, 0)，前 12 个线性元不变
    const pm = camA.projectionMatrix.values;
    const vp = camA.viewProjectionMatrix.values;
    for (let i = 0; i < 12; i++) expect(uA[i]).toBe(vp[i]!);
    expect(Array.from(uA.subarray(12, 16))).toEqual([0, 0, Math.fround(pm[14]!), 0]);
    // 投影等价：viewProj_rel·[rel,1] 与绝对 viewProj·[C+rel,1] 的 NDC 一致（差值只来自绝对路径 f32 大数相消，实测 ≈ 2.5e-3；
    // 公式写错会是 O(1) 量级的偏差）
    const rel = [120 / W4_R, -35 / W4_R, 260 / W4_R];
    const mul = (m: ArrayLike<number>, v: number[]): number[] => [0, 1, 2, 3].map((r) => m[r]! * v[0]! + m[4 + r]! * v[1]! + m[8 + r]! * v[2]! + m[12 + r]! * v[3]!);
    const cAbs = mul(vp, [W4_POS[0] + rel[0]!, W4_POS[1] + rel[1]!, W4_POS[2] + rel[2]!, 1]);
    const cRel = mul(uA, [rel[0]!, rel[1]!, rel[2]!, 1]);
    for (let c = 0; c < 3; c++) expect(Math.abs(cRel[c]! / cRel[3]! - cAbs[c]! / cAbs[3]!), `ndc[${c}]`).toBeLessThan(0.02);
    // 三根锚定盒轴单位正交
    const axes = [0, 1, 2].map((k) => [uA[80 + k * 4]!, uA[81 + k * 4]!, uA[82 + k * 4]!] as [number, number, number]);
    for (const ax of axes) expect(Math.hypot(ax[0], ax[1], ax[2])).toBeCloseTo(1, 5);
    for (let a = 0; a < 3; a++) for (let b = a + 1; b < 3; b++) {
      expect(axes[a]![0] * axes[b]![0] + axes[a]![1] * axes[b]![1] + axes[a]![2] * axes[b]![2], `axis ${a}·${b}`).toBeCloseTo(0, 5);
    }
    // 相机在锚定盒轴上的位移 ΔC_k（米）
    const dCam = [posB[0] - W4_POS[0], posB[1] - W4_POS[1], posB[2] - W4_POS[2]];
    const dC = [0, 1, 2].map((k) => (dCam[0]! * axes[k]![0] + dCam[1]! * axes[k]![1] + dCam[2]! * axes[k]![2]) * W4_R);
    const offsets = (u: Float32Array): number[][] => {
      const out: number[][] = [];
      for (let i = 0; i < 64; i++) {
        const o: number[] = [];
        for (let k = 0; k < 3; k++) {
          const S = [800, 600, 800][k]! / W4_R;
          o.push(wmodJs(seeds[i * 4 + k]! * S + u[76 + k]!, S) - S * 0.5 + u[83 + k * 4]!);
        }
        out.push(o);
      }
      return out;
    };
    const oA = offsets(uA), oB = offsets(uB);
    let still = 0, maxWorldDrift = 0;
    for (let i = 0; i < 64; i++) {
      let nAllZero = true;
      for (let k = 0; k < 3; k++) {
        // 世界固定：oB − oA = −ΔC + n·S（n = 0 留在原位；n = ±1 从盒一边回绕到另一边 —— 盒仍跟相机）
        const dk = (oB[i]![k]! - oA[i]![k]!) * W4_R + dC[k]!;
        const S = [800, 600, 800][k]!;
        const near0 = Math.abs(dk) < 1e-3;
        if (!near0) {
          nAllZero = false;
          expect(Math.abs(Math.abs(dk) - S), `seed ${i} axis ${k} wrap residual`).toBeLessThan(1e-3);
        }
      }
      if (nAllZero) {
        still++;
        // 世界位置 W = C + Σ axis_k·off_k：两帧之差 = Σ axis_k·(oB − oA)·R + ΔC = 0
        const diff = [0, 1, 2].map((c) => dCam[c]! * W4_R + [0, 1, 2].reduce((s, k) => s + axes[k]![c]! * (oB[i]![k]! - oA[i]![k]!) * W4_R, 0));
        maxWorldDrift = Math.max(maxWorldDrift, Math.hypot(diff[0]!, diff[1]!, diff[2]!));
      }
    }
    expect(still).toBeGreaterThanOrEqual(40);                         // 多数粒子留在世界原位（少数回绕到盒对边）
    expect(maxWorldDrift).toBeLessThan(2e-3);                        // ≤ 2 mm（实测 ≈ 0.3 mm；余量 = drift / 盒中心偏移的 f32 舍入）
    // 对照：非锚定旧路径两帧的盒中心相对相机 = 前向·depth/2，不随相机位置变化（粒子「贴」在相机上）
    const hL = makeW4Harness();
    const wl = new Weather(hL.ctx, { type: 'rain', intensity: 0.7, sizeScale: 16, maxCount: 8000 });
    const l1 = w4Run(hL, wl, camA, 30), l2 = w4Run(hL, wl, camB, 30);
    const relBox = (u: Float32Array): number[] => [u[32]! - u[16]!, u[33]! - u[17]!, u[34]! - u[18]!];
    for (let c = 0; c < 3; c++) expect(Math.abs(relBox(l1)[c]! - relBox(l2)[c]!)).toBeLessThan(2e-7); // 仅 f32 boxOrigin 的 1 ULP ≈ 0.4 m
    expect(l1[75]).toBe(0);
    expect(Array.from(l1.subarray(64)).every((v) => v === 0)).toBe(true);
  });

  it('【活性·不变量】连续密度：软阈值期望保留数 = maxCount·intensity（±2%）、单实例权重随强度增量连续（≤ 增量/带宽 + 1e-9）', () => {
    // 与 WGSL densityKeep 同式（rainHash + rank = h·drawFrac + keep = clamp((I + 带宽/2 − rank)/带宽)）
    const hash = (v: number): number => { let x = v * 0.1031; x -= Math.floor(x); x *= x + 33.33; x *= x + x; return x - Math.floor(x); };
    const band = WEATHER_DENSITY_SOFT_BAND;
    expect(band).toBe(0.04);
    for (const I of [0.05, 0.3, 0.6, 0.85, 1.0]) {
      const drawFrac = Math.min(1, I + band);
      const count = Math.ceil(8000 * drawFrac);
      let sum = 0;
      const samples = 20000;
      for (let i = 0; i < samples; i++) {
        const h = hash(i * 0.6180339887 + 0.13);
        sum += Math.min(1, Math.max(0, (I + band * 0.5 - h * drawFrac) / band));
      }
      const expected = (sum / samples) * count;
      expect(Math.abs(expected - 8000 * I) / (8000 * I), `I=${I}`).toBeLessThan(0.02);
      // 强度 +0.001：任一实例的权重变化 ≤ 0.001 / band（无开关式跳变）
      let maxJump = 0;
      for (let i = 0; i < 2000; i++) {
        const h = hash(i * 0.37 + 1.1);
        const k1 = Math.min(1, Math.max(0, (I + band * 0.5 - h * Math.min(1, I + band)) / band));
        const k2 = Math.min(1, Math.max(0, (I + 0.001 + band * 0.5 - h * Math.min(1, I + 0.001 + band)) / band));
        maxJump = Math.max(maxJump, Math.abs(k2 - k1));
      }
      expect(maxJump, `continuity I=${I}`).toBeLessThanOrEqual(0.001 / band + 0.001);
    }
  });

  it('【状态·前置条件·后置条件】setLighting：lit = sunColor·sunScale·kSun、sky = ambient + fog·fogAmount、scatter 增益、sunDir 归一化；非法输入抛错不改状态；钳制；null 回旧 tint 路径', () => {
    const h = makeW4Harness();
    const w = new Weather(h.ctx, { type: 'rain', intensity: 0.6, sizeScale: 16, maxCount: 8000 });
    const cam = makeW4Camera(W4_POS);
    expect(w.lit).toBe(false);
    let u = w4Run(h, w, cam, 5);
    expect([u[67], u[71], u[75]]).toEqual([0, 0, 0]);            // 未受光：lit.w / sky.w / sunDir.w = 0
    const light: WeatherLighting = {
      sunColor: [1, 0.97, 0.9], sunScale: 0.5, ambient: [0.3, 0.35, 0.42], fog: [0.4, 0.42, 0.5], fogAmount: 0.25, sunDir: [0, 0, 2],
    };
    w.setLighting(light);
    expect(w.lit).toBe(true);
    u = w4Run(h, w, cam, 5);
    // lit.rgb = sunColor·sunScale·kSun（雨 kSun = 0.35）；lit.w = 1
    for (let c = 0; c < 3; c++) expect(u[64 + c]).toBeCloseTo(Math.fround(light.sunColor[c]! * 0.5 * 0.35), 5);
    expect(u[67]).toBe(1);
    // sky.rgb = ambient + fog·fogAmount；sky.w = 前向散射增益（雨 3.0）
    for (let c = 0; c < 3; c++) expect(u[68 + c]).toBeCloseTo(Math.fround(light.ambient[c]! + light.fog[c]! * 0.25), 5);
    expect(u[71]).toBe(3);
    // sunDir 归一化（0, 0, 1）；未锚定：sunDir.w = 0、drift / anchor / proj 槽全 0
    expect(Array.from(u.subarray(72, 75))).toEqual([0, 0, 1]);
    expect(u[75]).toBe(0);
    expect(Array.from(u.subarray(76, 96)).every((v) => v === 0)).toBe(true);
    // 非法输入：抛错且不改状态（仍是上面那组值）
    const bad: Array<[WeatherLighting, 'TypeError' | 'RangeError']> = [
      [{ sunColor: [Number.NaN, 0, 0], ambient: [0, 0, 0], fog: [0, 0, 0] }, 'RangeError'],
      [{ sunColor: [0, 0, 0], ambient: [0, 0, Number.POSITIVE_INFINITY], fog: [0, 0, 0] }, 'RangeError'],
      [{ sunColor: [0, 0, 0], ambient: [0, 0, 0], fog: [0, 0, 0], sunScale: Number.NaN }, 'RangeError'],
      [{ sunColor: [0, 0, 0], ambient: [0, 0, 0], fog: [0, 0, 0], fogAmount: Number.POSITIVE_INFINITY }, 'RangeError'],
      [{ sunColor: [0, 0, 0], ambient: [0, 0, 0], fog: [0, 0, 0], sunDir: [0, 0, 0] }, 'RangeError'],
      [{ sunColor: [0, 0, 0], ambient: [0, 0, 0], fog: [0, 0, 0], sunDir: [1, Number.NaN, 0] }, 'RangeError'],
      [{ sunColor: [0, 0, 0], ambient: [0, 0, 0] } as unknown as WeatherLighting, 'RangeError'],
      [42 as unknown as WeatherLighting, 'TypeError'],
    ];
    for (const [input, kind] of bad) {
      expect(() => w.setLighting(input), kind).toThrow(kind === 'TypeError' ? TypeError : RangeError);
    }
    u = w4Run(h, w, cam, 5);
    expect(u[64]).toBeCloseTo(Math.fround(1 * 0.5 * 0.35), 5);
    expect(u[67]).toBe(1);
    // 钳制：颜色通道 [0, 4]、sunScale [0, 4]、fogAmount [0, 1]；sunDir 任意非零向量归一化
    w.setLighting({ sunColor: [-1, 9, 2], sunScale: 99, ambient: [0, 0, 0], fog: [0, 0, 0], fogAmount: 9, sunDir: [0, 3, 4] });
    u = w4Run(h, w, cam, 5);
    expect(u[64]).toBe(0);
    expect(u[65]).toBeCloseTo(Math.fround(4 * 4 * 0.35), 5);
    expect(u[66]).toBeCloseTo(Math.fround(2 * 4 * 0.35), 5);
    expect(Array.from(u.subarray(72, 75)).map((v) => Math.round(v * 1e6) / 1e6)).toEqual([0, 0.6, 0.8]);
    expect(u[70]).toBe(0);
    // setColor 的值保留：setLighting(null) 回到旧 tint 常量路径
    w.setColor([0.11, 0.22, 0.33]);
    w.setLighting(null);
    expect(w.lit).toBe(false);
    u = w4Run(h, w, cam, 5);
    expect(u[48]).toBeCloseTo(Math.fround(0.11), 6);
    expect(u[49]).toBeCloseTo(Math.fround(0.22), 6);
    expect(u[50]).toBeCloseTo(Math.fround(0.33), 6);
    expect(u[67]).toBe(0);
    expect(Array.from(u.subarray(64, 76)).every((v) => v === 0)).toBe(true);
    // 雪：kSun = 0.25、散射增益 1.5
    const hs = makeW4Harness();
    const sn = new Weather(hs.ctx, { type: 'snow', intensity: 0.5, maxCount: 16000 });
    sn.setLighting({ sunColor: [1, 1, 1], sunScale: 0.8, ambient: [0.9, 0.9, 0.9], fog: [0.8, 0.84, 0.9], fogAmount: 0.25, sunDir: [1, 0, 0] });
    const us = w4Run(hs, sn, cam, 2);
    expect(us[64]).toBeCloseTo(Math.fround(0.8 * 0.25), 6);
    expect(us[71]).toBe(1.5);
    for (let c = 0; c < 3; c++) expect(us[68 + c]).toBeCloseTo(Math.fround([0.9, 0.9, 0.9][c]! + [0.8, 0.84, 0.9][c]! * 0.25), 5);
  });

  it('【状态·转移·后置条件】setSoftParticles 显式 opt-in：缺省关走旧管线；开启后独立 BGL（binding 1 texture_depth_2d / depth / FRAGMENT）、独立模块（SOFT_PARTICLES = true + sceneDepth + P.proj）；pass 深度附件恰为 { view, depthReadOnly: true }（不得给 depthLoadOp / depthStoreOp —— 真机校验硬约束）；按深度视图身份重建绑定组；关闭 / 幂等 / destroy 后 no-op', () => {
    const h = makeW4Harness();
    const w = new Weather(h.ctx, { type: 'rain', intensity: 0.8, maxCount: 8000 });
    const cam = makeW4Camera(W4_POS);
    expect(w.softParticles).toBe(false);                      // 缺省关
    expect(w.softError).toBeNull();
    const dv1 = { label: 'depth1' }, dv2 = { label: 'depth2' };
    // 未开启：旧管线 / 旧绑定组 / 旧模块；pass 是只读深度（只写 view + depthReadOnly: true，不写深度、不带 load/store op）
    w4Run(h, w, cam, 0.5, dv1);
    expect(h.passes.at(-1)!.pipeline).toBe('Weather(rain).Pipeline');
    expect(h.passes.at(-1)!.bindGroup).toBe('Weather(rain).BG');
    expect(h.passes.at(-1)!.depthReadOnly).toBe(true);
    expect(h.passes.at(-1)!.depthKeys).toEqual(['depthReadOnly', 'view']);   // 多出 depthLoadOp / depthStoreOp 真机必报 validation error
    expect(h.modules.map((m) => m.code)).toEqual([WEATHER_SHADER]);
    expect(h.bgls).toHaveLength(1);
    const pipes0 = h.pipelines.length;
    w.setSoftParticles(true);                                 // 测试桩无 error-scope API → 同步启用（真机走异步校验，见下一条）
    expect(w.softParticles).toBe(true);
    expect(w.softError).toBeNull();
    expect(h.pipelines.length).toBe(pipes0 + 1);
    const bgl = h.bgls.at(-1)!;
    expect(bgl.label).toBe('Weather(rain).SoftBGL');
    expect(bgl.entries).toHaveLength(2);
    expect(bgl.entries[1]).toMatchObject({ binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d', multisampled: false } });
    const mod = h.modules.at(-1)!;
    expect(mod.label).toBe('Weather(rain).SoftModule');
    expect(mod.code).toContain('const SOFT_PARTICLES: bool = true;');
    expect(mod.code).toContain('@group(0) @binding(1) var sceneDepth : texture_depth_2d;');
    expect(mod.code).toContain('textureLoad(sceneDepth, vec2<i32>(fragPos.xy), 0)');
    expect(mod.code).toContain('let a = P.proj.x;');
    expect(h.pipelines.at(-1)!.label).toBe('Weather(rain).SoftPipeline');
    // 第一帧按深度视图建绑定组（binding 0 uniform + binding 1 深度纹理），该帧即用软管线 / 软绑定组
    w4Run(h, w, cam, 1, dv1);
    const bgN = h.bgs.length;
    const bg = h.bgs.at(-1)!;
    expect(bg.label).toBe('Weather(rain).SoftBG');
    expect(bg.entries).toHaveLength(2);
    expect((bg.entries[1]!.resource as GPUTextureView)).toBe(dv1);
    expect(h.passes.at(-1)!.pipeline).toBe('Weather(rain).SoftPipeline');
    expect(h.passes.at(-1)!.bindGroup).toBe('Weather(rain).SoftBG');
    expect(h.passes.at(-1)!.depthReadOnly).toBe(true);
    expect(h.passes.at(-1)!.depthKeys).toEqual(['depthReadOnly', 'view']);   // 软粒子路径同样只读、无 load/store op
    // proj 槽写好 A = proj[10]、B = proj[14]（其余 0）
    const last = h.writes.filter((x) => x.label === 'Weather(rain).Params').at(-1)!.f32;
    const pm = cam.projectionMatrix.values;
    expect(last[92]).toBe(pm[10]);
    expect(last[93]).toBe(pm[14]);
    expect(last[94]).toBe(0);
    expect(last[95]).toBe(0);
    // 同一深度视图不再重建；换视图重建且绑定新视图
    w4Run(h, w, cam, 1.1, dv1);
    expect(h.bgs.length).toBe(bgN);
    w4Run(h, w, cam, 1.2, dv2);
    expect(h.bgs.length).toBe(bgN + 1);
    expect(h.bgs.at(-1)!.entries[1]!.resource).toBe(dv2);
    expect(h.passes.at(-1)!.bindGroup).toBe('Weather(rain).SoftBG');
    // 关闭：立即回到旧管线 / 旧绑定组；不新建 BGL / 模块 / 管线；幂等
    w.setSoftParticles(false);
    expect(w.softParticles).toBe(false);
    const nMod = h.modules.length; const nBgl = h.bgls.length; const nPipe = h.pipelines.length;
    w4Run(h, w, cam, 1.3, dv2);
    expect(h.passes.at(-1)!.pipeline).toBe('Weather(rain).Pipeline');
    expect(h.passes.at(-1)!.bindGroup).toBe('Weather(rain).BG');
    w.setSoftParticles(false);
    expect([h.modules.length, h.bgls.length, h.pipelines.length]).toEqual([nMod, nBgl, nPipe]);
    // 模块内容守卫：软粒子变体 = 基础模块 + 两处定点替换（占位注释只在基础模块里；变体里已全部替换）
    const soft = weatherShaderSoftParticles();
    expect(soft).not.toContain('@@W4_SOFT_BODY@@');
    expect(WEATHER_SHADER).toContain('// @@W4_SOFT_BODY@@');
    expect(WEATHER_SHADER).toContain('const SOFT_PARTICLES: bool = false;');
    expect(WEATHER_SHADER).not.toContain('var sceneDepth');
    // destroy 后 no-op
    w.destroy();
    const nb = h.bgls.length;
    w.setSoftParticles(true);
    expect(h.bgls.length).toBe(nb);
    expect(w.softParticles).toBe(false);
  });

  it('【前置条件·转移·后置条件】软粒子校验兜底：有 error-scope 的设备上先异步校验、通过前仍走硬件深度测试；管线被拒 / 深度视图不可采样 → 自动退回旧布局、不抛错、softError 记原因', async () => {
    const tick = async (): Promise<void> => { await Promise.resolve(); await Promise.resolve(); };
    const cam = makeW4Camera(W4_POS);
    // ── A. 校验通过（异步一拍后启用；绑定组同样先校验）──
    const h = makeW4Harness({ errorScopes: true });
    const w = new Weather(h.ctx, { type: 'rain', intensity: 0.8, maxCount: 8000 });
    const dv = { label: 'gbufferDepth' };
    w.setSoftParticles(true);
    expect(w.softParticles).toBe(false);                      // 校验在途：还没启用
    expect(h.scopes).toHaveLength(1);
    w4Run(h, w, cam, 1, dv);                                  // 在途期间：照常画，用旧管线 / 旧绑定组（硬件深度测试）
    expect(h.passes.at(-1)!.pipeline).toBe('Weather(rain).Pipeline');
    expect(h.passes.at(-1)!.bindGroup).toBe('Weather(rain).BG');
    h.scopes[0]!(null);                                       // 作用域：无 validation 错误
    await tick();
    expect(w.softParticles).toBe(true);
    w4Run(h, w, cam, 1.1, dv);                                // 软绑定组建在第二个作用域里 → 通过前仍画旧管线
    expect(h.scopes).toHaveLength(2);
    expect(h.passes.at(-1)!.pipeline).toBe('Weather(rain).Pipeline');
    h.scopes[1]!(null);
    await tick();
    w4Run(h, w, cam, 1.2, dv);                                // 通过后：软管线 + 软绑定组
    expect(h.scopes).toHaveLength(2);                         // 同一视图不再重建
    expect(h.passes.at(-1)!.pipeline).toBe('Weather(rain).SoftPipeline');
    expect(h.passes.at(-1)!.bindGroup).toBe('Weather(rain).SoftBG');
    w.destroy();
    // ── B. 软管线被 validation 拒绝（模拟后端不接受该布局）→ 不抛错、保持旧管线、softError 记原因 ──
    const h2 = makeW4Harness({ errorScopes: true });
    const w2 = new Weather(h2.ctx, { type: 'rain', intensity: 0.8, maxCount: 8000 });
    w2.setSoftParticles(true);
    expect(h2.scopes).toHaveLength(1);
    h2.scopes[0]!({ message: 'pipeline layout rejected' } as unknown as GPUError);
    await tick();
    expect(w2.softParticles).toBe(false);
    expect(w2.softError).toContain('pipeline layout rejected');
    w4Run(h2, w2, cam, 1, dv);
    expect(h2.passes.at(-1)!.pipeline).toBe('Weather(rain).Pipeline');
    expect(h2.scopes).toHaveLength(1);                        // 已退回：不再尝试建软对象
    // ── C. 深度视图不可采样（绑定组被 validation 拒绝）→ 自动退回硬件深度测试，不抛错 ──
    const h3 = makeW4Harness({ errorScopes: true });
    const w3 = new Weather(h3.ctx, { type: 'rain', intensity: 0.8, maxCount: 8000 });
    w3.setSoftParticles(true);
    h3.scopes[0]!(null);
    await tick();
    expect(w3.softParticles).toBe(true);
    w4Run(h3, w3, cam, 1, { label: 'non-sampleable-depth' });
    expect(h3.scopes).toHaveLength(2);
    expect(h3.passes.at(-1)!.pipeline).toBe('Weather(rain).Pipeline');     // 校验在途：旧管线
    h3.scopes[1]!({ message: 'depth view is not sampleable' } as unknown as GPUError);
    await tick();
    expect(w3.softParticles).toBe(false);
    expect(w3.softError).toContain('not sampleable');
    w4Run(h3, w3, cam, 1.1, { label: 'non-sampleable-depth' });
    expect(h3.passes.at(-1)!.pipeline).toBe('Weather(rain).Pipeline');
    expect(h3.passes.at(-1)!.bindGroup).toBe('Weather(rain).BG');
    expect(h3.scopes).toHaveLength(2);                        // 不再反复尝试
    w3.destroy();
  });

  it('【不变量·WGSL】W4：世界锚定格位 / 连续密度软阈值 / 前向散射 pow(·, 8) / 软粒子 0.3–1.2 m；旧 WGSL 表达式逐字保留；新 uniform 成员全 vec4 且追加在 view 之后', () => {
    const ws = WEATHER_SHADER;
    // 新成员全部 vec4、偏移 256..368，按序
    for (const s of [
      'lit       : vec4<f32>,     // 256',
      'sky       : vec4<f32>,     // 272',
      'sunDir    : vec4<f32>,     // 288',
      'drift     : vec4<f32>,     // 304',
      'anchorX   : vec4<f32>,     // 320',
      'anchorY   : vec4<f32>,     // 336',
      'anchorZ   : vec4<f32>,     // 352',
      'proj      : vec4<f32>,     // 368',
    ]) expect(ws).toContain(s);
    // 锚定格位：wmod(seed·size + drift, size)；相机平移只改 drift（不再是 seed·size + 速度·t）
    expect(ws).toContain('let base = seed * size + P.drift.xyz;');
    expect(ws).toContain('let ox   = wmod(base.x + sin(t * 1.7 + phase * 6.2831853) * sway, size.x);');
    expect(ws).toContain('return P.anchorX.xyz * (local.x + P.anchorX.w)');
    // 连续密度：keep = clamp((drift.w + 带宽/2 − h·wind.w)/带宽, 0, 1)；非锚定恒 1.0
    expect(ws).toContain('const DENSITY_SOFT_BAND: f32 = 0.04;');
    expect(ws).toContain('if (P.sunDir.w <= 0.5) { return 1.0; }');
    expect(ws).toContain('let rank = h * max(P.wind.w, 1e-6);');
    expect(ws).toContain('return clamp((P.drift.w + DENSITY_SOFT_BAND * 0.5 - rank) / DENSITY_SOFT_BAND, 0.0, 1.0);');
    // 前向散射 pow(saturate(dot(viewDir, sunDir)), 8)；受光色 = 太阳项·(1 + 增益·scatter) + 天光项
    expect(ws).toContain('return pow(saturate(dot(viewDir, P.sunDir.xyz)), 8.0);');
    expect(ws).toContain('return P.lit.rgb * (1.0 + P.sky.w * scatter) + P.sky.rgb;');
    expect(ws).toContain('if (P.lit.w > 0.5 || SOFT_PARTICLES) {');
    // 软粒子：淡出区间 0.3–1.2 m，视距 = B / (A + depth)；基础模块恒 1.0 且无纹理绑定
    expect(ws).toContain('const SOFT_FADE_NEAR_M: f32 = 0.3;');
    expect(ws).toContain('const SOFT_FADE_FAR_M: f32 = 1.2;');
    expect(ws).toContain('fn softDepthFade(fragPos : vec4<f32>) -> f32 {');
    expect(ws).not.toContain('var sceneDepth');
    const soft = weatherShaderSoftParticles();
    expect(soft).toContain('let distScene = b / (a + sd);');
    expect(soft).toContain('let distPart  = b / (a + max(fragPos.z, 0.0));');
    expect(soft).toContain('return smoothstep(SOFT_FADE_NEAR_M, SOFT_FADE_FAR_M, (distScene - distPart) * W4_EARTH_SCALE_M);');
    expect(soft).toContain('const SOFT_PARTICLES: bool = true;');
    // 旧 WGSL 表达式逐字保留（旧路径分支 / 返回不受 W4 影响）
    for (const s of [
      'off.y = wmod(off.y - t * P.motion.x, size.y);',
      'let p = world + vel * (corner.y * halfLen) + side * (corner.x * halfW);',
      'return vec4<f32>(P.tint.rgb, k);',
      'return vec4<f32>(P.tint.rgb, alpha);',
      'let toCam  = normalize(P.camPos.xyz - world);',
      'out.alphaScale = 1.0; // 旧路径：无每实例亮度差异（fs 里 ×1.0 逐位不变）',
      'out.alphaScale = 1.0; // 雪：保持现 billboard 方案（R3 已过），无每实例亮度差异',
    ]) expect(ws).toContain(s);
  });
});

// ── W4-R2：降水粒子 · 近地密集盒 + 相位积分（C12 近地可见度 + 世界锚定确定性）──────────────────────────────
// 六属性落点：
//  - 状态：锚定模式格位相位 = ∫v dt 的分数相位（drift = wmod(frac·S − 相机/地面锚, S)）；近地密集盒权重 _boxW 首帧取目标、之后按 dt 指数平滑；
//  - 转移：钉死 time → 相位 / 盒权 / drift 槽逐位冻结（阵风改速也不动）；time 推进 dt → 位移 = v·dt；回退 / dt ≤ 0 不变；大跳钳 0.5 s；
//    相机从 ground 跳到 C12 → 盒高按 τ = 0.25 s 单调指数收敛；回 ground → 收敛后吸附回精确原盒（800×600×800）；
//  - 前置条件：resolveAnchoredBox 预测 ≥ 阈值 → 原盒；NaN / 未知地形（无 scene / 采样 NaN / agl ≤ 0.05 m）→ 原盒；阈值可覆盖（雪 0.004）；
//  - 后置条件：ground / A60 / mid / far（雨）与 ground / A60 / mid / far（雪）的盒 uniform 与未知地形时逐位相同；旧非锚定路径不经此段（既有用例）；
//  - 不变量：A60（真值可见占比 0.086）不压缩；C12 雨盒 ≈ 87.5 × 11.65 × 87.5 m、可见雨丝数 ∈ [0.5, 1.5] × A60；雪 C12 可见雪花 ≈ 79（126.41 × 43.83 × 126.41 m）；实例上限 8000 / 16000 未改；
//  - 活性：平滑 3 s 内收敛到密集盒（12τ）；time 正常推进时相位按累计 v·dt 前进（mod S）。

const R2_GROUND_M = 120;
const R2_VIEW = {
  ground: { agl: 1.7, heading: 225, pitch: 3 },
  A60: { agl: 60, heading: 225, pitch: -14 },
  mid: { agl: 500, heading: 12, pitch: -14 },
  far: { agl: 2500, heading: 8, pitch: -10 },
  C12: { agl: 12, heading: 225, pitch: -30 },
} as const;

/** 真机相机复刻：Cartesian3.fromDegrees(lon, lat, ground+agl) ÷ EARTH_SCALE → 归一化 ECEF；ENU 基 + heading / pitch；16:9（1280×720）。 */
function r2Camera(v: { agl: number; heading: number; pitch: number }, groundM = R2_GROUND_M): Camera {
  const p = Cartesian3.fromDegrees(117.66, 27.7, groundM + v.agl);
  const cam = new Camera();
  cam.position = new Cartesian3(p.x / W4_R, p.y / W4_R, p.z / W4_R);
  const enu = enuBasisFromNormalizedEcef(cam.position.x, cam.position.y, cam.position.z);
  const h = v.heading * Math.PI / 180, pt = v.pitch * Math.PI / 180;
  const dir = [0, 1, 2].map((c) => enu.east[c]! * Math.cos(pt) * Math.sin(h) + enu.north[c]! * Math.cos(pt) * Math.cos(h) + enu.up[c]! * Math.sin(pt));
  const up = [0, 1, 2].map((c) => -enu.east[c]! * Math.sin(pt) * Math.sin(h) - enu.north[c]! * Math.sin(pt) * Math.cos(h) + enu.up[c]! * Math.cos(pt));
  cam.direction = new Cartesian3(dir[0]!, dir[1]!, dir[2]!);
  cam.up = new Cartesian3(up[0]!, up[1]!, up[2]!);
  cam.frustum.aspectRatio = 1280 / 720;
  return cam;
}
/** 假 Scene：只提供 Weather 用到的两件事（地形高度采样 + G-Buffer 深度视图）。 */
function r2Scene(sample: () => number): Scene {
  return { sampleTerrainHeight: sample, gbufferPass: { getDepthView: () => ({ label: 'depth' }) } } as unknown as Scene;
}
/** 确定性 Math.random（mulberry32）→ 种子可复现；结束时恢复原函数。 */
function r2SeededRandom<T>(seed: number, fn: () => T): T {
  let s = seed >>> 0;
  const orig = Math.random;
  Math.random = () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  try { return fn(); } finally { Math.random = orig; }
}
interface R2Box { sx: number; sy: number; sz: number; cx: number; cy: number; cz: number }
/** 从 uniform 读回锚定盒（米）：尺寸 box.xyz（u36..38），盒心 = anchorX/Y/Z.w（u83 / u87 / u91）。 */
function r2Box(u: Float32Array): R2Box {
  return { sx: u[36]! * W4_R, sy: u[37]! * W4_R, sz: u[38]! * W4_R, cx: u[83]! * W4_R, cy: u[87]! * W4_R, cz: u[91]! * W4_R };
}
/**
 * 端到端「可见实例期望数」：按 WGSL anchoredLocal / anchoredRel 的公式用 uniform 槽 + 种子重建实例（f64 米制），
 * 投到相机真实 viewProj（f32），统计地面以上、视锥内、未被近淡出淡掉的权重和（≈ 屏上实见粒子数）。box 可覆盖（对照旧盒）。
 */
function r2VisibleCount(u: Float32Array, seeds: Float32Array, type: 'rain' | 'snow', cam: Camera, aglM: number, intensity: number, box?: R2Box): number {
  const b = box ?? r2Box(u);
  const S = [b.sx, b.sy, b.sz], C = [b.cx, b.cy, b.cz], d = [u[76]! * W4_R, u[77]! * W4_R, u[78]! * W4_R];
  const ax = [0, 1, 2].map((k) => [u[80 + k * 4]!, u[81 + k * 4]!, u[82 + k * 4]!]);
  const px = cam.position.x, py = cam.position.y, pz = cam.position.z;
  const up = enuBasisFromNormalizedEcef(px, py, pz).up;
  const vp = cam.viewProjectionMatrix.values;
  const nearS = u[46]! * W4_R, nearE = u[47]! * W4_R;
  const count = Math.round((type === 'rain' ? 8000 : 16000) * intensity);
  let vis = 0;
  for (let i = 0; i < count; i++) {
    const lx = wmodJs(seeds[i * 4]! * S[0]! + d[0]!, S[0]!) - S[0]! * 0.5 + C[0]!;
    const ly = wmodJs(seeds[i * 4 + 1]! * S[1]! + d[1]!, S[1]!) - S[1]! * 0.5 + C[1]!;
    const lz = wmodJs(seeds[i * 4 + 2]! * S[2]! + d[2]!, S[2]!) - S[2]! * 0.5 + C[2]!;
    const ex = ax[0]![0]! * lx + ax[1]![0]! * ly + ax[2]![0]! * lz;
    const ey = ax[0]![1]! * lx + ax[1]![1]! * ly + ax[2]![1]! * lz;
    const ez = ax[0]![2]! * lx + ax[1]![2]! * ly + ax[2]![2]! * lz;
    if (aglM + ex * up[0]! + ey * up[1]! + ez * up[2]! <= 0) continue;          // 地面以下被地形深度剔除
    const wx = px + ex / W4_R, wy = py + ey / W4_R, wz = pz + ez / W4_R;
    const cw = vp[3]! * wx + vp[7]! * wy + vp[11]! * wz + vp[15]!;
    if (cw <= 1e-7) continue;
    const nx = (vp[0]! * wx + vp[4]! * wy + vp[8]! * wz + vp[12]!) / cw;
    const ny = (vp[1]! * wx + vp[5]! * wy + vp[9]! * wz + vp[13]!) / cw;
    const nz = (vp[2]! * wx + vp[6]! * wy + vp[10]! * wz + vp[14]!) / cw;
    if (nx < -1 || nx > 1 || ny < -1 || ny > 1 || nz < 0 || nz > 1) continue;
    if (nearE > nearS) {
      const dist = Math.hypot(ex, ey, ez);
      if (dist <= nearS) continue;
      if (dist < nearE) { const t = (dist - nearS) / (nearE - nearS); vis += t * t * (3 - 2 * t); continue; }
    }
    vis += 1;
  }
  return vis;
}
describe('W4-R2 降水粒子 · 近地密集盒 + 相位积分（雨雪低空可见度 / 锚定确定性）', () => {
  const makeRain = (h: W4Harness, intensity: number, scene: Scene | null): Weather => {
    const w = new Weather(h.ctx, { type: 'rain', intensity, sizeScale: 16, maxCount: 8000, anchored: true, ...(scene ? { scene } : {}) });
    w.setWind({ dirDeg: 90, speedMs: 6 });
    w.setNearFade(1.2, 4.0);
    return w;
  };
  const makeSnow = (h: W4Harness, intensity: number, scene: Scene | null): Weather => {
    const w = new Weather(h.ctx, { type: 'snow', intensity, sizeScale: 12, maxCount: 16000, anchored: true, ...(scene ? { scene } : {}) });
    w.setWind({ dirDeg: 90, speedMs: 4 });
    w.setNearFade(4.8, 16.8);
    return w;
  };
  const seededOf = (h: W4Harness, w: Weather): Float32Array => h.writes.filter((x) => x.label === `${w.label}.Seeds`).at(-1)!.f32;

  it('【前置条件·状态·不变量】C12 近地俯视（离地 12 m / 俯角 −30°）雨：盒压缩为 87.5 × 11.65 × 87.5 m、盒心 (0, −5.83, 28.2)；可见雨丝数从旧盒 < 3 条升到 A60 的 0.55–1.3 倍', () => {
    r2SeededRandom(0xC12, () => {
      const h = makeW4Harness();
      const w = makeRain(h, 0.6, r2Scene(() => R2_GROUND_M));
      const cam = r2Camera(R2_VIEW.C12);
      const u = w4Run(h, w, cam, 10);
      const box = r2Box(u);
      // 几何：竖向 [地面+0.35, 相机高] = [−11.65, 0] m；横向 = 1.55 × 顶射线落地距离（12 / tan 12° = 56.45 m）→ 87.5 m，盒心前移半个落地距离
      expect(box.sy).toBeCloseTo(11.65, 1);
      expect(box.sx).toBeCloseTo(87.5, 0);
      expect(box.sz).toBeCloseTo(87.5, 0);
      expect(box.cx).toBeCloseTo(0, 1);
      expect(box.cy).toBeCloseTo(-5.83, 1);
      expect(box.cz).toBeCloseTo(28.23, 1);
      // 盒包裹地面以上可见楔形：底 = 相机 − agl + 0.35，顶 = 相机（顶射线 −12° 在地平线以下 → 上界 = 相机高）
      expect(box.cy - box.sy / 2).toBeCloseTo(-R2_VIEW.C12.agl + WEATHER_NEAR_GROUND_BOX.floorMarginM, 1);
      expect(box.cy + box.sy / 2).toBeCloseTo(0, 1);
      // 其余锚定语义不变：仍 ceil(8000·(0.6 + 带宽)) 个实例、sunDir.w = 1、tint.w = 1
      expect(h.draws.at(-1)!.instances).toBe(Math.ceil(8000 * Math.min(1, 0.6 + WEATHER_DENSITY_SOFT_BAND)));
      expect(u[75]).toBe(1);
      expect(u[51]).toBe(1);
      // 可见性对照（同一批种子、同一相机）：新盒 vs 旧 W4 盒（800×600×800，盒心 = 前向 · depth/2）
      const seeds = seededOf(h, w);
      const visNew = r2VisibleCount(u, seeds, 'rain', cam, R2_VIEW.C12.agl, 0.6);
      const oldBox: R2Box = { sx: 800, sy: 600, sz: 800, cx: 0, cy: Math.sin(-30 * Math.PI / 180) * 400, cz: Math.cos(30 * Math.PI / 180) * 400 };
      const visOld = r2VisibleCount(u, seeds, 'rain', cam, R2_VIEW.C12.agl, 0.6, oldBox);
      expect(visOld).toBeLessThan(3);
      expect(visNew).toBeGreaterThan(200);
      expect(visNew).toBeLessThan(480);
      // heavyRain（强度 1.0）同盒、可见数 ≈ 1/0.6 倍
      const h2 = makeW4Harness();
      const w2 = makeRain(h2, 1.0, r2Scene(() => R2_GROUND_M));
      const u2 = w4Run(h2, w2, r2Camera(R2_VIEW.C12), 10);
      const b2 = r2Box(u2);
      expect(b2.sy).toBeCloseTo(box.sy, 2);
      expect(b2.sx).toBeCloseTo(box.sx, 2);
      const visHeavy = r2VisibleCount(u2, seededOf(h2, w2), 'rain', r2Camera(R2_VIEW.C12), R2_VIEW.C12.agl, 1.0);
      expect(visHeavy / visNew).toBeGreaterThan(1.3);
      expect(visHeavy / visNew).toBeLessThan(2.0);
      // 同口径 A60 参照（离地 60 m / 俯角 −14°）：原盒 800 × 600 × 800 m，可见雨丝数与 C12 同量级
      const h3 = makeW4Harness();
      const w3 = makeRain(h3, 0.6, r2Scene(() => R2_GROUND_M));
      const camA = r2Camera(R2_VIEW.A60);
      const u3 = w4Run(h3, w3, camA, 10);
      expect(r2Box(u3).sy).toBeCloseTo(600, 1);
      expect(r2Box(u3).sx).toBeCloseTo(800, 1);
      const visA60 = r2VisibleCount(u3, seededOf(h3, w3), 'rain', camA, R2_VIEW.A60.agl, 0.6);
      expect(visA60).toBeGreaterThan(300);
      expect(visA60).toBeLessThan(540);
      expect(visNew / visA60).toBeGreaterThan(0.55);
      expect(visNew / visA60).toBeLessThan(1.3);
    });
  });
  it('【后置条件·不变量】ground / A60 / mid / far：雨与雪都保持原盒 800 × 600 × 800 m、盒心 = 前向 · depth/2 —— 有地形与无地形的盒 uniform 逐位相同（高空 / 远景零回归）', () => {
    r2SeededRandom(0xA60, () => {
      const counts: Record<string, number> = {};
      for (const name of ['ground', 'A60', 'mid', 'far'] as const) {
        const v = R2_VIEW[name];
        const idCy = Math.sin(v.pitch * Math.PI / 180) * 400, idCz = Math.cos(v.pitch * Math.PI / 180) * 400;
        // 雨：有地形（采样 = 120 m）vs 无地形（不传 scene）
        const hT = makeW4Harness(); const wT = makeRain(hT, 0.6, r2Scene(() => R2_GROUND_M));
        const uT = w4Run(hT, wT, r2Camera(v), 10);
        const hN = makeW4Harness(); const wN = makeRain(hN, 0.6, null);
        const uN = w4Run(hN, wN, r2Camera(v), 10);
        expect(Array.from(uT.subarray(36, 40)), `${name} rain box size bits`).toEqual(Array.from(uN.subarray(36, 40)));
        for (const k of [83, 87, 91]) expect(uT[k], `${name} rain centre[${k}] bits`).toBe(uN[k]);
        expect(uT[36]! * W4_R, `${name} rain sx`).toBeCloseTo(800, 2);
        expect(uT[37]! * W4_R, `${name} rain sy`).toBeCloseTo(600, 2);
        expect(uT[38]! * W4_R, `${name} rain sz`).toBeCloseTo(800, 2);
        expect(uT[83]! * W4_R, `${name} rain cx`).toBeCloseTo(0, 2);
        expect(uT[87]! * W4_R, `${name} rain cy`).toBeCloseTo(idCy, 2);
        expect(uT[91]! * W4_R, `${name} rain cz`).toBeCloseTo(idCz, 2);
        counts[name] = r2VisibleCount(uT, seededOf(hT, wT), 'rain', r2Camera(v), v.agl, 0.6);
        // 雪：同样原盒（C6 雪景不回退）
        const hS = makeW4Harness(); const wS = makeSnow(hS, 0.6, r2Scene(() => R2_GROUND_M));
        const uS = w4Run(hS, wS, r2Camera(v), 10);
        expect(uS[36]! * W4_R, `${name} snow sx`).toBeCloseTo(800, 2);
        expect(uS[37]! * W4_R, `${name} snow sy`).toBeCloseTo(600, 2);
        expect(uS[38]! * W4_R, `${name} snow sz`).toBeCloseTo(800, 2);
        expect(uS[87]! * W4_R, `${name} snow cy`).toBeCloseTo(idCy, 2);
        expect(uS[91]! * W4_R, `${name} snow cz`).toBeCloseTo(idCz, 2);
        expect(uS[76 + 3]).toBe(uT[76 + 3]);          // intensity 槽同值（0.6）
      }
      expect(counts.ground!).toBeGreaterThan(700);   // ≈ 940
      expect(counts.A60!).toBeGreaterThan(300);      // ≈ 415
      expect(counts.A60!).toBeLessThan(540);
      expect(counts.mid!).toBeGreaterThan(1000);     // ≈ 1600
      expect(counts.far!).toBeGreaterThan(1000);     // ≈ 1500
    });
  });
  it('【状态·前置条件·活性】雪：C12 雪专用阈值 0.004（波 H-R2）→ w = 117/128 档；A60 俯角 −20° 自然可见度 0.036 ≥ 0.004 仍原盒', () => {
    r2SeededRandom(0x5A0, () => {
      const h = makeW4Harness();
      const w = makeSnow(h, 0.6, r2Scene(() => R2_GROUND_M));
      const cam = r2Camera(R2_VIEW.C12);
      const u = w4Run(h, w, cam, 10);
      const box = r2Box(u);
      // 波 H-R2（雪阈值 0.006 → 0.004）按确定性预测器重算：R3 640 样本 + 6 次二分 → w 只能取 1/128 的奇数倍。
      // C12 雪机位在阈值 0.004 下给出 w = 117/128 = 0.9140625（0.0032–0.0046 同档；阈值 ≥ 0.0048 → 121/128 档 = 盒 126.4 × 43.8 × 126.4 m，
      // 即旧值 0.01 与波 H-R1 的 0.006 是同一档、空操作；真机像素覆盖见 effects.md「波 H」）。
      // 代入 anchoredBoxAtWeight：sy = 600(1−w) + 11.65w = 62.211；sx = sz = 800(1−w) + 87.444w（1.55 × 落地距离 56.415 m）= 148.679；
      // lo = −500(1−w) + (−11.65)w → cy = lo + sy/2 = −22.512；cz = 346.41(1−w) + 28.208w = 55.553。
      const wSnow = 117 / 128;
      expect(box.sy).toBeCloseTo(62.2113, 3);
      expect(box.sy).toBeCloseTo(600 * (1 - wSnow) + 11.65 * wSnow, 2);
      expect(box.sy).toBeGreaterThan(WEATHER_NEAR_GROUND_BOX.minBandM);
      expect(box.sx).toBeCloseTo(148.6793, 2);
      expect(box.sz).toBeCloseTo(box.sx, 3);
      expect(box.cx).toBeCloseTo(0, 3);
      expect(box.cy).toBeCloseTo(-22.5119, 3);
      expect(box.cz).toBeCloseTo(55.5533, 3);
      const visOldBox = r2VisibleCount(u, seededOf(h, w), 'snow', cam, R2_VIEW.C12.agl, 0.6,
        { sx: 800, sy: 600, sz: 800, cx: 0, cy: -200, cz: 346.41 });
      const vis = r2VisibleCount(u, seededOf(h, w), 'snow', cam, R2_VIEW.C12.agl, 0.6);
      expect(visOldBox).toBeLessThan(3);
      // 重算值 46.767（波 H-R2 阈值 0.004 / w = 117/128；阈值 ≥ 0.0048 的 121/128 档为 78.966 —— 盒体积 700,326 → 1,375,214 m³ ≈ 1.96×、
      // 实例数不变 → 可见数 78.97 → 46.77）
      expect(vis).toBeCloseTo(46.767, 1);
      // 雪 A60 俯角 −20°（可见占比 0.036 > 雪阈值 0.004）→ 不压缩（与雨阈值 0.06 的行为不同 → 证明 visibleFraction 覆盖生效）
      const h2 = makeW4Harness();
      const w2 = makeSnow(h2, 0.6, r2Scene(() => R2_GROUND_M));
      const u2 = w4Run(h2, w2, r2Camera({ agl: 60, heading: 225, pitch: -20 }), 10);
      expect(r2Box(u2).sy).toBeCloseTo(600, 2);
      expect(r2Box(u2).sx).toBeCloseTo(800, 2);
      // 同机位雨则压缩（0.036 < 0.06）
      const h3 = makeW4Harness();
      const w3 = makeRain(h3, 0.6, r2Scene(() => R2_GROUND_M));
      const u3 = w4Run(h3, w3, r2Camera({ agl: 60, heading: 225, pitch: -20 }), 10);
      expect(r2Box(u3).sy).toBeLessThan(400);
      expect(r2Box(u3).sx).toBeCloseTo(800, 1);      // 顶射线在地平线以下但落地远（ratio 1.07 ≥ 0.8）→ 只竖向压缩
    });
  });
  it('【前置条件·转移·后置条件】resolveAnchoredBox 纯函数：p0 ≥ 0.06 → 原盒；p1 ≤ 0.06 → w = 1；否则二分到预测 ≈ 阈值；NaN / 未知地形 → 原盒；雪阈值 0.004 可覆盖', () => {
    const base: AnchoredBoxContext = { areaW: 800, areaH: 600, areaD: 800, fx: 0, fy: -0.5, fz: 0.8660254, aglM: 12, tanHalfFovY: 0.32476 };
    const C = WEATHER_NEAR_GROUND_BOX;
    expect(C.visibleFraction).toBe(0.06);
    expect(C.snowVisibleFraction).toBe(0.004);
    expect(C.predictSamples).toBe(640);
    // 无预测器 / 未知地形 → 原盒（w = 0，尺寸 = area，盒心 = 前向·depth/2）
    for (const ctx of [base, { ...base, aglM: null }, { ...base, aglM: 0 }, { ...base, aglM: Number.NaN }]) {
      const r = resolveAnchoredBox(ctx);
      expect(r.weight).toBe(0);
      expect([r.sx, r.sy, r.sz]).toEqual([800, 600, 800]);
      expect(r.cx).toBeCloseTo(0, 9);
      expect(r.cy).toBeCloseTo(-200, 9);
      expect(r.cz).toBeCloseTo(346.4, 1);
    }
    // 阈值判定：p0 = 0.06（等于阈值）不压缩；0.059 → 压缩
    const eq = resolveAnchoredBox({ ...base, visibleFractionAt: () => 0.06 });
    expect(eq.weight).toBe(0);
    expect(eq.sy).toBe(600);
    expect(eq.visibleFraction).toBe(0.06);
    const below = resolveAnchoredBox({ ...base, visibleFractionAt: (w) => 0.0595 + 0.2 * w });
    expect(below.weight).toBeGreaterThan(0);
    expect(below.sy).toBeLessThan(600);
    expect(below.sy).toBeGreaterThan(500);
    // 全压缩仍不够 → w = 1：竖向 sVis = agl − 余量 = 11.65，横向 lVis = 1.55 · 落地距离，盒心前移半个落地距离
    // （落地距离 = agl / −tan(topElev)，topElev = 俯角 + atan(tanHalfFovY)；base 的 tanHalfFovY 对应纵向半视场 17.9963° → −12.0037°）
    const topElev = -30 * Math.PI / 180 + Math.atan(base.tanHalfFovY);
    const dVis = 12 / -Math.tan(topElev);
    expect(dVis).toBeCloseTo(56.414, 2);
    const full = resolveAnchoredBox({ ...base, visibleFractionAt: () => 0.02 });
    expect(full.weight).toBe(1);
    expect(full.sy).toBeCloseTo(11.65, 6);
    expect(full.sx).toBeCloseTo(1.55 * dVis, 6);
    expect(full.sz).toBeCloseTo(full.sx, 6);
    expect(full.cx).toBeCloseTo(0, 6);
    expect(full.cy).toBeCloseTo(-11.65 + 11.65 / 2, 6);
    expect(full.cz).toBeCloseTo(0.5 * dVis, 6);
    // 二分：线性预测器 p(w) = 0.01 + 0.7w → w* = (0.06 − 0.01) / 0.7 = 0.0714；6 次二分分辨率 2^-6 → 误差 ≤ 0.012
    const lin = resolveAnchoredBox({ ...base, visibleFractionAt: (w) => 0.01 + 0.7 * w });
    expect(Math.abs(lin.weight - 0.05 / 0.7)).toBeLessThan(0.012);
    expect(lin.sy).toBeCloseTo(600 * (1 - lin.weight) + full.sy * lin.weight, 6);
    // pitch −30°：顶射线落地 56.4 m → ratio = 56.4 / (400·(1+0.866)) = 0.076 ≤ horizGateLow → hGate = 1 → 横向也随 w 收缩
    expect(lin.sx).toBeCloseTo(800 * (1 - lin.weight) + full.sx * lin.weight, 6);
    expect(lin.sz).toBeCloseTo(lin.sx, 6);
    expect(lin.cz).toBeCloseTo(346.4101615 * (1 - lin.weight) + full.cz * lin.weight, 5);
    expect(lin.weight).toBeGreaterThan(0.05);
    expect(lin.weight).toBeLessThan(0.09);
    // NaN 预测 → 原盒
    expect(resolveAnchoredBox({ ...base, visibleFractionAt: (w) => (w === 0 ? 0.01 : Number.NaN) }).weight).toBe(0);
    expect(resolveAnchoredBox({ ...base, visibleFractionAt: () => Number.NaN }).weight).toBe(0);
    // 阈值覆盖（雪 0.004）：p0 = 0.036 → 原盒（默认阈值下会压缩）
    expect(resolveAnchoredBox({ ...base, visibleFractionAt: () => 0.036 }).weight).toBeGreaterThan(0);
    const snowCtx = resolveAnchoredBox({ ...base, visibleFraction: C.snowVisibleFraction, visibleFractionAt: () => 0.036 });
    expect(snowCtx.weight).toBe(0);
    expect(snowCtx.visibleFraction).toBe(0.036);
    // 0.01 是「阈值覆盖」机制的独立字面量（与雪常量的取值无关）：p(w) = 0.004 + 0.06w → w = (0.01 − 0.004) / 0.06
    const snowLin = resolveAnchoredBox({ ...base, visibleFraction: 0.01, visibleFractionAt: (w) => 0.004 + 0.06 * w });
    expect(snowLin.weight).toBeCloseTo((0.01 - 0.004) / 0.06, 1);
  });
  it('【状态·转移·后置条件】相位积分：钉死 time 时 drift 槽逐位冻结（阵风改速 / 改风向也不动）；time 推进 dt → 每轴位移 = v·dt（mod S）；回退 / NaN 不变；大跳钳 0.5 s；首帧 frac = 0', () => {
    r2SeededRandom(0x7E57, () => {
      const cam = r2Camera(R2_VIEW.A60);
      const h = makeW4Harness();
      const w = makeRain(h, 0.6, r2Scene(() => R2_GROUND_M));
      const u1 = w4Run(h, w, cam, 10);
      const Sx = u1[36]! * W4_R, Sy = u1[37]! * W4_R, Sz = u1[38]! * W4_R;
      // 首帧：相机 = 锚定系原点（camX = camY = camZ = 0）、frac = 0 → driftX = driftZ = 0；driftY = wmod(−loY, Sy)，loY = cy − Sy/2
      const loY = u1[87]! * W4_R - Sy * 0.5;
      expect(Math.abs(u1[76]!)).toBeLessThan(1e-9);
      expect(Math.abs(u1[78]!)).toBeLessThan(1e-9);
      expect(u1[77]! * W4_R).toBeCloseTo(wmodJs(-loY, Sy), 3);
      expect(Sy).toBeCloseTo(600, 2);
      // 钉死 time：再跑几帧，drift / 盒槽逐位不变
      const u1b = w4Run(h, w, cam, 10);
      for (let k = 0; k < 4; k++) expect(u1b[76 + k], `pinned drift[${k}]`).toBe(u1[76 + k]);
      for (const k of [36, 37, 38, 83, 87, 91]) expect(u1b[k], `pinned box[${k}]`).toBe(u1[k]);
      // 阵风改速 + 改风向（C7⑤ 根因：旧 drift = v(t)·time，钉死 time 后 v 仍变 → 每帧漂 δv·t）：wind 槽变了，drift 仍逐位不变
      w.setWind({ dirDeg: 30, speedMs: 11 });
      const u1c = w4Run(h, w, cam, 10);
      expect(u1c[52], 'wind.x changed with gust').not.toBe(u1[52]);
      for (let k = 0; k < 3; k++) expect(u1c[76 + k], `gust drift[${k}] frozen`).toBe(u1[76 + k]);
      for (const k of [36, 37, 38, 83, 87, 91]) expect(u1c[k], `gust box[${k}] frozen`).toBe(u1[k]);
      // 时间推进：dt = 0.1 s、风恒定 → 每轴位移 = v_k·dt（mod S），v 取 wind 槽（沿锚定盒轴，m/s）
      const h2 = makeW4Harness();
      const w2 = makeRain(h2, 0.6, r2Scene(() => R2_GROUND_M));
      const u0 = w4Run(h2, w2, cam, 20);
      const uA = w4Run(h2, w2, cam, 20.1);
      const wrapDelta = (a: number, b: number, S: number): number => { let d = (b - a) * W4_R; d -= S * Math.round(d / S); return d; };
      const dt = 0.1;
      for (let k = 0; k < 3; k++) {
        const v = u0[52 + k]! * W4_R;
        const d = wrapDelta(u0[76 + k]!, uA[76 + k]!, [Sx, Sy, Sz][k]!);
        expect(Math.abs(d - v * dt), `axis ${k} advance ${d} vs v·dt ${v * dt}`).toBeLessThan(2e-3);
      }
      expect(u0[53]! * W4_R).toBeCloseTo(-9.0, 1);            // 雨下落 9 m/s（vY）
      expect(Math.hypot(u0[52]! * W4_R, u0[54]! * W4_R)).toBeCloseTo(6.0, 1);  // 水平风 6 m/s（makeRain 的 dir 90° 向东 → 投影到锚定 x/z 轴）
      // 回退：time 20.05 < 20.1 → dt ≤ 0 → drift 与 20.1 帧逐位相同
      const uB = w4Run(h2, w2, cam, 20.05);
      for (let k = 0; k < 3; k++) expect(uB[76 + k], `backward drift[${k}]`).toBe(uA[76 + k]);
      // 再前进 0.1 s（从 20.05 → 20.15）→ 又推进 v·0.1
      const uC = w4Run(h2, w2, cam, 20.15);
      for (let k = 0; k < 3; k++) {
        const d = wrapDelta(uA[76 + k]!, uC[76 + k]!, [Sx, Sy, Sz][k]!);
        expect(Math.abs(d - u0[52 + k]! * W4_R * dt), `resume axis ${k}`).toBeLessThan(2e-3);
      }
      // 大跳：20.15 → 30（Δt = 9.85 s）只补 maxPhaseStepSec = 0.5 s
      const uD = w4Run(h2, w2, cam, 30);
      for (let k = 0; k < 3; k++) {
        const d = wrapDelta(uC[76 + k]!, uD[76 + k]!, [Sx, Sy, Sz][k]!);
        const step = WEATHER_NEAR_GROUND_BOX.maxPhaseStepSec;
        expect(Math.abs(d - u0[52 + k]! * W4_R * step), `big jump axis ${k}: ${d} vs ${u0[52 + k]! * W4_R * step}`).toBeLessThan(4e-3);
      }
      // 非有限 time：不推进、不污染基准（下一次有限 time 仍按与上一帧的差推进）
      const uE = w4Run(h2, w2, cam, Number.NaN);
      for (let k = 0; k < 3; k++) expect(uE[76 + k], `NaN time drift[${k}]`).toBe(uD[76 + k]);
      const uF = w4Run(h2, w2, cam, 30.1);
      for (let k = 0; k < 3; k++) {
        const d = wrapDelta(uD[76 + k]!, uF[76 + k]!, [Sx, Sy, Sz][k]!);
        expect(Math.abs(d - u0[52 + k]! * W4_R * dt), `after NaN axis ${k}`).toBeLessThan(2e-3);
      }
    });
  });
  it('【状态·前置条件】未知地形不压缩：无 scene / 地形采样 NaN / 离地 ≤ 0.05 m / 相机在地形以下 → 原盒 800 × 600 × 800 m；同一相机把地形读低 1 m（离地 13 m）→ 仍压缩（阈值稳健）', () => {
    const v = { agl: 12, heading: 225, pitch: -30 };
    for (const sample of [() => Number.NaN, () => R2_GROUND_M + 11.96, () => R2_GROUND_M + 40, () => Number.POSITIVE_INFINITY]) {
      const h = makeW4Harness(); const w = makeRain(h, 0.6, r2Scene(sample));
      const u = w4Run(h, w, r2Camera(v), 10);
      expect(r2Box(u).sy).toBeCloseTo(600, 2);
      expect(r2Box(u).sx).toBeCloseTo(800, 2);
    }
    for (const delta of [-1, 0, +3]) {                     // 真实地形比相机基准高 1 m（离地 13 m）/ 相同 / 低 3 m（离地 9 m）
      const h = makeW4Harness(); const w = makeRain(h, 0.6, r2Scene(() => R2_GROUND_M - delta));
      const u = w4Run(h, w, r2Camera(v), 10);
      expect(r2Box(u).sy, `agl=${12 + delta}`).toBeLessThan(30);
      expect(r2Box(u).sx, `agl=${12 + delta}`).toBeLessThan(150);
    }
  });
  it('【转移·活性】压缩权重时间平滑：首帧直接取目标（C12 首帧即密集）；相机跳变但 time 不前进 → 盒保持；time 前进 → 盒高按 τ = 0.25 s 指数单调收敛到 11.65 m；回 ground 后收敛并吸附回精确原盒', () => {
    r2SeededRandom(0x5B0D, () => {
      const scene = r2Scene(() => R2_GROUND_M);
      const groundCam = r2Camera(R2_VIEW.ground), c12Cam = r2Camera(R2_VIEW.C12);
      // 首帧直接取目标：新实例第一帧就在 C12 → 立即密集（不从稀疏慢慢长出来）
      const h0 = makeW4Harness();
      const u0 = w4Run(h0, makeRain(h0, 0.6, scene), c12Cam, 50);
      expect(r2Box(u0).sy).toBeCloseTo(11.65, 2);
      // 从 ground（w = 0）出发
      const h = makeW4Harness();
      const w = makeRain(h, 0.6, scene);
      let t = 100;
      let u = w4Run(h, w, groundCam, t);
      const groundBits = Array.from(u.subarray(36, 39)).concat([u[83]!, u[87]!, u[91]!]);
      expect(r2Box(u).sy).toBeCloseTo(600, 3);
      // 相机瞬移到 C12、time 不前进 → dt = 0 → 权重保持 0（盒不变）
      u = w4Run(h, w, c12Cam, t);
      expect(r2Box(u).sy).toBeCloseTo(600, 3);
      // time 前进 → 盒高按 600 → 11.65 指数收敛（每帧 w += (1 − w)·(1 − e^(−dt/τ))）
      const step = 1 / 60, tau = WEATHER_NEAR_GROUND_BOX.boxSmoothSec;
      const syAt = (wt: number): number => 600 * (1 - wt) + 11.65 * wt;
      let wExp = 0;
      const sy: number[] = [];
      for (let f = 0; f < 180; f++) {
        t += step;
        u = w4Run(h, w, c12Cam, t);
        wExp += (1 - wExp) * (1 - Math.exp(-step / tau));
        sy.push(r2Box(u).sy);
        if (f < 40) expect(Math.abs(sy[f]! - syAt(wExp)), `frame ${f}`).toBeLessThan(0.25);
      }
      for (let f = 1; f < sy.length; f++) expect(sy[f]!, `monotone ${f}`).toBeLessThanOrEqual(sy[f - 1]! + 1e-6);
      // τ = 0.25 s（15 帧）处 ≈ 63%：600 → 11.65 的 63% ≈ 232 m
      expect(sy[14]!).toBeGreaterThan(215);
      expect(sy[14]!).toBeLessThan(250);
      expect(sy.at(-1)!).toBeCloseTo(11.65, 2);
      // 回 ground：权重按 e^(−t/τ) 衰减，< 1e-3 时吸附到 0 → 盒 uniform 逐位回到原盒
      wExp = 1;
      for (let f = 0; f < 180; f++) {
        t += step;
        u = w4Run(h, w, groundCam, t);
        wExp *= Math.exp(-step / tau);
      }
      expect(wExp).toBeLessThan(1e-3);
      expect(Array.from(u.subarray(36, 39)).concat([u[83]!, u[87]!, u[91]!])).toEqual(groundBits);
    });
  });
});

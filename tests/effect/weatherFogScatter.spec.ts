/**
 * weatherFogScatter.spec.ts – W5-D1（天气波 D · 轨 A）：FogEffect 的太阳内散射 + 流动噪声 + 天空朝阳辉光。
 *
 * 六属性落点（真实逻辑：uniform 槽位布局 / 参数净化 / 相函数 / 风平流）：
 * - 状态：缺省 scatter = flow = null、flowTimeSec = 0；60 槽 uniform 末尾 16 槽全 0；getter 是副本。
 * - 转移：setScatter / setFlow / setFlowTime 后下一次 execute 写入新槽；置 null / 关闭后槽位回 0；
 *         模式切换（setExtinction / setFogFields / setParams / setDensity …）不清新状态；destroy 后 execute 不再写。
 * - 前置条件：非法输入净化（gain ≤ 0 / 非有限 / 零方向 → 关闭；amplitude 钳 [0, 0.25]；风向归一 [0, 360)；
 *         非有限时间忽略并保留原值）；不调用新 API 时前 44 槽逐位等于旧快照、后 16 槽全 0。
 * - 后置条件：激活散射只改 44..55；激活流动只改 56..59；能见度模式下前 44 槽与未激活时逐位相同；
 *         旧 density 路径激活新 API 时只多写相机基 16..26、28、29（E0 / skyVeil 30、31 仍 0）。
 * - 不变量：fogHg 1/(4π) 归一 + 球面积分 = 1 + HG(−c, g) = HG(c, −g)；双叶常数 = 体积云 vcDualPhase 标定值；
 *         WGSL 旧分支原文逐字保留、新项全由 u.fogScatter.w / u.fogFlow.w 门控、无三元、无保留字、uniform 全 vec4；
 *         风平流位移大小 = 风速·时间、方向 = 吹向（真北顺时针）、时间单调、匀速。
 * - 活性：setScatter / setFlow / setFlowTime 之后下一次 execute 立即生效（不等 prepare）；时间只由 setFlowTime 进
 *         （execute 的 time 参数不影响），同值幂等。
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import {
  FOG_NOISE_FADE_HI,
  FOG_NOISE_FADE_LO,
  FOG_NOISE_MAX_AMP,
  FOG_NOISE_OCTAVE_OFFSETS,
  FOG_NOISE_REF_VIEWPORT_H,
  FOG_NOISE_SCALES_M,
  FOG_NOISE_WEIGHTS,
  FOG_SCATTER_G1,
  FOG_SCATTER_G2,
  FOG_SCATTER_MIX,
  FOG_SCATTER_PHASE_NORM,
  WEATHER_FX_FLOW_OFFSET,
  WEATHER_FX_FOG_FIELD_OFFSET,
  WEATHER_FX_FOG_FIELDS,
  WEATHER_FX_PHASE_OFFSET,
  WEATHER_FX_SCATTER_OFFSET,
  WEATHER_FX_SHADER,
  WEATHER_FX_SUNCOL_OFFSET,
  WEATHER_FX_UNIFORM_FLOATS,
} from '../../src/shaders/WeatherFxShader';
import { FogEffect, LightningEffect, type FogFlow, type FogScatter } from '../../src/effect/WeatherFx';
import { fogDualPhase, fogFlowOffsetM, fogHenyeyGreenstein, WEATHER_FOG_SKY_E0_RAD } from '../../src/effect/WeatherMath';
import type { Context } from '../../src/renderer/Context';

/** 最小 GPU 桩（与 weatherFx.spec.ts 的 makeWeatherFxCtx 同款：记录每次写入的 Float32Array 副本）。 */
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

const TARGET = {} as GPUTextureView;
const run = (fx: FogEffect, time = 0) => fx.execute(makeWeatherFxEncoder(), TARGET, time);
const TINT: [number, number, number] = [0.44, 0.54, 0.7];
const CAM = {
  position: { x: 0, y: 0, z: 1 },
  direction: { x: 0, y: 1, z: 0 },
  up: { x: 0, y: 0, z: 1 },
  frustum: { fov: Math.PI / 3, aspectRatio: 16 / 9 },
};
const TAN_HALF = Math.tan(Math.PI / 6);

/** 旧版（W2-R2 终态）FogEffect 的 44 槽 uniform 独立参照（照旧 execute 的写入逻辑手写，不调用被测新代码）：旧 density 路径。 */
function referenceLegacyUniform(): Float32Array {
  const d = new Float32Array(60);
  d[4] = 0.14; d[5] = 0.12; d[6] = 0.35;            // density / heightFalloff(缺省 0.12) / skyTint
  d[8] = TINT[0]; d[9] = TINT[1]; d[10] = TINT[2]; d[11] = 1; // tint + w=1
  return d;                                          // 其余（含 12..15、16..59）旧版恒 0
}

/** 旧版 44 槽 uniform 独立参照：能见度模式（setExtinction(2.5e-5, 0.86) + setHeightScaleM(50,33,0.4) + setSkyVeil(0.6,0.22) + CAM）。 */
function referenceVisUniform(): Float32Array {
  const d = new Float32Array(60);
  d[0] = CAM.position.x; d[1] = CAM.position.y; d[2] = CAM.position.z; d[3] = 0.86; // cameraPos.w = maxOpacity
  d[4] = 2.5e-5; d[5] = 0.12; d[6] = 0.35; d[7] = 1;  // σ / heightFalloff / skyTint / 能见度开关
  d[8] = TINT[0]; d[9] = TINT[1]; d[10] = TINT[2]; d[11] = 1;
  d[14] = 0.4; d[15] = 0.6 * (1 - 0.4);               // mist / skyAttenB = skyVeil·(1 − mist)
  d[16] = 1; d[17] = 0; d[18] = 0; d[19] = 50;        // camRight.xyz + H
  d[20] = 0; d[21] = 0; d[22] = 1; d[23] = 0.22;      // camUp.xyz + lift
  d[24] = 0; d[25] = 1; d[26] = 0; d[27] = 33;        // camFwd.xyz + floor
  d[28] = TAN_HALF; d[29] = TAN_HALF / (16 / 9); d[30] = WEATHER_FOG_SKY_E0_RAD; d[31] = 0.6;
  d[32] = 2.5e-5; d[33] = 50; d[34] = 33; d[35] = 1;  // fogFields[0] 单端点
  return d;
}

/** 60 槽逐位相等（Object.is：区分 +0 / −0，f32 舍入后精确比对）。 */
function expectBitsEqual(actual: Float32Array, expected: Float32Array, label = ''): void {
  expect(actual.length, `${label} 长度`).toBe(60);
  for (let i = 0; i < 60; i++) expect(actual[i], `${label} 槽位 ${i}`).toBe(expected[i]);
}

/** 每个用例一个新 context / 一个未激活新 API 的旧路径雾实例。 */
function legacyFx(): { fx: FogEffect; writes: Float32Array[] } {
  const { ctx, writes } = makeWeatherFxCtx();
  const fx = new FogEffect(ctx, { density: 0.14, skyTint: 0.35, tintColor: [...TINT, 1] });
  fx.setScenePosView(null);
  fx.prepare();
  return { fx, writes };
}

/** 能见度模式旧路径雾实例（scatter / flow 均未设）。 */
function visFx(): { fx: FogEffect; writes: Float32Array[] } {
  const { ctx, writes } = makeWeatherFxCtx();
  const fx = new FogEffect(ctx, { density: 0.14, skyTint: 0.35, tintColor: [...TINT, 1] });
  fx.setScenePosView(null);
  fx.prepare();
  fx.setExtinction(2.5e-5, 0.86);
  fx.setHeightScaleM(50, 33, 0.4);
  fx.setSkyVeil(0.6, 0.22);
  fx.updateCamera(CAM);
  return { fx, writes };
}

const SCATTER: FogScatter = { sunDir: [0, 3, 4], sunColor: [1, 0.9, 0.8], gain: 0.1 };
const FLOW: FogFlow = { amplitude: 0.2, windDirDeg: 30, windSpeedMs: 12 };

describe('W5-D1 纯函数：fogHenyeyGreenstein / fogDualPhase（双叶 HG 相函数）', () => {
  const iso = 1 / (4 * Math.PI);

  it('【不变量 / 状态】fogHg：g=0 恒 1/(4π)；球面均值 = 1/(4π)（∫₋₁¹ HG dcos / 2）；已知闭式值（×4π 归一）', () => {
    for (const c of [-1, -0.5, -0.01, 0, 0.25, 0.5, 1]) expect(fogHenyeyGreenstein(c, 0)).toBeCloseTo(iso, 15);
    // 4π·HG 的闭式值：cos=1 → (1+g)/(1−g)²；cos=0 → (1−g²)/(1+g²)^1.5；cos=−1 → (1−g)/(1+g)²
    for (const g of [0.6, -0.3, 0.85, -0.7]) {
      const f = 4 * Math.PI * fogHenyeyGreenstein(1, g);
      const b = 4 * Math.PI * fogHenyeyGreenstein(-1, g);
      expect(f).toBeCloseTo((1 + g) / ((1 - g) * (1 - g)), 11);
      expect(b).toBeCloseTo((1 - g) / ((1 + g) * (1 + g)), 11);
    }
    expect(4 * Math.PI * fogHenyeyGreenstein(1, 0.6)).toBeCloseTo(10, 12); // g = 0.6 的前向峰（×4π 归一）
    // 球面归一（数值积分）：g 取正 / 负 / 0 时 ∫₋₁¹ HG(cos; g) dcos / 2 = 1/(4π)，且处处为有限正数
    for (const g of [0.6, -0.3, 0]) {
      const n = 40000;
      let sum = 0;
      for (let i = 0; i <= n; i++) {
        const c = -1 + (2 * i) / n;
        const w = i === 0 || i === n ? 1 : i % 2 === 1 ? 4 : 2;
        const v = fogHenyeyGreenstein(c, g);
        expect(Number.isFinite(v) && v > 0).toBe(true);
        sum += w * v;
      }
      const mean = (sum * (2 / n) / 3) / 2;
      expect(mean).toBeCloseTo(iso, 7);
    }
  });

  it('【不变量】HG 对称性按定义：HG(−cos; g) = HG(cos; −g)；g>0 前向峰、g<0 后向峰；非有限输入安全', () => {
    for (const g of [0.6, 0.3, -0.3, 0.9]) {
      for (const c of [0, 0.1, 0.5, 0.9, 1, -0.7]) {
        expect(fogHenyeyGreenstein(-c, g), `HG(−${c}, ${g})`).toBeCloseTo(fogHenyeyGreenstein(c, -g), 12);
      }
    }
    expect(fogHenyeyGreenstein(1, 0.6)).toBeGreaterThan(fogHenyeyGreenstein(0, 0.6));
    expect(fogHenyeyGreenstein(0, 0.6)).toBeGreaterThan(fogHenyeyGreenstein(-1, 0.6));
    expect(fogHenyeyGreenstein(-1, -0.3)).toBeGreaterThan(fogHenyeyGreenstein(1, -0.3));
    // 非有限 cos → 按 0；非有限 g → 按 0（各向同性）；cos 越界钳 [−1,1]；g 越界钳 ±0.999（有限正数）
    expect(fogHenyeyGreenstein(Number.NaN, 0.6)).toBeCloseTo(fogHenyeyGreenstein(0, 0.6), 15);
    expect(fogHenyeyGreenstein(Number.NaN, Number.NaN)).toBeCloseTo(iso, 15);
    expect(fogHenyeyGreenstein(5, 0.6)).toBe(fogHenyeyGreenstein(1, 0.6));
    expect(Number.isFinite(fogHenyeyGreenstein(1, 1))).toBe(true);
    expect(Number.isFinite(fogHenyeyGreenstein(-1, -1))).toBe(true);
  });

  it('【状态 / 不变量】fogDualPhase：缺省常数 = 0.6 / −0.3 / 0.25 且与体积云 vcDualPhase 标定值一致；前向 > 侧向 > 后向；归一 4π 后各向同性 = 1', () => {
    expect(FOG_SCATTER_G1).toBe(0.6);
    expect(FOG_SCATTER_G2).toBe(-0.3);
    expect(FOG_SCATTER_MIX).toBe(0.25);
    // 读源码字面值对账：体积云标定 phaseG1 / phaseG2 / phaseMix 与雾的 FOG_SCATTER_* 同值，vcDualPhase 同式
    const srcRoot = join(__dirname, '../..');
    const vcSrc = readFileSync(join(srcRoot, 'src/effect/VolumetricClouds.ts'), 'utf8');
    const literal = (key: string): number => {
      const m = new RegExp(`${key}:\\s*(-?[0-9.]+)`).exec(vcSrc);
      expect(m, `VolumetricClouds.ts 缺 ${key}`).not.toBeNull();
      return Number(m![1]);
    };
    expect(FOG_SCATTER_G1).toBe(literal('phaseG1'));
    expect(FOG_SCATTER_G2).toBe(literal('phaseG2'));
    expect(FOG_SCATTER_MIX).toBe(literal('phaseMix'));
    const vcShaderSrc = readFileSync(join(srcRoot, 'src/shaders/VolumetricCloudShader.ts'), 'utf8');
    expect(vcShaderSrc).toContain('return mix(vcHg(cosT, vc.phaseCfg.x), vcHg(cosT, vc.phaseCfg.y), vc.phaseCfg.z);');
    expect(WEATHER_FX_SHADER).toContain('return mix(fogHg(cosT, g1), fogHg(cosT, g2), phaseMix);');
    expect(WEATHER_FX_SHADER).toContain('return (1.0 - g2) / (4.0 * FOG_PI * pow(max(1.0 + g2 - 2.0 * g * cosT, 1e-4), 1.5));');
    // 缺省参数 = 显式 (0.6, −0.3, 0.25) = 手算 mix
    for (const c of [-1, -0.3, 0, 0.4, 1]) {
      const want = 0.75 * fogHenyeyGreenstein(c, 0.6) + 0.25 * fogHenyeyGreenstein(c, -0.3);
      expect(fogDualPhase(c)).toBeCloseTo(want, 15);
      expect(fogDualPhase(c, 0.6, -0.3, 0.25)).toBeCloseTo(want, 15);
    }
    // 4π 归一（各向同性 = 1）：前向峰 ≈ 7.604、后向峰 ≈ 0.780、侧向谷 ≈ 0.503；前向 > 后向 > 侧向，处处为正
    const fwd = FOG_SCATTER_PHASE_NORM * fogDualPhase(1);
    const side = FOG_SCATTER_PHASE_NORM * fogDualPhase(0);
    const back = FOG_SCATTER_PHASE_NORM * fogDualPhase(-1);
    expect(FOG_SCATTER_PHASE_NORM).toBeCloseTo(12.566370614359172, 12);
    expect(fwd).toBeCloseTo(7.5 + 0.25 * (0.7 / 1.69), 12); // 0.75·10 + 0.25·(0.7/1.69) = 7.603550295857988
    expect(fwd).toBeCloseTo(7.603550295857988, 12);
    expect(side).toBeCloseTo(0.5025582, 5);
    expect(back).toBeCloseTo(0.7804528, 6);
    expect(fwd).toBeGreaterThan(back); // 前向 > 后向（朝阳看雾最亮）
    expect(back).toBeGreaterThan(side); // 后向叶 g2 = −0.3 在背阳侧抬出一层柔光，侧向（90°）是谷
    expect(side).toBeGreaterThan(0);
    // 各向同性极限：g1 = g2 = 0 → 4π·phase 恒 1
    for (const c of [-1, 0, 0.5, 1]) expect(FOG_SCATTER_PHASE_NORM * fogDualPhase(c, 0, 0, 0.25)).toBeCloseTo(1, 12);
    // 对称性：fogDualPhase(−cos; g1, g2, m) = fogDualPhase(cos; −g1, −g2, m)（HG 定义推得）
    for (const c of [-0.9, -0.2, 0.1, 0.7]) {
      expect(fogDualPhase(-c)).toBeCloseTo(fogDualPhase(c, -FOG_SCATTER_G1, -FOG_SCATTER_G2, FOG_SCATTER_MIX), 13);
    }
    // 混合权重：mix=0 → 纯 g1 叶；mix=1 → 纯 g2 叶；越界钳 [0,1]；非有限按缺省 0.25
    expect(fogDualPhase(0.3, 0.6, -0.3, 0)).toBeCloseTo(fogHenyeyGreenstein(0.3, 0.6), 15);
    expect(fogDualPhase(0.3, 0.6, -0.3, 1)).toBeCloseTo(fogHenyeyGreenstein(0.3, -0.3), 15);
    expect(fogDualPhase(0.3, 0.6, -0.3, 5)).toBeCloseTo(fogDualPhase(0.3, 0.6, -0.3, 1), 15);
    expect(fogDualPhase(0.3, 0.6, -0.3, -2)).toBeCloseTo(fogDualPhase(0.3, 0.6, -0.3, 0), 15);
    expect(fogDualPhase(0.3, 0.6, -0.3, Number.NaN)).toBeCloseTo(fogDualPhase(0.3), 15);
    // 非有限 cos 按 0
    expect(fogDualPhase(Number.NaN)).toBeCloseTo(fogDualPhase(0), 15);
  });
});

describe('W5-D1 纯函数：fogFlowOffsetM（风平流位移，米）', () => {
  it('【状态 / 不变量】吹向方位角（真北 0° 顺时针）：0°→北、90°→东、180°→南、270°→西、45°→东北各半；大小 = 风速·时间', () => {
    const t = 10, v = 7, d = v * t;
    const n = fogFlowOffsetM(0, v, t);
    expect(n.northM).toBeCloseTo(d, 9); expect(n.eastM).toBeCloseTo(0, 12);
    const e = fogFlowOffsetM(90, v, t);
    expect(e.eastM).toBeCloseTo(d, 9); expect(e.northM).toBeCloseTo(0, 12);
    const s = fogFlowOffsetM(180, v, t);
    expect(s.northM).toBeCloseTo(-d, 9); expect(s.eastM).toBeCloseTo(0, 12);
    const w = fogFlowOffsetM(270, v, t);
    expect(w.eastM).toBeCloseTo(-d, 9); expect(w.northM).toBeCloseTo(0, 12);
    const ne = fogFlowOffsetM(45, v, t);
    expect(ne.eastM).toBeCloseTo(d / Math.SQRT2, 9); expect(ne.northM).toBeCloseTo(d / Math.SQRT2, 9);
    for (const dir of [0, 30, 45, 123.4, 225, 300, 359]) {
      const o = fogFlowOffsetM(dir, v, t);
      expect(Math.hypot(o.eastM, o.northM)).toBeCloseTo(d, 7);
      const deg = ((Math.atan2(o.eastM, o.northM) * 180 / Math.PI) + 360) % 360;
      expect(deg).toBeCloseTo(dir, 8); // 方向 = 吹向（真北顺时针；atan2 的负角归一到 [0,360)）
    }
    // 方位角周期 360°（含负角 / 超过一圈）
    const a = fogFlowOffsetM(30, v, t);
    for (const k of [390, 750, -330, -690]) {
      const o = fogFlowOffsetM(k, v, t);
      expect(o.eastM).toBeCloseTo(a.eastM, 9); expect(o.northM).toBeCloseTo(a.northM, 9);
    }
  });

  it('【转移 / 活性】时间单调、匀速；位移对时间可加（o(t+Δt) − o(t) = o(Δt)）；对风速线性；t=0 → 零位移', () => {
    const zero = fogFlowOffsetM(37, 9, 0);
    expect(zero.eastM).toBe(0); expect(zero.northM).toBe(0);
    for (const dir of [0, 60, 135, 250]) {
      const v = 8;
      let prevMag = -1;
      for (const t of [0, 0.5, 1, 5, 60, 3600]) {
        const o = fogFlowOffsetM(dir, v, t);
        const mag = Math.hypot(o.eastM, o.northM);
        expect(mag).toBeGreaterThanOrEqual(prevMag);
        expect(mag).toBeCloseTo(v * t, 7);
        prevMag = mag;
      }
      // 匀速：相邻 Δt = 0.5 s 的位移增量恒定（t = 2 → 2.5 与 t = 10 → 10.5 相同），且 = v·Δt·(sin, cos)
      const o1 = fogFlowOffsetM(dir, v, 2), o2 = fogFlowOffsetM(dir, v, 2.5);
      const o3 = fogFlowOffsetM(dir, v, 10), o4 = fogFlowOffsetM(dir, v, 10.5);
      const rad = dir * Math.PI / 180;
      expect(o2.eastM - o1.eastM).toBeCloseTo(o4.eastM - o3.eastM, 10);
      expect(o2.northM - o1.northM).toBeCloseTo(o4.northM - o3.northM, 10);
      expect(o2.eastM - o1.eastM).toBeCloseTo(v * 0.5 * Math.sin(rad), 10);
      expect(o2.northM - o1.northM).toBeCloseTo(v * 0.5 * Math.cos(rad), 10);
      // 可加性：o(10) − o(2) = o(8)
      expect(o3.eastM - o1.eastM).toBeCloseTo(fogFlowOffsetM(dir, v, 8).eastM, 9);
      expect(o3.northM - o1.northM).toBeCloseTo(fogFlowOffsetM(dir, v, 8).northM, 9);
      // 对风速线性
      expect(fogFlowOffsetM(dir, 2 * v, 6).eastM).toBeCloseTo(2 * fogFlowOffsetM(dir, v, 6).eastM, 9);
      expect(fogFlowOffsetM(dir, 2 * v, 6).northM).toBeCloseTo(2 * fogFlowOffsetM(dir, v, 6).northM, 9);
    }
  });

  it('【前置条件 / 后置条件】负时间 / 负风速 / 非有限 → 按 0 安全退化（结果有限、无 NaN）', () => {
    expect(fogFlowOffsetM(90, 10, -5)).toEqual({ eastM: 0, northM: 0 });
    expect(fogFlowOffsetM(90, -10, 5)).toEqual({ eastM: 0, northM: 0 });
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(fogFlowOffsetM(90, 10, bad)).toEqual({ eastM: 0, northM: 0 });
      expect(fogFlowOffsetM(90, bad, 5)).toEqual({ eastM: 0, northM: 0 });
    }
    const badDir = fogFlowOffsetM(Number.NaN, 10, 1);
    expect(badDir.eastM).toBeCloseTo(0, 12); expect(badDir.northM).toBeCloseTo(10, 12);
    expect(fogFlowOffsetM(30, 10, 0.25).eastM).toBeCloseTo(1.25, 12); // d = 2.5 m；东分量 = 2.5·sin30° = 1.25
    expect(Number.isFinite(fogFlowOffsetM(Number.NaN, Number.NaN, Number.NaN).northM)).toBe(true);
  });
});

function stubGpuEnums(): void {
  const g = globalThis as unknown as Record<string, unknown>;
  g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
  g.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
  g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
}

describe('W5-D1 FogEffect：零回归（未调用新 API → 前 44 槽 = 旧快照逐位，后 16 槽全 0）', () => {
  beforeAll(stubGpuEnums);

  it('【状态 / 不变量】缺省：scatter = flow = null、flowTimeSec = 0；旧 density 路径 60 槽逐位 = 旧快照（后 16 槽 0）', () => {
    const { fx, writes } = legacyFx();
    expect(fx.scatter).toBeNull();
    expect(fx.flow).toBeNull();
    expect(fx.flowTimeSec).toBe(0);
    run(fx);
    expectBitsEqual(writes[0], referenceLegacyUniform(), 'legacy 缺省');
    for (let i = 44; i < 60; i++) expect(writes[0][i]).toBe(0);
  });

  it('【状态 / 不变量】能见度模式：60 槽逐位 = 旧快照（前 44 槽只由旧字段决定，44..59 全 0）', () => {
    const { fx, writes } = visFx();
    run(fx);
    expectBitsEqual(writes[0], referenceVisUniform(), 'vis 缺省');
    for (let i = 44; i < 60; i++) expect(writes[0][i]).toBe(0);
  });

  it('【状态 / 不变量】只调 setFlowTime / setScatter(null) / setFlow(null) / setFlow({amplitude:0}) / setScatter({gain:0})：仍是旧快照', () => {
    const { fx, writes } = visFx();
    fx.setFlowTime(123.5);
    fx.setScatter(null);
    fx.setFlow(null);
    fx.setFlow({ amplitude: 0, windDirDeg: 90, windSpeedMs: 10 });
    expect(fx.flow).toBeNull();
    expect(fx.flowTimeSec).toBe(123.5); // 流时间独立于 flow 开关
    run(fx);
    expectBitsEqual(writes[0], referenceVisUniform(), '只设流时间 / 置空');
    fx.setScatter({ sunDir: [1, 0, 0], sunColor: [1, 1, 1], gain: 0 });
    expect(fx.scatter).toBeNull();
    fx.setFlow({ amplitude: -0.3, windDirDeg: 90, windSpeedMs: 10 });
    expect(fx.flow).toBeNull();
    run(fx);
    expectBitsEqual(writes[1], referenceVisUniform(), 'gain=0 / 负幅度');
  });
});

describe('W5-D1 FogEffect：setScatter（太阳内散射槽位 44..55）', () => {
  beforeAll(stubGpuEnums);

  it('【状态 / 转移 / 后置条件】setScatter 写入 fogScatter / fogSunCol / fogPhase；前 44 槽与未激活时逐位相同；下一次 execute 生效', () => {
    const { fx, writes } = visFx();
    run(fx);
    const base = new Float32Array(writes[0]);
    fx.setScatter(SCATTER); // sunDir = [0, 3, 4] 非单位 → 归一 [0, 0.6, 0.8]
    expect(fx.scatter).toEqual({ sunDir: [0, 0.6, 0.8], sunColor: [1, 0.9, 0.8], gain: 0.1 });
    run(fx);
    const w = writes[1];
    for (let i = 0; i < 44; i++) expect(w[i], `旧槽位 ${i}`).toBe(base[i]);
    expect([w[44], w[45], w[46], w[47]]).toEqual([0, Math.fround(0.6), Math.fround(0.8), Math.fround(0.1)]);
    expect([w[48], w[49], w[50], w[51]]).toEqual([1, Math.fround(0.9), Math.fround(0.8), 0]);
    expect([w[52], w[53], w[54], w[55]]).toEqual([Math.fround(0.6), Math.fround(-0.3), Math.fround(0.25), 0]);
    for (let i = 56; i < 60; i++) expect(w[i], `flow 槽位 ${i}`).toBe(0);
    // 常量与着色器同值：FOG_SCATTER_G1/G2/MIX 被写进 fogPhase（x/y/z），w 保留 0；sunCol.w 保留 0
    expect([w[52], w[53], w[54]]).toEqual([Math.fround(FOG_SCATTER_G1), Math.fround(FOG_SCATTER_G2), Math.fround(FOG_SCATTER_MIX)]);
    // 同值幂等：再设一次 → uniform 逐位相同（旧槽位也不动）
    fx.setScatter(SCATTER);
    run(fx);
    expectBitsEqual(writes[2], writes[1], '幂等');
    // execute 的 time 参数与内散射无关：换 time 仍是同一份 uniform
    run(fx, 99.25);
    expectBitsEqual(writes[3], writes[1], 'time 无关');
  });

  it('【状态 / 不变量】getter 返回净化后的副本（外部改动不影响实例）；非单位方向归一化；sunColor 线性通道净化（负→0、非有限→0、上限 64）；gain 上限 64', () => {
    const { fx } = visFx();
    fx.setScatter({ sunDir: [3, 0, 4], sunColor: [-1, Number.NaN, 100], gain: 0.2 });
    const s = fx.scatter!;
    expect(s.sunDir[0]).toBeCloseTo(0.6, 12);
    expect(s.sunDir[1]).toBe(0);
    expect(s.sunDir[2]).toBeCloseTo(0.8, 12);
    expect(s.sunColor).toEqual([0, 0, 64]);
    expect(s.gain).toBe(0.2);
    (s.sunDir as number[])[0] = 99;
    (s.sunColor as number[])[1] = 99;
    s.gain = 99;
    expect(fx.scatter!.sunDir[0]).toBeCloseTo(0.6, 12);
    expect(fx.scatter!.sunColor[1]).toBe(0);
    expect(fx.scatter!.gain).toBe(0.2);
    fx.setScatter({ sunDir: [0, 2, 0], sunColor: [1, 1, 1], gain: 1e9 });
    expect(fx.scatter!.gain).toBe(64);
    expect(fx.scatter!.sunDir).toEqual([0, 1, 0]);
  });

  it('【前置条件】非法输入 → 关闭（getter null 且槽位 44..55 清零）：null / undefined / gain ≤ 0 / 非有限 gain / 零方向 / 非有限方向', () => {
    const { fx, writes } = visFx();
    fx.setScatter(SCATTER);
    run(fx);
    expect(writes[0][47]).toBe(Math.fround(0.1));
    const bads: unknown[] = [
      null, undefined,
      { sunDir: [0, 3, 4], sunColor: [1, 1, 1], gain: 0 },
      { sunDir: [0, 3, 4], sunColor: [1, 1, 1], gain: -0.5 },
      { sunDir: [0, 3, 4], sunColor: [1, 1, 1], gain: Number.NaN },
      { sunDir: [0, 3, 4], sunColor: [1, 1, 1], gain: Number.POSITIVE_INFINITY },
      { sunDir: [0, 0, 0], sunColor: [1, 1, 1], gain: 0.1 },
      { sunDir: [Number.NaN, 1, 0], sunColor: [1, 1, 1], gain: 0.1 },
      { sunDir: [Number.POSITIVE_INFINITY, 0, 0], sunColor: [1, 1, 1], gain: 0.1 },
    ];
    for (const bad of bads) {
      fx.setScatter(SCATTER);
      fx.setScatter(bad as FogScatter | null);
      expect(fx.scatter, `非法散射 ${String(bad)}`).toBeNull();
    }
    run(fx);
    expectBitsEqual(writes[1], referenceVisUniform(), '关闭后回缺省');
  });

  it('【转移 / 后置条件 / 活性】激发后 setScatter(null) → 回缺省（前 44 槽逐位 = 旧快照、散射槽清零）；可再次开启；setScatter(null) 清不掉 flow（两者独立）', () => {
    const { fx, writes } = visFx();
    run(fx);
    const base = new Float32Array(writes[0]);
    fx.setScatter(SCATTER);
    fx.setFlow(FLOW);
    fx.setFlowTime(4);
    run(fx);
    expect(writes[1][47]).toBe(Math.fround(0.1));
    expect(writes[1][59]).toBe(Math.fround(0.2));
    fx.setScatter(null);
    expect(fx.scatter).toBeNull();
    expect(fx.flow).toEqual(FLOW);
    run(fx);
    for (let i = 0; i < 44; i++) expect(writes[2][i], `旧槽位 ${i}`).toBe(base[i]);
    for (let i = 44; i < 56; i++) expect(writes[2][i], `散射槽 ${i}`).toBe(0);
    // flow 槽仍在：dir 30°、speed 12、t = 4 → d = 48 → east = 48·sin30° = 24，north = 48·cos30°
    expect(writes[2][56]).toBeCloseTo(Math.fround(48 * Math.sin(Math.PI / 6)), 4);
    expect(writes[2][57]).toBeCloseTo(Math.fround(48 * Math.cos(Math.PI / 6)), 4);
    expect(writes[2][58]).toBe(4);
    expect(writes[2][59]).toBe(Math.fround(0.2));
    // 再开启（同值幂等）→ 与第一次激活的 60 槽逐位相同
    fx.setScatter(SCATTER);
    run(fx);
    expectBitsEqual(writes[3], writes[1], '再次开启');
  });
});

describe('W5-D1 FogEffect：setFlow / setFlowTime（流动噪声槽位 56..59）', () => {
  beforeAll(stubGpuEnums);

  it('【状态 / 转移 / 后置条件】setFlow + setFlowTime 写入 fogFlow = [东移, 北移, 时间, 幅度]；前 44 槽与未激活时逐位相同；下一次 execute 生效', () => {
    const { fx, writes } = visFx();
    run(fx);
    const base = new Float32Array(writes[0]);
    fx.setFlow(FLOW); // dir 30°、speed 12、amp 0.2；t 缺省 0
    expect(fx.flow).toEqual(FLOW);
    run(fx);
    let w = writes[1];
    for (let i = 0; i < 44; i++) expect(w[i], `旧槽位 ${i}`).toBe(base[i]);
    for (let i = 44; i < 56; i++) expect(w[i], `散射槽 ${i}`).toBe(0);
    expect([w[56], w[57], w[58], w[59]]).toEqual([0, 0, 0, Math.fround(0.2)]);
    // t = 5 → d = 60 m：east = 60·sin30° = 30，north = 60·cos30° ≈ 51.9615
    fx.setFlowTime(5);
    expect(fx.flowTimeSec).toBe(5);
    run(fx);
    w = writes[2];
    for (let i = 0; i < 56; i++) expect(w[i], `槽位 ${i}`).toBe(base[i]);
    expect(w[56]).toBeCloseTo(Math.fround(30), 5);
    expect(w[57]).toBeCloseTo(Math.fround(60 * Math.cos(Math.PI / 6)), 4);
    expect(w[58]).toBe(5);
    expect(w[59]).toBe(Math.fround(0.2));
    // time 再推进 → 位移沿风（东 / 北）增大且方向不变；execute 的 time 参数不参与
    fx.setFlowTime(10);
    run(fx, 77.7);
    w = writes[3];
    expect(w[56]).toBeCloseTo(Math.fround(60), 4);   // 120·sin30° = 60
    expect(w[57]).toBeCloseTo(Math.fround(120 * Math.cos(Math.PI / 6)), 3);
    expect(w[58]).toBe(10);
    run(fx, 3);
    expectBitsEqual(writes[4], writes[3], 'execute time 不影响');
    // 同值幂等（{...FLOW} 新对象同值）
    fx.setFlow({ ...FLOW });
    run(fx, 77.7);
    expectBitsEqual(writes[5], writes[3], '幂等');
  });

  it('【前置条件】setFlow 净化：amplitude 钳 [0, 0.25]；windDirDeg 归一 [0, 360)；windSpeedMs 负 / 非有限 → 0；amplitude ≤ 0 / 非有限 → 关闭', () => {
    const { fx } = visFx();
    fx.setFlow({ amplitude: 0.9, windDirDeg: -90, windSpeedMs: 10 });
    expect(fx.flow).toEqual({ amplitude: FOG_NOISE_MAX_AMP, windDirDeg: 270, windSpeedMs: 10 });
    expect(FOG_NOISE_MAX_AMP).toBe(0.25);
    fx.setFlow({ amplitude: 0.1, windDirDeg: 720 + 30, windSpeedMs: -5 });
    expect(fx.flow).toEqual({ amplitude: 0.1, windDirDeg: 30, windSpeedMs: 0 });
    fx.setFlow({ amplitude: 0.1, windDirDeg: 360, windSpeedMs: Number.NaN });
    expect(fx.flow).toEqual({ amplitude: 0.1, windDirDeg: 0, windSpeedMs: 0 });
    fx.setFlow({ amplitude: 0.1, windDirDeg: Number.NaN, windSpeedMs: 3 });
    expect(fx.flow).toEqual({ amplitude: 0.1, windDirDeg: 0, windSpeedMs: 3 });
    const f = fx.flow!;
    f.amplitude = 9; f.windDirDeg = 9; f.windSpeedMs = 9;
    expect(fx.flow).toEqual({ amplitude: 0.1, windDirDeg: 0, windSpeedMs: 3 }); // getter 返回副本
    const bads: unknown[] = [
      null, undefined,
      { amplitude: 0, windDirDeg: 90, windSpeedMs: 5 },
      { amplitude: -0.2, windDirDeg: 90, windSpeedMs: 5 },
      { amplitude: Number.NaN, windDirDeg: 90, windSpeedMs: 5 },
      { amplitude: Number.POSITIVE_INFINITY, windDirDeg: 90, windSpeedMs: 5 },
    ];
    for (const bad of bads) {
      fx.setFlow(FLOW);
      fx.setFlow(bad as FogFlow | null);
      expect(fx.flow, `非法流动 ${String(bad)}`).toBeNull();
    }
  });

  it('【前置条件 / 活性】setFlowTime：非有限忽略并保留原值；负值按 0；同值幂等；推进单调反映到 uniform 位移', () => {
    const { fx, writes } = visFx();
    fx.setFlow(FLOW);
    fx.setFlowTime(7.5);
    expect(fx.flowTimeSec).toBe(7.5);
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, undefined, null, '3', {}] as unknown as number[]) {
      fx.setFlowTime(bad);
      expect(fx.flowTimeSec, `非法时间 ${String(bad)}`).toBe(7.5);
    }
    fx.setFlowTime(-4);
    expect(fx.flowTimeSec).toBe(0);
    fx.setFlowTime(0);
    expect(fx.flowTimeSec).toBe(0);
    fx.setFlowTime(2);
    run(fx);
    const a = new Float32Array(writes[0]);
    expect(a[58]).toBe(2);
    fx.setFlowTime(2);
    run(fx);
    expectBitsEqual(writes[1], a, '同值幂等');
  });
});

describe('W5-D1 FogEffect：状态正交性（模式切换不复位）/ 旧 density 路径激活 / destroy / LightningEffect 安全', () => {
  beforeAll(stubGpuEnums);

  it('【转移 / 不变量】setExtinction / setFogFields / setVisibilityM / setHeightScaleM / setMaxOpacity / setSkyVeil / setSkyVeilE0 / setColor / setSkyTint / setParams / setDensity 都不清 scatter / flow / flowTime', () => {
    const { fx } = visFx();
    fx.setScatter(SCATTER);
    fx.setFlow(FLOW);
    fx.setFlowTime(3.25);
    const keep = (label: string) => {
      expect(fx.scatter, `${label}: scatter`).toEqual({ sunDir: [0, 0.6, 0.8], sunColor: [1, 0.9, 0.8], gain: 0.1 });
      expect(fx.flow, `${label}: flow`).toEqual(FLOW);
      expect(fx.flowTimeSec, `${label}: flowTimeSec`).toBe(3.25);
    };
    fx.setExtinction(3e-5, 0.9); keep('setExtinction');
    fx.setFogFields([{ sigma: 2e-5, heightM: 100, floorAltM: 10, weight: 1 }], 0.8, 0.3); keep('setFogFields');
    fx.setExtinction(2.5e-5, 0.86); keep('setExtinction#2');
    fx.setVisibilityM(4000); keep('setVisibilityM');
    fx.setHeightScaleM(50, 33, 0.4); keep('setHeightScaleM');
    fx.setMaxOpacity(0.5); keep('setMaxOpacity');
    fx.setSkyVeil(0.6, 0.1); keep('setSkyVeil');
    fx.setSkyVeilE0(0.075); keep('setSkyVeilE0');
    fx.setColor([0.1, 0.2, 0.3]); keep('setColor');
    fx.setSkyTint(0.3); keep('setSkyTint');
    fx.setParams({ density: 0.2 }); keep('setParams');
    fx.setDensity(0.15); keep('setDensity');
  });

  it('【转移 / 后置条件】旧 density 路径激活新 API：只多写相机基 16..26 与 tanHalfFov 28、29（E0 / skyVeil 30、31 仍 0）；关闭后 60 槽逐位回旧快照', () => {
    const { fx, writes } = legacyFx();
    run(fx);
    expectBitsEqual(writes[0], referenceLegacyUniform(), 'legacy 缺省');
    fx.updateCamera(CAM);
    fx.setScatter(SCATTER);
    fx.setFlow({ amplitude: 0.2, windDirDeg: 0, windSpeedMs: 10 });
    fx.setFlowTime(2);
    run(fx);
    const w = writes[1];
    const want = referenceLegacyUniform();
    // 旧槽位：0..3 = 相机位置 + maxOpacity 0（旧 execute 在两种模式下都写 cameraPos.xyz）；4..15、30..43 逐位不变；
    // 16..26 = 相机基；28、29 = tanHalfFov；19 / 23 / 27 / 30 / 31 仍 0
    expect([w[0], w[1], w[2], w[3]]).toEqual([0, 0, 1, 0]);
    for (let i = 4; i < 16; i++) expect(w[i], `槽位 ${i}`).toBe(want[i]);
    expect([w[16], w[17], w[18]]).toEqual([1, 0, 0]);   // camRight = cross(fwd, up)
    expect([w[20], w[21], w[22]]).toEqual([0, 0, 1]);   // camUp
    expect([w[24], w[25], w[26]]).toEqual([0, 1, 0]);   // camFwd
    expect([w[19], w[23], w[27], w[30], w[31]]).toEqual([0, 0, 0, 0, 0]);
    expect(w[28]).toBe(Math.fround(TAN_HALF));
    expect(w[29]).toBe(Math.fround(TAN_HALF / (16 / 9)));
    for (let i = 32; i < 44; i++) expect(w[i], `槽位 ${i}`).toBe(want[i]);
    // 新槽 44..59 照常写入（散射 + 流动）
    expect(w[47]).toBe(Math.fround(0.1));
    expect([w[56], w[57], w[58], w[59]]).toEqual([0, Math.fround(20), 2, Math.fround(0.2)]);
    // 关闭新 API → 旧 density 路径回旧快照（cameraPos.xyz 照旧写、相机基 16..26 / 28、29 不再写、新槽 16 个全 0）
    fx.setScatter(null);
    fx.setFlow(null);
    run(fx);
    const wantCam = referenceLegacyUniform();
    wantCam[0] = CAM.position.x; wantCam[1] = CAM.position.y; wantCam[2] = CAM.position.z;
    expectBitsEqual(writes[2], wantCam, '关闭后');
  });

  it('【后置条件 / 活性】destroy 幂等；destroy 后 execute 不写 uniform（活性终止），读数是纯 CPU 字段仍可读', () => {
    const { fx, writes } = visFx();
    fx.setScatter(SCATTER);
    fx.setFlow(FLOW);
    fx.setFlowTime(1);
    fx.destroy();
    fx.destroy();
    expect(fx.scatter).toEqual({ sunDir: [0, 0.6, 0.8], sunColor: [1, 0.9, 0.8], gain: 0.1 });
    expect(fx.flow).toEqual(FLOW);
    expect(fx.flowTimeSec).toBe(1);
    run(fx);
    expect(writes).toHaveLength(0);
  });

  it('【不变量】LightningEffect 共享 60 槽 UBO：写满 60 槽且 44..59 恒 0（散射 / 流动槽不被闪电污染）；onStrike 仍只在主击、默认包络与闪白公式不变', () => {
    const { ctx, writes } = makeWeatherFxCtx();
    const hits: number[] = [];
    const le = new LightningEffect(ctx, { intensity: 1, doubleStrikeChance: 1 }, () => 0);
    expect(le.envelope).toEqual({ attack: 0.02, decay: 0.08, afterglow: 0.5 });
    le.onStrike = (s: number) => { hits.push(s); };
    le.strike(1);
    le.step(0.02); // 到峰值
    le.execute(makeWeatherFxEncoder(), TARGET, 0);
    expect(writes[0].length).toBe(60);
    expect(writes[0][4]).toBeCloseTo(1, 6); // envelope(attack) = 1 × intensity 1 × scale 1
    expect(writes[0][8]).toBeCloseTo(Math.fround(0.85), 6);
    for (let i = 0; i < 60; i++) if (i !== 4 && i !== 8 && i !== 9 && i !== 10) expect(writes[0][i], `闪电槽位 ${i}`).toBe(0);
    expect(hits).toEqual([1]);
    le.step(0.02 + 2 * 0.08); // 双闪第二击：不重置 _strikeScale 之外不重复通知 onStrike
    expect(hits).toEqual([1]);
  });
});

/** 去 WGSL 注释（块注释与行注释）后只剩代码：保留字 / 三元 / 标识符检查都在代码上做，避免注释里的英文误报。 */
function stripWgslComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/\/\/[^\n]*/g, ' ');
}
/** 从 `start` 起第一个 `{` 的配对 `}` 之后的下标（供门控块 / 函数体切片）。 */
function braceEnd(src: string, start: number): number {
  const open = src.indexOf('{', start);
  let depth = 0;
  for (let i = open; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}') {
      depth--;
      if (depth === 0) return i + 1;
    }
  }
  throw new Error('WGSL 大括号不配对');
}
/** 从 `start` 起第一个 `{` 的配对 `}` 之间（不含两端大括号）的源码。 */
function braceBlock(src: string, start: number): string {
  const open = src.indexOf('{', start);
  return src.slice(open + 1, braceEnd(src, start) - 1);
}
/** 把 [start, end) 区间替换成空格（保持长度与换行；用于「挖掉门控块后看剩余代码」）。 */
function blankRange(src: string, start: number, end: number): string {
  return src.slice(0, start) + src.slice(start, end).replace(/[^\n]/g, ' ') + src.slice(end);
}
/** 所有 `needle` 出现处的配对块内容（按出现顺序）。 */
function gatedBlocks(src: string, needle: string): string[] {
  const out: string[] = [];
  for (let from = 0; ;) {
    const i = src.indexOf(needle, from);
    if (i < 0) return out;
    out.push(braceBlock(src, i));
    from = i + needle.length;
  }
}
/** TS 数值 → WGSL f32 字面量写法（整数补 .0，其余 String(n)）。 */
function wgslLit(n: number): string {
  return Number.isInteger(n) ? n.toFixed(1) : String(n);
}

describe('W5-D1 WGSL 文本守卫（旧分支原文逐字保留 / 新项全部由新槽门控 / 无三元 / 无保留字 / uniform 全 vec4）', () => {
  const wgsl = WEATHER_FX_SHADER;
  const code = stripWgslComments(wgsl);

  it('【不变量】旧分支原文逐字仍在且顺序不变（旧 density → 能见度 → 天空 → 旧 return）；fs_lightning 一字未动', () => {
    for (const line of [
      'factor = 1.0 - exp(-density * 3e-5 * dist * exp(-falloff * h));',
      'if (u.params.w > 0.5) {',
      'factor = 1.0 - exp(-sigmaLocal * dist);',
      'factor = min(factor, clamp(u.cameraPos.w, 0.0, 1.0));',
      'let a = factor * (1.0 - 0.6 * heightMix);',
      '} else if (u.params.w > 0.5 && u.camFov.w >= 0.0) {',
      'let veilA = clamp(u.camFov.w, 0.0, 1.0);',
      'let veilB = clamp(u.viewport.w, 0.0, 1.0);',
      'let kExp = 0.75 * (1.0 - exp(-elev / max(u.camFov.z, 1e-6)));',
      'let veil = clamp(veilA - veilB * kExp, 0.0, 1.0);',
      'skyAlpha = min(veil + lift, 1.0);',
      'fogFields : array<vec4<f32>, 3>,',
      'fn fogAltM(p : vec3<f32>) -> f32 {',
      'fn fogLayerG(h : f32, floorAlt : f32, layerH : f32) -> f32 {',
      'fn fogLayerDelta(hPix : f32, hCam : f32, floorAlt : f32, layerH : f32) -> f32 {',
      'fn fogFieldSigma(f : vec4<f32>, hPix : f32, hCam : f32, dh : f32) -> f32 {',
      'sigmaLocal = (fogFieldSigma(f0, hPix, hCam, dh) + fogFieldSigma(f1, hPix, hCam, dh)',
      '+ fogFieldSigma(f2, hPix, hCam, dh)) / wSum;',
      's = f.x * fogLayerDelta(hPix, hCam, f.z, f.y) / dh;',
      'fn fs_lightning(in : VSOut) -> @location(0) vec4<f32> {',
      'let e = u.params.x;',
      'return vec4<f32>(u.tint.rgb * e, e);',
    ]) expect(wgsl, `旧 WGSL 行丢失：${line}`).toContain(line);
    // 旧输出两条 return 仍逐字存在（新分支只是插在它们前面、旧路径原样可达）
    expect(wgsl).toContain('return vec4<f32>(u.tint.rgb * skyAlpha, skyAlpha);');
    expect(wgsl).toContain('return vec4<f32>(u.tint.rgb * a, a);');
    expect(wgsl.indexOf('factor = 1.0 - exp(-density * 3e-5 * dist * exp(-falloff * h));'))
      .toBeLessThan(wgsl.indexOf('if (u.params.w > 0.5) {'));
    expect(wgsl.indexOf('if (u.params.w > 0.5) {')).toBeLessThan(wgsl.indexOf('factor = 1.0 - exp(-sigmaLocal * dist);'));
    expect(wgsl.indexOf('factor = 1.0 - exp(-sigmaLocal * dist);')).toBeLessThan(wgsl.indexOf('let a = factor * (1.0 - 0.6 * heightMix);'));
    // fs_lightning 函数体与引入前逐字相同（闪电行为不变）
    expect(braceBlock(wgsl, wgsl.indexOf('fn fs_lightning('))).toBe('\n  // 全屏加性闪白：rgb 已乘包络（premultiplied），a 供 one-blend。\n  let e = u.params.x;\n  return vec4<f32>(u.tint.rgb * e, e);\n');
  });

  it('【不变量】新项全部由新槽门控：fs_fog 里散射 3 处 / 流动 1 处门控；挖掉门控块与 fogScatterTint 后剩余代码不再引用任何新槽', () => {
    const scatterGates = gatedBlocks(wgsl, 'if (u.fogScatter.w > 0.0) {');
    expect(scatterGates).toHaveLength(3);
    // ① 天空分支：视线 dv · sunDir → fogScatterTint
    expect(scatterGates[0]).toContain('dot(dv, u.fogScatter.xyz)');
    expect(scatterGates[0]).toContain('skyGlow = fogScatterTint(cosS);');
    // ② 天空输出：与旧式同构 —— (tint + skyGlow) 乘 skyAlpha
    expect(scatterGates[1]).toContain('(u.tint.rgb + skyGlow) * skyAlpha');
    // ③ 地形输出：同一视线方向 helper → 同一个 fogScatterTint → (tint + sunAdd) 乘 a
    expect(scatterGates[2]).toContain('fogViewDir(in.uv, wp.xyz)');
    expect(scatterGates[2]).toContain('dot(viewDir, u.fogScatter.xyz)');
    expect(scatterGates[2]).toContain('(u.tint.rgb + fogScatterTint(cosS)) * a');
    const flowGates = gatedBlocks(wgsl, 'if (u.fogFlow.w > 0.0) {');
    expect(flowGates).toHaveLength(1);
    expect(flowGates[0]).toContain('fogFlowMul(wp.xyz * 6378137.0, footM, u.fogFlow.xyz, u.fogFlow.w)');
    expect(flowGates[0]).toContain('factor = 1.0 - pow(clamp(1.0 - factor, 0.0, 1.0), flowMul);');
    expect(flowGates[0]).toContain('factor = min(factor, clamp(u.cameraPos.w, 0.0, 1.0));');
    expect(flowGates[0]).not.toContain('u.fogScatter');
    // 挖掉所有门控块（含门控条件）与 fogScatterTint 定义后，代码里不得再出现任何新槽读数
    const cuts: Array<[number, number]> = [];
    for (const needle of ['if (u.fogScatter.w > 0.0) {', 'if (u.fogFlow.w > 0.0) {']) {
      for (let from = 0; ;) {
        const i = code.indexOf(needle, from);
        if (i < 0) break;
        cuts.push([i, braceEnd(code, i)]);
        from = i + needle.length;
      }
    }
    const iTint = code.indexOf('fn fogScatterTint(');
    expect(iTint).toBeGreaterThan(0);
    cuts.push([iTint, braceEnd(code, iTint)]);
    let masked = code;
    for (const [a, b] of cuts) masked = blankRange(masked, a, b);
    expect(/u\.(fogScatter|fogSunCol|fogPhase|fogFlow)\b/.test(masked)).toBe(false);
    expect(flowGates.length + scatterGates.length).toBe(4);
  });

  it('【不变量】WGSL 数值常量与导出常量逐值一致（相函数归一 / 3 倍频尺度 40–160 m / 权重 / 淡出带 / 参考视口高 / 格点偏移）', () => {
    expect(FOG_NOISE_SCALES_M).toEqual([160, 64, 40]);
    expect(FOG_NOISE_WEIGHTS).toEqual([1, 0.5, 0.25]);
    expect(FOG_NOISE_SCALES_M.every((s) => s >= 40 && s <= 160)).toBe(true);
    expect(FOG_NOISE_SCALES_M.length >= 2 && FOG_NOISE_SCALES_M.length <= 3).toBe(true);
    expect(FOG_NOISE_WEIGHTS.every((x) => x > 0 && x <= 1)).toBe(true);
    expect(FOG_NOISE_FADE_LO).toBe(0.0625);
    expect(FOG_NOISE_FADE_HI).toBe(0.25);
    expect(FOG_NOISE_FADE_LO).toBeLessThan(FOG_NOISE_FADE_HI);
    expect(FOG_NOISE_REF_VIEWPORT_H).toBe(1080);
    expect(wgsl).toContain(`const FOG_SCATTER_PHASE_NORM : f32 = ${FOG_SCATTER_PHASE_NORM};`);
    expect(wgsl).toContain(`const FOG_PI : f32 = ${Math.PI};`);
    FOG_NOISE_SCALES_M.forEach((s, i) => expect(wgsl, `SCALE${i}`).toContain(`const FOG_NOISE_SCALE${i} : f32 = ${wgslLit(s)};`));
    FOG_NOISE_WEIGHTS.forEach((w, i) => expect(wgsl, `WEIGHT${i}`).toContain(`const FOG_NOISE_WEIGHT${i} : f32 = ${wgslLit(w)};`));
    expect(wgsl).toContain(`const FOG_NOISE_FADE_LO : f32 = ${wgslLit(FOG_NOISE_FADE_LO)};`);
    expect(wgsl).toContain(`const FOG_NOISE_FADE_HI : f32 = ${wgslLit(FOG_NOISE_FADE_HI)};`);
    expect(wgsl).toContain(`const FOG_NOISE_REF_VIEWPORT_H : f32 = ${wgslLit(FOG_NOISE_REF_VIEWPORT_H)};`);
    expect(FOG_NOISE_OCTAVE_OFFSETS.length).toBe(FOG_NOISE_SCALES_M.length);
    expect(FOG_NOISE_OCTAVE_OFFSETS[0]).toEqual([0, 0, 0]);
    expect(wgsl).toContain('let v0 = fogValueNoise(pM / FOG_NOISE_SCALE0) - 0.5;');
    for (let i = 1; i < FOG_NOISE_OCTAVE_OFFSETS.length; i++) {
      const o = FOG_NOISE_OCTAVE_OFFSETS[i];
      expect(wgsl).toContain(`let v${i} = fogValueNoise(pM / FOG_NOISE_SCALE${i} + vec3<f32>(${o.map(wgslLit).join(', ')})) - 0.5;`);
    }
    for (let i = 0; i < 3; i++) {
      expect(wgsl).toContain(`let fade${i} = 1.0 - smoothstep(FOG_NOISE_SCALE${i} * FOG_NOISE_FADE_LO, FOG_NOISE_SCALE${i} * FOG_NOISE_FADE_HI, footprintM);`);
      expect(wgsl).toContain(`let w${i} = FOG_NOISE_WEIGHT${i} * fade${i};`);
    }
    // 幅度域：值噪声 ∈ [0,1]（减 0.5 → ±0.5）、权重和归一 → m = 1 + amp·(2·dev) ∈ [1−amp, 1+amp]（amp ≤ 0.25 → ±25%）
    expect(wgsl).toContain('let dev = (v0 * w0 + v1 * w1 + v2 * w2) / wSum;');
    expect(wgsl).toContain('return 1.0 + amp * 2.0 * dev;');
    // 世界锚定 + 风平流方向：采样点 = 世界 ECEF 米 − east·东移 − north·北移（特征向吹向移动）；东 / 北基从相机法向取，与 WeatherMath 同式
    expect(wgsl).toContain('let pM = worldM - eastW * flow.x - northW * flow.y;');
    expect(wgsl).toContain('let upW = u.cameraPos.xyz * inverseSqrt(max(upLen2, 1e-12));');
    expect(wgsl).toContain('let eh = vec2<f32>(-upW.y, upW.x);');
    expect(wgsl).toContain('var eastW = vec3<f32>(1.0, 0.0, 0.0);');
    expect(wgsl).toContain('let northW = cross(upW, eastW);');
    // 散射项 = sunColor · k · (4π·phase)；相函数用 u.fogPhase 的 g1/g2/phaseMix（JS 写 FOG_SCATTER_*）与体积云同式
    expect(wgsl).toContain('let ph = fogDualPhase(cosT, u.fogPhase.x, u.fogPhase.y, u.fogPhase.z) * (FOG_SCATTER_PHASE_NORM * u.fogScatter.w);');
    expect(wgsl).toContain('return u.fogSunCol.rgb * ph;');
  });

  it('【不变量 / 前置守卫】WGSL 禁区：无三元 ?、无保留字标识符、仍恰 3 binding / 1 纹理 / 1 采样器 / 1 个新增 array（无新纹理 / 采样器）、新 helper 定义在 fs_fog 之前', () => {
    expect(wgsl.includes('?')).toBe(false); // 无三元运算符（用 if / select）
    const RESERVED = new Set([
      'NULL', 'Self', 'abstract', 'active', 'alignas', 'alignof', 'as', 'asm', 'asm_fragment', 'async', 'attribute', 'auto', 'await', 'become',
      'binding_array', 'cast', 'catch', 'class', 'co_await', 'co_return', 'co_yield', 'coherent', 'column_major', 'common', 'compile',
      'compile_fragment', 'concept', 'const_cast', 'consteval', 'constexpr', 'constinit', 'crate', 'debugger', 'decltype', 'delete',
      'demote', 'demote_to_helper', 'do', 'dynamic_cast', 'enum', 'explicit', 'export', 'extends', 'extern', 'external', 'fallthrough',
      'filter', 'final', 'finally', 'friend', 'from', 'fxgroup', 'get', 'goto', 'groupshared', 'highp', 'impl', 'implements', 'import',
      'inline', 'instanceof', 'interface', 'layout', 'lowp', 'macro', 'macro_rules', 'match', 'mediump', 'meta', 'mod', 'module', 'move',
      'mut', 'mutable', 'namespace', 'new', 'nil', 'noexcept', 'noinline', 'nointerpolation', 'non_coherent', 'noncoherent', 'noperspective',
      'null', 'nullptr', 'of', 'operator', 'package', 'packoffset', 'partition', 'pass', 'patch', 'pixelfragment', 'precise', 'precision',
      'premerge', 'priv', 'protected', 'pub', 'public', 'readonly', 'ref', 'regardless', 'register', 'reinterpret_cast', 'require',
      'resource', 'restrict', 'sample', 'self', 'set', 'shared', 'sizeof', 'smooth', 'snorm', 'static', 'static_assert', 'static_cast',
      'std', 'subroutine', 'super', 'target', 'template', 'this', 'thread_local', 'throw', 'trait', 'try', 'type', 'typedef', 'typeid',
      'typename', 'typeof', 'union', 'unless', 'unorm', 'unsafe', 'unsized', 'use', 'using', 'varying', 'virtual', 'when', 'where', 'with',
      'writeonly', 'yield',
    ]);
    const idents = new Set(code.match(/[A-Za-z_][A-Za-z0-9_]*/g) ?? []);
    expect([...idents].filter((id) => RESERVED.has(id))).toEqual([]);
    // 新代码段（struct Uniforms 之后）的绑定 / 纹理 / 采样器 / 数组计数与引入前相同
    const fsCode = stripWgslComments(wgsl.slice(wgsl.indexOf('struct Uniforms')));
    expect((fsCode.match(/@binding\(/g) ?? []).length).toBe(3);
    expect((code.match(/texture_2d<f32>/g) ?? []).length).toBe(1);
    expect((fsCode.match(/array\s*</g) ?? []).length).toBe(1); // 只有旧的 fogFields : array<vec4<f32>, 3>
    expect((code.match(/var<uniform>/g) ?? []).length).toBe(1);
    expect((code.match(/textureSample/g) ?? []).length).toBe(1);
    for (const fn of ['fn fogHg(', 'fn fogDualPhase(', 'fn fogScatterTint(', 'fn fogViewDir(', 'fn fogHashCell(', 'fn fogValueNoise(', 'fn fogFlowMul(']) {
      const i = wgsl.indexOf(fn);
      expect(i, `缺少 ${fn}`).toBeGreaterThan(0);
      expect(i, `${fn} 应在 fs_fog 之前`).toBeLessThan(wgsl.indexOf('fn fs_fog('));
    }
    // 哈希是纯整数运算（无 sin / 无采样器）；无递归（调用图：fogScatterTint→fogDualPhase→fogHg，fogFlowMul→fogValueNoise→fogHashCell）
    const hashBody = braceBlock(wgsl, wgsl.indexOf('fn fogHashCell('));
    expect(hashBody).not.toContain('sin(');
    expect(hashBody).not.toContain('textureSample');
    expect(braceBlock(wgsl, wgsl.indexOf('fn fogValueNoise('))).not.toContain('fogValueNoise(');
    expect(braceBlock(wgsl, wgsl.indexOf('fn fogFlowMul('))).not.toContain('fogFlowMul(');
    expect(braceBlock(wgsl, wgsl.indexOf('fn fogDualPhase('))).not.toContain('fogDualPhase(');
  });

  it('【不变量】Uniforms 结构：13 个成员全为 vec4<f32>（fogFields 为 vec4 定长数组），偏移 44 / 48 / 52 / 56 floats，总长 60 floats = 240 B', () => {
    const structStart = wgsl.indexOf('struct Uniforms {');
    expect(structStart).toBeGreaterThan(0);
    const body = stripWgslComments(braceBlock(wgsl, structStart));
    // 逐成员解析：只允许 vec4<f32> 与 vec4 的 3 槽定长数组（无标量 / vec2 / vec3 / 运行时数组）
    const memberRe = /(\w+)\s*:\s*(vec4<f32>|array<vec4<f32>,\s*3>)/g;
    const offsets: Record<string, number> = {};
    let cursor = 0;
    let count = 0;
    for (let m = memberRe.exec(body); m !== null; m = memberRe.exec(body)) {
      const name = m[1], type = m[2].replace(/\s+/g, ' ').trim();
      offsets[name] = cursor;
      count++;
      if (type === 'vec4<f32>') cursor += 4;
      else cursor += 12;
    }
    expect(count).toBe(13);
    // 去掉全部合法成员后只剩逗号 / 空白 → 不存在任何未识别（非 vec4）成员
    expect(body.replace(memberRe, '').replace(/,/g, '').trim()).toBe('');
    expect(cursor).toBe(WEATHER_FX_UNIFORM_FLOATS);
    expect(cursor * 4).toBe(240);
    expect(WEATHER_FX_UNIFORM_FLOATS).toBe(60);
    expect(offsets).toEqual({
      cameraPos: 0, params: 4, tint: 8, viewport: 12, camRight: 16, camUp: 20, camFwd: 24, camFov: 28,
      fogFields: 32, fogScatter: WEATHER_FX_SCATTER_OFFSET, fogSunCol: WEATHER_FX_SUNCOL_OFFSET,
      fogPhase: WEATHER_FX_PHASE_OFFSET, fogFlow: WEATHER_FX_FLOW_OFFSET,
    });
    expect(WEATHER_FX_SCATTER_OFFSET).toBe(44);
    expect(WEATHER_FX_SUNCOL_OFFSET).toBe(48);
    expect(WEATHER_FX_PHASE_OFFSET).toBe(52);
    expect(WEATHER_FX_FLOW_OFFSET).toBe(56);
    expect(WEATHER_FX_FOG_FIELDS).toBe(3);
    expect(WEATHER_FX_FOG_FIELD_OFFSET).toBe(32);
    expect(wgsl).toContain('var<uniform> u : Uniforms;');
  });
});

/**
 * volumetricFog.spec.ts – 波 F-E1：froxel 体积雾纯逻辑（常量/纯函数对账、净化、零编码、uniform 槽位、
 * 重建语义、WGSL 文本守卫）。六属性（状态/转移/前置/后置/不变量/活性）在各用例标题标注。
 * 六属性：状态 = 缺省读数；转移 = setter 下一次 execute 生效；前置 = 非法输入净化不抛错；
 * 后置 = 激活只改对应槽位/重建只动 composite；不变量 = 常量对账 + WGSL 守卫 + Σds = far−near；
 * 活性 = setter → 下一帧生效；destroy 后 execute 空操作。
 * 波 H-C：froxel 注入接 CSSM 太阳阴影（compute 组 1）—— 同时钉 prep 资源计数（inject 组 0 + 阴影组 1 + composite）、
 * 兜底三件（全零 UBO / 1×1 depth / 比较采样器）、setShadowSource 净化与重建语义、注入 WGSL 的可见度公式与结构体对账。
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  FROXEL_FOG_D,
  FROXEL_FOG_DEFAULT_MARCH_STEPS,
  FROXEL_FOG_FAR_M,
  FROXEL_FOG_FAR_RATIO,
  FROXEL_FOG_HEIGHT_SCALE_DEFAULT_M,
  FROXEL_FOG_H,
  FROXEL_FOG_INJECT_SHADER,
  FROXEL_FOG_LN_RATIO,
  FROXEL_FOG_MAX_DIST_DEFAULT_M,
  FROXEL_FOG_MAX_MARCH_STEPS,
  FROXEL_FOG_MIN_MARCH_STEPS,
  FROXEL_FOG_NEAR_M,
  FROXEL_FOG_NOISE_MAX_AMP,
  FROXEL_FOG_PARAMS_OFFSETS,
  FROXEL_FOG_PHASE_G1,
  FROXEL_FOG_PHASE_G2,
  FROXEL_FOG_PHASE_MIX,
  FROXEL_FOG_PHASE_NORM,
  FROXEL_FOG_SHADOW_BIAS_SLOPE,
  FROXEL_FOG_SHADOW_BLEND_FRACTION,
  FROXEL_FOG_SHADOW_PCF_TEXELS,
  FROXEL_FOG_SHADOW_UNIFORM_BYTES,
  FROXEL_FOG_SHADOW_WGSL,
  FROXEL_FOG_SLICE_DS_K,
  FROXEL_FOG_SLICE_R,
  FROXEL_FOG_TEX_FORMAT,
  FROXEL_FOG_UNIFORM_BYTES,
  FROXEL_FOG_UNIFORM_FLOATS,
  FROXEL_FOG_W,
  FROXEL_FOG_WORKGROUP,
  froxelCompositeShader,
} from '../../src/shaders/VolumetricFogShader';
import { VolumetricFog, froxDistM, froxDsM, volumetricFogPhase } from '../../src/effect/VolumetricFog';
import { SHADOW_RECEIVER_MODULE } from '../../src/shaders/ShadowShader';
import { SHADOW_RECEIVER_UBO_SIZE } from '../../src/shadow/ShadowMap';
import { FOG_SCATTER_G1, FOG_SCATTER_G2, FOG_SCATTER_MIX, WEATHER_FX_SHADER } from '../../src/shaders/WeatherFxShader';

/** 记录型桩 context（照 weatherFx.spec 范式）：记录模块源码 / BGL 条目 / 管线 / 纹理描述 / 采样器描述 / UBO 写入副本 / destroy 标签。 */
function makeCtx() {
  const rec = {
    modules: [] as string[],
    bglEntries: [] as any[][],
    pipelineLayouts: 0,
    computePipelines: [] as any[],
    renderPipelines: [] as any[],
    bindGroups: [] as any[],
    textures: [] as any[],
    buffers: [] as any[],
    samplers: 0,
    samplerDescs: [] as any[],
    writes: [] as Float32Array[],
    destroyed: [] as (string | undefined)[],
  };
  const device = {
    createShaderModule: (d: any) => { rec.modules.push(d.code); return { code: d.code }; },
    createBindGroupLayout: (d: any) => { rec.bglEntries.push(d.entries); return { entries: d.entries, label: d.label }; },
    createPipelineLayout: (d: any) => { rec.pipelineLayouts++; return { d }; },
    createComputePipeline: (d: any) => { rec.computePipelines.push(d); return { d }; },
    createRenderPipeline: (d: any) => { rec.renderPipelines.push(d); return { d }; },
    createBindGroup: (d: any) => { rec.bindGroups.push(d); return { d }; },
    createTexture: (d: any) => {
      rec.textures.push(d);
      return {
        createView: (vd?: any) => ({ dimension: vd && vd.dimension ? vd.dimension : '2d', label: d.label, viewDesc: vd ?? null }),
        destroy: () => { rec.destroyed.push(d.label); },
      };
    },
    createBuffer: (d: any) => { rec.buffers.push(d); return { d, label: d.label, size: d.size, destroy: () => { rec.destroyed.push(d.label); } }; },
  };
  const ctx = {
    device,
    preferredFormat: 'bgra8unorm',
    createSampler: (d?: any) => { rec.samplers++; rec.samplerDescs.push(d ?? {}); return { desc: d ?? {} }; },
    createShaderModule: (code: string, label?: string) => device.createShaderModule({ code, label }),
    writeBuffer: (_b: unknown, _o: number, data: ArrayBufferView) => { rec.writes.push(new Float32Array(data as Float32Array)); },
  };
  return { ctx: ctx as any, rec };
}

/** 记录型桩 encoder：compute / render pass 计数、dispatch / draw 记录、renderPass 描述（loadOp）、各 pass 的 setBindGroup 序列与调用顺序。 */
function makeEncoder() {
  const rec = {
    computePasses: 0,
    computeLabels: [] as (string | undefined)[],
    renderPasses: 0,
    renderDescs: [] as any[],
    dispatches: [] as number[][],
    draws: [] as number[],
    /** compute pass 的 setBindGroup 记录（[组号, 绑定组对象]）。 */
    computeBindGroups: [] as [number, unknown][],
    /** render pass 的 setBindGroup 记录（[组号, 绑定组对象]）。 */
    renderBindGroups: [] as [number, unknown][],
    /** compute pass 内调用顺序（pipeline / bg:i / dispatch），用于钉 setBindGroup(1, shadowBG) 在 dispatch 之前。 */
    computeOps: [] as string[],
  };
  const mkPass = (isCompute: boolean) => ({
    setPipeline: () => { if (isCompute) rec.computeOps.push('pipeline'); },
    setBindGroup: (i: number, bg: unknown) => {
      (isCompute ? rec.computeBindGroups : rec.renderBindGroups).push([i, bg]);
      if (isCompute) rec.computeOps.push(`bg:${i}`);
    },
    dispatchWorkgroups: (x: number, y: number, z: number) => { rec.dispatches.push([x, y, z]); rec.computeOps.push('dispatch'); },
    draw: (n: number) => { rec.draws.push(n); },
    end: () => undefined,
  });
  const encoder = {
    beginComputePass: (desc?: any) => { rec.computePasses++; rec.computeLabels.push(desc && desc.label); return mkPass(true); },
    beginRenderPass: (desc: any) => { rec.renderPasses++; rec.renderDescs.push(desc); return mkPass(false); },
  };
  return { rec, encoder: encoder as unknown as GPUCommandEncoder };
}

const TARGET = {} as GPUTextureView;
const CAM = {
  position: { x: 0, y: 0, z: 1 },
  direction: { x: 0, y: 1, z: 0 },
  up: { x: 0, y: 0, z: 1 },
  frustum: { fov: Math.PI / 3, aspectRatio: 16 / 9 },
};
const TAN_HALF = Math.tan(Math.PI / 6);
const SRC_ROOT = join(__dirname, '../..');

describe('F-E1 常量与纯函数对账', () => {
  it('【状态 / 不变量】网格 / 切片 / 步数 / 格式常数：160×90×32、NEAR 2 / FAR 16000、指数切片闭式值、UBO 40 floats / 160 B', () => {
    expect(FROXEL_FOG_W).toBe(160);
    expect(FROXEL_FOG_H).toBe(90);
    expect(FROXEL_FOG_D).toBe(32);
    expect(FROXEL_FOG_WORKGROUP).toBe(4);
    expect(FROXEL_FOG_NEAR_M).toBe(2);
    expect(FROXEL_FOG_FAR_M).toBe(16000);
    expect(FROXEL_FOG_FAR_RATIO).toBe(8000);
    expect(FROXEL_FOG_LN_RATIO).toBeCloseTo(Math.log(8000), 12);
    expect(FROXEL_FOG_LN_RATIO).toBeCloseTo(8.987196820661973, 12);
    expect(FROXEL_FOG_SLICE_R).toBeCloseTo(Math.pow(8000, 1 / 32), 13);
    expect(FROXEL_FOG_SLICE_R).toBeCloseTo(1.324255, 4);
    expect(FROXEL_FOG_SLICE_DS_K).toBeCloseTo((FROXEL_FOG_SLICE_R - 1) / Math.sqrt(FROXEL_FOG_SLICE_R), 14);
    expect(FROXEL_FOG_SLICE_DS_K).toBeCloseTo(0.281749, 4);
    expect(FROXEL_FOG_MIN_MARCH_STEPS).toBe(8);
    expect(FROXEL_FOG_DEFAULT_MARCH_STEPS).toBe(20);
    expect(FROXEL_FOG_MAX_MARCH_STEPS).toBe(32);
    expect(FROXEL_FOG_NOISE_MAX_AMP).toBe(0.25);
    expect(FROXEL_FOG_HEIGHT_SCALE_DEFAULT_M).toBe(100);
    expect(FROXEL_FOG_MAX_DIST_DEFAULT_M).toBe(FROXEL_FOG_FAR_M);
    expect(FROXEL_FOG_TEX_FORMAT).toBe('rgba16float');
    expect(FROXEL_FOG_UNIFORM_FLOATS).toBe(40);
    expect(FROXEL_FOG_UNIFORM_BYTES).toBe(160);
    expect(FROXEL_FOG_UNIFORM_BYTES).toBe(FROXEL_FOG_UNIFORM_FLOATS * 4);
    expect(Object.isFrozen(FROXEL_FOG_PARAMS_OFFSETS)).toBe(true);
    expect(FROXEL_FOG_PARAMS_OFFSETS).toEqual({ camPos: 0, camRight: 4, camUp: 8, camFwd: 12, sunDir: 16, sunColor: 20, fog: 24, flow: 28, ambient: 32, range: 36 });
    expect(FROXEL_FOG_PHASE_G1).toBe(0.6);
    expect(FROXEL_FOG_PHASE_G2).toBe(-0.3);
    expect(FROXEL_FOG_PHASE_MIX).toBe(0.25);
    expect(FROXEL_FOG_PHASE_NORM).toBe(4 * Math.PI);
    // 相函数常数与 W5 雾散射（FOG_SCATTER_*，体积云 vcDualPhase 同值）一致
    expect(FROXEL_FOG_PHASE_G1).toBe(FOG_SCATTER_G1);
    expect(FROXEL_FOG_PHASE_G2).toBe(FOG_SCATTER_G2);
    expect(FROXEL_FOG_PHASE_MIX).toBe(FOG_SCATTER_MIX);
  });

  it('【不变量 / 后置条件】froxDistM / froxDsM：端点 2 / 16000；指数单调递增；相邻段长比恒定 = r；全 32 段长度之和 = far − near', () => {
    expect(froxDistM(0)).toBe(2);
    expect(froxDistM(1)).toBe(16000);
    expect(froxDistM(0.5)).toBeCloseTo(2 * Math.sqrt(8000), 9);
    let prev = -1;
    let sum = 0;
    for (let i = 0; i < FROXEL_FOG_D; i++) {
      const t = froxDistM((i + 0.5) / FROXEL_FOG_D);
      expect(t).toBeGreaterThan(prev);
      const ds = froxDsM(t);
      expect(ds).toBeGreaterThan(0);
      expect(ds / t).toBeCloseTo(FROXEL_FOG_SLICE_DS_K, 12);
      sum += ds;
      prev = t;
    }
    expect(sum / (FROXEL_FOG_FAR_M - FROXEL_FOG_NEAR_M)).toBeCloseTo(1, 12);
    for (let i = 1; i < FROXEL_FOG_D; i++) {
      const a = froxDsM(froxDistM((i - 0.5) / FROXEL_FOG_D));
      const b = froxDsM(froxDistM((i + 0.5) / FROXEL_FOG_D));
      expect(b / a).toBeCloseTo(FROXEL_FOG_SLICE_R, 9);
    }
    expect(froxDistM(-5)).toBe(2);
    expect(froxDistM(5)).toBe(16000);
    expect(froxDistM(Number.NaN)).toBe(2);
    expect(froxDsM(-3)).toBe(0);
    expect(froxDsM(Number.NaN)).toBe(0);
  });

  it('【不变量】volumetricFogPhase：4π 归一双叶 HG —— 前向峰 ≈ 7.60355 > 后向 ≈ 0.78045 > 侧向谷 ≈ 0.50256，处处有限正数', () => {
    const fwd = volumetricFogPhase(1);
    const back = volumetricFogPhase(-1);
    const side = volumetricFogPhase(0);
    expect(fwd).toBeCloseTo(7.603550295857988, 10);
    expect(back).toBeCloseTo(0.7804528, 5);
    expect(side).toBeCloseTo(0.5025582, 4);
    expect(fwd).toBeGreaterThan(back);
    expect(back).toBeGreaterThan(side);
    expect(side).toBeGreaterThan(0);
    expect(volumetricFogPhase(Number.NaN)).toBeCloseTo(side, 10);
    expect(volumetricFogPhase(0.5)).toBeGreaterThan(side);
    for (const c of [-1, -0.5, 0, 0.5, 1]) {
      const v = volumetricFogPhase(c);
      expect(Number.isFinite(v) && v > 0).toBe(true);
    }
  });
});

function stubGpuEnums(): void {
  const g = globalThis as unknown as Record<string, unknown>;
  g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
  g.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
  g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
}

stubGpuEnums();

describe('F-E1 构造 / 缺省 / 净化与钳制', () => {
  it('【状态 / 前置条件】构造不碰 device；缺省读数：grid 160×90×32、extinction off、steps 20、dither true、σ 0、sun null、maxDist 16000', () => {
    const fx = new VolumetricFog({} as any);
    expect(fx.label).toBe('VolumetricFog');
    expect(fx.show).toBe(true);
    expect(fx.grid).toEqual({ width: 160, height: 90, depth: 32 });
    expect(fx.extinction).toBe('off');
    expect(fx.marchSteps).toBe(20);
    expect(fx.dither).toBe(true);
    expect(fx.sigmaPerM).toBe(0);
    expect(fx.fogParams).toEqual({ sigmaPerM: 0, heightScaleM: 100, baseAltM: 0, noiseAmp: 0, ambientColor: [0, 0, 0] });
    expect(fx.sun).toEqual({ dir: null, color: [0, 0, 0], gain: 0 });
    expect(fx.phase).toEqual({ g1: 0.6, g2: -0.3, mix: 0.25 });
    expect(fx.wind).toEqual({ windDirDeg: 0, windSpeedMs: 0 });
    expect(fx.maxDistM).toBe(16000);
  });

  it('【前置条件 / 后置条件】setFog 净化：σ 负/非有限 → 0；heightScale 钳 [1,100000]、非有限回缺省 100；noiseAmp 钳 [0,0.25]；ambient 通道净化', () => {
    const fx = new VolumetricFog({} as any);
    fx.setFog({ sigmaPerM: -1 });
    expect(fx.sigmaPerM).toBe(0);
    fx.setFog({ sigmaPerM: Number.NaN });
    expect(fx.sigmaPerM).toBe(0);
    fx.setFog({ sigmaPerM: 200 });
    expect(fx.sigmaPerM).toBe(64);
    fx.setFog({ sigmaPerM: 1e-3 });
    expect(fx.sigmaPerM).toBe(1e-3);
    fx.setFog({ sigmaPerM: 1e-3, heightScaleM: 0 });
    expect(fx.fogParams.heightScaleM).toBe(1);
    fx.setFog({ sigmaPerM: 1e-3, heightScaleM: Number.NaN });
    expect(fx.fogParams.heightScaleM).toBe(100);
    fx.setFog({ sigmaPerM: 1e-3, heightScaleM: 80, baseAltM: 33, noiseAmp: 0.5, ambientColor: [-1, Number.NaN, 100] });
    expect(fx.fogParams).toEqual({ sigmaPerM: 1e-3, heightScaleM: 80, baseAltM: 33, noiseAmp: 0.25, ambientColor: [0, 0, 64] });
  });

  it('【前置条件 / 转移】setSun 净化与关闭：非法 / 零 / 非有限方向 → sun.dir null（其余状态保留）；非单位方向归一；颜色/增益钳制（上限 64）', () => {
    const fx = new VolumetricFog({} as any);
    fx.setSun([0, 3, 4], [1, 0.9, 0.8], 0.1);
    expect(fx.sun).toEqual({ dir: [0, 0.6, 0.8], color: [1, 0.9, 0.8], gain: 0.1 });
    fx.setSun(null, [2, 2, 2], 5);
    expect(fx.sun.dir).toBeNull();
    expect(fx.sun.color).toEqual([1, 0.9, 0.8]);
    expect(fx.sun.gain).toBe(0.1);
    fx.setSun([3, 0, 4], [-1, Number.NaN, 100], 1e9);
    expect(fx.sun).toEqual({ dir: [0.6, 0, 0.8], color: [0, 0, 64], gain: 64 });
    fx.setSun([Number.NaN, 1, 0], [1, 1, 1], 0.2);
    expect(fx.sun.dir).toBeNull();
    fx.setSun([0, 0, 0], [1, 1, 1], 0.2);
    expect(fx.sun.dir).toBeNull();
    fx.setSun(undefined, [1, 1, 1], 0.2);
    expect(fx.sun.dir).toBeNull();
  });

  it('【前置条件 / 状态】setPhase / setWind / setMarchSteps / setDither / setMaxDistM 钳制：g 钳 ±0.999、mix [0,1]、风向 [0,360)、步数 [8,32]、距离 [4,1e6]', () => {
    const fx = new VolumetricFog({} as any);
    fx.setPhase({ g1: 5, g2: -5, mix: 2 });
    expect(fx.phase).toEqual({ g1: 0.999, g2: -0.999, mix: 1 });
    fx.setPhase({ g1: Number.NaN, g2: 0.7, mix: -3 });
    expect(fx.phase).toEqual({ g1: 0.6, g2: 0.7, mix: 0 });
    fx.setPhase({ g1: 0.5, g2: -0.2, mix: 0.3 });
    expect(fx.phase).toEqual({ g1: 0.5, g2: -0.2, mix: 0.3 });
    fx.setWind(-90, 10);
    expect(fx.wind).toEqual({ windDirDeg: 270, windSpeedMs: 10 });
    fx.setWind(750, -5);
    expect(fx.wind).toEqual({ windDirDeg: 30, windSpeedMs: 0 });
    fx.setMarchSteps(3);
    expect(fx.marchSteps).toBe(8);
    fx.setMarchSteps(99);
    expect(fx.marchSteps).toBe(32);
    fx.setMarchSteps(24.4);
    expect(fx.marchSteps).toBe(24);
    fx.setDither(false);
    expect(fx.dither).toBe(false);
    fx.setMaxDistM(8000);
    expect(fx.maxDistM).toBe(8000);
    fx.setMaxDistM(1);
    expect(fx.maxDistM).toBe(4);
  });
});

describe('F-E1 execute：零编码早退 / UBO 槽位 / 重建语义', () => {
  it('【前置条件 / 活性】零编码早退：!show、σ ≤ 0、加色模式无光 → 0 compute / 0 render；extinction on 无光仍运行（要消光）', () => {
    const probe = (fx: VolumetricFog) => {
      const e = makeEncoder();
      fx.execute(e.encoder, TARGET, 0);
      return e.rec;
    };
    const a = new VolumetricFog(makeCtx().ctx);
    a.show = false;
    a.setFog({ sigmaPerM: 1e-3 });
    a.setSun([0, 1, 0], [1, 1, 1], 0.1);
    const ra = probe(a);
    expect([ra.computePasses, ra.renderPasses, ra.dispatches.length, ra.draws.length]).toEqual([0, 0, 0, 0]);
    const b = new VolumetricFog(makeCtx().ctx);
    b.setSun([0, 1, 0], [1, 1, 1], 0.1);
    expect(b.sigmaPerM).toBe(0);
    const rb = probe(b);
    expect([rb.computePasses, rb.renderPasses]).toEqual([0, 0]);
    const c = new VolumetricFog(makeCtx().ctx);
    c.setFog({ sigmaPerM: 1e-3 });
    const rc = probe(c);
    expect([rc.computePasses, rc.renderPasses]).toEqual([0, 0]);
    const d = new VolumetricFog(makeCtx().ctx);
    d.setFog({ sigmaPerM: 1e-3 });
    d.setExtinction('on');
    const rd = probe(d);
    expect([rd.computePasses, rd.renderPasses]).toEqual([1, 1]);
  });

  it('【后置条件 / 活性 / 不变量】execute：1 compute（dispatch 40×23×8、setBindGroup(0, 组 0) + (1, 组 1 阴影) 在 dispatch 前）+ 1 render（draw 3、loadOp load、label）；UBO 40 floats 槽位 = setter 新值；setter 下一帧生效', () => {
    const { ctx, rec } = makeCtx();
    const fx = new VolumetricFog(ctx);
    fx.setFog({ sigmaPerM: 5e-4, heightScaleM: 80, baseAltM: 33, noiseAmp: 0.2, ambientColor: [1, 2, 3] });
    fx.setSun([0, 1, 0], [1, 0.9, 0.8], 0.1);
    fx.setPhase({ g1: 0.5, g2: -0.2, mix: 0.3 });
    fx.setWind(90, 10);
    fx.setMarchSteps(24);
    fx.setDither(false);
    fx.setMaxDistM(8000);
    fx.updateCamera(CAM);
    expect(rec.writes.length).toBe(0);
    const e = makeEncoder();
    fx.execute(e.encoder, TARGET, 2);
    // 波 H-C：第 0 条 = prepare 内兜底阴影 UBO 全零（128 floats = 512 B）；第 1 条 = 雾 UBO（40 floats）
    expect(rec.writes.length).toBe(2);
    expect(rec.writes[0].length).toBe(FROXEL_FOG_SHADOW_UNIFORM_BYTES / 4);
    expect(rec.writes[0].every((v) => v === 0)).toBe(true);
    expect(rec.writes[1].length).toBe(40);
    expect(e.rec.computePasses).toBe(1);
    expect(e.rec.renderPasses).toBe(1);
    expect(e.rec.dispatches).toEqual([[40, 23, 8]]);
    expect(e.rec.draws).toEqual([3]);
    expect(e.rec.computeLabels[0]).toBe('VolumetricFog.Inject');
    // 波 H-C：compute 绑两组 —— 组 0 = 雾（UBO + storage 3D），组 1 = 阴影兜底（无源 → 全零 UBO），且都在 dispatch 之前
    expect(e.rec.computeOps).toEqual(['pipeline', 'bg:0', 'bg:1', 'dispatch']);
    expect((e.rec.computeBindGroups[0][1] as any).d).toBe(rec.bindGroups[0]);
    expect((e.rec.computeBindGroups[1][1] as any).d).toBe(rec.bindGroups[1]);
    expect(e.rec.renderDescs[0].label).toBe('VolumetricFog');
    expect(e.rec.renderDescs[0].colorAttachments[0].loadOp).toBe('load');
    expect(e.rec.renderDescs[0].colorAttachments[0].view).toBe(TARGET);
    const w = rec.writes[1];
    expect([w[0], w[1], w[2], w[3]]).toEqual([0, 0, 1, 0]);
    expect([w[4], w[5], w[6]]).toEqual([1, 0, 0]);
    expect([w[8], w[9], w[10]]).toEqual([0, 0, 1]);
    expect([w[12], w[13], w[14]]).toEqual([0, 1, 0]);
    expect(w[7]).toBeCloseTo(Math.fround(TAN_HALF), 6);
    expect(w[11]).toBeCloseTo(Math.fround(TAN_HALF / (16 / 9)), 6);
    expect(w[15]).toBe(Math.fround(5e-4));
    expect([w[16], w[17], w[18], w[19]]).toEqual([0, 1, 0, Math.fround(0.5)]);
    expect([w[20], w[21], w[22], w[23]]).toEqual([1, Math.fround(0.9), Math.fround(0.8), Math.fround(-0.2)]);
    expect(w[24]).toBe(Math.fround(33));
    expect(w[25]).toBe(Math.fround(80));
    expect(w[26]).toBe(Math.fround(0.2));
    expect(w[27]).toBe(Math.fround(0.3));
    expect(w[28]).toBe(20);
    expect(w[29]).toBeCloseTo(0, 8);
    expect(w[30]).toBe(2);
    expect(w[31]).toBe(0);
    expect([w[32], w[33], w[34], w[35]]).toEqual([1, 2, 3, Math.fround(0.1)]);
    expect([w[36], w[37], w[38], w[39]]).toEqual([24, 0, 8000, 0]);
  });

  it('【状态 / 活性 / 后置条件】prepare 幂等 + 资源计数（含波 H-C 组 1 阴影布局与兜底三件）；setTargetFormat 变化只重建 composite（inject 资源复用）', () => {
    const { ctx, rec } = makeCtx();
    const fx = new VolumetricFog(ctx);
    fx.prepare();
    expect(rec.modules.length).toBe(2);
    expect(rec.bglEntries.length).toBe(3);          // 组 0 inject + 组 1 阴影 + composite
    expect(rec.pipelineLayouts).toBe(2);
    expect(rec.computePipelines.length).toBe(1);
    expect(rec.renderPipelines.length).toBe(1);
    expect(rec.bindGroups.length).toBe(3);          // inject 组 0 + 阴影兜底组 1 + composite
    expect(rec.textures.length).toBe(3);            // Volume + Fallback + ShadowFallback
    expect(rec.buffers.length).toBe(2);             // 雾 UBO 160 B + 阴影兜底 UBO 512 B
    expect(rec.samplers).toBe(3);                   // vol + pos + compare:'less'
    expect(rec.samplerDescs).toEqual([
      { minFilter: 'linear', magFilter: 'linear' },
      { minFilter: 'nearest', magFilter: 'nearest' },
      { compare: 'less' },
    ]);
    // 组 0（雾）BGL 不变
    expect(rec.bglEntries[0]).toEqual([
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' } },
    ]);
    // 波 H-C 组 1（太阳阴影）BGL：uniform + depth 2d-array 纹理 + comparison 采样器（与 FROXEL_FOG_SHADOW_WGSL 的 @group(1) 逐项对应）
    expect(rec.bglEntries[1]).toEqual([
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'comparison' } },
    ]);
    expect(rec.bglEntries[2][0].visibility).toBe(GPUShaderStage.FRAGMENT);   // composite 仍是 fragment 侧
    // 管线布局含 2 组 [组 0, 组 1]；组 1 的 BGL 与组 0 不是同一对象（binding 0/1 类型不同：uniform / depth vs storage 3d）
    const pl = rec.computePipelines[0].layout.d;
    expect(pl.bindGroupLayouts.length).toBe(2);
    expect(pl.bindGroupLayouts[0].entries).toBe(rec.bglEntries[0]);
    expect(pl.bindGroupLayouts[1].entries).toBe(rec.bglEntries[1]);
    expect(pl.bindGroupLayouts[1]).not.toBe(pl.bindGroupLayouts[0]);
    const st = rec.bglEntries[0][1].storageTexture;
    expect(st.access).toBe('write-only');
    expect(st.format).toBe('rgba16float');
    expect(st.viewDimension).toBe('3d');
    const tex = rec.textures[0];
    expect(tex.label).toBe('VolumetricFog.Volume');
    expect(tex.size).toEqual({ width: 160, height: 90, depthOrArrayLayers: 32 });
    expect(tex.dimension).toBe('3d'); // 真机硬要求：缺 dimension:'3d' 会被当成 2D 纹理 → CreateView(3d) 校验失败
    expect(tex.format).toBe('rgba16float');
    expect(tex.usage).toBe(4 | 8);
    fx.prepare();
    expect(rec.modules.length).toBe(2);
    expect(rec.renderPipelines.length).toBe(1);
    expect(rec.bindGroups.length).toBe(3);
    expect(rec.writes.length).toBe(1);              // 兜底阴影 UBO 的零填充只在首建时写一次（prepare 幂等）
    fx.setTargetFormat('rgba16float');
    fx.prepare();
    expect(rec.modules.length).toBe(3);
    expect(rec.renderPipelines.length).toBe(2);
    expect(rec.bglEntries.length).toBe(4);
    expect(rec.bindGroups.length).toBe(4);
    expect(rec.computePipelines.length).toBe(1);
    expect(rec.textures.length).toBe(3);
    expect(rec.buffers.length).toBe(2);
    expect(rec.samplers).toBe(3);
    fx.setTargetFormat('rgba16float');
    fx.prepare();
    expect(rec.modules.length).toBe(3);
    expect(rec.renderPipelines.length).toBe(2);
  });

  it('【转移 / 后置条件 / 活性】setExtinction 变化只重建 composite；同值幂等；视图身份变化丢 1 帧后重建；destroy 幂等且 execute 空操作', () => {
    const { ctx, rec } = makeCtx();
    const fx = new VolumetricFog(ctx);
    fx.setFog({ sigmaPerM: 1e-3 });
    fx.setSun([0, 1, 0], [1, 1, 1], 0.1);
    fx.prepare();
    expect(rec.renderPipelines.length).toBe(1);
    fx.setExtinction('on');
    fx.prepare();
    expect(rec.modules.length).toBe(3);
    expect(rec.renderPipelines.length).toBe(2);
    expect(rec.computePipelines.length).toBe(1);
    fx.setExtinction('on');
    fx.prepare();
    expect(rec.modules.length).toBe(3);
    expect(rec.renderPipelines.length).toBe(2);
    const viewB = {} as GPUTextureView;
    fx.setScenePosView(() => viewB);
    const e1 = makeEncoder();
    fx.execute(e1.encoder, TARGET, 0);
    expect(e1.rec.renderPasses).toBe(0);
    const e2 = makeEncoder();
    fx.execute(e2.encoder, TARGET, 0);
    expect(e2.rec.renderPasses).toBe(1);
    expect(rec.modules.length).toBe(4);
    expect(rec.renderPipelines.length).toBe(3);
    fx.destroy();
    fx.destroy();
    const e3 = makeEncoder();
    fx.execute(e3.encoder, TARGET, 0);
    expect(e3.rec.computePasses).toBe(0);
    expect(e3.rec.renderPasses).toBe(0);
    expect(fx.sigmaPerM).toBe(1e-3);
  });
});

/** 去 WGSL 注释（块 / 行）后只剩代码（保留字 / 三元 / 标识符检查用）。 */
function stripWgslComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/\/\/[^\n]*/g, ' ');
}

/** 从 start 起第一个 { 的配对 } 之后的下标。 */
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

/** 从 start 起第一个 { 的配对 } 之间（不含两端大括号）的源码。 */
function braceBlock(src: string, start: number): string {
  const open = src.indexOf('{', start);
  return src.slice(open + 1, braceEnd(src, start) - 1);
}

const INJ = FROXEL_FOG_INJECT_SHADER;
const COMP_OFF = froxelCompositeShader(false);
const COMP_ON = froxelCompositeShader(true);

describe('F-E1 WGSL 文本守卫（注入 / 合成 / uniform 结构 / 禁区）', () => {
  it('【不变量】注入 WGSL①：storage 3d rgba16float + workgroup_size(4,4,4) + 入口/绑定；指数切片 t(s)=NEAR·ratio^s、高度 ρ、噪声门控原文', () => {
    for (const line of [
      '@group(0) @binding(0) var<uniform> u : FroxelUniforms;',
      '@group(0) @binding(1) var volumeOut : texture_storage_3d<rgba16float, write>;',
      '@compute @workgroup_size(4, 4, 4)',
      'fn froxel_inject(@builtin(global_invocation_id) gid : vec3<u32>) {',
      'if (gid.x >= 160u || gid.y >= 90u || gid.z >= 32u) {',
      'let uv = vec2<f32>((f32(gid.x) + 0.5) / 160.0, (f32(gid.y) + 0.5) / 90.0);',
      'let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);',
      'let dirW = u.camFwdS.xyz + u.camRightT.xyz * (ndc.x * u.camRightT.w) + u.camUpT.xyz * (ndc.y * u.camUpT.w);',
      'let zN = (f32(gid.z) + 0.5) / 32.0;',
      'let tC = FROXEL_NEAR_M * pow(FROXEL_FAR_RATIO, zN);',
      'let ds = tC * FROXEL_DS_K;',
      'let pW = u.camPosW.xyz + dir * (tC / FROXEL_EARTH_R);',
      'let hAlt = fogAltM(pW);',
      'let hRel = max(hAlt - u.fogCfg.x, 0.0);',
      'let hs = max(u.fogCfg.y, 1.0);',
      'var rho = exp(-hRel / hs);',
      'if (u.fogCfg.z > 0.0) {',
      'rho = rho * froxelNoiseMul(pW, tC, u.camUpT.w, u.fogCfg.z);',
    ]) expect(INJ, `INJECT 缺行: ${line}`).toContain(line);
    expect(INJ).not.toContain('fn vs_main(');
  });

  it('【不变量】注入 WGSL②：4π 相函数 / Chapman 太阳透过率 / 每米散射 lPerM 与段透射率 ts / textureStore 原文；噪声位移与世界锚定行', () => {
    for (const line of [
      'let sigmaLocal = u.camFwdS.w * rho;',
      'let cosSun = clamp(dot(dir, u.sunDirG.xyz), -1.0, 1.0);',
      'let phase = FROXEL_PHASE_NORM * froxelDualPhase(cosSun, u.sunDirG.w, u.sunColG.w, u.fogCfg.w);',
      'let sunMu = max(dot(u.sunDirG.xyz, upW), 0.05);',
      'let tauSun = u.camFwdS.w * hs * rho / sunMu;',
      'let tSun = exp(-min(tauSun, 20.0));',
      // 波 H-C：太阳项乘阴影可见度 vis（环境项 / 透射率 / 噪声都不乘）；太阳增益 ≤ 0 时跳过阴影采样
      'var vis = 1.0;',
      'if (u.ambientG.w > 0.0) {',
      'let tNorm = tC / FROXEL_EARTH_R;',
      'vis = froxelShadowVisibility(dir * tNorm, tNorm);',
      'let lPerM = u.sunColG.rgb * (u.ambientG.w * phase * tSun * vis) * rho + u.ambientG.rgb * rho;',
      'let ts = exp(-sigmaLocal * ds);',
      'textureStore(volumeOut, vec3<i32>(gid), vec4<f32>(lPerM, ts));',
    ]) expect(INJ, `INJECT 缺行: ${line}`).toContain(line);
    expect(INJ).toContain('fn froxelNoiseMul(pW : vec3<f32>, tC : f32, tanY : f32, amp : f32) -> f32 {');
    expect(INJ).toContain('let pM = pW * FROXEL_EARTH_R - eastW * u.flowCfg.x - northW * u.flowCfg.y;');
    expect(INJ).toContain('let footM = tC * (2.0 * max(tanY, 0.0001) / 90.0);');
    expect(INJ).toContain('return 1.0 + amp * 2.0 * dev;');
  });

  it('【不变量】合成 WGSL：FULLSCREEN_VS + 5 个绑定；terrain 终点 clamp、对数步进循环、σ=−ln(a)/ds_froxel 反解、front-to-back 积分、IG 抖动原文', () => {
    for (const line of [
      'fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {',
      '@group(0) @binding(1) var volumeTex : texture_3d<f32>;',
      '@group(0) @binding(2) var volumeSmp : sampler;',
      '@group(0) @binding(3) var scenePosTex : texture_2d<f32>;',
      '@group(0) @binding(4) var posSmp : sampler;',
      'fn fs_composite(in : VSOut) -> @location(0) vec4<f32> {',
      'let wp = textureSampleLevel(scenePosTex, posSmp, in.uv, 0.0);',
      'tEnd = min(tEnd, distance(wp.xyz, u.camPosW.xyz) * FROXEL_EARTH_R);',
      'if (!(tEnd > FROXEL_NEAR_M)) {',
      'let steps = i32(clamp(u.rangeCfg.x, 1.0, 32.0));',
      'if (u.rangeCfg.y > 0.5) {',
      'jit = froxelIgNoise(in.uv);',
      'for (var s = 0; s < steps; s++) {',
      'let f0 = (f32(s) + jit) * invN;',
      'let f1 = min((f32(s) + 1.0 + jit) * invN, 1.0);',
      'let t0 = FROXEL_NEAR_M * exp(FROXEL_LN_RATIO * f0);',
      'let t1 = FROXEL_NEAR_M * exp(FROXEL_LN_RATIO * f1);',
      'let t1c = min(t1, tEnd);',
      'let ds = t1c - t0;',
      'let tMid = sqrt(t0 * t1c);',
      'let zc = clamp(log(tMid / FROXEL_NEAR_M) / FROXEL_LN_RATIO, 0.0, 1.0);',
      'let s4 = textureSampleLevel(volumeTex, volumeSmp, vec3<f32>(in.uv, zc), 0.0);',
      'let sigmaF = -log(clamp(s4.a, 1e-6, 1.0)) / max(tMid * FROXEL_DS_K, 1e-3);',
      'let tr = exp(-sigmaF * ds);',
      'acc = acc + trans * (s4.rgb * ds);',
      'trans = trans * tr;',
      'alphaOut = clamp(1.0 - trans, 0.0, 1.0);',
      'return vec4<f32>(acc, alphaOut);',
    ]) expect(COMP_OFF, `COMPOSITE 缺行: ${line}`).toContain(line);
    expect(COMP_OFF).toContain('let ph = fract(0.06711056 * px.x + 0.00583715 * px.y + 0.61803398875 * u.flowCfg.z);');
    expect(COMP_OFF).toContain('return fract(52.9829189 * ph);');
    expect(COMP_OFF).toContain('var jit = 0.5;');
    expect(COMP_OFF).toContain('var alphaOut = 0.0;');
  });

  it('【不变量】两个消光变体：const FROXEL_EXTINCTION 值互异、共用正文逐字符相同；无三元 ?、无保留字标识符', () => {
    expect(COMP_OFF).toContain('const FROXEL_EXTINCTION : bool = false;');
    expect(COMP_ON).toContain('const FROXEL_EXTINCTION : bool = true;');
    const strip = (s: string) => s.replace('const FROXEL_EXTINCTION : bool = false;', '').replace('const FROXEL_EXTINCTION : bool = true;', '');
    expect(strip(COMP_OFF)).toBe(strip(COMP_ON));
    expect(COMP_OFF.includes('?')).toBe(false);
    expect(COMP_ON.includes('?')).toBe(false);
    expect(INJ.includes('?')).toBe(false);
    const RESERVED = new Set('NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become binding_array cast catch class co_await co_return co_yield coherent column_major common compile compile_fragment concept const_cast consteval constexpr constinit crate debugger decltype delete demote demote_to_helper do dynamic_cast enum explicit export extends extern external fallthrough filter final finally friend from fxgroup get goto groupshared highp impl implements import inline instanceof interface layout lowp macro macro_rules match mediump meta mod module move mut mutable namespace new nil noexcept noinline nointerpolation non_coherent noncoherent noperspective null nullptr of operator package packoffset partition pass patch pixelfragment precise precision premerge priv protected pub public readonly ref regardless register reinterpret_cast require resource restrict sample self set shared sizeof smooth snorm static static_assert static_cast std subroutine super target template this thread_local throw trait try type typedef typeid typename typeof union unless unorm unsafe unsized use using varying virtual when where with writeonly yield'.split(' '));
    for (const src of [INJ, COMP_OFF, COMP_ON, FROXEL_FOG_SHADOW_WGSL]) {
      const idents = new Set(stripWgslComments(src).match(/[A-Za-z_][A-Za-z0-9_]*/g) || []);
      expect([...idents].filter((id) => RESERVED.has(id))).toEqual([]);
    }
  });

  it('【不变量】WGSL 常量与导出常量逐值一致；HG / fogAltM / 哈希行与 WeatherFxShader 跨文件同式；FroxelUniforms 10 成员全 vec4、偏移 = 导出、总 40 floats', () => {
    const fxSrc = readFileSync(join(SRC_ROOT, 'src/shaders/WeatherFxShader.ts'), 'utf8');
    const myHg = 'return (1.0 - g2) / (4.0 * FROXEL_PI * pow(max(1.0 + g2 - 2.0 * g * cosT, 1e-4), 1.5));';
    const fxHg = 'return (1.0 - g2) / (4.0 * FOG_PI * pow(max(1.0 + g2 - 2.0 * g * cosT, 1e-4), 1.5));';
    expect(myHg.replace('FROXEL_PI', 'FOG_PI')).toBe(fxHg);
    expect(fxSrc).toContain(fxHg);
    for (const src of [INJ, COMP_OFF]) {
      expect(src).toContain('const FROXEL_PI : f32 = 3.141592653589793;');
      expect(src).toContain(`const FROXEL_PHASE_NORM : f32 = ${FROXEL_FOG_PHASE_NORM};`);
      expect(src).toContain(`const FROXEL_NEAR_M : f32 = ${FROXEL_FOG_NEAR_M.toFixed(1)};`);
      expect(src).toContain(`const FROXEL_FAR_M : f32 = ${FROXEL_FOG_FAR_M.toFixed(1)};`);
      expect(src).toContain(`const FROXEL_FAR_RATIO : f32 = ${FROXEL_FOG_FAR_RATIO.toFixed(1)};`);
      expect(src).toContain(`const FROXEL_LN_RATIO : f32 = ${FROXEL_FOG_LN_RATIO};`);
      expect(src).toContain(`const FROXEL_DS_K : f32 = ${FROXEL_FOG_SLICE_DS_K};`);
      expect(src).toContain(myHg);
      expect(src).toContain('return mix(froxelHg(cosT, g1), froxelHg(cosT, g2), phaseMix);');
      expect(src).toContain('let nRad = 6378137.0 * inverseSqrt(1.0 - e2 * s * s);');
      expect(src).toContain('var h : u32 = u32(c.x) * 0x8da6b343u + u32(c.y) * 0xd8163841u + u32(c.z) * 0xcb1ab31fu;');
    }
    expect(fxSrc).toContain('let nRad = 6378137.0 * inverseSqrt(1.0 - e2 * s * s);');
    expect(fxSrc).toContain('var h : u32 = u32(c.x) * 0x8da6b343u + u32(c.y) * 0xd8163841u + u32(c.z) * 0xcb1ab31fu;');
    const structStart = INJ.indexOf('struct FroxelUniforms {');
    expect(structStart).toBeGreaterThan(0);
    const body = stripWgslComments(braceBlock(INJ, structStart));
    const memberRe = /(\w+)\s*:\s*vec4<f32>/g;
    const offsets: Record<string, number> = {};
    let cursor = 0;
    for (let m = memberRe.exec(body); m !== null; m = memberRe.exec(body)) { offsets[m[1]] = cursor; cursor += 4; }
    expect(offsets).toEqual({ camPosW: 0, camRightT: 4, camUpT: 8, camFwdS: 12, sunDirG: 16, sunColG: 20, fogCfg: 24, flowCfg: 28, ambientG: 32, rangeCfg: 36 });
    expect(cursor).toBe(FROXEL_FOG_UNIFORM_FLOATS);
    expect(cursor * 4).toBe(FROXEL_FOG_UNIFORM_BYTES);
    expect(body.replace(memberRe, '').replace(/,/g, '').trim()).toBe('');
    expect(COMP_OFF.indexOf('struct FroxelUniforms {')).toBeGreaterThan(0);
  });
});

describe('F-E1 管线描述符（混合模式 / 格式 / 绑定组资源）', () => {
  it('【后置条件】composite blend：off = color one/one；on = color/alpha 预乘；目标格式下发；composite BG 5 个绑定含 3D 纹理视图与 fallback scenePos', () => {
    const { ctx, rec } = makeCtx();
    const fx = new VolumetricFog(ctx);
    fx.prepare();
    const t0 = rec.renderPipelines[0].fragment.targets[0];
    expect(t0.format).toBe('bgra8unorm');
    expect(t0.blend.color).toEqual({ srcFactor: 'one', dstFactor: 'one', operation: 'add' });
    expect(t0.blend.alpha).toEqual({ srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' });
    fx.setExtinction('on');
    fx.prepare();
    const t1 = rec.renderPipelines[1].fragment.targets[0];
    expect(t1.format).toBe('bgra8unorm');
    expect(t1.blend.color).toEqual({ srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' });
    expect(t1.blend.alpha).toEqual({ srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' });
    fx.setTargetFormat('rgba16float');
    fx.prepare();
    expect(rec.renderPipelines[2].fragment.targets[0].format).toBe('rgba16float');
    const bg0 = rec.bindGroups[2];   // 波 H-C：bindGroups = [inject 组 0, 阴影兜底组 1, composite]
    expect(bg0.label).toBeUndefined();
    expect(bg0.entries.map((e: any) => e.binding)).toEqual([0, 1, 2, 3, 4]);
    expect(bg0.entries[1].resource.dimension).toBe('3d');
    expect(bg0.entries[3].resource.label).toBe('VolumetricFog.Fallback');
  });
});

/**
 * 波 H-C：froxel 注入接 CSSM 太阳阴影（compute 组 1）。
 * 六属性落点：状态 = 缺省 shadowSource null + 组 1 绑兜底三项；转移 = setShadowSource 变化后下一帧重建组 1 绑定组；
 * 前置 = 非法源净化成 null 不抛；后置 = destroy 释放兜底资源并置 null、之后 set 不重新持有、execute 空操作；
 * 不变量 = 常量对账 / WGSL 文本 / ShadowUniforms 结构体与 ShadowShader 接收端逐成员相同 / 禁非 Level 比较采样；
 * 活性 = 合法源的 ubo / textureView / comparisonSampler 三件直达组 1 绑定且在 dispatch 前 setBindGroup(1, bg)。
 */
describe('波 H-C · froxel 太阳阴影（compute 组 1：共享 CSSM 级联阴影）', () => {
  const mkSrc = (tag: string, onDestroy?: () => void) => ({
    ubo: { tag: `${tag}:ubo`, destroy: onDestroy ?? (() => undefined) } as unknown as GPUBuffer,
    textureView: { tag: `${tag}:view` } as unknown as GPUTextureView,
    comparisonSampler: { tag: `${tag}:smp` } as unknown as GPUSampler,
  });
  const active = () => {
    const { ctx, rec } = makeCtx();
    const fx = new VolumetricFog(ctx);
    fx.setFog({ sigmaPerM: 1e-3 });
    fx.setSun([0, 1, 0], [1, 1, 1], 0.1);
    return { fx, rec, ctx };
  };
  /** 从 src 里 needle（如 'struct ShadowUniforms {'）起截到配对大括号之后的整块。 */
  const extractBlock = (src: string, needle: string): string => {
    const at = src.indexOf(needle);
    if (at < 0) return '';
    return src.slice(at, braceEnd(src, at));
  };

  it('【前置 / 状态】阴影常量对账；setShadowSource（缺省 / null / undefined / {} / 半残 / 非对象）不抛且 shadowSource === null；组 1 绑兜底三项：全零 UBO 512 B + 1×1 depth32float 2d-array 视图 + compare:less 比较采样器', () => {
    expect(FROXEL_FOG_SHADOW_UNIFORM_BYTES).toBe(512);
    expect(FROXEL_FOG_SHADOW_UNIFORM_BYTES).toBe(SHADOW_RECEIVER_UBO_SIZE);
    expect(FROXEL_FOG_SHADOW_BIAS_SLOPE).toBe(1.0);
    expect(FROXEL_FOG_SHADOW_PCF_TEXELS).toBe(1.0);
    expect(FROXEL_FOG_SHADOW_BLEND_FRACTION).toBe(0.1);
    const ubo = { tag: 'u' } as unknown as GPUBuffer;
    const view = { tag: 'v' } as unknown as GPUTextureView;
    const smp = { tag: 's' } as unknown as GPUSampler;
    const fx0 = new VolumetricFog(makeCtx().ctx);
    expect(fx0.shadowSource).toBeNull();
    for (const bad of [null, undefined, {}, { ubo }, { textureView: view }, { comparisonSampler: smp }, { ubo, textureView: view },
      { ubo, textureView: view, comparisonSampler: null }, { ubo: 1, textureView: view, comparisonSampler: smp }, 'x', 42]) {
      expect(() => fx0.setShadowSource(bad as any)).not.toThrow();
      expect(fx0.shadowSource).toBeNull();
    }
    // 缺省（从未 set）执行：组 1 = 兜底绑定组（bindGroups[1]：inject 组 0 之后、composite 之前）
    const { fx, rec } = active();
    const e = makeEncoder();
    fx.execute(e.encoder, TARGET, 0);
    expect(e.rec.computePasses).toBe(1);
    expect(e.rec.computeBindGroups.map((p) => p[0])).toEqual([0, 1]);
    const bg = e.rec.computeBindGroups[1][1] as any;      // createBindGroup 返回的绑定组对象 { d: 描述符 }
    expect(bg.d).toBe(rec.bindGroups[1]);                 // rec.bindGroups 记的是描述符本身
    expect(bg.d.label).toBe('VolumetricFog.Inject.ShadowFallbackBG');
    const ent = bg.d.entries;
    expect(ent.map((x: any) => x.binding)).toEqual([0, 1, 2]);
    // ① 兜底 UBO：512 B、UNIFORM | COPY_DST；prepare 内 writeBuffer 全零（128 floats = FROXEL_FOG_SHADOW_UNIFORM_BYTES / 4）
    expect(rec.writes.length).toBe(2);                    // [0] 兜底阴影 UBO 全零；[1] 雾 UBO 40 floats
    expect(rec.writes[0].length).toBe(FROXEL_FOG_SHADOW_UNIFORM_BYTES / 4);
    expect(rec.writes[0].every((v) => v === 0)).toBe(true);
    const fbUbo = ent[0].resource.buffer;
    expect(fbUbo.label).toBe('VolumetricFog.ShadowFallbackUBO');
    expect(fbUbo.size).toBe(FROXEL_FOG_SHADOW_UNIFORM_BYTES);
    expect(fbUbo.d.usage).toBe(GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    // ② 兜底纹理：1×1×1 depth32float、只 TEXTURE_BINDING、视图 dimension '2d-array'
    const fbTex = rec.textures[2];
    expect(fbTex.label).toBe('VolumetricFog.ShadowFallback');
    expect(fbTex.format).toBe('depth32float');
    expect(fbTex.size).toEqual({ width: 1, height: 1, depthOrArrayLayers: 1 });
    expect(fbTex.usage).toBe(GPUTextureUsage.TEXTURE_BINDING);
    expect(ent[1].resource.dimension).toBe('2d-array');
    expect(ent[1].resource.label).toBe('VolumetricFog.ShadowFallback');
    expect(ent[1].resource.viewDesc.dimension).toBe('2d-array');
    // ③ 兜底采样器：compare 'less'（第 3 个 sampler = vol / pos 之后）
    expect(ent[2].resource.desc).toEqual({ compare: 'less' });
    expect(rec.samplerDescs[2]).toEqual({ compare: 'less' });
  });

  it('【状态 / 转移 / 活性】合法源 → shadowSource 同一引用、组 1 三项 resource 就是源的 ubo / textureView / comparisonSampler；同对象重复 set 不重建绑定组；换对象 / 置 null / 非法源下一帧重建（新源 / 回兜底）；重建只动组 1 绑定组', () => {
    const { fx, rec } = active();
    let destroyed = 0;
    const A = mkSrc('A', () => { destroyed++; });
    const B = mkSrc('B');
    fx.setShadowSource(A);
    expect(fx.shadowSource).toBe(A);
    const e1 = makeEncoder();
    fx.execute(e1.encoder, TARGET, 0);
    expect(e1.rec.computeOps).toEqual(['pipeline', 'bg:0', 'bg:1', 'dispatch']);
    const bgA = rec.bindGroups[1];                     // [0] inject 组 0；[1] 组 1 阴影；[2] composite
    const bgObjA = e1.rec.computeBindGroups[1][1];
    expect((bgObjA as any).d).toBe(bgA);
    expect(bgA.label).toBe('VolumetricFog.Inject.ShadowBG');
    expect(bgA.layout).toBe(rec.computePipelines[0].layout.d.bindGroupLayouts[1]);
    expect(bgA.layout.entries).toBe(rec.bglEntries[1]);
    expect(bgA.entries).toEqual([
      { binding: 0, resource: { buffer: A.ubo } },
      { binding: 1, resource: A.textureView },
      { binding: 2, resource: A.comparisonSampler },
    ]);
    // ② 同对象重复 set：不重建绑定组（rec.bindGroups 计数不变），下一帧仍绑同一个绑定组对象
    const nBg = rec.bindGroups.length;
    fx.setShadowSource(A);
    fx.setShadowSource(A);
    const e2 = makeEncoder();
    fx.execute(e2.encoder, TARGET, 0);
    expect(rec.bindGroups.length).toBe(nBg);
    expect(e2.rec.computeBindGroups[1][1]).toBe(bgObjA);
    // ③ 换对象 → 下一帧重建，绑新源三件；仍用同一组 1 BGL / 管线
    fx.setShadowSource(B);
    expect(fx.shadowSource).toBe(B);
    const e3 = makeEncoder();
    fx.execute(e3.encoder, TARGET, 0);
    expect(rec.bindGroups.length).toBe(nBg + 1);
    const bgB = rec.bindGroups[nBg];
    expect((e3.rec.computeBindGroups[1][1] as any).d).toBe(bgB);
    expect(bgB.label).toBe('VolumetricFog.Inject.ShadowBG');
    expect(bgB.layout).toBe(bgA.layout);
    expect(bgB.entries).toEqual([
      { binding: 0, resource: { buffer: B.ubo } },
      { binding: 1, resource: B.textureView },
      { binding: 2, resource: B.comparisonSampler },
    ]);
    // 置 null → 下一帧回兜底三项（新建兜底绑定组，不复用首帧那个）
    fx.setShadowSource(null);
    expect(fx.shadowSource).toBeNull();
    const e4 = makeEncoder();
    fx.execute(e4.encoder, TARGET, 0);
    expect(rec.bindGroups.length).toBe(nBg + 2);
    const bgFb = rec.bindGroups[nBg + 1];
    expect((e4.rec.computeBindGroups[1][1] as any).d).toBe(bgFb);
    expect(bgFb.label).toBe('VolumetricFog.Inject.ShadowFallbackBG');
    expect(bgFb.entries[0].resource.buffer.label).toBe('VolumetricFog.ShadowFallbackUBO');
    expect(bgFb.entries[1].resource.label).toBe('VolumetricFog.ShadowFallback');
    expect(bgFb.entries[1].resource.dimension).toBe('2d-array');
    expect(bgFb.entries[2].resource.desc).toEqual({ compare: 'less' });
    // 当前已是 null：非法源净化成 null = 同值 → 不重建（绑定组计数不变，仍绑同一个兜底绑定组对象）
    const bgObjFb = e4.rec.computeBindGroups[1][1];
    fx.setShadowSource({ ubo: A.ubo, textureView: B.textureView } as any);
    expect(fx.shadowSource).toBeNull();
    const e5 = makeEncoder();
    fx.execute(e5.encoder, TARGET, 0);
    expect(rec.bindGroups.length).toBe(nBg + 2);
    expect(e5.rec.computeBindGroups[1][1]).toBe(bgObjFb);
    // 有源时给非法源 → 净化成 null ≠ 当前源 → 下一帧重建回兜底（不再用 A 的资源）
    fx.setShadowSource(A);
    const e6 = makeEncoder();
    fx.execute(e6.encoder, TARGET, 0);
    expect(rec.bindGroups.length).toBe(nBg + 3);
    expect((e6.rec.computeBindGroups[1][1] as any).d.entries[1].resource).toBe(A.textureView);
    fx.setShadowSource({ ubo: A.ubo, textureView: B.textureView } as any);
    expect(fx.shadowSource).toBeNull();
    const e7 = makeEncoder();
    fx.execute(e7.encoder, TARGET, 0);
    expect(rec.bindGroups.length).toBe(nBg + 4);
    expect(rec.bindGroups[nBg + 3].label).toBe('VolumetricFog.Inject.ShadowFallbackBG');
    expect((e7.rec.computeBindGroups[1][1] as any).d).toBe(rec.bindGroups[nBg + 3]);
    // 重建只动组 1 绑定组：管线 / 模块 / BGL / 纹理 / 缓冲 / 采样器计数都不变（7 帧各 1 次雾 UBO 写 + 首帧 1 次兜底零填充）
    expect([rec.computePipelines.length, rec.modules.length, rec.bglEntries.length, rec.textures.length, rec.buffers.length, rec.samplers]).toEqual([1, 2, 3, 3, 2, 3]);
    expect(rec.writes.length).toBe(8);
    // 只借用不销毁：destroy 释放自己的雾 / 兜底资源，源对象一个不动
    expect(rec.destroyed).toEqual([]);
    fx.destroy();
    expect(destroyed).toBe(0);
    expect(fx.shadowSource).toBeNull();
    expect(rec.destroyed).toEqual(['VolumetricFog.UBO', 'VolumetricFog.Volume', 'VolumetricFog.Fallback', 'VolumetricFog.ShadowFallbackUBO', 'VolumetricFog.ShadowFallback']);
  });

  it('【后置条件 / 不变量】destroy()：shadowSource === null、释放兜底 UBO/纹理各一次、再次 destroy 幂等；之后 setShadowSource 不抛且保持 null（不重新持有外部 GPU 资源）；execute / prepare 空操作且不再建任何资源', () => {
    const { fx, rec } = active();
    const A = mkSrc('A');
    fx.setShadowSource(A);
    fx.prepare();
    fx.prepare();
    expect(fx.shadowSource).toBe(A);
    expect(rec.destroyed).toEqual([]);
    fx.destroy();
    expect(fx.shadowSource).toBeNull();
    expect(rec.destroyed).toEqual(['VolumetricFog.UBO', 'VolumetricFog.Volume', 'VolumetricFog.Fallback', 'VolumetricFog.ShadowFallbackUBO', 'VolumetricFog.ShadowFallback']);
    expect(() => fx.setShadowSource(A)).not.toThrow();
    expect(fx.shadowSource).toBeNull();
    expect(() => fx.setShadowSource(null)).not.toThrow();
    expect(() => fx.setShadowSource(undefined)).not.toThrow();
    fx.destroy();                                      // 幂等：不重复释放
    expect(rec.destroyed.length).toBe(5);
    const n = { bg: rec.bindGroups.length, tex: rec.textures.length, buf: rec.buffers.length, w: rec.writes.length, s: rec.samplers, bgl: rec.bglEntries.length };
    const e = makeEncoder();
    fx.execute(e.encoder, TARGET, 0);
    fx.prepare();
    expect([e.rec.computePasses, e.rec.renderPasses, e.rec.dispatches.length, e.rec.draws.length]).toEqual([0, 0, 0, 0]);
    expect(e.rec.computeBindGroups).toEqual([]);
    expect([rec.bindGroups.length, rec.textures.length, rec.buffers.length, rec.writes.length, rec.samplers, rec.bglEntries.length]).toEqual([n.bg, n.tex, n.buf, n.w, n.s, n.bgl]);
    expect(fx.sigmaPerM).toBe(1e-3);                   // 纯 CPU 读数仍可读
  });

  it('【不变量】注入 WGSL 组 1：三条 @group(1) 声明；唯一比较采样是 textureSampleCompareLevel(fogShadowTex, fogShadowCmp, …)（非 Level 版禁用）；太阳项 * vis)；ShadowUniforms 块与 SHADOW_RECEIVER_MODULE 空白归一后相等；关闭 / 出界 → 1.0；固定 3×3 PCF / 斜率偏置 / 过渡带公式原文', () => {
    // ④ 声明：@group(1) @binding(0..2) 三件（fragment 文本同时原样出现在注入着色器里）
    for (const line of [
      '@group(1) @binding(0) var<uniform> fogShadow : ShadowUniforms;',
      '@group(1) @binding(1) var fogShadowTex : texture_depth_2d_array;',
      '@group(1) @binding(2) var fogShadowCmp : sampler_comparison;',
    ]) {
      expect(FROXEL_FOG_SHADOW_WGSL, `SHADOW 缺行: ${line}`).toContain(line);
      expect(INJ, `INJECT 缺行: ${line}`).toContain(line);
    }
    // 可见度公式原文：级联选择 → 关闭 / 出界 1.0 → 过渡带 smoothstep 混合 → 精确路径 + 斜率偏置 + 3×3 PCF
    for (const line of [
      'fn froxelShadowCascade(viewDist : f32) -> i32 {',
      'if (viewDist < fogShadow.splitEnds.x) { return 0; }',
      'if (viewDist < fogShadow.splitEnds.y) { return 1; }',
      'if (viewDist < fogShadow.splitEnds.z) { return 2; }',
      'return -1;',
      'fn froxelShadowPcf3x3(uv : vec2<f32>, ci : i32, refDepth : f32) -> f32 {',
      'let texelUV = FROXEL_SHADOW_PCF_TEXELS / fogShadow.params.w;',
      'for (var dy : i32 = -1; dy <= 1; dy++) {',
      'for (var dx : i32 = -1; dx <= 1; dx++) {',
      'let tap = uv + vec2<f32>(f32(dx), f32(dy)) * texelUV;',
      'sum = sum + textureSampleCompareLevel(fogShadowTex, fogShadowCmp, tap, ci, refDepth);',
      'return sum / 9.0;',
      'fn froxelShadowCascadeFactor(ci : i32, relEye : vec3<f32>) -> f32 {',
      'let pos = relEye + fogShadow.camToCenter[ci].xyz;',
      'let lp = fogShadow.cascadeRotProj[ci] * vec4<f32>(pos, 1.0);',
      'let proj = lp.xyz / lp.w;',
      'if (proj.x < -1.0 || proj.x > 1.0 || proj.y < -1.0 || proj.y > 1.0 || proj.z < 0.0 || proj.z >= 1.0) {',
      'return 1.0;',
      'let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - 0.5 * proj.y);',
      'let texelM = texelW * fogShadow.zRanges.w;',
      'let biasM = fogShadow.params2.w + texelM * fogShadow.camToCenter[ci].w * FROXEL_SHADOW_BIAS_SLOPE;',
      'let refDepth = proj.z - biasM / (zRange * fogShadow.zRanges.w);',
      'return froxelShadowPcf3x3(uv, ci, refDepth);',
      'fn froxelShadowVisibility(relEye : vec3<f32>, viewDist : f32) -> f32 {',
      'if (fogShadow.params.x < 0.5) { return 1.0; }',
      'if (ci < 0) { return 1.0; }',
      'let band = (farEnd - nearEnd) * FROXEL_SHADOW_BLEND_FRACTION;',
      'let t = clamp((viewDist - (farEnd - band)) / max(band, 1e-12), 0.0, 1.0);',
      'let w = t * t * (3.0 - 2.0 * t);',
      'let f0 = froxelShadowCascadeFactor(ci, relEye);',
      'f1 = froxelShadowCascadeFactor(ci + 1, relEye);',
      'return mix(f0, f1, w);',
    ]) expect(FROXEL_FOG_SHADOW_WGSL, `SHADOW 缺行: ${line}`).toContain(line);
    // 注入端：太阳项 * vis)；环境项不乘；vis 只在太阳增益 > 0 时求值；relEye = dir * tNorm、viewDist = tNorm
    for (const line of [
      'var vis = 1.0;',
      'if (u.ambientG.w > 0.0) {',
      'let tNorm = tC / FROXEL_EARTH_R;',
      'vis = froxelShadowVisibility(dir * tNorm, tNorm);',
      'let lPerM = u.sunColG.rgb * (u.ambientG.w * phase * tSun * vis) * rho + u.ambientG.rgb * rho;',
    ]) expect(INJ, `INJECT 缺行: ${line}`).toContain(line);
    // 常量嵌入值与导出常量一致
    expect(FROXEL_FOG_SHADOW_WGSL).toContain(`const FROXEL_SHADOW_BIAS_SLOPE : f32 = ${FROXEL_FOG_SHADOW_BIAS_SLOPE.toFixed(1)};`);
    expect(FROXEL_FOG_SHADOW_WGSL).toContain(`const FROXEL_SHADOW_PCF_TEXELS : f32 = ${FROXEL_FOG_SHADOW_PCF_TEXELS.toFixed(1)};`);
    expect(FROXEL_FOG_SHADOW_WGSL).toContain(`const FROXEL_SHADOW_BLEND_FRACTION : f32 = ${FROXEL_FOG_SHADOW_BLEND_FRACTION.toFixed(1)};`);
    // 只走比较采样：唯一采样是 textureSampleCompareLevel(fogShadowTex, fogShadowCmp, …)；禁非 Level 版；不 textureLoad、不跑 PCSS（不读 params2.x / params2.z）、无三元 ?、无反引号
    const code = stripWgslComments(FROXEL_FOG_SHADOW_WGSL);
    const injCode = stripWgslComments(INJ);
    expect(code.split('textureSampleCompareLevel(').length - 1).toBe(1);
    expect(injCode.split('textureSampleCompareLevel(').length - 1).toBe(1);
    expect(injCode.split('textureSampleCompare(').length - 1).toBe(0);
    expect(code).toContain('textureSampleCompareLevel(fogShadowTex, fogShadowCmp, ');
    expect(code).not.toContain('textureLoad(');
    expect(code).not.toContain('params2.x');
    expect(code).not.toContain('params2.z');
    expect(code).not.toContain('?');
    expect(injCode).not.toContain('?');
    expect(FROXEL_FOG_SHADOW_WGSL).not.toContain('\u0060');
    // 整个注入着色器只声明组 0（2 项）+ 组 1（3 项）；不把 SHADOW_RECEIVER_MODULE 的组 2 绑定拖进来
    const decls = injCode.match(/@group\(\d\) @binding\(\d\)/g) || [];
    expect(decls).toHaveLength(5);
    expect([...decls].sort()).toEqual(['@group(0) @binding(0)', '@group(0) @binding(1)', '@group(1) @binding(0)', '@group(1) @binding(1)', '@group(1) @binding(2)']);
    expect(injCode).not.toContain('@group(2)');
    expect(injCode.split('froxelShadowVisibility(').length - 1).toBe(2);   // 1 处定义 + 1 处调用
    expect(injCode.split('froxelShadowVisibility(dir * tNorm, tNorm)').length - 1).toBe(1);
    // composite 不碰组 1（只有 inject 采样阴影）
    for (const comp of [COMP_OFF, COMP_ON]) {
      expect(comp).not.toContain('fogShadow');
      expect(comp).not.toContain('@group(1)');
      expect(comp).not.toContain('textureSampleCompareLevel');
    }
    // 结构体对账：雾文本里的 struct ShadowUniforms {…} 块与 ShadowShader 接收端的块空白归一后逐字相等（名字 / 顺序 / 类型）
    const norm = (s: string): string => stripWgslComments(s).replace(/\s+/g, ' ').trim();
    const fogStruct = extractBlock(INJ, 'struct ShadowUniforms {');
    const recvStruct = extractBlock(SHADOW_RECEIVER_MODULE, 'struct ShadowUniforms {');
    expect(norm(recvStruct)).toBe('struct ShadowUniforms { cascadeMatrix : array<mat4x4<f32>, 3>, splitEnds : vec4<f32>, texelSizes : vec4<f32>, params : vec4<f32>, cascadeRotProj : array<mat4x4<f32>, 3>, camToCenter : array<vec4<f32>, 3>, params2 : vec4<f32>, zRanges : vec4<f32>, }');
    expect(norm(fogStruct)).toBe(norm(recvStruct));
    expect((INJ.match(/struct ShadowUniforms \{/g) || []).length).toBe(1);  // 全注入着色器只声明一次（不重定义）
    expect(fogStruct).toBe(extractBlock(FROXEL_FOG_SHADOW_WGSL, 'struct ShadowUniforms {'));
  });
});

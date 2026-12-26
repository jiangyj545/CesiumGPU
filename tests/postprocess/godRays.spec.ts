import { describe, expect, it, vi } from 'vitest';

// 真实 SunPosition 随时刻漂移 → 太阳 NDC 不定，pass 计数会闪；
// 打桩成确定性方向：identity viewProj 下投到 ndc=(0, -0.5)，
// 落在 flare 1.3 与 godRays 2.0 两个 margin 内。
vi.mock('../../src/scene/SunPosition', () => ({
  SunPosition: { computeSunDirection: () => [0, 0.5, -1] },
}));

import { PostProcessManager } from '../../src/postprocessing/PostProcessManager';
import { GodRaysPass } from '../../src/postprocessing/passes/GodRaysPass';
import { CompositePass } from '../../src/postprocessing/passes/CompositePass';
import type { CompositeFrameParams } from '../../src/postprocessing/passes/CompositePass';
import {
  defaultPostProcessConfig,
  sanitizeGodRaysParams,
  validatePostProcessConfig,
} from '../../src/postprocessing/PostProcessConfig';
import type { GodRaysParams, PostProcessConfig } from '../../src/postprocessing/PostProcessConfig';
import { GOD_RAYS_SHADER } from '../../src/shaders/postprocess/GodRaysShader';
import { COMPOSITE_SHADER, COMPOSITE_PARAMS_OFFSETS, COMPOSITE_PARAMS_UBO_SIZE } from '../../src/shaders/postprocess/CompositeShader';
import { UNDERWATER_FOG_SHADER } from '../../src/shaders/UnderwaterFogShader';
import { UnderwaterFog } from '../../src/effect/UnderwaterFog';
import type { Context } from '../../src/renderer/Context';
import type { Camera } from '../../src/scene/Camera';

// node 环境无 WebGPU 全局枚举 —— 桩范式照 tests/postprocess/postProcessManager.spec.ts
const g = globalThis as unknown as Record<string, unknown>;
g.GPUTextureUsage ??= { RENDER_ATTACHMENT: 0x10, TEXTURE_BINDING: 0x08, COPY_DST: 0x04 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUBufferUsage ??= { UNIFORM: 0x40, COPY_DST: 0x08 };

/** 记录型桩 device：统计创建调用（管线/绑定/UBO/纹理）与 writeBuffer。 */
function makeStubDevice() {
  const calls = {
    shaders: 0, bgls: 0, pipelines: 0, buffers: 0,
    bindGroups: 0, textures: 0, writeBuffer: 0,
  };
  const device = {
    createShaderModule: () => { calls.shaders++; return {}; },
    createBindGroupLayout: () => { calls.bgls++; return {}; },
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => { calls.pipelines++; return {}; },
    createBuffer: () => { calls.buffers++; return { destroy: () => undefined }; },
    createBindGroup: () => { calls.bindGroups++; return {}; },
    createTexture: () => { calls.textures++; return { createView: () => ({}) }; },
    createSampler: () => ({}),
    queue: { writeBuffer: () => { calls.writeBuffer++; } },
  } as unknown as GPUDevice;
  return { device, calls };
}

/** 记录型桩 encoder：收集 beginRenderPass 的 label（顺序 = 编码的 pass 链）。 */
function makeStubEncoder() {
  const labels: string[] = [];
  const encoder = {
    beginRenderPass: (desc: { label?: string }) => {
      labels.push(desc.label ?? '?');
      return {
        setPipeline: () => undefined,
        setBindGroup: () => undefined,
        draw: () => undefined,
        end: () => undefined,
      };
    },
  } as unknown as GPUCommandEncoder;
  return { encoder, labels };
}

/** identity viewProj 桩相机（列主序 values；配 mock 太阳 → ndc=(0,-0.5)）。 */
function makeStubCamera(): Camera {
  return {
    viewProjectionMatrix: {
      values: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    },
  } as unknown as Camera;
}

/** bloom(默认 5 级: 1+4+4) + composite + tone = 11 个基础 pass。 */
const BASE_PASS_COUNT = 11;

describe('PostProcessConfig godRays 夹取与默认值', () => {
  it('默认配置：godRays.enabled=false（90 页零回归），validate 无告警', () => {
    const cfg = defaultPostProcessConfig();
    expect(cfg.godRays.enabled).toBe(false);
    expect(cfg.godRays.intensity).toBeCloseTo(0.6);
    expect(cfg.godRays.tint).toEqual([1.0, 0.93, 0.85]);
    expect(cfg.godRays.softLimit).toBe(0); // 波 F-B：缺省 0 = 关闭软限幅（旧直加逐位不变）
    expect(validatePostProcessConfig(cfg)).toEqual([]);
  });

  it('sanitizeGodRaysParams：数值域夹取', () => {
    const mk = (over: Partial<ReturnType<typeof defaultPostProcessConfig>['godRays']>) =>
      sanitizeGodRaysParams({ ...defaultPostProcessConfig().godRays, ...over });
    expect(mk({ intensity: -1 }).intensity).toBe(0);
    expect(mk({ intensity: 99 }).intensity).toBe(4);
    expect(mk({ decay: 0.2 }).decay).toBe(0.5);
    expect(mk({ decay: 1.5 }).decay).toBeCloseTo(0.999);
    expect(mk({ density: 0.01 }).density).toBeCloseTo(0.1);
    expect(mk({ density: 9 }).density).toBe(3);
    expect(mk({ weight: -1 }).weight).toBe(0);
    expect(mk({ weight: 5 }).weight).toBe(2);
    expect(mk({ threshold: -1 }).threshold).toBe(0);
    expect(mk({ threshold: 9 }).threshold).toBe(4);
    // 波 F-B：softLimit 合法域 [0, 8]，域内正常值原样保留
    expect(mk({ softLimit: -1 }).softLimit).toBe(0);
    expect(mk({ softLimit: 99 }).softLimit).toBe(8);
    expect(mk({ softLimit: 2.5 }).softLimit).toBe(2.5);
  });

  it('sanitizeGodRaysParams：NaN 归到域下界（不抛异常打崩渲染循环）', () => {
    const gr = sanitizeGodRaysParams({
      ...defaultPostProcessConfig().godRays,
      intensity: NaN, decay: NaN, density: NaN, weight: NaN, threshold: NaN,
      tint: [NaN, 99, -1], softLimit: NaN,
    });
    expect(gr.intensity).toBe(0);
    expect(gr.decay).toBe(0.5);
    expect(gr.density).toBeCloseTo(0.1);
    expect(gr.weight).toBe(0);
    expect(gr.threshold).toBe(0);
    expect(gr.tint).toEqual([0, 4, 0]);
    expect(gr.softLimit).toBe(0); // NaN → 0（关闭，不穿透进 UBO）
    // 非有限 ±Inf 同样归 0（Number.isFinite 门：非有限即关闭，不给 shader 送 Inf/NaN）
    expect(sanitizeGodRaysParams({ ...defaultPostProcessConfig().godRays, softLimit: Infinity }).softLimit).toBe(0);
    expect(sanitizeGodRaysParams({ ...defaultPostProcessConfig().godRays, softLimit: -Infinity }).softLimit).toBe(0);
  });
});

describe('GodRaysPass（桩 device）', () => {
  it('prepare 懒创建管线/BGL/UBO 且幂等；execute 编码单个 render pass', () => {
    const { device, calls } = makeStubDevice();
    const pass = new GodRaysPass(device, 'rgba16float');

    pass.prepare();
    expect(calls.pipelines).toBe(1);
    expect(calls.bgls).toBe(1);
    expect(calls.buffers).toBe(1);

    pass.prepare(); // 幂等：不重复创建
    expect(calls.pipelines).toBe(1);

    const { encoder, labels } = makeStubEncoder();
    pass.execute(encoder, {} as GPUBindGroup, {} as GPUTextureView, {
      sunUv: [0.5, 0.75],
      intensity: 0.6,
      decay: 0.96,
      density: 0.92,
      weight: 0.45,
      threshold: 1.0,
      aspect: 16 / 9,
      tint: [1.0, 0.93, 0.85],
    });
    expect(labels).toEqual(['PostProcess.GodRays']);
    expect(calls.writeBuffer).toBe(1); // 每帧参数 UBO 下发

    pass.destroy();
  });

  it('shader 源串含径向 march 关键量（decay/STEPS/亮度 mask）', () => {
    expect(GOD_RAYS_SHADER).toContain('illum *= params.decay');
    expect(GOD_RAYS_SHADER).toContain('const STEPS');
    expect(GOD_RAYS_SHADER).toContain('lum - params.threshold');
  });
});

describe('PostProcessManager godRays 链插入（桩 device + 桩太阳）', () => {
  it('默认参数零回归：manager.enabled=false 时 execute 不编码任何 pass', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    const { encoder, labels } = makeStubEncoder();
    manager.execute(encoder, {} as GPUTextureView, {} as GPUTextureView, 0, makeStubCamera());
    expect(labels.length).toBe(0);
  });

  it('godRays.enabled=false（后处理开）：execute 链不含 GodRays pass', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    manager.enabled = true;
    expect(manager.godRays.enabled).toBe(false); // 默认关闭

    const { encoder, labels } = makeStubEncoder();
    manager.execute(encoder, {} as GPUTextureView, {} as GPUTextureView, 0, makeStubCamera());
    expect(labels.length).toBe(BASE_PASS_COUNT);
    expect(labels).not.toContain('PostProcess.GodRays');
  });

  it('godRays.enabled=true：Composite 前插入恰好一个 GodRays pass（顺序断言）', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    manager.enabled = true;
    manager.godRays.enabled = true;

    const { encoder, labels } = makeStubEncoder();
    manager.execute(encoder, {} as GPUTextureView, {} as GPUTextureView, 0, makeStubCamera());

    expect(labels.filter((l) => l === 'PostProcess.GodRays').length).toBe(1);
    expect(labels.length).toBe(BASE_PASS_COUNT + 1);
    // 顺序：GodRays 在 Composite 之前（Composite 采样其输出）
    const gi = labels.indexOf('PostProcess.GodRays');
    const ci = labels.indexOf('PostProcess.Composite');
    expect(gi).toBeGreaterThanOrEqual(0);
    expect(ci).toBeGreaterThan(gi);
  });

  it('运行时开关往返：off→on→off pass 数随之增减（bindGroup 重建路径）', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    manager.enabled = true;

    const run = () => {
      const { encoder, labels } = makeStubEncoder();
      manager.execute(encoder, {} as GPUTextureView, {} as GPUTextureView, 0, makeStubCamera());
      return labels;
    };
    expect(run().length).toBe(BASE_PASS_COUNT);          // off
    manager.godRays.enabled = true;
    expect(run().length).toBe(BASE_PASS_COUNT + 1);      // on
    expect(run().length).toBe(BASE_PASS_COUNT + 1);      // on 稳定帧
    manager.godRays.enabled = false;
    expect(run().length).toBe(BASE_PASS_COUNT);          // off 回落
  });

  it('getConfig 快照含 godRays 且 validate 通过', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    manager.godRays.enabled = true;
    const cfg = manager.getConfig();
    expect(cfg.godRays.enabled).toBe(true);
    expect(manager.validate()).toEqual([]);
    manager.godRays.decay = 3; // 越界 → validate 告警
    expect(manager.validate().some((p) => p.includes('godRays.decay'))).toBe(true);
  });
});

describe('projectSun margin 语义（桩太阳 + 桩相机）', () => {
  it('返回 uv + ndc；margin 收紧可屏蔽（god rays 余晖放宽的对照面）', () => {
    const cam = makeStubCamera();
    const sun = PostProcessManager.projectSun(cam);
    expect(sun).not.toBeNull();
    expect(sun!.ndc).toEqual([0, -0.5]);
    expect(sun!.uv).toEqual([0.5, 0.75]); // 0.5 - (-0.5)*0.5

    // |ndc|=0.5：margin 0.3 内不可见，2.0 内可见
    expect(PostProcessManager.projectSun(cam, 0.3)).toBeNull();
    expect(PostProcessManager.projectSun(cam, 2.0)).not.toBeNull();
  });
});

describe('UnderwaterFog sunShaft（Track G 水下光柱联动）', () => {
  it('sunShaftIntensity 默认 0（零回归），可经 opts / setter 设置', () => {
    const uw = new UnderwaterFog({} as unknown as Context);
    expect(uw.sunShaftIntensity).toBe(0);

    const uw2 = new UnderwaterFog({} as unknown as Context, { sunShaftIntensity: 1.5 });
    expect(uw2.sunShaftIntensity).toBe(1.5);
    uw2.setSunShaftIntensity(0.8);
    expect(uw2.sunShaftIntensity).toBe(0.8);
  });

  it('shader 源串：UWParams.sunShaft 字段 + HG 前向峰值 + shimmer 条纹调制', () => {
    // UBO 第 4 个 vec4（默认强度 0 = 乘 0 零贡献）
    expect(UNDERWATER_FOG_SHADER).toContain('sunShaft');
    expect(UNDERWATER_FOG_SHADER).toContain('uw.sunShaft.w');
    // HG 相位 4π 归一常数（双叶共用）
    expect(UNDERWATER_FOG_SHADER).toContain('12.566371');
    expect(UNDERWATER_FOG_SHADER).toContain('streak');
    // 复用已有 shimmer（波浪间隙漏光观感）+ Saltline 双叶混出的 ph 项
    expect(UNDERWATER_FOG_SHADER).toContain('ph * streak * shimmer');
  });

  it('Composite 源串含 godRays 采样输入与强度参数', () => {
    expect(COMPOSITE_SHADER).toContain('godTex');
    expect(COMPOSITE_SHADER).toContain('godRayIntensity');
    expect(COMPOSITE_SHADER).toContain('godRays * params.godRayIntensity');
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// 轨 E · GodRays 太阳同源覆盖（PostProcessManager.setSunDirection）· W5-D2a 前置
// 六属性（各 it 名/注释标注适用项）：
//   状态＝覆盖值（null 或地球→太阳单位向量）+ 后处理配置；
//   转移＝setSunDirection(合法 / null / 非法输入)、缺省 ↔ 覆盖 ↔ 清空；
//   前置条件＝合法输入须数组、长度 3、分量有限、len≥1e-6；
//   后置条件＝归一化私有副本 / 非法或 null 清空回退墙钟默认、不抛错、destroy 复位；
//   不变量＝覆盖永不改写其它 pass 配置、缺省路径（null）逐位走旧投影、getter 副本不污染内部；
//   活性＝反复切换 + 逐帧 execute 始终确定收敛到对应太阳位置且不抛错。
// ─────────────────────────────────────────────────────────────────────────────

/**
 * 带透视 w 的桩相机（列主序 m[col*4+row]）：cx=a·sx, cy=a·sy, cw=−sz。
 * 即 w 行 = (m[3], m[7], m[11], m[15]) = (0, 0, −1, 0)：m[11] = −1 在列 2、行 3 的位置。
 * sz<0 → 太阳在相机前方；sz>0 → 背后（w<0）；sz=0 → 恰在视平面（w=0，边界判 null）。
 */
function makeDirCamera(a: number): Camera {
  return {
    viewProjectionMatrix: {
      // 列 0=(a,0,0,0) 列 1=(0,a,0,0) 列 2=(0,0,1,−1) 列 3=(0,0,0,0)
      values: [a, 0, 0, 0, 0, a, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0],
    },
  } as unknown as Camera;
}

/** 桩 device + 按缓冲 label 归档的 writeBuffer 记录（比较各 pass 的 UBO 数值是否受覆盖影响）。 */
function makeRecordingDevice() {
  const writes: { label: string; data: number[] }[] = [];
  const device = {
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
    createBuffer: (desc?: { label?: string }) => ({ label: desc?.label ?? '?', destroy: () => undefined }),
    createBindGroup: () => ({}),
    createTexture: () => ({ createView: () => ({}), destroy: () => undefined }),
    createSampler: () => ({}),
    queue: {
      writeBuffer: (buffer: { label?: string }, _offset: number, data: ArrayLike<number>) => {
        writes.push({ label: buffer?.label ?? '?', data: Array.from(data) });
      },
    },
  } as unknown as GPUDevice;
  return { device, writes };
}

/** 用 recording device 跑一帧（identity 桩相机 + mock 墙钟太阳），返回本帧全部 UBO 写入 + pass 序列。 */
function runFrame(godRaysEnabled: boolean, setup?: (m: PostProcessManager) => void) {
  const rec = makeRecordingDevice();
  const manager = new PostProcessManager(rec.device, 'bgra8unorm');
  manager.enabled = true;
  manager.godRays.enabled = godRaysEnabled;
  setup?.(manager);
  const { encoder, labels } = makeStubEncoder();
  manager.execute(encoder, {} as GPUTextureView, {} as GPUTextureView, 0, makeStubCamera());
  return { manager, writes: rec.writes, labels };
}

/** 用桩相机跑一帧并捕获 GodRaysPass 收到的逐帧参数 p（未编码则 p=null）。 */
function captureGodRays(manager: PostProcessManager, camera: Camera) {
  const spy = vi.spyOn(GodRaysPass.prototype, 'execute');
  const { encoder, labels } = makeStubEncoder();
  try {
    manager.execute(encoder, {} as GPUTextureView, {} as GPUTextureView, 0, camera);
    const call = spy.mock.calls.find((c) => c[3] && typeof c[3] === 'object' && 'sunUv' in c[3]);
    const p = call ? (call[3] as unknown as { sunUv: [number, number]; intensity: number }) : null;
    return { labels: [...labels], p };
  } finally {
    spy.mockRestore();
  }
}

describe('setSunDirection：状态 / 归一化 / 非法输入（轨道 E）', () => {
  it('状态 + 不变量：缺省无覆盖且 godRays 仍缺省关；设置覆盖不改任何后处理配置字段、不改调用方数组', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    expect(manager.sunDirectionOverride).toBeNull();
    expect(manager.godRays.enabled).toBe(false);
    expect(defaultPostProcessConfig().godRays.enabled).toBe(false);
    const before = JSON.stringify(manager.getConfig());
    const input: [number, number, number] = [0.48, -0.36, -0.8];
    manager.setSunDirection(input);
    expect(JSON.stringify(manager.getConfig())).toBe(before); // bloom/godRays/lensFlare/toneMapping/exposure/fxaa 全不变
    expect(input).toEqual([0.48, -0.36, -0.8]);
  });

  it('转移 + 后置条件：任意有限非零长度入口即归一化存储；getter 返回副本（外部改动不污染内部不变量）', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    manager.setSunDirection([3, 4, 0]);
    const got = manager.sunDirectionOverride!;
    expect(got[0]).toBeCloseTo(0.6, 12);
    expect(got[1]).toBeCloseTo(0.8, 12);
    expect(got[2]).toBe(0);
    expect(Math.hypot(got[0], got[1], got[2])).toBeCloseTo(1, 12); // 不变量：存储值恒为单位长
    (got as unknown as number[])[0] = 99;
    expect(manager.sunDirectionOverride![0]).toBeCloseTo(0.6, 12);
  });

  it('前置条件/转移：非有限、零向量、短于 1e-6、非数组、长度≠3 → 清空覆盖回退墙钟默认，不抛错且不保留旧覆盖', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    const bad: unknown[] = [
      [NaN, 0, 1], [0, Infinity, 0], [0, 0, -Infinity], [0, 0, 0],
      [1e-9, 0, 0], [1, 2], [1, 2, 3, 4], 'north', { x: 1, y: 0, z: 0 },
      undefined, new Float32Array([0, 0, -1]),
    ];
    for (const b of bad) {
      manager.setSunDirection([0.6, 0, -0.8]); // 先置合法覆盖
      expect(manager.sunDirectionOverride).not.toBeNull();
      expect(() => manager.setSunDirection(b as [number, number, number])).not.toThrow();
      expect(manager.sunDirectionOverride).toBeNull();
    }
    manager.setSunDirection([0.6, 0, -0.8]);
    manager.setSunDirection(null); // 显式清空
    expect(manager.sunDirectionOverride).toBeNull();
  });

  it('前置条件：投影纯函数 projectSunDirection 对非法方向返回 null（与 setter 同门槛）', () => {
    const cam = makeDirCamera(1.5);
    expect(PostProcessManager.projectSunDirection(cam, [NaN, 0, -1])).toBeNull();
    expect(PostProcessManager.projectSunDirection(cam, [0, Infinity, -1])).toBeNull();
    expect(PostProcessManager.projectSunDirection(cam, [0, 0, 0])).toBeNull();
    expect(PostProcessManager.projectSunDirection(cam, [0, 1e-8, 0])).toBeNull();
    expect(PostProcessManager.projectSunDirection(cam, [1, 2] as unknown as [number, number, number])).toBeNull();
    expect(PostProcessManager.projectSunDirection(cam, null as unknown as [number, number, number])).toBeNull();
    expect(PostProcessManager.projectSunDirection(cam, new Float32Array([0, 0, -1]) as unknown as [number, number, number])).toBeNull();
  });

  it('后置条件：destroy 后覆盖复位为 null', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    manager.setSunDirection([0.6, 0, -0.8]);
    expect(manager.sunDirectionOverride).not.toBeNull();
    manager.destroy();
    expect(manager.sunDirectionOverride).toBeNull();
  });
});

describe('projectSunDirection / setSunDirection：屏幕投影与手算一致（轨道 E）', () => {
  // 桩相机 makeDirCamera(a)：cx=a·sx, cy=a·sy, cw=−sz（列主序，与 Matrix4.values 一致）
  it('画面内（含 y 翻转）：手算 ndc=(a·sx/−sz, a·sy/−sz)、uv=(ndc.x/2+0.5, 0.5−ndc.y/2)；非单位输入先归一化', () => {
    const cam = makeDirCamera(1.5);
    // dir (0.48, −0.36, −0.8)：cx=0.72, cy=−0.54, cw=0.8 → ndc (0.9, −0.675) → uv (0.95, 0.8375)
    const sun = PostProcessManager.projectSunDirection(cam, [0.48, -0.36, -0.8]);
    expect(sun).not.toBeNull();
    expect(sun!.ndc[0]).toBeCloseTo(0.9, 12);
    expect(sun!.ndc[1]).toBeCloseTo(-0.675, 12);
    expect(sun!.uv[0]).toBeCloseTo(0.95, 12);
    expect(sun!.uv[1]).toBeCloseTo(0.8375, 12); // ny<0 → 纹理 y > 0.5（y 翻转）
    // 同方向放大 2 倍（非单位）→ 投影一致（纯函数入口归一化）
    const sun2 = PostProcessManager.projectSunDirection(cam, [0.96, -0.72, -1.6]);
    expect(sun2!.ndc[0]).toBeCloseTo(sun!.ndc[0], 12);
    expect(sun2!.ndc[1]).toBeCloseTo(sun!.ndc[1], 12);
    // 正 ny → uv.y < 0.5：dir (0, 0.6, −0.8) → cx=0, cy=0.9, cw=0.8 → ndc (0, 1.125) → uv (0.5, −0.0625)
    const up = PostProcessManager.projectSunDirection(cam, [0, 0.6, -0.8]);
    expect(up!.ndc[1]).toBeCloseTo(1.125, 12);
    expect(up!.uv[1]).toBeCloseTo(-0.0625, 12);
  });

  it('屏外判定边界符号：|ndc|>margin → null；|ndc|=margin 取闭边界；1<|ndc|<1.3 为屏外余晖带', () => {
    const cam = makeDirCamera(1.5);
    // dir (0.6, 0, −0.8)：cx=0.9, cw=0.8 → ndc (1.125, 0) → uv (1.0625, 0.5)
    const edge = PostProcessManager.projectSunDirection(cam, [0.6, 0, -0.8], 2.0);
    expect(edge).not.toBeNull();
    expect(edge!.ndc[0]).toBeCloseTo(1.125, 12);
    expect(edge!.uv[0]).toBeCloseTo(1.0625, 12);
    expect(PostProcessManager.projectSunDirection(cam, [0.6, 0, -0.8], 1.0)).toBeNull(); // 超 1.0
    expect(PostProcessManager.projectSunDirection(cam, [0.6, 0, -0.8])).not.toBeNull(); // 默认 margin 1.3 内
    // dir (0.8, 0, −0.6)：f64 下 cx=1.2000000000000002、cw=0.6 → ndc=2.0000000000000004（超 2.0 约 4.4e-16）
    // 实现按闭边界 + SUN_NDC_EPSILON(1e-9) 容差判定 → 可见；margin 1.999（真屏外）仍 null
    const onEdge = PostProcessManager.projectSunDirection(cam, [0.8, 0, -0.6], 2.0);
    expect(onEdge).not.toBeNull();
    expect(onEdge!.ndc[0]).toBeCloseTo(2.0, 12);
    expect(onEdge!.uv[0]).toBeCloseTo(1.5, 12);
    expect(PostProcessManager.projectSunDirection(cam, [0.8, 0, -0.6], 1.999)).toBeNull();
    expect(PostProcessManager.projectSunDirection(cam, [0.8, 0, -0.6], 2.0 - 1e-6)).toBeNull(); // 超容差即真屏外
    // a=2.0 相机同一方向：cx=1.6, cw=0.6 → ndc 2.6667 > 2.0 → 超余晖边界 → null；放宽 margin 3.0 才可见
    const cam2 = makeDirCamera(2.0);
    expect(PostProcessManager.projectSunDirection(cam2, [0.8, 0, -0.6], 2.0)).toBeNull();
    expect(PostProcessManager.projectSunDirection(cam2, [0.8, 0, -0.6], 3.0)!.ndc[0]).toBeCloseTo(8 / 3, 12);
  });

  it('相机背后/视平面边界：sz>0 → cw<0 → null；sz=0 → cw=−0 ≤ 0 → null（与旧 projectSun 的 cw≤0 判定一致）', () => {
    const cam = makeDirCamera(1.5);
    expect(PostProcessManager.projectSunDirection(cam, [0, 0.6, 0.8])).toBeNull();   // w=−0.8 背后
    expect(PostProcessManager.projectSunDirection(cam, [0.6, 0.8, 0])).toBeNull();   // w=0 视平面（边界判 null）
    expect(PostProcessManager.projectSunDirection(cam, [0, 0.6, 0.8], 1e9)).toBeNull(); // 放宽 margin 也救不回背后
    expect(PostProcessManager.projectSunDirection(cam, [0, 0, -1])!.ndc).toEqual([0, 0]); // 正前方 → 屏心
  });

  it('execute 同帧生效：覆盖方向进入 GodRaysPass 的 sunUv（缺省 mock 太阳在该相机背后本不出光束）', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    manager.enabled = true;
    manager.godRays.enabled = true;
    const cam = makeDirCamera(1.5);
    // 对照：无覆盖 → mock 墙钟太阳 (0,0.5,−1) 取反为 (0,−0.5,1) → cw=−1 背后 → 不编码 GodRays
    const before = captureGodRays(manager, cam);
    expect(before.p).toBeNull();
    expect(before.labels.length).toBe(BASE_PASS_COUNT);
    // 覆盖后同帧出光束：sunUv 与手算一致、intensity = 缺省 0.6 × fade(0.9≤1 → 1)
    manager.setSunDirection([0.48, -0.36, -0.8]);
    const after = captureGodRays(manager, cam);
    expect(after.p).not.toBeNull();
    expect(after.p!.sunUv[0]).toBeCloseTo(0.95, 12);
    expect(after.p!.sunUv[1]).toBeCloseTo(0.8375, 12);
    expect(after.p!.intensity).toBeCloseTo(0.6, 12);
    expect(after.labels.length).toBe(BASE_PASS_COUNT + 1);
  });

  it('可见性判定跟随覆盖：屏外余晖带 fade 线性衰减；超 margin / 背后则整段 GodRays 不编码', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    manager.enabled = true;
    manager.godRays.enabled = true;
    const cam = makeDirCamera(1.5);
    // dir (0.6, 0, −0.8) → ndc 1.125 → fade = 1 − (1.125−1)/(2.0−1) = 0.875 → 0.6×0.875 = 0.525
    manager.setSunDirection([0.6, 0, -0.8]);
    const glow = captureGodRays(manager, cam);
    expect(glow.p).not.toBeNull();
    expect(glow.p!.sunUv[0]).toBeCloseTo(1.0625, 12);
    expect(glow.p!.sunUv[1]).toBeCloseTo(0.5, 12);
    expect(glow.p!.intensity).toBeCloseTo(0.6 * 0.875, 12);
    // 超余晖边界（a=2.0 相机下 ndc 2.667）→ sun=null → 不编码 GodRays，pass 数回落到基础链
    const cam2 = makeDirCamera(2.0);
    manager.setSunDirection([0.8, 0, -0.6]);
    const gone = captureGodRays(manager, cam2);
    expect(gone.p).toBeNull();
    expect(gone.labels.length).toBe(BASE_PASS_COUNT);
    expect(gone.labels).not.toContain('PostProcess.GodRays');
    // 背后 → 同样不出光束
    manager.setSunDirection([0, 0.6, 0.8]);
    expect(captureGodRays(manager, cam).p).toBeNull();
  });
});

describe('setSunDirection(null) 零回归 与 逐帧活性（轨道 E）', () => {
  it('后置条件：setSunDirection(null) 后与从未设置覆盖的实例逐位一致（缺省投影/逐帧参数/pass 链）', () => {
    const { device } = makeStubDevice();
    const oldM = new PostProcessManager(device, 'bgra8unorm');
    const newM = new PostProcessManager(device, 'bgra8unorm');
    for (const m of [oldM, newM]) { m.enabled = true; m.godRays.enabled = true; }
    const cam = makeStubCamera(); // identity：mock 墙钟太阳 (0,0.5,−1) 取反 → ndc (0,−0.5) → uv (0.5,0.75)
    const oldP = captureGodRays(oldM, cam);
    newM.setSunDirection([0.48, -0.36, -0.8]); // 先覆盖（identity 下会投到 uv (0.74, 0.68)）
    newM.setSunDirection(null);                // 再清空
    const newP = captureGodRays(newM, cam);
    expect(newP.labels).toEqual(oldP.labels);
    expect(newP.p).toEqual(oldP.p); // sunUv [0.5,0.75]、intensity 0.6：与旧墙钟路径逐位相同
    expect(oldP.p!.sunUv).toEqual([0.5, 0.75]);
    expect(newP.p!.intensity).toBe(0.6);
    // 静态缺省入口行为/签名不变：仍按 (camera, margin) 取墙钟太阳并投影
    expect(PostProcessManager.projectSun(cam)).toEqual({ uv: [0.5, 0.75], ndc: [0, -0.5] });
  });

  it('活性：覆盖↔null↔余晖带↔背后↔非法 反复切换 3 轮，每帧结果确定且不抛错', () => {
    const { device } = makeRecordingDevice(); // 其纹理桩带 destroy → 末尾 manager.destroy() 可安全清理 RT
    const manager = new PostProcessManager(device, 'bgra8unorm');
    manager.enabled = true;
    manager.godRays.enabled = true;
    const cam = makeDirCamera(1.5);
    const steps: { dir: [number, number, number] | null; visible: boolean; uv?: [number, number] }[] = [
      { dir: [0.48, -0.36, -0.8], visible: true, uv: [0.95, 0.8375] },
      { dir: null, visible: false },                          // mock 墙钟太阳在该相机背后
      { dir: [0.6, 0, -0.8], visible: true, uv: [1.0625, 0.5] }, // 屏外余晖带（1<|ndc|<2）
      { dir: [0, 0.6, 0.8], visible: false },                 // 相机背后
      { dir: [NaN, 0, 0], visible: false },                   // 非法 → 清空覆盖 → 墙钟（仍背后）
    ];
    for (let round = 0; round < 3; round++) {
      for (const s of steps) {
        expect(() => manager.setSunDirection(s.dir)).not.toThrow();
        const { labels, p } = captureGodRays(manager, cam);
        expect(labels.filter((l) => l === 'PostProcess.GodRays').length).toBe(s.visible ? 1 : 0);
        if (s.visible) {
          expect(p).not.toBeNull();
          expect(p!.sunUv[0]).toBeCloseTo(s.uv![0], 12);
          expect(p!.sunUv[1]).toBeCloseTo(s.uv![1], 12);
        } else {
          expect(p).toBeNull();
        }
      }
    }
    manager.destroy();
    expect(manager.sunDirectionOverride).toBeNull();
  });
});

describe('setSunDirection：不影响 bloom / toneMapping / fxaa / 其它 pass 参数与缺省（轨道 E）', () => {
  /** 取 CompositePass 本帧收到的合成参数（lensFlare 缺省开 → 不传 setup 时用它看缺省行为）。 */
  function captureComposite(manager: PostProcessManager, cam: Camera): CompositeFrameParams {
    const spy = vi.spyOn(CompositePass.prototype, 'execute');
    const { encoder } = makeStubEncoder();
    try {
      manager.execute(encoder, {} as GPUTextureView, {} as GPUTextureView, 3, cam);
      return spy.mock.calls[0][3] as unknown as CompositeFrameParams;
    } finally {
      spy.mockRestore();
    }
  }

  it('不变量：UBO 字节级对比 —— 设置覆盖前后 Bright / Down* / Up* / ToneMap 的逐帧写入完全一致（godRays 关）', () => {
    const base = runFrame(false, (m) => { m.lensFlare.enabled = false; });
    const over = runFrame(false, (m) => {
      m.lensFlare.enabled = false;
      m.setSunDirection([0.48, -0.36, -0.8]); // identity 桩相机 → sun=uv(0.74, 0.68)
    });
    expect(over.labels).toEqual(base.labels); // pass 链顺序/数量一致（无 GodRays、无额外 pass）
    const nonSun = (w: { label: string; data: number[] }[]) =>
      w.filter((x) => !x.label.includes('Composite') && !x.label.includes('GodRays'));
    const a = nonSun(base.writes);
    const b = nonSun(over.writes);
    expect(a.length).toBeGreaterThan(0);
    expect(a.some((x) => x.label.includes('Bright'))).toBe(true);
    expect(a.some((x) => x.label.includes('ToneMap'))).toBe(true); // bloom 金字塔 + ToneMapping 确实写了 UBO
    expect(b).toEqual(a); // bloom / toneMapping 参数逐字节不变
  });

  it('不变量：lensFlare 关闭时 composite 的太阳无关字段不变、flareIntensity 与 godRayIntensity 恒 0', () => {
    const mk = () => {
      const { device } = makeStubDevice();
      const m = new PostProcessManager(device, 'bgra8unorm');
      m.enabled = true;
      m.lensFlare.enabled = false;
      return m;
    };
    const cam = makeStubCamera();
    const a = captureComposite(mk(), cam);
    const m2 = mk();
    m2.setSunDirection([0.48, -0.36, -0.8]);
    const b = captureComposite(m2, cam);
    for (const p of [a, b]) {
      expect(p.flareIntensity).toBe(0);
      expect(p.godRayIntensity).toBe(0); // godRays.enabled=false（缺省）
    }
    // 太阳无关字段全等：bloomIntensity/flareIntensity/ghosts/time/dirtStrength/aspect/godRayIntensity
    const nonSunFields = (p: CompositeFrameParams) => ({
      bloomIntensity: p.bloomIntensity, flareIntensity: p.flareIntensity, ghosts: p.ghosts,
      time: p.time, dirtStrength: p.dirtStrength, aspect: p.aspect, godRayIntensity: p.godRayIntensity,
    });
    expect(nonSunFields(b)).toEqual(nonSunFields(a));
    expect(a.sunUv).toEqual([0.5, 0.75]);
    expect(b.sunUv[0]).toBeCloseTo(0.74, 12); // 唯一随太阳屏幕位置走的槽
    expect(b.sunUv[1]).toBeCloseTo(0.68, 12);
  });

  it('缺省语义：fxaa/toneMapping/exposure/bloom/godRays 缺省值不因新 API 改变；覆盖只决定太阳屏幕位置', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    const cfg0 = defaultPostProcessConfig();
    manager.setSunDirection([0.48, -0.36, -0.8]);
    const cfg = manager.getConfig();
    expect(cfg.godRays).toEqual(cfg0.godRays); // godRays 仍缺省 disabled + 原参数
    expect(cfg.bloom).toEqual(cfg0.bloom);
    expect(cfg.lensFlare).toEqual(cfg0.lensFlare);
    expect(cfg.fxaa).toEqual(cfg0.fxaa);
    expect(cfg.toneMapping).toBe('aces');
    expect(cfg.exposure).toBe(1.0);
    expect(manager.taaActive).toBe(false);
    expect(manager.validate()).toEqual([]);
  });

  it('同源语义：覆盖后 LensFlare（缺省 enabled=true）与 GodRays 共用同一次投影 → 位置/可见性都跟随覆盖太阳', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    manager.enabled = true; // 缺省 lensFlare.enabled=true、godRays.enabled=false（零回归）
    const cam = makeStubCamera();
    const dflt = captureComposite(manager, cam);
    expect(dflt.flareIntensity).toBeCloseTo(0.8, 12); // 墙钟太阳可见 → flare 原强度
    expect(dflt.sunUv).toEqual([0.5, 0.75]);
    expect(dflt.godRayIntensity).toBe(0); // GodRays 仍缺省关
    manager.setSunDirection([0.48, -0.36, -0.8]); // identity cam：ndc (0.48, −0.36) → uv (0.74, 0.68)
    const over = captureComposite(manager, cam);
    expect(over.flareIntensity).toBeCloseTo(0.8, 12);
    expect(over.sunUv[0]).toBeCloseTo(0.74, 12);
    expect(over.sunUv[1]).toBeCloseTo(0.68, 12);
    expect(over.godRayIntensity).toBe(0);
    // 背后判定（透视桩相机 cx=a·sx, cw=−sz）：覆盖指向相机背后 → sun=null → flare / GodRays 都不出
    const { device: dev2 } = makeStubDevice();
    const m2 = new PostProcessManager(dev2, 'bgra8unorm');
    m2.enabled = true; // 缺省 lensFlare.enabled=true
    m2.setSunDirection([0, 0.6, 0.8]); // sz>0 → cw=−0.8 < 0
    const behind = captureComposite(m2, makeDirCamera(1.5));
    expect(behind.flareIntensity).toBe(0);
    expect(behind.godRayIntensity).toBe(0);
  });
});

describe('godRays.softLimit 高光软限幅（波 F-B；缺省 0 = 旧直加逐位不变）', () => {
  /** 取 CompositePass 本帧收到的合成参数（桩 device + identity 桩相机；mock 太阳可见）。 */
  function captureCompositeSoft(manager: PostProcessManager) {
    const spy = vi.spyOn(CompositePass.prototype, 'execute');
    const { encoder } = makeStubEncoder();
    try {
      manager.execute(encoder, {} as GPUTextureView, {} as GPUTextureView, 0, makeStubCamera());
      return spy.mock.calls[0][3] as unknown as CompositeFrameParams;
    } finally {
      spy.mockRestore();
    }
  }

  it('UBO 不扩张：Composite UBO 仍 64 B（16 floats），k 写在 @52（float[13]）；缺省/godRays 关时为 0', () => {
    // identity 相机 + mock 太阳 ndc (0,−0.5) → 可见、fade=1 → godRayIntensity = 0.6
    const on = runFrame(true, (m) => { m.godRays.softLimit = 2.0; });
    const comp = on.writes.filter((w) => w.label.includes('Composite'));
    expect(comp.length).toBe(1);
    expect(comp[0].data.length).toBe(16); // 64 B / 4，未扩张到 80 B
    expect(comp[0].data[48 >> 2]).toBeCloseTo(Math.fround(0.6), 12); // godRayIntensity @48（f32 舍入值，旧槽位不变）
    expect(comp[0].data[52 >> 2]).toBe(2.0);            // godRaySoftLimit @52（原 pad 槽）
    // 缺省 softLimit = 0 → 槽位 0（= select 恒等 → 旧直加）
    const dflt = runFrame(true).writes.filter((w) => w.label.includes('Composite'));
    expect(dflt[0].data.length).toBe(16);
    expect(dflt[0].data[52 >> 2]).toBe(0);
    // godRays 关闭：即使 softLimit 非 0，Composite 也收 0
    const off = runFrame(false, (m) => { m.godRays.softLimit = 2.0; }).writes.filter((w) => w.label.includes('Composite'));
    expect(off[0].data.length).toBe(16);
    expect(off[0].data[48 >> 2]).toBe(0);
    expect(off[0].data[52 >> 2]).toBe(0);
  });

  it('透传：Composite 收到 sanitize 后的 softLimit（域内原样/越界夹取/NaN→0）；关闭或太阳屏外时 0', () => {
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    manager.enabled = true;
    manager.godRays.enabled = true;
    manager.godRays.softLimit = 1.5;
    expect(captureCompositeSoft(manager).godRaySoftLimit).toBe(1.5);
    expect(manager.godRays.softLimit).toBe(1.5); // 域内值不被改写
    manager.godRays.softLimit = 99; // 越界 → 8
    expect(captureCompositeSoft(manager).godRaySoftLimit).toBe(8);
    manager.godRays.softLimit = -3; // 负 → 0
    expect(captureCompositeSoft(manager).godRaySoftLimit).toBe(0);
    manager.godRays.softLimit = NaN; // NaN → 0（不穿透进 UBO）
    expect(captureCompositeSoft(manager).godRaySoftLimit).toBe(0);
    manager.godRays.softLimit = 3.25;
    manager.godRays.enabled = false; // 关闭 → 0
    expect(captureCompositeSoft(manager).godRaySoftLimit).toBe(0);
    // 开启但太阳不在画面（透视桩相机 + 覆盖指向背后 → sun=null）→ 0
    manager.godRays.enabled = true;
    manager.setSunDirection([0, 0.6, 0.8]);
    const spy = vi.spyOn(CompositePass.prototype, 'execute');
    const { encoder } = makeStubEncoder();
    try {
      manager.execute(encoder, {} as GPUTextureView, {} as GPUTextureView, 0, makeDirCamera(1.5));
      const p = spy.mock.calls[0][3] as unknown as CompositeFrameParams;
      expect(p.godRayIntensity).toBe(0);
      expect(p.godRaySoftLimit).toBe(0);
    } finally {
      spy.mockRestore();
    }
  });

  it('WGSL 守卫：@52 成员、软限幅式、select 门控 k>0；旧直加回退与 pad 已移除', () => {
    expect(COMPOSITE_SHADER).toContain('godRaySoftLimit: f32,');
    expect(COMPOSITE_SHADER).toContain('// @52');
    // 偏移常量是 TS 导出侧（不在 WGSL 文本里）：直接钉导出值
    expect(COMPOSITE_PARAMS_OFFSETS.godRaySoftLimit).toBe(52);
    expect(COMPOSITE_PARAMS_UBO_SIZE).toBe(64);
    expect(COMPOSITE_SHADER).toContain('let godAdd = godRays * params.godRayIntensity;');
    expect(COMPOSITE_SHADER).toContain('let gl = dot(godAdd, vec3<f32>(0.2126, 0.7152, 0.0722));');
    expect(COMPOSITE_SHADER).toContain(
      'select(godAdd, godAdd / (1.0 + params.godRaySoftLimit * max(gl, 0.0)), params.godRaySoftLimit > 0.0)');
    expect(COMPOSITE_SHADER).toContain('+ flareMasked + godAddLim;');
    expect(COMPOSITE_SHADER).not.toContain('+ godRays * params.godRayIntensity'); // 旧直加不得残留（会绕过 k>0）
    expect(COMPOSITE_SHADER).not.toContain('pad            : f32');
  });

  it('零回归（数值对照）：k=0 时 select 取原 godAdd（逐位同一）；k>0 亮部被压、色相/相对层次保留', () => {
    // 与 WGSL 同式的 JS 参考（select(godAdd, godAdd/(1+k·max(gl,0)), k>0)）
    const soft = (g: number[], k: number): number[] => {
      const gl = g[0] * 0.2126 + g[1] * 0.7152 + g[2] * 0.0722;
      if (!(k > 0)) return g; // select false → godAdd 原值（不参与任何算术）
      return g.map((c) => c / (1 + k * Math.max(gl, 0)));
    };
    const g = [1.2, 0.9, 0.6];
    expect(soft(g, 0)).toBe(g);   // k=0 原样返回 → 与旧式（直加 g）逐位一致
    expect(soft(g, 0.0)).toEqual(g);
    const k = 2.0;
    // 白/中性灰：单通道上界 ≈ 1/k（g/(1+k·g) < 1/k）
    for (const c of soft([5, 5, 5], k)) expect(c).toBeLessThanOrEqual(1 / k + 1e-12);
    // 彩色：同乘同一正标量 → 通道比例（色相）与暗部相对层次保留；越亮压得越狠
    const hi = [10, 5, 2.5], lo = [1, 0.5, 0.25];
    const hiL = soft(hi, k), loL = soft(lo, k);
    for (let i = 0; i < 3; i++) {
      expect(hiL[i]).toBeLessThan(hi[i]);
      expect(loL[i]).toBeLessThanOrEqual(lo[i]);
    }
    expect(hiL[0] / hiL[1]).toBeCloseTo(hi[0] / hi[1], 12);
    expect(loL[0] / lo[0]).toBeGreaterThan(hiL[0] / hi[0]);
  });

  it('向后兼容：不带 softLimit 的旧 GodRaysParams / PostProcessConfig 字面量可编译；validate 不报、sanitize 归 0、manager 透传 0', () => {
    // 旧式字面量（无 softLimit 键）：softLimit?: number 可选 → 既有调用方无需补字段（tsc 层兼容）
    const legacyGodRays: GodRaysParams = {
      enabled: true, intensity: 0.6, decay: 0.96, density: 0.92, weight: 0.45, threshold: 1.0,
      tint: [1.0, 0.93, 0.85],
    };
    expect('softLimit' in legacyGodRays).toBe(false);
    const legacyConfig: PostProcessConfig = {
      enabled: true,
      bloom: { ...defaultPostProcessConfig().bloom },
      lensFlare: { ...defaultPostProcessConfig().lensFlare },
      godRays: legacyGodRays,
      toneMapping: 'aces',
    };
    const problems = validatePostProcessConfig(legacyConfig);
    expect(problems.filter((p) => p.includes('softLimit'))).toEqual([]); // undefined 视为合法（缺省 0）
    expect(problems).toEqual([]); // 其余字段全在合法域
    // sanitize：undefined → 数值 0（返回对象带 softLimit 数值）
    expect(sanitizeGodRaysParams({ ...legacyGodRays }).softLimit).toBe(0);
    // manager：旧字面量经 config 注入后缺省仍 0（Object.assign 只拷存在的键，不会抹成 undefined），透传 Composite = 0
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm', 1, 1, { enabled: true, godRays: { ...legacyGodRays } });
    expect(manager.godRays.softLimit).toBe(0);
    expect(captureCompositeSoft(manager).godRaySoftLimit).toBe(0);
  });

  it('显式 softLimit: undefined 同样按 0（validate 合法、sanitize → 0、manager 透传 0）', () => {
    const g: GodRaysParams = { ...defaultPostProcessConfig().godRays, enabled: true, softLimit: undefined };
    expect(validatePostProcessConfig({ ...defaultPostProcessConfig(), godRays: g })).toEqual([]);
    expect(sanitizeGodRaysParams({ ...g }).softLimit).toBe(0);
    const { device } = makeStubDevice();
    const manager = new PostProcessManager(device, 'bgra8unorm');
    manager.enabled = true;
    manager.godRays.enabled = true;
    manager.godRays.softLimit = undefined;
    expect(captureCompositeSoft(manager).godRaySoftLimit).toBe(0);
  });

  it('validate：越界/非有限 softLimit（-1、9、NaN、±Infinity）被告警；undefined 与域内值不告警', () => {
    for (const v of [-1, 9, NaN, Infinity, -Infinity]) {
      const problems = validatePostProcessConfig({
        ...defaultPostProcessConfig(),
        godRays: { ...defaultPostProcessConfig().godRays, softLimit: v },
      });
      expect(problems.some((p) => p.includes('godRays.softLimit')), `softLimit=${String(v)}`).toBe(true);
    }
    for (const v of [undefined, 0, 0.5, 8]) {
      const problems = validatePostProcessConfig({
        ...defaultPostProcessConfig(),
        godRays: { ...defaultPostProcessConfig().godRays, softLimit: v },
      });
      expect(problems, `softLimit=${String(v)}`).toEqual([]);
    }
  });
});

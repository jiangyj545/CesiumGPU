import { beforeAll, describe, expect, it, vi } from 'vitest';
import {
  SANDSTORM_UNIFORM_BYTES,
  SANDSTORM_WGSL,
  SandstormEffect,
  sandstormAlphaAt,
} from '../../src/effect/SandstormEffect';
import {
  FXAA_UNIFORM_BYTES,
  FXAA_WGSL,
  FxaaPass,
} from '../../src/postprocessing/FxaaPass';
import {
  EARTH_SCALE_M,
  ELEC_FLOATS_PER_VERTEX,
  ELEC_UNIFORM_BYTES,
  ELEC_VERTEX_BYTES,
  ELEC_SPHERE_WGSL,
  ElecSphereEffect,
  buildElecArcs,
  makeLcg,
  randomSpherePoint,
  slerpUnit,
} from '../../src/effect/ElecSphereEffect';
import type { Context } from '../../src/renderer/Context';
import type { Camera } from '../../src/scene/Camera';
import {
  blankWgslComments,
  collectWgslDefs,
  isRuleSensitive,
  ruleSensitivity,
  structDef,
} from '../shaders/wgslUniformLayout';

/**
 * 包 G — 效果小件（沙尘暴 / FXAA / 电弧球）纯 CPU / 字符串 / 记录型桩 device 测试，
 * 桩范式沿用 tests/cfdGeoSlice.spec.ts：
 *   1. 沙尘暴：WGSL 含 uv 翻转字串、UBO 32 B、无 GPU 构造不抛、alpha 混合、
 *      execute UBO 内容、intensity=0 早退、setTargetFormat 只重建管线、CPU 参考单调性；
 *   2. FXAA：WGSL 含 luma 计算与 textureSampleLevel、setSource(null) 早退、
 *      1×1 占位、UBO 48 B、视图身份变化重建 bind group、clear 而非 load；
 *   3. 电弧球：弧线顶点全有限、确定性（两次构造逐位一致）、顶点数 = N×segments×2、
 *      顶点在单位球上、LCG 输出范围、slerp 端点精确、line-list 管线、
 *      execute UBO（viewProj + params）、无相机不画、setArcs 重建顶点；
 *   4. 三个 uniform struct 两种 vec2 对齐规则下布局一致（Chrome 157 守卫）。
 */

// ── node 环境无 WebGPU 全局枚举：取规范真值注入 ────────────────────────────────
const STAGE_VERTEX = 1;
const STAGE_FRAGMENT = 2;
const BUF_COPY_DST = 0x08;
const BUF_VERTEX = 0x20;
const BUF_UNIFORM = 0x40;
const TEX_TEXTURE_BINDING = 0x04;

interface BufRec {
  label: string;
  size: number;
  usage: number;
  destroyed: boolean;
  destroy: ReturnType<typeof vi.fn>;
}
interface TexRec {
  label: string;
  desc: GPUTextureDescriptor;
  destroy: ReturnType<typeof vi.fn>;
}
interface WriteRec {
  label: string;
  f32: Float32Array;
}
interface PassRec {
  pipeline: unknown;
  bindGroups: unknown[];
  vertexBuffers: unknown[];
  draws: number[];
  ended: boolean;
}
interface RenderPassDesc {
  label: string;
  colorAttachments: { loadOp: GPULoadOp; view: GPUTextureView | GPUTexture }[];
}
interface MockHarness {
  ctx: Context;
  device: unknown;
  buffers: BufRec[];
  textures: TexRec[];
  writes: WriteRec[];
  texWrites: number;
  samplers: GPUSamplerDescriptor[];
  modules: string[];
  bgls: { label: string | undefined; entries: GPUBindGroupLayoutEntry[] }[];
  bindGroups: { label: string | undefined; entries: GPUBindGroupEntry[] }[];
  renderPipelines: GPURenderPipelineDescriptor[];
  encoder: GPUCommandEncoder;
  renderPassDescs: RenderPassDesc[];
  passes: PassRec[];
}

/** 记录型桩 device：buffer / texture / sampler / module / BGL / bind group / 管线 /
 *  render pass（含 loadOp / setVertexBuffer / draw 实参）全部留痕。 */
function makeHarness(): MockHarness {
  const h: MockHarness = {
    ctx: null as unknown as Context,
    device: null,
    buffers: [],
    textures: [],
    writes: [],
    texWrites: 0,
    samplers: [],
    modules: [],
    bgls: [],
    bindGroups: [],
    renderPipelines: [],
    encoder: null as unknown as GPUCommandEncoder,
    renderPassDescs: [],
    passes: [],
  };

  const device = {
    createBuffer: (desc: GPUBufferDescriptor): GPUBuffer => {
      const b: BufRec = {
        label: desc.label ?? '', size: desc.size, usage: desc.usage, destroyed: false,
        destroy: vi.fn(() => { b.destroyed = true; }),
      };
      h.buffers.push(b);
      return b as unknown as GPUBuffer;
    },
    createTexture: (desc: GPUTextureDescriptor): GPUTexture => {
      const rec: TexRec = { label: desc.label ?? '', desc, destroy: vi.fn() };
      h.textures.push(rec);
      return {
        label: desc.label,
        createView: (v?: GPUTextureViewDescriptor) => ({ label: v?.label ?? `${desc.label}.View` }) as GPUTextureView,
        destroy: rec.destroy,
      } as unknown as GPUTexture;
    },
    createSampler: (desc: GPUSamplerDescriptor): GPUSampler => {
      h.samplers.push(desc);
      return { label: desc.label } as unknown as GPUSampler;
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
    createPipelineLayout: (desc: GPUPipelineLayoutDescriptor): GPUPipelineLayout => {
      return { label: desc.label, getBindGroupLayout: () => Array.from(desc.bindGroupLayouts)[0] } as unknown as GPUPipelineLayout;
    },
    createRenderPipeline: (desc: GPURenderPipelineDescriptor): GPURenderPipeline => {
      h.renderPipelines.push(desc);
      return { label: desc.label ?? '' } as unknown as GPURenderPipeline;
    },
    createBindGroup: (desc: GPUBindGroupDescriptor): GPUBindGroup => {
      const rec = { label: desc.label, entries: Array.from(desc.entries) };
      h.bindGroups.push(rec);
      return rec as unknown as GPUBindGroup;
    },
    queue: {
      writeBuffer: vi.fn((buffer: BufRec, _offset: number, data: BufferSource) => {
        h.writes.push({ label: buffer.label, f32: new Float32Array(data as Float32Array) });
      }),
      writeTexture: vi.fn(() => { h.texWrites += 1; }),
    },
    features: { has: () => false },
  };
  h.device = device;

  h.encoder = {
    beginRenderPass: vi.fn((desc: GPURenderPassDescriptor) => {
      h.renderPassDescs.push({
        label: desc.label ?? '',
        colorAttachments: Array.from(desc.colorAttachments).map((a) => ({ loadOp: a!.loadOp, view: a!.view })),
      });
      const rec: PassRec = { pipeline: null, bindGroups: [], vertexBuffers: [], draws: [], ended: false };
      h.passes.push(rec);
      return {
        setPipeline: (p: unknown) => { rec.pipeline = p; },
        setBindGroup: (_i: number, bg: unknown) => { rec.bindGroups.push(bg); },
        setVertexBuffer: (_i: number, vb: unknown) => { rec.vertexBuffers.push(vb); },
        setIndexBuffer: () => undefined,
        draw: (n: number) => { rec.draws.push(n); },
        drawIndexed: (n: number) => { rec.draws.push(n); },
        end: () => { rec.ended = true; },
      } as unknown as GPURenderPassEncoder;
    }),
  } as unknown as GPUCommandEncoder;

  h.ctx = {
    initialized: true,
    device,
    preferredFormat: 'bgra8unorm',
    drawingBufferWidth: 640,
    drawingBufferHeight: 360,
    writeBuffer: vi.fn(),
  } as unknown as Context;
  return h;
}

/** 取最后一个同标签 buffer（setArcs 会重建顶点 buffer，旧的销毁后仍在记录里）。 */
function buf(h: MockHarness, label: string): BufRec | undefined {
  const list = h.buffers.filter((b) => b.label === label);
  return list[list.length - 1];
}
function buffers(h: MockHarness, label: string): BufRec[] {
  return h.buffers.filter((b) => b.label === label);
}
function writes(h: MockHarness, label: string): WriteRec[] {
  return h.writes.filter((w) => w.label === label);
}
function lastWrite(h: MockHarness, label: string): WriteRec {
  const list = writes(h, label);
  return list[list.length - 1];
}
function fakeCamera(): Camera {
  const values = new Float32Array(16);
  for (let i = 0; i < 16; i++) values[i] = i * 0.25 + 0.5;
  return { viewProjectionMatrix: { values } } as unknown as Camera;
}
/** TypedArray 逐位一致（TypedArray 没有 .equals）。 */
function sameBytes(a: Float32Array, b: Float32Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) return false;
  return true;
}
const ALPHA_BLEND = {
  color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
};

beforeAll(() => {
  const g = globalThis as Record<string, unknown>;
  g.GPUTextureUsage ??= { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: TEX_TEXTURE_BINDING, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10 };
  g.GPUShaderStage ??= { VERTEX: STAGE_VERTEX, FRAGMENT: STAGE_FRAGMENT, COMPUTE: 4 };
  g.GPUBufferUsage ??= { MAP_READ: 0x01, MAP_WRITE: 0x02, COPY_SRC: 0x04, COPY_DST: BUF_COPY_DST, INDEX: 0x10, VERTEX: BUF_VERTEX, UNIFORM: BUF_UNIFORM, STORAGE: 0x80 };
});

// ── 1. 沙尘暴 ──────────────────────────────────────────────────────────────

describe('SandstormEffect：全屏叠加 / UBO / WGSL', () => {
  it('WGSL：uv→NDC 竖直翻转、风向斜纹 / 脉动 / 能见度衰减三要素、无纹理采样', () => {
    expect(SANDSTORM_WGSL).toContain('1.0 - uv.y * 2.0');
    expect(SANDSTORM_WGSL).toContain('@group(0) @binding(0) var<uniform> u: SandstormUniforms;');
    // 密度脉动 / 风向斜纹 / 地平线能见度
    expect(SANDSTORM_WGSL).toContain('sin(t * 4.4)');
    expect(SANDSTORM_WGSL).toContain('dot(uv, windDir)');
    expect(SANDSTORM_WGSL).toContain('smoothstep(0.45, 0.0, distH)');
    expect(SANDSTORM_WGSL).toContain('discard;');
    // 不依赖纹理（纯解析叠加）
    expect(SANDSTORM_WGSL).not.toContain('textureSample');
    expect(SANDSTORM_WGSL).not.toContain('@binding(1)');
  });

  it('无 GPU 构造 + prepare + execute + destroy 不抛；默认参数正确', () => {
    const fx = new SandstormEffect(null);
    expect(fx.intensity).toBe(0.6);
    expect(fx.windDirDeg).toBe(35);
    expect(fx.density).toBe(0.55);
    expect(fx.color).toEqual([0.78, 0.58, 0.32]);
    expect(fx.label).toBe('SandstormEffect');
    expect(() => fx.prepare()).not.toThrow();
    expect(() => fx.execute({} as GPUCommandEncoder, {} as GPUTextureView, 0)).not.toThrow();
    expect(() => fx.destroy()).not.toThrow();
    expect(() => fx.destroy()).not.toThrow(); // 幂等
  });

  it('GPU 资源：UBO 32 B、BGL 单 uniform 绑定、alpha 混合、全屏 draw(3)、loadOp=load', () => {
    const h = makeHarness();
    const fx = new SandstormEffect(h.ctx, { intensity: 0.8, windDirDeg: 90 });
    fx.prepare();
    expect(buf(h, 'SandstormEffect.UBO')!.size).toBe(SANDSTORM_UNIFORM_BYTES);
    expect(SANDSTORM_UNIFORM_BYTES).toBe(32);
    const bgl = h.bgls.find((b) => b.label === 'SandstormEffect.BGL')!;
    expect(bgl.entries).toHaveLength(1);
    expect(bgl.entries[0]).toMatchObject({ binding: 0, visibility: STAGE_FRAGMENT, buffer: { type: 'uniform' } });
    const pipe = h.renderPipelines.find((p) => p.label === 'SandstormEffect.Pipeline')!;
    expect(Array.from((pipe.fragment as GPUFragmentState).targets!)[0]!.format).toBe('bgra8unorm');
    expect(Array.from((pipe.fragment as GPUFragmentState).targets!)[0]!.blend).toEqual(ALPHA_BLEND);
    expect(pipe.primitive?.topology).toBe('triangle-list');
    expect(h.modules).toContain(SANDSTORM_WGSL);

    const target = { label: 'T' } as unknown as GPUTextureView;
    fx.execute(h.encoder, target, 2.5);
    expect(h.renderPassDescs.length).toBe(1);
    expect(h.renderPassDescs[0].colorAttachments[0].loadOp).toBe('load');
    expect(h.passes[0].draws).toEqual([3]);
    expect(h.passes[0].ended).toBe(true);
    fx.destroy();
    expect(h.buffers.every((b) => b.destroyed)).toBe(true);
  });

  it('execute UBO：intensity/density 钳 0–1、time 透传、风向度→弧度、color + horizonY', () => {
    const h = makeHarness();
    const fx = new SandstormEffect(h.ctx, { intensity: 0.7, density: 0.4, windDirDeg: 180, color: [0.1, 0.2, 0.3], horizonY: 0.3 });
    fx.prepare();
    const target = {} as GPUTextureView;
    fx.execute(h.encoder, target, 1.25);
    const u = lastWrite(h, 'SandstormEffect.UBO').f32;
    expect(u.length).toBe(8);
    expect(Array.from(u)).toEqual([
      Math.fround(0.7), Math.fround(0.4), Math.fround(1.25), Math.fround(Math.PI),
      Math.fround(0.1), Math.fround(0.2), Math.fround(0.3), Math.fround(0.3),
    ]);
    // 越界钳制
    fx.intensity = 2;
    fx.density = -1;
    fx.windDirDeg = Number.NaN;
    fx.execute(h.encoder, target, Number.NaN);
    const u2 = lastWrite(h, 'SandstormEffect.UBO').f32;
    expect(u2[0]).toBe(1);
    expect(u2[1]).toBe(0);
    expect(u2[2]).toBe(0); // NaN time → 0
    expect(u2[3]).toBe(0); // NaN 风向 → 0 rad
    fx.destroy();
  });

  it('intensity ≤ 0 或 show=false 早退：不建 pass、不写 UBO', () => {
    const h = makeHarness();
    const fx = new SandstormEffect(h.ctx, { intensity: 0 });
    fx.prepare();
    const target = {} as GPUTextureView;
    fx.execute(h.encoder, target, 0);
    expect(h.renderPassDescs.length).toBe(0);
    expect(writes(h, 'SandstormEffect.UBO').length).toBe(0);
    fx.intensity = 0.5;
    fx.show = false;
    fx.execute(h.encoder, target, 0);
    expect(h.renderPassDescs.length).toBe(0);
    fx.destroy();
  });

  it('setTargetFormat：只重建管线（bind group / BGL / buffer 不动），同格式幂等', () => {
    const h = makeHarness();
    const fx = new SandstormEffect(h.ctx);
    fx.prepare();
    expect(h.renderPipelines.length).toBe(1);
    const bgCount = h.bindGroups.length;
    const bglCount = h.bgls.length;
    const bufCount = h.buffers.length;
    fx.setTargetFormat('rgba16float');
    fx.prepare();
    expect(h.renderPipelines.length).toBe(2);
    expect(Array.from((h.renderPipelines[1].fragment as GPUFragmentState).targets!)[0]!.format).toBe('rgba16float');
    expect(h.bindGroups.length).toBe(bgCount);
    expect(h.bgls.length).toBe(bglCount);
    expect(h.buffers.length).toBe(bufCount);
    fx.setTargetFormat('rgba16float');
    fx.prepare();
    expect(h.renderPipelines.length).toBe(2);
    fx.destroy();
  });

  it('CPU 参考 sandstormAlphaAt：intensity=0 → 0、地平线处 > 远离地平线处、随 intensity 线性', () => {
    expect(sandstormAlphaAt(0.5, 0.42, 0, 0.5, 0.55, 35, 0.42)).toBeGreaterThan(
      sandstormAlphaAt(0.5, 0.95, 0, 0.5, 0.55, 35, 0.42),
    );
    expect(sandstormAlphaAt(0.5, 0.42, 0, 0, 0.55, 35, 0.42)).toBe(0);
    const a1 = sandstormAlphaAt(0.5, 0.42, 3, 0.4, 0.55, 35, 0.42);
    const a2 = sandstormAlphaAt(0.5, 0.42, 3, 0.8, 0.55, 35, 0.42);
    expect(a2 / a1).toBeCloseTo(2, 5);
    expect(sandstormAlphaAt(0.5, 0.42, 3, 0.4, 0.55, 35, 0.42)).toBeGreaterThanOrEqual(0);
    expect(sandstormAlphaAt(0.5, 0.42, 3, 0.4, 0.55, 35, 0.42)).toBeLessThanOrEqual(0.96);
  });
});

// ── 2. FXAA ─────────────────────────────────────────────────────────────────

describe('FxaaPass：WGSL / 早退 / 占位 / UBO', () => {
  it('WGSL：luma 计算 + textureSampleLevel 四向 + 四角 + 沿边两端采样、uv 翻转、三 vec4', () => {
    expect(FXAA_WGSL).toContain('fn luma(c: vec3<f32>) -> f32');
    expect(FXAA_WGSL).toContain('0.299, 0.587, 0.114');
    expect(FXAA_WGSL).toContain('textureSampleLevel(srcTex, linSampler, uv, 0.0)');
    // N/S/E/W 四向（W 写成 uv − (rcp.x, 0)）
    for (const d of ['vec2<f32>(0.0, -rcp.y)', 'vec2<f32>(0.0, rcp.y)', 'vec2<f32>(rcp.x, 0.0)']) {
      expect(FXAA_WGSL).toContain(d);
    }
    expect(FXAA_WGSL).toContain('uv - vec2<f32>(rcp.x, 0.0)');
    // 四角 + 沿边两端
    expect(FXAA_WGSL).toContain('vec2<f32>(-rcp.x, -rcp.y)');
    expect(FXAA_WGSL).toContain('vec2<f32>(rcp.x, rcp.y)');
    expect(FXAA_WGSL).toContain('uv + dir * rcp');
    expect(FXAA_WGSL).toContain('uv - dir * rcp');
    expect(FXAA_WGSL).toContain('1.0 - uv.y * 2.0');
    // 早退分支（阈值）
    expect(FXAA_WGSL).toContain('contrast < max(fx.contrastDirThreshold.x, fx.contrastDirThreshold.z * maxL)');
    expect(FXAA_WGSL).toContain('length(rawDir) < fx.contrastDirThreshold.y');
  });

  it('无 GPU 构造 + prepare + execute + destroy 不抛', () => {
    const fxaa = new FxaaPass(null);
    expect(fxaa.subpixMix).toBe(0.75);
    expect(fxaa.contrastThreshold).toBe(0.06);
    expect(fxaa.label).toBe('FxaaPass');
    expect(() => fxaa.prepare()).not.toThrow();
    expect(() => fxaa.execute({} as GPUCommandEncoder, {} as GPUTextureView, 0)).not.toThrow();
    expect(() => fxaa.destroy()).not.toThrow();
    expect(() => fxaa.destroy()).not.toThrow();
  });

  it('setSource(null) 早退：有 GPU 也不建 pass；1×1 占位纹理存在且 bindGroup 可建', () => {
    const h = makeHarness();
    const fxaa = new FxaaPass(h.ctx);
    fxaa.prepare();
    // 1×1 rgba8unorm 占位
    const ph = h.textures.find((t) => t.label === 'FxaaPass.Placeholder')!;
    expect(ph).toBeDefined();
    expect(Array.from(ph.desc.size as Iterable<number>)).toEqual([1, 1, 1]);
    expect(ph.desc.format).toBe('rgba8unorm');
    expect(h.texWrites).toBe(1);
    expect(fxaa.sourceView).toBeNull();
    // bindGroup 已建（绑占位）
    expect(h.bindGroups.find((b) => b.label === 'FxaaPass.BG')).toBeDefined();

    const target = {} as GPUTextureView;
    fxaa.execute(h.encoder, target, 0);
    expect(h.renderPassDescs.length).toBe(0);
    expect(writes(h, 'FxaaPass.UBO').length).toBe(0);
    fxaa.destroy();
    expect(h.textures.every((t) => t.destroy.mock.calls.length === 1)).toBe(true);
  });

  it('GPU 资源：UBO 48 B、BGL（uniform + float 纹理 + filtering 采样器）、线性采样器、clear 而非 load', () => {
    const h = makeHarness();
    const fxaa = new FxaaPass(h.ctx);
    fxaa.prepare();
    expect(buf(h, 'FxaaPass.UBO')!.size).toBe(FXAA_UNIFORM_BYTES);
    expect(FXAA_UNIFORM_BYTES).toBe(48);
    const bgl = h.bgls.find((b) => b.label === 'FxaaPass.BGL')!;
    expect(bgl.entries.map((e) => e.binding)).toEqual([0, 1, 2]);
    expect(bgl.entries[0].buffer).toEqual({ type: 'uniform' });
    expect(bgl.entries[1].texture).toEqual({ sampleType: 'float' });
    expect(bgl.entries[2].sampler).toEqual({ type: 'filtering' });
    expect(h.samplers[0]).toMatchObject({ minFilter: 'linear', magFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    const pipe = h.renderPipelines.find((p) => p.label === 'FxaaPass.Pipeline')!;
    // 重绘整幅：无混合
    expect(Array.from((pipe.fragment as GPUFragmentState).targets!)[0]!.blend).toBeUndefined();
    expect(h.modules).toContain(FXAA_WGSL);

    const view = { label: 'Src' } as unknown as GPUTextureView;
    fxaa.setSource(view, [1920, 1080]);
    const target = {} as GPUTextureView;
    fxaa.execute(h.encoder, target, 0);
    expect(h.renderPassDescs.length).toBe(1);
    expect(h.renderPassDescs[0].colorAttachments[0].loadOp).toBe('clear');
    expect(h.passes[0].draws).toEqual([3]);
    fxaa.destroy();
  });

  it('execute UBO：rcpFrame = 1/size、subpixMix / texelScale / 三阈值落位；视图身份变化才重建 bindGroup', () => {
    const h = makeHarness();
    const fxaa = new FxaaPass(h.ctx, { subpixMix: 0.5, texelScale: 2, contrastThreshold: 0.1, dirThreshold: 0.02, relativeThreshold: 0.05 });
    fxaa.prepare();
    const bgCount0 = h.bindGroups.length;
    const viewA = { label: 'A' } as unknown as GPUTextureView;
    const viewB = { label: 'B' } as unknown as GPUTextureView;
    fxaa.setSource(viewA, [800, 600]);
    fxaa.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.bindGroups.length).toBe(bgCount0 + 1);
    expect(h.bindGroups[bgCount0].entries[1].resource).toBe(viewA);
    const u = lastWrite(h, 'FxaaPass.UBO').f32;
    expect(u.length).toBe(12);
    expect(Array.from(u)).toEqual([
      Math.fround(1 / 800), Math.fround(1 / 600), 0, 0,
      Math.fround(0.5), Math.fround(2), 0, 0,
      Math.fround(0.1), Math.fround(0.02), Math.fround(0.05), 0,
    ]);
    // 同视图再 execute：不重建 bindGroup
    fxaa.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.bindGroups.length).toBe(bgCount0 + 1);
    // 换视图：重建
    fxaa.setSource(viewB, [800, 600]);
    fxaa.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.bindGroups.length).toBe(bgCount0 + 2);
    expect(h.bindGroups[bgCount0 + 1].entries[1].resource).toBe(viewB);
    // 不传 size → rcpFrame 退 1（安全）
    fxaa.setSource(viewB);
    fxaa.execute(h.encoder, {} as GPUTextureView, 0);
    const u3 = lastWrite(h, 'FxaaPass.UBO').f32;
    expect(u3[0]).toBe(1);
    expect(u3[1]).toBe(1);
    fxaa.destroy();
  });
});

// ── 3. 电弧球 ───────────────────────────────────────────────────────────────

describe('ElecSphereEffect：几何 / 确定性 / GPU', () => {
  it('LCG：输出 ∈ [0, 1)、种子 0 视为 1、同种子序列一致、不同种子不同', () => {
    const r = makeLcg(42);
    const seq = Array.from({ length: 64 }, () => r());
    for (const v of seq) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(1);
    }
    const r2 = makeLcg(42);
    expect(Array.from({ length: 64 }, () => r2())).toEqual(seq);
    const r3 = makeLcg(7);
    expect(Array.from({ length: 8 }, () => r3())).not.toEqual(seq.slice(0, 8));
    // 种子 0 不卡死
    const r0 = makeLcg(0);
    expect(r0()).not.toBe(0);
    expect(r0()).toBeGreaterThan(0);
  });

  it('randomSpherePoint：模长 = 1；slerpUnit：t=0/1 端点精确、中点模长 = 1、对径点兜底有限', () => {
    const r = makeLcg(3);
    for (let i = 0; i < 32; i++) {
      const p = randomSpherePoint(r);
      expect(Math.hypot(p[0], p[1], p[2])).toBeCloseTo(1, 12);
    }
    const a: [number, number, number] = [1, 0, 0];
    const b: [number, number, number] = [0, 1, 0];
    expect(slerpUnit(a, b, 0)).toEqual([1, 0, 0]);
    expect(slerpUnit(a, b, 1)).toEqual([0, 1, 0]);
    const mid = slerpUnit(a, b, 0.5);
    expect(Math.hypot(mid[0], mid[1], mid[2])).toBeCloseTo(1, 12);
    expect(mid[0]).toBeCloseTo(Math.SQRT1_2, 12);
    expect(mid[1]).toBeCloseTo(Math.SQRT1_2, 12);
    // a ≈ b 退化分支：归一化 lerp 有限
    const near: [number, number, number] = [1, 1e-9, 0];
    const d = slerpUnit(a, near, 0.5);
    expect(Number.isFinite(d[0]) && Number.isFinite(d[1]) && Number.isFinite(d[2])).toBe(true);
    expect(Math.hypot(d[0], d[1], d[2])).toBeCloseTo(1, 12);
  });

  it('buildElecArcs：顶点数 = N×segments×2、全有限、每顶点在单位球上、同参逐位一致、异参不同', () => {
    const N = 12;
    const S = 8;
    const v = buildElecArcs(N, S, 7);
    expect(v.length).toBe(N * S * 2 * ELEC_FLOATS_PER_VERTEX);
    for (let i = 0; i < v.length; i += ELEC_FLOATS_PER_VERTEX) {
      expect(Number.isFinite(v[i]) && Number.isFinite(v[i + 1]) && Number.isFinite(v[i + 2])).toBe(true);
      const len = Math.hypot(v[i], v[i + 1], v[i + 2]);
      expect(Math.abs(len - 1)).toBeLessThan(1e-6); // f32 存储
      // phase ∈ [0, 2π)、arcId 是整数且 < N
      expect(v[i + 3]).toBeGreaterThanOrEqual(0);
      expect(v[i + 3]).toBeLessThan(Math.PI * 2);
      expect(Number.isInteger(v[i + 4])).toBe(true);
      expect(v[i + 4]).toBeGreaterThanOrEqual(0);
      expect(v[i + 4]).toBeLessThan(N);
    }
    // 确定性：两次构造逐位一致
    const v2 = buildElecArcs(N, S, 7);
    expect(sameBytes(v2, v)).toBe(true);
    // 不同种子 → 不同
    const v3 = buildElecArcs(N, S, 8);
    expect(sameBytes(v3, v)).toBe(false);
    // 不同 N → 长度变
    expect(buildElecArcs(N + 1, S, 7).length).toBe((N + 1) * S * 2 * ELEC_FLOATS_PER_VERTEX);
    expect(buildElecArcs(N, S + 1, 7).length).toBe(N * (S + 1) * 2 * ELEC_FLOATS_PER_VERTEX);
  });

  it('相邻段首尾相接：段 k 的终点 = 段 k+1 的起点（同弧内）', () => {
    const v = buildElecArcs(3, 5, 11);
    for (let arc = 0; arc < 3; arc++) {
      for (let s = 0; s < 4; s++) {
        const endK = (arc * 5 + s) * 2 + 1;       // 段 k 终点索引
        const startK1 = (arc * 5 + s + 1) * 2;    // 段 k+1 起点索引
        const e = endK * ELEC_FLOATS_PER_VERTEX;
        const n = startK1 * ELEC_FLOATS_PER_VERTEX;
        expect(v[e]).toBe(v[n]);
        expect(v[e + 1]).toBe(v[n + 1]);
        expect(v[e + 2]).toBe(v[n + 2]);
      }
    }
  });

  it('ElecSphereEffect(null) 构造 + prepare + execute + destroy 不抛；默认 vertexCount = 48×24×2', () => {
    const e = new ElecSphereEffect(null);
    expect(e.arcs).toBe(48);
    expect(e.segments).toBe(24);
    expect(e.vertexCount).toBe(48 * 24 * 2);
    expect(e.vertices.length).toBe(48 * 24 * 2 * ELEC_FLOATS_PER_VERTEX);
    expect(() => e.prepare()).not.toThrow();
    expect(() => e.execute({} as GPUCommandEncoder, {} as GPUTextureView, 0)).not.toThrow();
    expect(() => e.destroy()).not.toThrow();
    expect(() => e.destroy()).not.toThrow();
    // 非法入参抛错
    expect(() => new ElecSphereEffect(null, { radius: 0 })).toThrow(/radius 须 > 0/);
    expect(() => new ElecSphereEffect(null, { radius: Number.NaN })).toThrow(/有限数/);
    expect(() => new ElecSphereEffect(null, { center: [Number.NaN, 0, 0] })).toThrow(/center/);
  });

  it('GPU 资源：顶点 buffer 大小 = 顶点数×20、UBO 112 B、BGL VERTEX|FRAGMENT、line-list、alpha 混合、三属性步长 20', () => {
    const h = makeHarness();
    const e = new ElecSphereEffect(h.ctx, { arcs: 6, segments: 4 });
    e.prepare();
    const vb = buf(h, 'ElecSphereEffect.Vertices')!;
    expect(vb.size).toBe(6 * 4 * 2 * ELEC_VERTEX_BYTES);
    expect(ELEC_VERTEX_BYTES).toBe(20);
    expect(vb.usage! & BUF_VERTEX).toBeTruthy();
    expect(vb.usage! & BUF_COPY_DST).toBeTruthy();
    expect(writes(h, 'ElecSphereEffect.Vertices')[0].f32.length).toBe(6 * 4 * 2 * ELEC_FLOATS_PER_VERTEX);
    expect(buf(h, 'ElecSphereEffect.Uniforms')!.size).toBe(ELEC_UNIFORM_BYTES);
    expect(ELEC_UNIFORM_BYTES).toBe(112);
    const bgl = h.bgls.find((b) => b.label === 'ElecSphereEffect.BGL')!;
    expect(bgl.entries[0].visibility! & STAGE_VERTEX).toBeTruthy();
    expect(bgl.entries[0].visibility! & STAGE_FRAGMENT).toBeTruthy();
    const pipe = h.renderPipelines.find((p) => p.label === 'ElecSphereEffect.Pipeline')!;
    expect(pipe.primitive?.topology).toBe('line-list');
    expect(pipe.primitive?.cullMode).toBe('none');
    expect(Array.from((pipe.fragment as GPUFragmentState).targets!)[0]!.blend).toEqual(ALPHA_BLEND);
    const vs = Array.from((pipe.vertex as GPUVertexState).buffers!)[0]!;
    expect(vs.arrayStride).toBe(20);
    expect(vs.attributes).toEqual([
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32' },
      { shaderLocation: 2, offset: 16, format: 'float32' },
    ]);
    expect(h.modules).toContain(ELEC_SPHERE_WGSL);
    e.destroy();
  });

  it('execute：无相机不画；有相机 draw(vertexCount) + setVertexBuffer；UBO = viewProj + center/radius + color/opacity + (jitterNorm, freq, time, arcs)', () => {
    const h = makeHarness();
    const e = new ElecSphereEffect(h.ctx, { arcs: 5, segments: 3, radius: 0.02, jitterM: 12756.274, freq: 3, color: [0.1, 0.2, 0.3], opacity: 0.5 });
    const target = {} as GPUTextureView;
    e.execute(h.encoder, target, 0); // 无相机
    expect(h.renderPassDescs.length).toBe(0);
    expect(buf(h, 'ElecSphereEffect.Vertices')).toBeDefined();

    const cam = fakeCamera();
    e.updateCamera(cam);
    e.execute(h.encoder, target, 2.5);
    expect(h.renderPassDescs.length).toBe(1);
    expect(h.passes[0].draws).toEqual([5 * 3 * 2]);
    expect(h.passes[0].vertexBuffers).toHaveLength(1);
    const u = lastWrite(h, 'ElecSphereEffect.Uniforms').f32;
    expect(u.length).toBe(28);
    expect(Array.from(u.subarray(0, 16))).toEqual(Array.from(cam.viewProjectionMatrix.values));
    expect(Array.from(u.subarray(16, 20))).toEqual([-0.2305, 0.4943, 0.8371, 0.02].map(Math.fround));
    expect(Array.from(u.subarray(20, 24))).toEqual([Math.fround(0.1), Math.fround(0.2), Math.fround(0.3), Math.fround(0.5)]);
    expect(Array.from(u.subarray(24, 28))).toEqual([
      Math.fround(12756.274 / EARTH_SCALE_M), Math.fround(3), Math.fround(2.5), 5,
    ]);
    // 公共字段热改即时生效
    e.jitterM = 0;
    e.execute(h.encoder, target, 3);
    const u2 = lastWrite(h, 'ElecSphereEffect.Uniforms').f32;
    expect(u2[24]).toBe(0);
    expect(u2[26]).toBe(3);
    e.show = false;
    e.execute(h.encoder, target, 4);
    expect(h.renderPassDescs.length).toBe(2); // 第三次 execute（show=false）不画
    e.destroy();
    expect(h.buffers.every((b) => b.destroyed)).toBe(true);
  });

  it('setArcs / setSegments：旧顶点 buffer 销毁、下次 prepare 按新值重建、顶点数更新；非法值抛错不改状态', () => {
    const h = makeHarness();
    const e = new ElecSphereEffect(h.ctx, { arcs: 4, segments: 3, seed: 7 });
    e.prepare();
    const vb0 = buf(h, 'ElecSphereEffect.Vertices')!;
    e.setArcs(9);
    expect(vb0.destroyed).toBe(true);
    expect(e.arcs).toBe(9);
    expect(e.vertexCount).toBe(9 * 3 * 2);
    e.prepare();
    const vb1 = buf(h, 'ElecSphereEffect.Vertices')!;
    expect(buffers(h, 'ElecSphereEffect.Vertices').length).toBe(2);
    expect(vb1).not.toBe(vb0);
    expect(vb1.size).toBe(9 * 3 * 2 * ELEC_VERTEX_BYTES);
    e.setSegments(7);
    e.prepare();
    expect(e.vertexCount).toBe(9 * 7 * 2);
    expect(buffers(h, 'ElecSphereEffect.Vertices').length).toBe(3);
    // 与同参 buildElecArcs 逐位一致（同一 LCG 序列）
    expect(Array.from(e.vertices)).toEqual(Array.from(buildElecArcs(9, 7, 7)));
    // 非法值抛错不改状态
    const before = e.arcs;
    expect(() => e.setArcs(0)).toThrow(/arcs 须为/);
    expect(() => e.setArcs(Number.NaN)).toThrow(/arcs 须为/);
    expect(() => e.setSegments(0)).toThrow(/segments 须为/);
    expect(e.arcs).toBe(before);
    e.destroy();
  });

  it('setTargetFormat：只重建管线，同格式幂等', () => {
    const h = makeHarness();
    const e = new ElecSphereEffect(h.ctx, { arcs: 2, segments: 2 });
    e.prepare();
    expect(h.renderPipelines.length).toBe(1);
    const bgCount = h.bindGroups.length;
    e.setTargetFormat('rgba16float');
    e.prepare();
    expect(h.renderPipelines.length).toBe(2);
    expect(Array.from((h.renderPipelines[1].fragment as GPUFragmentState).targets!)[0]!.format).toBe('rgba16float');
    expect(h.bindGroups.length).toBe(bgCount);
    e.setTargetFormat('rgba16float');
    e.prepare();
    expect(h.renderPipelines.length).toBe(2);
    e.destroy();
  });
});

// ── 4. uniform 布局守卫 ──────────────────────────────────────────────────────

describe('WGSL uniform 布局：三个 struct 两种 vec2 对齐规则下一致（Chrome 157 守卫）', () => {
  it.each([
    ['SandstormUniforms', SANDSTORM_WGSL, 32],
    ['FxaaUniforms', FXAA_WGSL, 48],
    ['ElecUniforms', ELEC_SPHERE_WGSL, 112],
  ] as const)('%s：非规则敏感、大小 %i B', (name, wgsl, size) => {
    const defs = collectWgslDefs(blankWgslComments(wgsl));
    const def = structDef(defs, name);
    const sens = ruleSensitivity(def, defs);
    expect(isRuleSensitive(sens), `${name} 规则敏感：${JSON.stringify(sens.offsetMembers)}`).toBe(false);
    expect(sens.layouts.current.size).toBe(size);
  });

  it('ElecUniforms 偏移钉值：viewProj @0、centerRadius @64、colorOpacity @80、params @96', () => {
    const defs = collectWgslDefs(blankWgslComments(ELEC_SPHERE_WGSL));
    const layout = ruleSensitivity(structDef(defs, 'ElecUniforms'), defs).layouts.current;
    expect(layout.offsets).toEqual({ viewProj: 0, centerRadius: 64, colorOpacity: 80, params: 96 });
  });

  it('WGSL 入口点 IO 属性守卫：三份着色器的 fs_main 返回值都带 @location(0)（真机编译期错误，esbuild/垫片 spec 抓不到）', () => {
    // 2026-12-05 真机：沙尘暴 fs_main 漏写 @location(0) → 「missing entry point IO attribute on return
    // type」每帧一个 uncaptured error（2000+），而 node 侧全部自检通过。
    for (const [name, wgsl] of [['SANDSTORM', SANDSTORM_WGSL], ['FXAA', FXAA_WGSL], ['ELEC', ELEC_SPHERE_WGSL]]) {
      const code = blankWgslComments(wgsl);
      const m = /fn\s+fs_main\s*\([^)]*\)\s*->\s*([^\{]+)/.exec(code);
      expect(m, `${name} 缺 fs_main`).not.toBeNull();
      expect(m![1], `${name} fs_main 返回类型缺 @location(0)`).toMatch(/@location\(0\)/);
    }
  });
});

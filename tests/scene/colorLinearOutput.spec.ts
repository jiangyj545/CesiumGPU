import { describe, expect, it, vi } from 'vitest';
import {
  LIGHTING_SHADER,
  LIGHTING_SHADER_HDR,
  injectLinearOutputCore,
  selectLightingShader,
} from '../../src/shaders/LightingShader';
import { TRANSPARENT_ACCUMULATION_SHADER, TRANSPARENT_ACCUMULATION_SHADER_LINEAR } from '../../src/shaders/TransparentShader';
import { OVERLAY_SHADER, OVERLAY_SHADER_LINEAR } from '../../src/shaders/OverlayShader';
import { LightingPass } from '../../src/scene/passes/LightingPass';
import { TransparentPass } from '../../src/scene/passes/TransparentPass';
import { OverlayPass } from '../../src/scene/passes/OverlayPass';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Scene } from '../../src/scene/Scene';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { Context } from '../../src/renderer/Context';

/**
 * 统一线性 HDR 色彩管线 · 线性输出开关（材质与色彩改造 W1 · T5，记录型桩，无 WebGPU）：
 *  - selectLightingShader 第 6 参 `linear`：仅 hdr = true 时生效——unlit 早退与尾段改
 *    `pow(max(c, 0), 2.2)`（显示域 → 线性），无 Reinhard、无 1/2.2；LDR 变体与
 *    `toneMapping:'none'`（HDR 直通）走原文（同一引用）；linear + pbr 时 PBR 像素跳过解码；
 *  - LightingPass.setHdrOutput(hdr, outputLinear)：第 2 参缺省 false 保持旧行为，切换重建管线；
 *  - TransparentPass / OverlayPass.setOutputLinear：切换帧重建管线，同值幂等；
 *  - Scene.render 按 `postProcess.enabled && toneMapping !== 'none'` 同步三方。
 */

// node 环境无 WebGPU 运行时全局（sceneColorHdrFormat.spec 同款兜底）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUTextureUsage ??= {
  TEXTURE_BINDING: 0x08, COPY_DST: 0x04, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x02,
};
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUBufferUsage ??= {
  MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40,
  COPY_DST: 0x08, COPY_SRC: 0x04, STORAGE: 0x80,
};
g.GPUColorWrite ??= { RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8 };

/** 线性 HDR 尾段（LightingShader.TAIL_LINEAR 的逐字节副本）。 */
const TAIL_LINEAR_TEXT = `
  // W1 线性 HDR：显示域 → 线性（gamma 2.2 解码）；色调映射 + gamma 编码只在 ToneMappingPass 做一次
  color = pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.2));

  return vec4<f32>(color, 1.0);
}
`;
const TAIL_HDR_TEXT = `
  // P2 HDR passthrough: tone mapping + gamma move to ToneMappingPass
  return vec4<f32>(color, 1.0);
}
`;
const TAIL_LDR_TEXT = `
  // Tone mapping (Reinhard) — 地表像素跳过（显示色数据直通，见 fs_main isGlobe 注释）
  if (!isGlobe) {
    color = color / (color + vec3<f32>(1.0));
  }

  // Gamma correction — 地表像素跳过
  if (!isGlobe) {
    color = pow(color, vec3<f32>(1.0 / 2.2));
  }

  return vec4<f32>(color, 1.0);
}
`;

const UNLIT_RETURN_BASE = `  if (dot(normal4.xyz, normal4.xyz) < 0.5) {
    return vec4<f32>(albedo, 1.0);
  }`;
const UNLIT_RETURN_LINEAR = `  if (dot(normal4.xyz, normal4.xyz) < 0.5) {
    return vec4<f32>(pow(max(albedo, vec3<f32>(0.0)), vec3<f32>(2.2)), 1.0);
  }`;

function coreOf(variant: string, hdr: boolean): string {
  const tail = hdr ? TAIL_HDR_TEXT : TAIL_LDR_TEXT;
  if (!variant.endsWith(tail)) throw new Error('coreOf: variant does not end with its tail');
  return variant.slice(0, variant.length - tail.length);
}

function braceBalanced(wgsl: string): boolean {
  let depth = 0;
  for (const ch of wgsl.replace(/\/\/[^\n]*/g, '')) {
    if (ch === '{') depth++;
    else if (ch === '}') { depth--; if (depth < 0) return false; }
  }
  return depth === 0;
}

const BOOLS = [false, true];

// ── 记录型桩 ─────────────────────────────────────────────────────────────────

function makeGpuHarness(): { h: Harness; ctx: Context; device: GPUDevice } {
  const h: Harness = {
    writes: [],
    modules: [],
    pipelines: [],
    layouts: [],
    bgls: [],
  };
  const recordWrite = (buffer: { label?: string }, data: BufferSource): void => {
    h.writes.push({ label: buffer?.label ?? '', f32: new Float32Array(data as Float32Array) });
  };
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', size: d.size, destroy: vi.fn() }),
    createTexture: (d: GPUTextureDescriptor) => ({ label: d.label, destroy: vi.fn(), createView: () => ({}) }),
    createSampler: () => ({}),
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => {
      const rec = { label: d.label, entries: d.entries };
      h.bgls.push(rec);
      return rec;
    },
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => {
      const rec = { label: d.label, bindGroupLayouts: d.bindGroupLayouts as unknown[] };
      h.layouts.push(rec);
      return {
        bindGroupLayouts: rec.bindGroupLayouts,
        getBindGroupLayout: (i: number) => rec.bindGroupLayouts[i],
      } as unknown as GPUPipelineLayout;
    },
    createShaderModule: (d: GPUShaderModuleDescriptor) => {
      h.modules.push({ code: d.code as string, label: d.label });
      return { code: d.code as string, label: d.label };
    },
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => {
      const module = (d.fragment as GPUFragmentState | undefined)?.module as { code?: string } | undefined;
      h.pipelines.push({ label: d.label, code: module?.code });
      const layouts = (d.layout as unknown as { bindGroupLayouts: unknown[] }).bindGroupLayouts;
      return { label: d.label, getBindGroupLayout: (i: number) => layouts[i] } as unknown as GPURenderPipeline;
    },
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    queue: {
      writeBuffer: vi.fn((buffer: { label?: string }, _offset: number, data: BufferSource) => recordWrite(buffer, data)),
      writeTexture: vi.fn(),
      submit: vi.fn(),
      copyExternalImageToTexture: vi.fn(),
    },
  } as unknown as GPUDevice;
  const ctx = {
    device,
    canvas: { width: 64, height: 64 },
    preferredFormat: 'bgra8unorm',
    initialized: true,
    deviceLost: false,
    get drawingBufferWidth() { return this.canvas.width; },
    get drawingBufferHeight() { return this.canvas.height; },
    createSampler: () => ({}),
    createShaderModule: () => ({}),
    writeBuffer: (buffer: { label?: string }, _offset: number, data: BufferSource) => recordWrite(buffer, data),
    getCurrentTextureView: () => ({}),
    submit: () => {},
    resize: () => {},
  } as unknown as Context;
  return { h, ctx, device };
}

interface Harness {
  writes: { label: string; f32: Float32Array }[];
  modules: { code: string; label: string | undefined }[];
  pipelines: { label: string | undefined; code: string | undefined }[];
  layouts: { label: string | undefined; bindGroupLayouts: unknown[] }[];
  bgls: { label: string | undefined; entries: unknown[] }[];
}

const lastPipelineCode = (h: Harness, label: string): string | undefined => {
  for (let i = h.pipelines.length - 1; i >= 0; i--) if (h.pipelines[i].label === label) return h.pipelines[i].code;
  return undefined;
};
const lastModuleCode = (h: Harness): string => h.modules[h.modules.length - 1].code;

function makeGBufferFake(): GBufferPass {
  return {
    textures: {
      albedoView: { label: 'gb.albedo' }, normalView: { label: 'gb.normal' }, worldPosView: { label: 'gb.worldPos' },
      materialView: { label: 'gb.material' }, emissiveView: { label: 'gb.emissive' }, depthView: { label: 'gb.depth' },
    },
    sampler: { label: 'gb.sampler' },
    getDepthView: () => ({ label: 'gb.depth' }),
  } as unknown as GBufferPass;
}

// ── 1. selectLightingShader 线性变体 ─────────────────────────────────────────

describe('selectLightingShader：linear（线性 HDR 输出）', () => {
  it('hdr + linear：unlit 早退与尾段改 pow(max(c,0), 2.2)，无 Reinhard / 1÷2.2 / 地表守卫', () => {
    for (const shadow of BOOLS) for (const cloud of BOOLS) for (const aerial of BOOLS) {
      const src = selectLightingShader(true, shadow, cloud, aerial, false, { linear: true });
      expect(src).toContain(UNLIT_RETURN_LINEAR);
      expect(src).not.toContain(UNLIT_RETURN_BASE);
      expect(src.endsWith(TAIL_LINEAR_TEXT)).toBe(true);
      expect(src).not.toContain('color = color / (color + vec3<f32>(1.0));');
      expect(src).not.toContain('pow(color, vec3<f32>(1.0 / 2.2))');
      expect(src).not.toContain('if (!isGlobe) {');
      // 地表分支（镜面置零 + 下限）照旧保留：地表像素同样走线性化（修二次 gamma 的前提）
      expect(src).toContain('gGlobeSpecScale = 0.0;');
      expect(src).toContain('color = max(color, albedo * vec3<f32>(0.3));');
      expect(braceBalanced(src)).toBe(true);
    }
  });

  it('线性变体 = 原核心经 injectLinearOutputCore + 线性尾段（其余逐字节零漂移）', () => {
    const linear = selectLightingShader(true, false, false, true, false, { linear: true });
    const base = selectLightingShader(true, false, false, true);
    expect(linear).toBe(injectLinearOutputCore(coreOf(base, true)) + TAIL_LINEAR_TEXT);
    expect(() => injectLinearOutputCore(injectLinearOutputCore(coreOf(base, true)))).toThrow(/anchors drifted/);
    expect(() => injectLinearOutputCore('fn fs_main() {}')).toThrow(/anchors drifted/);
  });

  it('LDR 下 linear 被忽略（同一引用）；toneMapping:none 直通（hdr 且非 linear）走原文', () => {
    for (const shadow of BOOLS) for (const cloud of BOOLS) for (const aerial of BOOLS) {
      const ldr = selectLightingShader(false, shadow, cloud, aerial);
      expect(selectLightingShader(false, shadow, cloud, aerial, false, { linear: true })).toBe(ldr);
      expect(ldr.endsWith(TAIL_LDR_TEXT)).toBe(true);
      const passthrough = selectLightingShader(true, shadow, cloud, aerial);
      expect(passthrough.endsWith(TAIL_HDR_TEXT)).toBe(true);
      expect(passthrough).not.toContain('pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.2))');
      expect(selectLightingShader(true, shadow, cloud, aerial, false, { linear: false })).toBe(passthrough);
    }
  });

  it('linear + pbr：尾段只对非 PBR 像素解码（gShadingModel < 0.5 守卫）', () => {
    const src = selectLightingShader(true, false, false, false, false, { linear: true, pbr: true });
    expect(src.endsWith(`
  // W1 线性 HDR：显示域 → 线性（gamma 2.2 解码）；PBR 像素（shadingModel 1）已在线性域，原样输出。
  // 色调映射 + gamma 编码只在 ToneMappingPass 做一次。
  if (gShadingModel < 0.5) {
    color = pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.2));
  }

  return vec4<f32>(color, 1.0);
}
`)).toBe(true);
    expect(src).toContain(UNLIT_RETURN_LINEAR);
    expect(src).not.toBe(selectLightingShader(true, false, false, false, false, { linear: true }));
  });

  it('linear 与 SSAO / 局部光可叠加；SSAO 预览早退不线性化（调试视图）', () => {
    const src = selectLightingShader(true, false, false, false, { localLights: true, ssao: true }, { linear: true });
    expect(src).toContain('color += evaluateLocalLightsWGSL(worldPos, normal, viewDir, albedo, localLights, gAmbientOcclusion, gGlobeSpecScale);');
    expect(src).toContain('return vec4<f32>(vec3<f32>(ssaoSample.r), 1.0);');
    expect(src.endsWith(TAIL_LINEAR_TEXT)).toBe(true);
    expect(braceBalanced(src)).toBe(true);
  });
});

// ── 2. LightingPass.setHdrOutput(hdr, outputLinear) ─────────────────────────

describe('LightingPass.setHdrOutput(hdr, outputLinear)', () => {
  it('缺省第 2 参 = false：旧行为（HDR 直通）；linear=true 切线性变体；LDR 下 linear 忽略', () => {
    const { h, ctx } = makeGpuHarness();
    const pass = new LightingPass(ctx, makeGBufferFake(), 'rgba16float');
    pass.prepare();
    expect(lastModuleCode(h)).toBe(LIGHTING_SHADER);
    pass.setHdrOutput(true);
    expect(lastModuleCode(h)).toBe(LIGHTING_SHADER_HDR);
    pass.setHdrOutput(true, false);
    expect(h.pipelines.length).toBe(2); // 同值早退
    pass.setHdrOutput(true, true);
    expect(lastModuleCode(h)).toBe(selectLightingShader(true, false, false, false, false, { linear: true }));
    pass.setHdrOutput(true, true);
    expect(h.pipelines.length).toBe(3);
    pass.setHdrOutput(false, true);
    expect(lastModuleCode(h)).toBe(LIGHTING_SHADER);
    pass.setHdrOutput(true, true);
    expect(lastModuleCode(h)).toBe(selectLightingShader(true, false, false, false, false, { linear: true }));
    expect(h.pipelines[h.pipelines.length - 1].label).toBe('LightingPipeline');
  });

  it('setPbrActive + linear：线性 + PBR 变体', () => {
    const { h, ctx } = makeGpuHarness();
    const pass = new LightingPass(ctx, makeGBufferFake(), 'rgba16float');
    pass.setHdrOutput(true, true);
    pass.setPbrActive(true);
    expect(lastModuleCode(h)).toBe(selectLightingShader(true, false, false, false, false, { linear: true, pbr: true }));
  });
});

// ── 3. TransparentPass / OverlayPass.setOutputLinear ────────────────────────

describe('TransparentPass / OverlayPass.setOutputLinear：切换帧重建管线、同值幂等', () => {
  it('TransparentPass：prepare 用原版；setOutputLinear(true) 重建累积/压顶管线为线性版模块；false 回原版', () => {
    const { h, ctx } = makeGpuHarness();
    const pass = new TransparentPass(ctx, makeGBufferFake(), new PrimitiveCollection(), 64, 64, 'bgra8unorm');
    pass.prepare();
    const baseCount = h.pipelines.filter((p) => p.code === TRANSPARENT_ACCUMULATION_SHADER).length;
    expect(baseCount).toBeGreaterThan(0);
    expect(h.pipelines.some((p) => p.code === TRANSPARENT_ACCUMULATION_SHADER_LINEAR)).toBe(false);
    const before = h.pipelines.length;
    pass.setOutputLinear(true);
    expect(h.pipelines.length).toBeGreaterThan(before);
    expect(lastPipelineCode(h, 'TransparentAccumPipeline')).toBe(TRANSPARENT_ACCUMULATION_SHADER_LINEAR);
    const after = h.pipelines.length;
    pass.setOutputLinear(true);
    expect(h.pipelines.length).toBe(after); // 同值幂等
    pass.setOutputLinear(false);
    expect(h.pipelines.length).toBeGreaterThan(after);
    expect(lastPipelineCode(h, 'TransparentAccumPipeline')).toBe(TRANSPARENT_ACCUMULATION_SHADER);
    // 线性版 = 原版注入 pow(2.2) 输出：文本不同且含解码式
    expect(TRANSPARENT_ACCUMULATION_SHADER_LINEAR).not.toBe(TRANSPARENT_ACCUMULATION_SHADER);
    expect(TRANSPARENT_ACCUMULATION_SHADER_LINEAR).toContain('pow(');
  });

  it('TransparentPass：prepare 前只记状态，prepare 按状态直接建线性版（不多建一次原版管线）', () => {
    const { h, ctx } = makeGpuHarness();
    const pass = new TransparentPass(ctx, makeGBufferFake(), new PrimitiveCollection(), 64, 64, 'bgra8unorm');
    pass.setOutputLinear(true);
    expect(h.pipelines.length).toBe(0);
    pass.prepare();
    expect(h.pipelines.some((p) => p.code === TRANSPARENT_ACCUMULATION_SHADER)).toBe(false);
    expect(lastPipelineCode(h, 'TransparentAccumPipeline')).toBe(TRANSPARENT_ACCUMULATION_SHADER_LINEAR);
  });

  it('OverlayPass：setOutputLinear(true) 重建两条 billboard 管线为 OVERLAY_SHADER_LINEAR；同值幂等；false 回原版', () => {
    const { h, ctx } = makeGpuHarness();
    const pass = new OverlayPass(ctx, new EntityCollection(), makeGBufferFake(), 'bgra8unorm');
    pass.prepare();
    expect(lastPipelineCode(h, 'OverlayLabelPipeline')).toBe(OVERLAY_SHADER);
    const before = h.pipelines.length;
    pass.setOutputLinear(true);
    expect(h.pipelines.length).toBe(before + 2);
    expect(lastPipelineCode(h, 'OverlayPointPipeline')).toBe(OVERLAY_SHADER_LINEAR);
    expect(lastPipelineCode(h, 'OverlayLabelPipeline')).toBe(OVERLAY_SHADER_LINEAR);
    pass.setOutputLinear(true);
    expect(h.pipelines.length).toBe(before + 2);
    pass.setOutputLinear(false);
    expect(h.pipelines.length).toBe(before + 4);
    expect(lastPipelineCode(h, 'OverlayLabelPipeline')).toBe(OVERLAY_SHADER);
    expect(OVERLAY_SHADER_LINEAR).not.toBe(OVERLAY_SHADER);
  });
});

// ── 4. Scene.render 同步三方（enabled && toneMapping !== 'none'）─────────────

/** 可完整跑通 Scene.initialize() + render() 的记录型 harness（sceneColorHdrFormat.spec 同款 + 着色器文本捕获）。 */
function makeSceneHarness() {
  const { h, ctx } = makeGpuHarness();
  const passStub = {
    setPipeline: vi.fn(), setComputePipeline: vi.fn(), setBindGroup: vi.fn(), setVertexBuffer: vi.fn(),
    setIndexBuffer: vi.fn(), draw: vi.fn(), drawIndexed: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn(),
  };
  const baseDevice = (ctx as unknown as { device: Record<string, unknown> }).device;
  baseDevice.createCommandEncoder = () => ({
    beginRenderPass: () => passStub,
    beginComputePass: () => passStub,
    copyTextureToTexture: vi.fn(),
    finish: () => ({}),
  });
  return { h, context: ctx, scene: new Scene(ctx) };
}

describe('Scene.render：按 postProcess.enabled && toneMapping !== none 同步 Lighting / Transparent / Overlay 输出域', () => {
  it('HDR + aces（缺省）→ 三方线性版；toneMapping none → 三方原文；关闭后处理 → LDR 原文', async () => {
    const { h, scene } = makeSceneHarness();
    await scene.initialize();

    scene.postProcess.enabled = true; // 缺省 toneMapping = 'aces'
    scene.render();
    expect(lastPipelineCode(h, 'LightingPipeline')).toBe(selectLightingShader(true, false, false, false, false, { linear: true }));
    expect(lastPipelineCode(h, 'TransparentAccumPipeline')).toBe(TRANSPARENT_ACCUMULATION_SHADER_LINEAR);
    expect(lastPipelineCode(h, 'OverlayLabelPipeline')).toBe(OVERLAY_SHADER_LINEAR);

    scene.postProcess.toneMapping = 'none';
    scene.render();
    expect(lastPipelineCode(h, 'LightingPipeline')).toBe(LIGHTING_SHADER_HDR);
    expect(lastPipelineCode(h, 'TransparentAccumPipeline')).toBe(TRANSPARENT_ACCUMULATION_SHADER);
    expect(lastPipelineCode(h, 'OverlayLabelPipeline')).toBe(OVERLAY_SHADER);

    scene.postProcess.enabled = false;
    scene.render();
    expect(lastPipelineCode(h, 'LightingPipeline')).toBe(LIGHTING_SHADER);
    expect(lastPipelineCode(h, 'TransparentAccumPipeline')).toBe(TRANSPARENT_ACCUMULATION_SHADER);
    expect(lastPipelineCode(h, 'OverlayLabelPipeline')).toBe(OVERLAY_SHADER);

    // 再开回后处理（toneMapping 仍为 none）→ 直通原文（不线性化）
    scene.postProcess.enabled = true;
    scene.render();
    expect(lastPipelineCode(h, 'LightingPipeline')).toBe(LIGHTING_SHADER_HDR);
    expect(lastPipelineCode(h, 'OverlayLabelPipeline')).toBe(OVERLAY_SHADER);
  });
});

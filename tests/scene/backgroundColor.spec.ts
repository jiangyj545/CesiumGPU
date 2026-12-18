/**
 * backgroundColor.spec.ts – `scene.backgroundColor` / `BackgroundPass`（F 清单包 D，2026-12-06）。
 *
 * 记录型桩 device（范式照 tests/postprocess/fxaaIntegration.spec.ts）钉住：
 *  ① 缺省黑 = 关闭：execute 不编码任何 render pass、不创建任何 GPU 资源（管线 / UBO / BGL），
 *     Scene 级 render() 的 pass 序列里没有 Background Pass——缺省路径逐字节不变；
 *  ② 设色后：编码恰好一个 'Background Pass'——颜色附件 loadOp 'load'（绝不 clear 光照结果）、
 *     深度附件 = GBufferPass.getDepthView() 且 depthReadOnly、draw(3)；管线
 *     depthCompare === 'equal'、depthWriteEnabled === false、格式 depth32float；
 *  ③ 颜色写进 UBO：[0..3] = rgba、[4] = 线性目标标志（HDR 目标 1 / LDR 交换链 0）、其余 0；
 *  ④ setTargetFormat：变更重建管线（片段目标格式跟随）、同格式幂等、未建资源时不创建；
 *     Scene 级 postProcess 开 / 关来回切 → rgba16float ↔ 交换链格式；
 *  ⑤ 位置：_renderPasses 里 Lighting 之后、Overlay / Transparent 之前；
 *  ⑥ resize / destroy 幂等：深度视图每次 execute 现取（GBuffer 重建后自动换新）；
 *     destroy 后不再编码、重复 destroy 不抛；
 *  ⑦ WGSL 静态守卫（node 自检盲区）：入口点 IO 属性、UBO 全 vec4 两种对齐规则同布局、
 *     片元深度写死 1.0、无 let 重赋值 / 未解析调用。
 */
import { describe, expect, it, vi } from 'vitest';
import {
  BackgroundPass,
  BACKGROUND_SHADER,
  BACKGROUND_UNIFORM_BYTES,
  BACKGROUND_UNIFORM_OFFSETS,
  isLinearColorTarget,
  sanitizeBackgroundColor,
} from '../../src/scene/passes/BackgroundPass';
import { Color } from '../../src/math/Color';
import { Scene } from '../../src/scene/Scene';
import { SplatCollection } from '../../src/splats/SplatCollection';
import { PointCloudCollection } from '../../src/scene/PointCloudCollection';
import type { Context } from '../../src/renderer/Context';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { IPass } from '../../src/scene/passes/IPass';
import {
  blankWgslComments,
  collectWgslDefs,
  isRuleSensitive,
  layoutStruct,
  ruleSensitivity,
  structDef,
} from '../shaders/wgslUniformLayout';

// node 环境无 WebGPU 全局枚举 —— 桩范式照 tests/scene/sceneColorHdrFormat.spec.ts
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

// ── 记录型桩 ────────────────────────────────────────────────────────────────

interface PipelineRec {
  label: string;
  formats: string[];
  depthStencil?: GPUDepthStencilState;
  blend?: GPUBlendState;
}
interface PassRec {
  label: string;
  color: { view: GPUTexture | GPUTextureView; loadOp: GPULoadOp; storeOp: GPUStoreOp }[];
  depth: { view: GPUTextureView; readOnly: boolean } | null;
  draws: number[];
}
interface BufRec { label: string | undefined; size: number; destroy: ReturnType<typeof vi.fn> }
interface WriteRec { label: string | undefined; f32: Float32Array }

/** writeBuffer 载荷 → 字节拷贝（TypedArray 取其视图区间；ToneMappingPass 等直接传 ArrayBuffer）。 */
function toArrayBuffer(data: ArrayBufferView | ArrayBuffer): ArrayBuffer {
  if (data instanceof ArrayBuffer) return data.slice(0);
  return data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
}

/** UBO 是 Float32Array：期望值先过 f32 舍入再比（0.53 → 0.52999997…）。 */
const f32 = (...vals: number[]): number[] => vals.map((v) => Math.fround(v));

interface PassHarness {
  context: Context;
  encoder: GPUCommandEncoder;
  pipelines: PipelineRec[];
  passes: PassRec[];
  buffers: BufRec[];
  writes: WriteRec[];
  shaderModules: { label: string | undefined; code: string }[];
}

/** pass 级记录型桩：device 捕获管线 / buffer / 着色器模块 / writeBuffer，encoder 捕获 render pass 描述符。 */
function makePassHarness(preferredFormat: GPUTextureFormat = 'bgra8unorm'): PassHarness {
  const h: PassHarness = {
    context: null as unknown as Context,
    encoder: null as unknown as GPUCommandEncoder,
    pipelines: [], passes: [], buffers: [], writes: [], shaderModules: [],
  };
  const device = {
    createBuffer: (d: GPUBufferDescriptor): GPUBuffer => {
      const b: BufRec = { label: d.label, size: d.size, destroy: vi.fn() };
      h.buffers.push(b);
      return b as unknown as GPUBuffer;
    },
    createTexture: vi.fn(() => ({ createView: () => ({}), destroy: vi.fn() })),
    createShaderModule: (d: GPUShaderModuleDescriptor): GPUShaderModule => {
      h.shaderModules.push({ label: d.label, code: d.code });
      return {} as GPUShaderModule;
    },
    createBindGroupLayout: vi.fn(() => ({})),
    createPipelineLayout: vi.fn(() => ({})),
    createBindGroup: vi.fn(() => ({})),
    createRenderPipeline: (d: GPURenderPipelineDescriptor): GPURenderPipeline => {
      const target = Array.from(d.fragment?.targets ?? [])[0];
      h.pipelines.push({
        label: d.label ?? '',
        formats: Array.from(d.fragment?.targets ?? []).map((t) => t?.format ?? ''),
        depthStencil: d.depthStencil,
        blend: target && 'blend' in target ? target.blend : undefined,
      });
      return {} as GPURenderPipeline;
    },
    createComputePipeline: vi.fn(() => ({ getBindGroupLayout: () => ({}) })),
    createSampler: vi.fn(() => ({})),
    queue: {
      writeBuffer: (buffer: BufRec, _offset: number, data: ArrayBufferView | ArrayBuffer) => {
        h.writes.push({ label: buffer.label, f32: new Float32Array(toArrayBuffer(data)) });
      },
      writeTexture: vi.fn(),
      submit: vi.fn(),
      copyExternalImageToTexture: vi.fn(),
    },
  };
  let current: PassRec | null = null;
  h.encoder = {
    beginRenderPass: (desc: GPURenderPassDescriptor) => {
      const color = Array.from(desc.colorAttachments as Iterable<GPURenderPassColorAttachment>)
        .map((a) => ({ view: a.view, loadOp: a.loadOp, storeOp: a.storeOp }));
      // 本仓 @webgpu/types 版本深度附件字段名为 view（GBufferPass / TransparentPass 同款）
      const ds = desc.depthStencilAttachment as { view?: GPUTextureView; depthReadOnly?: boolean } | undefined | null;
      const rec: PassRec = {
        label: desc.label ?? '',
        color,
        depth: ds ? { view: ds.view!, readOnly: !!ds.depthReadOnly } : null,
        draws: [],
      };
      h.passes.push(rec);
      current = rec;
      return {
        setPipeline: vi.fn(),
        setBindGroup: vi.fn(),
        setVertexBuffer: vi.fn(),
        draw: (n: number) => { current?.draws.push(n); },
        end: vi.fn(),
      } as unknown as GPURenderPassEncoder;
    },
    copyTextureToTexture: vi.fn(),
    finish: () => ({}),
  } as unknown as GPUCommandEncoder;
  h.context = { device, preferredFormat } as unknown as Context;
  return h;
}

function makeGbufferStub() {
  const view = { tag: 'depthView' } as unknown as GPUTextureView;
  const getDepthView = vi.fn(() => view);
  return { gbuffer: { getDepthView } as unknown as GBufferPass, view, getDepthView };
}

const SKY = () => new Color(0.53, 0.71, 0.92, 1);
const last = <T>(list: T[]): T => list[list.length - 1];

// ── ① 缺省黑 = 关闭 ────────────────────────────────────────────────────────

describe('① 缺省黑 = 关闭：不编码、不分配', () => {
  it('未设色：显式 prepare() 也不创建任何 GPU 资源；execute 不编码任何 render pass', () => {
    const h = makePassHarness();
    const { gbuffer, getDepthView } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    expect(p.active).toBe(false);
    p.prepare();
    p.prepare();
    h.encoder && p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.passes).toHaveLength(0);
    expect(h.pipelines).toHaveLength(0);
    expect(h.buffers).toHaveLength(0);
    expect(h.shaderModules).toHaveLength(0);
    expect(h.writes).toHaveLength(0);
    expect(getDepthView).not.toHaveBeenCalled();
  });

  it('显式纯黑（{0,0,0,1} / 全 0 alpha / 全 NaN / 全负数）同样不编码', () => {
    const h = makePassHarness();
    const { gbuffer } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    for (const c of [new Color(0, 0, 0, 1), new Color(0, 0, 0, 0), new Color(0, 0, 0, 0.5)]) {
      p.setColor(c);
      expect(p.active, c.toString()).toBe(false);
      p.execute(h.encoder, {} as GPUTextureView, 0);
    }
    p.setColor(new Color(Number.NaN, Number.NaN, Number.NaN, 1));
    expect(p.active).toBe(false);
    p.setColor(new Color(-1, -2, -3, 1));
    expect(p.active).toBe(false);
    p.setColor(null);
    expect(p.active).toBe(false);
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.passes).toHaveLength(0);
    expect(h.pipelines).toHaveLength(0);
    expect(h.buffers).toHaveLength(0);
  });

  it('setColor(null) 关闭后再设色恢复；设回纯黑又关闭（已建的资源保留不重建）', () => {
    const h = makePassHarness();
    const { gbuffer } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    p.setColor(SKY());
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.passes).toHaveLength(1);
    expect(h.pipelines).toHaveLength(1);
    p.setColor(null);
    p.execute(h.encoder, {} as GPUTextureView, 0);
    p.setColor(Color.BLACK);
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.passes).toHaveLength(1);
    p.setColor(SKY());
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.passes).toHaveLength(2);
    expect(h.pipelines).toHaveLength(1); // 不重建
    expect(h.buffers).toHaveLength(1);
  });
});

// ── ② 设色后：pass 编码与管线状态 ──────────────────────────────────────────

describe('② 设色后：只写天空像素的 render pass', () => {
  it('恰好一个 "Background Pass"：颜色附件 = 目标视图、loadOp load / storeOp store（不 clear）；深度附件 = GBufferPass.getDepthView() 且 depthReadOnly；draw(3)', () => {
    const h = makePassHarness();
    const { gbuffer, view, getDepthView } = makeGbufferStub();
    const target = { tag: 'target' } as unknown as GPUTextureView;
    const p = new BackgroundPass(h.context, gbuffer);
    p.setColor(SKY());
    p.execute(h.encoder, target, 123);
    expect(h.passes).toHaveLength(1);
    const pass = h.passes[0];
    expect(pass.label).toBe('Background Pass');
    expect(pass.color).toHaveLength(1);
    expect(pass.color[0].view).toBe(target);
    expect(pass.color[0].loadOp).toBe('load');
    expect(pass.color[0].storeOp).toBe('store');
    expect(pass.depth).toEqual({ view, readOnly: true });
    expect(pass.draws).toEqual([3]);
    expect(getDepthView).toHaveBeenCalledTimes(1);
  });

  it('管线：depthCompare === "equal"、depthWriteEnabled === false、格式 depth32float、片段目标 = 当前目标格式、可混合格式开 src-alpha 混合', () => {
    const h = makePassHarness('bgra8unorm');
    const { gbuffer } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    p.setColor(SKY());
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.pipelines).toHaveLength(1);
    const pl = h.pipelines[0];
    expect(pl.label).toBe('BackgroundPass.Pipeline');
    expect(pl.formats).toEqual(['bgra8unorm']);
    expect(pl.depthStencil).toEqual({
      format: 'depth32float',
      depthWriteEnabled: false,
      depthCompare: 'equal',
    });
    expect(pl.blend?.color).toEqual({ srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' });
    expect(pl.blend?.alpha).toEqual({ srcFactor: 'one', dstFactor: 'zero', operation: 'add' });
    // 着色器模块源 = 导出的 BACKGROUND_SHADER（单一样本，静态守卫见 ⑦）
    expect(h.shaderModules).toHaveLength(1);
    expect(h.shaderModules[0].code).toBe(BACKGROUND_SHADER);
  });

  it('非可混合目标格式（如需特性的 rgba32float）不开混合，深度状态不变', () => {
    const h = makePassHarness('rgba32float');
    const { gbuffer } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    p.setColor(SKY());
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.pipelines[0].blend).toBeUndefined();
    expect(h.pipelines[0].depthStencil?.depthCompare).toBe('equal');
    expect(h.pipelines[0].depthStencil?.depthWriteEnabled).toBe(false);
  });
});

// ── ③ 颜色写进 UBO ─────────────────────────────────────────────────────────

describe('③ 颜色写进 UBO', () => {
  it('createBuffer 32 B = BACKGROUND_UNIFORM_BYTES；[0..3] = rgba、[4] = 线性标志（LDR 交换链 0）、[5..7] = 0；偏移与导出常量一致', () => {
    const h = makePassHarness('bgra8unorm');
    const { gbuffer } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    p.setColor(SKY());
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.buffers.map((b) => [b.label, b.size])).toEqual([['BackgroundPass.UBO', 32]]);
    expect(BACKGROUND_UNIFORM_BYTES).toBe(32);
    expect(h.writes).toHaveLength(1);
    expect(h.writes[0].label).toBe('BackgroundPass.UBO');
    const d = h.writes[0].f32;
    expect(d.byteLength).toBe(BACKGROUND_UNIFORM_BYTES);
    expect(Array.from(d)).toEqual(f32(0.53, 0.71, 0.92, 1, 0, 0, 0, 0));
    expect(BACKGROUND_UNIFORM_OFFSETS.color).toBe(0);
    expect(BACKGROUND_UNIFORM_OFFSETS.flags).toBe(16);
  });

  it('HDR 目标（rgba16float）→ 线性标志 1；换回交换链格式 → 0（同一 UBO，每帧重写）', () => {
    const h = makePassHarness('bgra8unorm');
    const { gbuffer } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    p.setColor(SKY());
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(last(h.writes).f32[4]).toBe(0);
    p.setTargetFormat('rgba16float');
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(last(h.writes).f32[4]).toBe(1);
    p.setTargetFormat('bgra8unorm');
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(last(h.writes).f32[4]).toBe(0);
  });

  it('setToneMapped(false)：线性目标（rgba16float）也不转线性——postProcess 开 + toneMapping none 直通时背景色按显示色直写（独立检查 W1-1）', () => {
    const h = makePassHarness('bgra8unorm');
    const { gbuffer } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    p.setColor(SKY());
    p.setTargetFormat('rgba16float');
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(last(h.writes).f32[4]).toBe(1); // 缺省：下游还有色调映射 + gamma → 转线性
    p.setToneMapped(false);
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(last(h.writes).f32[4]).toBe(0); // none 直通 → 显示色直写
    // UBO 是 Float32Array：按 f32 舍入逐分量比
    const w = last(h.writes).f32;
    expect([w[0], w[1], w[2], w[3]]).toEqual([Math.fround(SKY().red), Math.fround(SKY().green), Math.fround(SKY().blue), Math.fround(SKY().alpha)]);
    p.setToneMapped(true);
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(last(h.writes).f32[4]).toBe(1);
  });

  it('isLinearColorTarget：浮点场景 RT / *-srgb → true；8 bit unorm 交换链 → false', () => {
    expect(isLinearColorTarget('rgba16float')).toBe(true);
    expect(isLinearColorTarget('rgba32float')).toBe(true);
    expect(isLinearColorTarget('rgba8unorm-srgb')).toBe(true);
    expect(isLinearColorTarget('bgra8unorm-srgb')).toBe(true);
    expect(isLinearColorTarget('bgra8unorm')).toBe(false);
    expect(isLinearColorTarget('rgba8unorm')).toBe(false);
  });

  it('颜色净化：NaN / 负数 → 0、alpha 夹到 [0,1]；RGB 上限不夹（HDR 目标允许 > 1）', () => {
    expect(sanitizeBackgroundColor(null)).toBeNull();
    expect(sanitizeBackgroundColor(new Color(Number.NaN, -0.5, 0.25, 2))).toEqual({ r: 0, g: 0, b: 0.25, a: 1 });
    expect(sanitizeBackgroundColor(new Color(0.5, 0.5, 0.5, -1))).toEqual({ r: 0.5, g: 0.5, b: 0.5, a: 0 });
    expect(sanitizeBackgroundColor(new Color(2, 3, 4, 0.5))).toEqual({ r: 2, g: 3, b: 4, a: 0.5 });
    const h = makePassHarness();
    const { gbuffer } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    p.setColor(new Color(Number.NaN, -1, 0.2, 7));
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(Array.from(last(h.writes).f32)).toEqual(f32(0, 0, 0.2, 1, 0, 0, 0, 0));
  });

  it('持有颜色引用：原地改 scene.backgroundColor 的分量下一帧生效（无需重新 setColor）', () => {
    const h = makePassHarness();
    const { gbuffer } = makeGbufferStub();
    const c = SKY();
    const p = new BackgroundPass(h.context, gbuffer);
    p.setColor(c);
    expect(p.color).toBe(c);
    p.execute(h.encoder, {} as GPUTextureView, 0);
    c.blue = 0.1;
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(last(h.writes).f32[2]).toBe(Math.fround(0.1));
  });
});

// ── ④ setTargetFormat ──────────────────────────────────────────────────────

describe('④ setTargetFormat：目标格式变更重建管线', () => {
  it('变更 → 片段目标格式跟随（管线数 +1）；同格式幂等不重建', () => {
    const h = makePassHarness('bgra8unorm');
    const { gbuffer } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    expect(p.targetFormat).toBe('bgra8unorm');
    p.setColor(SKY());
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.pipelines.map((x) => x.formats)).toEqual([['bgra8unorm']]);
    p.setTargetFormat('rgba16float');
    expect(p.targetFormat).toBe('rgba16float');
    expect(h.pipelines.map((x) => x.formats)).toEqual([['bgra8unorm'], ['rgba16float']]);
    p.setTargetFormat('rgba16float');
    p.setTargetFormat('rgba16float');
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.pipelines).toHaveLength(2);
    // 重建的管线深度状态不变
    expect(last(h.pipelines).depthStencil).toEqual({
      format: 'depth32float', depthWriteEnabled: false, depthCompare: 'equal',
    });
  });

  it('未建资源时 setTargetFormat 只记格式、不创建任何资源；之后首次 execute 建出的管线即新格式', () => {
    const h = makePassHarness('bgra8unorm');
    const { gbuffer } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    p.setTargetFormat('rgba16float');
    expect(h.pipelines).toHaveLength(0);
    expect(h.buffers).toHaveLength(0);
    p.setColor(SKY());
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.pipelines.map((x) => x.formats)).toEqual([['rgba16float']]);
    expect(last(h.writes).f32[4]).toBe(1);
  });

  it('构造参 targetFormat 可指定初始格式；缺省取 context.preferredFormat', () => {
    const h = makePassHarness('rgba8unorm');
    const { gbuffer } = makeGbufferStub();
    expect(new BackgroundPass(h.context, gbuffer).targetFormat).toBe('rgba8unorm');
    expect(new BackgroundPass(h.context, gbuffer, 'rgba16float').targetFormat).toBe('rgba16float');
  });
});

// ── Scene 级：位置 / HDR 切换 / 缺省零编码 ─────────────────────────────────

interface SceneHarness {
  scene: Scene;
  labels: string[];
  pipelines: PipelineRec[];
  buffers: BufRec[];
  writes: WriteRec[];
}

/** 可完整跑通 Scene.initialize() + render() 的记录型桩（照 tests/scene/sceneColorHdrFormat.spec.ts，加 pass 标签记录）。 */
function makeSceneHarness(): SceneHarness {
  const labels: string[] = [];
  const pipelines: PipelineRec[] = [];
  const buffers: BufRec[] = [];
  const writes: WriteRec[] = [];
  const passStub = {
    setPipeline: vi.fn(), setComputePipeline: vi.fn(), setBindGroup: vi.fn(), setVertexBuffer: vi.fn(),
    setIndexBuffer: vi.fn(), draw: vi.fn(), drawIndexed: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn(),
  };
  const device = {
    createBuffer: (d: GPUBufferDescriptor): GPUBuffer => {
      const b: BufRec = { label: d.label, size: d.size, destroy: vi.fn() };
      buffers.push(b);
      return b as unknown as GPUBuffer;
    },
    createTexture: (d: GPUTextureDescriptor): GPUTexture => {
      const view = {} as GPUTextureView;
      return { label: d.label, destroy: vi.fn(), createView: () => view } as unknown as GPUTexture;
    },
    createShaderModule: vi.fn(() => ({})),
    createBindGroupLayout: vi.fn(() => ({})),
    createPipelineLayout: vi.fn(() => ({})),
    createBindGroup: vi.fn(() => ({})),
    createRenderPipeline: (d: GPURenderPipelineDescriptor): GPURenderPipeline => {
      const target = Array.from(d.fragment?.targets ?? [])[0];
      pipelines.push({
        label: d.label ?? '',
        formats: Array.from(d.fragment?.targets ?? []).map((t) => t?.format ?? ''),
        depthStencil: d.depthStencil,
        blend: target && 'blend' in target ? target.blend : undefined,
      });
      return { label: d.label, getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline;
    },
    createComputePipeline: vi.fn(() => ({ getBindGroupLayout: () => ({}) })),
    createSampler: vi.fn(() => ({})),
    createCommandEncoder: () => ({
      beginRenderPass: (desc: GPURenderPassDescriptor) => { labels.push(desc.label ?? ''); return passStub; },
      beginComputePass: () => passStub,
      copyTextureToTexture: vi.fn(),
      finish: () => ({}),
    }),
    queue: {
      writeBuffer: (buffer: BufRec, _offset: number, data: ArrayBufferView | ArrayBuffer) => {
        writes.push({ label: buffer.label, f32: new Float32Array(toArrayBuffer(data)) });
      },
      writeTexture: vi.fn(), submit: vi.fn(), copyExternalImageToTexture: vi.fn(),
    },
  };
  const canvas = { width: 320, height: 240 };
  const context = {
    device,
    canvas,
    preferredFormat: 'bgra8unorm',
    initialized: true,
    deviceLost: false,
    get drawingBufferWidth() { return canvas.width; },
    get drawingBufferHeight() { return canvas.height; },
    createSampler: () => ({}),
    createShaderModule: () => ({}),
    writeBuffer: () => {},
    getCurrentTextureView: () => ({}),
    submit: () => {},
    resize: () => {},
  } as unknown as Context;
  return { scene: new Scene(context), labels, pipelines, buffers, writes };
}

const pipelinesOf = (h: SceneHarness, label: string): PipelineRec[] => h.pipelines.filter((p) => p.label === label);

describe('⑤ Scene 接线：位置 / HDR 切换 / 缺省零编码', () => {
  it('_renderPasses 顺序：GBuffer → Lighting → Background → Splat → PointCloud → Overlay → Transparent', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    const order = (h.scene as unknown as { _renderPasses: IPass[] })._renderPasses.map((p) => p.label);
    expect(order).toEqual(['GBufferPass', 'LightingPass', 'BackgroundPass', 'SplatPass', 'PointCloudPass', 'OverlayPass', 'TransparentPass']);
    // 既有 pass 的相对顺序不变
    expect(order.filter((l) => l !== 'BackgroundPass' && l !== 'SplatPass' && l !== 'PointCloudPass'))
      .toEqual(['GBufferPass', 'LightingPass', 'OverlayPass', 'TransparentPass']);
    // 集合与 pass 均已接线（SplatPass 在 Background 之后、Overlay 之前；PointCloudPass 紧跟 SplatPass）
    expect(h.scene.splats).toBeInstanceOf(SplatCollection);
    expect(h.scene.splatPass?.label).toBe('SplatPass');
    expect(h.scene.pointClouds).toBeInstanceOf(PointCloudCollection);
    expect(h.scene.pointCloudPass?.label).toBe('PointCloudPass');
  });

  it('缺省 backgroundColor = {0,0,0,1}：render() 不编码 Background Pass、不建其管线 / UBO（缺省路径零变化）', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    expect(h.scene.backgroundColor).toEqual(new Color(0, 0, 0, 1));
    expect(h.scene.backgroundColor.equals(Color.BLACK)).toBe(true);
    h.scene.render();
    h.scene.render();
    expect(h.labels).not.toContain('Background Pass');
    expect(pipelinesOf(h, 'BackgroundPass.Pipeline')).toHaveLength(0);
    expect(h.buffers.some((b) => b.label === 'BackgroundPass.UBO')).toBe(false);
    // 既有 pass 照常编码（GBuffer + Lighting 每帧各一次）
    expect(h.labels.filter((l) => l === 'GBuffer Pass')).toHaveLength(2);
    expect(h.labels.filter((l) => l === 'Lighting Pass')).toHaveLength(2);
  });

  it('设色后：Background Pass 紧跟 Lighting Pass；管线目标 = 交换链格式；UBO 线性标志 0', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    h.scene.backgroundColor = SKY();
    h.scene.render();
    const i = h.labels.indexOf('Lighting Pass');
    expect(i).toBeGreaterThanOrEqual(0);
    expect(h.labels[i + 1]).toBe('Background Pass');
    expect(h.labels.filter((l) => l === 'Background Pass')).toHaveLength(1);
    expect(last(pipelinesOf(h, 'BackgroundPass.Pipeline')).formats).toEqual(['bgra8unorm']);
    const w = last(h.writes.filter((x) => x.label === 'BackgroundPass.UBO'));
    expect(Array.from(w.f32)).toEqual(f32(0.53, 0.71, 0.92, 1, 0, 0, 0, 0));
  });

  it('postProcess 开 → 管线 rgba16float + 线性标志 1；关 → 回交换链格式 + 标志 0；来回切各重建一次', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    h.scene.backgroundColor = SKY();
    h.scene.render();
    h.scene.postProcess.enabled = true;
    h.scene.render();
    expect(last(pipelinesOf(h, 'BackgroundPass.Pipeline')).formats).toEqual(['rgba16float']);
    expect(last(h.writes.filter((x) => x.label === 'BackgroundPass.UBO')).f32[4]).toBe(1);
    h.scene.postProcess.enabled = false;
    h.scene.render();
    expect(last(pipelinesOf(h, 'BackgroundPass.Pipeline')).formats).toEqual(['bgra8unorm']);
    expect(last(h.writes.filter((x) => x.label === 'BackgroundPass.UBO')).f32[4]).toBe(0);
    expect(pipelinesOf(h, 'BackgroundPass.Pipeline')).toHaveLength(3);
    // 同状态下再渲染不重建
    h.scene.render();
    expect(pipelinesOf(h, 'BackgroundPass.Pipeline')).toHaveLength(3);
  });

  it('Scene 接线：postProcess 开 + toneMapping "none"（直通）→ 背景色不转线性（标志 0）；改回 aces → 1（独立检查 W1-1）', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    h.scene.backgroundColor = SKY();
    h.scene.postProcess.enabled = true;
    h.scene.postProcess.toneMapping = 'none';
    h.scene.render();
    const bgWrites = () => last(h.writes.filter((x) => x.label === 'BackgroundPass.UBO')).f32;
    expect(bgWrites()[4]).toBe(0);
    expect(Array.from(bgWrites().slice(0, 4))).toEqual([Math.fround(SKY().red), Math.fround(SKY().green), Math.fround(SKY().blue), Math.fround(SKY().alpha)]);
    h.scene.postProcess.toneMapping = 'aces';
    h.scene.render();
    expect(bgWrites()[4]).toBe(1);
    h.scene.postProcess.toneMapping = 'reinhard';
    h.scene.render();
    expect(bgWrites()[4]).toBe(1);
  });

  it('原地改 scene.backgroundColor 分量下一帧生效；改回纯黑后不再编码', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    h.scene.backgroundColor.red = 0.25;
    h.scene.render();
    expect(h.labels.filter((l) => l === 'Background Pass')).toHaveLength(1);
    expect(last(h.writes.filter((x) => x.label === 'BackgroundPass.UBO')).f32[0]).toBe(0.25);
    h.scene.backgroundColor.red = 0;
    h.scene.render();
    expect(h.labels.filter((l) => l === 'Background Pass')).toHaveLength(1);
  });

  it('Scene.resize 幂等：多次 resize 后设色渲染，每帧仍恰好一个 Background Pass', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    h.scene.resize(640, 360);
    h.scene.resize(640, 360);
    h.scene.backgroundColor = SKY();
    h.scene.render();
    expect(h.labels.filter((l) => l === 'Background Pass')).toHaveLength(1);
    expect(pipelinesOf(h, 'BackgroundPass.Pipeline')).toHaveLength(1);
  });

  it('Scene.destroy 后背景 pass 资源已释放，重复 destroy 不抛', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    h.scene.backgroundColor = SKY();
    h.scene.render();
    const ubo = h.buffers.find((b) => b.label === 'BackgroundPass.UBO');
    expect(ubo).toBeDefined();
    h.scene.destroy();
    expect(ubo!.destroy).toHaveBeenCalledTimes(1);
    expect(() => h.scene.destroy()).not.toThrow();
  });
});

// ── ⑥ resize / destroy 幂等（pass 级）──────────────────────────────────────

describe('⑥ resize / destroy 幂等', () => {
  it('resize 是可选协议（无尺寸状态）：多次调用无副作用；深度视图每次 execute 现取——GBuffer 重建后自动换新视图', () => {
    const h = makePassHarness();
    let view = { tag: 'depth#1' } as unknown as GPUTextureView;
    const getDepthView = vi.fn(() => view);
    const p = new BackgroundPass(h.context, { getDepthView } as unknown as GBufferPass);
    (p as IPass).resize?.(640, 360);
    (p as IPass).resize?.(640, 360);
    p.setColor(SKY());
    p.execute(h.encoder, {} as GPUTextureView, 0);
    // 模拟 GBufferPass.resize → _destroyTextures + _create：深度视图换了身份
    view = { tag: 'depth#2' } as unknown as GPUTextureView;
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(getDepthView).toHaveBeenCalledTimes(2);
    expect(h.passes[0].depth?.view).not.toBe(view);
    expect(h.passes[1].depth?.view).toBe(view);
    expect(h.passes[1].depth?.readOnly).toBe(true);
    expect(h.pipelines).toHaveLength(1); // 与尺寸无关，不重建
  });

  it('destroy：UBO 恰好销毁一次；之后 execute / prepare 不编码不重建；setTargetFormat 不重建；重复 destroy 不抛', () => {
    const h = makePassHarness();
    const { gbuffer } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    p.setColor(SKY());
    p.execute(h.encoder, {} as GPUTextureView, 0);
    const ubo = h.buffers.find((b) => b.label === 'BackgroundPass.UBO');
    expect(ubo).toBeDefined();
    p.destroy();
    expect(ubo!.destroy).toHaveBeenCalledTimes(1);
    expect(h.writes).toHaveLength(1);
    p.destroy();
    p.destroy();
    expect(ubo!.destroy).toHaveBeenCalledTimes(1);
    p.execute(h.encoder, {} as GPUTextureView, 0);
    p.prepare();
    p.setTargetFormat('rgba16float');
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.passes).toHaveLength(1);
    expect(h.pipelines).toHaveLength(1);
    expect(h.buffers).toHaveLength(1);
    expect(h.writes).toHaveLength(1);
  });

  it('从未激活过的 pass：destroy 不抛、不碰任何资源', () => {
    const h = makePassHarness();
    const { gbuffer } = makeGbufferStub();
    const p = new BackgroundPass(h.context, gbuffer);
    expect(() => p.destroy()).not.toThrow();
    expect(() => p.destroy()).not.toThrow();
    expect(h.buffers).toHaveLength(0);
  });

  it('device 不可用时 execute 不静默吞掉：跳过编码并只警告一次（不逐帧刷屏）', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const { gbuffer } = makeGbufferStub();
      const ctx = { preferredFormat: 'bgra8unorm' } as unknown as Context; // 没有 device
      const h = makePassHarness();
      const p = new BackgroundPass(ctx, gbuffer);
      p.setColor(SKY());
      p.execute(h.encoder, {} as GPUTextureView, 0);
      p.execute(h.encoder, {} as GPUTextureView, 0);
      p.execute(h.encoder, {} as GPUTextureView, 0);
      expect(h.passes).toHaveLength(0);
      expect(warn).toHaveBeenCalledTimes(1);
      expect(String(warn.mock.calls[0][0])).toContain('BackgroundPass.execute: not prepared');
    } finally {
      warn.mockRestore();
    }
  });
});

// ── ⑦ WGSL 静态守卫（node 自检盲区：WGSL 解析错只在真机 createShaderModule 抛）────

const WGSL_BUILTINS = new Set([
  'vec2', 'vec3', 'vec4', 'vec2f', 'vec3f', 'vec4f', 'array', 'f32', 'u32', 'i32', 'bool',
  'dot', 'abs', 'clamp', 'min', 'max', 'mix', 'step', 'smoothstep', 'pow', 'sqrt', 'normalize', 'length',
]);
const WGSL_RESERVED = new Set([
  'NULL', 'Self', 'abstract', 'active', 'alignas', 'alignof', 'as', 'asm', 'asm_fragment', 'async',
  'attribute', 'auto', 'await', 'become', 'binding_array', 'cast', 'catch', 'class', 'co_await', 'co_return',
  'co_yield', 'coherent', 'column_major', 'common', 'compile', 'compile_fragment', 'concept', 'const_cast',
  'consteval', 'constexpr', 'constinit', 'crate', 'debugger', 'decltype', 'delete', 'demote', 'demote_to_helper',
  'do', 'dynamic_cast', 'enum', 'explicit', 'export', 'extends', 'extern', 'external', 'fallthrough', 'filter',
  'final', 'finally', 'friend', 'from', 'fxGroup', 'get', 'goto', 'groupshared', 'highp', 'impl', 'implements',
  'import', 'inline', 'instanceof', 'interface', 'layout', 'lowp', 'macro', 'macro_rules', 'match', 'mediump',
  'meta', 'mod', 'module', 'move', 'mut', 'mutable', 'namespace', 'new', 'nil', 'noexcept', 'noinline',
  'nointerpolation', 'non_coherent', 'noncoherent', 'noperspective', 'null', 'nullptr', 'of', 'operator',
  'package', 'packoffset', 'partition', 'pass', 'patch', 'pixelfragment', 'precise', 'precision', 'premerge',
  'priv', 'protected', 'pub', 'public', 'readonly', 'ref', 'register', 'reinterpret_cast', 'require',
  'resource', 'restrict', 'self', 'set', 'shared', 'sizeof', 'smooth', 'snorm', 'static', 'static_assert',
  'static_cast', 'std', 'subroutine', 'super', 'target', 'template', 'this', 'thread_local', 'throw', 'trait',
  'try', 'type', 'typedef', 'typeid', 'typename', 'typeof', 'union', 'unless', 'unorm', 'unsafe', 'unsized',
  'use', 'using', 'varying', 'virtual', 'volatile', 'wgsl', 'where', 'while', 'writeonly', 'yield',
]);

function stripWgslComments(wgsl: string): string {
  return wgsl.split('\n').map((l) => l.replace(/\/\/.*$/, '')).join('\n');
}

describe('⑧ E6 地表旁路接线：scene.postProcess.bypassGlobeSurface（缺省关 = 逐像素不变）', () => {
  it('缺省 false：postProcess 开时每帧下发 null（globeMask 为 null）；置 true → globeMask = GBuffer 法线视图；置回 false → null', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    const normalView = (h.scene as unknown as { _gbufferPass: { textures: { normalView: GPUTextureView } } })._gbufferPass.textures.normalView;
    h.scene.postProcess.enabled = true;
    h.scene.render();
    expect(h.scene.postProcess.bypassGlobeSurface).toBe(false);
    expect(h.scene.postProcess.globeMask).toBeNull();
    h.scene.postProcess.bypassGlobeSurface = true;
    h.scene.render();
    expect(h.scene.postProcess.globeMask).toBe(normalView);
    // 同视图再渲染不抛、不换
    h.scene.render();
    expect(h.scene.postProcess.globeMask).toBe(normalView);
    h.scene.postProcess.bypassGlobeSurface = false;
    h.scene.render();
    expect(h.scene.postProcess.globeMask).toBeNull();
  });

  it('postProcess 关时不碰掩膜（即使开关为 true 也保持 null——后处理链不执行）', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    h.scene.postProcess.bypassGlobeSurface = true;
    h.scene.render();
    expect(h.scene.postProcess.globeMask).toBeNull();
  });
});

describe('⑦ WGSL 静态守卫（BACKGROUND_SHADER）', () => {
  it('入口点 IO 属性齐全：VS 入 @builtin(vertex_index)、出 @builtin(position)；FS 出 @location(0) + @builtin(frag_depth)', () => {
    const src = BACKGROUND_SHADER;
    expect(src).toMatch(/@vertex\s+fn\s+vs_main\s*\(\s*@builtin\(vertex_index\)\s+vid\s*:\s*u32\s*\)\s*->\s*VsOut/);
    expect(src).toMatch(/struct VsOut\s*\{[^}]*@builtin\(position\)\s+pos\s*:\s*vec4<f32>/);
    expect(src).toMatch(/@fragment\s+fn\s+fs_main\s*\(\s*\)\s*->\s*FsOut/);
    expect(src).toMatch(/struct FsOut\s*\{[^}]*@location\(0\)\s+color\s*:\s*vec4<f32>,[^}]*@builtin\(frag_depth\)\s+depth\s*:\s*f32,/);
  });

  it('片元深度写死 1.0（= GBuffer 深度清屏值）；线性目标 pow(2.2)（ToneMappingPass gamma 1/2.2 的逆）', () => {
    const body = BACKGROUND_SHADER.slice(BACKGROUND_SHADER.indexOf('fn fs_main'));
    expect(body).toContain('out.depth = 1.0;');
    expect(body).toContain('pow(rgb, vec3<f32>(2.2))');
    expect(body).toMatch(/if\s*\(bg\.flags\.x > 0\.5\)/);
    // 没有 discard：片元深度比较是唯一的像素筛选
    expect(body).not.toContain('discard');
  });

  it('UBO 全 vec4：BackgroundUniforms 两种对齐规则下 color@0 / flags@16、大小 32 B，非规则敏感；CPU 偏移常量对账', () => {
    const defs = collectWgslDefs(blankWgslComments(BACKGROUND_SHADER));
    const def = structDef(defs, 'BackgroundUniforms');
    for (const rule of ['current', 'legacy'] as const) {
      const layout = layoutStruct(def, defs, rule);
      expect(layout.offsets, rule).toEqual({ color: 0, flags: 16 });
      expect(layout.size, rule).toBe(BACKGROUND_UNIFORM_BYTES);
    }
    expect(def.members.map((m) => m.typeText)).toEqual(['vec4<f32>', 'vec4<f32>']);
    expect(isRuleSensitive(ruleSensitivity(def, defs))).toBe(false);
    // CPU 侧写入偏移（字节）与 struct 成员偏移一致
    expect(BACKGROUND_UNIFORM_OFFSETS.color).toBe(0);
    expect(BACKGROUND_UNIFORM_OFFSETS.flags >> 2).toBe(4);
  });

  it('无 let 重赋值、声明位无 WGSL 保留字、无未解析 fn 调用', () => {
    const cleaned = stripWgslComments(BACKGROUND_SHADER);
    // let 重赋值（改 var）
    const letNames = [...cleaned.matchAll(/\blet\s+([a-zA-Z_]\w*)\s*(?::[^=]+)?=/g)].map((m) => m[1]);
    for (const name of letNames) {
      expect(cleaned, `let ${name} 被重赋值`).not.toMatch(new RegExp(`^\\s*${name}\\s*(?:\\+=|-=|\\*=|/=|=(?!=))`, 'm'));
    }
    // 保留字
    for (const m of cleaned.matchAll(/\b(?:let|var|const|fn|struct)\s+([a-zA-Z_]\w*)/g)) {
      expect(WGSL_RESERVED.has(m[1]), `声明 "${m[1]}" 是 WGSL 保留关键字`).toBe(false);
    }
    // 未解析调用
    const defined = new Set([...cleaned.matchAll(/\bfn\s+([a-zA-Z_]\w*)\s*\(/g)].map((m) => m[1]));
    const called = new Set([...cleaned.matchAll(/(?<![.\w@$])([a-zA-Z_]\w*)\s*\(/g)].map((m) => m[1]));
    const unresolved = [...called].filter((n) => !defined.has(n) && !WGSL_BUILTINS.has(n)
      && !['if', 'for', 'while', 'switch', 'return', 'fn'].includes(n));
    expect(unresolved, `未解析调用：${unresolved.join(', ')}`).toEqual([]);
  });
});

/**
 * fxaaIntegration.spec.ts – PostProcessManager 的 FXAA 接入（2026-12-06）。
 *
 * 链路：`… → Composite → ToneMapping → [fxaa.enabled] 中间 RT（swapChain 格式、全分辨率）
 * → FxaaPass → targetView`。fxaa 默认关闭：ToneMapping 仍直接写 targetView，
 * 编码出的 render pass 序列与接入前一致（零回归）。
 *
 * 本 spec 用记录型桩 device 钉住：
 *   ① 默认关闭：最后一个 pass 写 targetView、没有 'FxaaPass'、不创建 FxaaPass / 中间 RT；
 *   ② 开启：ToneMapping 写中间 RT（格式 = 输出格式、尺寸 = 画布），'FxaaPass' 写
 *      targetView 且位于链末；FxaaPass 的输入视图 = 中间 RT 的视图；
 *   ③ 运行时开关来回切：关闭后恢复旧路径；中间 RT / pass 只建一次；
 *   ④ resize：中间 RT 跟随画布尺寸，FxaaPass 的绑定组换到新视图；
 *   ⑤ 参数夹取：越界 / NaN 在写进 FxaaPass UBO 前被夹到 [0, 1] / 缺省值；
 *   ⑥ 配置：构造配置合并、getConfig 快照含 fxaa 副本、validate 报 fxaa 越界；
 *   ⑦ destroy：FxaaPass 的 UBO 与中间 RT 被销毁，之后 execute 不编码，重复 destroy 不抛。
 */
import { describe, expect, it, vi } from 'vitest';
import { PostProcessManager } from '../../src/postprocessing/PostProcessManager';
import {
  FXAA_DEFAULTS,
  defaultPostProcessConfig,
  sanitizeFxaaParams,
  validatePostProcessConfig,
} from '../../src/postprocessing/PostProcessConfig';

// node 环境无 WebGPU 全局枚举 —— 桩范式照 tests/postprocess/postProcessManager.spec.ts
const g = globalThis as unknown as Record<string, unknown>;
g.GPUTextureUsage ??= { RENDER_ATTACHMENT: 0x10, TEXTURE_BINDING: 0x08, COPY_DST: 0x04, STORAGE_BINDING: 0x80 };
g.GPUBufferUsage ??= { UNIFORM: 0x40, COPY_DST: 0x08, VERTEX: 0x20, INDEX: 0x10, COPY_SRC: 0x04 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

interface BufRec { label: string; size: number; destroyed: boolean; destroy: ReturnType<typeof vi.fn> }
interface TexRec { label: string; format: GPUTextureFormat; width: number; height: number; view: GPUTextureView; destroyed: boolean }
interface WriteRec { label: string; f32: Float32Array }
interface PassDesc { label: string; view: GPUTextureView | GPUTexture; loadOp: GPULoadOp; draws: number[] }
interface Harness {
  device: GPUDevice;
  buffers: BufRec[];
  textures: TexRec[];
  writes: WriteRec[];
  bindGroups: { label: string | undefined; entries: GPUBindGroupEntry[] }[];
  passes: PassDesc[];
  encoder: GPUCommandEncoder;
}

/** 记录型桩 device：buffer / texture（带稳定 view 身份）/ sampler / module / BGL / bind group / 管线 / render pass。 */
function makeHarness(): Harness {
  const h: Harness = {
    device: null as unknown as GPUDevice,
    buffers: [], textures: [], writes: [], bindGroups: [], passes: [],
    encoder: null as unknown as GPUCommandEncoder,
  };
  const device = {
    createBuffer: (desc: GPUBufferDescriptor): GPUBuffer => {
      const b: BufRec = { label: desc.label ?? '', size: desc.size, destroyed: false, destroy: vi.fn(() => { b.destroyed = true; }) };
      h.buffers.push(b);
      return b as unknown as GPUBuffer;
    },
    createTexture: (desc: GPUTextureDescriptor): GPUTexture => {
      // size 既可能是元组 [w, h, d]，也可能是 { width, height } 对象（RenderTexture 用对象形式）
      const s = desc.size as [number, number, number] | { width: number; height: number };
      const sw = Array.isArray(s) ? s[0] : s.width;
      const sh = Array.isArray(s) ? s[1] : s.height;
      const rec: TexRec = {
        label: desc.label ?? '', format: desc.format, width: sw, height: sh, view: null as unknown as GPUTextureView,
        destroyed: false,
      };
      h.textures.push(rec);
      const tex = {
        label: desc.label,
        createView: () => rec.view,
        destroy: vi.fn(() => { rec.destroyed = true; }),
      } as unknown as GPUTexture;
      rec.view = { texture: tex, label: `${rec.label}.View` } as unknown as GPUTextureView;
      return tex;
    },
    createSampler: (desc: GPUSamplerDescriptor): GPUSampler => ({ label: desc.label }) as unknown as GPUSampler,
    createShaderModule: (): GPUShaderModule => ({ label: 'module' }) as unknown as GPUShaderModule,
    createBindGroupLayout: (desc: GPUBindGroupLayoutDescriptor): GPUBindGroupLayout =>
      ({ label: desc.label, entries: Array.from(desc.entries) }) as unknown as GPUBindGroupLayout,
    createPipelineLayout: (desc: GPUPipelineLayoutDescriptor): GPUPipelineLayout =>
      ({ label: desc.label, getBindGroupLayout: () => Array.from(desc.bindGroupLayouts)[0] }) as unknown as GPUPipelineLayout,
    createRenderPipeline: (): GPURenderPipeline => ({ label: 'pipeline' }) as unknown as GPURenderPipeline,
    createBindGroup: (desc: GPUBindGroupDescriptor): GPUBindGroup => {
      const rec = { label: desc.label, entries: Array.from(desc.entries) };
      h.bindGroups.push(rec);
      return rec as unknown as GPUBindGroup;
    },
    queue: {
      writeBuffer: vi.fn((buffer: BufRec, _offset: number, data: BufferSource) => {
        h.writes.push({ label: buffer.label, f32: new Float32Array(data as Float32Array) });
      }),
      writeTexture: vi.fn(),
    },
    features: { has: () => false },
  };
  h.device = device as unknown as GPUDevice;
  h.encoder = {
    beginRenderPass: vi.fn((desc: GPURenderPassDescriptor) => {
      const a = Array.from(desc.colorAttachments)[0]!;
      const rec: PassDesc = { label: desc.label ?? '', view: a.view!, loadOp: a.loadOp!, draws: [] };
      h.passes.push(rec);
      return {
        setPipeline: () => undefined,
        setBindGroup: () => undefined,
        setVertexBuffer: () => undefined,
        setIndexBuffer: () => undefined,
        draw: (n: number) => { rec.draws.push(n); },
        drawIndexed: (n: number) => { rec.draws.push(n); },
        end: () => undefined,
      } as unknown as GPURenderPassEncoder;
    }),
  } as unknown as GPUCommandEncoder;
  return h;
}

const last = <T>(list: T[]): T => list[list.length - 1];
const texturesOf = (h: Harness, label: string): TexRec[] => h.textures.filter((t) => t.label === label);
/** 最近一次写进某个 buffer 的数据。 */
function lastWrite(h: Harness, label: string): Float32Array {
  const list = h.writes.filter((w) => w.label === label);
  const w = last(list);
  if (!w) throw new Error(`没有写进 ${label} 的数据`);
  return w.f32;
}

function makeManager(h: Harness, w = 640, hh = 360): PostProcessManager {
  const manager = new PostProcessManager(h.device, 'bgra8unorm', w, hh);
  manager.enabled = true;
  return manager;
}

describe('① 默认关闭：ToneMapping 直接写 targetView', () => {
  it('最后一个 pass 写 targetView、没有 FxaaPass、不创建 FxaaPass 的 UBO 与中间 RT', () => {
    const h = makeHarness();
    const manager = makeManager(h);
    const sceneView = {} as GPUTextureView;
    const target = {} as GPUTextureView;
    manager.execute(h.encoder, sceneView, target, 0);
    expect(h.passes.length).toBeGreaterThan(0);
    expect(last(h.passes).view).toBe(target);
    expect(h.passes.some((p) => p.label === 'FxaaPass')).toBe(false);
    expect(texturesOf(h, 'PostProcess.Fxaa')).toHaveLength(0);
    expect(h.buffers.some((b) => b.label === 'FxaaPass.UBO')).toBe(false);
    expect(manager.fxaa.enabled).toBe(false);
  });
});

describe('② 开启 fxaa：ToneMapping → 中间 RT → FxaaPass → targetView', () => {
  it('中间 RT 格式 = 输出格式、尺寸 = 画布；FxaaPass 位于链末并写 targetView；其绑定组绑的是中间 RT 的视图', () => {
    const h = makeHarness();
    const manager = makeManager(h, 640, 360);
    manager.fxaa.enabled = true;
    const sceneView = {} as GPUTextureView;
    const target = {} as GPUTextureView;
    manager.execute(h.encoder, sceneView, target, 0);

    const fx = last(h.passes);
    expect(fx.label).toBe('FxaaPass');
    expect(fx.view).toBe(target);
    expect(fx.loadOp).toBe('clear'); // 重绘整幅：必须在链末
    expect(fx.draws).toEqual([3]);   // 全屏三角形
    // 倒数第二个 = ToneMapping：写中间 RT
    const tone = h.passes[h.passes.length - 2];
    const rt = texturesOf(h, 'PostProcess.Fxaa');
    expect(rt).toHaveLength(1);
    expect(rt[0].format).toBe('bgra8unorm');
    expect([rt[0].width, rt[0].height]).toEqual([640, 360]);
    expect(tone.view).toBe(rt[0].view);
    expect(tone.view).not.toBe(target);
    // FxaaPass 的绑定组：绑定 1（输入纹理）= 中间 RT 的视图
    const fxBg = last(h.bindGroups.filter((b) => b.label === 'FxaaPass.BG'));
    const entriesByBinding = new Map(fxBg.entries.map((e) => [e.binding, e.resource]));
    expect(entriesByBinding.get(1)).toBe(rt[0].view);
    // 其余 pass 的数量不变：比关闭时恰好多一个（FxaaPass）
    const h0 = makeHarness();
    makeManager(h0, 640, 360).execute(h0.encoder, sceneView, target, 0);
    expect(h.passes.length).toBe(h0.passes.length + 1);
  });

  it('rcpFrame 写的是画布尺寸的倒数', () => {
    const h = makeHarness();
    const manager = makeManager(h, 800, 450);
    manager.fxaa.enabled = true;
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    const ubo = lastWrite(h, 'FxaaPass.UBO');
    expect(ubo[0]).toBeCloseTo(1 / 800, 9);
    expect(ubo[1]).toBeCloseTo(1 / 450, 9);
  });
});

describe('③ 运行时开关与 ④ resize', () => {
  it('来回切：关闭后恢复旧路径；再开时复用同一个中间 RT（纹理数不增长）', () => {
    const h = makeHarness();
    const manager = makeManager(h);
    const target = {} as GPUTextureView;
    manager.fxaa.enabled = true;
    manager.execute(h.encoder, {} as GPUTextureView, target, 0);
    manager.execute(h.encoder, {} as GPUTextureView, target, 0);
    expect(texturesOf(h, 'PostProcess.Fxaa')).toHaveLength(1);
    expect(h.buffers.filter((b) => b.label === 'FxaaPass.UBO')).toHaveLength(1);
    manager.fxaa.enabled = false;
    h.passes.length = 0;
    manager.execute(h.encoder, {} as GPUTextureView, target, 0);
    expect(last(h.passes).view).toBe(target);
    expect(h.passes.some((p) => p.label === 'FxaaPass')).toBe(false);
    manager.fxaa.enabled = true;
    h.passes.length = 0;
    manager.execute(h.encoder, {} as GPUTextureView, target, 0);
    expect(last(h.passes).label).toBe('FxaaPass');
    expect(texturesOf(h, 'PostProcess.Fxaa')).toHaveLength(1);
  });

  it('resize：中间 RT 重建为新尺寸，FxaaPass 的绑定组换到新视图', () => {
    const h = makeHarness();
    const manager = makeManager(h, 640, 360);
    manager.fxaa.enabled = true;
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    const firstRt = texturesOf(h, 'PostProcess.Fxaa')[0];
    expect([firstRt.width, firstRt.height]).toEqual([640, 360]);

    manager.resize(800, 450);
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    const rts = texturesOf(h, 'PostProcess.Fxaa');
    expect(rts).toHaveLength(2);
    const second = last(rts);
    expect([second.width, second.height]).toEqual([800, 450]);
    // ToneMapping 这一帧写的是新视图；FxaaPass 绑定组也换了新视图
    expect(h.passes[h.passes.length - 2].view).toBe(second.view);
    const fxBg = last(h.bindGroups.filter((b) => b.label === 'FxaaPass.BG'));
    expect(new Map(fxBg.entries.map((e) => [e.binding, e.resource])).get(1)).toBe(second.view);
    const ubo = lastWrite(h, 'FxaaPass.UBO');
    expect(ubo[0]).toBeCloseTo(1 / 800, 9);
    expect(ubo[1]).toBeCloseTo(1 / 450, 9);
    // 同尺寸再 resize：早退，不重建
    manager.resize(800, 450);
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    expect(texturesOf(h, 'PostProcess.Fxaa')).toHaveLength(2);
  });
});

describe('⑤ 参数夹取与 ⑥ 配置', () => {
  it('越界 / NaN 在写进 UBO 前被夹到 [0, 1] / 缺省值', () => {
    const h = makeHarness();
    const manager = makeManager(h);
    manager.fxaa.enabled = true;
    manager.fxaa.subpixMix = 5;
    manager.fxaa.contrastThreshold = Number.NaN;
    manager.fxaa.relativeThreshold = -1;
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    const ubo = lastWrite(h, 'FxaaPass.UBO');
    expect(ubo[4]).toBe(1);                                   // subpixMix 夹到上界
    expect(ubo[8]).toBeCloseTo(FXAA_DEFAULTS.contrastThreshold, 7); // NaN → 缺省（f32 舍入）
    expect(ubo[10]).toBe(0);                                  // 负数 → 下界
  });

  it('sanitizeFxaaParams：三字段夹到 [0,1]、NaN 回缺省、enabled 只认布尔 true', () => {
    const fx = sanitizeFxaaParams({ enabled: 1 as unknown as boolean, subpixMix: Number.NaN, contrastThreshold: 2, relativeThreshold: 0.2 });
    expect(fx).toEqual({ enabled: false, subpixMix: FXAA_DEFAULTS.subpixMix, contrastThreshold: 1, relativeThreshold: 0.2 });
    expect(sanitizeFxaaParams({ ...FXAA_DEFAULTS, enabled: true }).enabled).toBe(true);
  });

  it('构造配置合并 fxaa；getConfig 快照含 fxaa 副本（改快照不影响管理器）', () => {
    const cfg = defaultPostProcessConfig();
    expect(cfg.fxaa).toEqual({ ...FXAA_DEFAULTS });
    const h = makeHarness();
    const manager = new PostProcessManager(h.device, 'bgra8unorm', 64, 64, { fxaa: { enabled: true, subpixMix: 0.3, contrastThreshold: 0.1, relativeThreshold: 0.2 } });
    expect(manager.fxaa).toEqual({ enabled: true, subpixMix: 0.3, contrastThreshold: 0.1, relativeThreshold: 0.2 });
    const snap = manager.getConfig();
    expect(snap.fxaa).toEqual(manager.fxaa);
    snap.fxaa!.subpixMix = 0.9;
    expect(manager.fxaa.subpixMix).toBe(0.3);
    // 不写 fxaa 的旧式配置 → 缺省关闭
    const legacy = new PostProcessManager(h.device, 'bgra8unorm', 64, 64, { bloom: { intensity: 2 } } as never);
    expect(legacy.fxaa).toEqual({ ...FXAA_DEFAULTS });
  });

  it('validate：fxaa 数值越界 / NaN 有告警，缺省与合法值无告警', () => {
    expect(validatePostProcessConfig(defaultPostProcessConfig())).toEqual([]);
    const cfg = defaultPostProcessConfig();
    cfg.fxaa!.subpixMix = 2;
    cfg.fxaa!.relativeThreshold = Number.NaN;
    const problems = validatePostProcessConfig(cfg);
    expect(problems.some((p) => p.startsWith('fxaa.subpixMix 非法'))).toBe(true);
    expect(problems.some((p) => p.startsWith('fxaa.relativeThreshold 非法'))).toBe(true);
    expect(problems.some((p) => p.startsWith('fxaa.contrastThreshold'))).toBe(false);
    // fxaa 是可选字段：整份配置不带它也能校验
    const { fxaa: _omitted, ...withoutFxaa } = defaultPostProcessConfig();
    expect(validatePostProcessConfig(withoutFxaa)).toEqual([]);
  });
});

describe('⑦ destroy', () => {
  it('FxaaPass 的 UBO 与中间 RT 被销毁；之后 execute 不编码；重复 destroy 不抛', () => {
    const h = makeHarness();
    const manager = makeManager(h);
    manager.fxaa.enabled = true;
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    const ubo = h.buffers.find((b) => b.label === 'FxaaPass.UBO');
    const rt = texturesOf(h, 'PostProcess.Fxaa')[0];
    expect(ubo && rt).toBeTruthy();
    manager.destroy();
    expect(ubo!.destroyed).toBe(true);
    expect(rt.destroyed).toBe(true);
    h.passes.length = 0;
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    expect(h.passes).toHaveLength(0);
    expect(() => manager.destroy()).not.toThrow();
  });

  it('从未开启 fxaa 时 destroy 不创建任何 FxaaPass 资源（懒创建）', () => {
    const h = makeHarness();
    const manager = makeManager(h);
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    manager.destroy();
    expect(h.buffers.some((b) => b.label === 'FxaaPass.UBO')).toBe(false);
    expect(texturesOf(h, 'PostProcess.Fxaa')).toHaveLength(0);
  });
});

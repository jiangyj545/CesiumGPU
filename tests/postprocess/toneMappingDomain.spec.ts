/**
 * toneMappingDomain.spec.ts – HDR 链地表偏亮的根因与修法（F 清单包 E6，2026-12-06）。
 *
 * 根因（探针 e6-hdr 真机实测，out/before-report.json）：场景 RT 里地表像素是 sRGB **显示色**
 * （影像纹素不解码，LDR 路径专门为它跳过 Reinhard/gamma），而 ToneMappingPass 把它当线性值
 * 再做一次 `pow(1/2.2)`——重复 gamma：关后处理的地表灰 49/137/219 → aces 121/186/220。
 * 本 spec 钉住：
 *   ① 根因数值：CPU 公式 `255·pow(aces(c), 1/2.2)` 复现真机三段灰带（±2/255）；中灰抬 36%、
 *      深灰抬 146%；ACES 曲线本身对线性输入中灰保持（不是曲线的问题）；曝光修不了——三段灰
 *      各自对回原值所需曝光 0.14 / 0.48 / 0.98，没有共同值；
 *   ② 修法语义（CPU 参考 toneMapScalar）：地表旁路 = 显示色直通（**已废弃**，2026-12-18 统一线性
 *      HDR：地表在 HDR 场景 RT 里已是线性值，旁路会把它钳到 [0,1] 压暗——字段 / 旁路分支保留
 *      仅为兼容，缺省关）；非地表像素照常曲线 + gamma；exposure 是曲线前的线性乘子、none 模式同样生效；
 *      线性地表值走正常曲线后回到 LDR 显示色（这才是现在的修法）；
 *   ③ 配置：sanitizeExposure / validate / 缺省 1 / 构造合并 / getConfig 快照；
 *   ④ Manager（记录型桩 device）：UBO 48B 布局（mode@0 dither@16 exposure@32 bypass@36）、
 *      缺省 exposure=1 且 bypass=0、`bypassGlobeSurface` 缺省 false（废弃字段）、越界 / NaN 夹取后
 *      才写 UBO、setGlobeMask 换绑定组第 4 项且置 bypass=1、同身份不重建、摘除回占位；fxaa 路径同样带上两参数；
 *   ⑤ WGSL 文本守卫（node 自检盲区）：掩膜绑定、曝光乘法、旁路分支、判据常数与
 *      GBufferShader / LightingShader 同源、UBO 大小 = struct 字节数、入口点 IO 属性、
 *      dither 锚点仍唯一且只在「做过曲线」时执行。
 */
import { describe, expect, it, vi } from 'vitest';
import { PostProcessManager } from '../../src/postprocessing/PostProcessManager';
import {
  DEFAULT_EXPOSURE,
  EXPOSURE_MAX,
  EXPOSURE_MIN,
  defaultPostProcessConfig,
  sanitizeExposure,
  validatePostProcessConfig,
} from '../../src/postprocessing/PostProcessConfig';
import { acesFilmic, applyGamma, reinhard, toneMapScalar } from '../../src/postprocessing/ToneMapping';
import {
  GLOBE_MASK_HI,
  GLOBE_MASK_LO,
  TONE_PARAMS_OFFSETS,
  TONE_PARAMS_UBO_SIZE,
  TONEMAPPING_SHADER,
} from '../../src/shaders/postprocess/ToneMappingShader';
import { GLOBE_MARKER_THRESHOLD, GLOBE_SURFACE_MARKER } from '../../src/shaders/GBufferShader';

const g = globalThis as unknown as Record<string, unknown>;
g.GPUTextureUsage ??= { RENDER_ATTACHMENT: 0x10, TEXTURE_BINDING: 0x08, COPY_DST: 0x04, COPY_SRC: 0x01 };
g.GPUBufferUsage ??= { UNIFORM: 0x40, COPY_DST: 0x08 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

// ── ① 根因数值 ───────────────────────────────────────────────────────────────

/** 探针实测：关后处理的地表灰带输出（输入 sRGB 46/128/204 × 光照系数）。 */
const LDR_GROUND = [49, 137, 219];
/** 探针实测：开后处理 aces / reinhard 的同一灰带输出。 */
const GPU_ACES = [121, 186, 220.3];
const GPU_REINHARD = [111.6, 158, 179.1];

const tone255 = (mode: 'aces' | 'reinhard', v255: number) =>
  255 * applyGamma(mode === 'aces' ? acesFilmic(v255 / 255) : reinhard(v255 / 255));

/** 让 `pow(curve(e·c), 1/2.2) = c` 成立的曝光（二分；curve 单调所以 e 唯一）。 */
function exposureThatRestores(mode: 'aces' | 'reinhard', c: number): number {
  let lo = 0, hi = 16;
  for (let i = 0; i < 80; i++) {
    const mid = (lo + hi) / 2;
    const out = applyGamma(mode === 'aces' ? acesFilmic(mid * c) : reinhard(mid * c));
    if (out < c) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
}

describe('① 根因：显示色被再编码一次 gamma', () => {
  it('公式 255·pow(aces(c), 1/2.2) 复现真机 aces 三段灰带（±2/255）', () => {
    const pred = LDR_GROUND.map((v) => tone255('aces', v));
    pred.forEach((p, i) => expect(Math.abs(p - GPU_ACES[i])).toBeLessThanOrEqual(2));
  });

  it('公式 255·pow(reinhard(c), 1/2.2) 复现真机 reinhard 三段灰带（±2/255）', () => {
    const pred = LDR_GROUND.map((v) => tone255('reinhard', v));
    pred.forEach((p, i) => expect(Math.abs(p - GPU_REINHARD[i])).toBeLessThanOrEqual(2));
  });

  it('偏亮幅度：中灰 +36%、深灰 +146%、浅灰基本不动（重复 gamma 的签名：越暗抬得越多）', () => {
    const mid = tone255('aces', 137) / 137 - 1;
    const dark = tone255('aces', 49) / 49 - 1;
    const light = tone255('aces', 219) / 219 - 1;
    expect(mid).toBeGreaterThan(0.3);
    expect(mid).toBeLessThan(0.42);
    expect(dark).toBeGreaterThan(1.4);
    expect(light).toBeLessThan(0.05);
  });

  it('不是 ACES 曲线的问题：对线性输入曲线中灰保持，gamma 之后才抬', () => {
    expect(Math.abs(acesFilmic(0.18) - 0.18)).toBeLessThan(0.02);
    // 把显示色 0.5 当线性值 → aces 几乎不动它 → gamma 把它抬到 0.73
    expect(applyGamma(acesFilmic(0.5))).toBeGreaterThan(0.7);
  });

  it('曝光修不了：三段灰各自对回原值所需曝光差异悬殊，没有共同值', () => {
    const e = LDR_GROUND.map((v) => exposureThatRestores('aces', v / 255));
    expect(e[0]).toBeLessThan(0.2);          // 深灰要压到 ≈0.14
    expect(e[1]).toBeGreaterThan(0.4);       // 中灰 ≈0.48
    expect(e[1]).toBeLessThan(0.55);
    expect(e[2]).toBeGreaterThan(0.9);       // 浅灰 ≈0.98
    // 任何单一曝光都至少让一段差 30% 以上（取最接近中灰的 0.48：深灰 49→85、浅灰 219→164）
    const atMid = LDR_GROUND.map((v) => 255 * applyGamma(acesFilmic(e[1] * v / 255)));
    expect(Math.abs(atMid[0] - 49) / 49).toBeGreaterThan(0.3);
    expect(Math.abs(atMid[2] - 219) / 219).toBeGreaterThan(0.2);
  });
});

// ── ② 修法语义（CPU 参考）──────────────────────────────────────────────────

describe('② toneMapScalar：地表旁路（已废弃）= 显示色直通；线性地表走曲线', () => {
  it('displayDomain=true 时三种模式都原样输出（旁路分支保留，兼容旧行为）', () => {
    for (const mode of ['none', 'reinhard', 'aces'] as const) {
      for (const v of [0, 0.19, 0.5, 0.86, 1]) {
        expect(toneMapScalar(mode, v, 1, true)).toBeCloseTo(v, 12);
      }
    }
  });

  it('displayDomain=false：none 直通、reinhard / aces = 曲线 + gamma（与真机公式同）', () => {
    expect(toneMapScalar('none', 0.537)).toBeCloseTo(0.537, 12);
    expect(toneMapScalar('aces', 137 / 255)).toBeCloseTo(tone255('aces', 137) / 255, 12);
    expect(toneMapScalar('reinhard', 137 / 255)).toBeCloseTo(tone255('reinhard', 137) / 255, 12);
  });

  it('旁路钳到 [0, 1]（= LDR 尾段写 bgra8unorm 的钳位）；>1 的 HDR 地表值不溢出', () => {
    expect(toneMapScalar('aces', 1.4, 1, true)).toBe(1);
    expect(toneMapScalar('aces', 2, 3, true)).toBe(1);
  });

  it('现行修法：地表已是线性值 → 不旁路、走正常曲线，LDR 三段灰带回到原显示色（暗 / 中灰 ±3/255）', () => {
    // LightingPass 在 HDR + toneMapping !== 'none' 时输出 pow(display, 2.2)；ACES 对线性中灰保持，
    // gamma 一次即回到显示色——不再有「显示色被再 gamma」的 +36% / +146%。
    const [dark, mid, light] = LDR_GROUND.map((v) => toneMapScalar('aces', (v / 255) ** 2.2) * 255);
    expect(Math.abs(dark - 49)).toBeLessThanOrEqual(3);
    expect(Math.abs(mid - 137)).toBeLessThanOrEqual(3);
    // 浅灰 / 白走 ACES 肩部压缩（设计：白 → 0.88–0.93·c；219 实测 ≈ 0.944·c，略亮于白，同属压缩）
    expect(light / 219).toBeGreaterThan(0.93);
    expect(light / 219).toBeLessThan(0.97);
    // 对照：把同一个线性值当「显示色」旁路直通 → 输出就是线性值本身（明显偏暗）
    const midLinear = (137 / 255) ** 2.2;
    expect(toneMapScalar('aces', midLinear, 1, true) * 255).toBeLessThan(70);
    expect(Math.abs(toneMapScalar('aces', midLinear) * 255 - 137)).toBeLessThanOrEqual(3);
  });

  it('废弃理由：对线性地表值，旁路直通跳过 gamma 提亮 → 暗部 / 中灰偏暗 ≥ 30%，浅灰也偏暗', () => {
    for (const v of [49, 137, 219]) {
      const linear = (v / 255) ** 2.2;
      const bypassed = toneMapScalar('aces', linear, 1, true);
      const curved = toneMapScalar('aces', linear);
      expect(curved).toBeGreaterThan(bypassed);          // 旁路把线性值原样输出 → 暗
      const rel = (curved - bypassed) / curved;
      expect(rel).toBeGreaterThan(v <= 137 ? 0.3 : 0.08);
    }
    // 线性 >1 的高光：旁路钳到 1（丢掉 ACES 肩部），正常曲线保留 >1 到输出钳位
    expect(toneMapScalar('aces', 2, 1, true)).toBe(1);
  });

  it('exposure 是曲线前的线性乘子，三种模式一致；非法值按 sanitizeExposure 回落', () => {
    expect(toneMapScalar('none', 0.5, 0.5)).toBeCloseTo(0.25, 12);
    expect(toneMapScalar('none', 0.5, Number.NaN)).toBeCloseTo(0.5, 12);
    expect(toneMapScalar('none', 0.5, 99)).toBeCloseTo(0.5 * EXPOSURE_MAX, 12);
    expect(toneMapScalar('none', 0.5, -3)).toBe(0);
    expect(toneMapScalar('aces', 0.5, 0.5)).toBeCloseTo(applyGamma(acesFilmic(0.25)), 12);
    expect(toneMapScalar('aces', 0.5, 0.5, true)).toBeCloseTo(0.25, 12);
  });
});

// ── ③ 配置 ────────────────────────────────────────────────────────────────

describe('③ exposure 配置', () => {
  it('缺省 1（现状观感）；合法域 [0, 16]', () => {
    expect(DEFAULT_EXPOSURE).toBe(1);
    expect(EXPOSURE_MIN).toBe(0);
    expect(EXPOSURE_MAX).toBe(16);
    expect(defaultPostProcessConfig().exposure).toBe(1);
    expect(validatePostProcessConfig(defaultPostProcessConfig())).toEqual([]);
  });

  it('sanitizeExposure：非有限 / undefined 回 1，越界夹到端点', () => {
    expect(sanitizeExposure(undefined)).toBe(1);
    expect(sanitizeExposure(Number.NaN)).toBe(1);
    expect(sanitizeExposure(Number.POSITIVE_INFINITY)).toBe(1);
    expect(sanitizeExposure(0)).toBe(0);
    expect(sanitizeExposure(-4)).toBe(0);
    expect(sanitizeExposure(100)).toBe(16);
    expect(sanitizeExposure(0.45)).toBeCloseTo(0.45, 12);
  });

  it('validate：写了 exposure 才查；NaN / 负 / 越界逐项告警，合法值无告警', () => {
    const cfg = defaultPostProcessConfig();
    cfg.exposure = 0.5;
    expect(validatePostProcessConfig(cfg)).toEqual([]);
    cfg.exposure = Number.NaN;
    expect(validatePostProcessConfig(cfg).some((p) => p.startsWith('exposure 非法'))).toBe(true);
    cfg.exposure = -0.1;
    expect(validatePostProcessConfig(cfg).some((p) => p.startsWith('exposure 非法'))).toBe(true);
    cfg.exposure = EXPOSURE_MAX + 1;
    expect(validatePostProcessConfig(cfg).some((p) => p.startsWith('exposure 非法'))).toBe(true);
    cfg.exposure = EXPOSURE_MAX;
    expect(validatePostProcessConfig(cfg)).toEqual([]);
    // 老式整份配置不带 exposure 仍合法
    const { exposure: _omit, ...legacy } = defaultPostProcessConfig();
    expect(validatePostProcessConfig(legacy)).toEqual([]);
  });
});

// ── ④ Manager（记录型桩 device）────────────────────────────────────────────

interface BufRec { label: string; size: number; destroyed: boolean; destroy: ReturnType<typeof vi.fn> }
interface WriteRec { label: string; bytes: ArrayBuffer }
interface BgRec { label: string | undefined; entries: GPUBindGroupEntry[] }
interface Harness {
  device: GPUDevice;
  buffers: BufRec[];
  writes: WriteRec[];
  bindGroups: BgRec[];
  bglEntries: GPUBindGroupLayoutEntry[][];
  encoder: GPUCommandEncoder;
}

function makeHarness(): Harness {
  const h: Harness = {
    device: null as unknown as GPUDevice, buffers: [], writes: [], bindGroups: [], bglEntries: [],
    encoder: null as unknown as GPUCommandEncoder,
  };
  const device = {
    createBuffer: (desc: GPUBufferDescriptor): GPUBuffer => {
      const b: BufRec = { label: desc.label ?? '', size: desc.size, destroyed: false, destroy: vi.fn(() => { b.destroyed = true; }) };
      h.buffers.push(b);
      return b as unknown as GPUBuffer;
    },
    createTexture: (desc: GPUTextureDescriptor): GPUTexture => {
      const view = { __label: `${desc.label}.View` } as unknown as GPUTextureView;
      return { label: desc.label, createView: () => view, destroy: vi.fn() } as unknown as GPUTexture;
    },
    createSampler: (desc: GPUSamplerDescriptor): GPUSampler => ({ label: desc.label }) as unknown as GPUSampler,
    createShaderModule: (): GPUShaderModule => ({ label: 'module' }) as unknown as GPUShaderModule,
    createBindGroupLayout: (desc: GPUBindGroupLayoutDescriptor): GPUBindGroupLayout => {
      h.bglEntries.push(Array.from(desc.entries));
      return { label: desc.label } as unknown as GPUBindGroupLayout;
    },
    createPipelineLayout: (): GPUPipelineLayout => ({}) as unknown as GPUPipelineLayout,
    createRenderPipeline: (): GPURenderPipeline => ({}) as unknown as GPURenderPipeline,
    createBindGroup: (desc: GPUBindGroupDescriptor): GPUBindGroup => {
      const rec: BgRec = { label: desc.label, entries: Array.from(desc.entries) };
      h.bindGroups.push(rec);
      return rec as unknown as GPUBindGroup;
    },
    queue: {
      // 载荷既可能是 ArrayBuffer（ToneMappingPass 直接传暂存），也可能是 TypedArray
      writeBuffer: vi.fn((buffer: BufRec, _offset: number, data: ArrayBufferView | ArrayBuffer) => {
        const src = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array((data as ArrayBufferView).buffer!, (data as ArrayBufferView).byteOffset, (data as ArrayBufferView).byteLength);
        const bytes = new ArrayBuffer(src.byteLength);
        new Uint8Array(bytes).set(src);
        h.writes.push({ label: buffer.label, bytes });
      }),
      writeTexture: vi.fn(),
    },
  };
  h.device = device as unknown as GPUDevice;
  h.encoder = {
    beginRenderPass: () => ({
      setPipeline: () => undefined, setBindGroup: () => undefined, draw: () => undefined, end: () => undefined,
    }),
  } as unknown as GPUCommandEncoder;
  return h;
}

const TONE_UBO = 'PostProcess.ToneMap.UBO';
const TONE_BG = 'PostProcess.ToneMap.BG';

/** 最近一次写进 ToneMapping UBO 的字段（按 TONE_PARAMS_OFFSETS 解析）。 */
function lastToneParams(h: Harness): { mode: number; dither: number; exposure: number; bypass: number; byteLength: number } {
  const writes = h.writes.filter((w) => w.label === TONE_UBO);
  const w = writes[writes.length - 1];
  if (!w) throw new Error('没有写进 ToneMapping UBO 的数据');
  const u32 = new Uint32Array(w.bytes), f32 = new Float32Array(w.bytes);
  return {
    mode: u32[TONE_PARAMS_OFFSETS.mode >> 2],
    dither: f32[TONE_PARAMS_OFFSETS.ditherAmount >> 2],
    exposure: f32[TONE_PARAMS_OFFSETS.exposure >> 2],
    bypass: u32[TONE_PARAMS_OFFSETS.bypassGlobe >> 2],
    byteLength: w.bytes.byteLength,
  };
}

const toneBg = (h: Harness): BgRec[] => h.bindGroups.filter((b) => b.label === TONE_BG);
const binding = (rec: BgRec, n: number) => new Map(rec.entries.map((e) => [e.binding, e.resource])).get(n);

function makeManager(h: Harness): PostProcessManager {
  const manager = new PostProcessManager(h.device, 'bgra8unorm', 64, 64);
  manager.enabled = true;
  manager.bloom.enabled = false;
  manager.lensFlare.enabled = false;
  return manager;
}

describe('④ PostProcessManager：exposure + 地表掩膜', () => {
  it('缺省：UBO 48B、exposure=1、bypass=0；ToneMapping BGL 4 项、绑定组第 4 项是占位纹理视图；globeMask 为 null', () => {
    const h = makeHarness();
    const manager = makeManager(h);
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    const p = lastToneParams(h);
    expect(p.byteLength).toBe(TONE_PARAMS_UBO_SIZE);
    expect(p.exposure).toBe(1);
    expect(p.bypass).toBe(0);
    expect(p.mode).toBe(2); // 缺省 aces
    expect(manager.globeMask).toBeNull();
    // 废弃字段保留、缺省关（统一线性 HDR 后不应再打开）
    expect(manager.bypassGlobeSurface).toBe(false);
    const bg = toneBg(h)[0];
    expect(bg.entries).toHaveLength(4);
    expect(binding(bg, 3)).toBeTruthy();
    // 占位纹理 = 1×1 黑（不随帧增长：复用同一张）
    expect(h.buffers.find((b) => b.label === TONE_UBO)?.size).toBe(TONE_PARAMS_UBO_SIZE);
  });

  it('exposure 越界 / NaN 在写进 UBO 前夹取；mode 映射不变', () => {
    const h = makeHarness();
    const manager = makeManager(h);
    manager.exposure = 0.5;
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    expect(lastToneParams(h).exposure).toBe(0.5);
    manager.exposure = Number.NaN;
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    expect(lastToneParams(h).exposure).toBe(1);
    manager.exposure = 99;
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    expect(lastToneParams(h).exposure).toBe(EXPOSURE_MAX);
    manager.exposure = -3;
    manager.toneMapping = 'reinhard';
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    expect(lastToneParams(h).exposure).toBe(EXPOSURE_MIN);
    expect(lastToneParams(h).mode).toBe(1);
    manager.toneMapping = 'none';
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    expect(lastToneParams(h).mode).toBe(0);
  });

  it('setGlobeMask(view)：绑定组第 4 项换成掩膜视图、bypass=1；同身份不重建；摘除回占位且 bypass=0', () => {
    const h = makeHarness();
    const manager = makeManager(h);
    const sceneView = {} as GPUTextureView; // 同一帧间场景视图身份不变（否则本来就重建）
    manager.execute(h.encoder, sceneView, {} as GPUTextureView, 0);
    const placeholder = binding(toneBg(h)[0], 3);
    expect(toneBg(h)).toHaveLength(1);

    const mask = { __mask: 'gbuffer.normal' } as unknown as GPUTextureView;
    manager.setGlobeMask(mask);
    expect(manager.globeMask).toBe(mask);
    manager.execute(h.encoder, sceneView, {} as GPUTextureView, 0);
    expect(toneBg(h)).toHaveLength(2);              // 身份变了 → 重建一次
    expect(binding(toneBg(h)[1], 3)).toBe(mask);
    expect(lastToneParams(h).bypass).toBe(1);

    manager.setGlobeMask(mask);                     // 同身份
    manager.execute(h.encoder, sceneView, {} as GPUTextureView, 0);
    manager.execute(h.encoder, sceneView, {} as GPUTextureView, 0);
    expect(toneBg(h)).toHaveLength(2);              // 不重建
    expect(lastToneParams(h).bypass).toBe(1);

    manager.setGlobeMask(null);
    expect(manager.globeMask).toBeNull();
    manager.execute(h.encoder, sceneView, {} as GPUTextureView, 0);
    expect(toneBg(h)).toHaveLength(3);
    expect(binding(toneBg(h)[2], 3)).toBe(placeholder);
    expect(lastToneParams(h).bypass).toBe(0);
  });

  it('resize 后掩膜身份不变也不额外重建绑定组（尺寸变化本身重建一次）', () => {
    const h = makeHarness();
    const manager = makeManager(h);
    const sceneView = {} as GPUTextureView;
    const mask = {} as GPUTextureView;
    manager.setGlobeMask(mask);
    manager.execute(h.encoder, sceneView, {} as GPUTextureView, 0);
    expect(toneBg(h)).toHaveLength(1);
    manager.resize(128, 72);
    manager.execute(h.encoder, sceneView, {} as GPUTextureView, 0);
    expect(toneBg(h)).toHaveLength(2); // 尺寸变化 → composite 视图变 → 重建（既有行为）
    expect(binding(toneBg(h)[1], 3)).toBe(mask);
  });

  it('fxaa 路径：ToneMapping 同样带上 exposure / bypass', () => {
    const h = makeHarness();
    const manager = makeManager(h);
    manager.fxaa.enabled = true;
    manager.exposure = 0.25;
    manager.setGlobeMask({} as GPUTextureView);
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    const p = lastToneParams(h);
    expect(p.exposure).toBe(0.25);
    expect(p.bypass).toBe(1);
  });

  it('构造配置合并 exposure；getConfig 快照含它；不带 exposure 的旧配置 → 1；快照改动不影响管理器', () => {
    const h = makeHarness();
    const manager = new PostProcessManager(h.device, 'bgra8unorm', 64, 64, { exposure: 0.45 });
    expect(manager.exposure).toBe(0.45);
    expect(manager.getConfig().exposure).toBe(0.45);
    const snap = manager.getConfig();
    snap.exposure = 9;
    expect(manager.exposure).toBe(0.45);
    const legacy = new PostProcessManager(h.device, 'bgra8unorm', 64, 64, { bloom: { intensity: 2 } } as never);
    expect(legacy.exposure).toBe(1);
    expect(legacy.getConfig().exposure).toBe(1);
    manager.exposure = Number.NaN;
    expect(manager.validate().some((p) => p.startsWith('exposure 非法'))).toBe(true);
  });

  it('destroy 后 globeMask 清空、再 execute 不编码', () => {
    const h = makeHarness();
    const manager = makeManager(h);
    manager.setGlobeMask({} as GPUTextureView);
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    manager.destroy();
    expect(manager.globeMask).toBeNull();
    const writes = h.writes.length;
    manager.execute(h.encoder, {} as GPUTextureView, {} as GPUTextureView, 0);
    expect(h.writes.length).toBe(writes);
  });
});

// ── ⑤ WGSL 文本守卫 ────────────────────────────────────────────────────────

function count(hay: string, needle: string): number {
  return hay.split(needle).length - 1;
}

describe('⑤ ToneMappingShader 文本守卫', () => {
  it('掩膜绑定 / 曝光乘法 / 旁路分支 / 纹素直取', () => {
    expect(TONEMAPPING_SHADER).toContain('@group(0) @binding(3) var globeMask : texture_2d<f32>;');
    expect(TONEMAPPING_SHADER).toContain('let c = scene * params.exposure;');
    expect(count(TONEMAPPING_SHADER, 'if (params.bypassGlobe == 1u) {')).toBe(1);
    expect(TONEMAPPING_SHADER).toContain('textureLoad(globeMask, vec2<i32>(in.pos.xy), 0).w');
    expect(TONEMAPPING_SHADER).toContain('displayDomain = w > 0.25 && w < 0.75;');
  });

  it('旁路判据与 GBufferShader / LightingShader 的地表标记同源', () => {
    expect(GLOBE_MASK_LO).toBeLessThan(GLOBE_SURFACE_MARKER);
    expect(GLOBE_SURFACE_MARKER).toBeLessThan(GLOBE_MASK_HI);
    expect(GLOBE_MASK_HI).toBe(GLOBE_MARKER_THRESHOLD);
    expect(TONEMAPPING_SHADER).toContain(`w > ${GLOBE_MASK_LO} && w < ${GLOBE_MASK_HI}`);
  });

  it('旁路分支直通并钳位，不置 curved；reinhard / aces 才置 curved', () => {
    const bypassBranch = 'mapped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));';
    expect(count(TONEMAPPING_SHADER, bypassBranch)).toBe(1);
    expect(count(TONEMAPPING_SHADER, 'curved = true;')).toBe(2);
    const afterBypass = TONEMAPPING_SHADER.slice(TONEMAPPING_SHADER.indexOf(bypassBranch));
    expect(afterBypass.indexOf('curved = true;')).toBeGreaterThan(afterBypass.indexOf('params.mode == 1u'));
  });

  it('dither 锚点仍唯一（wgslPatch.spec 兼容），且只在 curved 时执行', () => {
    const anchor = 'mapped += vec3<f32>(';
    expect(count(TONEMAPPING_SHADER, anchor)).toBe(1);
    const s = TONEMAPPING_SHADER;
    expect(s.indexOf('if (curved) {')).toBeGreaterThan(-1);
    expect(s.indexOf('if (curved) {')).toBeLessThan(s.indexOf(anchor));
    expect(s.indexOf(anchor)).toBeLessThan(s.lastIndexOf('return vec4<f32>(mapped, 1.0);'));
  });

  it('UBO：TS 偏移表与 WGSL struct 成员顺序一致，大小 = 成员数 × 4', () => {
    const structMatch = /struct ToneMapParams \{([\s\S]*?)\n\}/.exec(TONEMAPPING_SHADER);
    expect(structMatch).not.toBeNull();
    const members = structMatch![1].split('\n')
      .map((l) => l.trim())
      .filter((l) => l.length > 0 && !l.startsWith('//'))
      .map((l) => l.split(':')[0].trim());
    expect(members).toHaveLength(12);
    for (const [name, off] of Object.entries(TONE_PARAMS_OFFSETS)) {
      expect(members.indexOf(name) * 4).toBe(off);
    }
    expect(TONE_PARAMS_UBO_SIZE).toBe(members.length * 4);
  });

  it('入口点 IO 属性未被改动（fs_main 输入 VSOut + @location(0) 输出；vs_main 带 @builtin(vertex_index)）', () => {
    expect(TONEMAPPING_SHADER).toContain('@fragment\nfn fs_main(in: VSOut) -> @location(0) vec4<f32> {');
    expect(TONEMAPPING_SHADER).toContain('@vertex\nfn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {');
    expect(TONEMAPPING_SHADER).toContain('@location(0)       uv  : vec2<f32>');
  });

  it('没有 let 重赋值 / 重复声明（模块级 var<private> 不需要）', () => {
    expect(TONEMAPPING_SHADER).not.toContain('var<private>');
    // fs_main 内被赋值的两个变量都声明为 var
    expect(TONEMAPPING_SHADER).toContain('var displayDomain = false;');
    expect(TONEMAPPING_SHADER).toContain('var mapped = c;');
    expect(TONEMAPPING_SHADER).toContain('var curved = false;');
  });
});

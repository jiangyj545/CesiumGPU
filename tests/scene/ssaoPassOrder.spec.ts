import { describe, expect, it, vi } from 'vitest';
import { Scene } from '../../src/scene/Scene';
import type { IPass } from '../../src/scene/passes/IPass';
import type { SsaoBinding, SsaoSettings } from '../../src/scene/passes/SsaoPass';
import type { Context } from '../../src/renderer/Context';

/**
 * ssaoPassOrder.spec.ts – SSAO 挂点在 Scene.render 的 pass 循环里的编码顺序（不碰 GPU）。
 *
 * 背景（2026-12-08）：pass 循环把 `_executeSsao` 写在 GBufferPass.execute **之前**，而
 * SsaoPass.execute 会立即在同一 encoder 上编码「SSAO AO Pass」「SSAO Denoise Pass」并读
 * G-Buffer 的深度 / 法线——读到的是上一帧的 G-Buffer，却用本帧相机重建位置，相机运动时
 * AO 错位一帧。注释写的是「GBuffer 写完之后」，代码顺序相反。
 *
 * 三件事：
 *   ① `_encodeRenderPasses`（render() 的 pass 循环原样抽出的私有方法）：顺序 =
 *      gbuffer.execute → SSAO → lighting.execute → 其余 pass 原顺序；每个 pass 仍是先
 *      updateCamera 再 execute；encoder / target / time 原样透传；SSAO 每帧恰好一次；
 *      `_gbufferPass` 不在 `_renderPasses` 里 / 为空时不调 SSAO、其余 pass 照常（旧代码
 *      的 `if (pass === this._gbufferPass)` 在循环体内——不在列表里就永远不成立，既有行为）；
 *   ② 真实 `_executeSsao` + 桩 LightingPass / 桩 SsaoPass：关 → setSsaoSource(null) 在
 *      gbuffer 之后、lighting 之前，每帧恰一次（同引用早退，零回归）；开 → SsaoPass.execute
 *      先跑、再把它返回的 binding 喂 LightingPass，同样恰一次、夹在两者之间；
 *   ③ 端到端：真实 Scene.initialize() + render()（记录型桩 device，范式照
 *      tests/scene/backgroundColor.spec.ts）——ssao.enabled 时 encoder 上的 render pass
 *      标签序列是 'GBuffer Pass' → 'SSAO AO Pass' → 'SSAO Denoise Pass' → 'Lighting Pass'；
 *      关闭时没有任何 SSAO pass、GBuffer 后面紧跟 Lighting。
 */

// node 环境无 WebGPU 全局枚举 —— 桩范式照 tests/scene/backgroundColor.spec.ts（③ 用）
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

// ── ① / ② 最小 Scene + 记录型桩 ───────────────────────────────────────────────

/** 一帧里某个桩 pass 收到的调用参数（断言「原样透传」用）。 */
interface ExecuteCall { encoder: GPUCommandEncoder; target: GPUTextureView; time: number }
interface PassCalls { execute: ExecuteCall[]; cameras: unknown[] }

const ENCODER = { tag: 'encoder' } as unknown as GPUCommandEncoder;
const TARGET = { tag: 'target' } as unknown as GPUTextureView;
const CAMERA = { tag: 'camera' };
const TIME = 12.5;

function callsOf(calls: Map<string, PassCalls>, label: string): PassCalls {
  let c = calls.get(label);
  if (!c) {
    c = { execute: [], cameras: [] };
    calls.set(label, c);
  }
  return c;
}

/** 记录型桩 pass：execute / updateCamera 把事件 push 进共享日志，调用参数另存。 */
function stubPass(label: string, log: string[], calls: Map<string, PassCalls>, withUpdateCamera = true): IPass {
  const pass: IPass = {
    label,
    prepare: () => undefined,
    execute: (encoder, target, time) => {
      log.push(label);
      callsOf(calls, label).execute.push({ encoder, target, time });
    },
    destroy: () => undefined,
  };
  if (withUpdateCamera) {
    pass.updateCamera = (camera) => {
      log.push(`${label}:updateCamera`);
      callsOf(calls, label).cameras.push(camera);
    };
  }
  return pass;
}

/** Scene 的私有面：pass 循环与 SSAO 挂点读得到的字段 / 方法。 */
interface SceneInternals {
  camera: unknown;
  ssao: SsaoSettings;
  _renderPasses: IPass[];
  _gbufferPass: unknown;
  _lightingPass: { setSsaoSource(source: unknown): void } | null;
  _ssaoPass: unknown;
  _executeSsao(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void;
  _encodeRenderPasses(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void;
}

/**
 * 最小 Scene：不走构造函数（Object.create 拿到原型上的方法——被测的 `_encodeRenderPasses`
 * 与 ② 里的真 `_executeSsao` 都是原型方法），只填挂点读得到的字段。
 */
function makeScene(fields: Partial<SceneInternals> = {}): Scene {
  const scene = Object.create(Scene.prototype) as Scene;
  Object.assign(scene, {
    camera: CAMERA,
    ssao: { enabled: false },
    _renderPasses: [],
    _gbufferPass: null,
    _lightingPass: null,
    _ssaoPass: null,
  }, fields);
  return scene;
}
const internals = (scene: Scene): SceneInternals => scene as unknown as SceneInternals;

/** 一帧：调用被测的 pass 循环。 */
const renderFrame = (scene: Scene): void => internals(scene)._encodeRenderPasses(ENCODER, TARGET, TIME);

/** 只留「编码」事件（去掉 updateCamera），即 encoder 上的真实 pass 顺序。 */
const encodedOrder = (log: string[]): string[] => log.filter((e) => !e.endsWith(':updateCamera'));

// ── ① _encodeRenderPasses：顺序 / 恰一次 / 透传 / 不在列表 ────────────────────

describe('① _encodeRenderPasses：SSAO 严格在 gbuffer.execute 之后、lighting.execute 之前', () => {
  it('顺序：gbuffer → SSAO → lighting → 其余 pass 原顺序；每个 pass 仍先 updateCamera 再 execute', () => {
    const log: string[] = [];
    const calls = new Map<string, PassCalls>();
    const gbuffer = stubPass('gbuffer', log, calls);
    const lighting = stubPass('lighting', log, calls);
    const overlay = stubPass('overlay', log, calls);
    const ssaoCalls: ExecuteCall[] = [];
    const scene = makeScene({
      _renderPasses: [gbuffer, lighting, overlay],
      _gbufferPass: gbuffer,
      _executeSsao: (encoder, target, time) => {
        log.push('SSAO');
        ssaoCalls.push({ encoder, target, time });
      },
    });

    renderFrame(scene);

    // 编码顺序（去掉 updateCamera 事件）
    expect(encodedOrder(log)).toEqual(['gbuffer', 'SSAO', 'lighting', 'overlay']);
    expect(log).toEqual([
      'gbuffer:updateCamera', 'gbuffer', 'SSAO',
      'lighting:updateCamera', 'lighting',
      'overlay:updateCamera', 'overlay',
    ]);
    const iG = encodedOrder(log).indexOf('gbuffer');
    const iS = encodedOrder(log).indexOf('SSAO');
    const iL = encodedOrder(log).indexOf('lighting');
    expect(iS).toBeGreaterThan(iG);
    expect(iS).toBeLessThan(iL);

    // 原样透传：三个 pass 与 SSAO 挂点拿到的是同一组 encoder / target / time
    for (const label of ['gbuffer', 'lighting', 'overlay']) {
      expect(callsOf(calls, label).execute, label).toEqual([{ encoder: ENCODER, target: TARGET, time: TIME }]);
      expect(callsOf(calls, label).cameras, label).toEqual([CAMERA]);
    }
    expect(ssaoCalls).toEqual([{ encoder: ENCODER, target: TARGET, time: TIME }]);
  });

  it('每帧恰好调用一次 _executeSsao（不多不少）：连渲染两帧 → SSAO 2 次，其余 pass 各 2 次', () => {
    const log: string[] = [];
    const calls = new Map<string, PassCalls>();
    const gbuffer = stubPass('gbuffer', log, calls);
    const lighting = stubPass('lighting', log, calls);
    const scene = makeScene({
      _renderPasses: [gbuffer, lighting],
      _gbufferPass: gbuffer,
      _executeSsao: () => { log.push('SSAO'); },
    });
    renderFrame(scene);
    expect(encodedOrder(log)).toEqual(['gbuffer', 'SSAO', 'lighting']);
    renderFrame(scene);
    expect(encodedOrder(log)).toEqual(['gbuffer', 'SSAO', 'lighting', 'gbuffer', 'SSAO', 'lighting']);
    expect(log.filter((e) => e === 'SSAO')).toHaveLength(2);
    expect(log.filter((e) => e === 'gbuffer')).toHaveLength(2);
    expect(log.filter((e) => e === 'lighting')).toHaveLength(2);
  });

  it('不实现 updateCamera 的 pass 照常执行，顺序不变（可选协议）', () => {
    const log: string[] = [];
    const calls = new Map<string, PassCalls>();
    const gbuffer = stubPass('gbuffer', log, calls, false);
    const lighting = stubPass('lighting', log, calls);
    const scene = makeScene({
      _renderPasses: [gbuffer, lighting],
      _gbufferPass: gbuffer,
      _executeSsao: () => { log.push('SSAO'); },
    });
    renderFrame(scene);
    expect(log).toEqual(['gbuffer', 'SSAO', 'lighting:updateCamera', 'lighting']);
  });

  it('_gbufferPass 不在 _renderPasses 里：不调 SSAO，其余 pass 照常（旧代码的循环内判断同样不成立）', () => {
    const log: string[] = [];
    const calls = new Map<string, PassCalls>();
    const gbuffer = stubPass('gbuffer', log, calls);
    const lighting = stubPass('lighting', log, calls);
    const overlay = stubPass('overlay', log, calls);
    const ssao = vi.fn(() => { log.push('SSAO'); });
    const scene = makeScene({
      _renderPasses: [lighting, overlay], // gbuffer 没进列表
      _gbufferPass: gbuffer,
      _executeSsao: ssao,
    });
    renderFrame(scene);
    expect(encodedOrder(log)).toEqual(['lighting', 'overlay']);
    expect(ssao).not.toHaveBeenCalled();
  });

  it('_gbufferPass 为空：不调 SSAO；_renderPasses 为空：什么都不做', () => {
    const log: string[] = [];
    const calls = new Map<string, PassCalls>();
    const ssao = vi.fn(() => { log.push('SSAO'); });
    const lighting = stubPass('lighting', log, calls);

    const noGbuffer = makeScene({ _renderPasses: [lighting], _gbufferPass: null, _executeSsao: ssao });
    renderFrame(noGbuffer);
    expect(encodedOrder(log)).toEqual(['lighting']);
    expect(ssao).not.toHaveBeenCalled();

    const empty = makeScene({ _renderPasses: [], _gbufferPass: null, _executeSsao: ssao });
    renderFrame(empty);
    expect(encodedOrder(log)).toEqual(['lighting']);
    expect(ssao).not.toHaveBeenCalled();
  });
});

// ── ② 真实 _executeSsao：与 LightingPass / SsaoPass 的交接顺序 ─────────────────

describe('② 真实 _executeSsao：SSAO 先执行、AO 绑定再喂 LightingPass，且都夹在 gbuffer 与 lighting 之间', () => {
  it('ssao.enabled = false：gbuffer 之后、lighting 之前喂 setSsaoSource(null)，每帧恰一次', () => {
    const log: string[] = [];
    const calls = new Map<string, PassCalls>();
    const gbuffer = stubPass('gbuffer', log, calls);
    const lighting = stubPass('lighting', log, calls);
    const sources: unknown[] = [];
    const scene = makeScene({
      _renderPasses: [gbuffer, lighting],
      _gbufferPass: gbuffer,
      ssao: { enabled: false },
      _lightingPass: {
        setSsaoSource: (source) => { log.push('setSsaoSource'); sources.push(source); },
      },
    });
    // 不覆盖 _executeSsao：用原型上的真实实现
    renderFrame(scene);
    renderFrame(scene);
    expect(log).toEqual([
      'gbuffer:updateCamera', 'gbuffer', 'setSsaoSource', 'lighting:updateCamera', 'lighting',
      'gbuffer:updateCamera', 'gbuffer', 'setSsaoSource', 'lighting:updateCamera', 'lighting',
    ]);
    expect(sources).toEqual([null, null]);
  });

  it('ssao.enabled = true：SsaoPass.execute（拿到同一 encoder / target / time）→ setSsaoSource(binding) → lighting，每帧恰一次', () => {
    const log: string[] = [];
    const calls = new Map<string, PassCalls>();
    const gbuffer = stubPass('gbuffer', log, calls);
    const lighting = stubPass('lighting', log, calls);
    const binding = { view: { tag: 'aoView' }, sampler: { tag: 'aoSampler' } } as unknown as SsaoBinding;
    const ssaoExec: ExecuteCall[] = [];
    const ssaoPass = {
      setOptions: vi.fn(),
      updateCamera: vi.fn(),
      execute: (encoder: GPUCommandEncoder, target: GPUTextureView, time: number) => {
        log.push('SsaoPass.execute');
        ssaoExec.push({ encoder, target, time });
      },
      binding,
    };
    const sources: unknown[] = [];
    const ssao: SsaoSettings = { enabled: true, radius: 7 };
    const scene = makeScene({
      _renderPasses: [gbuffer, lighting],
      _gbufferPass: gbuffer,
      ssao,
      _ssaoPass: ssaoPass,
      _lightingPass: {
        setSsaoSource: (source) => { log.push('setSsaoSource'); sources.push(source); },
      },
    });

    renderFrame(scene);
    expect(log).toEqual([
      'gbuffer:updateCamera', 'gbuffer', 'SsaoPass.execute', 'setSsaoSource', 'lighting:updateCamera', 'lighting',
    ]);
    expect(ssaoExec).toEqual([{ encoder: ENCODER, target: TARGET, time: TIME }]);
    expect(ssaoPass.setOptions).toHaveBeenCalledTimes(1);
    expect(ssaoPass.setOptions).toHaveBeenCalledWith(ssao);
    expect(ssaoPass.updateCamera).toHaveBeenCalledTimes(1);
    expect(ssaoPass.updateCamera).toHaveBeenCalledWith(CAMERA);
    expect(sources).toEqual([binding]);

    renderFrame(scene);
    expect(log.filter((e) => e === 'SsaoPass.execute')).toHaveLength(2);
    expect(log.filter((e) => e === 'setSsaoSource')).toHaveLength(2);
    // 仍是 gbuffer → SsaoPass.execute → setSsaoSource → lighting
    expect(log.slice(6)).toEqual([
      'gbuffer:updateCamera', 'gbuffer', 'SsaoPass.execute', 'setSsaoSource', 'lighting:updateCamera', 'lighting',
    ]);
  });
});

// ── ③ 端到端：真实 Scene.initialize() + render() ───────────────────────────────

interface SceneHarness {
  scene: Scene;
  /** encoder 上 beginRenderPass 的 label，按编码顺序。 */
  labels: string[];
}

/**
 * 可完整跑通 Scene.initialize() + render() 的记录型桩
 * （tests/scene/backgroundColor.spec.ts 的 makeSceneHarness 同款，只留 pass 标签记录）。
 */
function makeSceneHarness(): SceneHarness {
  const labels: string[] = [];
  const passStub = {
    setPipeline: vi.fn(), setComputePipeline: vi.fn(), setBindGroup: vi.fn(), setVertexBuffer: vi.fn(),
    setIndexBuffer: vi.fn(), draw: vi.fn(), drawIndexed: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn(),
  };
  const device = {
    createBuffer: (d: GPUBufferDescriptor): GPUBuffer =>
      ({ label: d.label, destroy: vi.fn() }) as unknown as GPUBuffer,
    createTexture: (d: GPUTextureDescriptor): GPUTexture => {
      const view = {} as GPUTextureView;
      return { label: d.label, destroy: vi.fn(), createView: () => view } as unknown as GPUTexture;
    },
    createShaderModule: vi.fn(() => ({})),
    createBindGroupLayout: vi.fn(() => ({})),
    createPipelineLayout: vi.fn(() => ({})),
    createBindGroup: vi.fn(() => ({})),
    createRenderPipeline: vi.fn(() => ({ getBindGroupLayout: () => ({}) })),
    createComputePipeline: vi.fn(() => ({ getBindGroupLayout: () => ({}) })),
    createSampler: vi.fn(() => ({})),
    createCommandEncoder: () => ({
      beginRenderPass: (desc: GPURenderPassDescriptor) => { labels.push(desc.label ?? ''); return passStub; },
      beginComputePass: () => passStub,
      copyTextureToTexture: vi.fn(),
      finish: () => ({}),
    }),
    queue: {
      writeBuffer: vi.fn(),
      writeTexture: vi.fn(),
      submit: vi.fn(),
      copyExternalImageToTexture: vi.fn(),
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
    writeBuffer: () => undefined,
    getCurrentTextureView: () => ({}),
    submit: () => undefined,
    resize: () => undefined,
  } as unknown as Context;
  return { scene: new Scene(context), labels };
}

const SSAO_LABELS = ['SSAO AO Pass', 'SSAO Denoise Pass'];

describe('③ 端到端：真实 Scene.render() 编码的 render pass 标签顺序', () => {
  it('ssao.enabled = true：GBuffer Pass → SSAO AO Pass → SSAO Denoise Pass → Lighting Pass（连渲染两帧都如此）', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    h.scene.ssao.enabled = true;

    h.scene.render();
    const iG = h.labels.indexOf('GBuffer Pass');
    const iL = h.labels.indexOf('Lighting Pass');
    expect(iG).toBeGreaterThanOrEqual(0);
    expect(iL).toBeGreaterThan(iG);
    // 从 GBuffer 到 Lighting 的那一段恰好是这四个——SSAO 两个 pass 夹在中间、各一次
    expect(h.labels.slice(iG, iL + 1)).toEqual(['GBuffer Pass', ...SSAO_LABELS, 'Lighting Pass']);
    expect(h.labels.filter((l) => l.startsWith('SSAO'))).toEqual(SSAO_LABELS);

    const firstFrame = h.labels.length;
    h.scene.render();
    expect(h.labels.slice(firstFrame).filter((l) => l.startsWith('SSAO'))).toEqual(SSAO_LABELS);
    const jG = h.labels.indexOf('GBuffer Pass', firstFrame);
    const jL = h.labels.indexOf('Lighting Pass', firstFrame);
    expect(h.labels.slice(jG, jL + 1)).toEqual(['GBuffer Pass', ...SSAO_LABELS, 'Lighting Pass']);
  });

  it('ssao.enabled = false（缺省）：没有任何 SSAO pass，GBuffer Pass 后面紧跟 Lighting Pass（零回归）', async () => {
    const h = makeSceneHarness();
    await h.scene.initialize();
    expect(h.scene.ssao.enabled).toBe(false);
    h.scene.render();
    h.scene.render();
    expect(h.labels.some((l) => l.startsWith('SSAO'))).toBe(false);
    const first = h.labels.indexOf('GBuffer Pass');
    const second = h.labels.indexOf('GBuffer Pass', first + 1);
    expect(second).toBeGreaterThan(first);
    expect(h.labels[first + 1]).toBe('Lighting Pass');
    expect(h.labels[second + 1]).toBe('Lighting Pass');
    expect(h.labels.filter((l) => l === 'GBuffer Pass')).toHaveLength(2);
    expect(h.labels.filter((l) => l === 'Lighting Pass')).toHaveLength(2);
  });
});

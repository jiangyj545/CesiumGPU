import { beforeAll, describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { TAAPass } from '../../src/scene/passes/TAAPass';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { Context } from '../../src/renderer/Context';
import { Scene } from '../../src/scene/Scene';
import type { Effect } from '../../src/effect/EffectManager';
import { taaJitter } from '../../src/scene/taaMath';

/**
 * T3 TAA pass 顺序 / 状态（设计稿 `.omc/plans/tier3/wave2-taa.md` §7 T3）。
 *
 * **本文件本批只含 TAAPass 侧的 T3-4（历史 ping-pong）与 T3-5（reset 信号）**。
 * 约定：后续「Scene 接线」批次会往本文件**追加** T3-1 / 2 / 3 / 6 / 8 的端到端
 * describe（桩 Scene 驱动 pass 标签序列，手法照 `ssaoPassOrder.spec.ts`）；追加时
 * 不改动已有 describe，也不改本段桩工具的对外形状。
 */

beforeAll(() => {
  const g = globalThis as unknown as Record<string, unknown>;
  g.GPUBufferUsage ??= {
    MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32,
    UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512,
  };
  g.GPUTextureUsage ??= {
    COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16,
  };
  g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
});

interface FakeTexture {
  label: string | undefined;
  format: GPUTextureFormat | undefined;
  width: number;
  height: number;
  view: GPUTextureView;
}

interface BindEntry { binding: number; resource: unknown }

interface PassRecord {
  label: string;
  attachments: GPUTextureView[];
  bindGroups: BindEntry[][];
}

interface TaaHarness {
  context: Context;
  gb: GBufferPass;
  encoder: GPUCommandEncoder;
  swapView: GPUTextureView;
  textures: FakeTexture[];
  passes: PassRecord[];
  writes: { label: string | undefined; f32: Float32Array }[];
  /** 最近一次 texture 新建（beginFrame 后查尺寸 / 格式）。 */
  textureByLabel(label: string): FakeTexture | undefined;
}

/** 记录型桩：texture 视图身份可比较、render pass 附件与绑定组条目可回读。 */
function makeTaaHarness(): TaaHarness {
  const textures: FakeTexture[] = [];
  const passes: PassRecord[] = [];
  const writes: { label: string | undefined; f32: Float32Array }[] = [];
  const swapView = {} as GPUTextureView;
  const depthView = {} as GPUTextureView;
  const worldPosView = {} as GPUTextureView;

  const device = {
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
    createSampler: () => ({}),
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label, destroy: () => undefined }),
    createTexture: (d: GPUTextureDescriptor): GPUTexture => {
      const size = d.size as GPUExtent3DDict;
      const tex: FakeTexture = {
        label: d.label,
        format: d.format,
        width: size.width,
        height: size.height ?? 1,
        view: {} as GPUTextureView,
      };
      textures.push(tex);
      return {
        label: d.label,
        createView: () => tex.view,
        destroy: () => undefined,
      } as unknown as GPUTexture;
    },
    createBindGroup: (d: GPUBindGroupDescriptor) => ({
      entries: d.entries.map((e) => ({ binding: e.binding, resource: e.resource })),
    }),
    queue: {
      writeBuffer: (buffer: { label?: string }, _o: number, data: ArrayBufferView) => {
        const bytes = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
        writes.push({ label: buffer.label, f32: new Float32Array(bytes) });
      },
      writeTexture: () => undefined,
    },
  } as unknown as GPUDevice;

  const encoder = {
    beginRenderPass: (desc: GPURenderPassDescriptor): GPURenderPassEncoder => {
      const rec: PassRecord = {
        label: desc.label ?? '',
        attachments: Array.from(
          desc.colorAttachments,
          (a) => (a as GPURenderPassColorAttachment).view as GPUTextureView,
        ),
        bindGroups: [],
      };
      passes.push(rec);
      return {
        setPipeline: () => undefined,
        setBindGroup: (_index: number, group: GPUBindGroup) => {
          rec.bindGroups.push((group as unknown as { entries: BindEntry[] }).entries);
        },
        draw: () => undefined,
        end: () => undefined,
      } as unknown as GPURenderPassEncoder;
    },
  } as unknown as GPUCommandEncoder;

  const context = {
    device,
    preferredFormat: 'bgra8unorm',
    writeBuffer: (buffer: { label?: string }, _o: number, data: ArrayBufferView) => {
      const bytes = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
      writes.push({ label: buffer.label, f32: new Float32Array(bytes) });
    },
    getCurrentTextureView: () => swapView,
  } as unknown as Context;

  const gb = { textures: { depthView, worldPosView } } as unknown as GBufferPass;
  return {
    context, gb, encoder, swapView, textures, passes, writes,
    textureByLabel: (label: string) => textures.filter((t) => t.label === label).pop(),
  };
}

describe('T3-4 历史 ping-pong（pass 侧）', () => {
  it('第 k 帧写 [k&1]、读 [(k+1)&1]；每帧读写不同张；第 k+1 帧读的 = 第 k 帧写的', () => {
    const h = makeTaaHarness();
    const pass = new TAAPass(h.context, h.gb);
    const params = new Float32Array(64);
    const reads: GPUTextureView[] = [];
    const writesV: GPUTextureView[] = [];

    for (let k = 0; k < 4; k++) {
      pass.beginFrame(64, 48, false);
      pass.execute(h.encoder, params);
      const rec = h.passes[h.passes.length - 1];
      expect(rec.label).toBe('TAA Resolve');
      // LDR：附件 0 = 交换链视图、附件 1 = 本帧历史
      expect(rec.attachments[0]).toBe(h.swapView);
      const writeView = rec.attachments[1];
      const readView = rec.bindGroups[0].find((e) => e.binding === 2)!.resource as GPUTextureView;
      expect(readView).not.toBe(writeView);
      reads.push(readView);
      writesV.push(writeView);
      pass.endFrame();
    }

    const hist0 = h.textureByLabel('TAA.History0')!.view;
    const hist1 = h.textureByLabel('TAA.History1')!.view;
    expect(writesV[0]).toBe(hist0);
    expect(writesV[1]).toBe(hist1);
    expect(writesV[2]).toBe(hist0);
    expect(writesV[3]).toBe(hist1);
    expect(reads[0]).toBe(hist1);
    expect(reads[1]).toBe(hist0);
    for (let k = 1; k < 4; k++) expect(reads[k]).toBe(writesV[k - 1]);
    // 历史必须是 rgba16float（8 位历史会累积舍入偏置，设计稿 §5.2）
    expect(h.textureByLabel('TAA.History0')!.format).toBe('rgba16float');
    expect(h.textureByLabel('TAA.History1')!.format).toBe('rgba16float');
  });
});

describe('T3-5 reset 信号（pass 侧）', () => {
  it('首帧 true → 第 2 帧 false；resize 后下一帧 true；postProcess 翻转 true', () => {
    const h = makeTaaHarness();
    const pass = new TAAPass(h.context, h.gb);
    const params = new Float32Array(64);
    const hdrView = {} as GPUTextureView;

    pass.beginFrame(64, 48, false);
    expect(pass.resetPending).toBe(true); // 首帧（RT 新建）
    expect(h.textureByLabel('TAA.SceneColor')).toMatchObject({
      format: 'bgra8unorm', width: 64, height: 48,
    });
    pass.execute(h.encoder, params);
    pass.endFrame();

    pass.beginFrame(64, 48, false);
    expect(pass.resetPending).toBe(false);
    pass.execute(h.encoder, params);
    pass.endFrame();

    pass.resize(96, 64);
    pass.beginFrame(96, 64, false);
    expect(pass.resetPending).toBe(true); // RT 尺寸变化
    expect(h.textureByLabel('TAA.SceneColor')).toMatchObject({ width: 96, height: 64 });
    expect(h.textureByLabel('TAA.History0')).toMatchObject({ width: 96, height: 64 });
    pass.execute(h.encoder, params);
    pass.endFrame();

    pass.beginFrame(96, 64, false);
    expect(pass.resetPending).toBe(false);

    pass.beginFrame(96, 64, true); // postProcess 关 → 开：模式翻转
    expect(pass.resetPending).toBe(true);
    expect(h.textureByLabel('TAA.Resolve')).toMatchObject({
      format: 'rgba16float', width: 96, height: 64,
    });
    pass.execute(h.encoder, params, hdrView);
    pass.endFrame();

    pass.beginFrame(96, 64, true);
    expect(pass.resetPending).toBe(false);
    pass.beginFrame(96, 64, false); // 开 → 关：再次翻转
    expect(pass.resetPending).toBe(true);
  });
});

// ══ T3-1 / T3-2 / T3-3 / T3-6 / T3-7 / T3-8：Scene 接线（真实 initialize + render）══
// 记录型桩 device（范式照 ssaoPassOrder.spec.ts ③ / backgroundColor.spec.ts）。

const gg = globalThis as unknown as Record<string, unknown>;
gg.GPUColorWrite ??= { RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8 };
gg.GPUTextureUsage ??= {
  COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08,
  RENDER_ATTACHMENT: 0x10,
};
gg.GPUBufferUsage ??= {
  MAP_READ: 0x01, MAP_WRITE: 0x02, COPY_SRC: 0x04, COPY_DST: 0x08, INDEX: 0x10,
  VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100, QUERY_RESOLVE: 0x200,
};
gg.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

interface SceneTextureRec {
  label: string | undefined;
  format: GPUTextureFormat | undefined;
  width: number;
  height: number;
  usage: number | undefined;
  view: GPUTextureView;
}
interface ScenePassRec {
  label: string;
  views: GPUTextureView[];
  bindings: { binding: number; resource: unknown }[];
}
interface SceneHarness {
  scene: Scene;
  swapView: GPUTextureView;
  labels: string[];
  passes: ScenePassRec[];
  textures: SceneTextureRec[];
  writes: { label: string | undefined; f32: Float32Array }[];
  copies: { src: string | undefined; dst: string | undefined; at: number }[];
  overlayTargets: GPUTextureView[];
  effectTargets: { name: string; target: GPUTextureView }[];
  textureByLabel(label: string): SceneTextureRec | undefined;
}

/**
 * 可完整跑通 Scene.initialize() + render() 的记录型桩：render pass 标签 / 附件视图 /
 * 绑定组条目、纹理（label/format/尺寸）、writeBuffer（label + f32 载荷）与
 * copyTextureToTexture（源 / 目标 label）全部留痕。
 */
function makeTaaScene(): SceneHarness {
  const st: SceneHarness = {
    scene: null as unknown as Scene,
    swapView: {} as GPUTextureView,
    labels: [],
    passes: [],
    textures: [],
    writes: [],
    copies: [],
    overlayTargets: [],
    effectTargets: [],
    textureByLabel(label: string) { return this.textures.filter((t) => t.label === label).pop(); },
  };
  const texLabel = new Map<unknown, string | undefined>();
  const passStub = {
    setPipeline() {}, setComputePipeline() {}, setVertexBuffer() {}, setIndexBuffer() {},
    setBindGroup(_i: number, group: GPUBindGroup) {
      const entries = (group as unknown as { entries?: { binding: number; resource: unknown }[] }).entries;
      const rec = st.passes[st.passes.length - 1];
      if (entries && rec) rec.bindings.push(...entries);
    },
    draw() {}, drawIndexed() {}, dispatchWorkgroups() {}, end() {},
  };
  const encoder = () => ({
    beginRenderPass: (desc: GPURenderPassDescriptor) => {
      st.labels.push(desc.label ?? '');
      st.passes.push({
        label: desc.label ?? '',
        views: Array.from(desc.colorAttachments, (a) => (a as GPURenderPassColorAttachment).view as GPUTextureView),
        bindings: [],
      });
      return passStub;
    },
    beginComputePass: () => passStub,
    copyTextureToTexture: (src: GPUTexelCopyTextureInfo, dst: GPUTexelCopyTextureInfo) => {
      st.copies.push({
        src: texLabel.get(src.texture), dst: texLabel.get(dst.texture), at: st.passes.length,
      });
    },
    copyTextureToBuffer() {},
    finish: () => ({}),
  });
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label, destroy() {} }),
    createTexture: (d: GPUTextureDescriptor): GPUTexture => {
      const size = d.size as GPUExtent3DDict;
      const rec: SceneTextureRec = {
        label: d.label, format: d.format, width: size.width,
        height: size.height ?? 1, usage: d.usage, view: {} as GPUTextureView,
      };
      st.textures.push(rec);
      const tex = { label: d.label, destroy() {}, createView: () => rec.view };
      texLabel.set(tex, d.label);
      return tex as unknown as GPUTexture;
    },
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: (d: GPUBindGroupDescriptor) => ({
      entries: d.entries.map((e) => ({ binding: e.binding, resource: e.resource })),
    }),
    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createSampler: () => ({}),
    createCommandEncoder: () => encoder(),
    queue: {
      // 载荷有两种：typed array（显式 byteOffset/byteLength 切片）与裸 ArrayBuffer（如
      // ToneMappingPass 的 _paramsBuf）。桩要同时支持，否则走过 ToneMapping 的用例会炸。
      writeBuffer: (buffer: { label?: string }, _o: number, data: ArrayBufferView | ArrayBuffer) => {
        const bytes = data instanceof ArrayBuffer
          ? data.slice(0)
          : data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
        st.writes.push({ label: buffer.label, f32: new Float32Array(bytes) });
      },
      writeTexture() {}, submit() {}, copyExternalImageToTexture() {},
    },
    addEventListener() {}, removeEventListener() {},
  };
  const canvas = { width: 320, height: 240, clientWidth: 320, clientHeight: 240 };
  const context = {
    device, canvas, preferredFormat: 'bgra8unorm', initialized: true, deviceLost: false,
    get drawingBufferWidth() { return canvas.width; },
    get drawingBufferHeight() { return canvas.height; },
    createSampler: () => ({}),
    createShaderModule: () => ({}),
    writeBuffer(buffer: { label?: string }, _o: number, data: ArrayBufferView) {
      const bytes = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
      st.writes.push({ label: buffer.label, f32: new Float32Array(bytes) });
    },
    getCurrentTextureView: () => st.swapView,
    submit() {},
    resize() {},
  } as unknown as Context;
  st.scene = new Scene(context);
  return st;
}

/** 帧的标签切片（render() 前后差集）。 */
function renderFrame(h: SceneHarness, temporal = true): string[] {
  const start = h.labels.length;
  h.scene.render(temporal ? undefined : { temporal: false });
  return h.labels.slice(start);
}

/** 用轻量桩替掉 Overlay / 特效，记录它们拿到的目标视图与执行顺序。 */
function stubOverlayAndEffects(h: SceneHarness): void {
  const overlay = (h.scene as unknown as { _overlayPass: { execute: unknown } })._overlayPass;
  overlay.execute = (_enc: unknown, view: GPUTextureView) => {
    h.labels.push('Overlay Pass');
    h.overlayTargets.push(view);
  };
  const addEffect = (name: string, layer: 'scene' | 'post'): void => {
    const effect: Effect = {
      label: name,
      show: true,
      taaLayer: layer,
      prepare() {},
      updateCamera() {},
      execute(_enc: GPUCommandEncoder, target: GPUTextureView) {
        h.labels.push(name);
        h.effectTargets.push({ name, target });
      },
      destroy() {},
    };
    h.scene.effects.add(effect);
  };
  addEffect('fx-scene', 'scene');
  addEffect('fx-post', 'post');
}

describe('T3-1 TAA 关：标签序列与引入前相同，没有任何 TAA 纹理 / pass（零回归）', () => {
  it('GBuffer → Lighting → Overlay → 特效（add 顺序）；无 TAA.* 资源', async () => {
    const h = makeTaaScene();
    await h.scene.initialize();
    stubOverlayAndEffects(h);
    expect(h.scene.taa.enabled).toBe(false);
    const frame = renderFrame(h);
    expect(frame).toEqual(['GBuffer Pass', 'Lighting Pass', 'Overlay Pass', 'fx-scene', 'fx-post']);
    expect(h.textures.some((t) => (t.label ?? '').startsWith('TAA.'))).toBe(false);
    expect(h.overlayTargets[0]).toBe(h.swapView);
  });
});

describe('T3-2 TAA 开 + postProcess 关（LDR）：scene RT → TAA Resolve → Overlay / post', () => {
  it('顺序 / 目标 / 纹理格式；Overlay 与 post 层写交换链视图', async () => {
    const h = makeTaaScene();
    await h.scene.initialize();
    stubOverlayAndEffects(h);
    h.scene.taa.enabled = true;
    const frame = renderFrame(h);
    expect(frame).toEqual([
      'GBuffer Pass', 'Lighting Pass', 'fx-scene', 'TAA Resolve', 'Overlay Pass', 'fx-post',
    ]);
    const taa = h.passes.find((p) => p.label === 'TAA Resolve')!;
    expect(taa.views[0]).toBe(h.swapView);
    const sceneRT = h.textureByLabel('TAA.SceneColor')!;
    expect(sceneRT.format).toBe('bgra8unorm');
    expect(sceneRT.width).toBe(320);
    expect(taa.bindings.find((b) => b.binding === 1)!.resource).toBe(sceneRT.view);
    const hist0 = h.textureByLabel('TAA.History0')!;
    const hist1 = h.textureByLabel('TAA.History1')!;
    expect([hist0.view, hist1.view]).toContain(taa.views[1]);
    expect(hist0.format).toBe('rgba16float');
    expect(hist1.format).toBe('rgba16float');
    expect(h.textureByLabel('TAA.Resolve')).toBeUndefined(); // LDR 不存在
    const sceneEffect = h.effectTargets.find((e) => e.name === 'fx-scene')!;
    expect(sceneEffect.target).toBe(sceneRT.view);
    expect(h.overlayTargets[0]).toBe(h.swapView);
    expect(h.effectTargets.find((e) => e.name === 'fx-post')!.target).toBe(h.swapView);
  });
});

describe('T3-3 TAA 开 + postProcess 开（HDR）：_sceneColorRT → resolveRT → Overlay / 后处理', () => {
  it('resolve 附件 / scene 层输入 / 场景色拷贝在 TAA 之前', async () => {
    const h = makeTaaScene();
    await h.scene.initialize();
    stubOverlayAndEffects(h);
    h.scene.taa.enabled = true;
    h.scene.postProcess.enabled = true;
    const frame = renderFrame(h);
    expect(frame).toContain('TAA Resolve');
    expect(frame.indexOf('TAA Resolve')).toBeGreaterThan(frame.indexOf('fx-scene'));
    expect(frame.indexOf('TAA Resolve')).toBeLessThan(frame.indexOf('Overlay Pass'));
    expect(frame.indexOf('Overlay Pass')).toBeLessThan(frame.indexOf('fx-post'));

    const resolve = h.textureByLabel('TAA.Resolve')!;
    expect(resolve.format).toBe('rgba16float');
    const taa = h.passes.find((p) => p.label === 'TAA Resolve')!;
    expect(taa.views[0]).toBe(resolve.view);
    const sceneColor = h.textureByLabel('Scene.SceneColorRT')!;
    expect(h.effectTargets.find((e) => e.name === 'fx-scene')!.target).toBe(sceneColor.view);
    expect(taa.bindings.find((b) => b.binding === 1)!.resource).toBe(sceneColor.view);
    expect(h.overlayTargets[0]).toBe(resolve.view);
    expect(h.effectTargets.find((e) => e.name === 'fx-post')!.target).toBe(resolve.view);
    expect(h.textureByLabel('TAA.SceneColor')).toBeUndefined(); // HDR 不需要 LDR scene RT

    const copy = h.copies.find((c) => c.src === 'Scene.SceneColorRT' && c.dst === 'Scene.SceneColorHistory');
    expect(copy).toBeDefined();
    const taaIdx = h.passes.findIndex((p) => p.label === 'TAA Resolve');
    expect(copy!.at).toBeLessThanOrEqual(taaIdx); // 拷贝编码在 TAA Resolve 之前
  });
});

describe('T3-6 FXAA 与 TAA 互斥（TAA 开 → FXAA 旁路；关 TAA 后恢复）', () => {
  it('两者都开无 FxaaPass；taa.enabled = false 后恢复，且 console.info 只提示一次', async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => undefined);
    try {
      const h = makeTaaScene();
      await h.scene.initialize();
      stubOverlayAndEffects(h);
      h.scene.postProcess.enabled = true;
      h.scene.postProcess.fxaa.enabled = true;
      h.scene.taa.enabled = true;
      expect(renderFrame(h)).not.toContain('FxaaPass');
      h.scene.taa.enabled = false;
      expect(renderFrame(h)).toContain('FxaaPass');
      expect(renderFrame(h)).toContain('FxaaPass');
      expect(info).toHaveBeenCalledTimes(1); // 一次性提示
    } finally {
      info.mockRestore();
    }
  });
});

describe('T3-7 needsMoreFrames：requestRenderMode 下的收敛尾帧判据', () => {
  it('静止时前 settleFrames 帧 true、之后 false；相机移动回 true；关闭恒 false', async () => {
    const h = makeTaaScene();
    await h.scene.initialize();
    h.scene.taa.enabled = true;
    h.scene.taa.settleFrames = 2;
    renderFrame(h);
    expect(h.scene.taa.needsMoreFrames()).toBe(true); // framesSinceInvalidation = 1
    renderFrame(h);
    expect(h.scene.taa.needsMoreFrames()).toBe(false); // = 2
    h.scene.camera.position.x += 1e-5; // 指纹变化 → 收敛计数清零
    renderFrame(h);
    expect(h.scene.taa.needsMoreFrames()).toBe(true);
    h.scene.taa.enabled = false;
    expect(h.scene.taa.needsMoreFrames()).toBe(false);
  });
});

describe('T3-8 非时域帧（temporal:false）不推进任何 TAA 状态', () => {
  it('第 2 帧走 TAA 关分支；stats / UBO 写入 / 历史换边全部不动', async () => {
    const h = makeTaaScene();
    await h.scene.initialize();
    stubOverlayAndEffects(h);
    h.scene.taa.enabled = true;

    renderFrame(h);
    const idx1 = h.passes.findIndex((p) => p.label === 'TAA Resolve');
    const p1 = h.passes[idx1];
    const write1 = p1.views[1];
    const read1 = p1.bindings.find((b) => b.binding === 2)!.resource;
    expect(read1).not.toBe(write1);
    const stats1 = { ...h.scene.taa.stats };
    const paramWrites1 = h.writes.filter((w) => w.label === 'TAAPass.ParamsUBO').length;

    // 第 2 帧：TAA 关闭分支（Overlay 回到 Transparent 之前、无 TAA Resolve、写交换链）
    const frame2 = renderFrame(h, false);
    expect(frame2).toEqual(['GBuffer Pass', 'Lighting Pass', 'Overlay Pass', 'fx-scene', 'fx-post']);
    expect(frame2).not.toContain('TAA Resolve');
    expect(h.overlayTargets[1]).toBe(h.swapView);
    expect(h.scene.taa.stats).toEqual(stats1);
    expect(h.writes.filter((w) => w.label === 'TAAPass.ParamsUBO').length).toBe(paramWrites1);

    // 第 3 帧：历史只换边一次 → 读的 = 第 1 帧写的那张；相位 = frame(1) % 8
    renderFrame(h);
    const idx3 = h.passes.findIndex((p, i) => i > idx1 && p.label === 'TAA Resolve');
    const p3 = h.passes[idx3];
    const read3 = p3.bindings.find((b) => b.binding === 2)!.resource;
    expect(read3).toBe(write1);
    expect(p3.views[1]).not.toBe(read3);
    expect(h.scene.taa.stats.frame).toBe(2);
    const j = taaJitter(1, 1);
    expect(h.scene.taa.stats.jitterX).toBe(j.x);
    expect(h.scene.taa.stats.jitterY).toBe(j.y);
    const params = h.writes.filter((w) => w.label === 'TAAPass.ParamsUBO');
    const last = params[params.length - 1].f32;
    expect(last[32]).toBe(0); // camDelta.x
    expect(last[33]).toBe(0);
    expect(last[34]).toBe(0);
  });
});

describe('T3-9 静态守卫：SensorCam 的每个 render() 都传 temporal:false', () => {
  it('逐行扫描（跳过注释）后，所有 .render( 调用都带 { temporal: false }', () => {
    const src = readFileSync(new URL('../../src/sensors/SensorCam.ts', import.meta.url), 'utf8');
    const code = src.split('\n').filter((line) => {
      const t = line.trim();
      return !t.startsWith('*') && !t.startsWith('//') && !t.startsWith('/*');
    });
    const calls = code.filter((line) => line.includes('.render('));
    expect(calls.length).toBeGreaterThanOrEqual(2); // 采集 + 运动模糊子样本
    for (const line of calls) {
      expect(line).toMatch(/\.render\(\s*\{\s*temporal:\s*false\s*\}\s*\)/);
    }
  });
});

describe('T3-10 静态守卫：globe.contentVersion 变化 → taa.notifyContentChange()', () => {
  it('Scene.render 里按 taaOn 比较 globe.contentVersion，同一条件块里调 notifyContentChange()；位置在 globe.update 之后、packParams 之前', () => {
    const src = readFileSync(new URL('../../src/scene/Scene.ts', import.meta.url), 'utf8');
    // 只看代码行（跳过注释）：注释里的示例文字不算接线。
    const code = src.split('\n').filter((line) => {
      const t = line.trim();
      return !t.startsWith('*') && !t.startsWith('//') && !t.startsWith('/*');
    }).join('\n');
    expect(code).toMatch(
      /if \(taaOn && this\.globe\.contentVersion !== this\._taaContentVersion\) \{\s*this\._taaContentVersion = this\.globe\.contentVersion;\s*this\.taa\.notifyContentChange\(\);\s*\}/,
    );
    // 必须在 globe.update 之后：contentVersion 在那里递增，本帧到位的瓦片当帧就把内容年龄清零
    //（beginFrame 末尾的 _contentAge++ 在此之前发生、被清零覆盖）；packParams 在后面的
    // TAAPass.execute 之前才读内容年龄 → 通知必须在它之前。
    const beginAt = code.indexOf('taaOn ? this.taa.beginFrame(');
    const updateAt = code.indexOf('this.globe.update(this.camera);');
    const notifyAt = code.indexOf('this.taa.notifyContentChange();');
    const packAt = code.indexOf('this.taa.packParams(');
    expect(beginAt).toBeGreaterThan(0);
    expect(updateAt).toBeGreaterThan(beginAt);
    expect(notifyAt).toBeGreaterThan(updateAt);
    expect(packAt).toBeGreaterThan(notifyAt);
  });
});

import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { PickPass } from '../../src/picking/PickPass';
import type { PickPassDeps } from '../../src/picking/PickPass';
import { PrimitiveCollection } from '../../src/scene/Primitive';

/**
 * T5 拾取 worldPos MRT 变体（设计稿 `.omc/plans/tier3/wave2-taa.md` §5.6 / §7 T5）。
 *
 * TAA 开启时 G-Buffer 的 worldPos 是抖动采样，直接拷 1×1 会偏 ≤ 0.5 px；PickPass 改走
 * MRT 变体：管线 targets = [rgba8unorm, rgba32float]，第二附件是自建纹理，回读源换成它。
 * TAA 关闭（dep 未提供 / 返回 false）→ 原管线、原 G-Buffer 回读，一字节不变。
 */

const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= { UNIFORM: 1, COPY_DST: 2, MAP_READ: 4 };
g.GPUTextureUsage ??= { RENDER_ATTACHMENT: 4, COPY_SRC: 8, TEXTURE_BINDING: 16, COPY_DST: 32 };
g.GPUMapMode ??= { READ: 1 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

interface TexRec {
  label: string | undefined;
  format: GPUTextureFormat | undefined;
  usage: number | undefined;
  view: GPUTextureView;
}

function makeHarness(opts: { taaJitterActive?: () => boolean } = {}) {
  const gbufferWorld = { label: 'GBuffer.WorldPos' } as unknown as GPUTexture;
  const texRecs: TexRec[] = [];
  const copies: { tex: unknown }[] = [];
  const passes: { views: GPUTextureView[] }[] = [];
  const pipelines: {
    label: string;
    vs: string;
    fs: string;
    targets: string[];
  }[] = [];
  const pass = {
    setPipeline() {}, setViewport() {}, setScissorRect() {}, setBindGroup() {},
    setVertexBuffer() {}, setIndexBuffer() {}, draw() {}, drawIndexed() {}, end() {},
  };
  const encoder = {
    beginRenderPass(desc: GPURenderPassDescriptor) {
      passes.push({
        views: Array.from(desc.colorAttachments, (a) => (a as GPURenderPassColorAttachment).view as GPUTextureView),
      });
      return pass;
    },
    copyTextureToBuffer(src: GPUTexelCopyTextureInfo) { copies.push({ tex: src.texture }); },
    finish() { return {}; },
  };
  const buffer = () => ({
    destroy() {}, mapAsync: async () => undefined,
    getMappedRange: () => new ArrayBuffer(256), unmap() {},
  });
  const device = {
    createBuffer: buffer,
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => {
      pipelines.push({
        label: d.label ?? '',
        vs: d.vertex.entryPoint,
        fs: d.fragment!.entryPoint,
        targets: d.fragment!.targets.map((t) => t.format),
      });
      return { getBindGroupLayout: () => ({}) };
    },
    createBindGroup: (d: GPUBindGroupDescriptor) => ({
      entries: d.entries.map((e) => ({ binding: e.binding, resource: e.resource })),
    }),
    createTexture: (d: GPUTextureDescriptor) => {
      const rec: TexRec = { label: d.label, format: d.format, usage: d.usage, view: {} as GPUTextureView };
      texRecs.push(rec);
      const tex = { label: d.label, createView: () => rec.view, destroy() {} };
      texRecs[texRecs.length - 1].view = rec.view;
      (tex as unknown as { __rec: TexRec }).__rec = rec;
      return tex as unknown as GPUTexture;
    },
    addEventListener() {}, removeEventListener() {},
    queue: { writeBuffer() {}, writeTexture() {} },
  };
  const context = {
    device,
    canvas: { clientWidth: 100, clientHeight: 100 },
    drawingBufferWidth: 100,
    drawingBufferHeight: 100,
    writeBuffer() {},
    submit() {},
  };
  const mat = () => ({ values: new Float32Array(16) });
  const camera = {
    position: { x: 0, y: 0, z: 2 },
    viewMatrix: mat(),
    projectionMatrix: mat(),
    viewProjectionMatrix: mat(),
    frustum: { near: 0.1, far: 10 },
  };
  const deps: PickPassDeps = {
    context: context as never,
    camera: camera as never,
    primitives: new PrimitiveCollection(),
    globe: {
      show: false,
      primitive: null,
      tilePrimitives: [],
      tilePrimitiveCount: 0,
      surfaceIsQuadtree: true,
    },
    getOpaquePipeline: () => ({ getBindGroupLayout: () => ({}) }) as never,
    getWorldPosTexture: () => gbufferWorld,
    frustumCullingEnabled: () => false,
    taaJitterActive: opts.taaJitterActive,
    addFrameHook() {},
    removeFrameHook() {},
  };
  const pp = new PickPass(deps);
  const job = {
    x: 10, y: 20, camFp: 1, sceneFp: 2, encoded: false,
    tEncodeStart: 0, tEncodeEnd: 0,
    promise: Promise.resolve({} as never),
    resolve: () => {},
    reject: () => {},
  };
  const encode = (): void => {
    (pp as unknown as { _pending: unknown })._pending = job;
    (pp as unknown as { _encodePickFrame(e: unknown): void })._encodePickFrame(encoder);
  };
  const recOf = (tex: unknown): TexRec | undefined => (tex as { __rec?: TexRec }).__rec;
  return { pp, encode, gbufferWorld, texRecs, copies, passes, pipelines, recOf };
}

describe('T5-1 TAA 关（dep 缺省 / 返回 false）：原管线、原 G-Buffer 回读', () => {
  for (const [name, factory] of [
    ['缺省', () => makeHarness()],
    ['返回 false', () => makeHarness({ taaJitterActive: () => false })],
  ] as const) {
    it(`${name}：1 个附件、单目标管线、拷贝源 = G-Buffer worldPos、不建 worldPos 纹理`, () => {
      const h = factory();
      h.encode();
      expect(h.passes).toHaveLength(1);
      expect(h.passes[0].views).toHaveLength(1);
      expect(h.texRecs.some((t) => t.label === 'PickPass.WorldPosTarget')).toBe(false);
      expect(h.copies).toHaveLength(2); // id + worldPos 各一次 1×1 回读
      expect(h.recOf(h.copies[0].tex)?.label).toBe('PickPass.Target');
      expect(h.copies[1].tex).toBe(h.gbufferWorld); // 旧路径：G-Buffer worldPos
      // MRT 变体管线惰性创建：TAA 关只有基准两条
      expect(h.pipelines.map((p) => p.vs)).toEqual(['vs_main', 'vs_instanced']);
      for (const p of h.pipelines) expect(p.targets).toEqual(['rgba8unorm']);
    });
  }
});

describe('T5-2 TAA 开：MRT targets = [rgba8unorm, rgba32float]，回读自建附件', () => {
  it('两个颜色附件；第二附件 = PickPass.WorldPosTarget（RENDER_ATTACHMENT | COPY_SRC）；拷贝源换成它', () => {
    const h = makeHarness({ taaJitterActive: () => true });
    h.encode();
    expect(h.passes).toHaveLength(1);
    expect(h.passes[0].views).toHaveLength(2);
    const worldRec = h.texRecs.find((t) => t.label === 'PickPass.WorldPosTarget')!;
    expect(worldRec).toBeDefined();
    expect(worldRec.format).toBe('rgba32float');
    expect(worldRec.usage).toBe(GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC);
    expect(h.passes[0].views[1]).toBe(worldRec.view);
    // 两次 1×1 回读：id 来自 pick 纹理、worldPos 来自自建附件（不是 G-Buffer）
    expect(h.copies).toHaveLength(2);
    expect(h.copies[1].tex).not.toBe(h.gbufferWorld);
    expect(h.recOf(h.copies[1].tex)).toBe(worldRec);
    // MRT 变体管线：两条都带两个目标，入口点成对
    const pos = h.pipelines.filter((p) => p.vs.endsWith('_pos'));
    expect(pos.map((p) => [p.vs, p.fs])).toEqual([
      ['vs_main_pos', 'fs_main_pos'], ['vs_instanced_pos', 'fs_instanced_pos'],
    ]);
    for (const p of pos) expect(p.targets).toEqual(['rgba8unorm', 'rgba32float']);
  });
});

describe('T5-3 静态文本对账：MRT 变体的 worldPos 三段表达式与 GBufferShader.vs_main 同式', () => {
  it('三分支赋值与矩阵表达式的文本逐式一致（防单边改动）', () => {
    const pick = readFileSync(new URL('../../src/shaders/PickShader.ts', import.meta.url), 'utf8');
    const gbuf = readFileSync(new URL('../../src/shaders/GBufferShader.ts', import.meta.url), 'utf8');
    const norm = (s: string): string => s.replace(/\s+/g, ' ');
    const snippets = [
      'out.worldPosition = worldPos4.xyz;',
      'out.worldPosition = model.originHi.xyz + model.originLo.xyz + local;',
      'out.worldPosition = model.originHi.xyz + in.position;',
      'm3[0][0] * p3.x + m3[1][0] * p3.y + m3[2][0] * p3.z,',
      'm3[0][1] * p3.x + m3[1][1] * p3.y + m3[2][1] * p3.z,',
      'm3[0][2] * p3.x + m3[1][2] * p3.y + m3[2][2] * p3.z);',
    ];
    for (const s of snippets) {
      expect(norm(pick), `PickShader 缺片段：${s}`).toContain(norm(s));
      expect(norm(gbuf), `GBufferShader 缺片段：${s}`).toContain(norm(s));
    }
    // 入口 IO 属性：PickPosOut 两个输出都带 @location；整型实例 id 必须 flat
    expect(pick).toContain('@location(0) id  : vec4<f32>');
    expect(pick).toContain('@location(1) pos : vec4<f32>');
    expect(pick).toContain('@location(0) @interpolate(flat) instanceId : u32');
  });
});

/**
 * modelPbr.spec.ts – Model.fromGltfAsync 的 shadingModel 路由（T4）。
 *
 * 契约（设计 §5）：
 *  - 缺省 `shadingModel:'legacy'`：glTF 的金属度 / 粗糙度 / 法线 / 遮蔽 / 自发光贴图不参与
 *    着色——子图元 `isPbr === false`，不上传任何辅助贴图，BLEND 或 baseColorFactor.a < 1 走
 *    半透明旧路径（9 个模型页 / tileset / b3dm 零变化）；
 *  - `shadingModel:'pbr'`：OPAQUE / MASK 子图元 `isPbr === true`，四类辅助贴图 + baseColor
 *    上传为 GPUTexture（标签可查）并随 destroy() 释放；BLEND 仍走半透明旧路径（不传 pbr）；
 *    MASK 即使 baseColorFactor.a < 1 也留在不透明通道（alpha 由 fs_pbr 按 alphaCutoff discard）。
 *
 * 桩：记录型 device（createTexture 标签 / copyExternalImageToTexture / destroy），createImageBitmap
 * 返回带字节长度的假位图。图元内部字段以 `isPbr`（core 契约）为准。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Model } from '../../src/scene/Model';
import type { ModelSceneHost, ModelShadingModel } from '../../src/scene/Model';
import type { Primitive } from '../../src/scene/Primitive';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import { TransparentPass } from '../../src/scene/passes/TransparentPass';
import { OverlayPass } from '../../src/scene/passes/OverlayPass';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import {
  TRANSPARENT_ACCUMULATION_SHADER,
  TRANSPARENT_ACCUMULATION_SHADER_LINEAR,
} from '../../src/shaders/TransparentShader';
import { OVERLAY_SHADER, OVERLAY_SHADER_LINEAR } from '../../src/shaders/OverlayShader';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import type { Context } from '../../src/renderer/Context';
import { buildGlb } from '../loader/helpers';

// node 环境无 WebGPU 全局枚举（先例：tests/scene/modelShow.spec.ts）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= { VERTEX: 1, INDEX: 2, UNIFORM: 4, COPY_DST: 8 };
g.GPUTextureUsage ??= { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 };
g.GPUColorWrite ??= { RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

interface RecordingHost extends ModelSceneHost {
  _context: unknown;
  opaque: Primitive[];
  transparent: Primitive[];
}

interface ModelInternals { _primitives: Primitive[] }

interface Stubbed {
  host: RecordingHost;
  textures: string[];
  copied: string[];
  destroyed: string[];
}

function stubHost(): Stubbed {
  const textures: string[] = [];
  const copied: string[] = [];
  const destroyed: string[] = [];
  const device = {
    createBuffer: () => ({ destroy() { /* stub */ } }),
    createTexture: (d: { label?: string }) => {
      const label = d.label ?? '';
      textures.push(label);
      // label 必须挂到返回对象上：Model._uploadTexture 传 { texture }，copyExternalImageToTexture 桩读 dst.texture.label
      return { label, destroy() { destroyed.push(label); } };
    },
    queue: {
      writeTexture() { /* stub */ },
      copyExternalImageToTexture: (_src: unknown, dst: { texture?: { label?: string } }) => {
        copied.push(dst.texture?.label ?? '');
      },
    },
  };
  const host = {
    _context: {
      device,
      writeBuffer() { /* stub */ },
      createSampler: () => ({}),
    },
    opaque: [],
    transparent: [],
    addPrimitive(p: Primitive) { host.opaque.push(p); },
    addTransparentPrimitive(p: Primitive) { host.transparent.push(p); },
    primitives: { remove() { /* stub */ } },
  } as RecordingHost;
  return { host, textures, copied, destroyed };
}

function stubImageBitmap(): void {
  vi.stubGlobal('createImageBitmap', async (blob: Blob) => (
    { width: 1, height: 1, byteLen: blob.size } as unknown as ImageBitmap
  ));
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** 五张图：0 baseColor、1 metallicRoughness、2 normal、3 occlusion、4 emissive（字节长度互异）。 */
const IMG_LEN = [11, 13, 17, 19, 23];

/** 4 个 mesh 共用一份三角形几何：材质 0 = OPAQUE 全贴图、1 = BLEND、2 = MASK(α=0.5)、3 = 无材质。 */
function fourMeshGlb(): ArrayBuffer {
  const f32 = (v: number[]) => new Uint8Array(new Float32Array(v).buffer);
  const pos = f32([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const nrm = f32([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const uv  = f32([0, 0, 1, 0, 0, 1]);
  const idx = new Uint8Array(new Uint16Array([0, 1, 2]).buffer);
  const imgs = IMG_LEN.map((n, i) => new Uint8Array(n).fill(0xA0 + i));
  const parts = [pos, nrm, uv, idx, ...imgs];
  const views: Array<{ buffer: number; byteOffset: number; byteLength: number }> = [];
  const chunks: Uint8Array[] = [];
  let offset = 0;
  for (const p of parts) {
    const pad = (4 - (offset % 4)) % 4;
    if (pad) { chunks.push(new Uint8Array(pad)); offset += pad; }
    views.push({ buffer: 0, byteOffset: offset, byteLength: p.length });
    chunks.push(p);
    offset += p.length;
  }
  const bin = new Uint8Array(offset);
  let o = 0;
  for (const c of chunks) { bin.set(c, o); o += c.length; }

  const json = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0, 1, 2, 3] }],
    nodes: [{ mesh: 0 }, { mesh: 1 }, { mesh: 2 }, { mesh: 3 }],
    meshes: [
      { primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, mode: 4, material: 0 }] },
      { primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, mode: 4, material: 1 }] },
      { primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, mode: 4, material: 2 }] },
      { primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, mode: 4 }] },
    ],
    materials: [
      {
        pbrMetallicRoughness: {
          baseColorFactor: [1, 0.5, 0.25, 1], baseColorTexture: { index: 0 },
          metallicFactor: 0.2, roughnessFactor: 0.6, metallicRoughnessTexture: { index: 1 },
        },
        normalTexture: { index: 2 },
        occlusionTexture: { index: 3 },
        emissiveTexture: { index: 4 },
        emissiveFactor: [0.5, 0.5, 0.5],
      },
      { alphaMode: 'BLEND', pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 0.4] } },
      { alphaMode: 'MASK', alphaCutoff: 0.4, pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 0.5] } },
    ],
    textures: IMG_LEN.map((_, i) => ({ source: i })),
    images: IMG_LEN.map((_, i) => ({ bufferView: 4 + i, mimeType: 'image/png' })),
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: 3, type: 'VEC2' },
      { bufferView: 3, componentType: 5123, count: 3, type: 'SCALAR' },
    ],
    bufferViews: views,
    buffers: [{ byteLength: bin.length }],
  };
  return buildGlb(json, bin);
}

async function load(shadingModel?: ModelShadingModel): Promise<Stubbed & { model: Model; prims: Primitive[] }> {
  stubImageBitmap();
  const s = stubHost();
  const url = URL.createObjectURL(new Blob([fourMeshGlb()]));
  const model = await Model.fromGltfAsync(
    shadingModel ? { url, scene: s.host, shadingModel } : { url, scene: s.host },
  );
  const prims = (model as unknown as ModelInternals)._primitives;
  return { ...s, model, prims };
}

const PBR_TEX_LABELS = ['Model.NormalTex', 'Model.MetallicRoughnessTex', 'Model.OcclusionTex', 'Model.EmissiveTex'];
const count = (arr: string[], v: string) => arr.filter((x) => x === v).length;

// ── ① 缺省 legacy 零变化 ─────────────────────────────────────────────────────

describe('① Model.fromGltfAsync 缺省 legacy：零变化', () => {
  it('不传 shadingModel：子图元全部非 PBR、不上传辅助贴图、BLEND / α<1 走半透明旧路径', async () => {
    const { prims, host, textures, copied } = await load();
    expect(prims).toHaveLength(4);
    expect(prims.every((p) => p.isPbr === false)).toBe(true);
    // 旧路径只上传 baseColor 贴图（mesh0 的那一张）；四张 PBR 辅助贴图一张都不上传
    for (const label of PBR_TEX_LABELS) expect(count(textures, label)).toBe(0);
    expect(count(textures, 'Model.BaseColorTex')).toBe(1);
    expect(copied).toEqual(['Model.BaseColorTex']);
    // 旧路由：BLEND（mesh1）与 MASK + baseColorFactor.a = 0.5（mesh2，旧实现按 α<1 判半透明）都进透明通道
    expect(host.transparent).toHaveLength(2);
    expect(host.opaque).toHaveLength(2);
  });

  it("显式 shadingModel:'legacy' 与缺省逐项相同", async () => {
    const { prims, host, textures, copied } = await load('legacy');
    expect(prims.every((p) => p.isPbr === false)).toBe(true);
    expect(host.transparent).toHaveLength(2);
    expect(host.opaque).toHaveLength(2);
    for (const label of PBR_TEX_LABELS) expect(count(textures, label)).toBe(0);
    expect(count(textures, 'Model.BaseColorTex')).toBe(1);
    expect(copied).toEqual(['Model.BaseColorTex']);
  });
});

// ── ② shadingModel:'pbr' ─────────────────────────────────────────────────────

describe("② Model.fromGltfAsync shadingModel:'pbr'", () => {
  it('OPAQUE / MASK / 无材质子图元 isPbr；BLEND 仍走透明旧路径（不传 pbr）', async () => {
    const { prims, host } = await load('pbr');
    expect(prims).toHaveLength(4);
    // mesh0 OPAQUE 全贴图 → PBR；mesh1 BLEND → 透明旧路径；mesh2 MASK(α=0.5) → PBR 不透明；mesh3 无材质 → PBR（规范缺省）
    expect(prims.map((p) => p.isPbr)).toEqual([true, false, true, true]);
    expect(host.transparent).toHaveLength(1);
    expect(host.opaque).toHaveLength(3);
    expect(prims[0].translucent).toBe(false);
    expect(prims[1].translucent).toBe(true);
    expect(prims[2].translucent).toBe(false);   // MASK 不再按 baseColorFactor.a < 1 判半透明
  });

  it('五张贴图按标签各上传一次（copyExternalImageToTexture），无贴图材质不上传', async () => {
    const { textures, copied } = await load('pbr');
    for (const label of PBR_TEX_LABELS) expect(count(textures, label)).toBe(1);
    expect(count(textures, 'Model.BaseColorTex')).toBe(1);   // 只有 mesh0 带 baseColor 贴图
    expect([...copied].sort()).toEqual([...PBR_TEX_LABELS, 'Model.BaseColorTex'].sort());
  });

  it('destroy() 释放模型上传的全部贴图（含 PBR 四张）', async () => {
    const { model, destroyed } = await load('pbr');
    destroyed.length = 0;
    model.destroy();
    for (const label of [...PBR_TEX_LABELS, 'Model.BaseColorTex']) expect(count(destroyed, label)).toBe(1);
  });
});

// ── ③ Scene.pbr 配置 ─────────────────────────────────────────────────────────

describe('③ Scene.pbr 配置字段', () => {
  it('缺省 { enabled: true, iblScale: 1, derivativeTbn: false }，可原地修改', async () => {
    const { Scene } = await import('../../src/scene/Scene');
    const context = {
      canvas: { clientWidth: 0, clientHeight: 0 },
      device: {},
    } as unknown as ConstructorParameters<typeof Scene>[0];
    const scene = new Scene(context);
    expect(scene.pbr).toEqual({ enabled: true, iblScale: 1, derivativeTbn: false });
    scene.pbr.iblScale = 0;
    scene.pbr.enabled = false;
    expect(scene.pbr.iblScale).toBe(0);
    expect(scene.pbr.enabled).toBe(false);
  });
});

// ── ④ T6 统一线性 HDR：TransparentPass / OverlayPass setOutputLinear ──────────

function makePassHarness() {
  const modules: Array<{ label: string; code: string }> = [];
  const pipelines: string[] = [];
  const device = {
    createBuffer: (d: { label?: string }) => ({ label: d.label ?? '', destroy() { /* stub */ } }),
    createTexture: (d: { label?: string }) => ({
      label: d.label ?? '', destroy() { /* stub */ }, createView: () => ({}),
    }),
    createShaderModule: (d: { label?: string; code: string }) => {
      const rec = { label: d.label ?? '', code: d.code };
      modules.push(rec);
      return rec;
    },
    createBindGroupLayout: (d: { label?: string }) => ({ label: d.label ?? '' }),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createRenderPipeline: (d: { label?: string }) => {
      pipelines.push(d.label ?? '');
      return { label: d.label ?? '', getBindGroupLayout: () => ({}) };
    },
    queue: { writeTexture() { /* stub */ } },
  };
  const context = {
    device,
    drawingBufferWidth: 64,
    drawingBufferHeight: 64,
    createSampler: () => ({}),
    writeBuffer() { /* stub */ },
  };
  return { context: context as unknown as Context, modules, pipelines };
}

const ACCUM_LABEL = /^Transparent(Unlit)?AccumPipeline/;
const BLEND_LABEL = /^Transparent(Unlit)?BlendPipeline/;

describe('④ T6 线性输出：TransparentPass / OverlayPass setOutputLinear', () => {
  it('TransparentPass：默认原文本（4+4 管线）；切换 true → 线性模块重建 8 条；同值幂等；切回复用原模块', () => {
    const h = makePassHarness();
    const pass = new TransparentPass(
      h.context,
      { getDepthView: () => ({}) } as unknown as GBufferPass,
      new PrimitiveCollection(), 64, 64, 'rgba16float',
    );
    pass.prepare();
    expect(h.modules.map((m) => m.code)).toContain(TRANSPARENT_ACCUMULATION_SHADER);
    expect(h.modules.some((m) => m.code === TRANSPARENT_ACCUMULATION_SHADER_LINEAR)).toBe(false);
    expect(h.pipelines.filter((l) => ACCUM_LABEL.test(l))).toHaveLength(4);
    expect(h.pipelines.filter((l) => BLEND_LABEL.test(l))).toHaveLength(4);
    const layoutBefore = (pass as unknown as { _pipelineLayout: unknown })._pipelineLayout;

    pass.setOutputLinear(true);
    expect(h.modules.filter((m) => m.code === TRANSPARENT_ACCUMULATION_SHADER_LINEAR)).toHaveLength(1);
    expect(h.pipelines.filter((l) => ACCUM_LABEL.test(l))).toHaveLength(8);
    expect(h.pipelines.filter((l) => BLEND_LABEL.test(l))).toHaveLength(8);
    // layout / 绑定组不重建（图元绑定组仍有效）
    expect((pass as unknown as { _pipelineLayout: unknown })._pipelineLayout).toBe(layoutBefore);

    const total = h.pipelines.length;
    pass.setOutputLinear(true);                       // 同值幂等
    expect(h.pipelines.length).toBe(total);

    pass.setOutputLinear(false);                      // 切回：复用 LDR 模块，再重建 8 条
    expect(h.modules.filter((m) => m.code === TRANSPARENT_ACCUMULATION_SHADER)).toHaveLength(1);
    expect(h.pipelines.length).toBe(total + 8);
    expect(h.pipelines.filter((l) => BLEND_LABEL.test(l))).toHaveLength(12);
  });

  it('OverlayPass：默认原文本（2 管线）；切换 true → 线性模块重建 2 条；同值幂等；切回原文本', () => {
    const h = makePassHarness();
    const overlay = new OverlayPass(h.context, new EntityCollection(), {} as GBufferPass, 'rgba16float');
    overlay.prepare();
    expect(h.modules.map((m) => m.code)).toEqual([OVERLAY_SHADER]);
    expect(h.pipelines).toEqual(['OverlayPointPipeline', 'OverlayLabelPipeline']);

    overlay.setOutputLinear(true);
    expect(h.modules.map((m) => m.code)).toEqual([OVERLAY_SHADER, OVERLAY_SHADER_LINEAR]);
    expect(h.pipelines).toHaveLength(4);

    overlay.setOutputLinear(true);                    // 同值幂等
    expect(h.pipelines).toHaveLength(4);

    overlay.setOutputLinear(false);                   // 切回原文本
    expect(h.modules[h.modules.length - 1].code).toBe(OVERLAY_SHADER);
    expect(h.pipelines).toHaveLength(6);
  });

  it('WGSL 守卫：基础文本无线性化；线性变体四个透明入口 / 两个标注入口均转线性', () => {
    expect(TRANSPARENT_ACCUMULATION_SHADER).not.toContain('linearColor');
    expect(TRANSPARENT_ACCUMULATION_SHADER).not.toContain('pow(max(');
    const litLine = 'let linearColor = pow(max(litColor, vec3<f32>(0.0)), vec3<f32>(2.2));';
    expect(TRANSPARENT_ACCUMULATION_SHADER_LINEAR.split(litLine).length - 1).toBe(2);
    expect(TRANSPARENT_ACCUMULATION_SHADER_LINEAR)
      .toContain('out.accum  = vec4<f32>(linearColor * alpha * weight, alpha * weight);');
    expect(TRANSPARENT_ACCUMULATION_SHADER_LINEAR)
      .toContain('return vec4<f32>(linearColor, alpha);');
    expect(TRANSPARENT_ACCUMULATION_SHADER_LINEAR).toContain(
      'out.accum  = vec4<f32>(pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.2)) * alpha * weight, alpha * weight);',
    );
    expect(TRANSPARENT_ACCUMULATION_SHADER_LINEAR).toContain(
      'return vec4<f32>(pow(max(material.baseColor.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)), material.baseColor.a);',
    );
    expect(TRANSPARENT_ACCUMULATION_SHADER_LINEAR.length).toBeGreaterThan(TRANSPARENT_ACCUMULATION_SHADER.length);

    expect(OVERLAY_SHADER).not.toContain('pow(max(');
    expect(OVERLAY_SHADER_LINEAR).toContain(
      'return vec4<f32>(pow(max(color.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)), color.a * alpha);',
    );
    expect(OVERLAY_SHADER_LINEAR).toContain(
      'return vec4<f32>(pow(max(color.rgb * texel.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)), alpha);',
    );
  });
});

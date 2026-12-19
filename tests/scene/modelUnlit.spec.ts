import { afterEach, describe, expect, it, vi } from 'vitest';
import { Model } from '../../src/scene/Model';
import type { ModelSceneHost, ModelShadingModel } from '../../src/scene/Model';
import type { Primitive } from '../../src/scene/Primitive';
import { buildGlb } from '../loader/helpers';

/**
 * W3 · R3：KHR_materials_unlit → Model._createPrimitive 走既有 `PrimitiveOptions.unlit`
 *（不构造 PBR 输入、不进 PBR 管线、零着色器改动；legacy 与 pbr 两种 shadingModel 下都生效）。
 *
 * 桩：记录型 device（createTexture 标签 / copyExternalImageToTexture / destroy）+
 * 记录型 host（opaque / transparent 路由），范式照 tests/scene/modelPbr.spec.ts。
 */

// node 环境无 WebGPU 全局枚举（先例：tests/scene/modelPbr.spec.ts）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= { VERTEX: 1, INDEX: 2, UNIFORM: 4, COPY_DST: 8, COPY_SRC: 16 };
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
}

function stubHost(): Stubbed {
  const textures: string[] = [];
  const device = {
    createBuffer: () => ({ label: '', destroy() { /* stub */ } }),
    createTexture: (d: { label?: string }) => {
      const label = d.label ?? '';
      textures.push(label);
      return { label, createView: () => ({ label: `${label}.view` }), destroy() { /* stub */ } };
    },
    queue: {
      writeTexture() { /* stub */ },
      copyExternalImageToTexture() { /* stub */ },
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
  return { host, textures };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** 两个 mesh：material 0 = KHR_materials_unlit（带 MR / normal 贴图）；material 1 = 普通 PBR（带 normal 贴图）。 */
function unlitModelGlb(): ArrayBuffer {
  const f32 = (v: number[]) => new Uint8Array(new Float32Array(v).buffer);
  const pos = f32([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const nrm = f32([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const uv  = f32([0, 0, 1, 0, 0, 1]);
  const idx = new Uint8Array(new Uint16Array([0, 1, 2]).buffer);
  const imgs = [11, 13, 17].map((n, i) => new Uint8Array(n).fill(0xA0 + i));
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
    scenes: [{ nodes: [0, 1] }],
    nodes: [{ mesh: 0 }, { mesh: 1 }],
    meshes: [
      { primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, mode: 4, material: 0 }] },
      { primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, mode: 4, material: 1 }] },
    ],
    materials: [
      {
        pbrMetallicRoughness: {
          baseColorFactor: [0.2, 0.6, 0.9, 1],
          metallicFactor: 0.1,
          roughnessFactor: 0.8,
          metallicRoughnessTexture: { index: 0 },
        },
        normalTexture: { index: 1 },
        doubleSided: true, // unlit 不走 PBR 管线 → doubleSided 不生效（unlit 管线恒 cull back，见 pbr.md §7）
        extensions: { KHR_materials_unlit: {} },
      },
      {
        pbrMetallicRoughness: { baseColorFactor: [0.9, 0.4, 0.2, 1], metallicFactor: 0.5, roughnessFactor: 0.3 },
        normalTexture: { index: 2 },
      },
    ],
    textures: [{ source: 0 }, { source: 1 }, { source: 2 }],
    images: [{ bufferView: 4, mimeType: 'image/png' }, { bufferView: 5, mimeType: 'image/png' }, { bufferView: 6, mimeType: 'image/png' }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: 3, type: 'VEC2' },
      { bufferView: 3, componentType: 5123, count: 3, type: 'SCALAR' },
    ],
    bufferViews: views,
    buffers: [{ byteLength: bin.length }],
    extensionsUsed: ['KHR_materials_unlit'],
    extensionsRequired: ['KHR_materials_unlit'],
  };
  return buildGlb(json, bin);
}

async function load(shadingModel?: ModelShadingModel): Promise<Stubbed & { prims: Primitive[] }> {
  vi.stubGlobal('createImageBitmap', async (blob: Blob) => (
    { width: 1, height: 1, byteLen: blob.size } as unknown as ImageBitmap
  ));
  const s = stubHost();
  const url = URL.createObjectURL(new Blob([unlitModelGlb()]));
  const model = await Model.fromGltfAsync(
    shadingModel ? { url, scene: s.host, shadingModel } : { url, scene: s.host },
  );
  const prims = (model as unknown as ModelInternals)._primitives;
  return { ...s, prims };
}
const count = (arr: string[], v: string) => arr.filter((x) => x === v).length;

describe('R3 Model unlit：KHR_materials_unlit 走 PrimitiveOptions.unlit（零着色器改动）', () => {
  it('legacy 模式：unlit 材质 → prim.unlit=true、isPbr=false；普通材质 unlit=false', async () => {
    const { prims } = await load();
    expect(prims).toHaveLength(2);
    expect(prims[0].unlit).toBe(true);
    expect(prims[0].isPbr).toBe(false);
    expect(prims[0].color.red).toBeCloseTo(0.2, 12);
    expect(prims[0].color.green).toBeCloseTo(0.6, 12);
    expect(prims[0].color.blue).toBeCloseTo(0.9, 12);
    expect(prims[1].unlit).toBe(false);
    expect(prims[1].isPbr).toBe(false);
  });

  it('pbr 模式：unlit 材质仍走 unlit（isPbr=false、不传 PBR 输入 → 不上传辅助贴图 / 不建占位纹理）；普通材质进 PBR', async () => {
    const { prims, textures } = await load('pbr');
    expect(prims).toHaveLength(2);
    // material 0（unlit）：不进 PBR 管线，即使 shadingModel='pbr'
    expect(prims[0].unlit).toBe(true);
    expect(prims[0].isPbr).toBe(false);
    // material 1（普通 PBR）：照常进 PBR
    expect(prims[1].unlit).toBe(false);
    expect(prims[1].isPbr).toBe(true);

    // 辅助贴图只给 material 1 上传：normal 贴图 1 张（tex2）、metallicRoughness 0 张（只有 unlit 材质用到了 tex0）
    expect(count(textures, 'Model.NormalTex')).toBe(1);
    expect(count(textures, 'Model.MetallicRoughnessTex')).toBe(0);
    expect(count(textures, 'Model.OcclusionTex')).toBe(0);
    expect(count(textures, 'Model.EmissiveTex')).toBe(0);
    // PBR 占位纹理只建 1 个（material 1）；unlit 子图元无 PBR 资源
    expect(count(textures, 'Primitive.PbrPlaceholder')).toBe(1);
  });

  it('unlit 材质在 pbr 模式下不带切线缓冲、恒单面（doubleSided 不生效；未传 pbr 输入 → tangents 被忽略，无 TangentVBO 资源）', async () => {
    const { prims } = await load('pbr');
    // material 0 的 glTF 声明了 doubleSided: true，但 unlit 不进 PBR 管线（`buildUnlitPipeline` 恒
    // cullMode 'back'，无双面变体）→ `Primitive.doubleSided` 仍为 false（现状限制，见 docs/guides/pbr.md §7）。
    expect(prims[0].doubleSided).toBe(false);
    expect(prims[0].unlit).toBe(true);
    expect(prims[0].hasTangents).toBe(false);   // unlit：无 PBR 输入
    // material 1 有法线贴图（TANGENT 缺失但 UV 齐全 → loader 自动生成切线）→ PBR 带切线
    expect(prims[1].hasTangents).toBe(true);
  });
});

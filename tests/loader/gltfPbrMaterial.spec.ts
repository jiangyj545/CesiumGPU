/**
 * gltfPbrMaterial.spec.ts – glTF PBR 材质 / 贴图 / 切线解析（T2）。
 *
 * 覆盖：
 *  ① 五类贴图（baseColor / metallicRoughness / normal / occlusion / emissive）按槽位落到
 *     各自字段（用每张图不同的字节长度回查），factors / alphaMode MASK / alphaCutoff /
 *     doubleSided / normalScale / occlusionStrength / emissiveFactor 全部解析；
 *  ② 规范缺省：metallic 1 / roughness 1 / alphaCutoff 0.5 / normalScale 1 /
 *     occlusionStrength 1 / emissiveFactor [0,0,0] / doubleSided false；
 *  ③ 旧无贴图 glb 解析结果逐字节不变（buildMinimalGlb 与三角形往返），且零 warn；
 *  ④ TANGENT 属性原样读入（4 float / 顶点）；缺 TANGENT 但有 normalTexture + UV →
 *     调 generateTangents 生成（单位、⊥法线、w=±1、方向与 UV 一致）；无 UV → 忽略法线
 *     贴图 + warn；
 *  ⑤ texCoord ≠ 0 → 忽略该贴图 + warn 一次（多贴图 / 多次解析不刷屏）；
 *  ⑥ KTX2 优先：KHR_texture_basisu（顶层 source 与 extensions.source 两种写法）产出
 *     *Ktx2 字节而非 ImageBitmap，且算作「有法线贴图」触发切线生成。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { GltfLoader } from '../../src/loader/GltfLoader';
import { buildGlb, buildMinimalGlb, buildKtx2 } from './helpers';

// node 环境没有 createImageBitmap：桩返回带 blob 字节长度的小对象，便于回查「哪张图落到哪个槽位」
const decodedSizes: number[] = [];
function stubImageBitmap(): void {
  vi.stubGlobal('createImageBitmap', async (blob: Blob) => {
    decodedSizes.push(blob.size);
    return { width: 1, height: 1, byteLen: blob.size } as unknown as ImageBitmap;
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  decodedSizes.length = 0;
});

// ── GLB 构造工具 ──────────────────────────────────────────────────────────────

const POS = [0, 0, 0, 1, 0, 0, 0, 1, 0];
const NRM = [0, 0, 1, 0, 0, 1, 0, 0, 1];
const UV  = [0, 0, 1, 0, 0, 1];
/** 每顶点互异（unweld 重排测试要能分辨来源顶点）。 */
const TAN = [1, 0, 0, 1, 0.6, 0.8, 0, 1, 0, 0, 1, -1];
/** 期望值按 f32 落盘比较（loader 产出的是 Float32Array：0.6 → Math.fround(0.6)）。 */
const TAN_F32 = Array.from(new Float32Array(TAN));

function f32(values: number[]): Uint8Array {
  return new Uint8Array(new Float32Array(values).buffer);
}

interface Part { bytes: Uint8Array }

/** 顺序拼 bufferView（4 字节对齐），返回 bin 与 bufferViews 描述。 */
function assemble(parts: Part[]): { bin: Uint8Array; views: Array<Record<string, number>> } {
  const chunks: Uint8Array[] = [];
  const views: Array<Record<string, number>> = [];
  let offset = 0;
  for (const p of parts) {
    const pad = (4 - (offset % 4)) % 4;
    if (pad) { chunks.push(new Uint8Array(pad)); offset += pad; }
    views.push({ buffer: 0, byteOffset: offset, byteLength: p.bytes.length });
    chunks.push(p.bytes);
    offset += p.bytes.length;
  }
  const bin = new Uint8Array(offset);
  let o = 0;
  for (const c of chunks) { bin.set(c, o); o += c.length; }
  return { bin, views };
}

interface PbrGlbOptions {
  /** 贴图图片字节（按 image 索引顺序）；空数组 = 无图片。 */
  imageBytes?: Uint8Array[];
  /** 贴图表（缺省按 imageBytes 一对一生成）；显式给出可测 extensions.source。 */
  textures?: object[];
  material?: object;
  /** 是否带 TEXCOORD_0（缺省 true）。 */
  withUv?: boolean;
  /** 是否带 TANGENT 属性（缺省 false）。 */
  withTangent?: boolean;
  /** 是否带 NORMAL（缺省 true）。 */
  withNormal?: boolean;
  /** 索引顺序（缺省 [0,1,2]；改顺序可测 unweld 重排）。 */
  indexOrder?: number[];
}

/**
 * 单三角形 GLB：accessor 0 = POSITION、1 = NORMAL、2 = TEXCOORD_0、3 = TANGENT（可选）、
 * 然后各图片 bufferView；材质挂在 primitive 上（由 material 选项传入，缺省无材质）。
 */
function buildPbrGlb(opts: PbrGlbOptions = {}): ArrayBuffer {
  const {
    imageBytes = [],
    textures,
    material,
    withUv = true,
    withTangent = false,
    withNormal = true,
    indexOrder = [0, 1, 2],
  } = opts;

  const parts: Part[] = [{ bytes: f32(POS) }];
  const accessors: Array<Record<string, unknown>> = [
    { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' },
  ];
  const attrs: Record<string, number> = { POSITION: 0 };
  if (withNormal) {
    attrs.NORMAL = accessors.length;
    accessors.push({ bufferView: parts.length, componentType: 5126, count: 3, type: 'VEC3' });
    parts.push({ bytes: f32(NRM) });
  }
  if (withUv) {
    attrs.TEXCOORD_0 = accessors.length;
    accessors.push({ bufferView: parts.length, componentType: 5126, count: 3, type: 'VEC2' });
    parts.push({ bytes: f32(UV) });
  }
  if (withTangent) {
    attrs.TANGENT = accessors.length;
    accessors.push({ bufferView: parts.length, componentType: 5126, count: 3, type: 'VEC4' });
    parts.push({ bytes: f32(TAN) });
  }
  // 索引：accessor 最后追加（uint16：0,1,2）
  const indexAccessor = accessors.length;
  const indexView = parts.length;
  parts.push({ bytes: new Uint8Array(new Uint16Array(indexOrder).buffer) });
  accessors.push({ bufferView: indexView, componentType: 5123, count: 3, type: 'SCALAR' });

  const imageViewStart = parts.length;
  for (const bytes of imageBytes) parts.push({ bytes });

  const { bin, views } = assemble(parts);

  const images = imageBytes.map((_, i) => ({
    bufferView: imageViewStart + i,
    mimeType: 'image/png',
  }));
  const textureList = textures ?? imageBytes.map((_, i) => ({ source: i }));

  const primitive: Record<string, unknown> = { attributes: attrs, indices: indexAccessor, mode: 4 };
  if (material !== undefined) primitive.material = 0;

  const json: Record<string, unknown> = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [primitive] }],
    accessors,
    bufferViews: views,
    buffers: [{ byteLength: bin.length }],
  };
  if (images.length > 0) json.images = images;
  if (textureList.length > 0) json.textures = textureList;
  if (material !== undefined) json.materials = [material];

  return buildGlb(json, bin);
}

/** 每张贴图字节长度互异，便于从解码结果反查槽位。 */
const IMG_LEN = { base: 11, mr: 13, normal: 17, occlusion: 19, emissive: 23 } as const;
function fiveImages(): Uint8Array[] {
  return [IMG_LEN.base, IMG_LEN.mr, IMG_LEN.normal, IMG_LEN.occlusion, IMG_LEN.emissive]
    .map((n, i) => new Uint8Array(n).fill(0xA0 + i));
}

const ALL_TEXTURES_MATERIAL = {
  pbrMetallicRoughness: {
    baseColorFactor: [0.4, 0.5, 0.6, 0.8],
    baseColorTexture: { index: 0 },
    metallicFactor: 0.35,
    roughnessFactor: 0.72,
    metallicRoughnessTexture: { index: 1 },
  },
  normalTexture: { index: 2, scale: 1.5 },
  occlusionTexture: { index: 3, strength: 0.6 },
  emissiveTexture: { index: 4 },
  emissiveFactor: [0.1, 0.2, 0.3],
  alphaMode: 'MASK',
  alphaCutoff: 0.3,
  doubleSided: true,
};

type BitmapLike = { byteLen: number };
const bitmapLen = (bmp: ImageBitmap | undefined): number | undefined =>
  (bmp as unknown as BitmapLike | undefined)?.byteLen;

async function firstPrimitive(glb: ArrayBuffer) {
  const model = await GltfLoader.parseGlbBuffer(glb);
  expect(model.primitives).toHaveLength(1);
  return model.primitives[0];
}

// ── ① 五类贴图 + factors ─────────────────────────────────────────────────────

describe('① 五类贴图与 factors', () => {
  it('每张贴图落到各自槽位（按字节长度回查）；MASK / cutoff / doubleSided / 强度全部解析', async () => {
    stubImageBitmap();
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const p = await firstPrimitive(buildPbrGlb({ imageBytes: fiveImages(), material: ALL_TEXTURES_MATERIAL }));
    const mat = p.material;

    expect(mat.baseColorFactor).toEqual([0.4, 0.5, 0.6, 0.8]);
    expect(mat.metallicFactor).toBe(0.35);
    expect(mat.roughnessFactor).toBe(0.72);
    expect(mat.normalScale).toBe(1.5);
    expect(mat.occlusionStrength).toBe(0.6);
    expect(mat.emissiveFactor).toEqual([0.1, 0.2, 0.3]);
    expect(mat.alphaMode).toBe('MASK');
    expect(mat.alphaCutoff).toBe(0.3);
    expect(mat.doubleSided).toBe(true);

    expect(decodedSizes).toHaveLength(5);
    expect(bitmapLen(mat.baseColorTexture)).toBe(IMG_LEN.base);
    expect(bitmapLen(mat.metallicRoughnessTexture)).toBe(IMG_LEN.mr);
    expect(bitmapLen(mat.normalTexture)).toBe(IMG_LEN.normal);
    expect(bitmapLen(mat.occlusionTexture)).toBe(IMG_LEN.occlusion);
    expect(bitmapLen(mat.emissiveTexture)).toBe(IMG_LEN.emissive);
    expect(mat.baseColorKtx2).toBeUndefined();
    expect(mat.normalKtx2).toBeUndefined();

    // 有法线贴图 + UV + 无 TANGENT → 生成 4 float / 顶点的切线
    expect(p.tangents?.length).toBe(3 * 4);
    expect(warn).not.toHaveBeenCalled();
  });
});

// ── ② 规范缺省 ───────────────────────────────────────────────────────────────

describe('② 规范缺省', () => {
  it('空材质：metallic 1 / roughness 1 / cutoff 0.5 / 强度 1 / emissive 0 / OPAQUE / 单面', async () => {
    const p = await firstPrimitive(buildPbrGlb({ material: {} }));
    const mat = p.material;
    expect(mat.baseColorFactor).toEqual([1, 1, 1, 1]);
    expect(mat.metallicFactor).toBe(1);
    expect(mat.roughnessFactor).toBe(1);
    expect(mat.normalScale).toBe(1);
    expect(mat.occlusionStrength).toBe(1);
    expect(mat.emissiveFactor).toEqual([0, 0, 0]);
    expect(mat.alphaMode).toBe('OPAQUE');
    expect(mat.alphaCutoff).toBe(0.5);
    expect(mat.doubleSided).toBe(false);
    expect(p.tangents).toBeUndefined();
  });

  it('primitive 没有材质索引 / 材质表缺失 → 同样的规范缺省', async () => {
    const p = await firstPrimitive(buildPbrGlb());
    expect(p.material.metallicFactor).toBe(1);
    expect(p.material.roughnessFactor).toBe(1);
    expect(p.material.alphaCutoff).toBe(0.5);
  });

  it('alphaMode=MASK 未写 alphaCutoff → 0.5；显式值按原样', async () => {
    const a = await firstPrimitive(buildPbrGlb({ material: { alphaMode: 'MASK' } }));
    expect(a.material.alphaCutoff).toBe(0.5);
    const b = await firstPrimitive(buildPbrGlb({ material: { alphaMode: 'MASK', alphaCutoff: 0.75 } }));
    expect(b.material.alphaCutoff).toBe(0.75);
  });
});

// ── ③ 旧无贴图 glb 逐字节不变 ────────────────────────────────────────────────

describe('③ 旧 glb 零回归', () => {
  it('buildMinimalGlb：顶点 / 索引不变、无切线、零 warn', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const p = await firstPrimitive(buildMinimalGlb());
    expect(p.vertices.length).toBe(8);
    expect(Array.from(p.vertices.subarray(0, 3))).toEqual([0, 0, 0]);
    expect(Array.from(p.vertices.subarray(6, 8))).toEqual([0, 0]);
    expect(p.indices).toEqual(new Uint32Array([0]));
    expect(p.tangents).toBeUndefined();
    expect(Array.from(p.nodeMatrix)).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    expect(warn).not.toHaveBeenCalled();
  });

  it('带 POSITION/NORMAL/UV/索引、无材质的三角形：交错顶点与索引逐值不变', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const p = await firstPrimitive(buildPbrGlb());
    const expected = new Float32Array([
      0, 0, 0, 0, 0, 1, 0, 0,
      1, 0, 0, 0, 0, 1, 1, 0,
      0, 1, 0, 0, 0, 1, 0, 1,
    ]);
    expect(Array.from(p.vertices)).toEqual(Array.from(expected));
    expect(p.indices).toEqual(new Uint32Array([0, 1, 2]));
    expect(p.tangents).toBeUndefined();
    expect(warn).not.toHaveBeenCalled();
  });
});

// ── ④ TANGENT ────────────────────────────────────────────────────────────────

describe('④ 切线', () => {
  it('TANGENT 属性原样读入（4 float / 顶点）', async () => {
    stubImageBitmap();
    const p = await firstPrimitive(buildPbrGlb({ withTangent: true, imageBytes: fiveImages(), material: ALL_TEXTURES_MATERIAL }));
    expect(Array.from(p.tangents!)).toEqual(TAN_F32);
  });

  it('无 NORMAL 触发 unweld：切线按源索引重排到角点顺序', async () => {
    stubImageBitmap();
    const p = await firstPrimitive(buildPbrGlb({
      withNormal: false, withTangent: true, indexOrder: [2, 0, 1],
      imageBytes: fiveImages(), material: ALL_TEXTURES_MATERIAL,
    }));
    expect(p.vertices.length).toBe(3 * 8);
    // 角点顺序 = 索引顺序 (2, 0, 1)：顶点 2 → (0,1,0)、顶点 0 → (0,0,0)、顶点 1 → (1,0,0)
    expect(Array.from(p.vertices.subarray(0, 3))).toEqual([0, 1, 0]);
    expect(Array.from(p.vertices.subarray(8, 11))).toEqual([0, 0, 0]);
    expect(Array.from(p.vertices.subarray(16, 19))).toEqual([1, 0, 0]);
    expect(Array.from(p.tangents!)).toEqual([
      ...TAN_F32.slice(8, 12),
      ...TAN_F32.slice(0, 4),
      ...TAN_F32.slice(4, 8),
    ]);
  });

  it('无 TANGENT + normalTexture + UV → 生成：单位长、⊥法线、w=±1、方向 = +U', async () => {
    stubImageBitmap();
    const p = await firstPrimitive(buildPbrGlb({
      imageBytes: [new Uint8Array(8)],
      material: { normalTexture: { index: 0, scale: 2 } },
    }));
    expect(p.material.normalScale).toBe(2);
    const t = p.tangents!;
    expect(t.length).toBe(3 * 4);
    for (let i = 0; i < 3; i++) {
      const x = t[i * 4], y = t[i * 4 + 1], z = t[i * 4 + 2], w = t[i * 4 + 3];
      expect(Math.hypot(x, y, z)).toBeCloseTo(1, 4);
      expect(Math.abs(z)).toBeLessThan(1e-4);        // ⊥ N = (0,0,1)
      expect(Math.abs(w)).toBeCloseTo(1, 5);
      expect(x).toBeGreaterThan(0.99);                // uv.x 沿 +x 增大 → T = +U
    }
  });

  it('无 TANGENT 且无 UV：忽略法线贴图 + warn，不生成切线', async () => {
    stubImageBitmap();
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const p = await firstPrimitive(buildPbrGlb({
      withUv: false,
      imageBytes: [new Uint8Array(8)],
      material: { normalTexture: { index: 0, scale: 2 } },
    }));
    expect(p.tangents).toBeUndefined();
    expect(p.material.normalTexture).toBeUndefined();
    expect(p.material.normalKtx2).toBeUndefined();
    expect(p.material.normalScale).toBe(1);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(String(warn.mock.calls[0][0])).toContain('normalTexture');
  });
});

// ── ⑤ texCoord ≠ 0 ───────────────────────────────────────────────────────────

describe('⑤ texCoord ≠ 0', () => {
  it('忽略该贴图、强度回缺省、不生成切线；多贴图 / 多次解析只 warn 一次', async () => {
    (GltfLoader as unknown as { _warnedTexCoord: boolean })._warnedTexCoord = false;
    stubImageBitmap();
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const glb = buildPbrGlb({
      imageBytes: fiveImages(),
      material: {
        ...ALL_TEXTURES_MATERIAL,
        pbrMetallicRoughness: {
          ...ALL_TEXTURES_MATERIAL.pbrMetallicRoughness,
          baseColorTexture: { index: 0, texCoord: 1 },
        },
        normalTexture: { index: 2, scale: 1.5, texCoord: 1 },
        emissiveTexture: { index: 4, texCoord: 0 },   // 显式 0 = 支持
      },
    });
    const p = await firstPrimitive(glb);
    await GltfLoader.parseGlbBuffer(glb);
    const mat = p.material;
    expect(mat.baseColorTexture).toBeUndefined();
    expect(mat.normalTexture).toBeUndefined();
    expect(mat.normalScale).toBe(1);
    expect(bitmapLen(mat.metallicRoughnessTexture)).toBe(IMG_LEN.mr);
    expect(bitmapLen(mat.emissiveTexture)).toBe(IMG_LEN.emissive);
    expect(p.tangents).toBeUndefined();
    const texCoordWarns = warn.mock.calls.filter((c) => String(c[0]).includes('texCoord'));
    expect(texCoordWarns).toHaveLength(1);
  });
});

// ── ⑥ KTX2 优先 ──────────────────────────────────────────────────────────────

describe('⑥ KTX2 优先', () => {
  it('KHR_texture_basisu（顶层 source / extensions.source）产出 *Ktx2 字节；法线 KTX2 同样触发切线生成', async () => {
    stubImageBitmap();
    const ktx2A = new Uint8Array(buildKtx2({ width: 4, height: 4 }));
    const ktx2B = new Uint8Array(buildKtx2({ width: 8, height: 8 }));
    const p = await firstPrimitive(buildPbrGlb({
      imageBytes: [ktx2A, ktx2B],
      textures: [
        { source: 0 },                                              // 顶层 source
        { extensions: { KHR_texture_basisu: { source: 1 } } },     // 仅扩展 source
      ],
      material: {
        pbrMetallicRoughness: { baseColorTexture: { index: 0 } },
        normalTexture: { index: 1 },
        emissiveTexture: { index: 1 },
      },
    }));
    const mat = p.material;
    expect(mat.baseColorTexture).toBeUndefined();
    expect(mat.baseColorKtx2).toBeInstanceOf(ArrayBuffer);
    expect(Array.from(new Uint8Array(mat.baseColorKtx2!).slice(0, 4))).toEqual([0xAB, 0x4B, 0x54, 0x58]);
    expect(mat.normalTexture).toBeUndefined();
    expect(mat.normalKtx2).toBeDefined();
    expect(mat.emissiveKtx2).toBe(mat.normalKtx2);   // 同 source → 同一份字节对象
    expect(decodedSizes).toHaveLength(0);              // 没有走 createImageBitmap
    expect(p.tangents?.length).toBe(3 * 4);
  });
});

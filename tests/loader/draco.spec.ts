/**
 * draco.spec.ts – glTF KHR_draco_mesh_compression（T1：Draco 解码）。
 *
 * 夹具全部在测试期用 `draco3dgltf` 自带编码器生成（顺序编码保持顶点顺序 → 逐值可比；
 * EdgeBreaker 会重排顶点 → 按三角形角点属性比较），不依赖外网 / 外部二进制文件。
 *
 * 覆盖：
 *  ① 生命周期：未初始化 → 清晰错误；未配置 wasm 且默认 `?url` 资产在 node 下不可取 →
 *     带 configureDracoDecoder 指引且状态清空可重试；非法配置 → TypeError；
 *     注入 wasmBinary 后 initialize 幂等（并发复用同一 Promise）；加载在途时改配置 →
 *     旧 initialize() 以明确错误拒绝、再次 initialize 按新配置成功；GltfLoader 遇 Draco
 *     图元自动惰性初始化；
 *  ② decodePrimitive 往返：POSITION / NORMAL / TEXCOORD_0 / 面索引逐值一致；EdgeBreaker
 *     顶点重排但三角形角点语义一致；Int32 GENERIC（_BATCHID）按浮点解出整数；
 *  ③ GltfLoader 端到端：Draco 图元（accessor 无 bufferView）→ 交错顶点 / 索引 / batchIds；
 *     无 NORMAL → 平面法线 unweld 流水线（batchIds 随索引重排）；
 *  ④ 红-proof（反例）：压缩载荷截断 / 改 1 字节 / 清头 → 抛错；unique_id 不存在 →
 *     抛错；扩展映射缺 POSITION 且无 fallback accessor → 抛错。
 */
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { GltfLoader } from '../../src/loader/GltfLoader';
import { DracoDecoder, configureDracoDecoder } from '../../src/loader/DracoDecoder';
import { buildGlb, packParts } from './helpers';

const require = createRequire(import.meta.url);

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

// ── 测试期 Draco 编码器（draco3dgltf 包内 encoder 胶水 + wasm）─────────────────

interface DracoInt8ArrayHandle {
  GetValue(index: number): number;
}

interface DracoEncoderModule {
  POSITION: number;
  NORMAL: number;
  TEX_COORD: number;
  GENERIC: number;
  MESH_SEQUENTIAL_ENCODING: number;
  MESH_EDGEBREAKER_ENCODING: number;
  Encoder: new () => {
    SetSpeedOptions(encodingSpeed: number, decodingSpeed: number): void;
    SetEncodingMethod(method: number): void;
    SetAttributeQuantization(attributeType: number, bits: number): void;
    EncodeMeshToDracoBuffer(mesh: unknown, encoded: DracoInt8ArrayHandle): number;
  };
  MeshBuilder: new () => {
    AddFacesToMesh(mesh: unknown, numFaces: number, indices: Uint32Array): void;
    AddFloatAttributeToMesh(mesh: unknown, attributeType: number, count: number, stride: number, data: Float32Array): void;
    AddInt32AttributeToMesh(mesh: unknown, attributeType: number, count: number, stride: number, data: Int32Array): void;
  };
  Mesh: new () => unknown;
  DracoInt8Array: new () => DracoInt8ArrayHandle;
  destroy(object: unknown): void;
}

type DracoModuleFactory = (config: { wasmBinary: Uint8Array }) => Promise<DracoEncoderModule>;

let encoderModule: DracoEncoderModule | null = null;

async function getEncoderModule(): Promise<DracoEncoderModule> {
  if (encoderModule) return encoderModule;
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const factory = require('draco3dgltf/draco_encoder_gltf_nodejs.js') as DracoModuleFactory;
  encoderModule = await factory({
    wasmBinary: readFileSync(require.resolve('draco3dgltf/draco_encoder.wasm')),
  });
  return encoderModule;
}

function getDecoderWasmBinary(): Uint8Array {
  return readFileSync(require.resolve('draco3dgltf/draco_decoder_gltf.wasm'));
}

// ── 网格夹具 ──────────────────────────────────────────────────────────────────

/**
 * 4 顶点 / 2 三角形小网格。位置取 0/1 整数（14 bit 量化后精确还原），
 * 法线取轴对齐单位向量（oct 量化后精确），UV 取 0/1（10 bit 量化后精确）。
 */
const MESH = {
  positions: [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1],
  normals: [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
  uvs: [0, 0, 1, 0, 0, 1, 1, 1],
  batchIds: [0, 1, 2, 3],
  indices: [0, 1, 2, 1, 3, 2],
};

interface DracoTestMesh {
  positions: number[];
  normals?: number[];
  uvs?: number[];
  batchIds?: number[];
  indices: number[];
}

interface EncodedDraco {
  payload: Uint8Array;
  attributes: Record<string, number>;
}

/** 用 Draco 编码器把网格压成 KHR_draco_mesh_compression 载荷；返回载荷与 语义→unique_id。 */
async function encodeDraco(mesh: DracoTestMesh, method: 'sequential' | 'edgebreaker' = 'sequential'): Promise<EncodedDraco> {
  const mod = await getEncoderModule();
  const vertexCount = mesh.positions.length / 3;
  const encoder = new mod.Encoder();
  const builder = new mod.MeshBuilder();
  const dracoMesh = new mod.Mesh();
  const attributes: Record<string, number> = {};
  let nextId = 0;

  builder.AddFacesToMesh(dracoMesh, mesh.indices.length / 3, new Uint32Array(mesh.indices));
  builder.AddFloatAttributeToMesh(dracoMesh, mod.POSITION, vertexCount, 3, new Float32Array(mesh.positions));
  attributes.POSITION = nextId++;
  if (mesh.normals) {
    builder.AddFloatAttributeToMesh(dracoMesh, mod.NORMAL, vertexCount, 3, new Float32Array(mesh.normals));
    attributes.NORMAL = nextId++;
  }
  if (mesh.uvs) {
    builder.AddFloatAttributeToMesh(dracoMesh, mod.TEX_COORD, vertexCount, 2, new Float32Array(mesh.uvs));
    attributes.TEXCOORD_0 = nextId++;
  }
  if (mesh.batchIds) {
    builder.AddInt32AttributeToMesh(dracoMesh, mod.GENERIC, vertexCount, 1, new Int32Array(mesh.batchIds));
    attributes._BATCHID = nextId++;
  }

  encoder.SetSpeedOptions(5, 5);
  encoder.SetAttributeQuantization(mod.POSITION, 14);
  encoder.SetEncodingMethod(method === 'sequential' ? mod.MESH_SEQUENTIAL_ENCODING : mod.MESH_EDGEBREAKER_ENCODING);
  const encoded = new mod.DracoInt8Array();
  const length = encoder.EncodeMeshToDracoBuffer(dracoMesh, encoded);
  if (length <= 0) throw new Error('draco.spec: test fixture encoding failed');
  const payload = new Uint8Array(length);
  for (let i = 0; i < length; i++) payload[i] = encoded.GetValue(i) & 0xff;
  mod.destroy(encoded);
  mod.destroy(encoder);
  mod.destroy(builder);
  mod.destroy(dracoMesh);
  return { payload, attributes };
}

/** 构造带单个 Draco 图元的 GLB：payload 放 bufferView 0，primitive / accessors 由调用方给。 */
function buildDracoGlb(
  payload: Uint8Array,
  primitive: Record<string, unknown>,
  accessors: Array<Record<string, unknown>>,
  extensionsRequired?: string[],
): ArrayBuffer {
  const { bin, views } = packParts([payload]);
  const json: Record<string, unknown> = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [primitive] }],
    accessors,
    bufferViews: [{ buffer: 0, byteOffset: views[0].byteOffset, byteLength: views[0].byteLength }],
    buffers: [{ byteLength: bin.length }],
    extensionsUsed: ['KHR_draco_mesh_compression'],
  };
  if (extensionsRequired) json.extensionsRequired = extensionsRequired;
  return buildGlb(json, bin);
}

/** 与 MESH 对应的 Draco 图元（accessor 只带 count / type，数据在 Draco 流里）。 */
function meshPrimitive(attributes: Record<string, number>): Record<string, unknown> {
  return {
    attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2, _BATCHID: 3 },
    indices: 4,
    mode: 4,
    extensions: { KHR_draco_mesh_compression: { bufferView: 0, attributes } },
  };
}

function meshAccessors(): Array<Record<string, unknown>> {
  return [
    { componentType: 5126, count: 4, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 1] },
    { componentType: 5126, count: 4, type: 'VEC3' },
    { componentType: 5126, count: 4, type: 'VEC2' },
    { componentType: 5126, count: 4, type: 'SCALAR' },
    { componentType: 5123, count: 6, type: 'SCALAR' },
  ];
}

/** 每个三角形的角点属性（循环轮换到字典序最小，保持绕序；再按三角形排序）——对顶点重排不敏感。 */
function triangleCornerSet(
  positions: ArrayLike<number>,
  normals: ArrayLike<number>,
  uvs: ArrayLike<number>,
  indices: ArrayLike<number>,
): string[] {
  const out: string[] = [];
  for (let t = 0; t < indices.length; t += 3) {
    const corners: string[] = [];
    for (let k = 0; k < 3; k++) {
      const v = indices[t + k];
      const p = [positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]].map((x) => Math.round(x * 1000) / 1000);
      const n = [normals[v * 3], normals[v * 3 + 1], normals[v * 3 + 2]].map((x) => Math.round(x * 10) / 10);
      const uv = [uvs[v * 2], uvs[v * 2 + 1]].map((x) => Math.round(x * 1000) / 1000);
      corners.push(`${p.join(',')}|${n.join(',')}|${uv.join(',')}`);
    }
    // 三角形内起点任意（绕序不变）：取三种循环轮换里字典序最小的
    const rotations = [0, 1, 2].map((s) => [0, 1, 2].map((k) => corners[(s + k) % 3]).join(';'));
    out.push(rotations.sort()[0]);
  }
  return out.sort();
}

// ── ① 生命周期与未配置 / 配置错误 ────────────────────────────────────────────

describe('① 生命周期与错误', () => {
  it('未初始化调 decodePrimitive → 抛带 initialize() 指引的清晰错误', () => {
    expect(DracoDecoder.initialized).toBe(false);
    expect(() => DracoDecoder.decodePrimitive(new Uint8Array([1, 2, 3]), { POSITION: 0 }))
      .toThrow(/not initialized.*DracoDecoder\.initialize\(\)/);
  });

  it('configureDracoDecoder 非法参数 → TypeError', () => {
    expect(() => configureDracoDecoder(null as unknown as Record<string, never>)).toThrow(/options/);
    expect(() => configureDracoDecoder({ wasmUrl: 42 as unknown as string })).toThrow(/wasmUrl/);
    expect(() => configureDracoDecoder({ wasmBinary: 'not-bytes' as unknown as ArrayBuffer })).toThrow(/wasmBinary/);
  });

  it('未配置 wasm 且默认 ?url 资产在 node 下取不到 → GltfLoader 报带 configureDracoDecoder 指引的错误（不静默）', async () => {
    configureDracoDecoder({}); // 清空覆盖：回到默认 ?url 资产（vitest/node 下 fetch 相对/file URL 必败）
    const { payload, attributes } = await encodeDraco(MESH, 'sequential');
    const glb = buildDracoGlb(payload, meshPrimitive(attributes), meshAccessors(), ['KHR_draco_mesh_compression']);
    await expect(GltfLoader.parseGlbBuffer(glb)).rejects.toThrow(/configureDracoDecoder\(\{ wasmUrl \}\) or inject bytes with configureDracoDecoder\(\{ wasmBinary \}\)/);
    // 失败后状态清空可重试
    expect(DracoDecoder.initialized).toBe(false);
  });

  it('注入 wasmBinary 后 initialize 成功且幂等（并发调用复用同一 Promise）', async () => {
    configureDracoDecoder({ wasmBinary: getDecoderWasmBinary() });
    await Promise.all([DracoDecoder.initialize(), DracoDecoder.initialize()]);
    await DracoDecoder.initialize();
    expect(DracoDecoder.initialized).toBe(true);
  });

  it('再次 configureDracoDecoder 会重置已加载模块（下一次 initialize 按新配置重新加载）', () => {
    expect(DracoDecoder.initialized).toBe(true);
    configureDracoDecoder({ wasmBinary: getDecoderWasmBinary() });
    expect(DracoDecoder.initialized).toBe(false);
  });

  it('加载在途时 configureDracoDecoder 改配置 → 旧 initialize() 以明确错误拒绝（不装入旧模块），再 initialize 成功', async () => {
    let releaseFetch!: (value: unknown) => void;
    const pending = new Promise((resolve) => { releaseFetch = resolve; });
    const fetchSpy = vi.fn(() => pending);
    vi.stubGlobal('fetch', fetchSpy);

    configureDracoDecoder({ wasmUrl: 'https://example.invalid/draco_decoder_gltf.wasm' });
    const inflight = DracoDecoder.initialize();
    // _loadModule 同步发起 fetch 后才挂起：此刻加载确实在途
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    // 在途期间改配置（注入字节）
    const bytes = getDecoderWasmBinary();
    configureDracoDecoder({ wasmBinary: bytes });
    // 放行旧的 fetch：即使取回 wasm，也因配置代次不符被丢弃并拒绝
    releaseFetch({
      ok: true, status: 200, statusText: 'OK',
      arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    });
    await expect(inflight).rejects.toThrow(/configuration changed during initialization; call initialize\(\) again/);
    expect(DracoDecoder.initialized).toBe(false);

    // 按新配置（wasmBinary）重试成功
    await DracoDecoder.initialize();
    expect(DracoDecoder.initialized).toBe(true);
  });
});

// ── ② decodePrimitive 编解码往返 ─────────────────────────────────────────────

describe('② decodePrimitive 往返（顺序编码，逐值一致）', () => {
  beforeAll(async () => {
    configureDracoDecoder({ wasmBinary: getDecoderWasmBinary() });
    await DracoDecoder.initialize();
  });

  it('POSITION / NORMAL / TEXCOORD_0 / 面索引 / _BATCHID 逐值一致', async () => {
    const { payload, attributes } = await encodeDraco(MESH, 'sequential');
    const decoded = DracoDecoder.decodePrimitive(payload, attributes);
    expect(decoded.numPoints).toBe(4);
    expect(Array.from(decoded.indices)).toEqual(MESH.indices);
    expect(Array.from(decoded.attributes.POSITION)).toEqual(MESH.positions);
    expect(Array.from(decoded.attributes.NORMAL)).toEqual(MESH.normals);
    expect(Array.from(decoded.attributes.TEXCOORD_0)).toEqual(MESH.uvs);
    expect(Array.from(decoded.attributes._BATCHID)).toEqual(MESH.batchIds);
  });

  it('EdgeBreaker（顶点重排）：三角形角点属性集合一致、索引合法', async () => {
    const { payload, attributes } = await encodeDraco(MESH, 'edgebreaker');
    const decoded = DracoDecoder.decodePrimitive(payload, attributes);
    expect(decoded.numPoints).toBe(4);
    expect(decoded.indices.length).toBe(6);
    for (const idx of decoded.indices) expect(idx).toBeLessThan(4);
    expect(triangleCornerSet(
      decoded.attributes.POSITION, decoded.attributes.NORMAL, decoded.attributes.TEXCOORD_0, decoded.indices,
    )).toEqual(triangleCornerSet(MESH.positions, MESH.normals, MESH.uvs, MESH.indices));
  });
});

// ── ③ GltfLoader 端到端 ─────────────────────────────────────────────────────

describe('③ GltfLoader 端到端：Draco 图元进入既有流水线', () => {
  it('交错顶点 / 索引 / batchIds 与源网格一致（accessor 无 bufferView）', async () => {
    const { payload, attributes } = await encodeDraco(MESH, 'sequential');
    const glb = buildDracoGlb(payload, meshPrimitive(attributes), meshAccessors(), ['KHR_draco_mesh_compression']);
    const model = await GltfLoader.parseGlbBuffer(glb);
    expect(model.primitives).toHaveLength(1);
    const p = model.primitives[0];
    expect(p.vertices.length).toBe(4 * 8);
    expect(Array.from(p.indices)).toEqual(MESH.indices);
    expect(Array.from(p.batchIds!)).toEqual([0, 1, 2, 3]);
    // POSITION / UV 精确；NORMAL 经 Draco 量化为近似
    for (let i = 0; i < 4; i++) {
      expect([p.vertices[i * 8], p.vertices[i * 8 + 1], p.vertices[i * 8 + 2]])
        .toEqual(MESH.positions.slice(i * 3, i * 3 + 3));
      expect(p.vertices[i * 8 + 3]).toBeCloseTo(MESH.normals[i * 3], 3);
      expect(p.vertices[i * 8 + 4]).toBeCloseTo(MESH.normals[i * 3 + 1], 3);
      expect(p.vertices[i * 8 + 5]).toBeCloseTo(MESH.normals[i * 3 + 2], 3);
      expect(p.vertices[i * 8 + 6]).toBeCloseTo(MESH.uvs[i * 2], 3);
      expect(p.vertices[i * 8 + 7]).toBeCloseTo(MESH.uvs[i * 2 + 1], 3);
    }
  });

  it('无 NORMAL → unweld 平面法线路径；batchIds 随索引重排（Draco 压缩的索引网格同样走通）', async () => {
    const noNormal: DracoTestMesh = {
      positions: MESH.positions,
      uvs: MESH.uvs,
      batchIds: MESH.batchIds,
      indices: MESH.indices,
    };
    const { payload, attributes } = await encodeDraco(noNormal, 'sequential');
    expect(attributes.NORMAL).toBeUndefined();
    const primitive = {
      attributes: { POSITION: 0, TEXCOORD_0: 1, _BATCHID: 2 },
      indices: 3,
      mode: 4,
      extensions: { KHR_draco_mesh_compression: { bufferView: 0, attributes } },
    };
    const accessors = [
      { componentType: 5126, count: 4, type: 'VEC3' },
      { componentType: 5126, count: 4, type: 'VEC2' },
      { componentType: 5126, count: 4, type: 'SCALAR' },
      { componentType: 5123, count: 6, type: 'SCALAR' },
    ];
    const glb = buildDracoGlb(payload, primitive, accessors, ['KHR_draco_mesh_compression']);
    const model = await GltfLoader.parseGlbBuffer(glb);
    const p = model.primitives[0];
    // unweld：每三角形独立 3 顶点 → 6 顶点 × 8 float，索引变为顺序索引
    expect(p.vertices.length).toBe(6 * 8);
    expect(Array.from(p.indices)).toEqual([0, 1, 2, 3, 4, 5]);
    // batchIds 按源索引重排：[0,1,2, 1,3,2]
    expect(Array.from(p.batchIds!)).toEqual([0, 1, 2, 1, 3, 2]);
    // 首个三角形 (0,0,0)-(1,0,0)-(0,1,0) 的平面法线 = +Z（叉积精确）
    expect([p.vertices[3], p.vertices[4], p.vertices[5]]).toEqual([0, 0, 1]);
  });
});

// ── ④ 红-proof 反例 ─────────────────────────────────────────────────────────

describe('④ 红-proof：损坏载荷 / 非法映射显式失败', () => {
  it('压缩载荷改 1 字节（byte 12）→ DecodeBufferToMesh 失败并抛错', async () => {
    const { payload, attributes } = await encodeDraco(MESH, 'sequential');
    const corrupt = payload.slice();
    corrupt[12] ^= 0xff;
    const glb = buildDracoGlb(corrupt, meshPrimitive(attributes), meshAccessors(), ['KHR_draco_mesh_compression']);
    await expect(GltfLoader.parseGlbBuffer(glb)).rejects.toThrow(/DracoDecoder: DecodeBufferToMesh failed/);
  });

  it('压缩载荷截掉末尾 8 字节 → 抛错（截到 8 字节 → 几何类型非法）', async () => {
    const { payload, attributes } = await encodeDraco(MESH, 'sequential');
    const truncated = payload.slice(0, payload.length - 8);
    const glbA = buildDracoGlb(truncated, meshPrimitive(attributes), meshAccessors(), ['KHR_draco_mesh_compression']);
    await expect(GltfLoader.parseGlbBuffer(glbA)).rejects.toThrow(/DracoDecoder: DecodeBufferToMesh failed/);

    const tiny = payload.slice(0, 8);
    const glbB = buildDracoGlb(tiny, meshPrimitive(attributes), meshAccessors(), ['KHR_draco_mesh_compression']);
    await expect(GltfLoader.parseGlbBuffer(glbB)).rejects.toThrow(/DracoDecoder: corrupt or unsupported Draco payload/);
  });

  it('扩展 attributes 映射里的 unique_id 在 Draco 网格中不存在 → 抛错列出语义与 id', async () => {
    const { payload, attributes } = await encodeDraco(MESH, 'sequential');
    const broken = { ...attributes, NORMAL: 9 };
    expect(() => DracoDecoder.decodePrimitive(payload, broken)).toThrow(/attribute "NORMAL" \(unique_id 9\)/);
  });

  it('扩展映射缺 POSITION 且 POSITION accessor 无数据 → 抛错（不静默成全 0 顶点）', async () => {
    const { payload, attributes } = await encodeDraco(MESH, 'sequential');
    const { POSITION: _drop, ...rest } = attributes;
    void _drop;
    const glb = buildDracoGlb(payload, meshPrimitive(rest), meshAccessors(), ['KHR_draco_mesh_compression']);
    await expect(GltfLoader.parseGlbBuffer(glb)).rejects.toThrow(/no POSITION entry in its Draco attributes/);
  });
});


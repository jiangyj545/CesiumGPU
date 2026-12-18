/**
 * meshopt.spec.ts – EXT_meshopt_compression（T1：BufferViewReader + GltfLoader）。
 *
 * 夹具在测试期用 `meshoptimizer/encoder` 生成（包内自带、零外网/外部文件依赖）。
 * 规范形态（与 gltfpack 输出一致）：压缩流在 buffer 0（GLB 内嵌 BIN），bufferView 顶层
 * `buffer` 指向无 uri 的 fallback buffer 1，`extensions.EXT_meshopt_compression.buffer`
 * 指向真正的压缩数据 buffer 0。
 *
 * 覆盖：
 *  ① readBufferView：未压缩返回子视图 + byteStride；越界 / 缺失 bufferView 抛错；
 *  ② ATTRIBUTES（无 filter 与 OCTAHEDRAL 两种）：顶点字节一致；OCTAHEDRAL + normalized
 *     BYTE VEC4 法线（真实 gltfpack 形态）解出单位法线并被 NORMAL 语义按 VEC3 读取；
 *  ③ TRIANGLES 索引：解码后三角形集合与绕序一致（meshopt 允许重排三角形 / 轮换起点）；
 *  ④ 红-proof：未知 mode / filter、损坏载荷、错误步长、扩展越界、非法字段（小数偏移 /
 *     非安全整数 / count×byteStride 超 2^31−1）→ 全部显式报错。
 */
import { beforeAll, describe, expect, it } from 'vitest';
import { MeshoptDecoder } from 'meshoptimizer/decoder';
import { MeshoptEncoder } from 'meshoptimizer/encoder';
import { GltfLoader } from '../../src/loader/GltfLoader';
import { readBufferView } from '../../src/loader/BufferViewReader';
import { buildGlb, f32Bytes, packParts, u32Bytes } from './helpers';

const POSITIONS = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1];
const INDICES = [0, 1, 2, 1, 3, 2];
/** 4 个单位法线（轴对齐 → oct 8 bit 编码误差 ~1/127），每顶点 4 float（xyz + 填充）。 */
const NORMALS4 = [
  0, 0, 1, 0,
  0, 1, 0, 0,
  1, 0, 0, 0,
  0, 0, -1, 0,
];

beforeAll(async () => {
  await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready]);
});

// ── GLB 夹具构造 ──────────────────────────────────────────────────────────────

interface MeshoptViewSpec {
  /** 未压缩字节数（fallback buffer 声明长度）。 */
  uncompressedLength: number;
  byteStride: number;
  count: number;
  mode: string;
  filter?: string;
  compressed: Uint8Array;
}

/**
 * 构造单 primitive 的 meshopt GLB：压缩流顺序拼进 buffer 0（内嵌 BIN），
 * 每个 bufferView 通过 EXT_meshopt_compression 指向 buffer 0 的对应区间。
 */
function buildMeshoptGlb(
  specs: MeshoptViewSpec[],
  accessors: Array<Record<string, unknown>>,
  primitive: Record<string, unknown>,
): ArrayBuffer {
  const { bin, views } = packParts(specs.map((s) => s.compressed));
  const fallbackLength = specs.reduce((sum, s) => sum + s.uncompressedLength, 0);
  const bufferViews = specs.map((spec, i) => ({
    buffer: 1,
    byteOffset: 0,
    byteLength: spec.uncompressedLength,
    byteStride: spec.byteStride,
    extensions: {
      EXT_meshopt_compression: {
        buffer: 0,
        byteOffset: views[i].byteOffset,
        byteLength: views[i].byteLength,
        byteStride: spec.byteStride,
        count: spec.count,
        mode: spec.mode,
        ...(spec.filter !== undefined ? { filter: spec.filter } : {}),
      },
    },
  }));
  const json = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [primitive] }],
    accessors,
    bufferViews,
    buffers: [{ byteLength: bin.length }, { byteLength: fallbackLength }],
    extensionsUsed: ['EXT_meshopt_compression'],
    extensionsRequired: ['EXT_meshopt_compression'],
  };
  return buildGlb(json, bin);
}

/** 位置属性（ATTRIBUTES，无 filter）。 */
function compressedPositions(): MeshoptViewSpec {
  const raw = f32Bytes(POSITIONS);
  return {
    uncompressedLength: raw.length,
    byteStride: 12,
    count: 4,
    mode: 'ATTRIBUTES',
    compressed: MeshoptEncoder.encodeGltfBuffer(raw, 4, 12, 'ATTRIBUTES'),
  };
}

/** 索引（TRIANGLES，uint32）。 */
function compressedIndices(indices: number[] = INDICES): MeshoptViewSpec {
  const raw = u32Bytes(indices);
  return {
    uncompressedLength: raw.length,
    byteStride: 4,
    count: indices.length,
    mode: 'TRIANGLES',
    compressed: MeshoptEncoder.encodeGltfBuffer(raw, indices.length, 4, 'TRIANGLES'),
  };
}

/** OCTAHEDRAL 过滤的 8 bit 法线（每顶点 4 字节 int8，accessor 为 VEC4 normalized BYTE）。 */
function compressedOctNormals(normals: number[] = NORMALS4): MeshoptViewSpec {
  const oct = MeshoptEncoder.encodeFilterOct(new Float32Array(normals), 4, 4, 8);
  return {
    uncompressedLength: oct.length,
    byteStride: 4,
    count: 4,
    mode: 'ATTRIBUTES',
    filter: 'OCTAHEDRAL',
    compressed: MeshoptEncoder.encodeGltfBuffer(oct, 4, 4, 'ATTRIBUTES'),
  };
}

// ── ① readBufferView（未压缩路径）─────────────────────────────────────────────

describe('① readBufferView 未压缩路径与越界校验', () => {
  it('返回源 buffer 的子视图（零拷贝）、透传 byteStride', async () => {
    const { bin, views } = packParts([f32Bytes([1, 2, 3, 4])]);
    const json = {
      buffers: [{ byteLength: bin.length }],
      bufferViews: [{ buffer: 0, byteOffset: views[0].byteOffset, byteLength: 16, byteStride: 16 }],
    };
    const data = await readBufferView(json, [bin.buffer], 0);
    expect(data.byteStride).toBe(16);
    expect(data.bytes.byteOffset).toBe(bin.byteOffset + views[0].byteOffset);
    expect(Array.from(new Float32Array(data.bytes.buffer, data.bytes.byteOffset, 4))).toEqual([1, 2, 3, 4]);
  });

  it('bufferView 越界 → 抛错；bufferView 不存在 → 抛错', async () => {
    const { bin } = packParts([f32Bytes([1, 2, 3, 4])]);
    const json = {
      buffers: [{ byteLength: bin.length }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: 16 },
        { buffer: 0, byteOffset: 8, byteLength: 16 }, // 8 + 16 > 16
        { buffer: 3, byteOffset: 0, byteLength: 4 },  // buffer 3 不存在
      ],
    };
    await expect(readBufferView(json, [bin.buffer], 0)).resolves.toBeDefined();
    await expect(readBufferView(json, [bin.buffer], 1)).rejects.toThrow(/bufferView 1 read out of bounds/);
    await expect(readBufferView(json, [bin.buffer], 2)).rejects.toThrow(/references missing buffer 3/);
    await expect(readBufferView(json, [bin.buffer], 9)).rejects.toThrow(/bufferView 9 does not exist/);
  });

  it('字段校验：小数 byteOffset / 负 byteLength / 非正整数 byteStride → 明确错误（不静默截断）', async () => {
    const buffer = new ArrayBuffer(16);
    const jsonFor = (bv: Record<string, unknown>) => ({
      buffers: [{ byteLength: 16 }],
      bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 4, ...bv }],
    });
    await expect(readBufferView(jsonFor({ byteOffset: 0.5 }), [buffer], 0))
      .rejects.toThrow(/invalid byteOffset \/ byteLength/);
    await expect(readBufferView(jsonFor({ byteLength: -4 }), [buffer], 0))
      .rejects.toThrow(/invalid byteOffset \/ byteLength/);
    await expect(readBufferView(jsonFor({ byteStride: 0 }), [buffer], 0))
      .rejects.toThrow(/invalid byteStride 0/);
    await expect(readBufferView(jsonFor({ byteStride: 2.5 }), [buffer], 0))
      .rejects.toThrow(/invalid byteStride 2\.5/);
  });
});

// ── ② ATTRIBUTES ─────────────────────────────────────────────────────────────

describe('② EXT_meshopt_compression ATTRIBUTES', () => {
  it('无 filter：POSITION 逐字节一致；非索引图元按顺序生成索引', async () => {
    const glb = buildMeshoptGlb(
      [compressedPositions()],
      [{ bufferView: 0, componentType: 5126, count: 4, type: 'VEC3' }],
      { attributes: { POSITION: 0 }, mode: 4 },
    );
    const model = await GltfLoader.parseGlbBuffer(glb);
    expect(model.primitives).toHaveLength(1);
    const p = model.primitives[0];
    expect(p.vertices.length).toBe(4 * 8);
    for (let i = 0; i < 4; i++) {
      expect([p.vertices[i * 8], p.vertices[i * 8 + 1], p.vertices[i * 8 + 2]])
        .toEqual(POSITIONS.slice(i * 3, i * 3 + 3));
    }
    expect(Array.from(p.indices)).toEqual([0, 1, 2, 3]);
  });

  it('OCTAHEDRAL filter + normalized BYTE VEC4 法线（真实 gltfpack 形态）→ 解出单位法线并按 VEC3 读取', async () => {
    const glb = buildMeshoptGlb(
      [compressedPositions(), compressedOctNormals()],
      [
        { bufferView: 0, componentType: 5126, count: 4, type: 'VEC3' },
        { bufferView: 1, componentType: 5120, normalized: true, count: 4, type: 'VEC4' },
      ],
      { attributes: { POSITION: 0, NORMAL: 1 }, mode: 4 },
    );
    const model = await GltfLoader.parseGlbBuffer(glb);
    const p = model.primitives[0];
    expect(p.vertices.length).toBe(4 * 8);
    const expected: Array<[number, number, number]> = [[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, -1]];
    for (let i = 0; i < 4; i++) {
      const n = [p.vertices[i * 8 + 3], p.vertices[i * 8 + 4], p.vertices[i * 8 + 5]];
      expect(Math.hypot(n[0], n[1], n[2])).toBeCloseTo(1, 2);
      for (let k = 0; k < 3; k++) expect(n[k]).toBeCloseTo(expected[i][k], 2);
    }
    // 无 UV accessor → 0
    expect([p.vertices[6], p.vertices[7]]).toEqual([0, 0]);
  });
});

// ── ③ TRIANGLES 索引 ─────────────────────────────────────────────────────────

/** 三角形集合规范化（轮换到最小下标开头以保持绕序；三角形按字典序排序）。 */
function normalizedTriangles(indices: ArrayLike<number>): number[][] {
  const out: number[][] = [];
  for (let t = 0; t < indices.length; t += 3) {
    const tri = [indices[t], indices[t + 1], indices[t + 2]];
    let min = 0;
    for (let k = 1; k < 3; k++) if (tri[k] < tri[min]) min = k;
    out.push([tri[min], tri[(min + 1) % 3], tri[(min + 2) % 3]]);
  }
  out.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  return out;
}

describe('③ EXT_meshopt_compression TRIANGLES 索引', () => {
  it('解码后三角形集合 / 绕序与源索引一致（meshopt 可重排三角形并轮换起点）', async () => {
    // 带 NORMAL：避免无 NORMAL 时的 unweld 把索引换成顺序索引
    const glb = buildMeshoptGlb(
      [compressedPositions(), compressedOctNormals(), compressedIndices()],
      [
        { bufferView: 0, componentType: 5126, count: 4, type: 'VEC3' },
        { bufferView: 1, componentType: 5120, normalized: true, count: 4, type: 'VEC4' },
        { bufferView: 2, componentType: 5125, count: 6, type: 'SCALAR' },
      ],
      { attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, mode: 4 },
    );
    const model = await GltfLoader.parseGlbBuffer(glb);
    const p = model.primitives[0];
    expect(p.vertices.length).toBe(4 * 8);
    expect(p.indices.length).toBe(6);
    for (const idx of p.indices) expect(idx).toBeLessThan(4);
    expect(normalizedTriangles(p.indices)).toEqual(normalizedTriangles(INDICES));
  });
});

// ── ④ 红-proof 反例 ─────────────────────────────────────────────────────────

const POSITION_ONLY_ACCESSORS = [{ bufferView: 0, componentType: 5126, count: 4, type: 'VEC3' }];
const POSITION_ONLY_PRIMITIVE = { attributes: { POSITION: 0 }, mode: 4 };

describe('④ 红-proof：非法 mode / filter / 损坏载荷 / 步长不符 / 越界全部显式报错', () => {
  it('未知 mode → 抛错（meshopt 自身对未知 mode 只会 TypeError）', async () => {
    const spec = { ...compressedPositions(), mode: 'BOGUS' };
    const glb = buildMeshoptGlb([spec], POSITION_ONLY_ACCESSORS, POSITION_ONLY_PRIMITIVE);
    await expect(GltfLoader.parseGlbBuffer(glb)).rejects.toThrow(/unsupported mode "BOGUS"/);
  });

  it('未知 filter → 抛错（meshopt 对未知 filter 会静默不过滤，这里必须拒绝）', async () => {
    const spec = { ...compressedPositions(), filter: 'BOGUS' };
    const glb = buildMeshoptGlb([spec], POSITION_ONLY_ACCESSORS, POSITION_ONLY_PRIMITIVE);
    await expect(GltfLoader.parseGlbBuffer(glb)).rejects.toThrow(/unsupported filter "BOGUS"/);
  });

  it('压缩载荷改 1 字节 → Malformed buffer data（不静默给错数据）', async () => {
    const spec = compressedPositions();
    const corrupt = spec.compressed.slice();
    corrupt[Math.floor(corrupt.length / 2)] ^= 0xff;
    const glb = buildMeshoptGlb([{ ...spec, compressed: corrupt }], POSITION_ONLY_ACCESSORS, POSITION_ONLY_PRIMITIVE);
    await expect(GltfLoader.parseGlbBuffer(glb)).rejects.toThrow(/Malformed buffer data/);
  });

  it('声明的 byteStride 与编码不符 → Malformed buffer data', async () => {
    const spec = { ...compressedPositions(), byteStride: 8 };
    const glb = buildMeshoptGlb([spec], POSITION_ONLY_ACCESSORS, POSITION_ONLY_PRIMITIVE);
    await expect(GltfLoader.parseGlbBuffer(glb)).rejects.toThrow(/Malformed buffer data/);
  });

  it('扩展声明的压缩区间超出源 buffer → 越界错误', async () => {
    const spec = compressedPositions();
    const json = {
      buffers: [{ byteLength: 8 }],
      bufferViews: [{
        buffer: 1,
        byteOffset: 0,
        byteLength: 48,
        byteStride: 12,
        extensions: {
          EXT_meshopt_compression: {
            buffer: 0, byteOffset: 0, byteLength: spec.compressed.length, byteStride: 12, count: 4, mode: 'ATTRIBUTES',
          },
        },
      }],
    };
    await expect(readBufferView(json, [new ArrayBuffer(8)], 0))
      .rejects.toThrow(/EXT_meshopt_compression read out of bounds/);
  });

  it('扩展字段校验：小数 byteOffset / 非安全整数 count → invalid fields；count×byteStride 超 2^31−1 → 明确错误', async () => {
    const jsonFor = (ext: Record<string, unknown>) => ({
      buffers: [{ byteLength: 16 }],
      bufferViews: [{
        buffer: 1,
        byteOffset: 0,
        byteLength: 48,
        byteStride: 12,
        extensions: {
          EXT_meshopt_compression: { buffer: 0, byteOffset: 0, byteLength: 8, byteStride: 12, count: 4, mode: 'ATTRIBUTES', ...ext },
        },
      }],
    });
    const buffer = new ArrayBuffer(16);
    await expect(readBufferView(jsonFor({ byteOffset: 0.5 }), [buffer], 0))
      .rejects.toThrow(/EXT_meshopt_compression has invalid fields/);
    await expect(readBufferView(jsonFor({ count: 1e30 }), [buffer], 0))
      .rejects.toThrow(/EXT_meshopt_compression has invalid fields/);
    // count × byteStride = 4,096,000,000 > 2^31−1：不是原生 RangeError / 分配失败，而是明确错误
    await expect(readBufferView(jsonFor({ count: 1_000_000, byteStride: 4096 }), [buffer], 0))
      .rejects.toThrow(/decoded size 4096000000 bytes .* exceeds the supported maximum 2147483647 bytes/);
  });
});

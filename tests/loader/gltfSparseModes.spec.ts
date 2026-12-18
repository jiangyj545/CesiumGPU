/**
 * gltfSparseModes.spec.ts – sparse accessor / TRIANGLE_STRIP·FAN / KHR_mesh_quantization（T1）。
 *
 * 全部用手工夹具（packParts 拼 BIN，accessor 显式声明），零外网 / 零外部文件。
 *
 * 覆盖：
 *  ① sparse accessor：基底 bufferView + 覆盖；基底缺省（零填充）+ 覆盖；indices 的
 *     UBYTE / USHORT / UINT 三种 componentType；normalized 的 sparse 值反量化；
 *  ② 索引 accessor 的 sparse 覆盖；
 *  ③ TRIANGLE_STRIP（mode 5）/ TRIANGLE_FAN（mode 6）→ 三角形列表（奇偶翻转保持朝向、
 *     退化三角形跳过；无 NORMAL 时进入 unweld 平面法线路径）；
 *  ④ KHR_mesh_quantization：required 放行零 warn；SHORT 位置 / normalized USHORT UV 按浮点读；
 *  ⑤ 红-proof：sparse 下标越界 / indices·values 越界 / indices.componentType 非法 → 显式报错；
 *     不支持的模式（LINES）仍 warn + skip。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { GltfLoader } from '../../src/loader/GltfLoader';
import { buildGlb, f32Bytes, i16Bytes, packParts, u8Bytes, u16Bytes, u32Bytes } from './helpers';

afterEach(() => {
  vi.restoreAllMocks();
});

/**
 * 构造 GLB：parts[i] 即 bufferView i 的字节（4 字节对齐）；
 * json.bufferViews[i] 里给的 byteOffset / byteLength / byteStride 覆盖缺省值（用于越界反例）。
 */
function buildGlbFromParts(parts: Uint8Array[], json: Record<string, unknown>): ArrayBuffer {
  const { bin, views } = packParts(parts);
  const overrides = (json.bufferViews as Array<Record<string, unknown>> | undefined) ?? [];
  const bufferViews = parts.map((_, i) => ({
    buffer: 0,
    byteOffset: views[i].byteOffset,
    byteLength: views[i].byteLength,
    ...overrides[i],
  }));
  return buildGlb({ ...json, bufferViews, buffers: [{ byteLength: bin.length }] }, bin);
}

function singlePrimitiveJson(primitive: Record<string, unknown>, accessors: Array<Record<string, unknown>>, extensions?: string[]): Record<string, unknown> {
  return {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [primitive] }],
    accessors,
    ...(extensions ? { extensionsUsed: extensions, extensionsRequired: extensions } : {}),
  };
}

const POSITION_ONLY = { attributes: { POSITION: 0 }, mode: 4 };
const F32 = 5126;

/** 取前 n 个顶点的位置三元组。 */
function positionsOf(vertices: Float32Array, n: number): number[][] {
  const out: number[][] = [];
  for (let i = 0; i < n; i++) out.push(Array.from(vertices.subarray(i * 8, i * 8 + 3)));
  return out;
}

// ── ① sparse accessor（POSITION / TEXCOORD_0）────────────────────────────────

describe('① sparse accessor：基底 + 覆盖 / 零填充 + 覆盖', () => {
  it('POSITION 基底 bufferView 3 顶点，sparse 覆盖 2 个（UBYTE indices）', async () => {
    const glb = buildGlbFromParts(
      [
        f32Bytes([0, 0, 0, 1, 0, 0, 0, 1, 0]),
        u8Bytes([1, 2]),
        f32Bytes([0.5, 0.5, 0.5, 0.25, 0.75, 1]),
      ],
      singlePrimitiveJson(POSITION_ONLY, [{
        bufferView: 0, componentType: F32, count: 3, type: 'VEC3',
        sparse: { count: 2, indices: { bufferView: 1, componentType: 5121 }, values: { bufferView: 2 } },
      }]),
    );
    const p = (await GltfLoader.parseGlbBuffer(glb)).primitives[0];
    expect(positionsOf(p.vertices, 3)).toEqual([[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.75, 1]]);
  });

  it('基底缺省（无 bufferView）→ 零填充后覆盖；TEXCOORD_0 sparse 用 USHORT indices + byteOffset', async () => {
    const glb = buildGlbFromParts(
      [
        u8Bytes([0, 1, 2]),
        f32Bytes([1, 0, 0, 0, 1, 0, 0, 0, 1]),
        new Uint8Array(2), // 填充：values 从 byteOffset 2 开始
        u16Bytes([99, 0, 2]), // indices bufferView：前 2 字节是垃圾，byteOffset 2 起
        f32Bytes([0.25, 0.75, 1, 0]),
      ],
      singlePrimitiveJson(
        { attributes: { POSITION: 0, TEXCOORD_0: 1 }, mode: 4 },
        [
          {
            componentType: F32, count: 3, type: 'VEC3',
            sparse: { count: 3, indices: { bufferView: 0, componentType: 5121 }, values: { bufferView: 1 } },
          },
          {
            componentType: F32, count: 3, type: 'VEC2',
            sparse: {
              count: 2,
              indices: { bufferView: 3, byteOffset: 2, componentType: 5123 },
              values: { bufferView: 4 },
            },
          },
        ],
      ),
    );
    const p = (await GltfLoader.parseGlbBuffer(glb)).primitives[0];
    expect(positionsOf(p.vertices, 3)).toEqual([[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    expect([p.vertices[6], p.vertices[7]]).toEqual([0.25, 0.75]); // 顶点 0 被覆盖
    expect([p.vertices[14], p.vertices[15]]).toEqual([0, 0]);     // 顶点 1 未覆盖 → 0
    expect([p.vertices[22], p.vertices[23]]).toEqual([1, 0]);      // 顶点 2 被覆盖
  });

  it('normalized UBYTE sparse 值 → 反量化（128/255, 1）', async () => {
    const glb = buildGlbFromParts(
      [f32Bytes([0, 0, 0]), u8Bytes([0]), u8Bytes([128, 255])],
      singlePrimitiveJson(
        { attributes: { POSITION: 0, TEXCOORD_0: 1 }, mode: 4 },
        [
          { bufferView: 0, componentType: F32, count: 1, type: 'VEC3' },
          {
            componentType: 5121, normalized: true, count: 1, type: 'VEC2',
            sparse: { count: 1, indices: { bufferView: 1, componentType: 5121 }, values: { bufferView: 2 } },
          },
        ],
      ),
    );
    const p = (await GltfLoader.parseGlbBuffer(glb)).primitives[0];
    expect(p.vertices[6]).toBeCloseTo(128 / 255, 6);
    expect(p.vertices[7]).toBe(1);
  });
});

// ── ② 索引 accessor 的 sparse 覆盖 ───────────────────────────────────────────

describe('② 索引 accessor 的 sparse 覆盖（indices.componentType 三种）', () => {
  const cases: Array<[string, number, (values: number[]) => Uint8Array]> = [
    ['UBYTE', 5121, u8Bytes],
    ['USHORT', 5123, u16Bytes],
    ['UINT', 5125, u32Bytes],
  ];
  for (const [name, componentType, bytes] of cases) {
    it(`indices=${name}：基底 [0,1,2,0,2,3] 第 5 个元素覆盖为 1 → [0,1,2,0,1,3]`, async () => {
      const glb = buildGlbFromParts(
        [
          f32Bytes([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]),
          f32Bytes([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
          u16Bytes([0, 1, 2, 0, 2, 3]),
          bytes([4]),
          u16Bytes([1]),
        ],
        singlePrimitiveJson(
          { attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, mode: 4 },
          [
            { bufferView: 0, componentType: F32, count: 4, type: 'VEC3' },
            { bufferView: 1, componentType: F32, count: 4, type: 'VEC3' },
            {
              bufferView: 2, componentType: 5123, count: 6, type: 'SCALAR',
              sparse: { count: 1, indices: { bufferView: 3, componentType }, values: { bufferView: 4 } },
            },
          ],
        ),
      );
      const p = (await GltfLoader.parseGlbBuffer(glb)).primitives[0];
      expect(Array.from(p.indices)).toEqual([0, 1, 2, 0, 1, 3]);
      expect(p.vertices.length).toBe(4 * 8); // 有 NORMAL → 不 unweld
    });
  }
});

// ── ③ TRIANGLE_STRIP / TRIANGLE_FAN ─────────────────────────────────────────

describe('③ TRIANGLE_STRIP / TRIANGLE_FAN → 三角形列表', () => {
  const QUAD_POS = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0];
  const QUAD_NRM = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1];
  const quadPosNormal = [
    { bufferView: 0, componentType: F32, count: 4, type: 'VEC3' },
    { bufferView: 1, componentType: F32, count: 4, type: 'VEC3' },
  ];

  it('非索引 TRIANGLE_STRIP（4 顶点，有 NORMAL）→ [0,1,2, 2,1,3]（奇数位翻转绕序保持朝向）', async () => {
    const glb = buildGlbFromParts(
      [f32Bytes(QUAD_POS), f32Bytes(QUAD_NRM)],
      singlePrimitiveJson({ attributes: { POSITION: 0, NORMAL: 1 }, mode: 5 }, quadPosNormal),
    );
    const p = (await GltfLoader.parseGlbBuffer(glb)).primitives[0];
    expect(p.vertices.length).toBe(4 * 8); // 有 NORMAL → 顶点顺序不变
    expect(Array.from(p.indices)).toEqual([0, 1, 2, 2, 1, 3]);
  });

  it('索引 TRIANGLE_STRIP 含退化三角形 → 跳过： [0,0,1,2] → [1,0,2]', async () => {
    const glb = buildGlbFromParts(
      [f32Bytes([0, 0, 0, 1, 0, 0, 0, 1, 0]), f32Bytes([0, 0, 1, 0, 0, 1, 0, 0, 1]), u16Bytes([0, 0, 1, 2])],
      singlePrimitiveJson(
        { attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, mode: 5 },
        [
          { bufferView: 0, componentType: F32, count: 3, type: 'VEC3' },
          { bufferView: 1, componentType: F32, count: 3, type: 'VEC3' },
          { bufferView: 2, componentType: 5123, count: 4, type: 'SCALAR' },
        ],
      ),
    );
    const p = (await GltfLoader.parseGlbBuffer(glb)).primitives[0];
    expect(Array.from(p.indices)).toEqual([1, 0, 2]);
  });

  it('非索引 TRIANGLE_FAN（4 顶点，有 NORMAL）→ [0,1,2, 0,2,3]', async () => {
    const glb = buildGlbFromParts(
      [f32Bytes(QUAD_POS), f32Bytes(QUAD_NRM)],
      singlePrimitiveJson({ attributes: { POSITION: 0, NORMAL: 1 }, mode: 6 }, quadPosNormal),
    );
    const p = (await GltfLoader.parseGlbBuffer(glb)).primitives[0];
    expect(Array.from(p.indices)).toEqual([0, 1, 2, 0, 2, 3]);
  });

  it('无 NORMAL 的 strip → 仍走 unweld 平面法线路径（6 顶点 / 顺序索引 / 平面法线 +Z）', async () => {
    const glb = buildGlbFromParts(
      [f32Bytes(QUAD_POS)],
      singlePrimitiveJson(
        { attributes: { POSITION: 0 }, mode: 5 },
        [{ bufferView: 0, componentType: F32, count: 4, type: 'VEC3' }],
      ),
    );
    const p = (await GltfLoader.parseGlbBuffer(glb)).primitives[0];
    expect(p.vertices.length).toBe(6 * 8);
    expect(Array.from(p.indices)).toEqual([0, 1, 2, 3, 4, 5]);
    // 叉积可能产出 -0（合法的零分量；vitest 的 toEqual 对 ±0 严格）→ 断言前把 ±0 归一化为 0
    const zeroNormalized = (v: number): number => (v === 0 ? 0 : v);
    for (let i = 0; i < 6; i++) {
      const n = [p.vertices[i * 8 + 3], p.vertices[i * 8 + 4], p.vertices[i * 8 + 5]].map(zeroNormalized);
      expect(n).toEqual([0, 0, 1]);
    }
  });

  it('不支持的模式（LINES=1）→ console.warn + 跳过（不出 primitive）', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const glb = buildGlbFromParts(
      [f32Bytes(QUAD_POS)],
      singlePrimitiveJson(
        { attributes: { POSITION: 0 }, mode: 1 },
        [{ bufferView: 0, componentType: F32, count: 4, type: 'VEC3' }],
      ),
    );
    const model = await GltfLoader.parseGlbBuffer(glb);
    expect(model.primitives).toHaveLength(0);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(String(warn.mock.calls[0][0])).toContain('unsupported primitive mode 1');
  });
});

// ── ④ KHR_mesh_quantization ──────────────────────────────────────────────────

describe('④ KHR_mesh_quantization', () => {
  it('extensionsRequired 放行且零 warn；SHORT 位置 / normalized USHORT UV 按浮点读', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const glb = buildGlbFromParts(
      [
        i16Bytes([0, 0, 0, 100, 0, 0, 0, 200, 0]),   // SHORT 非归一化位置
        u16Bytes([0, 0, 65535, 0, 0, 65535]),        // USHORT normalized UV
        f32Bytes([0, 0, 1, 0, 0, 1, 0, 0, 1]),       // NORMAL（避免 unweld）
      ],
      singlePrimitiveJson(
        { attributes: { POSITION: 0, TEXCOORD_0: 1, NORMAL: 2 }, mode: 4 },
        [
          { bufferView: 0, componentType: 5122, count: 3, type: 'VEC3' },
          { bufferView: 1, componentType: 5123, normalized: true, count: 3, type: 'VEC2' },
          { bufferView: 2, componentType: F32, count: 3, type: 'VEC3' },
        ],
        ['KHR_mesh_quantization'],
      ),
    );
    const p = (await GltfLoader.parseGlbBuffer(glb)).primitives[0];
    expect(positionsOf(p.vertices, 3)).toEqual([[0, 0, 0], [100, 0, 0], [0, 200, 0]]);
    expect([p.vertices[6], p.vertices[7]]).toEqual([0, 0]);
    expect([p.vertices[14], p.vertices[15]]).toEqual([1, 0]);
    expect([p.vertices[22], p.vertices[23]]).toEqual([0, 1]);
    expect(warn).not.toHaveBeenCalled();
  });
});

// ── ⑤ 红-proof 反例 ─────────────────────────────────────────────────────────

describe('⑤ 红-proof：sparse 越界 / 非法字段显式报错', () => {
  const baseParts = () => [f32Bytes([0, 0, 0, 1, 0, 0, 0, 1, 0]), u8Bytes([0, 1]), f32Bytes([9, 9, 9, 8, 8, 8])];

  it('sparse 覆盖下标 >= accessor.count → 抛错', async () => {
    const glb = buildGlbFromParts(
      [f32Bytes([0, 0, 0, 1, 0, 0, 0, 1, 0]), u8Bytes([5]), f32Bytes([9, 9, 9])],
      singlePrimitiveJson(POSITION_ONLY, [{
        bufferView: 0, componentType: F32, count: 3, type: 'VEC3',
        sparse: { count: 1, indices: { bufferView: 1, componentType: 5121 }, values: { bufferView: 2 } },
      }]),
    );
    await expect(GltfLoader.parseGlbBuffer(glb)).rejects.toThrow(/sparse index 5 out of range \(accessor count 3\)/);
  });

  it('sparse indices bufferView 不够长 → 抛越界错', async () => {
    const glb = buildGlbFromParts(
      baseParts(),
      {
        ...singlePrimitiveJson(POSITION_ONLY, [{
          bufferView: 0, componentType: F32, count: 3, type: 'VEC3',
          sparse: { count: 2, indices: { bufferView: 1, componentType: 5121 }, values: { bufferView: 2 } },
        }]),
        bufferViews: [{}, { byteLength: 1 }, {}],
      },
    );
    await expect(GltfLoader.parseGlbBuffer(glb)).rejects.toThrow(/sparse indices read out of bounds/);
  });

  it('sparse.indices.componentType = FLOAT(5126) → 抛错', async () => {
    const glb = buildGlbFromParts(
      baseParts(),
      singlePrimitiveJson(POSITION_ONLY, [{
        bufferView: 0, componentType: F32, count: 3, type: 'VEC3',
        sparse: { count: 1, indices: { bufferView: 1, componentType: 5126 }, values: { bufferView: 2 } },
      }]),
    );
    await expect(GltfLoader.parseGlbBuffer(glb)).rejects.toThrow(/sparse\.indices\.componentType 5126 is not UBYTE\/USHORT\/UINT/);
  });

  it('sparse values bufferView 不够长 → 抛越界错', async () => {
    const glb = buildGlbFromParts(
      baseParts(),
      {
        ...singlePrimitiveJson(POSITION_ONLY, [{
          bufferView: 0, componentType: F32, count: 3, type: 'VEC3',
          sparse: { count: 1, indices: { bufferView: 1, componentType: 5121 }, values: { bufferView: 2 } },
        }]),
        bufferViews: [{}, {}, { byteLength: 8 }], // 1 × VEC3 float 需要 12 字节
      },
    );
    await expect(GltfLoader.parseGlbBuffer(glb)).rejects.toThrow(/sparse values read out of bounds/);
  });
});

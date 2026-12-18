/**
 * subtreeDecoder.spec.ts – 隐式瓦片子树（二进制 `subt` / JSON）解码单测。
 *
 * 规范依据（CesiumGS/3d-tiles `specification/ImplicitTiling/README.adoc` 与 3D Metadata「Booleans」，
 * 2026-12-18 核实）：
 * - 二进制头 24 字节：magic `'subt'`（u32 小端 0x74627573）/ **version u32 = 1**（字节 4–7；设计稿的
 *   u8+features u8 与规范不符）/ JSON 长度 u64（8–15）/ 二进制长度 u64（16–23）；JSON 用 0x20 补齐 8 字节；
 * - 位流字节内 **LSB 先**：第 i 位 = `(bytes[i >> 3] >> (i & 7)) & 1`；
 * - tile/content 位长 = (N^subtreeLevels − 1)/(N − 1)，childSubtree 位长 = N^subtreeLevels；
 * - `buffers[0]` 无 uri → 子树二进制块（internal buffer）；外链 buffer 通过 options.externalBuffers 传入；
 * - 全部夹具为手工合成字节 / JSON，不依赖外部二进制文件。
 */
import { describe, expect, it } from 'vitest';
import { decodeSubtree } from '../../src/tileset/SubtreeDecoder';
import { availabilityIndex, mortonIndex } from '../../src/tileset/ImplicitTiling';

const text = (s: string): Uint8Array => new TextEncoder().encode(s);

/** 按 LSB 先打包位数组成字节（3D Metadata Booleans）。 */
function packBits(bits: number[]): Uint8Array {
  const out = new Uint8Array(Math.ceil(bits.length / 8));
  bits.forEach((bit, i) => {
    if (bit) out[i >> 3] |= 1 << (i & 7);
  });
  return out;
}

interface SubtreeOpts {
  magic?: string;
  version?: number;
  jsonByteLengthOverride?: number;
  binaryByteLengthOverride?: number;
  /** 不写 binary 长度（高位测试用） */
  binaryLengthHighWord?: number;
}

/** 拼一个二进制子树：24B 头 + 空格补齐 8 的 JSON + 0 填充 8 的二进制块。 */
function buildSubtreeBinary(json: object, binary?: Uint8Array, opts: SubtreeOpts = {}): Uint8Array {
  const jsonRaw = text(JSON.stringify(json));
  const jsonLen = jsonRaw.length + ((8 - (jsonRaw.length % 8)) % 8); // 头 24B 已 8 对齐
  const binaryRaw = binary ?? new Uint8Array(0);
  const binLen = binaryRaw.length + ((8 - (binaryRaw.length % 8)) % 8);
  const total = 24 + jsonLen + binLen;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  out.set(text(opts.magic ?? 'subt'), 0);
  view.setUint32(4, opts.version ?? 1, true);
  view.setUint32(8, opts.jsonByteLengthOverride ?? jsonLen, true);
  view.setUint32(12, 0, true);
  view.setUint32(16, opts.binaryByteLengthOverride ?? binLen, true);
  view.setUint32(20, opts.binaryLengthHighWord ?? 0, true);
  out.set(jsonRaw, 24);
  out.fill(0x20, 24 + jsonRaw.length, 24 + jsonLen);
  out.set(binaryRaw, 24 + jsonLen);
  return out;
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

describe('SubtreeDecoder 两层四叉树（QUADTREE, subtreeLevels = 2）', () => {
  // tile/content 位长 = (4^2−1)/3 = 5；childSubtree 位长 = 4^2 = 16
  const contentBits = packBits([1, 0, 1, 1, 0]); // 字节 0b00001101 = 13，LSB 先
  const childBits = packBits([
    0, 0, 0, 0, 0, 1, 0, 0, // 位 5
    0, 0, 0, 0, 1, 0, 0, 0, // 位 12
  ]);
  const binary = new Uint8Array(16);
  binary.set(contentBits, 0);
  binary.set(childBits, 8);
  const json = {
    buffers: [{ byteLength: 16 }], // 无 uri → internal buffer（子树二进制块）
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 1 },
      { buffer: 0, byteOffset: 8, byteLength: 2 },
    ],
    tileAvailability: { constant: 1 },
    contentAvailability: [{ bitstream: 0, availableCount: 3 }],
    childSubtreeAvailability: { bitstream: 1, availableCount: 2 },
  };
  const options = { subdivisionScheme: 'QUADTREE' as const, subtreeLevels: 2 };

  it('tileAvailability 常量、content / childSubtree 位流：位序 LSB 先与索引逐位正确', () => {
    const subtree = decodeSubtree(toArrayBuffer(buildSubtreeBinary(json, binary)), options);

    expect(subtree.tileAvailability.constant).toBe(true);
    expect(subtree.tileAvailability.bitstream).toBeNull();
    expect(subtree.tileAvailability.lengthBits).toBe(5);
    expect(subtree.tileAvailability.availableCount).toBe(5);
    for (let i = 0; i < 5; i++) expect(subtree.tileAvailability.isAvailable(i)).toBe(true);

    expect(subtree.contentAvailability).toHaveLength(1);
    const content = subtree.contentAvailability[0];
    expect(content.constant).toBeNull();
    expect(content.bitstream).toBeInstanceOf(Uint8Array);
    expect(content.lengthBits).toBe(5);
    expect(content.availableCount).toBe(3);
    expect(Array.from(content.bitstream!)).toEqual([13]);
    const pattern = [0, 1, 2, 3, 4].map((i) => content.isAvailable(i));
    expect(pattern).toEqual([true, false, true, true, false]);
    // 与 ImplicitTiling 的层偏移 + 莫顿下标对齐：level1：(0,0)→1、(1,0)→2、(0,1)→3、(1,1)→4
    expect(content.isAvailable(availabilityIndex({ level: 1, x: 1, y: 0 }, 'QUADTREE'))).toBe(true);
    expect(content.isAvailable(availabilityIndex({ level: 1, x: 0, y: 1 }, 'QUADTREE'))).toBe(true);
    expect(content.isAvailable(availabilityIndex({ level: 1, x: 0, y: 0 }, 'QUADTREE'))).toBe(false);
    expect(content.isAvailable(availabilityIndex({ level: 1, x: 1, y: 1 }, 'QUADTREE'))).toBe(false);

    const child = subtree.childSubtreeAvailability;
    expect(child.constant).toBeNull();
    expect(child.lengthBits).toBe(16);
    expect(child.availableCount).toBe(2);
    const childTrue = [];
    for (let i = 0; i < 16; i++) if (child.isAvailable(i)) childTrue.push(i);
    expect(childTrue).toEqual([5, 12]);
    expect(child.isAvailable(mortonIndex(3, 0))).toBe(true); // 位 5 → 子树根 (3,0)
    expect(child.isAvailable(mortonIndex(2, 2))).toBe(true); // 位 12 → 子树根 (2,2)

    expect(subtree.buffers).toEqual([{ uri: null, byteLength: 16 }]);
    expect(subtree.bufferViews).toEqual([
      { buffer: 0, byteOffset: 0, byteLength: 1 },
      { buffer: 0, byteOffset: 8, byteLength: 2 },
    ]);
    expect(subtree.extensionsRequired).toEqual([]);
  });

  it('越界下标 → 抛错（常量与位流两种形式都校验）', () => {
    const subtree = decodeSubtree(toArrayBuffer(buildSubtreeBinary(json, binary)), options);
    expect(() => subtree.tileAvailability.isAvailable(5)).toThrow(/out of range/);
    expect(() => subtree.contentAvailability[0].isAvailable(-1)).toThrow(/out of range/);
    expect(() => subtree.childSubtreeAvailability.isAvailable(16)).toThrow(/out of range/);
  });
});

describe('SubtreeDecoder 两层八叉树（OCTREE, subtreeLevels = 2）+ 多内容', () => {
  // tile/content 位长 = (8^2−1)/7 = 9；childSubtree 位长 = 8^2 = 64
  // 可用瓦片：level0 根(位0) + level1 子序号 0、3、7（位 1、4、8）
  const tileBits = new Uint8Array(2);
  [0, 1, 4, 8].forEach((i) => { tileBits[i >> 3] |= 1 << (i & 7); });
  const json = {
    buffers: [{ byteLength: 8 }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 2 }],
    tileAvailability: { bitstream: 0, availableCount: 4 },
    contentAvailability: [{ constant: 1 }, { constant: 0 }],
    childSubtreeAvailability: { constant: 0 },
  };
  const options = { subdivisionScheme: 'OCTREE' as const, subtreeLevels: 2 };

  it('8 叉莫顿位（三轴交织）与 contentAvailability 多内容层', () => {
    const subtree = decodeSubtree(toArrayBuffer(buildSubtreeBinary(json, tileBits)), options);
    const tile = subtree.tileAvailability;
    expect(tile.lengthBits).toBe(9);
    expect(tile.availableCount).toBe(4);
    expect(Array.from({ length: 9 }, (_, i) => tile.isAvailable(i))).toEqual([
      true, true, false, false, true, false, false, false, true,
    ]);

    // 坐标 ↔ 位下标：(level1, x,y,z) → levelOffset(1) + interleaveBits(x,y,z)
    expect(tile.isAvailable(availabilityIndex({ level: 0, x: 0, y: 0, z: 0 }, 'OCTREE'))).toBe(true);
    expect(tile.isAvailable(availabilityIndex({ level: 1, x: 0, y: 0, z: 0 }, 'OCTREE'))).toBe(true);  // morton 0 → 1
    expect(tile.isAvailable(availabilityIndex({ level: 1, x: 1, y: 0, z: 0 }, 'OCTREE'))).toBe(false); // morton 1 → 2
    expect(tile.isAvailable(availabilityIndex({ level: 1, x: 0, y: 1, z: 0 }, 'OCTREE'))).toBe(false); // morton 2 → 3
    expect(tile.isAvailable(availabilityIndex({ level: 1, x: 1, y: 1, z: 0 }, 'OCTREE'))).toBe(true);  // morton 3 → 4
    expect(tile.isAvailable(availabilityIndex({ level: 1, x: 1, y: 1, z: 1 }, 'OCTREE'))).toBe(true);  // morton 7 → 8

    expect(subtree.contentAvailability).toHaveLength(2);
    expect(subtree.contentAvailability[0].constant).toBe(true);
    expect(subtree.contentAvailability[0].availableCount).toBe(9);
    expect(subtree.contentAvailability[0].isAvailable(8)).toBe(true);
    expect(subtree.contentAvailability[1].constant).toBe(false);
    expect(subtree.contentAvailability[1].availableCount).toBe(0);
    expect(subtree.contentAvailability[1].isAvailable(0)).toBe(false);

    const child = subtree.childSubtreeAvailability;
    expect(child.constant).toBe(false);
    expect(child.lengthBits).toBe(64);
    expect(child.isAvailable(63)).toBe(false);
  });
});

describe('SubtreeDecoder JSON 格式与外部 buffer', () => {
  const contentBits = packBits([1, 0, 1, 1, 0]);
  const options = { subdivisionScheme: 'QUADTREE' as const, subtreeLevels: 2 };

  it('纯 JSON 子树文件 + options.externalBuffers；availableCount 缺省由位流统计', () => {
    const json = {
      buffers: [{ uri: 'avail.bin', byteLength: 8 }],
      bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 1 }],
      tileAvailability: { constant: 1 },
      contentAvailability: [{ bitstream: 0 }],
      childSubtreeAvailability: { constant: 1 },
    };
    const file = text(JSON.stringify(json));
    const subtree = decodeSubtree(toArrayBuffer(file), { ...options, externalBuffers: { 'avail.bin': contentBits } });
    expect(subtree.buffers).toEqual([{ uri: 'avail.bin', byteLength: 8 }]);
    expect(subtree.contentAvailability[0].availableCount).toBe(3);
    expect(subtree.contentAvailability[0].isAvailable(0)).toBe(true);
    expect(subtree.contentAvailability[0].isAvailable(1)).toBe(false);
    expect(subtree.childSubtreeAvailability.constant).toBe(true);
    expect(subtree.childSubtreeAvailability.lengthBits).toBe(16);
  });

  it('缺外部 buffer → 抛错点名 uri；旧 schema 的 bufferView 字段兼容', () => {
    const json = {
      buffers: [{ uri: 'avail.bin', byteLength: 8 }],
      bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 1 }],
      tileAvailability: { constant: 1 },
      contentAvailability: [{ bufferView: 0 }],
      childSubtreeAvailability: { constant: 1 },
    };
    expect(() => decodeSubtree(toArrayBuffer(text(JSON.stringify(json))), options)).toThrow(
      /external buffer "avail\.bin"/
    );
    const ok = decodeSubtree(toArrayBuffer(text(JSON.stringify(json))), {
      ...options,
      externalBuffers: { 'avail.bin': contentBits },
    });
    expect(ok.contentAvailability[0].isAvailable(2)).toBe(true);
  });

  it('contentAvailability 缺省 → 空数组；单对象写法兼容为一个内容层', () => {
    const noContent = decodeSubtree(
      toArrayBuffer(buildSubtreeBinary({ tileAvailability: { constant: 1 }, childSubtreeAvailability: { constant: 1 } })),
      options
    );
    expect(noContent.contentAvailability).toEqual([]);

    const single = decodeSubtree(
      toArrayBuffer(
        buildSubtreeBinary({
          tileAvailability: { constant: 1 },
          contentAvailability: { constant: 1 }, // 旧 schema 单对象
          childSubtreeAvailability: { constant: 0 },
        })
      ),
      options
    );
    expect(single.contentAvailability).toHaveLength(1);
    expect(single.contentAvailability[0].constant).toBe(true);
  });
});

describe('SubtreeDecoder 严格错误处理（反例）', () => {
  const options = { subdivisionScheme: 'QUADTREE' as const, subtreeLevels: 2 };
  const minimalJson = { tileAvailability: { constant: 1 }, childSubtreeAvailability: { constant: 0 } };

  it('坏 magic / 版本不符 / buffer 过小 / 长度越界 / u64 溢出 → 抛错', () => {
    expect(() =>
      decodeSubtree(toArrayBuffer(buildSubtreeBinary(minimalJson, undefined, { magic: 'xxxx' })), options)
    ).toThrow(/bad magic "xxxx"/);
    expect(() =>
      decodeSubtree(toArrayBuffer(buildSubtreeBinary(minimalJson, undefined, { version: 2 })), options)
    ).toThrow(/unsupported subtree version 2/);
    expect(() => decodeSubtree(toArrayBuffer(text('subt')), options)).toThrow(/too small/);
    expect(() =>
      decodeSubtree(toArrayBuffer(buildSubtreeBinary(minimalJson, undefined, { jsonByteLengthOverride: 9999 })), options)
    ).toThrow(/out of range/);
    expect(() =>
      decodeSubtree(toArrayBuffer(buildSubtreeBinary(minimalJson, undefined, { jsonByteLengthOverride: 0 })), options)
    ).toThrow(/json 0B/);
    // u64 高字 2^21 → 2^21·2^32 = 2^53 超出安全整数
    expect(() =>
      decodeSubtree(
        toArrayBuffer(buildSubtreeBinary(minimalJson, undefined, { binaryLengthHighWord: 2097152 })),
        options
      )
    ).toThrow(/binary byte length .* exceeds safe integer range/);
  });

  it('缺必填可用性 / 常量非法 / 位流不足 / bufferView 越界 → 抛错', () => {
    expect(() =>
      decodeSubtree(toArrayBuffer(buildSubtreeBinary({ childSubtreeAvailability: { constant: 0 } })), options)
    ).toThrow(/tileAvailability is required/);
    expect(() =>
      decodeSubtree(toArrayBuffer(buildSubtreeBinary({ tileAvailability: { constant: 1 } })), options)
    ).toThrow(/childSubtreeAvailability is required/);

    expect(() =>
      decodeSubtree(
        toArrayBuffer(buildSubtreeBinary({ tileAvailability: { constant: 2 }, childSubtreeAvailability: { constant: 0 } })),
        options
      )
    ).toThrow(/constant must be 0 or 1/);
    expect(() =>
      decodeSubtree(
        toArrayBuffer(
          buildSubtreeBinary({
            buffers: [{ byteLength: 8 }],
            bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 1 }],
            tileAvailability: { constant: 1, bitstream: 0 },
            childSubtreeAvailability: { constant: 0 },
          })
        ),
        options
      )
    ).toThrow(/must not define both constant and bitstream/);
    expect(() =>
      decodeSubtree(
        toArrayBuffer(buildSubtreeBinary({ tileAvailability: {}, childSubtreeAvailability: { constant: 0 } })),
        options
      )
    ).toThrow(/must define constant \(0\/1\) or bitstream/);

    // 16 位 childSubtree 位流只给了 1 字节
    expect(() =>
      decodeSubtree(
        toArrayBuffer(
          buildSubtreeBinary(
            {
              buffers: [{ byteLength: 8 }],
              bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 1 }],
              tileAvailability: { constant: 1 },
              childSubtreeAvailability: { bitstream: 0 },
            },
            new Uint8Array(8)
          )
        ),
        options
      )
    ).toThrow(/needs 2B for 16 bits/);

    expect(() =>
      decodeSubtree(
        toArrayBuffer(
          buildSubtreeBinary({
            tileAvailability: { bitstream: 5 },
            childSubtreeAvailability: { constant: 0 },
          })
        ),
        options
      )
    ).toThrow(/references bufferView 5, but only 0 are defined/);

    // bufferView 越出 buffer 实际大小
    expect(() =>
      decodeSubtree(
        toArrayBuffer(
          buildSubtreeBinary(
            {
              buffers: [{ byteLength: 8 }],
              bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 64 }],
              tileAvailability: { bitstream: 0 },
              childSubtreeAvailability: { constant: 0 },
            },
            new Uint8Array(8)
          )
        ),
        options
      )
    ).toThrow(/exceeds buffer size 8/);

    expect(() =>
      decodeSubtree(
        toArrayBuffer(
          buildSubtreeBinary({
            tileAvailability: { constant: 1, availableCount: 99 },
            childSubtreeAvailability: { constant: 0 },
          })
        ),
        options
      )
    ).toThrow(/availableCount 99 out of range/);
  });

  it('未知 extensionsRequired / 无二进制块却引用内部 buffer / 非首 buffer 无 uri / data URI → 抛错', () => {
    expect(() =>
      decodeSubtree(
        toArrayBuffer(
          buildSubtreeBinary({
            ...minimalJson,
            extensionsRequired: ['3DTILES_metadata'],
          })
        ),
        options
      )
    ).toThrow(/unsupported required extension\(s\): 3DTILES_metadata/);

    expect(() =>
      decodeSubtree(
        toArrayBuffer(
          buildSubtreeBinary({
            buffers: [{ byteLength: 0 }],
            bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 1 }],
            tileAvailability: { bitstream: 0 },
            childSubtreeAvailability: { constant: 0 },
          })
        ),
        options
      )
    ).toThrow(/no binary chunk/);

    expect(() =>
      decodeSubtree(
        toArrayBuffer(
          buildSubtreeBinary({
            buffers: [{ uri: 'a.bin', byteLength: 8 }, { byteLength: 8 }],
            ...minimalJson,
          })
        ),
        options
      )
    ).toThrow(/only the first buffer may be the internal buffer/);

    expect(() =>
      decodeSubtree(
        toArrayBuffer(
          buildSubtreeBinary({
            buffers: [{ uri: 'data:application/octet-stream;base64,AAAA', byteLength: 4 }],
            bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 1 }],
            tileAvailability: { bitstream: 0 },
            childSubtreeAvailability: { constant: 0 },
          })
        ),
        options
      )
    ).toThrow(/data URI/);
  });

  it('非法 options → 抛错', () => {
    const bytes = toArrayBuffer(buildSubtreeBinary(minimalJson));
    expect(() =>
      decodeSubtree(bytes, { subdivisionScheme: 'BINARY' as unknown as 'QUADTREE', subtreeLevels: 2 })
    ).toThrow(/subdivisionScheme/);
    expect(() => decodeSubtree(bytes, { subdivisionScheme: 'QUADTREE', subtreeLevels: 0 })).toThrow(
      /subtreeLevels must be a positive integer/
    );
  });
});

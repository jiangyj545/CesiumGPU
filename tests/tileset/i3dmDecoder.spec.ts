/**
 * i3dmDecoder.spec.ts – i3dm 32 字节头 / gltfFormat / 实例 TRS / 量化位置 / 朝向四元数 / 批次表单测。
 *
 * 规范依据（CesiumGS/3d-tiles `specification/TileFormats/Instanced3DModel/README.adoc`，2026-12-18 核实）：
 * - 头部 32 字节 = magic('i3dm')/version/byteLength/ftJsonLen/ftBinLen/btJsonLen/btBinLen/gltfFormat（8×u32）；
 * - **gltfFormat 0 = URI 字符串（外链，尾部空格 0x20 补须去掉），1 = 内嵌 GLB**（设计稿写反，以规范为准）；
 * - 内嵌 GLB 取长度按 GLB 头 byteLength，不含尾部填充（规范原文）；
 * - 朝向：x→NORMAL_RIGHT、y→NORMAL_UP、z→right×up；NORMAL_UP/NORMAL_RIGHT 成对必需，OCT32P 成对必需，
 *   高精度 NORMAL_* 优先；规范无 ROTATION 语义；
 * - 批次表行数 = 实例数（数据若给非标准 BATCH_LENGTH 以它为准）；
 * - 全部夹具为手工合成字节 + tests/loader/helpers 的最小 GLB，不依赖外部二进制文件。
 */
import { describe, expect, it } from 'vitest';
import { parseI3dm } from '../../src/tileset/I3dmDecoder';
import { GltfLoader } from '../../src/loader/GltfLoader';
import { buildMinimalGlb } from '../loader/helpers';

const I3DM_MAGIC = 0x6d643369; // 'i3dm' 小端（字节 i 3 d m）

function alignPad(startOffset: number, length: number): number {
  return (8 - ((startOffset + length) % 8)) % 8;
}

function toBytes(data: Uint8Array | ArrayBuffer | undefined): Uint8Array {
  if (!data) return new Uint8Array(0);
  return data instanceof ArrayBuffer ? new Uint8Array(data) : data;
}

const f32 = (values: number[]): Uint8Array => new Uint8Array(new Float32Array(values).buffer);
const u16 = (values: number[]): Uint8Array => new Uint8Array(new Uint16Array(values).buffer);

interface I3dmParts {
  featureTableJson: object;
  featureTableBin?: Uint8Array | ArrayBuffer;
  batchTableJson?: object;
  batchTableBin?: Uint8Array | ArrayBuffer;
  /** gltfFormat 0：外链 URI（自动空格补齐）。 */
  gltfUri?: string;
  /** gltfFormat 1：内嵌 GLB。 */
  glb?: ArrayBuffer;
  /** GLB 之后追加的尾部填充字节（验证按 GLB 头长度截取）。 */
  glbTrailing?: number;
  /** 原样放入 glTF 字段的字节（负例）。 */
  rawGltf?: Uint8Array;
  gltfFormatOverride?: number;
  version?: number;
  magic?: number;
  byteLengthOverride?: number;
}

/** 按规范拼一个 i3dm：32B 头 + 对齐的表段 + glTF 字段（URI 空格补齐 / GLB 原样）。 */
function buildI3dm(parts: I3dmParts): ArrayBuffer {
  const ftJsonRaw = new TextEncoder().encode(JSON.stringify(parts.featureTableJson));
  const ftJsonLen = ftJsonRaw.length + alignPad(32, ftJsonRaw.length);
  const ftBin = toBytes(parts.featureTableBin);
  const btJsonRaw = parts.batchTableJson
    ? new TextEncoder().encode(JSON.stringify(parts.batchTableJson))
    : new Uint8Array(0);
  const btJsonPad = btJsonRaw.length > 0 ? alignPad(32 + ftJsonLen + ftBin.length, btJsonRaw.length) : 0;
  const btJsonLen = btJsonRaw.length + btJsonPad;
  const btBin = toBytes(parts.batchTableBin);
  const gltfStart = 32 + ftJsonLen + ftBin.length + btJsonLen + btBin.length;

  let gltfPayload: Uint8Array;
  let gltfFormat: number;
  if (parts.rawGltf) {
    gltfPayload = parts.rawGltf;
    gltfFormat = parts.gltfFormatOverride ?? 1;
  } else if (parts.glb) {
    gltfPayload = new Uint8Array(parts.glb);
    gltfFormat = parts.gltfFormatOverride ?? 1;
  } else {
    const uri = new TextEncoder().encode(parts.gltfUri ?? '');
    const pad = alignPad(gltfStart, uri.length);
    gltfPayload = new Uint8Array(uri.length + pad);
    gltfPayload.set(uri, 0);
    gltfPayload.fill(0x20, uri.length); // URI 用空格 0x20 补齐对齐
    gltfFormat = parts.gltfFormatOverride ?? 0;
  }
  const trailing = parts.glbTrailing ?? 0;
  const total = gltfStart + gltfPayload.length + trailing;
  const out = new ArrayBuffer(total);
  const view = new DataView(out);
  const bytes = new Uint8Array(out);
  view.setUint32(0, parts.magic ?? I3DM_MAGIC, true);
  view.setUint32(4, parts.version ?? 1, true);
  view.setUint32(8, parts.byteLengthOverride ?? total, true);
  view.setUint32(12, ftJsonLen, true);
  view.setUint32(16, ftBin.length, true);
  view.setUint32(20, btJsonLen, true);
  view.setUint32(24, btBin.length, true);
  view.setUint32(28, gltfFormat, true);
  let off = 32;
  bytes.set(ftJsonRaw, off); off += ftJsonRaw.length;
  bytes.fill(0x20, off, off + alignPad(32, ftJsonRaw.length)); off += alignPad(32, ftJsonRaw.length);
  bytes.set(ftBin, off); off += ftBin.length;
  bytes.set(btJsonRaw, off); off += btJsonRaw.length;
  if (btJsonRaw.length > 0) { bytes.fill(0x20, off, off + btJsonPad); off += btJsonPad; }
  bytes.set(btBin, off); off += btBin.length;
  bytes.set(gltfPayload, off);
  return out;
}

describe('I3dmDecoder glTF 字段（gltfFormat 0 = URI / 1 = GLB）', () => {
  it('gltfFormat 1：内嵌 GLB 切片按 GLB 头 byteLength 截取（不含尾部填充），可交 GltfLoader 解析', async () => {
    const glb = buildMinimalGlb();
    const tile = parseI3dm(
      buildI3dm({
        featureTableJson: { INSTANCES_LENGTH: 4, POSITION: { byteOffset: 0 } },
        featureTableBin: f32([0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1]),
        glb,
        glbTrailing: 8,
      })
    );
    expect(tile.gltfFormat).toBe(1);
    expect(tile.gltfUri).toBeNull();
    expect(tile.glb).not.toBeNull();
    expect(tile.glb!.byteLength).toBe(glb.byteLength); // 尾部 8B 填充被剔除
    expect(Array.from(tile.positions)).toEqual([0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1]);
    // 无 RTC_CENTER：localPositions 与 positions 是同一数组引用
    expect(tile.localPositions).toBe(tile.positions);
    expect(tile.localPositions.length).toBe(12);
    const parsed = await GltfLoader.parseGlbBuffer(tile.glb!);
    expect(parsed.primitives.length).toBe(1);
  });

  it('gltfFormat 0：外链 URI 去掉尾部 0x20 补齐空格', () => {
    const tile = parseI3dm(
      buildI3dm({
        featureTableJson: { INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 } },
        featureTableBin: f32([5, 6, 7]),
        gltfUri: 'models/tree.glb',
      })
    );
    expect(tile.gltfFormat).toBe(0);
    expect(tile.gltfUri).toBe('models/tree.glb');
    expect(tile.glb).toBeNull();
  });

  it('gltfFormat 2 / GLB magic 错 / GLB 长度越界 / URI 空 → 抛错', () => {
    expect(() =>
      parseI3dm(
        buildI3dm({
          featureTableJson: { INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 } },
          featureTableBin: f32([0, 0, 0]),
          gltfUri: 'a.glb',
          gltfFormatOverride: 2,
        })
      )
    ).toThrow(/unsupported gltfFormat 2/);
    expect(() =>
      parseI3dm(
        buildI3dm({
          featureTableJson: { INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 } },
          featureTableBin: f32([0, 0, 0]),
          rawGltf: new Uint8Array(16), // 全 0 magic
        })
      )
    ).toThrow(/bad GLB magic/);
    const fullGlb = buildMinimalGlb();
    expect(() =>
      parseI3dm(
        buildI3dm({
          featureTableJson: { INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 } },
          featureTableBin: f32([0, 0, 0]),
          rawGltf: new Uint8Array(fullGlb, 0, 20), // GLB 头声称完整长度 > 实际 20B
        })
      )
    ).toThrow(/embedded GLB length .* out of range/);
    expect(() =>
      parseI3dm(
        buildI3dm({
          featureTableJson: { INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 } },
          featureTableBin: f32([0, 0, 0]),
          gltfUri: '',
        })
      )
    ).toThrow(/URI field is empty|blank/);
  });
});

describe('I3dmDecoder 实例 TRS 与朝向四元数', () => {
  it('2 实例：位置 + NORMAL_UP/NORMAL_RIGHT → 四元数；SCALE 与 SCALE_NON_UNIFORM 都保留', () => {
    const tile = parseI3dm(
      buildI3dm({
        featureTableJson: {
          INSTANCES_LENGTH: 2,
          POSITION: { byteOffset: 0 },
          SCALE: { byteOffset: 72 },
          SCALE_NON_UNIFORM: { byteOffset: 80 },
          NORMAL_UP: { byteOffset: 24 },
          NORMAL_RIGHT: { byteOffset: 48 },
        },
        featureTableBin: new Uint8Array([
          ...f32([1, 2, 3, -1, 0, 0]),        // POSITION × 2
          ...f32([0, 1, 0, 0, 0, 1]),         // NORMAL_UP × 2
          ...f32([1, 0, 0, 1, 0, 0]),         // NORMAL_RIGHT × 2
          ...f32([2, 1.5]),                   // SCALE × 2
          ...f32([1, 2, 3, 4, 5, 6]),         // SCALE_NON_UNIFORM × 2
        ]),
        gltfUri: 'm.glb',
      })
    );
    expect(tile.instancesLength).toBe(2);
    expect(Array.from(tile.positions)).toEqual([1, 2, 3, -1, 0, 0]);
    expect(tile.rotations).not.toBeNull();
    expect(tile.rotations!.length).toBe(8);
    // 实例 0：right=(1,0,0), up=(0,1,0) → 单位四元数
    expect(tile.rotations![0]).toBeCloseTo(0, 6);
    expect(tile.rotations![1]).toBeCloseTo(0, 6);
    expect(tile.rotations![2]).toBeCloseTo(0, 6);
    expect(tile.rotations![3]).toBeCloseTo(1, 6);
    // 实例 1：right=(1,0,0), up=(0,0,1) → forward=(0,-1,0) → 绕 x 轴转 +90°
    expect(tile.rotations![4]).toBeCloseTo(Math.SQRT1_2, 6);
    expect(tile.rotations![5]).toBeCloseTo(0, 6);
    expect(tile.rotations![6]).toBeCloseTo(0, 6);
    expect(tile.rotations![7]).toBeCloseTo(Math.SQRT1_2, 6);
    expect(Array.from(tile.scales!)).toEqual([2, 1.5]);
    expect(Array.from(tile.scalesNonUniform!)).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it('NORMAL_*_OCT32P（规范示例：up=32768,65535；right=65535,32768）→ 近似单位四元数', () => {
    const tile = parseI3dm(
      buildI3dm({
        featureTableJson: {
          INSTANCES_LENGTH: 1,
          POSITION: { byteOffset: 0 },
          NORMAL_UP_OCT32P: { byteOffset: 12 },
          NORMAL_RIGHT_OCT32P: { byteOffset: 16 },
        },
        featureTableBin: new Uint8Array([...f32([0, 0, 0]), ...u16([32768, 65535, 65535, 32768])]),
        gltfUri: 'm.glb',
      })
    );
    const q = tile.rotations!;
    expect(q[0]).toBeCloseTo(0, 3);
    expect(q[1]).toBeCloseTo(0, 3);
    expect(q[2]).toBeCloseTo(0, 3);
    expect(q[3]).toBeCloseTo(1, 3);
  });

  it('NORMAL_* 与 OCT32P 并存 → 取高精度 NORMAL_*（规范）', () => {
    const tile = parseI3dm(
      buildI3dm({
        featureTableJson: {
          INSTANCES_LENGTH: 1,
          POSITION: { byteOffset: 0 },
          NORMAL_UP: { byteOffset: 12 },
          NORMAL_RIGHT: { byteOffset: 24 },
          NORMAL_UP_OCT32P: { byteOffset: 36 },
          NORMAL_RIGHT_OCT32P: { byteOffset: 40 },
        },
        featureTableBin: new Uint8Array([
          ...f32([0, 0, 0]),
          ...f32([0, 0, 1]),   // up
          ...f32([1, 0, 0]),   // right → 绕 x +90°
          ...u16([32768, 65535, 65535, 32768]), // 标识四元数（应被忽略）
        ]),
        gltfUri: 'm.glb',
      })
    );
    expect(tile.rotations![0]).toBeCloseTo(Math.SQRT1_2, 6);
    expect(tile.rotations![3]).toBeCloseTo(Math.SQRT1_2, 6);
  });

  it('POSITION_QUANTIZED + VOLUME + RTC_CENTER；EAST_NORTH_UP', () => {
    const tile = parseI3dm(
      buildI3dm({
        featureTableJson: {
          INSTANCES_LENGTH: 2,
          QUANTIZED_VOLUME_OFFSET: [-250, 0, -250],
          QUANTIZED_VOLUME_SCALE: [500, 0, 500],
          POSITION_QUANTIZED: { byteOffset: 0 },
          RTC_CENTER: [1000, 0, 0],
          EAST_NORTH_UP: true,
        },
        featureTableBin: u16([0, 0, 0, 65535, 0, 65535]),
        gltfUri: 'm.glb',
      })
    );
    expect(tile.rtcCenter).toEqual([1000, 0, 0]);
    // localPositions = 反量化结果（不含 RTC）；positions = local + RTC
    expect(Array.from(tile.localPositions)).toEqual([-250, 0, -250, 250, 0, 250]);
    expect(tile.localPositions).not.toBe(tile.positions);
    expect(tile.positions[0]).toBeCloseTo(750, 4);
    expect(tile.positions[1]).toBeCloseTo(0, 4);
    expect(tile.positions[2]).toBeCloseTo(-250, 4);
    expect(tile.positions[3]).toBeCloseTo(1250, 4);
    expect(tile.positions[5]).toBeCloseTo(250, 4);
    expect(tile.eastNorthUp).toBe(true);
    expect(tile.rotations).toBeNull();
    expect(tile.scales).toBeNull();
  });

  it('localPositions 保留精确 f32 局部坐标；positions = f32(local + rtc) 在大 RTC 下有可见舍入', () => {
    const raw = [0.1, -0.2, 0.3, 1.0000001, 2.5, -3.75];
    const rtc: [number, number, number] = [1215013.8, -4736316.7, 4081608.4];
    const tile = parseI3dm(
      buildI3dm({
        featureTableJson: { INSTANCES_LENGTH: 2, RTC_CENTER: rtc, POSITION: { byteOffset: 0 } },
        featureTableBin: f32(raw),
        gltfUri: 'm.glb',
      })
    );
    expect(tile.rtcCenter).toEqual([Math.fround(rtc[0]), Math.fround(rtc[1]), Math.fround(rtc[2])]); // 规范 float32[3]
    const rtcF = tile.rtcCenter!;
    for (let i = 0; i < raw.length; i++) {
      expect(tile.localPositions[i]).toBe(Math.fround(raw[i]));
      expect(tile.positions[i]).toBe(Math.fround(tile.localPositions[i] + rtcF[i % 3]));
    }
    expect(Math.abs(tile.positions[0] - (tile.localPositions[0] + rtcF[0]))).toBeGreaterThan(0.01);
  });

  it('NORMAL_UP 缺 NORMAL_RIGHT / 互相平行 → 抛错', () => {
    expect(() =>
      parseI3dm(
        buildI3dm({
          featureTableJson: { INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 }, NORMAL_UP: { byteOffset: 12 } },
          featureTableBin: new Uint8Array([...f32([0, 0, 0]), ...f32([0, 1, 0])]),
          gltfUri: 'm.glb',
        })
      )
    ).toThrow(/NORMAL_UP and NORMAL_RIGHT must be defined together/);
    expect(() =>
      parseI3dm(
        buildI3dm({
          featureTableJson: {
            INSTANCES_LENGTH: 1,
            POSITION: { byteOffset: 0 },
            NORMAL_UP: { byteOffset: 12 },
            NORMAL_RIGHT: { byteOffset: 24 },
          },
          featureTableBin: new Uint8Array([...f32([0, 0, 0]), ...f32([0, 1, 0]), ...f32([0, 2, 0])]),
          gltfUri: 'm.glb',
        })
      )
    ).toThrow(/parallel/);
  });
});

describe('I3dmDecoder 批次表与 BATCH_ID', () => {
  it('BATCH_ID 缺省 UNSIGNED_SHORT；批次表行数 = INSTANCES_LENGTH；非标准 BATCH_LENGTH 优先', () => {
    const base = parseI3dm(
      buildI3dm({
        featureTableJson: {
          INSTANCES_LENGTH: 2,
          POSITION: { byteOffset: 0 },
          BATCH_ID: { byteOffset: 24 },
        },
        featureTableBin: new Uint8Array([...f32([0, 0, 0, 1, 1, 1]), ...u16([1, 0])]),
        batchTableJson: { names: ['a', 'b'] },
        gltfUri: 'm.glb',
      })
    );
    expect(base.batchIds).toBeInstanceOf(Uint16Array);
    expect(Array.from(base.batchIds!)).toEqual([1, 0]);
    expect(base.batchLength).toBe(2);
    expect(base.batchTable).toEqual({ names: ['a', 'b'] });

    const custom = parseI3dm(
      buildI3dm({
        featureTableJson: {
          INSTANCES_LENGTH: 2,
          POSITION: { byteOffset: 0 },
          BATCH_ID: { byteOffset: 24, componentType: 'UNSIGNED_BYTE' },
          BATCH_LENGTH: 5,
        },
        featureTableBin: new Uint8Array([...f32([0, 0, 0, 1, 1, 1]), 1, 0]),
        batchTableJson: { names: ['a', 'b', 'c', 'd', 'e'] },
        gltfUri: 'm.glb',
      })
    );
    expect(custom.batchIds).toBeInstanceOf(Uint8Array);
    expect(custom.batchLength).toBe(5);
    expect(custom.batchTable!.names).toHaveLength(5);
  });

  it('BATCH_ID ≥ batchLength（默认 = INSTANCES_LENGTH 或非标准 BATCH_LENGTH）→ 抛错', () => {
    expect(() =>
      parseI3dm(
        buildI3dm({
          featureTableJson: { INSTANCES_LENGTH: 2, POSITION: { byteOffset: 0 }, BATCH_ID: { byteOffset: 24 } },
          featureTableBin: new Uint8Array([...f32([0, 0, 0, 1, 1, 1]), ...u16([2, 0])]),
          gltfUri: 'm.glb',
        })
      )
    ).toThrow(/I3dmDecoder: BATCH_ID 2 exceeds batchLength 2/);

    expect(() =>
      parseI3dm(
        buildI3dm({
          featureTableJson: {
            INSTANCES_LENGTH: 2,
            BATCH_LENGTH: 1,
            POSITION: { byteOffset: 0 },
            BATCH_ID: { byteOffset: 24, componentType: 'UNSIGNED_BYTE' },
          },
          featureTableBin: new Uint8Array([...f32([0, 0, 0, 1, 1, 1]), 1, 0]),
          batchTableJson: { names: ['only'] },
          gltfUri: 'm.glb',
        })
      )
    ).toThrow(/I3dmDecoder: BATCH_ID 1 exceeds batchLength 1/);
  });
});

describe('I3dmDecoder 严格错误处理（反例）', () => {
  const posOnly = { INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 } };

  it('坏 magic / 版本不符 / 长度越界 / 表段越界 → 抛错', () => {
    expect(() =>
      parseI3dm(buildI3dm({ featureTableJson: posOnly, featureTableBin: f32([0, 0, 0]), gltfUri: 'a', magic: 1 }))
    ).toThrow(/I3dmDecoder: bad magic/);
    expect(() =>
      parseI3dm(buildI3dm({ featureTableJson: posOnly, featureTableBin: f32([0, 0, 0]), gltfUri: 'a', version: 2 }))
    ).toThrow(/unsupported i3dm version 2/);
    expect(() =>
      parseI3dm(
        buildI3dm({ featureTableJson: posOnly, featureTableBin: f32([0, 0, 0]), gltfUri: 'a', byteLengthOverride: 9999 })
      )
    ).toThrow(/byteLength 9999 out of range/);
    expect(() => parseI3dm(new ArrayBuffer(20))).toThrow(/too small/);
    const bad = buildI3dm({ featureTableJson: posOnly, featureTableBin: f32([0, 0, 0]), gltfUri: 'a' });
    new DataView(bad).setUint32(8, 32, true);
    expect(() => parseI3dm(bad)).toThrow(/beyond tile byteLength 32/);
  });

  it('缺 INSTANCES_LENGTH / 缺位置 / EAST_NORTH_UP 非布尔 / 未知 required 扩展 → 抛错', () => {
    expect(() =>
      parseI3dm(buildI3dm({ featureTableJson: { POSITION: { byteOffset: 0 } }, featureTableBin: f32([0, 0, 0]), gltfUri: 'a' }))
    ).toThrow(/missing required INSTANCES_LENGTH/);
    expect(() =>
      parseI3dm(buildI3dm({ featureTableJson: { INSTANCES_LENGTH: 1 }, gltfUri: 'a' }))
    ).toThrow(/must define POSITION or POSITION_QUANTIZED/);
    expect(() =>
      parseI3dm(
        buildI3dm({
          featureTableJson: { ...posOnly, EAST_NORTH_UP: 'true' },
          featureTableBin: f32([0, 0, 0]),
          gltfUri: 'a',
        })
      )
    ).toThrow(/EAST_NORTH_UP must be a boolean/);
    expect(() =>
      parseI3dm(
        buildI3dm({
          featureTableJson: { ...posOnly, extensionsRequired: ['3DTILES_draco_point_compression'] },
          featureTableBin: f32([0, 0, 0]),
          gltfUri: 'a',
        })
      )
    ).toThrow(/unsupported required extension\(s\): 3DTILES_draco_point_compression/);
  });
});

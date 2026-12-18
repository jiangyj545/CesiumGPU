/**
 * b3dmDecoder.spec.ts – b3dm 头解析 / GLB 剥壳 / RTC_CENTER / 批次表单测。
 *
 * 两套布局（2026-12-18，b3dm 规范核对）：
 * - 旧布局（仓内历史夹具，本文件前 4 组用例）：28B 头 = ftJson@8 / ftBin@12 / btJson@16 /
 *   btBin@20 / gltfFormat@24，无 byteLength；
 * - 规范布局（3D Tiles 1.0）：28B 头 = byteLength@8 / ftJson@12 / ftBin@16 / btJson@20 /
 *   btBin@24，无 gltfFormat；表段 8 字节对齐、GLB 起点 8 字节对齐、GLB 之后可有 0 填充。
 * 全部使用手工合成的 b3dm 字节（无生产数据）；GLB 复用 tests/loader/helpers.buildMinimalGlb。
 */
import { describe, expect, it, vi } from 'vitest';
import {
  computeGlbOffset,
  detectB3dmLayout,
  extractGlb,
  parseBatchTable,
  parseFeatureTableJson,
  parseRtcCenter,
  readB3dmHeader,
} from '../../src/tileset/B3dmDecoder';
import { GltfLoader } from '../../src/loader/GltfLoader';
import { buildMinimalGlb } from '../loader/helpers';

const B3DM_MAGIC = 0x6d643362; // 'b3dm' 小端

interface B3dmPart {
  featureTableJson?: object;
  /** 特征表二进制区原始字节（RTC 等 float 载荷）。 */
  featureTableBin?: Uint8Array;
  batchTableJson?: object;
  batchTableBin?: Uint8Array;
}

function pad4(n: number): number {
  return (4 - (n % 4)) % 4;
}

function encodeTable(payload: object | undefined): { bytes: Uint8Array; paddedLen: number } {
  if (!payload) return { bytes: new Uint8Array(0), paddedLen: 0 };
  const raw = new TextEncoder().encode(JSON.stringify(payload));
  const pad = pad4(raw.length);
  const bytes = new Uint8Array(raw.length + pad);
  bytes.set(raw, 0);
  bytes.fill(0x20, raw.length); // 表 JSON 用空格填充对齐 4（b3dm spec）
  return { bytes, paddedLen: bytes.length };
}

/** 构造一个合成 b3dm ArrayBuffer。 */
function buildB3dm(parts: B3dmPart, glb: ArrayBuffer = buildMinimalGlb()): ArrayBuffer {
  const ftj = encodeTable(parts.featureTableJson);
  const btj = encodeTable(parts.batchTableJson);
  const ftb = parts.featureTableBin ?? new Uint8Array(0);
  const btb = parts.batchTableBin ?? new Uint8Array(0);

  const glbBytes = new Uint8Array(glb);
  const total = 28 + ftj.paddedLen + ftb.length + btj.paddedLen + btb.length + glbBytes.length;
  const out = new ArrayBuffer(total);
  const view = new DataView(out);
  const bytes = new Uint8Array(out);

  view.setUint32(0, B3DM_MAGIC, true);
  view.setUint32(4, 1, true);                       // version
  view.setUint32(8, ftj.paddedLen, true);           // featureTableJsonLength
  view.setUint32(12, ftb.length, true);             // featureTableBinLength
  view.setUint32(16, btj.paddedLen, true);          // batchTableJsonLength
  view.setUint32(20, btb.length, true);             // batchTableBinLength
  view.setUint32(24, 0, true);                      // gltfFormat = 0（内嵌 GLB）

  let off = 28;
  bytes.set(ftj.bytes, off); off += ftj.paddedLen;
  bytes.set(ftb, off);       off += ftb.length;
  bytes.set(btj.bytes, off); off += btj.paddedLen;
  bytes.set(btb, off);       off += btb.length;
  bytes.set(glbBytes, off);
  return out;
}

describe('B3dmDecoder.computeGlbOffset / extractGlb', () => {
  it('28B 头 + 无表：GLB 偏移 = 28', () => {
    const buffer = buildB3dm({});
    expect(computeGlbOffset(buffer)).toBe(28);
  });

  it('四段表长度累加进 GLB 偏移（28 + 各段对齐长度）', () => {
    const buffer = buildB3dm({
      featureTableJson: { RTC_CENTER: [1] },
      featureTableBin: new Uint8Array(12),
      batchTableJson: { name: 'x' },
      batchTableBin: new Uint8Array(8),
    });
    // '{"RTC_CENTER":[1]}' 19B → pad 到 20；'{"name":"x"}' 12B → 已对齐
    expect(computeGlbOffset(buffer)).toBe(28 + 20 + 12 + 12 + 8);
  });

  it('extractGlb 返回的切片以 glTF magic 开头且可被 parseGlbBuffer 解析', async () => {
    const buffer = buildB3dm({});
    const glb = extractGlb(buffer);
    const view = new DataView(glb);
    expect(view.getUint32(0, true)).toBe(0x46546C67);
    // 端到端：剥出的 GLB 交 GltfLoader（生产路径）
    const parsed = await GltfLoader.parseGlbBuffer(glb);
    expect(parsed.primitives.length).toBe(1);
  });

  it('magic 非法 → 抛错（不静默）', () => {
    const buffer = buildB3dm({});
    new DataView(buffer).setUint32(0, 0x12345678, true);
    expect(() => computeGlbOffset(buffer)).toThrow(/magic/);
  });

  it('buffer 过小 / 声称长度超界 → 抛错', () => {
    const buffer = buildB3dm({});
    const tiny = buffer.slice(0, 20);
    expect(() => computeGlbOffset(tiny)).toThrow(/too small/);
    // 头声称 GLB 在 28 起，但 buffer 只有 30B —— 偏移仍合法（28 ≤ 30）
    const clipped = buffer.slice(0, 30);
    expect(() => computeGlbOffset(clipped)).not.toThrow();
  });
});

describe('B3dmDecoder.parseFeatureTableJson / parseRtcCenter', () => {
  it('空特征表 → 空对象；RTC_CENTER 不存在 → null', () => {
    const buffer = buildB3dm({ featureTableJson: {} });
    expect(parseFeatureTableJson(buffer)).toEqual({});
    expect(parseRtcCenter(buffer)).toBeNull();
  });

  it('RTC_CENTER 为唯一二进制属性：偏移 0 处读 float32[3]', () => {
    const rtc = new Float32Array([10, 20, 30]);
    const buffer = buildB3dm({
      featureTableJson: { RTC_CENTER: [1] },
      featureTableBin: new Uint8Array(rtc.buffer),
    });
    expect(parseRtcCenter(buffer)).toEqual({ x: 10, y: 20, z: 30 });
  });

  it('纯 JSON 标量属性不占二进制区（RTC_CENTER 仍在偏移 0）', () => {
    const rtc = new Float32Array([1, 2, 3]);
    const buffer = buildB3dm({
      featureTableJson: { BATCH_LENGTH: 5, RTC_CENTER: [1] },
      featureTableBin: new Uint8Array(rtc.buffer),
    });
    expect(parseRtcCenter(buffer)).toEqual({ x: 1, y: 2, z: 3 });
  });

  it('RTC_CENTER 之前的二进制属性按 VEC3 FLOAT32 保守推进偏移', () => {
    // 已知简化：非 RTC 二进制属性按 12B×分量数推进（见 B3dmDecoder 注释）。
    // FIRST 为 2 个 VEC3 → 占 24B；RTC_CENTER 从 24B 处读。
    const bin = new Float32Array([9, 9, 9, 8, 8, 8, 1, 2, 3]);
    const buffer = buildB3dm({
      featureTableJson: { FIRST: [2], RTC_CENTER: [1] },
      featureTableBin: new Uint8Array(bin.buffer),
    });
    expect(parseRtcCenter(buffer)).toEqual({ x: 1, y: 2, z: 3 });
  });

  it('特征表 JSON 非法 → console.error 并返回 null（不抛炸）', () => {
    const buffer = buildB3dm({ featureTableJson: {} });
    // 手工把特征表 JSON 段改坏（内容换成非法 JSON）
    new Uint8Array(buffer, 28, 4).set(new TextEncoder().encode('!!!!'));
    expect(parseRtcCenter(buffer)).toBeNull();
  });
});

// ── 规范布局（byteLength@8 + 四段表长 @12/16/20/24，无 gltfFormat）────────────

function padTo8(n: number): number {
  return (8 - (n % 8)) % 8;
}

/** 用空格 0x20 补齐 JSON，使 `startOffset + 长度` 落在 8 字节边界。 */
function encodeTable8(payload: object | undefined, startOffset: number): { bytes: Uint8Array; paddedLen: number } {
  if (!payload) return { bytes: new Uint8Array(0), paddedLen: 0 };
  const raw = new TextEncoder().encode(JSON.stringify(payload));
  const len = raw.length + padTo8(startOffset + raw.length);
  const bytes = new Uint8Array(len);
  bytes.set(raw, 0);
  bytes.fill(0x20, raw.length);
  return { bytes, paddedLen: len };
}

/** 二进表补 0 到 8 字节边界。 */
function padBinary8(data: Uint8Array | undefined): Uint8Array {
  if (!data) return new Uint8Array(0);
  const len = data.length + padTo8(data.length);
  const out = new Uint8Array(len);
  out.set(data, 0);
  return out;
}

interface SpecB3dmPart {
  featureTableJson?: object;
  featureTableBin?: Uint8Array;
  batchTableJson?: object;
  batchTableBin?: Uint8Array;
  glb?: ArrayBuffer;
  /** GLB 之后的瓦片尾部 0 填充字节数（缺省补到 8 字节对齐）。 */
  glbTrailing?: number;
  byteLengthOverride?: number;
}

/** 构造一个规范布局 b3dm：28B 头（byteLength@8）+ 8 字节对齐的表段 + GLB + 尾部 0 填充。 */
function buildSpecB3dm(parts: SpecB3dmPart): { buffer: ArrayBuffer; glbOffset: number; total: number } {
  const glb = parts.glb ?? buildMinimalGlb();
  const ftj = encodeTable8(parts.featureTableJson, 28);
  const ftb = padBinary8(parts.featureTableBin);
  const btj = encodeTable8(parts.batchTableJson, 28 + ftj.paddedLen + ftb.length);
  const btb = padBinary8(parts.batchTableBin);
  const glbOffset = 28 + ftj.paddedLen + ftb.length + btj.paddedLen + btb.length;
  const glbBytes = new Uint8Array(glb);
  const trailing = parts.glbTrailing ?? padTo8(glbOffset + glbBytes.length);
  const total = glbOffset + glbBytes.length + trailing;
  const out = new ArrayBuffer(total);
  const view = new DataView(out);
  const bytes = new Uint8Array(out);
  view.setUint32(0, B3DM_MAGIC, true);
  view.setUint32(4, 1, true);
  view.setUint32(8, parts.byteLengthOverride ?? total, true); // byteLength（规范）
  view.setUint32(12, ftj.paddedLen, true);                   // featureTableJSONByteLength
  view.setUint32(16, ftb.length, true);                      // featureTableBinaryByteLength
  view.setUint32(20, btj.paddedLen, true);                   // batchTableJSONByteLength
  view.setUint32(24, btb.length, true);                      // batchTableBinaryByteLength
  let off = 28;
  bytes.set(ftj.bytes, off); off += ftj.paddedLen;
  bytes.set(ftb, off); off += ftb.length;
  bytes.set(btj.bytes, off); off += btj.paddedLen;
  bytes.set(btb, off); off += btb.length;
  bytes.set(glbBytes, off);
  return { buffer: out, glbOffset, total };
}

describe('B3dmDecoder 规范布局（byteLength@8）', () => {
  it('布局自动判定 spec；四段表长累加进 GLB 偏移（8 字节对齐）', () => {
    const { buffer, glbOffset } = buildSpecB3dm({
      featureTableJson: { BATCH_LENGTH: 2 },
      featureTableBin: new Uint8Array(12),
      batchTableJson: { name: ['a', 'b'] },
      batchTableBin: new Uint8Array(8),
    });
    expect(glbOffset % 8).toBe(0);
    expect(detectB3dmLayout(buffer)).toBe('spec');
    const header = readB3dmHeader(buffer);
    expect(header.layout).toBe('spec');
    expect(header.byteLength).toBe(buffer.byteLength);
    expect(header.glbOffset).toBe(glbOffset);
    expect(computeGlbOffset(buffer)).toBe(glbOffset);
    expect(header.featureTableJsonLength).toBeGreaterThan(0);
    expect(header.featureTableBinaryLength).toBe(16); // 12B 二进表补 0 对齐到 16B
    expect(header.batchTableBinaryLength).toBe(8);
    expect(parseFeatureTableJson(buffer)).toEqual({ BATCH_LENGTH: 2 });
  });

  it('旧布局被识别为 legacy（兼容路径）；两种布局共存不误判', () => {
    const legacy = buildB3dm({ featureTableJson: { BATCH_LENGTH: 3 } });
    expect(detectB3dmLayout(legacy)).toBe('legacy');
    expect(readB3dmHeader(legacy).layout).toBe('legacy');
    const spec = buildSpecB3dm({ featureTableJson: { BATCH_LENGTH: 3 } }).buffer;
    expect(detectB3dmLayout(spec)).toBe('spec');
  });

  it('extractGlb 按 GLB 头 length 裁剪（剔除瓦片尾部 0 填充），可被 parseGlbBuffer 解析', async () => {
    const glb = buildMinimalGlb();
    const { buffer } = buildSpecB3dm({ glb, glbTrailing: 7 });
    expect(buffer.byteLength).toBeGreaterThan(glb.byteLength + 28);
    const sliced = extractGlb(buffer);
    expect(sliced.byteLength).toBe(glb.byteLength);
    expect(new DataView(sliced).getUint32(8, true)).toBe(glb.byteLength);
    const parsed = await GltfLoader.parseGlbBuffer(sliced);
    expect(parsed.primitives.length).toBe(1);
  });

  it('RTC_CENTER：内嵌 [x,y,z] 与二进制引用 {byteOffset} 两种规范写法均解析', () => {
    const inline = buildSpecB3dm({
      featureTableJson: { BATCH_LENGTH: 0, RTC_CENTER: [1.5, -2.5, 3.5] },
    }).buffer;
    expect(parseRtcCenter(inline)).toEqual({ x: 1.5, y: -2.5, z: 3.5 });

    const bin = new Float32Array([10, -20, 30]);
    const referenced = buildSpecB3dm({
      featureTableJson: { BATCH_LENGTH: 0, RTC_CENTER: { byteOffset: 0 } },
      featureTableBin: new Uint8Array(bin.buffer),
    }).buffer;
    expect(parseRtcCenter(referenced)).toEqual({ x: 10, y: -20, z: 30 });
  });

  it('RTC_CENTER 二进制引用越界 → console.error 并返回 null（不抛）', () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    try {
      const buffer = buildSpecB3dm({
        featureTableJson: { RTC_CENTER: { byteOffset: 16 } },
        featureTableBin: new Uint8Array(12),
      }).buffer;
      expect(parseRtcCenter(buffer)).toBeNull();
      expect(errSpy).toHaveBeenCalled();
    } finally {
      errSpy.mockRestore();
    }
  });

  it('批次表：JSON 数组列 + 规范字符串 componentType 二进制列（FLOAT / UNSIGNED_SHORT / DOUBLE）', () => {
    // FLOAT×2 = 8B @0、UNSIGNED_SHORT×2 = 4B @8、DOUBLE×2 = 16B @16 → 共 32B
    const bin = new Uint8Array(32);
    const dv = new DataView(bin.buffer);
    dv.setFloat32(0, 12.5, true);
    dv.setFloat32(4, 40, true);
    dv.setUint16(8, 7, true);
    dv.setUint16(10, 9, true);
    dv.setFloat64(16, 1.25, true);
    dv.setFloat64(24, 2.5, true);
    const buffer = buildSpecB3dm({
      featureTableJson: { BATCH_LENGTH: 2 },
      batchTableJson: {
        name: ['tower-a', 'tower-b'],
        height: { byteOffset: 0, type: 'SCALAR', componentType: 'FLOAT' },
        flags: { byteOffset: 8, type: 'SCALAR', componentType: 'UNSIGNED_SHORT' },
        weight: { byteOffset: 16, type: 'SCALAR', componentType: 'DOUBLE' },
      },
      batchTableBin: bin,
    }).buffer;
    const table = parseBatchTable(buffer, 2)!;
    expect(table['name']).toEqual(['tower-a', 'tower-b']);
    expect(table['height']).toEqual([12.5, 40]);
    expect(table['flags']).toEqual([7, 9]);
    expect(table['weight']).toEqual([1.25, 2.5]);
  });

  it('byteLength 与实际长度不一致：只 warn 一次（同一 buffer），不抛错', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const { buffer, total, glbOffset } = buildSpecB3dm({
        featureTableJson: { BATCH_LENGTH: 1 },
        byteLengthOverride: 0, // 下面立即改成 total + 64
      });
      new DataView(buffer).setUint32(8, total + 64, true); // 声称比实际长
      expect(detectB3dmLayout(buffer)).toBe('spec');
      expect(computeGlbOffset(buffer)).toBe(glbOffset);
      expect(parseFeatureTableJson(buffer)).toEqual({ BATCH_LENGTH: 1 });
      expect(warnSpy).toHaveBeenCalledTimes(1); // 同一 buffer 只警告一次
    } finally {
      warnSpy.mockRestore();
    }
  });

  it('反例：规范布局的 GLB magic 缺失 → 不被误判为旧布局，抛 unrecognized', () => {
    const { buffer, glbOffset } = buildSpecB3dm({ featureTableJson: { BATCH_LENGTH: 1 } });
    new DataView(buffer).setUint32(glbOffset, 0xdeadbeef, true);
    expect(() => computeGlbOffset(buffer)).toThrow(/unrecognized b3dm header layout/);
    expect(() => extractGlb(buffer)).toThrow(/unrecognized b3dm header layout/);
  });

  it('反例：旧布局 gltfFormat ≠ 0 且规范布局不成立 → 抛 unrecognized（含 legacy 原因）', () => {
    const buffer = buildB3dm({ featureTableJson: { BATCH_LENGTH: 1 } });
    new DataView(buffer).setUint32(24, 1, true); // 旧布局 gltfFormat = 1
    expect(() => computeGlbOffset(buffer)).toThrow(/unrecognized b3dm header layout.*gltfFormat@24 = 1/);
  });

  it('反例：两种布局都不成立（表区是垃圾）→ 抛 unrecognized 并列出两边原因', () => {
    const { buffer, glbOffset } = buildSpecB3dm({ featureTableJson: { BATCH_LENGTH: 1 } });
    // 破坏 glbOffset 且把 ftJson 改成非法 JSON（ftJson 长度 > 0）
    new DataView(buffer).setUint32(glbOffset, 0, true);
    new Uint8Array(buffer, 28, 4).set(new TextEncoder().encode('!!!!'));
    let message = '';
    try {
      computeGlbOffset(buffer);
    } catch (error) {
      message = error instanceof Error ? error.message : String(error);
    }
    expect(message).toMatch(/unrecognized b3dm header layout/);
    expect(message).toMatch(/spec:/);
    expect(message).toMatch(/legacy:/);
  });
});

/**
 * featureTable.spec.ts – 通用特征表 / 批次表解析单测（纯合成字节，无外部夹具）。
 *
 * 规范依据（3D Tiles 1.0）：`FeatureTable/README.adoc` 与 `BatchTable/README.adoc`
 * （2026-12-18 对照 CesiumGS/3d-tiles main 核实）：
 * - JSON 头空格 0x20 补齐 8 字节；二进制属性 byteOffset 为分量大小整数倍；
 * - JSON 值可内嵌或 `{byteOffset}` 引用二进制体，`componentType` 覆盖仅部分语义允许（如 BATCH_ID）；
 * - 批次表二进制列：`{byteOffset, componentType, type}`，componentType 为字符串名（BYTE/UNSIGNED_BYTE/
 *   SHORT/UNSIGNED_SHORT/INT/UNSIGNED_INT/FLOAT/DOUBLE），type ∈ SCALAR/VEC2/VEC3/VEC4；
 * - 批次表无 STRING 二进制类型（与旧 B3dmDecoder 的宽容读法不同）。
 */
import { describe, expect, it } from 'vitest';
import {
  checkBatchIdRange,
  checkExtensionsRequired,
  decodeOctNormal,
  getGlobalNumber,
  getGlobalProperty,
  getGlobalVec3,
  getPropertyArray,
  parseBatchTable,
  parseTableJson,
  sliceTableBinary,
  toArrayBuffer,
} from '../../src/tileset/FeatureTable';

describe('FeatureTable.parseTableJson', () => {
  it('去掉尾部空格（0x20）与 NUL 填充后解析；length = 0 → 空对象', () => {
    const text = new TextEncoder().encode('{"POINTS_LENGTH":4}      ');
    const buffer = new ArrayBuffer(text.length + 8);
    new Uint8Array(buffer).set(text, 8);
    expect(parseTableJson(buffer, 8, text.length, 'T')).toEqual({ POINTS_LENGTH: 4 });
    expect(parseTableJson(buffer, 0, 0, 'T')).toEqual({});
    // 仅空格填充 → 空对象
    const spaces = new ArrayBuffer(4);
    new Uint8Array(spaces).fill(0x20);
    expect(parseTableJson(spaces, 0, 4, 'T')).toEqual({});
  });

  it('非法 JSON / 根不是对象 / 越界 → 抛错（带 label）', () => {
    const bad = new TextEncoder().encode('{"a":');
    const buffer = new ArrayBuffer(bad.length);
    new Uint8Array(buffer).set(bad);
    expect(() => parseTableJson(buffer, 0, bad.length, 'PntsDecoder')).toThrow(/PntsDecoder: invalid JSON/);

    const arr = new TextEncoder().encode('[1,2]');
    const arrBuf = new ArrayBuffer(arr.length);
    new Uint8Array(arrBuf).set(arr);
    expect(() => parseTableJson(arrBuf, 0, arr.length, 'T')).toThrow(/root must be an object/);

    expect(() => parseTableJson(buffer, 0, 99, 'T')).toThrow(/exceeds buffer size/);
    // 负 length / 非整数起点 → 明确的 FeatureTable 错误（不是原生 RangeError）
    expect(() => parseTableJson(buffer, 0, -4, 'T')).toThrow(/start\/length must be non-negative integers/);
    expect(() => parseTableJson(buffer, 0.5, 4, 'T')).toThrow(/start\/length must be non-negative integers/);
  });
});

describe('FeatureTable.sliceTableBinary', () => {
  it('length = 0 → null；正常切片带正确 byteOffset；越界抛错', () => {
    const buffer = new ArrayBuffer(16);
    new DataView(buffer).setFloat32(8, 1.5, true);
    expect(sliceTableBinary(buffer, 0, 0, 'T')).toBeNull();
    const view = sliceTableBinary(buffer, 8, 8, 'T')!;
    expect(view.byteOffset).toBe(8);
    expect(view.byteLength).toBe(8);
    expect(view.getFloat32(0, true)).toBe(1.5);
    expect(() => sliceTableBinary(buffer, 12, 8, 'T')).toThrow(/exceeds buffer size/);
    expect(() => sliceTableBinary(buffer, 0, -8, 'T')).toThrow(/start\/length must be non-negative integers/);
    expect(() => sliceTableBinary(buffer, 1.5, 8, 'T')).toThrow(/start\/length must be non-negative integers/);
  });
});

describe('FeatureTable.getPropertyArray', () => {
  it('二进制引用 → 零拷贝定型数组（对齐时）；缺省 / 内嵌数组 / 越界', () => {
    const buffer = new ArrayBuffer(24);
    new Float32Array(buffer, 0, 6).set([1, 2, 3, 4, 5, 6]);
    const bin = new DataView(buffer);
    const json = { POSITION: { byteOffset: 0 } };
    const arr = getPropertyArray(json, bin, 'POSITION', 'FLOAT', 3, 2);
    expect(arr).toBeInstanceOf(Float32Array);
    expect(Array.from(arr!)).toEqual([1, 2, 3, 4, 5, 6]);
    // 零拷贝：共享底层 buffer
    expect(arr!.buffer).toBe(buffer);

    expect(getPropertyArray({}, bin, 'POSITION', 'FLOAT', 3, 2)).toBeUndefined();

    const inline = getPropertyArray({ POSITION: [1, 2, 3, 4, 5, 6] }, null, 'POSITION', 'FLOAT', 3, 2);
    expect(Array.from(inline!)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(() => getPropertyArray({ POSITION: [1, 2, 3] }, null, 'POSITION', 'FLOAT', 3, 2)).toThrow(
      /expected 6/
    );

    expect(() => getPropertyArray({ POSITION: { byteOffset: 20 } }, bin, 'POSITION', 'FLOAT', 3, 2)).toThrow(
      /exceeds binary body/
    );
    expect(() => getPropertyArray({ POSITION: { byteOffset: 0 } }, null, 'POSITION', 'FLOAT', 3, 2)).toThrow(
      /binary body is empty/
    );
    expect(() => getPropertyArray({ POSITION: 'x' as unknown }, bin, 'POSITION', 'FLOAT', 3, 2)).toThrow(
      /array or a binary reference/
    );
    expect(() => getPropertyArray({ POSITION: {} }, bin, 'POSITION', 'FLOAT', 3, 2)).toThrow(/missing byteOffset/);
    // 非整数 byteOffset / 负数 count / 超大 count → 明确 FeatureTable 错误而非原生 RangeError
    expect(() =>
      getPropertyArray({ POSITION: { byteOffset: 0.5 } }, bin, 'POSITION', 'FLOAT', 3, 2)
    ).toThrow(/byteOffset\/byteLength must be non-negative integers/);
    expect(() => getPropertyArray({ POSITION: { byteOffset: 0 } }, bin, 'POSITION', 'FLOAT', 3, -1)).toThrow(
      /byteOffset\/byteLength must be non-negative integers/
    );
    expect(() => getPropertyArray({ POSITION: { byteOffset: 0 } }, bin, 'POSITION', 'FLOAT', 3, 2 ** 31)).toThrow(
      /exceeds binary body size/
    );
  });

  it('componentType 覆盖（BATCH_ID 用 UNSIGNED_BYTE）；未知分量名抛错', () => {
    const buffer = new ArrayBuffer(4);
    new Uint8Array(buffer).set([0, 2, 1, 7]);
    const bin = new DataView(buffer);
    const ids = getPropertyArray(
      { BATCH_ID: { byteOffset: 0, componentType: 'UNSIGNED_BYTE' } },
      bin,
      'BATCH_ID',
      'UNSIGNED_SHORT',
      1,
      4
    );
    expect(ids).toBeInstanceOf(Uint8Array);
    expect(Array.from(ids!)).toEqual([0, 2, 1, 7]);

    expect(() =>
      getPropertyArray(
        { BATCH_ID: { byteOffset: 0, componentType: 'FLOAT32' } },
        bin,
        'BATCH_ID',
        'UNSIGNED_SHORT',
        1,
        4
      )
    ).toThrow(/unknown componentType/);
  });

  it('二进制视图未对齐（byteOffset 不是分量大小整数倍）→ 逐值拷贝兜底', () => {
    // DataView 起点 2 → 绝对偏移 2+0 不是 4 的倍数
    const buffer = new ArrayBuffer(16);
    const dv = new DataView(buffer, 2, 8);
    dv.setFloat32(0, 10, true);
    dv.setFloat32(4, 20, true);
    const arr = getPropertyArray({ X: { byteOffset: 0 } }, dv, 'X', 'FLOAT', 1, 2);
    expect(arr).toBeInstanceOf(Float32Array);
    expect(Array.from(arr!)).toEqual([10, 20]);
  });
});

describe('FeatureTable.getGlobalProperty / getGlobalNumber / getGlobalVec3', () => {
  it('内嵌数字 / 内嵌数组 / 二进制引用 / 缺失', () => {
    const binBuffer = new ArrayBuffer(16);
    const dv = new DataView(binBuffer);
    dv.setFloat32(0, 7, true);
    dv.setFloat32(4, 8, true);
    dv.setFloat32(8, 9, true);
    dv.setUint32(12, 42, true); // 全局整数的二进制引用按 UNSIGNED_INT 读
    const bin = new DataView(binBuffer);

    expect(getGlobalNumber({ POINTS_LENGTH: 4 }, null, 'POINTS_LENGTH')).toBe(4);
    expect(getGlobalProperty({ POINTS_LENGTH: { byteOffset: 12 } }, bin, 'POINTS_LENGTH')).toEqual([42]);
    expect(getGlobalNumber({ POINTS_LENGTH: { byteOffset: 12 } }, bin, 'POINTS_LENGTH')).toBe(42);
    expect(getGlobalNumber({}, null, 'POINTS_LENGTH')).toBeUndefined();
    expect(() => getGlobalNumber({ POINTS_LENGTH: -1 }, null, 'POINTS_LENGTH')).toThrow(/non-negative integer/);
    expect(() => getGlobalNumber({ POINTS_LENGTH: 1.5 }, null, 'POINTS_LENGTH')).toThrow(/non-negative integer/);

    expect(getGlobalVec3({ RTC_CENTER: [1, 2, 3] }, null, 'RTC_CENTER')).toEqual([1, 2, 3]);
    expect(getGlobalVec3({ RTC_CENTER: { byteOffset: 0 } }, bin, 'RTC_CENTER')).toEqual([
      Math.fround(7),
      Math.fround(8),
      Math.fround(9),
    ]);
    expect(getGlobalVec3({}, bin, 'RTC_CENTER')).toBeUndefined();
    expect(() => getGlobalVec3({ RTC_CENTER: [1, 2] }, null, 'RTC_CENTER')).toThrow(/has 2 components/);
    expect(() => getGlobalVec3({ RTC_CENTER: 5 }, null, 'RTC_CENTER')).toThrow(/3-component vector/);
  });
});

describe('FeatureTable.parseBatchTable', () => {
  it('JSON 数组属性复制；extensions / extras 跳过；null / 0 行 → null', () => {
    const json = { names: ['object1', 'object2'], flags: [true, null], extensions: { x: 1 }, extras: { y: 2 } };
    const table = parseBatchTable(json, null, 2);
    expect(table).toEqual({ names: ['object1', 'object2'], flags: [true, null] });
    expect(table!.names).not.toBe(json.names);
    expect(parseBatchTable(null, null, 2)).toBeNull();
    expect(parseBatchTable(json, null, 0)).toBeNull();
    // JSON 数组列长度必须等于 batchCount；batchCount 必须是非负整数
    expect(() => parseBatchTable({ names: ['only-one'] }, null, 2)).toThrow(
      /"names" has 1 entries, expected batchCount 2/
    );
    expect(() => parseBatchTable({ names: ['a', 'b'] }, null, -1)).toThrow(/batchCount must be a non-negative integer/);
    expect(() => parseBatchTable({ names: ['a', 'b'] }, null, 1.5)).toThrow(/batchCount must be a non-negative integer/);
  });

  it('二进制列：SCALAR FLOAT、VEC3 DOUBLE、UNSIGNED_INT（规范 BatchTable/README.adoc）', () => {
    // 布局：height FLOAT×2 @0（8B）；geographic DOUBLE×3×2 @40（48B）；count UINT×2 @88（8B）
    const binBuffer = new ArrayBuffer(96);
    const dv = new DataView(binBuffer);
    dv.setFloat32(0, 10, true);
    dv.setFloat32(4, 15.5, true);
    const vecs = [1.25, 2.5, 3.75, -1, -2, -3];
    vecs.forEach((v, i) => dv.setFloat64(40 + i * 8, v, true));
    dv.setUint32(88, 7, true);
    dv.setUint32(92, 9, true);

    const json = {
      height: { byteOffset: 0, componentType: 'FLOAT', type: 'SCALAR' },
      geographic: { byteOffset: 40, componentType: 'DOUBLE', type: 'VEC3' },
      count: { byteOffset: 88, componentType: 'UNSIGNED_INT', type: 'SCALAR' },
    };
    const table = parseBatchTable(json, dv, 2);
    expect(table).toEqual({
      height: [10, 15.5],
      geographic: [
        [1.25, 2.5, 3.75],
        [-1, -2, -3],
      ],
      count: [7, 9],
    });
  });

  it('非法批次表定义 / 越界 → 抛错（不吞）', () => {
    const bin = new DataView(new ArrayBuffer(8));
    expect(() => parseBatchTable({ a: { byteOffset: 0, type: 'SCALAR' } }, bin, 2)).toThrow(
      /invalid componentType/
    );
    expect(() => parseBatchTable({ a: { byteOffset: 0, componentType: 'FLOAT', type: 'STRING' } }, bin, 2)).toThrow(
      /invalid type/
    );
    expect(() => parseBatchTable({ a: { byteOffset: 0, componentType: 'FLOAT', type: 'VEC4' } }, bin, 2)).toThrow(
      /exceeds binary body/
    );
    expect(() => parseBatchTable({ a: { byteOffset: 0, componentType: 'FLOAT', type: 'SCALAR' } }, null, 2)).toThrow(
      /requires the batch table binary body/
    );
    expect(() => parseBatchTable({ a: { componentType: 'FLOAT', type: 'SCALAR' } }, bin, 2)).toThrow(
      /missing byteOffset/
    );
    expect(() => parseBatchTable({ a: 'oops' as unknown }, bin, 2)).toThrow(/must be an array or a binary reference/);
  });
});

describe('FeatureTable.checkExtensionsRequired / decodeOctNormal', () => {
  it('extensionsRequired 含未知扩展 → 抛错列名；空 / 已支持放行；extensionsUsed 忽略', () => {
    expect(() => checkExtensionsRequired({}, [], 'PntsDecoder')).not.toThrow();
    expect(() => checkExtensionsRequired({ extensionsRequired: [] }, [], 'PntsDecoder')).not.toThrow();
    expect(() => checkExtensionsRequired({ extensionsUsed: ['3DTILES_draco_point_compression'] }, [], 'PntsDecoder')).not.toThrow();
    expect(() =>
      checkExtensionsRequired(
        { extensionsRequired: ['3DTILES_draco_point_compression', 'OTHER'] },
        [],
        'PntsDecoder'
      )
    ).toThrow(/PntsDecoder: unsupported required extension\(s\): 3DTILES_draco_point_compression, OTHER/);
    expect(() => checkExtensionsRequired({ extensionsRequired: 'x' as unknown }, [], 'T')).toThrow(
      /must be an array of strings/
    );
  });

  it('oct 解码：规范例 (128,255) ≈ 正上；z<0 折叠分支 (255,128) ≈ +x 略负 z；32 位范围', () => {
    const up = decodeOctNormal(128, 255, 255);
    expect(up[0]).toBeCloseTo(0, 2);
    expect(up[1]).toBeCloseTo(1, 2);
    expect(up[2]).toBeCloseTo(0, 1);

    const folded = decodeOctNormal(255, 128, 255);
    expect(folded[0]).toBeCloseTo(1, 2);
    expect(folded[1]).toBeCloseTo(0, 1);
    expect(folded[2]).toBeCloseTo(-0.003937, 2);

    const up32 = decodeOctNormal(32768, 65535, 65535);
    expect(up32[0]).toBeCloseTo(0, 3);
    expect(up32[1]).toBeCloseTo(1, 3);
    expect(up32[2]).toBeCloseTo(0, 2);
  });

  it('checkBatchIdRange：batchId 必须 < batchLength；空数组放行', () => {
    expect(() => checkBatchIdRange([0, 1, 1, 0], 2, 'PntsDecoder')).not.toThrow();
    expect(() => checkBatchIdRange([], 0, 'PntsDecoder')).not.toThrow();
    expect(() => checkBatchIdRange(new Uint16Array([0, 2]), 2, 'PntsDecoder')).toThrow(
      /PntsDecoder: BATCH_ID 2 exceeds batchLength 2/
    );
    expect(() => checkBatchIdRange([0], 0, 'I3dmDecoder')).toThrow(/I3dmDecoder: BATCH_ID 0 exceeds batchLength 0/);
  });

  it('toArrayBuffer：整段视图零拷贝，子视图拷贝', () => {
    const ab = new ArrayBuffer(8);
    expect(toArrayBuffer(ab)).toBe(ab);
    expect(toArrayBuffer(new Uint8Array(ab))).toBe(ab);
    const sub = new Uint8Array(ab, 2, 4);
    const copy = toArrayBuffer(sub);
    expect(copy).not.toBe(ab);
    expect(copy.byteLength).toBe(4);
  });
});

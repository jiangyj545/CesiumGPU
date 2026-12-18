/**
 * pntsDecoder.spec.ts – pnts 28 字节头 / 特征表语义 / 颜色优先级 / 量化位置 / 批次表单测。
 *
 * 规范依据（CesiumGS/3d-tiles `specification/TileFormats/PointCloud/README.adoc`，2026-12-18 核实）：
 * - 头部 28 字节 = magic('pnts')/version/byteLength/ftJsonLen/ftBinLen/btJsonLen/btBinLen（7×u32）；
 * - `POSITION = POSITION_QUANTIZED * QUANTIZED_VOLUME_SCALE / 65535 + QUANTIZED_VOLUME_OFFSET`；
 * - 颜色优先级 RGBA > RGB > RGB565 > CONSTANT_RGBA；RGB565 位布局 red 5 / green 6 / blue 5；
 * - 批次表行数：有 BATCH_ID 时 = BATCH_LENGTH，否则 = POINTS_LENGTH；
 * - 全部夹具为手工合成字节（数组构造），不依赖外部二进制文件。
 */
import { describe, expect, it } from 'vitest';
import { parsePnts } from '../../src/tileset/PntsDecoder';

const PNTS_MAGIC = 0x73746e70; // 'pnts' 小端（字节 p n t s）

function alignPad(startOffset: number, length: number): number {
  return (8 - ((startOffset + length) % 8)) % 8;
}

function toBytes(data: Uint8Array | ArrayBuffer | undefined): Uint8Array {
  if (!data) return new Uint8Array(0);
  return data instanceof ArrayBuffer ? new Uint8Array(data) : data;
}

const f32 = (values: number[]): Uint8Array => new Uint8Array(new Float32Array(values).buffer);
const u16 = (values: number[]): Uint8Array => new Uint8Array(new Uint16Array(values).buffer);
const u8 = (values: number[]): Uint8Array => new Uint8Array(values);

interface PntsParts {
  featureTableJson: object;
  featureTableBin?: Uint8Array | ArrayBuffer;
  batchTableJson?: object;
  batchTableBin?: Uint8Array | ArrayBuffer;
  /** 覆盖头部 byteLength 字段（负例）。 */
  byteLengthOverride?: number;
  version?: number;
  magic?: number;
}

/** 按规范拼一个 pnts：28B 头 + 空格补齐的 JSON + 二进制段 + 批次表（JSON 对齐 8 字节）。 */
function buildPnts(parts: PntsParts): ArrayBuffer {
  const ftJsonRaw = new TextEncoder().encode(JSON.stringify(parts.featureTableJson));
  const ftJsonLen = ftJsonRaw.length + alignPad(28, ftJsonRaw.length);
  const ftBin = toBytes(parts.featureTableBin);
  const btJsonRaw = parts.batchTableJson
    ? new TextEncoder().encode(JSON.stringify(parts.batchTableJson))
    : new Uint8Array(0);
  const btJsonPad = btJsonRaw.length > 0 ? alignPad(28 + ftJsonLen + ftBin.length, btJsonRaw.length) : 0;
  const btJsonLen = btJsonRaw.length + btJsonPad;
  const btBin = toBytes(parts.batchTableBin);
  const total = 28 + ftJsonLen + ftBin.length + btJsonLen + btBin.length;

  const out = new ArrayBuffer(total);
  const view = new DataView(out);
  const bytes = new Uint8Array(out);
  view.setUint32(0, parts.magic ?? PNTS_MAGIC, true);
  view.setUint32(4, parts.version ?? 1, true);
  view.setUint32(8, parts.byteLengthOverride ?? total, true);
  view.setUint32(12, ftJsonLen, true);
  view.setUint32(16, ftBin.length, true);
  view.setUint32(20, btJsonLen, true);
  view.setUint32(24, btBin.length, true);
  let off = 28;
  bytes.set(ftJsonRaw, off); off += ftJsonRaw.length;
  bytes.fill(0x20, off, off + alignPad(28, ftJsonRaw.length)); off += alignPad(28, ftJsonRaw.length);
  bytes.set(ftBin, off); off += ftBin.length;
  bytes.set(btJsonRaw, off); off += btJsonRaw.length;
  if (btJsonRaw.length > 0) { bytes.fill(0x20, off, off + btJsonPad); off += btJsonPad; }
  bytes.set(btBin, off);
  return out;
}

/** 规范 Positions-only 示例：4 个点（单位正方形四角）。 */
function buildSpecPositionsOnly(): ArrayBuffer {
  return buildPnts({
    featureTableJson: { POINTS_LENGTH: 4, POSITION: { byteOffset: 0 } },
    featureTableBin: f32([0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1]),
  });
}

describe('PntsDecoder.parsePnts 基本解析', () => {
  it('28B 头 + POSITION：位置逐值相等；无颜色 → 全白 DEFAULT；normals/batchIds 为 null', () => {
    const tile = parsePnts(buildSpecPositionsOnly());
    expect(tile.pointsLength).toBe(4);
    expect(Array.from(tile.positions)).toEqual([0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1]);
    // 无 RTC_CENTER：localPositions 与 positions 是同一数组引用
    expect(tile.localPositions).toBe(tile.positions);
    expect(tile.localPositions.length).toBe(12);
    expect(tile.colors.length).toBe(16);
    expect(Array.from(tile.colors.slice(0, 4))).toEqual([255, 255, 255, 255]);
    expect(tile.colors.every((c) => c === 255)).toBe(true);
    expect(tile.colorSource).toBe('DEFAULT');
    expect(tile.normals).toBeNull();
    expect(tile.batchIds).toBeNull();
    expect(tile.batchLength).toBeNull();
    expect(tile.batchTable).toBeNull();
    expect(tile.rtcCenter).toBeNull();
  });

  it('接受带 byteOffset 的 Uint8Array 子视图（cmpt 内瓦片场景）', () => {
    const inner = buildSpecPositionsOnly();
    const outer = new ArrayBuffer(inner.byteLength + 7);
    new Uint8Array(outer).set(new Uint8Array(inner), 3);
    const tile = parsePnts(new Uint8Array(outer, 3, inner.byteLength));
    expect(tile.pointsLength).toBe(4);
    expect(tile.positions[9]).toBe(1);
  });
});

describe('PntsDecoder 颜色语义（优先级 RGBA > RGB > RGB565 > CONSTANT_RGBA）', () => {
  it('RGB → RGBA8（alpha 补 255）', () => {
    const tile = parsePnts(
      buildPnts({
        featureTableJson: { POINTS_LENGTH: 2, POSITION: { byteOffset: 0 }, RGB: { byteOffset: 24 } },
        featureTableBin: new Uint8Array([...f32([0, 0, 0, 1, 1, 1]), 255, 0, 0, 0, 255, 0]),
      })
    );
    expect(tile.colorSource).toBe('RGB');
    expect(Array.from(tile.colors)).toEqual([255, 0, 0, 255, 0, 255, 0, 255]);
  });

  it('RGBA 优先于 RGB / RGB565 / CONSTANT_RGBA', () => {
    const bin = new Uint8Array([
      ...f32([0, 0, 0]),
      ...[10, 20, 30, 40],
      ...[1, 2, 3],
    ]);
    const tile = parsePnts(
      buildPnts({
        featureTableJson: {
          POINTS_LENGTH: 1,
          POSITION: { byteOffset: 0 },
          RGBA: { byteOffset: 12 },
          RGB: { byteOffset: 16 },
          CONSTANT_RGBA: [9, 9, 9, 9],
        },
        featureTableBin: bin,
      })
    );
    expect(tile.colorSource).toBe('RGBA');
    expect(Array.from(tile.colors)).toEqual([10, 20, 30, 40]);
  });

  it('RGB565 解码：纯红/纯绿/纯蓝/白/中间值（5-6-5）', () => {
    const tile = parsePnts(
      buildPnts({
        featureTableJson: { POINTS_LENGTH: 5, POSITION: { byteOffset: 0 }, RGB565: { byteOffset: 60 } },
        featureTableBin: new Uint8Array([
          ...f32([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
          ...u16([0xf800, 0x07e0, 0x001f, 0xffff, 0x1234]),
        ]),
      })
    );
    expect(tile.colorSource).toBe('RGB565');
    expect(Array.from(tile.colors)).toEqual([
      255, 0, 0, 255,
      0, 255, 0, 255,
      0, 0, 255, 255,
      255, 255, 255, 255,
      16, 69, 165, 255, // 0x1234: r=2/31, g=17/63, b=20/31 四舍五入到 8 位
    ]);
  });

  it('CONSTANT_RGBA（内嵌数组与二进制引用两种写法）', () => {
    const inline = parsePnts(
      buildPnts({
        featureTableJson: { POINTS_LENGTH: 2, POSITION: { byteOffset: 0 }, CONSTANT_RGBA: [10, 20, 30, 40] },
        featureTableBin: f32([0, 0, 0, 1, 1, 1]),
      })
    );
    expect(inline.colorSource).toBe('CONSTANT_RGBA');
    expect(Array.from(inline.colors)).toEqual([10, 20, 30, 40, 10, 20, 30, 40]);

    const binary = parsePnts(
      buildPnts({
        featureTableJson: {
          POINTS_LENGTH: 1,
          POSITION: { byteOffset: 4 },
          CONSTANT_RGBA: { byteOffset: 0 },
        },
        featureTableBin: new Uint8Array([...u8([1, 2, 3, 4]), ...f32([5, 6, 7])]),
      })
    );
    expect(Array.from(binary.colors)).toEqual([1, 2, 3, 4]);
  });
});

describe('PntsDecoder 位置量化 / RTC_CENTER / 法线', () => {
  it('POSITION_QUANTIZED + VOLUME_OFFSET/SCALE（规范示例：-250..250 四角）', () => {
    const tile = parsePnts(
      buildPnts({
        featureTableJson: {
          POINTS_LENGTH: 4,
          QUANTIZED_VOLUME_OFFSET: [-250, 0, -250],
          QUANTIZED_VOLUME_SCALE: [500, 0, 500],
          POSITION_QUANTIZED: { byteOffset: 0 },
        },
        featureTableBin: u16([0, 0, 0, 65535, 0, 0, 0, 0, 65535, 65535, 0, 65535]),
      })
    );
    const p = Array.from(tile.positions);
    const expected = [-250, 0, -250, 250, 0, -250, -250, 0, 250, 250, 0, 250];
    p.forEach((v, i) => expect(v).toBeCloseTo(expected[i], 4));
  });

  it('POSITION 与 POSITION_QUANTIZED 并存 → 取 POSITION（规范）', () => {
    const tile = parsePnts(
      buildPnts({
        featureTableJson: {
          POINTS_LENGTH: 1,
          POSITION: { byteOffset: 0 },
          POSITION_QUANTIZED: { byteOffset: 12 },
          QUANTIZED_VOLUME_OFFSET: [0, 0, 0],
          QUANTIZED_VOLUME_SCALE: [100, 100, 100],
        },
        featureTableBin: new Uint8Array([...f32([1.5, 2.5, 3.5]), ...u16([65535, 65535, 65535])]),
      })
    );
    expect(Array.from(tile.positions)).toEqual([1.5, 2.5, 3.5]);
  });

  it('RTC_CENTER 加进 positions 并保留 rtcCenter（内嵌 / 二进制引用）', () => {
    const inline = parsePnts(
      buildPnts({
        featureTableJson: { POINTS_LENGTH: 2, RTC_CENTER: [10, 20, 30], POSITION: { byteOffset: 0 } },
        featureTableBin: f32([1, 2, 3, -1, -2, -3]),
      })
    );
    expect(inline.rtcCenter).toEqual([10, 20, 30]);
    expect(Array.from(inline.positions)).toEqual([11, 22, 33, 9, 18, 27]);
    // localPositions = 未加 RTC 的原始局部坐标（精确 f32），与 positions 不是同一数组
    expect(Array.from(inline.localPositions)).toEqual([1, 2, 3, -1, -2, -3]);
    expect(inline.localPositions).not.toBe(inline.positions);

    const binary = parsePnts(
      buildPnts({
        featureTableJson: { POINTS_LENGTH: 1, RTC_CENTER: { byteOffset: 0 }, POSITION: { byteOffset: 12 } },
        featureTableBin: new Uint8Array([...f32([100, 200, 300]), ...f32([1, 2, 3])]),
      })
    );
    expect(binary.rtcCenter).toEqual([100, 200, 300]);
    expect(Array.from(binary.positions)).toEqual([101, 202, 303]);
    expect(Array.from(binary.localPositions)).toEqual([1, 2, 3]);
  });

  it('localPositions 保留精确 f32 局部坐标；positions = f32(local + rtc) 在大 RTC 下有可见舍入', () => {
    const raw = [0.1, -0.2, 0.3, 1.0000001, 2.5, -3.75];
    const rtc: [number, number, number] = [1215013.8, -4736316.7, 4081608.4]; // 规范示例量级的 RTC_CENTER
    const tile = parsePnts(
      buildPnts({
        featureTableJson: { POINTS_LENGTH: 2, RTC_CENTER: rtc, POSITION: { byteOffset: 0 } },
        featureTableBin: f32(raw),
      })
    );
    expect(tile.rtcCenter).toEqual([Math.fround(rtc[0]), Math.fround(rtc[1]), Math.fround(rtc[2])]); // 规范 float32[3]
    const rtcF = tile.rtcCenter!;
    for (let i = 0; i < raw.length; i++) {
      expect(tile.localPositions[i]).toBe(Math.fround(raw[i])); // 逐位等于原始 f32
      expect(tile.positions[i]).toBe(Math.fround(tile.localPositions[i] + rtcF[i % 3]));
    }
    // 折进 f32 的 positions 与 f64 精确值相差 ≈0.025 m（1.2e6 处 f32 ulp = 0.125）
    expect(Math.abs(tile.positions[0] - (tile.localPositions[0] + rtcF[0]))).toBeGreaterThan(0.01);
  });

  it('量化位置 + RTC：localPositions 为反量化结果（不含 RTC），positions = local + RTC', () => {
    const tile = parsePnts(
      buildPnts({
        featureTableJson: {
          POINTS_LENGTH: 2,
          QUANTIZED_VOLUME_OFFSET: [-250, 0, -250],
          QUANTIZED_VOLUME_SCALE: [500, 0, 500],
          POSITION_QUANTIZED: { byteOffset: 0 },
          RTC_CENTER: [1000, 0, 0],
        },
        featureTableBin: u16([0, 0, 0, 65535, 0, 65535]),
      })
    );
    expect(Array.from(tile.localPositions)).toEqual([-250, 0, -250, 250, 0, 250]);
    expect(tile.localPositions).not.toBe(tile.positions);
    const rtc = [1000, 0, 0];
    tile.positions.forEach((v, i) => expect(v).toBeCloseTo(tile.localPositions[i] + rtc[i % 3], 5));
    expect(tile.positions[0]).toBeCloseTo(750, 5);
    expect(tile.positions[3]).toBeCloseTo(1250, 5);
  });

  it('NORMAL 直接读出；NORMAL_OCT16P 解码（规范示例 128,255 ≈ 正上）', () => {
    const plain = parsePnts(
      buildPnts({
        featureTableJson: { POINTS_LENGTH: 1, POSITION: { byteOffset: 0 }, NORMAL: { byteOffset: 12 } },
        featureTableBin: f32([0, 0, 0, 0, 1, 0]),
      })
    );
    expect(Array.from(plain.normals!)).toEqual([0, 1, 0]);

    const oct = parsePnts(
      buildPnts({
        featureTableJson: { POINTS_LENGTH: 2, POSITION: { byteOffset: 0 }, NORMAL_OCT16P: { byteOffset: 24 } },
        featureTableBin: new Uint8Array([...f32([0, 0, 0, 1, 1, 1]), 128, 255, 128, 255]),
      })
    );
    expect(oct.normals!.length).toBe(6);
    expect(oct.normals![0]).toBeCloseTo(0, 2);
    expect(oct.normals![1]).toBeCloseTo(1, 2);
    expect(oct.normals![2]).toBeCloseTo(0, 1);
  });
});

describe('PntsDecoder 批次表与 BATCH_ID', () => {
  it('规范 Batched points 示例：BATCH_ID UNSIGNED_BYTE + BATCH_LENGTH 2 + JSON 批次表', () => {
    const tile = parsePnts(
      buildPnts({
        featureTableJson: {
          POINTS_LENGTH: 4,
          BATCH_LENGTH: 2,
          POSITION: { byteOffset: 0 },
          BATCH_ID: { byteOffset: 48, componentType: 'UNSIGNED_BYTE' },
        },
        featureTableBin: new Uint8Array([...f32([0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1]), 0, 0, 1, 1]),
        batchTableJson: { names: ['object1', 'object2'] },
      })
    );
    expect(tile.batchIds).toBeInstanceOf(Uint8Array);
    expect(Array.from(tile.batchIds!)).toEqual([0, 0, 1, 1]);
    expect(tile.batchLength).toBe(2);
    expect(tile.batchTable).toEqual({ names: ['object1', 'object2'] });
  });

  it('BATCH_ID 缺省 UNSIGNED_SHORT；UNSIGNED_INT 也允许', () => {
    const u16Tile = parsePnts(
      buildPnts({
        featureTableJson: {
          POINTS_LENGTH: 1,
          BATCH_LENGTH: 10,
          POSITION: { byteOffset: 0 },
          BATCH_ID: { byteOffset: 12 },
        },
        featureTableBin: new Uint8Array([...f32([0, 0, 0]), ...u16([7])]),
      })
    );
    expect(u16Tile.batchIds).toBeInstanceOf(Uint16Array);
    expect(Array.from(u16Tile.batchIds!)).toEqual([7]);

    const u32Tile = parsePnts(
      buildPnts({
        featureTableJson: {
          POINTS_LENGTH: 1,
          BATCH_LENGTH: 10,
          POSITION: { byteOffset: 0 },
          BATCH_ID: { byteOffset: 12, componentType: 'UNSIGNED_INT' },
        },
        featureTableBin: new Uint8Array([...f32([0, 0, 0]), ...new Uint8Array(new Uint32Array([9]).buffer)]),
      })
    );
    expect(u32Tile.batchIds).toBeInstanceOf(Uint32Array);
    expect(Array.from(u32Tile.batchIds!)).toEqual([9]);
  });

  it('无 BATCH_ID 时批次表按逐点 POINTS_LENGTH 行；二进制列展开', () => {
    const tile = parsePnts(
      buildPnts({
        featureTableJson: {
          POINTS_LENGTH: 2,
          POSITION: { byteOffset: 0 },
        },
        featureTableBin: f32([0, 0, 0, 1, 1, 1]),
        batchTableJson: {
          names: ['point1', 'point2'],
          height: { byteOffset: 0, componentType: 'FLOAT', type: 'SCALAR' },
          id: { byteOffset: 8, componentType: 'UNSIGNED_INT', type: 'SCALAR' },
        },
        batchTableBin: new Uint8Array([...f32([1.5, 2.5]), ...new Uint8Array(new Uint32Array([10, 20]).buffer)]),
      })
    );
    // 无 BATCH_ID → 批次表按逐点 2 行展开
    expect(tile.batchLength).toBeNull();
    expect(tile.batchTable).toEqual({
      names: ['point1', 'point2'],
      height: [1.5, 2.5],
      id: [10, 20],
    });
  });
});

describe('PntsDecoder 严格错误处理（反例）', () => {
  const posOnly = { POINTS_LENGTH: 1, POSITION: { byteOffset: 0 } };

  it('坏 magic / 版本不符 → 抛错', () => {
    expect(() => parsePnts(buildPnts({ featureTableJson: posOnly, featureTableBin: f32([0, 0, 0]), magic: 0x12345678 }))).toThrow(
      /PntsDecoder: bad magic/
    );
    expect(() => parsePnts(buildPnts({ featureTableJson: posOnly, featureTableBin: f32([0, 0, 0]), version: 2 }))).toThrow(
      /PntsDecoder: unsupported pnts version 2/
    );
  });

  it('buffer 过小 / byteLength 越界 / 表段越界 / 截断 → 抛错', () => {
    const good = buildSpecPositionsOnly();
    expect(() => parsePnts(good.slice(0, 20))).toThrow(/too small/);
    expect(() =>
      parsePnts(buildPnts({ featureTableJson: posOnly, featureTableBin: f32([0, 0, 0]), byteLengthOverride: 24 }))
    ).toThrow(/byteLength 24 out of range/);
    expect(() =>
      parsePnts(buildPnts({ featureTableJson: posOnly, featureTableBin: f32([0, 0, 0]), byteLengthOverride: 9999 }))
    ).toThrow(/out of range/);
    // 头部声称表段比 byteLength 大
    const bad = buildPnts({ featureTableJson: posOnly, featureTableBin: f32([0, 0, 0]) });
    new DataView(bad).setUint32(8, 28, true); // byteLength = 28 < 表段结束
    expect(() => parsePnts(bad)).toThrow(/beyond tile byteLength 28/);
    // 实际 buffer 被截断（byteLength 字段仍为原值）
    const truncated = buildSpecPositionsOnly().slice(0, 40);
    expect(() => parsePnts(truncated)).toThrow(/out of range/);
  });

  it('缺 POINTS_LENGTH / POINTS_LENGTH = 0 / 缺位置语义 / 量化缺 volume → 抛错', () => {
    expect(() =>
      parsePnts(buildPnts({ featureTableJson: { POSITION: { byteOffset: 0 } }, featureTableBin: f32([0, 0, 0]) }))
    ).toThrow(/missing required POINTS_LENGTH/);
    expect(() =>
      parsePnts(buildPnts({ featureTableJson: { POINTS_LENGTH: 0 }, featureTableBin: u8([]) }))
    ).toThrow(/POINTS_LENGTH must be greater than zero/);
    expect(() => parsePnts(buildPnts({ featureTableJson: { POINTS_LENGTH: 1 } }))).toThrow(
      /must define POSITION or POSITION_QUANTIZED/
    );
    expect(() =>
      parsePnts(
        buildPnts({
          featureTableJson: { POINTS_LENGTH: 1, POSITION_QUANTIZED: { byteOffset: 0 } },
          featureTableBin: u16([0, 0, 0]),
        })
      )
    ).toThrow(/QUANTIZED_VOLUME_OFFSET and QUANTIZED_VOLUME_SCALE/);
  });

  it('POSITION 越界 / BATCH_ID 非法分量 / 缺 BATCH_LENGTH / 未知 required 扩展 → 抛错', () => {
    expect(() =>
      parsePnts(
        buildPnts({ featureTableJson: { POINTS_LENGTH: 2, POSITION: { byteOffset: 100 } }, featureTableBin: f32([0, 0, 0]) })
      )
    ).toThrow(/exceeds binary body/);

    expect(() =>
      parsePnts(
        buildPnts({
          featureTableJson: {
            POINTS_LENGTH: 1,
            BATCH_LENGTH: 1,
            POSITION: { byteOffset: 0 },
            BATCH_ID: { byteOffset: 12, componentType: 'FLOAT' },
          },
          featureTableBin: f32([0, 0, 0, 1]),
        })
      )
    ).toThrow(/BATCH_ID componentType/);

    expect(() =>
      parsePnts(
        buildPnts({
          featureTableJson: { POINTS_LENGTH: 1, POSITION: { byteOffset: 0 }, BATCH_ID: { byteOffset: 12 } },
          featureTableBin: new Uint8Array([...f32([0, 0, 0]), ...u16([0])]),
        })
      )
    ).toThrow(/BATCH_LENGTH must be defined/);

    expect(() =>
      parsePnts(
        buildPnts({
          featureTableJson: {
            ...posOnly,
            extensionsRequired: ['3DTILES_draco_point_compression'],
          },
          featureTableBin: f32([0, 0, 0]),
        })
      )
    ).toThrow(/unsupported required extension\(s\): 3DTILES_draco_point_compression/);
  });

  it('BATCH_ID ≥ BATCH_LENGTH → 抛错（batchId 必须 < batchLength，防拾取串到相邻 feature）', () => {
    expect(() =>
      parsePnts(
        buildPnts({
          featureTableJson: {
            POINTS_LENGTH: 4,
            BATCH_LENGTH: 2,
            POSITION: { byteOffset: 0 },
            BATCH_ID: { byteOffset: 48, componentType: 'UNSIGNED_BYTE' },
          },
          featureTableBin: new Uint8Array([...f32([0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1]), 0, 0, 1, 2]),
        })
      )
    ).toThrow(/PntsDecoder: BATCH_ID 2 exceeds batchLength 2/);
  });

  it('批次表二进制区缺失但列引用二进制 → 抛错；batchTable 二进制长度配 JSON 长度 0 → 抛错', () => {
    expect(() =>
      parsePnts(
        buildPnts({
          featureTableJson: posOnly,
          featureTableBin: f32([0, 0, 0]),
          batchTableJson: { h: { byteOffset: 0, componentType: 'FLOAT', type: 'SCALAR' } },
        })
      )
    ).toThrow(/requires the batch table binary body/);

    const bad = buildPnts({ featureTableJson: posOnly, featureTableBin: f32([0, 0, 0]) });
    new DataView(bad).setUint32(24, 8, true); // batchTableBinaryByteLength = 8 而 batchTableJSONByteLength = 0
    expect(() => parsePnts(bad)).toThrow(/batchTableBinaryByteLength/);
  });
});

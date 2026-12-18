/**
 * cmptDecoder.spec.ts – cmpt 16 字节头 / 内瓦片遍历 / 嵌套展开 / 对齐填充 / 反例单测。
 *
 * 规范依据（CesiumGS/3d-tiles `specification/TileFormats/Composite/README.adoc`，2026-12-18 核实）：
 * - 头部 16 字节 = magic('cmpt') / version 1 / byteLength / tilesLength（4×u32）；
 * - **内瓦片没有额外前缀**：内瓦片就是完整瓦片；所有 1 版瓦片格式前 12 字节均为 magic/version/byteLength，
 *   遍历用「内瓦片自身偏移 8 的 byteLength（含其头）」推进，`byteOffset += tileByteLength`（同 CesiumJS
 *   Composite3DTileContent）——设计稿「[magic][byteLength][瓦片体] 8 字节前缀」经核实不存在；
 * - 瓦片 byteLength 须 8 字节对齐（夹具里用 0 填充到 8 的倍数）；
 * - 注意：仓内既有 `B3dmDecoder.ts` 的 28 字节头布局漏了规范里的 `byteLength` 字段（sample-city 夹具同布局），
 *   本文件的 b3dm 夹具按**规范**布局构造（byteLength 在偏移 8）；内嵌 b3dm 的解析不在本模块范围。
 */
import { describe, expect, it } from 'vitest';
import { parseCmpt, readTileMagic } from '../../src/tileset/CmptDecoder';
import { parseI3dm } from '../../src/tileset/I3dmDecoder';
import { parsePnts } from '../../src/tileset/PntsDecoder';
import { buildMinimalGlb } from '../loader/helpers';

const text = (s: string): Uint8Array => new TextEncoder().encode(s);

function padTo8(length: number): number {
  return (8 - (length % 8)) % 8;
}

function withPadding(bytes: Uint8Array): Uint8Array {
  const pad = padTo8(bytes.length);
  const out = new Uint8Array(bytes.length + pad);
  out.set(bytes, 0);
  return out;
}

/** 规范布局的最小 b3dm：28B 头（magic/version/byteLength/4 个表长，无 gltfFormat）+ GLB + 尾部填充。 */
function buildSpecB3dm(): Uint8Array {
  const glb = new Uint8Array(buildMinimalGlb());
  const total = 28 + glb.length + padTo8(28 + glb.length);
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  out.set(text('b3dm'), 0);
  view.setUint32(4, 1, true);
  view.setUint32(8, total, true); // 规范 b3dm：byteLength 在偏移 8
  view.setUint32(12, 0, true); // featureTableJSONByteLength
  view.setUint32(16, 0, true); // featureTableBinaryByteLength
  view.setUint32(20, 0, true); // batchTableJSONByteLength
  view.setUint32(24, 0, true); // batchTableBinaryByteLength
  out.set(glb, 28);
  return out;
}

/** 规范布局的最小 pnts：28B 头 + 空格补齐 JSON + 1 点 POSITION（12B + 填充）。 */
function buildSpecPnts(): Uint8Array {
  const jsonRaw = text('{"POINTS_LENGTH":1,"POSITION":{"byteOffset":0}}');
  const jsonLen = jsonRaw.length + padTo8(28 + jsonRaw.length);
  const binLen = 12 + padTo8(12); // 16：12B float32×3 + 4B 填充
  const total = 28 + jsonLen + binLen;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  out.set(text('pnts'), 0);
  view.setUint32(4, 1, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonLen, true);
  view.setUint32(16, binLen, true);
  view.setUint32(20, 0, true);
  view.setUint32(24, 0, true);
  out.set(jsonRaw, 28);
  out.fill(0x20, 28 + jsonRaw.length, 28 + jsonLen);
  new Float32Array(out.buffer, 28 + jsonLen, 3).set([1.25, -2.5, 3.75]);
  return out;
}

/** 规范布局的最小 i3dm：32B 头 + gltfFormat=0 + URI 'm.glb'（空格补齐）。 */
function buildSpecI3dm(): Uint8Array {
  const jsonRaw = text('{"INSTANCES_LENGTH":1,"POSITION":{"byteOffset":0}}');
  const jsonLen = jsonRaw.length + padTo8(32 + jsonRaw.length);
  const binLen = 16; // 12B float32×3 + 4B 填充
  const uri = text('m.glb');
  const uriLen = uri.length + padTo8(32 + jsonLen + binLen + uri.length);
  const total = 32 + jsonLen + binLen + uriLen;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  out.set(text('i3dm'), 0);
  view.setUint32(4, 1, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonLen, true);
  view.setUint32(16, binLen, true);
  view.setUint32(20, 0, true);
  view.setUint32(24, 0, true);
  view.setUint32(28, 0, true); // gltfFormat 0 = URI
  out.set(jsonRaw, 32);
  out.fill(0x20, 32 + jsonRaw.length, 32 + jsonLen);
  new Float32Array(out.buffer, 32 + jsonLen, 3).set([4, 5, 6]);
  out.set(uri, 32 + jsonLen + binLen);
  out.fill(0x20, 32 + jsonLen + binLen + uri.length);
  return out;
}

interface CmptOpts {
  magic?: string;
  version?: number;
  byteLengthOverride?: number;
  tilesLengthOverride?: number;
}

/** 拼一个 cmpt：16B 头 + 内瓦片（调用方保证各内瓦片 8 字节对齐）。 */
function buildCmpt(innerTiles: Uint8Array[], opts: CmptOpts = {}): Uint8Array {
  const total = 16 + innerTiles.reduce((sum, t) => sum + t.length, 0);
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  out.set(text(opts.magic ?? 'cmpt'), 0);
  view.setUint32(4, opts.version ?? 1, true);
  view.setUint32(8, opts.byteLengthOverride ?? total, true);
  view.setUint32(12, opts.tilesLengthOverride ?? innerTiles.length, true);
  let off = 16;
  for (const tile of innerTiles) {
    out.set(tile, off);
    off += tile.length;
  }
  return out;
}

/** 通用 1 版瓦片（12B 公共头 + 任意体），体用 0 补齐到 8 字节对齐。 */
function makeTile(magic: string, body: Uint8Array, opts: { version?: number } = {}): Uint8Array {
  const paddedBody = withPadding(body);
  const total = 12 + paddedBody.length;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  out.set(text(magic), 0);
  view.setUint32(4, opts.version ?? 1, true);
  view.setUint32(8, total, true);
  out.set(paddedBody, 12);
  return out;
}

describe('CmptDecoder.parseCmpt', () => {
  it('16B 头 + [pnts, b3dm]：按内瓦片 byteLength 推进；pnts 切片可直接交 parsePnts', () => {
    const pnts = buildSpecPnts();
    const b3dm = buildSpecB3dm();
    const cmpt = buildCmpt([pnts, b3dm]);
    const buffer = cmpt.buffer.slice(cmpt.byteOffset, cmpt.byteOffset + cmpt.byteLength) as ArrayBuffer;
    const tiles = parseCmpt(buffer);
    expect(tiles).toHaveLength(2);

    expect(tiles[0].magic).toBe('pnts');
    expect(tiles[0].path).toBe('0');
    expect(tiles[0].byteOffset).toBe(16);
    expect(tiles[0].byteLength).toBe(pnts.length);
    expect(Array.from(tiles[0].data)).toEqual(Array.from(pnts));
    expect(tiles[0].data.buffer).toBe(buffer); // 零拷贝视图

    const innerPnts = parsePnts(tiles[0].data);
    expect(innerPnts.pointsLength).toBe(1);
    expect(Array.from(innerPnts.positions)).toEqual([1.25, -2.5, 3.75]);

    expect(tiles[1].magic).toBe('b3dm');
    expect(tiles[1].path).toBe('1');
    expect(tiles[1].byteOffset).toBe(16 + pnts.length);
    expect(tiles[1].byteLength).toBe(b3dm.length);
    expect(readTileMagic(tiles[1].data)).toBe('b3dm');
    // 规范 b3dm 夹具：偏移 8 是完整的 byteLength
    expect(new DataView(tiles[1].data.buffer, tiles[1].data.byteOffset).getUint32(8, true)).toBe(b3dm.length);
    // 剥出的 GLB 以 glTF 魔数开头
    expect(new DataView(tiles[1].data.buffer, tiles[1].data.byteOffset).getUint32(28, true)).toBe(0x46546c67);
  });

  it('嵌套 cmpt 深度优先展开：路径 "0"、"1_0"、"1_1" 与偏移精确', () => {
    const pntsA = buildSpecPnts();
    const i3dm = buildSpecI3dm();
    const pntsB = buildSpecPnts();
    const nested = buildCmpt([i3dm, pntsB]);
    const outer = buildCmpt([pntsA, nested]);

    const tiles = parseCmpt(outer.slice().buffer);
    expect(tiles.map((t) => t.magic)).toEqual(['pnts', 'i3dm', 'pnts']);
    expect(tiles.map((t) => t.path)).toEqual(['0', '1_0', '1_1']);
    expect(tiles[0].byteOffset).toBe(16);
    expect(tiles[1].byteOffset).toBe(16 + pntsA.length + 16);
    expect(tiles[2].byteOffset).toBe(16 + pntsA.length + 16 + i3dm.length);
    expect(tiles[1].byteLength).toBe(i3dm.length);
    expect(tiles[2].byteLength).toBe(pntsB.length);
    // 嵌套层里的 i3dm 也是真瓦片：切片直接交 parseI3dm 可还原外链 URI
    expect(parseI3dm(tiles[1].data).gltfUri).toBe('m.glb');
  });

  it('maxDepth：默认 4 层可展开；超过 maxDepth 抛错；非法 maxDepth 抛错', () => {
    const pnts = buildSpecPnts();
    const level3 = buildCmpt([buildCmpt([buildCmpt([pnts])])]); // 3 层 cmpt 嵌套
    expect(parseCmpt(level3.slice().buffer, 4)).toHaveLength(1);
    expect(parseCmpt(level3.slice().buffer, 3)).toHaveLength(1);
    expect(() => parseCmpt(level3.slice().buffer, 2)).toThrow(/exceeds maxDepth 2/);
    expect(() => parseCmpt(level3.slice().buffer, 0)).toThrow(/maxDepth must be a positive integer/);
  });

  it('readTileMagic 读 4 字节 magic；不足 4 字节抛错', () => {
    expect(readTileMagic(buildSpecPnts())).toBe('pnts');
    expect(readTileMagic(buildCmpt([buildSpecPnts()]))).toBe('cmpt');
    expect(() => readTileMagic(new ArrayBuffer(3))).toThrow(/too small/);
  });
});

describe('CmptDecoder 严格错误处理（反例）', () => {
  it('坏 magic / 版本不符 / buffer 过小 / byteLength 越界 → 抛错', () => {
    const pnts = buildSpecPnts();
    expect(() => parseCmpt(buildCmpt([pnts], { magic: 'xxxx' }).slice().buffer)).toThrow(/bad magic "xxxx"/);
    expect(() => parseCmpt(buildCmpt([pnts], { version: 2 }).slice().buffer)).toThrow(/unsupported cmpt version 2/);
    expect(() => parseCmpt(new ArrayBuffer(10))).toThrow(/too small/);
    expect(() => parseCmpt(buildCmpt([pnts], { byteLengthOverride: 9999 }).slice().buffer)).toThrow(/out of range/);
  });

  it('内瓦片被截断（tilesLength 偏大）/ 未知内 magic / 内版本不符 / 内 byteLength 越界 → 抛错', () => {
    const pnts = buildSpecPnts();
    expect(() =>
      parseCmpt(buildCmpt([pnts], { tilesLengthOverride: 2 }).slice().buffer)
    ).toThrow(/inner tile 1 of 2 at offset .* is truncated/);

    expect(() => parseCmpt(buildCmpt([makeTile('abcd', new Uint8Array(4))]).slice().buffer)).toThrow(
      /inner tile 0 \("0"\) at offset 16 has unknown magic "abcd"/
    );

    expect(() => parseCmpt(buildCmpt([makeTile('b3dm', new Uint8Array(8), { version: 5 })]).slice().buffer)).toThrow(
      /inner tile 0 \("0", magic "b3dm"\) has unsupported version 5/
    );

    // 内瓦片 byteLength 改大 → 越出 cmpt 末尾
    const badInner = makeTile('b3dm', new Uint8Array(8));
    new DataView(badInner.buffer).setUint32(8, badInner.length + 64, true);
    expect(() => parseCmpt(buildCmpt([badInner]).slice().buffer)).toThrow(/byteLength .* out of range/);

    // 内瓦片 byteLength 改小到 < 12（连公共头都装不下）
    const tinyInner = makeTile('b3dm', new Uint8Array(8));
    new DataView(tinyInner.buffer).setUint32(8, 4, true);
    expect(() => parseCmpt(buildCmpt([tinyInner]).slice().buffer)).toThrow(/byteLength 4 out of range/);

    // 嵌套 cmpt 自身版本不符（在外层遍历到它时就被公共头 version 拦下）
    const badNested = buildCmpt([pnts], { version: 3 });
    expect(() => parseCmpt(buildCmpt([badNested]).slice().buffer)).toThrow(
      /inner tile 0 \("0", magic "cmpt"\) has unsupported version 3/
    );
  });

  it('接受带 byteOffset 的子视图输入（cmpt 内嵌于其它容器）', () => {
    const cmpt = buildCmpt([buildSpecPnts(), buildSpecI3dm()]);
    const outer = new Uint8Array(cmpt.length + 5);
    outer.set(cmpt, 5);
    const tiles = parseCmpt(outer.subarray(5));
    expect(tiles.map((t) => t.magic)).toEqual(['pnts', 'i3dm']);
  });
});

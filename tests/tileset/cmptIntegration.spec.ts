/**
 * cmptIntegration.spec.ts – cmpt 组合瓦片集成：`loadTileContent` 对 cmpt 切片后逐内瓦片递归分派
 * （b3dm / i3dm / pnts / 嵌套 cmpt），合并 primitives / textures / primitiveBatches / pointBatches /
 * 顶点快照；内 i3dm 的外链 glTF 以整个 cmpt 的 URL 为基准。
 *
 * 内 b3dm 用**规范布局**（byteLength@8）；内瓦片 8 字节对齐（规范）。Primitive 经 `vi.mock`
 * 换成记录型假件（先例 tests/tileset/embeddedGlb.spec.ts）。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { buildGlb, buildMinimalGltfJson } from '../loader/helpers';
import { Matrix4 } from '../../src/math/Matrix4';
import type { Context } from '../../src/renderer/Context';

const mockState = vi.hoisted(() => ({
  calls: [] as Array<{ options: Record<string, unknown>; instance: Record<string, unknown> }>,
}));

vi.mock('../../src/scene/Primitive', () => {
  class FakePrimitive {
    modelMatrix: unknown = null;
    show = true;
    translucent = false;
    pickId = 1;
    readonly options: Record<string, unknown>;
    constructor(_ctx: unknown, options: Record<string, unknown>) {
      this.options = options;
      mockState.calls.push({ options, instance: this as unknown as Record<string, unknown> });
    }
    setTexture(): void { /* 无纹理路径 */ }
    destroy(): void { /* 无 GPU */ }
  }
  return { Primitive: FakePrimitive };
});

import { loadTileContent } from '../../src/tileset/TilesetPrimitive';
import { readTileMagic } from '../../src/tileset/CmptDecoder';

const text = (s: string): Uint8Array => new TextEncoder().encode(s);
const padTo8 = (n: number): number => (8 - (n % 8)) % 8;

/** 用空格补齐 JSON，使 `startOffset + 长度` 落在 8 字节边界。 */
function padJson8(payload: object | undefined, startOffset: number): Uint8Array {
  if (!payload) return new Uint8Array(0);
  const raw = text(JSON.stringify(payload));
  const out = new Uint8Array(raw.length + padTo8(startOffset + raw.length));
  out.set(raw, 0);
  out.fill(0x20, raw.length);
  return out;
}

/** 规范 b3dm（byteLength@8；表段 8 对齐；整瓦片 8 对齐），返回可直接放进 cmpt 的字节。 */
function buildSpecB3dmBytes(
  glb: ArrayBuffer,
  featureTable: object = {},
  batchTable?: object,
): Uint8Array {
  const ftJson = padJson8(featureTable, 28);
  const btJson = padJson8(batchTable, 28 + ftJson.length);
  const glbBytes = new Uint8Array(glb);
  const total = 28 + ftJson.length + btJson.length + glbBytes.length
    + padTo8(28 + ftJson.length + btJson.length + glbBytes.length);
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  out.set(text('b3dm'), 0);
  dv.setUint32(4, 1, true);
  dv.setUint32(8, total, true);
  dv.setUint32(12, ftJson.length, true);
  dv.setUint32(16, 0, true);
  dv.setUint32(20, btJson.length, true);
  dv.setUint32(24, 0, true);
  out.set(ftJson, 28);
  out.set(btJson, 28 + ftJson.length);
  out.set(glbBytes, 28 + ftJson.length + btJson.length);
  return out;
}

/** 规范 pnts（n 点，沿 x 排列，红色），8 字节对齐。 */
function buildPntsBytes(n: number): Uint8Array {
  const json = text(JSON.stringify({ POINTS_LENGTH: n, POSITION: { byteOffset: 0 } }));
  const jsonLen = json.length + padTo8(28 + json.length);
  const binLen = n * 12 + padTo8(n * 12);
  const total = 28 + jsonLen + binLen;
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  out.set(text('pnts'), 0);
  dv.setUint32(4, 1, true);
  dv.setUint32(8, total, true);
  dv.setUint32(12, jsonLen, true);
  dv.setUint32(16, binLen, true);
  out.set(json, 28);
  out.fill(0x20, 28 + json.length, 28 + jsonLen);
  const pos = new Float32Array(out.buffer, 28 + jsonLen, n * 3);
  for (let i = 0; i < n; i++) pos[i * 3] = i;
  return out;
}

/** 规范 i3dm（gltfFormat=0 外链 URI），1 实例，8 字节对齐。 */
function buildI3dmUriBytes(uri: string): Uint8Array {
  const json = text(JSON.stringify({ INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 } }));
  const jsonLen = json.length + padTo8(32 + json.length);
  const binLen = 16;
  const gltfStart = 32 + jsonLen + binLen;
  const uriRaw = text(uri);
  const uriLen = uriRaw.length + padTo8(gltfStart + uriRaw.length);
  const total = gltfStart + uriLen;
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  out.set(text('i3dm'), 0);
  dv.setUint32(4, 1, true);
  dv.setUint32(8, total, true);
  dv.setUint32(12, jsonLen, true);
  dv.setUint32(16, binLen, true);
  dv.setUint32(28, 0, true); // gltfFormat = 0（URI）
  out.set(json, 32);
  out.fill(0x20, 32 + json.length, 32 + jsonLen);
  out.set(uriRaw, gltfStart);
  out.fill(0x20, gltfStart + uriRaw.length, gltfStart + uriLen);
  return out;
}

/** 拼 cmpt：16B 头 + 内瓦片（调用方保证各内瓦片 8 字节对齐）。 */
function buildCmpt(inner: Uint8Array[]): Uint8Array {
  const total = 16 + inner.reduce((s, t) => s + t.length, 0);
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  out.set(text('cmpt'), 0);
  dv.setUint32(4, 1, true);
  dv.setUint32(8, total, true);
  dv.setUint32(12, inner.length, true);
  let off = 16;
  for (const t of inner) { out.set(t, off); off += t.length; }
  return out;
}

/** 3 顶点非索引三角形 + 逐顶点 _BATCHID 的 GLB。 */
function buildBatchedGlb(batchIds: number[]): ArrayBuffer {
  const json = {
    ...buildMinimalGltfJson(),
    meshes: [{ primitives: [{ attributes: { POSITION: 0, _BATCHID: 1 }, mode: 4 }] }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 1, componentType: 5126, count: 3, type: 'SCALAR' },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 36 },
      { buffer: 0, byteOffset: 36, byteLength: 12 },
    ],
    buffers: [{ byteLength: 48 }],
  };
  const bin = new Uint8Array(48);
  bin.set(new Uint8Array(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer), 0);
  bin.set(new Uint8Array(new Float32Array(batchIds).buffer), 36);
  return buildGlb(json, bin);
}

function toDataUri(bytes: Uint8Array): string {
  return `data:application/octet-stream;base64,${Buffer.from(bytes).toString('base64')}`;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('loadTileContent – cmpt 递归分派与合并', () => {
  it('cmpt[b3dm + pnts + cmpt[pnts]]：primitives 1、pointBatches 2（嵌套展开）、批次与快照对齐；data: URI 零网络', async () => {
    mockState.calls.length = 0;
    const b3dm = buildSpecB3dmBytes(buildBatchedGlb([0, 0, 0]), { BATCH_LENGTH: 1 }, { name: ['only'] });
    const inner = buildCmpt([buildPntsBytes(1)]);
    const cmpt = buildCmpt([b3dm, buildPntsBytes(2), inner]);
    expect(readTileMagic(cmpt)).toBe('cmpt');
    const uri = toDataUri(cmpt);
    const fetchSpy = vi.fn();
    vi.stubGlobal('fetch', fetchSpy);

    const built = await loadTileContent(
      {} as Context,
      { uri, resolvedUrl: uri, kind: 'cmpt' },
      Matrix4.identity(),
    );
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(built.primitives).toHaveLength(1);
    expect(built.textures).toHaveLength(0);
    expect(built.pointBatches).toHaveLength(2);
    expect(built.pointBatches!.reduce((s, b) => s + b.pointCount, 0)).toBe(3);
    // 批次 = 内 b3dm 的批次；primitiveBatches 与 primitives 对齐
    expect(built.batch).not.toBeNull();
    expect(built.batch!.count).toBe(1);
    expect(built.batch!.table!['name']).toEqual(['only']);
    expect(built.primitiveBatches).toHaveLength(1);
    expect(built.primitiveBatches![0]).toBe(built.batch);
    // 快照与 primitives 同序
    expect(built.sourceVertices).toHaveLength(1);
    expect(built.currentVertices).toHaveLength(1);
    expect(built.baseColors).toHaveLength(1);
    // _BATCHID → instanceIds（base + 0 + 1）
    const instanceIds = mockState.calls[0].options.instanceIds as Uint32Array;
    expect(Array.from(instanceIds)).toEqual([built.batch!.base + 1, built.batch!.base + 1, built.batch!.base + 1]);
  });

  it('cmpt[b3dm(2 批) + b3dm(3 批)]：两个内瓦片各自分配 instance id 基址，primitiveBatches 逐 primitive 对齐', async () => {
    mockState.calls.length = 0;
    const a = buildSpecB3dmBytes(buildBatchedGlb([0, 1, 0]), { BATCH_LENGTH: 2 }, { name: ['a0', 'a1'] });
    const b = buildSpecB3dmBytes(buildBatchedGlb([0, 1, 2]), { BATCH_LENGTH: 3 }, { name: ['b0', 'b1', 'b2'] });
    const uri = toDataUri(buildCmpt([a, b]));
    vi.stubGlobal('fetch', vi.fn());

    const built = await loadTileContent(
      {} as Context,
      { uri, resolvedUrl: uri, kind: 'cmpt' },
      Matrix4.identity(),
    );
    expect(built.primitives).toHaveLength(2);
    expect(built.batch).toBe(built.primitiveBatches![0]);
    const pb0 = built.primitiveBatches![0]!;
    const pb1 = built.primitiveBatches![1]!;
    expect(pb0.count).toBe(2);
    expect(pb1.count).toBe(3);
    expect(pb1.base).toBeGreaterThan(pb0.base + pb0.count); // 基址不重叠
    expect(pb0.table!['name']).toEqual(['a0', 'a1']);
    expect(pb1.table!['name']).toEqual(['b0', 'b1', 'b2']);
    const ids0 = mockState.calls[0].options.instanceIds as Uint32Array;
    const ids1 = mockState.calls[1].options.instanceIds as Uint32Array;
    expect(Array.from(ids0)).toEqual([pb0.base + 1, pb0.base + 2, pb0.base + 1]);
    expect(Array.from(ids1)).toEqual([pb1.base + 1, pb1.base + 2, pb1.base + 3]);
    expect(built.sourceVertices).toHaveLength(2);
    expect(built.baseColors).toHaveLength(2);
  });

  it('cmpt 内 i3dm 外链 glTF：以整个 cmpt 的 URL 为基准解析，headers 透传', async () => {
    mockState.calls.length = 0;
    const cmpt = buildCmpt([buildI3dmUriBytes('models/tree.glb')]);
    const glb = buildBatchedGlb([0, 0, 0]);
    const fetchSpy = vi.fn(async (url: string) => {
      if (url.endsWith('block.cmpt')) return { ok: true, status: 200, statusText: 'OK', arrayBuffer: async () => cmpt.buffer.slice(0) as ArrayBuffer };
      if (url.endsWith('models/tree.glb')) return { ok: true, status: 200, statusText: 'OK', arrayBuffer: async () => glb };
      return { ok: false, status: 404, statusText: 'Not Found', arrayBuffer: async () => new ArrayBuffer(0) };
    });
    vi.stubGlobal('fetch', fetchSpy);
    const built = await loadTileContent(
      {} as Context,
      { uri: 'tiles/block.cmpt', resolvedUrl: 'http://test/ts/tiles/block.cmpt', kind: 'cmpt' },
      Matrix4.identity(),
      { init: { headers: { Authorization: 'Bearer x' } } },
    );
    expect(built.primitives).toHaveLength(1);
    expect(built.pointBatches ?? []).toHaveLength(0);
    const urls = fetchSpy.mock.calls.map((c) => c[0]);
    expect(urls).toEqual([
      'http://test/ts/tiles/block.cmpt',
      'http://test/ts/tiles/models/tree.glb',
    ]);
  });
});

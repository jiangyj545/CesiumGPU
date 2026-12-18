/**
 * i3dmIntegration.spec.ts – i3dm 集成：
 * ① `loadTileContent`：内嵌 GLB（gltfFormat=1）与外链 glTF（gltfFormat=0，相对 i3dm URL 解析 + headers
 *    透传 + `parseGlbBuffer(baseUrl)` 使外链 .gltf 的相对 buffer 以其自身 URL 为基准）；
 * ② 逐实例 TRS 烘焙（位置 / 朝向四元数 / 均匀缩放 / EAST_NORTH_UP 当地 ENU → glTF Y-up 模型帧），
 *    **顶点相对烘焙原点 O（RTC_CENTER 或实例质心）**，绝对位置走 `tileTransform × T(O)`（f64 旁车）；
 * ③ f32 精度：RTC = 绝对 ECEF（≈6.4e6 m）、实例几何 0.01 m 级 → 经模型矩阵还原的世界坐标与 f64
 *    参考误差 < 1e-3 m（反例：绝对坐标直接写进 f32 顶点 → 0.5 m ulp 抹平几何）；
 * ④ 实例 batchId → 逐顶点 batchIds → 全局 instanceIds（base + batchId + 1）→ 拾取 feature 属性；
 * ⑤ 烘焙顶点数上限截断（warn）；404 外链 glb 抛错；3D Tiles 1.1 `.gltf` content 的 baseUrl。
 *
 * Primitive 经 `vi.mock` 换成记录型假件（先例 tests/tileset/embeddedGlb.spec.ts）；
 * 全部合成数据（tests/loader/helpers.buildGlb + 手拼 i3dm 字节）。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { buildGlb } from '../loader/helpers';
import { Matrix4 } from '../../src/math/Matrix4';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';
import type { Context } from '../../src/renderer/Context';
import type { ParsedGltfModel } from '../../src/loader/GltfLoader';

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

// 被测模块在 mock 之后导入
import { loadTileContent } from '../../src/tileset/TilesetPrimitive';
import {
  Cesium3DTileFeature,
  TilesetPickRegistry,
} from '../../src/tileset/Cesium3DTileFeature';
import { bakeI3dmModel } from '../../src/tileset/TilesetPrimitive';
import { parseI3dm } from '../../src/tileset/I3dmDecoder';
import { GltfLoader } from '../../src/loader/GltfLoader';

const I3DM_MAGIC = 0x6d643369;
const R = 6378137; // 赤道半径（米）= POINT_CLOUD_EARTH_RADIUS

function padTo(n: number, align: number): number {
  return (align - (n % align)) % align;
}

const text = (s: string): Uint8Array => new TextEncoder().encode(s);

/** 两个三角形（3 顶点）的 GLB：位置 / 法线 / UV 各 3 个，索引 [0,1,2]。 */
function buildTriangleGlb(
  positions: number[] = [0, 0, 0, 1, 0, 0, 0, 0, 1],
  normals: number[] = [0, 1, 0, 0, 1, 0, 0, 1, 0],
  uvs: number[] = [0, 0, 0.5, 0, 0, 0.5],
): ArrayBuffer {
  const pos = new Float32Array(positions);
  const nor = new Float32Array(normals);
  const uv = new Float32Array(uvs);
  const idx = new Uint16Array([0, 1, 2]);
  const parts = [
    new Uint8Array(pos.buffer), new Uint8Array(nor.buffer),
    new Uint8Array(uv.buffer), new Uint8Array(idx.buffer),
  ];
  const views: Array<{ buffer: number; byteOffset: number; byteLength: number }> = [];
  let off = 0;
  for (const p of parts) {
    off = Math.ceil(off / 4) * 4;
    views.push({ buffer: 0, byteOffset: off, byteLength: p.length });
    off += p.length;
  }
  const bin = new Uint8Array(off);
  parts.forEach((p, i) => bin.set(p, views[i].byteOffset));
  const json = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{
      primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, mode: 4 }],
    }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 1] },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: 3, type: 'VEC2' },
      { bufferView: 3, componentType: 5123, count: 3, type: 'SCALAR' },
    ],
    bufferViews: views,
    buffers: [{ byteLength: bin.length }],
  };
  return buildGlb(json, bin);
}

/** 外链 buffer 的 `.gltf`（JSON 文本；非 GLB）：3 顶点非索引三角形，POSITION 来自 `bufferUri`。 */
function buildExternalGltfJson(bufferUri: string): ArrayBuffer {
  const json = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, mode: 4 }] }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 36 }],
    buffers: [{ uri: bufferUri, byteLength: 36 }],
  };
  return text(JSON.stringify(json)).buffer as ArrayBuffer;
}

/** 3 顶点三角形的外链 .bin（36 B float32×9）。 */
const triangleBin = (): ArrayBuffer => new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer as ArrayBuffer;

interface I3dmParts {
  featureTableJson: object;
  featureTableBin?: Uint8Array;
  batchTableJson?: object;
  glb?: ArrayBuffer;
  gltfUri?: string;
}

/** 按规范拼一个 8 字节对齐的 i3dm（内嵌 GLB 默认；给 gltfUri 则 gltfFormat=0）。 */
function buildI3dm(parts: I3dmParts): ArrayBuffer {
  const ftJsonRaw = text(JSON.stringify(parts.featureTableJson));
  const ftJsonLen = ftJsonRaw.length + padTo(32 + ftJsonRaw.length, 8);
  const ftBin = parts.featureTableBin ?? new Uint8Array(0);
  const ftBinLen = ftBin.length + padTo(ftBin.length, 8);
  const btJsonRaw = parts.batchTableJson
    ? text(JSON.stringify(parts.batchTableJson))
    : new Uint8Array(0);
  const btJsonPad = btJsonRaw.length > 0
    ? padTo(32 + ftJsonLen + ftBinLen + btJsonRaw.length, 8)
    : 0;
  let gltfFormat: number;
  let payload: Uint8Array;
  if (parts.gltfUri !== undefined) {
    const raw = text(parts.gltfUri);
    const pad = padTo(32 + ftJsonLen + ftBinLen + btJsonRaw.length + btJsonPad + raw.length, 8);
    payload = new Uint8Array(raw.length + pad);
    payload.set(raw, 0);
    payload.fill(0x20, raw.length);
    gltfFormat = 0;
  } else {
    payload = new Uint8Array(parts.glb ?? buildTriangleGlb());
    gltfFormat = 1;
  }
  const gltfStart = 32 + ftJsonLen + ftBinLen + btJsonRaw.length + btJsonPad;
  const tilePad = padTo(gltfStart + payload.length, 8);
  const total = gltfStart + payload.length + tilePad;
  const out = new ArrayBuffer(total);
  const dv = new DataView(out);
  const u8 = new Uint8Array(out);
  dv.setUint32(0, I3DM_MAGIC, true);
  dv.setUint32(4, 1, true);
  dv.setUint32(8, total, true);
  dv.setUint32(12, ftJsonLen, true);
  dv.setUint32(16, ftBinLen, true);
  dv.setUint32(20, btJsonRaw.length + btJsonPad, true);
  dv.setUint32(24, 0, true);
  dv.setUint32(28, gltfFormat, true);
  let off = 32;
  u8.set(ftJsonRaw, off); off += ftJsonRaw.length; u8.fill(0x20, off, off + padTo(32 + ftJsonRaw.length, 8)); off += padTo(32 + ftJsonRaw.length, 8);
  u8.set(ftBin, off); off += ftBinLen;
  u8.set(btJsonRaw, off); off += btJsonRaw.length + btJsonPad;
  u8.set(payload, off);
  return out;
}

function toDataUri(buffer: ArrayBuffer, mime = 'application/octet-stream'): string {
  return `data:${mime};base64,${Buffer.from(new Uint8Array(buffer)).toString('base64')}`;
}

function lastBuilt(): { options: Record<string, unknown>; instance: Record<string, unknown> } {
  expect(mockState.calls.length).toBeGreaterThan(0);
  return mockState.calls[mockState.calls.length - 1];
}

function okResponse(body: ArrayBuffer): { ok: true; status: number; statusText: string; arrayBuffer: () => Promise<ArrayBuffer> } {
  return { ok: true, status: 200, statusText: 'OK', arrayBuffer: async () => body };
}
function notFound(): { ok: false; status: number; statusText: string; arrayBuffer: () => Promise<ArrayBuffer> } {
  return { ok: false, status: 404, statusText: 'Not Found', arrayBuffer: async () => new ArrayBuffer(0) };
}

/** 模型矩阵 → 世界坐标（f64：3×3 取 f32 值，平移优先 f64 exactTranslation 旁车）。 */
function toWorld(modelMatrix: Matrix4, p: readonly [number, number, number]): [number, number, number] {
  const m = modelMatrix.values;
  const t = modelMatrix.exactTranslation;
  const tx = t ? t[0] : m[12];
  const ty = t ? t[1] : m[13];
  const tz = t ? t[2] : m[14];
  return [
    m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + tx,
    m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + ty,
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + tz,
  ];
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('loadTileContent – i3dm 内嵌 GLB + 实例烘焙 + 实例批号', () => {
  it('2 实例 TRS 烘焙：顶点相对烘焙原点 O，经模型矩阵还原到瓦片局部 Z-up 帧；batchIds → instanceIds；批次表可用', async () => {
    mockState.calls.length = 0;
    const bin = new Uint8Array(24 + 8 + 8);
    new Float32Array(bin.buffer, 0, 6).set([10, 0, 0, 0, 20, 0]);
    bin.set([1, 0], 24); // BATCH_ID: 实例 0 → 1，实例 1 → 0
    const tile = buildI3dm({
      featureTableJson: {
        INSTANCES_LENGTH: 2,
        POSITION: { byteOffset: 0 },
        BATCH_ID: { byteOffset: 24, componentType: 'UNSIGNED_BYTE' },
      },
      featureTableBin: bin,
      batchTableJson: { name: ['first', 'second'], height: [10, 20] },
      glb: buildTriangleGlb(),
    });
    const uri = toDataUri(tile);
    const fetchSpy = vi.fn();
    vi.stubGlobal('fetch', fetchSpy);
    const built = await loadTileContent(
      {} as Context,
      { uri, resolvedUrl: uri, kind: 'i3dm' },
      Matrix4.identity(),
    );
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(built.primitives).toHaveLength(1);
    expect(built.textures).toHaveLength(0);
    expect(built.pointBatches ?? []).toHaveLength(0);

    // 批次：count = INSTANCES_LENGTH（规范口径），表展开
    const batch = built.batch!;
    expect(batch.count).toBe(2);
    expect(batch.table!['name']).toEqual(['first', 'second']);
    expect(built.primitiveBatches).toHaveLength(1);
    expect(built.primitiveBatches![0]).toBe(batch);

    const call = lastBuilt();
    const options = call.options;
    const vertices = options.vertices as Float32Array;
    const indices = options.indices as Uint32Array;
    const instanceIds = options.instanceIds as Uint32Array;
    expect(vertices.length).toBe(2 * 3 * 8); // 2 实例 × 3 顶点 × 8 float
    expect(Array.from(indices)).toEqual([0, 1, 2, 3, 4, 5]); // 索引按实例偏移
    // 顶点只存相对原点（无 RTC → 实例质心 (5,10,0)）的米制小偏移：绝对坐标不进 f32 顶点
    expect(Math.max(...Array.from(vertices.slice(0, 2 * 3 * 8), (v, i) => (i % 8 < 3 ? Math.abs(v) : 0)))).toBeLessThan(100);
    // 经模型矩阵还原（tileTransform = I → 模型矩阵 = T(O) × yUpFix，f64 平移旁车 = O）：
    // 实例 0 的顶点 0 落在 (10,0,0)、实例 1 的顶点 0 落在 (0,20,0)（瓦片局部 Z-up 米）
    const modelMatrix = call.instance.modelMatrix as Matrix4;
    const w0 = toWorld(modelMatrix, [vertices[0], vertices[1], vertices[2]]);
    const w1 = toWorld(modelMatrix, [vertices[24], vertices[25], vertices[26]]);
    expect(w0[0]).toBeCloseTo(10, 4);
    expect(w0[1]).toBeCloseTo(0, 4);
    expect(w0[2]).toBeCloseTo(0, 4);
    expect(w1[0]).toBeCloseTo(0, 4);
    expect(w1[1]).toBeCloseTo(20, 4);
    expect(w1[2]).toBeCloseTo(0, 4);
    // 实例 0 的顶点 1 = (10,0,0) + yUpFix·(1,0,0) = (11,0,0)
    const w0b = toWorld(modelMatrix, [vertices[8], vertices[9], vertices[10]]);
    expect(w0b[0]).toBeCloseTo(11, 4);
    expect(w0b[1]).toBeCloseTo(0, 4);
    expect(w0b[2]).toBeCloseTo(0, 4);
    // 法线（glTF +Y 朝上）保持 (0,1,0)；UV 原样
    expect(vertices[3]).toBeCloseTo(0, 6);
    expect(vertices[4]).toBeCloseTo(1, 6);
    expect(vertices[5]).toBeCloseTo(0, 6);
    expect(vertices[6]).toBeCloseTo(0, 6);
    expect(vertices[7]).toBeCloseTo(0, 6);
    // 图元开矩阵 RTC（平移列 f64 hi/lo 拆分），模型矩阵平移旁车 = 原点 O
    expect(options.transSplit).toBe(true);
    expect(Array.from(modelMatrix.exactTranslation ?? [])).toEqual([5, 10, 0]);

    // 实例批号 → 全局 instance id：实例 0 batchId=1 → base+2；实例 1 batchId=0 → base+1
    expect(Array.from(instanceIds)).toEqual([
      batch.base + 2, batch.base + 2, batch.base + 2,
      batch.base + 1, batch.base + 1, batch.base + 1,
    ]);

    // 快照与 primitives 对齐
    expect(built.sourceVertices).toHaveLength(1);
    expect(built.currentVertices).toHaveLength(1);
    expect(built.baseColors).toHaveLength(1);
    expect(built.sourceVertices![0].length).toBe(vertices.length);

    // 拾取：注册（Tileset3D 的职责）后按 instance id 解析到实例 batchId 与属性
    const registry = new TilesetPickRegistry();
    registry.registerInstanceRange({} as never, batch.base, batch.count, new Cesium3DTileFeature({}, undefined, batch.table));
    const f0 = registry.resolve(instanceIds[0])!;
    expect(f0.batchId).toBe(1);
    expect(f0.getProperty('name')).toBe('second');
    expect(f0.getProperty('height')).toBe(20);
    const f1 = registry.resolve(instanceIds[3])!;
    expect(f1.batchId).toBe(0);
    expect(f1.getProperty('name')).toBe('first');
  });

  it('gltfFormat=0 外链 glTF：相对 i3dm URL 解析并透传 headers', async () => {
    mockState.calls.length = 0;
    const tile = buildI3dm({
      featureTableJson: { INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 } },
      featureTableBin: new Uint8Array(new Float32Array([0, 0, 0]).buffer),
      gltfUri: 'models/tree.glb',
    });
    const glb = buildTriangleGlb();
    const fetchSpy = vi.fn(async (url: string) => {
      if (url.endsWith('tree.i3dm')) return okResponse(tile);
      if (url.endsWith('models/tree.glb')) return okResponse(glb);
      return notFound();
    });
    vi.stubGlobal('fetch', fetchSpy);
    const built = await loadTileContent(
      {} as Context,
      { uri: 'tiles/tree.i3dm', resolvedUrl: 'http://test/ts/tiles/tree.i3dm', kind: 'i3dm' },
      Matrix4.identity(),
      { init: { headers: { Authorization: 'Bearer x' } } },
    );
    expect(built.primitives).toHaveLength(1);
    const urls = fetchSpy.mock.calls.map((c) => c[0]);
    expect(urls).toContain('http://test/ts/tiles/tree.i3dm');
    expect(urls).toContain('http://test/ts/tiles/models/tree.glb');
    for (const call of fetchSpy.mock.calls) {
      expect((call[1] as RequestInit | undefined)?.headers).toEqual({ Authorization: 'Bearer x' });
    }
    // 无 BATCH_ID 且无批次表 → batch = null（tile 级拾取降级），instanceIds 省略
    expect(built.batch).toBeNull();
    expect(lastBuilt().options.instanceIds).toBeUndefined();
  });

  it('gltfFormat=0 外链 .gltf（JSON）：其相对 buffer 以该 .gltf 的绝对 URL 为基准（parseGlbBuffer baseUrl）', async () => {
    mockState.calls.length = 0;
    const tile = buildI3dm({
      featureTableJson: { INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 } },
      featureTableBin: new Uint8Array(new Float32Array([0, 0, 0]).buffer),
      gltfUri: 'models/tree.gltf',
    });
    const fetchSpy = vi.fn(async (url: string) => {
      if (url.endsWith('tree.i3dm')) return okResponse(tile);
      if (url === 'http://test/ts/tiles/models/tree.gltf') return okResponse(buildExternalGltfJson('tree.bin'));
      if (url === 'http://test/ts/tiles/models/tree.bin') return okResponse(triangleBin());
      return notFound(); // 旧实现会把 tree.bin 解析到 http://localhost/ → 404 → 加载失败
    });
    vi.stubGlobal('fetch', fetchSpy);
    const built = await loadTileContent(
      {} as Context,
      { uri: 'tiles/tree.i3dm', resolvedUrl: 'http://test/ts/tiles/tree.i3dm', kind: 'i3dm' },
      Matrix4.identity(),
    );
    expect(built.primitives).toHaveLength(1);
    expect(fetchSpy.mock.calls.map((c) => c[0])).toEqual([
      'http://test/ts/tiles/tree.i3dm',
      'http://test/ts/tiles/models/tree.gltf',
      'http://test/ts/tiles/models/tree.bin',
    ]);
    // 内嵌 GLB（gltfFormat=1）保持缺省 baseUrl（单参调用）
    const spy = vi.spyOn(GltfLoader, 'parseGlbBuffer');
    try {
      const embedded = toDataUri(buildI3dm({
        featureTableJson: { INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 } },
        featureTableBin: new Uint8Array(new Float32Array([0, 0, 0]).buffer),
      }));
      await loadTileContent({} as Context, { uri: embedded, resolvedUrl: embedded, kind: 'i3dm' }, Matrix4.identity());
      expect(spy).toHaveBeenCalledTimes(1);
      expect(spy.mock.calls[0].length).toBe(1);
    } finally {
      spy.mockRestore();
    }
  });

  it('反例：外链 glb 404 → loadTileContent 抛错（调用方计入 failed）', async () => {
    mockState.calls.length = 0;
    const tile = buildI3dm({
      featureTableJson: { INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 } },
      featureTableBin: new Uint8Array(new Float32Array([0, 0, 0]).buffer),
      gltfUri: 'missing.glb',
    });
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url.endsWith('.i3dm')) return okResponse(tile);
      return notFound();
    }));
    await expect(loadTileContent(
      {} as Context,
      { uri: 'x.i3dm', resolvedUrl: 'http://test/x.i3dm', kind: 'i3dm' },
      Matrix4.identity(),
    )).rejects.toThrow(/404/);
  });
});

describe('3D Tiles 1.1 直 content：.gltf 传 baseUrl，.glb / data: 保持缺省', () => {
  it('.gltf（JSON）content：相对 buffer URI 以 content 解析后 URL 为基准', async () => {
    mockState.calls.length = 0;
    const fetchSpy = vi.fn(async (url: string) => {
      if (url === 'http://test/ts/tiles/m.gltf') return okResponse(buildExternalGltfJson('m.bin'));
      if (url === 'http://test/ts/tiles/m.bin') return okResponse(triangleBin());
      return notFound();
    });
    vi.stubGlobal('fetch', fetchSpy);
    const spy = vi.spyOn(GltfLoader, 'parseGlbBuffer');
    try {
      const built = await loadTileContent(
        {} as Context,
        { uri: 'tiles/m.gltf', resolvedUrl: 'http://test/ts/tiles/m.gltf', kind: 'glb' },
        Matrix4.identity(),
      );
      expect(fetchSpy.mock.calls.map((c) => c[0])).toEqual(['http://test/ts/tiles/m.gltf', 'http://test/ts/tiles/m.bin']);
      expect(spy).toHaveBeenCalledTimes(1);
      expect(spy.mock.calls[0][1]).toBe('http://test/ts/tiles/m.gltf');
      expect(built.primitives).toHaveLength(1);
      expect(built.batch).toBeNull();
    } finally {
      spy.mockRestore();
    }
  });

  it('.glb content 与 data: 内嵌 glTF：parseGlbBuffer 单参调用（缺省 baseUrl，旧路径不变）', async () => {
    mockState.calls.length = 0;
    const glb = buildTriangleGlb();
    vi.stubGlobal('fetch', vi.fn(async () => okResponse(glb)));
    const spy = vi.spyOn(GltfLoader, 'parseGlbBuffer');
    try {
      await loadTileContent(
        {} as Context,
        { uri: 'tiles/m.glb', resolvedUrl: 'http://test/ts/tiles/m.glb', kind: 'glb' },
        Matrix4.identity(),
      );
      expect(spy.mock.calls[0].length).toBe(1);
      const dataUri = toDataUri(text(JSON.stringify({ asset: { version: '2.0' } })).buffer as ArrayBuffer, 'model/gltf+json');
      await loadTileContent({} as Context, { uri: dataUri, resolvedUrl: dataUri, kind: 'glb' }, Matrix4.identity());
      expect(spy.mock.calls[1].length).toBe(1);
    } finally {
      spy.mockRestore();
    }
  });
});

describe('i3dm 实例朝向（NORMAL_UP/RIGHT）与 EAST_NORTH_UP', () => {
  it('NORMAL_UP/RIGHT + SCALE：旋转与缩放作用在瓦片局部 Z-up 帧（烘焙换到 Y-up 帧、相对原点）', async () => {
    mockState.calls.length = 0;
    // 1 实例：pos (0,0,0)，x→right=(0,1,0)、y→up=(-1,0,0)（绕 Z +90°），uniform scale 2
    const bin = new Uint8Array(12 + 12 + 12 + 4);
    new Float32Array(bin.buffer, 0, 3).set([0, 0, 0]);
    new Float32Array(bin.buffer, 12, 3).set([-1, 0, 0]); // NORMAL_UP
    new Float32Array(bin.buffer, 24, 3).set([0, 1, 0]);  // NORMAL_RIGHT
    new Float32Array(bin.buffer, 36, 1).set([2]);        // SCALE
    const tile = buildI3dm({
      featureTableJson: {
        INSTANCES_LENGTH: 1,
        POSITION: { byteOffset: 0 },
        NORMAL_UP: { byteOffset: 12 },
        NORMAL_RIGHT: { byteOffset: 24 },
        SCALE: { byteOffset: 36 },
      },
      featureTableBin: bin,
    });
    const uri = toDataUri(tile);
    await loadTileContent({} as Context, { uri, resolvedUrl: uri, kind: 'i3dm' }, Matrix4.identity());
    const vertices = lastBuilt().options.vertices as Float32Array;
    // 顶点 1 (1,0,0)（glTF X 轴）→ Z-up (1,0,0) → R → (0,1,0) → ×2 → (0,2,0) → Y-up 帧 (0,0,−2)
    const o = 8;
    expect(vertices[o]).toBeCloseTo(0, 5);
    expect(vertices[o + 1]).toBeCloseTo(0, 5);
    expect(vertices[o + 2]).toBeCloseTo(-2, 5);
    // 法线 (0,1,0)_yup → (0,0,1)_zup → R → (0,0,1) → Y-up 帧 (0,1,0)
    expect(vertices[3]).toBeCloseTo(0, 6);
    expect(vertices[4]).toBeCloseTo(1, 6);
    expect(vertices[5]).toBeCloseTo(0, 6);
  });

  it('EAST_NORTH_UP：无逐实例朝向时取实例处 WGS84 当地 ENU（离瓦片原点 1000 km 处倾斜可见）', async () => {
    mockState.calls.length = 0;
    // 瓦片变换 = 赤道本初子午线交点 ENU：列 [east=(0,1,0), north=(0,0,1), up=(1,0,0)]，平移 (R,0,0)
    const enuMetres = Matrix4.fromArray([
      0, 1, 0, 0,
      0, 0, 1, 0,
      1, 0, 0, 0,
      R, 0, 0, 1,
    ]);
    const tileTransform = Matrix4.multiply(Matrix4.fromUniformScale(1 / R), enuMetres, new Matrix4());
    const tile = buildI3dm({
      featureTableJson: {
        INSTANCES_LENGTH: 1,
        POSITION: { byteOffset: 0 },
        EAST_NORTH_UP: true,
      },
      featureTableBin: new Uint8Array(new Float32Array([0, 1_000_000, 0]).buffer),
    });
    const uri = toDataUri(tile);
    await loadTileContent({} as Context, { uri, resolvedUrl: uri, kind: 'i3dm' }, tileTransform);
    const vertices = lastBuilt().options.vertices as Float32Array;

    const lat = Cartographic.fromCartesian(new Cartesian3(R, 0, 1_000_000)).latitude;
    const cosLat = Math.cos(lat);
    const sinLat = Math.sin(lat);
    // 期望：glTF 法线 (0,1,0)（+Y 上）在 Y-up 模型帧 = (0, cosLat, −sinLat)
    // 推导：yUpFix·(0,1,0) = (0,0,1)_zup → R_local 列 2 = M_tileᵀ·up_ecef = (0, sinLat, cosLat) → yUpFix⁻¹
    expect(vertices[3]).toBeCloseTo(0, 5);
    expect(vertices[4]).toBeCloseTo(cosLat, 5);
    expect(vertices[5]).toBeCloseTo(-sinLat, 5);
    // 倾斜确实非零（否则这条用例证明不了 ENU 生效）
    expect(Math.abs(sinLat)).toBeGreaterThan(0.1);
    // 单实例 → 烘焙原点 = 实例位置 (0,1e6,0)：顶点相对原点为 0，绝对位置在模型矩阵平移里
    expect(vertices[0]).toBeCloseTo(0, 5);
    expect(vertices[1]).toBeCloseTo(0, 5);
    expect(vertices[2]).toBeCloseTo(0, 5);
    const modelMatrix = lastBuilt().instance.modelMatrix as Matrix4;
    // 经模型矩阵还原：实例原点落到瓦片局部 (0, 1e6, 0) 再上球——与 f64 参考（同一 f32 变换系数）误差 < 1e-3 m
    const world = toWorld(modelMatrix, [vertices[0], vertices[1], vertices[2]]);
    const m = tileTransform.values;
    const ref = [m[4] * 1e6 + m[12], m[5] * 1e6 + m[13], m[6] * 1e6 + m[14]];
    for (let k = 0; k < 3; k++) expect(Math.abs(world[k] - ref[k]) * R).toBeLessThan(1e-3);
  });
});

describe('i3dm f32 精度：RTC = 绝对 ECEF、实例几何 0.01 m 级', () => {
  it('烘焙顶点相对 RTC 原点；经 tileTransform × T(O) 还原的世界坐标与 f64 参考误差 < 1e-3 m', async () => {
    mockState.calls.length = 0;
    // RTC = 绝对 ECEF（赤道本初子午线交点，f32 可精确表示的整数）；实例 0 在 RTC 处、实例 1 在 RTC + (3,0,0)；
    // 模型几何 = 1 cm 级三角形（±0.01 m）
    const rtc: [number, number, number] = [R, 0, 0];
    const glb = buildTriangleGlb([0, 0, 0, 0.01, 0, 0, 0, 0.01, 0], [0, 1, 0, 0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]);
    const bin = new Uint8Array(24);
    new Float32Array(bin.buffer, 0, 6).set([0, 0, 0, 3, 0, 0]); // 实例位置相对 RTC
    const tile = buildI3dm({
      featureTableJson: { INSTANCES_LENGTH: 2, POSITION: { byteOffset: 0 }, RTC_CENTER: rtc },
      featureTableBin: bin,
      glb,
    });
    const tileTransform = Matrix4.fromUniformScale(1 / R); // 无 tile transform：局部米 → 归一化 = /R
    const uri = toDataUri(tile);
    await loadTileContent({} as Context, { uri, resolvedUrl: uri, kind: 'i3dm' }, tileTransform);

    const call = lastBuilt();
    const vertices = call.options.vertices as Float32Array;
    // 反例守卫：若把绝对 RTC 写进 f32 顶点（旧实现），幅值 ~6.4e6、f32 ulp 0.5 m → 1 cm 几何被抹平
    let maxAbs = 0;
    for (let i = 0; i < vertices.length; i += 8) {
      for (let c = 0; c < 3; c++) maxAbs = Math.max(maxAbs, Math.abs(vertices[i + c]));
    }
    expect(maxAbs).toBeLessThan(16); // 3 m 实例间距 + 1 cm 几何

    const modelMatrix = call.instance.modelMatrix as Matrix4;
    expect(modelMatrix.exactTranslation).not.toBeNull();
    const m = tileTransform.values;
    // f64 参考：world = N_f64 · (RTC + pos_i + yUpFix·v)，N 的系数取同一 f32 变换值（引擎约定）
    const refWorld = (posRel: [number, number, number], v: [number, number, number]): [number, number, number] => {
      // yUpFix: glTF (x,y,z) → Z-up (x, −z, y)
      const zup: [number, number, number] = [v[0], -v[2], v[1]];
      const x = rtc[0] + posRel[0] + zup[0];
      const y = rtc[1] + posRel[1] + zup[1];
      const z = rtc[2] + posRel[2] + zup[2];
      return [m[0] * x + m[12], m[5] * y + m[13], m[10] * z + m[14]];
    };
    const tri: Array<[number, number, number]> = [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]];
    let maxErrM = 0;
    for (let i = 0; i < 2; i++) {
      const posRel: [number, number, number] = i === 0 ? [0, 0, 0] : [3, 0, 0];
      for (let k = 0; k < 3; k++) {
        const o = (i * 3 + k) * 8;
        const got = toWorld(modelMatrix, [vertices[o], vertices[o + 1], vertices[o + 2]]);
        const ref = refWorld(posRel, tri[k]);
        for (let c = 0; c < 3; c++) maxErrM = Math.max(maxErrM, Math.abs(got[c] - ref[c]) * R);
      }
    }
    expect(maxErrM).toBeLessThan(1e-3);
    // 红过的证据（旧实现在同一参考下）：绝对 RTC 直接写进 f32 顶点 → f32(6378137 + 0.01) = 6378137，
    // 1 cm 的几何细节整体丢失（误差 0.01 m ≫ 1e-3 m）
    const oldVertex = new Float32Array([rtc[0] + 0.01])[0];
    expect(Math.abs(oldVertex - (rtc[0] + 0.01))).toBeGreaterThan(1e-3);
  });

  it('烘焙原点 = RTC：绝对位置只存在于模型矩阵的精确平移旁车里，顶点是相对原点的米制小偏移', async () => {
    mockState.calls.length = 0;
    const rtc: [number, number, number] = [R + 0.5, 0, 0]; // 6.4e6 处 f32 ulp = 0.5 → 6378137.5 可精确表示
    const bin = new Uint8Array(24);
    new Float32Array(bin.buffer, 0, 6).set([0, 0, 0, 0, 0, 0]);
    const tile = buildI3dm({
      featureTableJson: { INSTANCES_LENGTH: 1, POSITION: { byteOffset: 0 }, RTC_CENTER: rtc },
      featureTableBin: bin,
    });
    const uri = toDataUri(tile);
    await loadTileContent({} as Context, { uri, resolvedUrl: uri, kind: 'i3dm' }, Matrix4.fromUniformScale(1 / R));
    const modelMatrix = lastBuilt().instance.modelMatrix as Matrix4;
    const t = modelMatrix.exactTranslation;
    expect(t).not.toBeNull();
    // 旁车 = RTC × tileTransform 的 3×3（f32(1/R)）——相对误差 f32 级
    expect((t![0] * R) / rtc[0]).toBeCloseTo(1, 6);
    expect(t![1]).toBe(0);
    expect(t![2]).toBe(0);
    const vertices = lastBuilt().options.vertices as Float32Array;
    expect(vertices[0]).toBeCloseTo(0, 6);
    expect(vertices[1]).toBeCloseTo(0, 6);
    expect(vertices[2]).toBeCloseTo(0, 6);
  });

  it('RTC = 绝对 ECEF + 实例偏移 1 cm 级：偏移经 localPositions 保持，还原误差 < 1e-3 m（不再在解码阶段被 f32 折入 RTC 抹掉）', async () => {
    mockState.calls.length = 0;
    const rtc: [number, number, number] = [R, 0, 0]; // 6.4e6 处 f32 ulp = 0.5 m
    const bin = new Uint8Array(24);
    new Float32Array(bin.buffer, 0, 6).set([0, 0, 0, 0.01, 0, 0]); // 两实例相距 1 cm
    const tile = buildI3dm({
      featureTableJson: { INSTANCES_LENGTH: 2, POSITION: { byteOffset: 0 }, RTC_CENTER: rtc },
      featureTableBin: bin,
      glb: buildTriangleGlb([0, 0, 0, 0.01, 0, 0, 0, 0.01, 0]),
    });
    const tileTransform = Matrix4.fromUniformScale(1 / R);
    const uri = toDataUri(tile);
    await loadTileContent({} as Context, { uri, resolvedUrl: uri, kind: 'i3dm' }, tileTransform);

    const call = lastBuilt();
    const vertices = call.options.vertices as Float32Array;
    const modelMatrix = call.instance.modelMatrix as Matrix4;
    // 1 cm 实例间距在相对坐标里保持（旧路径 f32(R + 0.01) = R → 两实例重合）
    const w0 = toWorld(modelMatrix, [vertices[0], vertices[1], vertices[2]]);
    const w1 = toWorld(modelMatrix, [vertices[24], vertices[25], vertices[26]]);
    expect((w1[0] - w0[0]) * R).toBeCloseTo(0.01, 3);
    // f64 参考：world = N_f64 · (RTC + local_i + yUpFix·v)，N 的系数取同一 f32 变换值（引擎约定）
    const m = tileTransform.values;
    const refWorld = (posRel: [number, number, number], v: [number, number, number]): [number, number, number] => {
      const zup: [number, number, number] = [v[0], -v[2], v[1]];
      const x = rtc[0] + posRel[0] + zup[0];
      const y = rtc[1] + posRel[1] + zup[1];
      const z = rtc[2] + posRel[2] + zup[2];
      return [m[0] * x + m[12], m[5] * y + m[13], m[10] * z + m[14]];
    };
    const tri: Array<[number, number, number]> = [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]];
    let maxErrM = 0;
    for (let i = 0; i < 2; i++) {
      const posRel: [number, number, number] = i === 0 ? [0, 0, 0] : [0.01, 0, 0];
      for (let k = 0; k < 3; k++) {
        const o = (i * 3 + k) * 8;
        const got = toWorld(modelMatrix, [vertices[o], vertices[o + 1], vertices[o + 2]]);
        const ref = refWorld(posRel, tri[k]);
        for (let c = 0; c < 3; c++) maxErrM = Math.max(maxErrM, Math.abs(got[c] - ref[c]) * R);
      }
    }
    expect(maxErrM).toBeLessThan(1e-3);
  });

  it('bakeI3dmModel 直接输入带 localPositions（不含 RTC）的瓦片：相对偏移取自 localPositions + RTC，而非已含 RTC 的 positions', () => {
    const bin = new Uint8Array(24);
    new Float32Array(bin.buffer, 0, 6).set([0, 0, 0, 0.01, 0, 0]);
    const decoded = parseI3dm(buildI3dm({
      featureTableJson: { INSTANCES_LENGTH: 2, POSITION: { byteOffset: 0 }, RTC_CENTER: [R, 0, 0] },
      featureTableBin: bin,
    }));
    // 构造一个「旧解码器结果」形态：positions 被 f32(RTC + raw) 抹平（两个实例重合），localPositions 保留真值
    const legacyShaped = {
      ...decoded,
      positions: new Float32Array([R, 0, 0, R, 0, 0]),
      localPositions: new Float32Array([0, 0, 0, 0.01, 0, 0]),
    };
    const parsed: ParsedGltfModel = {
      primitives: [{
        vertices: new Float32Array(8), // 单顶点 (0,0,0)
        indices: new Uint32Array([0]),
        material: {} as never,
        nodeMatrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
      }],
    };
    const baked = bakeI3dmModel(parsed, legacyShaped, Matrix4.identity());
    expect(Array.from(baked.origin)).toEqual([R, 0, 0]); // RTC 为原点
    const v = baked.model.primitives[0].vertices;
    expect(v[0]).toBeCloseTo(0, 6);       // 实例 0：local 0 + RTC − 原点 = 0
    expect(v[8]).toBeCloseTo(0.01, 6);    // 实例 1：local 0.01 + RTC − 原点 = 0.01（旧 positions 会得 0）
  });

  it('实例偏移 0.25 m / 3.25 m（RTC = 绝对 ECEF）：经 localPositions 精确保持（判据 < 1e-3 m，替代旧的 ≤ 0.25 m 边界）', async () => {
    mockState.calls.length = 0;
    const rtc: [number, number, number] = [R, 0, 0];
    const bin = new Uint8Array(24);
    new Float32Array(bin.buffer, 0, 6).set([0.25, 0, 0, 3.25, 0, 0]);
    const tile = buildI3dm({
      featureTableJson: { INSTANCES_LENGTH: 2, POSITION: { byteOffset: 0 }, RTC_CENTER: rtc },
      featureTableBin: bin,
    });
    const uri = toDataUri(tile);
    await loadTileContent({} as Context, { uri, resolvedUrl: uri, kind: 'i3dm' }, Matrix4.fromUniformScale(1 / R));
    const vertices = lastBuilt().options.vertices as Float32Array;
    // 旧路径（positions = f32(RTC + raw)）：R + 0.25 → R、R + 3.25 → R + 3.0（0.5 的整数倍）
    expect(vertices[0]).toBeCloseTo(0.25, 6);
    expect(vertices[24]).toBeCloseTo(3.25, 6);
    // 模型矩阵平移旁车 = RTC（f32 值，R 可精确表示）
    const t = (lastBuilt().instance.modelMatrix as Matrix4).exactTranslation!;
    expect((t[0] * R) / rtc[0]).toBeCloseTo(1, 6);
  });
});

describe('bakeI3dmModel – 顶点数上限截断', () => {
  it('超过上限：warn 一次并截断为前若干个完整实例（保留索引偏移与批号）', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const bin = new Uint8Array(24 + 2);
      new Float32Array(bin.buffer, 0, 6).set([0, 0, 0, 10, 0, 0]);
      bin.set([0, 1], 24);
      const tileData = parseI3dm(buildI3dm({
        featureTableJson: {
          INSTANCES_LENGTH: 2,
          POSITION: { byteOffset: 0 },
          BATCH_ID: { byteOffset: 24, componentType: 'UNSIGNED_BYTE' },
        },
        featureTableBin: bin,
      }));
      const vertices = new Float32Array(3 * 8);
      const parsed: ParsedGltfModel = {
        primitives: [{
          vertices,
          indices: new Uint32Array([0, 1, 2]),
          material: {} as never,
          nodeMatrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
        }],
      };
      // 每实例 3 顶点，上限 4 → 只留 1 个完整实例
      const baked = bakeI3dmModel(parsed, tileData, Matrix4.identity(), 4);
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(warnSpy.mock.calls[0][0]).toMatch(/截断为前 1 个实例/);
      // 烘焙原点 = 两实例质心 (5,0,0)
      expect(Array.from(baked.origin)).toEqual([5, 0, 0]);
      const prim = baked.model.primitives[0];
      expect(prim.vertices.length).toBe(3 * 8);
      expect(Array.from(prim.indices)).toEqual([0, 1, 2]);
      expect(Array.from(prim.batchIds!)).toEqual([0, 0, 0]);
      // 实例 0 相对质心 (−5,0,0) → Y-up 帧 (−5,0,0)
      expect(prim.vertices[0]).toBe(-5);
      expect(prim.vertices[1]).toBe(0);
      expect(prim.vertices[2]).toBe(0);
    } finally {
      warnSpy.mockRestore();
    }
  });
});

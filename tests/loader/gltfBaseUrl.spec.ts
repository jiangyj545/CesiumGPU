/**
 * gltfBaseUrl.spec.ts – `GltfLoader.parseGlbBuffer(buffer, baseUrl?)`（T1 / T4 契约）。
 *
 * 背景：3D Tiles 1.1 直 content 的 `.gltf` 与 i3dm 外链 `.gltf`（gltfFormat=0）都没有
 * 「文件 URL」——外部 buffer / image 的相对 uri 必须按 content / `.gltf` 的最终 URL 解析；
 * 若按页面 URL 解析会 404。新增可选第二参 `baseUrl` 供 tileset 层传入。
 *
 * 覆盖：
 *  ① 传入绝对 baseUrl：相对 uri buffer 按 `new URL(uri, baseUrl)` 解析并 fetch，位置解析正确；
 *  ② 缺省 baseUrl、无 document → 回退 `http://localhost/`（旧行为逐字节不变）；
 *  ③ 缺省 baseUrl、有 document → 按 `document.baseURI` 解析（旧行为不变）；
 *  ④ 反例：buffer fetch 404 → 抛带最终 URL 的错误（不静默）。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { GltfLoader } from '../../src/loader/GltfLoader';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** 最小 .gltf JSON 字节：POSITION 在外部 `data.bin`（相对 uri）里。 */
function minimalGltfJson(): ArrayBuffer {
  const json = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, mode: 4 }] }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 1, type: 'VEC3' }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 12 }],
    buffers: [{ byteLength: 12, uri: 'data.bin' }],
  };
  return new Uint8Array(new TextEncoder().encode(JSON.stringify(json))).buffer;
}

const POSITION_BYTES = new Uint8Array(new Float32Array([1.5, -2, 3]).buffer);

/**
 * 用桩替换全局 fetch：记录请求 URL；返回最小 `Response` 形状（`_loadUri` 只用 `ok` / `arrayBuffer()`）。
 * @returns 每次 fetch 请求的 URL 序列
 */
function stubFetch(handler: (url: string) => { ok: boolean; status?: number; statusText?: string; bytes?: Uint8Array }): string[] {
  const calls: string[] = [];
  vi.stubGlobal('fetch', async (input: unknown) => {
    const url = String(input);
    calls.push(url);
    const res = handler(url);
    return {
      ok: res.ok,
      status: res.status ?? (res.ok ? 200 : 404),
      statusText: res.statusText ?? (res.ok ? 'OK' : 'Not Found'),
      arrayBuffer: async () => {
        const b = res.bytes ?? new Uint8Array(0);
        return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
      },
    };
  });
  return calls;
}

describe('GltfLoader.parseGlbBuffer(buffer, baseUrl?)', () => {
  it('① 自定义 baseUrl：相对 uri buffer 按 content URL 解析并 fetch，位置逐值正确', async () => {
    const calls = stubFetch((url) => (url.endsWith('/tiles/1/data.bin')
      ? { ok: true, bytes: POSITION_BYTES }
      : { ok: false, status: 404, statusText: 'Not Found' }));
    const model = await GltfLoader.parseGlbBuffer(minimalGltfJson(), 'https://host.example/tiles/1/tile.gltf');
    expect(calls).toEqual(['https://host.example/tiles/1/data.bin']);
    expect(model.primitives).toHaveLength(1);
    const v = model.primitives[0].vertices;
    expect([v[0], v[1], v[2]]).toEqual([1.5, -2, 3]);
  });

  it('② 缺省 baseUrl、无 document → http://localhost/（旧行为不变）', async () => {
    const calls = stubFetch(() => ({ ok: true, bytes: POSITION_BYTES }));
    const model = await GltfLoader.parseGlbBuffer(minimalGltfJson());
    expect(calls).toEqual(['http://localhost/data.bin']);
    expect(model.primitives[0].vertices[0]).toBeCloseTo(1.5, 6);
  });

  it('③ 缺省 baseUrl、有 document → document.baseURI（旧行为不变）', async () => {
    vi.stubGlobal('document', { baseURI: 'https://host.example/app/' });
    const calls = stubFetch(() => ({ ok: true, bytes: POSITION_BYTES }));
    const model = await GltfLoader.parseGlbBuffer(minimalGltfJson());
    expect(calls).toEqual(['https://host.example/app/data.bin']);
    expect(model.primitives).toHaveLength(1);
  });

  it('④ 反例：外部 buffer 404 → 抛带最终 URL 的错误（不静默）', async () => {
    stubFetch(() => ({ ok: false, status: 404, statusText: 'Not Found' }));
    await expect(GltfLoader.parseGlbBuffer(minimalGltfJson(), 'https://host.example/tiles/1/tile.gltf'))
      .rejects.toThrow(/failed to fetch buffer "https:\/\/host\.example\/tiles\/1\/data\.bin"/);
  });
});

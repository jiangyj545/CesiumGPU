/**
 * multiContent.spec.ts – 多内容 `contents[]`（3D Tiles 1.1 / `3DTILES_multiple_contents` 扩展）
 * 与 tileset 级 `extensionsRequired` 门禁：
 * ① parseTileset：`contents[]` 全部解析（`content` = 首个，兼容旧代码）；1.0 扩展写法同样解析；
 * ② fetchTilesetJson：白名单内 required 通过；白名单外 required 抛错列名；used 仅 warn；
 * ③ Tileset3D：多内容逐条入队、同一 URL 去重；**全部内容驻留才算该瓦片 loaded**
 *    （REPLACE 下有一条内容未就绪时父瓦片仍可见；全部就绪后父隐藏、子内容全显示）。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { fetchTilesetJson, parseTileset } from '../../src/tileset/TilesetContentLoader';
import { Tileset3D } from '../../src/tileset/Tileset3D';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import type { Scene } from '../../src/scene/Scene';
import { Camera } from '../../src/scene/Camera';
import { Matrix4 } from '../../src/math/Matrix4';
import type { Context } from '../../src/renderer/Context';

class FakePrimitive {
  show = false;
  translucent = false;
  destroyed = false;
  modelMatrix: Matrix4 = Matrix4.identity();
  destroy(): void { this.destroyed = true; }
}

function makeFakeScene(): { scene: Scene; collection: PrimitiveCollection } {
  const collection = new PrimitiveCollection();
  const scene = {
    primitives: collection,
    addPrimitive: (p: Primitive) => { collection.add(p); },
    addTransparentPrimitive: (p: Primitive) => { collection.add(p); },
    _context: {} as Context,
  } as unknown as Scene;
  return { scene, collection };
}

interface ManualLoader {
  loader: ReturnType<typeof vi.fn>;
  requestedUrls: string[];
  resolve(url: string): void;
}

function makeManualLoader(): ManualLoader {
  const resolvers = new Map<string, () => void>();
  const requestedUrls: string[] = [];
  const loader = vi.fn((_ctx: Context, content: { resolvedUrl: string }) => {
    requestedUrls.push(content.resolvedUrl);
    return new Promise<{ primitives: Primitive[]; textures: GPUTexture[] }>((resolve) => {
      resolvers.set(content.resolvedUrl, () =>
        resolve({ primitives: [new FakePrimitive() as unknown as Primitive], textures: [] })
      );
    });
  });
  return {
    loader,
    requestedUrls,
    resolve(url: string): void {
      const r = resolvers.get(url);
      if (!r) throw new Error(`no pending request for ${url}`);
      r();
    },
  };
}

function stubTilesetFetch(payload: object): void {
  vi.stubGlobal('fetch', vi.fn(async () => ({
    ok: true,
    arrayBuffer: async () =>
      new TextEncoder().encode(JSON.stringify(payload)).buffer as ArrayBuffer,
  })));
}

function makeNadirCamera(): Camera {
  const camera = new Camera();
  camera.setView({
    destination: { lon: 0, lat: 0, height: Camera.EARTH_SCALE },
    orientation: { heading: 0, pitch: -Math.PI / 2 },
  });
  return camera;
}

async function settle(): Promise<void> {
  for (let i = 0; i < 6; i++) await new Promise((r) => setTimeout(r, 0));
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('parseTileset – 多内容 contents[]', () => {
  it('1.1 contents[]：全部解析（content = contents[0]）；kind 按扩展名判定（含 i3dm / cmpt）', () => {
    const node = parseTileset({
      root: {
        geometricError: 100,
        boundingVolume: { sphere: [0, 0, 0, 1] },
        contents: [
          { uri: 'a.glb' },
          { uri: 'b.pnts' },
          { uri: 'c.i3dm' },
          { uri: 'd.cmpt' },
        ],
      },
    }, 'http://test/dir/tileset.json');
    expect(node.contents).toHaveLength(4);
    expect(node.content).toBe(node.contents[0]);
    expect(node.contents.map((c) => c.kind)).toEqual(['glb', 'pnts', 'i3dm', 'cmpt']);
    expect(node.contents.map((c) => c.resolvedUrl)).toEqual([
      'http://test/dir/a.glb', 'http://test/dir/b.pnts',
      'http://test/dir/c.i3dm', 'http://test/dir/d.cmpt',
    ]);
  });

  it('1.0 的 3DTILES_multiple_contents 扩展：content.extensions 里的 contents[] 生效', () => {
    const node = parseTileset({
      root: {
        geometricError: 100,
        boundingVolume: { sphere: [0, 0, 0, 1] },
        content: {
          uri: 'ignored.glb',
          extensions: {
            '3DTILES_multiple_contents': {
              contents: [{ uri: 'x.glb' }, { uri: 'y.pnts' }],
            },
          },
        },
      },
    }, 'http://test/dir/tileset.json');
    expect(node.contents.map((c) => c.uri)).toEqual(['x.glb', 'y.pnts']);
    expect(node.content?.uri).toBe('x.glb');
  });

  it('单 content 的老写法：contents 长度 1，content 仍指向它', () => {
    const node = parseTileset({
      root: {
        geometricError: 10,
        boundingVolume: { sphere: [0, 0, 0, 1] },
        content: { uri: 'one.glb' },
      },
    }, 'http://test/tileset.json');
    expect(node.contents).toHaveLength(1);
    expect(node.content?.resolvedUrl).toBe('http://test/one.glb');
  });
});

describe('fetchTilesetJson – tileset 级 extensionsRequired / extensionsUsed 门禁', () => {
  const root = { geometricError: 1, boundingVolume: { sphere: [0, 0, 0, 1] } };

  it('白名单内 required（3DTILES_implicit_tiling / 3DTILES_multiple_contents / 3DTILES_content_gltf）→ 通过', async () => {
    stubTilesetFetch({
      root,
      extensionsRequired: ['3DTILES_implicit_tiling', '3DTILES_multiple_contents', '3DTILES_content_gltf'],
    });
    const { json } = await fetchTilesetJson('http://test/tileset.json');
    expect(json.root).toBeDefined();
  });

  it('白名单外 required → 抛错并列出扩展名', async () => {
    stubTilesetFetch({ root, extensionsRequired: ['3DTILES_fake_ext', '3DTILES_content_gltf'] });
    await expect(fetchTilesetJson('http://test/tileset.json')).rejects.toThrow(/3DTILES_fake_ext/);
  });

  it('extensionsRequired 非字符串数组 → 抛错（不静默）', async () => {
    stubTilesetFetch({ root, extensionsRequired: '3DTILES_implicit_tiling' });
    await expect(fetchTilesetJson('http://test/tileset.json')).rejects.toThrow(/字符串数组/);
  });

  it('extensionsUsed 含白名单外扩展 → 仅 warn（降级继续）', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      stubTilesetFetch({ root, extensionsUsed: ['3DTILES_batch_table_hierarchy'] });
      const { json } = await fetchTilesetJson('http://test/tileset.json');
      expect(json.root).toBeDefined();
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(String(warnSpy.mock.calls[0][0])).toContain('3DTILES_batch_table_hierarchy');
    } finally {
      warnSpy.mockRestore();
    }
  });
});

describe('Tileset3D – 多内容调度', () => {
  it('全部内容驻留才算 loaded：父瓦片（REPLACE 回退）在子第二条内容就绪前保持可见', async () => {
    const manual = makeManualLoader();
    const { scene, collection } = makeFakeScene();
    stubTilesetFetch({
      root: {
        boundingVolume: { sphere: [0, 0, 0, 0.001] },
        geometricError: 1e6,
        content: { uri: 'root.glb' },
        children: [{
          boundingVolume: { sphere: [0, 0, 0, 0.0005] },
          geometricError: 100,
          contents: [{ uri: 'c1.glb' }, { uri: 'c2.glb' }],
        }],
      },
    });
    const tileset = new Tileset3D({
      url: 'http://test/tileset.json', scene, maximumSseError: 16, _contentLoader: manual.loader as never,
    });
    await tileset.ready();
    const camera = makeNadirCamera();

    tileset.update(camera);
    // 两个内容都入队（与祖先一起，共 3 条）
    expect(manual.requestedUrls.sort()).toEqual([
      'http://test/c1.glb', 'http://test/c2.glb', 'http://test/root.glb',
    ]);
    expect(tileset.stats.requested).toBe(3);

    // 祖先就绪 → 上屏
    manual.resolve('http://test/root.glb');
    await settle();
    tileset.update(camera);
    const rootPrim = collection.get(0);
    expect(rootPrim.show).toBe(true);
    expect(tileset.stats.drawn).toBe(1);

    // 子第一条内容就绪 → 子未完全 loaded → 父仍可见（REPLACE 回退）
    manual.resolve('http://test/c1.glb');
    await settle();
    tileset.update(camera);
    expect(rootPrim.show).toBe(true);
    const c1Prim = collection.get(1);
    expect(c1Prim.show).toBe(true);
    expect(tileset.stats.cached).toBe(2);

    // 子第二条内容就绪 → 子 loaded → 父隐藏、两条子内容都显示；drawn 按瓦片计 = 1
    manual.resolve('http://test/c2.glb');
    await settle();
    tileset.update(camera);
    expect(rootPrim.show).toBe(false);
    expect(c1Prim.show).toBe(true);
    expect(collection.get(2).show).toBe(true);
    expect(tileset.stats.cached).toBe(3);
    expect(tileset.stats.drawn).toBe(1);
    expect(tileset.stats.failed).toBe(0);

    tileset.destroy();
    expect(collection.length).toBe(0);
  });

  it('同一 content URL 被多个瓦片引用：只请求一次（按 resolvedUrl 去重）', async () => {
    const manual = makeManualLoader();
    const { scene } = makeFakeScene();
    stubTilesetFetch({
      root: {
        boundingVolume: { sphere: [0, 0, 0, 0.001] },
        geometricError: 1e6,
        children: [
          { boundingVolume: { sphere: [0, 0, 0, 0.0005] }, geometricError: 100, content: { uri: 'same.glb' } },
          { boundingVolume: { sphere: [0, 0, 0, 0.0006] }, geometricError: 100, content: { uri: 'same.glb' } },
        ],
      },
    });
    const tileset = new Tileset3D({
      url: 'http://test/tileset.json', scene, maximumSseError: 16, _contentLoader: manual.loader as never,
    });
    await tileset.ready();
    tileset.update(makeNadirCamera());
    expect(manual.requestedUrls).toEqual(['http://test/same.glb']);
    expect(tileset.stats.requested).toBe(1);
    tileset.destroy();
  });
});

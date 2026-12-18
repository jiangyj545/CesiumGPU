/**
 * implicitTilingIntegration.spec.ts – 隐式瓦片（3D Tiles 1.1 implicit tiling）集成：
 * ① parseTileset：`implicitTiling` → `node.implicit` 元数据（根无内容、无子节点），非法配置抛错；
 * ② expandImplicitSubtree：子树可用性位流 → children / contents（模板 URL 按绝对坐标展开、
 *    几何误差逐层减半、子子树根占位节点带 implicit 元数据）；
 * ③ Tileset3D 惰性展开：子树请求 URL 精确、未就绪按叶子渲染、就绪后细分并请求内容；
 *    子树 404 → failed 计数 + 30 s 窗口内不重发；更深层子树根按需再取。
 *
 * 子树取数走真实 `loadSubtree`（global.fetch 桩按 URL 路由）；瓦片内容经 `_contentLoader` 测试缝。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { expandImplicitSubtree, parseTileset } from '../../src/tileset/TilesetContentLoader';
import { decodeSubtree } from '../../src/tileset/SubtreeDecoder';
import { Tileset3D } from '../../src/tileset/Tileset3D';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import type { Scene } from '../../src/scene/Scene';
import { Camera } from '../../src/scene/Camera';
import type { Context } from '../../src/renderer/Context';

const text = (s: string): Uint8Array => new TextEncoder().encode(s);
const pad8 = (n: number): number => (8 - (n % 8)) % 8;

/** 按 LSB 先打包位数组成字节（3D Metadata Booleans）。 */
function packBits(bits: number[]): Uint8Array {
  const out = new Uint8Array(Math.ceil(bits.length / 8));
  bits.forEach((bit, i) => {
    if (bit) out[i >> 3] |= 1 << (i & 7);
  });
  return out;
}

/** 二进制子树：24B 头（subt/version/u64 jsonLen/u64 binLen）+ 空格补齐 8 的 JSON + 补 0 的二进制块。 */
function buildSubtreeBinary(json: object, binary?: Uint8Array): ArrayBuffer {
  const jsonRaw = text(JSON.stringify(json));
  const jsonLen = jsonRaw.length + pad8(jsonRaw.length);
  const binRaw = binary ?? new Uint8Array(0);
  const binLen = binRaw.length + pad8(binRaw.length);
  const total = 24 + jsonLen + binLen;
  const out = new ArrayBuffer(total);
  const dv = new DataView(out);
  const u8 = new Uint8Array(out);
  u8.set(text('subt'), 0);
  dv.setUint32(4, 1, true);
  dv.setUint32(8, jsonLen, true);
  dv.setUint32(16, binLen, true);
  u8.set(jsonRaw, 24);
  u8.fill(0x20, 24 + jsonRaw.length, 24 + jsonLen);
  u8.set(binRaw, 24 + jsonLen);
  return out;
}

/** QUADTREE、subtreeLevels=2：tile/content 全可用（常量 1）、无子子树。 */
function fullSubtree(): ArrayBuffer {
  return buildSubtreeBinary({
    tileAvailability: { constant: 1 },
    contentAvailability: [{ constant: 1 }],
    childSubtreeAvailability: { constant: 0 },
  });
}

/** QUADTREE、subtreeLevels=2：只让 (0,0) 位可用（内容同位）、子子树 (0,0) 可用。 */
function sparseSubtreeWithChild(): ArrayBuffer {
  const tileBits = packBits([1, 0, 1, 0, 0]); // 位 0（根）与位 2（level1 (1,0)）
  const childBits = packBits([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  const bin = new Uint8Array(16);
  bin.set(tileBits, 0);
  bin.set(childBits, 8);
  return buildSubtreeBinary({
    buffers: [{ byteLength: 16 }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 1 }, { buffer: 0, byteOffset: 8, byteLength: 2 }],
    tileAvailability: { bitstream: 0, availableCount: 2 },
    contentAvailability: [{ bitstream: 0, availableCount: 2 }],
    childSubtreeAvailability: { bitstream: 1, availableCount: 1 },
  }, bin);
}

const R = 6378137;
const IMPLICIT_ROOT = {
  boundingVolume: { box: [0, 0, 0, 500, 0, 0, 0, 500, 0, 0, 0, 500] },
  geometricError: 1e6,
  refine: 'REPLACE',
  implicitTiling: {
    subdivisionScheme: 'QUADTREE',
    subtreeLevels: 2,
    availableLevels: 2,
    content: { uri: 'tiles/{level}/{x}/{y}.glb' },
    subtrees: { uri: 'subtrees/{level}/{x}/{y}.subtree' },
  },
};

function implicitTileset(availableLevels = 2): object {
  return {
    root: {
      ...IMPLICIT_ROOT,
      implicitTiling: { ...IMPLICIT_ROOT.implicitTiling, availableLevels },
    },
  };
}

// ── ① parseTileset ───────────────────────────────────────────────────────────

describe('parseTileset – implicitTiling 元数据', () => {
  it('隐式根：带 implicit 元数据、无内容、无子节点（等子树展开）；模板与基准 URL 记入元数据', () => {
    const node = parseTileset(implicitTileset(), 'http://test/ts/tileset.json');
    expect(node.implicit).toBeDefined();
    expect(node.content).toBeNull();
    expect(node.contents).toHaveLength(0);
    expect(node.children).toHaveLength(0);
    expect(node.implicit!.subdivisionScheme).toBe('QUADTREE');
    expect(node.implicit!.subtreeLevels).toBe(2);
    expect(node.implicit!.availableLevels).toBe(2);
    expect(node.implicit!.contentTemplates).toEqual(['tiles/{level}/{x}/{y}.glb']);
    expect(node.implicit!.subtreeUriTemplate).toBe('subtrees/{level}/{x}/{y}.subtree');
    expect(node.implicit!.coordinates).toEqual({ level: 0, x: 0, y: 0 });
    expect(node.implicit!.isSubtreeRoot).toBe(true);
    expect(node.implicit!.subtreeLoaded).toBe(false);
    expect(node.implicit!.baseUrl).toBe('http://test/ts/tileset.json');
  });

  it('反例：缺 subtrees.uri / sphere 包围体 / 非法 subdivisionScheme → 抛清晰错误', () => {
    const base = implicitTileset() as { root: Record<string, unknown> };
    expect(() => parseTileset({
      root: {
        ...base.root,
        implicitTiling: { ...(base.root.implicitTiling as object), subtrees: undefined },
      },
    }, 'http://test/t/tileset.json')).toThrow(/subtrees\.uri/);
    expect(() => parseTileset({
      root: { ...base.root, boundingVolume: { sphere: [0, 0, 0, 500] } },
    }, 'http://test/t/tileset.json')).toThrow(/sphere 不支持隐式细分/);
    expect(() => parseTileset({
      root: {
        ...base.root,
        implicitTiling: { ...(base.root.implicitTiling as object), subdivisionScheme: 'HEX' },
      },
    }, 'http://test/t/tileset.json')).toThrow(/QUADTREE 或 OCTREE/);
  });

  it('1.0 扩展写法：root.extensions["3DTILES_implicit_tiling"]（内容模板在瓦片自身 content）→ 与核心写法同样的 ImplicitTileInfo', () => {
    // 门禁白名单允许 3DTILES_implicit_tiling；若解析只认核心字段 implicitTiling，这种 tileset 会整树空白
    const core = parseTileset(implicitTileset(), 'http://test/ts/tileset.json').implicit!;
    const extNode = parseTileset({
      root: {
        boundingVolume: { box: [0, 0, 0, 500, 0, 0, 0, 500, 0, 0, 0, 500] },
        geometricError: 1e6,
        refine: 'REPLACE',
        content: { uri: 'tiles/{level}/{x}/{y}.glb' },
        extensions: {
          '3DTILES_implicit_tiling': {
            subdivisionScheme: 'QUADTREE',
            subtreeLevels: 2,
            availableLevels: 2,
            subtrees: { uri: 'subtrees/{level}/{x}/{y}.subtree' },
          },
        },
      },
    }, 'http://test/ts/tileset.json');
    const ext = extNode.implicit!;
    expect(ext.subdivisionScheme).toBe(core.subdivisionScheme);
    expect(ext.subtreeLevels).toBe(core.subtreeLevels);
    expect(ext.availableLevels).toBe(core.availableLevels);
    expect(ext.contentTemplates).toEqual(core.contentTemplates);
    expect(ext.subtreeUriTemplate).toBe(core.subtreeUriTemplate);
    expect(ext.rootBoundingVolume).toEqual(core.rootBoundingVolume);
    expect(ext.rootGeometricError).toBe(core.rootGeometricError);
    expect(ext.isSubtreeRoot).toBe(true);
    expect(ext.coordinates).toEqual({ level: 0, x: 0, y: 0 });
    expect(ext.baseUrl).toBe('http://test/ts/tileset.json');
    // 隐式根：content 模板不直接当内容，内容来自子树
    expect(extNode.contents).toHaveLength(0);
    expect(extNode.content).toBeNull();
    expect(extNode.children).toHaveLength(0);
  });

  it('1.0 扩展写法 + contents[] 多内容模板 → 全部进 contentTemplates；核心字段与扩展并存 → 核心优先', () => {
    const multi = parseTileset({
      root: {
        boundingVolume: { box: [0, 0, 0, 500, 0, 0, 0, 500, 0, 0, 0, 500] },
        geometricError: 1e6,
        contents: [{ uri: 'a/{level}/{x}/{y}.glb' }, { uri: 'b/{level}/{x}/{y}.pnts' }],
        extensions: {
          '3DTILES_implicit_tiling': {
            subdivisionScheme: 'QUADTREE', subtreeLevels: 2, availableLevels: 2,
            subtrees: { uri: 'subtrees/{level}/{x}/{y}.subtree' },
          },
        },
      },
    }, 'http://test/ts/tileset.json');
    expect(multi.implicit!.contentTemplates).toEqual(['a/{level}/{x}/{y}.glb', 'b/{level}/{x}/{y}.pnts']);

    const both = parseTileset({
      root: {
        boundingVolume: { box: [0, 0, 0, 500, 0, 0, 0, 500, 0, 0, 0, 500] },
        geometricError: 1e6,
        content: { uri: 'ext/{level}.glb' },
        implicitTiling: {
          subdivisionScheme: 'OCTREE', subtreeLevels: 3, availableLevels: 4,
          content: { uri: 'core/{level}/{x}/{y}/{z}.glb' },
          subtrees: { uri: 'core-sub/{level}/{x}/{y}/{z}.subtree' },
        },
        extensions: {
          '3DTILES_implicit_tiling': {
            subdivisionScheme: 'QUADTREE', subtreeLevels: 2, availableLevels: 2,
            subtrees: { uri: 'ext-sub/{level}.subtree' },
          },
        },
      },
    }, 'http://test/ts/tileset.json');
    expect(both.implicit!.subdivisionScheme).toBe('OCTREE');
    expect(both.implicit!.subtreeLevels).toBe(3);
    expect(both.implicit!.availableLevels).toBe(4);
    expect(both.implicit!.contentTemplates).toEqual(['core/{level}/{x}/{y}/{z}.glb']);
    expect(both.implicit!.subtreeUriTemplate).toBe('core-sub/{level}/{x}/{y}/{z}.subtree');
  });

  it('反例：extensions["3DTILES_implicit_tiling"] 不是对象 → 抛错（不静默忽略）', () => {
    expect(() => parseTileset({
      root: {
        boundingVolume: { box: [0, 0, 0, 500, 0, 0, 0, 500, 0, 0, 0, 500] },
        geometricError: 1e6,
        content: { uri: 'tiles/{level}/{x}/{y}.glb' },
        extensions: { '3DTILES_implicit_tiling': 42 },
      },
    }, 'http://test/t/tileset.json')).toThrow(/3DTILES_implicit_tiling.*必须是对象/);
  });
});

// ── ② expandImplicitSubtree ──────────────────────────────────────────────────

describe('expandImplicitSubtree – 子树 → children / contents', () => {
  it('全可用子树：根内容 + 4 个子节点（URL 按绝对坐标展开、几何误差减半、包围球细分）、无子子树', () => {
    const node = parseTileset(implicitTileset(), 'http://test/ts/tileset.json');
    expandImplicitSubtree(node, decodeSubtree(fullSubtree(), { subdivisionScheme: 'QUADTREE', subtreeLevels: 2 }));
    expect(node.content?.resolvedUrl).toBe('http://test/ts/tiles/0/0/0.glb');
    expect(node.implicit!.subtreeLoaded).toBe(true);
    expect(node.children).toHaveLength(4);
    const urls = node.children.map((c) => c.content!.resolvedUrl).sort();
    expect(urls).toEqual([
      'http://test/ts/tiles/1/0/0.glb', 'http://test/ts/tiles/1/0/1.glb',
      'http://test/ts/tiles/1/1/0.glb', 'http://test/ts/tiles/1/1/1.glb',
    ]);
    for (const child of node.children) {
      expect(child.geometricError).toBe(5e5);
      expect(child.depth).toBe(1);
      expect(child.parent).toBe(node);
      expect(child.refine).toBe('REPLACE');
      expect(child.implicit).toBeUndefined(); // 普通隐式子节点不再带 implicit（非子树根）
    }
    // 包围球：根半轴 500 → 子 (1,0) 中心 (250, −250, 0) 米 → /R；
    // 半径：QUADTREE 只切 x/y，z 半轴保持 500 → 保守半径 = 最大半轴 500 / R
    //（矩阵是 f32：归一化小量按相对误差比，f32 相对精度 ~6e-8）
    const c10 = node.children.find((c) => c.content?.resolvedUrl.endsWith('tiles/1/1/0.glb'))!;
    expect(c10.sphere.center.x / (250 / R)).toBeCloseTo(1, 6);
    expect(c10.sphere.center.y / (-250 / R)).toBeCloseTo(1, 6);
    expect(c10.sphere.center.z).toBeCloseTo(0, 12);
    expect(c10.sphere.radius / (500 / R)).toBeCloseTo(1, 6);
  });

  it('稀疏子树 + 子子树：只有可用位建节点；层 2 的子子树根为带 implicit 的占位节点（无内容、等惰性展开）', () => {
    const node = parseTileset(implicitTileset(3), 'http://test/ts/tileset.json');
    expandImplicitSubtree(node, decodeSubtree(sparseSubtreeWithChild(), { subdivisionScheme: 'QUADTREE', subtreeLevels: 2 }));
    expect(node.content?.resolvedUrl).toBe('http://test/ts/tiles/0/0/0.glb');
    // 位 2 = level1 (x=1,y=0) → 唯一有内容的子节点；level-2 的子子树 (0,0) 挂在 level1 (0,0) 下，
    // 而 (0,0) 不可用 → 补一个无内容的占位祖先（root 共 2 个子节点）
    expect(node.children).toHaveLength(2);
    const child = node.children.find((c) => c.content !== null)!;
    expect(child.content?.resolvedUrl).toBe('http://test/ts/tiles/1/1/0.glb');
    const placeholders = node.children.filter((c) => c.content === null);
    expect(placeholders).toHaveLength(1);
    const subtreeRoot = placeholders[0].children[0];
    expect(subtreeRoot.implicit?.isSubtreeRoot).toBe(true);
    expect(subtreeRoot.implicit?.coordinates).toEqual({ level: 2, x: 0, y: 0 });
    expect(subtreeRoot.implicit?.subtreeLoaded).toBe(false);
    expect(subtreeRoot.content).toBeNull();
    expect(subtreeRoot.geometricError).toBe(2.5e5);
    expect(subtreeRoot.depth).toBe(2);
  });
});

// ── ③ Tileset3D 惰性展开 ────────────────────────────────────────────────────

class FakePrimitive {
  show = false;
  translucent = false;
  destroyed = false;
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

function makeInstantLoader(): {
  loader: ReturnType<typeof vi.fn>;
  requested: string[];
} {
  const requested: string[] = [];
  const loader = vi.fn((_ctx: Context, content: { resolvedUrl: string }) => {
    requested.push(content.resolvedUrl);
    return Promise.resolve({
      primitives: [new FakePrimitive() as unknown as Primitive],
      textures: [],
    });
  });
  return { loader, requested };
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
  for (let i = 0; i < 8; i++) await new Promise((r) => setTimeout(r, 0));
}

function jsonResponse(payload: object): {
  ok: true; status: number; statusText: string; arrayBuffer: () => Promise<ArrayBuffer>;
} {
  return {
    ok: true,
    status: 200,
    statusText: 'OK',
    arrayBuffer: async () => text(JSON.stringify(payload)).buffer as ArrayBuffer,
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('Tileset3D – 隐式瓦片惰性展开', () => {
  it('子树 URL 精确；未就绪按叶子渲染；就绪后细分、内容 URL 按绝对坐标展开、REPLACE 父隐藏', async () => {
    const subtreeBytes = fullSubtree();
    const subtreeUrls: string[] = [];
    let releaseSubtree: (() => void) | null = null;
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url.endsWith('tileset.json')) return jsonResponse(implicitTileset());
      subtreeUrls.push(url);
      await new Promise<void>((resolve) => { releaseSubtree = resolve; });
      return {
        ok: true, status: 200, statusText: 'OK',
        arrayBuffer: async () => subtreeBytes.slice(0),
      };
    }));
    const { scene, collection } = makeFakeScene();
    const seam = makeInstantLoader();
    const tileset = new Tileset3D({
      url: 'http://test/ts/tileset.json', scene, maximumSseError: 16, _contentLoader: seam.loader as never,
    });
    await tileset.ready();
    const camera = makeNadirCamera();

    // 第 1 帧：子树在途 → 按叶子选中根（无内容可请求）
    tileset.update(camera);
    await settle();
    expect(subtreeUrls).toEqual(['http://test/ts/subtrees/0/0/0.subtree']);
    expect(tileset.stats.selected).toBe(1);
    expect(seam.requested).toEqual([]);
    expect(tileset.stats.failed).toBe(0);

    // 子树就绪 → 展开：4 个子节点细分被选中；根内容 + 4 子内容入队
    releaseSubtree!();
    await settle();
    tileset.update(camera);
    await settle();
    expect(tileset.stats.selected).toBe(4);
    expect(seam.requested.sort()).toEqual([
      'http://test/ts/tiles/0/0/0.glb',
      'http://test/ts/tiles/1/0/0.glb',
      'http://test/ts/tiles/1/0/1.glb',
      'http://test/ts/tiles/1/1/0.glb',
      'http://test/ts/tiles/1/1/1.glb',
    ]);
    expect(tileset.stats.failed).toBe(0);

    // 渲染集收敛：REPLACE → 根隐藏、4 个子显示（drawn = 4）
    tileset.update(camera);
    expect(tileset.stats.drawn).toBe(4);
    expect(collection.length).toBe(5);
    expect(collection.get(0).show).toBe(false);
    for (let i = 1; i < 5; i++) expect(collection.get(i).show).toBe(true);

    // 子树不会重复请求（只取一次）
    tileset.update(camera);
    await settle();
    expect(subtreeUrls).toEqual(['http://test/ts/subtrees/0/0/0.subtree']);
    tileset.destroy();
  });

  it('子树 404 → failed 计数 + 30 s 重试窗口内不重发；仍按叶子渲染', async () => {
    const subtreeCalls: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url.endsWith('tileset.json')) return jsonResponse(implicitTileset());
      subtreeCalls.push(url);
      return {
        ok: false, status: 404, statusText: 'Not Found',
        arrayBuffer: async () => new ArrayBuffer(0),
      };
    }));
    const { scene } = makeFakeScene();
    const seam = makeInstantLoader();
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    try {
      const tileset = new Tileset3D({
        url: 'http://test/ts/tileset.json', scene, maximumSseError: 16, _contentLoader: seam.loader as never,
      });
      await tileset.ready();
      const camera = makeNadirCamera();
      tileset.update(camera);
      await settle();
      expect(tileset.stats.failed).toBe(1);
      expect(subtreeCalls).toEqual(['http://test/ts/subtrees/0/0/0.subtree']);
      expect(tileset.stats.selected).toBe(1);

      tileset.update(camera);
      await settle();
      expect(subtreeCalls).toHaveLength(1); // 窗口内不重发
      expect(tileset.stats.failed).toBe(1);
      tileset.destroy();
    } finally {
      errSpy.mockRestore();
    }
  });

  it('availableLevels=3：层 2 的子子树根按需再取子树（URL 按绝对坐标展开），内容到层 2', async () => {
    // 根子树：tile/content 常量可用；子子树位 0..3 可用 → level-2 的 (0,0),(1,0),(0,1),(1,1)
    const childBits = packBits([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    const rootBinary = new Uint8Array(16);
    rootBinary.set(childBits, 8);
    const rootSubtree = buildSubtreeBinary({
      buffers: [{ byteLength: 16 }],
      bufferViews: [{ buffer: 0, byteOffset: 8, byteLength: 2 }],
      tileAvailability: { constant: 1 },
      contentAvailability: [{ constant: 1 }],
      childSubtreeAvailability: { bitstream: 0, availableCount: 4 },
    }, rootBinary);
    const leafSubtree = fullSubtree();
    const subtreeUrls: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url.endsWith('tileset.json')) return jsonResponse(implicitTileset(3));
      subtreeUrls.push(url);
      const body = url.endsWith('subtrees/0/0/0.subtree') ? rootSubtree : leafSubtree;
      return { ok: true, status: 200, statusText: 'OK', arrayBuffer: async () => body.slice(0) };
    }));
    const { scene } = makeFakeScene();
    const seam = makeInstantLoader();
    const tileset = new Tileset3D({
      url: 'http://test/ts/tileset.json', scene, maximumSseError: 16, _contentLoader: seam.loader as never,
    });
    await tileset.ready();
    const camera = makeNadirCamera();

    // 泵若干帧：root 子树 → level-1 细分 → 4 个 level-2 子树根各取子树 → 内容到 level 2
    for (let i = 0; i < 5; i++) {
      tileset.update(camera);
      await settle();
    }
    expect(tileset.stats.failed).toBe(0);
    expect(subtreeUrls).toContain('http://test/ts/subtrees/0/0/0.subtree');
    for (const [x, y] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
      expect(subtreeUrls).toContain(`http://test/ts/subtrees/2/${x}/${y}.subtree`);
      expect(seam.requested).toContain(`http://test/ts/tiles/2/${x}/${y}.glb`);
    }
    // 选中 7 个叶子：层 1 里 (1,0)/(0,1)/(1,1) 没有可用子节点（3 个）+ 挂在 (0,0) 下的 4 个层 2 叶子
    expect(tileset.stats.selected).toBe(7);
    tileset.destroy();
  });

  it('子树请求跟随选择决策：无内容模板的纯索引树 SSE 低于阈值（选为叶子）不请求；SSE 超阈值需细分才请求', async () => {
    // 纯索引隐式树：没有任何内容模板（content 模板缺省）
    const INDEX_ROOT = {
      root: {
        boundingVolume: { box: [0, 0, 0, 500, 0, 0, 0, 500, 0, 0, 0, 500] },
        geometricError: 1000, // d=2 时 SSE ≈ 0.073 ≪ 16
        refine: 'REPLACE',
        implicitTiling: {
          subdivisionScheme: 'QUADTREE', subtreeLevels: 2, availableLevels: 2,
          subtrees: { uri: 'subtrees/{level}/{x}/{y}.subtree' },
        },
      },
    };
    const subtreeCalls: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url.endsWith('tileset.json')) return jsonResponse(INDEX_ROOT);
      subtreeCalls.push(url);
      return { ok: true, status: 200, statusText: 'OK', arrayBuffer: async () => fullSubtree().slice(0) };
    }));
    const { scene } = makeFakeScene();
    const seam = makeInstantLoader();
    const tileset = new Tileset3D({
      url: 'http://test/ts/tileset.json', scene, maximumSseError: 16, _contentLoader: seam.loader as never,
    });
    await tileset.ready();
    const camera = makeNadirCamera();

    // SSE 低于阈值 → 根选为叶子；无内容模板 → 不需要子树 → 零请求
    tileset.update(camera);
    await settle();
    expect(tileset.stats.selected).toBe(1);
    expect(subtreeCalls).toEqual([]);
    expect(tileset.stats.failed).toBe(0);

    // 把 SSE 阈值调小 → 需要细分（有更深层）→ 才请求子树
    tileset.setSseScale(0.001); // 阈值 16 × 0.001 = 0.016 < 0.073
    tileset.update(camera);
    await settle();
    expect(subtreeCalls).toEqual(['http://test/ts/subtrees/0/0/0.subtree']);
    expect(tileset.stats.failed).toBe(0);
    tileset.destroy();
  });

  it('有内容模板且 SSE 低于阈值（叶子层子树根）→ 仍请求子树（内容位在子树里，否则该瓦片无内容可画）', async () => {
    const LEAF_ROOT = {
      root: {
        boundingVolume: { box: [0, 0, 0, 500, 0, 0, 0, 500, 0, 0, 0, 500] },
        geometricError: 1000, // SSE ≈ 0.073 ≪ 16 → 选为叶子
        refine: 'REPLACE',
        implicitTiling: {
          subdivisionScheme: 'QUADTREE', subtreeLevels: 1, availableLevels: 1, // 只有根这一层：叶子层
          content: { uri: 'tiles/{level}/{x}/{y}.glb' },
          subtrees: { uri: 'subtrees/{level}/{x}/{y}.subtree' },
        },
      },
    };
    const subtreeCalls: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url.endsWith('tileset.json')) return jsonResponse(LEAF_ROOT);
      subtreeCalls.push(url);
      return { ok: true, status: 200, statusText: 'OK', arrayBuffer: async () => fullSubtree().slice(0) };
    }));
    const { scene } = makeFakeScene();
    const seam = makeInstantLoader();
    const tileset = new Tileset3D({
      url: 'http://test/ts/tileset.json', scene, maximumSseError: 16, _contentLoader: seam.loader as never,
    });
    await tileset.ready();
    const camera = makeNadirCamera();
    tileset.update(camera);
    await settle();
    expect(subtreeCalls).toEqual(['http://test/ts/subtrees/0/0/0.subtree']);
    tileset.update(camera);
    await settle();
    expect(seam.requested).toEqual(['http://test/ts/tiles/0/0/0.glb']);
    tileset.update(camera); // 渲染集收敛：内容已入缓存 → 显示
    expect(tileset.stats.drawn).toBe(1);
    tileset.destroy();
  });
});

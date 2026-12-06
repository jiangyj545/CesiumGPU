/**
 * globeImagerySkipReset.spec.ts – 卸载地形后影像抑制集合必须一起失效；拾取快照与主
 * 通道真正同源（2026-11-27）。
 *
 * 背景：为压住「平面影像壳 × 鼓起的地形」远距离互相闪烁，Globe 把**被地形完全盖住**
 * 的影像瓦片记进抑制集合 `_imagerySkipKeys`，`drawTiles` 跳过它们不画。这个集合只在
 * `_syncTerrainPrimitives()` 末尾重算，而它只在挂了地形层时运行——卸载地形后集合没人
 * 清：那批影像瓦片继续被藏着、地形又没了，画面中部出现一整条黑带（18 页实测近黑像素
 * 28.5%）。同时 `tilePrimitives`（拾取通道的绘制清单）没按抑制集合过滤：拾取 id 有效，
 * 但世界坐标是从主通道纹理回读的，主通道没画这块 → 读回零向量。
 *
 * 修复：`_clearTerrainPrimitives()` 开头（在 `size === 0` 早退之前）调
 * `_resetImagerySuppression()` 清集合并重置签名；`tilePrimitives` 跳过抑制集合。
 *
 * 覆盖：
 *  S  场景自检：影像瓦片与 z1 地理块的包含关系（期望值不靠信任）；
 *  R1 真实路径：挂地形 → update() → 抑制集合非空 → tilePrimitives 不含被抑制的影像
 *     瓦片、含地形图元与未被抑制的影像瓦片，且与 drawTiles 的绘制序列逐项同序；
 *  R2 真实路径续：setTerrainProvider(null) → 集合与签名清空、地形图元清空；
 *     tilePrimitives 含全部影像瓦片，drawTiles 把每块影像瓦片都 drawOpaque 一遍；
 *  R3 真实路径续：卸载后重新挂同一 provider 并 update() → ready / 影像 key 集合与
 *     卸载前相同（签名逐字相等），抑制集合仍被重新算出（签名已重置）；
 *  R4 从未挂地形：update() 多次后集合恒空、签名恒为空串，tilePrimitives = 全部影像
 *     瓦片 + 极地填充（回归守卫）；
 *  P1~P4 四个调用点逐一覆盖（直接置私有字段构造「残留」）：卸载 / update() 无地形
 *     分支（含地形图元已空的后续帧——必须在早退之前清）/ update() 无管线分支 / destroy()。
 *
 * 真实路径怎么搭（R1~R3）：真 `TerrainLayer` + 脚本化 geographic provider（每个 z1 块
 * 给一块 5×5 平面网格），相机在 (112°E, 31°N) 上空约 319 km 正俯视；`maximumLevel = 1`
 * 让选择恒停在 z1（8 块 90°×90°），不受 SSE 影响。影像层用桩对象（选定瓦片与纹理由
 * 用例给定、逐帧稳定），经 `globe.layers` 的私有数组挂进去——被测对象是地形 / 抑制集合
 * 的生命周期，影像四叉树不在其列。`Globe.update()` 之后的链路全是真代码：选瓦片 →
 * 发请求 → 渲染集 → `_syncTerrainPrimitives` → 就绪集 → 抑制集合。
 *
 * 场景（独立脚本复算，S 用例再自检一遍）：
 *  - 相机天底点所在的 z1 地理块 = 1/3/1（经度 90°~180°、纬度 0°~90°）；
 *  - IMG_COVERED = 12/3322/1676（经度 111.97~112.06、纬度 30.98~31.05）整块落在 1/3/1
 *    内 → 8×8 采样点全部命中 → 被抑制；
 *  - IMG_FREE = 12/1251/2419（约 70°W / 31°S）落在 1/1/0 内；相机在地球另一头，该块
 *    中心朝向点积 ≈ −0.92，远低于地平线裁剪阈值（本机位约 −0.17）→ 永不进渲染集 →
 *    不被抑制。
 *
 * 无 GPU 配方沿用 globeImageryLift.spec.ts（Proxy 假设备 + 真 Primitive）；私有成员访问
 * 先例 globePickSet.spec.ts / globeImageryLift.spec.ts。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Globe } from '../../src/scene/Globe';
import { Camera } from '../../src/scene/Camera';
import { TileKey } from '../../src/imagery/TileKey';
import { TileTextureCache } from '../../src/imagery/TileTextureCache';
import { ecefFromLonLatHeight, geographicTileBounds } from '../../src/terrain/TerrainProvider';
import type { Primitive } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import type { TerrainMeshData, TerrainProvider } from '../../src/terrain/TerrainProvider';

// node 无 WebGPU 全局：Primitive 构造只读 usage 位标志常量，补桩即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

const EARTH = 6378137.0;
const DEG = 180 / Math.PI;

/** 相机天底点（湖北一带）与机位：归一化高度 0.05 ≈ 319 km。 */
const CAM = { lon: 112, lat: 31, height: 0.05 * EARTH };

/** 被 1/3/1 完整盖住的影像瓦片 → 挂地形后被抑制。 */
const IMG_COVERED = new TileKey(12, 3322, 1676);
/** 地球另一头的影像瓦片（1/1/0 内）→ 不被抑制。 */
const IMG_FREE = new TileKey(12, 1251, 2419);

/** 极地填充：根层级 2 → 每极 4 段。 */
const FILL_LABELS = [
  'fill-north-0', 'fill-north-1', 'fill-north-2', 'fill-north-3',
  'fill-south-0', 'fill-south-1', 'fill-south-2', 'fill-south-3',
];

/** 管线桩：图元创建末尾要 buildOpaqueBindGroup（取 layout）。 */
const PIPELINE = { getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline;

/**
 * Proxy device：任意方法返回可 destroy 的空对象；纹理带上宽高（readyTerrainSkipKeys
 * 读 width）与 createView。
 */
function stubContext(): Context {
  const device = new Proxy({}, {
    get: (_target, prop) => {
      if (typeof prop === 'symbol') return undefined;
      if (prop === 'queue') {
        return {
          writeBuffer: () => undefined,
          copyExternalImageToTexture: () => undefined,
          writeTexture: () => undefined,
        };
      }
      if (prop === 'createTexture') {
        return (desc: GPUTextureDescriptor) => {
          const size = desc.size as GPUExtent3DDict;
          return {
            label: desc.label,
            width: size.width,
            height: size.height,
            mipLevelCount: 1,
            createView: () => ({}),
            destroy: () => undefined,
          };
        };
      }
      return () => ({ label: String(prop), destroy: () => undefined });
    },
  }) as unknown as GPUDevice;
  return {
    device,
    drawingBufferHeight: 1080,
    writeBuffer: () => undefined,
    createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
}

// ── 影像层桩 ─────────────────────────────────────────────────────────────────

/** Globe.update 链路读的影像层成员（_syncTilePrimitives / _syncPolarFills / _syncTerrainPrimitives）。 */
interface ImageryStub {
  show: boolean;
  provider: { maximumLevel: number };
  textureCache: TileTextureCache;
  update(): void;
  destroy(): void;
  selectedTiles: readonly TileKey[];
  resolveTexture(tile: TileKey): { texture: GPUTexture; ancestorLevels: number } | null;
}

/**
 * 选定瓦片与纹理由用例给定、逐帧稳定（同一 key 永远返回同一张纹理——否则 Globe 每帧
 * 都会判定「绑定纹理变了」而重建图元）。纹理宽 256：`readyTerrainSkipKeys` 只把
 * width > 1 且非 fallback 的纹理算作真实 draping（就绪）。
 */
function makeImageryStub(selected: readonly TileKey[]): ImageryStub {
  const textures = new Map<string, GPUTexture>();
  const textureOf = (key: string): GPUTexture => {
    let texture = textures.get(key);
    if (texture === undefined) {
      texture = {
        width: 256, height: 256, createView: () => ({}), destroy: () => undefined,
      } as unknown as GPUTexture;
      textures.set(key, texture);
    }
    return texture;
  };
  return {
    show: true,
    provider: { maximumLevel: 18 },
    textureCache: new TileTextureCache({ capacity: 64 }),
    update() { /* 桩：选择集由用例给定，无流送 */ },
    destroy() { /* 桩：无 GPU 资源 */ },
    selectedTiles: selected,
    resolveTexture: (tile) => ({ texture: textureOf(tile.key), ancestorLevels: 0 }),
  };
}

/** 挂成集合里唯一的可见层：`globe.layers.renderLayer` 即返回它（单可见层原样返回）。 */
function attachImagery(globe: Globe, layer: ImageryStub): void {
  (globe.layers as unknown as { _layers: unknown[] })._layers.push(layer);
}

// ── 地形 provider ─────────────────────────────────────────────────────────────

/** 脚本化 geographic provider：每个 z1 块都给一块 5×5 平面网格；其余层级无数据。 */
class FlatTerrainProvider implements TerrainProvider {
  readonly ready = true;
  /** 最大层级钉在 1：选择恒停在 z1（8 块 90°×90°），与 SSE 无关。 */
  readonly maximumLevel = 1;
  readonly tilingScheme = 'geographic' as const;
  /** 请求过的瓦片 key（断言「真发出了请求」）。 */
  readonly requested: string[] = [];

  async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
    this.requested.push(`${z}/${x}/${y}`);
    return flatMesh(z, x, y);
  }

  getTileDataAvailable(z: number): boolean {
    return z === 1;
  }

  destroy(): void { /* 桩：无在途资源 */ }
}

/**
 * n×n 规则网格（无裙边），顶点均匀覆盖瓦片、高度 0，位置按引擎约定（归一化 ECEF）。
 * 25 个顶点 ≥ MIN_SPLIT_MESH_VERTICES(8)：z1 块跨多条 mercator 行界，
 * `terrainDrapingSegments` 对它返回空表（防御回退），走单块路径。
 */
function flatMesh(z: number, x: number, y: number, n = 5): TerrainMeshData {
  const b = geographicTileBounds(z, x, y);
  const positions = new Float32Array(n * n * 3);
  const tmp: [number, number, number] = [0, 0, 0];
  for (let iy = 0; iy < n; iy++) {
    for (let ix = 0; ix < n; ix++) {
      const lon = b.west + (ix / (n - 1)) * (b.east - b.west);
      const lat = b.south + (iy / (n - 1)) * (b.north - b.south);
      ecefFromLonLatHeight(lon, lat, 0, tmp);
      const i = (iy * n + ix) * 3;
      positions[i] = tmp[0];
      positions[i + 1] = tmp[1];
      positions[i + 2] = tmp[2];
    }
  }
  const indices = new Uint32Array((n - 1) * (n - 1) * 6);
  let o = 0;
  for (let iy = 0; iy < n - 1; iy++) {
    for (let ix = 0; ix < n - 1; ix++) {
      const r0 = iy * n;
      const r1 = (iy + 1) * n;
      indices[o++] = r0 + ix;
      indices[o++] = r1 + ix;
      indices[o++] = r0 + ix + 1;
      indices[o++] = r0 + ix + 1;
      indices[o++] = r1 + ix;
      indices[o++] = r1 + ix + 1;
    }
  }
  return { positions, indices, minHeight: 0, maxHeight: 0, center: [0, 0, 0] };
}

// ── Globe 私有面与观测工具 ───────────────────────────────────────────────────

interface Entry {
  primitive: Primitive;
  texture: unknown;
}

/** 本 spec 触达的 Globe 私有面（仅测试用，仓库先例：globePickSet.spec.ts）。 */
interface GlobeInternals {
  _tilePrimitives: Map<string, Entry>;
  _terrainPrimitives: Map<string, Entry>;
  _polarFills: { north: Entry[] | null; south: Entry[] | null };
  _imagerySkipKeys: Set<string>;
  _imagerySkipSig: string;
}

const internals = (globe: Globe): GlobeInternals => globe as unknown as GlobeInternals;

/** 不需要真图元的场合用的替身（要有 setTexture / destroy：退役与延迟销毁会调）。 */
function mockPrimitive(): Primitive {
  return {
    drawOpaque() { /* 无 GPU：不绘制 */ },
    setTexture() { /* 无 GPU：不绑定纹理 */ },
    destroy() { /* 无 GPU：无资源 */ },
  } as unknown as Primitive;
}

/** 每块图元一个稳定标签（按它在 Globe 私有 Map 里的 key），用于比对集合与绘制序列。 */
function labelMap(globe: Globe): Map<Primitive, string> {
  const g = internals(globe);
  const labels = new Map<Primitive, string>();
  for (const [key, entry] of g._terrainPrimitives) labels.set(entry.primitive, `terrain:${key}`);
  for (const [key, entry] of g._tilePrimitives) labels.set(entry.primitive, `imagery:${key}`);
  for (const which of ['north', 'south'] as const) {
    (g._polarFills[which] ?? []).forEach((entry, i) => labels.set(entry.primitive, `fill-${which}-${i}`));
  }
  return labels;
}

/** tilePrimitives 的标签视图（顺序即 getter 顺序）。 */
function labelsOf(globe: Globe): string[] {
  const labels = labelMap(globe);
  return globe.tilePrimitives.map((primitive) => {
    const label = labels.get(primitive);
    if (label === undefined) throw new Error('tilePrimitives 里出现了私有 Map 之外的图元');
    return label;
  });
}

/**
 * 给每块图元的 drawOpaque 套一层记录（仍调用原方法 → 真 Primitive 会走 stub pass）。
 * 返回 drawTiles 的实际绘制序列、pass 上 drawIndexed 的计数与可传入的 pass 桩。
 */
function recordDraws(globe: Globe): { drawn: string[]; drawIndexedCalls: () => number; pass: GPURenderPassEncoder } {
  let indexed = 0;
  const pass = new Proxy({}, {
    get: (_target, prop) => {
      if (typeof prop === 'symbol') return undefined;
      if (prop === 'drawIndexed') return () => { indexed++; };
      return () => undefined;
    },
  }) as unknown as GPURenderPassEncoder;
  const drawn: string[] = [];
  for (const [primitive, label] of labelMap(globe)) {
    const original = primitive.drawOpaque.bind(primitive);
    vi.spyOn(primitive, 'drawOpaque').mockImplementation((p, group) => {
      drawn.push(label);
      original(p, group);
    });
  }
  return { drawn, drawIndexedCalls: () => indexed, pass };
}

/** 构造「残留」：直接把抑制集合与签名置成非空（= 修复前地形卸载后没人清的状态）。 */
function injectResidue(g: GlobeInternals): void {
  g._imagerySkipKeys.add(IMG_COVERED.key);
  g._imagerySkipSig = 'residue-sig';
}

function expectSuppressionCleared(g: GlobeInternals): void {
  expect(g._imagerySkipKeys.size).toBe(0);
  expect(g._imagerySkipSig).toBe('');
}

// ── 搭台 ─────────────────────────────────────────────────────────────────────

function makeCamera(): Camera {
  const camera = new Camera();
  // 只给 destination → 相机正对地心（nadir）；height 为米。
  camera.setView({ destination: { lon: CAM.lon, lat: CAM.lat, height: CAM.height } });
  return camera;
}

interface Rig {
  globe: Globe;
  g: GlobeInternals;
  camera: Camera;
  provider: FlatTerrainProvider;
}

/** 带影像层桩、已设管线的 Globe；`withTerrain` 决定是否挂地形。 */
function makeRig(withTerrain: boolean): Rig {
  const globe = new Globe(stubContext());
  globe.setOpaquePipeline(PIPELINE);
  attachImagery(globe, makeImageryStub([IMG_COVERED, IMG_FREE]));
  const provider = new FlatTerrainProvider();
  if (withTerrain) globe.setTerrainProvider(provider);
  return { globe, g: internals(globe), camera: makeCamera(), provider };
}

/** 反复 update() 直到谓词成立（网格异步落地，要跨微任务；先例 stitching.spec 的 vi.waitFor）。 */
async function pumpUntil(rig: Rig, done: () => boolean): Promise<void> {
  await vi.waitFor(
    () => {
      rig.globe.update(rig.camera);
      expect(done()).toBe(true);
    },
    { timeout: 5_000, interval: 10 },
  );
}

describe('Globe 影像抑制集合：场景自检', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('S：IMG_COVERED 整块落在 z1 地理块 1/3/1 内、IMG_FREE 落在 1/1/0 内；天底点在 1/3/1 内', () => {
    // z1 地理网格：4 列 × 2 行，经度 / 纬度线性（south-up）。
    const blockOf = (lonDeg: number, latDeg: number): string => {
      const tx = Math.min(3, Math.max(0, Math.floor(((lonDeg + 180) / 360) * 4)));
      const ty = Math.min(1, Math.max(0, Math.floor(((latDeg + 90) / 180) * 2)));
      return `1/${tx}/${ty}`;
    };
    expect([geographicTileBounds(1, 3, 1), geographicTileBounds(1, 1, 0)].map(
      (b) => [b.west, b.east, b.south, b.north],
    )).toEqual([[90, 180, 0, 90], [-90, 0, -90, 0]]);

    expect(IMG_COVERED.key).toBe('12/3322/1676');
    expect(IMG_FREE.key).toBe('12/1251/2419');
    for (const [tile, block] of [[IMG_COVERED, '1/3/1'], [IMG_FREE, '1/1/0']] as const) {
      const r = tile.rectangle();
      const points: Array<[number, number]> = [
        [r.west, r.south], [r.east, r.south], [r.west, r.north], [r.east, r.north],
      ];
      // computeImagerySkipKeys 的 8×8 采样点
      for (let sy = 0; sy < 8; sy++) {
        for (let sx = 0; sx < 8; sx++) {
          points.push([
            r.west + ((sx + 0.5) / 8) * (r.east - r.west),
            r.south + ((sy + 0.5) / 8) * (r.north - r.south),
          ]);
        }
      }
      for (const [lon, lat] of points) {
        expect(blockOf(lon * DEG, lat * DEG), `${tile.key} 的采样点 (${lon * DEG}, ${lat * DEG})`).toBe(block);
      }
    }
    expect(blockOf(CAM.lon, CAM.lat)).toBe('1/3/1');
  });
});

describe('Globe 影像抑制集合：真实路径（真 TerrainLayer + Globe.update 链路）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('R1 挂地形 → update() → 抑制集合非空；tilePrimitives 不含被抑制的影像瓦片，且与 drawTiles 的绘制序列逐项同序', async () => {
    const rig = makeRig(true);
    const { globe, g } = rig;

    // 第 1 帧：只选瓦片 + 发请求；网格异步落地，地形图元与抑制集合都还是空。
    globe.update(rig.camera);
    expect(rig.provider.requested.length).toBeGreaterThan(0);
    expect(g._terrainPrimitives.size).toBe(0);
    expect(g._imagerySkipKeys.size).toBe(0);

    await pumpUntil(rig, () => g._terrainPrimitives.size > 0);

    // 中间量：天底点所在块进了渲染集，抑制集合 = 恰好被它完整盖住的那块影像瓦片。
    expect(g._terrainPrimitives.has('1/3/1')).toBe(true);
    expect(g._imagerySkipSig).not.toBe('');
    expect([...g._imagerySkipKeys].sort()).toEqual([IMG_COVERED.key]);

    // (a) 拾取清单 = 地形 + 未被抑制的影像 + 极地填充；被抑制的那块不在里面。
    const pick = labelsOf(globe);
    const terrainCount = pick.filter((l) => l.startsWith('terrain:')).length;
    expect(terrainCount).toBeGreaterThan(0);
    expect(pick.slice(0, terrainCount)).toContain('terrain:1/3/1');
    expect(pick.slice(terrainCount)).toEqual([`imagery:${IMG_FREE.key}`, ...FILL_LABELS]);
    expect(pick).not.toContain(`imagery:${IMG_COVERED.key}`);

    // 与 drawTiles 同源：逐项、同序；真 Primitive 每块恰好发出一次 drawIndexed。
    const rec = recordDraws(globe);
    globe.drawTiles(rec.pass, {} as GPUBindGroup);
    expect(rec.drawn).toEqual(pick);
    expect(rec.drawIndexedCalls()).toBe(pick.length);
    globe.destroy();
  });

  it('R2 setTerrainProvider(null) → 集合与签名清空、地形图元清空；tilePrimitives 含全部影像瓦片，drawTiles 把每块都画一遍', async () => {
    const rig = makeRig(true);
    const { globe, g } = rig;
    await pumpUntil(rig, () => g._imagerySkipKeys.size > 0);
    const imageryPrimitives = new Map(
      [...g._tilePrimitives].map(([key, entry]) => [key, entry.primitive] as [string, Primitive]),
    );
    expect([...imageryPrimitives.keys()].sort()).toEqual([IMG_FREE.key, IMG_COVERED.key].sort());

    globe.setTerrainProvider(null);

    expectSuppressionCleared(g);
    expect(g._terrainPrimitives.size).toBe(0);
    expect(globe.terrainLayer).toBeNull();
    // 卸载地形不动影像瓦片：图元对象原样保留（只改了 modelMatrix）。
    for (const [key, primitive] of imageryPrimitives) {
      expect(g._tilePrimitives.get(key)?.primitive, key).toBe(primitive);
    }
    // (b) 拾取清单：全部影像瓦片 + 极地填充，没有地形。
    const pick = labelsOf(globe);
    // 影像瓦片按 tile key 升序（P2-21：绘制顺序不随上传时序变化），其后是极地填充。
    // 期望值写死：不用实现自己的比较器算期望（那样只是自证）。
    expect(pick).toEqual(['imagery:12/1251/2419', 'imagery:12/3322/1676', ...FILL_LABELS]);

    const rec = recordDraws(globe);
    globe.drawTiles(rec.pass, {} as GPUBindGroup);
    expect(rec.drawn).toEqual(pick);
    expect(rec.drawn.filter((l) => l.startsWith('imagery:')).sort())
      .toEqual([`imagery:${IMG_COVERED.key}`, `imagery:${IMG_FREE.key}`].sort());
    expect(rec.drawIndexedCalls()).toBe(pick.length);

    // 再跑无地形的 update()：仍然全画、集合仍空（无地形分支每帧调 _clearTerrainPrimitives）。
    globe.update(rig.camera);
    expectSuppressionCleared(g);
    expect(labelsOf(globe)).toEqual(pick);
    globe.destroy();
  });

  it('R3 卸载后重新挂同一 provider 并 update() → 签名与卸载前逐字相同，抑制集合仍被重新算出', async () => {
    const rig = makeRig(true);
    const { globe, g } = rig;
    await pumpUntil(rig, () => g._imagerySkipKeys.size > 0);
    const sigBefore = g._imagerySkipSig;
    const skipBefore = [...g._imagerySkipKeys].sort();

    globe.setTerrainProvider(null);
    expect(g._imagerySkipSig).toBe('');

    // 重新挂：新 TerrainLayer 重新请求、网格重新落地（_terrainPrimitives 从空重建）。
    const requestsBefore = rig.provider.requested.length;
    globe.setTerrainProvider(rig.provider);
    expect(g._terrainPrimitives.size).toBe(0);
    await pumpUntil(rig, () => g._terrainPrimitives.size > 0);
    expect(rig.provider.requested.length).toBeGreaterThan(requestsBefore);

    // (c)「ready / 影像 key 集合与卸载前相同」：签名逐字相等。签名没重置的话
    // `sig !== this._imagerySkipSig` 不成立 → 不重算 → 集合停在空（回到闪烁）。
    expect(g._imagerySkipSig).toBe(sigBefore);
    expect(g._imagerySkipKeys.size).toBeGreaterThan(0);
    expect([...g._imagerySkipKeys].sort()).toEqual(skipBefore);
    expect(labelsOf(globe)).not.toContain(`imagery:${IMG_COVERED.key}`);
    globe.destroy();
  });

  it('R4 从未挂地形：update() 多次后集合恒空、签名恒为空串，tilePrimitives = 全部影像瓦片 + 极地填充', () => {
    const rig = makeRig(false);
    const { globe, g } = rig;
    for (let frame = 0; frame < 5; frame++) {
      globe.update(rig.camera);
      expect(g._terrainPrimitives.size).toBe(0);
      expectSuppressionCleared(g);
    }
    const pick = labelsOf(globe);
    // 影像瓦片按 tile key 升序（P2-21：绘制顺序不随上传时序变化），其后是极地填充。
    // 期望值写死：不用实现自己的比较器算期望（那样只是自证）。
    expect(pick).toEqual(['imagery:12/1251/2419', 'imagery:12/3322/1676', ...FILL_LABELS]);
    const rec = recordDraws(globe);
    globe.drawTiles(rec.pass, {} as GPUBindGroup);
    expect(rec.drawn).toEqual(pick);
    globe.destroy();
  });
});

describe('Globe 影像抑制集合：四个清空调用点逐一覆盖（直接置私有字段构造残留）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('P1 调用点 setTerrainProvider(null)：从未挂过地形也清（不依赖调用方记得清），拾取清单随即包含全部影像瓦片', () => {
    const rig = makeRig(false);
    rig.globe.update(rig.camera);
    injectResidue(rig.g);
    // 残留生效中：拾取清单里确实少了那块瓦片（证明下面的断言不是空转）。
    expect(labelsOf(rig.globe)).not.toContain(`imagery:${IMG_COVERED.key}`);

    rig.globe.setTerrainProvider(null);

    expectSuppressionCleared(rig.g);
    expect(labelsOf(rig.globe)).toContain(`imagery:${IMG_COVERED.key}`);
    rig.globe.destroy();
  });

  it('P2 调用点 update() 无地形分支：有地形图元时连同图元一起清；图元已空（走 size === 0 早退）时残留仍被清', () => {
    const rig = makeRig(false);
    rig.globe.update(rig.camera);

    // 模拟「地形层已不在、图元和集合还没清」。
    rig.g._terrainPrimitives.set('1/3/1', { primitive: mockPrimitive(), texture: {} });
    injectResidue(rig.g);
    rig.globe.update(rig.camera);
    expect(rig.g._terrainPrimitives.size).toBe(0);
    expectSuppressionCleared(rig.g);
    expect(labelsOf(rig.globe)).toContain(`imagery:${IMG_COVERED.key}`);

    // 下一帧：地形图元已经是 0，_clearTerrainPrimitives 会走 size === 0 的早退——
    // 重置必须发生在早退之前，否则这里清不掉。
    injectResidue(rig.g);
    rig.globe.update(rig.camera);
    expect(rig.g._terrainPrimitives.size).toBe(0);
    expectSuppressionCleared(rig.g);
    rig.globe.destroy();
  });

  it('P3 调用点 update() 无管线分支（opaquePipeline 未设）：残留被清', () => {
    const globe = new Globe(stubContext()); // 不设 pipeline
    const g = internals(globe);
    injectResidue(g);

    globe.update(makeCamera());

    expectSuppressionCleared(g);
    globe.destroy();
  });

  it('P4 调用点 destroy()：残留被清', () => {
    const rig = makeRig(false);
    injectResidue(rig.g);

    rig.globe.destroy();

    expectSuppressionCleared(rig.g);
  });
});

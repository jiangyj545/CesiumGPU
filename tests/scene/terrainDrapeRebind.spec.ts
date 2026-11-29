import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  Globe,
  drapeSlotsMatch,
  readyTerrainSkipKeys,
  staleDrapeTextureLive,
  staleTextureLive,
  terrainRebuildPlan,
} from '../../src/scene/Globe';
import { Camera } from '../../src/scene/Camera';
import { ImageryLayer } from '../../src/imagery/ImageryLayer';
import { TileKey } from '../../src/imagery/TileKey';
import { TileTextureCache } from '../../src/imagery/TileTextureCache';
import { ecefFromLonLatHeight, webmercatorTileBounds } from '../../src/terrain/TerrainProvider';
import type { Primitive, TerrainPipelines } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import type { ImageryProvider } from '../../src/imagery/ImageryProvider';
import type { TerrainMeshData, TerrainProvider } from '../../src/terrain/TerrainProvider';

/**
 * 地形多纹理披覆的同步策略（2026-11-28，设计文档 §5.4）：
 *  - 子瓦片纹理先后到达只触发 rebind（换槽位 / 参数 UBO / 组 2），**不重建图元**；
 *  - keep-stale 保活判据改为「全部槽位纹理仍存活」；
 *  - readyTerrainSkipKeys 改为「任一槽位为真纹理即 ready」；
 *  - TileTextureCache 加 generation，相机 / 渲染集 / 缓存都没变时整帧跳过逐槽解析。
 *
 * 两部分：纯策略函数（与 noVoidWindow.spec / terrainRebuildPlan.spec 同一套「导出纯函数
 * + 单测钉行为」闸门模式）；真实路径（真 TerrainLayer + 真 ImageryLayer + 脚本化
 * webmercator provider + Proxy 假 device，搭法参照 globeImagerySkipReset.spec.ts）。
 * 影像层的 `update` 被桩掉（只测 Globe 侧的解析 / 绑定 / 请求清单；请求发射直接调
 * 私有 `_launchRequests`），`resolveTexture` / `screenSpaceErrorLevel` / `ensureTiles`
 * 全是真代码。
 */

// node 无 WebGPU 全局：Primitive / Globe 构造只读 usage 位标志常量，补桩即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

// ── 纯策略函数 ─────────────────────────────────────────────────────────────

describe('terrainRebuildPlan：多纹理条目的 rebind 结果', () => {
  it('单纹理路径（不传 drapeSigMatches）真值表不变：无条目=create；纹理或几何键任一变化=rebuild', () => {
    expect(terrainRebuildPlan(false, false, false)).toBe('create');
    expect(terrainRebuildPlan(true, false, true)).toBe('rebuild');
    expect(terrainRebuildPlan(true, true, false)).toBe('rebuild');
    expect(terrainRebuildPlan(true, true, true)).toBe('keep');
  });

  it('多纹理路径：几何变 → rebuild（先建后换画契约不变）；几何不变、槽位签名或槽 0 变 → rebind；全同 → keep', () => {
    expect(terrainRebuildPlan(false, false, false, false)).toBe('create');
    expect(terrainRebuildPlan(false, true, true, true)).toBe('create');
    // 几何键变了：即便槽位全同也要重建图元
    expect(terrainRebuildPlan(true, true, false, true)).toBe('rebuild');
    expect(terrainRebuildPlan(true, false, false, false)).toBe('rebuild');
    // 几何不变：槽位签名变了 / 槽 0 纹理变了 / 两者都变 → 只换槽位
    expect(terrainRebuildPlan(true, true, true, false)).toBe('rebind');
    expect(terrainRebuildPlan(true, false, true, false)).toBe('rebind');
    expect(terrainRebuildPlan(true, false, true, true)).toBe('rebind');
    // 全同 → 零动作
    expect(terrainRebuildPlan(true, true, true, true)).toBe('keep');
    // 决策值集合闭合：keep / create / rebind / rebuild
    expect(new Set([
      terrainRebuildPlan(true, true, true, true),
      terrainRebuildPlan(true, true, true, false),
      terrainRebuildPlan(true, true, false, true),
      terrainRebuildPlan(false, false, false, false),
    ])).toEqual(new Set(['keep', 'rebind', 'rebuild', 'create']));
  });
});

describe('staleDrapeTextureLive：全部槽位纹理仍存活才算活', () => {
  const tex = (width: number): GPUTexture => ({ width, createView: () => ({}), destroy: () => undefined }) as unknown as GPUTexture;

  it('全兜底槽（无 key）恒活；有 key 而缓存不可达 → 假（fail-closed）；任一槽被逐出 / 替换 → 假', () => {
    const cache = new TileTextureCache({ capacity: 4 });
    const a = tex(256);
    const b = tex(256);
    cache.put('13/0/1', a);
    cache.put('14/9/9', b);
    expect(staleDrapeTextureLive([{ texture: tex(1) }, { texture: tex(1) }], null)).toBe(true);
    const slots = [
      { key: '13/0/1', texture: a },
      { key: '14/9/9', texture: b },
      { texture: tex(1) },
    ];
    expect(staleDrapeTextureLive(slots, cache)).toBe(true);
    expect(staleDrapeTextureLive(slots, null)).toBe(false);
    // 第二个槽的纹理被逐出（delete = 缓存槽没了）
    cache.delete('14/9/9');
    expect(staleDrapeTextureLive(slots, cache)).toBe(false);
    // 与单纹理裁决同口径
    expect(staleTextureLive('13/0/1', a, cache)).toBe(true);
    expect(staleTextureLive('14/9/9', b, cache)).toBe(false);
    // 同 key 替换（put 重传）→ 旧纹理死
    cache.put('13/0/1', tex(256));
    expect(staleDrapeTextureLive(slots, cache)).toBe(false);
  });
});

describe('drapeSlotsMatch：逐槽纹理对象身份比较（不看 key）', () => {
  const tex = (label: string): GPUTexture => ({ label, width: 256, destroy: () => undefined }) as unknown as GPUTexture;

  it('同 key 同祖先层数但纹理对象被 put 替换 → 不匹配（必须 rebind）；完全相同 → 匹配；长度不同 → 不匹配', () => {
    const a = tex('a');
    const b = tex('b');
    const fallback = tex('fallback');
    const prior = [
      { key: '7/1/1', ancestorLevels: 0, texture: a },
      { key: '7/1/1', ancestorLevels: 2, texture: b },
      { ancestorLevels: 0, texture: fallback },
    ];
    // 完全相同（兜底槽是同一个 Globe 自有对象）
    expect(drapeSlotsMatch(prior, [
      { key: '7/1/1', ancestorLevels: 0, texture: a },
      { key: '7/1/1', ancestorLevels: 2, texture: b },
      { ancestorLevels: 0, texture: fallback },
    ])).toBe(true);
    // 槽 1 的纹理被同 key 重传替换：key / 祖先层数全同，只有对象变了 → 不匹配
    expect(drapeSlotsMatch(prior, [
      { key: '7/1/1', ancestorLevels: 0, texture: a },
      { key: '7/1/1', ancestorLevels: 2, texture: tex('b-v2') },
      { ancestorLevels: 0, texture: fallback },
    ])).toBe(false);
    // 槽 0 变了同样不匹配
    expect(drapeSlotsMatch(prior, [
      { key: '7/1/1', ancestorLevels: 0, texture: tex('a-v2') },
      { key: '7/1/1', ancestorLevels: 2, texture: b },
      { ancestorLevels: 0, texture: fallback },
    ])).toBe(false);
    // 长度不同（层级变了）/ 没有旧记录 → 不匹配
    expect(drapeSlotsMatch(prior, prior.slice(0, 2))).toBe(false);
    expect(drapeSlotsMatch(undefined, prior)).toBe(false);
    expect(drapeSlotsMatch([], [])).toBe(true);
  });
});

describe('readyTerrainSkipKeys：任一槽位为真纹理即 ready', () => {
  const tex = (width: number): GPUTexture => ({ width } as unknown as GPUTexture);

  it('多纹理条目：槽 0 兜底但别的槽到了 → ready；全部兜底 → 不 ready；单纹理语义不变', () => {
    const fallback = tex(1);
    const real = tex(256);
    const entries = new Map<string, { texture: GPUTexture; drape: { slots: Array<{ texture: GPUTexture }> } }>();
    entries.set('5/25/12', { texture: fallback, drape: { slots: [{ texture: fallback }, { texture: fallback }, { texture: real }] } });
    entries.set('5/26/12', { texture: fallback, drape: { slots: [{ texture: fallback }, { texture: fallback }] } });
    entries.set('5/27/12', { texture: real, drape: { slots: [{ texture: real }] } });
    const ready = readyTerrainSkipKeys(entries, fallback);
    expect([...ready].sort()).toEqual(['5/25/12', '5/27/12']);
    // 单纹理条目（无 drape）照旧看 texture
    const single = new Map<string, { texture: GPUTexture }>();
    single.set('5/25/12', { texture: tex(256) });
    single.set('5/26/12', { texture: fallback });
    single.set('5/27/12', { texture: tex(1) });
    expect([...readyTerrainSkipKeys(single, fallback)]).toEqual(['5/25/12']);
  });
});

describe('TileTextureCache.generation：驻留集每变一次 +1', () => {
  const tex = (): GPUTexture => ({ destroy: () => undefined }) as unknown as GPUTexture;

  it('put / evict / delete / clear 都 +1；get / has / pin / unpin / protectRenderSet 不动', () => {
    const cache = new TileTextureCache({ capacity: 2 });
    const g0 = cache.generation;
    cache.put('13/1/1', tex());
    const g1 = cache.generation;
    expect(g1).toBe(g0 + 1);
    cache.get('13/1/1');
    cache.has('13/1/1');
    cache.pin('13/1/1');
    cache.unpin('13/1/1');
    cache.protectRenderSet([]);
    expect(cache.generation).toBe(g1);
    cache.put('13/2/2', tex());
    cache.put('13/3/3', tex()); // 容量 2、无保护 → 逐出最旧 13/1/1
    expect(cache.has('13/1/1')).toBe(false);
    // 两次 put（+1 +1）加一次逐出（+1）= +3
    expect(cache.generation).toBe(g1 + 3);
    const g2 = cache.generation;
    expect(cache.delete('13/2/2')).toBe(true);
    expect(cache.generation).toBe(g2 + 1);
    expect(cache.delete('nope')).toBe(false);
    expect(cache.generation).toBe(g2 + 1);
    cache.clear();
    expect(cache.generation).toBe(g2 + 2);
  });

  it('put 对已存在的 key 是替换：旧纹理排队延迟销毁（DEFERRED_DESTROY_FRAMES 帧），期间仍在缓存外被引用就会出事', () => {
    const cache = new TileTextureCache({ capacity: 4 });
    const oldTex = { destroy: vi.fn() } as unknown as GPUTexture;
    const newTex = tex();
    cache.put('13/1/1', oldTex);
    const g0 = cache.generation;
    cache.put('13/1/1', newTex); // 同 key 重传 = 替换
    expect(cache.get('13/1/1')).toBe(newTex);
    expect(cache.generation).toBe(g0 + 1);
    expect(oldTex.destroy).not.toHaveBeenCalled(); // 不立即销毁
    cache.onFrameEnd();
    expect(oldTex.destroy).not.toHaveBeenCalled(); // 第 1 帧：在途 submit 可能还引用
    cache.onFrameEnd();
    expect(oldTex.destroy).toHaveBeenCalledTimes(1); // 第 2 帧：宽限期满
  });
});

// ── 真实路径搭台 ───────────────────────────────────────────────────────────

/** 相机天底点与机位：湖北一带上空约 300 km（height 为米），正对地心。 */
const CAM = { lon: 112, lat: 31, height: 300_000 };
const VIEWPORT_HEIGHT = 805;

/** 与 mercatorDrapingRef 同式的 mercator v（0 = 北极，1 = 南极）。 */
function mercV(latDeg: number): number {
  return (1 - Math.log(Math.tan(Math.PI / 4 + (latDeg * Math.PI / 180) / 2)) / Math.PI) / 2;
}

/**
 * 地形最大层级 z7（300 km 机位下地形 SSE ≈ 10 仍 > 1，天底一带细分到顶）：z7 瓦片
 * 在 31°N 约 270 km 宽，60° 视场的地表幅宽约 350 km → 渲染集里有好几块 z7 瓦片
 * （单块 z5 覆盖整个视场，测不了多条目共享 pin）。
 */
const TERRAIN_Z = 7;
/** 天底点所在的 z7 webmercator 地形块 = 影像 key（1:1 对齐）。 */
const NADIR_X = Math.floor(((CAM.lon + 180) / 360) * 2 ** TERRAIN_Z);
const NADIR_Y = Math.floor(mercV(CAM.lat) * 2 ** TERRAIN_Z);
const NADIR = `${TERRAIN_Z}/${NADIR_X}/${NADIR_Y}`;
/** NADIR 的四个 z+1 子块（渐进请求的第一步目标）。 */
const CHILDREN = [0, 1].flatMap((dx) => [0, 1].map((dy) => `${TERRAIN_Z + 1}/${NADIR_X * 2 + dx}/${NADIR_Y * 2 + dy}`));
/** 树根（ROOT_LEVEL = 2）：全球共享的祖先，用来制造「多持有者」的 pin 键。 */
const ROOT = `2/${NADIR_X >> (TERRAIN_Z - 2)}/${NADIR_Y >> (TERRAIN_Z - 2)}`;

/** 管线桩：图元创建末尾要 buildOpaqueBindGroup（取 layout）。 */
const PIPELINE = { getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline;

/**
 * Proxy device：任意方法返回可销毁的空对象；纹理带宽高与 createView；计数
 * createBindGroup / createBuffer（rebind 只重建组 2、不新建 UBO / 图元缓冲）。
 */
function stubContext(): Context & { counts: { createBindGroup: number; createBuffer: number } } {
  const counts = { createBindGroup: 0, createBuffer: 0 };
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
      if (prop === 'createBuffer') {
        return (desc: GPUBufferDescriptor) => {
          counts.createBuffer++;
          return { label: desc.label, size: desc.size, destroy: () => undefined };
        };
      }
      if (prop === 'createBindGroup') {
        return (desc: GPUBindGroupDescriptor) => {
          counts.createBindGroup++;
          return { label: desc.label };
        };
      }
      return () => ({ label: String(prop), destroy: () => undefined });
    },
  }) as unknown as GPUDevice;
  return {
    device,
    drawingBufferHeight: VIEWPORT_HEIGHT,
    writeBuffer: () => undefined,
    createSampler: () => ({ label: 'stub-sampler' }),
    counts,
  } as unknown as Context & { counts: { createBindGroup: number; createBuffer: number } };
}

/** 影像纹理替身（宽 256：readyTerrainSkipKeys 只把 width > 1 算作真实 draping）；同 key 恒返回同一张。 */
const textureMap = new Map<string, GPUTexture>();
function textureOf(key: string): GPUTexture {
  let texture = textureMap.get(key);
  if (texture === undefined) {
    texture = { label: `tex-${key}`, width: 256, height: 256, createView: () => ({}), destroy: () => undefined } as unknown as GPUTexture;
    textureMap.set(key, texture);
  }
  return texture;
}

/** 每次都新建一张替身：模拟缓存对同一 key 重传（put 替换）后的新纹理对象。 */
function newTexture(label: string): GPUTexture {
  return { label: `tex-${label}`, width: 256, height: 256, createView: () => ({}), destroy: () => undefined } as unknown as GPUTexture;
}

/** 脚本化 webmercator 地形 provider：每块 ≤ z5 的瓦片给一块 5×5 平面网格；请求立即落地。 */
class FlatWebMercatorProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = TERRAIN_Z;
  readonly tilingScheme = 'webmercator' as const;
  readonly requested: string[] = [];

  async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
    this.requested.push(`${z}/${x}/${y}`);
    return flatMesh(z, x, y);
  }

  getTileDataAvailable(z: number): boolean {
    return z <= TERRAIN_Z;
  }

  destroy(): void { /* 桩：无在途资源 */ }
}

/** n×n 规则网格（无裙边），顶点均匀覆盖瓦片、高度 0，位置按引擎约定（归一化 ECEF）。 */
function flatMesh(z: number, x: number, y: number, n = 5): TerrainMeshData {
  const b = webmercatorTileBounds(z, x, y);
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

// ── Globe / ImageryLayer 私有面（仅测试用，仓库先例：globePickSet.spec.ts）────────

interface DrapeSlotFace { texture: GPUTexture; key?: string; ancestorLevels: number; originU: number; originV: number }
interface DrapeFace {
  level: number;
  terrainLevel: number;
  candidate: number;
  candidateFrames: number;
  grid: { level: number; nx: number; ny: number; baseX: number; baseY: number };
  slots: DrapeSlotFace[];
  sig: string;
  params: GPUBuffer;
  bindGroup: GPUBindGroup;
}
interface EntryFace {
  primitive: Primitive;
  texture: GPUTexture;
  geometryKey?: string;
  pinKey?: string;
  drape?: DrapeFace;
}
interface GlobeInternals {
  _terrainPrimitives: Map<string, EntryFace>;
  _destroyTilePrimitive(entry: EntryFace): void;
}
interface ImageryInternals {
  _launchRequests(): void;
  _drapeRequests: Map<string, { tile: TileKey; priority: number }>;
}

const internals = (globe: Globe): GlobeInternals => globe as unknown as GlobeInternals;
const layerInternals = (layer: ImageryLayer): ImageryInternals => layer as unknown as ImageryInternals;

/** 挂成集合里唯一的可见层：`globe.layers.renderLayer` 即返回它（单可见层原样返回）。 */
function attachImagery(globe: Globe, layer: ImageryLayer): void {
  (globe.layers as unknown as { _layers: unknown[] })._layers.push(layer);
}

function makeCamera(): Camera {
  const camera = new Camera();
  camera.setView({ destination: { lon: CAM.lon, lat: CAM.lat, height: CAM.height } });
  return camera;
}

interface Rig {
  globe: Globe;
  g: GlobeInternals;
  camera: Camera;
  layer: ImageryLayer;
  cache: TileTextureCache;
  requestTile: ReturnType<typeof vi.fn>;
  counts: { createBindGroup: number; createBuffer: number };
}

/** 真 TerrainLayer（脚本化 webmercator provider）+ 真 ImageryLayer（update 桩掉）+ 已接入地形管线的 Globe。 */
function makeRig(): Rig {
  const ctx = stubContext();
  const globe = new Globe(ctx);
  globe.setOpaquePipeline(PIPELINE);
  globe.setTerrainPipelines({
    lit: { label: 'terrain-lit' },
    unlit: { label: 'terrain-unlit' },
    drapeBindGroupLayout: { label: 'drape-bgl' },
  } as unknown as TerrainPipelines);

  const requestTile = vi.fn(() => new Promise<null>(() => undefined));
  const provider: ImageryProvider = {
    url: 'stub://{z}/{x}/{y}',
    maximumLevel: 18,
    tileSize: 256,
    subdomains: [],
    ready: true,
    resolveUrl: (key) => `stub://${key.level}/${key.x}/${key.y}`,
    requestTile,
  };
  // 并发上限抬高：请求桩永不落地，缺省 10 的在途上限会让第二次 _launchRequests
  // 直接 break，挡住「子块驻留后孙块成为新目标」的断言。
  const layer = new ImageryLayer({ provider, textureCacheCapacity: 64, maxConcurrentRequests: 10_000 });
  vi.spyOn(layer, 'update').mockImplementation(() => undefined); // 只测 Globe 侧；请求发射直接调 _launchRequests
  attachImagery(globe, layer);

  globe.setTerrainProvider(new FlatWebMercatorProvider());
  return { globe, g: internals(globe), camera: makeCamera(), layer, cache: layer.textureCache, requestTile, counts: ctx.counts };
}

/**
 * 等地形流送落定：在途请求为 0、渲染集成员版本连续 SETTLE_FRAMES 帧不变（缝合签名
 * 随之稳定），之后几何键不再变——rebind 与 rebuild 的区分才有确定的观察窗口。
 */
const SETTLE_FRAMES = 8;
async function settle(rig: Rig): Promise<void> {
  let previous = -1;
  let stable = 0;
  await vi.waitFor(
    () => {
      rig.globe.update(rig.camera);
      const terrain = rig.globe.terrainLayer;
      expect(terrain).not.toBeNull();
      const version = terrain?.renderSetVersion ?? -2;
      stable = version === previous ? stable + 1 : 0;
      previous = version;
      expect(terrain?.renderTiles.length ?? 0).toBeGreaterThan(0);
      expect(terrain?.stats.inFlightRequests ?? 1).toBe(0);
      expect(stable).toBeGreaterThanOrEqual(SETTLE_FRAMES);
    },
    { timeout: 5_000, interval: 10 },
  );
}

/**
 * 走到「NADIR 条目 16 个槽全落 z 级祖先 NADIR」的状态（R3 / R4 的前置）：落定期间阈值极大
 * （层级恒 = z），再改阈值 → 两帧滞回切到 z+2。断言与 R2 重叠的部分这里只留最少的几条。
 */
async function switchedToAncestors(): Promise<{ rig: Rig; entry: EntryFace }> {
  const rig = makeRig();
  rig.cache.put(ROOT, textureOf(ROOT));
  rig.cache.put(NADIR, textureOf(NADIR));
  rig.globe.terrainDrapingScreenSpaceError = 1e9;
  await settle(rig);
  const entry = rig.g._terrainPrimitives.get(NADIR);
  if (entry === undefined || entry.drape === undefined) throw new Error('天底块缺 drape 记录');
  rig.globe.terrainDrapingScreenSpaceError = 0.5;
  rig.globe.update(rig.camera);
  rig.globe.update(rig.camera);
  expect(rig.g._terrainPrimitives.get(NADIR)).toBe(entry);
  expect(entry.drape.level).toBe(TERRAIN_Z + 2);
  expect(entry.drape.slots).toHaveLength(16);
  expect(entry.drape.slots.every((slot) => slot.key === NADIR && slot.ancestorLevels === 2)).toBe(true);
  return { rig, entry };
}

describe('多纹理披覆：真实路径（真 TerrainLayer + 真 ImageryLayer + 假 device）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('R1 阈值极大 → 绑定层级 = 地形层级、1 个槽 = 自身影像；静止机位整帧跳过逐槽解析，缓存一变就重新解析', async () => {
    const rig = makeRig();
    rig.globe.terrainDrapingScreenSpaceError = 1e9;
    rig.cache.put(NADIR, textureOf(NADIR));
    await settle(rig);

    const entry = rig.g._terrainPrimitives.get(NADIR);
    expect(entry, `天底块 ${NADIR} 应已入画`).toBeDefined();
    if (entry === undefined || entry.drape === undefined) return;
    expect(entry.drape.level).toBe(TERRAIN_Z);
    expect(entry.drape.terrainLevel).toBe(TERRAIN_Z);
    expect(entry.drape.slots).toHaveLength(1);
    expect(entry.drape.slots[0]).toMatchObject({ key: NADIR, ancestorLevels: 0, originU: 0, originV: 0, texture: textureOf(NADIR) });
    expect(entry.drape.grid).toMatchObject({ level: TERRAIN_Z, nx: 1, ny: 1, baseX: NADIR_X, baseY: NADIR_Y });
    expect(entry.texture).toBe(textureOf(NADIR)); // 槽 0 = 组 1 的纹理
    expect(entry.pinKey).toBe(NADIR);
    expect(entry.geometryKey).toContain('#drape#'); // 几何键不含纹理项
    expect(entry.drape.params).toBeDefined();
    expect(entry.drape.bindGroup).toBeDefined();

    // 只读统计：全部条目都在「绑定层级 − 地形层级 = 0」（阈值极大 → 每块 1 个槽）；
    // 槽位口径：只有 NADIR 绑到了自己的纹理，其余地块的槽都是兜底（R1 没缓存粗层祖先）
    const stats = rig.globe.terrainDrapeStats();
    expect(stats.tiles).toBe(rig.g._terrainPrimitives.size);
    expect(stats.byScheme).toEqual({ webmercator: stats.tiles, geographic: 0 });
    expect(stats.slots).toBe(stats.tiles);
    expect(stats.byLevelDelta).toEqual({ 0: stats.tiles });
    expect(stats.realSlots).toBe(1);
    expect(stats.ownSlots).toBe(1);
    expect(stats.fallbackSlots).toBe(stats.tiles - 1);
    expect(stats.bySlotLevelDelta).toEqual({ 0: 1 });

    // 整帧跳过：相机 / 渲染集 / 缓存都没变 → 不再逐槽 resolveTexture
    const resolve = vi.spyOn(rig.layer, 'resolveTexture');
    rig.globe.update(rig.camera);
    rig.globe.update(rig.camera);
    expect(resolve).not.toHaveBeenCalled();

    // 缓存代数一变（一张瓦片落地）→ 重新解析
    rig.cache.put(CHILDREN[0], textureOf(CHILDREN[0]));
    rig.globe.update(rig.camera);
    expect(resolve).toHaveBeenCalled();
    // 阈值极大下层级仍是 z：那张 z+1 瓦片用不上，槽位签名不变 → 条目不动
    expect(rig.g._terrainPrimitives.get(NADIR)).toBe(entry);
    rig.globe.destroy();
  });

  it('R2 改阈值 → 2 帧滞回升到 z+2：16 槽全落 z 级祖先、渐进请求目标是 z+1 的 4 个子块；子块落地只 rebind 不重建图元', async () => {
    const rig = makeRig();
    rig.cache.put(ROOT, textureOf(ROOT)); // 全球共享祖先：所有条目都持有它的 pin
    rig.cache.put(NADIR, textureOf(NADIR));
    // 先让地形流送落定（缝合签名 / 几何键稳定）——落定期间阈值极大，层级恒 = z
    rig.globe.terrainDrapingScreenSpaceError = 1e9;
    await settle(rig);
    const entry = rig.g._terrainPrimitives.get(NADIR);
    if (entry === undefined || entry.drape === undefined) throw new Error('天底块缺 drape 记录');
    expect(entry.drape.level).toBe(TERRAIN_Z);
    expect(entry.drape.slots).toHaveLength(1);
    const primitive = entry.primitive;
    const geometryKey = entry.geometryKey;
    const params = entry.drape.params;

    // 改阈值：第 1 帧候选 z+2，未切（300 km 下 z7 的 SSE ≈ 10 远大于 0.5）
    rig.globe.terrainDrapingScreenSpaceError = 0.5;
    rig.globe.update(rig.camera);
    expect(rig.g._terrainPrimitives.get(NADIR)).toBe(entry);
    expect(entry.drape.level).toBe(TERRAIN_Z);
    expect(entry.drape.candidate).toBe(TERRAIN_Z + 2);
    expect(entry.drape.candidateFrames).toBe(1);

    // 第 2 帧：切换 → 几何键不变、槽位变 → rebind（同一条目、同一图元、同一 UBO）。
    // 全部条目同时切换：没有任何新 buffer（图元 / UBO 都没重建），组 2 每块恰好重建一次。
    const tiles = rig.g._terrainPrimitives.size;
    const buffersBefore = rig.counts.createBuffer;
    const bindGroupsBefore = rig.counts.createBindGroup;
    rig.globe.update(rig.camera);
    expect(rig.counts.createBuffer).toBe(buffersBefore);
    expect(rig.counts.createBindGroup).toBe(bindGroupsBefore + tiles);
    const e2 = rig.g._terrainPrimitives.get(NADIR);
    expect(e2).toBe(entry);
    if (e2 === undefined || e2.drape === undefined) throw new Error('天底块缺 drape 记录');
    expect(e2.primitive).toBe(primitive);
    expect(e2.geometryKey).toBe(geometryKey);
    expect(e2.drape.params).toBe(params);
    expect(e2.drape.level).toBe(TERRAIN_Z + 2);
    expect(e2.drape.candidateFrames).toBe(0);
    expect(e2.drape.slots).toHaveLength(16);
    expect(e2.drape.grid).toMatchObject({ level: TERRAIN_Z + 2, nx: 4, ny: 4, baseX: NADIR_X * 4, baseY: NADIR_Y * 4 });
    // 16 个槽此刻全是 z 级祖先回退：绑的是同一张 NADIR 纹理，原点相对基点都是 (0,0)、
    // 尺寸 2^ancestorLevels = 4（着色器再按每个槽自己的格子在这张祖先纹理里取 1/4 子矩形）
    for (const slot of e2.drape.slots) {
      expect(slot.key).toBe(NADIR);
      expect(slot.ancestorLevels).toBe(2);
      expect([slot.originU, slot.originV], '祖先回退槽的原点').toEqual([0, 0]);
    }
    const sigAncestor = e2.drape.sig;
    // 统计的两种口径：条目口径全部在 z+2（想要多细）；槽位口径还没有一个槽拿到 z+2 自己的纹理——
    // NADIR 的 16 个槽都在 z 级（delta 0），其余地块的槽全落树根（比各自地形层级粗）
    const statsSwitched = rig.globe.terrainDrapeStats();
    expect(statsSwitched.byLevelDelta).toEqual({ 2: tiles });
    expect(statsSwitched.ownSlots).toBe(0);
    expect(statsSwitched.fallbackSlots).toBe(0);
    expect(statsSwitched.bySlotLevelDelta[0]).toBe(16);
    // 其余槽位都落树根（比各自地形层级粗：delta 为负，随地块层级而异）
    const ancestorSlots = Object.entries(statsSwitched.bySlotLevelDelta)
      .filter(([delta]) => Number(delta) < 0)
      .reduce((sum, [, count]) => sum + Number(count), 0);
    expect(Object.keys(statsSwitched.bySlotLevelDelta).every((delta) => Number(delta) <= 0)).toBe(true);
    expect(ancestorSlots).toBe(statsSwitched.slots - 16);
    // 落定后第 3 帧：相机 / 缓存没变、候选已落定 → 整帧跳过，不再逐槽解析
    const resolve = vi.spyOn(rig.layer, 'resolveTexture');
    rig.globe.update(rig.camera);
    expect(resolve).not.toHaveBeenCalled();

    // 渐进请求：16 个 z+2 子块都想要自己的纹理，但父块未驻留 → 目标折算成 z+1 的 4 个子块
    const wants = layerInternals(rig.layer)._drapeRequests;
    for (const child of CHILDREN) {
      expect(wants.has(child), `应请求 ${child}`).toBe(true);
      expect(wants.get(child)?.priority).toBeGreaterThan(0);
    }
    layerInternals(rig.layer)._launchRequests();
    const requested = rig.requestTile.mock.calls.map((call) => (call[0] as TileKey).key);
    expect(requested).toEqual(expect.arrayContaining(CHILDREN));

    // 东南角那张 z+1 子块落地 → 该象限 4 个槽换成它的纹理（ancestorLevels 1），其余 12 个仍落
    // z 级祖先；只 rebind。选东南角是为了让原点 (2,2) 区别于祖先槽的 (0,0)。
    const landed = CHILDREN[3];
    rig.cache.put(landed, textureOf(landed));
    const bindGroupBefore = e2.drape.bindGroup;
    const buffersBefore2 = rig.counts.createBuffer;
    rig.globe.update(rig.camera);
    expect(resolve).toHaveBeenCalled(); // 缓存代数变了 → 重新解析
    expect(rig.counts.createBuffer).toBe(buffersBefore2); // 没有任何图元 / UBO 重建
    const e3 = rig.g._terrainPrimitives.get(NADIR);
    expect(e3).toBe(entry);
    if (e3 === undefined || e3.drape === undefined) throw new Error('天底块缺 drape 记录');
    expect(e3.primitive).toBe(primitive);
    expect(e3.geometryKey).toBe(geometryKey);
    expect(e3.drape.params).toBe(params);
    expect(e3.drape.bindGroup).not.toBe(bindGroupBefore); // 组 2 重建（绑定组不可变）
    expect(e3.drape.sig).not.toBe(sigAncestor);
    expect(e3.drape.level).toBe(TERRAIN_Z + 2);
    const [landedLevel, landedX, landedY] = landed.split('/').map(Number);
    const landedOrigin = [2 * landedX - NADIR_X * 4, 2 * landedY - NADIR_Y * 4]; // L 级瓦片单位、相对基点
    expect(landedOrigin).toEqual([2, 2]);
    const own = e3.drape.slots.filter((slot) => slot.key === landed);
    expect(own).toHaveLength(4);
    for (const slot of own) {
      expect(slot.ancestorLevels).toBe(1); // 尺寸 2^1 = 2
      expect([slot.originU, slot.originV], '落地子块槽的原点').toEqual(landedOrigin);
    }
    const stillAncestor = e3.drape.slots.filter((slot) => slot.key === NADIR);
    expect(stillAncestor).toHaveLength(12);
    for (const slot of stillAncestor) {
      expect(slot.ancestorLevels).toBe(2);
      expect([slot.originU, slot.originV]).toEqual([0, 0]);
    }
    // 槽位口径随落地更新：4 个槽到 z+1（delta 1）、12 个仍在 z 级（delta 0）
    const statsLanded = rig.globe.terrainDrapeStats();
    expect(statsLanded.bySlotLevelDelta[1]).toBe(4);
    expect(statsLanded.bySlotLevelDelta[0]).toBe(12);
    expect(statsLanded.byLevelDelta).toEqual({ 2: tiles });
    // 已驻留的子块不再请求；它的 4 个 z+2 子块成为新的请求目标
    layerInternals(rig.layer)._launchRequests();
    const grandChildren = [0, 1].flatMap((dx) => [0, 1].map((dy) => `${landedLevel + 1}/${landedX * 2 + dx}/${landedY * 2 + dy}`));
    expect(rig.requestTile.mock.calls.map((call) => (call[0] as TileKey).key)).toEqual(expect.arrayContaining(grandChildren));
    expect(layerInternals(rig.layer)._drapeRequests.has(landed)).toBe(false);

    // 槽位存活：全部槽位纹理都在缓存 → 活；逐出任一槽 → 假
    expect(staleDrapeTextureLive(e3.drape.slots, rig.cache)).toBe(true);
    rig.cache.delete(landed);
    expect(staleDrapeTextureLive(e3.drape.slots, rig.cache)).toBe(false);

    // ready：任一槽真纹理即 ready
    const ready = readyTerrainSkipKeys(rig.g._terrainPrimitives, null);
    expect(ready.has(NADIR)).toBe(true);

    // pin 持有数表：ROOT 被全部条目共享——退役其中一个条目不 unpin；全部退役才 unpin 一次
    const unpin = vi.spyOn(rig.cache, 'unpin');
    const another = [...rig.g._terrainPrimitives].find(([key, e]) => key !== NADIR && e.drape !== undefined);
    if (another === undefined) throw new Error('应存在别的多纹理地形条目');
    rig.g._destroyTilePrimitive(another[1]);
    rig.g._terrainPrimitives.delete(another[0]);
    expect(unpin).not.toHaveBeenCalledWith(ROOT);
    rig.globe.setTerrainProvider(null);
    expect(unpin.mock.calls.filter((call) => call[0] === ROOT)).toHaveLength(1);
    expect(rig.g._terrainPrimitives.size).toBe(0);
    expect(layerInternals(rig.layer)._drapeRequests.size).toBe(0); // 无地形 → 请求清单作废
    rig.globe.destroy();
  });

  it('R3 同 key 换纹理（缓存 put 替换）且槽 0 没换：sig / 槽 0 都不变，但槽 1–15 里有纹理对象变了 → 同一帧必须 rebind，组 1 不动', async () => {
    const { rig, entry } = await switchedToAncestors();
    // 让东南象限 4 个槽绑到一张 z+1 子块（其余 12 个仍落 NADIR），这样被替换的 key 不在槽 0
    const landed = CHILDREN[3];
    rig.cache.put(landed, textureOf(landed));
    rig.globe.update(rig.camera);
    if (entry.drape === undefined) throw new Error('天底块缺 drape 记录');
    expect(entry.drape.slots.filter((slot) => slot.key === landed)).toHaveLength(4);
    const oldTex = textureOf(landed);
    const sigBefore = entry.drape.sig;
    const texture0Before = entry.texture;
    const bindGroupBefore = entry.drape.bindGroup;
    const setTexture = vi.spyOn(entry.primitive, 'setTexture');

    // 同 key 重传（真机上是「待上传位图被重复请求」的第二次落地）：key / 祖先层数 / sig 全不变
    const replacement = newTexture(`${landed}-v2`);
    rig.cache.put(landed, replacement);
    rig.globe.update(rig.camera);
    expect(rig.g._terrainPrimitives.get(NADIR)).toBe(entry); // 条目、图元、UBO 都不重建
    expect(entry.drape.sig).toBe(sigBefore);
    expect(entry.texture).toBe(texture0Before); // 槽 0 的纹理没变 → 组 1 不动
    expect(setTexture).not.toHaveBeenCalled();
    expect(entry.drape.bindGroup).not.toBe(bindGroupBefore); // 组 2 重建
    const replaced = entry.drape.slots.filter((slot) => slot.key === landed);
    expect(replaced).toHaveLength(4);
    for (const slot of replaced) expect(slot.texture).toBe(replacement);
    // 旧纹理：同帧起就没有任何槽再引用它——缓存 DEFERRED_DESTROY_FRAMES 帧后销毁它时无人持有
    expect(entry.drape.slots.some((slot) => slot.texture === oldTex)).toBe(false);
    expect(staleDrapeTextureLive(entry.drape.slots, rig.cache)).toBe(true);
    rig.globe.destroy();
  });

  it('R4 同 key 换纹理且槽 0 变了 → 组 1 同步换（setTexture）、组 2 重建；旧纹理到 DEFERRED_DESTROY_FRAMES 帧才销毁，销毁时已无人引用', async () => {
    const { rig, entry } = await switchedToAncestors();
    if (entry.drape === undefined) throw new Error('天底块缺 drape 记录');
    // 此刻 16 个槽全绑 NADIR（槽 0 也在内）
    expect(entry.drape.slots.every((slot) => slot.key === NADIR)).toBe(true);
    const oldTex = textureOf(NADIR);
    const destroyOld = vi.spyOn(oldTex, 'destroy');
    const setTexture = vi.spyOn(entry.primitive, 'setTexture');
    const bindGroupBefore = entry.drape.bindGroup;
    const sigBefore = entry.drape.sig;

    const replacement = newTexture(`${NADIR}-v2`);
    rig.cache.put(NADIR, replacement);
    expect(destroyOld).not.toHaveBeenCalled(); // 替换不立即销毁旧纹理
    rig.globe.update(rig.camera);
    expect(rig.g._terrainPrimitives.get(NADIR)).toBe(entry);
    expect(entry.drape.sig).toBe(sigBefore); // sig 串确实没变——靠身份比较才判出 rebind
    expect(setTexture).toHaveBeenCalledTimes(1);
    expect(setTexture.mock.calls[0][0]).toBe(replacement); // 组 1 换成新纹理
    expect(entry.texture).toBe(replacement);
    expect(entry.drape.bindGroup).not.toBe(bindGroupBefore); // 组 2 重建
    expect(entry.drape.slots.every((slot) => slot.texture === replacement)).toBe(true);
    expect(entry.drape.slots.some((slot) => slot.texture === oldTex)).toBe(false);
    expect(staleDrapeTextureLive(entry.drape.slots, rig.cache)).toBe(true);

    // 缓存的延迟销毁：第 1 次 onFrameEnd 不销毁，第 2 次销毁；整个窗口内条目都不再引用旧纹理
    rig.cache.onFrameEnd();
    expect(destroyOld).not.toHaveBeenCalled();
    rig.cache.onFrameEnd();
    expect(destroyOld).toHaveBeenCalledTimes(1);
    expect(entry.drape.slots.some((slot) => slot.texture === oldTex)).toBe(false);
    expect(entry.texture).not.toBe(oldTex);
    rig.globe.destroy();
  });
});

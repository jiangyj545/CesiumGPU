import { afterEach, describe, expect, it, vi } from 'vitest';
import { Globe, TERRAIN_STALE_GRACE_FRAMES } from '../../src/scene/Globe';
import { Camera } from '../../src/scene/Camera';
import { ImageryLayer } from '../../src/imagery/ImageryLayer';
import { TileKey } from '../../src/imagery/TileKey';
import { ecefFromLonLatHeight, webmercatorTileBounds } from '../../src/terrain/TerrainProvider';
import type { Primitive, TerrainPipelines } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import type { ImageryProvider } from '../../src/imagery/ImageryProvider';
import type { TerrainLayer, TerrainRenderTile } from '../../src/terrain/TerrainLayer';
import type { TerrainMeshData, TerrainProvider } from '../../src/terrain/TerrainProvider';

/**
 * Globe 地形同步稳态快路径（第三波 C · T2，2026-12-19）。
 *
 * `_syncTerrainPrimitives` 每帧重建 keep / segments / 覆盖表、两次 `getMesh`、拼几何键、
 * 解析披覆槽位、重算影像抑制签名；`_rebuildPinHolders` 每帧全量重数（条目×槽位）。快路径：
 * 上次全量同步末尾记快照（地形层 / 影像层 / 管线引用、renderSetVersion、meshGeneration、
 * renderTiles 逐块字段、缓存代数、相机 / 阈值、条目 Map 逐项同一），守卫成立即整段返回；
 * `_pinHolders` 只在有 pin 增删（标脏）的帧重建。
 *
 * 红-proof：每条「状态变一项 → 必须走全量同步」用例对应守卫里的一个字段；移除该字段，
 * 用例必红。例如去掉 `meshGeneration` 比较，`_putMesh` 用例会看到 `getMesh` 未被调用；
 * 去掉 `_drapePendingSwitches`，阈值切换用例的层级永远切不过去。
 */

// node 无 WebGPU 全局：Primitive / Globe 构造只读 usage 位标志常量，补桩即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

/** 相机天底点与机位：湖北一带上空约 300 km（height 为米），正对地心。 */
const CAM = { lon: 112, lat: 31, height: 300_000 };
const VIEWPORT_HEIGHT = 805;
const TERRAIN_Z = 7;

/** 与 mercatorDrapingRef 同式的 mercator v（0 = 北极，1 = 南极）。 */
function mercV(latDeg: number): number {
  return (1 - Math.log(Math.tan(Math.PI / 4 + (latDeg * Math.PI / 180) / 2)) / Math.PI) / 2;
}
/** 天底点所在的 z7 webmercator 地形块 = 影像 key（1:1 对齐）。 */
const NADIR_X = Math.floor(((CAM.lon + 180) / 360) * 2 ** TERRAIN_Z);
const NADIR_Y = Math.floor(mercV(CAM.lat) * 2 ** TERRAIN_Z);
const NADIR = `${TERRAIN_Z}/${NADIR_X}/${NADIR_Y}`;
/** 影像树根（ROOT_LEVEL = 2）：缓存里有它，所有槽位都能落到一张真实纹理上。 */
const ROOT = `2/${NADIR_X >> (TERRAIN_Z - 2)}/${NADIR_Y >> (TERRAIN_Z - 2)}`;

/** 管线桩：图元创建末尾要 buildOpaqueBindGroup（取 layout）。 */
const PIPELINE = { getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline;

/** Proxy device：任意方法返回可销毁的空对象；纹理带宽高与 createView。 */
function stubContext(): Context {
  const device = new Proxy({}, {
    get: (_target, prop) => {
      if (typeof prop === 'symbol') return undefined;
      if (prop === 'queue') {
        return { writeBuffer: () => undefined, copyExternalImageToTexture: () => undefined, writeTexture: () => undefined };
      }
      if (prop === 'createTexture') {
        return (desc: GPUTextureDescriptor) => {
          const size = desc.size as GPUExtent3DDict;
          return { label: desc.label, width: size.width, height: size.height, mipLevelCount: 1, createView: () => ({}), destroy: () => undefined };
        };
      }
      return () => ({ label: String(prop), destroy: () => undefined });
    },
  }) as unknown as GPUDevice;
  return {
    device, drawingBufferHeight: VIEWPORT_HEIGHT, writeBuffer: () => undefined, createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
}

/** 影像纹理替身（宽 256：readyTerrainSkipKeys 只把 width > 1 算作真实 draping）。 */
function textureOf(label: string): GPUTexture {
  return { label: `tex-${label}`, width: 256, height: 256, createView: () => ({}), destroy: () => undefined } as unknown as GPUTexture;
}

/** 脚本化 webmercator 地形 provider：每块 ≤ z7 的瓦片给一块 5×5 平面网格；请求立即落地。 */
class FlatWebMercatorProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = TERRAIN_Z;
  readonly tilingScheme = 'webmercator' as const;

  async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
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

// ── Globe / TerrainLayer 私有面（仅测试用，仓库先例：globePickSet.spec.ts）────────

interface EntryFace {
  primitive: Primitive;
  texture: GPUTexture;
  geometryKey?: string;
  pinKey?: string;
  staleFrames?: number;
  drape?: { level: number; slots: Array<{ key?: string; texture: GPUTexture }>; candidateFrames: number };
}
interface GlobeInternals {
  _terrainPrimitives: Map<string, EntryFace>;
  _tilePrimitives: Map<string, EntryFace>;
  _pinHolders: Map<string, number>;
  _drapePendingSwitches: number;
  _terrainPrimitivesRev: number;
  _tilePrimitivesRev: number;
  _rebuildPinHolders(): void;
  _terrainGeometryKey(tile: TerrainRenderTile, textureLevels: number | null): string;
}
interface TerrainInternals {
  _putMesh(z: number, x: number, y: number, mesh: TerrainMeshData): void;
}
const internals = (globe: Globe): GlobeInternals => globe as unknown as GlobeInternals;
const tinternals = (layer: TerrainLayer): TerrainInternals => layer as unknown as TerrainInternals;

/** 不需要真图元的场合用的替身（要有 setTexture / destroy：退役与延迟销毁会调）。 */
function mockPrimitive(): Primitive {
  return {
    drawOpaque() { /* 无 GPU：不绘制 */ },
    setTexture() { /* 无 GPU：不绑定纹理 */ },
    destroy() { /* 无 GPU：无资源 */ },
  } as unknown as Primitive;
}

/** 按当前条目独立重数 pin 持有数（期望值不经被测的 entryPinKeys）。 */
function recountPinHolders(rig: { g: GlobeInternals }): Map<string, number> {
  const out = new Map<string, number>();
  const add = (key: string): void => out.set(key, (out.get(key) ?? 0) + 1);
  for (const entry of rig.g._terrainPrimitives.values()) {
    if (entry.drape !== undefined) {
      for (const slot of entry.drape.slots) if (slot.key !== undefined) add(slot.key);
    } else if (entry.pinKey !== undefined) {
      add(entry.pinKey);
    }
  }
  for (const entry of rig.g._tilePrimitives.values()) {
    if (entry.pinKey !== undefined) add(entry.pinKey);
  }
  return out;
}

const sortedEntries = (map: Map<string, number>): string[] =>
  [...map.entries()].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)).map(([k, v]) => `${k}=${v}`);

const tick = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

interface Rig {
  globe: Globe;
  g: GlobeInternals;
  camera: Camera;
  layer: ImageryLayer | null;
  terrain: TerrainLayer;
}

function makeCamera(): Camera {
  const camera = new Camera();
  camera.setView({ destination: { lon: CAM.lon, lat: CAM.lat, height: CAM.height } });
  return camera;
}

/** 多纹理披覆路径：真 TerrainLayer + 真 ImageryLayer（update 桩掉）+ 接入地形管线 + 树根纹理。 */
function makeDrapeRig(): Rig {
  const globe = new Globe(stubContext());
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
    resolveUrl: (key: TileKey) => `stub://${key.level}/${key.x}/${key.y}`,
    requestTile,
  };
  const layer = new ImageryLayer({ provider, textureCacheCapacity: 64, maxConcurrentRequests: 10_000 });
  vi.spyOn(layer, 'update').mockImplementation(() => undefined);
  (globe.layers as unknown as { _layers: unknown[] })._layers.push(layer);
  layer.textureCache.put(ROOT, textureOf(ROOT));
  globe.terrainDrapingScreenSpaceError = 1e9; // 层级恒 = 地形层级（每块 1 个槽，不掺层级滞回）
  globe.setTerrainProvider(new FlatWebMercatorProvider());
  const terrain = globe.terrainLayer as TerrainLayer;
  return { globe, g: internals(globe), camera: makeCamera(), layer, terrain };
}

/** 单纹理路径：无影像层、未接入地形管线（兜底纹理）。 */
function makeSingleTextureRig(): Rig {
  const globe = new Globe(stubContext());
  globe.setOpaquePipeline(PIPELINE);
  globe.setTerrainProvider(new FlatWebMercatorProvider());
  const terrain = globe.terrainLayer as TerrainLayer;
  return { globe, g: internals(globe), camera: makeCamera(), layer: null, terrain };
}

/** 泵到稳态：地形条目非空、在途 0，contentVersion / 条目数 / 渲染集版本连续 5 帧不变。 */
async function settle(rig: Rig, stableFrames = 5): Promise<void> {
  let stable = 0;
  let previous = '';
  for (let i = 0; i < 300 && stable < stableFrames; i++) {
    rig.globe.update(rig.camera);
    await tick();
    const s = rig.terrain.stats;
    const sig = `${s.inFlightRequests}|${rig.globe.contentVersion}|${rig.g._terrainPrimitives.size}|${rig.terrain.renderSetVersion}`;
    if (rig.g._terrainPrimitives.size > 0 && s.inFlightRequests === 0 && sig === previous) stable++;
    else stable = 0;
    previous = sig;
  }
  expect(stable, `未进入稳态：${JSON.stringify(rig.terrain.stats)}`).toBeGreaterThanOrEqual(stableFrames);
  // 再跑两帧：让慢同步末尾的快照生效、让 pin 持有数表的最后一次重建落地
  rig.globe.update(rig.camera);
  await tick();
  rig.globe.update(rig.camera);
}

describe('Globe 地形同步稳态快路径（T2）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('多纹理路径稳态帧：不重跑同步（getMesh / resolveTexture 零调用）、不重建 pin 持有数表、条目与计数不变', async () => {
    const rig = makeDrapeRig();
    await settle(rig);
    expect(rig.g._terrainPrimitives.size, '300 km 机位下应有多块地形条目').toBeGreaterThan(1);
    expect(rig.g._terrainPrimitives.has(NADIR), `天底块 ${NADIR} 应入画`).toBe(true);
    expect(rig.g._pinHolders.has(ROOT), '落定后持有数表已建立').toBe(true);
    expect(sortedEntries(rig.g._pinHolders)).toEqual(sortedEntries(recountPinHolders(rig)));

    const getMesh = vi.spyOn(rig.terrain, 'getMesh');
    const resolve = vi.spyOn(rig.layer as ImageryLayer, 'resolveTexture');
    const rebuildPins = vi.spyOn(rig.g, '_rebuildPinHolders');
    const contentBefore = rig.globe.contentVersion;
    const entriesBefore = [...rig.g._terrainPrimitives.entries()];

    for (let frame = 0; frame < 3; frame++) {
      rig.globe.update(rig.camera);
      expect(getMesh, '快路径不逐块 getMesh').not.toHaveBeenCalled();
      expect(resolve, '快路径不逐槽 resolveTexture').not.toHaveBeenCalled();
      expect(rebuildPins, '无 pin 增删 → 不重建持有数表').not.toHaveBeenCalled();
    }
    expect(rig.globe.contentVersion, '内容版本不变').toBe(contentBefore);
    expect(rig.g._terrainPrimitives.size).toBe(entriesBefore.length);
    for (const [key, entry] of entriesBefore) {
      expect(rig.g._terrainPrimitives.get(key), `条目 ${key} 原样沿用`).toBe(entry);
    }
    expect(sortedEntries(rig.g._pinHolders)).toEqual(sortedEntries(recountPinHolders(rig)));
    rig.globe.destroy();
  });

  it('守卫逐项生效：相机移动 / 纹理缓存代数 / 网格代际变化各自触发全量同步；keep 路径不拼几何键', async () => {
    const rig = makeDrapeRig();
    const layer = rig.layer as ImageryLayer;
    await settle(rig);
    const nadirBefore = rig.g._terrainPrimitives.get(NADIR);

    // 1) 相机移动（drape 指纹变化）：逐块 getMesh + 整批重新解析槽位
    const getMesh = vi.spyOn(rig.terrain, 'getMesh');
    const resolve = vi.spyOn(layer, 'resolveTexture');
    rig.camera.setView({ destination: { lon: CAM.lon + 0.01, lat: CAM.lat, height: CAM.height } });
    rig.globe.update(rig.camera);
    expect(getMesh, '相机变化 → 全量同步').toHaveBeenCalled();
    expect(resolve, '相机变化 → 披覆重新解析').toHaveBeenCalled();
    await settle(rig);
    getMesh.mockClear();
    resolve.mockClear();
    rig.globe.update(rig.camera);
    expect(getMesh, '新机位落定后回到快路径').not.toHaveBeenCalled();

    // 2) 纹理缓存代数变化（落一张新纹理）：重新解析；槽位不变 → 条目不动、pin 表不标脏
    const rebuildPins = vi.spyOn(rig.g, '_rebuildPinHolders');
    layer.textureCache.put('7/0/0', textureOf('7/0/0'));
    rig.globe.update(rig.camera);
    expect(resolve, '缓存代数变化 → 重新解析').toHaveBeenCalled();
    expect(rebuildPins, '槽位没变 → pin 持有数表未重建').not.toHaveBeenCalled();
    expect(rig.g._terrainPrimitives.get(NADIR), '条目原样沿用').toBe(nadirBefore);
    await settle(rig);

    // 3) 网格代际变化（视锥外新网格）：走慢同步；keep 路径按几何输入分量比较，不拼几何键
    const geoKey = vi.spyOn(rig.g, '_terrainGeometryKey');
    const getMesh3 = vi.spyOn(rig.terrain, 'getMesh');
    tinternals(rig.terrain)._putMesh(6, 5, 5, flatMesh(6, 5, 5));
    geoKey.mockClear();
    getMesh3.mockClear();
    rig.globe.update(rig.camera);
    expect(getMesh3, '网格代际变化 → 全量同步').toHaveBeenCalled();
    expect(geoKey, 'keep 路径不重拼几何键').not.toHaveBeenCalled();
    expect(rig.g._terrainPrimitives.get(NADIR), '条目原样沿用').toBe(nadirBefore);
    rig.globe.destroy();
  });

  it('披覆阈值切换：滞回候选逐帧解析（pendingSwitches 不可跳）、rebind 只换槽位；pin 持有数表在 rebind 后一帧重建', async () => {
    const rig = makeDrapeRig();
    const layer = rig.layer as ImageryLayer;
    await settle(rig);
    const nadirEntry = rig.g._terrainPrimitives.get(NADIR);
    if (nadirEntry === undefined || nadirEntry.drape === undefined) throw new Error('天底块缺 drape 记录');
    expect(nadirEntry.drape.level).toBe(TERRAIN_Z);
    expect(nadirEntry.drape.slots).toHaveLength(1);
    const tiles = rig.g._terrainPrimitives.size;
    const resolve = vi.spyOn(layer, 'resolveTexture');
    const rebuildPins = vi.spyOn(rig.g, '_rebuildPinHolders');
    const revBefore = rig.g._terrainPrimitivesRev;

    // 让天底块的 z+2 子瓦片能落到 z7 祖先 NADIR 纹理；阈值 0.5 → 目标层级 z+2（16 槽）
    layer.textureCache.put(NADIR, textureOf(NADIR));
    rig.globe.terrainDrapingScreenSpaceError = 0.5;

    // 第 1 帧：新层级成为候选（未切）——阈值 / 缓存代数都变了，快路径不得跳过
    rig.globe.update(rig.camera);
    expect(resolve, '阈值变化 → 整批重新解析').toHaveBeenCalled();
    expect(rig.g._drapePendingSwitches, '候选未落定').toBeGreaterThan(0);
    expect(nadirEntry.drape.level).toBe(TERRAIN_Z);
    expect(nadirEntry.drape.candidateFrames).toBe(1);
    resolve.mockClear();

    // 第 2 帧：候选连续 2 帧 → 切到 z+2，全部条目 rebind（同条目对象）
    rig.globe.update(rig.camera);
    expect(resolve, '滞回候选第 2 帧必须继续解析').toHaveBeenCalled();
    expect(rig.g._drapePendingSwitches).toBe(0);
    expect(nadirEntry.drape.level).toBe(TERRAIN_Z + 2);
    expect(nadirEntry.drape.slots).toHaveLength(16);
    expect(nadirEntry.drape.slots.every((slot) => slot.key === NADIR), '天底块 16 槽全落 NADIR 祖先').toBe(true);
    expect(rig.g._terrainPrimitives.get(NADIR), 'rebind 不重建条目').toBe(nadirEntry);
    expect(rig.g._terrainPrimitivesRev, '槽位变化推地形内容版本（抑制签名缓存依据）').toBeGreaterThan(revBefore);

    // 第 3 帧：阈值 / 相机 / 缓存代数与快照一致、候选已落定 → 快路径跳过同步；
    // 但上一帧 rebind 改了 pin 键 → 持有数表标脏 → 本帧开头重建一次，计数与新槽位一致
    resolve.mockClear();
    const getMesh = vi.spyOn(rig.terrain, 'getMesh');
    rebuildPins.mockClear();
    rig.globe.update(rig.camera);
    expect(getMesh, '切换落定后回到快路径').not.toHaveBeenCalled();
    expect(resolve).not.toHaveBeenCalled();
    expect(rebuildPins, 'rebind 标脏 → 下一帧重建持有数表').toHaveBeenCalledTimes(1);
    expect(rig.g._pinHolders.get(NADIR), 'NADIR 持有数 = 天底块的 16 个槽').toBe(16);
    expect(rig.g._pinHolders.get(ROOT), '其余条目的槽位仍落树根').toBe((tiles - 1) * 16);
    expect(sortedEntries(rig.g._pinHolders)).toEqual(sortedEntries(recountPinHolders(rig)));
    rig.globe.destroy();
  });

  it('stale 宽限通道逐帧推进：出集条目按 TERRAIN_STALE_GRACE_FRAMES 计数退役，之后恢复快路径', async () => {
    const rig = makeDrapeRig();
    await settle(rig);
    const entryCount = rig.g._terrainPrimitives.size;
    const dummyKey = '99/0/0';
    rig.g._terrainPrimitives.set(dummyKey, {
      primitive: mockPrimitive(),
      texture: { width: 1 } as unknown as GPUTexture,
    });
    const getMesh = vi.spyOn(rig.terrain, 'getMesh');
    for (let frame = 1; frame <= TERRAIN_STALE_GRACE_FRAMES; frame++) {
      getMesh.mockClear();
      rig.globe.update(rig.camera);
      expect(getMesh, `宽限第 ${frame} 帧必须走慢同步`).toHaveBeenCalled();
      const dummy = rig.g._terrainPrimitives.get(dummyKey);
      expect(dummy, `宽限第 ${frame} 帧条目仍在`).toBeDefined();
      expect(dummy?.staleFrames).toBe(frame);
    }
    rig.globe.update(rig.camera);
    expect(rig.g._terrainPrimitives.has(dummyKey), '宽限期满 → 退役').toBe(false);
    expect(rig.g._terrainPrimitives.size).toBe(entryCount);
    getMesh.mockClear();
    rig.globe.update(rig.camera);
    expect(getMesh, '退役后下一帧回到快路径').not.toHaveBeenCalled();
    rig.globe.destroy();
  });

  it('单纹理路径：稳态跳过；渲染集内网格被替换（onTileReady 删条目 + meshGeneration++）→ 下一帧重建', async () => {
    const rig = makeSingleTextureRig();
    await settle(rig);
    const key = [...rig.g._terrainPrimitives.keys()][0];
    expect(key).toBeDefined();
    const before = rig.g._terrainPrimitives.get(key);
    const [z, x, y] = (key as string).split('/').map(Number) as [number, number, number];
    const getMesh = vi.spyOn(rig.terrain, 'getMesh');
    rig.globe.update(rig.camera);
    expect(getMesh, '单纹理稳态跳过').not.toHaveBeenCalled();

    const contentBefore = rig.globe.contentVersion;
    tinternals(rig.terrain)._putMesh(z, x, y, flatMesh(z, x, y));
    expect(rig.g._terrainPrimitives.has(key), 'onTileReady 已删旧条目').toBe(false);
    getMesh.mockClear();
    rig.globe.update(rig.camera);
    expect(getMesh, '网格代际变化必须走全量同步').toHaveBeenCalled();
    const rebuilt = rig.g._terrainPrimitives.get(key);
    expect(rebuilt, '条目已重建').toBeDefined();
    expect(rebuilt, '是新条目对象').not.toBe(before);
    expect(rig.globe.contentVersion, '地形绘制集合变了 → 内容版本 +1').toBeGreaterThan(contentBefore);
    getMesh.mockClear();
    rig.globe.update(rig.camera);
    expect(getMesh, '重建落定后回到快路径').not.toHaveBeenCalled();
    rig.globe.destroy();
  });
});

// ── 影像瓦片同步（_syncTilePrimitives）稳态快路径 ──────────────────────────────

describe('Globe 影像瓦片同步稳态快路径（真实 ImageryLayer）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  /** 影像瓦片桩：选择集由用例注入（`_selected`），纹理在真实 TileTextureCache 里。 */
  function makeImageryRig(): { globe: Globe; g: GlobeInternals; camera: Camera; layer: ImageryLayer; setSelection(keys: TileKey[]): void } {
    const globe = new Globe(stubContext());
    globe.setOpaquePipeline(PIPELINE);
    const requestTile = vi.fn(() => new Promise<null>(() => undefined));
    const provider: ImageryProvider = {
      url: 'stub://{z}/{x}/{y}',
      maximumLevel: 18,
      tileSize: 256,
      subdomains: [],
      ready: true,
      resolveUrl: (key: TileKey) => `stub://${key.level}/${key.x}/${key.y}`,
      requestTile,
    };
    const layer = new ImageryLayer({ provider, textureCacheCapacity: 64 });
    vi.spyOn(layer, 'update').mockImplementation(() => undefined);
    (globe.layers as unknown as { _layers: unknown[] })._layers.push(layer);
    const selection = layer as unknown as { _selected: Array<{ tile: TileKey; distance: number }> };
    return {
      globe,
      g: internals(globe),
      camera: makeCamera(),
      layer,
      setSelection: (keys) => { selection._selected = keys.map((tile) => ({ tile, distance: 0 })); },
    };
  }

  it('选择集 / 缓存代数 / 条目都不变 → 跳过；缓存同 key 换纹理或选择集变化 → 同步并重建', () => {
    const rig = makeImageryRig();
    const a = new TileKey(12, 3322, 1676);
    const b = new TileKey(12, 1251, 2419);
    rig.layer.textureCache.put(a.key, textureOf(a.key));
    rig.layer.textureCache.put(b.key, textureOf(b.key));
    rig.setSelection([a, b]);
    rig.globe.update(rig.camera);
    expect(rig.g._tilePrimitives.size).toBe(2);
    const entryA = rig.g._tilePrimitives.get(a.key);

    const resolve = vi.spyOn(rig.layer, 'resolveTexture');
    const revBefore = rig.g._tilePrimitivesRev; // 影像 key 集不变 → 版本不变
    for (let frame = 0; frame < 3; frame++) rig.globe.update(rig.camera);
    expect(resolve, '稳态帧不再逐瓦片 resolveTexture').not.toHaveBeenCalled();
    expect(rig.g._tilePrimitives.get(a.key)).toBe(entryA);
    expect(rig.g._tilePrimitivesRev, '无增删 → key 集版本不变').toBe(revBefore);

    // 缓存对同 key 重传（put 替换）：代数 +1 → 同步；绑定纹理对象变了 → 重建该瓦片图元
    rig.layer.textureCache.put(a.key, textureOf(`${a.key}-v2`));
    rig.globe.update(rig.camera);
    expect(resolve, '缓存代数变化 → 同步').toHaveBeenCalled();
    expect(rig.g._tilePrimitives.get(a.key), '同 key 换纹理 → 重建条目').not.toBe(entryA);
    expect(rig.g._tilePrimitives.get(b.key), '没换纹理的瓦片原样保留').toBeDefined();
    expect(rig.g._tilePrimitivesRev, '同 key 重建 → key 集版本 +1').toBeGreaterThan(revBefore);
    resolve.mockClear();
    rig.globe.update(rig.camera);
    expect(resolve, '新代数落定后再次跳过').not.toHaveBeenCalled();

    // 选择集变化（删一块）：同步并移除该瓦片图元
    rig.setSelection([b]);
    rig.globe.update(rig.camera);
    expect(resolve, '选择集变化 → 同步').toHaveBeenCalled();
    expect(rig.g._tilePrimitives.has(a.key), '出集瓦片图元移除').toBe(false);
    expect(rig.g._tilePrimitives.size).toBe(1);
    rig.globe.destroy();
  });
});

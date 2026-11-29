import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  TERRAIN_STALE_GRACE_FRAMES,
  Globe,
  readyTerrainSkipKeys,
  terrainDrapingSegments,
} from '../../src/scene/Globe';
import { Camera } from '../../src/scene/Camera';
import { ImageryLayer } from '../../src/imagery/ImageryLayer';
import type { Primitive, TerrainPipelines } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import type { ImageryProvider } from '../../src/imagery/ImageryProvider';
import type { TerrainLayer, TerrainRenderTile } from '../../src/terrain/TerrainLayer';
import type { TerrainMeshData, TerrainProvider } from '../../src/terrain/TerrainProvider';
import { ecefFromLonLatHeight, geographicTileBounds } from '../../src/terrain/TerrainProvider';

/**
 * 多纹理披覆扩到 geographic 路径（7777 量化网格，2026-11-29 第二步；设计文档 §5.5）。
 *
 * 接入地形管线后，geographic 地形的每个条目——跨 mercator 行界的块按
 * `terrainDrapingSegments` 拆成的 `#n` / `#s` 段、未拆的整块——用自己的矩形走 drape 路径：
 * 段矩形 = 块的经度范围 × 段纬度范围，整块矩形 = geographicTileBounds；顶点 UV 相对各自矩形
 * 按 mercator 归一；几何键不含纹理项（`terrain:z/x/y#anc#drape#stitch#seg…`）。
 * `readyTerrainSkipKeys` 保持「全部段都 ready 才贡献覆盖」（每段内「任一槽位真纹理即 ready」）。
 * 未接入地形管线时 geographic 仍逐字节走旧单纹理路径（既有 geographic 断言测的就是它）。
 *
 * 搭法参照 terrainDrapeRebind.spec.ts：真 TerrainLayer + 脚本化 geographic provider + 真
 * ImageryLayer（update 桩掉）+ Proxy 假 device。provider 给跨行界的块在行界上放一排顶点，
 * 让两段共享的顶点恰好落在 splitLat 上——验证两段 UV 在界线上相接（同一行影像）。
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
/** 地形最大层级 z6（300 km 下地形 SSE ≈ 76 远大于 1，天底一带细分到顶）。 */
const TERRAIN_Z = 6;
/** 影像树根（含天底点）：缓存里有它，所有槽位都能落到一张真实纹理上。 */
const ROOT = '2/3/1';

/** 与 mercatorDrapingRef 同式的 mercator v（0 = 北极，1 = 南极）。 */
function mercV(latDeg: number): number {
  return (1 - Math.log(Math.tan(Math.PI / 4 + (latDeg * Math.PI / 180) / 2)) / Math.PI) / 2;
}

/** 管线桩：图元创建末尾要 buildOpaqueBindGroup（取 layout）。 */
const PIPELINE = { getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline;

/** Proxy device：任意方法返回可销毁的空对象；纹理带宽高与 createView。 */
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
    drawingBufferHeight: VIEWPORT_HEIGHT,
    writeBuffer: () => undefined,
    createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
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

/**
 * 脚本化 geographic provider：每块 ≤ z6 的瓦片给一块平面网格（高度 0）。跨 mercator 行界的块
 * 在行界（splitLat）上放一排顶点：两段共享的顶点恰好落在段界上，便于验证两段 UV 相接。
 */
class FlatGeographicProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = TERRAIN_Z;
  readonly tilingScheme = 'geographic' as const;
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

/** 平面网格：4 列 × 若干行（跨行界块 = [south, splitLat, north] 三行，其余 5 行均匀）。 */
function flatMesh(z: number, x: number, y: number, cols = 4): TerrainMeshData {
  const b = geographicTileBounds(z, x, y);
  const segs = terrainDrapingSegments(z, x, y);
  const lats = segs.length === 2
    ? [b.south, segs[0].splitLat, b.north]
    : Array.from({ length: 5 }, (_, i) => b.south + (i / 4) * (b.north - b.south));
  const rows = lats.length;
  const positions = new Float32Array(rows * cols * 3);
  const tmp: [number, number, number] = [0, 0, 0];
  for (let iy = 0; iy < rows; iy++) {
    for (let ix = 0; ix < cols; ix++) {
      const lon = b.west + (ix / (cols - 1)) * (b.east - b.west);
      ecefFromLonLatHeight(lon, lats[iy], 0, tmp);
      const i = (iy * cols + ix) * 3;
      positions[i] = tmp[0];
      positions[i + 1] = tmp[1];
      positions[i + 2] = tmp[2];
    }
  }
  const indices = new Uint32Array((rows - 1) * (cols - 1) * 6);
  let o = 0;
  for (let iy = 0; iy < rows - 1; iy++) {
    for (let ix = 0; ix < cols - 1; ix++) {
      const r0 = iy * cols;
      const r1 = (iy + 1) * cols;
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

// ── 私有面（仅测试用，仓库先例：globePickSet.spec.ts）─────────────────────

interface DrapeFace {
  level: number;
  terrainLevel: number;
  grid: { level: number; nx: number; ny: number; baseX: number; baseY: number; rect: { u0: number; v0: number; u1: number; v1: number } };
  slots: Array<{ key?: string; texture: GPUTexture }>;
}
interface EntryFace {
  primitive: Primitive;
  texture: GPUTexture;
  geometryKey?: string;
  /** 出 keep 集后的宽限帧计数（keep-stale 期间每帧 +1）。 */
  staleFrames?: number;
  drape?: DrapeFace;
}
interface GlobeInternals {
  _terrainPrimitives: Map<string, EntryFace>;
  _terrainGeometryCache: Map<string, { vertices: Float32Array; indices: Uint32Array }>;
}
const internals = (globe: Globe): GlobeInternals => globe as unknown as GlobeInternals;

interface Rig {
  globe: Globe;
  g: GlobeInternals;
  camera: Camera;
}

/** 真 TerrainLayer（geographic 桩）+ 真 ImageryLayer（update 桩掉，请求永不落地）；`withPipelines` 决定是否接入地形管线。 */
function makeRig(withPipelines: boolean): Rig {
  const globe = new Globe(stubContext());
  globe.setOpaquePipeline(PIPELINE);
  if (withPipelines) {
    globe.setTerrainPipelines({
      lit: { label: 'terrain-lit' },
      unlit: { label: 'terrain-unlit' },
      drapeBindGroupLayout: { label: 'drape-bgl' },
    } as unknown as TerrainPipelines);
  }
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
  const layer = new ImageryLayer({ provider, textureCacheCapacity: 64, maxConcurrentRequests: 10_000 });
  vi.spyOn(layer, 'update').mockImplementation(() => undefined);
  (globe.layers as unknown as { _layers: unknown[] })._layers.push(layer);
  layer.textureCache.put(ROOT, textureOf(ROOT));
  // 阈值极大：层级恒 = 地形层级，只看条目 / 矩形 / UV / 覆盖，不掺滞回
  globe.terrainDrapingScreenSpaceError = 1e9;
  globe.setTerrainProvider(new FlatGeographicProvider());
  const camera = new Camera();
  camera.setView({ destination: { lon: CAM.lon, lat: CAM.lat, height: CAM.height } });
  return { globe, g: internals(globe), camera };
}

/** 等地形流送落定：在途请求为 0、渲染集成员版本连续 8 帧不变。 */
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
      expect(stable).toBeGreaterThanOrEqual(8);
    },
    { timeout: 5_000, interval: 10 },
  );
}

/** 真椭球逆解（与 _getTerrainGeometry 同式）：归一化 ECEF → 经纬度（度）。 */
const WGS84_RATIO = 6356752.3142 / 6378137.0;
function lonLatOf(x: number, y: number, z: number): [number, number] {
  const e2 = 1 - WGS84_RATIO * WGS84_RATIO;
  return [Math.atan2(y, x) * 180 / Math.PI, Math.atan2(z / (1 - e2), Math.hypot(x, y)) * 180 / Math.PI];
}

/** 取某段条目当前几何（按条目的几何键直查缓存；键不含纹理项：`terrain:z/x/y#anc#drape#stitch#segX`）。 */
function segmentGeometry(rig: Rig, geometryKey: string | undefined): Float32Array {
  expect(geometryKey).toBeDefined();
  expect(geometryKey).toContain('#drape#');
  const geometry = rig.g._terrainGeometryCache.get(geometryKey as string);
  if (geometry === undefined) throw new Error(`几何缓存里应有 ${geometryKey}`);
  return geometry.vertices;
}

describe('geographic 路径多纹理披覆：接入地形管线后每个条目（段 / 整块）走 drape', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('G1 落定后：条目按段拆分（key 带 #n / #s）、都有 drape、几何键不含纹理项；统计 byScheme', async () => {
    const rig = makeRig(true);
    await settle(rig);
    const keys = [...rig.g._terrainPrimitives.keys()];
    const northKeys = keys.filter((k) => k.endsWith('#n'));
    const southKeys = keys.filter((k) => k.endsWith('#s'));
    expect(northKeys.length).toBeGreaterThan(0); // 天底一带必有跨行界的块
    expect(northKeys).toEqual(southKeys.map((k) => `${k.slice(0, -1)}n`));
    for (const [key, entry] of rig.g._terrainPrimitives) {
      expect(entry.drape, `${key} 应有 drape 记录`).toBeDefined();
      expect(entry.geometryKey).toMatch(/^terrain:\d+\/\d+\/\d+#\d+#drape#/);
      if (key.includes('#')) {
        expect(key).toMatch(/^\d+\/\d+\/\d+#[ns]$/);
        expect(entry.geometryKey).toMatch(new RegExp(`#seg${key.slice(-1)}$`));
        // 拆段的块不再有整块条目
        expect(rig.g._terrainPrimitives.has(key.slice(0, -2))).toBe(false);
      } else {
        expect(entry.geometryKey).not.toContain('#seg');
      }
      expect(entry.drape!.level).toBe(TERRAIN_Z); // 阈值极大 → 层级 = 地形层级
      expect(entry.drape!.slots.length).toBeGreaterThan(0);
      // 槽位都落到真实祖先（缓存里只有树根）：key 的层级 ≤ 地形层级
      for (const slot of entry.drape!.slots) {
        expect(slot.key, `${key} 的槽位应绑真实纹理`).toBeDefined();
        expect(Number(slot.key!.split('/')[0])).toBeLessThanOrEqual(TERRAIN_Z);
      }
    }
    const stats = rig.globe.terrainDrapeStats();
    expect(stats.tiles).toBe(rig.g._terrainPrimitives.size);
    expect(stats.byScheme).toEqual({ webmercator: 0, geographic: stats.tiles });
    expect(stats.byLevelDelta).toEqual({ 0: stats.tiles });
    rig.globe.destroy();
  });

  it('G2 段矩形与 UV：段的网格矩形以行界相接；顶点 UV 相对段矩形按 mercator 归一，界线上的共享顶点两段对应同一行影像', async () => {
    const rig = makeRig(true);
    await settle(rig);
    const northKey = [...rig.g._terrainPrimitives.keys()].find((k) => k.endsWith('#n'));
    if (northKey === undefined) throw new Error('应有拆段条目');
    const base = northKey.slice(0, -2);
    const [z, x, y] = base.split('/').map(Number);
    const block = geographicTileBounds(z, x, y);
    const segs = terrainDrapingSegments(z, x, y);
    expect(segs).toHaveLength(2);
    const [north, south] = segs;
    const northEntry = rig.g._terrainPrimitives.get(northKey);
    const southEntry = rig.g._terrainPrimitives.get(`${base}#s`);
    if (northEntry?.drape === undefined || southEntry?.drape === undefined) throw new Error('两段都应有 drape 记录');

    // 段矩形 = 块经度范围 × 段纬度范围：u 范围与块同宽（L 级瓦片单位），v 范围两段以行界相接
    const nGrid = northEntry.drape.grid;
    const sGrid = southEntry.drape.grid;
    const n = 2 ** nGrid.level;
    expect(nGrid.level).toBe(sGrid.level);
    expect(nGrid.rect.u1 - nGrid.rect.u0).toBeCloseTo((block.east - block.west) / 360 * n, 9);
    expect(sGrid.rect.u1 - sGrid.rect.u0).toBeCloseTo((block.east - block.west) / 360 * n, 9);
    expect(nGrid.baseY + nGrid.rect.v1).toBeCloseTo(sGrid.baseY + sGrid.rect.v0, 9); // 北段的南边 = 南段的北边 = 行界
    expect((nGrid.baseY + nGrid.rect.v1) / n).toBeCloseTo(mercV(north.splitLat), 9);
    expect(nGrid.rect.v0).toBeGreaterThanOrEqual(0);
    expect(sGrid.rect.v1).toBeLessThanOrEqual(sGrid.ny); // 以各自基点计都在自己的网格内

    // 顶点 UV：按条目的几何键直查缓存（键不含纹理项）
    const geomN = segmentGeometry(rig, northEntry.geometryKey);
    const geomS = segmentGeometry(rig, southEntry.geometryKey);
    const lonSpan = block.east - block.west;
    const vNorthOf = mercV(north.north);
    const vSplit = mercV(north.splitLat);
    const vSouthOf = mercV(south.south);
    type Row = { lon: number; lat: number; u: number; v: number };
    const rowsOf = (vertices: Float32Array): Row[] => {
      const rows: Row[] = [];
      for (let i = 0; i < vertices.length; i += 8) {
        const [lon, lat] = lonLatOf(vertices[i], vertices[i + 1], vertices[i + 2]);
        rows.push({ lon, lat, u: vertices[i + 6], v: vertices[i + 7] });
      }
      return rows;
    };
    const near = (a: number, b: number): boolean => Math.abs(a - b) < 1e-4; // 顶点在 f32 里，经纬度容差 1e-4°
    const rowsN = rowsOf(geomN);
    const rowsS = rowsOf(geomS);
    expect(rowsN.length).toBeGreaterThan(0);
    expect(rowsS.length).toBeGreaterThan(0);
    // 北段只含 splitLat 与 north 两排、南段只含 south 与 splitLat 两排（三角形的归属与两段互补）
    for (const r of rowsN) expect(near(r.lat, north.splitLat) || near(r.lat, block.north), `北段多出的纬度 ${r.lat}`).toBe(true);
    for (const r of rowsS) expect(near(r.lat, block.south) || near(r.lat, north.splitLat), `南段多出的纬度 ${r.lat}`).toBe(true);
    expect(rowsN.some((r) => near(r.lat, north.splitLat))).toBe(true);
    expect(rowsN.some((r) => near(r.lat, block.north))).toBe(true);
    expect(rowsS.some((r) => near(r.lat, block.south))).toBe(true);
    for (const [rows, seg, vTop, vBot] of [
      [rowsN, north, vNorthOf, vSplit],
      [rowsS, south, vSplit, vSouthOf],
    ] as const) {
      for (const r of rows) {
        // u：按块的经度范围线性归一
        expect(Math.abs(r.u - (r.lon - block.west) / lonSpan), `${seg.id} u @lon ${r.lon}`).toBeLessThan(1e-4);
        expect(r.u).toBeGreaterThanOrEqual(0);
        expect(r.u).toBeLessThanOrEqual(1);
        expect(r.v).toBeGreaterThanOrEqual(0);
        expect(r.v).toBeLessThanOrEqual(1);
        // v：按段矩形 mercator 归一（顶点在 f32 里，容差放到 1e-4）
        expect(Math.abs(r.v - (mercV(r.lat) - vTop) / (vBot - vTop)), `${seg.id} v @lat ${r.lat}`).toBeLessThan(1e-4);
      }
    }
    // 段界共享顶点（splitLat 那一排）：北段 v = 1（段的南边）、南段 v = 0（段的北边），
    // 换算回绝对 mercator v 都是行界 → 两段在界线上采到同一行影像
    const splitRowsN = rowsN.filter((r) => Math.abs(r.lat - north.splitLat) < 1e-4);
    const splitRowsS = rowsS.filter((r) => Math.abs(r.lat - north.splitLat) < 1e-4);
    expect(splitRowsN.length).toBe(splitRowsS.length);
    expect(splitRowsN.length).toBeGreaterThan(0);
    for (const r of splitRowsN) expect(r.v).toBeCloseTo(1, 4);
    for (const r of splitRowsS) expect(r.v).toBeCloseTo(0, 4);
    const impliedN = vNorthOf + 1 * (vSplit - vNorthOf);
    const impliedS = vSplit + 0 * (vSouthOf - vSplit);
    expect(impliedN).toBeCloseTo(impliedS, 12);
    rig.globe.destroy();
  });

  it('G3 覆盖语义：两段都有真实槽位 → 该块 ready；任一段全是兜底 → 整块不贡献覆盖（平面影像壳垫底）', async () => {
    const rig = makeRig(true);
    await settle(rig);
    // 真实路径：ROOT 在缓存里 → 两段的槽位都落 ROOT → 拆段块 ready
    const northKey = [...rig.g._terrainPrimitives.keys()].find((k) => k.endsWith('#n'));
    if (northKey === undefined) throw new Error('应有拆段条目');
    const base = northKey.slice(0, -2);
    const ready = readyTerrainSkipKeys(rig.g._terrainPrimitives, null);
    expect(ready.has(base)).toBe(true);
    // 纯函数：把南段的槽位全换成兜底（同一张 1×1）→ 整块不 ready；只看段内「任一槽位真纹理」
    const fallback = { width: 1 } as unknown as GPUTexture;
    const real = textureOf(ROOT);
    const southSlots: Array<{ texture: GPUTexture }> = [{ texture: fallback }, { texture: fallback }];
    const entries = new Map<string, { texture: GPUTexture; drape: { slots: Array<{ texture: GPUTexture }> } }>();
    entries.set(`${base}#n`, { texture: fallback, drape: { slots: [{ texture: fallback }, { texture: real }] } });
    entries.set(`${base}#s`, { texture: fallback, drape: { slots: southSlots } });
    expect(readyTerrainSkipKeys(entries, fallback).has(base)).toBe(false);
    southSlots[1] = { texture: real };
    expect(readyTerrainSkipKeys(entries, fallback).has(base)).toBe(true);
    rig.globe.destroy();
  });

  it('G4 未接入地形管线：geographic 逐字节走旧单纹理路径——仍拆段、条目无 drape、几何键含纹理项', async () => {
    const rig = makeRig(false);
    await settle(rig);
    const keys = [...rig.g._terrainPrimitives.keys()];
    expect(keys.some((k) => k.endsWith('#n'))).toBe(true); // 第十案拆段照旧
    for (const [key, entry] of rig.g._terrainPrimitives) {
      expect(entry.drape, `${key} 不应有 drape 记录`).toBeUndefined();
      expect(entry.geometryKey).not.toContain('#drape#');
      expect(entry.geometryKey).toMatch(/^terrain:\d+\/\d+\/\d+#\d+#-?\d+#(m\d+\/\d+\/\d+|l)#/); // 旧键：纹理层级 + refMerc
    }
    expect(rig.globe.terrainDrapeStats().tiles).toBe(0);
    // 旧路径的槽位矩形概念不存在：几何缓存里的键都带纹理项
    for (const key of rig.g._terrainGeometryCache.keys()) expect(key).not.toContain('#drape#');
    rig.globe.destroy();
  });
});

/**
 * 拆段 / 整块模式切换（keep 集精确化，2026-11-29）：拆不拆取决于当前渲染的网格（稀疏网格闸门），
 * 同一块地形在密网格（祖先回退）与稀疏网格之间切换时，另一种模式的旧条目必须离开 keep 集 →
 * keep-stale 宽限 → 退役，不能与新条目重叠着画。这里用桩 TerrainLayer 直接控制 getMesh 的密度
 * （真 TerrainLayer 的网格换代要靠请求时序，不便确定性复现）；被测的是 Globe 的 keep / 退役逻辑。
 */
describe('geographic 路径：拆段 ↔ 整块模式切换时旧条目按宽限退役', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    TILE.stitchedPositions = null; // 共享的桩瓦片：N 系列用例会改缝合位置
  });

  /** 31°N 一带跨 1 条 mercator 行界的 z12 地理块（terrainDrapingSegments 给 2 段）。 */
  const Z = 12;
  const GX = Math.floor(((112 + 180) / 360) * 2 ** 13);
  const GY0 = Math.floor(((31 + 90) / 180) * 2 ** 12);
  const straddler = Array.from({ length: 17 }, (_, i) => GY0 - 8 + i)
    .map((gy) => ({ gy, segs: terrainDrapingSegments(Z, GX, gy) }))
    .find((c) => c.segs.length === 2);
  if (straddler === undefined) throw new Error('31°N 一带应存在跨 1 条 mercator 行界的 z12 地理块');
  const BASE = `${Z}/${GX}/${straddler.gy}`;

  /** 规则网格：rows × cols 顶点均匀覆盖给定经纬矩形、高度 0（归一化 ECEF）。 */
  function gridMeshOver(b: { west: number; east: number; south: number; north: number }, rows: number, cols: number): TerrainMeshData {
    const positions = new Float32Array(rows * cols * 3);
    const tmp: [number, number, number] = [0, 0, 0];
    for (let iy = 0; iy < rows; iy++) {
      for (let ix = 0; ix < cols; ix++) {
        ecefFromLonLatHeight(
          b.west + (ix / (cols - 1)) * (b.east - b.west),
          b.south + (iy / (rows - 1)) * (b.north - b.south), 0, tmp);
        const i = (iy * cols + ix) * 3;
        positions[i] = tmp[0]; positions[i + 1] = tmp[1]; positions[i + 2] = tmp[2];
      }
    }
    const indices = new Uint32Array((rows - 1) * (cols - 1) * 6);
    let o = 0;
    for (let iy = 0; iy < rows - 1; iy++) {
      for (let ix = 0; ix < cols - 1; ix++) {
        const r0 = iy * cols;
        const r1 = (iy + 1) * cols;
        indices[o++] = r0 + ix; indices[o++] = r1 + ix; indices[o++] = r0 + ix + 1;
        indices[o++] = r0 + ix + 1; indices[o++] = r1 + ix; indices[o++] = r1 + ix + 1;
      }
    }
    return { positions, indices, minHeight: 0, maxHeight: 0, center: [0, 0, 0] };
  }
  /** straddler 块上的规则网格。 */
  const gridMesh = (rows: number, cols: number): TerrainMeshData =>
    gridMeshOver(geographicTileBounds(Z, GX, straddler.gy), rows, cols);
  /** 密网格（9×9 = 81 真顶点 ≥ 8 → 拆段）与稀疏网格（4 角点 < 8 → 整块）。 */
  const DENSE = gridMesh(9, 9);
  const SPARSE = gridMesh(2, 2);
  const TILE: TerrainRenderTile = { z: Z, x: GX, y: straddler.gy, ancestorLevels: 0, stitchedPositions: null, stitchSignature: '' };

  /** 桩 TerrainLayer：只有 Globe 用到的面；getMesh 的密度由 `dense` 开关控制，`meshOverride` 优先。 */
  class StubTerrainLayer {
    readonly provider = { tilingScheme: 'geographic' } as unknown as TerrainProvider;
    readonly renderTiles: TerrainRenderTile[] = [TILE];
    readonly renderSetVersion = 1;
    dense = true;
    meshOverride: TerrainMeshData | null = null;
    update(): void { /* 桩：渲染集恒定 */ }
    getMesh(): TerrainMeshData { return this.meshOverride ?? (this.dense ? DENSE : SPARSE); }
    destroy(): void { /* 桩：无资源 */ }
  }

  /** 接入地形管线的 Globe + 真 ImageryLayer（update 桩掉，树根在缓存里）+ 桩地形层。 */
  function makeModeRig(): { globe: Globe; g: GlobeInternals; camera: Camera; stub: StubTerrainLayer } {
    const globe = new Globe(stubContext());
    globe.setOpaquePipeline(PIPELINE);
    globe.setTerrainPipelines({
      lit: { label: 'terrain-lit' },
      unlit: { label: 'terrain-unlit' },
      drapeBindGroupLayout: { label: 'drape-bgl' },
    } as unknown as TerrainPipelines);
    const provider: ImageryProvider = {
      url: 'stub://{z}/{x}/{y}',
      maximumLevel: 18,
      tileSize: 256,
      subdomains: [],
      ready: true,
      resolveUrl: (key) => `stub://${key.level}/${key.x}/${key.y}`,
      requestTile: vi.fn(() => new Promise<null>(() => undefined)),
    };
    const layer = new ImageryLayer({ provider, textureCacheCapacity: 64 });
    vi.spyOn(layer, 'update').mockImplementation(() => undefined);
    (globe.layers as unknown as { _layers: unknown[] })._layers.push(layer);
    layer.textureCache.put(ROOT, textureOf(ROOT));
    globe.terrainDrapingScreenSpaceError = 1e9;
    // 先用真 provider 走一遍挂载（壳缩放等副作用），再把地形层换成桩
    globe.setTerrainProvider({
      ready: true, maximumLevel: Z, tilingScheme: 'geographic',
      requestTileGeometry: async () => null, getTileDataAvailable: () => false, destroy: () => undefined,
    } as unknown as TerrainProvider);
    (globe as unknown as { _terrainLayer: TerrainLayer })._terrainLayer.destroy();
    const stub = new StubTerrainLayer();
    (globe as unknown as { _terrainLayer: TerrainLayer })._terrainLayer = stub as unknown as TerrainLayer;
    const camera = new Camera();
    camera.setView({ destination: { lon: CAM.lon, lat: CAM.lat, height: CAM.height } });
    return { globe, g: internals(globe), camera, stub };
  }

  it('M1 密网格（拆段）→ 稀疏网格（整块）：整块条目即刻入画，#n / #s 走宽限后退役，不再重叠', () => {
    const { globe, g, camera, stub } = makeModeRig();
    globe.update(camera);
    expect([...g._terrainPrimitives.keys()].sort()).toEqual([`${BASE}#n`, `${BASE}#s`]);
    expect(globe.terrainDrapeStats().overlappingTiles).toBe(0);

    stub.dense = false;
    globe.update(camera);
    // 切换帧：整块条目已入画（先建后换画，无空洞）；两个段条目出 keep 集 → keep-stale，宽限期内仍在画
    expect(g._terrainPrimitives.has(BASE)).toBe(true);
    expect(g._terrainPrimitives.has(`${BASE}#n`)).toBe(true);
    expect(g._terrainPrimitives.has(`${BASE}#s`)).toBe(true);
    expect(g._terrainPrimitives.get(`${BASE}#n`)!.staleFrames).toBe(1);
    expect(globe.terrainDrapeStats().overlappingTiles).toBe(1);
    for (let f = 0; f < TERRAIN_STALE_GRACE_FRAMES - 1; f++) {
      globe.update(camera);
      expect(g._terrainPrimitives.has(`${BASE}#n`), `宽限第 ${f + 2} 帧段条目仍在`).toBe(true);
    }
    // 宽限期满：段条目退役，只剩整块条目
    globe.update(camera);
    expect([...g._terrainPrimitives.keys()]).toEqual([BASE]);
    expect(globe.terrainDrapeStats().overlappingTiles).toBe(0);
    expect(globe.terrainDrapeStats().byScheme).toEqual({ webmercator: 0, geographic: 1 });
    globe.destroy();
  });

  it('M2 稀疏网格（整块）→ 密网格（拆段）：反向同理，整块条目宽限后退役、只剩 #n / #s', () => {
    const { globe, g, camera, stub } = makeModeRig();
    stub.dense = false;
    globe.update(camera);
    expect([...g._terrainPrimitives.keys()]).toEqual([BASE]);

    stub.dense = true;
    globe.update(camera);
    expect(g._terrainPrimitives.has(`${BASE}#n`)).toBe(true);
    expect(g._terrainPrimitives.has(`${BASE}#s`)).toBe(true);
    expect(g._terrainPrimitives.get(BASE)!.staleFrames).toBe(1);
    expect(globe.terrainDrapeStats().overlappingTiles).toBe(1);
    for (let f = 0; f < TERRAIN_STALE_GRACE_FRAMES; f++) globe.update(camera);
    expect([...g._terrainPrimitives.keys()].sort()).toEqual([`${BASE}#n`, `${BASE}#s`]);
    expect(globe.terrainDrapeStats().overlappingTiles).toBe(0);
    globe.destroy();
  });

  /** 几何缓存里某条目的顶点数组（按几何键直查）。 */
  function geometryOf(rig: { g: GlobeInternals }, key: string): Float32Array {
    const entry = rig.g._terrainPrimitives.get(key);
    if (entry === undefined || entry.geometryKey === undefined) throw new Error(`缺条目 ${key}`);
    const geometry = rig.g._terrainGeometryCache.get(entry.geometryKey);
    if (geometry === undefined) throw new Error(`几何缓存缺 ${entry.geometryKey}`);
    return geometry.vertices;
  }
  const allFinite = (vertices: Float32Array): boolean => {
    for (let i = 0; i < vertices.length; i++) if (!Number.isFinite(vertices[i])) return false;
    return true;
  };
  /** 顶点 i 的位置三元组（交错布局 [pos3, normal3, uv2]）。 */
  const positionAt = (vertices: Float32Array, i: number): number[] => [vertices[i * 8], vertices[i * 8 + 1], vertices[i * 8 + 2]];

  it('N1 缝合位置含 NaN → 该顶点回退到 mesh.positions 的原位置：几何无 NaN、UV 无 NaN、条目照常入画', () => {
    const { globe, g, camera, stub } = makeModeRig();
    stub.dense = false; // 稀疏 2×2 整块模式：4 个顶点
    const stitched = Float32Array.from(SPARSE.positions);
    stitched[3] = NaN; // 顶点 1 的 x
    TILE.stitchedPositions = stitched;
    globe.update(camera);
    expect(g._terrainPrimitives.has(BASE)).toBe(true);
    const vertices = geometryOf({ g }, BASE);
    expect(allFinite(vertices)).toBe(true);
    expect(vertices.length).toBe(SPARSE.positions.length / 3 * 8);
    for (let i = 0; i < SPARSE.positions.length / 3; i++) {
      expect(positionAt(vertices, i).every((c, k) => c === SPARSE.positions[i * 3 + k])).toBe(true); // 逐位等于原位置
    }
    for (let i = 0; i < vertices.length; i += 8) {
      expect(Number.isFinite(vertices[i + 6]) && Number.isFinite(vertices[i + 7])).toBe(true);
    }
    TILE.stitchedPositions = null;
    globe.destroy();
  });

  it('N2 拆段路径同样守卫：密网格 9×9 一个顶点缝合位置 NaN → 两段几何无 NaN、UV 无 NaN、该顶点等于原位置', () => {
    const { globe, g, camera, stub } = makeModeRig();
    const stitched = Float32Array.from(DENSE.positions);
    stitched[40 * 3 + 2] = NaN; // 顶点 40（中间行）的 z
    TILE.stitchedPositions = stitched;
    globe.update(camera);
    expect([...g._terrainPrimitives.keys()].sort()).toEqual([`${BASE}#n`, `${BASE}#s`]);
    for (const seg of ['n', 's'] as const) {
      const vertices = geometryOf({ g }, `${BASE}#${seg}`);
      expect(allFinite(vertices), `段 ${seg}`).toBe(true);
      for (let i = 0; i < vertices.length; i += 8) {
        expect(Number.isFinite(vertices[i + 6]) && Number.isFinite(vertices[i + 7]), `段 ${seg} 顶点 ${i / 8} UV`).toBe(true);
        // 顶点被段压缩重排：每个顶点的位置都应是原网格里某个顶点的位置
        const [px, py, pz] = [vertices[i], vertices[i + 1], vertices[i + 2]];
        let found = false;
        for (let v = 0; v < DENSE.positions.length / 3 && !found; v++) {
          found = px === DENSE.positions[v * 3] && py === DENSE.positions[v * 3 + 1] && pz === DENSE.positions[v * 3 + 2];
        }
        expect(found, `段 ${seg} 顶点 ${i / 8} 位置不是原网格顶点`).toBe(true);
      }
    }
    TILE.stitchedPositions = null;
    globe.destroy();
  });

  it('N3 原位置也非有限 → 该顶点所在三角形跳过、console.warn 只报一次；三角形全被跳过时不建图元', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const { globe, g, camera, stub } = makeModeRig();
    stub.dense = false;
    // 稀疏 2×2 的两个三角形是 (0,2,1) / (1,2,3)：只坏顶点 0 会剩 1 个三角形（N4 覆盖"部分"）。
    // 这里让全部 4 个顶点在原网格与缝合位置里都非有限 → 两个三角形全跳过
    const raw = new Float32Array(SPARSE.positions.length).fill(NaN);
    stub.meshOverride = { ...SPARSE, positions: raw };
    TILE.stitchedPositions = new Float32Array(SPARSE.positions.length).fill(Infinity);
    globe.update(camera);
    expect(g._terrainPrimitives.has(BASE)).toBe(false); // 没有可画的三角形 → 不建条目（平面影像壳垫底）
    expect(globe.terrainDrapeStats().tiles).toBe(0);
    expect(warn.mock.calls.filter((c) => String(c[0]).includes('non-finite positions'))).toHaveLength(1);
    globe.update(camera);
    globe.update(camera);
    expect(g._terrainPrimitives.has(BASE)).toBe(false);
    expect(warn.mock.calls.filter((c) => String(c[0]).includes('non-finite positions'))).toHaveLength(1); // 合并同类项
    globe.destroy();
  });

  it('N4 原位置非有限但只有部分三角形受影响 → 其余三角形照常入画，索引数相应减少', () => {
    const { globe, g, camera, stub } = makeModeRig();
    stub.dense = false;
    // 稀疏 2×2 换成 3×2 网格（6 顶点 < 8 → 整块模式；4 个三角形）：顶点 0 只被第一个三角形引用
    const b = geographicTileBounds(Z, GX, straddler.gy);
    const grid = gridMeshOver(b, 2, 3);
    const raw = Float32Array.from(grid.positions);
    raw[0] = NaN;
    stub.meshOverride = { ...grid, positions: raw };
    globe.update(camera);
    expect(g._terrainPrimitives.has(BASE)).toBe(true);
    const geometry = g._terrainGeometryCache.get(g._terrainPrimitives.get(BASE)!.geometryKey!);
    if (geometry === undefined) throw new Error('几何缓存缺条目几何');
    expect(geometry.indices.length).toBe(12 - 3); // 4 个三角形丢 1 个
    expect(allFinite(geometry.vertices)).toBe(true);
    // 警告按地形块合并（N3 已为同一块报过一次），这里不再断言次数
    globe.destroy();
  });
});

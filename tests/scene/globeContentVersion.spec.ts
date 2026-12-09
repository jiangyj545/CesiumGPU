import { describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { Globe } from '../../src/scene/Globe';
import { Camera } from '../../src/scene/Camera';
import { TileKey } from '../../src/imagery/TileKey';
import { TileTextureCache } from '../../src/imagery/TileTextureCache';
import { ecefFromLonLatHeight, webmercatorTileBounds } from '../../src/terrain/TerrainProvider';
import type { TerrainMeshData, TerrainProvider } from '../../src/terrain/TerrainProvider';
import type { Context } from '../../src/renderer/Context';

/**
 * globeContentVersion.spec.ts – `Globe.contentVersion`（影像 / 地形绘制集合变化的无符号计数）。
 *
 * TAA 用它限制历史权重：`Scene.render` 发现它变了就调 `taa.notifyContentChange()`，新到位的
 * 瓦片按短历史采纳（否则 256 帧静止历史要 2–4 秒才显出新瓦片）。计数只增不减、不改绘制行为。
 *
 * 覆盖：
 *   a. 无影像层 / 无地形的页面：update 多少帧都恒为 0（不进任何计数点 → TAA 不会被反复清零）；
 *   b. 影像：首次填充不计（对 TAA 是首帧，且开 TAA 时有 reset）；之后删 / 增 / 同 key 换纹理
 *      各计一次，集合不变不递增；
 *   c. 顺序缓存还没被绘制消费（仍为 null）时的变化不单独计——每帧最多 +1；
 *   d. 地形：网格落地计一次、集合稳定后不再计、相机移走换一批再计（真 TerrainLayer）；
 *   e. 文本守卫：披覆 rebind（条目对象不变，顺序缓存发现不了）在换绑定前计数。
 *
 * 搭台照 globeTileDrawOrder.spec / globeTerrainDrawOrder.spec（Proxy device + 桩影像层 /
 * 脚本化地形 provider + 真 Primitive）。node 无 WebGPU 全局：Primitive 构造只读 usage 位标志。
 */

vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

const EARTH = 6378137.0;
/** key 升序在前 / 在后的两块影像瓦片。 */
const KEY_SMALL = new TileKey(12, 1251, 2419);
const KEY_LARGE = new TileKey(12, 3322, 1676);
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
          return {
            label: desc.label, width: size.width, height: size.height, mipLevelCount: 1,
            createView: () => ({}), destroy: () => undefined,
          };
        };
      }
      return () => ({ label: String(prop), destroy: () => undefined });
    },
  }) as unknown as GPUDevice;
  return {
    device, drawingBufferHeight: 1080, writeBuffer: () => undefined, createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
}

/** 容忍任意方法调用的 render pass（真 Primitive 会调 setPipeline / setBindGroup / drawIndexed）。 */
function drawPass(): GPURenderPassEncoder {
  return new Proxy({}, {
    get: (_target, prop) => (typeof prop === 'symbol' ? undefined : () => undefined),
  }) as unknown as GPURenderPassEncoder;
}

interface TileEntry { primitive: unknown; texture: GPUTexture }
interface GlobeInternals {
  _tilePrimitives: Map<string, TileEntry>;
  _imageryDrawOrder: Array<[string, TileEntry]> | null;
  _terrainPrimitives: Map<string, TileEntry>;
}
interface ImageryRig {
  globe: Globe;
  g: GlobeInternals;
  camera: Camera;
  /** 改选择集（下一次 update 据此增删图元）。 */
  setSelected(tiles: TileKey[]): void;
  /** 让某块瓦片下次解析到另一张纹理对象（模拟「自己的纹理到了，替换掉祖先凑数图」）。 */
  swapTexture(key: string): void;
}

function cameraAt(lon: number, lat: number, height: number): Camera {
  const camera = new Camera();
  // 只给 destination → 相机正对地心（nadir）；height 为米。
  camera.setView({ destination: { lon, lat, height } });
  return camera;
}

/** 挂影像层桩（选择集由用例给定、纹理解析同步）的 Globe；不挂地形。 */
function makeImageryRig(): ImageryRig {
  const globe = new Globe(stubContext());
  globe.setOpaquePipeline(PIPELINE);
  const textures = new Map<string, GPUTexture>();
  const makeTexture = (): GPUTexture =>
    ({ width: 256, height: 256, createView: () => ({}), destroy: () => undefined }) as unknown as GPUTexture;
  const textureOf = (key: string): GPUTexture => {
    let texture = textures.get(key);
    if (texture === undefined) { texture = makeTexture(); textures.set(key, texture); }
    return texture;
  };
  const layer = {
    show: true,
    provider: { maximumLevel: 18 },
    textureCache: new TileTextureCache({ capacity: 64 }),
    update() { /* 桩：选择集由用例给定，无流送 */ },
    destroy() { /* 桩：无 GPU 资源 */ },
    selectedTiles: [KEY_SMALL, KEY_LARGE] as TileKey[],
    resolveTexture: (tile: TileKey) => ({ texture: textureOf(tile.key), ancestorLevels: 0 }),
  };
  (globe.layers as unknown as { _layers: unknown[] })._layers.push(layer);
  return {
    globe, g: globe as unknown as GlobeInternals, camera: cameraAt(112, 31, 0.05 * EARTH),
    setSelected: (tiles) => { layer.selectedTiles = tiles; },
    swapTexture: (key) => { textures.set(key, makeTexture()); },
  };
}

describe('Globe.contentVersion：影像绘制集合变化计数', () => {
  it('a. 无影像层 / 无地形的页面：update 多少帧 contentVersion 都恒为 0', () => {
    const globe = new Globe(stubContext());
    globe.setOpaquePipeline(PIPELINE);
    const camera = cameraAt(112, 31, 0.05 * EARTH);
    for (let frame = 0; frame < 5; frame++) globe.update(camera);
    expect(globe.contentVersion).toBe(0);
    globe.destroy();
  });

  it('b. 首次填充不计；删 / 增 / 同 key 换纹理各计一次；集合不变不递增', () => {
    const rig = makeImageryRig();
    // 首次填充：进入 sync 时顺序缓存为空 → 不计（对 TAA 是首帧；开 TAA 时另有 reset）
    rig.globe.update(rig.camera);
    rig.globe.update(rig.camera);
    expect(rig.g._tilePrimitives.size).toBe(2);
    expect(rig.globe.contentVersion).toBe(0);

    // 绘制一次让顺序缓存落地（真实循环里 Scene.render 每帧 drawTiles）
    const draw = (): void => rig.globe.drawTiles(drawPass(), {} as GPUBindGroup);
    draw();
    expect(rig.g._imageryDrawOrder).not.toBeNull();
    rig.globe.update(rig.camera);
    expect(rig.globe.contentVersion, '集合没变 → 不计').toBe(0);

    rig.setSelected([KEY_SMALL]);           // 删一块
    rig.globe.update(rig.camera);
    expect(rig.globe.contentVersion).toBe(1);
    draw();
    rig.globe.update(rig.camera);
    expect(rig.globe.contentVersion, '删过之后再不变 → 不再计').toBe(1);

    rig.setSelected([KEY_SMALL, KEY_LARGE]); // 加回来
    rig.globe.update(rig.camera);
    expect(rig.globe.contentVersion).toBe(2);

    draw();
    rig.swapTexture(KEY_SMALL.key);          // 同 key 换纹理：重建图元，Map 大小不变
    rig.globe.update(rig.camera);
    expect(rig.globe.contentVersion).toBe(3);
    rig.globe.destroy();
  });

  it('c. 顺序缓存还没被绘制消费（仍为 null）时的变化不单独计——每帧最多 +1', () => {
    const rig = makeImageryRig();
    rig.globe.update(rig.camera);                        // 首次填充，缓存仍 null
    rig.setSelected([KEY_SMALL]);
    rig.globe.update(rig.camera);                        // 缓存 null → 这一帧的变化不单独计
    expect(rig.globe.contentVersion).toBe(0);
    rig.globe.drawTiles(drawPass(), {} as GPUBindGroup); // 缓存落地
    rig.setSelected([KEY_SMALL, KEY_LARGE]);
    rig.globe.update(rig.camera);
    expect(rig.globe.contentVersion).toBe(1);
    rig.globe.destroy();
  });
});

// ── d：真实地形路径（真 TerrainLayer + 脚本化 provider + 真 Primitive），不挂影像层 ──────

/** 相机天底点与机位：湖北一带上空约 300 km（height 为米）。 */
const CAM = { lon: 112, lat: 31, height: 300_000 };
/** 地形最大层级 z7（300 km 机位下渲染集有多块）。 */
const TERRAIN_Z = 7;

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

/** n×n 规则网格（无裙边），高度 0，位置按引擎约定（归一化 ECEF）。 */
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

interface TerrainRig { globe: Globe; g: GlobeInternals; camera: Camera }

/** 真 TerrainLayer（脚本化 provider）+ 已设管线的 Globe；不挂影像层、不接地形管线。 */
function makeTerrainRig(): TerrainRig {
  const globe = new Globe(stubContext());
  globe.setOpaquePipeline(PIPELINE);
  globe.setTerrainProvider(new FlatWebMercatorProvider());
  return { globe, g: globe as unknown as GlobeInternals, camera: cameraAt(CAM.lon, CAM.lat, CAM.height) };
}

/** 反复 update() 直到 contentVersion 连续 stableFrames 帧不变（网格陆续落地时它会变）。 */
async function settleVersion(rig: TerrainRig, stableFrames = 6): Promise<number> {
  let previous = -1;
  let stable = 0;
  let version = rig.globe.contentVersion;
  await vi.waitFor(
    () => {
      rig.globe.update(rig.camera);
      version = rig.globe.contentVersion;
      stable = version === previous ? stable + 1 : 0;
      previous = version;
      expect(stable).toBeGreaterThanOrEqual(stableFrames);
    },
    { timeout: 5_000, interval: 10 },
  );
  return version;
}

describe('Globe.contentVersion：地形绘制集合变化计数 + 文本守卫', () => {
  it('d. 网格落地计一次、集合稳定后不再计；相机移走换一批再计', async () => {
    const rig = makeTerrainRig();
    const settled = await settleVersion(rig);
    expect(rig.g._terrainPrimitives.size, '300 km 机位下渲染集应有多块地形').toBeGreaterThan(1);
    expect(settled, '网格落地 / 首次排序至少计一次').toBeGreaterThan(0);
    for (let frame = 0; frame < 4; frame++) rig.globe.update(rig.camera);
    expect(rig.globe.contentVersion, '集合稳定后不再计').toBe(settled);

    // 机位搬到南太平洋上空：原视锥里的瓦片全部离开渲染集 → 换一批 → 再计
    rig.camera.setView({ destination: { lon: -120, lat: -40, height: CAM.height } });
    await settleVersion(rig);
    expect(rig.globe.contentVersion, '换了一批地形瓦片 → 递增').toBeGreaterThan(settled);
    rig.globe.destroy();
  });

  it('e. 文本守卫：披覆 rebind（条目对象不变、顺序缓存发现不了）在换绑定前计数', () => {
    const src = readFileSync(new URL('../../src/scene/Globe.ts', import.meta.url), 'utf8');
    const head = "if (plan === 'rebind' && entry !== undefined && prior !== undefined) {";
    const at = src.indexOf(head);
    expect(at, 'rebind 分支应存在').toBeGreaterThan(0);
    expect(src.slice(at, at + 300)).toMatch(
      /this\._contentVersion\+\+;(?:[ \t]*\/\/[^\n]*)?\s*this\._rebindTerrainDrape\(entry, layer, resolution\);/,
    );
  });
});

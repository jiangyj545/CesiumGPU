import { describe, it, expect, vi } from 'vitest';
import { Globe } from '../../src/scene/Globe';
import { Scene } from '../../src/scene/Scene';
import type { SseScaledSource } from '../../src/scene/SseScaledSource';
import { ImageryLayer } from '../../src/imagery/ImageryLayer';
import type { ImageryProvider } from '../../src/imagery/ImageryProvider';
import { TileKey } from '../../src/imagery/TileKey';
import { Camera } from '../../src/scene/Camera';
import { Tileset3D } from '../../src/tileset/Tileset3D';
import { OsgbTileset } from '../../src/loader/OsgbTilesetProvider';
import type { Context } from '../../src/renderer/Context';
import type { TerrainProvider, TerrainMeshData } from '../../src/terrain/TerrainProvider';

/**
 * SSE 系数的扇出与登记（自动画质第 ① 波第 1 步：SSE 系数通路；
 * 设计文档 `.omc/plans/tier3/wave1-auto-quality.md` §3 D5 / §4.4 / §6.4 E3）。
 *
 * 大白话：自动画质只改「一个总开关」（`globe.sseScale`），由 Globe 负责转告给手下所有
 * 挑瓦片的东西。麻烦在于手下会换人：影像层可以随时增删、地形数据源可以随时更换，
 * 新来的人默认不认识这个总开关——所以 Globe 每帧开头都重新转告一遍。3D Tiles /
 * OSGB 不归 Globe 管，它们一出生就到 Scene 那里「挂号」，销毁时「销号」。
 *
 * 专业版：
 * - `Globe.sseScale` 是地形层 + 全部影像成员层 + **合成层**（≥2 个可见层时
 *   `layers.renderLayer` 现建的临时 `ImageryLayer`，不是集合成员，且随可见集签名
 *   重建）的唯一扇出点；`update` 首行在系数 ≠ 1 时每帧重下发（各源 `setSseScale`
 *   幂等早退），新建的层因此不需要额外的登记钩子。
 * - `Scene.registerLodSource / unregisterLodSource`：`Tileset3D` / `OsgbTileset` 构造时
 *   自登记、`destroy()` 时注销——**可选调用**（集成测试的假 scene 没有这两个方法）。
 *   本文件用真 `Scene` 再连通一次：可选调用一旦与方法名对不上，假 scene 的间谍测试
 *   是发现不了的。
 *
 * 全程不触 GPU：`new Globe` / `new Scene` / `setTerrainProvider` 都不碰 device。
 */

/** 最小桩 context（Globe / Scene 构造与 setTerrainProvider 都不触 GPU，device 只占位）。 */
function stubContext(): Context {
  return { device: {}, drawingBufferHeight: 1080 } as unknown as Context;
}

/** 影像源桩：请求永不落地（本组只看系数下发，不看流送）。 */
function stubImageryProvider(): ImageryProvider {
  return {
    url: 'stub://sse-fanout',
    maximumLevel: 18,
    tileSize: 256,
    subdomains: [],
    ready: true,
    resolveUrl: (key: TileKey) => `stub://sse-fanout/${key.key}`,
    requestTile: () => new Promise<null>(() => undefined),
  };
}

/** 地形源桩：请求永不落地。 */
function stubTerrainProvider(): TerrainProvider {
  return {
    ready: true,
    maximumLevel: 12,
    tilingScheme: 'geographic',
    getTileDataAvailable: () => true,
    requestTileGeometry: () => new Promise<TerrainMeshData | null>(() => undefined),
  };
}

/**
 * 影像集合当前的合成层（私有字段）。≥2 个可见层时 `layers.renderLayer` 才会创建它，
 * 所以「有没有被创建」要直接看字段，不能为了看而访问 getter。
 */
function compositeOf(globe: Globe): ImageryLayer | null {
  return (globe.layers as unknown as { _compositeLayer: ImageryLayer | null })._compositeLayer;
}

/** Scene 的 LOD 源注册表（私有字段）。 */
function lodSourcesOf(scene: Scene): Set<SseScaledSource> {
  return (scene as unknown as { _lodSources: Set<SseScaledSource> })._lodSources;
}

/** 天底机位（只给 destination → 相机正对地心）。 */
function nadirCamera(): Camera {
  const camera = new Camera();
  camera.setView({ destination: { lon: 114.3, lat: 30.5, height: 200_000 } });
  return camera;
}

const ILLEGAL_SCALES = [0, -1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY];

describe('Globe.sseScale 扇出：地形 + 影像成员层 + 合成层的唯一扇出点', () => {
  it('缺省 1：访问 getter / 赋同值 / 跑 update 都不创建合成层（系数为 1 时零副作用）', () => {
    const globe = new Globe(stubContext());
    const a = globe.layers.addImageryProvider(stubImageryProvider());
    const b = globe.layers.addImageryProvider(stubImageryProvider());
    expect(globe.sseScale).toBe(1);
    expect([a.sseScale, b.sseScale]).toEqual([1, 1]);

    globe.sseScale = 1;            // 同值：幂等早退，不下发
    globe.update(nadirCamera());   // 未设管线：update 首行因系数为 1 不下发，随后早退
    expect(compositeOf(globe)).toBeNull(); // 两个可见层在场，合成层仍未被创建
    expect(globe.sseScale).toBe(1);
  });

  it('写入 2：地形层、全部影像成员层与合成层（不是集合成员）都变成 2', () => {
    const globe = new Globe(stubContext());
    globe.setTerrainProvider(stubTerrainProvider());
    const a = globe.layers.addImageryProvider(stubImageryProvider());
    const b = globe.layers.addImageryProvider(stubImageryProvider());

    globe.sseScale = 2;
    expect(globe.sseScale).toBe(2);
    expect(globe.terrainLayer?.sseScale).toBe(2);
    expect([a.sseScale, b.sseScale]).toEqual([2, 2]);
    // 测试自己没访问过 renderLayer：合成层是 setter 里的下发顺手建出来并拿到系数的
    const composite = compositeOf(globe);
    expect(composite).not.toBeNull();
    expect(composite).not.toBe(a);
    expect(composite).not.toBe(b);
    expect(composite?.sseScale).toBe(2);
  });

  it('setter 之后才出现的层（新成员 / 重建的合成层 / 换地形 provider 的新地形层）缺省 1，由下一次 update 首行补发', () => {
    const globe = new Globe(stubContext());
    const a = globe.layers.addImageryProvider(stubImageryProvider());
    const b = globe.layers.addImageryProvider(stubImageryProvider());
    globe.sseScale = 2;
    const firstComposite = compositeOf(globe);
    expect(firstComposite?.sseScale).toBe(2);

    // 新成员层：setter 早已跑过 → 缺省 1
    const c = globe.layers.addImageryProvider(stubImageryProvider());
    expect(c.sseScale).toBe(1);
    // 可见集变了 → 合成层按签名重建（新对象、缺省 1）：只在 setter 里下发会漏掉它
    const rebuilt = globe.layers.renderLayer;
    expect(rebuilt).not.toBeNull();
    expect(rebuilt).not.toBe(a);
    expect(rebuilt).not.toBe(b);
    expect(rebuilt).not.toBe(firstComposite);
    expect(rebuilt?.sseScale).toBe(1);

    globe.update(nadirCamera());
    expect([a.sseScale, b.sseScale, c.sseScale]).toEqual([2, 2, 2]);
    expect(rebuilt?.sseScale).toBe(2);
    expect(compositeOf(globe)).toBe(rebuilt);

    // 换地形 provider：新建的 TerrainLayer 缺省 1 → 下一次 update 拿到系数
    globe.setTerrainProvider(stubTerrainProvider());
    const freshTerrain = globe.terrainLayer;
    expect(freshTerrain).not.toBeNull();
    expect(freshTerrain?.sseScale).toBe(1);
    globe.update(nadirCamera());
    expect(globe.terrainLayer).toBe(freshTerrain);
    expect(freshTerrain?.sseScale).toBe(2);
  });

  it('回到 1：全部选层源一起回 1；之后新建的层缺省就是 1（首行不再重下发）', () => {
    const globe = new Globe(stubContext());
    globe.setTerrainProvider(stubTerrainProvider());
    const a = globe.layers.addImageryProvider(stubImageryProvider());
    const b = globe.layers.addImageryProvider(stubImageryProvider());
    const c = globe.layers.addImageryProvider(stubImageryProvider());
    globe.sseScale = 2;

    globe.sseScale = 1;
    expect(globe.sseScale).toBe(1);
    expect(globe.terrainLayer?.sseScale).toBe(1);
    expect([a.sseScale, b.sseScale, c.sseScale]).toEqual([1, 1, 1]);
    expect(compositeOf(globe)?.sseScale).toBe(1); // 当时的合成层也被 setter 下发回 1

    const d = globe.layers.addImageryProvider(stubImageryProvider());
    globe.update(nadirCamera());
    expect(d.sseScale).toBe(1);
    // 又重建的合成层：没人给它下发过，缺省也是 1 —— 系数为 1 时不需要每帧重下发的理由
    expect(globe.layers.renderLayer?.sseScale).toBe(1);
  });

  it('写入 0 / -1 / NaN / ±Infinity → RangeError，系数与各层的值都不变（先校验后写入）', () => {
    const globe = new Globe(stubContext());
    globe.setTerrainProvider(stubTerrainProvider());
    const a = globe.layers.addImageryProvider(stubImageryProvider());
    globe.layers.addImageryProvider(stubImageryProvider());
    globe.sseScale = 2;

    for (const bad of ILLEGAL_SCALES) {
      expect(() => { globe.sseScale = bad; }, `sseScale=${String(bad)}`).toThrow(RangeError);
      expect(globe.sseScale, `非法值 ${String(bad)} 不得写入`).toBe(2);
      expect(a.sseScale).toBe(2);
      expect(globe.terrainLayer?.sseScale).toBe(2);
      expect(compositeOf(globe)?.sseScale).toBe(2);
    }
  });
});

describe('Scene LOD 源注册表：Tileset3D / OsgbTileset 自登记自注销（真 Scene 连通）', () => {
  it('构造即登记、destroy 即注销（各恰一次，重复 destroy 不重复注销）', () => {
    const scene = new Scene(stubContext());
    const lodSources = lodSourcesOf(scene);
    expect(lodSources.size).toBe(0);

    // 只构造、不 ready / update：不触网
    const tileset = new Tileset3D({ url: 'http://test/tileset.json', scene });
    expect(lodSources.has(tileset)).toBe(true);
    expect(lodSources.size).toBe(1);

    const osgb = new OsgbTileset({
      url: 'http://test/Tile_+000_+000.osgb',
      scene,
      textureLoader: () => null,
      _fetch: () => new Promise<ArrayBuffer>(() => undefined),
    });
    expect(lodSources.has(osgb)).toBe(true);
    expect(lodSources.size).toBe(2);

    tileset.destroy();
    tileset.destroy();
    expect(lodSources.has(tileset)).toBe(false);
    expect(lodSources.size).toBe(1);

    osgb.destroy();
    expect(lodSources.size).toBe(0);
  });

  it('registerLodSource：同对象重复登记只算一条；没有 setSseScale 的入参 → TypeError 且不写入；注销幂等', () => {
    const scene = new Scene(stubContext());
    const lodSources = lodSourcesOf(scene);
    const probe: SseScaledSource = { setSseScale: vi.fn() };

    scene.registerLodSource(probe);
    scene.registerLodSource(probe);
    expect(lodSources.size).toBe(1);
    expect(lodSources.has(probe)).toBe(true);

    expect(() => scene.registerLodSource({} as unknown as SseScaledSource)).toThrow(TypeError);
    expect(() => scene.registerLodSource(undefined as unknown as SseScaledSource)).toThrow(TypeError);
    expect(lodSources.size, '校验失败不得写入').toBe(1);

    scene.unregisterLodSource(probe);
    scene.unregisterLodSource(probe); // 未登记的再注销：无事发生
    scene.unregisterLodSource({ setSseScale: () => undefined });
    expect(lodSources.size).toBe(0);
  });

  it('scene.destroy() 整表清空', () => {
    const scene = new Scene(stubContext());
    const lodSources = lodSourcesOf(scene);
    scene.registerLodSource({ setSseScale: () => undefined });
    expect(lodSources.size).toBe(1);
    scene.destroy();
    expect(lodSources.size).toBe(0);
  });
});

// SplatLayer（T4 · perf-splat-lod）：运行时切块 / 选块 show 翻转 / 预算 / 流送懒加载 /
// 失败重试与 onTileError / LRU 驱逐 / destroy / stats。
// 用真实 Camera + Transforms 摆放（与 136 页同口径：模型数据单位 = 米，ENU 局部系）与
// splatFixtures.makeHost 的 mock 设备，不碰真 GPU。
// 红-proof（先看它红）：
//   · update 每帧无条件翻 show → 「同相机再 update：版本不变」红；
//   · 预算被选择器忽略 → 「预算 maxVisibleSplats」红（droppedByBudget 应 > 0）；
//   · update 里对已有条目再 acquire（绕过退避）→ 「失败重试」里退避期间 update 后 calls 应仍为 1 红；
//   · LRU 驱逐选中集 / 不驱逐 → 「LRU 驱逐」的 evictedTiles / residentTiles 红；
//   · destroy 不 abort 在途加载 / 迟到结果进集合 → 「destroy 取消在途加载」红；
//   · manifest RUB 源的 PLY 块按缺省 RDF 翻转 → 「source.coordinateSystem=RUB」axisFix 红。
import { describe, expect, it, vi } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { HeadingPitchRange } from '../../src/scene/HeadingPitchRange';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Matrix4 } from '../../src/math/Matrix4';
import { Transforms } from '../../src/math/Transforms';
import { buildSplatData, type SplatData } from '../../src/splats/SplatData';
import { decodeSplatBuffer } from '../../src/splats/SplatLoader';
import { SplatModel } from '../../src/splats/SplatModel';
import { SplatLayer, SPLAT_LAYER_DEFAULTS } from '../../src/splats/SplatLayer';
import { partitionSplatsIntoChunks } from '../../src/splats/SplatTiles';
import { parseSplatManifest } from '../../src/splats/SplatManifest';
import {
  SAMPLE_SPZ,
  buildSplatPly,
  buildSplatSpz,
  makeHost,
  synthRaw,
  type RawSplat,
} from './splatFixtures';

const VIEWPORT = { width: 1000, height: 1000 } as const;
const SITE = Cartesian3.fromDegrees(116.3868, 40.0025, 2.6);
const ENU = Transforms.eastNorthUpToFixedFrame(SITE);
const SCALE = 1 / Camera.EARTH_SCALE;

/** 合成 n 个高斯的 SplatData（RUB 坐标系，包围盒约 8×3.25×1.25 数据单位 = 米）。 */
function makeData(n = 400): SplatData {
  return buildSplatData(n, synthRaw(n, 0), { coordinateSystem: 'RUB', source: { format: 'spz' } });
}

/** 在 SITE 正上方 rangeMeters 处朝正下方看（fov 60°、视口 1000×1000 → 半视宽 = range·tan30°）。 */
function topDownCamera(rangeMeters: number, site: Cartesian3 = SITE): Camera {
  const camera = new Camera();
  camera.lookAt(site, new HeadingPitchRange(0, -Math.PI / 2, rangeMeters));
  return camera;
}

/** 冲刷微任务（PLY 解码 / SplatModel.fromDataAsync 都是微任务级完成；每次 await async 函数要 2–3 跳）。 */
async function flush(times = 30): Promise<void> {
  for (let i = 0; i < times; i++) await Promise.resolve();
}

/** 推进假定时器并冲刷微任务（退避重试的 promise 链）。 */
async function tick(ms: number): Promise<void> {
  await vi.advanceTimersByTimeAsync(ms);
  await flush();
}

/** 让出真实事件循环直到条件成立（SPZ 的 gzip 解压走 DecompressionStream，不只是微任务）。 */
async function settle(condition: () => boolean, maxTurns = 400): Promise<void> {
  for (let i = 0; i < maxTurns && !condition(); i++) {
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }
  await flush();
}

/** 一个块的高斯 PLY（binary_little_endian，2 个高斯）。 */
function tilePly(offsetX = 0): ArrayBuffer {
  const splats: RawSplat[] = [
    { pos: [offsetX, 0, 0], dc: [0, 0, 0], opacity: 0, scale: [0, 0, 0], rot: [1, 0, 0, 0] },
    { pos: [offsetX + 0.5, 0, 0], dc: [0.5, -0.5, 0], opacity: 1, scale: [Math.LN2, 0, 0], rot: [0, 1, 0, 0] },
  ];
  return buildSplatPly({ format: 'binary_little_endian', splats });
}

/** 构造一份 3 块的 manifest：near（原点）/ east（40 m 东）/ west（-40 m 东），每块 2 个高斯。 */
function makeManifestJson(): string {
  const manifest = {
    format: 'cesiumgpu-splat-tiles',
    version: 1,
    source: { format: 'ply', coordinateSystem: null, shDegree: 0 },
    bounds: { center: [0, 0, 0], radius: 42 },
    tiles: [
      { id: 'near', url: 'near.ply', count: 2, center: [0, 0, 0], radius: 1, level: 0 },
      { id: 'east', url: 'east.ply', count: 2, center: [40, 0, 0], radius: 1, level: 0 },
      { id: 'west', url: 'west.ply', count: 2, center: [-40, 0, 0], radius: 1, level: 0 },
    ],
  };
  return JSON.stringify(manifest);
}

function toArrayBuffer(text: string): ArrayBuffer {
  const bytes = new TextEncoder().encode(text);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

describe('SplatLayer.fromDataAsync：运行时切块', () => {
  it('按 tileTarget 分区：每块一个 SplatModel 入集合；未 update 前全部隐藏；update 后选中块可见', async () => {
    const host = makeHost();
    const data = makeData(400);
    const expected = partitionSplatsIntoChunks(data, { tileTarget: 100 });
    expect(expected.length).toBeGreaterThan(1);

    const layer = await SplatLayer.fromDataAsync({
      data,
      scene: host,
      modelMatrix: ENU,
      scale: SCALE,
      tileTarget: 100,
    });

    expect(layer.isReady).toBe(true);
    expect(host.splats.layers).toContain(layer);
    expect(layer.tiles).toHaveLength(expected.length);
    expect(host.splats.list).toHaveLength(expected.length);
    for (let i = 0; i < expected.length; i++) {
      const tile = layer.tiles[i];
      expect(tile.descriptor.id).toBe(expected[i].id);
      expect(tile.descriptor.count).toBe(expected[i].count);
      expect(tile.state).toBe('resident');
      expect(tile.model).not.toBeNull();
      expect(tile.selected).toBe(false);
      // 创建时 show=false：等 update 选块；axisFix 按 RUB 为恒等
      expect(tile.model!.show).toBe(false);
      expect(tile.model!.axisFix).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);
      expect(tile.model!.splatCount).toBe(expected[i].count);
    }
    expect(host.splats.visible()).toEqual([]);

    // stats：全部常驻、未选块
    const before = layer.stats();
    expect(before).toMatchObject({
      tileCount: expected.length,
      visibleTiles: 0,
      visibleSplats: 0,
      residentTiles: expected.length,
      residentSplats: 400,
      loadingTiles: 0,
      pendingTiles: 0,
      failedTiles: 0,
      droppedByFrustum: 0,
      droppedByBudget: 0,
      droppedByTiny: 0,
      evictedTiles: 0,
    });
    expect(before.selectionMs).toBeGreaterThanOrEqual(0);

    // update：全部块都在视野内（默认预算 Infinity）→ 全部选中并显示
    const v0 = host.splats.version;
    layer.update(topDownCamera(30), VIEWPORT);
    const after = layer.stats();
    expect(after.visibleTiles).toBe(expected.length);
    expect(after.visibleSplats).toBe(400);
    expect(after.droppedByFrustum + after.droppedByBudget + after.droppedByTiny).toBe(0);
    expect(host.splats.visible()).toHaveLength(expected.length);
    expect(layer.tiles.every((t) => t.selected && t.model!.show)).toBe(true);
    expect(host.splats.version).toBe(v0 + expected.length); // 每翻一个块 show 版本 +1

    // 同相机再 update：选中集不变 → 不翻 show、版本不变（静态短路前提）
    const v1 = host.splats.version;
    layer.update(topDownCamera(30), VIEWPORT);
    expect(host.splats.version).toBe(v1);
    expect(layer.stats().visibleTiles).toBe(expected.length);
  });

  it('预算 maxVisibleSplats：超预算丢块计入 droppedByBudget；Infinity 不丢内容', async () => {
    const host = makeHost();
    const data = makeData(400);
    const layer = await SplatLayer.fromDataAsync({
      data, scene: host, modelMatrix: ENU, scale: SCALE, tileTarget: 100,
      maxVisibleSplats: 110, // 只能完整放下一块（100 个）左右
    });
    layer.update(topDownCamera(30), VIEWPORT);
    const stats = layer.stats();
    const tiles = layer.tiles;
    const maxTile = Math.max(...tiles.map((t) => t.descriptor.count));
    expect(stats.droppedByBudget).toBeGreaterThan(0);
    expect(stats.visibleTiles).toBeLessThan(tiles.length);
    // 预算硬口径：可见数 ≤ 预算，除非首个（分数最高的）块自身超过预算
    expect(stats.visibleSplats <= 110 || stats.visibleSplats === maxTile).toBe(true);
    expect(host.splats.visible()).toHaveLength(stats.visibleTiles);
    expect(stats.visibleTiles + stats.droppedByFrustum + stats.droppedByTiny + stats.droppedByBudget)
      .toBe(stats.tileCount);
  });

  it('相机拉远到亚像素 / 看向别处：块全部剔除，翻转 show 使版本递增，再回来重新显示', async () => {
    const host = makeHost();
    const layer = await SplatLayer.fromDataAsync({
      data: makeData(400), scene: host, modelMatrix: ENU, scale: SCALE, tileTarget: 100,
    });
    layer.update(topDownCamera(30), VIEWPORT);
    const shown = layer.stats().visibleTiles;
    expect(shown).toBeGreaterThan(0);
    const v0 = host.splats.version;

    // 5000 m 高空俯视：投影半径 < 1 px → 亚像素剔除
    layer.update(topDownCamera(5000), VIEWPORT);
    const tiny = layer.stats();
    expect(tiny.visibleTiles).toBe(0);
    expect(tiny.visibleSplats).toBe(0);
    expect(tiny.droppedByTiny).toBe(tiny.tileCount);
    expect(host.splats.visible()).toEqual([]);
    expect(host.splats.version).toBe(v0 + shown); // 撤销显示：每块翻一次

    // 看向 90 km 外地表：视锥剔除
    const farSite = Cartesian3.fromDegrees(117.5, 40.0025, 0);
    layer.update(topDownCamera(2000, farSite), VIEWPORT);
    expect(layer.stats().droppedByFrustum).toBe(layer.stats().tileCount);
    expect(host.splats.visible()).toEqual([]);

    // 回到原机位：重新显示
    layer.update(topDownCamera(30), VIEWPORT);
    expect(layer.stats().visibleTiles).toBe(shown);
    expect(host.splats.visible()).toHaveLength(shown);
  });

  it('show 开关：false 隐藏全部并暂停选块；恢复后下一次 update 重新选块显示；destroy 幂等且 stats 归零', async () => {
    const host = makeHost();
    const layer = await SplatLayer.fromDataAsync({
      data: makeData(400), scene: host, modelMatrix: ENU, scale: SCALE, tileTarget: 100,
    });
    layer.update(topDownCamera(30), VIEWPORT);
    const shownIds = layer.tiles.filter((t) => t.selected).map((t) => t.descriptor.id);
    expect(shownIds.length).toBeGreaterThan(0);
    const v0 = host.splats.version;

    layer.show = false;
    expect(host.splats.visible()).toEqual([]);
    expect(layer.tiles.every((t) => !t.model!.show && !t.selected)).toBe(true);
    expect(host.splats.version).toBe(v0 + shownIds.length);
    expect(layer.stats().visibleTiles).toBe(0);

    // 隐藏期间 update：不选块、不翻 show、版本不变
    const vHidden = host.splats.version;
    layer.update(topDownCamera(30), VIEWPORT);
    expect(host.splats.version).toBe(vHidden);
    expect(layer.stats().visibleTiles).toBe(0);

    // 恢复 show=true：setter 不直接点亮（选中态已清），下一次 update 重新选块后显示
    layer.show = true;
    expect(layer.stats().visibleTiles).toBe(0);
    expect(host.splats.visible()).toEqual([]);
    layer.update(topDownCamera(30), VIEWPORT);
    expect(layer.tiles.filter((t) => t.selected).map((t) => t.descriptor.id)).toEqual(shownIds);
    expect(host.splats.visible()).toHaveLength(shownIds.length);

    // applyModelMatrix：把矩阵同步给块模型并让版本递增
    const taaBefore = host.taaCalls;
    const vBefore = host.splats.version;
    layer.modelMatrix = Matrix4.multiply(ENU, Matrix4.fromTranslation(new Cartesian3(0.001, 0, 0)), new Matrix4());
    layer.applyModelMatrix();
    expect(host.splats.version).toBe(vBefore + layer.tiles.length); // 每个块模型 applyModelMatrix 一次
    expect(host.taaCalls).toBe(taaBefore + layer.tiles.length);
    const expected = layer.modelMatrix.values;
    for (const tile of layer.tiles) {
      expect(Array.from(tile.model!.modelMatrix.values)).toEqual(Array.from(expected));
    }

    // destroy：全部缓冲销毁、移出集合与层列表、stats 全 0、幂等
    const buffers = host.device.buffers;
    expect(buffers.length).toBeGreaterThan(0);
    layer.destroy();
    expect(buffers.every((b) => b.destroyed)).toBe(true);
    expect(host.splats.list).toEqual([]);
    expect(host.splats.layers).toEqual([]);
    expect(layer.isReady).toBe(false);
    expect(layer.tiles).toEqual([]);
    // 销毁后 stats() 不得再报销毁前的 visible / dropped（与 tileCount = 0 自洽）
    expect(layer.stats()).toEqual({
      tileCount: 0,
      visibleTiles: 0,
      visibleSplats: 0,
      residentTiles: 0,
      residentSplats: 0,
      loadingTiles: 0,
      pendingTiles: 0,
      failedTiles: 0,
      droppedByFrustum: 0,
      droppedByBudget: 0,
      droppedByTiny: 0,
      evictedTiles: 0,
      selectionMs: 0,
    });
    const taaAfter = host.taaCalls;
    expect(() => layer.destroy()).not.toThrow();
    expect(host.taaCalls).toBe(taaAfter);
  });

  it('buffer / url 输入可解码切块；缺来源与非法选项 reject', async () => {
    const spz = await buildSplatSpz(SAMPLE_SPZ);
    const host = makeHost();
    const byBuffer = await SplatLayer.fromDataAsync({ buffer: spz, fileName: 'a.spz', scene: host });
    expect(byBuffer.tiles).toHaveLength(1);
    expect(byBuffer.tiles[0].descriptor.count).toBe(2);
    // SPZ 缺省 RUB → 恒等 axisFix
    expect(byBuffer.tiles[0].model!.axisFix).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);

    const host2 = makeHost();
    const requested: string[] = [];
    const byUrl = await SplatLayer.fromDataAsync({
      url: '/data/a.spz',
      scene: host2,
      fetchTile: async (url) => {
        requested.push(url);
        return spz.slice(0);
      },
    });
    expect(requested).toEqual(['/data/a.spz']);
    expect(byUrl.tiles[0].descriptor.count).toBe(2);

    const host3 = makeHost();
    await expect(SplatLayer.fromDataAsync({ scene: host3 } as never)).rejects.toThrow(/data、buffer 或 url/);
    await expect(SplatLayer.fromDataAsync({ data: makeData(10), scene: host3, tileTarget: 0 }))
      .rejects.toThrow(/tileTarget/);
    await expect(SplatLayer.fromDataAsync({ data: makeData(10), scene: host3, maxVisibleSplats: 0 }))
      .rejects.toThrow(/maxVisibleSplats/);
    await expect(SplatLayer.fromDataAsync({ data: makeData(10), scene: host3, loadRetries: -1 }))
      .rejects.toThrow(/loadRetries/);
    expect(SPLAT_LAYER_DEFAULTS.tileTarget).toBe(65_536);
  });

  it('初始化中途失败：回滚已建块模型（移出集合、释放缓冲、不挂接层），readyPromise reject', async () => {
    const host = makeHost();
    const data = makeData(400);
    expect(partitionSplatsIntoChunks(data, { tileTarget: 100 }).length).toBeGreaterThan(1);
    // 第 1 个块模型上传成功（statics + sh 两次 createBuffer），第 2 个块模型的第 1 次 createBuffer 抛错
    const device = host.device as unknown as {
      createBuffer: (d: { label?: string; size: number; usage: number }) => unknown;
    };
    const original = device.createBuffer.bind(device);
    let calls = 0;
    device.createBuffer = (d) => {
      calls++;
      if (calls > 2) throw new Error('OOM at createBuffer');
      return original(d);
    };
    await expect(SplatLayer.fromDataAsync({ data, scene: host, modelMatrix: ENU, scale: SCALE, tileTarget: 100 }))
      .rejects.toThrow(/OOM/);
    expect(calls).toBe(3);
    expect(host.splats.list).toEqual([]); // 第 1 块的 show:false 模型不得留在集合里占显存
    expect(host.splats.layers).toEqual([]);
    expect(host.device.buffers).toHaveLength(2);
    expect(host.device.buffers.every((b) => b.destroyed)).toBe(true);
  });

  it('旧路径守卫：SplatModel.fromDataAsync 与 fromBufferAsync 上传逐项等价（标签 / 字节数 / 写入）', async () => {
    const spz = await buildSplatSpz(SAMPLE_SPZ);
    const data = await decodeSplatBuffer(spz, { maxShDegree: 3, url: 'a.spz' });
    const hostA = makeHost();
    const hostB = makeHost();
    const a = await SplatModel.fromBufferAsync({ buffer: spz.slice(0), fileName: 'a.spz', scene: hostA, show: false });
    const b = await SplatModel.fromDataAsync({ data, scene: hostB, show: false });
    expect(b.splatCount).toBe(a.splatCount);
    expect(b.data!.center).toEqual(a.data!.center);
    expect(b.axisFix).toEqual(a.axisFix);
    expect(b.gpu!.chunks.map((c) => c.count)).toEqual(a.gpu!.chunks.map((c) => c.count));
    expect(b.gpu!.chunks.map((c) => [c.statics.size, c.sh.size]))
      .toEqual(a.gpu!.chunks.map((c) => [c.statics.size, c.sh.size]));
    expect(hostB.device.writes).toEqual(hostA.device.writes);
    expect(hostB.splats.visible()).toEqual([]);
    // 缺 data reject
    await expect(SplatModel.fromDataAsync({ scene: hostB } as never)).rejects.toThrow(/data/);
  });
});

/** 3 块近邻 manifest（near / east / west 相距 6 m，全部在 30 m 俯视视锥内）。 */
function makeNearManifestJson(extra: Record<string, unknown> = {}): string {
  return JSON.stringify({
    format: 'cesiumgpu-splat-tiles',
    version: 1,
    source: { format: 'ply', coordinateSystem: null, shDegree: 0 },
    bounds: { center: [0, 0, 0], radius: 8 },
    tiles: [
      { id: 'near', url: 'near.ply', count: 2, center: [0, 0, 0], radius: 1, level: 0 },
      { id: 'east', url: 'east.ply', count: 2, center: [6, 0, 0], radius: 1, level: 0 },
      { id: 'west', url: 'west.ply', count: 2, center: [-6, 0, 0], radius: 1, level: 0 },
    ],
    ...extra,
  });
}

describe('SplatLayer.fromManifestAsync：流送', () => {
  it('首屏只下载 manifest；update 只 fetch 选中块；就绪后显示；未选中块从未请求', async () => {
    const host = makeHost();
    const fetched: string[] = [];
    const files: Record<string, () => ArrayBuffer> = {
      '/splats/manifest.json': () => toArrayBuffer(makeManifestJson()),
      '/splats/near.ply': () => tilePly(0),
      '/splats/east.ply': () => tilePly(40),
      '/splats/west.ply': () => tilePly(-40),
    };
    const layer = await SplatLayer.fromManifestAsync({
      url: '/splats/manifest.json',
      scene: host,
      modelMatrix: ENU,
      scale: SCALE,
      fetchTile: async (url) => {
        fetched.push(url);
        const make = files[url];
        if (make === undefined) throw new Error(`unexpected fetch ${url}`);
        return make();
      },
    });
    expect(fetched).toEqual(['/splats/manifest.json']);
    expect(layer.isReady).toBe(true);
    expect(host.splats.layers).toContain(layer);
    expect(layer.tiles.map((t) => [t.descriptor.id, t.descriptor.url, t.state])).toEqual([
      ['near', '/splats/near.ply', 'pending'],
      ['east', '/splats/east.ply', 'pending'],
      ['west', '/splats/west.ply', 'pending'],
    ]);
    expect(layer.stats()).toMatchObject({
      tileCount: 3, visibleTiles: 0, residentTiles: 0, residentSplats: 0,
      pendingTiles: 3, loadingTiles: 0, failedTiles: 0,
    });
    expect(host.splats.list).toEqual([]);

    // range 30 m 俯视：只有 near 在视锥内（east / west 40 m 处球心到侧平面 34.6 m > r=1）
    layer.update(topDownCamera(30), VIEWPORT);
    expect(layer.tiles.map((t) => [t.descriptor.id, t.selected]))
      .toEqual([['near', true], ['east', false], ['west', false]]);
    expect(layer.stats()).toMatchObject({
      visibleTiles: 1, visibleSplats: 2, droppedByFrustum: 2, loadingTiles: 1, residentTiles: 0,
    });
    await flush();
    expect(fetched).toEqual(['/splats/manifest.json', '/splats/near.ply']); // east / west 从未请求
    expect(layer.tiles[0].state).toBe('resident');
    expect(layer.tiles[0].model).not.toBeNull();
    expect(layer.stats()).toMatchObject({
      residentTiles: 1, residentSplats: 2, visibleTiles: 1, visibleSplats: 2, loadingTiles: 0,
    });
    expect(host.splats.list).toHaveLength(1);
    expect(host.splats.visible()).toHaveLength(1);
    expect(host.splats.visible()[0].show).toBe(true);
    // manifest source.coordinateSystem = null → 块模型按 RDF（y-down，绕 X 180°）
    expect(host.splats.visible()[0].axisFix).toEqual([1, 0, 0, 0, -1, 0, 0, 0, -1]);
  });

  it('纯相对 manifest URL（tiles/manifest.json）：块 URL 按文档基解析为完整 URL（Node 无 document 时兜底 http://localhost/）', async () => {
    const host = makeHost();
    const fetched: string[] = [];
    const layer = await SplatLayer.fromManifestAsync({
      url: 'tiles/manifest.json',
      scene: host,
      modelMatrix: ENU,
      scale: SCALE,
      fetchTile: async (url) => {
        fetched.push(url);
        if (url.endsWith('manifest.json')) return toArrayBuffer(makeManifestJson());
        if (url.endsWith('near.ply')) return tilePly(0);
        throw new Error(`unexpected fetch ${url}`);
      },
    });
    expect(layer.tiles.map((t) => t.descriptor.url)).toEqual([
      'http://localhost/tiles/near.ply',
      'http://localhost/tiles/east.ply',
      'http://localhost/tiles/west.ply',
    ]);
    layer.update(topDownCamera(30), VIEWPORT);
    await flush();
    expect(fetched).toEqual(['tiles/manifest.json', 'http://localhost/tiles/near.ply']);
    expect(host.splats.visible()).toHaveLength(1);
  });

  it('manifest source.coordinateSystem=RUB：PLY 块用 manifest 推 axis，不二次翻转（axisFix 恒等）', async () => {
    const host = makeHost();
    const json = JSON.stringify({
      format: 'cesiumgpu-splat-tiles',
      version: 1,
      source: { format: 'ply', coordinateSystem: 'RUB', shDegree: 0 },
      bounds: { center: [0, 0, 0], radius: 1 },
      tiles: [{ id: 'only', url: 'only.ply', count: 2, center: [0, 0, 0], radius: 1, level: 0 }],
    });
    const layer = await SplatLayer.fromManifestAsync({
      manifest: parseSplatManifest(json),
      scene: host,
      modelMatrix: ENU,
      scale: SCALE,
      fetchTile: async () => tilePly(0),
    });
    expect(layer.tiles[0].descriptor.url).toBe('only.ply'); // manifest 对象源：url 保持相对
    layer.update(topDownCamera(30), VIEWPORT);
    await flush();
    expect(host.splats.visible()).toHaveLength(1);
    expect(host.splats.visible()[0].axisFix).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  });

  it('manifest source.format=spz 且 coordinateSystem=null：块用 SPZ 自带坐标系（缺省 RUB），不被强制 y-down', async () => {
    const spz = await buildSplatSpz(SAMPLE_SPZ); // 2 个高斯、阶 1、无坐标系记录（= RUB）
    const json = JSON.stringify({
      format: 'cesiumgpu-splat-tiles',
      version: 1,
      source: { format: 'spz', coordinateSystem: null, shDegree: 1 },
      bounds: { center: [0, 0, 0], radius: 1 },
      tiles: [{ id: 'only', url: 'only.spz', count: 2, center: [0, 0, 0], radius: 1, level: 0 }],
    });
    const host = makeHost();
    const layer = await SplatLayer.fromManifestAsync({
      url: '/spz/manifest.json',
      scene: host,
      modelMatrix: ENU,
      scale: SCALE,
      fetchTile: async (url) => (url.endsWith('.spz') ? spz.slice(0) : toArrayBuffer(json)),
    });
    expect(layer.tiles[0].descriptor.url).toBe('/spz/only.spz');
    layer.update(topDownCamera(30), VIEWPORT);
    await settle(() => layer.tiles[0].state === 'resident');
    expect(host.splats.visible()).toHaveLength(1);
    expect(host.splats.visible()[0].axisFix).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]); // RUB → 恒等

    // 显式 axis 仍可覆盖（y-down → 绕 X 180°）
    const host2 = makeHost();
    const layer2 = await SplatLayer.fromManifestAsync({
      manifest: parseSplatManifest(json),
      scene: host2,
      modelMatrix: ENU,
      scale: SCALE,
      axis: 'y-down',
      fetchTile: async () => spz.slice(0),
    });
    layer2.update(topDownCamera(30), VIEWPORT);
    await settle(() => layer2.tiles[0].state === 'resident');
    expect(host2.splats.visible()).toHaveLength(1);
    expect(host2.splats.visible()[0].axisFix).toEqual([1, 0, 0, 0, -1, 0, 0, 0, -1]);
  });

  it('并发上限 maxConcurrentLoads：同时在途不超过上限，完成后依次补位', async () => {
    const host = makeHost();
    const json = JSON.stringify({
      format: 'cesiumgpu-splat-tiles',
      version: 1,
      source: { format: 'ply', coordinateSystem: null, shDegree: 0 },
      bounds: { center: [0, 0, 0], radius: 6 },
      tiles: [
        { id: 'a', url: 'a.ply', count: 2, center: [2, 0, 0], radius: 1, level: 0 },
        { id: 'b', url: 'b.ply', count: 2, center: [-2, 0, 0], radius: 1, level: 0 },
        { id: 'c', url: 'c.ply', count: 2, center: [4, 0, 0], radius: 1, level: 0 },
        { id: 'd', url: 'd.ply', count: 2, center: [-4, 0, 0], radius: 1, level: 0 },
      ],
    });
    let active = 0;
    let peak = 0;
    const started: string[] = [];
    const gates: Array<() => void> = [];
    const layer = await SplatLayer.fromManifestAsync({
      manifest: parseSplatManifest(json),
      scene: host,
      modelMatrix: ENU,
      scale: SCALE,
      maxConcurrentLoads: 2,
      fetchTile: async (url) => {
        started.push(url);
        active++;
        peak = Math.max(peak, active);
        await new Promise<void>((resolve) => gates.push(resolve));
        active--;
        return tilePly(0);
      },
    });
    layer.update(topDownCamera(30), VIEWPORT); // 4 块都在视锥内（±4 m < 17.3 m）
    await flush();
    expect(started).toHaveLength(2);
    expect(peak).toBe(2);
    expect(layer.stats()).toMatchObject({ loadingTiles: 2, pendingTiles: 2, visibleTiles: 4 });

    gates.shift()?.();
    await flush();
    expect(started).toHaveLength(3);
    expect(layer.stats()).toMatchObject({ residentTiles: 1, loadingTiles: 2, pendingTiles: 1 });

    for (let guard = 0; guard < 10; guard++) {
      const next = gates.shift();
      if (next === undefined) break;
      next();
      await flush();
    }
    expect(started).toHaveLength(4);
    expect(peak).toBe(2);
    expect(layer.stats()).toMatchObject({
      residentTiles: 4, residentSplats: 8, visibleTiles: 4, loadingTiles: 0, pendingTiles: 0,
    });
    expect(host.splats.visible()).toHaveLength(4);
  });

  it('失败重试与 onTileError：退避 250/500 ms 后耗尽转 failed 并回调；retryTile 重新入队并恢复', async () => {
    vi.useFakeTimers();
    try {
      const host = makeHost();
      const errors: Array<[string, Error]> = [];
      let calls = 0;
      const layer = await SplatLayer.fromManifestAsync({
        manifest: parseSplatManifest(makeManifestJson()),
        scene: host,
        modelMatrix: ENU,
        scale: SCALE,
        loadRetries: 2,
        onTileError: (tile, err) => errors.push([tile.id, err]),
        fetchTile: async (url) => {
          if (url.endsWith('near.ply')) {
            calls++;
            if (calls <= 3) throw new Error(`boom ${calls}`);
          }
          return tilePly(0);
        },
      });
      layer.update(topDownCamera(30), VIEWPORT); // near 选中并开始加载
      await tick(0);
      expect(calls).toBe(1);
      expect(layer.tiles[0].state).toBe('pending'); // 等待退避重试
      // 退避期间相机静止不断 update：不得绕过退避重新入队
      layer.update(topDownCamera(30), VIEWPORT);
      await tick(0);
      expect(calls).toBe(1);
      await tick(250);
      expect(calls).toBe(2); // 第 1 次重试
      await tick(499);
      expect(calls).toBe(2);
      await tick(1);
      expect(calls).toBe(3); // 第 2 次重试（也为最后一次）
      expect(errors).toHaveLength(1);
      expect(errors[0][0]).toBe('near');
      expect(errors[0][1].message).toBe('boom 3');
      expect(layer.tiles[0].state).toBe('failed');
      expect(layer.stats()).toMatchObject({ failedTiles: 1, residentTiles: 0, loadingTiles: 0 });
      expect(host.splats.list).toEqual([]);
      // failed 是终态：相机静止继续 update 不得自动重试（必须显式 retryTile）
      layer.update(topDownCamera(30), VIEWPORT);
      await tick(0);
      expect(calls).toBe(3);
      expect(layer.tiles[0].state).toBe('failed');

      // 手动 retryTile（按 id）：重置入队，第 4 次成功 → resident 并显示
      layer.retryTile('near');
      await tick(0);
      expect(calls).toBe(4);
      expect(layer.tiles[0].state).toBe('resident');
      expect(layer.stats()).toMatchObject({ failedTiles: 0, residentTiles: 1, residentSplats: 2 });
      expect(host.splats.visible()).toHaveLength(1);
      expect(errors).toHaveLength(1); // 不再回调

      // 对非 failed 块 retryTile 是空操作；按 url 也能定位（manifest 对象源 url 为 'west.ply'）
      layer.retryTile('near.ply');
      layer.retryTile('does-not-exist');
      expect(calls).toBe(4);
    } finally {
      vi.useRealTimers();
    }
  });

  it('rank 不匹配（解码高斯数与 manifest count 不符）：算失败并走 onTileError', async () => {
    vi.useFakeTimers();
    try {
      const host = makeHost();
      const errors: Array<[string, string]> = [];
      const layer = await SplatLayer.fromManifestAsync({
        manifest: parseSplatManifest(makeManifestJson()),
        scene: host,
        modelMatrix: ENU,
        scale: SCALE,
        loadRetries: 0, // 不重试，一次定谳
        onTileError: (tile, err) => errors.push([tile.id, err.message]),
        fetchTile: async (url) => {
          if (url.endsWith('near.ply')) {
            // manifest 声明 count=2，实际只给 1 个高斯
            return buildSplatPly({
              format: 'binary_little_endian',
              splats: [{ pos: [0, 0, 0], dc: [0, 0, 0], opacity: 0, scale: [0, 0, 0], rot: [1, 0, 0, 0] }],
            });
          }
          return tilePly(0);
        },
      });
      layer.update(topDownCamera(30), VIEWPORT);
      await tick(0);
      expect(errors).toHaveLength(1);
      expect(errors[0][0]).toBe('near');
      expect(errors[0][1]).toMatch(/count=2/);
      expect(layer.tiles[0].state).toBe('failed');
      expect(host.splats.list).toEqual([]);
    } finally {
      vi.useRealTimers();
    }
  });

  it('LRU 驱逐：常驻超上限时销毁未选中最旧块并移出集合；选中集不驱逐；再选到重新 fetch', async () => {
    const host = makeHost();
    const fetched: string[] = [];
    const layer = await SplatLayer.fromManifestAsync({
      url: '/tiles/manifest.json',
      scene: host,
      modelMatrix: ENU,
      scale: SCALE,
      maxResidentSplats: 4, // 3 块 × 2 个 = 6 > 4
      maxConcurrentLoads: 3,
      fetchTile: async (url) => {
        fetched.push(url);
        if (url === '/tiles/manifest.json') return toArrayBuffer(makeNearManifestJson());
        return tilePly(0);
      },
    });
    layer.update(topDownCamera(30), VIEWPORT); // 三块都在视锥内（±6 m < 17.3 m）
    await flush(24);
    expect(layer.stats()).toMatchObject({
      visibleTiles: 3, residentTiles: 3, residentSplats: 6, evictedTiles: 0,
    }); // 选中集永不驱逐：即使 6 > 4 也不踢
    expect(host.splats.list).toHaveLength(3);
    const eastModel = layer.tiles.find((t) => t.descriptor.id === 'east')!.model!;
    const destroyedBefore = host.device.buffers.filter((b) => b.destroyed).length;

    // 贴近俯视 7 m：只有 near 在视锥内（±6 m 球心到侧平面 0.5·7 − 0.866·6 = −1.7 < −r=1）
    layer.update(topDownCamera(7), VIEWPORT);
    expect(layer.tiles.map((t) => [t.descriptor.id, t.selected]))
      .toEqual([['near', true], ['east', false], ['west', false]]);
    const stats = layer.stats();
    expect(stats.evictedTiles).toBe(1); // 超上限 2 个 → 驱逐 1 块即回到 4
    expect(stats).toMatchObject({ residentTiles: 2, residentSplats: 4, visibleTiles: 1 });
    expect(eastModel.isReady).toBe(false);
    expect(host.device.buffers.filter((b) => b.destroyed).length).toBe(destroyedBefore + 2); // statics + sh
    const eastTile = layer.tiles.find((t) => t.descriptor.id === 'east')!;
    expect(eastTile.state).toBe('pending');
    expect(eastTile.model).toBeNull();
    expect(host.splats.list).toHaveLength(2); // near + west（west 隐藏但仍常驻）

    // 回到 30 m：三块重新选中，east 重新 fetch → 常驻恢复
    layer.update(topDownCamera(30), VIEWPORT);
    await flush(24);
    expect(fetched.filter((u) => u === '/tiles/east.ply')).toHaveLength(2);
    expect(layer.stats()).toMatchObject({ visibleTiles: 3, residentTiles: 3, residentSplats: 6 });
    expect(host.splats.visible()).toHaveLength(3);
  });

  it('destroy 取消在途加载：abort 信号置位，迟到结果不提交到集合；幂等', async () => {
    const host = makeHost();
    let aborted = false;
    let release: ((buf: ArrayBuffer) => void) | null = null;
    const layer = await SplatLayer.fromManifestAsync({
      manifest: parseSplatManifest(makeManifestJson()),
      scene: host,
      modelMatrix: ENU,
      scale: SCALE,
      fetchTile: (_url, init) => new Promise<ArrayBuffer>((resolve) => {
        init?.signal?.addEventListener('abort', () => { aborted = true; });
        release = resolve;
      }),
    });
    layer.update(topDownCamera(30), VIEWPORT); // near 进入加载
    await flush();
    expect(layer.stats().loadingTiles).toBe(1);
    expect(aborted).toBe(false);
    layer.destroy();
    expect(aborted).toBe(true);
    expect(layer.isReady).toBe(false);
    expect(host.splats.layers).toEqual([]);
    // 即便 fetch 无视 abort 迟到返回字节，也不得提交到集合
    release?.(tilePly(0));
    await flush();
    expect(host.splats.list).toEqual([]);
    expect(host.splats.visible()).toEqual([]);
    expect(() => layer.destroy()).not.toThrow();
  });

  it('非法 manifest / 缺来源 / 非法选项 reject', async () => {
    const host = makeHost();
    await expect(SplatLayer.fromManifestAsync({ scene: host } as never))
      .rejects.toThrow(/url 或 manifest/);
    await expect(SplatLayer.fromManifestAsync({
      url: '/bad.json',
      scene: host,
      fetchTile: async () => toArrayBuffer('{"format":"nope"}'),
    })).rejects.toThrow(/SplatManifest/);
    await expect(SplatLayer.fromManifestAsync({
      manifest: { format: 'nope' } as never,
      scene: host,
    })).rejects.toThrow(/SplatManifest/);
    await expect(SplatLayer.fromManifestAsync({
      manifest: parseSplatManifest(makeManifestJson()),
      scene: host,
      maxConcurrentLoads: 0,
    })).rejects.toThrow(/maxConcurrentLoads/);
  });
});

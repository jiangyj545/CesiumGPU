/**
 * sampleRenderedHeight.spec.ts – 按被渲染的地形面采样（遗留第 44 条 · 方案 A）。
 *
 * 背景：`sampleHeight` 取「缓存里最细的一级」网格；细瓦片没到时引擎把最近的
 * 祖先整块画出来（祖先回退），粗面在山谷处比细地形高几十到几百米，贴到细
 * 地形上的线 / 面就真的落在被画出来的面之下（深度偏置盖不住）。本 spec 钉住
 * {@link TerrainLayer.sampleRenderedHeight}：
 *   (a) 缓存里有 z10 细网格、渲染集只剩 z6 回退图元 → 取 z6 的高（sampleHeight
 *       仍取最细的）；
 *   (b) 渲染集同时含 z6 与 z10、细面更高 → 取细面（最大值）；粗高细低 → 取粗面；
 *   (c) 渲染集为空（没跑过 update / 跑过但没有成员 / 已销毁）→ 等于 sampleHeight；
 *   (d) 点在所有渲染图元范围之外 → 退回 sampleHeight 的值；
 *   (e) renderSetVersion：成员不变不递增；成员新增 / 移除 / 清空各 +1；同一次
 *       update 里换层级（一出一进）只 +1；只换 ancestorLevels 不算成员变化；
 *   (f) 采样不改变 LRU 顺序；
 *   (g) 点在细图元 bounds 内却落在其网格三角形外：未命中不是 0，不参与取最大；
 *   (h)–(k) renderChangesSince（方案 A 收尾：渲染集变化只在涉及到实体所在范围时
 *       才重贴地）：首次从空到有 → 自 0 起的范围含全部新成员；成员不变日志不增、
 *       换一块（一出一进）→ 版本 +1 且范围恰是那两块；超过日志容量的变化被淘汰
 *       → 自被淘汰版本起返回 null；清空 → 一条全球范围的变化。
 *
 * 场景（geographic 方案：z 级 2^(z+1) 列 × 2^z 行，TMS 南起）：
 * - COARSE = (6, 103, 43)，109.6875–112.5°E / 30.9375–33.75°N，整块高 100 m；
 * - FINE   = (10, 1656, 696)（= COARSE 东南象限的中心块，1656 >> 4 = 103、
 *   696 >> 4 = 43），高由用例给定；
 * - 相机俯视 FINE 中心。SSE 标定（阈值 maximumScreenSpaceError = 2.0，与
 *   stitching.spec 相同；fov 60°、视口 1080；各层 sse ≈ 0.704 / 2^(z−6) / d，
 *   d = 相机到瓦片中心的距离——与 stitching.spec「z11 在 0.015 高停止、0.008
 *   高细化」是同一条曲线）：
 *     NEAR 0.01  (≈ 64 km)   → 细化到 z10（= maximumLevel）停下：FINE 被选中；
 *     MID  0.12  (≈ 765 km)  → z7 细化 (sse≈2.9)、z8 停 (sse≈1.5)：选择停在 z8，
 *                               FINE 不再被选中，z8 块回退到 COARSE；
 *     FAR  0.5   (≈ 3189 km) → z5 细化 (sse≈2.8)、z6 停 (sse≈1.4)：选中 COARSE 自己。
 *   三个高度到各自相邻阈值的余量都 ≥ 25%。
 * - 选择级覆盖剪枝（`isTileInCoverage`）把选择限制在目标子树：地形选择是东北
 *   优先的 DFS 且选中上限 512，不剪枝的话远处无关块会先占满名额、目标块停在
 *   粗层级（见 stitchHysteresis.spec 对 512 上限的说明）。
 *
 * 时序同 stitchHysteresis.spec：桩 provider 立即 resolve，但网格在 update 之后的
 * microtask 才落地——每帧 update 前先冲刷 microtask。
 */
import { describe, it, expect, vi } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { TerrainLayer } from '../../src/terrain/TerrainLayer';
import type { TerrainProvider, TerrainMeshData } from '../../src/terrain/TerrainProvider';
import { geographicTileBounds, ecefFromLonLatHeight } from '../../src/terrain/TerrainProvider';

/** WGS84 semi-major axis（米）。 */
const SEMI_MAJOR = 6378137.0;

/** 高程断言容差（米）：顶点由 f32 位置反解经纬高，量化误差 < 0.5 m。 */
const HEIGHT_TOLERANCE_M = 1;

/** 按键返回预置合成网格的桩 provider；`coverage` 给出选择级覆盖剪枝（可选接口）。 */
class ScriptedProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = 14;
  readonly tilingScheme = 'geographic' as const;
  readonly meshes = new Map<string, TerrainMeshData>();
  coverage: ((z: number, x: number, y: number) => boolean) | null = null;

  async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
    return this.meshes.get(`${z}/${x}/${y}`) ?? null;
  }

  getTileDataAvailable(z: number, x: number, y: number): boolean {
    return this.meshes.has(`${z}/${x}/${y}`);
  }

  // 三值语义：没给 coverage 时返回 true（= 不剪枝），给了就按它剪。
  isTileInCoverage(z: number, x: number, y: number): boolean {
    return this.coverage === null ? true : this.coverage(z, x, y);
  }

  destroy(): void { /* nothing */ }
}

/**
 * n×n 规则网格 mesh（无裙边）：顶点均匀铺满整块瓦片，高度由 heightFn 给出，
 * 位置按引擎约定（归一化 ECEF，高度折入模长）。
 */
function gridMesh(
  z: number,
  x: number,
  y: number,
  heightFn: (lon: number, lat: number) => number,
  n: number
): TerrainMeshData {
  return partialGridMesh(z, x, y, heightFn, n, 1);
}

/**
 * n×n 规则网格 mesh，但顶点只铺在瓦片**西侧** `lonFraction`（0–1）的经度范围
 * 内：瓦片其余部分的点在 bounds 之内、却在网格三角形之外（`_sampleMeshHeight`
 * 对它们返回 null）。`lonFraction` = 1 即铺满整块。
 */
function partialGridMesh(
  z: number,
  x: number,
  y: number,
  heightFn: (lon: number, lat: number) => number,
  n: number,
  lonFraction: number
): TerrainMeshData {
  const b = geographicTileBounds(z, x, y);
  const positions = new Float32Array(n * n * 3);
  const tmp: [number, number, number] = [0, 0, 0];
  let minH = Infinity;
  let maxH = -Infinity;
  for (let iy = 0; iy < n; iy++) {
    for (let ix = 0; ix < n; ix++) {
      const lon = b.west + (ix / (n - 1)) * (b.east - b.west) * lonFraction;
      const lat = b.south + (iy / (n - 1)) * (b.north - b.south);
      const h = heightFn(lon, lat);
      ecefFromLonLatHeight(lon, lat, h, tmp);
      const i = (iy * n + ix) * 3;
      positions[i] = tmp[0];
      positions[i + 1] = tmp[1];
      positions[i + 2] = tmp[2];
      minH = Math.min(minH, h);
      maxH = Math.max(maxH, h);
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
  return { positions, indices, minHeight: minH, maxHeight: maxH, center: [0, 0, 0] };
}

// ── 场景 ─────────────────────────────────────────────────────────────────────
const COARSE = { z: 6, x: 103, y: 43 };
const FINE   = { z: 10, x: 1656, y: 696 };
/** 远离 COARSE 的一块 z10（约 100.1°E / 19.9°N）：(d) 里灌进缓存、但不在渲染集。 */
const FAR    = { z: 10, x: 1593, y: 625 };

const H_NEAR = 0.01 * SEMI_MAJOR;
const H_MID  = 0.12 * SEMI_MAJOR;
const H_FAR  = 0.5 * SEMI_MAJOR;

function key(t: { z: number; x: number; y: number }): string {
  return `${t.z}/${t.x}/${t.y}`;
}

const fineBounds = geographicTileBounds(FINE.z, FINE.x, FINE.y);
/** FINE 中心（近 / 中 / 远三个机位的天底点，也是主要采样点）。 */
const P = {
  lon: (fineBounds.west + fineBounds.east) / 2,
  lat: (fineBounds.south + fineBounds.north) / 2,
};

/** `tile` 是 (z, x, y) 的祖先或后代（含自身）。 */
function within(tile: { z: number; x: number; y: number }, z: number, x: number, y: number): boolean {
  if (z < tile.z) return (tile.x >> (tile.z - z)) === x && (tile.y >> (tile.z - z)) === y;
  return (x >> (z - tile.z)) === tile.x && (y >> (z - tile.z)) === tile.y;
}

/** 覆盖 = `tile` 及其全部后代 + 它的祖先链（祖先必须放行，DFS 才下得去）。 */
const subtreeOf = (tile: { z: number; x: number; y: number }) =>
  (z: number, x: number, y: number): boolean => within(tile, z, x, y);

/** 覆盖 = 只有 `tile` 的祖先链 + 它自己（没有兄弟 / 其它后代）。 */
const chainOf = (tile: { z: number; x: number; y: number }) =>
  (z: number, x: number, y: number): boolean =>
    z <= tile.z && (tile.x >> (tile.z - z)) === x && (tile.y >> (tile.z - z)) === y;

function findTile(layer: TerrainLayer, t: { z: number; x: number; y: number }) {
  return layer.renderTiles.find(r => r.z === t.z && r.x === t.x && r.y === t.y);
}

/**
 * 渲染集成员键（字符串字典序：`'10/…'` 排在 `'6/…'` 前，即 [FINE, COARSE]）。
 */
function sortedKeys(layer: TerrainLayer): string[] {
  return layer.renderTiles.map(t => key(t)).sort();
}

/** 白盒：LRU 缓存的键迭代顺序（Map 插入顺序 = 新旧程度，末尾是最近使用）。 */
function lruOrder(layer: TerrainLayer): string[] {
  return Array.from((layer as unknown as { _meshes: Map<string, unknown> })._meshes.keys());
}

/** 断言 `call()` ≈ expected（米，容差 HEIGHT_TOLERANCE_M）。 */
function expectHeight(actual: number, expected: number, tag: string): void {
  expect(Math.abs(actual - expected), tag).toBeLessThan(HEIGHT_TOLERANCE_M);
}

/** `ensureRegion` 的 bounds：恰好覆盖一块瓦片（东 / 北边界取 floor 会把边界点归入下一块，须内缩）。 */
function insetBounds(t: { z: number; x: number; y: number }): { west: number; south: number; east: number; north: number } {
  const b = geographicTileBounds(t.z, t.x, t.y);
  const EPS = 1e-9;
  return { west: b.west, south: b.south, east: b.east - EPS, north: b.north - EPS };
}

/**
 * 建层：COARSE 整块高 100 m，FINE 高 `hFine`，最高层 z10，选择限制在 `coverage` 内。
 * SSE 阈值取 2.0（机位高度按它标定，见文件头）；`logCapacity` = 渲染集变化日志
 * 容量（可选，只给 (j) 的淘汰用例）。返回相机 / update / 泵帧工具。
 */
function makeLayer(
  hFine: number,
  coverage: (z: number, x: number, y: number) => boolean,
  logCapacity?: number
) {
  const provider = new ScriptedProvider();
  provider.meshes.set(key(COARSE), gridMesh(COARSE.z, COARSE.x, COARSE.y, () => 100, 5));
  provider.meshes.set(key(FINE), gridMesh(FINE.z, FINE.x, FINE.y, () => hFine, 5));
  provider.coverage = coverage;

  const layer = new TerrainLayer({
    provider,
    maximumLevel: 10,
    maximumScreenSpaceError: 2.0,
    ...(logCapacity !== undefined ? { renderChangeLogCapacity: logCapacity } : {}),
  });
  const camera = new Camera();
  const update = (): void => layer.update(camera, 1080);

  /** 泵 `frames` 帧：每帧 update 前先冲刷 microtask（上一帧发起的请求在下一帧之前落地）。 */
  const pump = async (frames: number): Promise<void> => {
    for (let f = 0; f < frames; f++) {
      await new Promise(resolve => setTimeout(resolve, 0));
      update();
    }
  };
  const look = (lon: number, lat: number, height: number): void => {
    camera.setView({ destination: { lon, lat, height } });
  };
  /** 近景泵到「渲染集 = FINE 自己的网格 + COARSE 回退」就位，再稳几帧。 */
  const settleNear = async (): Promise<void> => {
    look(P.lon, P.lat, H_NEAR);
    await vi.waitFor(() => {
      update();
      expect(findTile(layer, FINE)).toBeDefined();
      expect(findTile(layer, COARSE)).toBeDefined();
    }, { timeout: 5000 });
    await pump(6);
  };
  /** 拉到 MID：选择停在 z8，FINE 离开渲染集（退出侧滞回 3 帧后生效），COARSE 作为回退图元留下。 */
  const settleMid = async (): Promise<void> => {
    look(P.lon, P.lat, H_MID);
    await pump(8);
  };

  return { layer, provider, update, pump, look, settleNear, settleMid };
}

// ── (a)(b) 按被渲染的面取高 ─────────────────────────────────────────────────

describe('sampleRenderedHeight：按被渲染的地形面取高', () => {
  it('(a) 缓存里有 z10 细网格、渲染集只剩 z6 回退图元 → 取 z6 的高；sampleHeight 仍取最细的', async () => {
    const { layer, settleNear, settleMid } = makeLayer(0, subtreeOf(COARSE));
    await settleNear();
    // 近景：FINE 自己的网格与 COARSE 回退同时在画，粗面（100）高于细面（0）→ 取粗面
    expect(sortedKeys(layer)).toEqual([key(FINE), key(COARSE)]);
    expectHeight(layer.sampleRenderedHeight(P.lon, P.lat), 100, '近景：粗高细低取粗');

    await settleMid();
    // FINE 不再被选中、已离开渲染集，但网格还在缓存里
    expect(sortedKeys(layer)).toEqual([key(COARSE)]);
    expect(findTile(layer, COARSE)!.ancestorLevels).toBe(2); // z8 → z6：作为回退图元在画
    expect(layer.getMesh(FINE.z, FINE.x, FINE.y)).not.toBeNull();

    expectHeight(layer.sampleRenderedHeight(P.lon, P.lat), 100, '被渲染面');
    expectHeight(layer.sampleHeight(P.lon, P.lat), 0, '缓存里最细的一级');
  });

  it('(b) 渲染集同时含 z6 与 z10、细面更高 → 取细面（最大值）', async () => {
    const { layer, settleNear } = makeLayer(130, subtreeOf(COARSE));
    await settleNear();
    expect(sortedKeys(layer)).toEqual([key(FINE), key(COARSE)]);
    expectHeight(layer.sampleRenderedHeight(P.lon, P.lat), 130, '细高粗低取细');
    expectHeight(layer.sampleHeight(P.lon, P.lat), 130, '缓存里最细的一级');
  });

  it('(g) 点在细图元 bounds 内却落在其网格三角形外：未命中不是 0，不参与取最大', async () => {
    // FINE 的网格只铺在西半块（高 0），东半块的点在它的 bounds 内、三角形外；
    // COARSE 整块高 −50。东半块的点被渲染的面只有 COARSE → −50。若把 FINE 的
    // 未命中当成高程 0，max(0, −50) 会错误地得到 0。
    const provider = new ScriptedProvider();
    provider.meshes.set(key(COARSE), gridMesh(COARSE.z, COARSE.x, COARSE.y, () => -50, 5));
    provider.meshes.set(key(FINE), partialGridMesh(FINE.z, FINE.x, FINE.y, () => 0, 3, 0.5));
    provider.coverage = subtreeOf(COARSE);
    const layer = new TerrainLayer({ provider, maximumLevel: 10, maximumScreenSpaceError: 2.0 });
    const camera = new Camera();
    const update = (): void => layer.update(camera, 1080);

    camera.setView({ destination: { lon: P.lon, lat: P.lat, height: H_NEAR } });
    await vi.waitFor(() => {
      update();
      expect(sortedKeys(layer)).toEqual([key(FINE), key(COARSE)]);
    }, { timeout: 5000 });

    // 两个采样点同纬度（瓦片南北 40% 处，避开网格顶点所在行）；东点在经度 75%
    // 处（网格只铺到 50%），西点在 20% 处（网格内、避开顶点所在列 25%）。
    const lonSpan = fineBounds.east - fineBounds.west;
    const latSpan = fineBounds.north - fineBounds.south;
    const sampleLat = fineBounds.south + 0.4 * latSpan;
    const eastOfSplit = { lon: fineBounds.west + 0.75 * lonSpan, lat: sampleLat };
    const westOfSplit = { lon: fineBounds.west + 0.2 * lonSpan, lat: sampleLat };
    // 对照：这一点在 FINE 上确实没命中（sampleHeight 对 bounds 内、三角形外的点返回 0）
    expect(layer.sampleHeight(eastOfSplit.lon, eastOfSplit.lat)).toBe(0);
    expectHeight(layer.sampleRenderedHeight(eastOfSplit.lon, eastOfSplit.lat), -50, '只用命中的粗面');
    // 西半块在 FINE 网格上：细面（0）高于粗面（−50）→ 0
    expectHeight(layer.sampleRenderedHeight(westOfSplit.lon, westOfSplit.lat), 0, '细面命中时照常取最大');
  });
});

// ── (c)(d) 没有命中渲染图元时退回 sampleHeight ───────────────────────────────

describe('sampleRenderedHeight：没有渲染图元命中时退回 sampleHeight', () => {
  it('(c) 渲染集为空（没跑过 update / 跑过但没有成员 / 已销毁）→ 等于 sampleHeight', async () => {
    const { layer, look, update } = makeLayer(130, subtreeOf(COARSE));
    // 不走视锥选择，只把 FINE 的网格灌进缓存：渲染集保持为空。
    await layer.ensureRegion(insetBounds(FINE), FINE.z);
    expect(sortedKeys(layer)).toEqual([]);
    const sampled = layer.sampleHeight(P.lon, P.lat);
    expectHeight(sampled, 130, '前置：细网格已在缓存');
    expect(layer.sampleRenderedHeight(P.lon, P.lat)).toBe(sampled);

    // 跑过 update，但视域里没有任何可用网格（看向覆盖之外的几内亚湾）→ 渲染集仍空。
    look(0, 0, H_NEAR);
    update();
    expect(sortedKeys(layer)).toEqual([]);
    expect(layer.sampleRenderedHeight(P.lon, P.lat)).toBe(sampled);

    layer.destroy();
    expect(sortedKeys(layer)).toEqual([]);
    expect(layer.sampleRenderedHeight(P.lon, P.lat)).toBe(0); // 与 sampleHeight 的销毁语义一致
  });

  it('(d) 点在所有渲染图元范围之外 → 退回 sampleHeight 的值', async () => {
    const { layer, provider, settleNear, settleMid } = makeLayer(0, subtreeOf(COARSE));
    await settleNear();
    await settleMid();
    expect(sortedKeys(layer)).toEqual([key(COARSE)]);

    // 缓存里另灌一块不在渲染集里的网格（高 777），采样点取在它里面。
    provider.meshes.set(key(FAR), gridMesh(FAR.z, FAR.x, FAR.y, () => 777, 5));
    await layer.ensureRegion(insetBounds(FAR), FAR.z);
    const farBounds = geographicTileBounds(FAR.z, FAR.x, FAR.y);
    const q = { lon: (farBounds.west + farBounds.east) / 2, lat: (farBounds.south + farBounds.north) / 2 };
    const sampled = layer.sampleHeight(q.lon, q.lat);
    expectHeight(sampled, 777, '前置：远处的网格已在缓存');
    expect(layer.sampleRenderedHeight(q.lon, q.lat)).toBe(sampled);
  });
});

// ── (e) renderSetVersion ─────────────────────────────────────────────────────

describe('renderSetVersion：渲染集成员集合每变化一次 +1', () => {
  it('成员不变不递增；成员新增 / 移除 / 清空各 +1；只换 ancestorLevels 不算成员变化', async () => {
    const { layer, update, pump, look } = makeLayer(0, subtreeOf(COARSE));
    expect(layer.renderSetVersion).toBe(0);

    look(P.lon, P.lat, H_NEAR);
    update(); // 首帧：请求刚发起（网格在其后的 microtask 落地），本帧渲染集为空
    expect(sortedKeys(layer)).toEqual([]);
    expect(layer.renderSetVersion).toBe(0); // 空 → 空：不算变化

    await vi.waitFor(() => {
      update();
      expect(sortedKeys(layer)).toHaveLength(2);
    }, { timeout: 5000 });
    expect(layer.renderSetVersion).toBe(1); // 成员新增：空 → {FINE, COARSE}
    await pump(10);
    expect(layer.renderSetVersion).toBe(1); // 机位不动：每帧都重建渲染集，成员相同 → 不递增

    look(P.lon, P.lat, H_MID); // 拉远：FINE 不再被选中，滞回 3 帧后离开
    await pump(8);
    expect(sortedKeys(layer)).toEqual([key(COARSE)]);
    expect(layer.renderSetVersion).toBe(2); // 成员移除：恰好 +1
    await pump(10);
    expect(layer.renderSetVersion).toBe(2);

    expect(findTile(layer, COARSE)!.ancestorLevels).toBe(2);
    look(P.lon, P.lat, H_FAR); // 再拉远：选择停在 z6，COARSE 从回退图元变成画自己的网格
    await pump(8);
    expect(sortedKeys(layer)).toEqual([key(COARSE)]);
    expect(findTile(layer, COARSE)!.ancestorLevels).toBe(0);
    expect(layer.renderSetVersion).toBe(2); // 键集合相同：只换 ancestorLevels 不算成员变化

    layer.destroy();
    expect(sortedKeys(layer)).toEqual([]);
    expect(layer.renderSetVersion).toBe(3); // 清空递增
  });

  it('换层级：同一次 update 里 z10 换成 z6（一出一进）→ 只 +1', async () => {
    // 覆盖只含 FINE 的祖先链：近景只选中 FINE 自己，渲染集里没有 COARSE。
    const { layer, update, pump, look } = makeLayer(130, chainOf(FINE));
    look(P.lon, P.lat, H_NEAR);
    await vi.waitFor(() => {
      update();
      expect(sortedKeys(layer)).toEqual([key(FINE)]);
    }, { timeout: 5000 });
    await pump(6);
    expect(sortedKeys(layer)).toEqual([key(FINE)]);
    const before = layer.renderSetVersion;
    expect(before).toBe(1);

    // 拉到 MID：选择停在 z8，该块没网格 → 回退到 COARSE。FINE 的退出与 COARSE 的
    // 进入都从这一帧开始数滞回帧，第 3 帧同帧生效 → 成员集合只变化一次。
    look(P.lon, P.lat, H_MID);
    await pump(8);
    expect(sortedKeys(layer)).toEqual([key(COARSE)]);
    expect(findTile(layer, COARSE)!.ancestorLevels).toBe(2);
    expect(layer.renderSetVersion).toBe(before + 1);
  });
});

// ── (h)–(k) renderChangesSince ──────────────────────────────────────────────

describe('renderChangesSince：每次成员变化涉及到的瓦片范围', () => {
  /** 白盒：渲染集变化日志的条数。 */
  const logLength = (layer: TerrainLayer): number =>
    (layer as unknown as { _renderChanges: unknown[] })._renderChanges.length;

  /** 范围数组按「west,south,east,north」字符串排序后比较（不依赖收集顺序）。 */
  const normalise = (bounds: readonly { west: number; south: number; east: number; north: number }[]): string[] =>
    bounds.map(b => `${b.west},${b.south},${b.east},${b.north}`).sort();
  const boundsOf = (tiles: readonly { z: number; x: number; y: number }[]): string[] =>
    normalise(tiles.map(t => geographicTileBounds(t.z, t.x, t.y)));

  it('(h) 第一次从空到有：renderChangesSince(0) 含全部新成员的范围；renderChangesSince(当前版本) 为空', async () => {
    const { layer, update, look } = makeLayer(130, subtreeOf(COARSE));
    expect(layer.renderChangesSince(0)).toEqual([]); // 还没有任何变化：当前版本就是 0

    look(P.lon, P.lat, H_NEAR);
    update(); // 首帧请求刚发起：渲染集为空，不记
    await vi.waitFor(() => {
      update();
      expect(sortedKeys(layer)).toHaveLength(2);
    }, { timeout: 5000 });
    expect(layer.renderSetVersion).toBe(1);
    expect(logLength(layer)).toBe(1);
    const since0 = layer.renderChangesSince(0);
    if (since0 === null) throw new Error('首次成员变化应留下范围记录');
    expect(normalise(since0)).toEqual(boundsOf([FINE, COARSE]));
    expect(layer.renderChangesSince(1)).toEqual([]); // sinceVersion = 当前版本 → 空
    expect(layer.renderChangesSince(layer.renderSetVersion)).toEqual([]);
  });

  it('(i) 成员不变 → 版本不变、日志不增；换一块（移出一块 + 加入一块）→ 版本 +1，范围恰是那两块', async () => {
    const { layer, update, pump, look } = makeLayer(130, chainOf(FINE));
    look(P.lon, P.lat, H_NEAR);
    await vi.waitFor(() => {
      update();
      expect(sortedKeys(layer)).toEqual([key(FINE)]);
    }, { timeout: 5000 });
    await pump(6);
    expect(layer.renderSetVersion).toBe(1); // 空 → {FINE}
    expect(logLength(layer)).toBe(1);

    await pump(6); // 机位不动：成员不变
    expect(layer.renderSetVersion).toBe(1);
    expect(logLength(layer)).toBe(1);

    // 拉到 MID：同一次 update 里 FINE 移出、COARSE 进入 → 只记一条，范围 = 那两块
    look(P.lon, P.lat, H_MID);
    await pump(8);
    expect(sortedKeys(layer)).toEqual([key(COARSE)]);
    expect(layer.renderSetVersion).toBe(2);
    expect(logLength(layer)).toBe(2);
    const since1 = layer.renderChangesSince(1);
    if (since1 === null) throw new Error('一出一进应留下两块的范围');
    expect(normalise(since1)).toEqual(boundsOf([COARSE, FINE]));
    // 自 0 以来：首次进入的 FINE + 本次一出一进（FINE 再出现一次 = 它被移出）
    expect(normalise(layer.renderChangesSince(0) ?? [])).toEqual(boundsOf([FINE, COARSE, FINE]));
    expect(layer.renderChangesSince(2)).toEqual([]);

    await pump(6);
    expect(layer.renderSetVersion).toBe(2);
    expect(logLength(layer)).toBe(2);
  });

  it('(j) 日志容量：超过容量的变化被淘汰后，renderChangesSince(被淘汰的版本) = null；仍在日志内的照常合并', async () => {
    const { layer, update, pump, look } = makeLayer(130, chainOf(FINE), 2);
    look(P.lon, P.lat, H_NEAR);
    await vi.waitFor(() => { // v1：空 → {FINE}
      update();
      expect(sortedKeys(layer)).toEqual([key(FINE)]);
    }, { timeout: 5000 });
    await pump(6);
    look(P.lon, P.lat, H_MID); // v2：{FINE} → {COARSE}
    await pump(8);
    expect(sortedKeys(layer)).toEqual([key(COARSE)]);
    look(P.lon, P.lat, H_NEAR); // v3：{COARSE} → {FINE}
    await pump(8);
    expect(sortedKeys(layer)).toEqual([key(FINE)]);
    expect(layer.renderSetVersion).toBe(3);
    expect(logLength(layer)).toBe(2); // 容量 2：只剩 v2、v3

    expect(layer.renderChangesSince(0)).toBeNull(); // v1 已淘汰：无法断定「自 0 以来」
    expect(layer.renderChangesSince(1)).not.toBeNull(); // v1 恰在最早保留条目（v2）之前
    expect(normalise(layer.renderChangesSince(1) ?? [])).toEqual(
      boundsOf([COARSE, FINE, FINE, COARSE])
    );
    expect(normalise(layer.renderChangesSince(2) ?? [])).toEqual(boundsOf([FINE, COARSE]));
    expect(layer.renderChangesSince(3)).toEqual([]);
  });

  it('(k) 清空（destroy）→ 版本 +1，记一条全球范围的变化', async () => {
    const { layer, update, look } = makeLayer(130, subtreeOf(COARSE));
    look(P.lon, P.lat, H_NEAR);
    await vi.waitFor(() => {
      update();
      expect(sortedKeys(layer)).toHaveLength(2);
    }, { timeout: 5000 });
    const before = layer.renderSetVersion;

    layer.destroy();
    expect(layer.renderSetVersion).toBe(before + 1);
    expect(layer.renderChangesSince(before)).toEqual([{ west: -180, south: -90, east: 180, north: 90 }]);
    expect(layer.renderChangesSince(layer.renderSetVersion)).toEqual([]);
  });

  it('sinceVersion 为负 / 非有限 / 大于当前版本（不是本层给过的版本号）→ null', () => {
    const { layer } = makeLayer(130, subtreeOf(COARSE));
    expect(layer.renderChangesSince(-1)).toBeNull();
    expect(layer.renderChangesSince(Number.NaN)).toBeNull();
    expect(layer.renderChangesSince(Number.POSITIVE_INFINITY)).toBeNull();
    expect(layer.renderChangesSince(1)).toBeNull(); // 当前版本 0
  });
});

// ── (f) LRU ──────────────────────────────────────────────────────────────────

describe('sampleRenderedHeight：采样不改变 LRU 顺序', () => {
  it('命中渲染图元时不 _touch；对照 sampleHeight 会把它采到的细瓦片移到最近使用端', async () => {
    const { layer, settleNear, settleMid } = makeLayer(0, subtreeOf(COARSE));
    await settleNear();
    await settleMid();
    expect(sortedKeys(layer)).toEqual([key(COARSE)]);

    // `_buildRenderSet` 每帧 touch 回退祖先 → COARSE 在最近使用端；FINE 自从
    // 离开渲染集后没再被 touch。
    const before = lruOrder(layer);
    expect(before).toEqual([key(FINE), key(COARSE)]);

    layer.sampleRenderedHeight(P.lon, P.lat); // 命中渲染图元 COARSE
    expect(lruOrder(layer)).toEqual(before);

    // 对照：sampleHeight 采到最细的 FINE 并 touch 它 → FINE 移到末尾。说明这个
    // 观察法看得出顺序变化，上一条断言不是因为观察不到而通过。
    layer.sampleHeight(P.lon, P.lat);
    expect(lruOrder(layer)).toEqual([key(COARSE), key(FINE)]);
  });
});

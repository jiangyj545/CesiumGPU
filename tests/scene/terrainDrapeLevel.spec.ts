import { describe, expect, it, vi } from 'vitest';
import {
  DRAPE_LEVEL_HYSTERESIS_FRAMES,
  DEFAULT_TERRAIN_DRAPE_SSE,
  Globe,
  MAX_DRAPE_LEVEL_DELTA,
  drapeLevel,
  drapeRequestTarget,
  drapeSubTiles,
  mercatorDrapingKey,
  terrainDrapingSegments,
  trackDrapeLevel,
  type DrapeGeoRect,
} from '../../src/scene/Globe';
import { ImageryLayer } from '../../src/imagery/ImageryLayer';
import { Camera } from '../../src/scene/Camera';
import { TileKey } from '../../src/imagery/TileKey';
import { geographicTileBounds, webmercatorTileBounds } from '../../src/terrain/TerrainProvider';
import type { ImageryProvider } from '../../src/imagery/ImageryProvider';

/**
 * 地形多纹理披覆的层级规则（2026-11-28，设计文档 §5.1）：
 *   L = clamp(L_sse, z, z + 2)，L_sse = 影像层同一 SSE 公式在瓦片中心、阈值
 *   Globe.terrainDrapingScreenSpaceError（缺省 0.5 像素/纹素）下的叶子层级。
 * 子瓦片 = L 级下与地形矩形相交的 mercator 瓦片：webmercator 地形 1:1 对齐时恒为
 * 1 / 4 / 16 张；geographic 地形（第二步）按矩形实交枚举——整块用 geographicTileBounds，
 * 跨行界的块按 terrainDrapingSegments 的 #n / #s 段矩形各自枚举。层级切换加 2 帧滞回。
 * 请求目标按「父块未驻留不请求子块」折算。
 *
 * node 环境无 WebGPU：纯函数 + ImageryLayer 的选层公式对账（ImageryLayer 构造不触 GPU）。
 */

/** 与 mercatorDrapingRef 同式的 mercator v（0 = 北极，1 = 南极），测试侧独立复算。 */
function mercV(latDeg: number): number {
  return (1 - Math.log(Math.tan(Math.PI / 4 + (latDeg * Math.PI / 180) / 2)) / Math.PI) / 2;
}

describe('drapeLevel：L = clamp(L_sse, z, z + 2)', () => {
  it('webmercator z12 地形在不同 SSE 层级下落在 z / z+1 / z+2；更粗的 L_sse 抬回 z、更细的封顶 z+2', () => {
    expect(MAX_DRAPE_LEVEL_DELTA).toBe(2);
    // 远场：影像层想停在比地形还粗的层级 → 没有子瓦片能盖住整块，抬回 z（只贴 1 张）
    expect(drapeLevel(8, 12)).toBe(12);
    expect(drapeLevel(11, 12)).toBe(12);
    expect(drapeLevel(12, 12)).toBe(12);
    // 近场：+1 / +2
    expect(drapeLevel(13, 12)).toBe(13);
    expect(drapeLevel(14, 12)).toBe(14);
    // 更细：封顶 z+2（16 张 = WebGPU 片元阶段采样纹理默认上限）
    expect(drapeLevel(15, 12)).toBe(14);
    expect(drapeLevel(18, 12)).toBe(14);
    // 非有限输入落回自身层级（不产生 NaN 层级）
    expect(drapeLevel(NaN, 12)).toBe(12);
    expect(drapeLevel(Number.POSITIVE_INFINITY, 12)).toBe(12);
  });
});

describe('drapeSubTiles：L 级下与地形矩形相交的 mercator 瓦片', () => {
  const z = 12;
  const x = 3322;
  const y = 1676; // 湖北一带（约 112°E / 31°N）
  const rect = webmercatorTileBounds(z, x, y);

  it('webmercator 1:1：L = z / z+1 / z+2 → 子瓦片数恒为 1 / 4 / 16，恰为该瓦片的子孙', () => {
    for (const delta of [0, 1, 2]) {
      const grid = drapeSubTiles(rect, z + delta);
      expect(grid.level, `delta=${delta}`).toBe(z + delta);
      expect(grid.tiles, `delta=${delta}`).toHaveLength(4 ** delta);
      expect(grid.nx).toBe(2 ** delta);
      expect(grid.ny).toBe(2 ** delta);
      expect(grid.baseX).toBe(x << delta);
      expect(grid.baseY).toBe(y << delta);
      // 行主序、从西北角起：每张都是本瓦片的子孙
      grid.tiles.forEach((tile, i) => {
        const ix = i % grid.nx;
        const iy = Math.floor(i / grid.nx);
        expect([tile.level, tile.x, tile.y]).toEqual([z + delta, (x << delta) + ix, (y << delta) + iy]);
        // 往上 delta 级正是本地形瓦片
        expect((tile.x >> delta) === x && (tile.y >> delta) === y).toBe(true);
      });
      // 地形矩形在 L 级瓦片单位下 = 以基点为原点的 nx × ny 方块
      expect(grid.rect.u0).toBeCloseTo(0, 9);
      expect(grid.rect.v0).toBeCloseTo(0, 9);
      expect(grid.rect.u1).toBeCloseTo(grid.nx, 9);
      expect(grid.rect.v1).toBeCloseTo(grid.ny, 9);
    }
  });

  it('L > z+2 也只有 16 张：张数 > 16 时自动降一级重枚举', () => {
    const grid = drapeSubTiles(rect, z + 3);
    expect(grid.level).toBe(z + 2);
    expect(grid.tiles).toHaveLength(16);
  });

  it('每张子瓦片都真的与地形矩形相交（并集盖住整块；不漏不重）', () => {
    const grid = drapeSubTiles(rect, z + 2);
    const seen = new Set<string>();
    for (const tile of grid.tiles) {
      expect(seen.has(tile.key)).toBe(false);
      seen.add(tile.key);
      const r = webmercatorTileBounds(tile.level, tile.x, tile.y);
      expect(r.west).toBeGreaterThanOrEqual(rect.west - 1e-9);
      expect(r.east).toBeLessThanOrEqual(rect.east + 1e-9);
      expect(r.south).toBeGreaterThanOrEqual(rect.south - 1e-9);
      expect(r.north).toBeLessThanOrEqual(rect.north + 1e-9);
    }
    // 面积（mercator 单位）之和 = 地形矩形面积
    const n = 2 ** (z + 2);
    const area = (r: ReturnType<typeof webmercatorTileBounds>) =>
      ((r.east - r.west) / 360) * (mercV(r.south) - mercV(r.north));
    const total = grid.tiles.reduce((s, t) => s + area(webmercatorTileBounds(t.level, t.x, t.y)), 0);
    expect(total).toBeCloseTo(area(rect), 12);
    expect(total * n * n).toBeCloseTo(16, 9);
  });

  it('geographic 矩形（第二步用）：31°N 的 z12 地理块 L12–L14 都 ≤ 16 张，经度方向与 mercator 列界对齐', () => {
    // 湖北一带的 geographic z12 块（cols = 2^13、rows = 2^12，south-up）
    const cols = 2 ** 13;
    const rows = 2 ** 12;
    const gx = Math.floor(((112 + 180) / 360) * cols);
    const gy = Math.floor(((31 + 90) / 180) * rows);
    const geo = geographicTileBounds(12, gx, gy);
    let previous = 0;
    // 列数：地理列宽 = mercator L13 列宽 → L12 半列（1 张）、L13 一列（1 张）、L14 两列（2 张）
    const expectedNx: Record<number, number> = { 12: 1, 13: 1, 14: 2 };
    for (const L of [12, 13, 14]) {
      const grid = drapeSubTiles(geo, L);
      expect(grid.level).toBe(L);
      expect(grid.tiles.length).toBeGreaterThan(0);
      expect(grid.tiles.length).toBeLessThanOrEqual(16);
      expect(grid.tiles.length).toBeGreaterThanOrEqual(previous);
      previous = grid.tiles.length;
      expect(grid.nx, `L${L} 列数`).toBe(expectedNx[L]);
      expect(grid.tiles.length).toBe(grid.nx * grid.ny);
    }
    // 两块地理块拼成的矩形（2 倍宽）：L15 原始张数 > 16 → 逐级下降重枚举，
    // 停在首个 ≤ 16 张的层级（与用同一套行列公式独立算出的层级一致）
    const wide = { west: geo.west, east: geo.west + 2 * (geo.east - geo.west), south: geo.south, north: geo.north };
    const EPS = 1e-6;
    const rawCount = (L: number): number => {
      const n = 2 ** L;
      const nx = Math.floor(((wide.east + 180) / 360) * n - EPS) - Math.floor(((wide.west + 180) / 360) * n + EPS) + 1;
      const ny = Math.floor(mercV(wide.south) * n - EPS) - Math.floor(mercV(wide.north) * n + EPS) + 1;
      return nx * ny;
    };
    expect(rawCount(15)).toBeGreaterThan(16); // 前置：L15 确实超限
    const expectedLevel = [15, 14, 13, 12].find((L) => rawCount(L) <= 16);
    expect(expectedLevel).toBeDefined();
    if (expectedLevel === undefined) return;
    expect(expectedLevel).toBeLessThan(15);
    const reduced = drapeSubTiles(wide, 15);
    expect(reduced.level).toBe(expectedLevel);
    expect(reduced.tiles).toEqual(drapeSubTiles(wide, expectedLevel).tiles);
    expect(reduced.tiles.length).toBe(rawCount(expectedLevel));
    // 不超限时层级原样保留
    expect(drapeSubTiles(wide, 12).level).toBe(12);
    expect(drapeSubTiles(wide, 12).tiles).toHaveLength(rawCount(12));
  });

  it('经度往返的浮点残差不会被当成跨界（边界恰在瓦片边上时张数不变）', () => {
    // 顶行 / 末行 / 末列：v 在 0 / 1 附近、u 在 1 附近，eps 守卫不能把它们推到网格外
    const topRow = drapeSubTiles(webmercatorTileBounds(6, 0, 0), 8);
    expect(topRow.tiles).toHaveLength(16);
    expect(topRow.baseX).toBe(0);
    expect(topRow.baseY).toBe(0);
    const lastCol = drapeSubTiles(webmercatorTileBounds(6, 63, 32), 8);
    expect(lastCol.tiles).toHaveLength(16);
    expect(lastCol.baseX).toBe(252);
    for (const tile of lastCol.tiles) expect(tile.x).toBeLessThan(256);
  });
});

describe('geographic 拆段矩形（第二步）：31°N 跨 mercator 行界的 z12 地理块，整块与 #n / #s 段各自枚举', () => {
  // 湖北一带的 geographic z12 块（cols = 2^13、rows = 2^12，south-up）；沿行找一个恰好
  // 跨 1 条 mercator 行界的（第十案闸门：|lat|≤60° 的块最多跨 1 条）→ terrainDrapingSegments 给 2 段
  const Z = 12;
  const gx = Math.floor(((112 + 180) / 360) * 2 ** 13);
  const gy0 = Math.floor(((31 + 90) / 180) * 2 ** 12);
  const straddler = Array.from({ length: 17 }, (_, i) => gy0 - 8 + i)
    .map((gy) => ({ gy, segs: terrainDrapingSegments(Z, gx, gy) }))
    .find((c) => c.segs.length === 2);
  if (straddler === undefined) throw new Error('31°N 一带应存在跨 1 条 mercator 行界的 z12 地理块');
  const whole = geographicTileBounds(Z, gx, straddler.gy);
  const [north, south] = straddler.segs;
  const rectOf = (seg: typeof north): DrapeGeoRect => ({ west: whole.west, east: whole.east, south: seg.south, north: seg.north });

  it('段的矩形 = 块的经度范围 × 段纬度范围，南北段以行界相接', () => {
    expect(north.id).toBe('n');
    expect(south.id).toBe('s');
    expect(rectOf(north)).toEqual({ west: whole.west, east: whole.east, south: north.splitLat, north: whole.north });
    expect(rectOf(south)).toEqual({ west: whole.west, east: whole.east, south: whole.south, north: north.splitLat });
    expect(north.splitLat).toBeGreaterThan(whole.south);
    expect(north.splitLat).toBeLessThan(whole.north);
  });

  it('整块子瓦片数 L12 / L13 / L14 = 1–2 / 2–3 / 6–8（跨行块 L12 恰 2 张）；L15 > 16 张 → 上限 16 时可到 L14', () => {
    const l12 = drapeSubTiles(whole, 12);
    const l13 = drapeSubTiles(whole, 13);
    const l14 = drapeSubTiles(whole, 14);
    expect(l12.tiles.length).toBe(2); // 跨 1 条行界：上下各 1 张
    expect(l13.tiles.length).toBeGreaterThanOrEqual(2);
    expect(l13.tiles.length).toBeLessThanOrEqual(3);
    expect(l14.tiles.length).toBeGreaterThanOrEqual(6);
    expect(l14.tiles.length).toBeLessThanOrEqual(8);
    // 列界对齐：地理列 = 半个 L12 列 → L12/L13 各 1 列、L14 两列
    expect([l12.nx, l13.nx, l14.nx]).toEqual([1, 1, 2]);
    // L15：4 列 × 5–6 行 = 20–24 张 > 16 → 降一级
    const l15 = drapeSubTiles(whole, 15);
    expect(l15.level).toBe(14);
    expect(l15.tiles).toEqual(l14.tiles);
    expect(drapeLevel(15, Z)).toBe(14); // 层级规则同样封顶在 z+2 = 14
    expect(drapeLevel(18, Z)).toBe(14);
  });

  it('拆段后每段各自枚举：两段的子瓦片互不重叠、并集 = 整块的子瓦片（L12 / L13 / L14）', () => {
    for (const L of [12, 13, 14]) {
      const w = drapeSubTiles(whole, L).tiles.map((t) => t.key).sort();
      const n = drapeSubTiles(rectOf(north), L).tiles.map((t) => t.key);
      const s = drapeSubTiles(rectOf(south), L).tiles.map((t) => t.key);
      expect(n.length, `L${L} 北段`).toBeGreaterThan(0);
      expect(s.length, `L${L} 南段`).toBeGreaterThan(0);
      expect(n.filter((k) => s.includes(k)), `L${L} 两段不应重叠`).toEqual([]);
      expect([...n, ...s].sort()).toEqual(w);
      // 每段的子瓦片都真的与该段矩形相交（不越到另一段去：行界是 L 级瓦片边）
      for (const [seg, keys] of [[north, n], [south, s]] as const) {
        for (const key of keys) {
          const r = webmercatorTileBounds(...(key.split('/').map(Number) as [number, number, number]));
          if (seg.id === 'n') expect(r.south, `L${L} ${key} 应在行界以北或压线`).toBeGreaterThanOrEqual(north.splitLat - 1e-9);
          else expect(r.north, `L${L} ${key} 应在行界以南或压线`).toBeLessThanOrEqual(north.splitLat + 1e-9);
        }
      }
    }
  });

  it('L_sse 的「瓦片中心」：含矩形中心的 mercator 瓦片（mercatorDrapingKey），整块与各段各取自己的中心', () => {
    const centerOf = (r: DrapeGeoRect) => [(r.west + r.east) / 2, (r.south + r.north) / 2] as const;
    for (const r of [whole, rectOf(north), rectOf(south)]) {
      const [lon, lat] = centerOf(r);
      const key = mercatorDrapingKey(Z, lon, lat);
      expect(key.level).toBe(Z);
      const m = webmercatorTileBounds(key.level, key.x, key.y);
      expect(m.west).toBeLessThanOrEqual(lon);
      expect(m.east).toBeGreaterThan(lon);
      expect(m.south).toBeLessThanOrEqual(lat);
      expect(m.north).toBeGreaterThan(lat);
    }
    // 低于影像树根的地形（z0 / z1 远景）抬到树根层级算
    expect(mercatorDrapingKey(1, 112, 31).level).toBe(2);
  });
});

describe('trackDrapeLevel：层级切换 2 帧滞回', () => {
  it('新层级须连续 2 帧成立才切换；中途变了重新数；相同层级清候选', () => {
    expect(DRAPE_LEVEL_HYSTERESIS_FRAMES).toBe(2);
    const tracker = { level: 12, candidate: 12, candidateFrames: 0 };
    // 第 1 帧：目标 14 ≠ 当前 12 → 只记候选，不切
    expect(trackDrapeLevel(tracker, 14)).toBe(12);
    expect(tracker).toEqual({ level: 12, candidate: 14, candidateFrames: 1 });
    // 第 2 帧：同一候选再次成立 → 切到 14、候选清零
    expect(trackDrapeLevel(tracker, 14)).toBe(14);
    expect(tracker).toEqual({ level: 14, candidate: 14, candidateFrames: 0 });
    // 已在目标层级：恒 14、无候选
    expect(trackDrapeLevel(tracker, 14)).toBe(14);
    expect(tracker.candidateFrames).toBe(0);
    // 中途换目标：候选重置、重新数
    expect(trackDrapeLevel(tracker, 13)).toBe(14);
    expect(trackDrapeLevel(tracker, 12)).toBe(14);
    expect(tracker).toEqual({ level: 14, candidate: 12, candidateFrames: 1 });
    expect(trackDrapeLevel(tracker, 12)).toBe(12);
    // 回到当前层级 → 清候选
    expect(trackDrapeLevel(tracker, 12)).toBe(12);
    expect(tracker).toEqual({ level: 12, candidate: 12, candidateFrames: 0 });
  });
});

describe('drapeRequestTarget：父块未驻留不请求子块（渐进细化）', () => {
  it('父块驻留 → 请求子瓦片自己；父块未驻留 → 上溯到最高的非驻留祖先；都不驻留 → 影像树根', () => {
    const has = (keys: string[]) => ({ has: (key: string) => keys.includes(key) });
    // 12/3322/1676 的孙块（z+2）与其父块 / 祖父块
    const sub = new TileKey(14, (3322 << 2) + 1, (1676 << 2) + 2);
    const parent = sub.parent();
    const grand = parent?.parent() ?? null;
    expect(parent?.key).toBe('13/6644/3353');
    expect(grand?.key).toBe('12/3322/1676');
    expect(drapeRequestTarget(sub, has([sub.key]))).toBeNull(); // 自己已驻留
    // 父块驻留 → 请求自己
    if (parent !== null) expect(drapeRequestTarget(sub, has([parent.key]))?.key).toBe(sub.key);
    // 父块未驻留、祖父驻留 → 请求父块（先取一张父块，16 个槽同时清晰一级）
    if (grand !== null) expect(drapeRequestTarget(sub, has([grand.key]))?.key).toBe('13/6644/3353');
    // 一路到根：最高的非驻留祖先是影像树根（ROOT_LEVEL = 2），不再往上
    const root = new TileKey(2, 3322 >> 10, 1676 >> 10);
    expect(drapeRequestTarget(sub, has([]))?.key).toBe(root.key);
    // 只有树根驻留 → 请求树根的子块
    expect(drapeRequestTarget(sub, has([root.key]))?.key).toBe(new TileKey(3, 3322 >> 9, 1676 >> 9).key);
  });
});

describe('Globe.terrainDrapingScreenSpaceError：阈值选项', () => {
  it('缺省 0.5 像素/纹素；构造选项可改；公开字段可运行时改', () => {
    expect(DEFAULT_TERRAIN_DRAPE_SSE).toBe(0.5);
    const ctx = { device: {} } as never; // 字段初始化不触 GPU
    const globe = new Globe(ctx);
    expect(globe.terrainDrapingScreenSpaceError).toBe(0.5);
    expect(new Globe(ctx, { terrainDrapingScreenSpaceError: 0.25 }).terrainDrapingScreenSpaceError).toBe(0.25);
    globe.terrainDrapingScreenSpaceError = 1;
    expect(globe.terrainDrapingScreenSpaceError).toBe(1);
  });
});

describe('ImageryLayer.screenSpaceErrorLevel：与平面影像壳同一 SSE 公式', () => {
  // 影像源桩：请求永不落地（本组只看选层，不看上传）。
  function makeLayer(): { layer: ImageryLayer; requestTile: ReturnType<typeof vi.fn> } {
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
    return { layer: new ImageryLayer({ provider }), requestTile };
  }

  /** 9 km 机位（P5 一带），正对地心；视口高 805。 */
  function makeCamera(): Camera {
    const camera = new Camera();
    camera.setView({ destination: { lon: 112.5, lat: 30.55, height: 9000 } });
    return camera;
  }

  it('阈值 1.0 下与四叉树实际选层一致：天底叶子瓦片的层级 = screenSpaceErrorLevel(自身)，其父块 ≥ 叶子层级', () => {
    const { layer } = makeLayer();
    const camera = makeCamera();
    const viewportHeight = 805;
    layer.update({} as never, camera, viewportHeight); // 只选层；无上传、无 GPU
    const selected = layer.selectedTiles;
    expect(selected.length).toBeGreaterThan(0);
    // 天底点所在的叶子瓦片
    const nadir = selected.find((tile) => {
      const r = tile.rectangle();
      const lon = (112.5 * Math.PI) / 180;
      const lat = (30.55 * Math.PI) / 180;
      return r.west <= lon && lon < r.east && r.south <= lat && lat < r.north;
    });
    expect(nadir, '天底点所在瓦片必须在选中集里').toBeDefined();
    if (nadir === undefined) return;
    // 自身：四叉树在它这里停下 ⇒ sse ≤ 1 ⇒ 叶子层级 = 自身
    expect(layer.screenSpaceErrorLevel(nadir, camera, viewportHeight, 1.0)).toBe(nadir.level);
    // 父块：四叉树细分了它 ⇒ sse > 1 ⇒ 叶子层级至少到子块这一级
    const parent = nadir.parent();
    expect(parent).not.toBeNull();
    if (parent !== null) {
      expect(layer.screenSpaceErrorLevel(parent, camera, viewportHeight, 1.0)).toBeGreaterThanOrEqual(nadir.level);
    }
    // 缺省阈值 0.5（更细）：夹到 [z, z+2] 后 ≥ 阈值 1.0 的结果、且不超过 z+2
    const fine = drapeLevel(layer.screenSpaceErrorLevel(nadir, camera, viewportHeight, DEFAULT_TERRAIN_DRAPE_SSE), nadir.level);
    expect(fine).toBeGreaterThanOrEqual(nadir.level);
    expect(fine).toBeLessThanOrEqual(nadir.level + MAX_DRAPE_LEVEL_DELTA);
  });

  it('阈值越小层级越细（单调），且受 maximumLevel 封顶；极大阈值停在自身层级', () => {
    const { layer } = makeLayer();
    const camera = makeCamera();
    // 天底点一带的 z10 瓦片（9 km 机位下 SSE ≈ 10 像素/纹素）
    const n = 2 ** 10;
    const tile = new TileKey(10, Math.floor(((112.5 + 180) / 360) * n), Math.floor(mercV(30.55) * n));
    const coarse = layer.screenSpaceErrorLevel(tile, camera, 805, 4);
    const mid = layer.screenSpaceErrorLevel(tile, camera, 805, 1);
    const fine = layer.screenSpaceErrorLevel(tile, camera, 805, 0.25);
    expect(coarse).toBeGreaterThan(tile.level);
    expect(mid).toBeGreaterThan(coarse);
    expect(fine).toBeGreaterThan(mid);
    // 极小阈值：封顶在影像源 maximumLevel
    expect(layer.screenSpaceErrorLevel(tile, camera, 805, 1e-9)).toBe(18);
    // 极大阈值：停在自身层级
    expect(layer.screenSpaceErrorLevel(tile, camera, 805, 1e9)).toBe(10);
  });
});

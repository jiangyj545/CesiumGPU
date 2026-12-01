import { describe, it, expect, vi, afterEach } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { TerrainLayer } from '../../src/terrain/TerrainLayer';
import type {
  TerrainProvider,
  TerrainTilingScheme,
  TerrainMeshData,
} from '../../src/terrain/TerrainProvider';

/**
 * 案十一（2026-11-01）闸门测试：TerrainLayer._failed 退避重试 + 粗层 mesh pin。
 *
 * 根因：`_failed` 曾是永久 Set——瞬态失败（并发限流/超时/连接中断）与真实
 * 无数据同等永久标死，随视角切换单调累积 → selected 需要的粗层
 * own-or-ancestor 全 miss → renderTiles 崩到 3 → 地形壳消失。
 *
 * 覆盖：
 * 1. 瞬态失败（reject）后同 key 在 TERRAIN_FAILED_RETRY_MS 后重新发起请求，
 *    重试成功清账（stats.failedTiles → 0、mesh 入缓存）；
 * 2. RETRY_MS 窗口内不重复请求（节流保持，永久无数据路径）；
 * 3. 粗层（z≤PINNED_COARSE_LEVEL）mesh 在 LRU 容量压力下不被逐（容量豁免）；
 * 4. 真实成功清 _failed。
 *
 * 追踪 key 不硬编码（选择集依赖 SSE，硬编码层级坐标脆弱）：瞬态测试用
 * 「全键首请求失败」模式，取 `provider.requests[0]` 作被观察 key。
 *
 * 第十二案（2026-11-08）：TTL 写入已含 ±25% 抖动（terrainFailedExpiry，
 * 实际窗口 3.75s~6.25s）——假时钟推进依赖「恰好 5s 后重试」的用例统一
 * 推进到 6.3s+（越过抖动上界 6.25s）。
 */

/** WGS84 semi-major axis（metres）——引擎归一化高度换算基准。 */
const SEMI_MAJOR = 6378137.0;
/** 复现视角：湖北 lon 110.9 / lat 32。 */
const LON = 110.9;
const LAT = 32.0;

/** 可控时钟：TerrainLayer._isFailed 读 performance.now()。 */
let now = 0;

/** 占位最小网格（只关心 _putMesh 入缓存，不采样）。 */
function stubMesh(): TerrainMeshData {
  return {
    positions: new Float32Array([1, 0, 0, 0, 0.6, 0, 0, 0, 0.6]),
    indices: new Uint16Array([0, 1, 2]),
    minHeight: 0,
    maxHeight: 0,
    center: [0, 0, 0],
  };
}

/** 记录请求、可注入瞬态失败与永久无数据的桩 provider。 */
class FlakyProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = 12;
  readonly tilingScheme: TerrainTilingScheme = 'geographic';
  readonly requests: string[] = [];
  /** true：每个 key 首次请求 reject（瞬态失败），之后成功。 */
  rejectAllFirst = false;
  /** true：永远返回 null（真无数据）。 */
  nullAll = false;
  private readonly _seenOnce = new Set<string>();

  getTileDataAvailable(): boolean {
    return true;
  }

  async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
    const key = `${z}/${x}/${y}`;
    this.requests.push(key);
    if (this.rejectAllFirst && !this._seenOnce.has(key)) {
      this._seenOnce.add(key);
      throw new Error('transient 429');
    }
    if (this.nullAll) return null;
    return stubMesh();
  }

  /** 每键请求次数。 */
  counts(): Map<string, number> {
    const map = new Map<string, number>();
    for (const key of this.requests) map.set(key, (map.get(key) ?? 0) + 1);
    return map;
  }
}

/** 泵 update 若干轮（每轮一个宏任务，放行 .then/.catch 微任务链）。 */
async function pump(layer: TerrainLayer, camera: Camera, rounds: number): Promise<void> {
  for (let i = 0; i < rounds; i++) {
    layer.update(camera, 1080);
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

/** 泵到谓词成立或轮数耗尽（返回是否达成）。 */
async function pumpUntil(
  layer: TerrainLayer,
  camera: Camera,
  predicate: () => boolean,
  maxRounds = 40
): Promise<boolean> {
  for (let i = 0; i < maxRounds; i++) {
    layer.update(camera, 1080);
    await new Promise((resolve) => setTimeout(resolve, 0));
    if (predicate()) return true;
  }
  return predicate();
}

function farCamera(): Camera {
  const camera = new Camera();
  camera.setView({
    destination: { lon: LON, lat: LAT, height: 0.02 * SEMI_MAJOR }, // ~127km（60-100km 复现档）
  });
  return camera;
}

/** 退避重试用层：SSE 放粗（6.0）让选择集缩到几块～几十块，泵几轮即收敛。 */
function retryLayer(provider: TerrainProvider): TerrainLayer {
  return new TerrainLayer({ provider, maximumLevel: 12, maximumScreenSpaceError: 6.0 });
}

describe('TerrainLayer._failed 退避重试（案十一）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    now = 0;
  });

  it('瞬态失败后同 key 在 RETRY_MS 后重新发起请求，重试成功清账', async () => {
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    const provider = new FlakyProvider();
    provider.rejectAllFirst = true;
    const layer = retryLayer(provider);
    const camera = farCamera();

    await pump(layer, camera, 6);
    const key = provider.requests[0];
    expect(key).toBeDefined();
    expect(provider.counts().get(key)).toBe(1);     // 首次请求即失败
    expect(layer.stats.failedTiles).toBeGreaterThan(0);

    now += 2_000; // < RETRY_MS 下界 3.75s：节流保持
    await pump(layer, camera, 4);
    expect(provider.counts().get(key)).toBe(1);

    now += 4_300; // 共 6.3s > 抖动上界 6.25s：放行重试（第十二案 TTL 含 ±25% 抖动）
    // 2026-11-30 起中间层祖先（z7-10）也与细节轮交错预取，首批请求跨多个泵轮：
    // 上一段 +2s 泵轮里才首发失败的中间层 TTL 要到 ~8.25s 才过期，再推一个窗口。
    now += 4_300;
    const settled = await pumpUntil(
      layer, camera, () => layer.stats.failedTiles === 0
    );
    expect(settled, `failedTiles=${layer.stats.failedTiles} ` +
      `inflight=${layer.stats.inFlightRequests} requests=${provider.requests.length} ` +
      `selected=${layer.stats.selectedTiles}`).toBe(true);
    expect(provider.counts().get(key)).toBeGreaterThanOrEqual(2);
    const [rz, rx, ry] = key.split('/').map(Number);
    expect(layer.getMesh(rz, rx, ry)).not.toBeNull(); // 重试成功 mesh 落地
  });

  it('RETRY_MS 窗口内不重复请求（节流保持，永久无数据路径）', async () => {
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    const provider = new FlakyProvider();
    provider.nullAll = true;
    const layer = retryLayer(provider);
    const camera = farCamera();

    await pump(layer, camera, 6);
    const key = provider.requests[0];
    expect(key).toBeDefined();
    expect(layer.stats.failedTiles).toBeGreaterThan(0);
    const first = provider.counts().get(key) ?? 0;

    now += 2_000; // < RETRY_MS：零重复请求
    await pump(layer, camera, 4);
    expect(provider.counts().get(key)).toBe(first);
  });

  it('粗层 mesh pin：容量压力下 z≤6 粗层不被逐（容量豁免）', async () => {
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    const provider = new FlakyProvider();
    // 小容量制造驱逐压力（默认 64 太大压不出挤出）。
    const layer = new TerrainLayer({ provider, maximumLevel: 12, cacheCapacity: 6 });

    // 预载 z6 粗层（覆盖复现点 lon 110.9 / lat 32 → geographic TMS 6/103/43）。
    await layer.ensureRegion(
      { west: 110.8, east: 111.0, south: 31.9, north: 32.1 }, 6
    );
    const coarseKey = provider.requests.find((k) => k.startsWith('6/'));
    expect(coarseKey).toBeDefined();
    const [cz, cx, cy] = coarseKey!.split('/').map(Number);
    expect(layer.getMesh(cz, cx, cy)).not.toBeNull();

    // 切近机位（~12.7km）→ z11/12 细节层洪灌 LRU。
    const camera = new Camera();
    camera.setView({
      destination: { lon: LON, lat: LAT, height: 0.002 * SEMI_MAJOR },
    });
    await pump(layer, camera, 30);

    // 压力确实发生：细节请求远超容量；粗层仍常驻（若无 pin，最早的 z6 会
    // 第一个被逐——插入序最老）。
    expect(provider.requests.length).toBeGreaterThan(12);
    expect(layer.getMesh(cz, cx, cy)).not.toBeNull();
    expect(layer.stats.cachedMeshes).toBeGreaterThanOrEqual(6);
  });

  it('真实成功清 _failed：成功落地后 failedTiles 归零', async () => {
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    const provider = new FlakyProvider();
    provider.rejectAllFirst = true;
    const layer = retryLayer(provider);
    const camera = farCamera();

    await pump(layer, camera, 6);
    expect(layer.stats.failedTiles).toBeGreaterThan(0);

    now += 6_300; // 越过退避窗（第十二案：6.3s > 抖动上界 6.25s）
    const settled = await pumpUntil(
      layer, camera, () => layer.stats.failedTiles === 0
    );
    expect(settled).toBe(true);
    expect(layer.stats.failedTiles).toBe(0); // 成功清账，不再单调累积
  });
});

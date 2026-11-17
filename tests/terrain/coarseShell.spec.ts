import { describe, it, expect, vi, afterEach } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { TerrainLayer } from '../../src/terrain/TerrainLayer';
import type {
  TerrainProvider,
  TerrainTilingScheme,
  TerrainMeshData,
} from '../../src/terrain/TerrainProvider';

/**
 * 粗层兜底请求通道（2026-11-05）闸门测试：TerrainLayer._launchRequests 两轮制。
 *
 * 根因：引擎此前没有任何路径主动请求 z<selected 的粗层瓦片——`_buildRenderSet`
 * 的祖先回退只消费「已在缓存」的祖先 mesh（`_touch(key)!==null`），细瓦片饥饿
 * 时祖先不在缓存 → 回退永远 miss → 远处只剩下沉影像壳（地形远处看不到起伏）。
 *
 * 覆盖：
 * a. selected 深层饥饿机位下，祖先链 z≤PINNED_COARSE_LEVEL 的瓦片被主动请求，
 *    且每个 z≤6 请求都是某个深层（z≥7）请求瓦片的祖先（兜底轮语义，而非
 *    z≤6 瓦片本身被选中——12.7km 机位 SSE 使 z6 必然细分，selected 不含 z≤6）；
 * b. 祖先 mesh 到位后 `_buildRenderSet` 产生祖先回退条目（z≤6、
 *    ancestorLevels>0）——远处有兜底壳；
 * c. 兜底轮不重复请求：在途未决的帧零新请求，落地缓存后不重发（每 key 恰一次）；
 * c'. 失败缓存的祖先在退避窗内不重复请求；
 * d. 小配额（maxConcurrentRequests=3）下粗层先占位，落地后配额回归细节瓦片
 *    （近处 selected 拿到 own mesh，renderTiles 出现 ancestorLevels===0）。
 *
 * 追踪 key 不硬编码（选择集依赖 SSE）：断言基于「请求 key 的层级分布 + 祖先
 * 关系」这类不变量，而非具体瓦片坐标。
 */

/** WGS84 semi-major axis（metres）——机位高度换算基准。 */
const SEMI_MAJOR = 6378137.0;
/** 复现点：湖北 lon 110.9 / lat 32（与 failedRetry 同点位）。 */
const LON = 110.9;
const LAT = 32.0;
/** PINNED_COARSE_LEVEL（TerrainLayer 私有常量，测试按语义取 6）。 */
const COARSE_LEVEL = 6;

/** 可控时钟（仅退避窗测试 mock performance.now()）。 */
let now = 0;

/** 占位最小网格（只关心入缓存路径，不采样）。 */
function stubMesh(): TerrainMeshData {
  return {
    positions: new Float32Array([1, 0, 0, 0, 0.6, 0, 0, 0, 0.6]),
    indices: new Uint16Array([0, 1, 2]),
    minHeight: 0,
    maxHeight: 0,
    center: [0, 0, 0],
  };
}

/**
 * 记录请求、可控数据覆盖与挂起的桩 provider。
 * - `allData=false`：`getTileDataAvailable` 对 hasData 之外的 key 返回 false
 *   （请求根本不发出去）；
 * - `nullAll=true`：可用性声明放行，但 `requestTileGeometry` 返回 null
 *   （模拟「provider 声称有数据、实际无数据」→ 走请求失败缓存路径）；
 * - `holdAll=true`：请求挂起直到 `releaseAll()`（在途窗口测试）。
 */
class StubProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = 12;
  readonly tilingScheme: TerrainTilingScheme = 'geographic';
  readonly requests: string[] = [];
  allData = true;
  nullAll = false;
  readonly hasData = new Set<string>();
  holdAll = false;
  private readonly _holds = new Set<() => void>();

  getTileDataAvailable(z: number, x: number, y: number): boolean {
    return this.allData || this.hasData.has(`${z}/${x}/${y}`);
  }

  async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
    const key = `${z}/${x}/${y}`;
    this.requests.push(key);
    if (this.holdAll) {
      await new Promise<void>((resolve) => { this._holds.add(resolve); });
    }
    const covered = this.allData || this.hasData.has(key);
    if (!covered || (this.nullAll && !this.hasData.has(key))) return null;
    return stubMesh();
  }

  releaseAll(): void {
    this.holdAll = false;
    for (const resolve of this._holds) resolve();
    this._holds.clear();
  }

  /** 每键请求次数。 */
  counts(): Map<string, number> {
    const map = new Map<string, number>();
    for (const key of this.requests) map.set(key, (map.get(key) ?? 0) + 1);
    return map;
  }
}

/** key 的层级。 */
function levelOf(key: string): number {
  return Number(key.split('/')[0]);
}

/** 泵 update 若干轮（每轮一个宏任务，放行 .then/.catch 微任务链）。 */
async function pump(layer: TerrainLayer, camera: Camera, rounds: number): Promise<void> {
  for (let i = 0; i < rounds; i++) {
    layer.update(camera, 1080);
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

/** 近机位（~12.7km）：SSE 1.0 下选择细至 z≥9，z≤6 瓦片必然被细分（不入选）。 */
function closeCamera(): Camera {
  const camera = new Camera();
  camera.setView({
    destination: { lon: LON, lat: LAT, height: 0.002 * SEMI_MAJOR },
  });
  return camera;
}

describe('TerrainLayer 粗层兜底请求通道', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    now = 0;
  });

  it('a. selected 深层机位下祖先链 z≤6 被主动请求（每个 z≤6 请求是深层瓦片的祖先）', async () => {
    const provider = new StubProvider();
    const layer = new TerrainLayer({ provider, maximumLevel: 12 });
    const camera = closeCamera();

    await pump(layer, camera, 6);

    // 细节选择确实很深：有 z≥10 的细节请求（z≤6 在该机位必被细分，不可能入选）
    expect(provider.requests.some((k) => levelOf(k) >= 10)).toBe(true);

    // 兜底轮核心断言：存在 z≤6 的请求
    const coarseKeys = provider.requests.filter((k) => levelOf(k) <= COARSE_LEVEL);
    expect(coarseKeys.length, `应请求粗层祖先，实际 requests=${provider.requests.slice(0, 12).join(' ')}...`).toBeGreaterThan(0);

    // 每个 z≤6 请求都是某个深层（z≥7，即细节轮请求 = selected 的代理）瓦片的
    // 祖先 —— 证明来自兜底轮而非 z≤6 瓦片被细节轮误选。
    const deepKeys = provider.requests.filter((k) => levelOf(k) > COARSE_LEVEL);
    expect(deepKeys.length).toBeGreaterThan(0);
    for (const ck of coarseKeys) {
      const [cz, cx, cy] = ck.split('/').map(Number);
      const isAncestor = deepKeys.some((dk) => {
        const [z, x, y] = dk.split('/').map(Number);
        if (z <= cz) return false;
        return (x >> (z - cz)) === cx && (y >> (z - cz)) === cy;
      });
      expect(isAncestor, `粗层 ${ck} 应是某深层请求瓦片的祖先`).toBe(true);
    }
  });

  it('b. 祖先 mesh 到位后 _buildRenderSet 产生祖先回退条目（z≤6、ancestorLevels>0）', async () => {
    const provider = new StubProvider();
    provider.allData = false;
    // 复现点的 z6 祖先（geographic TMS：z6 tile = 2.8125°×2.8125°，
    // 6/103/43 = lon [109.6875,112.5] / lat [30.9375,33.75]，含 110.9/32）。
    provider.hasData.add('6/103/43');
    const layer = new TerrainLayer({ provider, maximumLevel: 12 });
    const camera = closeCamera();

    // 只预载 z6 祖先（bounds 恰覆盖单块，不产生多余 warn/failed）
    await layer.ensureRegion(
      { west: 110.8, east: 111.0, south: 31.9, north: 32.1 }, 6
    );
    expect(layer.getMesh(6, 103, 43)).not.toBeNull();

    // selected 细瓦片全部无数据 → 全部回退到 z6 祖先渲染
    layer.update(camera, 1080);
    await new Promise((resolve) => setTimeout(resolve, 0));

    const fallbacks = layer.renderTiles.filter((t) => t.ancestorLevels > 0);
    expect(fallbacks.length, '细瓦片饥饿时应有祖先回退条目').toBeGreaterThan(0);
    const coarseFallback = fallbacks.find((t) => t.z <= COARSE_LEVEL);
    expect(coarseFallback).toBeDefined();
    expect(coarseFallback!.ancestorLevels).toBeGreaterThan(0);
    expect(coarseFallback!.z).toBe(6);
  });

  it('c. 兜底轮不重复请求：在途未决零新请求，落地缓存后不重发', async () => {
    const provider = new StubProvider();
    provider.holdAll = true;
    const layer = new TerrainLayer({
      provider, maximumLevel: 12, maxConcurrentRequests: 4,
    });
    const camera = closeCamera();

    layer.update(camera, 1080); // 帧 1：发出首批请求（全部挂起，含兜底轮粗层）
    const frame1 = [...provider.requests];
    expect(frame1.length).toBeGreaterThan(0);
    expect(frame1.some((k) => levelOf(k) <= COARSE_LEVEL), '首批应含粗层祖先').toBe(true);

    layer.update(camera, 1080); // 帧 2：全在途 → 配额满，零新请求
    layer.update(camera, 1080); // 帧 3：同上
    expect(provider.requests, '在途未决时不得重复/新增请求').toEqual(frame1);

    provider.releaseAll();      // 全部落地入缓存
    await new Promise((resolve) => setTimeout(resolve, 0));
    layer.update(camera, 1080); // 帧 4：已缓存 key 跳过，配额腾给其余瓦片
    await new Promise((resolve) => setTimeout(resolve, 0));

    // 帧 1 的每个 key（粗层为主）全程只被请求一次（无缓存重发）
    for (const key of frame1) {
      expect(provider.counts().get(key), `${key} 应恰好请求一次`).toBe(1);
      const [z, x, y] = key.split('/').map(Number) as [number, number, number];
      expect(layer.getMesh(z, x, y), `${key} mesh 应已入缓存`).not.toBeNull();
    }
  });

  it("c'. 失败缓存的祖先在退避窗内不重复请求", async () => {
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    const provider = new StubProvider();
    provider.nullAll = true; // 可用性放行、请求返回 null → 记入 _failed
    const layer = new TerrainLayer({ provider, maximumLevel: 12 });
    const camera = closeCamera();

    await pump(layer, camera, 6);
    const coarseFirst = provider.requests.filter((k) => levelOf(k) <= COARSE_LEVEL);
    expect(coarseFirst.length).toBeGreaterThan(0);
    const countsBefore = provider.counts();

    now += 2_000; // < TERRAIN_FAILED_RETRY_MS(5s)：节流保持
    await pump(layer, camera, 6);

    for (const [key, count] of countsBefore) {
      expect(provider.counts().get(key), `${key} 退避窗内不得重试`).toBe(count);
    }
  });

  it('d. 粗层齐后配额回归细节瓦片（近处 selected 拿到 own mesh）', async () => {
    const provider = new StubProvider();
    const layer = new TerrainLayer({
      provider, maximumLevel: 12, maxConcurrentRequests: 3,
    });
    const camera = closeCamera();

    await pump(layer, camera, 40);

    const coarseIdx = provider.requests.findIndex((k) => levelOf(k) <= COARSE_LEVEL);
    const detailIdx = provider.requests.findIndex((k) => levelOf(k) > COARSE_LEVEL);
    expect(coarseIdx).toBeGreaterThanOrEqual(0);
    expect(detailIdx).toBeGreaterThan(0);
    // 兜底轮先发：首个粗层请求早于首个细节请求
    expect(coarseIdx).toBeLessThan(detailIdx);

    // 配额未被粗层永久占满：近处细节瓦片最终拿到 own mesh 并进渲染集
    // （粗层全落地后细节轮持续推进；hysteresis K=3 在 40 轮内早已越过）
    const ownMeshTiles = layer.renderTiles.filter((t) => t.ancestorLevels === 0);
    expect(ownMeshTiles.length, '细节瓦片应获得 own mesh 渲染条目').toBeGreaterThan(0);
    // 全程无重复请求（缓存命中路径正常跳过）
    for (const [key, count] of provider.counts()) {
      expect(count, `${key} 重复请求 ${count} 次`).toBe(1);
    }
  });
});

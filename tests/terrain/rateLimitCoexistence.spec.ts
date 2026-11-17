import { describe, it, expect, vi, afterEach } from 'vitest';
import {
  HttpTerrainProviderBase,
  TERRAIN_REQUEST_BURST_CAPACITY,
  TERRAIN_REQUEST_REFILL_PER_SEC,
  TERRAIN_RATE_LIMIT_COOLDOWN_BASE_MS,
  TERRAIN_RATE_LIMIT_COOLDOWN_MAX_MS,
  TERRAIN_NO_DATA_RETRY_MS,
} from '../../src/terrain/TerrainProvider';
import type { TerrainMeshData } from '../../src/terrain/TerrainProvider';
import { Camera } from '../../src/scene/Camera';
import { TerrainLayer } from '../../src/terrain/TerrainLayer';

/**
 * 第十二案（2026-11-08）闸门测试：地形远场瓦片「429 自持风暴」的共存性。
 *
 * 根因链（浏览器取证 + 烧桶实验）：远机位 selected 301 块 z6-z8 全需请求 →
 * provider 4-slot × LAN 延迟突发 > 服务端令牌桶补充率（实测 ≈300 请求/60s 窗，
 * 烧桶 302 @78/s → 429 + Retry-After: 56）→ 桶抽干后引擎冷却 30s < 重试窗 →
 * 波次永远撞空桶（自持风暴）。429 被当 key 级失败还会污染 getTileDataAvailable
 * → 发射门静默否决。
 *
 * 修复语义（本 spec 全覆盖）：
 * a. 429/503 不污染 key（getTileDataAvailable 保持 true），冷却期内重调静默 null；
 * b. HTTP 404 = 真无数据：长退避 60s×jitter（固定 random=0 → 45s），45s 窗内
 *    61s 放行；
 * c. 解码 null 短退避带抖动（固定 random=0 → TTL 3.75s；3.7s 窗内 6.3s 放行）；
 * d. 客户端令牌桶：突发最多消耗容量，桶空后按补充率排队（可注入小桶验证）；
 * e. 429 冷却优先采信 Retry-After（56s×1.0），无头时回退指数 15/30/60/80s
 *    ×jitter（第三轮：基数 15s、上限 80s，无头冷却须超过服务端 ≈60s 窗口）；
 * f. 冷却期 TerrainLayer 发射轮整体跳过（isRateLimited 上浮）：provider 零
 *    新请求、_failed 零标记、_inflight 零增长，冷却结束恢复正常发射。
 *
 * 时钟策略：b/c/e/f 假时钟 performance.now + 固定 Math.random；a/d 真实时钟。
 */

/** WGS84 semi-major axis（metres）——f 用例机位高度换算基准。 */
const SEMI_MAJOR = 6378137.0;

/** 占位最小网格（decodeTile 成功路径返回值）。 */
function stubMesh(): TerrainMeshData {
  return {
    positions: new Float32Array([1, 0, 0, 0, 0.6, 0, 0, 0, 0.6]),
    indices: new Uint16Array([0, 1, 2]),
    minHeight: 0,
    maxHeight: 0,
    center: [0, 0, 0],
  };
}

/** decodeTile 返回值与桶参数可控的 HttpTerrainProviderBase 具体子类。 */
class RateLimitStubProvider extends HttpTerrainProviderBase {
  decodeResult: TerrainMeshData | null = stubMesh();
  decodeCalls = 0;

  constructor(opts?: { burstCapacity?: number; refillPerSec?: number; maximumLevel?: number }) {
    super({
      url: 'http://mock/{z}/{x}/{y}',
      tilingScheme: 'geographic',
      maximumLevel: opts?.maximumLevel ?? 12,
      requestBurstCapacity: opts?.burstCapacity,
      requestRefillPerSec: opts?.refillPerSec,
    });
  }

  protected override async decodeTile(): Promise<TerrainMeshData | null> {
    this.decodeCalls++;
    return this.decodeResult;
  }
}

/** b/c/e 共用的假时钟。 */
let now = 0;

describe('HttpTerrainProviderBase 429/404/令牌桶/冷却（第十二案）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    now = 0;
  });

  it('a. 429 不污染 key：getTileDataAvailable 保持 true，冷却期内重调不发 fetch', async () => {
    const fetchMock = vi.fn(
      async () => new Response('too many requests', { status: 429 })
    );
    vi.stubGlobal('fetch', fetchMock);
    const provider = new RateLimitStubProvider();

    // 首次请求撞限流：解析 null，但 key 不进失败缓存
    expect(await provider.requestTileGeometry(3, 1, 1)).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(provider.getTileDataAvailable(3, 1, 1)).toBe(true);

    // 冷却期内立即重调（同 key 与不同 key 各一）：冷却闸静默拒绝，零 fetch
    expect(await provider.requestTileGeometry(3, 1, 1)).toBeNull();
    expect(await provider.requestTileGeometry(3, 2, 2)).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    // 且两个 key 都未被污染
    expect(provider.getTileDataAvailable(3, 1, 1)).toBe(true);
    expect(provider.getTileDataAvailable(3, 2, 2)).toBe(true);
  });

  it('b. HTTP 404 长退避：45s 仍在失败窗内、61s 后放行（60s×jitter，固定下界）', async () => {
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    // 固定 random=0 → terrainFailedExpiry 乘数 = 0.75+0.5×0 = 下界 0.75
    // → TTL = 60s×0.75 = 45s（确定性边界）
    vi.spyOn(Math, 'random').mockReturnValue(0);
    const fetchMock = vi.fn(
      async () => new Response('gone', { status: 404 })
    );
    vi.stubGlobal('fetch', fetchMock);
    const provider = new RateLimitStubProvider();

    expect(await provider.requestTileGeometry(2, 0, 1)).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(provider.getTileDataAvailable(2, 0, 1)).toBe(false);
    expect(TERRAIN_NO_DATA_RETRY_MS).toBe(60_000);

    now += 45_000;
    // 边界（now === expiry，严格比较）：仍判窗内
    expect(provider.getTileDataAvailable(2, 0, 1)).toBe(false);

    now += 16_000; // 累计 61s > 45s：放行
    expect(provider.getTileDataAvailable(2, 0, 1)).toBe(true);
  });

  it('c. 解码 null 短退避带抖动：3.7s 仍在窗内、6.3s 后放行（固定 jitter 下界）', async () => {
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    // 固定 random=0 → terrainFailedExpiry 乘数下界 0.75 → TTL = 5s×0.75 = 3.75s
    vi.spyOn(Math, 'random').mockReturnValue(0);
    const fetchMock = vi.fn(
      async () => new Response(new ArrayBuffer(8), { status: 200 })
    );
    vi.stubGlobal('fetch', fetchMock);
    const provider = new RateLimitStubProvider();
    provider.decodeResult = null;

    expect(await provider.requestTileGeometry(1, 0, 0)).toBeNull();
    expect(provider.decodeCalls).toBe(1);
    expect(provider.getTileDataAvailable(1, 0, 0)).toBe(false);

    now += 3_700; // < 3.75s：仍在窗内
    expect(provider.getTileDataAvailable(1, 0, 0)).toBe(false);

    now += 2_600; // 累计 6.3s > 3.75s：放行
    expect(provider.getTileDataAvailable(1, 0, 0)).toBe(true);
  });

  it('d. 客户端令牌桶：突发吃容量，桶空按补充率排队（注入小桶 4/2 每秒）', async () => {
    // 真实时钟：小桶 capacity=4、refill=2/s（每令牌 500ms），6 并发中
    // 前 4 个立即发出（容量内突发），第 5/6 个分别 ~500ms/~1000ms 后发出。
    const timestamps: number[] = [];
    const fetchMock = vi.fn(async () => {
      timestamps.push(performance.now());
      return new Response(new ArrayBuffer(8), { status: 200 });
    });
    vi.stubGlobal('fetch', fetchMock);
    const provider = new RateLimitStubProvider({ burstCapacity: 4, refillPerSec: 2 });

    const results = await Promise.all(
      Array.from({ length: 6 }, (_, i) => provider.requestTileGeometry(0, i, 5))
    );
    expect(results.every((mesh) => mesh !== null)).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(6);
    expect(timestamps).toHaveLength(6);

    const t = [...timestamps].sort((a, b) => a - b);
    const t0 = t[0];
    // 前 4 个在容量内突发（<200ms 内全部发出）
    for (let i = 0; i < 4; i++) {
      expect(t[i] - t0, `突发第 ${i + 1} 个距首法 ${t[i] - t0}ms 应 <200ms`).toBeLessThan(200);
    }
    // 第 5/6 个吃补充（≥450ms / ≥950ms，容差留给 timer 迟发只会更晚）
    expect(t[4] - t0, `第 5 发距首法 ${Math.round(t[4] - t0)}ms 应 ≥450ms`).toBeGreaterThanOrEqual(450);
    expect(t[5] - t0, `第 6 发距首法 ${Math.round(t[5] - t0)}ms 应 ≥950ms`).toBeGreaterThanOrEqual(950);
  });

  it('e. 429 冷却优先采信 Retry-After（56s 契约）；无头回退指数 15/30/60/80s', async () => {
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    // random=0 → Retry-After 乘数 = 1.0+0.25×0 = 1.0（确定性边界）
    vi.spyOn(Math, 'random').mockReturnValue(0);
    let responses: Response[] = [];
    const fetchMock = vi.fn(async () => responses.shift() as Response);
    vi.stubGlobal('fetch', fetchMock);
    const provider = new RateLimitStubProvider();

    // 第 1 次 429 带 Retry-After: 56 → 冷却 56s×1.0（56s 契约保留）
    responses = [new Response('{"retry_after":56}', { status: 429, headers: { 'Retry-After': '56' } })];
    expect(await provider.requestTileGeometry(1, 0, 0)).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    now += 55_000; // 55s < 56s：仍在冷却
    expect(await provider.requestTileGeometry(1, 0, 1)).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    now += 1_500; // 累计 56.5s：冷却结束，fetch 放行（又 429，无头 → strike2 指数 15×2=30s）
    responses = [new Response('busy', { status: 429 })];
    expect(await provider.requestTileGeometry(1, 0, 2)).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(2);

    // strike2（无头 429）→ 指数 15s×2^(2-1)=30s×1.0（连击跨 Retry-After 连续累计）
    now += 29_000; // now=85.5s < 截止 56.5+30=86.5s：仍冷却
    expect(await provider.requestTileGeometry(1, 0, 3)).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(2);

    now += 1_600; // now=87.1s ≥ 86.5s：放行（又 429 无头 → strike3 指数 15×2²=60s）
    responses = [new Response('busy', { status: 429 })];
    expect(await provider.requestTileGeometry(1, 0, 4)).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(3);

    // strike3 冷却 60s：截止 87.1+60=147.1s——推进到 147.0s 全程零 fetch
    now += 59_900; // now=147.0s
    for (let i = 0; i < 5; i++) {
      expect(await provider.requestTileGeometry(2, i, 9)).toBeNull();
    }
    expect(fetchMock).toHaveBeenCalledTimes(3);

    now += 200; // now=147.2s ≥ 147.1s：放行（strike4 → 指数封顶 80s）
    responses = [new Response('busy', { status: 429 })];
    expect(await provider.requestTileGeometry(1, 0, 5)).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(4);

    // 冷却闸零污染：以上用过的 key 全部 getTileDataAvailable=true
    for (const [z, x, y] of [[1,0,0],[1,0,1],[1,0,2],[1,0,3],[1,0,4],[1,0,5]] as const) {
      expect(provider.getTileDataAvailable(z, x, y)).toBe(true);
    }
    expect(TERRAIN_RATE_LIMIT_COOLDOWN_BASE_MS).toBe(15_000);
    expect(TERRAIN_RATE_LIMIT_COOLDOWN_MAX_MS).toBe(80_000);
    expect(TERRAIN_REQUEST_BURST_CAPACITY).toBe(120);
    expect(TERRAIN_REQUEST_REFILL_PER_SEC).toBe(3.0);
  });

  it('f. 冷却期发射轮整体跳过：provider 零请求、零标记、恢复后正常发射', async () => {
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    // random=0 → 无头冷却乘数 1.0 → strike1 冷却 15s（确定性边界）
    vi.spyOn(Math, 'random').mockReturnValue(0);
    const fetchMock = vi.fn(
      async () => new Response('busy', { status: 429 })
    );
    vi.stubGlobal('fetch', fetchMock);
    const provider = new RateLimitStubProvider();

    // 建立 provider 真实冷却态（429 strike1 → 15s）
    await provider.requestTileGeometry(1, 0, 0);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(provider.isRateLimited()).toBe(true);

    const layer = new TerrainLayer({ provider, maximumLevel: 12, maximumScreenSpaceError: 6.0 });
    const camera = new Camera();
    camera.setView({
      destination: { lon: 110.9, lat: 32.0, height: 0.02 * SEMI_MAJOR },
    });

    // 冷却期泵 4 帧：发射轮首行整体返回——零新请求、零 key 标记、零在飞
    // （_requestedKeys 只在 _launchBatch 发射时增长，零发射即零增长——
    // 三重间接断言覆盖）。
    for (let i = 0; i < 4; i++) {
      layer.update(camera, 1080);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    expect(layer.stats.selectedTiles).toBeGreaterThan(0); // 选择集非空（确实有活该干）
    expect(fetchMock).toHaveBeenCalledTimes(1);           // provider 零新请求
    expect(layer.stats.failedTiles).toBe(0);              // _failed 零写入
    expect(layer.stats.inFlightRequests).toBe(0);         // _inflight 零（→ _requestedKeys 零增长）

    // 越过冷却（now=15.1s > 15s）→ isRateLimited=false → 恢复正常发射
    now += 15_100;
    for (let i = 0; i < 4; i++) {
      layer.update(camera, 1080);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    expect(fetchMock.mock.calls.length).toBeGreaterThan(1); // 发射恢复
    expect(provider.isRateLimited()).toBe(true); // 发出的请求撞 429 → 重新冷却（行为自洽）
  });
});

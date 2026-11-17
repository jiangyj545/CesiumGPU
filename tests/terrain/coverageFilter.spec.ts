import { beforeEach, afterEach, describe, expect, it, vi } from 'vitest';
import { TERRAIN_NO_DATA_RETRY_MS } from '../../src/terrain/TerrainProvider';
import { LocalQuantizedMeshProvider } from '../../src/terrain/LocalQuantizedMeshProvider';
import { TerrainLayer } from '../../src/terrain/TerrainLayer';
import { Camera } from '../../src/scene/Camera';
import type {
  TerrainProvider,
  TerrainMeshData,
} from '../../src/terrain/TerrainProvider';

/**
 * 第十二案第四轮（2026-11-08）闸门测试：数据覆盖过滤（LocalQuantizedMeshProvider
 * 后台拉 layer.json available[] → 范围外瓦片 getTileDataAvailable=false）。
 *
 * 第三轮端到端实证：远机位 80s 窗口 HTTP 404×212 vs 200×28——SSE 选择不知道
 * 数据范围，省外 404 照样消耗客户端令牌（120 突发+3/s）→ 省内 z6-z8 饿死。
 *
 * 覆盖：
 * a. 范围外键探测 false（含闭区间边界、z 超出 available 长度），provider 自身
 *    零瓦片 HTTP（fetch 仅 layer.json 一次）；
 * b. 范围内键 true，requestTileGeometry 正常发瓦片 HTTP；
 * c. layer.json fetch reject → 静默降级（coverageReady=false、全放行、瓦片照常）；
 * d. available 层数超过 maximumLevel：超层查询走 maximumLevel 门，解析不越界；
 * e. TerrainLayer 集成：范围外 selected 键被发射门消费——标 60s 长退避
 *    （TERRAIN_NO_DATA_RETRY_MS，与 404 同语义）、零瓦片 HTTP；全范围对照正常发射。
 *
 * 时钟策略：全部真实时钟（无退避窗口推进依赖；60s TTL 由钉串断言）。
 */

/** WGS84 semi-major axis（metres）——e 用例机位高度换算基准。 */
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

/** decodeTile 换成可控桩的 LocalQuantizedMeshProvider（绕开真实解码器）。 */
class CoverageStubProvider extends LocalQuantizedMeshProvider {
  decodeResult: TerrainMeshData | null = stubMesh();
  /** 第五轮 f 用例：发射键追踪（覆写请求入口，先记账再委托基类）。 */
  readonly requests: string[] = [];

  protected override async decodeTile(): Promise<TerrainMeshData | null> {
    return this.decodeResult;
  }

  override async requestTileGeometry(
    z: number,
    x: number,
    y: number
  ): Promise<TerrainMeshData | null> {
    this.requests.push(`${z}/${x}/${y}`);
    return super.requestTileGeometry(z, x, y);
  }
}

/** layer.json 应答 JSON 文本槽（每笔 fetch 用它构造新鲜 Response——undici
 * Response body 只能读一次，共享实例会让第二个 provider 的探测「Body is
 * unusable」假降级）。 */
let responder: string | Error = 'gone';

/** layer.json 应答文本（available 结构序列化）。 */
function layerJsonResponse(available: unknown): string {
  return JSON.stringify({ available });
}

/** 双路由 fetch mock：layer.json 每次返回新鲜 Response，其余按瓦片 200。 */
const fetchMock = vi.fn(async (input: RequestInfo | URL): Promise<Response> => {
  const url = String(input);
  if (url.includes('layer.json')) {
    if (responder instanceof Error) throw responder;
    return new Response(responder, {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
  }
  return new Response(new ArrayBuffer(8), { status: 200 });
});

beforeEach(() => {
  responder = 'gone';
  vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('LocalQuantizedMeshProvider 覆盖过滤（第十二案第四轮）', () => {
  it('a. 范围外键探测 false；闭区间边界；z 超出 available 长度 → false；零瓦片 HTTP', async () => {
    responder = layerJsonResponse([
      [{ startX: 0, startY: 0, endX: 1, endY: 0 }], // z0：全范围（2x1 网格）
      [{ startX: 0, startY: 0, endX: 0, endY: 0 }], // z1：仅 x=0
      [{ startX: 1, startY: 0, endX: 1, endY: 1 }], // z2：仅 x=1，y∈[0,1]
    ]);
    const provider = new CoverageStubProvider();
    await vi.waitFor(() => expect(provider.coverageReady).toBe(true));
    expect(provider.coverageLevelCount).toBe(3);

    // 闭区间边界命中：z1 范围 [0,0]x[0,0] → x=0/y=0 含端点命中
    expect(provider.getTileDataAvailable(1, 0, 0)).toBe(true);
    // z2 范围 [1,1]x[0,1] → endY=1 边界命中、y=2 出界
    expect(provider.getTileDataAvailable(2, 1, 0)).toBe(true);
    expect(provider.getTileDataAvailable(2, 1, 1)).toBe(true);
    expect(provider.getTileDataAvailable(2, 1, 2)).toBe(false);
    // 范围外 → false
    expect(provider.getTileDataAvailable(1, 1, 0)).toBe(false);
    // 范围外（x=0 不在 z2 范围 x∈[1,1]）
    expect(provider.getTileDataAvailable(2, 0, 0)).toBe(false);
    // z0 全范围
    expect(provider.getTileDataAvailable(0, 0, 0)).toBe(true);
    expect(provider.getTileDataAvailable(0, 1, 0)).toBe(true);
    // z=5 ≥ available.length(3) → false（服务端未声明该层）
    expect(provider.getTileDataAvailable(5, 0, 0)).toBe(false);

    // provider 自身零瓦片 HTTP：fetch 只发生过 layer.json 一次
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0]?.[0])).toContain('layer.json');
  });

  it('b. 范围内键 requestTileGeometry 正常发瓦片 HTTP', async () => {
    responder = layerJsonResponse([
      [{ startX: 0, startY: 0, endX: 1, endY: 0 }],
      [{ startX: 0, startY: 0, endX: 0, endY: 0 }],
      [{ startX: 1, startY: 0, endX: 1, endY: 1 }],
    ]);
    const provider = new CoverageStubProvider();
    await vi.waitFor(() => expect(provider.coverageReady).toBe(true));

    expect(await provider.requestTileGeometry(2, 1, 0)).not.toBeNull();
    // 过滤口径：只数瓦片请求（layer.json 探测/其他 provider 的后台探测不算——
    // 探测有后台重试，跨用例未销毁 provider 的重试会污染总数）
    const tileCalls = () =>
      fetchMock.mock.calls.filter((c) => !String(c[0]).includes('layer.json'));
    expect(tileCalls().length).toBe(1);
    expect(String(fetchMock.mock.calls.at(-1)?.[0])).toContain('/2/1/0');
  });

  it('c. layer.json fetch reject → 静默降级：全放行、瓦片请求照常（零回归）', async () => {
    responder = new Error('network down');
    const provider = new CoverageStubProvider();
    await vi.waitFor(() => expect(provider.coverageReady).toBe(false));

    // 降级确立：coverageReady=false → 范围内/外全部放行
    expect(provider.coverageReady).toBe(false);
    expect(provider.getTileDataAvailable(1, 1, 0)).toBe(true);
    expect(provider.getTileDataAvailable(9, 9, 9)).toBe(true);

    // 瓦片请求照常（decodeTile 已桩化 → 返回 mesh）
    expect(await provider.requestTileGeometry(1, 1, 0)).not.toBeNull();
  });

  it('d. available 层数超过 maximumLevel：超层查询走 maximumLevel 门，解析不越界', async () => {
    responder = layerJsonResponse(
      Array.from({ length: 14 }, () => [{ startX: 0, startY: 0, endX: 1, endY: 0 }])
    );
    const provider = new CoverageStubProvider({ maximumLevel: 5 });
    await vi.waitFor(() => expect(provider.coverageReady).toBe(true));
    expect(provider.coverageLevelCount).toBe(14);
    // maximumLevel 内：按覆盖判定
    expect(provider.getTileDataAvailable(5, 0, 0)).toBe(true);
    // 超层（z>max）：super maximumLevel 门先拦（覆盖数组不越界访问）
    expect(provider.getTileDataAvailable(6, 0, 0)).toBe(false);
    expect(provider.getTileDataAvailable(13, 0, 0)).toBe(false);
  });

  it('e. TerrainLayer 集成：范围外键被发射门消费（60s 退避 + 零瓦片 HTTP）；全范围对照正常发射', async () => {
    // 钉串：provider 侧 404/覆盖拒绝长退避常量语义（层侧 avail 门保持 5s
    // 短退避——false 有覆盖过滤（永久）与 provider 瞬态失败窗（5s 恢复）两种
    // 来源，长窗会把瞬态源标死=第三案教训）
    expect(TERRAIN_NO_DATA_RETRY_MS).toBe(60_000);

    // 段 1：available 全层仅 x=0 → 湖北 far 机位 selected/粗层全范围外
    responder = layerJsonResponse(
      Array.from({ length: 13 }, () => [{ startX: 0, startY: 0, endX: 0, endY: 0 }])
    );
    const provider = new CoverageStubProvider({ maximumLevel: 12 });
    await vi.waitFor(() => expect(provider.coverageReady).toBe(true));
    const layer = new TerrainLayer({ provider, maximumLevel: 12, maximumScreenSpaceError: 6.0 });
    const camera = new Camera();
    camera.setView({
      destination: { lon: 110.9, lat: 32.0, height: 0.02 * SEMI_MAJOR },
    });

    // 泵 4 帧：剪枝后省外子树不进选择集——selectedTiles === 0 才是正确行为
    // （第五轮：选择级剪枝让「名额被范围外键占光」从源头消失）
    const callIdxAtStart = fetchMock.mock.calls.length; // 跨用例共享 mock：只看本用例增量
    for (let i = 0; i < 4; i++) {
      layer.update(camera, 1080);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    expect(layer.stats.selectedTiles).toBe(0); // 省外子树整棵被剪，选择集为空
    expect(layer.stats.failedTiles).toBe(0);   // 零键可拦——发射门无事可做
    // 相机可见区（z≥4）零瓦片 HTTP：发射门拦下全部选外键。z1/z2 根级暖机
    // 请求是引擎既有行为（合成数据 z0 仅盖西半球所致），与本回归场景无关。
    // 仅统计本用例增量；layer.json 探测及其后台重试不算。
    const tileUrls = fetchMock.mock.calls
      .slice(callIdxAtStart)
      .filter((c) => !String(c[0]).includes('layer.json'))
      .map((c) => String(c[0]));
    const cameraAreaFetches = tileUrls.filter((u) => {
      const segs = u.split('/').filter(Boolean);
      const z = Number(segs.at(-3));
      return Number.isFinite(z) && z >= 4;
    });
    expect(cameraAreaFetches.length).toBe(0);

    // 段 1b（发射门消费语义回归闸，第四轮语义保留）：没有 isTileInCoverage 的
    // 桩 provider——省外键仍进选择集（selectedTiles > 0），发射门
    // （getTileDataAvailable=false，x≠0 拒绝）把范围外键全部拦下。
    class PlainStub01 implements TerrainProvider {
      readonly ready = true;
      readonly maximumLevel = 12;
      readonly tilingScheme = 'geographic' as const;
      readonly requests: string[] = [];
      async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
        this.requests.push(`${z}/${x}/${y}`);
        return stubMesh();
      }
      getTileDataAvailable(_z: number, x: number, _y: number): boolean {
        return x === 0;
      }
      destroy(): void {
        /* nothing */
      }
    }
    const stub01 = new PlainStub01();
    const layer01 = new TerrainLayer({ provider: stub01, maximumLevel: 12, maximumScreenSpaceError: 6.0 });
    const camera01 = new Camera();
    camera01.setView({
      destination: { lon: 110.9, lat: 32.0, height: 0.02 * SEMI_MAJOR },
    });
    for (let i = 0; i < 4; i++) {
      layer01.update(camera01, 1080);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    // 无剪枝信息：省外键进选择集（与段 1 的 0 形成对照）
    expect(layer01.stats.selectedTiles).toBeGreaterThan(0);
    // 门消费：requests 里无 x≠0 的键（发射门拦下，零泄漏）
    const outKeys = stub01.requests.filter((k) => Number(k.split('/')[1]) !== 0);
    expect(outKeys, `x≠0 请求漏拦：${outKeys.join(',')}`).toHaveLength(0);
    // 门标记生效：被拦键进入层侧失败退避
    expect(layer01.stats.failedTiles).toBeGreaterThan(0);

    // 段 2（对照）：全范围 available（x 全列 [0, 2^(z+1)-1] × y 全行 [0, 2^z-1]）
    responder = layerJsonResponse(
      Array.from({ length: 13 }, (_, z) => [
        { startX: 0, startY: 0, endX: 2 ** (z + 1) - 1, endY: 2 ** z - 1 },
      ])
    );
    const provider2 = new CoverageStubProvider({ maximumLevel: 12 });
    await vi.waitFor(() => expect(provider2.coverageReady).toBe(true));
    const layer2 = new TerrainLayer({ provider: provider2, maximumLevel: 12, maximumScreenSpaceError: 6.0 });
    const camera2 = new Camera();
    camera2.setView({
      destination: { lon: 110.9, lat: 32.0, height: 0.02 * SEMI_MAJOR },
    });
    const callIdxAtSec2 = fetchMock.mock.calls.length;
    for (let i = 0; i < 4; i++) {
      layer2.update(camera2, 1080);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    // 瓦片 HTTP 发生（仅本段增量，过滤口径）
    expect(
      fetchMock.mock.calls
        .slice(callIdxAtSec2)
        .filter((c) => !String(c[0]).includes('layer.json')).length
    ).toBeGreaterThan(0);
  });

  it('f. 选择级剪枝：范围外子树不进选择集（请求键全在覆盖内、零门标、对照剪少得多）', async () => {
    /** 泵 n 帧（真实时钟 flush）。 */
    const pump = async (l: TerrainLayer, c: Camera, n: number): Promise<void> => {
      for (let i = 0; i < n; i++) {
        l.update(c, 1080);
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    };
    /** far 机位（lat −80：z3 y=0 行 = lat [-90,-67.5] 腹地，height ~127km）。 */
    const farCamera = (lon: number): Camera => {
      const camera = new Camera();
      camera.setView({
        destination: { lon, lat: -80, height: 0.02 * SEMI_MAJOR },
      });
      return camera;
    };

    // 段 1（剪枝版）：Hubei 式覆盖——z0 全范围 + z1+ 仅 x=0 列，maxLevel=3
    responder = layerJsonResponse([
      [{ startX: 0, startY: 0, endX: 1, endY: 0 }],
      [{ startX: 0, startY: 0, endX: 0, endY: 0 }],
      [{ startX: 0, startY: 0, endX: 0, endY: 0 }],
      [{ startX: 0, startY: 0, endX: 0, endY: 0 }],
    ]);
    const pruned = new CoverageStubProvider({ maximumLevel: 3 });
    await vi.waitFor(() => expect(pruned.coverageReady).toBe(true));
    const layerP = new TerrainLayer({ provider: pruned, maximumLevel: 3, maximumScreenSpaceError: 6.0 });
    const cameraP = farCamera(-170); // z3 (x=0,y=0) 块腹地（lon[-180,-157.5]×lat[-90,-67.5]），可见区全在覆盖内
    await pump(layerP, cameraP, 4);

    // 核心断言 1：发射键全部在覆盖内（selected ⊆ coverage 的请求侧投影）
    expect(pruned.requests.length).toBeGreaterThan(0);
    const outOfCoverageRequests = pruned.requests.filter((k) => {
      const [z, x, y] = k.split('/').map(Number);
      return pruned.isTileInCoverage(z, x, y) === false;
    });
    expect(outOfCoverageRequests, `范围外请求：${outOfCoverageRequests.join(',')}`).toHaveLength(0);
    // 核心断言 2：零门标——范围外键根本不进选择集，发射门无键可拦
    expect(layerP.stats.failedTiles).toBe(0);
    // 核心断言 3：确实剪掉了东西——同机位全范围 provider（不剪）请求键更多
    responder = layerJsonResponse(
      Array.from({ length: 4 }, (_, z) => [
        { startX: 0, startY: 0, endX: 2 ** (z + 1) - 1, endY: 2 ** z - 1 },
      ])
    );
    const full = new CoverageStubProvider({ maximumLevel: 3 });
    await vi.waitFor(() => expect(full.coverageReady).toBe(true));
    const layerF = new TerrainLayer({ provider: full, maximumLevel: 3, maximumScreenSpaceError: 6.0 });
    await pump(layerF, farCamera(-170), 4); // 全范围对照（x 全列×y 全行）
    expect(full.requests.length > pruned.requests.length,
      `剪枝版 ${pruned.requests.length} 键 vs 全范围 ${full.requests.length} 键`)
      .toBe(true);
  });

  it('g. 瞬态失败不剪枝：getTileDataAvailable=false（TTL）不影响选择集', async () => {
    /** 泵 n 帧。 */
    const pump = async (l: TerrainLayer, c: Camera, n: number): Promise<void> => {
      for (let i = 0; i < n; i++) {
        l.update(c, 1080);
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    };

    // provider 层：TTL 键 getTileDataAvailable=false 但 isTileInCoverage 恒 true
    responder = layerJsonResponse(
      Array.from({ length: 3 }, () => [{ startX: 0, startY: 0, endX: 1, endY: 0 }])
    );
    const providerA = new CoverageStubProvider({ maximumLevel: 2 });
    await vi.waitFor(() => expect(providerA.coverageReady).toBe(true));
    providerA.decodeResult = null; // 泵帧中的请求全失败 → 全键进 provider TTL
    // 手动为 (1,0,0) 建立 TTL（该键可能被 SSE 细分而不在 selected，泵帧
    // 不一定请求到它——显式请求一次保证双门分离断言的前提成立）
    await providerA.requestTileGeometry(1, 0, 0);
    const layerA = new TerrainLayer({ provider: providerA, maximumLevel: 2, maximumScreenSpaceError: 6.0 });
    const camera = new Camera();
    camera.setView({
      // lon −170 / lat −60：z2 (x=0,y=0) 块腹地（lon[-180,-135]×lat[-90,-45]），
      // ±10° 可见区全在覆盖内（此前相机落在网格边界上 → 全剪光假阴性）
      destination: { lon: -170, lat: -60, height: 0.02 * SEMI_MAJOR },
    });
    await pump(layerA, camera, 2);
    const sa = layerA.stats.selectedTiles;
    expect(sa).toBeGreaterThan(0);
    providerA.decodeResult = stubMesh();

    // 对照层：同 available 同机位，无 TTL → 选择数一致
    const providerB = new CoverageStubProvider({ maximumLevel: 2 });
    await vi.waitFor(() => expect(providerB.coverageReady).toBe(true));
    const layerB = new TerrainLayer({ provider: providerB, maximumLevel: 2, maximumScreenSpaceError: 6.0 });
    await pump(layerB, camera, 2);
    const sb = layerB.stats.selectedTiles;
    expect(sb, `TTL 版选择数 ${sa} vs 无失败版 ${sb}`).toBe(sa);

    // provider 层双门分离断言：同一键，覆盖门放行、TTL 门拒绝
    expect(providerA.getTileDataAvailable(1, 0, 0)).toBe(false);
    expect(providerA.isTileInCoverage(1, 0, 0)).toBe(true);
  });

  it('h. 零回归：无 isTileInCoverage 的桩 provider（undefined → 不剪），选择与发射照常', async () => {
    class PlainStub implements TerrainProvider {
      readonly ready = true;
      readonly maximumLevel = 12;
      readonly tilingScheme = 'geographic' as const;
      readonly requests: string[] = [];
      async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
        this.requests.push(`${z}/${x}/${y}`);
        return stubMesh();
      }
      getTileDataAvailable(): boolean {
        return true;
      }
      destroy(): void {
        /* nothing */
      }
    }

    const provider = new PlainStub();
    const layer = new TerrainLayer({ provider, maximumLevel: 12, maximumScreenSpaceError: 6.0 });
    const camera = new Camera();
    camera.setView({
      destination: { lon: 110.9, lat: 32.0, height: 0.022 * SEMI_MAJOR },
    });
    for (let i = 0; i < 4; i++) {
      layer.update(camera, 1080);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    // undefined → 不剪：选择集非空、发射照常、渲染集非空
    expect(layer.stats.selectedTiles).toBeGreaterThan(0);
    expect(provider.requests.length).toBeGreaterThan(0);
    expect(layer.stats.renderTiles).toBeGreaterThan(0);
  });
});

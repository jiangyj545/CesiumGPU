/**
 * arcgisProvider.spec.ts —— ArcGIS MapServer 元数据解析 / LOD 偏移 /
 * ArcGisMapServerImageryProvider（tile 分支与 export 分支）。
 *
 * 夹具：tests/imagery/fixtures/arcgis-tiled.json（tileInfo + lods 0..4）、
 * arcgis-dynamic.json（无 tileInfo → export 模式）。
 *
 * 红-proof 思路：
 * - 把 `arcgisLevelOffset` 里的 log2 比值改成「固定 0」→ offset=3 与 `/tile/3/0/0`
 *   断言变红；
 * - 把 tile 模式的 y 也翻转（误用 TMS 逻辑）→ `/tile/2/3/1` 断言变红；
 * - 把 export 的 bbox 纬度顺序写反 → bbox 数值断言变红；
 * - 删掉 wkid 校验 → 4326 反例不再抛错 → 红。
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { TileKey } from '../../src/imagery/TileKey';
import {
  ArcGisMapServerImageryProvider,
  arcgisLevelOffset,
  parseArcGisMapServerInfo,
} from '../../src/imagery/ArcGisMapServerImageryProvider';

const FIXTURES = join(__dirname, 'fixtures');
const TILED_JSON = readFileSync(join(FIXTURES, 'arcgis-tiled.json'), 'utf8');
const DYNAMIC_JSON = readFileSync(join(FIXTURES, 'arcgis-dynamic.json'), 'utf8');
const BASE_RESOLUTION = 156543.03392804097;
const BASE_URL = 'https://example.com/arcgis/rest/services/World_Imagery/MapServer';

type FetchCall = { url: string; init: RequestInit | undefined };

function stubFetch(body: string, status = 200): FetchCall[] {
  const calls: FetchCall[] = [];
  const mock = vi.fn(async (url: string | URL, init?: RequestInit) => {
    calls.push({ url: String(url), init });
    return new Response(body, { status });
  });
  vi.stubGlobal('fetch', mock);
  return calls;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('parseArcGisMapServerInfo', () => {
  it('tiled 夹具：tileInfo / origin / lods 升序 / wkid=3857（取 latestWkid）', () => {
    const info = parseArcGisMapServerInfo(TILED_JSON);
    expect(info.wkid).toBe(3857);
    expect(info.tileInfo).not.toBeNull();
    expect(info.tileInfo!.rows).toBe(256);
    expect(info.tileInfo!.cols).toBe(256);
    expect(info.tileInfo!.originX).toBe(-20037508.342787);
    expect(info.tileInfo!.originY).toBe(20037508.342787);
    expect(info.tileInfo!.lods.map((l) => l.level)).toEqual([0, 1, 2, 3, 4]);
    expect(info.tileInfo!.lods[0].resolution).toBe(BASE_RESOLUTION);
  });

  it('dynamic 夹具：无 tileInfo → null；也接受已解析对象；lods 乱序时排序', () => {
    const dynamic = parseArcGisMapServerInfo(DYNAMIC_JSON);
    expect(dynamic.tileInfo).toBeNull();
    expect(dynamic.wkid).toBe(3857);

    const fromObject = parseArcGisMapServerInfo(JSON.parse(TILED_JSON));
    expect(fromObject.tileInfo!.lods).toHaveLength(5);

    const unsorted = parseArcGisMapServerInfo({
      tileInfo: {
        rows: 256,
        cols: 256,
        origin: { x: -1, y: 1 },
        spatialReference: { wkid: 102100 },
        lods: [
          { level: 2, resolution: BASE_RESOLUTION / 4 },
          { level: 0, resolution: BASE_RESOLUTION },
          { level: 1, resolution: BASE_RESOLUTION / 2 },
        ],
      },
    });
    expect(unsorted.wkid).toBe(102100);
    expect(unsorted.tileInfo!.lods.map((l) => l.level)).toEqual([0, 1, 2]);
  });

  it('反例：wkid 4326 / 缺 spatialReference / 缺 lods / 非法 lods / 缺 origin / error 响应 / 坏 JSON', () => {
    expect(() =>
      parseArcGisMapServerInfo({ spatialReference: { wkid: 4326 } })
    ).toThrow(/unsupported spatial reference wkid 4326/);
    expect(() => parseArcGisMapServerInfo({ tileInfo: { rows: 256, cols: 256 } })).toThrow(
      /tileInfo\.spatialReference\.wkid is required/
    );
    expect(() => parseArcGisMapServerInfo({})).toThrow(/spatialReference\.wkid is required/);
    expect(() =>
      parseArcGisMapServerInfo({
        tileInfo: {
          rows: 256,
          cols: 256,
          origin: { x: 0, y: 0 },
          spatialReference: { wkid: 3857 },
          lods: [],
        },
      })
    ).toThrow(/tileInfo\.lods must not be empty/);
    expect(() =>
      parseArcGisMapServerInfo({
        tileInfo: {
          rows: 256,
          cols: 256,
          origin: { x: 0, y: 0 },
          spatialReference: { wkid: 3857 },
          lods: [{ level: 0, resolution: -1 }],
        },
      })
    ).toThrow(/positive resolution/);
    expect(() =>
      parseArcGisMapServerInfo({
        tileInfo: {
          rows: 256,
          cols: 256,
          spatialReference: { wkid: 3857 },
          lods: [{ level: 0, resolution: BASE_RESOLUTION }],
        },
      })
    ).toThrow(/origin\.x \/ y must be numbers/);
    expect(() =>
      parseArcGisMapServerInfo({ error: { code: 499, message: 'Token Required' } })
    ).toThrow(/ArcGIS error response \(code 499\)/);
    expect(() => parseArcGisMapServerInfo('{ not json')).toThrow(/invalid JSON/);
    expect(() => parseArcGisMapServerInfo('[]')).toThrow(/expected a JSON object/);
  });
});

describe('arcgisLevelOffset', () => {
  it('标准 Web Mercator lods[0] → 0；更粗一级 → 1；更细一级 → -1；乱序取最小 level', () => {
    expect(arcgisLevelOffset([{ level: 0, resolution: BASE_RESOLUTION }])).toBe(0);
    expect(arcgisLevelOffset([{ level: 0, resolution: BASE_RESOLUTION * 2 }])).toBe(1);
    expect(arcgisLevelOffset([{ level: 0, resolution: BASE_RESOLUTION / 2 }])).toBe(-1);
    expect(
      arcgisLevelOffset([
        { level: 2, resolution: BASE_RESOLUTION * 4 },
        { level: 0, resolution: BASE_RESOLUTION * 2 },
      ])
    ).toBe(1);
  });

  it('D7：512px 瓦片按 cols 修正偏移（标准 512 服务 0、同分辨率双倍宽 +1）；tileCols 非正抛错', () => {
    expect(arcgisLevelOffset([{ level: 0, resolution: BASE_RESOLUTION / 2 }], 512)).toBe(0);
    expect(arcgisLevelOffset([{ level: 0, resolution: BASE_RESOLUTION }], 512)).toBe(1);
    expect(() => arcgisLevelOffset([{ level: 0, resolution: BASE_RESOLUTION }], 0)).toThrow(
      /tileCols must be a positive number/
    );
  });

  it('空列表 / 非法分辨率抛错', () => {
    expect(() => arcgisLevelOffset([])).toThrow(/must not be empty/);
    expect(() => arcgisLevelOffset([{ level: 0, resolution: 0 }])).toThrow(/positive number/);
  });
});

describe('ArcGisMapServerImageryProvider - 瓦片模式', () => {
  const info = parseArcGisMapServerInfo(TILED_JSON);

  it('构造函数：mode=tile / maximumLevel 由 lods 推导 / tileSize 取 cols', () => {
    const provider = new ArcGisMapServerImageryProvider({
      baseUrl: BASE_URL,
      tileInfo: info.tileInfo,
    });
    expect(provider.ready).toBe(true);
    expect(provider.mode).toBe('tile');
    expect(provider.levelOffset).toBe(0);
    expect(provider.maximumLevel).toBe(4);
    expect(provider.tileSize).toBe(256);
    // ArcGIS 行 0 在北（与 XYZ 同向）：TileKey(2, x=1, y=3) → /tile/2/3/1
    expect(provider.resolveUrl(new TileKey(2, 1, 3))).toBe(`${BASE_URL}/tile/2/3/1`);
    expect(provider.resolveUrl(new TileKey(0, 0, 0))).toBe(`${BASE_URL}/tile/0/0/0`);
  });

  it('lods 从更粗分辨率起（offset=1）：TileKey 0 级对应 ArcGIS 级 1', () => {
    const lods = [
      { level: 0, resolution: BASE_RESOLUTION * 2 },
      { level: 1, resolution: BASE_RESOLUTION },
      { level: 2, resolution: BASE_RESOLUTION / 2 },
    ];
    const provider = new ArcGisMapServerImageryProvider({
      baseUrl: BASE_URL,
      tileInfo: { rows: 256, cols: 256, originX: 0, originY: 0, lods },
    });
    expect(provider.levelOffset).toBe(1);
    expect(provider.maximumLevel).toBe(1);
    expect(provider.resolveUrl(new TileKey(0, 0, 0))).toBe(`${BASE_URL}/tile/1/0/0`);
    expect(provider.resolveUrl(new TileKey(1, 3, 2))).toBe(`${BASE_URL}/tile/2/2/3`);
  });

  it('基址带 query（如 token）时保留到瓦片 URL', () => {
    const provider = new ArcGisMapServerImageryProvider({
      baseUrl: `${BASE_URL}?token=abc`,
      tileInfo: info.tileInfo,
    });
    expect(provider.resolveUrl(new TileKey(0, 0, 0))).toBe(`${BASE_URL}/tile/0/0/0?token=abc`);
  });

  it('lods 不覆盖 TileKey 0 级时抛错', () => {
    expect(
      () =>
        new ArcGisMapServerImageryProvider({
          baseUrl: BASE_URL,
          tileInfo: {
            rows: 256,
            cols: 256,
            originX: 0,
            originY: 0,
            // offset = round(log2(4)) = 2 → TileKey 级 0 查 ArcGIS 级 2，lods 里没有 → 抛错
            lods: [{ level: 0, resolution: BASE_RESOLUTION * 4 }],
          },
        })
    ).toThrow(/does not cover TileKey level 0/);
  });

  it('D7：512px 服务（cols=512，0 级分辨率减半）偏移为 0，URL / tileSize / maximumLevel 正确', () => {
    const provider = new ArcGisMapServerImageryProvider({
      baseUrl: BASE_URL,
      tileInfo: {
        rows: 512,
        cols: 512,
        originX: 0,
        originY: 0,
        lods: [
          { level: 0, resolution: BASE_RESOLUTION / 2 },
          { level: 1, resolution: BASE_RESOLUTION / 4 },
        ],
      },
    });
    expect(provider.levelOffset).toBe(0);
    expect(provider.maximumLevel).toBe(1);
    expect(provider.tileSize).toBe(512);
    expect(provider.resolveUrl(new TileKey(0, 0, 0))).toBe(`${BASE_URL}/tile/0/0/0`);
    expect(provider.resolveUrl(new TileKey(1, 2, 3))).toBe(`${BASE_URL}/tile/1/3/2`);
  });

  it('D7：lods 起点 level 非 0（lods[0].level=2）时按基准级映射 TileKey 级', () => {
    const provider = new ArcGisMapServerImageryProvider({
      baseUrl: BASE_URL,
      tileInfo: {
        rows: 256,
        cols: 256,
        originX: 0,
        originY: 0,
        lods: [
          { level: 2, resolution: BASE_RESOLUTION },
          { level: 3, resolution: BASE_RESOLUTION / 2 },
          { level: 4, resolution: BASE_RESOLUTION / 4 },
        ],
      },
    });
    expect(provider.levelOffset).toBe(0);
    expect(provider.maximumLevel).toBe(2);
    expect(provider.resolveUrl(new TileKey(0, 0, 0))).toBe(`${BASE_URL}/tile/2/0/0`);
    expect(provider.resolveUrl(new TileKey(1, 1, 0))).toBe(`${BASE_URL}/tile/3/0/1`);
  });

  it('requestTile 非 2xx resolve null 且透传 headers', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    const calls = stubFetch('missing', 404);
    const provider = new ArcGisMapServerImageryProvider({
      baseUrl: BASE_URL,
      tileInfo: info.tileInfo,
      headers: { Authorization: 'Bearer x' },
    });
    await expect(provider.requestTile(new TileKey(1, 1, 0))).resolves.toBeNull();
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe(`${BASE_URL}/tile/1/0/1`);
    expect(calls[0].init?.headers).toEqual({ Authorization: 'Bearer x' });
  });
});

describe('ArcGisMapServerImageryProvider - export 模式', () => {
  it('无 tileInfo：默认最大级 18，URL 带 bbox/bboxSR/imageSR/size/format/f', () => {
    const provider = new ArcGisMapServerImageryProvider({ baseUrl: BASE_URL });
    expect(provider.mode).toBe('export');
    expect(provider.maximumLevel).toBe(18);
    expect(provider.tileSize).toBe(256);
    const url = provider.resolveUrl(new TileKey(1, 0, 0));
    expect(url.startsWith(`${BASE_URL}/export?bbox=`)).toBe(true);
    expect(url).toContain('&bboxSR=3857&imageSR=3857&size=256,256&format=png&f=image');
    const match = /[?&]bbox=([^&]+)/.exec(url);
    expect(match).not.toBeNull();
    const [x0, y0, x1, y1] = match![1].split(',').map(Number);
    // TileKey(1, 0, 0) = 西北象限：西 -180°、东 0°、南 0°、北 85.0511°（Web Mercator 上界）
    expect(x0).toBeCloseTo(-20037508.342789244, 1);
    expect(y0).toBeCloseTo(0, 6);
    expect(x1).toBeCloseTo(0, 6);
    expect(y1).toBeCloseTo(20037508.342789244, 1);
  });

  it('format 归一化（image/jpeg → jpg）与 tileSize 覆写；基址 query 透传', () => {
    const provider = new ArcGisMapServerImageryProvider({
      baseUrl: `${BASE_URL}?token=abc`,
      tileSize: 512,
      format: 'image/jpeg',
    });
    const url = provider.resolveUrl(new TileKey(0, 0, 0));
    expect(url).toContain('&size=512,512&format=jpg&f=image&token=abc');
    const [x0, y0, x1, y1] = /[?&]bbox=([^&]+)/.exec(url)![1].split(',').map(Number);
    expect(x0).toBeCloseTo(-20037508.342789244, 1);
    expect(x1).toBeCloseTo(20037508.342789244, 1);
    expect(y0).toBeCloseTo(-20037508.342789244, 1);
    expect(y1).toBeCloseTo(20037508.342789244, 1);
  });
});

describe('ArcGisMapServerImageryProvider.fromUrl', () => {
  beforeEach(() => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
  });

  it('tiled 元数据 → tile 模式；请求带 ?f=json 与 headers', async () => {
    const calls = stubFetch(TILED_JSON);
    const provider = await ArcGisMapServerImageryProvider.fromUrl(BASE_URL, {
      headers: { Authorization: 'Bearer test-token' },
    });
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe(`${BASE_URL}?f=json`);
    expect(calls[0].init?.headers).toEqual({ Authorization: 'Bearer test-token' });
    expect(provider.mode).toBe('tile');
    expect(provider.maximumLevel).toBe(4);
    expect(provider.headers).toEqual({ Authorization: 'Bearer test-token' });
    expect(provider.resolveUrl(new TileKey(2, 1, 3))).toBe(`${BASE_URL}/tile/2/3/1`);
  });

  it('dynamic 元数据 → export 模式；format / maximumLevel / tileSize 覆写生效', async () => {
    const calls = stubFetch(DYNAMIC_JSON);
    const provider = await ArcGisMapServerImageryProvider.fromUrl(BASE_URL, {
      maximumLevel: 12,
      tileSize: 512,
      format: 'jpg',
    });
    expect(calls[0].url).toBe(`${BASE_URL}?f=json`);
    expect(provider.mode).toBe('export');
    expect(provider.maximumLevel).toBe(12);
    expect(provider.tileSize).toBe(512);
    expect(provider.resolveUrl(new TileKey(0, 0, 0))).toContain('&size=512,512&format=jpg&f=image');
  });

  it('基址已有 query 时元数据拼 &f=json，瓦片 URL 保留 query', async () => {
    const calls = stubFetch(TILED_JSON);
    const provider = await ArcGisMapServerImageryProvider.fromUrl(`${BASE_URL}?token=abc`);
    expect(calls[0].url).toBe(`${BASE_URL}?token=abc&f=json`);
    expect(provider.resolveUrl(new TileKey(0, 0, 0))).toBe(`${BASE_URL}/tile/0/0/0?token=abc`);
  });

  it('非 2xx / 非 JSON / wkid 4326 分别 reject', async () => {
    stubFetch('nope', 403);
    await expect(ArcGisMapServerImageryProvider.fromUrl(BASE_URL)).rejects.toThrow(
      /metadata request failed \(HTTP 403\)/
    );
    stubFetch('<html>not json</html>');
    await expect(ArcGisMapServerImageryProvider.fromUrl(BASE_URL)).rejects.toThrow(/not valid JSON/);
    stubFetch('{"spatialReference":{"wkid":4326}}');
    await expect(ArcGisMapServerImageryProvider.fromUrl(BASE_URL)).rejects.toThrow(
      /unsupported spatial reference wkid 4326/
    );
  });
});

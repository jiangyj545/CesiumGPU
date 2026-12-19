/**
 * bingProvider.spec.ts —— Bing Imagery Metadata 解析 / quadkey / BingMapsImageryProvider。
 *
 * 夹具：tests/imagery/fixtures/bing-metadata.json。全程 mock fetch，不联网、不落真实 key。
 *
 * 红-proof 思路：
 * - 把 `quadkeyFromTile` 的位序写反（`(xBit << 1) | yBit`）→ `(3,3,5)` 得到 `231`，
 *   硬编码期望 `213` 变红；
 * - 把 `fromApiKey` 的空 key 校验挪到 fetch 之后 → 「无 key 抛错且 fetch 零调用」用例变红；
 * - 把 `parseBingMetadata` 的 `{quadkey}` 校验删掉 → 缺占位符反例不再抛错 → 红。
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { TileKey } from '../../src/imagery/TileKey';
import {
  BingMapsImageryProvider,
  parseBingMetadata,
  quadkeyFromTile,
} from '../../src/imagery/BingMapsImageryProvider';

const FIXTURES = join(__dirname, 'fixtures');
const BING_JSON = readFileSync(join(FIXTURES, 'bing-metadata.json'), 'utf8');

type FetchCall = { url: string; init: RequestInit | undefined };

function stubFetch(body: string, status = 200): { calls: FetchCall[]; mock: ReturnType<typeof vi.fn> } {
  const calls: FetchCall[] = [];
  const mock = vi.fn(async (url: string | URL, init?: RequestInit) => {
    calls.push({ url: String(url), init });
    return new Response(body, { status });
  });
  vi.stubGlobal('fetch', mock);
  return { calls, mock };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('parseBingMetadata', () => {
  it('解析夹具（文本 / 对象均可）：imageUrl / subdomains / tileSize / maximumLevel', () => {
    const fromText = parseBingMetadata(BING_JSON);
    const fromObject = parseBingMetadata(JSON.parse(BING_JSON));
    for (const meta of [fromText, fromObject]) {
      expect(meta.imageUrl).toBe('https://{s}.tiles.example.com/tiles/a{quadkey}.jpeg?g=1&mkt={culture}');
      expect(meta.subdomains).toEqual(['t0', 't1', 't2', 't3']);
      expect(meta.tileSize).toBe(256);
      expect(meta.imageHeight).toBe(256);
      expect(meta.maximumLevel).toBe(21);
    }
  });

  it('imageUrlSubdomains 缺省为空数组；imageHeight 缺省同 imageWidth', () => {
    const meta = parseBingMetadata({
      resourceSets: [
        {
          resources: [
            { imageWidth: 512, imageUrl: 'https://e/{quadkey}.png', zoomMax: 15.7 },
          ],
        },
      ],
    });
    expect(meta.subdomains).toEqual([]);
    expect(meta.tileSize).toBe(512);
    expect(meta.imageHeight).toBe(512);
    expect(meta.maximumLevel).toBe(15);
  });

  it('反例：缺 resourceSets / resources / imageUrl / imageWidth / zoomMax、缺 {quadkey}、坏 JSON', () => {
    expect(() => parseBingMetadata({})).toThrow(/missing resourceSets/);
    expect(() => parseBingMetadata({ resourceSets: [] })).toThrow(/missing resourceSets/);
    expect(() => parseBingMetadata({ resourceSets: [{}] })).toThrow(/missing resources/);
    expect(() =>
      parseBingMetadata({ resourceSets: [{ resources: [{ imageWidth: 256, zoomMax: 20 }] }] })
    ).toThrow(/missing imageUrl/);
    expect(() =>
      parseBingMetadata({
        resourceSets: [{ resources: [{ imageUrl: 'https://e/tiles/a.jpeg', imageWidth: 256, zoomMax: 20 }] }],
      })
    ).toThrow(/imageUrl must contain \{quadkey\}/);
    expect(() =>
      parseBingMetadata({
        resourceSets: [{ resources: [{ imageUrl: 'https://e/{quadkey}.jpeg', zoomMax: 20 }] }],
      })
    ).toThrow(/missing or invalid imageWidth/);
    expect(() =>
      parseBingMetadata({
        resourceSets: [{ resources: [{ imageUrl: 'https://e/{quadkey}.jpeg', imageWidth: 256 }] }],
      })
    ).toThrow(/missing or invalid zoomMax/);
    expect(() => parseBingMetadata('{ nope')).toThrow(/invalid JSON/);
    expect(() => parseBingMetadata('[]')).toThrow(/expected a JSON object/);
  });
});

describe('quadkeyFromTile', () => {
  it('标准编码（硬编码期望）', () => {
    expect(quadkeyFromTile(0, 0, 0)).toBe('');
    expect(quadkeyFromTile(1, 0, 0)).toBe('0');
    expect(quadkeyFromTile(1, 1, 0)).toBe('1');
    expect(quadkeyFromTile(1, 0, 1)).toBe('2');
    expect(quadkeyFromTile(1, 1, 1)).toBe('3');
    expect(quadkeyFromTile(2, 3, 2)).toBe('31');
    expect(quadkeyFromTile(3, 3, 5)).toBe('213');
    expect(quadkeyFromTile(3, 0, 0)).toBe('000');
    expect(quadkeyFromTile(3, 7, 7)).toBe('333');
  });

  it('越界 / 非整数抛 RangeError', () => {
    expect(() => quadkeyFromTile(-1, 0, 0)).toThrow(RangeError);
    expect(() => quadkeyFromTile(1.5, 0, 0)).toThrow(RangeError);
    expect(() => quadkeyFromTile(2, 4, 0)).toThrow(RangeError);
    expect(() => quadkeyFromTile(2, 0, -1)).toThrow(RangeError);
    expect(() => quadkeyFromTile(2, 0.5, 0)).toThrow(RangeError);
  });
});

describe('BingMapsImageryProvider 构造函数与 URL', () => {
  it('空模板 / 缺 {quadkey} 抛错；缺省 maximumLevel=18、tileSize=256、subdomains=[]', () => {
    expect(() => new BingMapsImageryProvider({ url: '  ' })).toThrow(/url template is required/);
    expect(() => new BingMapsImageryProvider({ url: 'https://e/tiles/a.jpeg' })).toThrow(
      /must contain \{quadkey\}/
    );
    const provider = new BingMapsImageryProvider({ url: 'https://e/{quadkey}.png' });
    expect(provider.ready).toBe(true);
    expect(provider.maximumLevel).toBe(18);
    expect(provider.tileSize).toBe(256);
    expect(provider.subdomains).toEqual([]);
    expect(provider.headers).toBeUndefined();
    expect(provider.resolveUrl(new TileKey(1, 1, 0))).toBe('https://e/1.png');
  });

  it('resolveUrl：quadkey 替换、{s} 子域轮换、{culture} 替换', () => {
    const meta = parseBingMetadata(BING_JSON);
    const provider = new BingMapsImageryProvider({
      url: meta.imageUrl,
      subdomains: meta.subdomains,
      maximumLevel: meta.maximumLevel,
      tileSize: meta.tileSize,
      culture: 'zh-CN',
    });
    // TileKey(3,3,5)：quadkey=213；子域索引 (3+5+3)%4=3 → t3
    expect(provider.resolveUrl(new TileKey(3, 3, 5))).toBe(
      'https://t3.tiles.example.com/tiles/a213.jpeg?g=1&mkt=zh-CN'
    );
    const noCulture = new BingMapsImageryProvider({
      url: meta.imageUrl,
      subdomains: meta.subdomains,
    });
    expect(noCulture.resolveUrl(new TileKey(3, 3, 5))).toBe(
      'https://t3.tiles.example.com/tiles/a213.jpeg?g=1&mkt='
    );
  });
});

describe('BingMapsImageryProvider.fromApiKey', () => {
  beforeEach(() => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
  });

  it('空 key 同步抛错且 fetch 零调用', () => {
    const { mock } = stubFetch(BING_JSON);
    expect(() => BingMapsImageryProvider.fromApiKey('')).toThrow('BingMapsImageryProvider: api key is required');
    expect(() => BingMapsImageryProvider.fromApiKey('   ')).toThrow('BingMapsImageryProvider: api key is required');
    expect(mock).not.toHaveBeenCalled();
  });

  it('成功：元数据 URL 逐字符、headers 透传、provider 字段来自元数据、key 不外泄', async () => {
    const { calls } = stubFetch(BING_JSON);
    const provider = await BingMapsImageryProvider.fromApiKey('secret-key', {
      imagerySet: 'AerialWithLabels',
      culture: 'zh-CN',
      headers: { Authorization: 'Bearer test-token' },
    });
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe(
      'https://dev.virtualearth.net/REST/v1/Imagery/Metadata/AerialWithLabels?uriScheme=https' +
        '&include=ImageryProviders&key=secret-key&mkt=zh-CN'
    );
    expect(calls[0].init?.headers).toEqual({ Authorization: 'Bearer test-token' });
    expect(provider.ready).toBe(true);
    expect(provider.maximumLevel).toBe(21);
    expect(provider.tileSize).toBe(256);
    expect(provider.subdomains).toEqual(['t0', 't1', 't2', 't3']);
    expect(provider.headers).toEqual({ Authorization: 'Bearer test-token' });
    expect(provider.url).not.toContain('secret-key');
    const tileUrl = provider.resolveUrl(new TileKey(3, 3, 5));
    expect(tileUrl).toBe('https://t3.tiles.example.com/tiles/a213.jpeg?g=1&mkt=zh-CN');
    expect(tileUrl).not.toContain('secret-key');
  });

  it('缺省 imagerySet=Aerial 且不追加 mkt', async () => {
    const { calls } = stubFetch(BING_JSON);
    await BingMapsImageryProvider.fromApiKey('k');
    expect(calls[0].url).toBe(
      'https://dev.virtualearth.net/REST/v1/Imagery/Metadata/Aerial?uriScheme=https&include=ImageryProviders&key=k'
    );
  });

  it('元数据 HTTP 401 / 非 JSON / 网络错误分别 reject，且错误文案不含 key', async () => {
    stubFetch('nope', 401);
    await expect(BingMapsImageryProvider.fromApiKey('secret-key')).rejects.toThrow(
      /metadata request failed \(HTTP 401\)/
    );
    stubFetch('<html/>');
    await expect(BingMapsImageryProvider.fromApiKey('secret-key')).rejects.toThrow(/not valid JSON/);

    const networkError = new Error('boom https://dev.virtualearth.net/...key=secret-key');
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw networkError;
      })
    );
    let message = '';
    await BingMapsImageryProvider.fromApiKey('secret-key').catch((error: unknown) => {
      message = error instanceof Error ? error.message : String(error);
    });
    expect(message).toMatch(/metadata request failed \(network error\)/);
    expect(message).not.toContain('secret-key');
  });

  it('requestTile 非 2xx resolve null（永不 reject）且带 headers', async () => {
    const { calls } = stubFetch('missing', 500);
    const provider = new BingMapsImageryProvider({
      url: 'https://ecn.{s}.tiles.example.com/tiles/a{quadkey}.jpeg',
      subdomains: ['t0', 't1'],
      headers: { Authorization: 'Bearer x' },
    });
    await expect(provider.requestTile(new TileKey(1, 1, 0))).resolves.toBeNull();
    expect(calls).toHaveLength(1);
    // TileKey(1,1,0)：子域索引 (1+0+1)%2=0 → t0
    expect(calls[0].url).toBe('https://ecn.t0.tiles.example.com/tiles/a1.jpeg');
    expect(calls[0].init?.headers).toEqual({ Authorization: 'Bearer x' });
  });
});

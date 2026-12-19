/**
 * ionResource.spec.ts – `IonResource.fromAssetId` 端点解析单测（全部 mock fetch，零真实网络）。
 *
 * 覆盖：
 *  ① buildIonEndpointUrl：缺省 server / 尾斜杠归一 / 自定义 server / 密钥 URL 编码；
 *     反例：非法 assetId / 空密钥 → 抛错；
 *  ② parseIonEndpoint：合法 3DTILES 响应 / 公开资产（无 accessToken）/ options 原样保留；
 *     反例：缺 url / 缺 type / accessToken 非字符串 / attributions 非法 → 抛错带路径；
 *  ③ fromAssetId（mock fetch）：请求 URL 精确匹配、Authorization 头产出、公开资产无 headers 键、
 *     返回对象可自由修改（每次新对象）、attributions 透传；
 *     反例：空密钥零 fetch、非 2xx、坏 JSON、坏结构、fetch 抛错时密钥脱敏（`<redacted>`）、
 *     错误文案不含 URL 与密钥。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  ION_DEFAULT_SERVER,
  IonResource,
  buildIonEndpointUrl,
  parseIonEndpoint,
} from '../../src/loader/IonResource';

const ACCOUNT_TOKEN = 'account-secret-token-abc/+/=&';
const ASSET_TOKEN = 'asset-bearer-token-xyz';

/** 合法 3DTILES 端点响应（带资产令牌 + 署名 + options）。 */
const okEndpointJson = {
  type: '3DTILES',
  url: 'https://assets.ion.cesium.com/tileset.json',
  accessToken: ASSET_TOKEN,
  attributions: [{ html: '<b>Cesium ion</b>', showOnScreen: true }],
  options: { catalogId: 12345 },
};

function mockFetchOnce(status: number, body: unknown) {
  const fetchMock = vi.fn(async (_input: string, _init?: unknown) =>
    new Response(
      typeof body === 'string' ? body : JSON.stringify(body),
      { status, statusText: status === 200 ? 'OK' : 'Not Found' },
    ));
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

describe('① buildIonEndpointUrl', () => {
  it('缺省 server + 尾斜杠归一 + 密钥 URL 编码', () => {
    expect(buildIonEndpointUrl(ION_DEFAULT_SERVER, 2275209, ACCOUNT_TOKEN))
      .toBe('https://api.cesium.com/v1/assets/2275209/endpoint?access_token=' + encodeURIComponent(ACCOUNT_TOKEN));
    expect(buildIonEndpointUrl('https://api.cesium.com/', 1, 't')).toBe(
      'https://api.cesium.com/v1/assets/1/endpoint?access_token=t');
    expect(buildIonEndpointUrl('https://api.cesium.com', 1, 't')).toBe(
      'https://api.cesium.com/v1/assets/1/endpoint?access_token=t');
    expect(buildIonEndpointUrl('https://custom-ion.example.com', 7, 'a b&c=d'))
      .toBe('https://custom-ion.example.com/v1/assets/7/endpoint?access_token=' + encodeURIComponent('a b&c=d'));
  });

  it('反例：assetId 非非负整数 / 空密钥 → 抛错', () => {
    expect(() => buildIonEndpointUrl(ION_DEFAULT_SERVER, -1, 't')).toThrow(/assetId must be a non-negative integer/);
    expect(() => buildIonEndpointUrl(ION_DEFAULT_SERVER, 1.5, 't')).toThrow(/assetId must be a non-negative integer/);
    expect(() => buildIonEndpointUrl(ION_DEFAULT_SERVER, 1, '  ')).toThrow(/accessToken must be a non-empty string/);
  });
});

describe('② parseIonEndpoint', () => {
  it('合法 3DTILES 响应：字段原样保留', () => {
    const endpoint = parseIonEndpoint(okEndpointJson);
    expect(endpoint).toEqual({
      type: '3DTILES',
      url: 'https://assets.ion.cesium.com/tileset.json',
      accessToken: ASSET_TOKEN,
      attributions: [{ html: '<b>Cesium ion</b>', showOnScreen: true }],
      options: { catalogId: 12345 },
    });
  });

  it('公开资产：无 accessToken → null；缺 attributions → 空数组；缺 options → 无 options 键', () => {
    const endpoint = parseIonEndpoint({ type: 'IMAGERY', url: 'https://t.example.com/{z}/{x}.png' });
    expect(endpoint.accessToken).toBeNull();
    expect(endpoint.attributions).toEqual([]);
    expect('options' in endpoint).toBe(false);
  });

  it('空串 accessToken 归一为 null；署名缺省字段补默认值', () => {
    const endpoint = parseIonEndpoint({ type: '3DTILES', url: 'u', accessToken: '', attributions: [{ showOnScreen: true }] });
    expect(endpoint.accessToken).toBeNull();
    expect(endpoint.attributions).toEqual([{ html: '', showOnScreen: true }]);
  });

  it('反例：缺 url / 缺 type / accessToken 非字符串 / attributions 非法 / 非对象 → 抛错', () => {
    expect(() => parseIonEndpoint(null)).toThrow(/must be an object/);
    expect(() => parseIonEndpoint({ url: 'u' })).toThrow(/non-empty "type"/);
    expect(() => parseIonEndpoint({ type: '3DTILES' })).toThrow(/non-empty "url"/);
    expect(() => parseIonEndpoint({ type: '3DTILES', url: 'u', accessToken: 42 })).toThrow(/"accessToken" must be a string/);
    expect(() => parseIonEndpoint({ type: '3DTILES', url: 'u', attributions: 'nope' })).toThrow(/"attributions" must be an array/);
    expect(() => parseIonEndpoint({ type: '3DTILES', url: 'u', attributions: [{ html: 1 }] })).toThrow(/attributions\[0\]\.html must be a string/);
    expect(() => parseIonEndpoint({ type: '3DTILES', url: 'u', options: [] })).toThrow(/"options" must be an object/);
  });
});

describe('③ IonResource.fromAssetId（mock fetch）', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('成功路径：请求 URL 精确匹配、Authorization 头、字段透传', async () => {
    const fetchMock = mockFetchOnce(200, okEndpointJson);
    const resource = await IonResource.fromAssetId(2275209, { accessToken: ACCOUNT_TOKEN });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0]?.[0]).toBe(
      'https://api.cesium.com/v1/assets/2275209/endpoint?access_token=' + encodeURIComponent(ACCOUNT_TOKEN));
    expect(resource.url).toBe('https://assets.ion.cesium.com/tileset.json');
    expect(resource.type).toBe('3DTILES');
    expect(resource.attributions).toEqual([{ html: '<b>Cesium ion</b>', showOnScreen: true }]);
    expect(resource.toTilesetOptions()).toEqual({
      url: 'https://assets.ion.cesium.com/tileset.json',
      headers: { Authorization: `Bearer ${ASSET_TOKEN}` },
    });
  });

  it('自定义 server + 附加请求头：fetch 第二参携带 headers', async () => {
    const fetchMock = mockFetchOnce(200, { type: '3DTILES', url: 'u' });
    await IonResource.fromAssetId(9, { accessToken: 'tok', server: 'https://ion.corp/', headers: { 'X-Proxy': 'gw' } });
    expect(fetchMock.mock.calls[0]?.[0]).toBe('https://ion.corp/v1/assets/9/endpoint?access_token=tok');
    expect(fetchMock.mock.calls[0]?.[1]).toEqual({ headers: { 'X-Proxy': 'gw' } });
  });

  it('公开资产：toTilesetOptions 只有 url、无 headers 键', async () => {
    mockFetchOnce(200, { type: 'TERRAIN', url: 'https://terrain.example.com' });
    const resource = await IonResource.fromAssetId(1, { accessToken: 'tok' });
    expect(resource.toTilesetOptions()).toEqual({ url: 'https://terrain.example.com' });
    expect('headers' in resource.toTilesetOptions()).toBe(false);
  });

  it('toTilesetOptions 每次返回新对象（改返回值不影响下一次）', async () => {
    mockFetchOnce(200, okEndpointJson);
    const resource = await IonResource.fromAssetId(2, { accessToken: 'tok' });
    const first = resource.toTilesetOptions();
    expect(first.headers).toBeDefined();
    if (first.headers) first.headers.Authorization = 'Bearer hacked';
    expect(resource.toTilesetOptions().headers).toEqual({ Authorization: `Bearer ${ASSET_TOKEN}` });
  });

  it('反例：空 / 空白密钥 → 抛错且 fetch 零调用', async () => {
    const fetchMock = mockFetchOnce(200, okEndpointJson);
    await expect(IonResource.fromAssetId(1, { accessToken: '' })).rejects.toThrow(/accessToken is required/);
    await expect(IonResource.fromAssetId(1, { accessToken: '   ' })).rejects.toThrow(/accessToken is required/);
    await expect(IonResource.fromAssetId(-2, { accessToken: 'tok' })).rejects.toThrow(/assetId must be a non-negative integer/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('反例：非 2xx → 抛错带状态码，文案不含 URL 与密钥', async () => {
    mockFetchOnce(404, { errorMessage: 'nope' });
    let caught: Error | undefined;
    try {
      await IonResource.fromAssetId(40404, { accessToken: ACCOUNT_TOKEN });
    } catch (error) {
      caught = error instanceof Error ? error : new Error(String(error));
    }
    expect(caught?.message).toMatch(/asset 40404 failed \(404 Not Found\)/);
    expect(caught?.message).not.toContain(ACCOUNT_TOKEN);
    expect(caught?.message).not.toContain('access_token');
  });

  it('反例：响应非 JSON → 抛错', async () => {
    mockFetchOnce(200, '<html>bad</html>');
    await expect(IonResource.fromAssetId(3, { accessToken: 'tok' })).rejects.toThrow(/is not valid JSON/);
  });

  it('反例：结构非法（缺 url）→ 抛错带 assetId 且文案无密钥', async () => {
    mockFetchOnce(200, { type: '3DTILES' });
    await expect(IonResource.fromAssetId(77, { accessToken: ACCOUNT_TOKEN }))
      .rejects.toThrow(/invalid endpoint response for asset 77/);
  });

  it('反例：fetch 抛错且错误文案回显完整 URL（含密钥）→ 密钥被替换为 <redacted>', async () => {
    const fullUrl = `https://api.cesium.com/v1/assets/1/endpoint?access_token=${encodeURIComponent(ACCOUNT_TOKEN)}`;
    vi.stubGlobal('fetch', vi.fn(async () => { throw new Error(`network error for ${fullUrl}`); }));
    let caught: Error | undefined;
    try {
      await IonResource.fromAssetId(1, { accessToken: ACCOUNT_TOKEN });
    } catch (error) {
      caught = error instanceof Error ? error : new Error(String(error));
    }
    expect(caught).toBeInstanceOf(Error);
    expect(caught?.message).toContain('<redacted>');
    expect(caught?.message).not.toContain(ACCOUNT_TOKEN);
    expect(caught?.message).not.toContain(encodeURIComponent(ACCOUNT_TOKEN));
  });

  it('整个过程不向 console 泄漏任何内容（含密钥检查）', async () => {
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    mockFetchOnce(200, okEndpointJson);
    await IonResource.fromAssetId(5, { accessToken: ACCOUNT_TOKEN });
    mockFetchOnce(500, {});
    await expect(IonResource.fromAssetId(5, { accessToken: ACCOUNT_TOKEN })).rejects.toThrow();
    const logged = [logSpy, warnSpy, errSpy].flatMap((spy) => spy.mock.calls.map((call) => String(call[0])));
    expect(logged).toEqual([]);
  });
});

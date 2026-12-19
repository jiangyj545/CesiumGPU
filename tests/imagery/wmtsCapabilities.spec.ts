/**
 * wmtsCapabilities.spec.ts —— WMTS GetCapabilities 解析 / 请求协商 / fromUrl 自动协商。
 *
 * 夹具：tests/imagery/fixtures/wmts-kvp.xml（含 GetTile KVP 端点；第 4 级
 * MatrixWidth=15 用于锁 maximumLevel 截断）、wmts-rest.xml（无 GetTile 端点、
 * 两个 ResourceURL 模板）。另含内联 XML 构造畸形 / 非 Web Mercator / 双花括号反例。
 *
 * 红-proof 思路：
 * - 把 resolveWmtsRequest 的 maximumLevel 判据（MatrixWidth===MatrixHeight===2^level）
 *   去掉或改成只数矩阵个数 → 夹具第 4 级 15x15 不再触发截断，`maximumLevel === 3`
 *   与告警断言立刻变红；
 * - 把 `flipTmsY` 类同款 —— 见 tmsProvider.spec.ts；
 * - 把 `&&` 改成 `||` → 第 4 级 15x15 仍会截断（因为都错），故夹具另设「只错一边」的
 *   内联用例锁住 `&&`。
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { TileKey } from '../../src/imagery/TileKey';
import { buildWmtsTileUrl, WmtsImageryProvider } from '../../src/imagery/WmsWmtsProvider';
import {
  buildGetCapabilitiesUrl,
  parseWmtsCapabilities,
  resolveWmtsRequest,
} from '../../src/imagery/WmtsCapabilities';

const FIXTURES = join(__dirname, 'fixtures');
const KVP_XML = readFileSync(join(FIXTURES, 'wmts-kvp.xml'), 'utf8');
const REST_XML = readFileSync(join(FIXTURES, 'wmts-rest.xml'), 'utf8');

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

describe('buildGetCapabilitiesUrl', () => {
  it('普通 URL / 已有 query / 末尾多余 ? 的拼接逐字符正确', () => {
    expect(buildGetCapabilitiesUrl('https://example.com/wmts')).toBe(
      'https://example.com/wmts?SERVICE=WMTS&REQUEST=GetCapabilities&VERSION=1.0.0'
    );
    expect(buildGetCapabilitiesUrl('https://example.com/wmts?apikey=1')).toBe(
      'https://example.com/wmts?apikey=1&SERVICE=WMTS&REQUEST=GetCapabilities&VERSION=1.0.0'
    );
    expect(buildGetCapabilitiesUrl('https://example.com/wmts?')).toBe(
      'https://example.com/wmts?SERVICE=WMTS&REQUEST=GetCapabilities&VERSION=1.0.0'
    );
    expect(buildGetCapabilitiesUrl('  https://example.com/wmts&  ')).toBe(
      'https://example.com/wmts?SERVICE=WMTS&REQUEST=GetCapabilities&VERSION=1.0.0'
    );
  });

  it('空 URL 抛错', () => {
    expect(() => buildGetCapabilitiesUrl('   ')).toThrow(/base URL is required/);
  });
});

describe('parseWmtsCapabilities', () => {
  it('解析 KVP 夹具：图层、样式、格式、矩阵集、HTTP GET 入口', () => {
    const caps = parseWmtsCapabilities(KVP_XML);
    expect(caps.serviceTitle).toBe('Fixture WMTS');
    expect(caps.layers.map((l) => l.identifier)).toEqual(['img', 'alt']);
    expect(caps.layers[0].formats).toEqual(['image/jpeg', 'image/png']);
    expect(caps.layers[0].styles).toEqual(['default', 'dark']);
    expect(caps.layers[0].tileMatrixSetLinks).toEqual(['EPSG:3857']);
    expect(caps.layers[0].resourceUrls).toEqual([]);
    expect(caps.operations.getTileKvpHref).toBe('https://example.com/wmts');
    expect(caps.operations.getCapabilitiesHref).toBe('https://example.com/wmts');
    expect(caps.tileMatrixSets.map((s) => s.identifier)).toEqual(['EPSG:3857', 'EPSG:4326']);
    const mercator = caps.tileMatrixSets[0];
    expect(mercator.supportedCrs).toBe('urn:ogc:def:crs:EPSG::3857');
    expect(mercator.tileMatrices).toHaveLength(6);
    expect(mercator.tileMatrices[0]).toEqual({
      identifier: 'EPSG:3857:0',
      scaleDenominator: 559082264.0287178,
      topLeftCorner: [-20037508.342789244, 20037508.342789244],
      tileWidth: 256,
      tileHeight: 256,
      matrixWidth: 1,
      matrixHeight: 1,
    });
    expect(caps.warnings).toEqual([]);
  });

  it('解析 REST 夹具：Service/Title 回退、ResourceURL 模板与格式', () => {
    const caps = parseWmtsCapabilities(REST_XML);
    expect(caps.serviceTitle).toBe('Fixture REST WMTS');
    expect(caps.operations.getTileKvpHref).toBeUndefined();
    expect(caps.layers[0].resourceUrls).toHaveLength(2);
    expect(caps.layers[0].resourceUrls[1]).toEqual({
      resourceType: 'tile',
      format: 'image/png',
      template: 'https://tiles.example.com/wmts/1.0.0/img/{Style}/{TileMatrixSet}/{TileMatrix}/{TileRow}/{TileCol}.png',
    });
    expect(caps.tileMatrixSets[0].tileMatrices.map((m) => m.identifier)).toEqual(['0', '1', '2']);
  });

  it('非 Capabilities 根 / 缺 Contents 抛错；畸形子项跳过并告警', () => {
    expect(() => parseWmtsCapabilities('<html><body/></html>')).toThrow(/expected <Capabilities> root/);
    expect(() => parseWmtsCapabilities('<Capabilities><Service/></Capabilities>')).toThrow(/missing <Contents>/);

    const caps = parseWmtsCapabilities(
      '<Capabilities><ServiceIdentification><Title>Svc</Title></ServiceIdentification><Contents>' +
        '<Layer><Title>no id</Title><Format>image/png</Format></Layer>' +
        '<Layer><Identifier>ok</Identifier><Format>image/png</Format>' +
        '<ResourceURL resourceType="tile"/></Layer>' +
        '<TileMatrixSet><Identifier>tms</Identifier><SupportedCRS>EPSG:3857</SupportedCRS>' +
        '<TileMatrix><Identifier>0</Identifier></TileMatrix>' +
        '<TileMatrix><ScaleDenominator>10</ScaleDenominator></TileMatrix>' +
        '<TileMatrix><Identifier>1</Identifier><ScaleDenominator>5</ScaleDenominator><MatrixWidth>2</MatrixWidth><MatrixHeight>2</MatrixHeight></TileMatrix>' +
        '</TileMatrixSet>' +
        '</Contents></Capabilities>'
    );
    expect(caps.layers.map((l) => l.identifier)).toEqual(['ok']);
    expect(caps.layers[0].resourceUrls).toEqual([]);
    expect(caps.tileMatrixSets[0].tileMatrices.map((m) => m.identifier)).toEqual(['1']);
    expect(caps.warnings).toHaveLength(4);
    expect(caps.warnings.join('\n')).toMatch(/缺少 <Identifier> 的 <Layer>/);
    expect(caps.warnings.join('\n')).toMatch(/缺少 template 的 <ResourceURL>/);
    expect(caps.warnings.join('\n')).toMatch(/缺少有效 ScaleDenominator/);
    expect(caps.warnings.join('\n')).toMatch(/缺少 <Identifier> 的 <TileMatrix>/);
  });
});

describe('resolveWmtsRequest - KVP 自动协商', () => {
  const caps = parseWmtsCapabilities(KVP_XML);

  it('自动选层 / png 优先 / default 样式 / 3857 矩阵集 / maximumLevel 截断为 3', () => {
    const resolved = resolveWmtsRequest(caps, { baseUrl: 'https://example.com/wmts' });
    expect(resolved.options).toEqual({
      baseUrl: 'https://example.com/wmts',
      mode: 'kvp',
      layer: 'img',
      style: 'default',
      tileMatrixSetID: 'EPSG:3857',
      tileMatrixLabels: ['EPSG:3857:0', 'EPSG:3857:1', 'EPSG:3857:2', 'EPSG:3857:3', 'EPSG:3857:4', 'EPSG:3857:5'],
      format: 'image/png',
    });
    // 第 4 级 MatrixWidth/Height = 15 != 16 → 截断为 3（红-proof：去掉判据则此处失败）
    expect(resolved.maximumLevel).toBe(3);
    expect(resolved.warnings).toHaveLength(1);
    expect(resolved.warnings[0]).toContain('maximumLevel 截断为 3');
  });

  it('KVP URL 逐字符正确（矩阵标签取 TileMatrix 标识）', () => {
    const { options } = resolveWmtsRequest(caps, { baseUrl: 'https://example.com/wmts' });
    expect(buildWmtsTileUrl(new TileKey(2, 3, 1), options)).toBe(
      'https://example.com/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=img&STYLE=default' +
        '&FORMAT=image/png&TileMatrixSet=EPSG:3857&TileMatrix=EPSG:3857:2&TileRow=1&TileCol=3'
    );
  });

  it('显式 layer / style / format 生效；alt 层只有 jpeg 时选 jpeg', () => {
    const alt = resolveWmtsRequest(caps, { layer: 'alt' });
    expect(alt.options.layer).toBe('alt');
    expect(alt.options.format).toBe('image/jpeg');

    const dark = resolveWmtsRequest(caps, { layer: 'img', style: 'dark', format: 'image/jpeg' });
    expect(dark.options.style).toBe('dark');
    expect(dark.options.format).toBe('image/jpeg');
  });

  it('不存在的 layer 抛错，文案带服务名与可选层列表', () => {
    expect(() => resolveWmtsRequest(caps, { layer: 'missing' })).toThrow(
      /Fixture WMTS.*missing.*img, alt/
    );
  });

  it('不存在的 style / format 回退并告警', () => {
    const resolved = resolveWmtsRequest(caps, { style: 'neon', format: 'image/webp' });
    expect(resolved.options.style).toBe('default');
    expect(resolved.options.format).toBe('image/png');
    expect(resolved.warnings.join('\n')).toMatch(/不含样式 neon/);
    expect(resolved.warnings.join('\n')).toMatch(/不含格式 image\/webp/);
  });

  it('显式指定 EPSG:4326 矩阵集抛「仅支持 Web Mercator 矩阵集」', () => {
    expect(() => resolveWmtsRequest(caps, { tileMatrixSet: 'EPSG:4326' })).toThrow(
      /仅支持 Web Mercator 矩阵集.*EPSG:4326/
    );
  });

  it('显式指定不存在的矩阵集抛错并列出可选矩阵集', () => {
    expect(() => resolveWmtsRequest(caps, { tileMatrixSet: 'EPSG:900913' })).toThrow(
      /不含矩阵集 "EPSG:900913".*EPSG:3857, EPSG:4326/
    );
  });

  it('自动选矩阵集时优先 layer.tileMatrixSetLinks 命中的 Web Mercator 集合，否则回落全局', () => {
    const matrix = (id: string): string =>
      `<TileMatrix><Identifier>${id}:0</Identifier><ScaleDenominator>1</ScaleDenominator>` +
      '<MatrixWidth>1</MatrixWidth><MatrixHeight>1</MatrixHeight></TileMatrix>';
    const capsLinked = parseWmtsCapabilities(
      '<Capabilities><Contents>' +
        '<Layer><Identifier>a</Identifier><Format>image/png</Format>' +
        '<TileMatrixSetLink><TileMatrixSet>second</TileMatrixSet></TileMatrixSetLink></Layer>' +
        '<Layer><Identifier>b</Identifier><Format>image/png</Format></Layer>' +
        `<TileMatrixSet><Identifier>first</Identifier><SupportedCRS>EPSG:3857</SupportedCRS>${matrix('first')}</TileMatrixSet>` +
        `<TileMatrixSet><Identifier>second</Identifier><SupportedCRS>EPSG:3857</SupportedCRS>${matrix('second')}</TileMatrixSet>` +
        '</Contents><OperationsMetadata><Operation name="GetTile"><DCP><HTTP>' +
        '<Get href="https://example.com/wmts"/></HTTP></DCP></Operation></OperationsMetadata></Capabilities>'
    );
    expect(resolveWmtsRequest(capsLinked, { layer: 'a' }).options.tileMatrixSetID).toBe('second');
    // No link declared → global first Web Mercator set.
    expect(resolveWmtsRequest(capsLinked, { layer: 'b' }).options.tileMatrixSetID).toBe('first');
  });

  it('文档只有非 Web Mercator 矩阵集时抛错（带服务名与可选层）', () => {
    const caps4326 = parseWmtsCapabilities(
      '<Capabilities><ServiceIdentification><Title>Only 4326</Title></ServiceIdentification><Contents>' +
        '<Layer><Identifier>a</Identifier><Format>image/png</Format></Layer>' +
        '<TileMatrixSet><Identifier>geo</Identifier><SupportedCRS>urn:ogc:def:crs:EPSG::4326</SupportedCRS>' +
        '<TileMatrix><Identifier>0</Identifier><ScaleDenominator>1</ScaleDenominator><MatrixWidth>1</MatrixWidth><MatrixHeight>1</MatrixHeight></TileMatrix>' +
        '</TileMatrixSet></Contents></Capabilities>'
    );
    expect(() => resolveWmtsRequest(caps4326)).toThrow(/Only 4326.*仅支持 Web Mercator.*可选图层: a/);
  });

  it('矩阵只错一边（Height 不符）也会截断 —— 锁住 && 判据', () => {
    const capsOdd = parseWmtsCapabilities(
      '<Capabilities><ServiceIdentification><Title>Odd</Title></ServiceIdentification><Contents>' +
        '<Layer><Identifier>a</Identifier><Format>image/png</Format></Layer>' +
        '<TileMatrixSet><Identifier>t</Identifier><SupportedCRS>EPSG:3857</SupportedCRS>' +
        '<TileMatrix><Identifier>0</Identifier><ScaleDenominator>3</ScaleDenominator><MatrixWidth>1</MatrixWidth><MatrixHeight>1</MatrixHeight></TileMatrix>' +
        '<TileMatrix><Identifier>1</Identifier><ScaleDenominator>2</ScaleDenominator><MatrixWidth>2</MatrixWidth><MatrixHeight>3</MatrixHeight></TileMatrix>' +
        '</TileMatrixSet></Contents><OperationsMetadata><Operation name="GetTile"><DCP><HTTP>' +
        '<Get href="https://example.com/wmts"/></HTTP></DCP></Operation></OperationsMetadata></Capabilities>'
    );
    const resolved = resolveWmtsRequest(capsOdd);
    expect(resolved.maximumLevel).toBe(0);
    expect(resolved.warnings.join('\n')).toMatch(/第 1 级.*2\/3.*截断为 0/);
  });

  it('第 0 级矩阵尺寸就不对时抛错', () => {
    const capsBad = parseWmtsCapabilities(
      '<Capabilities><Contents><Layer><Identifier>a</Identifier><Format>image/png</Format></Layer>' +
        '<TileMatrixSet><Identifier>t</Identifier><SupportedCRS>EPSG:3857</SupportedCRS>' +
        '<TileMatrix><Identifier>0</Identifier><ScaleDenominator>1</ScaleDenominator><MatrixWidth>2</MatrixWidth><MatrixHeight>2</MatrixHeight></TileMatrix>' +
        '</TileMatrixSet></Contents></Capabilities>'
    );
    expect(() => resolveWmtsRequest(capsBad)).toThrow(/第 0 级不满足 MatrixWidth=MatrixHeight=1/);
  });

  it('GetTile 端点自带 query 时挪进 extraParams；调用方 extraParams 合并', () => {
    const capsQuery = parseWmtsCapabilities(
      '<Capabilities><Contents><Layer><Identifier>a</Identifier><Format>image/png</Format></Layer>' +
        '<TileMatrixSet><Identifier>t</Identifier><SupportedCRS>EPSG:3857</SupportedCRS>' +
        '<TileMatrix><Identifier>0</Identifier><ScaleDenominator>1</ScaleDenominator><MatrixWidth>1</MatrixWidth><MatrixHeight>1</MatrixHeight></TileMatrix>' +
        '</TileMatrixSet></Contents><OperationsMetadata><Operation name="GetTile"><DCP><HTTP>' +
        '<Get href="https://example.com/wmts?map=foo.map&amp;"/></HTTP></DCP></Operation></OperationsMetadata></Capabilities>'
    );
    const resolved = resolveWmtsRequest(capsQuery, { extraParams: 'token=abc' });
    expect(resolved.options.baseUrl).toBe('https://example.com/wmts');
    expect(resolved.options.extraParams).toBe('map=foo.map&token=abc');
    expect(buildWmtsTileUrl(new TileKey(0, 0, 0), resolved.options)).toBe(
      'https://example.com/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=a&STYLE=default' +
        '&FORMAT=image/png&TileMatrixSet=t&TileMatrix=0&TileRow=0&TileCol=0&map=foo.map&token=abc'
    );
  });
});

describe('resolveWmtsRequest - REST 模式', () => {
  const caps = parseWmtsCapabilities(REST_XML);

  it('无 GetTile 端点时自动选 REST，模板占位符替换且按格式选模板（baseUrl query 并入 extraParams）', () => {
    const resolved = resolveWmtsRequest(caps, { baseUrl: 'https://tiles.example.com/wmts?X=1' });
    expect(resolved.options.mode).toBe('rest');
    expect(resolved.options.baseUrl).toBe('https://tiles.example.com/wmts');
    expect(resolved.options.extraParams).toBe('X=1');
    expect(resolved.options.urlTemplate).toBe(
      'https://tiles.example.com/wmts/1.0.0/img/default/EPSG:3857/{TileMatrix}/{y}/{x}.png'
    );
    expect(resolved.maximumLevel).toBe(2);
    expect(resolved.warnings).toEqual([]);
    expect(buildWmtsTileUrl(new TileKey(1, 1, 0), resolved.options)).toBe(
      'https://tiles.example.com/wmts/1.0.0/img/default/EPSG:3857/1/0/1.png?X=1'
    );
  });

  it('未知占位符（{Time}）原样保留并告警；双花括号 {{TileMatrix}} 兼容', () => {
    const dims = resolveWmtsRequest(caps, { layer: 'dims', extraParams: 'token=abc' });
    expect(dims.options.urlTemplate).toBe(
      'https://tiles.example.com/wmts/1.0.0/dims/default/EPSG:3857/{TileMatrix}/{y}/{x}.png?time={Time}'
    );
    expect(dims.warnings.join('\n')).toMatch(/\{Time\} 不受支持/);
    // Template already has a query → extraParams uses '&'.
    expect(buildWmtsTileUrl(new TileKey(1, 1, 0), dims.options)).toBe(
      'https://tiles.example.com/wmts/1.0.0/dims/default/EPSG:3857/1/0/1.png?time={Time}&token=abc'
    );

    const capsBraces = parseWmtsCapabilities(
      '<Capabilities><Contents><Layer><Identifier>a</Identifier><Format>image/png</Format>' +
        '<Style><Identifier>default</Identifier></Style>' +
        '<ResourceURL resourceType="tile" format="image/png" template="https://e/{{TileMatrixSet}}/{{Style}}/{{TileMatrix}}/{{TileRow}}/{{TileCol}}.png"/>' +
        '</Layer><TileMatrixSet><Identifier>EPSG:3857</Identifier><SupportedCRS>EPSG:3857</SupportedCRS>' +
        '<TileMatrix><Identifier>0</Identifier><ScaleDenominator>1</ScaleDenominator><MatrixWidth>1</MatrixWidth><MatrixHeight>1</MatrixHeight></TileMatrix>' +
        '</TileMatrixSet></Contents></Capabilities>'
    );
    const resolved = resolveWmtsRequest(capsBraces, { baseUrl: 'https://e' });
    expect(resolved.options.urlTemplate).toBe('https://e/EPSG:3857/default/{TileMatrix}/{y}/{x}.png');
    expect(resolved.warnings).toEqual([]);
  });

  it('D4/D5：非数字 TileMatrix Identifier 走 REST 模板时用 label；无 query 的 REST URL 用 ? 接 extraParams', () => {
    const capsLabels = parseWmtsCapabilities(
      '<Capabilities><Contents><Layer><Identifier>a</Identifier><Format>image/png</Format>' +
        '<Style><Identifier>default</Identifier></Style>' +
        '<ResourceURL resourceType="tile" format="image/png" template="https://e/tiles/{TileMatrixSet}/{TileMatrix}/{TileRow}/{TileCol}.png"/>' +
        '</Layer><TileMatrixSet><Identifier>EPSG:3857</Identifier><SupportedCRS>EPSG:3857</SupportedCRS>' +
        '<TileMatrix><Identifier>EPSG:3857:0</Identifier><ScaleDenominator>2</ScaleDenominator><MatrixWidth>1</MatrixWidth><MatrixHeight>1</MatrixHeight></TileMatrix>' +
        '<TileMatrix><Identifier>EPSG:3857:1</Identifier><ScaleDenominator>1</ScaleDenominator><MatrixWidth>2</MatrixWidth><MatrixHeight>2</MatrixHeight></TileMatrix>' +
        '</TileMatrixSet></Contents></Capabilities>'
    );
    const resolved = resolveWmtsRequest(capsLabels, { extraParams: 'token=abc' });
    expect(resolved.options.urlTemplate).toBe('https://e/tiles/EPSG:3857/{TileMatrix}/{y}/{x}.png');
    expect(resolved.options.tileMatrixLabels).toEqual(['EPSG:3857:0', 'EPSG:3857:1']);
    expect(buildWmtsTileUrl(new TileKey(1, 1, 0), resolved.options)).toBe(
      'https://e/tiles/EPSG:3857/EPSG:3857:1/0/1.png?token=abc'
    );
    // 用户自定义模板的 {z} 仍替换为层级数字。
    expect(
      buildWmtsTileUrl(new TileKey(1, 1, 0), {
        baseUrl: 'https://e',
        mode: 'rest',
        layer: 'a',
        tileMatrixSetID: 'EPSG:3857',
        tileMatrixLabels: ['EPSG:3857:0', 'EPSG:3857:1'],
        format: 'image/png',
        urlTemplate: 'https://e/{z}/{y}/{x}.png',
      })
    ).toBe('https://e/1/0/1.png');
  });

  it('显式 mode=rest 在没有 tile ResourceURL 时抛错；显式 mode=kvp 无端点时用 baseUrl 回退并告警', () => {
    expect(() => resolveWmtsRequest(caps, { layer: 'img', mode: 'rest' })).not.toThrow();
    const capsNoResource = parseWmtsCapabilities(
      '<Capabilities><Contents><Layer><Identifier>a</Identifier><Format>image/png</Format></Layer>' +
        '<TileMatrixSet><Identifier>t</Identifier><SupportedCRS>EPSG:3857</SupportedCRS>' +
        '<TileMatrix><Identifier>0</Identifier><ScaleDenominator>1</ScaleDenominator><MatrixWidth>1</MatrixWidth><MatrixHeight>1</MatrixHeight></TileMatrix>' +
        '</TileMatrixSet></Contents></Capabilities>'
    );
    expect(() => resolveWmtsRequest(capsNoResource, { mode: 'rest' })).toThrow(/没有 ResourceURL\[resourceType=tile\]/);
    expect(() => resolveWmtsRequest(caps, { mode: 'kvp' })).toThrow(/未声明 GetTile KVP 端点/);
    const fallback = resolveWmtsRequest(caps, { mode: 'kvp', baseUrl: 'https://tiles.example.com/wmts' });
    expect(fallback.options.mode).toBe('kvp');
    expect(fallback.options.baseUrl).toBe('https://tiles.example.com/wmts');
    expect(fallback.warnings.join('\n')).toMatch(/按调用方 baseUrl 构造 KVP 请求/);
  });
});

describe('WmtsImageryProvider.fromUrl', () => {
  beforeEach(() => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
  });

  it('fetch 能力文档 → 解析协商 → ready=true 且 resolveUrl 正确', async () => {
    const calls = stubFetch(KVP_XML);
    const provider = await WmtsImageryProvider.fromUrl('https://example.com/wmts', {
      headers: { Authorization: 'Bearer test-token' },
    });
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe('https://example.com/wmts?SERVICE=WMTS&REQUEST=GetCapabilities&VERSION=1.0.0');
    expect(calls[0].init?.headers).toEqual({ Authorization: 'Bearer test-token' });
    expect(provider.ready).toBe(true);
    expect(provider.maximumLevel).toBe(3);
    expect(provider.tileSize).toBe(256);
    expect(provider.url).toBe('https://example.com/wmts');
    expect(provider.headers).toEqual({ Authorization: 'Bearer test-token' });
    expect(provider.resolveUrl(new TileKey(2, 3, 1))).toBe(
      'https://example.com/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=img&STYLE=default' +
        '&FORMAT=image/png&TileMatrixSet=EPSG:3857&TileMatrix=EPSG:3857:2&TileRow=1&TileCol=3'
    );
  });

  it('REST 能力文档也能自动协商出 urlTemplate', async () => {
    stubFetch(REST_XML);
    const provider = await WmtsImageryProvider.fromUrl('https://tiles.example.com/wmts');
    // 模板路径序为 {z}/{y}/{x}：TileKey(level=2, x=3, y=1) → 2/1/3.png
    expect(provider.resolveUrl(new TileKey(2, 3, 1))).toBe(
      'https://tiles.example.com/wmts/1.0.0/img/default/EPSG:3857/2/1/3.png'
    );
    expect(provider.maximumLevel).toBe(2);
  });

  it('maximumLevel / tileSize 可显式覆写', async () => {
    stubFetch(KVP_XML);
    const provider = await WmtsImageryProvider.fromUrl('https://example.com/wmts', {
      maximumLevel: 2,
      tileSize: 512,
    });
    expect(provider.maximumLevel).toBe(2);
    expect(provider.tileSize).toBe(512);
  });

  it('HTTP 非 2xx 时 reject（带状态码）', async () => {
    stubFetch('nope', 500);
    await expect(WmtsImageryProvider.fromUrl('https://example.com/wmts')).rejects.toThrow(
      /GetCapabilities request failed \(HTTP 500\)/
    );
  });

  it('非 Web Mercator 文档 reject：文案带服务名（缺标题时回退 host）与可选层列表', async () => {
    stubFetch(
      '<Capabilities><Contents><Layer><Identifier>only</Identifier><Format>image/png</Format></Layer>' +
        '<TileMatrixSet><Identifier>geo</Identifier><SupportedCRS>urn:ogc:def:crs:EPSG::4326</SupportedCRS>' +
        '<TileMatrix><Identifier>0</Identifier><ScaleDenominator>1</ScaleDenominator><MatrixWidth>1</MatrixWidth><MatrixHeight>1</MatrixHeight></TileMatrix>' +
        '</TileMatrixSet></Contents></Capabilities>'
    );
    await expect(WmtsImageryProvider.fromUrl('https://wmts.example.com/service')).rejects.toThrow(
      /wmts\.example\.com.*仅支持 Web Mercator.*可选图层: only/
    );
  });

  it('请求不存在的层 reject，文案带服务名与可选层', async () => {
    stubFetch(KVP_XML);
    await expect(
      WmtsImageryProvider.fromUrl('https://example.com/wmts', { layer: 'nope' })
    ).rejects.toThrow(/Fixture WMTS.*nope.*img, alt/);
  });

  it('默认 headers 为 undefined，requestTile 失败 resolve null（永不 reject）', async () => {
    stubFetch(KVP_XML);
    const provider = await WmtsImageryProvider.fromUrl('https://example.com/wmts');
    expect(provider.headers).toBeUndefined();
    const calls = stubFetch('missing', 404);
    await expect(provider.requestTile(new TileKey(1, 0, 0))).resolves.toBeNull();
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toContain('TileMatrix=EPSG:3857:1');
  });
});

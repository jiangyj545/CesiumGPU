/**
 * tmsProvider.spec.ts —— TMS TileMapResource 解析 / flipTmsY / TmsImageryProvider。
 *
 * 夹具：tests/imagery/fixtures/tms-tilemapresource.xml（mercator profile，TileSet 乱序）。
 *
 * 红-proof 思路：
 * - 把 `flipTmsY` 的公式改成 `2^level - y`（或漏翻直接返回 y）→ `flipTmsY(3, 0) === 7`
 *   与 `resolveUrl` 的硬编码期望 `.../2/1/3.png` 立刻变红；
 * - 把 `fromUrl` 的 profile 检查删掉 → global-geodetic 用例不再 reject → 红；
 * - 去掉 order 排序 → 首级 href 变成 level 2，模板拼成 `.../2/{z}/...` → 红。
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { TileKey } from '../../src/imagery/TileKey';
import {
  flipTmsY,
  parseTileMapResource,
  TmsImageryProvider,
} from '../../src/imagery/TmsImageryProvider';

const FIXTURES = join(__dirname, 'fixtures');
const TMS_XML = readFileSync(join(FIXTURES, 'tms-tilemapresource.xml'), 'utf8');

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

describe('parseTileMapResource', () => {
  it('解析夹具：SRS / TileFormat / profile / TileSet 按 order 升序', () => {
    const meta = parseTileMapResource(TMS_XML);
    expect(meta.title).toBe('Fixture TMS');
    expect(meta.srs).toBe('EPSG:3857');
    expect(meta.profile).toBe('mercator');
    expect(meta.tileFormat).toEqual({
      width: 256,
      height: 256,
      mimeType: 'image/png',
      extension: 'png',
    });
    // 夹具里 TileSet 顺序是 2,0,1 → 解析后必须 0,1,2
    expect(meta.tileSets.map((t) => t.order)).toEqual([0, 1, 2]);
    expect(meta.tileSets[0].href).toBe('https://tiles.example.com/tms/mercator/0');
    expect(meta.tileSets[0].unitsPerPixel).toBe(156543.03392804097);
  });

  it('坏文档 / 缺字段抛清晰错误', () => {
    expect(() => parseTileMapResource('<NotTileMap/>')).toThrow(/expected <TileMap> root/);
    expect(() => parseTileMapResource('<TileMap><TileFormat width="256"/></TileMap>')).toThrow(/missing <SRS>/);
    expect(() => parseTileMapResource('<TileMap><SRS>EPSG:3857</SRS></TileMap>')).toThrow(/missing <TileFormat>/);
    expect(() =>
      parseTileMapResource('<TileMap><SRS>EPSG:3857</SRS><TileFormat/></TileMap>')
    ).toThrow(/<TileFormat> 缺少 width/);
    expect(() =>
      parseTileMapResource(
        '<TileMap><SRS>EPSG:3857</SRS><TileFormat width="256" height="256" extension="png"/></TileMap>'
      )
    ).toThrow(/missing <TileSets>/);
    expect(() =>
      parseTileMapResource(
        '<TileMap><SRS>EPSG:3857</SRS><TileFormat width="256" height="256" extension="png"/>' +
          '<TileSets profile="mercator"/></TileMap>'
      )
    ).toThrow(/不含任何 <TileSet>/);
    expect(() =>
      parseTileMapResource(
        '<TileMap><SRS>EPSG:3857</SRS><TileFormat width="256" height="256" extension="png"/>' +
          '<TileSets profile="mercator"><TileSet order="0" units-per-pixel="1"/></TileSets></TileMap>'
      )
    ).toThrow(/<TileSet>\[0\] 缺少 href/);
    expect(() =>
      parseTileMapResource(
        '<TileMap><SRS>EPSG:3857</SRS><TileFormat width="256" height="256" extension="png"/>' +
          '<TileSets profile="mercator"><TileSet href="https://e/0" order="-1" units-per-pixel="1"/></TileSets></TileMap>'
      )
    ).toThrow(/order 必须是非负整数/);
  });
});

describe('flipTmsY', () => {
  it('2^level - 1 - y：硬编码期望与边界', () => {
    expect(flipTmsY(0, 0)).toBe(0);
    expect(flipTmsY(1, 0)).toBe(1);
    expect(flipTmsY(1, 1)).toBe(0);
    expect(flipTmsY(3, 0)).toBe(7);
    expect(flipTmsY(3, 7)).toBe(0);
    expect(flipTmsY(3, 5)).toBe(2);
  });

  it('越界 / 非整数抛 RangeError', () => {
    expect(() => flipTmsY(-1, 0)).toThrow(RangeError);
    expect(() => flipTmsY(1.5, 0)).toThrow(RangeError);
    expect(() => flipTmsY(3, -1)).toThrow(RangeError);
    expect(() => flipTmsY(3, 8)).toThrow(RangeError);
    expect(() => flipTmsY(3, 1.5)).toThrow(RangeError);
  });
});

describe('TmsImageryProvider 构造函数与 URL', () => {
  it('resolveUrl 翻转 y；{s} 子域按瓦片坐标轮换', () => {
    const provider = new TmsImageryProvider({
      url: 'https://{s}.tiles.example.com/{z}/{x}/{y}.png',
      maximumLevel: 5,
      tileSize: 256,
      subdomains: ['a', 'b'],
    });
    expect(provider.ready).toBe(true);
    expect(provider.maximumLevel).toBe(5);
    expect(provider.tileSize).toBe(256);
    expect(provider.subdomains).toEqual(['a', 'b']);
    // TileKey(2,1,0)：tmsY = 3；子域索引 (1 + 0 + 2) % 2 = 1 → 'b'
    expect(provider.resolveUrl(new TileKey(2, 1, 0))).toBe('https://b.tiles.example.com/2/1/3.png');
    const noSub = new TmsImageryProvider({ url: 'https://tiles.example.com/{z}/{x}/{y}.png' });
    expect(noSub.resolveUrl(new TileKey(2, 1, 0))).toBe('https://tiles.example.com/2/1/3.png');
    expect(noSub.maximumLevel).toBe(18);
    expect(noSub.tileSize).toBe(256);
    expect(noSub.headers).toBeUndefined();
  });

  it('空模板抛错', () => {
    expect(() => new TmsImageryProvider({ url: '   ' })).toThrow(/url template is required/);
  });
});

describe('TmsImageryProvider.fromUrl', () => {
  beforeEach(() => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
  });

  it('解析 mercator TileMapResource：模板取首级 href，maximumLevel = 最大 order', async () => {
    const calls = stubFetch(TMS_XML);
    const provider = await TmsImageryProvider.fromUrl(
      'https://tiles.example.com/tms/mercator/tilemapresource.xml',
      { headers: { Authorization: 'Bearer test-token' } }
    );
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe('https://tiles.example.com/tms/mercator/tilemapresource.xml');
    expect(calls[0].init?.headers).toEqual({ Authorization: 'Bearer test-token' });
    expect(provider.url).toBe('https://tiles.example.com/tms/mercator/{z}/{x}/{y}.png');
    expect(provider.maximumLevel).toBe(2);
    expect(provider.tileSize).toBe(256);
    expect(provider.ready).toBe(true);
    expect(provider.headers).toEqual({ Authorization: 'Bearer test-token' });
    expect(provider.resolveUrl(new TileKey(1, 1, 0))).toBe('https://tiles.example.com/tms/mercator/1/1/1.png');
    expect(provider.resolveUrl(new TileKey(2, 3, 1))).toBe('https://tiles.example.com/tms/mercator/2/3/2.png');
  });

  it('maximumLevel / tileSize 可覆写；global-mercator profile 也接受', async () => {
    stubFetch(TMS_XML.replace('profile="mercator"', 'profile="global-mercator"'));
    const provider = await TmsImageryProvider.fromUrl('https://tiles.example.com/tilemapresource.xml', {
      maximumLevel: 1,
      tileSize: 512,
    });
    expect(provider.maximumLevel).toBe(1);
    expect(provider.tileSize).toBe(512);
  });

  it('global-geodetic profile 抛错说明 0 级 2 块不支持', async () => {
    stubFetch(TMS_XML.replace('profile="mercator"', 'profile="global-geodetic"'));
    await expect(TmsImageryProvider.fromUrl('https://tiles.example.com/tilemapresource.xml')).rejects.toThrow(
      /global-geodetic.*0 级 2 块.*W4/
    );
  });

  it('未知 profile 抛错', async () => {
    stubFetch(TMS_XML.replace('profile="mercator"', 'profile="raster"'));
    await expect(TmsImageryProvider.fromUrl('https://tiles.example.com/tilemapresource.xml')).rejects.toThrow(
      /unsupported TMS profile "raster"/
    );
  });

  it('profile 为空时按 SRS 推断为 mercator（带告警）；SRS 4326 仍拒绝', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    stubFetch(TMS_XML.replace('profile="mercator"', ''));
    const provider = await TmsImageryProvider.fromUrl('https://tiles.example.com/tilemapresource.xml');
    expect(provider.resolveUrl(new TileKey(1, 0, 0))).toBe('https://tiles.example.com/tms/mercator/1/0/1.png');
    expect(String(warn.mock.calls[0]?.[0])).toContain('按 SRS "EPSG:3857" 推断为 mercator');

    stubFetch(TMS_XML.replace('profile="mercator"', '').replace('EPSG:3857', 'EPSG:4326'));
    await expect(TmsImageryProvider.fromUrl('https://tiles.example.com/tilemapresource.xml')).rejects.toThrow(
      /仅支持 mercator \/ global-mercator/
    );
  });

  it('order 不连续抛错', async () => {
    stubFetch(TMS_XML.replace('order="2"', 'order="4"'));
    await expect(TmsImageryProvider.fromUrl('https://tiles.example.com/tilemapresource.xml')).rejects.toThrow(
      /TileSet orders must be contiguous from 0 \(got 0, 1, 4\)/
    );
  });

  it('元数据请求非 2xx 时 reject（带状态码）', async () => {
    stubFetch('nope', 404);
    await expect(TmsImageryProvider.fromUrl('https://tiles.example.com/tilemapresource.xml')).rejects.toThrow(
      /TileMapResource request failed \(HTTP 404\)/
    );
  });

  it('requestTile 非 2xx resolve null（永不 reject）且带 headers', async () => {
    const calls = stubFetch('missing', 500);
    const provider = new TmsImageryProvider({
      url: 'https://tiles.example.com/{z}/{x}/{y}.png',
      headers: { Authorization: 'Bearer x' },
    });
    await expect(provider.requestTile(new TileKey(2, 1, 0))).resolves.toBeNull();
    expect(calls).toHaveLength(1);
    // y 已翻转：level 2, y=0 → TMS y=3
    expect(calls[0].url).toBe('https://tiles.example.com/2/1/3.png');
    expect(calls[0].init?.headers).toEqual({ Authorization: 'Bearer x' });
  });
});

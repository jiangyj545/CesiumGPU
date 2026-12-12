import { describe, it, expect, vi } from 'vitest';
import { TileKey } from '../src/imagery/TileKey';
import {
  buildWmsTileUrl,
  buildWmtsTileUrl,
  wgs84ToGcj02,
  gcj02ToWgs84,
  wgs84ToBd09,
  bd09ToWgs84,
  isInChinaBBox,
  ChinaBasemapPresets,
} from '../src/imagery/WmsWmtsProvider';
import {
  encodeGeohash,
  decodeGeohash,
  geohashNeighbors,
  encodeOlc,
  decodeOlc,
  lonLatToHexCell,
  hexCellToPolygon,
  hexNeighbors,
  lonLatToS2Cell,
  s2CellToPolygon,
  aggregatePointsToDggs,
} from '../src/dataSource/DggsGrid';
import { decodeMvt, mvtTileToLonLat } from '../src/dataSource/MvtDecoder';

// ── 轻量 Protobuf 编码辅助（仅供构造标准二进制 MVT 测试夹具）──
function pushVarint(arr: number[], v: number): void {
  let n = v >>> 0;
  while (n > 0x7f) {
    arr.push((n & 0x7f) | 0x80);
    n >>>= 7;
  }
  arr.push(n);
}
function zigzag(n: number): number {
  return ((n << 1) ^ (n >> 31)) >>> 0;
}
function pbFieldBytes(fieldNum: number, payload: number[]): number[] {
  const out: number[] = [];
  pushVarint(out, (fieldNum << 3) | 2);
  pushVarint(out, payload.length);
  out.push(...payload);
  return out;
}
function pbFieldVarint(fieldNum: number, v: number): number[] {
  const out: number[] = [];
  pushVarint(out, (fieldNum << 3) | 0);
  pushVarint(out, v);
  return out;
}
function pbString(fieldNum: number, s: string): number[] {
  return pbFieldBytes(fieldNum, Array.from(new TextEncoder().encode(s)));
}
function pbPackedVarints(fieldNum: number, vals: number[]): number[] {
  const inner: number[] = [];
  for (const v of vals) pushVarint(inner, v);
  return pbFieldBytes(fieldNum, inner);
}

describe('WmsWmtsProvider, DggsGrid & MvtDecoder', () => {
  it('WMS 1.1.1 / 1.3.0 (3857 & 4326 轴序) 与 WMTS KVP/REST URL 正确构造', () => {
    const tk = new TileKey(2, 3, 1);
    const wms111 = buildWmsTileUrl(tk, {
      baseUrl: 'https://geo.example.com/wms',
      layers: 'buildings',
      version: '1.1.1',
      crs: 'EPSG:3857',
      format: 'image/png',
    });
    expect(wms111).toContain('SERVICE=WMS');
    expect(wms111).toContain('SRS=EPSG:3857');
    expect(wms111).toContain('BBOX=');

    const wms130 = buildWmsTileUrl(tk, {
      baseUrl: 'https://geo.example.com/wms',
      layers: 'roads',
      version: '1.3.0',
      crs: 'EPSG:4326',
      format: 'image/png',
    });
    expect(wms130).toContain('CRS=EPSG:4326');

    const wmtsKvp = buildWmtsTileUrl(tk, {
      mode: 'kvp',
      baseUrl: 'https://geo.example.com/wmts',
      layer: 'img',
      tileMatrixSetID: 'w',
      format: 'image/png',
    });
    expect(wmtsKvp).toContain('REQUEST=GetTile');
    expect(wmtsKvp).toContain('TileCol=3');
    expect(wmtsKvp).toContain('TileRow=1');

    const wmtsRest = buildWmtsTileUrl(tk, {
      mode: 'rest',
      baseUrl: 'https://geo.example.com/wmts',
      layer: 'img',
      tileMatrixSetID: 'w',
      format: 'image/png',
    });
    expect(wmtsRest).toContain('/img/default/w/2/1/3.png');
    expect(ChinaBasemapPresets.amapSatellite()).toBeDefined();
  });

  it('WGS84 ⇄ GCJ-02 ⇄ BD-09 国内坐标精确往返且境外坐标不偏移', () => {
    expect(isInChinaBBox(116.404, 39.915)).toBe(true);
    expect(isInChinaBBox(-122.4, 37.8)).toBe(false);

    const gcj = wgs84ToGcj02(116.404, 39.915);
    expect(Math.abs(gcj[0] - 116.404)).toBeGreaterThan(0.001);
    const backWgs = gcj02ToWgs84(gcj[0], gcj[1]);
    expect(backWgs[0]).toBeCloseTo(116.404, 5);
    expect(backWgs[1]).toBeCloseTo(39.915, 5);

    const bd = wgs84ToBd09(121.4737, 31.2304);
    const backFromBd = bd09ToWgs84(bd[0], bd[1]);
    expect(backFromBd[0]).toBeCloseTo(121.4737, 4);
    expect(backFromBd[1]).toBeCloseTo(31.2304, 4);

    // 境外点原样返回
    expect(wgs84ToGcj02(-122.4, 37.8)).toEqual([-122.4, 37.8]);
  });

  it('DggsGrid 四大格网（Geohash / OLC / HexGrid / S2）编解码与聚合校验', () => {
    const gh = encodeGeohash(116.404, 39.915, 6);
    expect(gh.length).toBe(6);
    const ghDec = decodeGeohash(gh);
    expect(ghDec.lon).toBeCloseTo(116.404, 2);
    expect(ghDec.lat).toBeCloseTo(39.915, 2);
    expect(geohashNeighbors(gh).length).toBe(8);

    const olc = encodeOlc(114.305, 30.593, 10);
    expect(olc).toContain('+');
    const olcDec = decodeOlc(olc);
    expect(olcDec.lon).toBeCloseTo(114.305, 3);
    expect(olcDec.lat).toBeCloseTo(30.593, 3);

    const hex = lonLatToHexCell(114.305, 30.593, 6);
    const hexPoly = hexCellToPolygon(hex);
    expect(hexPoly.length).toBe(7); // 6 顶点闭合
    expect(hexNeighbors(hex).length).toBe(6);

    const s2 = lonLatToS2Cell(114.305, 30.593, 10);
    expect(s2.face).toBeGreaterThanOrEqual(0);
    expect(s2.face).toBeLessThanOrEqual(5);
    expect(s2CellToPolygon(s2.token).length).toBe(5);

    const pts = [
      { lon: 114.305, lat: 30.593, value: 10 },
      { lon: 114.3051, lat: 30.5931, value: 20 },
      { lon: 114.9, lat: 31.2, value: 5 },
    ];
    const agg = aggregatePointsToDggs(pts, 'hex', 5);
    expect(agg.reduce((s, c) => s + c.count, 0)).toBe(3);
    expect(agg.reduce((s, c) => s + c.sum, 0)).toBe(35);
  });

  it('MvtDecoder 完整解码二进制 Protobuf MVT v2（点 + 多边形 + 属性）并拦截截断数据', () => {
    // 构造包含 1 个 Point（2048, 2048）与 1 个 Polygon 的合法 MVT v2 瓦片
    const pointGeom = [
      (1 << 3) | 1, zigzag(2048), zigzag(2048),
    ];
    const polyGeom = [
      (1 << 3) | 1, zigzag(1000), zigzag(1000),
      (2 << 3) | 2, zigzag(500), zigzag(0), zigzag(0), zigzag(500),
      (1 << 3) | 7,
    ];
    const f1 = [
      ...pbFieldVarint(1, 101),
      ...pbPackedVarints(2, [0, 0]),
      ...pbFieldVarint(3, 1), // POINT
      ...pbPackedVarints(4, pointGeom),
    ];
    const f2 = [
      ...pbFieldVarint(1, 102),
      ...pbPackedVarints(2, [0, 1]),
      ...pbFieldVarint(3, 3), // POLYGON
      ...pbPackedVarints(4, polyGeom),
    ];
    const valStr = pbString(1, 'poi_center');
    const valInt = pbFieldVarint(5, 42);
    const layerPayload = [
      ...pbFieldVarint(15, 2),
      ...pbString(1, 'buildings'),
      ...pbFieldBytes(2, f1),
      ...pbFieldBytes(2, f2),
      ...pbString(3, 'name'),
      ...pbFieldBytes(4, valStr),
      ...pbFieldBytes(4, valInt),
      ...pbFieldVarint(5, 4096),
    ];
    const tileBytes = new Uint8Array(pbFieldBytes(3, layerPayload));

    const decoded = decodeMvt(tileBytes, 12, 3349, 1682);
    expect(decoded.layers.buildings).toBeDefined();
    expect(decoded.layers.buildings.features.length).toBe(2);
    expect(decoded.layers.buildings.features[0].geometry.type).toBe('Point');
    expect(decoded.layers.buildings.features[0].properties.name).toBe('poi_center');
    expect(decoded.layers.buildings.features[1].geometry.type).toBe('Polygon');

    const [expLon, expLat] = mvtTileToLonLat(2048, 2048, 4096, 12, 3349, 1682);
    const coords = decoded.layers.buildings.features[0].geometry.coordinates as [number, number];
    expect(coords[0]).toBeCloseTo(expLon, 8);
    expect(coords[1]).toBeCloseTo(expLat, 8);

    // 截断缓冲抛清晰错误而非死循环
    expect(() => decodeMvt(tileBytes.subarray(0, 6), 12, 3349, 1682)).toThrow();
  });

  it('MvtDecoder 模块顶层不依赖 TextDecoder（懒初始化：加载零副作用，首次解码字符串才创建并复用）', async () => {
    const OrigTextDecoder = globalThis.TextDecoder;
    vi.resetModules();
    vi.stubGlobal('TextDecoder', undefined);
    try {
      const mod = await import('../src/dataSource/MvtDecoder');

      let ctorCalls = 0;
      class SpyTextDecoder extends OrigTextDecoder {
        constructor(label?: string, options?: TextDecoderOptions) {
          super(label, options);
          ctorCalls += 1;
        }
      }
      vi.stubGlobal('TextDecoder', SpyTextDecoder);
      const layerPayload = [
        ...pbFieldVarint(15, 2),
        ...pbString(1, 'roads'),
        ...pbString(3, 'title'),
        ...pbFieldVarint(5, 4096),
      ];
      const tile = new Uint8Array(pbFieldBytes(3, layerPayload));
      const res = mod.decodeMvt(tile, 0, 0, 0);
      expect(res.layers.roads?.name).toBe('roads');
      expect(ctorCalls).toBe(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

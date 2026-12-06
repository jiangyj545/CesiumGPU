import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import {
  clipPolylineToBox,
  clipPolygonToBox,
  clipGeometry,
  clipGeoJson,
  type BoundingBox,
  type LonLat,
  type GeoJsonFeatureCollection,
} from '../../src/analysis/RegionClip';

/**
 * RegionClip 回归测试（包 D1 · 127 页）。合成几何按解析结果逐点核对；
 * 真实数据读 `public/data/china.geojson`（1 个 MultiPolygon 要素 / 20 环 / 4683 顶点）与
 * `buildings.geojson`（27012 个 Polygon 要素，重庆 106.44–106.60°E / 29.41–29.63°N）。
 */
const BOX: BoundingBox = { west: 2, south: 2, east: 8, north: 8 };

function shoelace(ring: LonLat[]): number {
  let a = 0;
  for (let i = 0; i < ring.length; i++) {
    const [x0, y0] = ring[i];
    const [x1, y1] = ring[(i + 1) % ring.length];
    a += x0 * y1 - x1 * y0;
  }
  return Math.abs(a) / 2;
}

function allInside(ring: ReadonlyArray<LonLat>, box: BoundingBox): boolean {
  const eps = 1e-9;
  return ring.every(([x, y]) => x >= box.west - eps && x <= box.east + eps && y >= box.south - eps && y <= box.north + eps);
}

describe('clipPolylineToBox', () => {
  it('对角线穿过研究区：只剩 (2,2)→(8,8)，端点落在框边上', () => {
    const parts = clipPolylineToBox([[0, 0], [10, 10]], BOX);
    expect(parts.length).toBe(1);
    expect(parts[0][0][0]).toBeCloseTo(2, 12);
    expect(parts[0][0][1]).toBeCloseTo(2, 12);
    expect(parts[0][1][0]).toBeCloseTo(8, 12);
    expect(parts[0][1][1]).toBeCloseTo(8, 12);
  });

  it('进—出—进：断成 2 段；完全在框外的线 0 段；完全在框内原样保留', () => {
    const box: BoundingBox = { west: 2, south: 2, east: 12, north: 10 };
    const parts = clipPolylineToBox([[0, 5], [4, 5], [6, 20], [8, 5], [10, 5]], box);
    expect(parts.length).toBe(2);
    // (4,5)→(6,20) 在 y=10 出框（x=4+2/3）；(6,20)→(8,5) 在 y=10 重新入框（x=6+4/3）
    expect(parts[0][0]).toEqual([2, 5]);
    expect(parts[0][1]).toEqual([4, 5]);
    expect(parts[0][2][0]).toBeCloseTo(4 + 2 / 3, 12);
    expect(parts[0][2][1]).toBeCloseTo(10, 12);
    expect(parts[1][0][0]).toBeCloseTo(6 + 4 / 3, 12);
    expect(parts[1][1]).toEqual([8, 5]);
    expect(parts[1][2]).toEqual([10, 5]);
    expect(clipPolylineToBox([[0, 0], [1, 1]], BOX)).toEqual([]);
    expect(clipPolylineToBox([[3, 3], [4, 4], [5, 3]], BOX)).toEqual([[[3, 3], [4, 4], [5, 3]]]);
    // 本尽夹在框边上的线（末段裁后零长度）不产生重复点
    expect(clipPolylineToBox([[0, 5], [4, 5], [6, 20], [8, 5], [10, 5]], BOX)).toEqual([[[2, 5], [4, 5], [4.4, 8]], [[7.6, 8], [8, 5]]]);
  });

  it('接受 {lon, lat} 对象；非法入参抛 TypeError / RangeError', () => {
    const parts = clipPolylineToBox([{ lon: 1, lat: 5 }, { lon: 5, lat: 5 }], BOX);
    expect(parts).toEqual([[[2, 5], [5, 5]]]);
    expect(() => clipPolylineToBox('x' as never, BOX)).toThrow(TypeError);
    expect(() => clipPolylineToBox([[0, NaN], [5, 5]], BOX)).toThrow(RangeError);
    expect(() => clipPolylineToBox([[0, 0], [5, 5]], null as never)).toThrow(TypeError);
    expect(() => clipPolylineToBox([[0, 0], [5, 5]], { west: 8, south: 2, east: 2, north: 8 })).toThrow(RangeError);
  });
});

describe('clipPolygonToBox', () => {
  it('完全在框内：顶点原样（去掉闭合重复点）；完全在框外：[]', () => {
    expect(clipPolygonToBox([[3, 3], [5, 3], [5, 5], [3, 5], [3, 3]], BOX)).toEqual([[3, 3], [5, 3], [5, 5], [3, 5]]);
    expect(clipPolygonToBox([[20, 20], [21, 20], [21, 21]], BOX)).toEqual([]);
  });

  it('大正方形叠在框上 → 结果就是研究区矩形（面积 36）', () => {
    const r = clipPolygonToBox([[0, 0], [20, 0], [20, 20], [0, 20]], BOX);
    expect(shoelace(r)).toBeCloseTo(36, 12);
    expect(allInside(r, BOX)).toBe(true);
    expect(r.length).toBe(4);
  });

  it('三角形 (0,0)(10,0)(0,10)（x+y ≤ 10）：框 [4,4,8,8] 内为 (4,4)(6,4)(4,6) 面积 2；框全在三角形内 → 就是框；只碰一点 / 完全在外 → []', () => {
    const r = clipPolygonToBox([[0, 0], [10, 0], [0, 10]], { west: 4, south: 4, east: 8, north: 8 });
    expect(shoelace(r)).toBeCloseTo(2, 12);
    expect(r.length).toBe(3);
    expect(shoelace(clipPolygonToBox([[0, 0], [10, 0], [0, 10]], { west: 2, south: 2, east: 4, north: 4 }))).toBeCloseTo(4, 12);
    expect(clipPolygonToBox([[0, 0], [10, 0], [0, 10]], { west: 5, south: 5, east: 9, north: 9 })).toEqual([]);
    expect(clipPolygonToBox([[0, 0], [10, 0], [0, 10]], { west: 6, south: 6, east: 9, north: 9 })).toEqual([]);
  });

  it('凹多边形（U 形）跨框：面积正确且所有点在框内（退化边不影响面积）', () => {
    // U 形：外框 [1,1]–[9,9]，上方开口（缺口 [4,4]–[6,9]）
    const u: LonLat[] = [[1, 1], [9, 1], [9, 9], [6, 9], [6, 4], [4, 4], [4, 9], [1, 9]];
    const r = clipPolygonToBox(u, BOX);
    expect(allInside(r, BOX)).toBe(true);
    // 研究区 [2,2,8,8] 内 U 形面积 = 36 − 缺口在框内的部分 (6−4)×(8−4) = 8 → 28
    expect(shoelace(r)).toBeCloseTo(28, 9);
  });

  it('少于 3 个点的环返回 []；非数组 / 非法框抛错', () => {
    expect(clipPolygonToBox([[1, 1], [2, 2]], BOX)).toEqual([]);
    expect(() => clipPolygonToBox('x' as never, BOX)).toThrow(TypeError);
    expect(() => clipPolygonToBox([[0, 0], [1, Infinity], [2, 2]], BOX)).toThrow(RangeError);
    expect(() => clipPolygonToBox([[0, 0], [1, 1], [2, 2]], { west: 0, south: 0, east: 0, north: 1 })).toThrow(RangeError);
  });
});

describe('clipGeometry / clipGeoJson', () => {
  const fc: GeoJsonFeatureCollection = {
    type: 'FeatureCollection',
    features: [
      { type: 'Feature', properties: { name: 'in-point' }, geometry: { type: 'Point', coordinates: [5, 5] } },
      { type: 'Feature', properties: { name: 'out-point' }, geometry: { type: 'Point', coordinates: [50, 50] } },
      { type: 'Feature', id: 'L1', properties: { name: 'line' }, geometry: { type: 'LineString', coordinates: [[0, 5], [10, 5]] } },
      { type: 'Feature', properties: { name: 'poly-with-hole' }, geometry: { type: 'Polygon', coordinates: [[[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]], [[30, 30], [31, 30], [31, 31], [30, 31], [30, 30]]] } },
      { type: 'Feature', properties: { name: 'multi' }, geometry: { type: 'MultiPolygon', coordinates: [[[[3, 3], [4, 3], [4, 4], [3, 4], [3, 3]]], [[[50, 50], [52, 50], [52, 52], [50, 52], [50, 50]]]] } },
      { type: 'Feature', properties: null, geometry: null },
    ],
  };

  it('要素裁剪 + 统计：框外要素丢弃、洞在框外被丢弃、properties / id 保留', () => {
    const { clipped, stats } = clipGeoJson(fc, BOX);
    expect(clipped.type).toBe('FeatureCollection');
    expect(clipped.features.length).toBe(4);
    expect(stats.featuresBefore).toBe(6);
    expect(stats.featuresAfter).toBe(4);
    // 顶点：1+1+2+(5+5)+(5+5) = 24 → 裁剪后 1 + 2 + 4 + 4 = 11
    expect(stats.verticesBefore).toBe(24);
    expect(stats.verticesAfter).toBe(11);
    // 部件：1+1+1+1+2 = 6 → 1+1+1+1 = 4
    expect(stats.partsBefore).toBe(6);
    expect(stats.partsAfter).toBe(4);
    const poly = clipped.features.find((f) => (f.properties as { name: string }).name === 'poly-with-hole')!;
    expect(poly.geometry.type).toBe('Polygon');
    expect((poly.geometry as { coordinates: unknown[] }).coordinates.length).toBe(1);
    const line = clipped.features.find((f) => (f.properties as { name: string }).name === 'line')!;
    expect(line.id).toBe('L1');
    expect(line.geometry).toEqual({ type: 'LineString', coordinates: [[2, 5], [8, 5]] });
    const multi = clipped.features.find((f) => (f.properties as { name: string }).name === 'multi')!;
    expect(multi.geometry.type).toBe('Polygon'); // 只剩 1 个部件 → 降为 Polygon
  });

  it('洞跨框边界时保留为洞；单个 Feature / 裸 Geometry / GeometryCollection 都能直接入参', () => {
    const g = clipGeometry({ type: 'Polygon', coordinates: [[[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]], [[5, 5], [15, 5], [15, 15], [5, 15], [5, 5]]] }, BOX);
    expect(g && g.type === 'Polygon' && g.coordinates.length).toBe(2);
    const single = clipGeoJson(fc.features[2], BOX);
    expect(single.stats.featuresBefore).toBe(1);
    expect(single.clipped.features[0].id).toBe('L1');
    const bare = clipGeoJson({ type: 'LineString', coordinates: [[0, 5], [10, 5]] }, BOX);
    expect(bare.clipped.features[0].geometry).toEqual({ type: 'LineString', coordinates: [[2, 5], [8, 5]] });
    const gc = clipGeometry({ type: 'GeometryCollection', geometries: [{ type: 'Point', coordinates: [50, 50] }, { type: 'Point', coordinates: [5, 5] }] }, BOX);
    expect(gc).toEqual({ type: 'GeometryCollection', geometries: [{ type: 'Point', coordinates: [5, 5] }] });
    expect(clipGeometry({ type: 'GeometryCollection', geometries: [{ type: 'Point', coordinates: [50, 50] }] }, BOX)).toBe(null);
  });

  it('非法入参：null / 非 GeoJSON / 未知几何类型 / 非法框 抛错', () => {
    expect(() => clipGeoJson(null, BOX)).toThrow(TypeError);
    expect(() => clipGeoJson({ type: 'Nope' }, BOX)).toThrow(TypeError);
    expect(() => clipGeoJson({ type: 'FeatureCollection', features: 'x' }, BOX)).toThrow(TypeError);
    expect(() => clipGeometry({ type: 'Hexagon', coordinates: [] }, BOX)).toThrow(TypeError);
    expect(() => clipGeoJson(fc, { west: 8, south: 2, east: 2, north: 8 })).toThrow(RangeError);
  });

  it('真实数据 china.geojson：裁到 [108,29,117,33.5] 顶点数下降、所有点在框内、部件数 ≤ 20；海上框 → 0 要素', () => {
    const url = new URL('../../public/data/china.geojson', import.meta.url);
    const china = JSON.parse(readFileSync(url, 'utf8').replace(/^﻿/, ''));
    // 沿海框（118–123°E / 24–31°N）含东南海岸与台湾北端；全在境内的框（如 108–117°E）裁出来就是矩形本身（4 顶点）
    const inland = clipGeoJson(china, { west: 108, south: 29, east: 117, north: 33.5 });
    expect(inland.stats.verticesAfter).toBe(4);
    const box: BoundingBox = { west: 118, south: 24, east: 123, north: 31 };
    const { clipped, stats } = clipGeoJson(china, box);
    expect(stats.featuresBefore).toBe(1);
    expect(stats.partsBefore).toBe(20);
    expect(stats.verticesBefore).toBe(4683);
    expect(stats.featuresAfter).toBe(1);
    expect(stats.partsAfter).toBeLessThanOrEqual(20);
    expect(stats.partsAfter).toBeGreaterThan(0);
    expect(stats.verticesAfter).toBeLessThan(stats.verticesBefore);
    expect(stats.verticesAfter).toBeGreaterThan(50);
    const mp = clipped.features[0].geometry as { type: string; coordinates: LonLat[][][] };
    expect(mp.type === 'Polygon' || mp.type === 'MultiPolygon').toBe(true);
    const polys = mp.type === 'Polygon' ? [mp.coordinates] : mp.coordinates;
    for (const p of polys) for (const r of p) expect(allInside(r, box)).toBe(true);
    const sea = clipGeoJson(china, { west: 140, south: 40, east: 150, north: 45 });
    expect(sea.stats.featuresAfter).toBe(0);
    expect(sea.clipped.features).toEqual([]);
  });

  it('真实数据 buildings.geojson（前 3000 要素）：区内小框要素数 ≤ 前且 > 0，所有点在框内', () => {
    const url = new URL('../../public/data/buildings.geojson', import.meta.url);
    const all = JSON.parse(readFileSync(url, 'utf8').replace(/^﻿/, '')) as GeoJsonFeatureCollection;
    const subset: GeoJsonFeatureCollection = { type: 'FeatureCollection', features: all.features.slice(0, 3000) };
    // 数据按空间排序，前 3000 个要素都在同一片区：用首要素包围盒外扩 0.004° 作研究区
    const first = (subset.features[0].geometry as { coordinates: LonLat[][] }).coordinates[0];
    let w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
    for (const [x, y] of first) { w = Math.min(w, x); e = Math.max(e, x); s = Math.min(s, y); n = Math.max(n, y); }
    const box: BoundingBox = { west: w - 0.004, south: s - 0.004, east: e + 0.004, north: n + 0.004 };
    const { clipped, stats } = clipGeoJson(subset, box);
    expect(stats.featuresBefore).toBe(3000);
    expect(stats.featuresAfter).toBeGreaterThan(0);
    expect(stats.featuresAfter).toBeLessThan(3000);
    expect(stats.verticesAfter).toBeLessThan(stats.verticesBefore);
    for (const f of clipped.features) {
      const g = f.geometry as { type: string; coordinates: unknown };
      const polys = g.type === 'Polygon' ? [g.coordinates as LonLat[][]] : (g.coordinates as LonLat[][][]);
      for (const p of polys) for (const r of p) expect(allInside(r, box)).toBe(true);
    }
  });
});

import { describe, it, expect } from 'vitest';
import {
  computeKdeGrid,
  computeIdwGrid,
  buildLiftedSurfaceMesh,
  computeDelaunay,
  computeVoronoi,
  findNearestSite,
  computeScreenGridAggregate,
  computeSpiderfyOffsets,
  generateRiverFlowField,
} from '../src/analysis/SpatialDataViz';
import { pointInPolygon2D } from '../src/analysis/TerrainModification';

describe('SpatialDataViz & RiverFlowField', () => {
  const bounds = { west: 114.20, east: 114.40, south: 30.50, north: 30.70 };

  it('computeKdeGrid 单簇点峰值落于簇心且归一化到 [0, 1]', () => {
    const pts = [
      { lon: 114.30, lat: 30.60, weight: 2 },
      { lon: 114.302, lat: 30.598, weight: 2 },
      { lon: 114.298, lat: 30.602, weight: 2 },
    ];
    const kde = computeKdeGrid(pts, bounds, 21, 21, 0.03);
    expect(kde.min).toBeCloseTo(0, 5);
    expect(kde.max).toBeCloseTo(1, 5);
    expect(kde.peakLon).toBeCloseTo(114.30, 1);
    expect(kde.peakLat).toBeCloseTo(30.60, 1);
  });

  it('computeIdwGrid 在样本点处精确还原值且 buildLiftedSurfaceMesh 生成合法三维曲面', () => {
    const samples = [
      { lon: 114.20, lat: 30.50, value: 10 },
      { lon: 114.40, lat: 30.50, value: 90 },
      { lon: 114.30, lat: 30.70, value: 50 },
    ];
    const idw = computeIdwGrid(samples, bounds, 11, 11, 2);
    expect(idw.rawMin).toBeCloseTo(10, 4);
    expect(idw.rawMax).toBeCloseTo(90, 4);
    // 左下角 (0, 0) 精确对应样本 10 → 归一化 0；右下角 (10, 0) 精确对应样本 90 → 归一化 1
    expect(idw.grid[0]).toBeCloseTo(0, 5);
    expect(idw.grid[10]).toBeCloseTo(1, 5);

    const mesh = buildLiftedSurfaceMesh(idw, 500, { baseHeightM: 20 });
    expect(mesh.vertexCount).toBe(11 * 11);
    expect(mesh.indexCount).toBe(10 * 10 * 6);
    expect(mesh.positions.length).toBe(mesh.vertexCount * 3);
    expect(mesh.colors.length).toBe(mesh.vertexCount * 4);
    for (let i = 0; i < mesh.positions.length; i++) {
      expect(Number.isFinite(mesh.positions[i])).toBe(true);
    }
  });

  it('computeDelaunay 满足空外接圆性质，computeVoronoi 单元与最近邻一致', () => {
    const sites: Array<[number, number]> = [
      [114.22, 30.52], [114.38, 30.53], [114.29, 30.56],
      [114.24, 30.63], [114.35, 30.64], [114.31, 30.68],
      [114.26, 30.58], [114.33, 30.59], [114.28, 30.62],
      [114.36, 30.57], [114.23, 30.56], [114.32, 30.52],
    ];
    const dl = computeDelaunay(sites);
    expect(dl.triangles.length).toBeGreaterThanOrEqual(3);
    expect(dl.edges.length).toBeGreaterThan(sites.length);

    // 验证空外接圆性质：没有其他点严格落入任一三角形的外接圆内
    for (let t = 0; t < dl.triangles.length; t += 3) {
      const a = dl.points[dl.triangles[t]];
      const b = dl.points[dl.triangles[t + 1]];
      const c = dl.points[dl.triangles[t + 2]];
      const d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
      if (Math.abs(d) < 1e-12) continue;
      const a2 = a[0] * a[0] + a[1] * a[1];
      const b2 = b[0] * b[0] + b[1] * b[1];
      const c2 = c[0] * c[0] + c[1] * c[1];
      const ux = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d;
      const uy = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d;
      const r2 = (a[0] - ux) ** 2 + (a[1] - uy) ** 2;
      for (let k = 0; k < dl.points.length; k++) {
        if (k === dl.triangles[t] || k === dl.triangles[t + 1] || k === dl.triangles[t + 2]) continue;
        const p = dl.points[k];
        const dist2 = (p[0] - ux) ** 2 + (p[1] - uy) ** 2;
        expect(dist2).toBeGreaterThanOrEqual(r2 - 1e-9);
      }
    }

    const vor = computeVoronoi(sites, bounds);
    expect(vor.cells.length).toBe(sites.length);
    // 任取探针点验证落入的 Voronoi 单元即为 findNearestSite 最近站点
    const probe: [number, number] = [114.30, 30.60];
    const nearest = findNearestSite(vor.delaunay.points, probe[0], probe[1]);
    expect(nearest).toBeGreaterThanOrEqual(0);
    const cell = vor.cells.find((c) => c.site === nearest)!;
    expect(cell).toBeDefined();
    expect(pointInPolygon2D(probe[0], probe[1], cell.polygon)).toBe(true);
  });

  it('computeScreenGridAggregate 与 computeSpiderfyOffsets 无重叠展开校验', () => {
    const sg = computeScreenGridAggregate(
      [
        { x: 10, y: 12, value: 3 },
        { x: 15, y: 18, value: 7 },
        { x: 80, y: 90, value: 5 },
      ],
      32,
    );
    expect(sg.cells.length).toBe(2);
    expect(sg.cells.reduce((s, c) => s + c.count, 0)).toBe(3);

    const ring6 = computeSpiderfyOffsets(200, 200, 6, 24);
    expect(ring6.length).toBe(6);
    for (let i = 0; i < ring6.length; i++) {
      for (let j = i + 1; j < ring6.length; j++) {
        expect(Math.hypot(ring6[i].x - ring6[j].x, ring6[i].y - ring6[j].y)).toBeGreaterThanOrEqual(23.5);
      }
    }

    const spiral18 = computeSpiderfyOffsets(200, 200, 18, 20);
    expect(spiral18.length).toBe(18);
  });

  it('generateRiverFlowField 河道中心流速大于近岸流速且切向沿下游方向', () => {
    const river = generateRiverFlowField(
      [
        [114.25, 30.55],
        [114.30, 30.55],
        [114.35, 30.55],
      ],
      150,
      2.5,
    );
    expect(river.positions.length).toBeGreaterThan(0);
    expect(river.indices.length).toBeGreaterThan(0);

    const centerSample = river.sampleRiverVelocity(114.30, 30.55);
    const bankSample = river.sampleRiverVelocity(114.30, 30.55 + 110 / 111320);
    const outsideSample = river.sampleRiverVelocity(114.30, 30.55 + 400 / 111320);

    expect(centerSample).not.toBeNull();
    expect(bankSample).not.toBeNull();
    expect(outsideSample).toBeNull();
    expect(centerSample!.speedMs).toBeGreaterThan(bankSample!.speedMs);
    expect(centerSample!.vx).toBeGreaterThan(2.0); // 沿正东下游流动
  });
});

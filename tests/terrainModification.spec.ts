import { describe, it, expect } from 'vitest';
import {
  pointInPolygon2D,
  distanceToPolygonEdgeMeters,
  triangulatePolygon2D,
  computePolygonAreaM2,
  buildExcavationMesh,
  TerrainFlattenManager,
  computeCutFill,
  computeTerrainFactors,
  extractContours,
  applyTerrainExaggeration,
  type LonLatCoord,
} from '../src/analysis/TerrainModification';

describe('TerrainModification', () => {
  // 凹 L 形多边形（缺右上角 [114.005..114.01, 30.005..30.01]）
  const concaveL: LonLatCoord[] = [
    [114.0, 30.0],
    [114.01, 30.0],
    [114.01, 30.005],
    [114.005, 30.005],
    [114.005, 30.01],
    [114.0, 30.01],
  ];

  it('pointInPolygon2D 准确判定凹多边形内外点', () => {
    expect(pointInPolygon2D(114.002, 30.002, concaveL)).toBe(true);
    expect(pointInPolygon2D(114.008, 30.002, concaveL)).toBe(true);
    expect(pointInPolygon2D(114.002, 30.008, concaveL)).toBe(true);
    // 凹槽缺口内应在外部
    expect(pointInPolygon2D(114.008, 30.008, concaveL)).toBe(false);
    expect(pointInPolygon2D(113.99, 30.005, concaveL)).toBe(false);
  });

  it('triangulatePolygon2D 凹 L 形耳切三角剖分覆盖 n-2 个三角形且面积精确守恒', () => {
    const tris = triangulatePolygon2D(concaveL);
    expect(tris.length).toBe((concaveL.length - 2) * 3);
    const areaL = computePolygonAreaM2(concaveL);
    const fullSquare: LonLatCoord[] = [
      [114.0, 30.0],
      [114.01, 30.0],
      [114.01, 30.01],
      [114.0, 30.01],
    ];
    const areaSq = computePolygonAreaM2(fullSquare);
    // L 形为正方形的 3/4 面积
    expect(areaL / areaSq).toBeCloseTo(0.75, 4);
  });

  it('buildExcavationMesh 支持凹多边形生成侧壁+底面网格并准确估算开挖量', () => {
    const mesh = buildExcavationMesh(concaveL, 20, () => 100, { edgeSubdivisions: 2 });
    expect(mesh.wallTriangleCount).toBe(concaveL.length * 2 * 2);
    expect(mesh.bottomTriangleCount).toBe(concaveL.length * 2 - 2);
    expect(mesh.bottomHeightMeters).toBeCloseTo(80, 6);
    expect(mesh.positions.length).toBeGreaterThan(0);
    expect(mesh.indices.length).toBe((mesh.wallTriangleCount + mesh.bottomTriangleCount) * 3);
    // 100 m 平地挖深 20 m → volume ≈ area * 20
    expect(Math.abs(mesh.volumeM3 - mesh.areaM2 * 20) / (mesh.areaM2 * 20)).toBeLessThan(0.05);
  });

  it('computeCutFill 在平面上精确还原挖方/填方/净土方体积', () => {
    const rect: LonLatCoord[] = [
      [114.0, 30.0],
      [114.002, 30.0],
      [114.002, 30.002],
      [114.0, 30.002],
    ];
    const exactArea = computePolygonAreaM2(rect);

    const cutOnly = computeCutFill(rect, 90, () => 100, { gridN: 40 });
    expect(cutOnly.fillVolumeM3).toBe(0);
    expect(Math.abs(cutOnly.cutVolumeM3 - exactArea * 10) / (exactArea * 10)).toBeLessThan(0.015);
    expect(cutOnly.netVolumeM3).toBeCloseTo(cutOnly.cutVolumeM3, 3);

    const fillOnly = computeCutFill(rect, 115, () => 100, { gridN: 40 });
    expect(fillOnly.cutVolumeM3).toBe(0);
    expect(Math.abs(fillOnly.fillVolumeM3 - exactArea * 15) / (exactArea * 15)).toBeLessThan(0.015);
    expect(fillOnly.netVolumeM3).toBeCloseTo(-fillOnly.fillVolumeM3, 3);
  });

  it('TerrainFlattenManager 区域内精确压平、羽化带单调平滑过渡、外部保持原值', () => {
    const mgr = new TerrainFlattenManager();
    const box: LonLatCoord[] = [
      [114.0, 30.0],
      [114.002, 30.0],
      [114.002, 30.002],
      [114.0, 30.002],
    ];
    mgr.addRegion({ id: 'site-a', polygon: box, targetHeight: 50, featherMeters: 100 });
    const base = () => 150;

    // 内部
    expect(mgr.sampleModifiedHeight(114.001, 30.001, base)).toBe(50);
    // 羽化带约 50 m 外（lat 约 0.00045°）
    const d50 = distanceToPolygonEdgeMeters(114.001, 30.002 + 0.00045, box);
    expect(d50).toBeGreaterThan(30);
    expect(d50).toBeLessThan(70);
    const hMid = mgr.sampleModifiedHeight(114.001, 30.002 + 0.00045, base);
    expect(hMid).toBeGreaterThan(50);
    expect(hMid).toBeLessThan(150);
    // 远大于 100 m 外
    expect(mgr.sampleModifiedHeight(114.001, 30.01, base)).toBe(150);

    const mesh = mgr.buildFlattenedSurfaceMesh('site-a', base, 12);
    expect(mesh.positions.length).toBe(12 * 12 * 3);
    expect(mesh.indices.length).toBe(11 * 11 * 6);
  });

  it('computeTerrainFactors 在解析斜坡上精确还原坡度与坡向', () => {
    const bounds = { west: 114.0, east: 114.01, south: 30.0, north: 30.01 };
    const mPerDegLat = 6371008.8 * (Math.PI / 180);
    // 向南每米升高 0 → 向北升高（即向南倾斜，坡向 = 180° 正南），斜率 k = 0.5 → 坡度 atan(0.5) ≈ 26.565°
    const k = 0.5;
    const slopeSampler = (_lon: number, lat: number) => (lat - 30.0) * mPerDegLat * k;
    const res = computeTerrainFactors(bounds, 15, 15, slopeSampler);

    const mid = 7 * 15 + 7;
    const expectedSlope = Math.atan(k) * (180 / Math.PI);
    expect(res.slopeDeg[mid]).toBeCloseTo(expectedSlope, 1);
    expect(res.aspectDeg[mid]).toBeCloseTo(180, 1);
    expect(res.tri[mid]).toBeGreaterThan(0);
    expect(Number.isFinite(res.twi[mid])).toBe(true);
  });

  it('extractContours 从圆锥山峰准确提取闭合等高线且高程匹配', () => {
    const bounds = { west: 114.0, east: 114.02, south: 30.0, north: 30.02 };
    const nx = 21;
    const ny = 21;
    const grid = new Float32Array(nx * ny);
    for (let iy = 0; iy < ny; iy++) {
      const y = (iy / (ny - 1) - 0.5) * 2;
      for (let ix = 0; ix < nx; ix++) {
        const x = (ix / (nx - 1) - 0.5) * 2;
        grid[iy * nx + ix] = Math.max(0, 100 * (1 - Math.hypot(x, y)));
      }
    }
    const contours = extractContours(grid, nx, ny, bounds, 25);
    expect(contours.map((c) => c.elevation)).toEqual([25, 50, 75]);
    for (const c of contours) {
      expect(c.segments.length).toBeGreaterThan(4);
      expect(c.polylines.length).toBeGreaterThanOrEqual(1);
    }
  });

  it('applyTerrainExaggeration 正确计算夸张高程并拒绝负倍率', () => {
    expect(applyTerrainExaggeration(500, 3, 100)).toBe(1300);
    expect(applyTerrainExaggeration(Number.NaN, 2)).toBe(0);
    expect(() => applyTerrainExaggeration(100, -1)).toThrow();
  });
});

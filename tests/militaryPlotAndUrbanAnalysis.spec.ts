import { describe, it, expect } from 'vitest';
import {
  ALL_PLOT_TYPES,
  generatePlotGeometry,
  transformControlPoints,
  MilitaryPlotManager,
  type LonLat,
} from '../src/handler/MilitaryPlot';
import {
  computeBearing,
  computeTriangleMeasure,
  computeLineOfSight,
  computeHeightRestriction,
  computeSunshineAnalysis,
  computeOpenness,
} from '../src/analysis/UrbanAnalysis';

describe('MilitaryPlot & UrbanAnalysis', () => {
  it('全部 15 种态势标绘类型均生成非空有限几何且多边形首尾闭合', () => {
    const pts4: LonLat[] = [
      [114.300, 30.540],
      [114.310, 30.540],
      [114.302, 30.552],
      [114.308, 30.552],
    ];
    expect(ALL_PLOT_TYPES.length).toBe(15);
    for (const type of ALL_PLOT_TYPES) {
      const geom = generatePlotGeometry(type, pts4);
      expect(geom.coordinates.length).toBeGreaterThanOrEqual(3);
      for (const [lon, lat] of geom.coordinates) {
        expect(Number.isFinite(lon) && Number.isFinite(lat)).toBe(true);
      }
      if (geom.kind === 'polygon') {
        const first = geom.coordinates[0];
        const last = geom.coordinates[geom.coordinates.length - 1];
        expect(last[0]).toBeCloseTo(first[0], 10);
        expect(last[1]).toBeCloseTo(first[1], 10);
      }
    }
  });

  it('transformControlPoints 旋转 360° 回到原点、缩放 2 倍跨度翻倍、GeoJSON 往返一致', () => {
    const pts: LonLat[] = [
      [114.300, 30.540],
      [114.310, 30.540],
      [114.305, 30.550],
    ];
    const rot360 = transformControlPoints(pts, { rotateDeg: 360 });
    expect(rot360[0][0]).toBeCloseTo(pts[0][0], 8);
    expect(rot360[0][1]).toBeCloseTo(pts[0][1], 8);

    const scaled2 = transformControlPoints(pts, { scale: 2 });
    expect(Math.abs(scaled2[1][0] - scaled2[0][0])).toBeCloseTo(Math.abs(pts[1][0] - pts[0][0]) * 2, 6);

    const mgr = new MilitaryPlotManager();
    mgr.addPlot({ id: 'atk-1', type: 'attack_arrow', controlPoints: pts });
    const fc = mgr.exportGeoJson();
    expect(fc.features.length).toBe(1);

    const mgr2 = new MilitaryPlotManager();
    expect(mgr2.importGeoJson(fc)).toBe(1);
    expect(mgr2.getPlot('atk-1')?.controlPoints[2][1]).toBeCloseTo(30.55, 8);
  });

  it('computeBearing 正北/正东/正南/正西精确校验与 computeTriangleMeasure 勾股恒等式', () => {
    expect(computeBearing([114, 30], [114, 31]).azimuthDeg).toBeCloseTo(0, 1);
    expect(computeBearing([114, 30], [115, 30]).azimuthDeg).toBeCloseTo(90, 0);
    expect(computeBearing([114, 31], [114, 30]).azimuthDeg).toBeCloseTo(180, 1);
    expect(computeBearing([115, 30], [114, 30]).azimuthDeg).toBeCloseTo(270, 0);

    const tri = computeTriangleMeasure(
      { lon: 114.3, lat: 30.5, height: 10 },
      { lon: 114.303, lat: 30.5, height: 110 },
    );
    expect(tri.heightDiffM).toBe(100);
    expect(tri.slopeDistanceM).toBeCloseTo(Math.hypot(tri.horizontalDistanceM, 100), 6);
    expect(tri.pitchDeg).toBeGreaterThan(0);
  });

  it('computeLineOfSight 区分平地通视与山峰遮挡并准确标出首个遮挡点', () => {
    const obs = { lon: 114.30, lat: 30.54, height: 50 };
    const tgt = { lon: 114.32, lat: 30.54, height: 50 };

    const clear = computeLineOfSight(obs, tgt, () => 10, { samples: 40 });
    expect(clear.visible).toBe(true);
    expect(clear.firstObstruction).toBeNull();

    // 中点 lon=114.31 处放置 200 m 山峰
    const blocked = computeLineOfSight(
      obs,
      tgt,
      (lon) => 10 + 200 * Math.exp(-(((lon - 114.31) / 0.002) ** 2)),
      { samples: 40 },
    );
    expect(blocked.visible).toBe(false);
    expect(blocked.firstObstruction).not.toBeNull();
    expect(blocked.firstObstruction!.ratio).toBeGreaterThan(0.3);
    expect(blocked.firstObstruction!.ratio).toBeLessThan(0.6);
  });

  it('computeHeightRestriction / computeSunshineAnalysis / computeOpenness 边界与单调性校验', () => {
    const hr = computeHeightRestriction(
      [
        { id: 'b1', lon: 114.301, lat: 30.541, baseHeight: 0, topHeight: 75 },
        { id: 'b2', lon: 114.302, lat: 30.541, baseHeight: 0, topHeight: 135 },
      ],
      100,
    );
    expect(hr.totalChecked).toBe(2);
    expect(hr.passCount).toBe(1);
    expect(hr.violations).toEqual([{ id: 'b2', topHeight: 135, exceedMeters: 35 }]);

    const pt = { lon: 114.30, lat: 30.54, height: 20 };
    const summer = new Date(Date.UTC(2026, 5, 21));
    const [sunOpen] = computeSunshineAnalysis([pt], summer, { startHour: 8, endHour: 16, stepMinutes: 30 });
    const [sunBlocked] = computeSunshineAnalysis([pt], summer, {
      startHour: 8,
      endHour: 16,
      stepMinutes: 30,
      isOccluded: () => true,
    });
    expect(sunOpen.sunlitHours).toBeGreaterThan(6);
    expect(sunBlocked.sunlitHours).toBe(0);

    const openAll = computeOpenness(pt, () => false);
    const closedAll = computeOpenness(pt, () => true);
    const halfBlocked = computeOpenness(pt, (_o, ray) => ray[2] < 0.5);
    expect(openAll.svf).toBeCloseTo(1, 5);
    expect(closedAll.svf).toBeCloseTo(0, 5);
    expect(halfBlocked.svf).toBeGreaterThan(0.2);
    expect(halfBlocked.svf).toBeLessThan(0.8);
  });
});

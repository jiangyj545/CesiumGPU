import { describe, it, expect } from 'vitest';
import {
  DRONE_CAMERA_PRESETS,
  computeFootprintAndSpacing,
  planOrthoWayline,
  planObliqueWayline,
  planPartitionedWayline,
  exportWpml,
  type WaylineLonLat,
} from '../src/analysis/DroneWaylinePlanner';
import {
  buildProjectorBasis,
  buildProjectiveViewProj,
  projectWorldPointToVideoUv,
  buildFrustumWireframePositions,
  VideoProjectionEffect,
  VIDEO_PROJECTION_WGSL,
  type VideoProjectorPose,
} from '../src/media/VideoProjection';
import { Cartesian3 } from '../src/math/Cartesian3';

describe('DroneWaylinePlanner & VideoProjection', () => {
  const surveyRect: WaylineLonLat[] = [
    [114.300, 30.540],
    [114.306, 30.540],
    [114.306, 30.544],
    [114.300, 30.544],
  ];

  it('computeFootprintAndSpacing 航高翻倍时 GSD 与间距严格翻倍', () => {
    const s100 = computeFootprintAndSpacing(100, DRONE_CAMERA_PRESETS.M3E, 0.8, 0.7);
    const s200 = computeFootprintAndSpacing(200, DRONE_CAMERA_PRESETS.M3E, 0.8, 0.7);
    expect(s200.gsdCmPerPx).toBeCloseTo(s100.gsdCmPerPx * 2, 6);
    expect(s200.sideSpacingM).toBeCloseTo(s100.sideSpacingM * 2, 6);
    expect(s200.forwardSpacingM).toBeCloseTo(s100.forwardSpacingM * 2, 6);
    expect(s100.gsdCmPerPx).toBeGreaterThan(1);
    expect(s100.gsdCmPerPx).toBeLessThan(5);
  });

  it('planOrthoWayline 在矩形航区生成完整弓字形航带并覆盖面积', () => {
    const mission = planOrthoWayline(surveyRect, {
      heightM: 120,
      forwardOverlap: 0.75,
      sideOverlap: 0.7,
      headingDeg: 90,
      speedMs: 10,
    });
    expect(mission.stripsCount).toBeGreaterThanOrEqual(4);
    expect(mission.waypoints.length).toBeGreaterThan(20);
    expect(mission.photoCount).toBe(mission.waypoints.length);
    expect(mission.totalDistanceM).toBeGreaterThan(1000);
    expect(mission.areaM2).toBeGreaterThan(200_000);
    // 所有航点落在航区包围盒内
    for (const wp of mission.waypoints) {
      expect(wp.lon).toBeGreaterThanOrEqual(114.2999);
      expect(wp.lon).toBeLessThanOrEqual(114.3061);
      expect(wp.lat).toBeGreaterThanOrEqual(30.5399);
      expect(wp.lat).toBeLessThanOrEqual(30.5441);
    }
  });

  it('planObliqueWayline 生成 5 组航线（1 正射 -90° + 4 方向倾斜 -45°）', () => {
    const missions = planObliqueWayline(surveyRect, { heightM: 100, obliquePitchDeg: -45 });
    expect(missions.length).toBe(5);
    expect(missions[0].waypoints[0].gimbalPitchDeg).toBe(-90);
    const obliquePitches = missions.slice(1).map((m) => m.waypoints[0].gimbalPitchDeg);
    expect(obliquePitches).toEqual([-45, -45, -45, -45]);
    // 倾斜组带边角外扩，总航程大于正射组
    expect(missions[1].totalDistanceM).toBeGreaterThan(missions[0].totalDistanceM);
  });

  it('planPartitionedWayline 按单架次续航上限自动切分多个架次', () => {
    const sorties = planPartitionedWayline(surveyRect, {
      heightM: 80,
      maxRangeMeters: 1500,
    });
    expect(sorties.length).toBeGreaterThanOrEqual(2);
    for (const s of sorties) {
      expect(s.totalDistanceM).toBeLessThanOrEqual(1501);
      expect(s.waypoints.length).toBeGreaterThanOrEqual(1);
    }
  });

  it('exportWpml 输出包含 wpml 命名空间与全部航点经纬度的合法 XML', () => {
    const mission = planOrthoWayline(surveyRect, { heightM: 100 });
    const { templateKml, waylinesWpml } = exportWpml(mission, { author: 'CesiumGPU-Test' });
    expect(templateKml).toContain('xmlns:wpml="http://www.dji.com/wpmz/1.0.2"');
    expect(templateKml).toContain('<wpml:author>CesiumGPU-Test</wpml:author>');
    expect(waylinesWpml).toContain('<wpml:waylineId>0</wpml:waylineId>');
    expect(waylinesWpml).toContain('<wpml:executeHeight>100.00</wpml:executeHeight>');
    expect(waylinesWpml).toContain(mission.waypoints[0].lon.toFixed(7));
  });

  it('VideoProjection 中心点命中 (0.5, 0.5) featherAlpha=1、边缘平滑羽化、视锥外归 0', () => {
    const pose: VideoProjectorPose = {
      lon: 114.303,
      lat: 30.542,
      height: 300,
      headingDeg: 0,
      pitchDeg: -45,
      fovYDeg: 45,
      aspect: 16 / 9,
      nearM: 10,
      farM: 1000,
      feather: 0.15,
    };
    const basis = buildProjectorBasis(pose);
    const mat = buildProjectiveViewProj(pose);
    expect(mat.length).toBe(16);

    // 沿视轴正中 200 m 处的点
    const dNorm = 200 / 6378137;
    const centerPt = new Cartesian3(
      basis.origin.x + basis.forward.x * dNorm,
      basis.origin.y + basis.forward.y * dNorm,
      basis.origin.z + basis.forward.z * dNorm,
    );
    const resCenter = projectWorldPointToVideoUv(centerPt, pose);
    expect(resCenter.inFrustum).toBe(true);
    expect(resCenter.u).toBeCloseTo(0.5, 5);
    expect(resCenter.v).toBeCloseTo(0.5, 5);
    expect(resCenter.featherAlpha).toBeCloseTo(1.0, 5);

    // 偏向右边缘 95% 位置（落入 0.15 羽化带内）
    const edgePt = new Cartesian3(
      centerPt.x + basis.right.x * (dNorm * basis.tanHalfFovX * 0.92),
      centerPt.y + basis.right.y * (dNorm * basis.tanHalfFovX * 0.92),
      centerPt.z + basis.right.z * (dNorm * basis.tanHalfFovX * 0.92),
    );
    const resEdge = projectWorldPointToVideoUv(edgePt, pose);
    expect(resEdge.inFrustum).toBe(true);
    expect(resEdge.featherAlpha).toBeGreaterThan(0);
    expect(resEdge.featherAlpha).toBeLessThan(1);

    // 相机背后点 → 视锥外
    const behindPt = new Cartesian3(
      basis.origin.x - basis.forward.x * dNorm,
      basis.origin.y - basis.forward.y * dNorm,
      basis.origin.z - basis.forward.z * dNorm,
    );
    const resBehind = projectWorldPointToVideoUv(behindPt, pose);
    expect(resBehind.inFrustum).toBe(false);
    expect(resBehind.featherAlpha).toBe(0);

    // 视锥线框 12 条边 + Effect 无 GPU 构造安全
    expect(buildFrustumWireframePositions(pose).length).toBe(12);
    const fx = new VideoProjectionEffect(null, { pose });
    expect(() => fx.prepare()).not.toThrow();
    expect(() => fx.destroy()).not.toThrow();
    expect(VIDEO_PROJECTION_WGSL).toContain('1.0 - uv.y * 2.0');
  });
});

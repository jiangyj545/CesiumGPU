import { describe, it, expect } from 'vitest';
import { Cartesian3 } from '../src/math/Cartesian3';
import { Cartographic } from '../src/math/Cartographic';
import { ecefFromLonLatHeight } from '../src/terrain/TerrainProvider';
import { Measure } from '../src/analysis/Measure';
import {
  TilesetFlattenModifier,
  TilesetClassificationManager,
  TILESET_FLATTEN_WGSL_SNIPPET,
} from '../src/tileset/TilesetModifier';
import {
  TransformGizmo,
  buildGizmoAxes,
  pickGizmoAxis,
} from '../src/handler/TransformGizmo';

function toEcef(lon: number, lat: number, h: number): Cartesian3 {
  const o: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight(lon, lat, h, o);
  return new Cartesian3(o[0], o[1], o[2]);
}

function ecefHeight(x: number, y: number, z: number): number {
  // `Cartographic.height` 为归一化单位（1 = EARTH_SCALE 米）
  return (
    Cartographic.fromCartesian(
      new Cartesian3(x * Measure.EARTH_SCALE, y * Measure.EARTH_SCALE, z * Measure.EARTH_SCALE),
    ).height * Measure.EARTH_SCALE
  );
}

describe('TilesetModifier & TransformGizmo', () => {
  it('TilesetFlattenModifier 压平区域内顶点至目标高程、区域外不变、restore 逐位还原', () => {
    expect(TILESET_FLATTEN_WGSL_SNIPPET).toContain('applyTilesetFlattenWGSL');
    const mod = new TilesetFlattenModifier();
    mod.addRegion({
      id: 'flat-1',
      polygon: [
        [114.300, 30.540],
        [114.304, 30.540],
        [114.304, 30.544],
        [114.300, 30.544],
      ],
      targetHeight: 15,
    });

    const insidePt = toEcef(114.302, 30.542, 120);
    const outsidePt = toEcef(114.320, 30.560, 120);
    const buf = new Float32Array([
      insidePt.x, insidePt.y, insidePt.z,
      outsidePt.x, outsidePt.y, outsidePt.z,
    ]);

    const res = mod.applyToPositions(buf, 3);
    expect(res.modifiedVertexCount).toBe(1);
    expect(ecefHeight(res.positions[0], res.positions[1], res.positions[2])).toBeCloseTo(15, 0);
    expect(ecefHeight(res.positions[3], res.positions[4], res.positions[5])).toBeCloseTo(120, 0);

    const restored = mod.restore()!;
    expect(Array.from(restored)).toEqual(Array.from(buf));
  });

  it('TilesetClassificationManager 单体拾取（含高度区间与凹多边形）与事件回调', () => {
    const cls = new TilesetClassificationManager();
    cls.addVolume({
      id: 'bldg-A',
      name: '东区商业楼',
      polygon: [
        [114.300, 30.540],
        [114.302, 30.540],
        [114.302, 30.542],
        [114.300, 30.542],
      ],
      minHeight: 0,
      maxHeight: 80,
      color: [0.2, 0.85, 1.0, 0.45],
      properties: { floors: 24 },
    });

    expect(cls.pickByLonLatHeight(114.301, 30.541, 40)?.id).toBe('bldg-A');
    expect(cls.pickByLonLatHeight(114.301, 30.541, 120)).toBeNull();
    expect(cls.pickByEcef(toEcef(114.301, 30.541, 30))?.id).toBe('bldg-A');

    let lastSelected: string | null = null;
    cls.onSelectionChange((sel) => { lastSelected = sel?.id ?? null; });
    cls.select('bldg-A');
    expect(lastSelected).toBe('bldg-A');

    const mesh = cls.buildVolumeGeometry(cls.selected!);
    expect(mesh.positions.length).toBe(4 * 2 * 3);
    expect(mesh.indices.length).toBeGreaterThan(0);
  });

  it('TransformGizmo 精确拾取 XYZ 轴并解算 100m 平移、90° 旋转与正值缩放', () => {
    const origin = toEcef(114.302, 30.542, 50);
    const basis = buildGizmoAxes(origin, 100);
    // 验证三轴正交单位向量
    expect(Cartesian3.magnitude(basis.axisX)).toBeCloseTo(1, 6);
    expect(Cartesian3.magnitude(basis.axisY)).toBeCloseTo(1, 6);
    expect(Cartesian3.magnitude(basis.axisZ)).toBeCloseTo(1, 6);

    // 射线从正上方 (+Z) 垂直射向 X 轴中点 → 命中 'x'
    const midX = new Cartesian3(
      origin.x + basis.axisX.x * basis.axisLengthNorm * 0.5,
      origin.y + basis.axisX.y * basis.axisLengthNorm * 0.5,
      origin.z + basis.axisX.z * basis.axisLengthNorm * 0.5,
    );
    const camAbove = new Cartesian3(
      midX.x + basis.axisZ.x * basis.axisLengthNorm * 2,
      midX.y + basis.axisZ.y * basis.axisLengthNorm * 2,
      midX.z + basis.axisZ.z * basis.axisLengthNorm * 2,
    );
    const downDir = new Cartesian3(-basis.axisZ.x, -basis.axisZ.y, -basis.axisZ.z);
    expect(pickGizmoAxis(camAbove, downDir, origin, 100, 'translate')).toBe('x');

    // 平移测试：沿 X 轴拖拽 100 m
    const gizmo = new TransformGizmo(origin, 100);
    gizmo.mode = 'translate';
    gizmo.beginDrag('x', camAbove, downDir);
    const camShifted = new Cartesian3(
      camAbove.x + basis.axisX.x * (100 / Measure.EARTH_SCALE),
      camAbove.y + basis.axisX.y * (100 / Measure.EARTH_SCALE),
      camAbove.z + basis.axisX.z * (100 / Measure.EARTH_SCALE),
    );
    const stT = gizmo.updateDrag(camShifted, downDir);
    expect(stT.translationMeters[0]).toBeCloseTo(100, 1);
    gizmo.endDrag();

    // 旋转测试：绕 Z 轴从 +X 转到 +Y（90° = π/2）
    gizmo.mode = 'rotate';
    const b2 = gizmo.getAxes();
    const rStartCam = new Cartesian3(
      b2.origin.x + b2.axisX.x * b2.axisLengthNorm + b2.axisZ.x * b2.axisLengthNorm,
      b2.origin.y + b2.axisX.y * b2.axisLengthNorm + b2.axisZ.y * b2.axisLengthNorm,
      b2.origin.z + b2.axisX.z * b2.axisLengthNorm + b2.axisZ.z * b2.axisLengthNorm,
    );
    const rEndCam = new Cartesian3(
      b2.origin.x + b2.axisY.x * b2.axisLengthNorm + b2.axisZ.x * b2.axisLengthNorm,
      b2.origin.y + b2.axisY.y * b2.axisLengthNorm + b2.axisZ.y * b2.axisLengthNorm,
      b2.origin.z + b2.axisY.z * b2.axisLengthNorm + b2.axisZ.z * b2.axisLengthNorm,
    );
    const dDown = new Cartesian3(-b2.axisZ.x, -b2.axisZ.y, -b2.axisZ.z);
    gizmo.beginDrag('z', rStartCam, dDown);
    const stR = gizmo.updateDrag(rEndCam, dDown);
    expect(stR.rotationRad[2]).toBeCloseTo(Math.PI / 2, 3);
    gizmo.endDrag();

    // 缩放测试：负方向过度拉拽仍保持正值下限 >= 0.05
    gizmo.mode = 'scale';
    gizmo.beginDrag('x', camAbove, downDir);
    const camNeg = new Cartesian3(
      camAbove.x - basis.axisX.x * (500 / Measure.EARTH_SCALE),
      camAbove.y - basis.axisX.y * (500 / Measure.EARTH_SCALE),
      camAbove.z - basis.axisX.z * (500 / Measure.EARTH_SCALE),
    );
    const stS = gizmo.updateDrag(camNeg, downDir);
    expect(stS.scale[0]).toBeGreaterThanOrEqual(0.05);
  });
});

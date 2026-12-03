import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { HeadingPitchRange } from '../../src/scene/HeadingPitchRange';
import { headingPitchRangeFromCamera } from '../../src/scene/EntityTracker';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { CesiumMath } from '../../src/math/CesiumMath';

/**
 * 与 CesiumJS 一致的两项相机语义（2026-12-03，用户拍板）：
 *
 * 1. fov（`PerspectiveFrustum.fov`）：作用于宽高中**较大的一边**——aspect（宽/高）≥ 1 时
 *    `frustum.fov` 是横向角、纵向 = 2·atan(tan(fov/2)/aspect)；< 1 时是纵向角。投影矩阵、
 *    拾取射线、SSE / 屏幕尺寸推导全部走 `Camera.tanHalfFovXY` / `frustum.fovy`。
 * 2. setView / flyTo 的 heading·pitch·roll 以**大地 ENU**（东、北、大地法线）为基准
 *    （Cesium setView 语义）：pitch = 0 看当地地平线、heading 从大地北顺时针、pitch ±90° 沿
 *    ±大地法线。旧实现以地心径向为 up，30°N 处 pitch −28° 实为 −27.84°。
 *
 * 期望值全部由测试内的独立算式给出（Cesium PerspectiveFrustum.update 原式 / 自带迭代的大地
 * ECEF→LLA 逆解），不调被测的 Camera 静态推导与 Cartographic。
 */

const DEG = Math.PI / 180;
const FOV = 60 * DEG; // 引擎缺省 frustum.fov
const A = 6378137.0; // WGS84 半长轴（米）= Camera.EARTH_SCALE
const B = 6356752.3142; // WGS84 半短轴（米）
const E2 = 1 - (B * B) / (A * A); // 第一偏心率平方

const dot = (a: Cartesian3, b: Cartesian3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const len = (a: Cartesian3): number => Math.hypot(a.x, a.y, a.z);
/** 夹角（度）：atan2(|a×b|, a·b)——在 0° / 180° 附近也保精度（acos 在 0 附近只有 √ε 精度）。 */
const angleDeg = (a: Cartesian3, b: Cartesian3): number =>
  (Math.atan2(len(Cartesian3.cross(a, b, new Cartesian3())), dot(a, b)) * 180) / Math.PI;

/**
 * 独立的大地 ENU（测试自带）：ECEF → 大地纬度的教科书定点迭代
 * （p = (N+h)·cosφ、z = (N(1−e²)+h)·sinφ ⇒ φ = atan2(z + e²·N·sinφ, p)），再按 Cesium
 * eastNorthUpToFixedFrame 的基向量公式组装。不调被测的 Camera 静态推导与 Cartographic。
 */
function geodeticEnu(pNorm: Cartesian3): { east: Cartesian3; north: Cartesian3; up: Cartesian3 } {
  const x = pNorm.x * A, y = pNorm.y * A, z = pNorm.z * A;
  const lon = Math.atan2(y, x);
  const rho = Math.hypot(x, y);
  let lat = Math.atan2(z, rho * (1 - E2));
  for (let i = 0; i < 10; i++) {
    const N = A / Math.sqrt(1 - E2 * Math.sin(lat) * Math.sin(lat));
    const next = Math.atan2(z + E2 * N * Math.sin(lat), rho);
    if (next === lat) break;
    lat = next;
  }
  const sinLat = Math.sin(lat), cosLat = Math.cos(lat);
  const sinLon = Math.sin(lon), cosLon = Math.cos(lon);
  return {
    east: new Cartesian3(-sinLon, cosLon, 0),
    north: new Cartesian3(-sinLat * cosLon, -sinLat * sinLon, cosLat),
    up: new Cartesian3(cosLat * cosLon, cosLat * sinLon, sinLat),
  };
}

/** 在独立大地 ENU 下量某方向的 heading（从北顺时针）/ pitch（地平线为 0），单位度。 */
function measureDeg(dir: Cartesian3, pNorm: Cartesian3): { heading: number; pitch: number } {
  const enu = geodeticEnu(pNorm);
  return {
    heading: Math.atan2(dot(dir, enu.east), dot(dir, enu.north)) / DEG,
    pitch: (Math.asin(Math.max(-1, Math.min(1, dot(dir, enu.up)))) * 180) / Math.PI,
  };
}

// ── 1. fov 规则 ───────────────────────────────────────────────────────────────

describe('Camera fov：Cesium PerspectiveFrustum 规则（fov 作用于宽高较大边）', () => {
  it('宽屏 16:9：frustum.fov 是横向角；纵向 = 2·atan(tan30°·9/16) ≈ 35.98°', () => {
    const camera = new Camera();
    camera.setAspectRatio(16 / 9);
    const tan = Camera.tanHalfFovXY(camera.frustum.fov, camera.frustum.aspectRatio);
    expect(tan.x).toBeCloseTo(Math.tan(FOV / 2), 12);
    expect(tan.y).toBeCloseTo(Math.tan(FOV / 2) * (9 / 16), 12);
    expect((2 * Math.atan(tan.x)) / DEG).toBeCloseTo(60, 10); // 横向仍是 60°
    expect(camera.frustum.fovy / DEG).toBeCloseTo(35.983, 2);
    expect(camera.frustum.fovy).toBeCloseTo(2 * Math.atan(Math.tan(FOV * 0.5) / (16 / 9)), 12);
    // 1.78 宽高比（任务书口径）：≈ 35.94°（注意不是 37.3°——2·atan(tan30°/1.78) 手算即此）
    expect(Camera.verticalFov(FOV, 1.78) / DEG).toBeCloseTo(35.941, 2);
  });

  it('竖屏 9:16：frustum.fov 是纵向角（60°），横向更窄 = 2·atan(tan30°·9/16) ≈ 35.98°', () => {
    const camera = new Camera();
    camera.setAspectRatio(9 / 16);
    const tan = Camera.tanHalfFovXY(camera.frustum.fov, camera.frustum.aspectRatio);
    expect(tan.y).toBeCloseTo(Math.tan(FOV / 2), 12);
    expect(tan.x).toBeCloseTo(Math.tan(FOV / 2) * (9 / 16), 12);
    expect(camera.frustum.fovy).toBeCloseTo(FOV, 12);
    expect((2 * Math.atan(tan.x)) / DEG).toBeCloseTo(35.983, 2);
  });

  it('aspect = 1：横向 = 纵向，frustum.fovy 原样等于 frustum.fov', () => {
    const camera = new Camera();
    expect(camera.frustum.aspectRatio).toBe(1);
    const tan = Camera.tanHalfFovXY(FOV, 1);
    expect(tan.x).toBeCloseTo(tan.y, 15);
    expect(camera.frustum.fovy).toBeCloseTo(FOV, 15);
  });

  it('宽高比切换：同一 fov 在 1:1 两侧分别按横向 / 纵向解释（逐帧按当前 aspect）', () => {
    const camera = new Camera();
    camera.setAspectRatio(1.5);
    expect(camera.frustum.fovy).toBeCloseTo(2 * Math.atan(Math.tan(FOV / 2) / 1.5), 12);
    camera.setAspectRatio(0.75);
    expect(camera.frustum.fovy).toBeCloseTo(FOV, 12);
    // 恰在 1:1 归到「较大边」分支（横向），结果与纵向分支相同
    camera.setAspectRatio(1);
    expect(camera.frustum.fovy).toBeCloseTo(FOV, 15);
  });

  it('投影矩阵与手算一致：proj[0] = cot(fovy/2)/aspect、proj[5] = cot(fovy/2)（宽屏 16:9）', () => {
    const camera = new Camera();
    camera.setAspectRatio(16 / 9);
    camera.setView({ destination: { lon: 114.3, lat: 30.45, height: 1000 } });
    void camera.projectionMatrix; // 触发 _updateProjMatrix
    const p = camera.projectionMatrix.values;
    // 独立手算：Cesium update 的 fovy 公式 → 透视矩阵主对角
    const fovyHand = 2 * Math.atan(Math.tan(FOV * 0.5) / (16 / 9));
    expect(p[0]).toBeCloseTo(1 / (Math.tan(fovyHand / 2) * (16 / 9)), 6);
    expect(p[5]).toBeCloseTo(1 / Math.tan(fovyHand / 2), 6);
    // 旧口径（fov 恒纵向）的 proj[5] = √3 ≈ 1.732 已不成立（判别力）
    expect(p[5]).not.toBeCloseTo(Math.sqrt(3), 2);
    // 竖屏：proj[5] = cot(30°) = √3、proj[0] = √3/aspect
    camera.setAspectRatio(9 / 16);
    void camera.projectionMatrix;
    const q = camera.projectionMatrix.values;
    expect(q[5]).toBeCloseTo(Math.sqrt(3), 6);
    expect(q[0]).toBeCloseTo(Math.sqrt(3) / (9 / 16), 6);
  });

  it('拾取射线与投影矩阵同源：NDC (±1, 0) / (0, ±1) 射线上的点恰投到视锥边缘（宽屏 16:9）', () => {
    const camera = new Camera();
    camera.setAspectRatio(16 / 9);
    camera.setView({
      destination: { lon: 114.3, lat: 30.45, height: 3000 },
      orientation: { heading: 22 * DEG, pitch: -28 * DEG, roll: 0 },
    });
    void camera.viewProjectionMatrix;
    const M = camera.viewProjectionMatrix.values;
    const ndcOf = (p: Cartesian3): [number, number] => {
      const cx = M[0] * p.x + M[4] * p.y + M[8] * p.z + M[12];
      const cy = M[1] * p.x + M[5] * p.y + M[9] * p.z + M[13];
      const cw = M[3] * p.x + M[7] * p.y + M[11] * p.z + M[15];
      return [cx / cw, cy / cw];
    };
    const d = 0.02; // ≈ 128 km，沿射线取一点
    for (const [nx, ny] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as Array<[number, number]>) {
      const ray = camera.pickRayDirection(nx, ny, new Cartesian3());
      const point = new Cartesian3(
        camera.position.x + ray.x * d, camera.position.y + ray.y * d, camera.position.z + ray.z * d);
      const got = ndcOf(point);
      expect(got[0]).toBeCloseTo(nx, 4);
      expect(got[1]).toBeCloseTo(ny, 4);
    }
    // 半视角：横向 = 30°（fov/2），纵向 = fovy/2 ≈ 17.99°
    const centre = camera.pickRayDirection(0, 0, new Cartesian3());
    expect(angleDeg(camera.pickRayDirection(1, 0, new Cartesian3()), centre)).toBeCloseTo(30, 6);
    expect(angleDeg(camera.pickRayDirection(0, 1, new Cartesian3()), centre)).toBeCloseTo(17.992, 3);
  });

  it('fovFromVerticalFov 是 verticalFov 的逆：宽屏 / 竖屏 / 1:1 三种宽高比', () => {
    for (const aspect of [16 / 9, 1, 9 / 16, 2.5, 0.3]) {
      for (const fovY of [CesiumMath.toRadians(45), FOV, CesiumMath.toRadians(90)]) {
        const fov = Camera.fovFromVerticalFov(fovY, aspect);
        expect(Camera.verticalFov(fov, aspect)).toBeCloseTo(fovY, 12);
        expect(Camera.tanHalfFovXY(fov, aspect).y).toBeCloseTo(Math.tan(fovY / 2), 12);
      }
    }
    // 宽屏下反算出的 fov 是横向角（> fovY）：45° 纵向 @16:9 ↔ 72.73° 横向
    expect(Camera.fovFromVerticalFov(CesiumMath.toRadians(45), 16 / 9) / DEG).toBeCloseTo(72.734, 2);
    // 竖屏下就等于 fovY
    expect(Camera.fovFromVerticalFov(CesiumMath.toRadians(45), 9 / 16)).toBe(CesiumMath.toRadians(45));
  });

  it('aspectRatio 缺失 / NaN 时按纵向处理（结构化桩相机的旧行为退路）', () => {
    const tan = Camera.tanHalfFovXY(FOV, Number.NaN, { x: 0, y: 0 });
    expect(tan.y).toBeCloseTo(Math.tan(FOV / 2), 12);
    expect(Number.isNaN(tan.x)).toBe(true);
    expect(Camera.verticalFov(Number.NaN, 2)).toBeNaN();
  });
});

// ── 2. setView / flyTo 朝向基准 = 大地 ENU ────────────────────────────────────

describe('setView 朝向基准 = 大地 ENU（Cesium setView 语义）', () => {
  const site = { lon: 114.3, lat: 30.45, height: 2000 };
  const HEADING = 22 * DEG;
  const PITCH = -28 * DEG;

  it('lat 30.45°、heading 22°、pitch −28°：独立大地 ENU 量得 pitch = −28.00±0.01、heading = 22.00±0.01', () => {
    const camera = new Camera();
    camera.setView({ destination: site, orientation: { heading: HEADING, pitch: PITCH, roll: 0 } });
    const got = measureDeg(camera.direction, camera.position);
    expect(got.pitch).toBeCloseTo(-28, 2);
    expect(got.heading).toBeCloseTo(22, 2);

    // 判别力：按旧的地心径向基准量，pitch 偏 ~0.16°（30°N 处大地法线与径向夹角 ~0.17°）
    const radial = Cartesian3.normalize(camera.position, new Cartesian3());
    const pitchGeocentric = (Math.asin(dot(camera.direction, radial)) * 180) / Math.PI;
    expect(Math.abs(pitchGeocentric + 28)).toBeGreaterThan(0.05);

    // roll 0：up 在 ENU 竖直平面内（right 水平），三轴正交单位
    const enu = geodeticEnu(camera.position);
    expect(dot(camera.right, enu.up)).toBeCloseTo(0, 10);
    expect(dot(camera.right, camera.direction)).toBeCloseTo(0, 12);
    expect(dot(camera.up, camera.direction)).toBeCloseTo(0, 12);
    expect(len(camera.direction)).toBeCloseTo(1, 12);
    expect(len(camera.up)).toBeCloseTo(1, 12);

    // 反向 getter 与之互逆（同一基准）
    const hpr = camera._deriveHeadingPitch();
    expect(hpr.pitch / DEG).toBeCloseTo(-28, 9);
    expect(hpr.heading / DEG).toBeCloseTo(22, 9);
  });

  it('heading 90° 看正东、pitch 0 沿地平线：direction = east 且与大地法线垂直', () => {
    const camera = new Camera();
    camera.setView({ destination: site, orientation: { heading: 90 * DEG, pitch: 0, roll: 0 } });
    const enu = geodeticEnu(camera.position);
    expect(angleDeg(camera.direction, enu.east)).toBeLessThan(1e-6);
    expect(dot(camera.direction, enu.up)).toBeCloseTo(0, 12);
    // 相机 up = 大地法线（水平视线、无 roll）
    expect(angleDeg(camera.up, enu.up)).toBeLessThan(1e-6);
  });

  it('pitch −90°：direction 与 −大地法线平行（朝下）；pitch +90°：与 +大地法线平行', () => {
    const down = new Camera();
    down.setView({ destination: site, orientation: { heading: 0, pitch: -Math.PI / 2, roll: 0 } });
    const enuDown = geodeticEnu(down.position);
    expect(dot(down.direction, enuDown.up)).toBeCloseTo(-1, 12);
    expect(len(Cartesian3.cross(down.direction, enuDown.up, new Cartesian3()))).toBeLessThan(1e-6);
    // 不再是地心方向：与 −径向夹角 ≈ 0.17°（30.45°N）
    expect(angleDeg(down.direction, Cartesian3.negate(Cartesian3.normalize(down.position, new Cartesian3()), new Cartesian3())))
      .toBeGreaterThan(0.1);

    const up = new Camera();
    up.setView({ destination: site, orientation: { heading: 0, pitch: Math.PI / 2, roll: 0 } });
    const enuUp = geodeticEnu(up.position);
    expect(dot(up.direction, enuUp.up)).toBeCloseTo(1, 12);
  });

  it('赤道处两种基准一致（回归）：大地法线 = 径向，pitch / heading 与旧口径逐位相同', () => {
    const camera = new Camera();
    camera.setView({
      destination: { lon: 10, lat: 0, height: 5000 },
      orientation: { heading: HEADING, pitch: PITCH, roll: 0 },
    });
    const enu = geodeticEnu(camera.position);
    const radial = Cartesian3.normalize(camera.position, new Cartesian3());
    expect(dot(enu.up, radial)).toBeCloseTo(1, 15);
    const got = measureDeg(camera.direction, camera.position);
    expect(got.pitch).toBeCloseTo(-28, 9);
    expect(got.heading).toBeCloseTo(22, 9);
    const pitchRadial = (Math.asin(dot(camera.direction, radial)) * 180) / Math.PI;
    expect(pitchRadial).toBeCloseTo(-28, 9);
  });

  it('flyTo 数值插值全程同一基准：终点 = setView 结果；中点量得 heading / pitch = 起止中值', () => {
    const target = { destination: site, orientation: { heading: HEADING, pitch: PITCH, roll: 0 } };
    const direct = new Camera();
    direct.setView(target);

    const flown = new Camera();
    flown.setView({
      destination: { lon: 113.0, lat: 31.0, height: 20000 },
      orientation: { heading: 10 * DEG, pitch: -10 * DEG, roll: 0 },
    });
    const start = measureDeg(flown.direction, flown.position);
    flown.flyTo({ ...target, duration: 1 });

    // 中点（QUINTIC_IN_OUT(0.5) = 0.5）：独立大地 ENU 下的 heading / pitch 是起止的线性中值
    flown.updateFlight(0.5);
    expect(flown.inFlight).toBe(true);
    const mid = measureDeg(flown.direction, flown.position);
    expect(mid.heading).toBeCloseTo((start.heading + 22) / 2, 9);
    expect(mid.pitch).toBeCloseTo((start.pitch - 28) / 2, 9);

    // 终点：与 setView 同一基准、同一结果
    flown.updateFlight(0.5);
    expect(flown.inFlight).toBe(false);
    expect(angleDeg(flown.direction, direct.direction)).toBeLessThan(1e-6);
    expect(angleDeg(flown.up, direct.up)).toBeLessThan(1e-6);
    expect(angleDeg(flown.right, direct.right)).toBeLessThan(1e-6);
    expect(Cartesian3.distance(flown.position, direct.position)).toBeLessThan(1e-9);
    const end = measureDeg(flown.direction, flown.position);
    expect(end.pitch).toBeCloseTo(-28, 9);
    expect(end.heading).toBeCloseTo(22, 9);
  });

  it('lookAt / headingPitchRangeFromCamera 同取目标处大地 ENU：中纬度往返回读同一 HeadingPitchRange', () => {
    const targetMetres = Cartesian3.fromDegrees(114.3, 30.45, 0);
    const camera = new Camera();
    camera.lookAt(targetMetres, new HeadingPitchRange(40 * DEG, -35 * DEG, 5000));
    const targetNorm = new Cartesian3(targetMetres.x / A, targetMetres.y / A, targetMetres.z / A);
    const enu = geodeticEnu(targetNorm);
    const arm = new Cartesian3(
      camera.position.x - targetNorm.x, camera.position.y - targetNorm.y, camera.position.z - targetNorm.z);
    // 摆放：在目标的大地 ENU 里沿 heading 40°、仰角 −pitch = 35° 的方向、距离 = range
    expect(len(arm) * A).toBeCloseTo(5000, 2);
    expect(Math.atan2(dot(arm, enu.east), dot(arm, enu.north)) / DEG).toBeCloseTo(40, 6);
    expect((Math.asin(dot(arm, enu.up) / len(arm)) * 180) / Math.PI).toBeCloseTo(35, 6);
    // 回读同一 hpr（同一大地基准——地心基准下 heading 会偏到 ≈ 40.06°，判别力）
    const hpr = headingPitchRangeFromCamera(camera, targetNorm);
    expect(hpr.heading / DEG).toBeCloseTo(40, 6);
    expect(hpr.pitch / DEG).toBeCloseTo(-35, 6);
    expect(hpr.range).toBeCloseTo(5000, 2);
  });
});

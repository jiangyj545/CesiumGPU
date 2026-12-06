import { describe, expect, it } from 'vitest';
import {
  EARTH_AXIS,
  SIDEREAL_DAY_SEC,
  SOLAR_DAY_SEC,
  angularOffsetDeg,
  cameraSpaceDirection,
  cameraSpacePoint,
  frameRight,
  geographicDeg,
  inertialHoldCamera,
  rotateAboutEarthAxis,
  rotatePositionAboutAxis,
  rotationAngle,
  rotationRateRadPerSec,
  sunDirectionAfter,
  type CameraFrameLike,
  type RotationVec3,
} from '../../src/analysis/EarthRotationDemo';

const DEG = Math.PI / 180;
const TAU = Math.PI * 2;

const v = (x: number, y: number, z: number): RotationVec3 => ({ x, y, z });
const dot = (a: RotationVec3, b: RotationVec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const cross = (a: RotationVec3, b: RotationVec3): RotationVec3 => ({
  x: a.y * b.z - a.z * b.y,
  y: a.z * b.x - a.x * b.z,
  z: a.x * b.y - a.y * b.x,
});
const len = (a: RotationVec3): number => Math.hypot(a.x, a.y, a.z);
const normalize = (a: RotationVec3): RotationVec3 => {
  const l = len(a);
  return { x: a.x / l, y: a.y / l, z: a.z / l };
};
const maxAbsDiff = (a: RotationVec3, b: RotationVec3): number =>
  Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y), Math.abs(a.z - b.z));

/** 独立实现：轴角 → 旋转矩阵（不走 Rodrigues 向量式），再左乘。 */
function rotateByMatrix(p: RotationVec3, axis: RotationVec3, angle: number): RotationVec3 {
  const k = normalize(axis);
  const { x, y, z } = k;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const t = 1 - c;
  return {
    x: (t * x * x + c) * p.x + (t * x * y - s * z) * p.y + (t * x * z + s * y) * p.z,
    y: (t * x * y + s * z) * p.x + (t * y * y + c) * p.y + (t * y * z - s * x) * p.z,
    z: (t * x * z - s * y) * p.x + (t * y * z + s * x) * p.y + (t * z * z + c) * p.z,
  };
}

/** 经纬高（度 / 米）→ 归一化 ECEF（球面近似，探针用）。 */
function at(lonDeg: number, latDeg: number, heightM = 0): RotationVec3 {
  const r = 1 + heightM / 6378137;
  const lon = lonDeg * DEG;
  const lat = latDeg * DEG;
  return v(r * Math.cos(lat) * Math.cos(lon), r * Math.cos(lat) * Math.sin(lon), r * Math.sin(lat));
}

/** 2 万 km 斜视机位（131 页同款）：看着地心。 */
function orbitCamera(lonDeg = 30, latDeg = 20, heightM = 20_000_000): CameraFrameLike {
  const position = at(lonDeg, latDeg, heightM);
  const direction = normalize(v(-position.x, -position.y, -position.z));
  // 相机 up：北向（垂直于视线）
  const north = v(-Math.sin(latDeg * DEG) * Math.cos(lonDeg * DEG), -Math.sin(latDeg * DEG) * Math.sin(lonDeg * DEG), Math.cos(latDeg * DEG));
  const up = normalize({ x: north.x - direction.x * dot(north, direction), y: north.y - direction.y * dot(north, direction), z: north.z - direction.z * dot(north, direction) });
  return { position, direction, up };
}

describe('rotationAngle — 地球自转角', () => {
  it('×3600 倍率 10 s（36000 s）：按太阳日 150.000°、按恒星日 150.411°（手算 360°·36000/86400 与 /86164.0905）', () => {
    expect((rotationAngle(36000, SOLAR_DAY_SEC) * 180) / Math.PI).toBeCloseTo(150, 10);
    expect((rotationAngle(36000, SIDEREAL_DAY_SEC) * 180) / Math.PI).toBeCloseTo(150.4107, 4);
    expect((rotationAngle(36000) * 180) / Math.PI).toBeCloseTo(150.4107, 4);   // 缺省 = 恒星日
  });

  it('随时间线性、可负、零点为 0；一个恒星日 / 太阳日各转一圈', () => {
    expect(rotationAngle(0)).toBe(0);
    const a = rotationAngle(1234.5);
    expect(rotationAngle(2469)).toBeCloseTo(2 * a, 12);
    expect(rotationAngle(-1234.5)).toBeCloseTo(-a, 15);
    expect(rotationAngle(SIDEREAL_DAY_SEC)).toBeCloseTo(TAU, 12);
    expect(rotationAngle(SOLAR_DAY_SEC, SOLAR_DAY_SEC)).toBeCloseTo(TAU, 12);
  });

  it('角速度 = 2π / 恒星日 = 7.2921158e-5 rad/s（IERS 地球自转角速度）', () => {
    expect(rotationRateRadPerSec()).toBeCloseTo(7.2921158e-5, 9);
    expect(rotationRateRadPerSec(SOLAR_DAY_SEC)).toBeCloseTo(TAU / 86400, 15);
  });

  it('非有限时间、非正的周期长度 → RangeError', () => {
    expect(() => rotationAngle(Number.NaN)).toThrow(RangeError);
    expect(() => rotationAngle(1, 0)).toThrow(RangeError);
    expect(() => rotationAngle(1, Number.POSITIVE_INFINITY)).toThrow(RangeError);
  });
});

describe('rotatePositionAboutAxis — Rodrigues 轴角旋转', () => {
  it('与独立的旋转矩阵实现逐分量一致（任意轴、任意向量、多组角度）', () => {
    const vectors = [v(0.3, -0.7, 0.64), v(1, 0, 0), v(0, 0, 1), v(-0.52, 0.38, 0.76)];
    const axes = [v(0, 0, 1), v(1, 0, 0), v(0.6, 0.8, 0), normalize(v(0.3, -0.5, 0.81))];
    const angles = [0.1, 0.7853981633974483, 2.0, -1.234, 6.283185307179586];
    for (const p of vectors) {
      for (const k of axes) {
        for (const a of angles) {
          expect(maxAbsDiff(rotatePositionAboutAxis(p, [k.x, k.y, k.z], a), rotateByMatrix(p, k, a))).toBeLessThan(1e-14);
        }
      }
    }
  });

  it('保长；轴上的点不动；转 2π 回到原点；正转再反转往返一致', () => {
    const p = v(0.3, -0.7, 0.64);
    const k = normalize(v(0.3, -0.5, 0.81));
    const q = rotatePositionAboutAxis(p, [k.x, k.y, k.z], 1.1);
    expect(len(q)).toBeCloseTo(len(p), 14);
    const onAxis = v(k.x * 2.5, k.y * 2.5, k.z * 2.5);
    expect(maxAbsDiff(rotatePositionAboutAxis(onAxis, [k.x, k.y, k.z], 2.3), onAxis)).toBeLessThan(1e-14);
    expect(maxAbsDiff(rotatePositionAboutAxis(p, [k.x, k.y, k.z], TAU), p)).toBeLessThan(1e-14);
    expect(maxAbsDiff(rotatePositionAboutAxis(q, [k.x, k.y, k.z], -1.1), p)).toBeLessThan(1e-14);
  });

  it('右手系：绕地轴 +Z 转 +90° 把经度 0° 的赤道点转到 90°E（向东）；地心纬度不变', () => {
    const q = rotatePositionAboutAxis(v(1, 0, 0), EARTH_AXIS, Math.PI / 2);
    expect(maxAbsDiff(q, v(0, 1, 0))).toBeLessThan(1e-15);
    const g = geographicDeg(rotateAboutEarthAxis(at(-33, 45), 37 * DEG));
    expect(g.lonDeg).toBeCloseTo(4, 12);
    expect(g.latDeg).toBeCloseTo(45, 12);
    expect(g.radius).toBeCloseTo(1, 12);
  });

  it('轴校验：零向量 / 非有限抛错；非单位轴内部归一化；三元组与 {x,y,z} 两种写法等价；不改动入参', () => {
    const p = v(0.3, -0.7, 0.64);
    const before = { ...p };
    expect(() => rotatePositionAboutAxis(p, [0, 0, 0], 1)).toThrow(RangeError);
    expect(() => rotatePositionAboutAxis(p, [Number.NaN, 0, 1], 1)).toThrow(RangeError);
    expect(() => rotatePositionAboutAxis(p, [0, 0, 1], Number.NaN)).toThrow(RangeError);
    expect(() => rotatePositionAboutAxis(v(Number.NaN, 0, 1), [0, 0, 1], 1)).toThrow(RangeError);
    const a = rotatePositionAboutAxis(p, [0, 0, 5], 0.7);
    const b = rotatePositionAboutAxis(p, { x: 0, y: 0, z: 1 }, 0.7);
    const c = rotatePositionAboutAxis(p, { x: 0, y: 0, z: -3 }, 0.7);
    expect(maxAbsDiff(a, b)).toBe(0);
    // 反向轴 = 反向角：绕 −k 转 θ 等于绕 +k 转 −θ
    expect(maxAbsDiff(c, rotatePositionAboutAxis(p, [0, 0, 1], -0.7))).toBeLessThan(1e-15);
    expect(p).toEqual(before);
  });
});

describe('inertialHoldCamera — 惯性保持', () => {
  it('地球自转 10°：相机 ECEF 经度减少 10°（向西）、纬度与地心距不变、视线仍指向地心、三轴正交', () => {
    const cam = orbitCamera(30, 20, 20_000_000);
    const held = inertialHoldCamera(cam, 10 * DEG);
    const g0 = geographicDeg(cam.position);
    const g1 = geographicDeg(held.position);
    expect(g1.lonDeg).toBeCloseTo(g0.lonDeg - 10, 12);
    expect(g1.latDeg).toBeCloseTo(g0.latDeg, 12);
    expect(g1.radius).toBeCloseTo(g0.radius, 14);
    expect(dot(held.direction, normalize(held.position))).toBeCloseTo(-1, 14);
    expect(len(held.direction)).toBeCloseTo(1, 14);
    expect(len(held.up)).toBeCloseTo(1, 14);
    expect(len(held.right)).toBeCloseTo(1, 14);
    expect(dot(held.direction, held.up)).toBeCloseTo(0, 14);
    expect(maxAbsDiff(held.right, cross(held.direction, held.up))).toBeLessThan(1e-14);
    // 入参未被改动
    expect(geographicDeg(cam.position).lonDeg).toBeCloseTo(30, 12);
  });

  it('增量 0 → 原帧逐位不变', () => {
    const cam = orbitCamera();
    const held = inertialHoldCamera(cam, 0);
    expect(held.position).toEqual(cam.position);
    expect(held.direction).toEqual(cam.direction);
    expect(held.up).toEqual(cam.up);
  });

  it('分步保持可累加：N 小步 = 一步大步（同轴旋转可加，1e-12）', () => {
    let frame: CameraFrameLike = orbitCamera(-75, 35, 20_000_000);
    const total = 37.5 * DEG;
    const n = 50;
    for (let i = 0; i < n; i++) frame = inertialHoldCamera(frame, total / n);
    const once = inertialHoldCamera(orbitCamera(-75, 35, 20_000_000), total);
    expect(maxAbsDiff(frame.position, once.position)).toBeLessThan(1e-12);
    expect(maxAbsDiff(frame.direction, once.direction)).toBeLessThan(1e-12);
    expect(maxAbsDiff(frame.up, once.up)).toBeLessThan(1e-12);
  });

  it('惯性系：恒星（惯性空间不动 → ECEF 里以恒星日角速度向西转）在保持后的相机系里逐位不动', () => {
    const cam = orbitCamera();
    const tSec = 36000;                                   // 10 h
    const star0 = normalize(v(0.3, 0.8, 0.4));
    const star1 = rotateAboutEarthAxis(star0, -rotationAngle(tSec));
    const held = inertialHoldCamera(cam, rotationAngle(tSec));
    expect(maxAbsDiff(cameraSpaceDirection(cam, star0), cameraSpaceDirection(held, star1))).toBeLessThan(1e-14);
    // 不保持时（地固相机）同一颗恒星在画面里转到了别处：两个方向夹角 = 经度差 150.41° × cos(赤纬) ≈ 122°
    const a = cameraSpaceDirection(cam, star0);
    const b = cameraSpaceDirection(cam, star1);
    const sep = (Math.acos(Math.max(-1, Math.min(1, dot(a, b)))) * 180) / Math.PI;
    expect(sep).toBeGreaterThan(100);
    expect(sep).toBeCloseTo(122, 0);
  });

  it('太阳在惯性系里只剩周年漂移：10 h 漂 0.9856°·(10/24) = 0.4107°（恒星日角 − 太阳日角），不是 150°', () => {
    const cam = orbitCamera();
    const tSec = 36000;
    const sun0 = normalize(v(0.3, 0.8, 0.4));
    const sun1 = sunDirectionAfter(sun0, tSec);
    const held = inertialHoldCamera(cam, rotationAngle(tSec));
    const d0 = cameraSpaceDirection(cam, sun0);
    const d1 = cameraSpaceDirection(held, sun1);
    const separation = (Math.acos(Math.max(-1, Math.min(1, dot(d0, d1)))) * 180) / Math.PI;
    // 独立公式：惯性系里太阳沿黄道走的角 = 恒星日自转角 − 太阳日扫角；投影到天球 = 经度漂移 × cos(赤纬)
    const driftRad = rotationAngle(tSec) - (TAU * tSec) / SOLAR_DAY_SEC;
    expect((driftRad * 180) / Math.PI).toBeCloseTo(0.4107, 4);
    const decl = Math.asin(sun0.z);
    const expected = Math.acos(Math.sin(decl) ** 2 + Math.cos(decl) ** 2 * Math.cos(driftRad));
    expect(separation).toBeCloseTo((expected * 180) / Math.PI, 9);
    expect(separation).toBeLessThan(0.42);
    // 太阳方向在 ECEF 里向西转的角 = 太阳日角速度 × t（经度平移，赤纬不变）
    const lon0 = Math.atan2(sun0.y, sun0.x);
    const lon1 = Math.atan2(sun1.y, sun1.x);
    expect(lon1 - lon0).toBeCloseTo(-(TAU * tSec) / SOLAR_DAY_SEC, 9);
    expect(sun1.z).toBeCloseTo(sun0.z, 14);
  });

  it('地固视角：相机不动时地表目标（ECEF 固定）在相机系里不动；惯性保持时它按 +δ 向东转', () => {
    const cam = orbitCamera();
    const target = at(114.3, 30.5, 0);                    // 武汉
    const delta = 5 * DEG;
    const held = inertialHoldCamera(cam, delta);
    // 地固视角：同一帧两次取相机系坐标 → 相同（平凡但钉住口径）
    expect(maxAbsDiff(cameraSpacePoint(cam, target), cameraSpacePoint(cam, target))).toBe(0);
    // 惯性保持：目标在新帧里的相机系坐标 = 原帧里「向东转 δ 后的地表点」的坐标
    const rotatedTarget = rotateAboutEarthAxis(target, delta);
    const a = cameraSpacePoint(held, target);
    const b = cameraSpacePoint(cam, rotatedTarget);
    expect(Math.abs(a.x - b.x)).toBeLessThan(1e-6 * Math.max(1, Math.abs(b.x)));
    expect(Math.abs(a.y - b.y)).toBeLessThan(1e-6 * Math.max(1, Math.abs(b.y)));
    expect(Math.abs(a.z - b.z) / Math.abs(b.z)).toBeLessThan(1e-12);
    // 不保持（δ = 0）则目标坐标不变
    const same = inertialHoldCamera(cam, 0);
    expect(maxAbsDiff(cameraSpacePoint(same, target), cameraSpacePoint(cam, target))).toBe(0);
  });

  it('非有限增量 / 非有限相机分量 → RangeError', () => {
    expect(() => inertialHoldCamera(orbitCamera(), Number.NaN)).toThrow(RangeError);
    expect(() => inertialHoldCamera({ position: v(Number.NaN, 0, 1), direction: v(0, 0, -1), up: v(0, 1, 0) }, 1)).toThrow(RangeError);
  });
});

describe('相机系坐标工具', () => {
  const cam: CameraFrameLike = {
    position: v(0, 0, 0),
    direction: v(0, 0, -1),
    up: v(0, 1, 0),
  };

  it('正前方 1000 m → (0, 0, 1000)；右 / 上为正；right 缺省 = direction × up', () => {
    expect(cameraSpacePoint(cam, v(0, 0, -1000))).toEqual(v(0, 0, 1000));
    expect(cameraSpacePoint(cam, v(5, 0, -10)).x).toBeCloseTo(5, 12);
    expect(cameraSpacePoint(cam, v(0, 7, -10)).y).toBeCloseTo(7, 12);
    const right = frameRight(cam);
    expect(right.x).toBeCloseTo(1, 12);
    expect(right.y).toBeCloseTo(0, 12);
    expect(right.z).toBeCloseTo(0, 12);
  });

  it('画面中心偏角：右偏 10° 的目标 = 10°；视线反方向 = 180°', () => {
    const p = v(Math.tan(10 * DEG) * 10, 0, -10);
    expect(angularOffsetDeg(cam, p)).toBeCloseTo(10, 12);
    expect(angularOffsetDeg(cam, v(0, 0, 5))).toBeCloseTo(180, 12);
    expect(angularOffsetDeg(cam, v(0, 0, 0))).toBe(0);
  });

  it('direction 与 up 平行且无 right → 抛错；显式 right 优先', () => {
    expect(() => frameRight({ position: v(0, 0, 0), direction: v(0, 0, -1), up: v(0, 0, 1) })).toThrow(RangeError);
    expect(frameRight({ position: v(0, 0, 0), direction: v(0, 1, 0), up: v(0, 0, 1), right: v(3, 0, 0) })).toEqual(v(1, 0, 0));
    expect(() => cameraSpacePoint(cam, v(Number.NaN, 0, 0))).toThrow(RangeError);
  });
});

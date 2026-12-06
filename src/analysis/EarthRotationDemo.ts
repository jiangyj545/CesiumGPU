/**
 * EarthRotationDemo — 地球自转几何（纯函数、确定性、无 GPU / DOM 依赖）。
 *
 * ## 坐标与符号约定
 * - 引擎世界 = 归一化 ECEF（地心固连系，地球半径 = 1）。影像 / 地形 / 实体全部**固定**在这个
 *   系里——地球本身在引擎里不转；能转的只有两样：太阳方向（`SunPosition.computeSunDirection`
 *   按 GMST 随时间绕地轴向西转）和相机。
 * - 地轴 = ECEF +Z（北极），{@link EARTH_AXIS}。地球自转**向东**（从北极上空看逆时针 = 绕 +Z
 *   的右手正方向），自转角 δ(t) = 2π·t / T，t 为模拟经过的秒数。
 * - 太阳在 ECEF 里相对地固系**向西**转（GMST 递增 → 直射点经度递减），一圈 = 1 个太阳日
 *   （{@link SOLAR_DAY_SEC}）；地球相对惯性空间转一圈 = 1 个恒星日（{@link SIDEREAL_DAY_SEC}）。
 *
 * ## 两种视角（131 页）
 * - **地固视角**（缺省）：相机在 ECEF 里不动 → 地表目标在画面里不动、太阳 / 晨昏线随时间扫过。
 * - **惯性保持**（{@link inertialHoldCamera}）：地球自转了 +δ，相机在 ECEF 里绕地轴**反向**转 δ
 *   （向西）→ 相机在惯性空间里指向不变：星空 / 太阳在画面里不动、地表（随地球）向东转。
 *   任务书把这一模式的画面写成「地表目标不动、天空 / 太阳在转」——那其实是地固视角的画面；
 *   在 ECEF 地球不转的引擎里只转相机不可能让地表目标不动，本模块按物理正确的惯性系实现。
 *
 * ## 可复算的基准量（供独立手算 / spec）
 * - ×3600 倍率 10 s → t = 36000 s：自转角 = 360° × 36000 / 86400 = **150.000°**（按太阳日），
 *   按恒星日 86164.0905 s 为 **150.237°**；
 * - 惯性保持 δ = 10°：相机 ECEF 经度减少 10°（向西），|position| 不变，视线仍指向地心；
 * - 太阳直射点 ECEF 方向 s 满足 s(t) = R_z(−2π·t/86400)·s(0)，故在「按恒星日反向转」的惯性
 *   相机系里不动。
 *
 * @example
 * ```ts
 * const delta = rotationAngle(simSeconds);            // 地球自转角（rad）
 * const next = inertialHoldCamera(camera, delta);    // 惯性保持：相机绕地轴反向转 delta
 * camera.position.x = next.position.x;                // …写回相机（页面负责标脏视图矩阵）
 * ```
 */

/** 太阳日（秒）：太阳方向在 ECEF 里绕地轴转一圈。 */
export const SOLAR_DAY_SEC = 86400;
/** 恒星日（秒）：地球相对惯性空间自转一圈（1986 IERS 值 86164.0905）。 */
export const SIDEREAL_DAY_SEC = 86164.0905;
/** 地轴：归一化 ECEF 的 +Z（北极方向，单位向量）。 */
export const EARTH_AXIS: readonly [number, number, number] = [0, 0, 1];

const TAU = 2 * Math.PI;

/** 三维向量（与引擎 `Cartesian3` 结构兼容：只读 x / y / z）。 */
export interface RotationVec3 {
  x: number;
  y: number;
  z: number;
}

/** 轴向量：三元组或 `{x,y,z}`。 */
export type AxisInput = readonly [number, number, number] | RotationVec3;

/** 相机帧（位置 + 三轴，归一化 ECEF）。`right` 缺省由 direction × up 推导。 */
export interface CameraFrameLike {
  position: RotationVec3;
  direction: RotationVec3;
  up: RotationVec3;
  right?: RotationVec3;
}

/** {@link inertialHoldCamera} 的输出：全新的四个向量（不改动入参）。 */
export interface CameraFrame {
  position: RotationVec3;
  direction: RotationVec3;
  up: RotationVec3;
  right: RotationVec3;
}

function assertFiniteVec(v: RotationVec3, name: string): void {
  if (!v || !Number.isFinite(v.x) || !Number.isFinite(v.y) || !Number.isFinite(v.z)) {
    throw new RangeError(`EarthRotationDemo: ${name} 必须是有限三维向量`);
  }
}

function isVec3(axis: AxisInput): axis is RotationVec3 {
  return !Array.isArray(axis);
}

/** 轴分量读取 + 校验（零向量 / 非有限 → RangeError）并归一化。 */
function resolveAxis(axis: AxisInput): RotationVec3 {
  let ax: number;
  let ay: number;
  let az: number;
  if (isVec3(axis)) {
    assertFiniteVec(axis, 'axis');
    ax = axis.x;
    ay = axis.y;
    az = axis.z;
  } else {
    ax = axis[0];
    ay = axis[1];
    az = axis[2];
  }
  if (!Number.isFinite(ax) || !Number.isFinite(ay) || !Number.isFinite(az)) {
    throw new RangeError('EarthRotationDemo: 旋转轴分量必须是有限数');
  }
  const len = Math.hypot(ax, ay, az);
  if (!(len > 1e-12)) {
    throw new RangeError('EarthRotationDemo: 旋转轴不能是零向量');
  }
  return { x: ax / len, y: ay / len, z: az / len };
}

/**
 * 地球自转角（rad，**不取模**，可负）。
 * @param tSec 模拟经过的秒数（负 = 倒退）
 * @param dayLengthSec 转一圈的秒数；缺省恒星日 {@link SIDEREAL_DAY_SEC}
 *   （相机惯性保持用这个），传 {@link SOLAR_DAY_SEC} 得到太阳 / 晨昏线扫过的角度。
 */
export function rotationAngle(tSec: number, dayLengthSec: number = SIDEREAL_DAY_SEC): number {
  if (!Number.isFinite(tSec)) throw new RangeError('EarthRotationDemo: tSec 必须是有限数');
  if (!Number.isFinite(dayLengthSec) || !(dayLengthSec > 0)) {
    throw new RangeError('EarthRotationDemo: dayLengthSec 必须是正的有限数');
  }
  return (TAU * tSec) / dayLengthSec;
}

/** 自转角速度（rad/s）；缺省恒星日（7.292115e-5 rad/s）。 */
export function rotationRateRadPerSec(dayLengthSec: number = SIDEREAL_DAY_SEC): number {
  return rotationAngle(1, dayLengthSec);
}

/**
 * Rodrigues 轴角旋转：v' = v·cosθ + (k×v)·sinθ + k·(k·v)(1−cosθ)，k 为单位轴。
 * 右手系：绕 +Z 转 +90° 把 (1,0,0)（经度 0°）转到 (0,1,0)（经度 90°E，向东）。
 * @param p 被旋转的点 / 向量（不改动）
 * @param axisUnit 旋转轴（单位向量；长度略偏离 1 时内部归一化，零向量抛错）
 * @param angleRad 转角（rad，右手正方向）
 * @returns 新向量 `{x,y,z}`
 */
export function rotatePositionAboutAxis(p: RotationVec3, axisUnit: AxisInput, angleRad: number): RotationVec3 {
  assertFiniteVec(p, 'p');
  if (!Number.isFinite(angleRad)) throw new RangeError('EarthRotationDemo: angleRad 必须是有限数');
  const k = resolveAxis(axisUnit);
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);
  const dot = k.x * p.x + k.y * p.y + k.z * p.z;
  const cx = k.y * p.z - k.z * p.y;
  const cy = k.z * p.x - k.x * p.z;
  const cz = k.x * p.y - k.y * p.x;
  return {
    x: p.x * c + cx * s + k.x * dot * (1 - c),
    y: p.y * c + cy * s + k.y * dot * (1 - c),
    z: p.z * c + cz * s + k.z * dot * (1 - c),
  };
}

/** 绕地轴旋转的简写（轴 = {@link EARTH_AXIS}）。 */
export function rotateAboutEarthAxis(p: RotationVec3, angleRad: number): RotationVec3 {
  return rotatePositionAboutAxis(p, EARTH_AXIS, angleRad);
}

/**
 * 太阳直射点方向（地心指向太阳的 ECEF 单位向量）在 t 秒后的位置：绕地轴**向西**转
 * 太阳日角 2π·t/86400（GMST 递增 360.9856°、赤经同时东移 0.9856°，净效果 = 一天一圈）。
 * @param sunDir t = 0 时地心指向太阳的单位向量
 */
export function sunDirectionAfter(sunDir: RotationVec3, tSec: number): RotationVec3 {
  return rotateAboutEarthAxis(sunDir, -rotationAngle(tSec, SOLAR_DAY_SEC));
}

/** 向量点积 / 叉乘 / 模长（页面上也要用，避免各自手写）。 */
export function vecDot(a: RotationVec3, b: RotationVec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
export function vecCross(a: RotationVec3, b: RotationVec3): RotationVec3 {
  return { x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x };
}
export function vecMagnitude(v: RotationVec3): number {
  return Math.hypot(v.x, v.y, v.z);
}

/** 相机右轴：优先用 `camera.right`，否则 direction × up 归一化。 */
export function frameRight(camera: CameraFrameLike): RotationVec3 {
  if (camera.right) {
    const len = vecMagnitude(camera.right);
    if (len > 1e-12) return { x: camera.right.x / len, y: camera.right.y / len, z: camera.right.z / len };
  }
  const r = vecCross(camera.direction, camera.up);
  const len = vecMagnitude(r);
  if (!(len > 1e-12)) {
    throw new RangeError('EarthRotationDemo: direction 与 up 平行，无法确定相机右轴');
  }
  return { x: r.x / len, y: r.y / len, z: r.z / len };
}

/**
 * 惯性保持：地球相对惯性空间自转了 `earthRotationDeltaRad`（向东为正），把相机绕地轴**反向**
 * 转同样的角度（在 ECEF 里向西），使相机在惯性空间中的指向保持不变。位置与三轴一起转，
 * 模长 / 正交性不变；只做数学——返回全新的一帧，不改动入参（页面负责写回相机并标脏视图矩阵）。
 * @param camera 当前相机帧（归一化 ECEF）
 * @param earthRotationDeltaRad 这一步地球自转角增量（rad；= `rotationAngle(模拟秒增量)`）
 */
export function inertialHoldCamera(camera: CameraFrameLike, earthRotationDeltaRad: number): CameraFrame {
  assertFiniteVec(camera.position, 'camera.position');
  assertFiniteVec(camera.direction, 'camera.direction');
  assertFiniteVec(camera.up, 'camera.up');
  if (!Number.isFinite(earthRotationDeltaRad)) {
    throw new RangeError('EarthRotationDemo: earthRotationDeltaRad 必须是有限数');
  }
  const angle = -earthRotationDeltaRad;
  const right = frameRight(camera);
  return {
    position: rotatePositionAboutAxis(camera.position, EARTH_AXIS, angle),
    direction: rotatePositionAboutAxis(camera.direction, EARTH_AXIS, angle),
    up: rotatePositionAboutAxis(camera.up, EARTH_AXIS, angle),
    right: rotatePositionAboutAxis(right, EARTH_AXIS, angle),
  };
}

/**
 * 世界点在相机系里的坐标 `(x=右, y=上, z=前)`：x = vecDot(p−pos, right)，y = vecDot(p−pos, up)，
 * z = vecDot(p−pos, direction)。同一目标在两帧里的相机系坐标相同 ⇔ 在画面里不动。
 */
export function cameraSpacePoint(camera: CameraFrameLike, worldPoint: RotationVec3): RotationVec3 {
  assertFiniteVec(worldPoint, 'worldPoint');
  const right = frameRight(camera);
  const rx = worldPoint.x - camera.position.x;
  const ry = worldPoint.y - camera.position.y;
  const rz = worldPoint.z - camera.position.z;
  const rel = { x: rx, y: ry, z: rz };
  return {
    x: vecDot(rel, right),
    y: vecDot(rel, camera.up),
    z: vecDot(rel, camera.direction),
  };
}

/** 世界方向向量在相机系里的坐标（只点乘三轴，不减位置）。 */
export function cameraSpaceDirection(camera: CameraFrameLike, worldDir: RotationVec3): RotationVec3 {
  assertFiniteVec(worldDir, 'worldDir');
  return {
    x: vecDot(worldDir, frameRight(camera)),
    y: vecDot(worldDir, camera.up),
    z: vecDot(worldDir, camera.direction),
  };
}

/** 世界点偏离画面中心（视线方向）的夹角（度，0–180）。 */
export function angularOffsetDeg(camera: CameraFrameLike, worldPoint: RotationVec3): number {
  const rel = cameraSpacePoint(camera, worldPoint);
  const len = vecMagnitude(rel);
  if (!(len > 0)) return 0;
  const cosA = Math.max(-1, Math.min(1, rel.z / len));
  return Math.acos(cosA) / (Math.PI / 180);
}

/** 地心纬度 / 经度（度；球面近似，供探针读数）。 */
export function geographicDeg(p: RotationVec3): { lonDeg: number; latDeg: number; radius: number } {
  assertFiniteVec(p, 'p');
  const r = vecMagnitude(p);
  return {
    lonDeg: Math.atan2(p.y, p.x) / (Math.PI / 180),
    latDeg: r > 0 ? Math.asin(Math.max(-1, Math.min(1, p.z / r))) / (Math.PI / 180) : 0,
    radius: r,
  };
}

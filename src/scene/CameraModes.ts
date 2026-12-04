import { Measure } from '../analysis/Measure';

export interface GeoCameraPose {
  lon: number;
  lat: number;
  height: number;
  /** 顺时针正北偏航角（度）。 */
  headingDeg: number;
  /** 俯仰角（度，0=水平，负=向下，正=向上）。 */
  pitchDeg: number;
  /** 滚转角（度）。 */
  rollDeg: number;
}

export interface FirstPersonInput {
  forward?: boolean;
  backward?: boolean;
  left?: boolean;
  right?: boolean;
  up?: boolean;
  down?: boolean;
  /** 鼠标/键盘偏航增量（度，向右为正）。 */
  yawDeltaDeg?: number;
  /** 鼠标/键盘俯仰增量（度，向上为正）。 */
  pitchDeltaDeg?: number;
}

export interface FirstPersonOptions {
  lon: number;
  lat: number;
  height?: number;
  headingDeg?: number;
  pitchDeg?: number;
  /** 贴地步行模式下离地眼高（米）。Default: 1.7 */
  eyeHeightM?: number;
  /** 步行/漫游速度（m/s）。Default: 10 */
  moveSpeedMs?: number;
  /** 是否开启贴地高度锁定。Default: true */
  clampToGround?: boolean;
}

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const MEAN_RADIUS_M = Measure.MEAN_RADIUS;

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function wrapDeg(deg: number): number {
  return ((deg % 360) + 360) % 360;
}

/**
 * 第一人称 / 步行漫游相机控制器（WASD + 鼠标转向 + 可选贴地高度锁定）。
 */
export class FirstPersonController {
  lon: number;
  lat: number;
  height: number;
  headingDeg: number;
  pitchDeg: number;
  eyeHeightM: number;
  moveSpeedMs: number;
  clampToGround: boolean;

  constructor(options: FirstPersonOptions) {
    this.lon = options.lon;
    this.lat = options.lat;
    this.eyeHeightM = Math.max(0.2, options.eyeHeightM ?? 1.7);
    this.height = options.height ?? this.eyeHeightM;
    this.headingDeg = wrapDeg(options.headingDeg ?? 0);
    this.pitchDeg = clamp(options.pitchDeg ?? 0, -85, 85);
    this.moveSpeedMs = Math.max(0.1, options.moveSpeedMs ?? 10);
    this.clampToGround = options.clampToGround ?? true;
  }

  step(
    dtSec: number,
    input: FirstPersonInput,
    sampleTerrainHeight?: (lonDeg: number, latDeg: number) => number,
  ): GeoCameraPose {
    if (!Number.isFinite(dtSec) || dtSec <= 0) {
      return this.getPose();
    }

    if (Number.isFinite(input.yawDeltaDeg)) {
      this.headingDeg = wrapDeg(this.headingDeg + input.yawDeltaDeg!);
    }
    if (Number.isFinite(input.pitchDeltaDeg)) {
      this.pitchDeg = clamp(this.pitchDeg + input.pitchDeltaDeg!, -85, 85);
    }

    const fwd = (input.forward ? 1 : 0) - (input.backward ? 1 : 0);
    const strafe = (input.right ? 1 : 0) - (input.left ? 1 : 0);
    const vert = (input.up ? 1 : 0) - (input.down ? 1 : 0);

    const hRad = this.headingDeg * DEG2RAD;
    const fwdE = Math.sin(hRad);
    const fwdN = Math.cos(hRad);
    const rightE = Math.cos(hRad);
    const rightN = -Math.sin(hRad);

    let dirE = fwd * fwdE + strafe * rightE;
    let dirN = fwd * fwdN + strafe * rightN;
    const horizLen = Math.hypot(dirE, dirN);
    if (horizLen > 1e-6) {
      dirE /= horizLen;
      dirN /= horizLen;
    }

    const dist = this.moveSpeedMs * dtSec;
    const mPerDegLat = MEAN_RADIUS_M * DEG2RAD;
    const mPerDegLon = mPerDegLat * Math.max(1e-6, Math.cos(this.lat * DEG2RAD));

    this.lon += (dirE * dist) / mPerDegLon;
    this.lat = clamp(this.lat + (dirN * dist) / mPerDegLat, -89.9, 89.9);

    if (this.clampToGround && sampleTerrainHeight) {
      const groundH = sampleTerrainHeight(this.lon, this.lat);
      this.height = (Number.isFinite(groundH) ? groundH : 0) + this.eyeHeightM;
    } else if (!this.clampToGround) {
      this.height = Math.max(0, this.height + vert * dist);
    }

    return this.getPose();
  }

  getPose(): GeoCameraPose {
    return {
      lon: this.lon,
      lat: this.lat,
      height: this.height,
      headingDeg: this.headingDeg,
      pitchDeg: this.pitchDeg,
      rollDeg: 0,
    };
  }
}

export interface FpvDroneInput {
  /** 油门 [0, 1]（默认 0.5 ≈ 悬停）。 */
  throttle?: number;
  /** 俯仰操纵 [-1, 1]（正=前倾加速前进）。 */
  pitchInput?: number;
  /** 滚转操纵 [-1, 1]（正=右倾侧飞）。 */
  rollInput?: number;
  /** 偏航操纵 [-1, 1]（正=右转）。 */
  yawInput?: number;
}

export interface FpvDroneOptions {
  lon: number;
  lat: number;
  height?: number;
  headingDeg?: number;
  gravity?: number;
  /** 最大推重比（默认 2.0，即 throttle=0.5 恰好悬停平衡重力）。 */
  maxThrustToWeight?: number;
  /** 线性空气阻力系数（1/s）。Default: 0.8 */
  drag?: number;
}

/**
 * 6DoF FPV 穿越机相机动力学控制器：
 * 模拟推力矢量、倾斜角加减速、偏航转向与空气阻力。
 */
export class FpvDroneController {
  lon: number;
  lat: number;
  height: number;
  headingDeg: number;
  pitchDeg = 0;
  rollDeg = 0;

  /** 局部 ENU 速度（m/s）。 */
  ve = 0;
  vn = 0;
  vu = 0;

  readonly gravity: number;
  readonly maxThrustToWeight: number;
  readonly drag: number;

  constructor(options: FpvDroneOptions) {
    this.lon = options.lon;
    this.lat = options.lat;
    this.height = Math.max(1, options.height ?? 60);
    this.headingDeg = wrapDeg(options.headingDeg ?? 0);
    this.gravity = options.gravity ?? 9.81;
    this.maxThrustToWeight = Math.max(1.1, options.maxThrustToWeight ?? 2.0);
    this.drag = Math.max(0.05, options.drag ?? 0.8);
  }

  step(dtSec: number, input: FpvDroneInput): GeoCameraPose {
    if (!Number.isFinite(dtSec) || dtSec <= 0) return this.getPose();
    const dt = Math.min(0.05, dtSec);

    const throttle = clamp(input.throttle ?? 0.5, 0, 1);
    const pitchCmd = clamp(input.pitchInput ?? 0, -1, 1);
    const rollCmd = clamp(input.rollInput ?? 0, -1, 1);
    const yawCmd = clamp(input.yawInput ?? 0, -1, 1);

    // 姿态平滑响应
    const targetPitch = -pitchCmd * 35; // 前倾俯仰为负
    const targetRoll = rollCmd * 35;
    const rate = Math.min(1, dt * 8);
    this.pitchDeg += (targetPitch - this.pitchDeg) * rate;
    this.rollDeg += (targetRoll - this.rollDeg) * rate;
    this.headingDeg = wrapDeg(this.headingDeg + yawCmd * 90 * dt);

    // 推力加速度（throttle * maxThrustToWeight * g）
    const thrustAcc = throttle * this.maxThrustToWeight * this.gravity;
    const hRad = this.headingDeg * DEG2RAD;
    const tiltFwdRad = (-this.pitchDeg) * DEG2RAD;
    const tiltRightRad = this.rollDeg * DEG2RAD;

    const fwdAcc = thrustAcc * Math.sin(tiltFwdRad);
    const rightAcc = thrustAcc * Math.sin(tiltRightRad);
    const upAcc = thrustAcc * Math.cos(tiltFwdRad) * Math.cos(tiltRightRad) - this.gravity;

    const ae = fwdAcc * Math.sin(hRad) + rightAcc * Math.cos(hRad) - this.drag * this.ve;
    const an = fwdAcc * Math.cos(hRad) - rightAcc * Math.sin(hRad) - this.drag * this.vn;
    const au = upAcc - this.drag * this.vu;

    this.ve += ae * dt;
    this.vn += an * dt;
    this.vu += au * dt;

    const mPerDegLat = MEAN_RADIUS_M * DEG2RAD;
    const mPerDegLon = mPerDegLat * Math.max(1e-6, Math.cos(this.lat * DEG2RAD));
    this.lon += (this.ve * dt) / mPerDegLon;
    this.lat = clamp(this.lat + (this.vn * dt) / mPerDegLat, -89.9, 89.9);
    this.height = Math.max(1, this.height + this.vu * dt);

    return this.getPose();
  }

  getPose(): GeoCameraPose {
    return {
      lon: this.lon,
      lat: this.lat,
      height: this.height,
      headingDeg: this.headingDeg,
      pitchDeg: this.pitchDeg,
      rollDeg: this.rollDeg,
    };
  }
}

/** 经典等轴测俯仰角：`-atan(1 / sqrt(2)) ≈ -35.26438968°`。 */
export const ISOMETRIC_PITCH_DEG = -Math.atan(Math.SQRT1_2) * RAD2DEG;

/**
 * 计算围绕目标点的标准等轴测视角相机位姿。
 */
export function computeIsometricPose(
  center: { lon: number; lat: number; height?: number },
  distanceMeters: number,
  azimuthDeg: number = 45,
): GeoCameraPose {
  if (!Number.isFinite(distanceMeters) || distanceMeters <= 0) {
    throw new Error(`computeIsometricPose: distanceMeters must be > 0, got ${distanceMeters}`);
  }
  const pitchRad = Math.abs(ISOMETRIC_PITCH_DEG) * DEG2RAD;
  const horizDist = distanceMeters * Math.cos(pitchRad);
  const vertDist = distanceMeters * Math.sin(pitchRad);

  // 相机位于目标反方向 (azimuth + 180) 处看向目标
  const headingDeg = wrapDeg(azimuthDeg);
  const backRad = wrapDeg(azimuthDeg + 180) * DEG2RAD;
  const dEast = horizDist * Math.sin(backRad);
  const dNorth = horizDist * Math.cos(backRad);

  const mPerDegLat = MEAN_RADIUS_M * DEG2RAD;
  const mPerDegLon = mPerDegLat * Math.max(1e-6, Math.cos(center.lat * DEG2RAD));

  return {
    lon: center.lon + dEast / mPerDegLon,
    lat: clamp(center.lat + dNorth / mPerDegLat, -89.9, 89.9),
    height: (center.height ?? 0) + vertDist,
    headingDeg,
    pitchDeg: ISOMETRIC_PITCH_DEG,
    rollDeg: 0,
  };
}

/**
 * 计算双击目标点时的平滑推进悬停目标位姿。
 */
export function computeDoubleClickFlyTarget(
  hit: { lon: number; lat: number; height?: number },
  currentHeightM: number,
  zoomFactor: number = 0.45,
): GeoCameraPose {
  const safeCur = Number.isFinite(currentHeightM) ? Math.max(50, currentHeightM) : 1000;
  const factor = clamp(Number.isFinite(zoomFactor) ? zoomFactor : 0.45, 0.1, 0.9);
  const targetHeight = Math.max((hit.height ?? 0) + 40, safeCur * factor);
  return {
    lon: hit.lon,
    lat: hit.lat,
    height: targetHeight,
    headingDeg: 0,
    pitchDeg: -55,
    rollDeg: 0,
  };
}

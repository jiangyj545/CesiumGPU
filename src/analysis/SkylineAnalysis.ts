import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';

/**
 * SkylineAnalysis —— 天际线剖面（Skyline / Horizon Profile）与控高对比，纯计算。
 *
 * 大白话：站在观察点环顾一圈，每个方向上「地平线在天空里有多高」就是天际线；
 * 规划里拿「建设前 / 建设后」两条天际线比一比，就知道新楼在多大比例的方位上冒出了原天际线。
 * 专业说法：对每个方位角沿地面射线做 DDA 采样，取所有采样点仰角的最大值（下限 0°）作为该
 * 方位的天际线仰角；`compareSkyline` 统计 b 的仰角超出 a 超过容差的方位角占比。
 *
 * - `observer.heightM` 是**绝对高程**（米，椭球高）。
 * - `heightAt(lon, lat)` 由调用方提供；`null` = 无数据（跳过该采样）。
 * - 地球曲率 / 折光修正缺省关闭（`curvatureCorrection`）；开启后地形点相对观察点水平线
 *   抬高 d²/2R（5 km 处约 2 m）。
 */

/** 观察点（经纬度 + 绝对高程，米）。 */
export interface SkylineObserver {
  lon: number;
  lat: number;
  heightM: number;
}

/** 一条天际线剖面：等步长方位角 + 对应最大仰角。 */
export interface SkylineProfile {
  /** 方位角（度，正北 0°、顺时针，等步长升序）。 */
  azimuths: Float32Array;
  /** 各方位角的天际线仰角（度，≥ 0）。 */
  elevationsDeg: Float32Array;
  /** 方位角步长（度）。 */
  stepDeg: number;
}

/** {@link computeSkyline} 的结果。 */
export interface SkylineResult extends SkylineProfile {
  observer: SkylineObserver;
  rayLengthM: number;
  /** 每条射线的采样数。 */
  samplesPerRay: number;
  /** 射线水平步长（米）。 */
  rayStepM: number;
  /** 是否做了曲率修正。 */
  curvatureCorrection: boolean;
}

/** {@link computeSkyline} 的入参。 */
export interface SkylineOptions {
  observer: SkylineObserver;
  /** 起始方位角（度）。缺省 0。 */
  azimuthStart?: number;
  /** 结束方位角（度，> azimuthStart）。缺省 360（整圆，末点 360° 与 0° 重合不重复输出）。 */
  azimuthEnd?: number;
  /** 方位角步长（度，> 0）。缺省 0.5。 */
  azimuthStep?: number;
  /** 射线长度（米，> 0）。 */
  rayLengthM: number;
  /** 地形 / 障碍高程采样器 `(lonDeg, latDeg) => 米 | null`。 */
  heightAt: (lonDeg: number, latDeg: number) => number | null;
  /**
   * 每条射线采样数。缺省 `clamp(ceil(rayLengthM / 10), 16, 512)`（约 10 m 一步）。
   * 采样过稀会漏掉尖峰，密则慢。
   */
  samples?: number;
  /** 地球曲率修正。缺省 false。 */
  curvatureCorrection?: boolean;
}

/** {@link compareSkyline} 的结果。 */
export interface SkylineComparison {
  /** 超出容差的方位角占比 = exceedCount / total。 */
  exceedRatio: number;
  exceedCount: number;
  total: number;
  /** 最大超出量（度；无超出为 0）。 */
  maxExcessDeg: number;
  /** 判定容差（度）。 */
  epsDeg: number;
  /** 超出的那些方位角（升序）。 */
  exceededAzimuths: Float32Array;
}

/** {@link buildSkylineOverlay} 的样式。 */
export interface SkylineOverlayStyle {
  /** 天际线点离观察点的距离（米）。缺省 `skyline.rayLengthM`。 */
  distanceM?: number;
  /** 是否首尾闭合（整圆剖面缺省 true，否则 false）。 */
  closeRing?: boolean;
}

/** 天际线叠加点集：归一化 ECEF 点列（可直接作 `polyline.positions`）+ 经纬度。 */
export interface SkylineOverlay {
  positions: Cartesian3[];
  lonLats: [number, number][];
  distanceM: number;
}

const MEAN_RADIUS_M = 6371008.8;
const EARTH_A = 6378137.0;
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const DEFAULT_STEP_DEG = 0.5;

function requireFinite(value: number, what: string): number {
  if (!Number.isFinite(value)) {
    throw new Error(`SkylineAnalysis: ${what} 必须是有限数，收到 ${value}`);
  }
  return value;
}

function validateObserver(observer: SkylineObserver | undefined, what: string): SkylineObserver {
  if (!observer) {
    throw new Error(`SkylineAnalysis: ${what} 不能为空`);
  }
  return {
    lon: requireFinite(observer.lon, `${what}.lon`),
    lat: requireFinite(observer.lat, `${what}.lat`),
    heightM: requireFinite(observer.heightM, `${what}.heightM`),
  };
}

/** 在 `profile` 的方位角上取仰角（度）；超出范围时取端点值（不外推）。 */
function elevationAt(profile: SkylineProfile, azimuthDeg: number): number {
  const az = profile.azimuths;
  const n = az.length;
  if (n === 0) return 0;
  if (n === 1 || profile.stepDeg <= 0) return profile.elevationsDeg[0];
  const t = (azimuthDeg - az[0]) / profile.stepDeg;
  if (!Number.isFinite(t)) return 0;
  if (t <= 0) return profile.elevationsDeg[0];
  if (t >= n - 1) return profile.elevationsDeg[n - 1];
  const i = Math.floor(t);
  const f = t - i;
  const e = profile.elevationsDeg;
  return e[i] + (e[i + 1] - e[i]) * f;
}

/**
 * 计算天际线剖面：每个方位角沿射线采样，取最大仰角（下限 0°）。
 * 方位角序列 `azimuthStart + i·step`（i < count）；范围 ≥ 360° 时 count = round(range/step)，
 * 否则 count = round(range/step) + 1（含终点）。
 */
export function computeSkyline(opts: SkylineOptions): SkylineResult {
  const observer = validateObserver(opts?.observer, 'observer');
  if (typeof opts.heightAt !== 'function') {
    throw new Error('SkylineAnalysis.computeSkyline: heightAt 回调是必填项');
  }
  const az0 = requireFinite(opts.azimuthStart ?? 0, 'azimuthStart');
  const az1 = requireFinite(opts.azimuthEnd ?? 360, 'azimuthEnd');
  const step = requireFinite(opts.azimuthStep ?? DEFAULT_STEP_DEG, 'azimuthStep');
  const rayLengthM = requireFinite(opts.rayLengthM, 'rayLengthM');
  if (!(step > 0)) {
    throw new Error(`SkylineAnalysis.computeSkyline: azimuthStep 必须 > 0，收到 ${step}`);
  }
  if (!(az1 > az0)) {
    throw new Error(`SkylineAnalysis.computeSkyline: azimuthEnd 必须大于 azimuthStart，收到 [${az0}, ${az1}]`);
  }
  if (!(rayLengthM > 0)) {
    throw new Error(`SkylineAnalysis.computeSkyline: rayLengthM 必须 > 0，收到 ${rayLengthM}`);
  }
  const range = az1 - az0;
  const fullCircle = range >= 360;
  const count = Math.max(2, Math.round(range / step) + (fullCircle ? 0 : 1));
  const samples = opts.samples === undefined
    ? Math.max(16, Math.min(512, Math.ceil(rayLengthM / 10)))
    : Math.floor(opts.samples);
  if (!(samples >= 2)) {
    throw new Error(`SkylineAnalysis.computeSkyline: samples 必须 >= 2，收到 ${opts.samples}`);
  }
  const curvature = opts.curvatureCorrection ?? false;

  const azimuths = new Float32Array(count);
  const elevationsDeg = new Float32Array(count);
  const mPerDegLat = MEAN_RADIUS_M * DEG2RAD;
  const mPerDegLon = mPerDegLat * Math.max(1e-9, Math.cos(observer.lat * DEG2RAD));
  const rayStepM = rayLengthM / samples;

  for (let i = 0; i < count; i++) {
    const azDeg = az0 + i * step;
    const az = azDeg * DEG2RAD;
    const dirE = Math.sin(az);
    const dirN = Math.cos(az);
    let maxEl = 0;
    for (let k = 1; k <= samples; k++) {
      const d = rayStepM * k;
      const lon = observer.lon + (d * dirE) / mPerDegLon;
      const lat = observer.lat + (d * dirN) / mPerDegLat;
      const h = opts.heightAt(lon, lat);
      if (h === null || h === undefined || !Number.isFinite(h)) continue;
      const lift = curvature ? (d * d) / (2 * MEAN_RADIUS_M) : 0;
      const el = Math.atan2(h - observer.heightM + lift, d);
      if (el > maxEl) maxEl = el;
    }
    azimuths[i] = azDeg;
    elevationsDeg[i] = maxEl * RAD2DEG;
  }

  return {
    azimuths,
    elevationsDeg,
    stepDeg: step,
    observer,
    rayLengthM,
    samplesPerRay: samples,
    rayStepM,
    curvatureCorrection: curvature,
  };
}

/**
 * 控高对比：统计 `b` 的仰角超出 `a` 超过 `epsDeg` 的方位角占比。
 * a = 现状天际线、b = 建设后（或拟建）天际线 → 超出比例即「新建筑露出原天际线的方位占比」。
 * 两条剖面的方位角网格不同时，把 b 线性内插到 a 的方位角上再比。
 */
export function compareSkyline(a: SkylineProfile, b: SkylineProfile, epsDeg = 0.05): SkylineComparison {
  if (!a || !b || a.azimuths.length === 0) {
    throw new Error('SkylineAnalysis.compareSkyline: 两条剖面都不能为空');
  }
  if (!Number.isFinite(epsDeg) || epsDeg < 0) {
    throw new Error(`SkylineAnalysis.compareSkyline: epsDeg 必须 >= 0，收到 ${epsDeg}`);
  }
  const sameGrid = a.azimuths.length === b.azimuths.length && Math.abs(a.stepDeg - b.stepDeg) < 1e-9
    && Math.abs(a.azimuths[0] - b.azimuths[0]) < 1e-9;
  const total = a.azimuths.length;
  let exceedCount = 0;
  let maxExcess = 0;
  const exceeded: number[] = [];
  for (let i = 0; i < total; i++) {
    const eb = sameGrid ? b.elevationsDeg[i] : elevationAt(b, a.azimuths[i]);
    const excess = eb - a.elevationsDeg[i];
    if (excess > epsDeg) {
      exceedCount++;
      exceeded.push(a.azimuths[i]);
      if (excess > maxExcess) maxExcess = excess;
    }
  }
  return {
    exceedRatio: total > 0 ? exceedCount / total : 0,
    exceedCount,
    total,
    maxExcessDeg: maxExcess,
    epsDeg,
    exceededAzimuths: Float32Array.from(exceeded),
  };
}

/** 常量剖面：与 `template` 同方位角网格、仰角恒为 `elevationDeg`（用作控高限制线）。 */
export function makeFlatSkyline(template: SkylineProfile, elevationDeg: number): SkylineProfile {
  requireFinite(elevationDeg, 'elevationDeg');
  return {
    azimuths: template.azimuths.slice(),
    elevationsDeg: new Float32Array(template.azimuths.length).fill(elevationDeg),
    stepDeg: template.stepDeg,
  };
}

/**
 * 天际线叠加点集：每个方位角一个点，位于观察点沿 (方位角, 仰角) 方向 `distanceM` 处
 * （归一化 ECEF，可直接作 `polyline.positions`）。
 */
export function buildSkylineOverlay(
  observerInput: SkylineObserver,
  skyline: SkylineProfile & Partial<Pick<SkylineResult, 'rayLengthM'>>,
  style?: SkylineOverlayStyle,
): SkylineOverlay {
  const observer = validateObserver(observerInput, 'observer');
  if (!skyline || skyline.azimuths.length === 0) {
    throw new Error('SkylineAnalysis.buildSkylineOverlay: skyline 不能为空');
  }
  if (skyline.elevationsDeg.length !== skyline.azimuths.length) {
    throw new Error('SkylineAnalysis.buildSkylineOverlay: azimuths 与 elevationsDeg 长度不一致');
  }
  const distanceM = style?.distanceM ?? skyline.rayLengthM ?? 1000;
  if (!(distanceM > 0)) {
    throw new Error(`SkylineAnalysis.buildSkylineOverlay: distanceM 必须 > 0，收到 ${distanceM}`);
  }
  // 观察点 ENU 基向量 + 观察点 ECEF（米制）
  const lon = observer.lon * DEG2RAD;
  const lat = observer.lat * DEG2RAD;
  const east: [number, number, number] = [-Math.sin(lon), Math.cos(lon), 0];
  const north: [number, number, number] = [-Math.sin(lat) * Math.cos(lon), -Math.sin(lat) * Math.sin(lon), Math.cos(lat)];
  const up: [number, number, number] = [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)];
  const o: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight(observer.lon, observer.lat, observer.heightM, o);

  const count = skyline.azimuths.length;
  const positions: Cartesian3[] = [];
  const lonLats: [number, number][] = [];
  for (let i = 0; i < count; i++) {
    const az = skyline.azimuths[i] * DEG2RAD;
    const el = skyline.elevationsDeg[i] * DEG2RAD;
    const cosEl = Math.cos(el);
    const de = Math.sin(az) * cosEl;
    const dn = Math.cos(az) * cosEl;
    const du = Math.sin(el);
    const x = o[0] + (distanceM / EARTH_A) * (de * east[0] + dn * north[0] + du * up[0]);
    const y = o[1] + (distanceM / EARTH_A) * (de * east[1] + dn * north[1] + du * up[1]);
    const z = o[2] + (distanceM / EARTH_A) * (de * east[2] + dn * north[2] + du * up[2]);
    positions.push(new Cartesian3(x, y, z));
    // 该点的经纬度（度）：米制 ECEF 走引擎的真 WGS84 逆解
    const geo = Cartographic.fromCartesian(new Cartesian3(x * EARTH_A, y * EARTH_A, z * EARTH_A));
    lonLats.push([geo.longitude * RAD2DEG, geo.latitude * RAD2DEG]);
  }
  const range = skyline.azimuths[count - 1] - skyline.azimuths[0] + skyline.stepDeg;
  const closeRing = style?.closeRing ?? range >= 360;
  if (closeRing) {
    positions.push(positions[0]);
    lonLats.push([lonLats[0][0], lonLats[0][1]]);
  }
  return { positions, lonLats, distanceM };
}

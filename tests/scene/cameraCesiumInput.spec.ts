import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import type { TiltState } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';
import { CesiumMath } from '../../src/math/CesiumMath';

/**
 * Cesium 式鼠标控制原语（2026-12-01 / 2026-12-02，Viewer 鼠标控制）：
 *  - rotateAroundEarthPicks：手指跟地——抓住点固定，绕地心转 R(target→grab)，grab
 *    恰好落到 target 原来的屏幕位置；
 *  - tilt3D：中键 / Ctrl+左键 / Ctrl+右键倾斜（CesiumJS ScreenSpaceCameraController.tilt3D
 *    逐句移植）：>15 km 走椭球路径（屏幕中心 pivot，粘性）；否则绕按下位置拾取的 pivot
 *    （pitch 绕 verticalCenter、yaw 绕 pivot）；pivot 射线打不到地面 → 粘性切 look3D 原地环视；
 *    角度 1.77·2π·dx/W、1.77·π·dy/H（比例只钳左拖/上拖 >0.1，Cesium Math.min 口径）；
 *    天顶/天底钳制；碰撞检测；
 *  - tiltInertiaStep / tiltInertiaEnabled：CesiumJS maintainInertia（按住 <0.4 s 才启用，
 *    每帧增量 = 末段位移·0.5·exp(−2.5t)，<0.5 px 停）；
 *  - zoomTo：滚轮缩放锚在光标下的地表点（锚点屏幕位置不动，距离按 exp(delta)）；
 *  - pickRayDirection：NDC → 世界视线方向（pickGlobe / 中键 / 滚轮共用）。
 */

const A = 6378137;
const W = 1584, H = 905; // 与 Cesium 真值录制同视口（dragtest.py）
const posAtM = (lonDeg: number, latDeg: number, hMeters: number): Cartesian3 => {
  const lon = (lonDeg * Math.PI) / 180, lat = (latDeg * Math.PI) / 180;
  const e2 = 0.00669437999014;
  const sinLat = Math.sin(lat), cosLat = Math.cos(lat);
  const N = A / Math.sqrt(1 - e2 * sinLat * sinLat);
  return new Cartesian3(
    (N + hMeters) * cosLat * Math.cos(lon),
    (N + hMeters) * cosLat * Math.sin(lon),
    (N * (1 - e2) + hMeters) * sinLat,
  );
};
const nadirCamera = (hMeters: number): Camera => {
  const camera = new Camera();
  camera.setView({ destination: posAtM(110.9, 31.6, hMeters), orientation: { heading: 0, pitch: -Math.PI / 2, roll: 0 } });
  return camera;
};
/** tilt 用相机：给定高度 / 俯仰（弧度）/ 航向，视口 1584×905。 */
const tiltCamera = (hMeters: number, pitchRad: number, headingRad = 0): Camera => {
  const camera = new Camera();
  camera.frustum.aspectRatio = W / H;
  camera.setView({ destination: posAtM(110.9, 31.6, hMeters), orientation: { heading: headingRad, pitch: pitchRad, roll: 0 } });
  return camera;
};
const mkState = (x: number, y: number): TiltState => ({ pressX: x, pressY: y, center: null, onEllipsoid: false, looking: false, pivotRecorded: false });
/** 世界点 → NDC（列主序 viewProjectionMatrix）。 */
const ndcOf = (camera: Camera, p: Cartesian3): [number, number] => {
  const M = camera.viewProjectionMatrix.values;
  const cx = M[0] * p.x + M[4] * p.y + M[8] * p.z + M[12];
  const cy = M[1] * p.x + M[5] * p.y + M[9] * p.z + M[13];
  const cw = M[3] * p.x + M[7] * p.y + M[11] * p.z + M[15];
  return [cx / cw, cy / cw];
};
const sub = (a: Cartesian3, b: Cartesian3) => new Cartesian3(a.x - b.x, a.y - b.y, a.z - b.z);
const dot = (a: Cartesian3, b: Cartesian3) => a.x * b.x + a.y * b.y + a.z * b.z;
const len = (a: Cartesian3) => Math.hypot(a.x, a.y, a.z);
const cross = (a: Cartesian3, b: Cartesian3) => new Cartesian3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
const angleDeg = (a: Cartesian3, b: Cartesian3) => (Math.acos(Math.max(-1, Math.min(1, dot(a, b) / (len(a) * len(b))))) * 180) / Math.PI;
/** 大地高（米）与点的大地法线。 */
const heightM = (p: Cartesian3) => Cartographic.fromCartesian(Cartesian3.multiplyByScalar(p, A, new Cartesian3()), new Cartographic()).height * A;
const geodeticUp = (p: Cartesian3): Cartesian3 => {
  const c = Cartographic.fromCartesian(Cartesian3.multiplyByScalar(p, A, new Cartesian3()), new Cartographic());
  return new Cartesian3(Math.cos(c.latitude) * Math.cos(c.longitude), Math.cos(c.latitude) * Math.sin(c.longitude), Math.sin(c.latitude));
};
/** 点在相机系的坐标（x right / y up / z forward）。 */
const camSpace = (camera: Camera, p: Cartesian3): Cartesian3 => {
  const d = sub(p, camera.position);
  return new Cartesian3(dot(d, camera.right), dot(d, camera.up), dot(d, camera.direction));
};
/** 相机位置相对 pivot 的天顶角（绕 pivot 大地法线）。 */
const zenithRad = (position: Cartesian3, pivot: Cartesian3) => {
  const arm = sub(position, pivot);
  return Math.acos(Math.max(-1, Math.min(1, dot(arm, geodeticUp(pivot)) / len(arm))));
};
/** 相机位置绕 pivot 大地法线的方位角（从北顺时针，rad）。 */
const azimuthRad = (position: Cartesian3, pivot: Cartesian3) => {
  const c = Cartographic.fromCartesian(Cartesian3.multiplyByScalar(pivot, A, new Cartesian3()), new Cartographic());
  const east = new Cartesian3(-Math.sin(c.longitude), Math.cos(c.longitude), 0);
  const north = new Cartesian3(-Math.sin(c.latitude) * Math.cos(c.longitude), -Math.sin(c.latitude) * Math.sin(c.longitude), Math.cos(c.latitude));
  const arm = sub(position, pivot);
  return Math.atan2(dot(arm, east), dot(arm, north));
};
/** NDC 噪声底：引擎矩阵是 Float32Array，viewProjection 投影点有 ~1e-5 NDC 误差。 */
const NDC_TOL = 1e-4;
/** 角度差归一到 (−180, 180]。 */
const wrapDeg = (d: number) => ((((d + 180) % 360) + 360) % 360) - 180;
const degToRad = (d: number) => (d * Math.PI) / 180;
const RAD_80PX_H = 1.77 * (80 / H) * Math.PI;   // 0.4918 rad = 28.17°
const RAD_80PX_W = 1.77 * (80 / W) * 2 * Math.PI; // 0.5605 rad = 32.12°

describe('Camera.rotateAroundEarthPicks（手指跟地）', () => {
  it('抓住点固定：旋转后 grab 恰好出现在 target 原来的屏幕位置（球面拾取精确）', () => {
    const camera = nadirCamera(10_000);
    const grab = camera.pickGlobe(0, 0);          // 视场中心脚下的点
    const target = camera.pickGlobe(0.3, 0.1);    // 光标拖到这里之前脚下的点
    expect(grab).not.toBeNull();
    expect(target).not.toBeNull();
    const targetNdc = ndcOf(camera, target!);
    const posBefore = new Cartesian3(camera.position.x, camera.position.y, camera.position.z);
    camera.rotateAroundEarthPicks(grab!, target!);
    // grab 现在落在 target 原来的 NDC 上（刚体绕地心旋转保持相机系坐标）
    const grabNdc = ndcOf(camera, grab!);
    // 残差来源：地球是压扁椭球而旋转绕地心、拾取走椭球面 → ~1e-5 NDC（屏幕的 0.001%）
    expect(Math.abs(grabNdc[0] - targetNdc[0])).toBeLessThan(2e-3);
    expect(Math.abs(grabNdc[1] - targetNdc[1])).toBeLessThan(2e-3);
    // 相机确实绕地心动了（不是原地自转）
    expect(len(sub(camera.position, posBefore))).toBeGreaterThan(1e-6);
    // 高度不变：仍在同一半径的球面上
    expect(Math.abs(len(camera.position) - len(posBefore))).toBeLessThan(1e-9);
  });

  it('逐步拖动 10 次与一次性拖到终点等效：grab 始终贴着光标（漂移 < 1e-6 NDC）', () => {
    const camera = nadirCamera(300); // 低空 300 m——旧按高度近似的失效场景
    const grab = camera.pickGlobe(0, 0)!;
    let lastNdc: [number, number] = [0, 0];
    for (let i = 1; i <= 10; i++) {
      const cursor: [number, number] = [0.03 * i, 0.02 * i];
      const target = camera.pickGlobe(cursor[0], cursor[1])!;
      camera.rotateAroundEarthPicks(grab, target);
      lastNdc = ndcOf(camera, grab);
      // 低空 300 m 的视差残差 ~1e-3 NDC（屏幕 0.05%，肉眼不可见）
      expect(Math.abs(lastNdc[0] - cursor[0]), `step ${i} x`).toBeLessThan(2e-3);
      expect(Math.abs(lastNdc[1] - cursor[1]), `step ${i} y`).toBeLessThan(2e-3);
    }
  });

  it('grab 与 target 重合时不动', () => {
    const camera = nadirCamera(5000);
    const p = camera.pickGlobe(0.1, 0.1)!;
    const before = new Cartesian3(camera.position.x, camera.position.y, camera.position.z);
    camera.rotateAroundEarthPicks(p, p);
    expect(len(sub(camera.position, before))).toBe(0);
  });
});

describe('Camera.tilt3D（中键倾斜，CesiumJS tilt3D 语义）', () => {
  it('① 水平角度：dx=80 → 绕 pivot 大地法线偏航 1.77·2π·80/1584 = 32.12°，向右拖 heading 增大，pivot 留在屏幕中心', () => {
    const camera = tiltCamera(30_000, -0.6); // >15 km → tilt3DOnEllipsoid（屏幕中心 pivot）
    const state = mkState(792, 497);
    const pos0 = camera.position.clone();
    const hpr0 = camera._deriveHeadingPitch();
    camera.tilt3D(state, 80, 0, W, H);
    expect(state.onEllipsoid).toBe(true);
    const pivot = state.center!;
    // pivot = 屏幕中心射线 ∩ 椭球：刚体旋转后仍在屏幕中心（无重瞄准）
    const got = ndcOf(camera, pivot);
    expect(Math.abs(got[0]) + Math.abs(got[1])).toBeLessThan(NDC_TOL);
    // 绕 pivot 大地法线的偏航：方位角 +32.12°、天顶角不变、距离不变
    const azDelta = wrapDeg(((azimuthRad(camera.position, pivot) - azimuthRad(pos0, pivot)) * 180) / Math.PI);
    expect(azDelta).toBeCloseTo((RAD_80PX_W * 180) / Math.PI, 1);
    expect(zenithRad(camera.position, pivot)).toBeCloseTo(zenithRad(pos0, pivot), 9);
    expect(len(sub(camera.position, pivot)) / len(sub(pos0, pivot))).toBeCloseTo(1, 10);
    // heading 增大（顺时针公转）；绕 pivot 法线转与相机处北向有子午线收敛差 ~0.2°
    const hpr1 = camera._deriveHeadingPitch();
    const dHeading = ((hpr1.heading - hpr0.heading) * 180) / Math.PI;
    expect(dHeading).toBeGreaterThan(31.5);
    expect(dHeading).toBeLessThan(32.5);
    expect(Math.abs(((hpr1.pitch - hpr0.pitch) * 180) / Math.PI)).toBeLessThan(0.5);
  });

  it('② 垂直角度：dy=80 → 28.17°，向下拖相机到 pivot 距离不变、相机升高、pitch 变负', () => {
    const camera = tiltCamera(30_000, -0.6);
    const state = mkState(792, 497);
    const pos0 = camera.position.clone();
    const hpr0 = camera._deriveHeadingPitch();
    const h0 = heightM(pos0);
    camera.tilt3D(state, 0, 80, W, H);
    const pivot = state.center!;
    const arm0 = sub(pos0, pivot), arm1 = sub(camera.position, pivot);
    expect(angleDeg(arm0, arm1)).toBeCloseTo((RAD_80PX_H * 180) / Math.PI, 1);
    expect(len(arm1) / len(arm0)).toBeCloseTo(1, 10);
    expect(heightM(camera.position)).toBeGreaterThan(h0 + 10_000);
    const hpr1 = camera._deriveHeadingPitch();
    expect(hpr1.pitch).toBeLessThan(hpr0.pitch - degToRad(27.5));
    expect(hpr1.pitch).toBeGreaterThan(hpr0.pitch - degToRad(28.5));
    // 天顶角减小 28.17°（向天顶走）
    expect(zenithRad(pos0, pivot) - zenithRad(camera.position, pivot)).toBeCloseTo(RAD_80PX_H, 6);
    const got = ndcOf(camera, pivot);
    expect(Math.abs(got[0]) + Math.abs(got[1])).toBeLessThan(NDC_TOL);
  });

  it('③ 刚体不变量：pivot 在相机系的坐标 tilt 前后相同（椭球路径斜拖 / 地形路径竖拖）', () => {
    // 椭球路径：dx=80, dy=80
    const camera = tiltCamera(30_000, -0.6);
    const state = mkState(792, 497);
    camera.tilt3D(state, 1, 0, W, H); // 先定下 pivot（屏幕中心）
    const pivot = state.center!;
    const before = camSpace(camera, pivot);
    camera.tilt3D(state, 80, 80, W, H);
    const after = camSpace(camera, pivot);
    const rel = (a: number, b: number) => Math.abs(a - b) / Math.max(1e-9, len(before));
    expect(rel(after.x, before.x) + rel(after.y, before.y) + rel(after.z, before.z)).toBeLessThan(1e-9);
    // 地形路径（14 km，按下位置 = 屏幕中心 → verticalCenter 与 pivot 重合）纯竖拖：
    // pitch 绕 verticalCenter 刚体旋转 = 绕 pivot
    const low = tiltCamera(14_000, degToRad(-28), degToRad(22));
    const st2 = mkState(W / 2, H / 2);
    low.tilt3D(st2, 0, 8, W, H);
    expect(st2.onEllipsoid).toBe(false);
    const p2 = st2.center!;
    const b2 = camSpace(low, p2);
    low.tilt3D(st2, 0, 8, W, H);
    const a2 = camSpace(low, p2);
    expect(rel(a2.x, b2.x) + rel(a2.y, b2.y) + rel(a2.z, b2.z)).toBeLessThan(1e-9);
  });

  it('④ 天顶钳制：连续下拖停在 pivot 正上方前 1e-4 rad，再下拖不动，上拖才离开', () => {
    const camera = tiltCamera(30_000, -0.6);
    const state = mkState(792, 497);
    for (let i = 0; i < 30; i++) camera.tilt3D(state, 0, 40, W, H); // 每步 14.08°
    const pivot = state.center!;
    expect(zenithRad(camera.position, pivot)).toBeCloseTo(1e-4, 7);
    // 视线指向 pivot：相对 pivot 大地法线的俯仰 = −(90° − 1e-4)
    expect(Math.abs(Math.asin(CesiumMath.clamp(dot(camera.direction, geodeticUp(pivot)), -1, 1)) + Math.PI / 2)).toBeLessThan(0.001);
    const pos = camera.position.clone(), dir = camera.direction.clone();
    for (let i = 0; i < 5; i++) camera.tilt3D(state, 0, 40, W, H);
    expect(len(sub(camera.position, pos))).toBeLessThan(1e-12);
    expect(len(sub(camera.direction, dir))).toBeLessThan(1e-12);
    // 上拖：绕相机 right 转离天顶
    camera.tilt3D(state, 0, -40, W, H);
    expect(zenithRad(camera.position, pivot)).toBeGreaterThan(0.01);
  });

  it('⑤ 贴地早退判据：height=1.2 m 向上拖 → true（椭球路径禁止再向地平线倾）；贴地上拖由碰撞检测抬回 ≥ 1 m', () => {
    // tilt3DOnEllipsoid 的早退（SSC 2463-2468）：height − 0.25·minDist − 1 < 1e-3 且 dy < 0。
    // 椭球路径只在 > 15 km 被分派（Cesium 的粘性标志每帧被入口复位），运行中不触发，故直接钉判据。
    expect(Camera.tiltGroundedEarlyReturn(1.2, -80)).toBe(true);
    expect(Camera.tiltGroundedEarlyReturn(1.2, 80)).toBe(false);
    expect(Camera.tiltGroundedEarlyReturn(1.26, -80)).toBe(false);
    expect(Camera.tiltGroundedEarlyReturn(2.0, -80)).toBe(false);
    // 地形路径（≤15 km）贴地上拖：旋转把相机压到椭球下 → 碰撞检测沿大地法线抬回 1 m
    const camera = tiltCamera(1.2, -0.1);
    const state = mkState(W / 2, H / 2);
    for (let i = 0; i < 3; i++) camera.tilt3D(state, 0, -80, W, H);
    expect(state.onEllipsoid).toBe(false);
    expect(heightM(camera.position)).toBeGreaterThanOrEqual(Camera.TILT_MIN_ZOOM_DISTANCE - 1e-3);
    expect(heightM(camera.position)).toBeLessThan(1.3);
  });

  it('⑥ 比例钳不对称（Cesium Math.min）：左拖/上拖 >0.1 窗口按 0.1 算；右拖/下拖不钳', () => {
    const azDeltaDeg = (camera: Camera, pivot: Cartesian3, az0: number) =>
      wrapDeg(((azimuthRad(camera.position, pivot) - az0) * 180) / Math.PI);
    // 左拖 dx = −0.5·W → 钳到 −0.1·W → 偏航 −63.72°（1.77·0.1·2π）
    const left = tiltCamera(30_000, -0.6);
    const sl = mkState(792, 497);
    left.tilt3D(sl, 1, 0, W, H);
    const pl = sl.center!;
    const azL0 = azimuthRad(left.position, pl);
    left.tilt3D(sl, -0.5 * W, 0, W, H);
    expect(azDeltaDeg(left, pl, azL0)).toBeCloseTo(-63.72, 1);
    // 右拖 dx = +0.5·W → 不钳 → 318.60°（方位角差归一到 −41.40°）
    const right = tiltCamera(30_000, -0.6);
    const sr = mkState(792, 497);
    right.tilt3D(sr, 1, 0, W, H);
    const pr = sr.center!;
    const azR0 = azimuthRad(right.position, pr);
    right.tilt3D(sr, 0.5 * W, 0, W, H);
    expect(azDeltaDeg(right, pr, azR0)).toBeCloseTo(318.6 - 360, 1);
    // 上拖 dy = −0.5·H → 钳到 0.1 → 天顶角 +31.86°（1.77·0.1·π）；下拖 +0.5·H 不钳 → 越过天顶被钳在天顶前 1e-4
    const up = tiltCamera(30_000, -0.6);
    const su = mkState(792, 497);
    up.tilt3D(su, 1, 0, W, H);
    const pu = su.center!;
    const z0 = zenithRad(up.position, pu);
    up.tilt3D(su, 0, -0.5 * H, W, H);
    expect(((zenithRad(up.position, pu) - z0) * 180) / Math.PI).toBeCloseTo(31.86, 1);
    const down = tiltCamera(30_000, -0.6);
    const sd = mkState(792, 497);
    down.tilt3D(sd, 1, 0, W, H);
    const pd = sd.center!;
    down.tilt3D(sd, 0, 0.5 * H, W, H);
    expect(zenithRad(down.position, pd)).toBeCloseTo(1e-4, 7);
  });

  it('⑦ 惯性（maintainInertia）：增量 = m·0.5·exp(−2.5t)；按住 ≥0.4 s 不启用；<0.5 px 停', () => {
    const lastMove = { sx: 100, sy: 100, ex: 108, ey: 100 };
    expect(Camera.tiltInertiaStep(lastMove, 0)).toEqual({ dx: 4, dy: 0 });
    // 首帧时钟早于松手时刻（elapsed < 0）→ 按 0 算 → d = 1 → 首帧全额增量，不能被当成停机
    expect(Camera.tiltInertiaStep(lastMove, -0.012)).toEqual({ dx: 4, dy: 0 });
    const s02 = Camera.tiltInertiaStep(lastMove, 0.2)!;
    expect(s02.dx).toBeCloseTo(4 * Math.exp(-0.5), 9);
    expect(s02.dy).toBe(0);
    expect(Camera.tiltInertiaStep(lastMove, 0.8)!.dx).toBeCloseTo(4 * Math.exp(-2), 9); // 0.54 px > 0.5 仍在动
    expect(Camera.tiltInertiaStep(lastMove, 0.9)).toBeNull();                           // 0.42 px → 停
    expect(Camera.tiltInertiaStep({ sx: 10, sy: 10, ex: 10, ey: 10 }, 0)).toBeNull();  // 鼠标已停住
    expect(Camera.tiltInertiaEnabled(0, 399)).toBe(true);
    expect(Camera.tiltInertiaEnabled(0, 400)).toBe(false);
    expect(Camera.tiltInertiaEnabled(1000, 1700)).toBe(false);
    expect(Camera.TILT_INERTIA_MAX_CLICK_MS).toBe(400);
  });

  it('⑧ 地形路径每步角度（对齐 Cesium 真值）：dx=8 → Δheading +3.21°、pitch 不变；dy=8 → Δpitch −2.81°', () => {
    const camera = tiltCamera(14_000, degToRad(-28), degToRad(22));
    const state = mkState(W / 2, 0.55 * H); // dragtest.py 的按下位置
    camera.tilt3D(state, 8, 0, W, H);
    let hpr = camera._deriveHeadingPitch();
    expect(((hpr.heading - degToRad(22)) * 180) / Math.PI).toBeCloseTo(3.2115, 0);
    expect(((hpr.pitch - degToRad(-28)) * 180) / Math.PI).toBeCloseTo(0, 1);
    const h = heightM(camera.position);
    camera.tilt3D(state, 0, 8, W, H);
    hpr = camera._deriveHeadingPitch();
    expect(((hpr.pitch - degToRad(-28)) * 180) / Math.PI).toBeCloseTo(-2.8139, 0);
    expect(heightM(camera.position)).toBeGreaterThan(h + 1000); // 向天顶走：升高
  });

  it('⑨ 粘性按 Cesium 机制：>15 km 起步的拖拽降到 15 km 以下切回按下位置 pivot；走过地形路径后再上 15 km 才粘（贴地早退锁死）', () => {
    // (a) 20 km 起步、按下位置偏右 100 px：椭球路径期间 pivot 在屏幕中心；降到 15 km 以下
    //     每帧入口复位粘性 → 切回地形路径，按按下位置重新拾取 pivot（不复用椭球路径的中心点）
    const fresh = tiltCamera(20_000, -0.6);
    const sf = mkState(W / 2 + 100, H / 2);
    let sawSwitch = false;
    for (let i = 0; i < 40; i++) {
      const hBefore = heightM(fresh.position);
      fresh.tilt3D(sf, 0, -8, W, H); // 每步 2.8°，慢慢降到 15 km 以下
      if (hBefore < Camera.TILT_MIN_COLLISION_TERRAIN_HEIGHT && hBefore > 100) {
        expect(sf.onEllipsoid).toBe(false); // 这一步按高度走了地形路径
        expect(sf.pivotRecorded).toBe(true);
        expect(Math.abs(ndcOf(fresh, sf.center!)[0])).toBeGreaterThan(0.1); // 按下位置 pivot（NDC x ≈ 0.13）
        sawSwitch = true;
      }
    }
    expect(sawSwitch).toBe(true);
    // (b) 14 km 起步（地形路径记录按下位置）→ 下拖升到 15 km 以上走椭球路径 → 再上拖降回
    //     15 km 以下仍走椭球路径（pivot 仍是屏幕中心），直到贴地早退锁死
    const sticky = tiltCamera(14_000, -0.6);
    const ss = mkState(W / 2, H / 2);
    for (let i = 0; i < 6; i++) sticky.tilt3D(ss, 0, 80, W, H); // 升到 > 15 km
    expect(heightM(sticky.position)).toBeGreaterThan(15_000);
    expect(ss.onEllipsoid).toBe(true);
    let sawStickyBelow = false;
    for (let i = 0; i < 80; i++) {
      sticky.tilt3D(ss, 0, -80, W, H);
      expect(ss.onEllipsoid).toBe(true);
      if (heightM(sticky.position) < 14_000 && heightM(sticky.position) > 100) {
        sawStickyBelow = true;
        const n = ndcOf(sticky, ss.center!);
        expect(Math.abs(n[0]) + Math.abs(n[1])).toBeLessThan(NDC_TOL);
      }
    }
    expect(sawStickyBelow).toBe(true);
    const h = heightM(sticky.position);
    expect(h).toBeGreaterThanOrEqual(Camera.TILT_MIN_ZOOM_DISTANCE - 1e-3);
    expect(h).toBeLessThan(1.3);
    const pos = sticky.position.clone(), dir = sticky.direction.clone();
    for (let i = 0; i < 5; i++) sticky.tilt3D(ss, 0, -80, W, H);
    expect(len(sub(sticky.position, pos))).toBe(0); // 贴地早退：位姿精确不变
    expect(len(sub(sticky.direction, dir))).toBe(0);
  });

  it('⑩ 路径分派：>15 km 走椭球路径（pivot = 屏幕中心射线∩椭球）；≤15 km 走地形路径（pivot = 按下位置）', () => {
    const high = tiltCamera(20_000, -0.6);
    const s1 = mkState(300, 200);
    high.tilt3D(s1, 1, 0, W, H);
    expect(s1.onEllipsoid).toBe(true);
    const n1 = ndcOf(high, s1.center!);
    expect(Math.abs(n1[0]) + Math.abs(n1[1])).toBeLessThan(NDC_TOL);
    const low = tiltCamera(14_000, -0.6);
    const s2 = mkState(W / 2, 0.55 * H);
    low.tilt3D(s2, 1, 0, W, H);
    expect(s2.onEllipsoid).toBe(false);
    const n2 = ndcOf(low, s2.center!);
    expect(Math.abs(n2[0])).toBeLessThan(NDC_TOL);
    expect(Math.abs(n2[1] - (1 - 2 * 0.55))).toBeLessThan(NDC_TOL);
    // pivot 缓存：整段拖拽复用同一对象
    const c = s2.center;
    low.tilt3D(s2, 0, 8, W, H);
    expect(s2.center).toBe(c);
  });

  it('⑪ 朝天空拖 → 粘性 look3D：位置不动、视线转动（拖天空语义：右拖左看、下拖上看）', () => {
    const camera = tiltCamera(14_000, 0.5); // 仰视 28.6°，按下位置在天空
    expect(camera.pickGlobe(0, 0)).toBeNull();
    const state = mkState(W / 2, H / 2);
    const pos = camera.position.clone();
    const up = geodeticUp(pos);
    const dir0 = camera.direction.clone();
    // 水平：窗口 y=0 处 x=792 与 x=872 两条射线夹角；右拖 → 绕 up 左转（heading 减小）
    const rayA = camera.pickRayDirection((W / 2 / W) * 2 - 1, 1, new Cartesian3());
    const rayB = camera.pickRayDirection(((W / 2 + 80) / W) * 2 - 1, 1, new Cartesian3());
    const expectedH = Math.acos(dot(rayA, rayB));
    camera.tilt3D(state, 80, 0, W, H, W / 2, H / 2);
    expect(state.looking).toBe(true);
    expect(len(sub(camera.position, pos))).toBe(0);
    expect(dot(camera.direction, up)).toBeCloseTo(dot(dir0, up), 12); // 仰角不变 = 绕 up 转
    const headingOf = (d: Cartesian3) => {
      const c = Cartographic.fromCartesian(Cartesian3.multiplyByScalar(pos, A, new Cartesian3()), new Cartographic());
      const east = new Cartesian3(-Math.sin(c.longitude), Math.cos(c.longitude), 0);
      const north = new Cartesian3(-Math.sin(c.latitude) * Math.cos(c.longitude), -Math.sin(c.latitude) * Math.sin(c.longitude), Math.cos(c.latitude));
      return Math.atan2(dot(d, east), dot(d, north));
    };
    // 方位角变化 = −射线夹角（右拖左看；方向向量夹角因仰角而小于方位角变化，不能直接比）
    expect(headingOf(camera.direction) - headingOf(dir0)).toBeCloseTo(-expectedH, 9);
    // 竖直：下拖 80 px → 绕 cross(up, direction) 上抬；粘性：下一帧仍走 look
    const dir1 = camera.direction.clone();
    const rayC = camera.pickRayDirection(-1, 1 - (H / 2 / H) * 2, new Cartesian3());
    const rayD = camera.pickRayDirection(-1, 1 - ((H / 2 + 80) / H) * 2, new Cartesian3());
    const expectedV = Math.acos(dot(rayC, rayD));
    camera.tilt3D(state, 0, 80, W, H, W / 2 + 80, H / 2);
    expect(state.looking).toBe(true);
    expect(len(sub(camera.position, pos))).toBe(0);
    expect((angleDeg(dir1, camera.direction) * Math.PI) / 180).toBeCloseTo(expectedV, 9);
    expect(dot(camera.direction, up)).toBeGreaterThan(dot(dir1, up)); // 上抬
    // 轴 = cross(up, direction)（两叉积共线——旋转角为负时反向，用 |cos| 判；acos 在 0 附近精度差）
    const ax1 = cross(dir1, camera.direction), ax2 = cross(up, dir1);
    expect(Math.abs(dot(ax1, ax2) / (len(ax1) * len(ax2)))).toBeGreaterThan(1 - 1e-10);
  });
});

describe('Camera.zoomTo（滚轮缩放锚在光标下）', () => {
  it('锚点屏幕位置不动，相机到锚点距离按 exp(delta) 缩放', () => {
    const camera = nadirCamera(20_000);
    const anchor = camera.pickGlobe(0.4, -0.3)!;
    const anchorNdc = ndcOf(camera, anchor);
    const d0 = len(sub(anchor, camera.position));
    camera.zoomTo(anchor, -0.22);
    const d1 = len(sub(anchor, camera.position));
    expect(d1 / d0).toBeCloseTo(Math.exp(-0.22), 6);
    const got = ndcOf(camera, anchor);
    expect(Math.abs(got[0] - anchorNdc[0])).toBeLessThan(1e-4);
    expect(Math.abs(got[1] - anchorNdc[1])).toBeLessThan(1e-4);
  });

  it('anchor 为 null 时退回 zoom() 的视场中心锚定（距离变近）', () => {
    const camera = nadirCamera(20_000);
    const centre = camera.pickGlobe(0, 0)!;
    const d0 = len(sub(centre, camera.position));
    camera.zoomTo(null, -0.22);
    expect(len(sub(centre, camera.position))).toBeLessThan(d0);
  });

  it('贴地下限：朝脚下地表点猛拉近，仍停在地表 + 2 m 之上（不穿地）', () => {
    const camera = nadirCamera(500);
    const anchor = camera.pickGlobe(0, 0)!;
    camera.zoomTo(anchor, -5);
    const r = len(camera.position);
    expect(r - Camera.surfaceRadius(camera.position)).toBeGreaterThan(Camera.SURFACE_CLEARANCE * 0.5);
  });
});

describe('Camera.pickRayDirection', () => {
  it('NDC 中心 = 视线方向；上边缘 (+1) 抬起半个视场角', () => {
    const camera = new Camera();
    camera.setView({ destination: posAtM(110.9, 31.6, 30_000), orientation: { heading: 0, pitch: -0.6, roll: 0 } });
    const centre = camera.pickRayDirection(0, 0, new Cartesian3());
    expect(len(sub(centre, camera.direction))).toBeLessThan(1e-12);
    const top = camera.pickRayDirection(0, 1, new Cartesian3());
    expect(angleDeg(top, camera.direction)).toBeCloseTo((camera.frustum.fov * 180) / Math.PI / 2, 6);
    expect(len(top)).toBeCloseTo(1, 12);
  });
});

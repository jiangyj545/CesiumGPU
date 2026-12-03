import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import type { PanState, TiltState } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';
import { CesiumMath } from '../../src/math/CesiumMath';

/**
 * Cesium 式鼠标控制原语（2026-12-01 / 2026-12-02 / 2026-12-03，Viewer 鼠标控制）：
 *  - spin3D：左键拖拽（CesiumJS ScreenSpaceCameraController.spin3D 逐句移植）——<150 km 在地心球
 *    R=|P₀| 上求「上一光标 / 当前光标」两射线交点、刚体转 R(p₁→p₀)（抓住点跟指，pitch/heading 不变）；
 *    分派表：没拾到地面 → look3D（原地环视）、地下 / 掠射 / |cam|<|P₀| → strafe（沿 P₀ 切面平移）、
 *    ≥150 km 按椭球求交 pan、朝天 >7500 km → rotate3D（固定速率 clamp((ρ−R)/R, 1/5000, 1.77)）；
 *    球面脱靶粘性切 rotate3D；|cam|<|P₀| 守卫；
 *  - pickTerrainOnRay / pickOnSphere：P₀ 的解析回退（射线 ∩ 地形二分）与球面求交（近交点 / 球内出射点）；
 *  - tilt3D：中键 / Ctrl+左键 / Ctrl+右键倾斜（CesiumJS ScreenSpaceCameraController.tilt3D
 *    逐句移植）：>15 km 走椭球路径（屏幕中心 pivot，粘性）；否则绕按下位置拾取的 pivot
 *    （pitch 绕 verticalCenter、yaw 绕 pivot）；pivot 射线打不到地面 → 粘性切 look3D 原地环视；
 *    角度 1.77·2π·dx/W、1.77·π·dy/H（比例只钳左拖/上拖 >0.1，Cesium Math.min 口径）；
 *    天顶/天底钳制；碰撞检测；
 *  - tiltInertiaStep / tiltInertiaEnabled：CesiumJS maintainInertia（按住 <0.4 s 才启用，
 *    每帧增量 = 末段位移·0.5·exp(−2.5t)，<0.5 px 停）——左键 / 中键共用；
 *  - zoomTo：滚轮缩放锚在光标下的地表点（锚点屏幕位置不动，距离按 exp(delta)）；
 *  - 地下 / 水下（CesiumJS scene.cameraUnderground，2026-12-03）：pickPositionOnTerrain / isCameraUnderground
 *    （地下拾取 = 射线穿出地表点）、spin3D → strafe（力臂 = 离地距离 |地形高 − 相机高|，纯平移）、
 *    tilt3D 地下 pivot = max(dSurf/5, 100 m)、wheelAnchor（有地形 = 真·射线 ∩ 地形）；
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

// ── 左键 spin3D 测试辅助 ─────────────────────────────────────────────────────
/** 窗口像素 → 射线方向（独立于被测代码只做 NDC 换算，射线方向仍由被测相机给出）。 */
const rayAt = (camera: Camera, x: number, y: number) => camera.pickRayDirection((x / W) * 2 - 1, 1 - (y / H) * 2, new Cartesian3());
/** 独立的射线 ∩ 地心球（近交点；相机在球内取出射点；脱靶 null）——不复用被测 pickOnSphere。 */
const raySphere = (origin: Cartesian3, dir: Cartesian3, R: number): Cartesian3 | null => {
  const b = dot(origin, dir);
  const c = dot(origin, origin) - R * R;
  const disc = b * b - c;
  if (disc < 0) return null;
  const s = Math.sqrt(disc);
  const t = -b - s > 0 ? -b - s : -b + s;
  return t > 0 ? new Cartesian3(origin.x + dir.x * t, origin.y + dir.y * t, origin.z + dir.z * t) : null;
};
/** 点到射线（origin + t·dir）的垂距。 */
const rayDistance = (origin: Cartesian3, dir: Cartesian3, p: Cartesian3) => len(cross(sub(p, origin), dir));
const latDeg = (p: Cartesian3) => (Cartographic.fromCartesian(Cartesian3.multiplyByScalar(p, A, new Cartesian3()), new Cartographic()).latitude * 180) / Math.PI;
const mkPanState = (x: number, y: number, p0: Cartesian3 | null = null): PanState => ({
  pressX: x, pressY: y, p0, radius: 0, undecided: true, mode: 'pan', strafeStart: null, strafeEndX: x, strafeEndY: y,
});
/** P6 机位：3000 m、pitch −35°、heading 0，按下位置 = (W/2, 0.55H)（dragtest.py 同款）。 */
const PX = W / 2, PY = 0.55 * H;
const panCamera = (pitchDeg: number, hMeters = 3000) => tiltCamera(hMeters, degToRad(pitchDeg));
/** 按下位置射线上大地高 = h 的点（独立二分），作为 P₀。 */
const pointAtHeight = (camera: Camera, x: number, y: number, h: number): Cartesian3 => {
  const dir = rayAt(camera, x, y);
  const ell = camera.pickGlobe((x / W) * 2 - 1, 1 - (y / H) * 2)!; // 无地形层 → h=0 椭球交点
  const tFar = len(sub(ell, camera.position));
  let lo = 0, hi = tFar;
  for (let i = 0; i < 60; i++) {
    const mid = 0.5 * (lo + hi);
    const p = new Cartesian3(camera.position.x + dir.x * mid, camera.position.y + dir.y * mid, camera.position.z + dir.z * mid);
    if (heightM(p) > h) lo = mid; else hi = mid;
  }
  const t = 0.5 * (lo + hi);
  return new Cartesian3(camera.position.x + dir.x * t, camera.position.y + dir.y * t, camera.position.z + dir.z * t);
};

describe('Camera.spin3D（左键：CesiumJS spin3D → pan3D 语义）', () => {
  it('① pan 每步角度 = 地心球 R=|P₀| 上两射线交点的夹角（相机 3000 m、P₀ 高 450 m、pitch −35°、下拖 8 px），且 ≠ h=0 球面的值', () => {
    const camera = panCamera(-35);
    const p0 = pointAtHeight(camera, PX, PY, 450);
    expect(heightM(p0)).toBeCloseTo(450, 6);
    const R1 = len(p0);
    const dir1 = rayAt(camera, PX, PY + 8);
    // 手算：p₁ = 射线(end) ∩ 球 R₁；angle = p₀、p₁ 的地心夹角（atan2 形式，小角精度好）
    const p1 = raySphere(camera.position, dir1, R1)!;
    const expected = Math.atan2(len(cross(p0, p1)), dot(p0, p1));
    // 对照：h=0 球面（P₀ 在椭球面上）
    const e0 = camera.pickGlobe((PX / W) * 2 - 1, 1 - (PY / H) * 2)!;
    const R0 = len(e0);
    const p1z = raySphere(camera.position, dir1, R0)!;
    const expectedZero = Math.atan2(len(cross(e0, p1z)), dot(e0, p1z));
    // 相机更高 → 打得更远 → 每像素球面间距更大：h=0 球面的角度比 R₁ 球面大 ~17%
    expect(expectedZero / expected).toBeGreaterThan(1.15);
    expect(expectedZero / expected).toBeLessThan(1.2);
    const pos0 = camera.position.clone();
    const state = mkPanState(PX, PY, p0);
    camera.spin3D(state, PX, PY, PX, PY + 8, W, H);
    expect(state.mode).toBe('pan');
    expect(state.radius).toBeCloseTo(R1, 12);
    // acos 对 ~6e-7 rad 的夹角只有 ~1e-5 相对精度（Cesium 同款公式），比值容差 1e-4
    const got = Math.atan2(len(cross(pos0, camera.position)), dot(pos0, camera.position));
    expect(got / expected).toBeCloseTo(1, 4);
    expect(Math.abs(got - expectedZero) / expectedZero).toBeGreaterThan(0.1);
    // 下拖 → 相机向北（星下点纬度升高），与 Cesium 真值方向一致
    expect(latDeg(camera.position)).toBeGreaterThan(latDeg(pos0));
  });

  it('② 刚体不变量：10 步下拖 pitch/heading 不变、|cam| 不变、P₀ 始终落在光标射线上', () => {
    const camera = panCamera(-35);
    const p0 = pointAtHeight(camera, PX, PY, 450);
    const state = mkPanState(PX, PY, p0);
    const pos0 = camera.position.clone();
    const hpr0 = camera._deriveHeadingPitch();
    for (let i = 1; i <= 10; i++) {
      const y = PY + 8 * i;
      camera.spin3D(state, PX, PY + 8 * (i - 1), PX, y, W, H);
      const hpr = camera._deriveHeadingPitch();
      // 刚体旋转下 geocentric 意义的姿态不变；大地 ENU 基准本身随位置非刚体转动，漂移 ~1e-8 rad/步
      expect(Math.abs(hpr.pitch - hpr0.pitch)).toBeLessThan(1e-6);
      expect(Math.abs(hpr.heading - hpr0.heading)).toBeLessThan(1e-6);
      expect(Math.abs(len(camera.position) - len(pos0))).toBeLessThan(1e-12);
      // 抓住点跟指：P₀ 的 NDC = 光标 NDC（f32 viewProjection 在 |NDC|≈0.1 处的噪声 ~1e-4）
      const n = ndcOf(camera, p0);
      expect(Math.abs(n[0] - ((PX / W) * 2 - 1))).toBeLessThan(5 * NDC_TOL);
      expect(Math.abs(n[1] - (1 - (y / H) * 2))).toBeLessThan(5 * NDC_TOL);
    }
    expect(state.undecided).toBe(false);
    expect(state.mode).toBe('pan');
  });

  it('③ 球面脱靶 → 粘性切 rotate3D 固定速率 1/5000（Δθ = rate·min(dy/H, 0.1)·π、Δφ = rate·(dx/W)·2π）', () => {
    const camera = panCamera(-5); // 中心命中（非掠射：dot ≈ 0.08 > 0.05），顶边在天空
    const p0 = camera.pickTerrainOnRay((PX / W) * 2 - 1, 1 - (PY / H) * 2)!;
    expect(p0).not.toBeNull();
    const state = mkPanState(PX, PY, p0);
    const pos0 = camera.position.clone();
    const dir0 = camera.direction.clone();
    camera.spin3D(state, PX, PY, PX, 0, W, H); // 顶边：射线 ∩ 球脱靶
    expect(state.mode).toBe('rotate');
    const rate = 1 / 5000;
    const dTheta = rate * Math.min(PY / H, 0.1) * Math.PI;
    const turned = (a: Cartesian3, b: Cartesian3) => Math.atan2(len(cross(a, b)), dot(a, b));
    expect(turned(dir0, camera.direction) / dTheta).toBeCloseTo(1, 6);
    expect(len(camera.position)).toBeCloseTo(len(pos0), 12);
    // 轴 = 相机 right（rotateUp = 右手 +Δθ 绕 right）
    const axis = cross(dir0, camera.direction);
    const cosAxis = dot(axis, camera.right) / (len(axis) * len(camera.right));
    expect(Math.abs(cosAxis)).toBeCloseTo(1, 9);
    // 粘性：之后仍走 rotate；右拖 8 px → Δφ 绕 up
    const dir1 = camera.direction.clone();
    const up1 = camera.up.clone();
    camera.spin3D(state, PX, 0, PX + 8, 0, W, H);
    expect(state.mode).toBe('rotate');
    const dPhi = rate * (8 / W) * 2 * Math.PI;
    expect(turned(dir1, camera.direction) / dPhi).toBeCloseTo(1, 6);
    const axis2 = cross(dir1, camera.direction);
    expect(Math.abs(dot(axis2, up1) / len(axis2))).toBeCloseTo(1, 9);
  });

  it('④ 按在天空 → 粘性 look3D：位置不动、视线转动，后续帧仍走 look', () => {
    const camera = panCamera(28.6, 14_000); // 仰视 28.6°，按下位置在天空
    const p0 = camera.pickTerrainOnRay((PX / W) * 2 - 1, 1 - (PY / H) * 2);
    expect(p0).toBeNull();
    const state = mkPanState(PX, PY, p0);
    const pos = camera.position.clone();
    const dir0 = camera.direction.clone();
    camera.spin3D(state, PX, PY, PX + 80, PY, W, H);
    expect(state.mode).toBe('look');
    expect(len(sub(camera.position, pos))).toBe(0);
    expect(len(sub(camera.direction, dir0))).toBeGreaterThan(1e-3);
    camera.spin3D(state, PX + 80, PY, PX + 80, PY + 40, W, H);
    expect(state.mode).toBe('look');
    expect(len(sub(camera.position, pos))).toBe(0);
  });

  it('⑤ 惯性（maintainInertia）：按住 ≥400 ms 不启用；<400 ms 首帧增量 = 末次位移×0.5、之后 ×exp(−2.5t)，惯性帧仍走 pan', () => {
    expect(Camera.tiltInertiaEnabled(0, 400)).toBe(false); // 慢拖（≈810 ms）→ 无惯性
    expect(Camera.tiltInertiaEnabled(0, 399)).toBe(true);
    const sx = 700, sy = 400; // 整数像素：0.5·位移 精确
    const lastMove = { sx, sy: sy + 8, ex: sx, ey: sy + 16 }; // 末次位移 8 px
    expect(Camera.tiltInertiaStep(lastMove, 0)).toEqual({ dx: 0, dy: 4 });
    // Cesium 惯性 movement = { start: lastStart, end: lastStart + motion·d }
    const run = (t: number) => {
      const camera = panCamera(-35);
      const state = mkPanState(sx, sy, pointAtHeight(camera, sx, sy, 450));
      camera.spin3D(state, sx, sy, sx, sy + 8, W, H); // 倒数第二步
      camera.spin3D(state, lastMove.sx, lastMove.sy, lastMove.ex, lastMove.ey, W, H); // 末次真实位移
      const lat0 = latDeg(camera.position);
      const step = Camera.tiltInertiaStep(lastMove, t);
      if (step === null) return 0; // < 0.5 px → 停
      camera.spin3D(state, lastMove.sx, lastMove.sy, lastMove.sx + step.dx, lastMove.sy + step.dy, W, H);
      return latDeg(camera.position) - lat0;
    };
    const d0 = run(0), d03 = run(0.3), d09 = run(0.9);
    expect(d0).toBeGreaterThan(0); // 与拖拽同向（向北）
    expect(d03 / d0).toBeCloseTo(Math.exp(-2.5 * 0.3), 2);
    expect(d09).toBe(0); // 4·exp(−2.25) = 0.42 px < 0.5 → 停
    expect(Camera.tiltInertiaStep({ sx: 10, sy: 10, ex: 10, ey: 10 }, 0)).toBeNull(); // 鼠标已停住
  });

  it('⑥ |cam| < |P₀| 守卫：相机低于 pan 球后每帧不动（位姿精确不变）', () => {
    const camera = panCamera(-35);
    const p0 = pointAtHeight(camera, PX, PY, 450);
    const state = mkPanState(PX, PY, p0);
    camera.spin3D(state, PX, PY, PX, PY + 8, W, H);
    expect(len(camera.position)).toBeGreaterThan(state.radius);
    Cartesian3.multiplyByScalar(camera.position, state.radius / len(camera.position) * 0.9999, camera.position);
    expect(len(camera.position)).toBeLessThan(state.radius);
    const pos = camera.position.clone(), dir = camera.direction.clone(), up = camera.up.clone();
    camera.spin3D(state, PX, PY + 8, PX, PY + 24, W, H);
    expect(len(sub(camera.position, pos))).toBe(0);
    expect(len(sub(camera.direction, dir))).toBe(0);
    expect(len(sub(camera.up, up))).toBe(0);
  });

  it('⑦ 分派表：≥150 km 按椭球求交 pan（忽略拾取）；朝天 >7500 km → rotate；朝天 ≤7500 km → look', () => {
    // 300 km 俯视：p0 = null 也走 pan（球 R = |椭球交点|）
    const high = panCamera(-60, 300_000);
    const s1 = mkPanState(PX, PY, null);
    const lat1 = latDeg(high.position);
    high.spin3D(s1, PX, PY, PX, PY + 8, W, H);
    expect(s1.mode).toBe('pan');
    expect(s1.p0).not.toBeNull();
    expect(s1.radius).toBeCloseTo(len(s1.p0!), 12);
    expect(Math.abs(latDeg(high.position) - lat1)).toBeGreaterThan(1e-5); // 300 km 一步 ≈ 0.03°
    // 8000 km 朝天：rotate3D（rate = (ρ−R)/R ≈ 0.25）
    const space = panCamera(10, 8_000_000);
    expect(space.pickTerrainOnRay((PX / W) * 2 - 1, 1 - (PY / H) * 2)).toBeNull();
    const s2 = mkPanState(PX, PY, null);
    const pos2 = space.position.clone();
    const dir2 = space.direction.clone();
    space.spin3D(s2, PX, PY, PX + 8, PY, W, H);
    expect(s2.mode).toBe('rotate');
    expect(len(space.position)).toBeCloseTo(len(pos2), 12);
    const rate2 = (len(pos2) * A - A) / A;
    expect((angleDeg(dir2, space.direction) * Math.PI / 180) / (rate2 * (8 / W) * 2 * Math.PI)).toBeCloseTo(1, 6);
    // 2000 km 朝天：look3D
    const mid = panCamera(10, 2_000_000);
    const s3 = mkPanState(PX, PY, null);
    const pos3 = mid.position.clone();
    mid.spin3D(s3, PX, PY, PX + 8, PY, W, H);
    expect(s3.mode).toBe('look');
    expect(len(sub(mid.position, pos3))).toBe(0);
  });

  it('⑧ strafe：掠射（|dot(ray, n(P₀))| < 0.05）/ 地下相机 → 沿 P₀ 切面平移，朝向不变、P₀ 跟指', () => {
    // 1000 m、pitch −0.5°：按下射线几乎擦地
    const camera = panCamera(-0.5, 1000);
    const p0 = camera.pickTerrainOnRay((PX / W) * 2 - 1, 1 - (PY / H) * 2)!;
    const ray = rayAt(camera, PX, PY);
    expect(Math.abs(dot(ray, geodeticUp(p0)))).toBeLessThan(Camera.PAN_TANGENT_PICK_DOT);
    const state = mkPanState(PX, PY, p0);
    const pos = camera.position.clone();
    const dir = camera.direction.clone();
    camera.spin3D(state, PX, PY, PX + 8, PY, W, H);
    expect(state.mode).toBe('strafe');
    expect(len(sub(camera.direction, dir))).toBeLessThan(1e-12);
    const moved = sub(camera.position, pos);
    expect(len(moved)).toBeGreaterThan(1e-9);
    // 平移量 = P₀ − (end 射线 ∩ 过 P₀ 的视线垂面)：P₀ 现在落在右移 8 px 的光标下
    const n = ndcOf(camera, p0);
    expect(Math.abs(n[0] - (((PX + 8) / W) * 2 - 1))).toBeLessThan(NDC_TOL);
    expect(Math.abs(n[1] - (1 - (PY / H) * 2))).toBeLessThan(NDC_TOL);
    // 粘性 + 增量累加（continueStrafing：end = 按下位置 + Σ后续增量——首帧位移不计入，P₀ 比光标滞后
    // 一帧，Cesium 原样）：第 2 帧 end = 按下 + 8（P₀ 已在此 → 不动），第 3 帧 end = 按下 + 16
    const pos2 = camera.position.clone();
    camera.spin3D(state, PX + 8, PY, PX + 16, PY, W, H);
    expect(state.mode).toBe('strafe');
    expect(state.strafeEndX).toBe(PX + 8);
    expect(len(sub(camera.position, pos2))).toBe(0);
    camera.spin3D(state, PX + 16, PY, PX + 24, PY, W, H);
    expect(state.strafeEndX).toBe(PX + 16);
    const n2 = ndcOf(camera, p0);
    expect(Math.abs(n2[0] - (((PX + 16) / W) * 2 - 1))).toBeLessThan(NDC_TOL);
    // 地下相机（椭球下 5 m，无地形层 → 地形高 0）：拾到点即 strafe，起点 = 按下射线上 |cam − P₀| 处
    const under = panCamera(10, -5);
    const pu = under.pickTerrainOnRay((PX / W) * 2 - 1, 1 - (PY / H) * 2)!;
    expect(len(sub(pu, under.position))).toBeLessThan(1e-4); // 头顶椭球面的近出射点（< 640 m）
    const su = mkPanState(PX, PY, pu);
    const posU = under.position.clone();
    under.spin3D(su, PX, PY, PX + 8, PY, W, H);
    expect(su.mode).toBe('strafe');
    expect(su.strafeStart).not.toBeNull();
    expect(len(sub(su.strafeStart!, posU))).toBeCloseTo(len(sub(pu, posU)), 12);
    expect(len(sub(under.position, posU))).toBeGreaterThan(1e-12);
  });

  it('⑨ pickTerrainOnRay：有地形（常高 450 m）→ 射线与地形的交点（高 450 m、在射线上）；无地形 / 高 0 → 椭球交点', () => {
    const camera = panCamera(-35);
    const ndc: [number, number] = [(PX / W) * 2 - 1, 1 - (PY / H) * 2];
    const dir = rayAt(camera, PX, PY);
    const flat = camera.pickTerrainOnRay(...ndc)!;
    expect(Math.abs(heightM(flat))).toBeLessThan(1e-6);
    camera.globe = { terrainLayer: { sampleHeight: () => 0 } };
    expect(len(sub(camera.pickTerrainOnRay(...ndc)!, flat))).toBeLessThan(1e-12);
    camera.globe = { terrainLayer: { sampleHeight: () => 450 } };
    const hit = camera.pickTerrainOnRay(...ndc)!;
    expect(Math.abs(heightM(hit) - 450)).toBeLessThan(0.5); // 二分 14 次：沿射线 0.3 m 分辨率
    expect(rayDistance(camera.position, dir, hit)).toBeLessThan(1e-9);
    expect(len(sub(hit, camera.position))).toBeLessThan(len(sub(flat, camera.position))); // 比椭球交点近
    // 相机不比地形高（地下）→ 不二分，直接椭球交点
    camera.globe = { terrainLayer: { sampleHeight: () => 4000 } };
    expect(len(sub(camera.pickTerrainOnRay(...ndc)!, flat))).toBeLessThan(1e-12);
  });

  it('⑩ pickOnSphere：近交点；相机在球内取出射点；背向脱靶 null', () => {
    const camera = panCamera(-35);
    const ndc: [number, number] = [(PX / W) * 2 - 1, 1 - (PY / H) * 2];
    const R = len(camera.pickGlobe(...ndc)!);
    const dir = rayAt(camera, PX, PY);
    const hit = camera.pickOnSphere(...ndc, R)!;
    expect(len(hit)).toBeCloseTo(R, 12);
    expect(rayDistance(camera.position, dir, hit)).toBeLessThan(1e-9);
    const dirNext = rayAt(camera, PX, PY + 8);
    expect(rayDistance(camera.position, dirNext, camera.pickOnSphere((PX / W) * 2 - 1, 1 - ((PY + 8) / H) * 2, R)!)).toBeLessThan(1e-9);
    // 球内（半径 2）：取出射点，仍在射线上
    const exit = camera.pickOnSphere(...ndc, 2)!;
    expect(len(exit)).toBeCloseTo(2, 12);
    expect(rayDistance(camera.position, dir, exit)).toBeLessThan(1e-9);
    // 朝天（射线背向球面）：脱靶
    const sky = panCamera(30, 14_000);
    expect(sky.pickOnSphere(0, 0.9, 1)).toBeNull();
  });
});

describe('Camera 碰撞检测守卫（enableCollisionDetection / 手势开始时 collisionArmed）', () => {
  const pressNdc = (): [number, number] => [(PX / W) * 2 - 1, 1 - (PY / H) * 2];
  it('① 水下机位（椭球下 5 m）开始左键拖：collisionArmed=false，整段手势不抬，高度仍为负（拖 = Cesium 地下 strafe）', () => {
    const camera = panCamera(-35, -5);
    expect(heightM(camera.position)).toBeLessThan(0);
    camera.armCollisionDetection();
    expect(camera.collisionArmed).toBe(false);
    expect(camera.enableCollisionDetection).toBe(true); // 默认 true（Cesium 同）
    // 水下朝下：pickTerrainOnRay（地上口径）脱靶 null；Cesium 地下 pickPosition 关背面剔除 → 远侧出射点，
    // spin3D 走 strafe（力臂 = 离地距离 5 m），不是 look
    expect(camera.pickTerrainOnRay(...pressNdc())).toBeNull();
    const p0 = camera.pickPositionOnTerrain(...pressNdc());
    expect(p0).not.toBeNull();
    const state = mkPanState(PX, PY, p0);
    camera.spin3D(state, PX, PY, PX, PY + 40, W, H);
    expect(state.mode).toBe('strafe');
    expect(heightM(camera.position)).toBeLessThan(0); // 未被抬到地形高(0) + 1 m
    expect(Math.abs(heightM(camera.position) + 5)).toBeLessThan(0.5);
  });

  it('② 相机高 500 m、脚下地形 600 m（在地形之下）开始拖：collisionArmed=false，不抬到 601 m', () => {
    const camera = panCamera(-35, 500);
    camera.globe = { terrainLayer: { sampleHeight: () => 600 } };
    camera.armCollisionDetection();
    expect(camera.collisionArmed).toBe(false);
    const state = mkPanState(PX, PY, camera.pickPositionOnTerrain(...pressNdc())!);
    camera.spin3D(state, PX, PY, PX, PY + 40, W, H);
    expect(state.mode).toBe('strafe'); // 地下相机 → strafe（力臂 = 离地距离 100 m）
    expect(heightM(camera.position)).toBeLessThan(600); // 基线会抬到 601
    expect(heightM(camera.position)).toBeGreaterThan(450); // strafe 沿切面平移只改几十米
  });

  it('③ enableCollisionDetection=false：collisionArmed=true 也不抬（贴地上拖压入椭球后高度 < 1 m）；开关默认开着时抬回 ≥ 1 m', () => {
    const camera = tiltCamera(1.2, -0.1);
    camera.armCollisionDetection();
    expect(camera.collisionArmed).toBe(true);
    camera.enableCollisionDetection = false;
    const state = mkState(W / 2, H / 2);
    for (let i = 0; i < 3; i++) camera.tilt3D(state, 0, -80, W, H);
    expect(heightM(camera.position)).toBeLessThan(Camera.TILT_MIN_ZOOM_DISTANCE - 1e-3);
    // 对照：开关开着（既有「贴地碰撞抬升」行为，非 Viewer 调用方默认 armed）→ 抬回 ≥ 1 m
    const on = tiltCamera(1.2, -0.1);
    expect(on.collisionArmed).toBe(true);
    const s2 = mkState(W / 2, H / 2);
    for (let i = 0; i < 3; i++) on.tilt3D(s2, 0, -80, W, H);
    expect(heightM(on.position)).toBeGreaterThanOrEqual(Camera.TILT_MIN_ZOOM_DISTANCE - 1e-3);
  });

  it('④ 在地面之上开始的手势 collisionArmed=true：pan 之后仍做碰撞检测（椭球上 0.4 m → 抬回 ≥ 1 m）', () => {
    const camera = panCamera(-35, 0.4); // 椭球上 0.4 m（< 1 m）
    camera.armCollisionDetection();
    expect(camera.collisionArmed).toBe(true);
    const state = mkPanState(PX, PY, camera.pickTerrainOnRay(...pressNdc()));
    camera.spin3D(state, PX, PY, PX, PY + 8, W, H);
    expect(heightM(camera.position)).toBeGreaterThanOrEqual(Camera.TILT_MIN_ZOOM_DISTANCE - 1e-3);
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

describe('Camera 地下 / 水下拖拽（CesiumJS underground：spin3D→strafe / tilt3D 地下 pivot / 滚轮锚点）', () => {
  const pressNdc = (): [number, number] => [(PX / W) * 2 - 1, 1 - (PY / H) * 2];
  /**
   * 80 px 竖拖在过起点、⊥视线的 strafe 平面上的位移（m）：h·tanHalfFovY·(160/H)，h = d·cos(按下射线与视线夹角)
   * （平面上的点按透视投影线性映射到 NDC：X_y = h·ndc_y·tanY，start 与 X 同在平面上）。独立于被测 _strafe 推导。
   */
  const strafe80 = (camera: Camera, d: number): number => {
    const { y: tanHalfFovY } = Camera.tanHalfFovXY(camera.frustum.fov, camera.frustum.aspectRatio);
    return d * dot(rayAt(camera, PX, PY), camera.direction) * tanHalfFovY * (160 / H);
  };
  const hprDeg = (camera: Camera) => {
    const h = camera._deriveHeadingPitch();
    return { h: (h.heading * 180) / Math.PI, p: (h.pitch * 180) / Math.PI };
  };
  /** 点在参考点 ENU 里的东 / 北坐标（m）——水平差用。 */
  const enuOf = (p: Cartesian3, ref: Cartesian3): [number, number] => {
    const c = Cartographic.fromCartesian(Cartesian3.multiplyByScalar(ref, A, new Cartesian3()), new Cartographic());
    const east = new Cartesian3(-Math.sin(c.longitude), Math.cos(c.longitude), 0);
    const north = new Cartesian3(-Math.sin(c.latitude) * Math.cos(c.longitude), -Math.sin(c.latitude) * Math.sin(c.longitude), Math.cos(c.latitude));
    const d = sub(p, ref);
    return [dot(d, east) * A, dot(d, north) * A];
  };
  /**
   * 地下左键拖：分派 strafe、纯平移（沿 camera.up、视线方向分量 0、pitch/heading 不变——大地 ENU 基准随位置
   * 非刚体转动，25 m 位移漂移 ~1e-4°），返回位移（m）与拖前位置。
   */
  const strafeDown = (camera: Camera, dy: number): { moved: Cartesian3; state: PanState; pos: Cartesian3; p0: Cartesian3 } => {
    camera.armCollisionDetection(); // 地下开始的手势不做碰撞抬升（Viewer 同款）
    expect(camera.collisionArmed).toBe(false);
    const p0 = camera.pickPositionOnTerrain(...pressNdc())!;
    const state = mkPanState(PX, PY, p0);
    const pos = camera.position.clone();
    const dir = camera.direction.clone();
    const up = camera.up.clone();
    const hpr0 = hprDeg(camera);
    camera.spin3D(state, PX, PY, PX, PY + dy, W, H);
    expect(state.mode).toBe('strafe');
    expect(state.strafeStart).not.toBeNull();
    const moved = sub(camera.position, pos);
    const hpr1 = hprDeg(camera);
    expect(len(sub(camera.direction, dir))).toBeLessThan(1e-15);
    expect(len(sub(camera.up, up))).toBeLessThan(1e-15);
    expect(Math.abs(dot(moved, dir))).toBeLessThan(1e-12); // ⊥视线
    expect(dot(moved, up) / len(moved)).toBeCloseTo(1, 9);   // 沿 camera.up（下拖 = 相机后退 / 上浮）
    expect(Math.abs(hpr1.p - hpr0.p)).toBeLessThan(1e-3);
    expect(Math.abs(hpr1.h - hpr0.h)).toBeLessThan(1e-3);
    return { moved, state, pos, p0 };
  };

  it('① U5 等价（椭球下 5 m、无地形层 → underground）：左键下拖 80 px = 力臂 5 m 的平移 ≈ 0.29 m，pitch/heading 不变', () => {
    const camera = panCamera(-20, -5); // dragtest POSES.U5：heading 0 / pitch −20°
    expect(camera.isCameraUnderground).toBe(true);
    // Cesium 地下 pickPosition = 远侧出射点（≫ 10 km）→ getStrafeStartPositionUnderground 用离地距离 5 m
    const { moved, state, pos, p0 } = strafeDown(camera, 80);
    expect(len(sub(p0, pos)) * A).toBeGreaterThan(Camera.PAN_MAX_UNDERGROUND_PICK_DISTANCE);
    // 力臂 = 离地距离（容差 0.01 m：归一化 ECEF × 6378137 的 Cartographic 往返精度 ≈1e-5 m）
    expect(len(sub(state.strafeStart!, pos)) * A).toBeCloseTo(5, 2);
    expect((len(moved) * A) / strafe80(camera, 5)).toBeCloseTo(1, 5);
    expect(len(moved) * A).toBeGreaterThan(0.28);
    expect(len(moved) * A).toBeLessThan(0.30);
    expect(heightM(camera.position)).toBeLessThan(0); // 不抬
  });

  it('② UG 等价（高 100 m、脚下地形 540 m → underground，dSurf = 440）：下拖 80 px 位移 = 2·d·tan(fovX/2)/W·80 沿像平面；朝天 → 头顶地表近拾取', () => {
    const camera = panCamera(-20, 100); // dragtest POSES.UG
    camera.globe = { terrainLayer: { sampleHeight: () => 540 } };
    expect(camera.isCameraUnderground).toBe(true);
    const { moved, state, pos, p0 } = strafeDown(camera, 80);
    // 起点在按下射线上、距相机 440 m（远侧出射点 > 10000 m → 离地距离），80 px 位移 25.6 m
    expect(len(sub(p0, pos)) * A).toBeGreaterThan(Camera.PAN_MAX_UNDERGROUND_PICK_DISTANCE);
    expect(rayDistance(pos, rayAt(camera, PX, PY), state.strafeStart!)).toBeLessThan(1e-9);
    expect(len(sub(state.strafeStart!, pos)) * A).toBeCloseTo(440, 2);
    expect((len(moved) * A) / strafe80(camera, 440)).toBeCloseTo(1, 5);
    expect(len(moved) * A).toBeGreaterThan(25.3);
    expect(len(moved) * A).toBeLessThan(25.9);
    // 朝天（pitch +30°，按下射线仰角 ≈ 28.1°）：穿出头顶地表（高 540）的近点，力臂 = 该距离
    const up = panCamera(30, 100);
    up.globe = { terrainLayer: { sampleHeight: () => 540 } };
    const p0Up = up.pickPositionOnTerrain(...pressNdc())!;
    const dUp = len(sub(p0Up, up.position)) * A;
    expect(Math.abs(heightM(p0Up) - 540)).toBeLessThan(0.5);
    expect(rayDistance(up.position, rayAt(up, PX, PY), p0Up)).toBeLessThan(1e-9);
    expect(dUp).toBeGreaterThan(925);
    expect(dUp).toBeLessThan(945);
    const r = strafeDown(up, 80);
    expect(len(sub(r.state.strafeStart!, p0Up))).toBeLessThan(1e-15); // ≤ 10000 m → 起点 = 拾取点本身
    expect((len(r.moved) * A) / strafe80(up, dUp)).toBeCloseTo(1, 7);
  });

  it('③ 地下中键 pivot = max(dSurf/5, 100)：U5 → 100 m，pitch −20° 下拖 80 px → −48.16±0.1，高度 +39 m', () => {
    const camera = panCamera(-20, -5);
    camera.armCollisionDetection();
    const pos0 = camera.position.clone();
    const ray0 = rayAt(camera, PX, PY);
    const hpr0 = hprDeg(camera);
    const state = mkState(PX, PY);
    camera.tilt3D(state, 0, 80, W, H);
    expect(state.onEllipsoid).toBe(false);
    expect(state.looking).toBe(false);
    const pivot = state.center!;
    expect(len(sub(pivot, pos0)) * A).toBeCloseTo(Camera.TILT_MIN_UNDERGROUND_PIVOT, 6);
    expect(len(sub(pivot, camera.position)) * A).toBeCloseTo(Camera.TILT_MIN_UNDERGROUND_PIVOT, 6); // 刚体：绕 pivot
    expect(rayDistance(pos0, ray0, pivot)).toBeLessThan(1e-9); // pivot 在按下射线上
    const hpr1 = hprDeg(camera);
    expect(hpr1.p - hpr0.p).toBeCloseTo(-28.16, 1); // Cesium 真值 −20 → −48.163
    expect(Math.abs(hpr1.h - hpr0.h)).toBeLessThan(0.01);
    // 升高 ≈ 100·(cos(68.11° − 28.17°) − cos(68.11°)) = 39.4 m（Cesium 真值 +39）
    expect(heightM(camera.position) - heightM(pos0)).toBeCloseTo(39.4, 0);
    expect(heightM(camera.position)).toBeGreaterThan(30);
  });

  it('④ 地下中键下拖 80 px 高度上升 ≈ 39 m（U5 / UG），不飞走；更深（地形 1200 m → dSurf 1100）→ pivot = dSurf/5', () => {
    const ug = panCamera(-20, 100);
    ug.globe = { terrainLayer: { sampleHeight: () => 540 } };
    ug.armCollisionDetection();
    const posUg = ug.position.clone();
    const hprUg = hprDeg(ug);
    const sUg = mkState(PX, PY);
    ug.tilt3D(sUg, 0, 80, W, H);
    expect(len(sub(sUg.center!, posUg)) * A).toBeCloseTo(100, 6); // max(440/5, 100) = 100
    expect(hprDeg(ug).p - hprUg.p).toBeCloseTo(-28.16, 1);
    expect(heightM(ug.position) - heightM(posUg)).toBeCloseTo(39.4, 0);
    expect(heightM(ug.position)).toBeLessThan(200); // 旧实现 pivot 取远侧出射点 → 相机甩到 460 km
    const deep = panCamera(-20, 100);
    deep.globe = { terrainLayer: { sampleHeight: () => 1200 } };
    deep.armCollisionDetection();
    const posD = deep.position.clone();
    const sD = mkState(PX, PY);
    deep.tilt3D(sD, 0, 80, W, H);
    expect(len(sub(sD.center!, posD)) * A).toBeCloseTo((1200 - heightM(posD)) / 5, 5); // 220 m：dSurf/5 > 100
    expect(heightM(deep.position) - heightM(posD)).toBeCloseTo(86.7, 0);
  });

  it('⑤ 非地下掠射分支不受影响：有地形层但相机在地形之上（1000 m、pitch −0.5°）→ strafe 起点 = P₀，不用离地距离', () => {
    const camera = panCamera(-0.5, 1000);
    camera.globe = { terrainLayer: { sampleHeight: () => 0 } };
    expect(camera.isCameraUnderground).toBe(false);
    const p0 = camera.pickPositionOnTerrain(...pressNdc())!;
    // 地上：同一函数（按值比较，两次调用返回不同对象）
    expect(len(sub(p0, camera.pickTerrainOnRay(...pressNdc())!))).toBeLessThan(1e-15);
    const ray = rayAt(camera, PX, PY);
    expect(Math.abs(dot(ray, geodeticUp(p0)))).toBeLessThan(Camera.PAN_TANGENT_PICK_DOT);
    const pos = camera.position.clone();
    const state = mkPanState(PX, PY, p0);
    camera.spin3D(state, PX, PY, PX, PY + 80, W, H);
    expect(state.mode).toBe('strafe');
    expect(len(sub(state.strafeStart!, p0))).toBeLessThan(1e-15); // 起点 = P₀（掠射）
    expect(len(sub(p0, pos)) * A).toBeGreaterThan(20_000);       // 力臂 = |P₀ − cam| ≈ 1000/sin(2.4°) ≈ 24 km，≠ 离地距离 1000 m
  });

  it('⑥ 滚轮锚点：合成斜坡（高程随纬度线性 0→600 m）下 wheelAnchor = pickTerrainOnRay（在射线∩地形上），与 pickGlobe 水平差 > 100 m', () => {
    const camera = panCamera(-35, 3000); // P6
    const slope = (lon: number, lat: number): number => CesiumMath.clamp(((lat - 31.6) / 0.05) * 600, 0, 600);
    camera.globe = { terrainLayer: { sampleHeight: slope } };
    const anchor = camera.wheelAnchor(...pressNdc())!;
    const onRay = camera.pickTerrainOnRay(...pressNdc())!;
    expect(len(sub(anchor, onRay))).toBeLessThan(1e-15);
    // 锚点在光标视线上、在地形面上
    expect(rayDistance(camera.position, rayAt(camera, PX, PY), anchor)).toBeLessThan(1e-9);
    const carto = Cartographic.fromCartesian(Cartesian3.multiplyByScalar(anchor, A, new Cartesian3()), new Cartographic());
    expect(Math.abs(heightM(anchor) - slope(carto.longitude, (carto.latitude * 180) / Math.PI))).toBeLessThan(1.0);
    // pickGlobe：h=0 求交再贴地形高 → 落在更远处（水平差数百米、更高）
    const pg = camera.pickGlobe(...pressNdc())!;
    const [e, n] = enuOf(pg, anchor);
    expect(Math.hypot(e, n)).toBeGreaterThan(100);
    expect(heightM(pg)).toBeGreaterThan(heightM(anchor) + 30);
    expect(rayDistance(camera.position, rayAt(camera, PX, PY), pg)).toBeGreaterThan(1e-6); // 不在视线上
  });

  it('⑦ 无地形层时锚点仍走 pickGlobe；地形高 0 时锚点 = 精确射线∩椭球（与 pickGlobe 的球面近似差 < 50 m）；天空 → null', () => {
    const camera = panCamera(-35, 3000);
    const anchor = camera.wheelAnchor(...pressNdc())!;
    expect(len(sub(anchor, camera.pickGlobe(...pressNdc())!))).toBeLessThan(1e-15);
    camera.globe = { terrainLayer: { sampleHeight: () => 0 } };
    const anchor0 = camera.wheelAnchor(...pressNdc())!;
    // 有地形层 → pickTerrainOnRay（精确 WGS84 求交）；pickGlobe 是双约定球面近似，中纬度差 ~20 m，不能要求相等
    expect(rayDistance(camera.position, rayAt(camera, PX, PY), anchor0)).toBeLessThan(1e-9);
    expect(Math.abs(heightM(anchor0))).toBeLessThan(0.5);
    expect(len(sub(anchor0, anchor)) * A).toBeLessThan(50);
    expect(panCamera(30, 14_000).wheelAnchor(0, 0.5)).toBeNull();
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

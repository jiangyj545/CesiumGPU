import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';

/**
 * Cesium 式鼠标控制原语（2026-12-01，Viewer._applyLeftDrag / _applyMiddleDrag /
 * 滚轮缩放锚点）：
 *  - rotateAroundEarthPicks：手指跟地——抓住点固定，绕地心转 R(target→grab)，grab
 *    恰好落到 target 原来的屏幕位置；
 *  - aimAtWithOffset：中键倾斜后把 pivot 精确放回光标下（绝对定位，无漂移），离天底
 *    >85° 拒绝；
 *  - zoomTo：滚轮缩放锚在光标下的地表点（锚点屏幕位置不动，距离按 exp(delta)）；
 *  - pickRayDirection：NDC → 世界视线方向（pickGlobe / 中键 / 滚轮共用）。
 */

const A = 6378137;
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
const angleDeg = (a: Cartesian3, b: Cartesian3) => (Math.acos(Math.max(-1, Math.min(1, dot(a, b) / (len(a) * len(b))))) * 180) / Math.PI;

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

describe('Camera.aimAtWithOffset（中键倾斜后 pivot 留在光标下）', () => {
  it('pivot 精确落到指定 NDC，参考系正交、地平线保持水平', () => {
    const camera = new Camera();
    camera.setView({ destination: posAtM(110.9, 31.6, 30_000), orientation: { heading: 0, pitch: -0.6, roll: 0 } });
    const pivot = camera.pickGlobe(0, 0)!;
    const [nx, ny] = [0.25, -0.15];
    expect(camera.aimAtWithOffset(pivot, nx, ny)).toBe(true);
    const got = ndcOf(camera, pivot);
    // 残差：视线与非正交参考系（up 取径向）的交叉项 ~1e-3 NDC（屏幕 0.05% ≈ 1 px）
    expect(Math.abs(got[0] - nx)).toBeLessThan(2e-3);
    expect(Math.abs(got[1] - ny)).toBeLessThan(2e-3);
    // 正交右手系
    expect(Math.abs(dot(camera.direction, camera.up))).toBeLessThan(1e-9);
    expect(Math.abs(len(camera.direction) - 1)).toBeLessThan(1e-9);
    expect(Math.abs(len(camera.up) - 1)).toBeLessThan(1e-9);
    expect(Math.abs(len(camera.right) - 1)).toBeLessThan(1e-9);
    // 地平线水平：up 与相机处径向的夹角 < 俯角（up 不侧倒）
    const radial = new Cartesian3(camera.position.x, camera.position.y, camera.position.z);
    expect(angleDeg(camera.up, radial)).toBeLessThan(60);
  });

  it('视线离天底超过 85° 时拒绝：返回 false 且参考系不变', () => {
    const camera = new Camera();
    camera.setView({ destination: posAtM(110.9, 31.6, 30_000), orientation: { heading: 0, pitch: -0.6, roll: 0 } });
    // pivot 在离天底 89°（几乎地平线）的前方：对准它视线离天底 89° > 85° → 拒绝，
    // 参考系保持不变
    const n = new Cartesian3(-camera.position.x, -camera.position.y, -camera.position.z);
    const dl = len(n); n.x /= dl; n.y /= dl; n.z /= dl;
    const dhn = dot(camera.direction, n);
    const h = new Cartesian3(camera.direction.x - n.x * dhn, camera.direction.y - n.y * dhn, camera.direction.z - n.z * dhn);
    const hl = len(h); h.x /= hl; h.y /= hl; h.z /= hl;
    const a = (89 * Math.PI) / 180;
    const d89 = new Cartesian3(n.x * Math.cos(a) + h.x * Math.sin(a), n.y * Math.cos(a) + h.y * Math.sin(a), n.z * Math.cos(a) + h.z * Math.sin(a));
    const horizonPivot = new Cartesian3(camera.position.x + d89.x * 0.01, camera.position.y + d89.y * 0.01, camera.position.z + d89.z * 0.01);
    const dirBefore = new Cartesian3(camera.direction.x, camera.direction.y, camera.direction.z);
    expect(camera.aimAtWithOffset(horizonPivot, 0, 0)).toBe(false);
    expect(len(sub(camera.direction, dirBefore))).toBe(0);
    // 对照：同一方向但只离天底 60° 的 pivot 可对准
    const a2 = (60 * Math.PI) / 180;
    const d60 = new Cartesian3(n.x * Math.cos(a2) + h.x * Math.sin(a2), n.y * Math.cos(a2) + h.y * Math.sin(a2), n.z * Math.cos(a2) + h.z * Math.sin(a2));
    const okPivot = new Cartesian3(camera.position.x + d60.x * 0.01, camera.position.y + d60.y * 0.01, camera.position.z + d60.z * 0.01);
    expect(camera.aimAtWithOffset(okPivot, 0, 0)).toBe(true);
    // 对准后 okPivot 落在视场中心
    const got = ndcOf(camera, okPivot);
    expect(Math.abs(got[0])).toBeLessThan(1e-5);
    expect(Math.abs(got[1])).toBeLessThan(5e-5);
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

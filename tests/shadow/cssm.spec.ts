import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Matrix4 } from '../../src/math/Matrix4';
import {
  LIGHTING_SHADER,
  LIGHTING_SHADER_HDR,
  LIGHTING_SHADER_SHADOW,
  LIGHTING_SHADER_SHADOW_HDR,
} from '../../src/shaders/LightingShader';
import {
  SHADOW_CASCADE_COUNT,
  SHADOW_DEFAULTS,
  SHADOW_LEGACY_DEFAULTS,
  SHADOW_RECEIVER_OFFSETS,
  SHADOW_RECEIVER_UBO_SIZE,
  SHADOW_VIEW_UBO_SIZE,
  ShadowMap,
  computeCascadeCorners,
  computeCascadeSplitEnds,
  computeLightBasis,
  fitLightOrtho,
} from '../../src/shadow/ShadowMap';
import type { LightOrthoFit } from '../../src/shadow/ShadowMap';
import {
  SHADOW_TEXEL_LADDER_BASE,
  SHADOW_TEXEL_LADDER_STEPS,
  snapCascadeBox,
} from '../../src/shadow/shadowMath';
import type { LightBasis, Vec3 } from '../../src/shadow/shadowMath';
import type { Context } from '../../src/renderer/Context';

/**
 * A1 CSSM 级联阴影 — 纯数学 / 纯字符串验证（无 GPU 依赖）：
 * 级联分割、光源正交基、正交拟合（NDC 包含性 + 深度方向 + 第③波的世界稳定对齐）、
 * Lighting shader 阴影变体注入、updateFrame 冒烟、两块 UBO 的打包与夹取。
 *
 * 第③波新增（设计稿 wave3-shadow.md）：T1(b)(c)(d) 平移稳定 / double-single 中心 /
 * viewProjAbs 一致性；T6 旧字段逐位；T8 新缺省与夹取；T10 组 0 bind group 96 B、步长 256。
 * 第 2 轮修复 C：T1(b) 的阶梯 ①②④——网格步长量化到固定阶梯（每级 +5.9%），跨度的微小扰动
 * 不再改变步长；T6「与第③波之前的算法同一个盒」多钉一条跨度比 ∈ [1 − 2 / mapSize, 2^(1/12)]，
 * 角点 NDC 差的界放到 (|NDC| + 1) × 5.9% + 原界。
 */

const ES = Camera.EARTH_SCALE;
const MAP = 2048;

/** 合成相机：原点上方 2（归一化）俯视 -z，60° 视角。 */
function makeCamera(): Camera {
  const cam = new Camera();
  cam.position = new Cartesian3(0, 0, 2);
  cam.direction = new Cartesian3(0, 0, -1);
  cam.up = new Cartesian3(0, 1, 0);
  cam.frustum.fov = Math.PI / 3;
  cam.frustum.aspectRatio = 1.0;
  cam.frustum.near = 0.001;
  cam.frustum.far = 2.0;
  return cam;
}

/** 列主序 mat4 × 点（w=1），返回 NDC xyz。 */
function project(m: Float32Array, p: Cartesian3): [number, number, number] {
  const x = m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12];
  const y = m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13];
  const z = m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14];
  return [x, y, z];
}

describe('computeCascadeSplitEnds', () => {
  it('远端 10km 时给出默认 250m / 1.5km / 10km 覆盖', () => {
    const ends = computeCascadeSplitEnds(1, 10000);
    expect(ends[0]).toBeCloseTo(250, 5);
    expect(ends[1]).toBeCloseTo(1500, 5);
    expect(ends[2]).toBeCloseTo(10000, 5);
  });

  it('相机远平面小于 10km 时按比例收缩', () => {
    const ends = computeCascadeSplitEnds(1, 5000);
    expect(ends[0]).toBeCloseTo(125, 5);
    expect(ends[2]).toBeCloseTo(5000, 5);
  });

  it('分割严格递增且不落在相机近平面之前', () => {
    const ends = computeCascadeSplitEnds(3000, 50000);
    expect(ends[0]).toBeGreaterThan(3000);
    expect(ends[1]).toBeGreaterThan(ends[0] * 2);
    expect(ends[2]).toBeGreaterThan(ends[1] * 2);
  });
});

describe('computeLightBasis', () => {
  it('正交归一，z 轴 = 光传播方向', () => {
    const dir = Cartesian3.normalize(new Cartesian3(0.5, -0.3, -0.8), new Cartesian3());
    const b = computeLightBasis(dir);
    expect(Cartesian3.dot(b.x, b.y)).toBeCloseTo(0, 6);
    expect(Cartesian3.dot(b.y, b.z)).toBeCloseTo(0, 6);
    expect(Cartesian3.dot(b.x, b.z)).toBeCloseTo(0, 6);
    expect(Cartesian3.magnitude(b.z)).toBeCloseTo(1, 6);
    expect(Cartesian3.dot(b.z, dir)).toBeCloseTo(1, 5);
  });

  it('光轴近竖直时不退化（无 NaN）', () => {
    const b = computeLightBasis(new Cartesian3(0.001, 0, -1));
    expect(Number.isFinite(b.x.x + b.x.y + b.x.z)).toBe(true);
    expect(Number.isFinite(b.y.x + b.y.y + b.y.z)).toBe(true);
  });
});

describe('fitLightOrtho', () => {
  const cam = makeCamera();
  const ends = computeCascadeSplitEnds(1, 10000);
  const corners: Cartesian3[] = Array.from({ length: 8 }, () => new Cartesian3());
  const basis = computeLightBasis(new Cartesian3(1, 0, 0));

  function fitCascade(i: number): LightOrthoFit {
    computeCascadeCorners(
      cam,
      (i === 0 ? 0 : ends[i - 1]) / ES,
      ends[i] / ES,
      corners,
    );
    return fitLightOrtho(corners, basis, MAP);
  }

  it('全部级联角点落在光源 NDC 盒内（xy∈[-1,1]，z∈[0,1]）', () => {
    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      const m = fitCascade(i).viewProjAbs.values;
      for (const c of corners) {
        const [nx, ny, nz] = project(m, c);
        expect(nx).toBeGreaterThanOrEqual(-1 - 1e-4);
        expect(nx).toBeLessThanOrEqual(1 + 1e-4);
        expect(ny).toBeGreaterThanOrEqual(-1 - 1e-4);
        expect(ny).toBeLessThanOrEqual(1 + 1e-4);
        expect(nz).toBeGreaterThan(0);
        expect(nz).toBeLessThan(1);
      }
    }
  });

  it('深度沿光传播方向单调递增（面向太阳的表面深度更小）', () => {
    const fit = fitCascade(1);
    const m = fit.viewProjAbs.values;
    const center = new Cartesian3(0, 0, 2 - (ends[1] / ES) * 0.5);
    const near = Cartesian3.add(
      center,
      Cartesian3.multiplyByScalar(basis.z, -0.001, new Cartesian3()),
      new Cartesian3());
    const far = Cartesian3.add(
      center,
      Cartesian3.multiplyByScalar(basis.z, 0.001, new Cartesian3()),
      new Cartesian3());
    expect(project(m, near)[2]).toBeLessThan(project(m, far)[2]);
  });

  it('纹素世界尺寸为正且随级联跨度增大', () => {
    const t0 = fitCascade(0).texelWorld;
    const t2 = fitCascade(2).texelWorld;
    expect(t0).toBeGreaterThan(0);
    expect(t2).toBeGreaterThan(t0);
  });
});

describe('Lighting shader 阴影变体注入', () => {
  it('无阴影变体保持纯净（无 cssm / 组 2）', () => {
    expect(LIGHTING_SHADER).not.toContain('cssmShadowFactor');
    expect(LIGHTING_SHADER).not.toContain('@group(2)');
    expect(LIGHTING_SHADER_HDR).not.toContain('cssmShadowFactor');
  });

  it('阴影变体含组 2 绑定、PCF 采样与级联选择', () => {
    for (const code of [LIGHTING_SHADER_SHADOW, LIGHTING_SHADER_SHADOW_HDR]) {
      expect(code).toContain('@group(2) @binding(0) var<uniform> shadow');
      expect(code).toContain('texture_depth_2d_array');
      expect(code).toContain('sampler_comparison');
      expect(code).toContain('textureSampleCompareLevel');
      expect(code).toContain('cssmSelectCascade');
      expect(code).toContain('shadowFactor * computeDirectionalLight');
    }
  });

  it('LDR/HDR 尾段分叉保持不变', () => {
    expect(LIGHTING_SHADER_SHADOW).toContain('Reinhard');
    expect(LIGHTING_SHADER_SHADOW_HDR).not.toContain('Reinhard');
  });
});

// ── 真实量级的相机（T1 / T6 / T8 / T10 共用）──────────────────────────────────
const DEG = Math.PI / 180;
type V3 = [number, number, number];
const vAdd = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const vScale = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const vDot = (a: readonly number[], b: readonly number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vCross = (a: readonly number[], b: readonly number[]): V3 =>
  [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vNorm = (a: readonly number[]): V3 => vScale(a as V3, 1 / Math.hypot(a[0], a[1], a[2]));

/** 地表附近的一点（经 114° / 纬 30° / 海拔 100 m，未压扁球近似——纯数学用）及其局地坐标架。 */
const SITE: V3 = (() => {
  const lon = 114 * DEG, lat = 30 * DEG, r = 1 + 100 / ES;
  return [r * Math.cos(lat) * Math.cos(lon), r * Math.cos(lat) * Math.sin(lon), r * Math.sin(lat)];
})();
const UP: V3 = vNorm(SITE);
const EAST: V3 = vNorm(vCross([0, 0, 1], UP));
const NORTH: V3 = vCross(UP, EAST);
/** 太阳 → 场景的传播方向：高度角 40°、方位角 150°。 */
const LIGHT_DIR: V3 = vAdd(vScale(vAdd(vScale(EAST, Math.cos(150 * DEG)), vScale(NORTH, Math.sin(150 * DEG))), Math.cos(40 * DEG)), vScale(UP, -Math.sin(40 * DEG)));
const LIGHT_BASIS = computeLightBasis(new Cartesian3(LIGHT_DIR[0], LIGHT_DIR[1], LIGHT_DIR[2]));
const BX: V3 = [LIGHT_BASIS.x.x, LIGHT_BASIS.x.y, LIGHT_BASIS.x.z];
const BY: V3 = [LIGHT_BASIS.y.x, LIGHT_BASIS.y.y, LIGHT_BASIS.y.z];
const BZ: V3 = [LIGHT_BASIS.z.x, LIGHT_BASIS.z.y, LIGHT_BASIS.z.z];

/** 相机：SITE 上方 1000 m、沿 east 下俯 30°，near 1.5 m / far 10 km → 级联 250 m / 1.5 km / 10 km。 */
function ecefCamera(position: V3): Camera {
  const cam = new Camera();
  const fwd = vAdd(vScale(EAST, Math.cos(30 * DEG)), vScale(UP, -Math.sin(30 * DEG)));
  cam.position = new Cartesian3(position[0], position[1], position[2]);
  cam.direction = new Cartesian3(fwd[0], fwd[1], fwd[2]);
  cam.up = new Cartesian3(UP[0], UP[1], UP[2]);
  cam.frustum.fov = Math.PI / 3;
  cam.frustum.aspectRatio = 1.0;
  cam.frustum.near = 1.5 / ES;
  cam.frustum.far = 10000 / ES;
  return cam;
}

describe('ShadowMap.updateFrame（CPU 侧冒烟，无 device）', () => {
  it('随相机远平面自适应分割且不抛错', () => {
    // 仅 updateFrame 使用 context（且不触碰 device）——桩对象足够。
    const shadow = new ShadowMap({} as unknown as Context);
    shadow.enabled = true;
    const cam = makeCamera();
    cam.frustum.near = 100 / ES;   // 100 m
    cam.frustum.far = 8000 / ES;   // 8 km → 覆盖收缩到 8km
    shadow.updateFrame(cam, [
      { direction: [0.5, -0.3, -0.8] } as never,
    ]);
    const ends = shadow.splitEndsMetres;
    expect(ends[0]).toBeGreaterThan(100);
    expect(ends[2]).toBeCloseTo(8000, 0);
    expect(shadow.casterCount).toBe(0);

    const caster = {} as never;
    shadow.addCaster(caster);
    expect(shadow.casterCount).toBe(1);
    expect(shadow.removeCaster(caster)).toBe(true);
    expect(shadow.removeCaster(caster)).toBe(false);
  });

  it('无灯光时不更新不抛错', () => {
    const shadow = new ShadowMap({} as unknown as Context);
    expect(() => shadow.updateFrame(makeCamera(), [])).not.toThrow();
  });
});

// ── T1(b)(c)(d)：世界稳定对齐与两套矩阵 ──────────────────────────────────────

/** 列主序 16 元（f64）矩阵 × vec4。 */
function mul64(m: readonly number[], v: readonly number[]): [number, number, number, number] {
  const o: [number, number, number, number] = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) o[r] += m[c * 4 + r] * v[c];
  }
  return o;
}
/** 列主序 16 元（f64）矩阵乘：(A·B) 的第 c 列 = A × B 的第 c 列。 */
function matMul64(a: readonly number[], b: readonly number[]): number[] {
  const o: number[] = [];
  for (let c = 0; c < 4; c++) o.push(...mul64(a, b.slice(c * 4, c * 4 + 4)));
  return o;
}
/** 与真实值相差不超过 1e-6 的整数判定。 */
const nearInteger = (v: number): boolean => Math.abs(v - Math.round(v)) <= 1e-6;
/** 确定性伪随机（LCG，线性同余发生器）——测试可复现。 */
function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

const CASCADE_ENDS = computeCascadeSplitEnds(1.5, 10000);
const CAMERA_HEIGHT: V3 = vAdd(SITE, vScale(UP, 1000 / ES));

/** 级联 i 在当前相机下的对齐结果，换算成「世界光源坐标 / 网格步长」。 */
function gridCoords(cam: Camera, i: number) {
  const corners: Cartesian3[] = Array.from({ length: 8 }, () => new Cartesian3());
  computeCascadeCorners(cam, (i === 0 ? 0 : CASCADE_ENDS[i - 1]) / ES, CASCADE_ENDS[i] / ES, corners);
  const box = snapCascadeBox(corners, LIGHT_BASIS, MAP);
  const mean: V3 = [0, 0, 0];
  for (const c of corners) { mean[0] += c.x / 8; mean[1] += c.y / 8; mean[2] += c.z / 8; }
  const c = box.center;
  const moved: V3 = [c[0] - mean[0], c[1] - mean[1], c[2] - mean[2]];
  return {
    gridX: box.gridX,
    gridY: box.gridY,
    texelX: box.texelX,
    texelY: box.texelY,
    centerX: vDot(c, BX) / box.gridX,
    centerY: vDot(c, BY) / box.gridY,
    x0: (vDot(c, BX) + box.lxMin) / box.gridX,
    x1: (vDot(c, BX) + box.lxMax) / box.gridX,
    y0: (vDot(c, BY) + box.lyMin) / box.gridY,
    y1: (vDot(c, BY) + box.lyMax) / box.gridY,
    shiftX: vDot(moved, BX),
    shiftY: vDot(moved, BY),
  };
}

/** 外扩后、量化到阶梯**之前**的所需步长（x / y，归一化）：与 snapCascadeBox 的前半段同一套算式。 */
function requiredSteps(corners: Cartesian3[]): { x: number; y: number } {
  const mean: V3 = [0, 0, 0];
  for (const c of corners) { mean[0] += c.x / 8; mean[1] += c.y / 8; mean[2] += c.z / 8; }
  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  for (const c of corners) {
    const d: V3 = [c.x - mean[0], c.y - mean[1], c.z - mean[2]];
    const lx = vDot(d, BX);
    const ly = vDot(d, BY);
    xMin = Math.min(xMin, lx); xMax = Math.max(xMax, lx);
    yMin = Math.min(yMin, ly); yMax = Math.max(yMax, ly);
  }
  return { x: ((xMax - xMin) * 1.1) / MAP, y: ((yMax - yMin) * 1.1) / MAP };
}

/** 把一组角点相对其均值沿光源基 x / y 各缩放 (1 + ex) / (1 + ey)（z 不动）= 只改光源空间的跨度。 */
function scaleSpan(corners: Cartesian3[], ex: number, ey: number): Cartesian3[] {
  const mean: V3 = [0, 0, 0];
  for (const c of corners) { mean[0] += c.x / 8; mean[1] += c.y / 8; mean[2] += c.z / 8; }
  return corners.map((c) => {
    const d: V3 = [c.x - mean[0], c.y - mean[1], c.z - mean[2]];
    const p = vAdd(vAdd(vAdd(vScale(BX, vDot(d, BX) * (1 + ex)), vScale(BY, vDot(d, BY) * (1 + ey))), vScale(BZ, vDot(d, BZ))), mean);
    return new Cartesian3(p[0], p[1], p[2]);
  });
}

describe('T1(b) 世界稳定的纹素对齐（snapCascadeBox）', () => {
  it('三个级联：光源空间中心取整量、世界空间的盒边界都是网格步长的整数倍', () => {
    const cam = ecefCamera(CAMERA_HEIGHT);
    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      const g = gridCoords(cam, i);
      for (const name of ['centerX', 'centerY', 'x0', 'x1', 'y0', 'y1'] as const) {
        expect(nearInteger(g[name]), `级联 ${i} 的 ${name} = ${g[name]}`).toBe(true);
      }
      // 跨度恒为 mapSize 格（上沿 = 下沿 + mapSize 格）；纹素恒等于网格步长
      expect(Math.abs((g.x1 - g.x0) - MAP), `级联 ${i} 的 x 向格数`).toBeLessThan(1e-6);
      expect(Math.abs((g.y1 - g.y0) - MAP), `级联 ${i} 的 y 向格数`).toBeLessThan(1e-6);
      expect(Math.abs(g.texelX / g.gridX - 1), `级联 ${i} 的 texelX / gridX`).toBeLessThan(1e-12);
      expect(Math.abs(g.texelY / g.gridY - 1), `级联 ${i} 的 texelY / gridY`).toBeLessThan(1e-12);
    }
  });

  it('角点全在盒内，且离 x / y 两侧盒边都 ≥ 50 格（上沿比外扩边界短不到 1 格，外扩每侧约 93 格）', () => {
    const cam = ecefCamera(CAMERA_HEIGHT);
    const corners: Cartesian3[] = Array.from({ length: 8 }, () => new Cartesian3());
    let minMargin = Infinity;
    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      computeCascadeCorners(cam, (i === 0 ? 0 : CASCADE_ENDS[i - 1]) / ES, CASCADE_ENDS[i] / ES, corners);
      const box = snapCascadeBox(corners, LIGHT_BASIS, MAP);
      for (const p of corners) {
        const d: V3 = [p.x - box.center[0], p.y - box.center[1], p.z - box.center[2]];
        const lx = vDot(d, BX);
        const ly = vDot(d, BY);
        minMargin = Math.min(
          minMargin,
          (lx - box.lxMin) / box.gridX, (box.lxMax - lx) / box.gridX,
          (ly - box.lyMin) / box.gridY, (box.lyMax - ly) / box.gridY,
        );
      }
    }
    expect(minMargin).toBeGreaterThanOrEqual(50);
  });

  it('相机沿非光轴方向随机平移 37 次（|δ| ≤ 500 m）：网格步长不变，中心与边界只差整数格', () => {
    const cam = ecefCamera(CAMERA_HEIGHT);
    const base = gridCoords(cam, 0);
    const rand = lcg(20261210);
    for (let k = 0; k < 37; k++) {
      // δ 落在光轴的垂直平面内（basis.x / basis.y 张成）→ 角点在光源空间的跨度不变
      const a = (rand() * 2 - 1) * 353;
      const b = (rand() * 2 - 1) * 353;
      const delta: V3 = vAdd(vScale(BX, a / ES), vScale(BY, b / ES));
      cam.position = new Cartesian3(CAMERA_HEIGHT[0] + delta[0], CAMERA_HEIGHT[1] + delta[1], CAMERA_HEIGHT[2] + delta[2]);
      const g = gridCoords(cam, 0);
      expect(Math.abs(g.gridX / base.gridX - 1), `第 ${k} 步的网格步长 x`).toBeLessThan(1e-9);
      expect(Math.abs(g.gridY / base.gridY - 1), `第 ${k} 步的网格步长 y`).toBeLessThan(1e-9);
      // 跨度恒为 mapSize 格：纹素逐位等于网格步长；跨度不随平移变 → 网格步长 / 纹素逐位不变
      //（旧写法两边各自 floor / ceil，纹素 ≠ 网格步长，盒边每跳一格阴影纹素就相对世界滑一点）
      expect(g.texelX, `第 ${k} 步的 texelX`).toBe(g.gridX);
      expect(g.texelY, `第 ${k} 步的 texelY`).toBe(g.gridY);
      expect(g.gridX, `第 ${k} 步的 gridX`).toBe(base.gridX);
      expect(g.gridY, `第 ${k} 步的 gridY`).toBe(base.gridY);
      expect(g.texelX, `第 ${k} 步的 texelX`).toBe(base.texelX);
      for (const name of ['centerX', 'centerY', 'x0', 'x1', 'y0', 'y1'] as const) {
        expect(nearInteger(g[name] - base[name]), `第 ${k} 步的 ${name} 相对起点只差整数格（差 ${g[name] - base[name]}）`).toBe(true);
      }
      // 取整只把中心移动 ≤ 半格
      expect(Math.abs(g.shiftX)).toBeLessThanOrEqual(0.5 * g.gridX * (1 + 1e-9));
      expect(Math.abs(g.shiftY)).toBeLessThanOrEqual(0.5 * g.gridY * (1 + 1e-9));
    }
  });

  // ── 第 2 轮修复 C：网格步长量化到固定阶梯（S4「平移时影子爬动」的真根因）────────
  // 对齐本身成立（级联中心 / 步长 = 整数，误差 7.5e-9），但网格以世界原点为基准、站点离原点约 1.76e7
  // 个纹素：步长只要有 1.3e-8 的相对抖动（相机平移时朝向微旋 4.3e-8 rad/帧 → 视锥切片在光源空间的
  // 跨度微变），固定世界点的相位每帧就漂 0.23 纹素。步长只取阶梯上的值之后，跨度的小扰动不再改变步长。

  it('阶梯 ①：三个级联的网格步长（x / y）都落在固定阶梯上——log2(步长 / 1 米) × 12 是整数', () => {
    const cam = ecefCamera(CAMERA_HEIGHT);
    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      const g = gridCoords(cam, i);
      for (const [axis, step] of [['x', g.gridX], ['y', g.gridY]] as const) {
        const k = Math.log2(step / SHADOW_TEXEL_LADDER_BASE) * SHADOW_TEXEL_LADDER_STEPS;
        expect(Math.abs(k - Math.round(k)), `级联 ${i} ${axis} 向的阶梯级 ${k}`).toBeLessThan(1e-9);
        // 由阶梯级整数逐位重建出同一个步长（基准 × 2^(k / 12)）——步长是阶梯上的值，不是「接近」
        expect(step, `级联 ${i} ${axis} 向的步长`).toBe(SHADOW_TEXEL_LADDER_BASE * 2 ** (Math.round(k) / SHADOW_TEXEL_LADDER_STEPS));
        // 基准是 1 米：级联 0 的步长是分米级、级联 2 是十米级（量级不跑偏）
        expect(step * ES).toBeGreaterThan(i === 0 ? 0.05 : i === 1 ? 0.5 : 2);
        expect(step * ES).toBeLessThan(i === 0 ? 1 : i === 1 ? 5 : 50);
      }
    }
  });

  it('阶梯 ②：视锥切片的跨度做 ±1e-6 的相对扰动 50 次——所需步长每次都变了，阶梯步长逐位不变', () => {
    const corners: Cartesian3[] = Array.from({ length: 8 }, () => new Cartesian3());
    computeCascadeCorners(ecefCamera(CAMERA_HEIGHT), 0, CASCADE_ENDS[0] / ES, corners);
    const base = snapCascadeBox(corners, LIGHT_BASIS, MAP);
    const need0 = requiredSteps(corners);
    const rand = lcg(20261211);
    let maxNeedChange = 0;
    for (let k = 0; k < 50; k++) {
      // x / y 两个跨度各自乘 (1 + ε)，ε ∈ ±1e-6（朝向不变、中心不动）
      const moved = scaleSpan(corners, (rand() * 2 - 1) * 1e-6, (rand() * 2 - 1) * 1e-6);
      const box = snapCascadeBox(moved, LIGHT_BASIS, MAP);
      expect(box.gridX, `第 ${k} 次的 gridX`).toBe(base.gridX);
      expect(box.gridY, `第 ${k} 次的 gridY`).toBe(base.gridY);
      expect(box.texelX, `第 ${k} 次的 texelX`).toBe(box.gridX);
      expect(box.texelY, `第 ${k} 次的 texelY`).toBe(box.gridY);
      // 对照：不经阶梯的所需步长确实跟着跨度变了——「逐位不变」是阶梯的功劳，不是扰动没生效
      const need = requiredSteps(moved);
      expect(need.x, `第 ${k} 次的所需步长 x`).not.toBe(need0.x);
      expect(need.y, `第 ${k} 次的所需步长 y`).not.toBe(need0.y);
      maxNeedChange = Math.max(maxNeedChange, Math.abs(need.x / need0.x - 1), Math.abs(need.y / need0.y - 1));
    }
    expect(maxNeedChange).toBeGreaterThan(5e-7); // 扰动幅度到位（±1e-6 内均匀分布的 50 个样本）
  });

  it('阶梯 ④：步长 ≥ 所需步长（盖住外扩后的范围）且最多大 2^(1/12)——最坏分辨率损失 < 6%；跨度渐变时每次只跳一级', () => {
    const maxRatio = 2 ** (1 / SHADOW_TEXEL_LADDER_STEPS);
    const corners: Cartesian3[] = Array.from({ length: 8 }, () => new Cartesian3());
    let worst = 0;
    let minMargin = Infinity;
    // 12 个相机（视场 / 纵横比 / 远平面 / 俯仰 / 偏航各不相同）× 3 个级联：所需步长扫过多个阶梯区间
    for (let v = 0; v < 12; v++) {
      const cam = ecefCamera(CAMERA_HEIGHT);
      cam.frustum.fov = (40 + 5 * v) * DEG;
      cam.frustum.aspectRatio = [1, 16 / 9, 9 / 16, 2][v % 4];
      cam.frustum.far = (5000 + 500 * v) / ES;
      const pitch = (12 + 6 * v) * DEG;
      const head = vAdd(vScale(EAST, Math.cos((20 * v) * DEG)), vScale(NORTH, Math.sin((20 * v) * DEG)));
      const fwd = vAdd(vScale(head, Math.cos(pitch)), vScale(UP, -Math.sin(pitch)));
      cam.direction = new Cartesian3(fwd[0], fwd[1], fwd[2]);
      const ends = computeCascadeSplitEnds(1.5, 5000 + 500 * v);
      for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
        computeCascadeCorners(cam, (i === 0 ? 0 : ends[i - 1]) / ES, ends[i] / ES, corners);
        const need = requiredSteps(corners);
        const box = snapCascadeBox(corners, LIGHT_BASIS, MAP);
        for (const [axis, step, needStep] of [['x', box.gridX, need.x], ['y', box.gridY, need.y]] as const) {
          const ratio = step / needStep;
          worst = Math.max(worst, ratio);
          expect(ratio, `相机 ${v} 级联 ${i} ${axis} 向：步长 / 所需步长`).toBeGreaterThanOrEqual(1 - 1e-12);
          expect(ratio, `相机 ${v} 级联 ${i} ${axis} 向：步长 / 所需步长`).toBeLessThanOrEqual(maxRatio + 1e-9);
        }
        // 步长变大只会让盒更大：角点仍在盒内，且离盒边仍远（外扩每侧约 93 格）
        for (const p of corners) {
          const d: V3 = [p.x - box.center[0], p.y - box.center[1], p.z - box.center[2]];
          const lx = vDot(d, BX);
          const ly = vDot(d, BY);
          minMargin = Math.min(
            minMargin,
            (lx - box.lxMin) / box.gridX, (box.lxMax - lx) / box.gridX,
            (ly - box.lyMin) / box.gridY, (box.lyMax - ly) / box.gridY,
          );
        }
      }
    }
    expect(worst).toBeGreaterThan(1.02); // 确实扫到了离阶梯上一级很近的所需步长（上界不是空话）
    expect(worst).toBeLessThanOrEqual(maxRatio + 1e-9);
    expect(minMargin).toBeGreaterThanOrEqual(50);

    // 跨度渐变：每步 +0.5%、共 14 步（合计 +7% > 一级的 5.9%）——步长要么不变，要么恰好跳一级
    //（× 2^(1/12)，逐位），不会在两级之间爬
    computeCascadeCorners(ecefCamera(CAMERA_HEIGHT), 0, CASCADE_ENDS[0] / ES, corners);
    let prev = snapCascadeBox(corners, LIGHT_BASIS, MAP).gridX;
    let jumps = 0;
    for (let s = 1; s <= 14; s++) {
      const step = snapCascadeBox(scaleSpan(corners, s * 0.005, 0), LIGHT_BASIS, MAP).gridX;
      if (step !== prev) {
        jumps++;
        expect(step / prev).toBeCloseTo(maxRatio, 12);
        prev = step;
      }
    }
    expect(jumps).toBeGreaterThanOrEqual(1);
    expect(jumps).toBeLessThanOrEqual(2);
  });
});

describe('T1(c)(d) fitLightOrtho v2：double-single 中心与两套矩阵', () => {
  const cam = ecefCamera(CAMERA_HEIGHT);
  const corners: Cartesian3[] = Array.from({ length: 8 }, () => new Cartesian3());
  function fitCascade(i: number): LightOrthoFit {
    computeCascadeCorners(cam, (i === 0 ? 0 : CASCADE_ENDS[i - 1]) / ES, CASCADE_ENDS[i] / ES, corners);
    return fitLightOrtho(corners, LIGHT_BASIS, MAP);
  }

  it('centerHi + centerLo 逐分量精确还原 c′（差 < 1e-15）；rotProj 不带绝对坐标（第 4 列偏移 ≤ 1）', () => {
    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      const fit = fitCascade(i);
      const c = [fit.center.x, fit.center.y, fit.center.z];
      for (let k = 0; k < 3; k++) {
        expect(fit.centerHi[k]).toBe(Math.fround(c[k]));
        expect(Math.abs(fit.centerHi[k] + fit.centerLo[k] - c[k])).toBeLessThan(1e-15);
        // 无平移：光源视图那部分的平移列是 0，乘完正交投影后第 4 列只剩相对 c′ 的小偏移
        expect(Math.abs(fit.rotProj.values[12 + k]), `级联 ${i} rotProj[${12 + k}]`).toBeLessThanOrEqual(1);
        expect(Math.abs(fit.rotProj.values[3])).toBe(0);
        expect(fit.rotProj.values[15]).toBe(1);
      }
    }
  });

  it('viewProjAbs 与 rotProj × T(−c′) 的 f64 复算逐元素相对误差 ≤ 1e-6；线性 3×4 部分逐位相同', () => {
    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      const fit = fitCascade(i);
      const rp: number[] = Array.from(fit.rotProj.values);
      const expected = matMul64(rp, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -fit.center.x, -fit.center.y, -fit.center.z, 1]);
      const got: number[] = Array.from(fit.viewProjAbs.values);
      for (let k = 0; k < 16; k++) {
        if (k < 12) expect(got[k]).toBe(rp[k]); // 列 0–2（线性 3×4 部分）
        expect(Math.abs(got[k] - expected[k]), `级联 ${i} 的 viewProjAbs[${k}]`).toBeLessThanOrEqual(1e-6 * Math.max(Math.abs(expected[k]), 1e-12 * Math.abs(expected[12])));
      }
    }
  });

  it('T1(d) 取整只把中心移动 ≤ 半个纹素；纹素尺寸为正且随级联增大；深度范围有限', () => {
    let previousTexel = 0;
    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      const fit = fitCascade(i);
      const mean: V3 = [0, 0, 0];
      for (const c of corners) { mean[0] += c.x / 8; mean[1] += c.y / 8; mean[2] += c.z / 8; }
      const moved: Vec3 = [fit.center.x - mean[0], fit.center.y - mean[1], fit.center.z - mean[2]];
      expect(Math.abs(vDot(moved, BX))).toBeLessThanOrEqual(0.5 * fit.texelWorld * (1 + 1e-9));
      expect(Math.abs(vDot(moved, BY))).toBeLessThanOrEqual(0.5 * fit.texelWorldY * (1 + 1e-9));
      // z 不对齐：中心沿光轴不移动
      expect(Math.abs(vDot(moved, [LIGHT_BASIS.z.x, LIGHT_BASIS.z.y, LIGHT_BASIS.z.z]))).toBeLessThan(1e-12);
      expect(fit.texelWorld).toBeGreaterThan(previousTexel);
      previousTexel = fit.texelWorld;
      expect(fit.zRange).toBeGreaterThan(0);
      expect(Number.isFinite(fit.zRange)).toBe(true);
    }
  });
});

// ── T6 / T8 / T10：UBO 打包、新缺省与夹取、组 0 的绑定尺寸 ─────────────────────

// node 环境无 WebGPU 全局枚举（ShadowMap.prepare 读 usage 位标志；范式照 shadowCasterCulling.spec）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUTextureUsage ??= { TEXTURE_BINDING: 0x08, COPY_DST: 0x04, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x02 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUBufferUsage ??= {
  MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40,
  COPY_DST: 0x08, COPY_SRC: 0x04, STORAGE: 0x80,
};

interface ShadowInternals {
  _rxData: Float32Array;
  _camData: Float32Array;
  _viewProjs: Matrix4[];
}
const internals = (shadow: ShadowMap): ShadowInternals => shadow as unknown as ShadowInternals;
const floats = (a: ArrayLike<number>): number[] => Array.from(a);

/** 与第③波之前同一套算法的 fitLightOrtho（中心不取整、边界相对中心向外取整、f32 矩阵相乘）。 */
function legacyFitLightOrtho(corners: Cartesian3[], basis: LightBasis, mapSize: number): Matrix4 {
  let cx = 0, cy = 0, cz = 0;
  for (const c of corners) { cx += c.x; cy += c.y; cz += c.z; }
  cx /= 8; cy /= 8; cz /= 8;
  let lxMin = Infinity, lxMax = -Infinity, lyMin = Infinity, lyMax = -Infinity, lzMin = Infinity, lzMax = -Infinity;
  for (const c of corners) {
    const dx = c.x - cx, dy = c.y - cy, dz = c.z - cz;
    const lx = basis.x.x * dx + basis.x.y * dy + basis.x.z * dz;
    const ly = basis.y.x * dx + basis.y.y * dy + basis.y.z * dz;
    const lz = basis.z.x * dx + basis.z.y * dy + basis.z.z * dz;
    if (lx < lxMin) lxMin = lx; if (lx > lxMax) lxMax = lx;
    if (ly < lyMin) lyMin = ly; if (ly > lyMax) lyMax = ly;
    if (lz < lzMin) lzMin = lz; if (lz > lzMax) lzMax = lz;
  }
  const padX = (lxMax - lxMin) * 0.05, padY = (lyMax - lyMin) * 0.05;
  lxMin -= padX; lxMax += padX; lyMin -= padY; lyMax += padY;
  let texelWorld = (lxMax - lxMin) / mapSize;
  lxMin = Math.floor(lxMin / texelWorld) * texelWorld; lxMax = Math.ceil(lxMax / texelWorld) * texelWorld;
  const texelY = (lyMax - lyMin) / mapSize;
  lyMin = Math.floor(lyMin / texelY) * texelY; lyMax = Math.ceil(lyMax / texelY) * texelY;
  texelWorld = (lxMax - lxMin) / mapSize;
  const spanZ = Math.max(lzMax - lzMin, 1e-9);
  const zNear = lzMin - spanZ, zFar = lzMax + spanZ * 0.5;
  const v = new Float32Array(16);
  v[0] = basis.x.x; v[1] = basis.y.x; v[2] = basis.z.x; v[4] = basis.x.y; v[5] = basis.y.y; v[6] = basis.z.y;
  v[8] = basis.x.z; v[9] = basis.y.z; v[10] = basis.z.z; v[15] = 1;
  v[12] = -(basis.x.x * cx + basis.x.y * cy + basis.x.z * cz);
  v[13] = -(basis.y.x * cx + basis.y.y * cy + basis.y.z * cz);
  v[14] = -(basis.z.x * cx + basis.z.y * cy + basis.z.z * cz);
  const wx = lxMax - lxMin, wy = lyMax - lyMin, wz = zFar - zNear;
  const p = new Float32Array(16);
  p[0] = 2 / wx; p[5] = 2 / wy; p[10] = 1 / wz; p[15] = 1;
  p[12] = -(lxMax + lxMin) / wx; p[13] = -(lyMax + lyMin) / wy; p[14] = -zNear / wz;
  return Matrix4.multiply(Matrix4.fromArray(p), Matrix4.fromArray(v), new Matrix4());
}

/** 跑过一次 updateFrame 的 ShadowMap + 三个级联的独立拟合（测试里重算，对照它写了什么）。 */
function packedShadow() {
  const shadow = new ShadowMap({} as unknown as Context);
  shadow.enabled = true;
  const cam = ecefCamera(CAMERA_HEIGHT);
  shadow.updateFrame(cam, [{ direction: [LIGHT_DIR[0], LIGHT_DIR[1], LIGHT_DIR[2]] } as never]);
  const corners: Cartesian3[] = Array.from({ length: 8 }, () => new Cartesian3());
  const fits = CASCADE_ENDS.map((endM, i) => {
    computeCascadeCorners(cam, (i === 0 ? 0 : CASCADE_ENDS[i - 1]) / ES, endM / ES, corners);
    return fitLightOrtho(corners, LIGHT_BASIS, MAP);
  });
  return { shadow, cam, fits, rx: internals(shadow)._rxData, camData: internals(shadow)._camData };
}

describe('T6 接收端 UBO v2：旧字段（@0–@239）取值不变，新字段落在导出的偏移上', () => {
  it('SHADOW_RECEIVER_UBO_SIZE = 512；偏移表；旧字段 = viewProjAbs / 分割 / 纹素 / 参数，同索引同值', () => {
    const o = SHADOW_RECEIVER_OFFSETS;
    expect(SHADOW_RECEIVER_UBO_SIZE).toBe(512);
    expect(o).toEqual({
      cascadeMatrix: 0, splitEnds: 192, texelSizes: 208, params: 224,
      cascadeRotProj: 240, camToCenter: 432, params2: 480, zRanges: 496,
    });
    const { shadow, cam, fits, rx } = packedShadow();
    expect(rx).toHaveLength(SHADOW_RECEIVER_UBO_SIZE / 4);
    const es = Camera.EARTH_SCALE;
    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      // cascadeMatrix：绝对光源 view-proj（与独立拟合的 viewProjAbs 逐位相同）
      expect(floats(rx.subarray(i * 16, i * 16 + 16))).toEqual(floats(fits[i].viewProjAbs.values));
      // cascadeRotProj：无平移的光源矩阵
      expect(floats(rx.subarray(o.cascadeRotProj / 4 + i * 16, o.cascadeRotProj / 4 + (i + 1) * 16))).toEqual(floats(fits[i].rotProj.values));
      // camToCenter：相机 − 级联中心（f64 相减后转 f32），w = slopeBiasTexels（三个级联同值）
      const cc = o.camToCenter / 4 + i * 4;
      expect(rx[cc]).toBe(Math.fround(cam.position.x - fits[i].center.x));
      expect(rx[cc + 1]).toBe(Math.fround(cam.position.y - fits[i].center.y));
      expect(rx[cc + 2]).toBe(Math.fround(cam.position.z - fits[i].center.z));
      expect(rx[cc + 3]).toBe(shadow.slopeBiasTexels);
      // zRanges：每级联 zFar − zNear
      expect(rx[o.zRanges / 4 + i]).toBe(Math.fround(fits[i].zRange));
      expect(rx[o.splitEnds / 4 + i]).toBe(Math.fround(shadow.splitEndsMetres[i] / es));
      expect(rx[o.texelSizes / 4 + i]).toBe(Math.fround(fits[i].texelWorld));
    }
    expect(rx[o.splitEnds / 4 + 3]).toBe(0);
    expect(rx[o.texelSizes / 4 + 3]).toBe(0);
    // params = (enabled, depthBias, normalOffsetScale, mapSize)——UBO 是 f32
    expect(floats(rx.subarray(o.params / 4, o.params / 4 + 4))).toEqual([1, Math.fround(shadow.depthBias), shadow.normalOffsetScale, shadow.mapSize].map(Math.fround));
    expect(rx[o.zRanges / 4 + 3]).toBe(es);
  });

  it('旧字段与新矩阵是同一个盒（至多差一个阶梯级）：跨度比 ∈ [1 − 2 / mapSize, 2^(1/12)]；角点 NDC 差 ≤ (|NDC| + 1) × 5.9% + 2 / mapSize + 2e-3', () => {
    // 第③波之初：差异只来自中心被取整 ≤ 半格、盒边界各向外 ≤ 1 格（合计 ≤ 2 / mapSize）+ f32 矩阵
    // 舍入，界是 2 / mapSize + 2e-3。第 2 轮修复 C 起网格步长向上取整到固定阶梯（每级 +5.9%），盒
    // 可能比「外扩后」的范围大最多 2^(1/12) − 1 = 5.9%：同一个世界点的 NDC 缩小最多 5.9%（|NDC| ≤ 1），
    // 盒中心相对旧盒最多挪跨度的 2.5%（在 NDC 里再占 5.9%）——所以界放宽成 (|NDC| + 1) × 5.9% + 原界
    //（本机位实测：跨度比 x 向 1.001–1.013、y 向 1.048–1.057，角点 NDC 差最大 0.103，旧界 0.0030，
    // 新界被用到 76%–89%）。
    // 阴影本身不受影响：caster 与接收端共用同一矩阵，盒变大只是纹素变粗 ≤ 5.9%。
    const ladder = 2 ** (1 / SHADOW_TEXEL_LADDER_STEPS) - 1;
    expect(ladder).toBeCloseTo(0.0595, 4);
    const cam = ecefCamera(CAMERA_HEIGHT);
    const corners: Cartesian3[] = Array.from({ length: 8 }, () => new Cartesian3());
    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      computeCascadeCorners(cam, (i === 0 ? 0 : CASCADE_ENDS[i - 1]) / ES, CASCADE_ENDS[i] / ES, corners);
      const now = fitLightOrtho(corners, LIGHT_BASIS, MAP).viewProjAbs.values;
      const legacy = legacyFitLightOrtho(corners, LIGHT_BASIS, MAP).values;
      // 跨度（正交投影的 x / y 缩放 = 2 / 跨度）：旧算法 = 外扩后各向外取整 ≤ 1 格（≥ 外扩跨度、
      // ≤ 外扩跨度 + 2 格）；新算法 = 外扩跨度向上取整到阶梯（≥ 外扩跨度、≤ 2^(1/12) × 外扩跨度）
      for (const k of [0, 5] as const) {
        const ratio = legacy[k] / now[k]; // (2 / 旧跨度) / (2 / 新跨度) = 新跨度 / 旧跨度
        expect(ratio, `级联 ${i} 的跨度比 ${k === 0 ? 'x' : 'y'}`).toBeGreaterThanOrEqual(1 - 2 / MAP - 1e-6);
        expect(ratio, `级联 ${i} 的跨度比 ${k === 0 ? 'x' : 'y'}`).toBeLessThanOrEqual(2 ** (1 / SHADOW_TEXEL_LADDER_STEPS) + 1e-6);
      }
      for (const c of corners) {
        const a = project(now, c);
        const b = project(legacy, c);
        for (const k of [0, 1] as const) {
          const bound = (Math.abs(b[k]) + 1) * ladder + 2 / MAP + 2e-3;
          expect(Math.abs(a[k] - b[k]), `级联 ${i} 的 NDC ${'xy'[k]}（界 ${bound.toFixed(5)}）`).toBeLessThanOrEqual(bound);
        }
      }
    }
  });
});

describe('T8 新缺省与夹取（updateFrame 不抛、只作用于写进 UBO 的值）', () => {
  const o = SHADOW_RECEIVER_OFFSETS;
  /** params2 的四个数（UBO 里是 f32）。 */
  const params2 = (shadow: ShadowMap): number[] => floats(internals(shadow)._rxData.subarray(o.params2 / 4, o.params2 / 4 + 4));
  /** 期望值按 f32 比（写进 Float32Array 后的值）。 */
  const f32 = (v: number[]): number[] => v.map(Math.fround);

  it('缺省：depthBiasMeters 0.05、normalOffsetScale 1、filter pcss、softness 0.08、maxRadiusTexels 16、slopeBiasTexels 1.25', () => {
    const shadow = new ShadowMap({} as unknown as Context);
    expect(shadow.depthBiasMeters).toBe(0.05);
    expect(shadow.normalOffsetScale).toBe(1);
    expect(shadow.filter).toBe('pcss');
    expect(shadow.softness).toBe(0.08);
    expect(shadow.maxRadiusTexels).toBe(16);
    // 第 4 轮 D：1 → 1.25（真机太阳 10° 的地面自投影麻点 0.007%–0.017% → 0；接触缝隙代价 ≤ 0.06 纹素）
    expect(shadow.slopeBiasTexels).toBe(1.25);
    expect(shadow.depthBias).toBe(0.0006); // 旧字段不动
    expect(SHADOW_DEFAULTS).toEqual({ depthBiasMeters: 0.05, softness: 0.08, maxRadiusTexels: 16, slopeBiasTexels: 1.25 });
  });

  it('缺省值写进 params2 = (1, 0.08, 16, 0.05)；filter = pcf3x3 → 滤波位 0', () => {
    const { shadow, rx } = packedShadow();
    expect(floats(rx.subarray(o.params2 / 4, o.params2 / 4 + 4))).toEqual(f32([1, 0.08, 16, 0.05]));
    shadow.filter = 'pcf3x3';
    shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never]);
    expect(params2(shadow)).toEqual(f32([0, 0.08, 16, 0.05]));
  });

  it('非法值不抛：非有限 / 越界 → 缺省；filter 的其它字面量 → pcss', () => {
    const { shadow } = packedShadow();
    shadow.softness = NaN;
    shadow.maxRadiusTexels = -3;
    shadow.depthBiasMeters = Number.POSITIVE_INFINITY;
    shadow.filter = 'bogus' as never;
    expect(() => shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never])).not.toThrow();
    expect(params2(shadow)).toEqual(f32([1, 0.08, 16, 0.05]));

    shadow.softness = 2;                 // > 1 → 缺省
    shadow.maxRadiusTexels = 100;        // > 64 → 缺省
    shadow.depthBiasMeters = -0.01;      // < 0 → 缺省
    shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never]);
    expect(params2(shadow)).toEqual(f32([1, 0.08, 16, 0.05]));

    // 区间内的值原样写入（含两端）
    shadow.softness = 0;
    shadow.maxRadiusTexels = 64;
    shadow.depthBiasMeters = 0;
    shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never]);
    expect(params2(shadow)).toEqual([1, 0, 64, 0]);
    shadow.softness = 1;
    shadow.maxRadiusTexels = 1;
    shadow.depthBiasMeters = 100;
    shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never]);
    expect(params2(shadow)).toEqual([1, 1, 1, 100]);

    // slopeBiasTexels 夹 [0, 4]，打包在 camToCenter[ci].w（三个级联同值）；越界 / 非有限 → 缺省 1.25
    const slopeW = (): number[] => [0, 1, 2].map((i) => internals(shadow)._rxData[o.camToCenter / 4 + i * 4 + 3]);
    shadow.slopeBiasTexels = 2.5;
    shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never]);
    expect(slopeW()).toEqual([2.5, 2.5, 2.5]);
    for (const bad of [-1, 5, NaN, Number.POSITIVE_INFINITY]) {
      shadow.slopeBiasTexels = bad;
      expect(() => shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never])).not.toThrow();
      expect(slopeW(), `slopeBiasTexels = ${bad}`).toEqual([1.25, 1.25, 1.25]);
    }
    shadow.slopeBiasTexels = 0; // 区间两端原样写入
    shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never]);
    expect(slopeW()).toEqual([0, 0, 0]);
    shadow.slopeBiasTexels = 4;
    shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never]);
    expect(slopeW()).toEqual([4, 4, 4]);

    // 第③波第 3 轮（A5）：旧字段 depthBias / normalOffsetScale 写 UBO 前同样防护——非有限 / 负数 →
    // 类属性初值（SHADOW_LEGACY_DEFAULTS）；不改用户属性、不抛。原先直接写入：NaN 进 UBO 后海面那份
    // 旧接收端的 offsetPos 成 NaN、阴影全丢。
    const legacy = (): number[] => floats(internals(shadow)._rxData.subarray(o.params / 4, o.params / 4 + 4));
    for (const bad of [-1, NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      shadow.depthBias = bad;
      shadow.normalOffsetScale = bad;
      expect(() => shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never])).not.toThrow();
      expect(legacy(), `depthBias / normalOffsetScale = ${bad}`).toEqual([1, 0.0006, 1, shadow.mapSize].map(Math.fround));
      // 用户设的属性原样保留（只是没写进 UBO）
      expect(shadow.depthBias).toBe(bad);
      expect(shadow.normalOffsetScale).toBe(bad);
    }
    expect(SHADOW_LEGACY_DEFAULTS).toEqual({ depthBias: 0.0006, normalOffsetScale: 1 });
    // 合法值（含 0）照写：合法入参下旧字段逐位不变
    shadow.depthBias = 0.001;
    shadow.normalOffsetScale = 0;
    shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never]);
    expect(legacy()).toEqual([1, 0.001, 0, shadow.mapSize].map(Math.fround));
    shadow.depthBias = 0;
    shadow.normalOffsetScale = 2.5;
    shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never]);
    expect(legacy()).toEqual([1, 0, 2.5, shadow.mapSize].map(Math.fround));
  });
});

/** 记录型桩：抓 createBuffer 的大小、组 0 bind group 的偏移 / 尺寸、writeBuffer 的载荷长度。 */
function recordingHarness() {
  const buffers: { label: string | undefined; size: number }[] = [];
  const bindGroups: { label: string | undefined; offset: number; size: number }[] = [];
  const writes: { label: string | undefined; offset: number; floats: number }[] = [];
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => {
      buffers.push({ label: d.label, size: d.size });
      return { label: d.label, destroy: () => undefined };
    },
    createTexture: () => ({ createView: () => ({}), destroy: () => undefined }),
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBindGroup: (d: GPUBindGroupDescriptor) => {
      const entry = d.entries[0].resource as GPUBufferBinding;
      bindGroups.push({ label: d.label, offset: entry.offset ?? 0, size: entry.size ?? -1 });
      return { label: d.label };
    },
  };
  const encoder = {
    beginRenderPass: () => ({ setPipeline: () => undefined, setBindGroup: () => undefined, end: () => undefined }),
  } as unknown as GPUCommandEncoder;
  const context = {
    device,
    createSampler: () => ({}),
    writeBuffer: (buffer: { label?: string }, offset: number, data: ArrayBufferView) => {
      writes.push({ label: buffer.label, offset, floats: data.byteLength / 4 });
    },
  } as unknown as Context;
  return { context, encoder, buffers, bindGroups, writes };
}

describe('T10 组 0：ShadowView 96 B、步长 256；裁剪视锥用 viewProjAbs', () => {
  it('常量：SHADOW_VIEW_UBO_SIZE = 96；_camData 步长 64 float、每级联前 24 个有值', () => {
    expect(SHADOW_VIEW_UBO_SIZE).toBe(96);
    const { fits, camData } = packedShadow();
    expect(camData).toHaveLength(64 * SHADOW_CASCADE_COUNT);
    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      const base = i * 64;
      expect(floats(camData.subarray(base, base + 16))).toEqual(floats(fits[i].rotProj.values));
      expect(floats(camData.subarray(base + 16, base + 19))).toEqual(fits[i].centerHi);
      expect(camData[base + 19]).toBe(0);
      expect(floats(camData.subarray(base + 20, base + 23))).toEqual(fits[i].centerLo.map(Math.fround));
      expect(camData[base + 23]).toBe(0);
      // 步长的其余部分从不写、保持 0
      expect(floats(camData.subarray(base + 24, base + 64))).toEqual(new Array(40).fill(0));
    }
  });

  it('GPU 资源：级联 UBO 256 × 3、接收端 UBO 512；组 0 bind group 偏移 0 / 256 / 512、size 96', () => {
    const h = recordingHarness();
    const shadow = new ShadowMap(h.context);
    shadow.enabled = true;
    shadow.updateFrame(ecefCamera(CAMERA_HEIGHT), [{ direction: [0, -1, 0] } as never]);
    shadow.addCaster({ show: false } as never); // 不画的 caster：只走资源构建与上传路径
    shadow.execute(h.encoder, () => ({ getBindGroupLayout: () => ({}) }) as unknown as GPURenderPipeline);
    expect(h.buffers).toContainEqual({ label: 'Shadow.CascadeViewProjUBO', size: 256 * SHADOW_CASCADE_COUNT });
    expect(h.buffers).toContainEqual({ label: 'Shadow.ReceiverUBO', size: SHADOW_RECEIVER_UBO_SIZE });
    expect(h.bindGroups.map((b) => [b.label, b.offset, b.size])).toEqual([
      ['Shadow.CascadeBG0', 0, SHADOW_VIEW_UBO_SIZE],
      ['Shadow.CascadeBG1', 256, SHADOW_VIEW_UBO_SIZE],
      ['Shadow.CascadeBG2', 512, SHADOW_VIEW_UBO_SIZE],
    ]);
    // 两块 UBO 每帧整块上传：级联 192 float、接收端 128 float
    expect(h.writes).toEqual([
      { label: 'Shadow.CascadeViewProjUBO', offset: 0, floats: 192 },
      { label: 'Shadow.ReceiverUBO', offset: 0, floats: 128 },
    ]);
  });

  it('裁剪视锥的来源 _viewProjs[i] 就是 fitLightOrtho 的 viewProjAbs（逐位）', () => {
    const { shadow, fits } = packedShadow();
    const viewProjs = internals(shadow)._viewProjs;
    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      expect(floats(viewProjs[i].values)).toEqual(floats(fits[i].viewProjAbs.values));
    }
  });
});

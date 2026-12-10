import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Matrix4 } from '../../src/math/Matrix4';
import { computeLightBasis, fitLightOrtho } from '../../src/shadow/ShadowMap';
import {
  SHADOW_BLOCKER_TAPS,
  SHADOW_CASCADE_BLEND_FRACTION,
  SHADOW_EARTH_SCALE_M,
  SHADOW_PCF_TAPS,
  SHADOW_SLOPE_TAN_CLAMP,
  SHADOW_TEXEL_LADDER_BASE,
  SHADOW_TEXEL_LADDER_STEPS,
  cascadeBlendWeight,
  cssmIgn,
  cssmVogelOffset,
  pcssVisibility,
  shadowCasterClipLegacy,
  shadowCasterClipRel,
  shadowReceiverLookup,
  shadowReceiverRelEye,
  splitDoubleSingle,
} from '../../src/shadow/shadowMath';
import type { Vec3, Vec4 } from '../../src/shadow/shadowMath';

/**
 * shadowMath.spec — 第③波阴影的 CPU 参考与纯数学（设计稿 wave3-shadow.md 的 T2 / T3 / T4）。
 *
 * 大白话：着色器在 GPU 上用 32 位浮点算，坐标又是「地球半径 = 1」的大数附近的小数，小数
 * 位不够用就会出阴影麻点（acne）。这里把着色器的算式在 CPU 上逐步按 f32 重算一遍，量出
 * 「新算式误差多小、旧算式误差多大」——不出浏览器就能钉住精度修复本身。
 *
 * 约定：全部场景放在真实量级的 ECEF 上（经 114° / 纬 30°、海拔 100 m，坐标模长 ≈ 1，
 * 即 640 万米；未压扁球近似——只做纯数学，不走引擎的坐标换算）。
 */

const ES = SHADOW_EARTH_SCALE_M;
const DEG = Math.PI / 180;
const fr = Math.fround;
const MAP = 2048;

// ── 小工具（f64）──────────────────────────────────────────────────────────────
const sub = (a: readonly number[], b: readonly number[]): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: readonly number[], b: readonly number[]): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: readonly number[], s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: readonly number[], b: readonly number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: readonly number[], b: readonly number[]): Vec3 =>
  [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = (a: readonly number[]): Vec3 => scale(a, 1 / Math.hypot(a[0], a[1], a[2]));
const c3 = (a: readonly number[]): Cartesian3 => new Cartesian3(a[0], a[1], a[2]);
const meters = (v: readonly number[]): number => Math.hypot(v[0], v[1], v[2]) * ES;

/** 列主序 16 元矩阵（f64）× vec4。 */
function mul64(m: readonly number[], v: readonly number[]): Vec4 {
  const o: Vec4 = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) o[r] += m[c * 4 + r] * v[c];
  }
  return o;
}
const ndcOf = (c: readonly number[]): Vec3 => [c[0] / c[3], c[1] / c[3], c[2] / c[3]];

/** 地表附近的一点（经度 / 纬度 / 海拔米）。 */
function surfacePoint(lonDeg: number, latDeg: number, heightM: number): Vec3 {
  const lon = lonDeg * DEG;
  const lat = latDeg * DEG;
  const r = 1 + heightM / ES;
  return [r * Math.cos(lat) * Math.cos(lon), r * Math.cos(lat) * Math.sin(lon), r * Math.sin(lat)];
}

/** 该点的局地坐标架：up / east / north（单位向量，f64）。 */
function localFrame(p: readonly number[]) {
  const up = normalize(p);
  const east = normalize(cross([0, 0, 1], up));
  const north = cross(up, east);
  return { up, east, north };
}

/** 太阳 → 场景的传播方向（高度角 / 方位角，局地坐标架）。 */
function sunDirection(f: ReturnType<typeof localFrame>, elevDeg: number, azimDeg: number): Vec3 {
  const el = elevDeg * DEG;
  const az = azimDeg * DEG;
  const flat = add(scale(f.east, Math.cos(az)), scale(f.north, Math.sin(az)));
  return add(scale(flat, Math.cos(el)), scale(f.up, -Math.sin(el)));
}

/** 围绕 center 的轴对齐盒的 8 个角点（半边长：east / north / up，米）。 */
function boxCorners(center: readonly number[], f: ReturnType<typeof localFrame>, e: number, n: number, u: number): Cartesian3[] {
  const out: Cartesian3[] = [];
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        out.push(c3(add(add(add(center, scale(f.east, (sx * e) / ES)), scale(f.north, (sy * n) / ES)), scale(f.up, (sz * u) / ES))));
      }
    }
  }
  return out;
}

// ── 公共场景：级联 0 量级的盒（约 350 m 宽）钉在真实 ECEF 上 ────────────────────
const SITE = surfacePoint(114, 30, 100);
const FRAME = localFrame(SITE);
const LIGHT = sunDirection(FRAME, 35, 210);
const BASIS = computeLightBasis(c3(LIGHT));
const FIT = fitLightOrtho(boxCorners(SITE, FRAME, 150, 150, 40), BASIS, MAP);
const CENTER: Vec3 = [FIT.center.x, FIT.center.y, FIT.center.z];
const ROT_PROJ: number[] = Array.from(FIT.rotProj.values);
const VIEW = { lightRotProj: FIT.rotProj.values, centerHi: FIT.centerHi, centerLo: FIT.centerLo.map(fr) };
const NO_ORIGIN = [0, 0, 0, 0];

/** CPU 参考的裁剪坐标与 f64 真值（rotProj × (真值相对坐标, 1)）相比的 NDC 最大分量误差。 */
function ndcError(clip: readonly number[], truthRel: readonly number[]): number {
  const truth = ndcOf(mul64(ROT_PROJ, [...truthRel, 1]));
  const got = ndcOf(clip);
  return Math.max(...got.map((v, i) => Math.abs(v - truth[i])));
}

describe('常量与 double-single 拆分', () => {
  it('采样数 12 / 22；SHADOW_EARTH_SCALE_M 与 Camera.EARTH_SCALE 同值', () => {
    expect(SHADOW_BLOCKER_TAPS).toBe(12);
    expect(SHADOW_PCF_TAPS).toBe(22);
    expect(SHADOW_EARTH_SCALE_M).toBe(Camera.EARTH_SCALE);
  });

  it('第 2 轮常量：斜率夹取 8、过渡带比例 0.1、纹素阶梯 12 级 / 基准 1 米（与 Camera.EARTH_SCALE 同源）', () => {
    expect(SHADOW_SLOPE_TAN_CLAMP).toBe(8);
    expect(SHADOW_CASCADE_BLEND_FRACTION).toBe(0.1);
    expect(SHADOW_TEXEL_LADDER_STEPS).toBe(12);
    // 基准 = 1 米（归一化）：1 / 基准 就是每归一化单位的米数
    expect(SHADOW_TEXEL_LADDER_BASE).toBe(1 / Camera.EARTH_SCALE);
    expect(SHADOW_TEXEL_LADDER_BASE * ES).toBeCloseTo(1, 12);
    // 相邻两级的步长相差约 5.9%（向上取整到阶梯的最坏分辨率损失）
    expect(2 ** (1 / SHADOW_TEXEL_LADDER_STEPS) - 1).toBeCloseTo(0.0595, 4);
  });

  it('splitDoubleSingle：hi 是最近的 f32，hi + lo 在 f64 里精确还原原值', () => {
    for (const x of [0, 1, -1, 0.1, 6378137.5, -1e-9, SITE[0], SITE[1], SITE[2]]) {
      const [hi, lo] = splitDoubleSingle(x);
      expect(hi).toBe(Math.fround(x));
      expect(hi + lo).toBe(x);
      // 低位不超过半个 f32 刻度（2^-24 × 量级；x = 0 时 lo = 0）
      expect(Math.abs(lo)).toBeLessThanOrEqual(2 ** -24 * Math.abs(x));
    }
  });
});

// ── T2 caster：三条裁剪路径 ────────────────────────────────────────────────────

describe('T2 shadowCasterClipRel（caster 三条裁剪路径的 CPU 参考）：NDC 误差 ≤ 1e-5', () => {
  it('flag = 0 世界坐标图元：绝对坐标顶点 / 平移矩阵 + 零顶点，误差 ≤ 1e-5', () => {
    // 顶点属性就是 f32 绝对坐标（地形 / 影像瓦片的情形），模型矩阵 = 单位阵。
    const w32: Vec3 = SITE.map(fr) as Vec3;
    const identity = Matrix4.IDENTITY.values;
    const errAbs = ndcError(shadowCasterClipRel(w32, { modelMatrix: identity, originHi: NO_ORIGIN, originLo: NO_ORIGIN }, VIEW), sub(w32, CENTER));
    // 平移矩阵 + 零顶点：modelMatrix × (0, 0, 0, 1) 精确等于平移列。
    const translation = Matrix4.fromTranslation(c3(w32)).values;
    const errTr = ndcError(shadowCasterClipRel([0, 0, 0], { modelMatrix: translation, originHi: NO_ORIGIN, originLo: NO_ORIGIN }, VIEW), sub(w32, CENTER));
    expect(errAbs).toBeLessThanOrEqual(1e-5);
    expect(errTr).toBeLessThanOrEqual(1e-5);
  });

  it('flag = 1 origin RTC：顶点相对 RTC 中心，误差 ≤ 1e-5', () => {
    const origin = add(SITE, scale(FRAME.east, 30 / ES));
    // 模型 UBO 里的尾段：hi = fround、lo 上传时再舍入到 f32（Primitive._updateModelUBO 同款）。
    const oHi: Vec3 = origin.map(fr) as Vec3;
    const oLo: Vec3 = sub(origin, oHi).map(fr) as Vec3;
    const local: Vec3 = [fr(5 / ES), fr(-7 / ES), fr(11 / ES)];
    // 真值 = 实际的 RTC 中心（hi + lo）+ 实际的顶点偏移，相对级联中心。
    const truthRel = sub(add(add(oHi, oLo), local), CENTER);
    const clip = shadowCasterClipRel(local, {
      modelMatrix: Matrix4.IDENTITY.values, originHi: [...oHi, 1], originLo: [...oLo, 0],
    }, VIEW);
    expect(ndcError(clip, truthRel)).toBeLessThanOrEqual(1e-5);
  });

  it('flag = 2 矩阵 RTC：3×3 旋转在模型矩阵、平移在尾段，误差 ≤ 1e-5', () => {
    const rot = Matrix4.fromRotationZ(0.7).values;
    const pivot = add(add(SITE, scale(FRAME.east, -40 / ES)), scale(FRAME.north, 25 / ES));
    const tHi: Vec3 = pivot.map(fr) as Vec3;
    const tLo: Vec3 = sub(pivot, tHi).map(fr) as Vec3;
    const local: Vec3 = [fr(3 / ES), fr(-4 / ES), fr(6 / ES)];
    // 真值平移 = hi + lo；真值局部偏移 = 3×3 × local（f64，f32 矩阵元）。
    const localWorld: Vec3 = [0, 1, 2].map((r) => rot[r] * local[0] + rot[4 + r] * local[1] + rot[8 + r] * local[2]) as Vec3;
    const truthRel = sub(add(add(tHi, tLo), localWorld), CENTER);
    const clip = shadowCasterClipRel(local, {
      modelMatrix: rot, originHi: [...tHi, 2], originLo: [...tLo, 0],
    }, VIEW);
    expect(ndcError(clip, truthRel)).toBeLessThanOrEqual(1e-5);
  });
});

describe('T2 旧公式 shadowCasterClipLegacy（绝对坐标 × 带平移矩阵）：误差是纹素量级的噪声，比新公式大四个数量级以上', () => {
  // 旧公式的误差来自 f32 对 O(1e4) 项的舍入，具体大小随位置（舍入运气）浮动——2026-12-10 在本盒
  //（1 NDC ≈ 174 m，纹素 0.17 m）的 9×9 网格上实测：最小 9.5e-5（0.017 m）、中位 7.6e-4
  //（0.13 m ≈ 0.8 纹素）、最大 2.1e-3（0.36 m）。所以按「逐点下限 / 中位数 / 最大值」三档钉。
  const BX: Vec3 = [BASIS.x.x, BASIS.x.y, BASIS.x.z];
  const BY: Vec3 = [BASIS.y.x, BASIS.y.y, BASIS.y.z];
  const halfX = (FIT.texelWorld * MAP) / 2;
  const halfY = (FIT.texelWorldY * MAP) / 2;

  /** 盒内 9×9 网格（光源空间 x / y ∈ [−0.8, 0.8] 个半宽）上的世界坐标点（f32）。 */
  function gridPoints(): Vec3[] {
    const out: Vec3[] = [];
    for (let ix = -4; ix <= 4; ix++) {
      for (let iy = -4; iy <= 4; iy++) {
        out.push(add(add(CENTER, scale(BX, (ix / 5) * halfX)), scale(BY, (iy / 5) * halfY)).map(fr) as Vec3);
      }
    }
    return out;
  }

  it('旧公式逐点 ≥ 5e-5、中位数 ≥ 3e-4、最大 ≥ 1e-3；新公式同一批点全部 ≤ 1e-5', () => {
    const identity = Matrix4.IDENTITY.values;
    const legacyErrs: number[] = [];
    let newMax = 0;
    for (const q32 of gridPoints()) {
      const rel = sub(q32, CENTER);
      legacyErrs.push(ndcError(shadowCasterClipLegacy(q32, { modelMatrix: identity }, FIT.viewProjAbs.values), rel));
      newMax = Math.max(newMax, ndcError(shadowCasterClipRel(q32, { modelMatrix: identity, originHi: NO_ORIGIN, originLo: NO_ORIGIN }, VIEW), rel));
    }
    legacyErrs.sort((a, b) => a - b);
    const median = legacyErrs[Math.floor(legacyErrs.length / 2)];
    expect(legacyErrs[0]).toBeGreaterThanOrEqual(5e-5);
    expect(median).toBeGreaterThanOrEqual(3e-4);
    expect(legacyErrs[legacyErrs.length - 1]).toBeGreaterThanOrEqual(1e-3);
    expect(newMax).toBeLessThanOrEqual(1e-5);
    expect(median / newMax).toBeGreaterThanOrEqual(1e4);
  });
});

// ── T3 receiver：深度 → relEye → 光源查找 ─────────────────────────────────────

const VIEWPORT_W = 1920;
const VIEWPORT_H = 1080;
const FOV = 60 * DEG;
const PIXEL_X = Math.floor(0.37 * VIEWPORT_W) + 0.5;
const PIXEL_Y = Math.floor(0.61 * VIEWPORT_H) + 0.5;

/** 一组接收端场景：相机在地表上方 500 m、下俯 25°；表面点 = 像素中心射线上视深 distM 处。 */
function receiverCase(distM: number, nearM: number, halfM: number) {
  const eye = scale(SITE, 1 + 500 / ES);
  const pitch = 25 * DEG;
  const fwd = add(scale(FRAME.east, Math.cos(pitch)), scale(FRAME.up, -Math.sin(pitch)));
  const right = normalize(cross(fwd, FRAME.up));
  const camUp = cross(right, fwd);
  // 相机 UBO 里的 f32 矩阵（着色器真正读到的）。
  const proj = Matrix4.perspective(FOV, VIEWPORT_W / VIEWPORT_H, nearM / ES, 50000 / ES);
  const view = Matrix4.lookAt(c3(eye), c3(add(eye, fwd)), c3(FRAME.up));

  // 像素中心 → 视空间射线（解析，f64）→ 世界方向（视空间前方向 = fwd）。
  const tanH = Math.tan(FOV / 2);
  const dirCam: Vec3 = [
    ((PIXEL_X / VIEWPORT_W) * 2 - 1) * tanH * (VIEWPORT_W / VIEWPORT_H),
    (1 - (PIXEL_Y / VIEWPORT_H) * 2) * tanH,
    -1,
  ];
  const dirW = normalize(add(add(scale(right, dirCam[0]), scale(camUp, dirCam[1])), scale(fwd, -dirCam[2])));
  const surface = add(eye, scale(dirW, distM / (dot(fwd, dirW) * ES)));

  // 真值深度：与 G-Buffer 同口径（相机相对路径——位置的 f32 平移列不参与）：v = R·(S − eye)，
  // 乘 f32 投影（f64 求值）→ depth32float。
  const viewRot = Array.from(view.values);
  viewRot[12] = 0; viewRot[13] = 0; viewRot[14] = 0;
  const depthS = fr(ndcOf(mul64(Array.from(proj.values), mul64(viewRot, [...sub(surface, eye), 1])))[2]);

  const relEye = shadowReceiverRelEye(PIXEL_X, PIXEL_Y, VIEWPORT_W, VIEWPORT_H, depthS, proj.values, view.values);
  const fit = fitLightOrtho(boxCorners(surface, FRAME, halfM, halfM, halfM), BASIS, MAP);
  const center: Vec3 = [fit.center.x, fit.center.y, fit.center.z];
  return { eye, surface, depthS, relEye, fit, center };
}

describe('T3 shadowReceiverRelEye：深度 → relEye 的位置误差 ≤ 1 cm / 5 cm / 1 m', () => {
  it.each([
    [100, 1.5, 0.01], [1000, 10, 0.05], [9000, 100, 1],
  ] as const)('视深 %s m、near %s m：位置误差 ≤ %s m（实测约 1e-4 / 2e-3 / 4e-3 m）', (distM, nearM, limitM) => {
    const c = receiverCase(distM, nearM, Math.max(distM / 3, 30));
    expect(Number.isFinite(c.depthS)).toBe(true);
    expect(c.depthS).toBeGreaterThan(0);
    expect(c.depthS).toBeLessThan(1);
    const err = meters(sub(add(c.eye, c.relEye), c.surface));
    expect(err).toBeLessThanOrEqual(limitM);
  });

  it('深度纹素取整是主要误差源：同一个像素换用相邻的 depth32float 刻度，位置差随距离平方增长', () => {
    const small = receiverCase(100, 1.5, 30);
    const far = receiverCase(9000, 100, 3000);
    expect(meters(sub(add(small.eye, small.relEye), small.surface))).toBeLessThan(0.001);
    expect(meters(sub(add(far.eye, far.relEye), far.surface))).toBeGreaterThan(0.001);
  });
});

describe('T3 shadowReceiverLookup：relEye → 光源 uv / 参考深度，与 f64 真值一致', () => {
  it.each([
    [100, 1.5, 0.01], [1000, 10, 0.05], [9000, 100, 1],
  ] as const)('视深 %s m：uv 误差 ≤ 0.01 纹素、参考深度误差 ≤ 0.01 m；扣掉法线偏移与偏置后位置误差 ≤ %s m', (distM, nearM, limitM) => {
    const c = receiverCase(distM, nearM, Math.max(distM / 3, 30));
    const texelM = c.fit.texelWorld * ES;
    const zRangeM = c.fit.zRange * ES;
    const camToCenter = sub(c.eye, c.center);
    // 斜率项关掉（slopeBiasTexels = 0）：这条只验几何——偏置就是恒定的 0.05 m；斜率项另有专门用例
    const lookup = shadowReceiverLookup(c.relEye, FRAME.up, camToCenter, c.fit.rotProj.values, c.fit.texelWorld, 1, 0.05, zRangeM, LIGHT, 0);
    expect(lookup.inBounds).toBe(true);

    // 真值：S + normal × 1 纹素（法线偏移）投到光源空间；参考深度再减世界单位偏置。
    const lift = scale(FRAME.up, fr(c.fit.texelWorld));
    const truthClip = ndcOf(mul64(Array.from(c.fit.rotProj.values), [...sub(add(c.surface, lift), c.center), 1]));
    const truthUv: Vec3 = [truthClip[0] * 0.5 + 0.5, 0.5 - 0.5 * truthClip[1], truthClip[2] - 0.05 / zRangeM];
    const uvTexels = Math.hypot(lookup.uv[0] - truthUv[0], lookup.uv[1] - truthUv[1]) * MAP;
    const depthM = Math.abs(lookup.refDepth - truthUv[2]) * zRangeM;
    expect(uvTexels).toBeLessThanOrEqual(0.01);
    expect(depthM).toBeLessThanOrEqual(0.01);

    // 把 uv / 参考深度逆变换回世界（加上被偏置减掉的那段），扣掉法线偏移应回到表面点。
    const inv = Array.from(Matrix4.inverse(c.fit.rotProj, new Matrix4()).values);
    const biased = mul64(inv, [lookup.uv[0] * 2 - 1, 1 - lookup.uv[1] * 2, lookup.refDepth + 0.05 / zRangeM, 1]);
    const back = sub(add(c.center, biased.slice(0, 3)), lift);
    expect(meters(sub(back, c.surface))).toBeLessThanOrEqual(limitM);
  });

  it('接收点在该级联盒之外时 inBounds = false（着色器据此返回「无阴影」）', () => {
    const c = receiverCase(100, 1.5, 30);
    // 把表面点沿光传播方向挪 5 km（远平面之外）
    const far = add(c.surface, scale(LIGHT, 5000 / ES));
    const relFar = sub(far, c.eye);
    const zRangeM = c.fit.zRange * ES;
    const lookup = shadowReceiverLookup(relFar, FRAME.up, sub(c.eye, c.center), c.fit.rotProj.values, c.fit.texelWorld, 1, 0.05, zRangeM, LIGHT, 0);
    expect(lookup.inBounds).toBe(false);
  });
});

// ── T3 单位往返 + 斜率偏置：接收端参考深度，CPU 参考与 WGSL 同一口径 ─────────────

describe('T3 单位往返：zRanges.xyz 归一化、zRanges.w = EARTH_SCALE、params2.w 是米', () => {
  // 光沿 −z 传播（与 FIT 的光源无关：这条只验偏置项的单位，方向取坐标轴好手算）
  const AXIS_LIGHT: Vec3 = [0, 0, -1];
  const zRangeNorm = fr(FIT.zRange);                        // UBO 里的值（f32，归一化）
  const zRangeM = fr(zRangeNorm * SHADOW_EARTH_SCALE_M);    // 着色器：zRange * shadow.zRanges.w
  const surface = add(SITE, scale(FRAME.east, 20 / ES));
  const eye = add(surface, scale(FRAME.up, 100 / ES));
  const relEye = sub(surface, eye);
  const camToCenter = sub(eye, CENTER);
  const lookupAt = (normal: Vec3, depthBiasMeters: number, slopeBiasTexels: number, zRangeMeters: number = zRangeM) =>
    shadowReceiverLookup(relEye, normal, camToCenter, FIT.rotProj.values, FIT.texelWorld, 1, depthBiasMeters, zRangeMeters, AXIS_LIGHT, slopeBiasTexels);

  it('用 fitLightOrtho 真实 zRange（归一化）× EARTH_SCALE 喂 shadowReceiverLookup，refDepth = 着色器公式手算值', () => {
    // 真机首冒烟的反例（2026-12-10）：WGSL 写成 params2.w / zRange（米 ÷ 归一化）→ 参考深度
    // 约 −485 → 全画面无阴影；CPU 参考的 zRangeM 一直是米，所以单测全绿没抓到。
    expect(FIT.zRange * ES).toBeGreaterThan(100);              // 这一级联的深度跨度是几百米量级
    expect(FIT.zRange).toBeLessThan(0.01);                    // 归一化值远小于 1
    const facing: Vec3 = [0, 0, 1];                           // N·L = 1 → tanθ = 0，斜率项不加
    // 偏置 = 0 时 refDepth 就是 proj.z（f32 减 0 不变）
    const projZ = lookupAt(facing, 0, 0).refDepth;
    const biased = lookupAt(facing, 0.05, 1).refDepth;
    // 手算，照 WGSL 的运算顺序逐步 f32：proj.z − depthBiasMeters / (zRangeNorm × EARTH_SCALE)
    const hand = fr(projZ - fr(fr(0.05) / fr(fr(zRangeNorm) * fr(SHADOW_EARTH_SCALE_M))));
    expect(Math.abs(biased - hand)).toBeLessThanOrEqual(1e-9 * Math.abs(hand));

    // 偏置换回米：ΔrefDepth × 该级联的米数跨度 = 0.05 m（f32 差分的舍入 < 0.2%）
    const biasMeters = (projZ - biased) * zRangeM;
    expect(Math.abs(biasMeters - 0.05) / 0.05).toBeLessThan(2e-3);
    expect(biased).toBeLessThan(projZ); // 偏置把参考深度往后挪（更容易被照亮）

    // 反例：把归一化的 zRange 当米数传进去 → 偏置项 0.05 / 1e-4 量级 → 参考深度是几百的负数
    const wrongUnit = lookupAt(facing, 0.05, 1, zRangeNorm).refDepth;
    expect(wrongUnit).toBeLessThan(-1);
  });

  it('斜率项一起纳入：N·L = 0.6 → biasM = 0.05 + 纹素米数 × 1.333，refDepth = f64 手算值（相对误差 < 1e-6）', () => {
    const tilted: Vec3 = [0.8, 0, 0.6];
    const projZ = lookupAt(tilted, 0, 0).refDepth;
    const r = lookupAt(tilted, 0.05, 1);
    // f64 手算：tanθ = 0.8 / 0.6；biasM = 0.05 + texelWorld × EARTH_SCALE × tanθ；除以 zRangeNorm × EARTH_SCALE
    const tanTheta = Math.sqrt(1 - 0.36) / 0.6;
    const expected = projZ - (0.05 + FIT.texelWorld * ES * tanTheta) / (FIT.zRange * ES);
    expect(Math.abs(r.refDepth - expected)).toBeLessThanOrEqual(1e-6 * Math.abs(expected));
    expect(Math.abs(r.biasM - (0.05 + FIT.texelWorld * ES * tanTheta))).toBeLessThan(1e-6);
  });
});

describe('T3 斜率缩放偏置：biasM = depthBiasMeters + 纹素米数 × slopeBiasTexels × tanθ（tanθ 夹到 8）', () => {
  const AXIS_LIGHT: Vec3 = [0, 0, -1];
  const zRangeM = fr(fr(FIT.zRange) * SHADOW_EARTH_SCALE_M);
  const texelM = fr(FIT.texelWorld * ES);
  const surface = add(SITE, scale(FRAME.east, 20 / ES));
  const eye = add(surface, scale(FRAME.up, 100 / ES));
  const relEye = sub(surface, eye);
  const camToCenter = sub(eye, CENTER);
  const lookupAt = (normal: Vec3, depthBiasMeters: number, slopeBiasTexels: number) =>
    shadowReceiverLookup(relEye, normal, camToCenter, FIT.rotProj.values, FIT.texelWorld, 1, depthBiasMeters, zRangeM, AXIS_LIGHT, slopeBiasTexels);

  // 手算：tanθ = sqrt(1 − N·L²) / max(N·L, 0.1)，夹到 8；biasM = 0.05 + texelM × 1 × tanθ
  it.each([
    [1, 0],        // 正对光：tanθ = 0，不加偏置
    [0.54, 1.5586], // 0.841663 / 0.54：真机上出规则点阵的那个斜率（盒西面）→ 纹素 0.17 m × 1.56 ≈ 0.27 m
    [0.05, 8],     // 掠射：0.998749 / max(0.05, 0.1) = 9.99 → 夹到 8
    [0, 8],        // 背光（N·L = 0）：1 / 0.1 = 10 → 夹到 8
  ] as const)('N·L = %s：tanθ = %s', (ndotL, tanTheta) => {
    const normal: Vec3 = [Math.sqrt(1 - ndotL * ndotL), 0, ndotL];
    const projZ = lookupAt(normal, 0, 0).refDepth;
    const r = lookupAt(normal, 0.05, 1);
    // 表里的 tanθ 是四位小数的手算值；biasM 的期望用未舍入的公式值（f32 噪声 < 1e-6）
    const tanExact = Math.min(Math.sqrt(1 - ndotL * ndotL) / Math.max(ndotL, 0.1), SHADOW_SLOPE_TAN_CLAMP);
    expect(tanExact).toBeCloseTo(tanTheta, 4);
    const expectedBiasM = 0.05 + texelM * tanExact;
    expect(Math.abs(r.biasM - expectedBiasM) / expectedBiasM, 'biasM（米）').toBeLessThan(1e-6);
    expect((r.biasM - fr(0.05)) / texelM, '反推的 tanθ').toBeCloseTo(tanTheta, 3);
    // refDepth = proj.z − biasM / zRangeM（同一运算顺序，逐位成立）
    expect(r.refDepth).toBe(fr(projZ - fr(r.biasM / zRangeM)));
    // 关掉斜率项就回到恒定偏置；斜率倍数按比例放大
    expect(lookupAt(normal, 0.05, 0).biasM).toBe(fr(0.05));
    const doubled = lookupAt(normal, 0.05, 2).biasM;
    expect(Math.abs(doubled - (0.05 + 2 * texelM * tanExact))).toBeLessThan(1e-6);
  });

  // 第 2 轮修复 A（夹取 3 → 8）的两条边界用例。手算（本盒 FIT 的纹素 texelM = 0.176777 m）：
  //   N·L = 0.125：tanθ = sqrt(1 − 0.125²) / 0.125 = 0.992157 / 0.125 = 7.9372 < 8 → 不夹
  //                biasM = 0.05 + 0.176777 × 7.9372 = 1.4531 m（旧夹取 3 时只有 0.05 + 0.5303 = 0.5803 m）
  //   N·L = 0.05 ：tanθ = 0.998749 / max(0.05, 0.1) = 9.9875（分母有 0.1 的下限；不设下限是 19.97）
  //                → 夹到 8
  //                biasM = 0.05 + 0.176777 × 8 = 1.4642 m（旧夹取 3 时 0.5803 m）
  // 真机的量级：太阳 10°（tanθ = 5.67）时双线性 PCF 需要约 1.0 × 纹素 × tanθ，旧上限 3 把偏置压到
  // 0.05 + 3 × 纹素 → 开阔地面出条纹；新上限 8 之内偏置跟着 tanθ 走。
  it.each([
    [0.125, 7.9372, false, 1.4531], // 不夹
    [0.05, 8, true, 1.4642],        // 夹到 8
  ] as const)('N·L = %s：tanθ = %s（夹到上限 = %s），biasM 手算 = %s m', (ndotL, tanTheta, clamped, biasMHand) => {
    const normal: Vec3 = [Math.sqrt(1 - ndotL * ndotL), 0, ndotL];
    const raw = Math.sqrt(1 - ndotL * ndotL) / Math.max(ndotL, 0.1);
    expect(Math.min(raw, SHADOW_SLOPE_TAN_CLAMP) === raw).toBe(!clamped);
    const r = lookupAt(normal, 0.05, 1);
    // 手算值对得上（f32 噪声 < 0.01%）
    expect(Math.abs(r.biasM - biasMHand) / biasMHand, 'biasM（米）').toBeLessThan(1e-4);
    expect((r.biasM - fr(0.05)) / texelM, '反推的 tanθ').toBeCloseTo(tanTheta, 3);
    // 两条都超出了旧上限 3 能给的偏置——这正是修复 A 的目的
    expect(r.biasM).toBeGreaterThan(0.05 + texelM * 3);
    // N·L = 0（背光，法线垂直于光）：tanθ = 1 / 0.1 = 10 → 夹到 8。夹到上限的那条与它偏置逐位相同
    //（N·L 再小偏置也不再涨）；没夹的那条比它小
    const backLit: Vec3 = [1, 0, 0];
    if (clamped) {
      expect(lookupAt(backLit, 0.05, 1).biasM).toBe(r.biasM);
    } else {
      expect(lookupAt(backLit, 0.05, 1).biasM).toBeGreaterThan(r.biasM);
    }
  });

  it('fitLightOrtho.lightDir = 光源基的 z 轴；着色器从 cascadeRotProj 第 3 行（[列][2]）取出的也是它', () => {
    const want = normalize([BASIS.z.x, BASIS.z.y, BASIS.z.z]);
    expect([FIT.lightDir.x, FIT.lightDir.y, FIT.lightDir.z]).toEqual([BASIS.z.x, BASIS.z.y, BASIS.z.z]);
    // WGSL：cascadeRotProj[ci][0][2] / [1][2] / [2][2] = 列主序 values[2] / values[6] / values[10]
    const rp = FIT.rotProj.values;
    const rowLen = Math.hypot(rp[2], rp[6], rp[10]);
    for (let k = 0; k < 3; k++) expect(Math.abs(rp[2 + 4 * k] / rowLen - want[k]), `lightZ[${k}]`).toBeLessThan(1e-6);
    // 反例：误取第 3 列（values[8..10] = 基向量的 z 分量）不是光传播方向
    const colLen = Math.hypot(rp[8], rp[9], rp[10]);
    const dotWithWant = (rp[8] * want[0] + rp[9] * want[1] + rp[10] * want[2]) / colLen;
    expect(Math.abs(dotWithWant)).toBeLessThan(0.99);
  });
});

// ── T3 级联过渡混合：外层混合权重（WGSL cssmShadowFactor）────────────────────────

describe('T3 级联过渡混合：cascadeBlendWeight = smoothstep(视距在过渡带内的比例)，带 = 级联跨度 × 0.1', () => {
  // 归一化单位（米 / ES）：缺省分割 250 m / 1.5 km / 10 km（与 WGSL 的 shadow.splitEnds 同单位）
  const ENDS = [250 / ES, 1500 / ES, 10000 / ES] as const;
  /** 级联 ci 的过渡带宽度（米）：跨度（远边界 − 近边界）× 比例。 */
  const bandM = (ci: 0 | 1 | 2): number => {
    const near = ci === 0 ? 0 : ENDS[ci - 1];
    return (ENDS[ci] - near) * SHADOW_CASCADE_BLEND_FRACTION * ES;
  };

  it.each([0, 1, 2] as const)('级联 %s：带起点 0、带末端 1、中点 0.5；带内 11 个采样点单调不减', (ci) => {
    const start = ENDS[ci] - bandM(ci) / ES;
    expect(cascadeBlendWeight(start, ci, ENDS)).toBe(0);
    expect(cascadeBlendWeight(ENDS[ci], ci, ENDS)).toBeCloseTo(1, 12);
    expect(cascadeBlendWeight(start + bandM(ci) / ES / 2, ci, ENDS)).toBeCloseTo(0.5, 12);
    let prev = -1;
    for (let k = 0; k <= 10; k++) {
      const w = cascadeBlendWeight(start + (bandM(ci) / ES) * (k / 10), ci, ENDS);
      expect(w, `带内第 ${k} / 10 个采样点`).toBeGreaterThanOrEqual(prev);
      expect(w).toBeGreaterThanOrEqual(0);
      expect(w).toBeLessThanOrEqual(1);
      prev = w;
    }
    // 是 smoothstep 而不是线性：t = 0.2 / 0.8 处是 0.104 / 0.896（线性是 0.2 / 0.8），两端导数为 0
    expect(cascadeBlendWeight(start + (bandM(ci) / ES) * 0.2, ci, ENDS)).toBeCloseTo(0.104, 6);
    expect(cascadeBlendWeight(start + (bandM(ci) / ES) * 0.8, ci, ENDS)).toBeCloseTo(0.896, 6);
  });

  it('带外权重 0（只采本级联、不多花采样）：带起点之前恒 0，包括级联 0 的视距 0', () => {
    for (const ci of [0, 1, 2] as const) {
      const start = ENDS[ci] - bandM(ci) / ES;
      expect(cascadeBlendWeight(0, ci, ENDS), `级联 ${ci} 视距 0`).toBe(0);
      expect(cascadeBlendWeight(start - 1e-9 / ES, ci, ENDS), `级联 ${ci} 带起点前 1 nm`).toBe(0);
      expect(cascadeBlendWeight(start - bandM(ci) / ES, ci, ENDS), `级联 ${ci} 带前一个带宽处`).toBe(0);
    }
  });

  it('最后一个级联同样适用：远边界处权重 1 = 淡出到全亮，再往外保持 1；过渡带的位置（米）', () => {
    expect(cascadeBlendWeight(ENDS[2], 2, ENDS)).toBeCloseTo(1, 12);
    expect(cascadeBlendWeight(ENDS[2] + 1 / ES, 2, ENDS)).toBeCloseTo(1, 12);
    // 带按本级联跨度算：级联 0 跨度 250 m → 25 m；级联 1 跨度 1500 − 250 = 1250 m → 125 m；
    // 级联 2 跨度 10000 − 1500 = 8500 m → 850 m
    expect(bandM(0)).toBeCloseTo(25, 9);
    expect(bandM(1)).toBeCloseTo(125, 9);
    expect(bandM(2)).toBeCloseTo(850, 9);
  });

  it('带按传入的 splitEnds 算（不写死）：far = 4 km 的分割 100 m / 800 m / 4 km', () => {
    const ends = [100 / ES, 800 / ES, 4000 / ES] as const;
    // 级联 0：跨度 100 m → 带 90–100 m；级联 1：跨度 700 m → 带 730–800 m；级联 2：跨度 3200 m → 带 3.68–4 km
    expect(cascadeBlendWeight(90 / ES, 0, ends)).toBe(0);
    expect(cascadeBlendWeight(95 / ES, 0, ends)).toBeCloseTo(0.5, 12);
    expect(cascadeBlendWeight(100 / ES, 0, ends)).toBeCloseTo(1, 12);
    expect(cascadeBlendWeight(765 / ES, 1, ends)).toBeCloseTo(0.5, 12);
    expect(cascadeBlendWeight(3840 / ES, 2, ends)).toBeCloseTo(0.5, 12);
  });
});

describe('T3 pcssVisibility 的 zRangeM 同样是米：与 shadowReceiverLookup 的口径互为逆运算', () => {
  it('深度差 × zRangeM = 米', () => {
    const zRangeNorm = fr(FIT.zRange);
    const zRangeM = fr(zRangeNorm * SHADOW_EARTH_SCALE_M);
    const texelM = fr(FIT.texelWorld * ES);
    // 遮挡体比接收点近 1 m / 1.2 m（深度差 = 米 / zRangeM）：平均近 1.1 m；softness = 1 →
    // 半影 = clamp(1.1 m, 1 纹素, 16 纹素) = 1.1 m（本盒纹素 0.17 m，在区间内）
    const r = pcssVisibility([0.6 - 1 / zRangeM, 0.6 - 1.2 / zRangeM], 0.6, 1, texelM, zRangeM, 16, MAP);
    const expectedM = Math.min(Math.max(1.1, texelM), 16 * texelM);
    expect(expectedM).toBe(1.1); // 前提成立：没有被夹取（否则下面的等式没有区分力）
    expect(r.hasBlocker).toBe(true);
    expect(Math.abs(r.penumbraHalfM - expectedM) / expectedM).toBeLessThan(1e-9);
  });
});

// ── T4 PCSS 参考 ──────────────────────────────────────────────────────────────

describe('T4 PCSS 参考：Vogel 盘、IGN、半影夹取', () => {
  it.each([SHADOW_BLOCKER_TAPS, SHADOW_PCF_TAPS])('cssmVogelOffset 的 %s 个采样点全在单位圆内，半径均值 ≈ 2/3（sqrt 分布）', (n) => {
    const radii = Array.from({ length: n }, (_, i) => cssmVogelOffset(i, n, 0.3))
      .map((p) => Math.hypot(p[0], p[1]));
    for (const r of radii) expect(r).toBeLessThan(1);
    const mean = radii.reduce((a, b) => a + b, 0) / n;
    // sqrt 均匀分布的半径均值 = ∫√t dt = 2/3；有限采样数下与 2/3 相差 < 0.01
    expect(Math.abs(mean - 2 / 3)).toBeLessThan(0.01);
  });

  it('旋转不改变半径，只把方位角整体转 rot', () => {
    const rot = 1.234;
    for (let i = 0; i < SHADOW_PCF_TAPS; i++) {
      const a = cssmVogelOffset(i, SHADOW_PCF_TAPS, 0);
      const b = cssmVogelOffset(i, SHADOW_PCF_TAPS, rot);
      expect(Math.hypot(b[0], b[1])).toBeCloseTo(Math.hypot(a[0], a[1]), 12);
      const angleA = Math.atan2(a[1], a[0]);
      const angleB = Math.atan2(b[1], b[0]);
      const delta = angleB - angleA - rot;
      // 方位差 − rot 是 2π 的整数倍（三角函数的 f64 舍入内）
      const wrapped = delta - 2 * Math.PI * Math.round(delta / (2 * Math.PI));
      expect(Math.abs(wrapped)).toBeLessThan(1e-9);
    }
  });

  it('cssmIgn 落在 [0, 1)：同一像素恒定、不同像素不同', () => {
    let distinct = new Set<number>();
    for (let y = 0; y < 60; y++) {
      for (let x = 0; x < 100; x++) {
        const v = cssmIgn(x + 0.5, y + 0.5);
        expect(v).toBeGreaterThanOrEqual(0);
        expect(v).toBeLessThan(1);
        expect(cssmIgn(x + 0.5, y + 0.5)).toBe(v);
        distinct = distinct.add(v);
      }
    }
    expect(distinct.size).toBeGreaterThan(500);
  });

  it('pcssVisibility：没有遮挡体 → 走 fallback 退路（半影为 0）；半影夹在 [1 纹素, maxRadiusTexels × 纹素]', () => {
    const texelM = 0.24;
    const zRangeM = 600;
    // 搜索半径内没有比参考深度更近的采样
    const lit = pcssVisibility([0.9, 0.95, 0.8], 0.8, 0.08, texelM, zRangeM, 16, MAP);
    expect(lit).toEqual({ penumbraHalfM: 0, radiusTexels: 0, radiusUV: 0, hasBlocker: false, fallback: 'center-compare' });
    // 接收点紧贴遮挡体：半影 = 1 纹素（下限）
    const contact = pcssVisibility([0.799, 0.7995], 0.8, 0.08, texelM, zRangeM, 16, MAP);
    expect(contact.hasBlocker).toBe(true);
    expect(contact.penumbraHalfM).toBeCloseTo(texelM, 12);
    expect(contact.radiusTexels).toBeCloseTo(1, 12);
    expect(contact.radiusUV).toBeCloseTo(1 / MAP, 12);
    // 遮挡体很远：半影 = maxRadiusTexels × 纹素（上限）
    const far = pcssVisibility([0.5, 0.6], 0.8, 0.08, texelM, zRangeM, 16, MAP);
    expect(far.hasBlocker).toBe(true);
    expect(far.penumbraHalfM).toBeCloseTo(16 * texelM, 12);
    expect(far.radiusTexels).toBeCloseTo(16, 12);
    expect(far.radiusUV).toBeCloseTo(16 / MAP, 12);
  });

  it('第 4 轮 E：没有遮挡体 → fallback = center-compare，而不是可见度 1（影边 / 影尖处搜索点可能全落在亮纹素上）', () => {
    const texelM = 0.24;
    const zRangeM = 600;
    // 搜索盘上的读数都不比参考深度近：旧逻辑在这一步直接返回全亮 1.0，把处在影里的个别像素点亮
    //（2026-12-10 真机：250 m 级联边界行的孤立全亮像素）。现在只说明「走中心点单次比较」这条退路。
    const lit = pcssVisibility([0.9, 0.95, 0.8, 0.82, 0.99], 0.8, 0.08, texelM, zRangeM, 16, MAP);
    expect(lit.hasBlocker).toBe(false);
    expect(lit.fallback).toBe('center-compare');
    // 返回值里没有「可见度」这一项：可见度由真机深度图在中心点的比较决定，CPU 参考不替它判全亮
    expect(Object.keys(lit).sort()).toEqual(['fallback', 'hasBlocker', 'penumbraHalfM', 'radiusTexels', 'radiusUV']);
    expect(lit.penumbraHalfM).toBe(0);
    expect(lit.radiusTexels).toBe(0);
    expect(lit.radiusUV).toBe(0);
    // 一个搜索采样都没有：同一条退路
    expect(pcssVisibility([], 0.8, 0.08, texelM, zRangeM, 16, MAP)).toEqual(lit);
    // 搜到遮挡体：不走退路（fallback = null），走「半影宽度 + PCF」
    for (const blockers of [[0.799], [0.5, 0.6], [0.7, 0.74, 0.78]]) {
      const r = pcssVisibility(blockers, 0.8, 0.08, texelM, zRangeM, 16, MAP);
      expect(r.hasBlocker, `${blockers}`).toBe(true);
      expect(r.fallback, `${blockers}`).toBeNull();
      expect(r.radiusUV, `${blockers}`).toBeGreaterThan(0);
    }
  });

  it('pcssVisibility：中间区间不被夹取时，半影 = softness × (参考深度 − 平均遮挡体深度) × zRangeM', () => {
    const texelM = 0.24;
    const zRangeM = 600;
    const refDepth = 0.8;
    const blockers = [0.7, 0.74, 0.78];
    const avg = blockers.reduce((a, b) => a + b, 0) / blockers.length;
    const expected = 0.08 * (refDepth - avg) * zRangeM; // = 2.88 m，在 [0.24, 3.84] 内
    const r = pcssVisibility(blockers, refDepth, 0.08, texelM, zRangeM, 16, MAP);
    expect(r.hasBlocker).toBe(true);
    expect(r.penumbraHalfM).toBeCloseTo(expected, 12);
    expect(r.radiusTexels).toBeCloseTo(expected / texelM, 12);
    expect(r.radiusUV).toBeCloseTo(expected / texelM / MAP, 12);
    // 不比参考深度近的采样不算遮挡体（≥ refDepth 的被忽略）
    const mixed = pcssVisibility([...blockers, 0.85, 0.99], refDepth, 0.08, texelM, zRangeM, 16, MAP);
    expect(mixed.penumbraHalfM).toBeCloseTo(expected, 12);
  });
});

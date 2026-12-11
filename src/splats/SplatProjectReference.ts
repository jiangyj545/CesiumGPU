// SplatProjectReference：EWA 投影的 JS 参考实现（波 1B Task 9）。
// 算式对照 sparkjsdev/radix（MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.）的 TSL 实现
// 写成 JS 参考实现（本仓参考副本在 .omc/tmp/radix）。它是 Task 10 WGSL 投影内核的「标准答案」：
// Task 18 网真机探针把 GPU 输出与本实现逐一对照。算式照设计稿 §4.5 的 8 步：
// p_rel = A·p + offsetM → Σ = M·Mᵀ（M = R·diag(s)）→ Σ' = A·Σ·Aᵀ → 视空间（view 旋转部分）→
// 雅可比 → 低通补偿（det₀ 在加 blur 之前算）→ 椭圆界（特征值 + 特征向量角）→ 球谐 → 编码。
// 剔除顺序：非有限 → α → 零尺度 → 视空间深度 → 裁剪 z → clipXY → 协方差有限 → det > 0
// → 补偿后 α ≥ minAlpha → minPixelRadius。全程米制；ndcZMin = 0（WebGPU 深度约定）。
// 与 Radix 的口径差异：深度/距离用米制（Radix 归一化 ECEF）；未移植的 Radix 特性有 LoD 拉伸、
// preBlurAmount、minContribution、景深（缺省参数下均不生效）。SH 方向照 Radix/INRIA：
// dir = normalize(ainv·normalize(p_rel))（相机→高斯；A⁻¹ 回数据系）。

import type { SplatShDegree } from './SplatData';
import { splatSortKey, splatInvalidKey, type SplatSortBits } from './SplatSortKeys';
import {
  encodeNdc,
  encodeDepth20,
  encodeAngle12,
  encodeExtRgb,
  encodeOpacity8,
  encodeLogScale12,
  type SplatWords,
} from './SplatWords';
import type { SplatParams } from './SplatParams';

/** 球谐系数计数（不含直流项）：0–4 阶 → 0/3/8/15/24 个基函数。出处 radix sh.ts:58。 */
const SH_COEFFICIENTS = [0, 3, 8, 15, 24] as const;

/** WebGPU NDC z 判据：近面 → 0。 */
const NDC_Z_MIN = 0;
/** NDC 贴图 range：z ∈ [0, 1]、xy ∈ [−1, 1] → clipXY 判据的分母乘 2。 */
const NDC_RANGE = 2;

/** 投影输入。矩阵 16 元素列主序；a / ainv 是 3×3 行主序；statics 是 16 字段 statics。 */
export interface SplatProjectionInput {
  statics: ArrayLike<number>;
  shRest: ArrayLike<number> | null;
  shDegree: SplatShDegree;
  a: readonly number[];
  ainv: readonly number[];
  offsetM: readonly [number, number, number];
  view: readonly number[];
  proj: readonly number[];
  viewRotProj: readonly number[];
  /**
   * 裁剪坐标的长度单位换算（裁定 B1/R27）：计算 clip 时 p_rel 先乘它。引擎用归一化 ECEF 单位
   * （取 1/米制尺度），米制测试口径取 1。雅可比与深度仍用米制，不受它影响。
   */
  invEarthScale: number;
  viewport: readonly [number, number];
  params: SplatParams;
}

/** 投影结果：words = null 表示剔除（键无效）。 */
export interface SplatProjectionResult {
  words: SplatWords | null;
  key: number;
  distance: number;
}

/**
 * 24 个球谐基函数（不含直流项），常量照 [radix] src/core/sh.ts:498-532。下标 = 系数序号
 * （直流项之外的序号）。dir 是数据坐标系的单位方向。写满 out[0..23] 并返回 out。
 */
export function shBasis(dir: [number, number, number], out: Float64Array): Float64Array {
  const [x, y, z] = dir;
  out[0] = -0.4886025 * y;
  out[1] = 0.4886025 * z;
  out[2] = -0.4886025 * x;
  out[3] = 1.0925484 * x * y;
  out[4] = -1.0925484 * y * z;
  out[5] = 0.3153916 * (2 * z * z - x * x - y * y);
  out[6] = -1.0925484 * x * z;
  out[7] = 0.5462742 * (x * x - y * y);
  out[8] = -0.5900436 * y * (3 * x * x - y * y);
  out[9] = 2.8906114 * x * y * z;
  out[10] = -0.4570458 * y * (4 * z * z - x * x - y * y);
  out[11] = 0.3731763 * z * (2 * z * z - 3 * x * x - 3 * y * y);
  out[12] = -0.4570458 * x * (4 * z * z - x * x - y * y);
  out[13] = 1.4453057 * z * (x * x - y * y);
  out[14] = -0.5900436 * x * (x * x - 3 * y * y);
  out[15] = 2.5033429 * x * y * (x * x - y * y);
  out[16] = -1.7701308 * y * z * (3 * x * x - y * y);
  out[17] = 0.9461747 * x * y * (7 * z * z - 1);
  out[18] = -0.6690465 * y * z * (7 * z * z - 3);
  out[19] = 0.1057855 * (z * z * (35 * z * z - 30) + 3);
  out[20] = -0.6690465 * x * z * (7 * z * z - 3);
  out[21] = 0.4730873 * (x * x - y * y) * (7 * z * z - 1);
  out[22] = -1.7701308 * x * z * (x * x - 3 * y * y);
  out[23] = 0.6258357 * (x * x * (x * x - 3 * y * y) - y * y * (3 * x * x - y * y));
  return out;
}

/** 3×3 行主序矩阵乘向量。 */
function mat3MulVec(m: readonly number[], v: readonly number[]): [number, number, number] {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}

/** 3×3 行主序矩阵乘法。 */
function mat3Mul(a: readonly number[], b: readonly number[]): number[] {
  const out: number[] = [];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out.push(a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]);
    }
  }
  return out;
}

/** 3×3 行主序转置。 */
function mat3Transpose(m: readonly number[]): number[] {
  return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
}

// Σ = R·diag(s²)·Rᵀ = M·Mᵀ（M = R·diag(s)；radix math.tsl.ts:248-251）。四元数标量在后
// (x, y, z, w)：先归一化；零长取单位四元数——这是本实现自己的选择（Radix 的 normalize(零向量)
// 得 NaN），只为夹具退化保护。
function covFromScaleQuat(s: readonly number[], q: readonly number[]): number[] {
  const qLen = Math.hypot(q[0], q[1], q[2], q[3]);
  const inv = qLen > 0 ? 1 / qLen : 1;
  const qx = q[0] * inv;
  const qy = q[1] * inv;
  const qz = q[2] * inv;
  const qw = q[3] * inv;
  const ss = [s[0] * s[0], s[1] * s[1], s[2] * s[2]];
  const r00 = 1 - 2 * (qy * qy + qz * qz);
  const r01 = 2 * (qx * qy - qw * qz);
  const r02 = 2 * (qx * qz + qw * qy);
  const r10 = 2 * (qx * qy + qw * qz);
  const r11 = 1 - 2 * (qx * qx + qz * qz);
  const r12 = 2 * (qy * qz - qw * qx);
  const r20 = 2 * (qx * qz - qw * qy);
  const r21 = 2 * (qy * qz + qw * qx);
  const r22 = 1 - 2 * (qx * qx + qy * qy);
  const R = [r00, r01, r02, r10, r11, r12, r20, r21, r22];
  const cov = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let k = 0; k < 3; k++) {
    const w = ss[k];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        cov[r * 3 + c] += w * R[r * 3 + k] * R[c * 3 + k];
      }
    }
  }
  return cov;
}

// 对称 2×2 矩阵 [[a, b], [b, d]] 最大特征值的单位特征向量：取 |对角线 − eig| 较大的那一行
// （radix projection.tsl.ts:370-377 的 2×2 特征向量选择）；零长得 (1, 0)。
function eigenvector2(a: number, b: number, d: number, eig: number): [number, number] {
  const useFirstRow = Math.abs(a - eig) >= Math.abs(d - eig);
  const vx = useFirstRow ? b : eig - d;
  const vy = useFirstRow ? eig - a : b;
  const len = Math.hypot(vx, vy);
  return len > 0 ? [vx / len, vy / len] : [1, 0];
}

// 球谐取方向（裁定 R22/R23）：normalize(ainv·normalize(p_rel))，即相机→高斯（Radix/INRIA
// 口径）；世界→数据坐标系用 A⁻¹（方向向量不用转置逆，那是给法线的）。退化（零/非有限）→ (0,0,0)。
function shDirection(ainv: readonly number[], pRel: [number, number, number]): [number, number, number] {
  const l = Math.hypot(pRel[0], pRel[1], pRel[2]);
  if (!(l > 0) || !Number.isFinite(l)) {
    return [0, 0, 0];
  }
  const d = mat3MulVec(ainv, [pRel[0] / l, pRel[1] / l, pRel[2] / l]);
  const dl = Math.hypot(d[0], d[1], d[2]);
  if (!(dl > 0) || !Number.isFinite(dl)) {
    return [0, 0, 0];
  }
  return [d[0] / dl, d[1] / dl, d[2] / dl];
}

// 投影参考实现：设计稿 §4.5 的 8 步；剔除阶梯照 radix projection.tsl.ts:115-128 / 229-242。
// 长度全程米制；ndcZMin = 0（WebGPU 深度约定）。
export function projectSplatReference(input: SplatProjectionInput): SplatProjectionResult {
  const {
    statics, shRest, shDegree, a, ainv, offsetM, view, proj, viewRotProj, invEarthScale, viewport, params,
  } = input;
  const bits: SplatSortBits =
    params.sortBits === 16 || params.sortBits === 32 ? params.sortBits : 24;
  // 输入契约校验（先于一切剔除）：shRest 必须覆盖声明阶数，过短直接抛错，不做静默截断（裁定 B4）。
  if (shRest !== null && shRest.length < SH_COEFFICIENTS[shDegree] * 3) {
    throw new Error(
      `shRest 长度 ${shRest.length} 不足以覆盖 ${shDegree} 阶球谐（需要 ${SH_COEFFICIENTS[shDegree] * 3} 个值）`,
    );
  }
  // 剔除结果：distance 无意义（返回 0），键用无效值。
  const culled = (): SplatProjectionResult => ({ words: null, key: splatInvalidKey(bits), distance: 0 });

  // 前置（§4.4）：数据坐标 → 重定心数据坐标（米）。p_rel = A·p + offsetM。
  const p = [statics[0], statics[1], statics[2]];
  const opacity = statics[3];
  const scale = [statics[4], statics[5], statics[6]];
  const quat = [statics[8], statics[9], statics[10], statics[11]];
  const pRel = mat3MulVec(a, p);
  pRel[0] += offsetM[0];
  pRel[1] += offsetM[1];
  pRel[2] += offsetM[2];
  const distance = Math.hypot(pRel[0], pRel[1], pRel[2]);

  // 剔除：位置/不透明度/尺度/基色非有限。
  if (!Number.isFinite(distance) || !Number.isFinite(opacity) ||
      !Number.isFinite(scale[0]) || !Number.isFinite(scale[1]) || !Number.isFinite(scale[2]) ||
      !Number.isFinite(statics[12]) || !Number.isFinite(statics[13]) || !Number.isFinite(statics[14])) {
    return culled();
  }
  // 剔除：α ≤ 0 或低于 minAlpha。
  if (opacity <= 0 || opacity < params.minAlpha) {
    return culled();
  }
  // 剔除：三个尺度全零。
  if (scale[0] === 0 && scale[1] === 0 && scale[2] === 0) {
    return culled();
  }

  // 第 1–2 步：体积协方差 Σ → Σ' → 视空间（view 的旋转部分）。
  const v3 = [view[0], view[4], view[8], view[1], view[5], view[9], view[2], view[6], view[10]];
  const cov = covFromScaleQuat(scale, quat);
  const covWorld = mat3Mul(mat3Mul(a, cov), mat3Transpose(a));
  const covView = mat3Mul(mat3Mul(v3, covWorld), mat3Transpose(v3));
  const v = mat3MulVec(v3, pRel);

  // 剔除：视空间位置非有限或位于相机后方（v.z ≥ 0）。
  if (!Number.isFinite(v[0]) || !Number.isFinite(v[1]) || !Number.isFinite(v[2]) || v[2] >= 0) {
    return culled();
  }

  // 裁剪：clip = viewRotProj·(p_rel·invEarthScale, 1)；列主序 clip[r] = Σ_c m[c·4+r]·q[c]（裁定 B1）。
  const qx = pRel[0] * invEarthScale;
  const qy = pRel[1] * invEarthScale;
  const qz = pRel[2] * invEarthScale;
  const cx = viewRotProj[0] * qx + viewRotProj[4] * qy + viewRotProj[8] * qz + viewRotProj[12];
  const cy = viewRotProj[1] * qx + viewRotProj[5] * qy + viewRotProj[9] * qz + viewRotProj[13];
  const cz = viewRotProj[2] * qx + viewRotProj[6] * qy + viewRotProj[10] * qz + viewRotProj[14];
  const cw = viewRotProj[3] * qx + viewRotProj[7] * qy + viewRotProj[11] * qz + viewRotProj[15];
  if (!Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(cz) || !Number.isFinite(cw)) {
    return culled();
  }
  if (!(cw > 0)) {
    return culled();
  }
  // 剔除：clip.z 出 [NDC_Z_MIN·w, w)（近/远面）。
  if (cz < NDC_Z_MIN * cw || cz >= cw) {
    return culled();
  }
  // 剔除：|clip.x| 或 |clip.y| 超 clipXY·cw（clipXY 端最 2，即 NDC 方形）。
  const limit = Math.min(params.clipXY, NDC_RANGE) * cw;
  if (Math.abs(cx) > limit || Math.abs(cy) > limit) {
    return culled();
  }

  // 第 3 步：视空间位置的雅可比（像素/米）；cov2D = J·Σv·Jᵀ。
  const fx = 0.5 * viewport[0] * proj[0];
  const fy = 0.5 * viewport[1] * proj[5];
  const invZ = 1 / v[2];
  const j00 = fx * invZ;
  const j02 = -fx * v[0] * invZ * invZ;
  const j11 = fy * invZ;
  const j12 = -fy * v[1] * invZ * invZ;
  const a0 = j00 * j00 * covView[0] + 2 * j00 * j02 * covView[2] + j02 * j02 * covView[8];
  const b0 = j00 * j11 * covView[1] + j00 * j12 * covView[2] + j02 * j11 * covView[7] + j02 * j12 * covView[8];
  const d0 = j11 * j11 * covView[4] + 2 * j11 * j12 * covView[5] + j12 * j12 * covView[8];
  if (!Number.isFinite(a0) || !Number.isFinite(b0) || !Number.isFinite(d0)) {
    return culled();
  }

  // 第 4 步：低通补偿；det0 取加 blur 之前的值，α' = α·√(det0/det)。
  const blur = params.blurAmount;
  const det0 = a0 * d0 - b0 * b0;
  const a1 = a0 + blur;
  const d1 = d0 + blur;
  const det = a1 * d1 - b0 * b0;
  if (!Number.isFinite(det0) || !Number.isFinite(det) || det <= 0) {
    return culled();
  }
  const opacityC = opacity * Math.sqrt(Math.max(0, det0 / det));
  if (!(opacityC >= params.minAlpha)) {
    return culled();
  }

  // 第 5 步：椭圆界；e1 ≥ e2 = det/e1；半径受 maxStdDev 与 maxPixelRadius 字面封顶。
  const half = (a1 - d1) * 0.5;
  const e1 = (a1 + d1) * 0.5 + Math.sqrt(half * half + b0 * b0);
  const e2 = e1 > 0 ? Math.max(det / e1, 0) : 0;
  const cap = params.maxPixelRadius; // 字面封顶：0 即封零，不是「不设上限」（裁定 B2）
  const sX = Math.min(cap, params.maxStdDev * Math.sqrt(Math.max(e1, 0)));
  const sY = Math.min(cap, params.maxStdDev * Math.sqrt(Math.max(e2, 0)));
  // 剔除：两轴都严格小于 minPixelRadius 才剔除（与 WGSL 内核 SplatProjectShader.ts:350-351 的
  // >= 放行口径逐分支一致；maxPixelRadius = 0 封零 + minPixelRadius = 0 时 0 >= 0 放行不剔除）。
  if (!(sX >= params.minPixelRadius || sY >= params.minPixelRadius)) {
    return culled();
  }

  // 第 6 步：球谐在数据坐标系求值；系数下标 = 非直流基函数下标（0–4 阶，长度已在前置校验）。
  let cr = statics[12];
  let cg = statics[13];
  let cb = statics[14];
  if (shRest !== null && shDegree > 0) {
    const basis = shBasis(shDirection(ainv, pRel), new Float64Array(SH_COEFFICIENTS[shDegree]));
    for (let k = 0; k < SH_COEFFICIENTS[shDegree]; k++) {
      cr += shRest[k * 3] * basis[k];
      cg += shRest[k * 3 + 1] * basis[k];
      cb += shRest[k * 3 + 2] * basis[k];
    }
    if (!Number.isFinite(cr) || !Number.isFinite(cg) || !Number.isFinite(cb)) {
      return culled();
    }
  }
  // 基色无条件钳 0（设计稿 §4.5 第 6 步）：与 Task 10 WGSL 内核的 max(…, 0) 口径一致，
  // 无球谐时也钳（裁定 A）。
  cr = Math.max(cr, 0);
  cg = Math.max(cg, 0);
  cb = Math.max(cb, 0);

  // 第 5 步（续）：主轴角折进 [0, π)。
  const axis = eigenvector2(a1, b0, d1, e1);
  let angle = Math.atan2(axis[1], axis[0]);
  if (angle < 0) {
    angle += Math.PI;
  }

  // 第 8 步：编码投影字（SplatWords 的逆）：w1 = depth20 | angle12<<20，
  // w3 = α8 | logSx12<<8 | logSy12<<20。
  const w0 = encodeNdc(cx / cw, cy / cw);
  const w1 = (encodeDepth20(v[2]) | (encodeAngle12(angle) << 20)) >>> 0;
  const w2 = encodeExtRgb(cr, cg, cb);
  const w3 = (encodeOpacity8(opacityC) | (encodeLogScale12(sX) << 8) | (encodeLogScale12(sY) << 20)) >>> 0;
  return { words: { w0, w1, w2, w3 }, key: splatSortKey(distance, bits), distance };
}

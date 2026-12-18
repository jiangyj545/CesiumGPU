// 移植自 sparkjsdev/radix（`src/render/projections.tsl.ts` 等），MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.
// SplatProjectShader：3DGS 投影阶段的 compute 内核（波 1B Task 10）。每线程处理一个高斯：
// 协方差 → 视空间 → 雅可比 → 低通补偿 → 椭圆界 → 球谐 → 剔除 → 16 B 投影字 + 24 位排序键。
// 算式出处：.omc/plans/3dgs/wave1-3dgs-radix-port.md §4.5（八步；每步在 WGSL 注释里注明
// Radix 行号）；JS 对照答案是 src/splats/SplatProjectReference.ts 与 src/splats/SplatWords.ts。
// 资源全部来自 SPLAT_WGSL_COMMON（绑定契约单一来源），本文件不声明任何全局资源。

import { SPLAT_WGSL_COMMON } from './SplatCommon';

/**
 * 投影字位域编码：Radix projection.tsl.ts:466-546、gpu/encoding.tsl.ts:37-61，
 * 逐字段对应 src/splats/SplatWords.ts。
 */
const SPLAT_PROJECT_ENCODE = /* wgsl */`
// ═══ 3DGS 投影内核（Task 10）═══
// 移植自 sparkjsdev/radix（src/render/projections.tsl.ts 等），MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.

// ── 投影字位域编码（projection.tsl.ts:466-546、gpu/encoding.tsl.ts:37-61）──
// 与 JS 参考实现 src/splats/SplatWords.ts 逐字段对应；绘制阶段按同一布局解码。

const PI = 3.141592653589793;          // Math.PI
const NDC_RANGE = 2.0;                 // projection.tsl.ts:59：定点 NDC 范围 [-2, 2]
const LOG_SCALE_MIN = -4.0;            // projection.tsl.ts:61：log2 尺度量化区间下限
const LOG_SCALE_MAX = 12.0;            // projection.tsl.ts:62：上限
const LOG_SCALE_TOP = 4094.0;          // projection.tsl.ts:520：2^12 - 2（12 位码域 1..4095）
const DEPTH_LO = 113u << 23u;          // projection.tsl.ts:496：2^-14 的 float32 位模式
const DEPTH_HI = (145u << 23u) - 1u;   // projection.tsl.ts:501：2^18 以下最大的位模式

// NDC 定点 16 位：[-2, 2] → [0, 65535]，四舍五入后钳位（projection.tsl.ts:466-479）
fn encodeFixed16(value: f32) -> u32 {
  return u32(clamp(floor((value + NDC_RANGE) / (2.0 * NDC_RANGE) * 65535.0 + 0.5), 0.0, 65535.0));
}

// 一个字：低 16 位 x、高 16 位 y（projection.tsl.ts:486-487）
fn encodeNdc(ndc: vec2<f32>) -> u32 {
  return encodeFixed16(ndc.x) | (encodeFixed16(ndc.y) << 16u);
}

// 视深度压 20 位（projection.tsl.ts:494-507）：取 −viewZ 的 float32 位模式，钳到
// [2^-14, 2^18)，减下限、加半步偏置 128 后截掉低 8 位（四舍五入）。本内核传米制 v.z。
fn encodeDepth20(viewZ: f32) -> u32 {
  let f = clamp(bitcast<u32>(-viewZ), DEPTH_LO, DEPTH_HI);   // floatBitsToUint
  return min((f - DEPTH_LO + 128u) >> 8u, 0xfffffu);
}

// 2D 包络角 12 位：[0, π) 周期映射（projection.tsl.ts:511-513）
fn encodeAngle12(angle: f32) -> u32 {
  return u32(floor(angle / PI * 4096.0 + 0.5)) & 0xfffu;
}

// 像素尺度 log2 量化 12 位：码域 1..4095，0 号码永不写出（projection.tsl.ts:517-532，inward）
fn encodeLogScale12(scale: f32) -> u32 {
  let normalized = (clamp(log2(max(scale, 1e-20)), LOG_SCALE_MIN, LOG_SCALE_MAX) - LOG_SCALE_MIN)
    / (LOG_SCALE_MAX - LOG_SCALE_MIN) * LOG_SCALE_TOP;
  return u32(clamp(floor(normalized + 0.5), 0.0, LOG_SCALE_TOP)) + 1u;
}

// 不透明度压字节：opacity × 128 四舍五入、钳 [0, 255] 后至少 1（projection.tsl.ts:543-545）
fn encodeOpacity8(opacity: f32) -> u32 {
  return max(u32(floor(clamp(opacity * 128.0, 0.0, 255.0) + 0.5)), 1u);
}

// 共享指数 RGB：8 位幅值 × 3 + 各 1 位符号 + 5 位共享指数（gpu/encoding.tsl.ts:37-61）。
// scale = 255·2^(15−base) 由位模式构造（指数域 142 − base = 127 + 15 − base），与 CPU 同式。
fn encodeExtRgb(rgb: vec3<f32>) -> u32 {
  let absRgb = abs(rgb);
  let maxAbs = max(absRgb.x, max(absRgb.y, absRgb.z));
  let expCeil = select(0.0, ceil(log2(maxAbs)), maxAbs > 0.0);
  let base = clamp(i32(expCeil) + 15, 0, 31);
  let scale = bitcast<f32>(u32(142 - base) << 23u) * 255.0;   // uintBitsToFloat
  let mr = u32(min(floor(absRgb.x * scale + 0.5), 255.0));
  let mg = u32(min(floor(absRgb.y * scale + 0.5), 255.0));
  let mb = u32(min(floor(absRgb.z * scale + 0.5), 255.0));
  let signs = select(0u, 1u, rgb.x < 0.0) | select(0u, 2u, rgb.y < 0.0) | select(0u, 4u, rgb.z < 0.0);
  return mr | (mg << 8u) | (mb << 16u) | (((u32(base) << 3u) | signs) << 24u);
}
`;

/**
 * 球谐求值：基函数 Radix core/sh.ts:498-532（3DGS 符号约定）、gpu/sh.tsl.ts:97-149；
 * 分带嵌套与求值 gpu/sh.tsl.ts:173-204、380-404。系数流见 src/splats/SplatData.ts。
 */
const SPLAT_PROJECT_SH = /* wgsl */`
// ── 球谐（core/sh.ts:498-532 基函数；gpu/sh.tsl.ts:97-149 TSL 版；:380-404 求值）──
// chunkSh 是 f16 打包的 u32 字流：系数优先、每系数 3 个通道（r, g, b）、低 16 位在前、
// 不含直流项（src/splats/SplatData.ts packShF16 / SPLAT_SH_WORDS）。

// 每高斯球谐 u32 字数，下标 = 阶数（= src/splats/SplatData.ts SPLAT_SH_WORDS）
const SH_WORDS = array<u32, 5>(0u, 8u, 12u, 24u, 36u);

// 第 h 个 f16 半字（h = 3k + 通道，低 16 位在前）
fn shHalf(base: u32, h: u32) -> f32 {
  let pair = unpack2x16float(chunkSh[base + (h >> 1u)]);
  return select(pair.x, pair.y, (h & 1u) == 1u);
}

// 第 k 个系数的 rgb（通道 h = 3k、3k+1、3k+2）
fn shCoeff(base: u32, k: u32) -> vec3<f32> {
  return vec3<f32>(shHalf(base, k * 3u), shHalf(base, k * 3u + 1u), shHalf(base, k * 3u + 2u));
}

// 带 1（3 个系数；sh.tsl.ts:103-105、core/sh.ts:506-508）。Σ 从 k = 0 起逐项累加，
// 与 GpuSh.evaluate 的 reduce 同序（sh.tsl.ts:185-193）
fn shBand1(d: vec3<f32>, base: u32) -> vec3<f32> {
  let basis = array<f32, 3>(d.y * -0.4886025, d.z * 0.4886025, d.x * -0.4886025);
  let coeffs = array<vec3<f32>, 3>(shCoeff(base, 0u), shCoeff(base, 1u), shCoeff(base, 2u));
  var sum = vec3<f32>(0.0);
  for (var k = 0u; k < 3u; k = k + 1u) {
    sum = sum + coeffs[k] * basis[k];
  }
  return sum;
}

// 带 2（5 个系数；sh.tsl.ts:109-117、core/sh.ts:509-513）
fn shBand2(d: vec3<f32>, sq: vec3<f32>, base: u32) -> vec3<f32> {
  let basis = array<f32, 5>(
    d.x * d.y * 1.0925484,
    d.y * d.z * -1.0925484,
    (sq.z * 2.0 - sq.x - sq.y) * 0.3153916,
    d.x * d.z * -1.0925484,
    (sq.x - sq.y) * 0.5462742);
  let coeffs = array<vec3<f32>, 5>(
    shCoeff(base, 3u), shCoeff(base, 4u), shCoeff(base, 5u), shCoeff(base, 6u), shCoeff(base, 7u));
  var sum = vec3<f32>(0.0);
  for (var k = 0u; k < 5u; k = k + 1u) {
    sum = sum + coeffs[k] * basis[k];
  }
  return sum;
}

// 带 3（7 个系数；sh.tsl.ts:118-128、core/sh.ts:514-520）
fn shBand3(d: vec3<f32>, sq: vec3<f32>, base: u32) -> vec3<f32> {
  let basis = array<f32, 7>(
    d.y * (sq.x * 3.0 - sq.y) * -0.5900436,
    d.x * d.y * d.z * 2.8906114,
    d.y * (sq.z * 4.0 - sq.x - sq.y) * -0.4570458,
    d.z * (sq.z * 2.0 - sq.x * 3.0 - sq.y * 3.0) * 0.3731763,
    d.x * (sq.z * 4.0 - sq.x - sq.y) * -0.4570458,
    d.z * (sq.x - sq.y) * 1.4453057,
    d.x * (sq.x - sq.y * 3.0) * -0.5900436);
  let coeffs = array<vec3<f32>, 7>(
    shCoeff(base, 8u), shCoeff(base, 9u), shCoeff(base, 10u), shCoeff(base, 11u), shCoeff(base, 12u),
    shCoeff(base, 13u), shCoeff(base, 14u));
  var sum = vec3<f32>(0.0);
  for (var k = 0u; k < 7u; k = k + 1u) {
    sum = sum + coeffs[k] * basis[k];
  }
  return sum;
}

// 带 4（9 个系数；sh.tsl.ts:129-148、core/sh.ts:521-530）：用到 d 是单位向量（xx + yy + zz = 1）
fn shBand4(d: vec3<f32>, sq: vec3<f32>, base: u32) -> vec3<f32> {
  let zz7m1 = sq.z * 7.0 - 1.0;
  let zz7m3 = sq.z * 7.0 - 3.0;
  let basis = array<f32, 9>(
    d.x * d.y * (sq.x - sq.y) * 2.5033429,
    d.y * d.z * (sq.x * 3.0 - sq.y) * -1.7701308,
    d.x * d.y * zz7m1 * 0.9461747,
    d.y * d.z * zz7m3 * -0.6690465,
    (sq.z * (sq.z * 35.0 - 30.0) + 3.0) * 0.1057855,
    d.x * d.z * zz7m3 * -0.6690465,
    (sq.x - sq.y) * zz7m1 * 0.4730873,
    d.x * d.z * (sq.x - sq.y * 3.0) * -1.7701308,
    (sq.x * (sq.x - sq.y * 3.0) - sq.y * (sq.x * 3.0 - sq.y)) * 0.6258357);
  let coeffs = array<vec3<f32>, 9>(
    shCoeff(base, 15u), shCoeff(base, 16u), shCoeff(base, 17u), shCoeff(base, 18u), shCoeff(base, 19u),
    shCoeff(base, 20u), shCoeff(base, 21u), shCoeff(base, 22u), shCoeff(base, 23u));
  var sum = vec3<f32>(0.0);
  for (var k = 0u; k < 9u; k = k + 1u) {
    sum = sum + coeffs[k] * basis[k];
  }
  return sum;
}

// 球谐求值：返回「基色 + Σ 系数·基函数(dir)」的**未钳位** rgb（钳 0 与有限性判定交给调用方：
// WGSL 的 max(NaN, 0) = 0 会吞掉 NaN，必须先查有限再钳；0 阶也必须钳——设计稿 §4.5 步骤 6 与
// Radix apply（sh.tsl.ts:397-403）都是无条件钳）。带按阶数嵌套（GpuSh.evaluate，sh.tsl.ts:173-204）。
// dir 按 lead 裁定 R22 + R23（设计稿 §4.5 步骤 6 原文的两处已更正）：
//   1. 方向是「相机 → 高斯」= normalize(p_rel)，不取负（Radix / 3DGS 都是 center − viewOrigin）；
//   2. 世界方向变回数据坐标系用 A⁻¹（不是转置逆——那是给法线用的）：
//      dirO = normalize(A⁻¹ · dirW)，chunk.nRow0..2 是 A⁻¹ 的三个行向量，行与方向点积。
fn splatColor(local: u32, pRel: vec3<f32>, baseColor: vec3<f32>) -> vec3<f32> {
  let deg = min(chunk.info.z, 4u);   // 阶数封顶 4：SH_WORDS 只有 5 项，下标不会越界
  if (deg == 0u) {
    return baseColor;                // 无球谐：基色原样返回，由调用方统一查有限 + 无条件钳 0
  }
  let dirW = normalize(pRel);   // 相机 → 高斯（sh.tsl.ts:383：normalize(center.sub(origin))）
  let dir = normalize(vec3<f32>(
    dot(chunk.nRow0.xyz, dirW), dot(chunk.nRow1.xyz, dirW), dot(chunk.nRow2.xyz, dirW)));
  let base = local * SH_WORDS[deg];
  var sum = shBand1(dir, base);
  if (deg >= 2u) {
    let sq = dir * dir;   // xx、yy、zz：band 2 的作用域造一次，band 3 / 4 共用
    sum = sum + shBand2(dir, sq, base);
    if (deg >= 3u) {
      sum = sum + shBand3(dir, sq, base);
      if (deg >= 4u) {
        sum = sum + shBand4(dir, sq, base);
      }
    }
  }
  return baseColor + sum;            // 未钳位：调用方先查有限、再 max(·, 0)
}
`;

/**
 * 投影内核主体（plan §4.5 八步）：每线程一个高斯，写 words[g] 与 keysRaw[g]。
 */
const SPLAT_PROJECT_KERNEL = /* wgsl */`
// ── 投影内核主体（plan §4.5 八步；各步注明 Radix 行号）──

// 剔除键：全 1，排到队尾最后画（core/sort.ts splatInvalidKey 的 32 位形式）
const INVALID_KEY = 0xffffffffu;

// 一个高斯的投影结果；valid = false 表示被剔除（只写无效键，不写投影字）
struct SplatProjected {
  valid: bool,
  words: vec4<u32>,
  key: u32,
}

// IEEE 754 有限性：指数位全 1 即 ±Inf 或 NaN。WGSL 没有 isFinite 内建，且 NaN 的比较
// 恒假（「< / >=」拦不住），所以非有限中间量必须显式查位模式，一律按剔除处理。
fn splatFinite(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn splatFinite2(v: vec2<f32>) -> bool {
  return splatFinite(v.x) && splatFinite(v.y);
}

fn splatFinite3(v: vec3<f32>) -> bool {
  return splatFinite(v.x) && splatFinite(v.y) && splatFinite(v.z);
}

fn splatFinite4(v: vec4<f32>) -> bool {
  return splatFinite3(v.xyz) && splatFinite(v.w);
}

fn splatCulled() -> SplatProjected {
  return SplatProjected(false, vec4<u32>(0u), INVALID_KEY);
}

// 一个高斯的投影（local = 块内下标）；每个 return splatCulled() 对应一条剔除判据
fn projectSplat(local: u32) -> SplatProjected {
  let params = frame.params;    // blurAmount, maxStdDev, minAlpha, falloff
  let params2 = frame.params2;  // clipXY, minPixelRadius, maxPixelRadius, 1 / EARTH_SCALE
  // chunkStatics 每高斯 4 个 vec4：[pos.xyz, opacity] [scale.xyz, 0] [rot.xyzw] [rgb, 0]
  let i = local * 4u;
  let posOpacity = chunkStatics[i];
  let scalesPad = chunkStatics[i + 1u];
  let rot = chunkStatics[i + 2u];
  let rgbPad = chunkStatics[i + 3u];
  let rawOpacity = posOpacity.w;
  let scales = scalesPad.xyz;

  // ── 步骤 7a：cullInvisible（projection.tsl.ts:115-128）──
  // 不透明度 ≤ 0 或 < minAlpha、或三个尺度全 0；输入含非有限值同样剔除。
  if (!splatFinite4(posOpacity) || !splatFinite3(scales) || !splatFinite4(rot)) {
    return splatCulled();
  }
  if (rawOpacity <= 0.0 || rawOpacity < params.z || all(scales == vec3<f32>(0.0))) {
    return splatCulled();
  }

  // ── 步骤 1：M = R(q)·diag(s)，Σ = M Mᵀ（数据坐标系）──
  // scaleQuatMatrix（math.tsl.ts:42-60）的三列 + covFromScaleQuat（math.tsl.ts:248-251，
  // 先归一 q）；mat3x3 的参数是列向量。
  let q = normalize(rot);
  let m = mat3x3<f32>(
    vec3<f32>(
      scales.x * (1.0 - 2.0 * (q.y * q.y + q.z * q.z)),
      scales.x * (2.0 * (q.x * q.y + q.w * q.z)),
      scales.x * (2.0 * (q.x * q.z - q.w * q.y))),
    vec3<f32>(
      scales.y * (2.0 * (q.x * q.y - q.w * q.z)),
      scales.y * (1.0 - 2.0 * (q.x * q.x + q.z * q.z)),
      scales.y * (2.0 * (q.y * q.z + q.w * q.x))),
    vec3<f32>(
      scales.z * (2.0 * (q.x * q.z + q.w * q.y)),
      scales.z * (2.0 * (q.y * q.z - q.w * q.x)),
      scales.z * (1.0 - 2.0 * (q.x * q.x + q.y * q.y))));
  let cov = m * transpose(m);

  // Σ' = A Σ Aᵀ（米²，ECEF 轴向；plan §4.5 步骤 1）。A 的三行存在 chunk.aRow0..2，
  // 按列主序拼成矩阵（aMat 的列 0 = 三行的 x 分量）
  let aMat = mat3x3<f32>(
    vec3<f32>(chunk.aRow0.x, chunk.aRow1.x, chunk.aRow2.x),
    vec3<f32>(chunk.aRow0.y, chunk.aRow1.y, chunk.aRow2.y),
    vec3<f32>(chunk.aRow0.z, chunk.aRow1.z, chunk.aRow2.z));
  let covM = aMat * cov * transpose(aMat);

  // ── 步骤 2：p_rel = A·p + offsetM（相机相对，米）；v = V₃·p_rel；Σv = V₃ Σ' V₃ᵀ ──
  // V₃ = viewMatrix 的旋转部分（mat3FromMat4，math.tsl.ts:235-237；viewCov，projection.tsl.ts:276-286）
  let pRel = aMat * posOpacity.xyz + chunk.offsetM.xyz;
  let v3 = mat3x3<f32>(camera.viewMatrix[0].xyz, camera.viewMatrix[1].xyz, camera.viewMatrix[2].xyz);
  let v = v3 * pRel;
  let covV = v3 * covM * transpose(v3);

  // 裁剪坐标与 NDC（splatInView，projection.tsl.ts:186-225）：viewRotProj 走归一化 ECEF，
  // 所以 p_rel 先乘 1 / EARTH_SCALE（params2.w，plan §4.4）；w ≤ 0 时 ndc 取 (0, 0)。
  let clip = camera.viewRotProj * vec4<f32>(pRel * params2.w, 1.0);
  let ndc = select(vec2<f32>(0.0), clip.xy / clip.w, clip.w > 0.0);

  // ── 步骤 7b：cullDepth（:229-234）与 cullClipXY（:236-242）──
  // WebGPU 的 ndcZMin = 0（splatCamera.ts:145）：clip.z 不在 [0, w) 即出界。
  let clipLimit = min(params2.x, NDC_RANGE) * clip.w;
  if (v.z >= 0.0 || clip.z < 0.0 || clip.z >= clip.w
    || abs(clip.x) > clipLimit || abs(clip.y) > clipLimit
    || !splatFinite3(pRel) || !splatFinite3(v) || !splatFinite4(clip)) {
    return splatCulled();
  }

  // ── 步骤 3：雅可比（像素 / 米；projections.tsl.ts:377-401，透视分支）──
  // focal = renderSize · 0.5 · (P[0][0], P[1][1])；J 的三列 (J1.x, 0, J2.x) (0, J1.y, J2.y) (0,0,0)
  let focal = 0.5 * frame.viewport.xy * vec2<f32>(camera.projMatrix[0].x, camera.projMatrix[1].y);
  let invZ = 1.0 / v.z;
  let j1 = focal * invZ;
  let j2 = -(j1 * v.xy) * invZ;
  let jac = mat3x3<f32>(vec3<f32>(j1.x, 0.0, j2.x), vec3<f32>(0.0, j1.y, j2.y), vec3<f32>(0.0));
  let cov2D = transpose(jac) * covV * jac;   // Jᵀ Σv J（像素²），:398
  let a0 = cov2D[0].x;                        // :399（preBlurAmount 缺省 0，splatParams.ts:106）
  let d0 = cov2D[1].y;                        // :400
  let b = cov2D[0].y;                         // :401

  // ── 步骤 4：抗锯齿低通补偿（:403-413）──
  let detOrig = a0 * d0 - b * b;
  let a = a0 + params.x;   // a += blurAmount
  let d = d0 + params.x;   // d += blurAmount
  let det = a * d - b * b;
  let opacity = rawOpacity * sqrt(max(0.0, detOrig / det));

  // ── 步骤 5：椭圆界（projection.tsl.ts:382-420 boundFromCov；:369-379 eigenvector2）──
  let halfDiff = (a - d) * 0.5;
  let eigen1 = (a + d) * 0.5 + sqrt(halfDiff * halfDiff + b * b);
  let eigen2 = select(0.0, max(det / eigen1, 0.0), eigen1 > 0.0);
  let sx = min(params2.z, params.y * sqrt(max(eigen1, 0.0)));   // 半轴 = stdDev·√特征值，封顶 maxPixelRadius
  let sy = min(params2.z, params.y * sqrt(eigen2));
  // 最大特征值的单位特征向量 → 主轴角（[0, π)，:414-417）
  let eigenVec = select(vec2<f32>(eigen1 - d, b), vec2<f32>(b, eigen1 - a), abs(a - eigen1) >= abs(d - eigen1));
  let eigenLen = length(eigenVec);
  let axis = select(vec2<f32>(1.0, 0.0), eigenVec / eigenLen, eigenLen > 0.0);
  let angleRaw = atan2(axis.y, axis.x);
  let angle = select(angleRaw, angleRaw + PI, angleRaw < 0.0);

  // ── 步骤 7c：可见性判据（:408-420 + plan §4.5 步骤 7）──
  // 补偿后的不透明度 ≥ minAlpha（严格小于才剔除，同 TSL :417）；椭圆界至少一轴 ≥
  // minPixelRadius（:408-411）；协方差行列式为正；参与编码的量全部有限。
  // TSL :418 的 contribution ≥ minContribution 缺省 0（splatParams.ts:110），只用来
  // 排除 NaN，已由有限性守卫等价覆盖。
  let keep = opacity >= params.z
    && (sx >= params2.y || sy >= params2.y)
    && det > 0.0
    && splatFinite(a) && splatFinite(b) && splatFinite(d)
    && splatFinite(opacity) && splatFinite(eigen1) && splatFinite(eigen2)
    && splatFinite(sx) && splatFinite(sy) && splatFinite(angle)
    && splatFinite2(ndc);
  if (!keep) {
    return splatCulled();
  }

  // ── 步骤 6：球谐（core/sh.ts:498-532、gpu/sh.tsl.ts:97-149、380-404）──
  // rgb = max(基色 + Σ, 0) 对一切阶数成立（含 0 阶）：先查有限性（max(NaN, 0) = 0 会吞掉 NaN），
  // 再无条件钳零——与设计稿 §4.5 步骤 6、Radix apply（sh.tsl.ts:397-403）、JS 参考一致。
  let rgbRaw = splatColor(local, pRel, rgbPad.xyz);
  if (!splatFinite3(rgbRaw)) {
    return splatCulled();
  }
  let rgb = max(rgbRaw, vec3<f32>(0.0));

  // ── 步骤 8：写投影字与键（:421-431；径向距离 :841-842；键式见 plan 附录 A）──
  let distance = length(pRel);
  if (!splatFinite(distance)) {
    return splatCulled();
  }
  let keyBits = bitcast<u32>(max(distance, 0.0)) >> 7u;   // q = floatBits(max(distance, 0)) >>> 7
  let key = min(0xffffffu ^ keyBits, 0xfeffffu);
  let out = vec4<u32>(
    encodeNdc(ndc),                                                   // w0：ndc.x | ndc.y << 16
    encodeDepth20(v.z) | (encodeAngle12(angle) << 20u),               // w1：depth20 | angle12 << 20
    encodeExtRgb(rgb),                                                // w2：共享指数 RGB
    encodeOpacity8(opacity) | (encodeLogScale12(sx) << 8u) | (encodeLogScale12(sy) << 20u));
  return SplatProjected(true, out, key);
}

// ── 入口点：每线程一个高斯 ──
@compute @workgroup_size(256)
fn project_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // 块内下标 = global_invocation_id.x；越界线程必须在读任何缓冲之前返回
  //（静态缓冲按实际高斯数建，越界读会让整帧作废）。
  let local = gid.x;
  if (local >= chunk.info.y) {
    return;
  }
  let g = chunk.info.x + local;   // 全局下标
  let projected = projectSplat(local);
  if (!projected.valid) {
    keysRaw[g] = INVALID_KEY;     // 被剔除：只写无效键，不写投影字
    return;
  }
  words[g] = projected.words;
  keysRaw[g] = projected.key;
}
`;

/**
 * 投影阶段的完整 WGSL：SPLAT_WGSL_COMMON（绑定契约单一来源）+ 位域编码 + 球谐 + 内核。
 * 入口 project_main，`@workgroup_size(256)`；每个分块按 `ceil(count / 256)` 个工作组派发。
 */
export const SPLAT_PROJECT_WGSL =
  SPLAT_WGSL_COMMON + SPLAT_PROJECT_ENCODE + SPLAT_PROJECT_SH + SPLAT_PROJECT_KERNEL;

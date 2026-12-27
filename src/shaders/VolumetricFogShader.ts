import { FULLSCREEN_VS } from './postprocess/Fullscreen';

/**
 * VolumetricFogShader – froxel（视锥体素）体积雾着色器模块（波 F-E1，独立可选 pass）。
 *
 * 大白话：把相机视锥切成 160 × 90 × 32 的「雾格子」（froxel = frustum + voxel），
 * compute pass 逐格子算「这一小段雾里被太阳照亮的散射光有多少」（太阳单散射 + Chapman 太阳透过率 +
 * 可选 3D 值噪声调制密度），写进一张 3D 纹理；全屏合成 pass 再沿视线在这些格子里做 8–32 步积分，
 * 把体积光柱（crepuscular shafts）与高度衰减加到 HDR 场景目标上（`loadOp: 'load'`）。
 *
 * 与 FogEffect 的关系：本 pass 缺省为**纯加色**体积光层（color blend `one/one`、alpha blend
 * `one/one-minus-src-alpha` 且输出 alpha = 0 → 不碰目标 alpha），与现有屏幕空间高度雾可叠加使用；
 * `setExtinction('on')` 改为预乘 alpha 合成 (acc, 1−T) → 会同时消光（与 FogEffect 同开会双重雾，挂载时注意）。
 * 缺省不被任何页面挂载（主会话探针 / 接线轨决定挂载点）；未挂载 = 零命令、零回归。
 *
 * 资源：
 *   compute（froxel_inject）: 组 0 = binding 0 uniform（160 B）+ binding 1 texture_storage_3d<rgba16float, write>；
 *     组 1（波 H-C 太阳阴影）= binding 0 uniform（CSSM 接收端 UBO 512 B，`ShadowUniforms` 布局与 ShadowShader 接收端逐成员相同）
 *     + binding 1 texture_depth_2d_array（3 层 CSSM 级联深度）+ binding 2 sampler_comparison。
 *     阴影采样口径：CSSM 精确路径 —— pos = relEye + camToCenter[ci].xyz（relEye = 相机 → froxel 中心的归一化向量 dir·tC/R，
 *     无 normal offset）；biasM = params2.w + texelM·camToCenter[ci].w·FROXEL_FOG_SHADOW_BIAS_SLOPE；固定 3×3 PCF（不跑 PCSS、
 *     不随 params2.x 变）；级联过渡带 FROXEL_FOG_SHADOW_BLEND_FRACTION 内与下一级联 smoothstep 混合（末级淡出到 1.0）；
 *     出界 / 阴影关（params.x < 0.5）→ 1.0。无阴影源时组 1 绑兜底（全零 UBO → params.x = enabled = 0 → 可见度恒 1.0 →
 *     太阳项 × 1.0 逐位不变；1×1 depth32float + 比较采样器占位）。由 WeatherSystem._applyVolumetricFog 喂
 *     （scene.shadow.receiverBinding() → VolumetricFog.setShadowSource）。
 *   composite（fs_composite）: binding 0 uniform + 1 texture_3d<f32>（可过滤）+ 2 sampler（filtering）
 *                             + 3 texture_2d<f32>（unfilterable-float，G-Buffer worldPos）+ 4 sampler（non-filtering）
 *   3D 纹理 = 160 × 90 × 32 rgba16float（STORAGE_BINDING | TEXTURE_BINDING；同一 view 先 storage 写、后采样读，
 *   跨 pass 由 WebGPU 自动同步）。格式语义：rgb = 单位长度内散射（线性辐射率/米，已含相函数与太阳透过率），
 *   a = 该 froxel 段透射率 exp(−σ_local·ds)（σ_local 已含噪声调制）。rgb 存「每米」而不是「预乘段长」的原因：
 *   合成端按任意步长精确积分（σ = −ln(a)/ds_froxel 反解密度，被地形截断的末段也能按比例积分），
 *   且 f16 的 a 下限 exp(−~9.9) 足以表达稠密段（更稠时 σ 饱和为全不透明，视觉等价）。
 *
 * 数值口径（与 WeatherFxShader / WeatherMath 对齐）：
 *   切片距离指数分布 t(s) = NEAR·ratio^s（s ∈ [0,1] → [NEAR_M, FAR_M]），ds = tC·K，K = (r−1)/√r（r = ratio^{1/D}）；
 *   高度密度 ρ = exp(−max(h − baseAltM, 0)/heightScaleM)（h = 椭球几何海拔，与 WeatherFxShader.fogAltM 同式）；
 *   相函数 = 4π·mix(HG(cosθ, g1), HG(cosθ, g2), mix)（各向同性 = 1，g1/g2/mix = FROXEL_FOG_PHASE_*，
 *   与 W5 雾散射 / 体积云 vcDualPhase 同口径）；太阳透过率 τ_sun = σ·H·ρ/max(sunDir·up, 0.05)（Chapman 近似）。
 */
export const FROXEL_FOG_W = 160;
export const FROXEL_FOG_H = 90;
export const FROXEL_FOG_D = 32;
/** compute 工作群大小（每维）：dispatch = ceil(维度 / 4)。 */
export const FROXEL_FOG_WORKGROUP = 4;
/** froxel 切片距离范围的近端（米）。 */
export const FROXEL_FOG_NEAR_M = 2;
/** froxel 切片距离范围的远端（米）。 */
export const FROXEL_FOG_FAR_M = 16000;
/** far/near 比（切片指数分布的底数）。 */
export const FROXEL_FOG_FAR_RATIO = FROXEL_FOG_FAR_M / FROXEL_FOG_NEAR_M;
/** ln(far/near)（合成端 t ↔ 切片坐标换算用）。 */
export const FROXEL_FOG_LN_RATIO = Math.log(FROXEL_FOG_FAR_RATIO);
/** 相邻切片边界的距离比 ratio^{1/D}。 */
export const FROXEL_FOG_SLICE_R = Math.pow(FROXEL_FOG_FAR_RATIO, 1 / FROXEL_FOG_D);
/** 切片长度系数：ds_i = tC_i · K，K = (r−1)/√r；全 D 段长度之和精确等于 far − near。 */
export const FROXEL_FOG_SLICE_DS_K = (FROXEL_FOG_SLICE_R - 1) / Math.sqrt(FROXEL_FOG_SLICE_R);
/** 双叶 HG 相函数参数（与 W5 雾散射 FOG_SCATTER_* / 体积云 vcDualPhase 同值）。 */
export const FROXEL_FOG_PHASE_G1 = 0.6;
export const FROXEL_FOG_PHASE_G2 = -0.3;
export const FROXEL_FOG_PHASE_MIX = 0.25;
/** 4π 归一：各向同性 = 1，前向峰 ≈ 7.604（k 为线性辐射量级）。 */
export const FROXEL_FOG_PHASE_NORM = 4 * Math.PI;
/** 流动噪声尺度（米）与权重（世界 ECEF 米坐标 2 倍频值噪声；按 froxel 足迹淡出）。 */
export const FROXEL_FOG_NOISE_SCALE0_M = 120;
export const FROXEL_FOG_NOISE_SCALE1_M = 40;
export const FROXEL_FOG_NOISE_WEIGHTS: readonly number[] = Object.freeze([1, 0.5]);
/** 各倍频格点偏移（去相关；octave0 无偏移）。 */
export const FROXEL_FOG_NOISE_OFFSETS: readonly (readonly [number, number, number])[] = Object.freeze([
  Object.freeze([0, 0, 0] as const),
  Object.freeze([17.3, 5.1, 9.7] as const),
]);
/** 噪声最大幅度（±25%）。 */
export const FROXEL_FOG_NOISE_MAX_AMP = 0.25;
/** 缺省雾层标高（米；setFog 未给 heightScaleM 时用）。 */
export const FROXEL_FOG_HEIGHT_SCALE_DEFAULT_M = 100;
/** 3D 纹理格式（核心 WebGPU 可写 storage 的可过滤格式）。 */
export const FROXEL_FOG_TEX_FORMAT: GPUTextureFormat = 'rgba16float';
/** UBO 布局：10 个 vec4 = 40 floats = 160 B；offsets 为 float 下标。 */
export const FROXEL_FOG_UNIFORM_FLOATS = 40;
export const FROXEL_FOG_UNIFORM_BYTES = 160;
export const FROXEL_FOG_PARAMS_OFFSETS = Object.freeze({
  camPos: 0, camRight: 4, camUp: 8, camFwd: 12, sunDir: 16, sunColor: 20, fog: 24, flow: 28, ambient: 32, range: 36,
});
/** 合成端步数上下限与缺省（8–32 步）。 */
export const FROXEL_FOG_MIN_MARCH_STEPS = 8;
export const FROXEL_FOG_MAX_MARCH_STEPS = 32;
export const FROXEL_FOG_DEFAULT_MARCH_STEPS = 20;
/** setSun 的缺省增益（线性辐射量级：各向同性 = sunColor·k，朝太阳方向峰 ≈ sunColor·k·7.604）。 */
export const FROXEL_FOG_SUN_GAIN_DEFAULT = 1;
/** 无场景位置纹理时的最大行进距离（米；缺省 = FAR_M）。 */
export const FROXEL_FOG_MAX_DIST_DEFAULT_M = FROXEL_FOG_FAR_M;

/**
 * 两个模块共享的 WGSL 前缀：uniform 结构（全 vec4 成员）+ 数值常量 + fogAltM / 相函数 / 整数格点哈希 / 3D 值噪声。
 */
const FROXEL_FOG_COMMON_WGSL = /* wgsl */ `
struct FroxelUniforms {
  camPosW   : vec4<f32>,  // @0   xyz = 相机位置（归一化 ECEF）；w = 0（保留）
  camRightT : vec4<f32>,  // @16  xyz = 相机右向（归一化 ECEF）；w = tanHalfFovX
  camUpT    : vec4<f32>,  // @32  xyz = 相机上向；w = tanHalfFovY
  camFwdS   : vec4<f32>,  // @48  xyz = 相机前向；w = 雾消光 σ（1/米）
  sunDirG   : vec4<f32>,  // @64  xyz = 指向太阳的单位向量（世界 ECEF）；w = HG g1
  sunColG   : vec4<f32>,  // @80  rgb = 太阳色（线性辐射）；w = HG g2
  fogCfg    : vec4<f32>,  // @96  x = baseAltM（参考海拔，米），y = heightScaleM，z = 噪声幅度，w = 双叶混合权重
  flowCfg   : vec4<f32>,  // @112 x = 风位移东（米），y = 北（米），z = 时间（秒），w = 0（保留）
  ambientG  : vec4<f32>,  // @128 rgb = 环境内散射色（线性）；w = 太阳增益 k
  rangeCfg  : vec4<f32>,  // @144 x = 合成分段步数，y = 合成抖动（0/1），z = 最大行进距离（米），w = 0（保留）
}

const FROXEL_PI : f32 = 3.141592653589793;
const FROXEL_PHASE_NORM : f32 = ${FROXEL_FOG_PHASE_NORM};
const FROXEL_NEAR_M : f32 = ${FROXEL_FOG_NEAR_M.toFixed(1)};
const FROXEL_FAR_M : f32 = ${FROXEL_FOG_FAR_M.toFixed(1)};
const FROXEL_FAR_RATIO : f32 = ${FROXEL_FOG_FAR_RATIO.toFixed(1)};
const FROXEL_LN_RATIO : f32 = ${FROXEL_FOG_LN_RATIO};
const FROXEL_DS_K : f32 = ${FROXEL_FOG_SLICE_DS_K};
const FROXEL_EARTH_R : f32 = 6378137.0;
const FROXEL_NOISE_SCALE0 : f32 = ${FROXEL_FOG_NOISE_SCALE0_M.toFixed(1)};
const FROXEL_NOISE_SCALE1 : f32 = ${FROXEL_FOG_NOISE_SCALE1_M.toFixed(1)};
const FROXEL_NOISE_WEIGHT0 : f32 = ${FROXEL_FOG_NOISE_WEIGHTS[0].toFixed(1)};
const FROXEL_NOISE_WEIGHT1 : f32 = ${FROXEL_FOG_NOISE_WEIGHTS[1].toFixed(1)};
const FROXEL_NOISE_FADE_LO : f32 = 0.0625;
const FROXEL_NOISE_FADE_HI : f32 = 0.25;

// 归一化 ECEF 位置 → 几何椭球高度（米）；与 WeatherFxShader.fogAltM 同式（与 W5 雾的高度口径一致）。
fn fogAltM(p : vec3<f32>) -> f32 {
  let e2 = 0.00669437999014;
  let rxy = sqrt(p.x * p.x + p.y * p.y);
  let lat = atan2(p.z, rxy * (1.0 - e2));
  let s = sin(lat);
  let c = cos(lat);
  let nRad = 6378137.0 * inverseSqrt(1.0 - e2 * s * s);
  let rSurf = sqrt((nRad * c) * (nRad * c) + (nRad * (1.0 - e2) * s) * (nRad * (1.0 - e2) * s));
  return length(p) * 6378137.0 - rSurf;
}

// Henyey-Greenstein 相函数（1/(4π) 归一；与 WeatherFxShader.fogHg / 体积云 vcHg 同式）。
fn froxelHg(cosT : f32, g : f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * FROXEL_PI * pow(max(1.0 + g2 - 2.0 * g * cosT, 1e-4), 1.5));
}

// 双叶 HG：mix(前向叶 g1, 后向叶 g2, phaseMix)（与体积云 vcDualPhase 同式；g1 / g2 / mix 由 uniform 传入）。
fn froxelDualPhase(cosT : f32, g1 : f32, g2 : f32, phaseMix : f32) -> f32 {
  return mix(froxelHg(cosT, g1), froxelHg(cosT, g2), phaseMix);
}

// 32 位整数格点哈希 → [0,1)：在世界锚定的 ECEF 米坐标（|p|·R/40 m ≈ 1.6e5）上无浮点精度退化。
fn froxelHashCell(c : vec3<i32>) -> f32 {
  var h : u32 = u32(c.x) * 0x8da6b343u + u32(c.y) * 0xd8163841u + u32(c.z) * 0xcb1ab31fu;
  h = h ^ (h >> 15u);
  h = h * 0x2c1b3c6du;
  h = h ^ (h >> 12u);
  h = h * 0x297a2d39u;
  h = h ^ (h >> 15u);
  return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

// 3D 值噪声（8 角点哈希 + 平滑三线性插值，输出 [0,1]）。
fn froxelValueNoise(p : vec3<f32>) -> f32 {
  let base = floor(p);
  let fr = p - base;
  let blend = fr * fr * (3.0 - 2.0 * fr);
  let cell = vec3<i32>(i32(base.x), i32(base.y), i32(base.z));
  let n000 = froxelHashCell(cell + vec3<i32>(0, 0, 0));
  let n100 = froxelHashCell(cell + vec3<i32>(1, 0, 0));
  let n010 = froxelHashCell(cell + vec3<i32>(0, 1, 0));
  let n110 = froxelHashCell(cell + vec3<i32>(1, 1, 0));
  let n001 = froxelHashCell(cell + vec3<i32>(0, 0, 1));
  let n101 = froxelHashCell(cell + vec3<i32>(1, 0, 1));
  let n011 = froxelHashCell(cell + vec3<i32>(0, 1, 1));
  let n111 = froxelHashCell(cell + vec3<i32>(1, 1, 1));
  let x00 = mix(n000, n100, blend.x);
  let x10 = mix(n010, n110, blend.x);
  let x01 = mix(n001, n101, blend.x);
  let x11 = mix(n011, n111, blend.x);
  return mix(mix(x00, x10, blend.y), mix(x01, x11, blend.y), blend.z);
}
`;

/** 阴影接收端 UBO 字节数（= ShadowMap.SHADOW_RECEIVER_UBO_SIZE；布局单一来源 SHADOW_RECEIVER_OFFSETS）。 */
export const FROXEL_FOG_SHADOW_UNIFORM_BYTES = 512;
/** 雾的斜率偏置系数（tanθ 口径）：雾悬在空中没有自阴影痤疮 → 固定 1 个纹素当量（远小于接收端 8 倍上限 → 影子不被推离物体）。 */
export const FROXEL_FOG_SHADOW_BIAS_SLOPE = 1.0;
/** 固定 3×3 PCF 的纹素半径：偏移 ±1 纹素 × 该值 / params.w（不跑 PCSS）。 */
export const FROXEL_FOG_SHADOW_PCF_TEXELS = 1.0;
/** 级联过渡带占该级联跨度的比例（= 接收端 cssmBlendFraction，ShadowShader.ts）。 */
export const FROXEL_FOG_SHADOW_BLEND_FRACTION = 0.1;

/**
 * froxel 注入的太阳阴影可见度片段（compute，@group(1)）：按雾格子的世界位置采样 CSSM 级联阴影深度图。
 * - 结构体 ShadowUniforms 与 ShadowShader.ts 接收端的 struct ShadowUniforms 逐成员相同（名字 / 顺序 / 类型）——
 *   512 B 接收端 UBO 的布局靠它对上；三个绑定由 VolumetricFog 组 1 的 bind group 提供（缺省 = 兜底全零 UBO + 1×1 depth）。
 * - 只管「太阳项」：可见度 ∈ [0,1]（1 = 全光照）由调用方乘进太阳单散射；环境项 / 透射率 / 噪声不乘。
 * - 走 CSSM 精确路径（相机相对小量 relEye + camToCenter[ci].xyz 乘无平移光源矩阵）；雾点没有表面法线 → 不做 normal offset；
 *   固定 3×3 PCF（9 次 textureSampleCompareLevel —— 非 Level 版本在 compute 里不允许；不跑 PCSS：46 万格子每格 34 次采样太贵，
 *   柔边交给 froxel 分辨率与 3D 纹理线性过滤）。
 * - 阴影关（params.x < 0.5）/ 超出级联覆盖范围 → 1.0（调用方乘 1.0 逐位恒等 → 无阴影源时零回归）。
 */
export const FROXEL_FOG_SHADOW_WGSL = /* wgsl */ `
struct ShadowUniforms {
  cascadeMatrix  : array<mat4x4<f32>, 3>,
  splitEnds      : vec4<f32>,
  texelSizes     : vec4<f32>,
  params         : vec4<f32>,
  cascadeRotProj : array<mat4x4<f32>, 3>,
  camToCenter    : array<vec4<f32>, 3>,
  params2        : vec4<f32>,
  zRanges        : vec4<f32>,
}
@group(1) @binding(0) var<uniform> fogShadow : ShadowUniforms;
@group(1) @binding(1) var fogShadowTex : texture_depth_2d_array;
@group(1) @binding(2) var fogShadowCmp : sampler_comparison;

const FROXEL_SHADOW_BIAS_SLOPE : f32 = ${FROXEL_FOG_SHADOW_BIAS_SLOPE.toFixed(1)};
const FROXEL_SHADOW_PCF_TEXELS : f32 = ${FROXEL_FOG_SHADOW_PCF_TEXELS.toFixed(1)};
const FROXEL_SHADOW_BLEND_FRACTION : f32 = ${FROXEL_FOG_SHADOW_BLEND_FRACTION.toFixed(1)};

// 按视距（归一化单位）选级联；超出覆盖范围返回 -1（无阴影）。与接收端 cssmSelectCascade 同口径。
fn froxelShadowCascade(viewDist : f32) -> i32 {
  if (viewDist < fogShadow.splitEnds.x) { return 0; }
  if (viewDist < fogShadow.splitEnds.y) { return 1; }
  if (viewDist < fogShadow.splitEnds.z) { return 2; }
  return -1;
}

// 固定 3×3 PCF（比较采样器 nearest → 每次 0 / 1；9 次求平均）。不随 params2.x 变（不跑 PCSS）。
fn froxelShadowPcf3x3(uv : vec2<f32>, ci : i32, refDepth : f32) -> f32 {
  let texelUV = FROXEL_SHADOW_PCF_TEXELS / fogShadow.params.w;
  var sum = 0.0;
  for (var dy : i32 = -1; dy <= 1; dy++) {
    for (var dx : i32 = -1; dx <= 1; dx++) {
      let tap = uv + vec2<f32>(f32(dx), f32(dy)) * texelUV;
      sum = sum + textureSampleCompareLevel(fogShadowTex, fogShadowCmp, tap, ci, refDepth);
    }
  }
  return sum / 9.0;
}

// 单个级联的可见度（1 = 全光照，0 = 全影；出界也返回 1）。精确路径：
// pos = relEye + camToCenter[ci].xyz（相机相对级联中心的小量；无 normal offset —— 雾点没有表面法线）。
// 偏置 tanθ 固定取 1.0：biasM = params2.w + texelM * camToCenter[ci].w * FROXEL_SHADOW_BIAS_SLOPE（米）。
fn froxelShadowCascadeFactor(ci : i32, relEye : vec3<f32>) -> f32 {
  let texelW = select(select(fogShadow.texelSizes.x, fogShadow.texelSizes.y, ci == 1), fogShadow.texelSizes.z, ci == 2);
  let zRange = select(select(fogShadow.zRanges.x, fogShadow.zRanges.y, ci == 1), fogShadow.zRanges.z, ci == 2);
  let pos = relEye + fogShadow.camToCenter[ci].xyz;
  let lp = fogShadow.cascadeRotProj[ci] * vec4<f32>(pos, 1.0);
  let proj = lp.xyz / lp.w;
  if (proj.x < -1.0 || proj.x > 1.0 || proj.y < -1.0 || proj.y > 1.0 || proj.z < 0.0 || proj.z >= 1.0) {
    return 1.0;
  }
  let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - 0.5 * proj.y);
  let texelM = texelW * fogShadow.zRanges.w;
  let biasM = fogShadow.params2.w + texelM * fogShadow.camToCenter[ci].w * FROXEL_SHADOW_BIAS_SLOPE;
  let refDepth = proj.z - biasM / (zRange * fogShadow.zRanges.w);
  return froxelShadowPcf3x3(uv, ci, refDepth);
}

// 太阳可见度（1 = 全光照，0 = 全影；阴影关 / 超出覆盖范围恒 1.0）。relEye / viewDist 均为归一化单位（地球半径 = 1）。
// 级联过渡带 [farEnd − band, farEnd]（band = 该级联跨度 × FROXEL_SHADOW_BLEND_FRACTION）内同时算本级联与下一级联，
// 按视距 smoothstep 混合；最后一级在带内淡出到 1.0。带外 w = 0，只算一次。与接收端 cssmShadowFactor 同口径。
fn froxelShadowVisibility(relEye : vec3<f32>, viewDist : f32) -> f32 {
  if (fogShadow.params.x < 0.5) { return 1.0; }
  let ci = froxelShadowCascade(viewDist);
  if (ci < 0) { return 1.0; }
  let farEnd = select(select(fogShadow.splitEnds.x, fogShadow.splitEnds.y, ci == 1), fogShadow.splitEnds.z, ci == 2);
  let nearEnd = select(select(0.0, fogShadow.splitEnds.x, ci == 1), fogShadow.splitEnds.y, ci == 2);
  let band = (farEnd - nearEnd) * FROXEL_SHADOW_BLEND_FRACTION;
  let t = clamp((viewDist - (farEnd - band)) / max(band, 1e-12), 0.0, 1.0);
  let w = t * t * (3.0 - 2.0 * t);
  let f0 = froxelShadowCascadeFactor(ci, relEye);
  var f1 = f0;
  if (w > 0.0) {
    if (ci == 2) {
      f1 = 1.0;
    } else {
      f1 = froxelShadowCascadeFactor(ci + 1, relEye);
    }
  }
  return mix(f0, f1, w);
}
`;

/**
 * froxel 注入（compute）：逐格子算太阳单散射（线性辐射率/米）与段透射率，写入 storage 3D 纹理。
 * 波 H-C：太阳项乘 {@link FROXEL_FOG_SHADOW_WGSL} 的 froxelShadowVisibility（组 1 的 CSSM 级联阴影采样）；
 * u.ambientG.w（太阳增益）≤ 0 时跳过采样（太阳项恒 0）；阴影关时可见度 = 1.0 → 太阳项逐位不变。
 */
export const FROXEL_FOG_INJECT_SHADER = `${FROXEL_FOG_COMMON_WGSL}
@group(0) @binding(0) var<uniform> u : FroxelUniforms;
@group(0) @binding(1) var volumeOut : texture_storage_3d<rgba16float, write>;
${FROXEL_FOG_SHADOW_WGSL}

// 流动噪声密度倍率（1 ± amp·(2n−1)）：世界 ECEF 米坐标 2 倍频值噪声（风平流 + 按 froxel 足迹淡出）；
// compute 里由 if (u.fogCfg.z > 0.0) 门控，amp ≤ 0 时不求值（m = 1 逐位等价无噪声）。
fn froxelNoiseMul(pW : vec3<f32>, tC : f32, tanY : f32, amp : f32) -> f32 {
  let upLen = max(length(u.camPosW.xyz), 1e-12);
  let upW = u.camPosW.xyz / upLen;
  let eh = vec2<f32>(-upW.y, upW.x);
  let el = length(eh);
  var eastW = vec3<f32>(1.0, 0.0, 0.0);
  if (el > 1e-6) {
    eastW = vec3<f32>(eh.x / el, eh.y / el, 0.0);
  }
  let northW = cross(upW, eastW);
  let pM = pW * FROXEL_EARTH_R - eastW * u.flowCfg.x - northW * u.flowCfg.y;
  let footM = tC * (2.0 * max(tanY, 0.0001) / ${FROXEL_FOG_H.toFixed(1)});
  let fade0 = 1.0 - smoothstep(FROXEL_NOISE_SCALE0 * 0.0625, FROXEL_NOISE_SCALE0 * 0.25, footM);
  let fade1 = 1.0 - smoothstep(FROXEL_NOISE_SCALE1 * 0.0625, FROXEL_NOISE_SCALE1 * 0.25, footM);
  let v0 = froxelValueNoise(pM / FROXEL_NOISE_SCALE0) - 0.5;
  let v1 = froxelValueNoise(pM / FROXEL_NOISE_SCALE1 + vec3<f32>(17.3, 5.1, 9.7)) - 0.5;
  let wSum = FROXEL_NOISE_WEIGHT0 + FROXEL_NOISE_WEIGHT1;
  let dev = (v0 * FROXEL_NOISE_WEIGHT0 * fade0 + v1 * FROXEL_NOISE_WEIGHT1 * fade1) / wSum;
  return 1.0 + amp * 2.0 * dev;
}

@compute @workgroup_size(4, 4, 4)
fn froxel_inject(@builtin(global_invocation_id) gid : vec3<u32>) {
  if (gid.x >= ${FROXEL_FOG_W}u || gid.y >= ${FROXEL_FOG_H}u || gid.z >= ${FROXEL_FOG_D}u) {
    return;
  }
  let uv = vec2<f32>((f32(gid.x) + 0.5) / ${FROXEL_FOG_W.toFixed(1)}, (f32(gid.y) + 0.5) / ${FROXEL_FOG_H.toFixed(1)});
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let dirW = u.camFwdS.xyz + u.camRightT.xyz * (ndc.x * u.camRightT.w) + u.camUpT.xyz * (ndc.y * u.camUpT.w);
  let dir = dirW * inverseSqrt(max(dot(dirW, dirW), 1e-12));
  let zN = (f32(gid.z) + 0.5) / ${FROXEL_FOG_D.toFixed(1)};
  let tC = FROXEL_NEAR_M * pow(FROXEL_FAR_RATIO, zN);
  let ds = tC * FROXEL_DS_K;
  let pW = u.camPosW.xyz + dir * (tC / FROXEL_EARTH_R);
  let upLen2 = max(length(u.camPosW.xyz), 1e-12);
  let upW = u.camPosW.xyz / upLen2;
  let hAlt = fogAltM(pW);
  let hRel = max(hAlt - u.fogCfg.x, 0.0);
  let hs = max(u.fogCfg.y, 1.0);
  var rho = exp(-hRel / hs);
  if (u.fogCfg.z > 0.0) {
    rho = rho * froxelNoiseMul(pW, tC, u.camUpT.w, u.fogCfg.z);
  }
  let sigmaLocal = u.camFwdS.w * rho;
  let cosSun = clamp(dot(dir, u.sunDirG.xyz), -1.0, 1.0);
  let phase = FROXEL_PHASE_NORM * froxelDualPhase(cosSun, u.sunDirG.w, u.sunColG.w, u.fogCfg.w);
  let sunMu = max(dot(u.sunDirG.xyz, upW), 0.05);
  let tauSun = u.camFwdS.w * hs * rho / sunMu;
  let tSun = exp(-min(tauSun, 20.0));
  // 波 H-C：太阳项乘 CSSM 阴影可见度 vis（组 1）。relEye = dir * tNorm（相机 → froxel 中心的归一化向量），
  // viewDist = tNorm = tC / FROXEL_EARTH_R。太阳增益 u.ambientG.w ≤ 0 → 太阳项恒 0，省掉阴影采样；
  // 阴影关时 froxelShadowVisibility 立即返回 1.0 → 乘 1.0 逐位恒等（无阴影源零回归）。环境项不乘 vis。
  var vis = 1.0;
  if (u.ambientG.w > 0.0) {
    let tNorm = tC / FROXEL_EARTH_R;
    vis = froxelShadowVisibility(dir * tNorm, tNorm);
  }
  let lPerM = u.sunColG.rgb * (u.ambientG.w * phase * tSun * vis) * rho + u.ambientG.rgb * rho;
  let ts = exp(-sigmaLocal * ds);
  textureStore(volumeOut, vec3<i32>(gid), vec4<f32>(lPerM, ts));
}
`;

/**
 * froxel 合成（全屏 fragment）：沿视线在 [NEAR, min(tEnd, 最大距离)] 间按对数均匀分 steps 段积分，
 * 每段采样 3D 纹理（线性过滤）得（每米内散射 L，切片透射率 a），反解 σ = −ln(a)/ds_froxel 后按本段长度积分。
 * `extinction = false` → 纯加色（输出 alpha = 0，不改场景色 / alpha）；`true` → 预乘 (acc, 1 − T)（会同时消光）。
 * 两种模式共用同一 WGSL 正文，只差注入的 `const FROXEL_EXTINCTION : bool`（死代码消除 + 管线混合态对应）。
 */
export function froxelCompositeShader(extinction: boolean): string {
  return `${FULLSCREEN_VS}${FROXEL_FOG_COMMON_WGSL}
@group(0) @binding(0) var<uniform> u : FroxelUniforms;
@group(0) @binding(1) var volumeTex : texture_3d<f32>;
@group(0) @binding(2) var volumeSmp : sampler;
@group(0) @binding(3) var scenePosTex : texture_2d<f32>;
@group(0) @binding(4) var posSmp : sampler;

const FROXEL_EXTINCTION : bool = ${extinction ? 'true' : 'false'};

// Interleaved gradient noise（Jimenez 2014）：像素坐标 + 时间黄金比相位 → 每帧交错抖动打散分层条带。
fn froxelIgNoise(uv : vec2<f32>) -> f32 {
  let px = uv * vec2<f32>(${FROXEL_FOG_W.toFixed(1)}, ${FROXEL_FOG_H.toFixed(1)});
  let ph = fract(0.06711056 * px.x + 0.00583715 * px.y + 0.61803398875 * u.flowCfg.z);
  return fract(52.9829189 * ph);
}

@fragment
fn fs_composite(in : VSOut) -> @location(0) vec4<f32> {
  let wp = textureSampleLevel(scenePosTex, posSmp, in.uv, 0.0);
  var tEnd = u.rangeCfg.z;
  if (wp.w > 0.5) {
    tEnd = min(tEnd, distance(wp.xyz, u.camPosW.xyz) * FROXEL_EARTH_R);
  }
  if (!(tEnd > FROXEL_NEAR_M)) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  let steps = i32(clamp(u.rangeCfg.x, 1.0, 32.0));
  let invN = 1.0 / f32(steps);
  var jit = 0.5;
  if (u.rangeCfg.y > 0.5) {
    jit = froxelIgNoise(in.uv);
  }
  var acc = vec3<f32>(0.0);
  var trans = 1.0;
  for (var s = 0; s < steps; s++) {
    let f0 = (f32(s) + jit) * invN;
    let f1 = min((f32(s) + 1.0 + jit) * invN, 1.0);
    let t0 = FROXEL_NEAR_M * exp(FROXEL_LN_RATIO * f0);
    let t1 = FROXEL_NEAR_M * exp(FROXEL_LN_RATIO * f1);
    let t1c = min(t1, tEnd);
    if (t1c <= t0) {
      break;
    }
    let ds = t1c - t0;
    let tMid = sqrt(t0 * t1c);
    let zc = clamp(log(tMid / FROXEL_NEAR_M) / FROXEL_LN_RATIO, 0.0, 1.0);
    let s4 = textureSampleLevel(volumeTex, volumeSmp, vec3<f32>(in.uv, zc), 0.0);
    let sigmaF = -log(clamp(s4.a, 1e-6, 1.0)) / max(tMid * FROXEL_DS_K, 1e-3);
    let tr = exp(-sigmaF * ds);
    acc = acc + trans * (s4.rgb * ds);
    trans = trans * tr;
    if (t1c >= tEnd) {
      break;
    }
  }
  var alphaOut = 0.0;
  if (FROXEL_EXTINCTION) {
    alphaOut = clamp(1.0 - trans, 0.0, 1.0);
  }
  return vec4<f32>(acc, alphaOut);
}
`;
}

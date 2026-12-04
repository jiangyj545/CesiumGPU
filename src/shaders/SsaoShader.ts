/**
 * SsaoShader — 屏幕空间环境光遮蔽（SSAO）两个全屏 pass 的 WGSL 与 CPU 侧纯函数。
 *
 *  管线位置：GBufferPass → **SsaoPass（AO + 去噪）** → LightingPass（组 3 binding 9/10
 *  采样 AO，乘到环境光项上）。默认关闭（scene.ssao.enabled = false）时不建任何资源。
 *
 *  算法（2026-12-04 真机校准后定稿）：
 *   1. AO pass（fs_ao）：读 GBuffer 的 gDepth + gNormal。
 *      - 中心像素的视图空间位置 = **像素中心 + 深度纹理线性化**重建（不用 gWorldPos：
 *        后者是归一化 ECEF 的 f32，ULP ≈ 0.76 m，逐像素 ±0.38 m 的量化噪声在远处小俯角下
 *        沿视线放大数米，与真实遮蔽同量级——任何 bias 都区分不开；深度纹理走 GBuffer 自己
 *        的 RTC 光栅化路径，公里级距离上误差毫米级且同一平面内连续）。
 *      - 4×4 旋转噪声构造切线基，32 个半球核样本投影回屏幕。
 *      - 遮蔽判据 = **样本相对「落点像素表面」沿其法线的高度** h = (S − Q)·N_Q：h < −bias
 *        且 |S − Q| ≤ 2·radius 才计入。不用「沿视线的深度差」：法线半球里近似沿视线反方向
 *        的样本会投影回中心像素、深度比表面大，被判成遮蔽——那是地面/楼顶整体变暗的
 *        根因（真机：开阔地面 13.8% 样本假阳性；换判据后 0%）。
 *   2. 去噪 pass（fs_denoise）：4×4 双边滤波，权重 = 视轴深度差高斯 × 法线相似度幂 ×
 *      AO 相似度高斯（边缘保持：暗带边缘不与亮区混色）。
 *      输出 rgba8unorm：R = AO，G = 预览标志（LightingShader 据此直接输出灰度）。
 *
 *  坐标约定：
 *   - 世界坐标 = 归一化 ECEF（米 ÷ 6378137），radius / bias 同单位；
 *   - 视图空间右手系，相机看 −z（Matrix4.lookAt），视轴深度 = −viewPos.z；
 *   - **WebGPU 裁剪空间 z ∈ [0, 1]**，Matrix4.perspective 即按此写（near → 0、far → 1）：
 *        ndc.z = (A·z_view + B) / (−z_view)，A = proj[2].z，B = proj[3].z
 *        ⇒ 视轴深度 D = −z_view = B / (depth + A)
 *     （2026-12-04 真机校准：对 4.6 km 内 8 个像素与「相机射线几何求交」「worldPos 相对
 *        路径」逐米吻合，最小二乘 1/D = d/B + A/B 误差 1e-5）；
 *   - NDC → 纹理 uv：x 半程平移，y 翻转（NDC +1 = 帧缓冲顶行 = 纹理 v 0）；
 *   - 全屏三角形 uv → NDC 竖直翻转 `1.0 - 2.0 * uv.y`（仓库全屏 pass 约定）。
 *
 *  Uniform 布局全 vec4<f32>（Chrome 157+：vec2 8B、vec3/vec4 16B；全 vec4 则两种
 *  对齐规则下布局一致）。相机 UBO 复用 src/renderer/CameraUniforms.ts 的 336B 布局
 *  （含 RTC 尾段 viewRotProj / camHi / camLo）。
 */

/** 半球采样核样本数（= generateSsaoKernel(32)；WGSL `array<vec4<f32>, 32>` 的字面量长度）。 */
export const SSAO_KERNEL_SAMPLES = 32;

/** 旋转噪声纹理边长（= generateSsaoNoise(4)，按屏幕像素平铺）。 */
export const SSAO_NOISE_SIZE = 4;

/** SsaoParams UBO 字节数（cfg vec4 + screen vec4）。 */
export const SSAO_PARAMS_UBO_BYTES = 32;

/** SsaoKernel UBO 字节数（32 × vec4<f32>）。 */
export const SSAO_KERNEL_UBO_BYTES = SSAO_KERNEL_SAMPLES * 16;

/** SsaoDenoiseParams UBO 字节数（cfg vec4 + screen vec4）。 */
export const SSAO_DENOISE_PARAMS_UBO_BYTES = 32;

/** AO 中间纹理格式（R = 遮蔽因子 1 = 全亮）。 */
export const SSAO_RAW_FORMAT: GPUTextureFormat = 'r8unorm';

/** AO 最终纹理格式（R = AO，G = 预览标志）。 */
export const SSAO_AO_FORMAT: GPUTextureFormat = 'rgba8unorm';

/**
 * 遮蔽判据的距离约束倍率：样本 S 与落点表面 Q 的距离 ≤ 本值 × radius 才计入。
 * 排除「S 投到远处表面、按该表面法线算出负高度」的假阳性（如楼后地面上空的样本投到
 * 百米外的高楼面），同时保留进墙数米的真实遮蔽（真机扫描：1.0 → 2.0 接触带再暗 4%）。
 */
export const SSAO_RANGE_MULTIPLIER = 2.0;

/** SSAO 默认参数（米制；SsaoPass 内部换算成归一化单位）。 */
export const SSAO_DEFAULTS = Object.freeze({
  /**
   * 采样半径（米）：楼群场景（楼高 80–260 m、间距 45–60 m、900–1100 m 机位）下约 20–25 px；
   * 2026-12-04 真机 CPU 参考剖面：r=16 贴墙 1 px 带原始 AO 0.79、r=32 为 0.76 且 5–16 px
   * 带整体再暗 3–7%（遮蔽体几乎都在地平线方向，半径越大落入墙体的样本越多）。
   */
  radiusM: 32,
  /**
   * 遮蔽强度倍率（0 = 不压暗）：32 样本硬判据下贴墙 1 px 带约 24% 样本命中、5–8 px 约 16%，
   * 2.5 使去噪后贴墙带 AO ≈ 0.40、5–8 px ≈ 0.60、开阔地面 ≥ 0.99（验收线：贴墙 ≤ 0.6、开阔 ≥ 0.97）。
   */
  intensity: 2.5,
  /**
   * 沿落点表面法线的偏置（米）：吸收 GBuffer 法线（f16、顶点插值）与光栅化面之间的
   * 倾斜误差。深度重建后同一平面上相邻像素深度连续，不再需要按量化步长取值。
   */
  biasM: 0.1,
  /** AO 预览：光照 pass 直接输出 AO 灰度。 */
  preview: false,
  /** 去噪：视轴深度差高斯的 σ（按中心视轴深度的比例）。 */
  denoiseDepthSigma: 0.01,
  /** 去噪：法线相似度权重幂（≥ 0.5）。 */
  denoiseNormalPower: 4,
  /** 去噪：AO 相似度高斯的 σ（边缘保持：暗带边缘 |Δao| ≈ 0.3–0.5 → 权重 ≤ 0.1）。 */
  denoiseAoSigma: 0.2,
});

/**
 * CameraUniforms（规范 9 成员，布局单一来源 src/renderer/CameraUniforms.ts）。
 * `nearFar` 钉 `@align(16)`：uniform 里 vec2 的对齐随浏览器版本漂移（Chrome 157+
 * 按 8B，更早 16B），钉住后 nearFar 恒在 @224，RTC 尾段 viewRotProj @240 /
 * camHi @304 / camLo @320 与 CPU 写入逐成员对应。
 */
export const SSAO_CAMERA_STRUCT_WGSL = /* wgsl */`
struct CameraUniforms {
  viewMatrix      : mat4x4<f32>,   // @0   (64B)
  projMatrix      : mat4x4<f32>,   // @64  (64B)
  viewProjMatrix  : mat4x4<f32>,   // @128 (64B)
  cameraPosition  : vec4<f32>,     // @192 (16B)
  viewportSize    : vec2<f32>,     // @208 (8B)
  @align(16) nearFar : vec2<f32>,  // @224 (8B) x = near, y = far
  viewRotProj     : mat4x4<f32>,   // @240 (64B) RTC: proj·viewRot（view 平移置零）
  camHi           : vec4<f32>,     // @304 (16B) RTC: 相机位置 double-single 高位
  camLo           : vec4<f32>,     // @320 (16B) RTC: 相机位置 double-single 低位
}
`;

/** 全屏三角形顶点着色器（两个 pass 共用；uv → NDC 竖直翻转）。 */
const SSAO_FULLSCREEN_VS = /* wgsl */`
struct SsaoVsOut {
  @builtin(position) pos : vec4<f32>,
  @location(0)       uv  : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> SsaoVsOut {
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(2.0, 0.0),
    vec2<f32>(0.0, 2.0),
  );
  var out: SsaoVsOut;
  // uv(0,0) = 屏幕左上 = NDC(−1, +1)：uv → NDC 竖直翻转 1 − 2·uv.y
  out.pos = vec4<f32>(uvs[vid].x * 2.0 - 1.0, 1.0 - uvs[vid].y * 2.0, 0.0, 1.0);
  out.uv  = uvs[vid];
  return out;
}
`;

/**
 * 深度重建公共函数（两个 pass 共用一份文本；要求已声明 `ssaoParams` 与 `ssaoCamera`）。
 * 两个 pass 的 params / camera 变量名不同，这里通过参数传入，保持文本单一来源。
 */
const SSAO_RECON_FUNCS = /* wgsl */`
// 深度纹理值 → 视轴深度（归一化单位）。WebGPU 裁剪空间 z ∈ [0,1]：D = B / (d + A)，
// A = proj[2].z、B = proj[3].z（见文件头校准）。背景 clear 值 1.0 → D = far，有限值。
fn ssaoLinearDepth(d: f32, proj: mat4x4<f32>) -> f32 {
  return proj[3].z / (d + proj[2].z);
}

// 像素中心（帧缓冲坐标）+ 深度 → 视图空间位置：x = ndc.x·D / P00，y = ndc.y·D / P11，z = −D。
// ndc.y 翻转：帧缓冲 y 向下、NDC y 向上。
fn ssaoReconstructViewPos(fragXY: vec2<f32>, invSize: vec2<f32>, d: f32, proj: mat4x4<f32>) -> vec3<f32> {
  let ndc = vec2<f32>(fragXY.x * invSize.x * 2.0 - 1.0, 1.0 - fragXY.y * invSize.y * 2.0);
  let D = ssaoLinearDepth(d, proj);
  return vec3<f32>(ndc.x / proj[0].x, ndc.y / proj[1].y, -1.0) * D;
}

// 视图矩阵的旋转部分（前三列，去掉平移列）× 世界空间向量 → 视图空间向量。
fn ssaoViewRotate(worldVec: vec3<f32>, view: mat4x4<f32>) -> vec3<f32> {
  return view[0].xyz * worldVec.x + view[1].xyz * worldVec.y + view[2].xyz * worldVec.z;
}
`;

/**
 * AO pass 片元着色器。
 * 组 0：@0 SsaoParams、@1 SsaoKernel、@2 CameraUniforms；
 * 组 1：@0 gNormal（rgba16float）、@1 gDepth（depth32float）、@2 旋转噪声（rgba32float，4×4）。
 */
export const SSAO_AO_WGSL = /* wgsl */`${SSAO_CAMERA_STRUCT_WGSL}
// ── SSAO AO pass：GBuffer 深度 + 法线 → 遮蔽因子（r8unorm）──────────────────
struct SsaoParams {
  cfg    : vec4<f32>,   // x = radius, y = bias, z = intensity, w = sampleCount（长度为归一化单位）
  screen : vec4<f32>,   // x = width, y = height, z = 1/width, w = 1/height
}

struct SsaoKernel {
  // 长度 32 = SSAO_KERNEL_SAMPLES（全仓 uniform 布局守卫要求数组长度写成字面量，改动时同步）
  samples : array<vec4<f32>, 32>,
}

@group(0) @binding(0) var<uniform> ssaoParams : SsaoParams;
@group(0) @binding(1) var<uniform> ssaoKernel : SsaoKernel;
@group(0) @binding(2) var<uniform> ssaoCamera : CameraUniforms;
@group(1) @binding(0) var ssaoNormal : texture_2d<f32>;
@group(1) @binding(1) var ssaoDepth  : texture_depth_2d;
@group(1) @binding(2) var ssaoNoise  : texture_2d<f32>;
${SSAO_RECON_FUNCS}${SSAO_FULLSCREEN_VS}
@fragment
fn fs_ao(in: SsaoVsOut) -> @location(0) vec4<f32> {
  let px = vec2<i32>(in.pos.xy);
  let depthCenter = textureLoad(ssaoDepth, px, 0);
  let nRaw = textureLoad(ssaoNormal, px, 0).xyz;
  // 背景（深度 clear = 1）/ unlit（零法线标记）：不遮蔽
  if (depthCenter >= 1.0 || dot(nRaw, nRaw) < 0.5) {
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
  }

  let radius    = ssaoParams.cfg.x;
  let bias      = ssaoParams.cfg.y;
  let intensity = ssaoParams.cfg.z;
  // 32 = SSAO_KERNEL_SAMPLES
  let count     = min(32u, u32(max(1.0, ssaoParams.cfg.w)));
  // 距离约束的平方：|S − Q| ≤ RANGE_MULTIPLIER · radius
  let rangeMax2 = radius * radius * ${(SSAO_RANGE_MULTIPLIER * SSAO_RANGE_MULTIPLIER).toFixed(1)};

  // 中心像素：像素中心 + 深度重建（不用 gWorldPos，见文件头）
  let P  = ssaoReconstructViewPos(in.pos.xy, ssaoParams.screen.zw, depthCenter, ssaoCamera.projMatrix);
  let Nv = normalize(ssaoViewRotate(normalize(nRaw), ssaoCamera.viewMatrix));

  // 随机旋转的切线基：4×4 噪声纹理（cosφ, sinφ）按屏幕像素平铺（4 = SSAO_NOISE_SIZE）。
  // randDir 恰与法线共线时 tRaw ≈ 0：除以 max(length, 1e-6) 得到零切线（样本退化到
  // B / Nv 分量），不会产生 NaN。
  let noisePx = px % 4;
  let noiseCs = textureLoad(ssaoNoise, noisePx, 0).xy;
  let randDir = vec3<f32>(noiseCs.x, noiseCs.y, 0.0);
  let tRaw = randDir - Nv * dot(randDir, Nv);
  let T = tRaw / max(length(tRaw), 1e-6);
  let B = cross(Nv, T);

  var occlusion = 0.0;
  for (var i: u32 = 0u; i < count; i = i + 1u) {
    let k = ssaoKernel.samples[i].xyz;
    let S = P + (T * k.x + B * k.y + Nv * k.z) * radius;
    let clip = ssaoCamera.projMatrix * vec4<f32>(S, 1.0);
    // clip.w = 视轴深度；≤ 0 的样本在相机背后
    if (clip.w <= 0.0) { continue; }
    let ndc = clip.xy / clip.w;
    // NDC → 纹理 uv：x 半程平移；y 翻转（NDC +1 = 帧缓冲顶行 = 纹理 v 0）
    let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - 0.5 * ndc.y);
    // 「不在界内」写法：NaN 比较恒 false → 同样被跳过，vec2<i32> 转换不会遇到 NaN
    if (!(suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0)) { continue; }
    let spx = vec2<i32>(suv * ssaoParams.screen.xy);
    let sd = textureLoad(ssaoDepth, spx, 0);
    // 落点是背景：样本在空中、没有被任何表面遮挡
    if (sd >= 1.0) { continue; }
    // 落点像素的表面：位置（深度重建）与法线（GBuffer）
    let Q = ssaoReconstructViewPos(vec2<f32>(spx) + vec2<f32>(0.5, 0.5), ssaoParams.screen.zw, sd, ssaoCamera.projMatrix);
    let nqRaw = textureLoad(ssaoNormal, spx, 0).xyz;
    let NQ = select(Nv, normalize(ssaoViewRotate(normalize(nqRaw), ssaoCamera.viewMatrix)), dot(nqRaw, nqRaw) > 0.5);
    let dSQ = S - Q;
    // 遮蔽判据：样本在落点表面之下（沿其法线，深于 bias）且离该表面不超过 RANGE_MULTIPLIER·radius
    let h = dot(dSQ, NQ);
    if (h < -bias && dot(dSQ, dSQ) <= rangeMax2) {
      occlusion += 1.0;
    }
  }
  let ao = clamp(1.0 - (occlusion / f32(count)) * intensity, 0.0, 1.0);
  return vec4<f32>(ao, ao, ao, 1.0);
}
`;

/**
 * 去噪 pass 片元着色器：4×4 双边滤波（深度感知 + 法线感知 + AO 相似度边缘保持）。
 * 组 0：@0 SsaoDenoiseParams、@1 CameraUniforms；
 * 组 1：@0 rawAO（r8unorm）、@1 gDepth、@2 gNormal。
 */
export const SSAO_DENOISE_WGSL = /* wgsl */`${SSAO_CAMERA_STRUCT_WGSL}
// ── SSAO 去噪 pass：4×4 双边滤波，输出 R = AO、G = 预览标志 ───────────────────
struct SsaoDenoiseParams {
  cfg    : vec4<f32>,   // x = depthSigma（视轴深度比例）, y = normalPower, z = preview（0/1）, w = aoSigma
  screen : vec4<f32>,   // x = width, y = height, z = 1/width, w = 1/height
}

@group(0) @binding(0) var<uniform> ssaoDenoiseParams : SsaoDenoiseParams;
@group(0) @binding(1) var<uniform> ssaoDenoiseCamera  : CameraUniforms;
@group(1) @binding(0) var ssaoRawAo  : texture_2d<f32>;
@group(1) @binding(1) var ssaoDnDepth : texture_depth_2d;
@group(1) @binding(2) var ssaoDnNormal : texture_2d<f32>;
${SSAO_RECON_FUNCS}${SSAO_FULLSCREEN_VS}
@fragment
fn fs_denoise(in: SsaoVsOut) -> @location(0) vec4<f32> {
  let px = vec2<i32>(in.pos.xy);
  let preview = ssaoDenoiseParams.cfg.z;
  let depthCenter = textureLoad(ssaoDnDepth, px, 0);
  let cnRaw = textureLoad(ssaoDnNormal, px, 0).xyz;
  // 中心是背景 / unlit：不遮蔽，预览标志照常透传
  if (depthCenter >= 1.0 || dot(cnRaw, cnRaw) < 0.5) {
    return vec4<f32>(1.0, preview, 0.0, 1.0);
  }
  let aoC = textureLoad(ssaoRawAo, px, 0).r;
  let cN = normalize(ssaoViewRotate(normalize(cnRaw), ssaoDenoiseCamera.viewMatrix));
  // 深度感知：σ 随中心视轴深度成比例（远处像素覆盖更多米，容差同步放大）
  let cDepth = ssaoLinearDepth(depthCenter, ssaoDenoiseCamera.projMatrix);
  let sigma = max(cDepth * ssaoDenoiseParams.cfg.x, 1e-12);

  var sum  = 0.0;
  var wsum = 0.0;
  for (var j: i32 = -1; j <= 2; j = j + 1) {
    for (var i: i32 = -1; i <= 2; i = i + 1) {
      let q = px + vec2<i32>(i, j);
      let sd = textureLoad(ssaoDnDepth, q, 0);
      // 背景 tap 不参与（不把天空的 AO=1 混进楼边）
      if (sd >= 1.0) { continue; }
      let nnRaw = textureLoad(ssaoDnNormal, q, 0).xyz;
      let nnLen2 = dot(nnRaw, nnRaw);
      // unlit tap 不参与（法线无意义）
      if (nnLen2 < 0.5) { continue; }
      let nQ = normalize(ssaoViewRotate(normalize(nnRaw), ssaoDenoiseCamera.viewMatrix));
      let dDepth = abs(ssaoLinearDepth(sd, ssaoDenoiseCamera.projMatrix) - cDepth);
      let aoQ = textureLoad(ssaoRawAo, q, 0).r;
      // 边缘保持：AO 相似度高斯——暗带边缘（|Δao| ≈ 0.3–0.5）权重 ≤ 0.1，不与亮区混色；
      // 样本噪声（|Δao| ≈ 0.1）权重 ≈ 0.6，仍被平滑
      let w = exp(-dDepth / sigma)
            * pow(max(dot(nQ, cN), 0.0), ssaoDenoiseParams.cfg.y)
            * exp(-abs(aoQ - aoC) / max(ssaoDenoiseParams.cfg.w, 1e-4));
      sum  += w * aoQ;
      wsum += w;
    }
  }
  let ao = select(1.0, sum / wsum, wsum > 1e-6);
  return vec4<f32>(ao, preview, 0.0, 1.0);
}
`;

// ── CPU 侧纯函数（与 WGSL 同式；单测 / 离线验证用）──────────────────────────

/** 三元向量（与 Cartesian3 无关的纯数组形式，便于逐分量对账）。 */
export type Vec3Tuple = [number, number, number];

/**
 * 深度纹理值 → 视轴深度（WGSL `ssaoLinearDepth` 同式）。
 * WebGPU 裁剪空间 z ∈ [0,1]：D = proj[3].z / (depth + proj[2].z)（`projMatrix` 为 16 元素列主序）。
 * near → depth 0 → D = near；far → depth 1 → D = far。
 */
export function ssaoLinearizeDepth(depth: number, projMatrix: ArrayLike<number>): number {
  return projMatrix[14] / (depth + projMatrix[10]);
}

/**
 * 像素中心（帧缓冲坐标，如 `(x + 0.5, y + 0.5)`）+ 深度 → 视图空间位置（WGSL
 * `ssaoReconstructViewPos` 同式）。`invSize` = (1/width, 1/height)。
 */
export function ssaoReconstructViewPos(
  fragXY: [number, number],
  invSize: [number, number],
  depth: number,
  projMatrix: ArrayLike<number>,
): Vec3Tuple {
  const ndcX = fragXY[0] * invSize[0] * 2 - 1;
  const ndcY = 1 - fragXY[1] * invSize[1] * 2;
  const D = ssaoLinearizeDepth(depth, projMatrix);
  return [(ndcX / projMatrix[0]) * D, (ndcY / projMatrix[5]) * D, -D];
}

/**
 * 视图矩阵的旋转部分 × 向量 → 视图空间向量（WGSL `ssaoViewRotate` 同式）。
 * `viewMatrix` 为 16 元素**列主序**（Matrix4.values）；只用前三列的 xyz（平移列不参与）。
 */
export function ssaoViewTransform(rel: Vec3Tuple, viewMatrix: ArrayLike<number>): Vec3Tuple {
  const vx = viewMatrix[0] * rel[0] + viewMatrix[4] * rel[1] + viewMatrix[8] * rel[2];
  const vy = viewMatrix[1] * rel[0] + viewMatrix[5] * rel[1] + viewMatrix[9] * rel[2];
  const vz = viewMatrix[2] * rel[0] + viewMatrix[6] * rel[1] + viewMatrix[10] * rel[2];
  return [vx, vy, vz];
}

/**
 * 视图空间位置 → 纹理 uv（WGSL `fs_ao` 的投影段同式）。
 * `projMatrix` 为 16 元素列主序；WebGPU 投影下 clip.w = −viewPos.z（视轴深度）。
 * 返回 `w = clip.w`：≤ 0 表示在相机背后，调用方应跳过该样本。
 */
export function ssaoProjectToUv(
  viewPos: Vec3Tuple,
  projMatrix: ArrayLike<number>,
): { u: number; v: number; w: number } {
  const x = viewPos[0], y = viewPos[1], z = viewPos[2];
  const cx = projMatrix[0] * x + projMatrix[4] * y + projMatrix[8] * z + projMatrix[12];
  const cy = projMatrix[1] * x + projMatrix[5] * y + projMatrix[9] * z + projMatrix[13];
  const cw = projMatrix[3] * x + projMatrix[7] * y + projMatrix[11] * z + projMatrix[15];
  if (!(cw > 0)) return { u: Number.NaN, v: Number.NaN, w: cw };
  const ndcX = cx / cw;
  const ndcY = cy / cw;
  return { u: ndcX * 0.5 + 0.5, v: 0.5 - 0.5 * ndcY, w: cw };
}

/**
 * 遮蔽判据（WGSL `fs_ao` 判据段同式）：样本 S 相对落点表面 Q 沿其法线 NQ 的高度
 * h = (S − Q)·NQ；`h < −bias` 且 `|S − Q| ≤ rangeMultiplier × radius` 才算被遮蔽。
 * 返回高度 h（供调试 / 阈值扫描）。
 */
export function ssaoOcclusionHeight(
  samplePos: Vec3Tuple,
  surfacePos: Vec3Tuple,
  surfaceNormal: Vec3Tuple,
): number {
  return (samplePos[0] - surfacePos[0]) * surfaceNormal[0]
       + (samplePos[1] - surfacePos[1]) * surfaceNormal[1]
       + (samplePos[2] - surfacePos[2]) * surfaceNormal[2];
}

/**
 * 由视图空间法线与随机角构造切线 T / 副切线 B（WGSL `fs_ao` 同式）：
 * `tRaw = randDir − N·dot(randDir, N)`，`T = tRaw / max(|tRaw|, 1e-6)`，`B = N × T`
 * （`randDir = (cosφ, sinφ, 0)`；与法线共线时 T 退化为零向量，不产生 NaN）。
 * `normal` 无效（零向量）时返回 null（调用方跳过）。
 */
export function ssaoTangentFrame(
  normal: Vec3Tuple,
  angleRad: number,
): { t: Vec3Tuple; b: Vec3Tuple } | null {
  const nMag = Math.hypot(normal[0], normal[1], normal[2]);
  if (!(nMag > 1e-12)) return null;
  const nx = normal[0] / nMag, ny = normal[1] / nMag, nz = normal[2] / nMag;
  const rx = Math.cos(angleRad), ry = Math.sin(angleRad);
  const dn = rx * nx + ry * ny;
  const tRaw: [number, number, number] = [rx - nx * dn, ry - ny * dn, -nz * dn];
  const inv = 1 / Math.max(Math.hypot(tRaw[0], tRaw[1], tRaw[2]), 1e-6);
  const tx = tRaw[0] * inv, ty = tRaw[1] * inv, tz = tRaw[2] * inv;
  // B = N × T
  return {
    t: [tx, ty, tz],
    b: [ny * tz - nz * ty, nz * tx - nx * tz, nx * ty - ny * tx],
  };
}

export default SSAO_AO_WGSL;

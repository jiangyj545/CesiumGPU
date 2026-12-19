/**
 * ShadowShader — A1 CSSM 级联阴影着色器。
 *
 * 两个独立 WGSL 片段：
 *  1. {@link SHADOW_DEPTH_SHADER} — caster 侧 depth-only 顶点着色器。
 *     管线无颜色目标、无 fragment 阶段（WebGPU 允许：fragment 仅在存在
 *     color targets 时必需）。组 0 为每级联的 ShadowView（96 B = 无平移的光源
 *     矩阵 + double-single 级联中心；每级联一个 bind group，同一 UBO 按 256B
 *     对齐偏移），组 1 **复用 G-Buffer 管线的 BGL1**（model UBO + baseColor
 *     纹理 + 采样器）——Primitive 的 `_opaqueModelBindGroup` 按对象身份绑定
 *     布局，因此阴影管线必须以 `opaquePipeline.getBindGroupLayout(1)` 建管线
 *     才能共用该 bind group（同 buildUnlitPipeline 的身份复用先例）。
 *     第③波起三条裁剪路径与 GBufferShader.vs_main 逐式对齐：带 origin 的 RTC
 *     图元（flag = 1）与矩阵 RTC 图元（flag = 2）此前根本不投影（只乘了
 *     modelMatrix、没读模型 UBO 尾段的 originHi / originLo），现在与世界坐标
 *     图元一样先减「级联中心」再乘无平移的光源矩阵——这条精度路径同时是
 *     阴影 acne 的修法。
 *
 *  2. {@link SHADOW_RECEIVER_MODULE} — receiver 侧采样片段，由
 *     LightingShader 的 `injectShadowCore()` 以锚点替换注入 SHADER_CORE
 *     （组 2 uniform + texture_depth_2d_array + sampler_comparison）。
 *     v2：位置由调用方从场景深度重建成「相对相机」的向量，模块内换到「相对级联
 *     中心」再乘无平移矩阵（精确路径）；偏置是世界单位；滤波按 params2.x 选
 *     3×3 PCF 或 PCSS（接触硬化软阴影）。接收端 UBO 是 512 B：前 240 B 的旧
 *     字段仍由 OceanFFTShader 里那份旧接收端（绝对坐标 + 归一化 depthBias）
 *     读，本模块不读它们。第③波第 2 轮：单个级联的评估抽成 cssmCascadeFactor，
 *     cssmShadowFactor 只负责选级联 + 级联过渡混合（远边界的一段带内同时采两个
 *     级联、按视距 smoothstep 混合）；斜率偏置的 tanθ 夹取 3 → 8（低太阳角）。
 *     第③波第 3 轮：并入地表深度偏置的精确反解（src/shadow/shadowGroundBias.ts 的
 *     {@link SHADOW_GROUND_BIAS_WGSL}：cssmUndoGroundBias）——G-Buffer 对贴地面 / 近地 Model 等
 *     图元做了深度偏置，由深度重建的接收点因此朝相机偏了约 1.5 m（60 m 外；更近按 δ/(1+δ/z)
 *     递减）；G-Buffer 把本片元实际施加的偏置量编码在位置纹理 w 里，调用方（LOOP_SHADOWED）按
 *     `w < cssmGroundBiasFlagMax` 识别后用 cssmUndoGroundBias 闭式还原视深（不读 worldPos 的 xyz）。
 *
 * CPU 参考（逐式对着色器、逐步 f32 舍入）：src/shadow/shadowMath.ts（caster / receiver 链）与
 * src/shadow/shadowGroundBias.ts（地表偏置补偿）；pcssVisibility / cascadeBlendWeight /
 * cssmVogelOffset / cssmIgn 是 f64。
 * UBO 布局单一来源：src/shadow/ShadowMap.ts（SHADOW_VIEW_UBO_SIZE /
 * SHADOW_RECEIVER_OFFSETS）。
 */
import { SHADOW_GROUND_BIAS_WGSL } from '../shadow/shadowGroundBias';

/**
 * Caster depth-only 顶点着色器。
 * 顶点布局与 G-Buffer 一致（arrayStride 32，location 0 = position），
 * 但只声明 position —— 阴影深度不需要 normal/uv。
 */
export const SHADOW_DEPTH_SHADER = /* wgsl */`
// ── Uniforms ──────────────────────────────────────────────────────────────────

// 级联光源矩阵（每级联一个 bind group：同一 UBO 按 256B 对齐偏移，绑定前 96B）。
// 布局单一来源：src/shadow/ShadowMap.ts（SHADOW_VIEW_UBO_SIZE）。全 vec4 / mat4x4。
//   lightRotProj : @0   正交投影 × 光源旋转，平移列 = 0（顶点先减级联中心再乘它）
//   centerHi     : @64  级联中心 double-single 高位（xyz；w 未用）
//   centerLo     : @80  级联中心低位（xyz；w 未用）
struct ShadowView {
  lightRotProj : mat4x4<f32>,
  centerHi     : vec4<f32>,
  centerLo     : vec4<f32>,
}

@group(0) @binding(0) var<uniform> shadowView : ShadowView;

// Model uniforms — 与 GBufferShader 的 ModelUniforms 逐字相同（含注释；tests/shadow/
// shadowShader.spec 逐字对账）。组 1 按身份复用 G-Buffer 管线的 BGL1，才能共用
// Primitive 的模型 bind group；深度绘制不读 normalMatrix / originLo.w，但布局必须占位。
struct ModelUniforms {
  modelMatrix  : mat4x4<f32>,
  normalMatrix : mat4x4<f32>,  // upper-left 3x3 of inverse-transpose model matrix
  originHi     : vec4<f32>,    // @128 RTC: 几何中心高位（真 WGS84 归一化），w=flag(1=RTC)
  originLo     : vec4<f32>,    // @144 RTC: 中心低位；顶点 attribute = 相对中心偏移
}

@group(1) @binding(0) var<uniform> model : ModelUniforms;

// ── Depth-only vertex ─────────────────────────────────────────────────────────

// 三条裁剪路径与 GBufferShader.vs_main 逐式对齐，只是把「相机」换成「级联中心」：
// 顶点先变成「相对级联中心」的小量（米到公里），再乘无平移的光源矩阵——不再有
// 「O(1) 的绝对坐标 × 带 O(1) 平移的矩阵」带来的约 0.4 m 深度量化网格（acne 根因）。
// 精度：originHi − centerHi 是同量级 f32 相减（Sterbenz：相差不到 2 倍的两个 f32
// 相减精确），低位是小量、相加也精确；rel 的 f32 相对精度 6e-8 → 亚毫米。
// CPU 参考：src/shadow/shadowMath.ts 的 shadowCasterClipRel。
@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
  if (model.originHi.w > 1.5) {
    // 矩阵 RTC（flag = 2，须在 flag = 1 分支之前）：顶点 = 模型局部坐标，平移在 originHi / Lo。
    let p3 = vec3<f32>(position);
    let m3 = model.modelMatrix;
    let local = vec3<f32>(
      m3[0][0] * p3.x + m3[1][0] * p3.y + m3[2][0] * p3.z,
      m3[0][1] * p3.x + m3[1][1] * p3.y + m3[2][1] * p3.z,
      m3[0][2] * p3.x + m3[1][2] * p3.y + m3[2][2] * p3.z);
    let pRelCenter = local + model.originLo.xyz
                   + (model.originHi.xyz - shadowView.centerHi.xyz)
                   - shadowView.centerLo.xyz;
    return shadowView.lightRotProj * vec4<f32>(pRelCenter, 1.0);
  } else if (model.originHi.w > 0.5) {
    // origin RTC（flag = 1）：顶点 = 相对几何中心的偏移。
    let dHi = model.originHi.xyz - shadowView.centerHi.xyz;
    let dLo = model.originLo.xyz - shadowView.centerLo.xyz;
    let pRelCenter = position + dHi + dLo;
    return shadowView.lightRotProj * vec4<f32>(pRelCenter, 1.0);
  }
  // 世界坐标图元（flag = 0）：先按模型矩阵得到 f32 世界坐标（与 G-Buffer 同式、同一个
  // 量化后的位置），再减级联中心。
  let worldPos4 = model.modelMatrix * vec4<f32>(position, 1.0);
  let pRelCenter = worldPos4.xyz - shadowView.centerHi.xyz - shadowView.centerLo.xyz;
  return shadowView.lightRotProj * vec4<f32>(pRelCenter, 1.0);
}
`;

/**
 * Receiver 采样模块（注入 Lighting SHADER_CORE，位于 fs_main 之前）。
 *
 * ShadowUniforms 布局（512B，与 ShadowMap.updateFrame / SHADOW_RECEIVER_OFFSETS 一一对应）：
 *   cascadeMatrix  : array<mat4x4<f32>, 3>  // @0    绝对光源 view-proj（旧字段，本模块不读）
 *   splitEnds      : vec4<f32>              // @192  级联远边界（归一化单位）
 *   texelSizes     : vec4<f32>              // @208  每级联纹素世界尺寸（归一化）
 *   params         : vec4<f32>              // @224  x=enabled y=depthBias(归一化，旧字段)
 *                                          //       z=normalOffsetScale w=mapSize
 *   cascadeRotProj : array<mat4x4<f32>, 3>  // @240  无平移的光源矩阵（精确路径）
 *   camToCenter    : array<vec4<f32>, 3>    // @432  xyz = 相机位置 − 级联中心（CPU f64 相减后转 f32）；
 *                                          //       w = slopeBiasTexels（斜率偏置，三个级联同值）
 *   params2        : vec4<f32>              // @480  x=滤波(0=3×3 PCF,1=PCSS) y=softness
 *                                          //       z=maxRadiusTexels w=depthBiasMeters(米)
 *   zRanges        : vec4<f32>              // @496  xyz = 每级联 zFar−zNear（归一化），
 *                                          //       w = EARTH_SCALE（米 / 归一化；归一化 × w = 米）
 *
 * 场景深度纹素（组 1 binding 4，gDepthShadow）在本模块里声明（全仓唯一一处——LightingShader /
 * LightingPass 只使用）；调用方（LOOP_SHADOWED）负责由它重建 relEye 并传入像素坐标 / 法线 /
 * 视距。本模块只做「位置 → 光源 uv / 参考深度 → 滤波」。
 *
 * 比较采样器 shadowCmp（ShadowMap.prepare 里 createSampler({ compare: 'less' })，没给过滤方式，
 * WebGPU 缺省 nearest）：每次比较只出 0 / 1，没有硬件双线性——3×3 PCF 只有 10 档、PCSS 的 22 点
 * 求平均只有 23 档。改成 linear 过滤是后续项（会改变全部偏置调参，需重扫验收 S2）。
 */
export const SHADOW_RECEIVER_MODULE = /* wgsl */`
// ── A1 CSSM 级联阴影（组 2；v2 = 精确路径 + PCSS，第③波）──────────────────────
//
// ShadowUniforms 512B，布局单一来源：src/shadow/ShadowMap.ts 的 SHADOW_RECEIVER_OFFSETS。
// 全部 vec4 / mat4x4——uniform 里 vec2 的对齐随浏览器版本漂移（见 GBufferShader 的
// CameraUniforms 注释），全 vec4 则两种规则下布局相同。
//   cascadeMatrix  : array<mat4x4<f32>, 3>  // @0    绝对光源 view-proj（旧字段，本模块不读）
//   splitEnds      : vec4<f32>              // @192  级联远边界（归一化单位）
//   texelSizes     : vec4<f32>              // @208  每级联纹素世界尺寸（归一化）
//   params         : vec4<f32>              // @224  x=enabled y=depthBias(归一化，旧字段)
//                                          //       z=normalOffsetScale w=mapSize
//   cascadeRotProj : array<mat4x4<f32>, 3>  // @240  无平移的光源矩阵（精确路径）
//   camToCenter    : array<vec4<f32>, 3>    // @432  xyz = 相机位置 − 级联中心（CPU f64 相减后转 f32）；
//                                          //       w = slopeBiasTexels（斜率偏置，三个级联同值）
//   params2        : vec4<f32>              // @480  x=滤波(0=3×3 PCF,1=PCSS) y=softness
//                                          //       z=maxRadiusTexels w=depthBiasMeters(米)
//   zRanges        : vec4<f32>              // @496  xyz = 每级联 zFar−zNear（归一化），
//                                          //       w = EARTH_SCALE（米 / 归一化；归一化 × w = 米）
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

@group(2) @binding(0) var<uniform> shadow     : ShadowUniforms;
@group(2) @binding(1) var           shadowTex : texture_depth_2d_array;
@group(2) @binding(2) var           shadowCmp : sampler_comparison;
// ↑ 比较采样器是 nearest 过滤（createSampler({ compare: 'less' }) 未给 magFilter / minFilter）：
//   每次比较只有 0 / 1。改成 linear 过滤是后续项（会改变全部偏置调参，需重扫验收 S2）。

${SHADOW_GROUND_BIAS_WGSL}

// 场景深度（G-Buffer 的 depth32float，LightingPass 组 1 binding 4）：接收点位置由调用方
// （LightingShader 的 LOOP_SHADOWED）用它按「像素中心射线 + 线性化深度」重建。
// **全仓唯一一处声明**——LightingShader / LightingPass 只使用、不再声明（两处都声明 = 着色器
// 创建即报 redefinition；都不声明 = unresolved）。只有带 CSSM 的变体注入本模块，所以只有
// 它们声明这个绑定；组 1 布局里 binding 4 恒存在，着色器没用到即可。
@group(1) @binding(4) var gDepthShadow : texture_depth_2d;

// 按视距（归一化单位）选级联；超出覆盖范围返回 -1（无阴影）。
fn cssmSelectCascade(viewDist: f32) -> i32 {
  if (viewDist < shadow.splitEnds.x) { return 0; }
  if (viewDist < shadow.splitEnds.y) { return 1; }
  if (viewDist < shadow.splitEnds.z) { return 2; }
  return -1;
}

// interleaved gradient noise（交错梯度噪声）：屏幕坐标 → [0, 1)，帧间不变，只用来旋转
// 采样盘打散噪点。与 TS 导出 cssmIgn 同式。
fn cssmIgn(px: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
}

// Vogel 盘第 i / n 个采样点（单位圆内：半径 sqrt((i + 0.5) / n)、方位 i × 黄金角）再旋转 rot。
// 与 TS 导出 cssmVogelOffset 同式。
fn cssmVogel(i: i32, n: i32, rot: f32) -> vec2<f32> {
  let r = sqrt((f32(i) + 0.5) / f32(n));
  let theta = f32(i) * 2.39996323 + rot;
  return vec2<f32>(cos(theta), sin(theta)) * r;
}

// 3×3 PCF comparison 采样（低开销档；也是 PCSS 半影窄到约 1 个纹素时的回退）。
// 返回 1 = 全光照，0 = 全影。
fn cssmPcf3x3(uv: vec2<f32>, ci: i32, refDepth: f32) -> f32 {
  let texelUV = 1.0 / shadow.params.w;
  var sum = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dx: i32 = -1; dx <= 1; dx++) {
      let tap = uv + vec2<f32>(f32(dx), f32(dy)) * texelUV;
      sum += textureSampleCompareLevel(shadowTex, shadowCmp, tap, ci, refDepth);
    }
  }
  return sum / 9.0;
}

// 过渡带占该级联跨度（远边界 − 近边界）的比例：带内同时采本级联与下一级联，按视距 smoothstep 混合
// （见下面的 cssmShadowFactor）。与 TS 导出 SHADOW_CASCADE_BLEND_FRACTION（src/shadow/shadowMath.ts）
// 同值。
const cssmBlendFraction: f32 = 0.1;

// 单个级联的完整评估（1 = 全光照，0 = 全影）。返回 1 也表示「不管阴影」（出界）。
//   ci       = 级联序号 0 / 1 / 2，由调用方给定（cssmShadowFactor 的过渡混合会连续两次调用、
//              各给一个级联）
//   px       = 像素坐标（in.pos.xy）——只用来算噪声、旋转采样盘
//   relEye   = 相机 → 像素的世界空间向量：调用方（LightingShader 的 LOOP_SHADOWED）用上面
//              声明的场景深度纹素 gDepthShadow 按「像素中心射线 + 线性化深度」重建
//   normal   = 表面法线
//
// 精确路径（设计稿 S3）：位置全程是「相对级联中心」的小量，乘无平移的光源矩阵；偏置是
// 世界单位（params2.w = depthBiasMeters），三个级联一致。CPU 参考：src/shadow/shadowMath.ts
// 的 shadowReceiverLookup / pcssVisibility。
fn cssmCascadeFactor(ci: i32, px: vec2<f32>, relEye: vec3<f32>, normal: vec3<f32>) -> f32 {
  let mapSize = shadow.params.w;
  let texelW = select(
    select(shadow.texelSizes.x, shadow.texelSizes.y, ci == 1),
    shadow.texelSizes.z,
    ci == 2);
  let zRange = select(
    select(shadow.zRanges.x, shadow.zRanges.y, ci == 1),
    shadow.zRanges.z,
    ci == 2);

  // Normal-offset bias：沿地表法线把采样点抬离表面一个纹素量级，
  // 消除球面/瓦片斜面上的自阴影痤疮（斜率越大抬得越多）。
  let relC = relEye + shadow.camToCenter[ci].xyz;
  let offsetPos = relC + normal * (texelW * shadow.params.z);
  let lp   = shadow.cascadeRotProj[ci] * vec4<f32>(offsetPos, 1.0);
  let proj = lp.xyz / lp.w;

  // 出界判定用 NDC：xy ∈ [-1,1]，z ∈ [0,1]（z>=1 远平面外 / z<0 太阳侧外）。
  if (proj.x < -1.0 || proj.x > 1.0 || proj.y < -1.0 || proj.y > 1.0 || proj.z < 0.0 || proj.z >= 1.0) {
    return 1.0;
  }

  // NDC → 纹理 UV：x 半程平移；y 翻转（NDC +1 = 帧缓冲顶行 = 纹理 v 0）。
  let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - 0.5 * proj.y);

  // 单位约定：位置 / 纹素尺寸 / 深度都是归一化单位（地球半径 = 1），带 "_M" 后缀的才是米；
  // 归一化长度 × zRanges.w（EARTH_SCALE）= 米，深度差要先乘该级联的归一化跨度 zRange 才是长度。
  let texelM = texelW * shadow.zRanges.w;   // 一个纹素的米数（归一化 × 米 / 归一化）

  // 光传播方向（世界）：cascadeRotProj = 正交 × 旋转，旋转的第 3 行（z 基）就是它——正交基 →
  // 取第 3 行（三个 [列][2]）再归一化即可。
  let lightZ = normalize(vec3<f32>(shadow.cascadeRotProj[ci][0][2], shadow.cascadeRotProj[ci][1][2], shadow.cascadeRotProj[ci][2][2]));
  let NdotL  = max(dot(normal, -lightZ), 0.0);
  // 斜率偏置：阴影图一个纹素跨过斜面产生的深度差 ≈ 纹素 × tanθ。tanθ 夹到 8——覆盖到约 7° 太阳高度角
  // （N·L ≥ 0.125）；更低的角度面已近乎无光。夹取值 8.0 与 TS 导出 SHADOW_SLOPE_TAN_CLAMP
  // （src/shadow/shadowMath.ts）同值。与恒定偏置、法线偏移叠加。
  // 第 2 轮修复 A：旧夹取 3 只覆盖到约 18°；太阳 10° 时 tanθ = 5.67 被夹到 3 → 偏置 0.05 + 3 × 纹素
  // ≈ 0.52 m，而逐点比较的 PCF（比较采样器是 nearest 过滤，每次比较只有 0 / 1）下实测需要约
  // 1.0 × 纹素 × tanθ = 0.88 m → 地面作为 caster 时开阔地面出可见度 0.79–0.89 的条纹（20° 以上为 0）。
  let tanTheta = min(sqrt(max(1.0 - NdotL * NdotL, 0.0)) / max(NdotL, 0.1), 8.0);
  // 深度偏置合计（米）= 恒定偏置 + 斜率项（纹素米数 × slopeBiasTexels × tanθ）；法线偏移在位置里。
  let biasM    = shadow.params2.w + texelM * shadow.camToCenter[ci].w * tanTheta;
  // 米 → 归一化深度差。zRanges.xyz 是归一化单位（级联 zFar − zNear），先乘 zRanges.w（EARTH_SCALE，
  // 米 / 归一化）得米再除——拿米直接除归一化量，参考深度会变成约 −485（0.05 / 1.03e-4）：比较
  // 恒亮、遮挡体搜索恒假，全画面无阴影（2026-12-10 真机首冒烟）。'ref' 是 WGSL 保留字 —— 比较
  // 参考深度命名 refDepth。
  let refDepth = proj.z - biasM / (zRange * shadow.zRanges.w);

  if (shadow.params2.x < 0.5) {
    return cssmPcf3x3(uv, ci, refDepth);
  }

  // ── PCSS（接触硬化软阴影，设计稿 S5）────────────────────────────────────────
  let maxRadius = shadow.params2.z;         // 搜索 / 滤波半径上限（纹素）
  let noise = cssmIgn(px);
  var radiusUV = 3.0 / mapSize;             // 级联 2（10 km）：不搜遮挡体，固定 3 纹素半径
  if (ci < 2) {
    // 1) 遮挡体搜索：maxRadius 个纹素内的 Vogel 盘采样，深度小于参考深度的记为遮挡体。
    //    循环上界 12 = TS 导出 SHADOW_BLOCKER_TAPS。
    let searchUV = maxRadius / mapSize;
    let searchRot = noise * 6.2831853;
    var blockSum = 0.0;
    var blockCount = 0;
    for (var i: i32 = 0; i < 12; i = i + 1) {
      let off = cssmVogel(i, 12, searchRot) * searchUV;
      let tc = clamp(vec2<i32>((uv + off) * mapSize), vec2<i32>(0), vec2<i32>(i32(mapSize) - 1));
      let d = textureLoad(shadowTex, tc, ci, 0);
      if (d < refDepth) {
        blockSum += d;
        blockCount++;
      }
    }
    // 没搜到遮挡体：不再直接判全亮——影边 / 影尖处 12 个搜索点可能全部落在亮纹素上，
    // 会把处在影里的个别像素点亮（2026-12-10 真机：250 m 级联边界行的孤立全亮像素，仅 PCSS，
    // pcf3x3 档没有）。退回中心点的单次比较采样：亮像素仍为 1.0（只多 1 次采样），漏检的影内
    // 像素得到阴影。CPU 参考：src/shadow/shadowMath.ts 的 pcssVisibility（fallback = 'center-compare'）。
    if (blockCount == 0) { return textureSampleCompareLevel(shadowTex, shadowCmp, uv, ci, refDepth); }
    // 2) 半影半宽 = clamp(softness × 接收点离遮挡体的距离, 1 纹素, maxRadius 纹素)。
    let avgBlocker = blockSum / f32(blockCount);
    let dSepM = (refDepth - avgBlocker) * zRange * shadow.zRanges.w;   // 深度差 × 跨度 × EARTH_SCALE = 米
    let penumbraM = clamp(shadow.params2.y * dSepM, texelM, maxRadius * texelM);
    radiusUV = penumbraM / (texelM * mapSize);
  }
  if (radiusUV <= 1.2 / mapSize) {
    return cssmPcf3x3(uv, ci, refDepth);    // 半影窄于约 1 个纹素（接触处）：走 3×3 PCF
  }
  // 3) PCF：Vogel 盘 comparison 采样求平均，半径 = 半影半宽。循环上界 22 = TS 导出 SHADOW_PCF_TAPS。
  let pcfRot = noise * 6.2831853 + 1.5707963;
  var sum = 0.0;
  for (var i: i32 = 0; i < 22; i = i + 1) {
    let off = cssmVogel(i, 22, pcfRot) * radiusUV;
    sum += textureSampleCompareLevel(shadowTex, shadowCmp, uv + off, ci, refDepth);
  }
  return sum / 22.0;
}

// 阴影因子（1 = 全光照，0 = 全影）。返回 1 也表示「不管阴影」（关 / 超出覆盖范围）。
//   px / relEye / normal 同 cssmCascadeFactor；viewDist = |relEye|（归一化单位）——选级联 + 过渡混合
//
// 级联过渡混合（标准 CSM 做法；第 2 轮修复 B）：级联远边界附近的一段带（该级联跨度的
// cssmBlendFraction）同时采本级联与下一级联，按视距 smoothstep 混合。不混合时同一条影子边在边界
// 两侧的可见度不连续——两个级联的纹素 / 最小半影 / 偏置都不同（级联 0 纹素约 0.18 m、级联 1 约
// 1.07 m，PCSS 最小半影半径 = 1 纹素）：250 m 边界处相距 2 px 的可见度差 95 分位 0.381、最大 0.717。
// 最后一个级联在带内淡出到全亮（覆盖范围之外没有阴影）。带外权重 0，不多花一次采样。
// CPU 参考：src/shadow/shadowMath.ts 的 cascadeBlendWeight。
fn cssmShadowFactor(px: vec2<f32>, relEye: vec3<f32>, normal: vec3<f32>, viewDist: f32) -> f32 {
  if (shadow.params.x < 0.5) { return 1.0; }

  let ci = cssmSelectCascade(viewDist);
  if (ci < 0) { return 1.0; }

  // 本级联的远 / 近边界（归一化单位；级联 0 从 0 起）与过渡带 [farEnd − band, farEnd]。
  let farEnd  = select(select(shadow.splitEnds.x, shadow.splitEnds.y, ci == 1), shadow.splitEnds.z, ci == 2);
  let nearEnd = select(select(0.0, shadow.splitEnds.x, ci == 1), shadow.splitEnds.y, ci == 2);
  let band = (farEnd - nearEnd) * cssmBlendFraction;
  let t = clamp((viewDist - (farEnd - band)) / max(band, 1e-12), 0.0, 1.0);
  let w = t * t * (3.0 - 2.0 * t);           // smoothstep：带两端导数为 0

  let f0 = cssmCascadeFactor(ci, px, relEye, normal);
  var f1 = f0;
  if (w > 0.0) {
    if (ci == 2) {
      f1 = 1.0;                              // 最后一个级联：带内淡出到全亮
    } else {
      f1 = cssmCascadeFactor(ci + 1, px, relEye, normal);
    }
  }
  return mix(f0, f1, w);
}
`;

export default SHADOW_DEPTH_SHADER;

/**
 * Alpha 裁切阴影的独立深度模块（材质与色彩 W3 · R2）。
 *
 * 与 {@link SHADOW_DEPTH_SHADER} 并存（旧常量文本逐字节不变：非 MASK 图元仍走旧管线，
 * 无 fragment 阶段）。只给 `shadingModel:'pbr'` 且 `alphaMode:'MASK'` 的投影图元使用：
 *  - `vs_cutout`：与 `vs_main` 逐式相同的三条裁剪路径（矩阵 RTC / origin RTC / 世界坐标），
 *    额外输出 `@location(0) uv` 给片元阶段采样 baseColor 贴图（顶点槽 0 布局同 G-Buffer，
 *    取 `@location(0) position` 与 `@location(2) uv`）；
 *  - `fs_alpha`：采样组 1 的 `baseColorTexture`（G-Buffer 组 1 身份复用），alpha =
 *    `texel.a × PbrMaterial.baseColorFactor.a`，`alpha < params1.x`（alphaCutoff）→ `discard`；
 *    `params1.y` 的 `PBR_FLAG_ALPHA_MASK` 位与 `GBufferShader.fs_pbr` 的 MASK 判据同式
 *    （flags 位位域见 GBufferShader.PBR_FLAG_ALPHA_MASK）。片元无颜色输出——深度 pass
 *    零颜色目标（fragment 阶段只做 discard，深度仍由光栅化写）。
 *  - 组 2 = PbrMaterial UBO（复用 `buildPbrPipelines` 的组 2 BGL 身份，`Primitive._pbrBindGroup`）。
 *  `ModelUniforms` / `ShadowView` 两段与 `SHADOW_DEPTH_SHADER` 逐字相同（组 0 / 组 1 共享绑定）。
 */
export const SHADOW_DEPTH_CUTOUT_SHADER = /* wgsl */`
// ── Uniforms ──────────────────────────────────────────────────────────────────

// 级联光源矩阵（每级联一个 bind group：同一 UBO 按 256B 对齐偏移，绑定前 96B）。
// 布局单一来源：src/shadow/ShadowMap.ts（SHADOW_VIEW_UBO_SIZE）。全 vec4 / mat4x4。
//   lightRotProj : @0   正交投影 × 光源旋转，平移列 = 0（顶点先减级联中心再乘它）
//   centerHi     : @64  级联中心 double-single 高位（xyz；w 未用）
//   centerLo     : @80  级联中心低位（xyz；w 未用）
struct ShadowView {
  lightRotProj : mat4x4<f32>,
  centerHi     : vec4<f32>,
  centerLo     : vec4<f32>,
}

@group(0) @binding(0) var<uniform> shadowView : ShadowView;

// Model uniforms — 与 GBufferShader 的 ModelUniforms 逐字相同（含注释；tests/shadow/
// shadowShader.spec 逐字对账）。组 1 按身份复用 G-Buffer 管线的 BGL1，才能共用
// Primitive 的模型 bind group；深度绘制不读 normalMatrix / originLo.w，但布局必须占位。
struct ModelUniforms {
  modelMatrix  : mat4x4<f32>,
  normalMatrix : mat4x4<f32>,  // upper-left 3x3 of inverse-transpose model matrix
  originHi     : vec4<f32>,    // @128 RTC: 几何中心高位（真 WGS84 归一化），w=flag(1=RTC)
  originLo     : vec4<f32>,    // @144 RTC: 中心低位；顶点 attribute = 相对中心偏移
}

@group(1) @binding(0) var<uniform> model : ModelUniforms;
// 基色纹理与采样器 = G-Buffer 组 1 的 binding 1/2（同一 bind group 身份复用）。
@group(1) @binding(1) var baseColorTexture : texture_2d<f32>;
@group(1) @binding(2) var baseColorSampler : sampler;

// PBR 材质参数（组 2 binding 0；布局单一来源 PBR_MATERIAL_OFFSETS / PBR_MATERIAL_UBO_SIZE，
// 与 GBufferShader 的 struct PbrMaterial 逐成员一致）。本模块只读 baseColorFactor.a 与 params1。
struct PbrMaterial {
  baseColorFactor : vec4<f32>,   // @0   线性 RGBA（glTF baseColorFactor）
  params0         : vec4<f32>,   // @16  (metallicFactor, roughnessFactor, occlusionStrength, normalScale)
  emissiveFactor  : vec4<f32>,   // @32  线性 RGB（w 未用）
  params1         : vec4<f32>,   // @48  (alphaCutoff, flags, 0, 0)
}

@group(2) @binding(0) var<uniform> pbrMaterial : PbrMaterial;

// params1.y 位标志（与 GBufferShader.PBR_FLAG_ALPHA_MASK 同值）
const PBR_FLAG_ALPHA_MASK: u32 = 16u;

// ── Cutout vertex / fragment ─────────────────────────────────────────────────

struct CutoutVertexInput {
  @location(0) position : vec3<f32>,
  @location(2) uv       : vec2<f32>,
}

struct CutoutVertexOutput {
  @builtin(position) clipPosition : vec4<f32>,
  @location(0) uv                 : vec2<f32>,
}

// 三条裁剪路径与 SHADOW_DEPTH_SHADER.vs_main 逐式相同（矩阵 RTC / origin RTC / 世界坐标），
// 额外把顶点 uv 传给片元阶段做 baseColor 采样。
@vertex
fn vs_cutout(in: CutoutVertexInput) -> CutoutVertexOutput {
  var out: CutoutVertexOutput;
  out.uv = in.uv;
  if (model.originHi.w > 1.5) {
    // 矩阵 RTC（flag = 2，须在 flag = 1 分支之前）：顶点 = 模型局部坐标，平移在 originHi / Lo。
    let p3 = vec3<f32>(in.position);
    let m3 = model.modelMatrix;
    let local = vec3<f32>(
      m3[0][0] * p3.x + m3[1][0] * p3.y + m3[2][0] * p3.z,
      m3[0][1] * p3.x + m3[1][1] * p3.y + m3[2][1] * p3.z,
      m3[0][2] * p3.x + m3[1][2] * p3.y + m3[2][2] * p3.z);
    let pRelCenter = local + model.originLo.xyz
                   + (model.originHi.xyz - shadowView.centerHi.xyz)
                   - shadowView.centerLo.xyz;
    out.clipPosition = shadowView.lightRotProj * vec4<f32>(pRelCenter, 1.0);
  } else if (model.originHi.w > 0.5) {
    // origin RTC（flag = 1）：顶点 = 相对几何中心的偏移。
    let dHi = model.originHi.xyz - shadowView.centerHi.xyz;
    let dLo = model.originLo.xyz - shadowView.centerLo.xyz;
    let pRelCenter = in.position + dHi + dLo;
    out.clipPosition = shadowView.lightRotProj * vec4<f32>(pRelCenter, 1.0);
  } else {
    // 世界坐标图元（flag = 0）：先按模型矩阵得到 f32 世界坐标，再减级联中心。
    let worldPos4 = model.modelMatrix * vec4<f32>(in.position, 1.0);
    let pRelCenter = worldPos4.xyz - shadowView.centerHi.xyz - shadowView.centerLo.xyz;
    out.clipPosition = shadowView.lightRotProj * vec4<f32>(pRelCenter, 1.0);
  }
  return out;
}

// alphaMode = MASK 裁切：与 GBufferShader.fs_pbr 同式（alpha = texel.a × baseColorFactor.a，
// alpha < params1.x → discard）。无颜色输出——只裁剪深度写入。
@fragment
fn fs_alpha(in: CutoutVertexOutput) {
  let flags = u32(pbrMaterial.params1.y);
  let baseTexel = textureSample(baseColorTexture, baseColorSampler, in.uv);
  let baseAlpha = baseTexel.a * pbrMaterial.baseColorFactor.a;
  if ((flags & PBR_FLAG_ALPHA_MASK) != 0u) {
    if (baseAlpha < pbrMaterial.params1.x) {
      discard;
    }
  }
}
`;

/** 裁切阴影模块的顶点入口名（ShadowMap 建管线用 / 单测对账）。 */
export const SHADOW_CUTOUT_VERTEX_ENTRY_POINT = 'vs_cutout';
/** 裁切阴影模块的片元入口名（ShadowMap 建管线用 / 单测对账）。 */
export const SHADOW_CUTOUT_FRAGMENT_ENTRY_POINT = 'fs_alpha';

import { FULLSCREEN_VS } from './postprocess/Fullscreen';

/**
 * WeatherFxShader – FogEffect / LightningEffect 共用模块（P2-7）。
 *
 * 两个全屏 pass（各含 fs_fog / fs_lightning 入口），uniform：
 *   binding 0 : viewProj(16) + cameraPos(4) + params(4) + tint(4) + viewport(4) + 相机基 / 雾附加(16)
 *               + fogFields[3]（3 × vec4）= 44 floats（176 B）
 *               + W5-D1 追加 4 个 vec4：fogScatter@176B / fogSunCol@192B / fogPhase@208B / fogFlow@224B = 60 floats（240 B）
 *   fog     params = [density(或 σ), heightFalloff, skyTint, 能见度模式开关]
 *           cameraPos.w = maxOpacity（能见度模式雾量上限 0..1）
 *           camRight.w  = 权重平均高度层标高（旧单端点诊断；着色器读 fogFields）
 *           camUp.w     = 地平线抬升量（近地平线 2° 内向 maxOpacity 靠拢的额外雾量）
 *           camFwd.w    = 权重平均参考海拔（旧单端点诊断）
 *           camFov      = [tanHalfFovX, tanHalfFovY, 天空仰角 E0(弧度), skyVeil(−1 = 未启用新天空公式)]
 *           viewport.z  = mist（浓雾区权重 0..1，诊断）；viewport.w = skyAttenB = skyVeil·(1 − mist)（线性端点混合）
 *           fogFields[i] = [sigma_i, heightM_i, floorAltM_i, weight_i]（i = 0..2；权重之和 1）
 *   lightning params = [intensity(当前包络), unused, unused, unused] + tint=闪色
 *   binding 1 : G-Buffer worldPos（rgba32float，归一化 ECEF；w=0 → 天空）
 *
 * 雾：factor = 1 − exp(−density·dist·exp(−falloff·h))（WeatherMath 同式），
 * 与 WeatherMath.computeFogFactor 逐常数对齐；天空像素用 skyTint 占比。
 * 能见度模式（W1，仅 u.params.w > 0.5 时生效；u.params.w 缺省 0 → 旧 density 表达式与位置原样不动）：
 * W1-R1-R4 「端点雾场逐像素线性混合」：每个端点场 f_i = (σ_i, H_i, floor_i, w_i) 各自用固定 H_i 求该像素的
 * σ_local（H_i ≤ 0 = 均匀场恒 σ_i，不进分层公式；H_i > 0 = 相对参考海拔 floor_i 的指数高度层
 * σ(h)=σ_i·exp(−max(h−floor_i,0)/H_i) 的视线等效值），然后 σ_local = Σ w_i·σ_f_i（权重和 1）。
 * 过渡时权重随进度线性 → 每个像素的 σ_local 是进度的线性函数（单调、速率恒定、无过冲 / 无 H→0 开关跳变）。
 * 单端点 w=1、H=0 → σ_local = σ（与 W1 setVisibilityM 逐位等价）。雾量封顶 maxOpacity；新路径不叠旧高度淡出。
 * 天空新占比（W1-R1，仅能见度模式且 camFov.w ≥ 0 时启用）：
 * veil = skyVeil − skyAttenB·0.75·(1 − exp(−elev/E0))（skyVeil 与 skyAttenB 各自按端点权重线性混合 →
 * 每个仰角都是线性的；等价旧式 skyVeil·(1 − (1 − mist)·0.75·(1 − exp(−elev/E0)))）+ 近地平线抬升·exp(−elev/2°)；
 * elev = 视线与大地法向（normalize(cameraPos)）的夹角。未启用时天空像素仍是旧式 0.7·skyTint。
 * 闪电：全屏加性闪白（premultiplied）。
 * W5-D1（全部加法式，新槽全 0 / 未调用 FogEffect.setScatter / setFlow 时以下代码不求值，输出与上一版逐位相同）：
 *   fogScatter = [sunDir.xyz（世界/归一化 ECEF，指向太阳的单位向量）, gain k]（w ≤ 0 → 关闭）
 *   fogSunCol  = [sunColor.rgb（线性辐射）, 保留 0]
 *   fogPhase   = [HG g1, HG g2, 双叶混合权重, 保留 0]（缺省 0.6 / −0.3 / 0.25，与体积云 vcDualPhase 同值）
 *   fogFlow    = [风平流位移东(米), 北(米), 流时间(秒, 诊断), 噪声幅度 amplitude]（w ≤ 0 → 关闭）
 * 太阳内散射：雾色 = tint + sunColor·k·(4π·fogDualPhase(cosθ))，cosθ = dot(视线方向, sunDir)；
 *   地形像素与天空像素（能见度天空公式分支里的 dv）用同一个 fogScatterTint → 两侧同源无色阶台阶。
 *   相函数 4π·HG 归一：各向同性 = 1，前向峰 ≈ 7.6（k 是「朝太阳方向看」的线性辐射增益量级）。
 * 流动噪声：3 倍频 3D 值噪声（160 / 64 / 40 m，权重 1 / 0.5 / 0.25）在世界 ECEF 米坐标 wp.xyz·R − 风平流位移
 *   （东/北基取自相机法向，与 WeatherMath.enuBasisFromNormalizedEcef 同式）上采样 —— 即地球表面局部切平面上的
 *   世界 XZ 噪声，不随相机平移 / 转向漂移；按像素足迹（dist·2·tanHalfFovY/1080）逐倍频淡出（footprint ≥ 尺度/4 淡尽）。
 *   调制光学厚度：factor' = 1 − (1 − factor)^m，m = 1 + amp·(2n−1) ∈ [1−amp, 1+amp]（amp ≤ 0.25）；
 *   能见度模式在调制后再做一次 min(·, maxOpacity)（maxOpacity 仍是硬上限）；只作用于地形像素。
 */
export const WEATHER_FX_SHADER = FULLSCREEN_VS + /* wgsl */ `
struct Uniforms {
  cameraPos : vec4<f32>,  // @0   xyz + w = maxOpacity（能见度模式；旧路径不读）
  params    : vec4<f32>,  // @16  fog: density(或 σ)/heightFalloff/skyTint/能见度开关(0=旧) | lightning: envelope
  tint      : vec4<f32>,  // @32  fog 染色 / 闪电闪色（rgb）
  viewport  : vec4<f32>,  // @48  xy = 画布尺寸，z = mist，w = skyAttenB = skyVeil·(1 − mist)
  camRight  : vec4<f32>,  // @64  xyz = 相机右向（归一化 ECEF）；w = 权重平均 H（诊断）
  camUp     : vec4<f32>,  // @80  xyz = 相机上向；w = 地平线抬升量
  camFwd    : vec4<f32>,  // @96  xyz = 相机前向；w = 权重平均 floor（诊断）
  camFov    : vec4<f32>,  // @112 x/y = tanHalfFovX/Y，z = 天空仰角 E0（弧度），w = skyVeil（< 0 = 旧平铺）
  fogFields : array<vec4<f32>, 3>,  // @128 @144 @160  x = σ，y = H(米，0=均匀场)，z = floorAltM，w = 权重
  fogScatter : vec4<f32>,  // @176 xyz = 太阳方向（世界 ECEF，指向太阳，单位向量），w = 散射增益 k（0 = 关）
  fogSunCol  : vec4<f32>,  // @192 rgb = 太阳色（线性辐射），w = 保留 0
  fogPhase   : vec4<f32>,  // @208 x = HG g1，y = HG g2，z = 双叶混合权重，w = 保留 0
  fogFlow    : vec4<f32>,  // @224 xy = 风平流位移（东/北，米），z = 流时间（秒，诊断），w = 噪声幅度（0 = 关）
}

@group(0) @binding(0) var<uniform> u : Uniforms;
@group(0) @binding(1) var scenePosTex : texture_2d<f32>;
@group(0) @binding(2) var posSmp      : sampler;

// W1-R1-R2：归一化 ECEF 位置 → 几何椭球高度（米）。椭球归一化下 length(p)−1 不是海拔（随纬度偏 −7.7 km），
// 高度层必须用真实海拔：由 p.z 与水平分量求大地纬度，再取该纬度椭球面半径，|p|·R − r_surf 即海拔。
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

// 相对参考海拔 floor 的指数高度层密度原函数 G（导数 = exp(−max(h − floor, 0)/H)）：≤ floor 段密度恒 1。
fn fogLayerG(h : f32, floorAlt : f32, layerH : f32) -> f32 {
  if (h <= floorAlt) {
    return h;
  }
  return floorAlt + layerH * (1.0 - exp(-(h - floorAlt) / layerH));
}

// G(hPix) − G(hCam)（W1-R1-R2）：两端都在参考高度之上时直接用指数差（避免 G 在 h/H 很大时相消成 0）。
fn fogLayerDelta(hPix : f32, hCam : f32, floorAlt : f32, layerH : f32) -> f32 {
  if (hPix > floorAlt && hCam > floorAlt) {
    return layerH * (exp(-(hCam - floorAlt) / layerH) - exp(-(hPix - floorAlt) / layerH));
  }
  return fogLayerG(hPix, floorAlt, layerH) - fogLayerG(hCam, floorAlt, layerH);
}

// W1-R1-R4：单个端点场 f = (σ, H, floor, 权重) 在该像素的加权局部消光系数；与 WeatherMath.fogFieldSigmaAt 同式。
// H ≤ 0 → 均匀场恒 σ（不进分层公式，无 H→0+ 极限问题）；H > 0 → 分层场固定用端点 H 求等效 σ。
fn fogFieldSigma(f : vec4<f32>, hPix : f32, hCam : f32, dh : f32) -> f32 {
  if (f.w <= 0.0 || f.x <= 0.0) {
    return 0.0;
  }
  if (f.y <= 0.0) {
    return f.w * f.x;
  }
  var s = f.x;
  if (abs(dh) < 1.0) {
    s = f.x * exp(-max(hCam - f.z, 0.0) / f.y);
  } else {
    s = f.x * fogLayerDelta(hPix, hCam, f.z, f.y) / dh;
  }
  return f.w * max(s, 0.0);
}

// ── W5-D1：太阳内散射 + 流动噪声（只被追加的 4 个 vec4 槽门控；未调用新 API 时槽全 0 → 全部不求值）──
// 相函数与噪声的数值常量与 WeatherFxShader.ts 底部导出常量逐值对应（spec 对账）。
const FOG_PI : f32 = 3.141592653589793;
const FOG_SCATTER_PHASE_NORM : f32 = 12.566370614359172;
const FOG_NOISE_SCALE0 : f32 = 160.0;
const FOG_NOISE_SCALE1 : f32 = 64.0;
const FOG_NOISE_SCALE2 : f32 = 40.0;
const FOG_NOISE_WEIGHT0 : f32 = 1.0;
const FOG_NOISE_WEIGHT1 : f32 = 0.5;
const FOG_NOISE_WEIGHT2 : f32 = 0.25;
const FOG_NOISE_FADE_LO : f32 = 0.0625;
const FOG_NOISE_FADE_HI : f32 = 0.25;
const FOG_NOISE_REF_VIEWPORT_H : f32 = 1080.0;

// Henyey-Greenstein 相函数（1/(4π) 归一；与体积云 vcHg 同式）。
fn fogHg(cosT : f32, g : f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * FOG_PI * pow(max(1.0 + g2 - 2.0 * g * cosT, 1e-4), 1.5));
}

// 双叶 HG：mix(前向叶 g1, 后向叶 g2, phaseMix)（与体积云 vcDualPhase 同式；g1/g2/phaseMix 来自 u.fogPhase）。
fn fogDualPhase(cosT : f32, g1 : f32, g2 : f32, phaseMix : f32) -> f32 {
  return mix(fogHg(cosT, g1), fogHg(cosT, g2), phaseMix);
}

// 太阳内散射颜色（线性辐射）：sunColor·k·(4π·phase)（4π 归一 → 各向同性时 = sunColor·k）。只在 u.fogScatter.w > 0 时调用。
fn fogScatterTint(cosT : f32) -> vec3<f32> {
  let ph = fogDualPhase(cosT, u.fogPhase.x, u.fogPhase.y, u.fogPhase.z) * (FOG_SCATTER_PHASE_NORM * u.fogScatter.w);
  return u.fogSunCol.rgb * ph;
}

// 像素视线方向（世界/归一化 ECEF）：优先相机基 + NDC 反投影（与天空分支同式），相机基缺失时退回「世界点 − 相机位置」。
fn fogViewDir(uv : vec2<f32>, wp : vec3<f32>) -> vec3<f32> {
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let dirW = u.camFwd.xyz + u.camRight.xyz * (ndc.x * u.camFov.x) + u.camUp.xyz * (ndc.y * u.camFov.y);
  let len2 = dot(dirW, dirW);
  if (len2 > 1e-8) {
    return dirW * inverseSqrt(len2);
  }
  let fb = wp - u.cameraPos.xyz;
  let fbLen2 = dot(fb, fb);
  if (fbLen2 > 1e-16) {
    return fb * inverseSqrt(fbLen2);
  }
  return vec3<f32>(0.0, 0.0, 1.0);
}

// 32 位整数格点哈希 → [0,1)：在世界锚定的 ECEF 米坐标（|p|·R/40 m ≈ 1.6e5）上无浮点精度退化。
fn fogHashCell(c : vec3<i32>) -> f32 {
  var h : u32 = u32(c.x) * 0x8da6b343u + u32(c.y) * 0xd8163841u + u32(c.z) * 0xcb1ab31fu;
  h = h ^ (h >> 15u);
  h = h * 0x2c1b3c6du;
  h = h ^ (h >> 12u);
  h = h * 0x297a2d39u;
  h = h ^ (h >> 15u);
  return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

// 3D 值噪声（8 角点哈希 + 平滑三线性插值，输出 [0,1]）。
fn fogValueNoise(p : vec3<f32>) -> f32 {
  let base = floor(p);
  let fr = p - base;
  let blend = fr * fr * (3.0 - 2.0 * fr);
  let cell = vec3<i32>(i32(base.x), i32(base.y), i32(base.z));
  let n000 = fogHashCell(cell + vec3<i32>(0, 0, 0));
  let n100 = fogHashCell(cell + vec3<i32>(1, 0, 0));
  let n010 = fogHashCell(cell + vec3<i32>(0, 1, 0));
  let n110 = fogHashCell(cell + vec3<i32>(1, 1, 0));
  let n001 = fogHashCell(cell + vec3<i32>(0, 0, 1));
  let n101 = fogHashCell(cell + vec3<i32>(1, 0, 1));
  let n011 = fogHashCell(cell + vec3<i32>(0, 1, 1));
  let n111 = fogHashCell(cell + vec3<i32>(1, 1, 1));
  let x00 = mix(n000, n100, blend.x);
  let x10 = mix(n010, n110, blend.x);
  let x01 = mix(n001, n101, blend.x);
  let x11 = mix(n011, n111, blend.x);
  return mix(mix(x00, x10, blend.y), mix(x01, x11, blend.y), blend.z);
}

// 流动噪声的光学厚度倍率 m = 1 + amp·(2n − 1)：n 为 3 倍频加权值噪声（偏 0.5 的偏差按全权重和归一），
// 世界点（ECEF 米）沿风平流位移反向平移采样 → 图案随流向移动、世界锚定；逐倍频按像素足迹淡出（淡尽 → m = 1）。
fn fogFlowMul(worldM : vec3<f32>, footprintM : f32, flow : vec3<f32>, amp : f32) -> f32 {
  let upLen2 = dot(u.cameraPos.xyz, u.cameraPos.xyz);
  let upW = u.cameraPos.xyz * inverseSqrt(max(upLen2, 1e-12));
  let eh = vec2<f32>(-upW.y, upW.x);
  let el = length(eh);
  var eastW = vec3<f32>(1.0, 0.0, 0.0);
  if (el > 1e-6) {
    eastW = vec3<f32>(eh.x / el, eh.y / el, 0.0);
  }
  let northW = cross(upW, eastW);
  let pM = worldM - eastW * flow.x - northW * flow.y;
  let fade0 = 1.0 - smoothstep(FOG_NOISE_SCALE0 * FOG_NOISE_FADE_LO, FOG_NOISE_SCALE0 * FOG_NOISE_FADE_HI, footprintM);
  let fade1 = 1.0 - smoothstep(FOG_NOISE_SCALE1 * FOG_NOISE_FADE_LO, FOG_NOISE_SCALE1 * FOG_NOISE_FADE_HI, footprintM);
  let fade2 = 1.0 - smoothstep(FOG_NOISE_SCALE2 * FOG_NOISE_FADE_LO, FOG_NOISE_SCALE2 * FOG_NOISE_FADE_HI, footprintM);
  let v0 = fogValueNoise(pM / FOG_NOISE_SCALE0) - 0.5;
  let v1 = fogValueNoise(pM / FOG_NOISE_SCALE1 + vec3<f32>(17.3, 5.1, 9.7)) - 0.5;
  let v2 = fogValueNoise(pM / FOG_NOISE_SCALE2 + vec3<f32>(41.7, 23.9, 3.3)) - 0.5;
  let w0 = FOG_NOISE_WEIGHT0 * fade0;
  let w1 = FOG_NOISE_WEIGHT1 * fade1;
  let w2 = FOG_NOISE_WEIGHT2 * fade2;
  let wSum = FOG_NOISE_WEIGHT0 + FOG_NOISE_WEIGHT1 + FOG_NOISE_WEIGHT2;
  let dev = (v0 * w0 + v1 * w1 + v2 * w2) / wSum;
  return 1.0 + amp * 2.0 * dev;
}

@fragment
fn fs_fog(in : VSOut) -> @location(0) vec4<f32> {
  let wp = textureSampleLevel(scenePosTex, posSmp, in.uv, 0.0);
  let density = u.params.x;
  let falloff = u.params.y;
  let skyTint = u.params.z;

  var factor = skyTint;
  var heightMix = 0.5;
  var skyAlpha = -1.0;
  var skyGlow = vec3<f32>(0.0);  // W5-D1：天空像素的太阳内散射（u.fogScatter.w ≤ 0 时恒 0，不参与旧输出）
  if (wp.w > 0.5) {
    let dist = distance(wp.xyz, u.cameraPos.xyz) * 6378137.0;
    let h = (length(wp.xyz) - 1.0) * 6378137.0;
    factor = 1.0 - exp(-density * 3e-5 * dist * exp(-falloff * h));
    heightMix = clamp(h / 8000.0, 0.0, 1.0);
    if (u.params.w > 0.5) {
      // 能见度模式（W1）：params.x 是消光系数 σ（1/米），dist 已是米 → 1 − exp(−σ_local·dist)。
      // W1-R1-R4：端点雾场逐像素线性混合（σ_local = Σ w_i·σ_field_i，海拔用几何椭球高度 fogAltM）；
      // 权重之和 = 1；封顶 maxOpacity；新路径不叠旧高度淡出。
      let hCam = fogAltM(u.cameraPos.xyz);
      let hPix = fogAltM(wp.xyz);
      let dh = hPix - hCam;
      let f0 = u.fogFields[0];
      let f1 = u.fogFields[1];
      let f2 = u.fogFields[2];
      let wSum = f0.w + f1.w + f2.w;
      var sigmaLocal = density;
      if (wSum > 1e-6) {
        sigmaLocal = (fogFieldSigma(f0, hPix, hCam, dh) + fogFieldSigma(f1, hPix, hCam, dh)
          + fogFieldSigma(f2, hPix, hCam, dh)) / wSum;
      }
      factor = 1.0 - exp(-sigmaLocal * dist);
      factor = min(factor, clamp(u.cameraPos.w, 0.0, 1.0));
      heightMix = 0.0;
    }
    // W5-D1 流动噪声（地形像素；u.fogFlow.w ≤ 0 → 不求值，factor 逐位不变）：调制光学厚度 τ' = τ·m，
    // 等价 factor' = 1 − (1 − factor)^m（端点 0→0、1→1，对 factor 单调）；能见度模式调制后再封顶一次 maxOpacity。
    if (u.fogFlow.w > 0.0) {
      let footM = dist * (2.0 * max(u.camFov.y, 0.0001) / FOG_NOISE_REF_VIEWPORT_H);
      let flowMul = fogFlowMul(wp.xyz * 6378137.0, footM, u.fogFlow.xyz, u.fogFlow.w);
      factor = 1.0 - pow(clamp(1.0 - factor, 0.0, 1.0), flowMul);
      if (u.params.w > 0.5) {
        factor = min(factor, clamp(u.cameraPos.w, 0.0, 1.0));
      }
    }
  } else if (u.params.w > 0.5 && u.camFov.w >= 0.0) {
    // 天空像素（能见度模式 + 已启用新的仰角衰减公式）：视线方向 = 前向 + 右/上向 × NDC × tanHalfFov。
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let dirW = u.camFwd.xyz + u.camRight.xyz * (ndc.x * u.camFov.x) + u.camUp.xyz * (ndc.y * u.camFov.y);
    let invLen = inverseSqrt(max(dot(dirW, dirW), 1e-12));
    let dv = dirW * invLen;
    let cpLen = max(length(u.cameraPos.xyz), 1e-12);
    let upW = u.cameraPos.xyz / cpLen;
    let elev = max(asin(clamp(dot(dv, upW), -1.0, 1.0)), 0.0);
    // 端点线性天空雾量：veil = skyVeil − skyAttenB·0.75·(1 − exp(−elev/E0))；skyVeil 与 skyAttenB 各自按端点权重线性插值
    //（skyAttenB = skyVeil·(1 − mist)）→ mist = 1 时衰减项为 0（雾 / 暴雪头顶也被雾盖住），且每个仰角对进度都是线性的。
    let veilA = clamp(u.camFov.w, 0.0, 1.0);
    let veilB = clamp(u.viewport.w, 0.0, 1.0);
    let kExp = 0.75 * (1.0 - exp(-elev / max(u.camFov.z, 1e-6)));
    let veil = clamp(veilA - veilB * kExp, 0.0, 1.0);
    let lift = max(u.camUp.w, 0.0) * exp(-elev / 0.0349066);
    // 天空雾量只受 [0,1] 钳制，不再被地形侧 maxOpacity 封顶（雷暴 skyVeil 1.0 可整条盖住地平带；
    // 地平线衔接由 WeatherSystem 的 lift 公式保证与 maxOpacity 差 ≤ 0.08）。
    skyAlpha = min(veil + lift, 1.0);
    // W5-D1：天空朝阳辉光 —— 视线 dv 与太阳方向的夹角余弦喂同一个 fogScatterTint（与地形侧同源）；
    // 最终乘 skyAlpha（与地形侧乘 a 同构：雾越厚内散射越强、雾越薄越淡），u.fogScatter.w ≤ 0 → skyGlow 保持 0。
    if (u.fogScatter.w > 0.0) {
      let cosS = clamp(dot(dv, u.fogScatter.xyz), -1.0, 1.0);
      skyGlow = fogScatterTint(cosS);
    }
  }
  // 高处雾色向天空染色淡出（视觉：山体出雾）。
  let a = factor * (1.0 - 0.6 * heightMix);
  if (skyAlpha >= 0.0) {
    if (u.fogScatter.w > 0.0) {
      return vec4<f32>((u.tint.rgb + skyGlow) * skyAlpha, skyAlpha);
    }
    return vec4<f32>(u.tint.rgb * skyAlpha, skyAlpha);
  }
  if (u.fogScatter.w > 0.0) {
    // W5-D1 地形像素太阳内散射：雾色 = tint + sunColor·k·phase(cosθ)，再乘雾量 a（premultiplied）。
    let viewDir = fogViewDir(in.uv, wp.xyz);
    let cosS = clamp(dot(viewDir, u.fogScatter.xyz), -1.0, 1.0);
    return vec4<f32>((u.tint.rgb + fogScatterTint(cosS)) * a, a);
  }
  return vec4<f32>(u.tint.rgb * a, a);
}

@fragment
fn fs_lightning(in : VSOut) -> @location(0) vec4<f32> {
  // 全屏加性闪白：rgb 已乘包络（premultiplied），a 供 one-blend。
  let e = u.params.x;
  return vec4<f32>(u.tint.rgb * e, e);
}
`;

/**
 * UBO 布局（float 数）：cameraPos(4)+params(4)+tint(4)+viewport(4)+camRight(4)+camUp(4)+camFwd(4)+camFov(4)
 * + fogFields[3]（3 × 4）= 44（176 B；W1-R1-R4 只在末尾追加 3 个端点雾场）
 * + W5-D1 末尾追加 4 个 vec4：fogScatter(44) / fogSunCol(48) / fogPhase(52) / fogFlow(56) = 60（240 B）。
 */
export const WEATHER_FX_UNIFORM_FLOATS = 60;
/** 端点雾场槽位数与起始 float 下标（与 Uniforms.fogFields @128 B 对应）。 */
export const WEATHER_FX_FOG_FIELDS = 3;
export const WEATHER_FX_FOG_FIELD_OFFSET = 32;

/** W5-D1 追加槽的起始 float 下标（×4 = 字节偏移）：fogScatter@44(176 B) / fogSunCol@48(192 B) / fogPhase@52(208 B) / fogFlow@56(224 B)。 */
export const WEATHER_FX_SCATTER_OFFSET = 44;
export const WEATHER_FX_SUNCOL_OFFSET = 48;
export const WEATHER_FX_PHASE_OFFSET = 52;
export const WEATHER_FX_FLOW_OFFSET = 56;

/** W5-D1：雾的太阳内散射双叶 HG 参数（与体积云 `vcDualPhase` 标定值同值：前向叶 0.6 / 后向叶 −0.3 / 混合权重 0.25）。 */
export const FOG_SCATTER_G1 = 0.6;
export const FOG_SCATTER_G2 = -0.3;
export const FOG_SCATTER_MIX = 0.25;
/** 4π 归一系数：各向同性相函数（g=0）→ 4π·(1/4π) = 1；前向峰（cos=1）≈ 7.60，侧向（cos=0）≈ 0.503，后向（cos=−1）≈ 0.781。 */
export const FOG_SCATTER_PHASE_NORM = 4 * Math.PI;

/** W5-D1：流动噪声最大幅度（±25%）：m = 1 + amp·(2n−1) ∈ [1−amp, 1+amp]。 */
export const FOG_NOISE_MAX_AMP = 0.25;
/** 3 个倍频的噪声尺度（米）：160 / 64 / 40（均在 40–160 m 带内；与 WGSL `FOG_NOISE_SCALE0..2` 对应）。 */
export const FOG_NOISE_SCALES_M: readonly number[] = Object.freeze([160, 64, 40]);
/** 各倍频权重（未按像素足迹淡出时）：1 / 0.5 / 0.25（偏差按权重和 1.75 归一）。 */
export const FOG_NOISE_WEIGHTS: readonly number[] = Object.freeze([1, 0.5, 0.25]);
/** 各倍频格点偏移（格点单位，去相关用；与 WGSL 里的字面量对应）：octave0 无偏移。 */
export const FOG_NOISE_OCTAVE_OFFSETS: readonly (readonly [number, number, number])[] = Object.freeze([
  Object.freeze([0, 0, 0] as const),
  Object.freeze([17.3, 5.1, 9.7] as const),
  Object.freeze([41.7, 23.9, 3.3] as const),
]);
/** 逐倍频足迹淡出带（footprintM / 尺度）：≤ 1/16 全权重，≥ 1/4 淡尽（m → 1）。 */
export const FOG_NOISE_FADE_LO = 0.0625;
export const FOG_NOISE_FADE_HI = 0.25;
/** 像素足迹换算的参考视口高（px）：footprintM = dist·2·tanHalfFovY / 1080（1080p 参考；仅用于淡出阈值）。 */
export const FOG_NOISE_REF_VIEWPORT_H = 1080;

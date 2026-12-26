/**
 * WeatherShader - Camera-anchored rain / snow particles (T3.5, EV_Rain / EV_Snow).
 *
 * Static per-instance point cloud animated entirely in the vertex stage:
 * each instance stores a random seed; the particle position is derived as
 *
 *   local = wmod(seed * boxSize + velocity * time + sway, boxSize) - boxSize/2
 *   world = boxOrigin + right*local.x + up*local.y + forward*local.z
 *
 * where boxOrigin is re-uploaded every frame as `camPos + forward * depth/2`,
 * so the volume follows the camera (world-space translation, no accumulation).
 *
 * Rain    - one instance = one elongated screen-facing quad stretched along the
 *           fall velocity (length = speed * 0.06 s), additive blend.
 * Snow    - one instance = one camera-facing soft round point (radial alpha),
 *           with a horizontal sinusoidal sway, standard alpha blend.
 *
 * Occlusion is resolved by the GPU depth test against the G-Buffer depth
 * (depthCompare 'less', depthWriteEnabled false) - particles behind terrain
 * fail the test and are never rasterised.
 *
 * Uniform layout (WeatherParams, 384 bytes = 96 floats；前 256 B / 64 floats 是 W1/W2 布局，逐位不动):
 *   0   mat4x4 viewProj
 *   64  vec4  camPos          (normalised ECEF)
 *   80  vec4  right           camera basis (unit)
 *   96  vec4  up
 *   112 vec4  forward
 *   128 vec4  boxOrigin       world centre of the volume, in front of camera
 *   144 vec4  boxSize.xyz + time (s)
 *   160 vec4  motion = fallSpeed, swayAmp, streakLength, windSpeed (all normalised)
 *   176 vec4  style  = elementSize, alpha, nearFadeStart, nearFadeEnd (normalised；后两项 0 = 关)
 *   192 vec4  tint   = 粒子颜色 rgb（线性，缺省 = 旧常量 RAIN_COLOR / SNOW_COLOR），w = 风模式开关
 *   208 vec4  wind   = 世界风模式下粒子速度在盒局部轴的分量（风 + 下落，归一化单位/秒），w 未用
 *   224 vec4  look   = W2-F7 末尾追加：x = 雪花吹雪条带拉伸倍数（1 = 关 / 旧路径），yzw = 水平风在盒局部轴的方向
 *   240 vec4  view   = W2-R4 末尾追加：xy = 视口像素尺寸（W, H），z 预留，w = 屏幕空间雨丝开关（增强路径 1 / 旧路径 0）
 *   256 vec4  lit     = W4（波 C）末尾追加：xyz = 太阳项颜色（sunColor·sunScale·kSun，线性 rgb），w = 受光模式（1 = 开 / 0 = 旧 tint）
 *   272 vec4  sky     = W4：xyz = 天光项颜色（ambient + fog·fogAmount，线性 rgb），w = 前向散射增益（0 = 关）
 *   288 vec4  sunDir  = W4：xyz = 指向太阳的单位方向（世界 / 归一化 ECEF 系），w = 世界锚定 + 连续密度模式（1 = 开 / 0 = 旧）
 *   304 vec4  drift   = W4 锚定：xyz = 世界格漂移相位 wmod(∫v dt − 相机世界坐标, 盒尺寸)（盒轴 x/y/z，归一化单位；W4-R2 起按 dt 积分，不再 速度·t），w = 降水强度 0..1
 *   320 vec4  anchorX = W4 锚定：xyz = 世界固定的盒 x 轴（水平右），w = 盒中心沿 x 相对相机的偏移（归一化单位）
 *   336 vec4  anchorY = W4 锚定：xyz = 世界固定的盒 y 轴（大地法向），w = 盒中心沿 y 的偏移
 *   352 vec4  anchorZ = W4 锚定：xyz = 世界固定的盒 z 轴（水平前），w = 盒中心沿 z 的偏移
 *   368 vec4  proj    = W4 软粒子：x = 透视投影 A = far/(near−far)、y = B = far·near/(near−far)（反解线性视距用；仅软粒子模式写）
 *   （锚定模式下 wind.xyz = 沿锚定盒轴 x/y/z 的粒子速度，wind.w = 连续密度绘制比例 count/maxCount。）
 *
 * W4（波 C）：
 * - 世界空间锚定（sunDir.w > 0.5）：粒子格位 = wmod(seed·size + drift, size) − size/2（世界固定的盒轴）；
 *   盒仍跟着相机（盒中心相对相机的偏移在 anchorX/Y/Z.w），drift 由 CPU 以 f64 每帧算好 → 相机平移时粒子留在
 *   世界原位。顶点改用相机相对坐标（CPU 把 viewProj 第 4 列换成投影矩阵自己的 col3(P)）→ 不再有 1.0 量级的大数相消。
 * - 连续密度：densityKeep = clamp((intensity + 带宽/2 − hash·绘制比例) / 带宽, 0, 1)，保留权重 0..1 乘到
 *   alphaScale（0 = 整个 quad 裁掉）→ 强度连续变化时密度连续，没有 round(maxCount·intensity) 的跳数。
 * - 受光色（lit.w > 0.5）：precipColor = lit.rgb·(1 + sky.w·scatter) + sky.rgb；scatter 见 sunScatter。
 * - 软粒子：独立的着色器变体（weatherShaderSoftParticles()），额外声明 texture_depth_2d 并在 fs 里读
 *   G-Buffer 深度做 0.3–1.2 m 淡出；基础模块（本模板）不声明该纹理、softDepthFade 恒 1.0。
 * - 旧路径（lit.w = 0、sunDir.w = 0、view.w = 0、无软粒子）不进任何新分支，或只多乘精确的 1.0 → 逐位不变。
 *
 * W2-F7 新增的 look.x 缺省 1（不传 maxCount 的旧路径不进拉伸分支）→ vs_snow 逐位不变。
 * W2-R2：vs_snow 对增强雪（style.y = alpha > 0.85）加屏幕尺寸封顶（55 m 内按距离缩小 half），缺省雪 0.8 不进分支。
 * W2-R4：vs_rain 增强路径（view.w > 0.5，Weather 传了 maxCount）改为屏幕空间定尺雨丝：把世界中心与沿速度
 *        前移 streakLen 的点投影到 NDC、在像素空间取方向，线宽恒 RAIN_PX_WIDTH px、线长 clamp(投影长度,
 *        RAIN_PX_LEN_MIN, RAIN_PX_LEN_MAX) px —— 近处不成板、远处不消失、不再受「速度沿视线被透视压扁」
 *        的楔形分布影响。view.w = 0（旧路径）时整段不执行，旧 vs_rain 逐字保留（12 / 90 页逐位不变）。
 *
 * W1 新增的两个开关缺省都是「关」（style.zw = 0、tint.w = 0、tint.rgb = 旧常量），此时着色器
 * 走与引入前逐字相同的旧路径（相机轴常量风、常量色、无近距淡出）→ 未调用新 API 的画面逐位不变。
 *   - tint.w > 0.5（Weather.setWind 之后）：风是世界固定的（ENU 下「吹向」方位），CPU 每帧把
 *     风 + 沿大地法向的下落换算到盒局部轴放进 wind.xyz；boxLocal 的回绕与 vs_rain 的速度都用它。
 *   - style.w > style.z（Weather.setNearFade 之后）：离相机太近的粒子按 smoothstep 淡出
 *     （避免近地机位偶发贴脸大团）。
 *
 * Instance attributes: loc 0 (per-vertex) quad corner vec2 in [-1,1];
 *                      loc 1 (per-instance) seed vec4 (xyz position seed, w phase).
 */
export const WEATHER_SHADER = /* wgsl */ `
struct WeatherParams {
  viewProj  : mat4x4<f32>,   // 0
  camPos    : vec4<f32>,     // 64
  right     : vec4<f32>,     // 80
  up        : vec4<f32>,     // 96
  forward   : vec4<f32>,     // 112
  boxOrigin : vec4<f32>,     // 128
  boxSize   : vec4<f32>,     // 144  xyz = size, w = time (s)
  motion    : vec4<f32>,     // 160  fallSpeed, swayAmp, streakLength, windSpeed
  style     : vec4<f32>,     // 176  elementSize, alpha, nearFadeStart, nearFadeEnd
  tint      : vec4<f32>,     // 192  rgb = 粒子颜色（线性）, w = 风模式开关（0 = 旧）
  wind      : vec4<f32>,     // 208  世界风 / 锚定模式：盒局部轴速度 xyz（归一化/秒），w = 锚定模式连续密度绘制比例
  look      : vec4<f32>,     // 224  x = 雪吹条带拉伸倍数（1 = 关），yzw = 水平风盒局部方向
  view      : vec4<f32>,     // 240  xy = 视口像素尺寸 (W, H)，z 预留，w = 屏幕空间雨丝开关（增强 = 1）
  lit       : vec4<f32>,     // 256  W4 受光：xyz = 太阳项颜色（线性 rgb），w = 受光模式（1 = 开 / 0 = 旧 tint）
  sky       : vec4<f32>,     // 272  W4 受光：xyz = 天光 + 雾光项颜色（线性 rgb），w = 前向散射增益（0 = 关）
  sunDir    : vec4<f32>,     // 288  W4：xyz = 指向太阳的单位方向（世界 / 归一化 ECEF），w = 世界锚定 + 连续密度（1 = 开）
  drift     : vec4<f32>,     // 304  W4 锚定：xyz = 世界格漂移相位（盒轴 x/y/z，归一化单位），w = 降水强度 0..1
  anchorX   : vec4<f32>,     // 320  W4 锚定：xyz = 世界固定的盒 x 轴（水平右），w = 盒中心沿 x 相对相机的偏移
  anchorY   : vec4<f32>,     // 336  W4 锚定：xyz = 世界固定的盒 y 轴（大地法向），w = 盒中心沿 y 的偏移
  anchorZ   : vec4<f32>,     // 352  W4 锚定：xyz = 世界固定的盒 z 轴（水平前），w = 盒中心沿 z 的偏移
  proj      : vec4<f32>,     // 368  W4 软粒子：x = 投影 A = far/(near−far)，y = B = far·near/(near−far)（反解线性视距；仅软粒子模式写）
};

@group(0) @binding(0) var<uniform> P : WeatherParams;

// W2-R4 屏幕空间定尺雨丝（增强路径）的像素尺寸常量（R4b 提分：更细更长 → 长宽比中位 ≈ 24:1）。
const RAIN_PX_WIDTH: f32 = 1.25;   // 线宽（px @720p；按 view.y/720 随分辨率缩放；抗锯齿后 ≈1–2 px 的细线）
const RAIN_PX_LEN_MIN: f32 = 30.0; // 线长下限（px @720p）：远处世界投影长度不足时拉到这里（长宽比 ≥ 24:1），读得出是雨线
const RAIN_PX_LEN_MAX: f32 = 64.0; // 线长上限（px @720p）：近处封顶，不糊屏
// W2-R4b：每实例随机差异 —— 长度 ×(0.75–1.25)、alpha ×(0.70–1.00)（按实例 seed 哈希），避免「针幕」般等长等亮。
const RAIN_PX_LEN_JITTER_LO: f32 = 0.75;
const RAIN_PX_LEN_JITTER_HI: f32 = 1.25;
const RAIN_PX_ALPHA_JITTER_LO: f32 = 0.70;
const RAIN_PX_ALPHA_JITTER_HI: f32 = 1.00;

struct VSOut {
  @builtin(position) pos    : vec4<f32>,
  @location(0)       corner : vec2<f32>,
  @location(1)       edge   : f32,   // min(局部盒内高度到上/下边界的归一距离)，0=贴边
  @location(2) @interpolate(flat) centreDist : f32, // 粒子中心到相机的距离（归一化单位）
  // W2-R4b：每实例亮度系数（flat）—— 增强雨 0.70–1.00 随机；旧路径雨 / 雪 恒 1.0（fs 里 ×1.0 逐位不变）。
  @location(3) @interpolate(flat) alphaScale : f32,
  // W4：前向散射因子（flat）pow(saturate(dot(viewDir, toSun)), 8)；未受光 / 无太阳方向恒 0。
  @location(4) @interpolate(flat) scatter : f32,
};

// W4（波 C）软粒子变体开关：本模板恒 false（不声明深度纹理绑定）；weatherShaderSoftParticles() 改成 true
// 并补上 @group(0) @binding(1) 的 texture_depth_2d 声明与 softDepthFade 的深度读取体。
const SOFT_PARTICLES: bool = false;
/** W4 连续密度软阈值带宽（强度单位）：实例在 intensity ± 带宽/2 内按 alpha 渐变，期望保留数 = maxCount·intensity。 */
const DENSITY_SOFT_BAND: f32 = 0.04;
/** W4 软粒子：片元处场景视距 − 粒子视距 在此区间（米）内由 0 淡入到 1；差值更大不淡（被遮挡时由深度测试剔除）。 */
const SOFT_FADE_NEAR_M: f32 = 0.3;
const SOFT_FADE_FAR_M: f32 = 1.2;
/** 归一化 ECEF → 米（同 Camera.EARTH_SCALE）。 */
const W4_EARTH_SCALE_M: f32 = 6378137.0;

// 缺省粒子颜色由 CPU 侧（Weather.ts 的同值常量）经 tint.rgb 传入；tint.w 缺省 0 = 旧路径。

/** 0..1 标量哈希（Dave Hoskins 式；输入实例 seed 的线性组合）—— W2-R4b 雨丝随机差异用。 */
fn rainHash(v : f32) -> f32 {
  var x = fract(v * 0.1031);
  x = x * (x + 33.33);
  x = x * (x + x);
  return fract(x);
}

/** Always-positive float modulo (wraps the particle inside the box). */
fn wmod(x : f32, y : f32) -> f32 {
  return x - y * floor(x / y);
}

/**
 * Axis perpendicular to "v" and roughly facing the camera, for building a
 * screen-facing quad around "v".  Falls back to "fallback" projected into the
 * view plane when the cross product degenerates (view parallel to v).
 */
fn screenAxis(v : vec3<f32>, toCam : vec3<f32>, fallback : vec3<f32>) -> vec3<f32> {
  let c = cross(v, toCam);
  let l = length(c);
  if (l > 1e-6) {
    return c / l;
  }
  let f = fallback - toCam * dot(fallback, toCam);
  let fl = length(f);
  return select(vec3<f32>(1.0, 0.0, 0.0), f / fl, fl > 1e-6);
}

/** Wrapped position inside the camera-anchored box, centred on boxOrigin. */
fn boxLocal(seed : vec3<f32>, phase : f32, sway : f32) -> vec3<f32> {
  let t    = P.boxSize.w;
  let size = P.boxSize.xyz;
  var off  = seed * size;
  if (P.tint.w > 0.5) {
    // 世界风模式：风 + 下落在盒局部轴的合成速度 w（w.y < 0 = 下落），CPU 每帧换算。
    let w = P.wind.xyz;
    off.y = wmod(off.y + t * w.y, size.y);
    off.x = wmod(off.x + t * w.x + sin(t * 1.7 + phase * 6.2831853) * sway, size.x);
    off.z = wmod(off.z + t * w.z + cos(t * 1.3 + phase * 6.2831853) * sway, size.z);
  } else {
    off.y = wmod(off.y - t * P.motion.x, size.y);
    off.x = wmod(off.x + t * P.motion.w + sin(t * 1.7 + phase * 6.2831853) * sway, size.x);
    off.z = wmod(off.z + t * P.motion.w * 0.6 + cos(t * 1.3 + phase * 6.2831853) * sway, size.z);
  }
  return off - size * 0.5;
}

fn toWorld(local : vec3<f32>) -> vec3<f32> {
  return P.boxOrigin.xyz
       + P.right.xyz   * local.x
       + P.up.xyz      * local.y
       + P.forward.xyz * local.z;
}

// ── W4（波 C）：世界锚定 / 连续密度 / 受光 / 前向散射 / 软粒子 ─────────────────────────────────
// 开关全部由 CPU 写入、缺省 0（lit.w = 受光、sunDir.w = 世界锚定 + 连续密度；软粒子另用独立变体）。
// 旧路径（两个开关皆 0、基础模块）不进任何新分支，或只多乘精确的 1.0 → 输出逐位不变。

/**
 * W4 连续密度：每实例保留权重 0..1；非锚定模式恒 1.0（旧路径 ×1.0 逐位不变）。
 * CPU 每帧画 ceil(maxCount·min(1, intensity + 带宽)) 个实例；实例哈希名次 rank = h·绘制比例 在
 * [0, 绘制比例) 均匀分布，keep = clamp((intensity + 带宽/2 − rank) / 带宽, 0, 1)：名次落后强度超过
 * 半带宽的实例透明（整 quad 裁掉），半带宽内的按 alpha 渐变 → 期望保留数 = maxCount·intensity，
 * 强度连续变化时密度连续（不再随 round(maxCount·intensity) 跳数）。
 */
fn densityKeep(seed : vec4<f32>) -> f32 {
  if (P.sunDir.w <= 0.5) { return 1.0; }
  let h    = rainHash(seed.x * 12.9898 + seed.y * 78.233 + seed.z * 37.719 + seed.w * 93.989);
  let rank = h * max(P.wind.w, 1e-6);
  return clamp((P.drift.w + DENSITY_SOFT_BAND * 0.5 - rank) / DENSITY_SOFT_BAND, 0.0, 1.0);
}

/**
 * W4 世界锚定：粒子在盒内的格位（盒轴 x/y/z，已减 size/2 → 与旧 boxLocal 同值域）。
 * 旧 boxLocal 的相位是 seed·size + 速度·t（盒随相机走 → 粒子贴在镜头上）；这里改成
 * wmod(seed·size + drift, size)，drift = wmod(∫v dt − 相机世界坐标, size) 由 CPU 以 f64 每帧算好：
 * 相机平移只改 drift，粒子留在世界原位；雪花摆动照旧（在盒 x/z 轴 = 世界水平轴）。
 */
fn anchoredLocal(seed : vec3<f32>, phase : f32, sway : f32) -> vec3<f32> {
  let t    = P.boxSize.w;
  let size = P.boxSize.xyz;
  let base = seed * size + P.drift.xyz;
  let ox   = wmod(base.x + sin(t * 1.7 + phase * 6.2831853) * sway, size.x);
  let oy   = wmod(base.y, size.y);
  let oz   = wmod(base.z + cos(t * 1.3 + phase * 6.2831853) * sway, size.z);
  return vec3<f32>(ox, oy, oz) - size * 0.5;
}

/** W4 世界锚定：盒内格位 → 相机相对的世界偏移（世界固定的盒轴 + 盒中心相对相机的偏移；归一化单位）。 */
fn anchoredRel(local : vec3<f32>) -> vec3<f32> {
  return P.anchorX.xyz * (local.x + P.anchorX.w)
       + P.anchorY.xyz * (local.y + P.anchorY.w)
       + P.anchorZ.xyz * (local.z + P.anchorZ.w);
}

/**
 * W4 前向散射因子 0..1：视线（粒子 → 相机）×「相机 → 太阳」夹角余弦的 8 次幂（迎着太阳看 = 1、背光 ≈ 0）。
 * 未接受光（lit.w ≤ 0.5）或 CPU 未给太阳方向（|sunDir| < 0.5）→ 0。
 */
fn sunScatter(camOff : vec3<f32>) -> f32 {
  if (P.lit.w <= 0.5 || dot(P.sunDir.xyz, P.sunDir.xyz) < 0.25) { return 0.0; }
  let viewDir = normalize(-camOff);
  return pow(saturate(dot(viewDir, P.sunDir.xyz)), 8.0);
}

/**
 * W4 受光色（线性 rgb）：太阳项 ×（1 + 前向散射增益 × scatter）+ 天光项；未接受光返回旧 tint（逐位不变）。
 */
fn precipColor(scatter : f32) -> vec3<f32> {
  if (P.lit.w > 0.5) {
    return P.lit.rgb * (1.0 + P.sky.w * scatter) + P.sky.rgb;
  }
  return P.tint.rgb;
}

/**
 * W4 软粒子淡出系数 0..1：片元处「场景线性视距 − 粒子线性视距」在 [SOFT_FADE_NEAR_M, SOFT_FADE_FAR_M]（米）内由 0 淡入到 1
 * （粒子扎进地形 / 物体前 1.2 m 起渐隐，不再被深度测试硬切）。两个视距都由同一组透视系数从深度值反解：
 * viewDist = B / (A + depth)，A = proj.x = far/(near−far)、B = proj.y = far·near/(near−far)（深度 d = −A − B/z_view
 * 解出 z_view = −B/(A + d)，视距 = −z_view = B/(A + d)）；同一相机两者同式，差值只取决于两个深度值之差。
 * 基础模块（SOFT_PARTICLES = false）恒 1.0。
 */
fn softDepthFade(fragPos : vec4<f32>) -> f32 {
  if (SOFT_PARTICLES) {
    // @@W4_SOFT_BODY@@
  }
  return 1.0;
}

@vertex
fn vs_rain(
  @location(0) corner : vec2<f32>,
  @location(1) seed   : vec4<f32>,
) -> VSOut {
  var local  = boxLocal(seed.xyz, seed.w, 0.0);
  var world  = toWorld(local);
  // W4 世界锚定（sunDir.w > 0.5）：格位来自世界固定的相位；camOff = 粒子中心相对相机的偏移（小向量，无大数相消）。
  // keep = 连续密度保留权重（非锚定恒 1.0 → 乘 1.0 逐位不变）；旧路径的 local / world 表达式不动。
  var camOff = world - P.camPos.xyz;
  let keep   = densityKeep(seed);
  let anchored = P.sunDir.w > 0.5;
  if (anchored) {
    local  = anchoredLocal(seed.xyz, seed.w, 0.0);
    camOff = anchoredRel(local);
    world  = P.camPos.xyz + camOff;
  }

  // ── W2-R4 增强路径（传了 maxCount → CPU 写 viewport.w = 1）：屏幕空间定尺雨丝 ──────────────
  // 世界空间固定宽度在 720p 下是死跷跷板（宽 0.18 m 在 300 m ≈0.73 px 被 TAA 吃没、近处又成粗条）。
  // 这里把世界中心 world 与沿速度前移 streakLen 的点分别投影，在像素空间取方向：
  //   dirPx  = normalize(((n1.xy) − n0.xy) · 0.5·view.xy)            （NDC 差 × 半视口像素 → 真实像素向量）
  //   pxScale = clamp(view.y / 720, 0.75, 2.5)                        （HiDPI / 分辨率缩放：像素常量以 720p 为基准）
  //   lenPx  = clamp(投影长度, RAIN_PX_LEN_MIN, RAIN_PX_LEN_MAX)·pxScale × mix(0.75, 1.25, hash(seed))（每实例长度差异）
  //   wPx    = RAIN_PX_WIDTH·pxScale = 1.25 px@720p（恒定细线；30–64 px × 1.25 px，抖动后长宽比 ≥ 18:1、中位 ≈ 24:1）
  //   alphaScale = mix(0.70, 1.00, hash(seed)) → fs_rain 的 k 再乘它（每实例亮度差异，避免等长等亮「针幕」）。
  // 顶点 = (n0.xy + dirPx/perpPx 的像素偏移 / 半视口) × clip.w，深度取中心 clip.z；corner / edge 羽化逻辑不变。
  if (P.view.w > 0.5) {
    let vLocS = select(vec3<f32>(P.motion.w, -P.motion.x, P.motion.w * 0.6), P.wind.xyz, P.tint.w > 0.5);
    let velCam = P.right.xyz * vLocS.x + P.up.xyz * vLocS.y + P.forward.xyz * vLocS.z;
    // W4 锚定：速度用世界固定的锚定盒轴（wind.xyz 此时是沿锚定盒轴的分量）；非锚定 = 旧 velCam（表达式同旧逐位不变）。
    let velAnc = P.anchorX.xyz * vLocS.x + P.anchorY.xyz * vLocS.y + P.anchorZ.xyz * vLocS.z;
    let velW  = normalize(select(velCam, velAnc, anchored));
    // W4：投影点用相机相对坐标（锚定模式下 CPU 已把 viewProj 第 4 列换成 col3(P)）→ 非锚定仍是 world（逐位不变）。
    let posC  = select(world, camOff, anchored);
    let c0    = P.viewProj * vec4<f32>(posC, 1.0);
    let c1    = P.viewProj * vec4<f32>(posC + velW * P.motion.z, 1.0);
    let halfVp = max(P.view.xy, vec2<f32>(1.0, 1.0)) * 0.5;
    let pxScale = clamp(P.view.y / 720.0, 0.75, 2.5);
    let rndLen  = rainHash(seed.w * 61.0 + seed.x * 13.7);
    let rndAlpha = rainHash(seed.y * 47.0 + seed.z * 29.3 + 5.0);
    let okW   = c0.w > 1e-6 && c1.w > 1e-6;
    let n0    = c0.xy / max(c0.w, 1e-6);
    let n1    = c1.xy / max(c1.w, 1e-6);
    let dirRaw = (n1 - n0) * halfVp;
    let lenRaw = length(dirRaw);
    let dirPx  = select(vec2<f32>(0.0, -1.0), dirRaw / max(lenRaw, 1e-4), okW && lenRaw > 1e-3);
    let perpPx = vec2<f32>(-dirPx.y, dirPx.x);
    let lenPx  = clamp(lenRaw, RAIN_PX_LEN_MIN * pxScale, RAIN_PX_LEN_MAX * pxScale)
               * mix(RAIN_PX_LEN_JITTER_LO, RAIN_PX_LEN_JITTER_HI, rndLen);
    let wPx    = RAIN_PX_WIDTH * pxScale;
    let offPx  = dirPx * (corner.y * lenPx * 0.5) + perpPx * (corner.x * wPx * 0.5);
    let ndcS   = n0 + offPx / halfVp;
    var outS : VSOut;
    outS.pos    = vec4<f32>(ndcS * max(c0.w, 1e-6), c0.z, max(c0.w, 1e-6));
    if (!okW) { outS.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); } // 中心在近平面后：整个 quad 裁掉
    outS.corner = corner;
    outS.edge   = min(local.y / P.boxSize.y + 0.5, 0.5 - local.y / P.boxSize.y) * 2.0;
    outS.centreDist = distance(world, P.camPos.xyz);
    outS.alphaScale = mix(RAIN_PX_ALPHA_JITTER_LO, RAIN_PX_ALPHA_JITTER_HI, rndAlpha);
    outS.scatter = 0.0;
    if (anchored) {
      // W4：相机相对距离 + 连续密度（keep 权重乘进 alphaScale，0 → 整个 quad 裁到屏外）+ 前向散射因子
      outS.centreDist = length(camOff);
      outS.alphaScale = outS.alphaScale * keep;
      outS.scatter = sunScatter(camOff);
      if (keep <= 0.0) { outS.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); }
    }
    return outS;
  }

  // ── 旧路径（不传 maxCount：viewport.w = 0）逐字保留 → 12 / 90 页逐位不变 ──
  var vel : vec3<f32> = vec3<f32>(0.0, -1.0, 0.0);
  if (P.tint.w > 0.5) {
    // 世界风模式：风 + 沿大地法向的下落（已在盒局部轴）。
    vel = P.wind.xyz;
  } else {
    // Fall velocity in world space (same recipe as the wrap offsets above).
    let vLocal = vec3<f32>(P.motion.w, -P.motion.x, P.motion.w * 0.6);
    vel        = P.right.xyz * vLocal.x + P.up.xyz * vLocal.y + P.forward.xyz * vLocal.z;
  }
  vel        = normalize(vel);

  let toCam  = normalize(P.camPos.xyz - world);
  let side   = screenAxis(vel, toCam, P.right.xyz);

  let halfLen = P.motion.z * 0.5;                    // streak length / 2
  let halfW   = P.style.x * 0.5;                     // streak thickness / 2
  let p = world + vel * (corner.y * halfLen) + side * (corner.x * halfW);

  var out : VSOut;
  out.pos    = P.viewProj * vec4<f32>(p, 1.0);
  out.corner = corner;
  // 顶/底 wrap 边界羽化系数（8% 高度带内淡入淡出，消除分层突变亮带）
  out.edge   = min(local.y / P.boxSize.y + 0.5, 0.5 - local.y / P.boxSize.y) * 2.0;
  out.centreDist = distance(world, P.camPos.xyz);
  out.alphaScale = 1.0; // 旧路径：无每实例亮度差异（fs 里 ×1.0 逐位不变）
  out.scatter = 0.0;
  if (anchored) {
    // W4 锚定（未传 maxCount 的雨）：锚定盒轴速度 + 相机相对投影 + 连续密度 + 前向散射
    let vA = normalize(P.anchorX.xyz * P.wind.x + P.anchorY.xyz * P.wind.y + P.anchorZ.xyz * P.wind.z);
    let sideA = screenAxis(vA, -normalize(camOff), P.anchorX.xyz);
    out.pos = P.viewProj * vec4<f32>(camOff + vA * (corner.y * halfLen) + sideA * (corner.x * halfW), 1.0);
    out.centreDist = length(camOff);
    out.alphaScale = keep;
    out.scatter = sunScatter(camOff);
    if (keep <= 0.0) { out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); }
  }
  return out;
}

@vertex
fn vs_snow(
  @location(0) corner : vec2<f32>,
  @location(1) seed   : vec4<f32>,
) -> VSOut {
  var local  = boxLocal(seed.xyz, seed.w, P.motion.y);
  var world  = toWorld(local);
  var toCam  = normalize(P.camPos.xyz - world);
  // W4 世界锚定（sunDir.w > 0.5）：同 vs_rain（世界固定格位 + 相机相对偏移 camOff）；keep = 连续密度保留权重。
  var camOff = world - P.camPos.xyz;
  let keep   = densityKeep(seed);
  let anchored = P.sunDir.w > 0.5;
  if (anchored) {
    local  = anchoredLocal(seed.xyz, seed.w, P.motion.y);
    camOff = anchoredRel(local);
    world  = P.camPos.xyz + camOff;
    toCam  = -normalize(camOff);
  }

  let side  = screenAxis(cross(P.forward.xyz, toCam), toCam, P.right.xyz);
  let upAx  = cross(side, toCam);

  var half  = P.style.x * 0.5;                       // flake radius
  if (P.style.y > 0.85) {
    // W2-R2 增强雪（alpha 0.9）屏幕尺寸封顶：55 m 以内绒毛半径随距离等比缩小（投影张角恒等于 55 m 处），
    // 近地机位不再出现近大远小的巨大虚斑 → 雪花大小更均匀。缺省雪 alpha 0.8 不进此分支（逐位不变）。
    let snowCamDist = select(distance(world, P.camPos.xyz), length(camOff), anchored);
    let snowCapDistM = 55.0 / 6378137.0;             // 55 m → 归一化单位（同 WEATHER_EARTH_SCALE）
    half = half * min(1.0, snowCamDist / snowCapDistM);
  }
  // W4：pOff = billboard 角点偏移（相对粒子中心）；p = world + pOff 是旧表达式（逐字保留）；锚定模式用 camOff + pOff
  // 直接算相机相对位置（不从 world 相减，避免 1.0 量级坐标的 0.4 m 舍入误差把近处雪花拉歪）。
  var pOff = (side * corner.x + upAx * corner.y) * half;
  var p = world + (side * corner.x + upAx * corner.y) * half;
  if (P.look.x > 1.0) {
    // W2-F7 暴雪 / 强风吹雪条带：把雪花 quad 沿屏幕投影的水平风向拉长 stretch 倍（2–4×），
    // 横向按 1/sqrt(stretch) 收窄保持面积；片元径向 alpha 落在拉伸后的 quad 上 → 横向短条带。
    // 缺省 look.x = 1 不进此分支（旧路径逐位不变）。W4 锚定：水平风向分量沿锚定盒轴（look.yzw）。
    let wCam = P.right.xyz * P.look.y + P.up.xyz * P.look.z + P.forward.xyz * P.look.w;
    let wAnc = P.anchorX.xyz * P.look.y + P.anchorY.xyz * P.look.z + P.anchorZ.xyz * P.look.w;
    let wWorld = select(wCam, wAnc, anchored);
    let wScreen = wWorld - toCam * dot(wWorld, toCam);
    let wLen = length(wScreen);
    if (wLen > 1e-4) {
      let along = wScreen / wLen;
      let across = cross(along, toCam);
      let stretch = P.look.x;
      p = world + along * (corner.x * half * stretch) + across * (corner.y * half * inverseSqrt(stretch));
      pOff = along * (corner.x * half * stretch) + across * (corner.y * half * inverseSqrt(stretch));
    }
  }

  var out : VSOut;
  out.pos    = P.viewProj * vec4<f32>(p, 1.0);
  out.corner = corner;
  out.edge   = min(local.y / P.boxSize.y + 0.5, 0.5 - local.y / P.boxSize.y) * 2.0;
  out.centreDist = distance(world, P.camPos.xyz);
  out.alphaScale = 1.0; // 雪：保持现 billboard 方案（R3 已过），无每实例亮度差异
  out.scatter = 0.0;
  if (anchored) {
    // W4：相机相对投影（viewProj 第 4 列已是 col3(P)）+ 连续密度 + 前向散射因子
    out.pos = P.viewProj * vec4<f32>(camOff + pOff, 1.0);
    out.centreDist = length(camOff);
    out.alphaScale = keep;
    out.scatter = sunScatter(camOff);
    if (keep <= 0.0) { out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); }
  }
  return out;
}

@fragment
fn fs_rain(
  @builtin(position) fragPos : vec4<f32>,
  @location(0) corner : vec2<f32>,
  @location(1) edge : f32,
  // 与 VSOut 的 location(2)/(3)/(4) @interpolate(flat) 必须逐项一致（入口点 IO 的插值类型不匹配会让建管线校验失败）
  @location(2) @interpolate(flat) centreDist : f32,
  @location(3) @interpolate(flat) alphaScale : f32,
  @location(4) @interpolate(flat) scatter : f32,
) -> @location(0) vec4<f32> {
  // 条带尖端 + 横向边缘双羽化（硬矩形边不可见）。
  let fade = (1.0 - abs(corner.y) * 0.2) * (1.0 - abs(corner.x) * 0.3);
  // 盒边界羽化：wrap 瞬移的粒子淡入，消除水平分层亮带。
  let edgeFade = smoothstep(0.0, 0.08, edge);
  // W2-R4b：alphaScale = 增强雨每实例亮度随机 0.70–1.00；旧路径恒 1.0（×1.0 精确 → 旧画面逐位不变）。
  var k = P.style.y * fade * edgeFade * alphaScale;
  if (P.style.w > P.style.z) {
    // 近距淡出（setNearFade 开启时；缺省 zw = 0 不进此分支）。
    k = k * smoothstep(P.style.z, P.style.w, centreDist);
  }
  // W4：受光色 + 软粒子。基础模块的旧路径（非受光）不进此分支 → 走下面的旧 return（逐位不变）；软粒子变体
  //（SOFT_PARTICLES = true）在非受光模式下也进此分支：precipColor 原样返回 P.tint.rgb，只把 alpha 乘上淡出系数。
  if (P.lit.w > 0.5 || SOFT_PARTICLES) {
    return vec4<f32>(precipColor(scatter), k * softDepthFade(fragPos));
  }
  return vec4<f32>(P.tint.rgb, k);
}

@fragment
fn fs_snow(
  @builtin(position) fragPos : vec4<f32>,
  @location(0) corner : vec2<f32>,
  @location(1) edge : f32,
  // 同 fs_rain：插值类型须与 VSOut.location(2)/(3)/(4) 的 flat 一致
  @location(2) @interpolate(flat) centreDist : f32,
  @location(3) @interpolate(flat) alphaScale : f32,
  @location(4) @interpolate(flat) scatter : f32,
) -> @location(0) vec4<f32> {
  // Soft round flake: corner is quad-space [-1,1].
  let d     = length(corner);
  var alpha = (1.0 - smoothstep(0.55, 1.0, d)) * P.style.y * smoothstep(0.0, 0.08, edge) * alphaScale;
  if (P.style.w > P.style.z) {
    alpha = alpha * smoothstep(P.style.z, P.style.w, centreDist);
  }
  // W4：受光色 + 软粒子（同 fs_rain；旧路径不进此分支 → 下面的旧 discard / return 逐位不变）。
  if (P.lit.w > 0.5 || SOFT_PARTICLES) {
    let a = alpha * softDepthFade(fragPos);
    if (a <= 0.004) {
      discard;
    }
    return vec4<f32>(precipColor(scatter), a);
  }
  if (alpha <= 0.004) {
    discard;
  }
  return vec4<f32>(P.tint.rgb, alpha);
}
`;

/**
 * W4 软粒子着色器变体：在 {@link WEATHER_SHADER} 上做三处定点替换 ——
 *   1. `SOFT_PARTICLES` 置 true，并在 uniform 绑定之后补一条 `@group(0) @binding(1)` 的 `texture_depth_2d`
 *      （G-Buffer 深度；Weather 的只读深度附件同时作纹理采样）；
 *   2. `softDepthFade` 的占位注释换成深度读取体（viewProj 反解视距，0.3–1.2 m 淡出）。
 * 基础模块本身不含任何纹理绑定 → 旧 BGL（只有 binding 0）与旧页面不受影响；本函数的返回值只给
 * `Weather.setSoftParticles(true)` 之后的管线用。锚点缺失 / 重复一律抛错（不静默产出坏着色器）。
 */
export function weatherShaderSoftParticles(): string {
  let src = WEATHER_SHADER;
  src = replaceOnce(src, 'const SOFT_PARTICLES: bool = false;',
    'const SOFT_PARTICLES: bool = true;\n'
    + '// G-Buffer 深度（depth32float）：与只读深度附件是同一张纹理（depthReadOnly 的 pass 内可采样）。\n'
    + '@group(0) @binding(1) var sceneDepth : texture_depth_2d;');
  src = replaceOnce(src, '    // @@W4_SOFT_BODY@@', [
    '    let a = P.proj.x;',
    '    let b = P.proj.y;',
    '    if (a < -1e-9) {',
    '      let sd = textureLoad(sceneDepth, vec2<i32>(fragPos.xy), 0);',
    '      let distScene = b / (a + sd);',
    '      let distPart  = b / (a + max(fragPos.z, 0.0));',
    '      return smoothstep(SOFT_FADE_NEAR_M, SOFT_FADE_FAR_M, (distScene - distPart) * W4_EARTH_SCALE_M);',
    '    }',
  ].join('\n'));
  return src;
}

/** 把 `anchor` 恰好出现一次的地方换成 `replacement`（用函数替换，避免 `$` 被当作替换模式）；出现次数不对即抛错。 */
function replaceOnce(src: string, anchor: string, replacement: string): string {
  const n = src.split(anchor).length - 1;
  if (n !== 1) {
    throw new Error(`WeatherShader.softParticles: 锚点出现 ${n} 次（应为 1）：${JSON.stringify(anchor)}`);
  }
  return src.replace(anchor, () => replacement);
}

export default WEATHER_SHADER;

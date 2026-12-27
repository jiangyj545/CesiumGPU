/**
 * Deferred lighting pass shader.
 * Reads G-Buffer textures and computes PBR-style directional lighting.
 * Full-screen triangle approach.
 *
 * P2 后处理双路径（见 LightingPass.setHdrOutput）：
 *  - LIGHTING_SHADER     LDR：内嵌 Reinhard + gamma（旧路径；地表像素跳过这两步）。
 *  - LIGHTING_SHADER_HDR HDR：线性直通（Reinhard/gamma 交给后处理
 *    ToneMappingPass），供 postProcess.enabled 时使用。
 * 两变体共享 SHADER_CORE —— 主体只有一份，尾段分叉。
 *
 * 材质与色彩改造 W1 两个惰性开关（selectLightingShader 第 6 参；都不开时上述 16 + 48
 * 变体逐字节不变）：
 *  - `linear`（仅 hdr）：injectLinearOutputCore + TAIL_LINEAR（显示域 → 线性，修地表二次 gamma）；
 *  - `pbr`：injectPbrCore（GGX 直射分派 + IBL；组 1 binding 5/6 材质/自发光、组 3 binding 11 PbrParams）。
 *    尾段按输出域三选一：线性 HDR（TAIL_LINEAR_PBR，PBR 像素已是线性）/ HDR 直通即 toneMapping:'none'
 *    （TAIL_PASSTHROUGH_PBR，PBR 像素 gamma 编码到显示域）/ LDR（TAIL_LDR，PBR 像素照常 Reinhard + gamma）。
 */
import { SHADOW_RECEIVER_MODULE } from './ShadowShader';
import { CLOUD_SHADOW_RECEIVER_MODULE } from './CloudShader';
import { GLOBE_MARKER_THRESHOLD, GLOBE_SURFACE_MARKER } from './GBufferShader';
import {
  ATMO_PARAMS_STRUCT_WGSL,
  AERIAL_PARAMS_STRUCT_WGSL,
  ATMO_AERIAL_WGSL,
} from './AtmosphereSkyShader';
import { LOCAL_LIGHT_PBR_WGSL_MODULE, LOCAL_LIGHT_WGSL_MODULE } from '../scene/LocalLight';

/**
 * 地表环境光下限：地球表面（影像 / 地形瓦片、底座椭球、极地填充）在光照循环后
 * 的总着色系数每通道下限——夜面（及 CSSM 阴影内）总系数 0.08×lightColor 被抬到
 * 0.3，画面 ≥ 反照率×0.3，不再黑成洞（这是 Globe.enableLighting 能放心默认
 * true 的前提，见 Globe.ts 注释）。等价形式：shade = max(Σ max(N·L,0)×color +
 * ambient, floor)（TS 镜像 = 同文件 globeShade()）。注意下限**不在** per-light
 * 的 ambient 行取 max(·, 0.3)：0.08 < 0.3 恒等于 0.3，会把向光面抬到
 * 0.96+0.3 = 1.26，破坏 ±10% 曝光校准（正对光平地须 ≈ 1.04）。
 */
export const GLOBE_AMBIENT_FLOOR = 0.3;

// ── W3（波 C）：天气地表参数（湿 / 积雪 / 降水强度 / 积水 / 涟漪 / 溅水）────────────────────
// WeatherSurfaceParams UBO 32 B（2 × vec4，16 B 对齐）：
//   params @0  : x=wetness y=snowCover z=precipIntensity w=tileIndexX
//   anim   @16 : x=timeSec（动画时间，回绕到 [0, 4096) s） y=camRelX z=camRelZ（相机在 16 m tile 内的局部坐标，
//                归一化 ECEF） w=tileIndexZ
// 积水量 / 涟漪强度 / 溅水门控由着色器从 wetness / precipIntensity / snowCover 现算（纯函数同式导出供单测）。
export const WEATHER_SURFACE_UBO_BYTES = 32;
export const WEATHER_SURFACE_PARAMS_FLOATS = 8;
export const WEATHER_SURFACE_OFFSETS = Object.freeze({ params: 0, anim: 16 });
/** 涟漪 / 溅水 / 积水噪声的世界 tile 边长（米）。tile 内按整数格分格，跨 tile 连续。 */
export const WEATHER_TILE_M = 16;
/** 动画时间回绕周期（秒）：保持 f32 相位精度（0.34 s 溅水生命期在万秒量级仍可分辨）。 */
export const WEATHER_TIME_WRAP_SEC = 4096;

const wxClamp01 = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? Math.min(Math.max(v, 0), 1) : 0);
/**
 * W3-R2 湿表面调参表（TS ↔ WGSL 字面值一一对应，单测对账）。R1 检查 FAIL 后的重标定：
 *  - 积水：可见性靠「反射天光 > 被压暗的漫反射」→ 湿膜 / 积水都加 Fresnel 天光反射（AP 用 LUT 但按环境光代理钳幅），
 *    积水 F0 / Schlick 幂 / 增益 = 0.05 / 4.0 / 0.70（波 H-R2 值；W3-R2 值 0.08 / 3.5 / 1.05）；反射强度随湿度的 wetGain 继续上升（0.70 → 1.15；W3-R2 值 0.70 → 1.45）；
 *  - 涟漪：法线 ×0.42、环更大更慢；另设加性波峰闪点（gWeatherRippleCrest，只近场 <140 m、只雨）；
 *  - 溅水：1.0 m 格（16 m tile / 16）、周期 1.0 s、生命 0.34 s、环半径 0→0.30 m、环宽 0.05 m、<60 m 渐隐、只雨。
 *  - 波 H-R2 重标定（水洼两段式：pudFill / pudAmp；表共 52 键）：旧式下中雨 / 暴雨积水近饱和、毛毛雨反比中雨暗 →
 *    pudAmt = smoothstep(0.25, 1.0, wetness)，湿度不足时成片阈值带上移 pudFill = (1 − pudAmt)·puddleFillSpread、
 *    积水幅度饱和 pudAmp = smoothstep(0, puddleAmpSat, pudAmt)；非 AP 环境色地平线因子 1.6 → 1.3。
 */
export const WEATHER_SURFACE_TUNING = Object.freeze({
  wetGainLo: 0.70, wetGainHi: 1.15, sheenGain: 0.04,
  filmF0: 0.02, filmPow: 5.0, filmGain: 0.38,
  envHorizon: 1.3, envZenith: 1.0, envApLo: 0.75, envApHi: 2.2,
  // R2-far：新增反射类项（湿膜 Fresnel / 积水 env / 积水太阳 / 波峰闪点）的远距衰减：distM ≥ hi 时只保留 floor 倍；
  // A60 ROI（93–222 m）几乎不动，C12/ground（<60 m）不动，远眺（5–36 km）回落接近 R1/R4。
  farFadeLoM: 220, farFadeHiM: 1000, farFloor: 0.20,
  puddleWetLo: 0.25, puddleWetHi: 1.0, puddleSolidLo: 0.42, puddleSolidHi: 0.68,
  // 波 H-R2 重标定（水洼两段式）：pudAmt = smoothstep(puddleWetLo, puddleWetHi, wetness)（W3-R2 值 0.35, 0.90）；湿度不足时成片阈值带整体上移
  // pudFill = (1 − pudAmt) · puddleFillSpread（rain pudAmt 0.896 → 上移 0.0624；heavyRain 1.0 → 0）→ 实际阈值带 = [puddleSolidLo + pudFill, puddleSolidHi + pudFill]
  // （puddleSolidLo / Hi 的波 H-R1 值 0.46 / 0.76）；积水幅度饱和 pudAmp = smoothstep(0, puddleAmpSat, pudAmt)（中雨近满幅、毛毛雨 ≈ 0.25）。
  puddleFillSpread: 0.60, puddleAmpSat: 0.80,
  // 波 H-R1（水洼形态；R2 旧值只作历史对照）：分布场 n = 大尺度 64 m（puddleLargeTiles = 4 tile / 格）× puddleWgtLarge
  // + 中尺度 8 m（每 tile 2 格）× puddleWgtMid + 细碎 2 m（每 tile 8 格）× puddleWgtSmall（三权重和 = 1；R2 旧值 0.70 / 0.30 两层）；
  // 成片阈值带基础宽度 0.26（puddleSolidHi − puddleSolidLo；波 H-R1 值 0.46–0.76、W3-R2 旧值 0.42–0.64）= 数米宽的连续「水深」渐变）；gWeatherPuddle 即连续水深 d ∈ [0,1]；
  // 每片水洼微倾：8 m 层前向差分（步长 puddleTiltStepM 米，x / z 各一次）× puddleTilt，只改积水反射法线；
  // 天光方向性：积水 env × (1 + puddleSunAzGain · pow(max(az, 0), puddleSunAzPow))（az = 反射方向与太阳方位水平分量余弦）。
  puddleWgtLarge: 0.50, puddleWgtMid: 0.35, puddleWgtSmall: 0.15, puddleLargeTiles: 4,
  puddleTilt: 0.20, puddleTiltStepM: 2.0, puddleSunAzGain: 0.45, puddleSunAzPow: 1.5,
  puddleF0: 0.05, puddlePow: 4.0, puddleGain: 0.70,
  puddleSunPow: 220, puddleSunGain: 4.0, puddleSunCap: 0.9,
  rippleNormal: 0.42, rippleCrestGain: 0.30, rippleFadeLoM: 40, rippleFadeHiM: 140,
  rippleRateA: 0.85, rippleRateB: 1.4, rippleRadiusA: 0.52, rippleRadiusB: 0.30,
  rippleFreq: 48, rippleDecay: 5.5,
  splashPeriodSec: 1.0, splashLifeSec: 0.34, splashRadiusM: 0.30, splashWidthM: 0.05,
  splashGate: 0.45, splashFadeLoM: 22, splashFadeHiM: 60, splashSkyGain: 0.34, splashSunGain: 0.12,
});
/** 纯函数：积水量 pudAmt = smoothstep(0.25, 1.0, wetness)（波 H-R2 重标定：drizzle 0.50 少量零星 → rain 0.85 成片未满 → heavyRain 1.00 满；W3-R2 旧式 0.35, 0.90）。 */
export function weatherPuddleAmount(wetness: number): number {
  const t = Math.min(Math.max((wxClamp01(wetness) - 0.25) / 0.75, 0), 1);
  return t * t * (3 - 2 * t);
}
/** 纯函数：雨滴涟漪强度 = clamp(precipIntensity·1.2, 0, 1) · wetness · (1 − smoothstep(0.06, 0.25, snowCover))（雪景严格 0）。 */
export function weatherRippleStrength(precipIntensity: number, wetness: number, snowCover = 0): number {
  const s = wxClamp01(snowCover);
  const t = Math.min(Math.max((s - 0.06) / 0.19, 0), 1);
  return wxClamp01(wxClamp01(precipIntensity) * 1.2) * wxClamp01(wetness) * (1 - t * t * (3 - 2 * t));
}
/** 纯函数：相机位置（归一化 ECEF x/z）→ 所在 16 m tile 的整数索引 + tile 内局部坐标（双精度求差后落 f32）。 */
export function weatherTileAnchor(camX: number, camZ: number): { tileX: number; tileZ: number; relX: number; relZ: number } {
  const tileNorm = WEATHER_TILE_M / 6378137.0;
  const x = Number.isFinite(camX) ? camX : 0;
  const z = Number.isFinite(camZ) ? camZ : 0;
  const fx = Math.floor(x / tileNorm);
  const fz = Math.floor(z / tileNorm);
  return { tileX: fx, tileZ: fz, relX: x - fx * tileNorm, relZ: z - fz * tileNorm };
}
/** 纯函数：打包 WeatherSurfaceParams（8 floats）。缺省全 0（零回归）；非法值按 0 / 0 处理。 */
export function packWeatherSurface(
  p: { wetness?: number; snowCover?: number; precipIntensity?: number } | null | undefined,
  timeSec = 0,
  anchor: { tileX?: number; tileZ?: number; relX?: number; relZ?: number } | null = null,
): Float32Array<ArrayBuffer> {
  // 返回类型收窄到 Float32Array<ArrayBuffer>（TS 5.7+ 泛型 TypedArray）：直接喂 GPUBuffer.writeBuffer 的 BufferSource。
  const data = new Float32Array(WEATHER_SURFACE_PARAMS_FLOATS);
  const t = Number.isFinite(timeSec) ? ((timeSec % WEATHER_TIME_WRAP_SEC) + WEATHER_TIME_WRAP_SEC) % WEATHER_TIME_WRAP_SEC : 0;
  const fin = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : 0);
  data[0] = wxClamp01(p?.wetness);
  data[1] = wxClamp01(p?.snowCover);
  data[2] = wxClamp01(p?.precipIntensity);
  data[3] = fin(anchor?.tileX);   // params.w = tileIndexX
  data[4] = t;                    // anim.x = timeSec
  data[5] = fin(anchor?.relX);    // anim.y = camRelX
  data[6] = fin(anchor?.relZ);    // anim.z = camRelZ
  data[7] = fin(anchor?.tileZ);   // anim.w = tileIndexZ
  return data;
}

/**
 * 地球表面着色 TS 镜像（与 LightingShader 地表行为一致，白光特例：
 * light.color = [1,1,1] 时逐通道结果相等）。着色器行为：地表照常走光照循环
 * （镜面项 ×gGlobeSpecScale=0）+ 循环后总系数下限 max(·, GLOBE_AMBIENT_FLOOR)，
 * LDR 尾段跳过 Reinhard/gamma——即 shade_total = max(max(N·L,0)×intensity +
 * ambient, floor)，本函数为标量版。
 *
 * 曝光校准：默认灯 intensity 1.2 下 N·L=0.8（默认灯在湖北上空正俯视平地的
 * N·L）→ max(0.8×1.2+0.08, 0.3) = 1.04，正对光的平地画面 ≈ 反照率原样（±10%）；
 * 背光（N·L=−1）→ max(0.08, 0.3) = 0.3。
 */
export function globeShade(
  ndotl: number,
  intensity: number,
  ambient: number,
  floor: number = GLOBE_AMBIENT_FLOOR,
): number {
  const direct = Math.max(ndotl, 0) * intensity;
  return Math.max(direct + ambient, floor);
}

const CORE_SRC = /* wgsl */`
// ── Uniforms ──────────────────────────────────────────────────────────────────

// 256B camera UBO — layout single source of truth: src/renderer/CameraUniforms.ts
// (nearFar is pinned with @align(16): the uniform-space alignment of vec2 drifts by
//  browser version — Chrome 157.0.8103.80 and later align it to 8 B, earlier builds to
//  16 B. Pinned, nearFar stays at @224 on both, matching the CPU layout member by member.)
struct CameraUniforms {
  viewMatrix      : mat4x4<f32>,   // @0   (64B)
  projMatrix      : mat4x4<f32>,   // @64  (64B)
  viewProjMatrix  : mat4x4<f32>,   // @128 (64B)
  cameraPosition  : vec4<f32>,     // @192 (16B)
  viewportSize    : vec2<f32>,     // @208 (8B)
  @align(16) nearFar : vec2<f32>, // @224 (8B) x = near, y = far
}

struct DirectionalLight {
  direction        : vec4<f32>,  // world-space, normalised (w = unused)
  color            : vec4<f32>,  // RGB intensity (w = unused)
  ambientIntensity : f32,
  _pad0            : f32,
  _pad1            : f32,
  _pad2            : f32,
}

struct LightingUniforms {
  lights     : array<DirectionalLight, 8>,
  lightCount : u32,
  _pad0      : u32,
  _pad1      : u32,
  _pad2      : u32,
}

@group(0) @binding(0) var<uniform> camera   : CameraUniforms;
@group(0) @binding(1) var<uniform> lighting : LightingUniforms;

// ── W3 天气地表（波 A 湿 / 积雪 + 波 C 积水 / 涟漪 / 溅水；组 0 binding 2，所有变体共有的组 0，
//    恒绑 32 B UBO）────────────────────────────────────────────────────────────────────────
// params @0 : x=wetness（0..1）y=snowCover（0..1）z=precipIntensity（0..1）w=tileIndexX
// anim  @16 : x=timeSec（动画时间，[0,4096) 回绕）y=camRelX z=camRelZ（相机在 16 m tile 内局部坐标，
//             归一化 ECEF）w=tileIndexZ
// 缺省全 0：所有新计算都包在 weatherSurface.params.x > 0 || .y > 0 的分支里 → 旧画面逐位不变。
struct WeatherSurfaceParams {
  params : vec4<f32>,   // @0  x=wetness y=snowCover z=precipIntensity w=tileIndexX
  anim   : vec4<f32>,   // @16 x=timeSec y=camRelX z=camRelZ w=tileIndexZ
}
@group(0) @binding(2) var<uniform> weatherSurface : WeatherSurfaceParams;

// W3：G-Buffer 深度（组 0 binding 3，仅 LightingPass 恒绑；只用于重建相机相对位置 relW，
// 给亚米级涟漪 / 溅水提供精确世界坐标 —— worldPos 纹素在归一化 ECEF 下只有 ±0.38 m 量化）。
@group(0) @binding(3) var gWeatherDepth : texture_depth_2d;

@group(1) @binding(0) var gAlbedo   : texture_2d<f32>;
@group(1) @binding(1) var gNormal   : texture_2d<f32>;
@group(1) @binding(2) var gWorldPos : texture_2d<f32>;
@group(1) @binding(3) var gSampler  : sampler;

// ── Full-screen triangle vertex shader ────────────────────────────────────────

struct VSOut {
  @builtin(position) pos : vec4<f32>,
  @location(0)       uv  : vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
  // Generate a full-screen triangle (covers the entire NDC quad)
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0),
  );
  var out: VSOut;
  out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
  out.uv  = uvs[vid];
  return out;
}

// ── Deferred lighting fragment shader ─────────────────────────────────────────

// 地表像素（fs_globe 在法线 w 通道打 ${GLOBE_SURFACE_MARKER} 标记）的镜面开关：
// fs_main 检出地表标记后置 0，computeDirectionalLight 的 specular 项随之归零
// （地形/影像是漫反射表面，不该有 Blinn-Phong 高光）。模型/实体像素保持 1.0
// 不受影响。模块级 var<private> 逐片段私有——WGSL 里 fs_main 的 let 无法被
// computeDirectionalLight 读到，只能走模块变量传递。
var<private> gGlobeSpecScale : f32 = 1.0;

// W3：天气地表逐片元状态（var<private> 逐调用私有；weatherSurfacePrepare 写入，albedo / PBR / 后段着色读取）。
// 缺省全 0（weatherSurface 全 0）时不调用 prepare，这些保持初值 → 所有新增项精确为 0（零值恒等）。
var<private> gWeatherActive : f32 = 0.0;
var<private> gWeatherUp : f32 = 0.0;
var<private> gWeatherWetMask : f32 = 0.0;   // wet × (0.35 + 0.65·smoothstep(0, 0.6, up))
var<private> gWeatherSnow : f32 = 0.0;      // 实际积雪量（含分布场 / 浮雕）
var<private> gWeatherPuddle : f32 = 0.0;    // 积水连续水深 d ∈ [0,1]（波 H-R1：内部全水、边缘渐变露底；R2 旧语义 = 成片掩膜）
var<private> gWeatherPuddleTilt : vec3<f32> = vec3<f32>(0.0, 0.0, 0.0); // 每片水洼微倾向量（波 H-R1：8 m 层前向差分梯度投到切平面；只改积水反射法线）
var<private> gWeatherRipple : vec3<f32> = vec3<f32>(0.0, 0.0, 0.0); // 涟漪法线扰动（世界空间，已含强度·k）
var<private> gWeatherSplash : f32 = 0.0;    // 溅水亮环强度 0..1
var<private> gWeatherPbr : f32 = 0.0;       // PBR 像素 = 1（PBR_MATERIAL_LOAD 置位）
var<private> gWeatherWet : f32 = 0.0;      // 原始 wetness 0..1（wetGain 等反射强度随湿度递增用）
var<private> gWeatherRippleCrest : f32 = 0.0; // 涟漪波峰信号（0..1，已含强度 / 朝上 / 近场淡出；只雨）
var<private> gWeatherFarFade : f32 = 0.0;  // R2-far 远距衰减系数（prepare 写入；1 = 近景全强，WX_FAR_FLOOR = 远眺残留）

// ── W2-F6 天气地表辅助（湿 / 积雪；缺省 wetness = snowCover = 0 时不改变任何输出）──────────
// 2D 哈希 + 值噪声 + 2 倍频（积雪分布斑块；与云噪声同风格的轻量自写实现）。
fn weatherHash21(p: vec2<f32>) -> f32 {
  var q = fract(p * vec2<f32>(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
}

fn weatherVnoise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let t = f * f * (3.0 - 2.0 * f);
  let a = weatherHash21(i);
  let b = weatherHash21(i + vec2<f32>(1.0, 0.0));
  let c = weatherHash21(i + vec2<f32>(0.0, 1.0));
  let d = weatherHash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

// 2 倍频积雪分布噪声（0..1，均值约 0.5）。p = worldPos.xz（归一化 ECEF）× 2000 ≈ 3.2 km 一格。
fn weatherSnowNoise(p: vec2<f32>) -> f32 {
  return weatherVnoise(p) * 0.65 + weatherVnoise(p * 2.03 + vec2<f32>(17.3, 9.1)) * 0.35;
}

// W2-R2 积雪分布场（0..1）：大尺度起伏（~3.2 km）+ 细尺度沟壑 / 林窗（~1 km，weatherVnoise × 6000）。
fn weatherSnowField(xz: vec2<f32>) -> f32 {
  return weatherSnowNoise(xz * 2000.0) * 0.62 + weatherVnoise(xz * 6000.0 + vec2<f32>(3.1, 7.7)) * 0.38;
}

// 地表朝上权重 = saturate(N·大地法向)；归一化 ECEF 下大地法向 = normalize(worldPos)。
fn weatherUpFactor(normal: vec3<f32>, worldPos: vec3<f32>) -> f32 {
  let upW = normalize(worldPos);
  return clamp(dot(normal, upW), 0.0, 1.0);
}

// 湿反照率系数：mix(1, 0.62, wet × (0.35 + 0.65·smoothstep(0, 0.6, up)))。
fn weatherWetFactor(wetness: f32, up: f32) -> f32 {
  return mix(1.0, 0.62, clamp(wetness, 0.0, 1.0) * (0.35 + 0.65 * smoothstep(0.0, 0.6, up)));
}

// 积雪覆盖量（W2-R2）：增大噪声幅度并抬高「完全覆盖」门槛 —— 缓坡也呈斑块（林窗 / 岩脊露底），
// 陡坡 / 沟壑按 up 露出岩土；snowCover 增益 ×1.35 让雪预设（0.6）仍能整体泛白。
// cover = smoothstep(0.42, 0.98, up + 0.55·(noise − 0.5))；snow = clamp(snowCover·1.35, 0, 1) · cover。
fn weatherSnowAmount(snowCover: f32, up: f32, noise01: f32) -> f32 {
  let cover = smoothstep(0.42, 0.98, up + 0.55 * (noise01 - 0.5));
  return clamp(snowCover * 1.35, 0.0, 1.0) * cover;
}

// ── W3（波 C）：高精度世界 tile 坐标（积水掩膜 / 涟漪 / 溅水共用）────────────────────────────
const WX_EARTH_M : f32 = 6378137.0;
const WX_TILE_M : f32 = 16.0;            // 与 TS WEATHER_TILE_M 一致
// W3-R2 调参（与 TS WEATHER_SURFACE_TUNING 字面值一一对应；改一处必须同步另一处 + weatherSurface.spec.ts）。
const WX_WET_GAIN_LO : f32 = 0.70;       // 湿反射增益 mix(lo, hi, wetness)：越湿反射越强（单调性来源之一）
const WX_WET_GAIN_HI : f32 = 1.15;       // 全湿时反射增益上限（波 H-R2：0.70 → 1.15；W3-R2 旧值 1.45 → 压低暴雨档反射，解决毛毛雨 < 中雨倒挂）
const WX_SHEEN_GAIN : f32 = 0.04;        // 湿膜环境光加色 proxy·wetMask·k（proxy = 灯色归一 × ambientIntensity）
const WX_FILM_F0 : f32 = 0.02;           // 湿膜（非积水）Fresnel F0 / 幂（水膜标准 Schlick）
const WX_FILM_POW : f32 = 5.0;
const WX_FILM_GAIN : f32 = 0.38;         // 湿膜 Fresnel 天光反射增益（env × Fw × wetMask × (1−puddle) × wetGain × k）
const WX_ENV_HORIZON : f32 = 1.3;        // 非 AP 环境色方向因子：反射朝地平线（dot(R,up)=0）→ 1.3（波 H-R2；W3-R2 旧值 1.6）；朝上 ≥0.6 → 1.0
const WX_ENV_ZENITH : f32 = 1.0;
const WX_ENV_AP_LO : f32 = 0.75;         // AP 变体：skyView LUT 值按环境光代理钳幅 [proxy·0.75, proxy·2.2]
const WX_ENV_AP_HI : f32 = 2.2;
// R2-far 远距衰减：farFade = mix(1.0, floor, smoothstep(lo, hi, distM))；只乘 R2 新增反射类项，不动湿反照率 / Blinn / sheen。
const WX_FAR_FADE_LO_M : f32 = 220.0;    // 220 m 内全强（A60 ROI 93–222 m 基本不动；C12/ground 远小于此）
const WX_FAR_FADE_HI_M : f32 = 1000.0;   // 1 km 起只剩 floor（远眺地面 5–36 km 全部落底）
const WX_FAR_FLOOR : f32 = 0.20;         // 远距残余比例（保留 20% 湿反射光泽，避免远眺整片泛亮）
const WX_PUD_WET_LO : f32 = 0.25;        // pudAmt = smoothstep(0.25, 1.0, wet)（波 H-R2 重标定；W3-R2 旧式 0.35, 0.90）
const WX_PUD_WET_HI : f32 = 1.0;
const WX_PUD_SOLID_LO : f32 = 0.42;      // 积水成片阈值下沿（波 H-R2 值 0.42；波 H-R1 值 0.46）：实际阈值带 = [LO + pudFill, HI + pudFill]
const WX_PUD_SOLID_HI : f32 = 0.68;      // 成片阈值上沿（波 H-R2 值 0.68；波 H-R1 值 0.76）→ gWeatherPuddle 为连续水深 d ∈ [0,1]，内部全水、边缘渐变露底
const WX_PUD_FILL : f32 = 0.60;          // 波 H-R2 两段式之一：湿度不足时阈值带上移幅度 pudFill = (1 − pudAmt) × 本值（heavyRain pudAmt 1.0 → 0；rain 0.896 → 0.0624）
const WX_PUD_AMP_SAT : f32 = 0.80;       // 波 H-R2 两段式之二：积水幅度饱和点 pudAmp = smoothstep(0, 本值, pudAmt)（中雨近满幅；毛毛雨 pudAmt 0.259 → 幅度 ≈ 0.25）
// 波 H-R1 水洼形态：大尺度 64 m / 微倾 / 太阳方位（与 TS 表 puddleWgt* / puddleLargeTiles / puddleTilt* / puddleSunAz* 同值）；成片阈值带见上（波 H-R2）。
const WX_PUD_WGT_LARGE : f32 = 0.50;     // 跨 tile 大尺度层权重（格边 = WX_PUD_LARGE_TILES × 16 m = 64 m；R2 旧值无此层）
const WX_PUD_WGT_MID : f32 = 0.35;       // 中尺度 8 m 层权重（每 tile 2 格；R2 旧值 0.70）
const WX_PUD_WGT_SMALL : f32 = 0.15;     // 细碎 2 m 层权重（每 tile 8 格；R2 旧值 0.30）；三权重和 = 1
const WX_PUD_LARGE_TILES : f32 = 4.0;    // 大尺度每格 tile 数（整数 ≥ 1；4 tile = 64 m）
const WX_PUD_TILT : f32 = 0.20;          // 每片水洼微倾强度：积水反射法线 nP = normalize(nW + gWeatherPuddleTilt × 0.20)
const WX_PUD_TILT_STEP_M : f32 = 2.0;    // 微倾前向差分步长（米；8 m 层 x / z 各比一次，投到切平面）
const WX_PUD_SUN_AZ_GAIN : f32 = 0.45;   // 天光方向性：env × (1 + 0.45 × pow(max(az, 0), WX_PUD_SUN_AZ_POW))，az = 反射 / 太阳方位水平余弦
const WX_PUD_SUN_AZ_POW : f32 = 1.5;
const WX_PUD_F0 : f32 = 0.05;            // 积水 Fresnel F0（略高于纯水 0.02：水洼不是理想镜面；波 H-R2 值 0.05，W3-R2 旧值 0.08）
const WX_PUD_POW : f32 = 4.0;            // Schlick 幂 4.0：中低仰角也有可见天光反射（波 H-R2 值 4.0，W3-R2 旧值 3.5）
const WX_PUD_GAIN : f32 = 0.70;          // 积水天光反射增益（env × F × puddle × wetGain × k）；波 H-R2 压低掠射反射给毛毛雨留亮度余量（W3-R2 旧值 1.05）
const WX_PUD_SUN_POW : f32 = 220.0;      // 积水太阳镜面宽瓣指数（R1: 1200 太尖只几个像素）
const WX_PUD_SUN_GAIN : f32 = 4.0;       // 积水太阳镜面增益（R1: 3.0）
const WX_PUD_SUN_CAP : f32 = 0.9;        // 太阳镜面项上限（显示域加色；封顶防白爆 / 过曝亮块）
const WX_RIPPLE_NORMAL : f32 = 0.42;     // 涟漪法线扰动强度（R1: 0.11）
const WX_RIPPLE_CREST_GAIN : f32 = 0.30; // 涟漪波峰加性天光闪点增益（proxy × crest × k）
const WX_RIPPLE_FADE_LO_M : f32 = 40.0;  // 涟漪淡出：40 m 开始、140 m 归零（亚像素环不参与 → 无远处噪点闪烁）
const WX_RIPPLE_FADE_HI_M : f32 = 140.0;
const WX_RIPPLE_RATE_A : f32 = 0.85;     // 大层：2 m 格（cells 8）、0.85 Hz、半径 0.52 m
const WX_RIPPLE_RATE_B : f32 = 1.4;      // 细层：1 m 格（cells 16）、1.4 Hz、半径 0.30 m
const WX_RIPPLE_RADIUS_A : f32 = 0.52;
const WX_RIPPLE_RADIUS_B : f32 = 0.30;
const WX_RIPPLE_FREQ : f32 = 48.0;       // 环纹空间频率 rad/m（波长 ≈ 0.131 m）
const WX_RIPPLE_DECAY : f32 = 5.5;       // 径向衰减 exp(−dist·5.5)
const WX_SPLASH_PERIOD : f32 = 1.0;      // 溅水周期 s（每格每周期掷一次门控）
const WX_SPLASH_LIFE : f32 = 0.34;       // 生命 s（0 → 0.34 s 环扩散淡出；~120 ms 采样可连拍 2–3 帧）
const WX_SPLASH_RADIUS : f32 = 0.30;     // 环半径 0 → 0.30 m（格 1.0 m，中心 [0.36,0.64] → 不越格界）
const WX_SPLASH_WIDTH : f32 = 0.05;      // 高斯环宽 m（3σ 尾 ≈ ±0.15 m 仍在格内）
const WX_SPLASH_GATE : f32 = 0.45;       // gate > 0.45 → 55% 格每周期出环
const WX_SPLASH_FADE_LO_M : f32 = 22.0;  // 22 m 内全强、60 m 渐隐到 0（远处环亚像素 → 柔和淡出防闪）
const WX_SPLASH_FADE_HI_M : f32 = 60.0;
const WX_SPLASH_SKY_GAIN : f32 = 0.34;   // 溅水加色：proxy × kSky + sunCol × kSun
const WX_SPLASH_SUN_GAIN : f32 = 0.12;

// tile 整数格哈希：先 mod 4096 再进 weatherHash21（tile 索引可达 4e5×格数，大整数直接乘会丢 fract 精度）。
fn weatherTileHash(i: vec2<f32>) -> f32 {
  let m = i - floor(i / 4096.0) * 4096.0;
  return weatherHash21(m * vec2<f32>(0.131, 0.173) + vec2<f32>(0.37, 0.71));
}

// tile 局部网格值噪声：l = tile 内局部米坐标（0..16），tile = tile 整数索引，cells = 每 tile 格数（整数）。
// 格索引 = tile·cells + floor(l·cells/16) 跨 tile 连续（相邻 tile 边界取到同一格哈希）。
fn weatherTileVnoise(l: vec2<f32>, tile: vec2<f32>, cells: f32) -> f32 {
  let q = l * (cells / WX_TILE_M);
  let i0 = floor(q);
  let f = fract(q);
  let t = f * f * (3.0 - 2.0 * f);
  let base = tile * cells + i0;
  let a = weatherTileHash(base);
  let b = weatherTileHash(base + vec2<f32>(1.0, 0.0));
  let c = weatherTileHash(base + vec2<f32>(0.0, 1.0));
  let d = weatherTileHash(base + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

// 波 H-R1：跨 tile 大尺度值噪声（格边 = tilesPerCell × 16 m）。cell = floor(tile / tilesPerCell)；
// f = (tile − cell·tilesPerCell + l / 16) / tilesPerCell ∈ [0,1)：全是小量 f32 无损，四角取 weatherTileHash(cell + 0/1)，
// 与 weatherTileVnoise 同款 smoothstep 双线性插值 → 相邻格在 tile 边界连续（weatherTileVnoise 只在 tile 内取格，做不出 32–64 m 大斑块）。
fn weatherPuddleLarge(l: vec2<f32>, tile: vec2<f32>, tilesPerCell: f32) -> f32 {
  let cell = floor(tile / tilesPerCell);
  let f = (tile - cell * tilesPerCell + l / WX_TILE_M) / tilesPerCell;
  let t = f * f * (3.0 - 2.0 * f);
  let a = weatherTileHash(cell);
  let b = weatherTileHash(cell + vec2<f32>(1.0, 0.0));
  let c = weatherTileHash(cell + vec2<f32>(0.0, 1.0));
  let d = weatherTileHash(cell + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

// 积水分布场（波 H-R1）→ 0..1：跨 tile 大尺度 64 m（WX_PUD_LARGE_TILES = 4 tile / 格）× 0.50 + 中尺度 8 m（每 tile 2 格）× 0.35
// + 细碎 2 m（每 tile 8 格）× 0.15（R2 旧值：8 m × 0.70 + 2 m × 0.30 → 碎斑小岛）。
// nMid = 8 m 层在 (l, tile) 的值：调用方同时用它算微倾前向差分，免得重复采样。
fn weatherPuddleField(l: vec2<f32>, tile: vec2<f32>, nMid: f32) -> f32 {
  return weatherPuddleLarge(l, tile, WX_PUD_LARGE_TILES) * WX_PUD_WGT_LARGE + nMid * WX_PUD_WGT_MID
       + weatherTileVnoise(l, tile, 8.0) * WX_PUD_WGT_SMALL;
}

// 雨滴涟漪单层（W3-R2）：世界格（每 tile cells 格）内每格一个随机落点，随 time 周期扩散同心环；
// 返回 vec3(梯度 x, 梯度 y, 有符号环幅 ring)：xy = dir·ring 作法线扰动；z = ring 供波峰加性闪点（只取正峰）。
fn weatherRippleLayer(l: vec2<f32>, tile: vec2<f32>, cells: f32, time: f32, rate: f32, radiusM: f32) -> vec3<f32> {
  let q = l * (cells / WX_TILE_M);
  let cell = floor(q);
  let f = fract(q);
  let base = tile * cells + cell;
  let h1 = weatherTileHash(base);
  let h2 = weatherTileHash(base + vec2<f32>(37.0, 91.0));
  let center = vec2<f32>(0.3) + 0.4 * vec2<f32>(h1, h2);
  let cellM = WX_TILE_M / cells;
  let d = (f - center) * cellM;
  let dist = length(d);
  let period = 1.0 / rate;
  let ph = fract(time / period + h1 * 7.31);
  let ringR = ph * radiusM;
  let ring = sin((dist - ringR) * WX_RIPPLE_FREQ) * exp(-dist * WX_RIPPLE_DECAY) * (1.0 - ph) * smoothstep(0.0, 0.04, dist);
  let dir = d / max(dist, 1e-5);
  return vec3<f32>(dir * ring, ring);
}

// 溅水单格（W3-R2）：1.0 m 格（每 tile cells 16 格），每格按 time 周期（WX_SPLASH_PERIOD = 1.0 s）随机触发
// （gate > WX_SPLASH_GATE → 55% 格每周期出一次），生命 WX_SPLASH_LIFE = 0.34 s，亮环半径 0 → 0.30 m 线性扩散并淡出，
// 环宽 WX_SPLASH_WIDTH = 0.05 m。中心 ∈ [0.36, 0.64] m（格内）→ 环（含高斯尾）不越 1 m 格界，不出现方形裁切。
// 返回亮度系数 0..1。
fn weatherSplashAt(l: vec2<f32>, tile: vec2<f32>, time: f32) -> f32 {
  let cells = 16.0;
  let q = l * (cells / WX_TILE_M);
  let cell = floor(q);
  let f = fract(q);
  let base = tile * cells + cell;
  let h = weatherTileHash(base);
  let h2 = weatherTileHash(base + vec2<f32>(53.0, 17.0));
  let h3 = weatherTileHash(base + vec2<f32>(7.0, 113.0));
  let cyc = floor(time / WX_SPLASH_PERIOD + h);
  let ph = fract(time / WX_SPLASH_PERIOD + h);
  let life = WX_SPLASH_LIFE / WX_SPLASH_PERIOD;
  let gate = weatherTileHash(base * 0.37 + vec2<f32>(cyc * 1.7 + 11.0, cyc * 2.3 + 5.0));
  // 注意：WGSL 保留字不能作标识符（active 是保留字，这里用 splashOn）。
  let splashOn = select(0.0, 1.0, ph < life && gate > WX_SPLASH_GATE);
  let age = ph / life;
  let center = vec2<f32>(0.36) + 0.28 * vec2<f32>(h2, h3);
  let dist = length((f - center) * (WX_TILE_M / cells));
  let R = age * WX_SPLASH_RADIUS;
  let u = (dist - R) / WX_SPLASH_WIDTH;
  let ring = exp(-u * u) * (1.0 - age);
  return ring * splashOn;
}

// 计算本片元全部天气地表分量（湿掩膜 / 积雪 / 积水 / 涟漪法线 / 溅水）。只在 weatherSurface 非零时调用；
// 缺省全 0 不调用 → 模块变量保持 0 → 后续所有新增项恒等 0。
fn weatherSurfacePrepare(rawNormal: vec3<f32>, rawWorldPos: vec3<f32>, px: vec2<f32>) {
  gWeatherActive = 0.0;
  if (dot(rawNormal, rawNormal) < 0.5) { return; }   // unlit 早退像素不参与
  let w = weatherSurface.params;
  let wet = clamp(w.x, 0.0, 1.0);
  let snowCov = clamp(w.y, 0.0, 1.0);
  let precip = clamp(w.z, 0.0, 1.0);
  let nrm = normalize(rawNormal);
  let up = weatherUpFactor(nrm, rawWorldPos);
  let wetMask = wet * (0.35 + 0.65 * smoothstep(0.0, 0.6, up));
  // 预算：snowCover = 0（纯雨景）时不进分支、不算雪分布场（5 次哈希），结果与代入 0 逐位相同（snowCover·1.35 = 0）。
  var snowAmt = 0.0;
  if (snowCov > 0.0) {
    snowAmt = weatherSnowAmount(snowCov, up, weatherSnowField(rawWorldPos.xz));
  }
  gWeatherUp = up;
  gWeatherWetMask = wetMask;
  gWeatherWet = wet;
  gWeatherSnow = snowAmt;
  gWeatherPuddle = 0.0;
  gWeatherPuddleTilt = vec3<f32>(0.0, 0.0, 0.0);
  gWeatherRipple = vec3<f32>(0.0, 0.0, 0.0);
  gWeatherRippleCrest = 0.0;
  gWeatherSplash = 0.0;
  // 相机相对位置 relW（深度 + 投影重建，同 CSSM 接收端公式；小量 f32 无损）→ 配合 CPU 给的 16 m tile
  // 锚点得到世界锚定的 tile 局部米坐标（跨 tile 连续；相机平移不带动花纹）。
  let depthW = textureLoad(gWeatherDepth, vec2<i32>(px), 0);
  let ndcW = vec2<f32>(px.x * 2.0 / camera.viewportSize.x - 1.0, 1.0 - px.y * 2.0 / camera.viewportSize.y);
  let dirCamW = vec3<f32>(ndcW.x / camera.projMatrix[0][0], ndcW.y / camera.projMatrix[1][1], -1.0);
  let distCamW = camera.projMatrix[3][2] / (depthW + camera.projMatrix[2][2]);
  let rotCamW = transpose(mat3x3<f32>(camera.viewMatrix[0].xyz, camera.viewMatrix[1].xyz, camera.viewMatrix[2].xyz));
  let relW = rotCamW * (dirCamW * distCamW);
  let distM = length(relW) * WX_EARTH_M;
  // R2-far：远距衰减系数 = mix(1.0, WX_FAR_FLOOR, smoothstep(220, 1000, distM))；只乘 radiance 里的 R2 新增反射项
  //（湿膜 Fresnel / 积水 env / 积水太阳 / 波峰闪点）。湿反照率、Blinn 光泽、sheen 不乘（这三项 R1 已有，远眺基线不变）。
  gWeatherFarFade = mix(1.0, WX_FAR_FLOOR, smoothstep(WX_FAR_FADE_LO_M, WX_FAR_FADE_HI_M, distM));
  let localRaw = (weatherSurface.anim.yz + relW.xz) * WX_EARTH_M;
  let carry = floor(localRaw / WX_TILE_M);
  let l = localRaw - carry * WX_TILE_M;
  let tile = vec2<f32>(weatherSurface.params.w, weatherSurface.anim.w) + carry;
  let liquid = 1.0 - snowAmt;
  gWeatherActive = 1.0;
  // (a) 积水（W3-R2 → 波 H-R1 → 波 H-R2）：pudAmt = smoothstep(0.25, 1.0, wetness)（纯函数 weatherPuddleAmount 同式）；朝上（smoothstep(0.55,0.90,up)）+
  //     积雪处不积水；20 km 外跳过（预算 / 精度）。连续水深 d = clamp(pudAmp × smoothstep(SOLID_LO + pudFill, SOLID_HI + pudFill, n) × 朝上 × liquid)。
  //     波 H-R2 两段式（大白话：地没湿透时只有地势高处先积水，湿透了才大面积成片）：
  //       pudFill = (1 − pudAmt) × WX_PUD_FILL —— 湿度不足时成片阈值带整体上移：rain（pudAmt 0.896）上移 0.0624（成片明显少于暴雨）、
  //       heavyRain（1.0）上移 0（阈值带最低、成片最多）、drizzle（0.259）上移 0.444 → 阈值带 [0.864, 1.124]，n 很少够到 → 只剩零散小洼；
  //       pudAmp = smoothstep(0, WX_PUD_AMP_SAT, pudAmt) —— 积水反射幅度随 pudAmt 在 0 → 0.80 间平滑饱和（中雨已近满幅、毛毛雨幅度 ≈ 0.25）。
  //     H-R1：分布场 = 跨 tile 64 m 大尺度 × 0.50 + 8 m × 0.35 + 2 m × 0.15；每片水洼微倾 = 8 m 层前向差分梯度（步长 2 m）投到切平面
  //     （gWeatherPuddleTilt，缺省 0；只在 pudAmt > 0 且 < 20 km 的分支里写 → 干燥 / 湿膜像素逐位不变）。
  let pudAmt = smoothstep(WX_PUD_WET_LO, WX_PUD_WET_HI, wet);
  let pudFill = (1.0 - pudAmt) * WX_PUD_FILL;
  let pudAmp = smoothstep(0.0, WX_PUD_AMP_SAT, pudAmt);
  if (pudAmt > 0.0 && distM < 20000.0) {
    let nMid = weatherTileVnoise(l, tile, 2.0);
    let n = weatherPuddleField(l, tile, nMid);
    gWeatherPuddle = clamp(pudAmp * smoothstep(WX_PUD_SOLID_LO + pudFill, WX_PUD_SOLID_HI + pudFill, n) * smoothstep(0.55, 0.90, up) * liquid, 0.0, 1.0);
    // 微倾只在真有积水的像素上算（水深 = 0 的像素辐射段不读 tilt，省 2 次采样）。
    if (gWeatherPuddle > 0.0) {
      let gx = weatherTileVnoise(l + vec2<f32>(WX_PUD_TILT_STEP_M, 0.0), tile, 2.0) - nMid;
      let gz = weatherTileVnoise(l + vec2<f32>(0.0, WX_PUD_TILT_STEP_M), tile, 2.0) - nMid;
      let gTilt = vec3<f32>(gx, 0.0, gz);
      let upTilt = normalize(rawWorldPos);
      gWeatherPuddleTilt = gTilt - upTilt * dot(gTilt, upTilt);
    }
  }
  // 「只在下雨」门控（W3-R2）：积雪覆盖 ≥ 0.25 即归零 → snow / blizzard 的涟漪与溅水严格为 0（R1 只有 prep 强度因子）。
  let rainOnly = 1.0 - smoothstep(0.06, 0.25, snowCov);
  // (b) 雨滴涟漪（W3-R2）：强度 = clamp(precip·1.2, 0, 1)·wetness·(1−snow 分布)·rainOnly；两层（2 m 格 0.85 Hz 半径 0.52 m /
  //     1 m 格 1.4 Hz 半径 0.30 m）；<140 m 才参与（40→140 m 线性淡出：亚像素环纹不参与 → 远处不闪）。
  //     输出：gWeatherRipple 法线扰动（× WX_RIPPLE_NORMAL = 0.42）只改法线不改能量；gWeatherRippleCrest 取正环峰作加性天光闪点。
  let rippleAmt = clamp(precip * 1.2, 0.0, 1.0) * wet * liquid * rainOnly;
  if (rippleAmt > 0.0 && distM < WX_RIPPLE_FADE_HI_M) {
    let rA = weatherRippleLayer(l, tile, 8.0, weatherSurface.anim.x, WX_RIPPLE_RATE_A, WX_RIPPLE_RADIUS_A);
    let rB = weatherRippleLayer(l, tile, 16.0, weatherSurface.anim.x, WX_RIPPLE_RATE_B, WX_RIPPLE_RADIUS_B);
    let r2 = rA * 0.62 + rB * 0.38;
    let n3 = vec3<f32>(r2.x, 0.0, r2.y);
    let tang = n3 - nrm * dot(n3, nrm);
    let rfade = rippleAmt * smoothstep(0.15, 0.60, up) * (1.0 - smoothstep(WX_RIPPLE_FADE_LO_M, WX_RIPPLE_FADE_HI_M, distM));
    gWeatherRipple = tang * (rfade * WX_RIPPLE_NORMAL);
    gWeatherRippleCrest = clamp(max(r2.z, 0.0) * rfade, 0.0, 1.0);
  }
  // (c) 溅水（W3-R2）：只在下雨（rainOnly = 0 → rainGate = 0）；<60 m（22→60 m 渐隐）、朝上表面；亮环自发光见 weatherSurfaceRadiance。
  let rainGate = clamp(precip * 1.2, 0.0, 1.0) * wet * rainOnly * liquid;
  if (rainGate > 0.02 && distM < WX_SPLASH_FADE_HI_M) {
    let sp = weatherSplashAt(l, tile, weatherSurface.anim.x);
    let distFade = 1.0 - smoothstep(WX_SPLASH_FADE_LO_M, WX_SPLASH_FADE_HI_M, distM);
    gWeatherSplash = clamp(sp * rainGate * distFade * smoothstep(0.35, 0.80, up), 0.0, 1.0);
  }
}

// 受天气影响的反照率：缺省（wet = snow = 0）或 unlit 像素原样返回 base；
// 湿：乘 weatherWetFactor；雪（W2-R2）：向雪色 × 底层影像亮度浮雕混合；积水（W3）：向水的吸收色混合。
// 各分量已由 weatherSurfacePrepare 写入模块变量（同一片元内先 prepare 后本函数；PBR 二次调用复用同一组值）。
fn weatherLitAlbedo(base: vec3<f32>, rawNormal: vec3<f32>, rawWorldPos: vec3<f32>) -> vec3<f32> {
  let w = weatherSurface.params;
  if (w.x <= 0.0 && w.y <= 0.0) { return base; }
  if (dot(rawNormal, rawNormal) < 0.5) { return base; }   // unlit 早退像素不参与
  var a = base * weatherWetFactor(w.x, gWeatherUp);
  let baseLum = dot(base, vec3<f32>(0.2126, 0.7152, 0.0722));
  let relief = clamp(baseLum / 0.30, 0.55, 1.12);
  a = mix(a, vec3<f32>(0.82, 0.85, 0.90) * relief, gWeatherSnow);
  // W3 积水：反照率趋近水的吸收色（puddle·0.85；gWeatherPuddle 已含积雪 / 朝上 / 量阈值门控）。
  a = mix(a, vec3<f32>(0.04, 0.05, 0.06), gWeatherPuddle * 0.85);
  return a;
}

fn computeDirectionalLight(
  light    : DirectionalLight,
  normal   : vec3<f32>,
  viewDir  : vec3<f32>,
  albedo   : vec3<f32>,
) -> vec3<f32> {
  let L = normalize(-light.direction.xyz);
  let H = normalize(L + viewDir);

  // Lambertian diffuse
  let NdotL = max(dot(normal, L), 0.0);
  let diffuse = albedo * NdotL;

  // Blinn-Phong specular (simple)
  let NdotH = max(dot(normal, H), 0.0);
  let specular = pow(NdotH, 32.0) * 0.3 * gGlobeSpecScale;

  let ambient = albedo * light.ambientIntensity;

  return (diffuse + specular) * light.color.rgb + ambient;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
  let texCoord = in.uv;

  var albedo4   = textureSample(gAlbedo,   gSampler, texCoord);
  let normal4   = textureSample(gNormal,   gSampler, texCoord);
  let worldPos4 = textureSample(gWorldPos, gSampler, texCoord);

  // Skip background pixels (alpha == 0 in G-Buffer)
  if (worldPos4.w < 0.5) {
    discard;
  }

  // W3：天气地表态准备（湿掩膜 / 积雪 / 积水 / 涟漪法线 / 溅水）。缺省全 0 时不进 → gWeatherActive 保持 0，
  // 所有模块变量为 0，后续新增项精确为 0（逐位零回归）。
  if (weatherSurface.params.x > 0.0 || weatherSurface.params.y > 0.0) {
    weatherSurfacePrepare(normal4.xyz, worldPos4.xyz, in.pos.xy);
  }
  // W2-F6：天气地表（湿 / 积雪 / 积水）在采样后修正反照率（就地写回 var albedo4，下行 pinned 声明不变）；
  // 缺省 weatherSurface 全 0 时 weatherLitAlbedo 原样返回 albedo4.rgb → 与旧版逐位相同。
  // albedoRaw3 = 未修正的原始 albedo 采样（PBR 像素在 ② 处解码线性基色时用原始值）。
  let albedoRaw3 = albedo4.rgb;
  albedo4 = vec4<f32>(weatherLitAlbedo(albedoRaw3, normal4.xyz, worldPos4.xyz), albedo4.a);

  let albedo   = albedo4.rgb;

  // Unlit passthrough (T3.1): the unlit G-Buffer fragment entry writes a
  // zero-length normal as a marker.  Bypass lighting, haze, tone mapping and
  // gamma entirely so effect geometry keeps its raw emissive colour.
  if (dot(normal4.xyz, normal4.xyz) < 0.5) {
    return vec4<f32>(albedo, 1.0);
  }

  let normal   = normalize(normal4.xyz);
  let worldPos = worldPos4.xyz;
  let viewDir  = normalize(camera.cameraPosition.xyz - worldPos);

  // ── 地表像素（fs_globe 在法线 w 通道打的 ${GLOBE_SURFACE_MARKER} 地表标记）─────
  // 影像/地形纹理是 sRGB 显示色数据（rgba8unorm 原样存储，全程未做 sRGB→linear
  // 解码），管线全程按显示色搬运：地表照常走光照循环 / CSSM 阴影 / 云影 / AP 雾 /
  // limb haze（与模型同口径），只有三处地表特例：镜面项置零（地形是漫反射）+
  // 循环后总系数下限（夜面 ≥ 反照率×0.3，见循环后的 max 块）+ LDR 尾段跳过
  // 色调映射/gamma（显示色数据不再二次提亮——这是开光照后画面 2 倍变亮的根因）。
  // 正对光平地 = 0.8×1.2×lightColor + 0.08 ≈ 1.04×反照率（±10% 曝光校准）。
  // 0.25 = 地表标记 0.5 的下半带；unlit/背景像素已提前返回/丢弃，此处双保险。
  let isGlobe = normal4.w > 0.25 && normal4.w < ${GLOBE_MARKER_THRESHOLD};
  if (isGlobe) {
    gGlobeSpecScale = 0.0;
  }

  var color = vec3<f32>(0.0);

  for (var i: u32 = 0u; i < lighting.lightCount; i++) {
    color += computeDirectionalLight(lighting.lights[i], normal, viewDir, albedo);
  }

  // ── 夜面/阴影兜底下限（仅地表像素）──────────────────────────────────────
  // 地表像素总着色系数的每通道下限 ≥ 反照率×0.3（夜面 0.08×lightColor、CSSM
  // 阴影内 shadowFactor 乘整个 light 项含 ambient，都会被这里抬回 0.3）。放在
  // 循环后而不是 per-light ambient 行取 max：0.08<0.3 恒等于 0.3，向光面会被
  // 抬到 0.96+0.3=1.26，破坏 ±10% 曝光校准（正对光平地 0.8×1.2+0.08=1.04）。
  // ── W3 天气地表辐射（湿膜镜面 / 积水反射 / 雨滴涟漪 / 溅水）：gWeatherActive = 0（缺省全 0）时整段不进 ──
  // 旧 W2 的湿高光 + 环境反射已并入 weatherSurfaceRadiance（同一分支门控 → 零回归语义不变）。
  if (gWeatherActive > 0.5) {
    color += weatherSurfaceRadiance(normal, viewDir, worldPos);
  }

  if (isGlobe) {
    color = max(color, albedo * vec3<f32>(${GLOBE_AMBIENT_FLOOR}));
  }

  // Atmospheric haze: slight blue tint near limb
  let earthCenter = vec3<f32>(0.0, 0.0, 0.0);
  let toSurface   = normalize(worldPos - earthCenter);
  let limbFactor  = 1.0 - abs(dot(toSurface, viewDir));
  let haze = vec3<f32>(0.1, 0.2, 0.4) * pow(limbFactor, 3.0) * 0.8;

  color = color + haze;
`;

// ── W3 天气地表辐射模块（注入到 fs_main 之前；非 AP 变体用环境光近似，AP 变体改调 atmAerialColor）────
// 必须放在 AP receiver 模块之后（AP 变体：AP 模块先插在 FRAGMENT_ANCHOR 前，本模块再插在它之后），
// 这样 AP 变体里的 weatherEnvColor 才能调用前面已声明的 atmAerialColor / aerialParams。
const W3_PRE = /* wgsl */`
// W3-R2 天空环境辐射代理（显示域尺度）：灯色方向归一（去掉强度）× ambientIntensity（环境光系数）。
// computeDirectionalLight 的 ambient = albedo × light.ambientIntensity → ambientIntensity 即「天光漫射强度」代理；
// 灯被压到 0（sunScale = 0 的夜/暴雪档）时退回页面基准灯色方向 [1, 0.97, 0.92]，仅靠 ambientIntensity 仍得到 proxy。
fn weatherSkyProxy() -> vec3<f32> {
  let c = lighting.lights[0].color.rgb;
  let m = max(max(c.r, c.g), c.b);
  let tint = select(vec3<f32>(1.0, 0.97, 0.92), c / max(m, 1e-4), m > 1e-3);
  return tint * lighting.lights[0].ambientIntensity;
}
`;
const W3_SHADE_COMMON = /* wgsl */`
// W3-R2 天气地表辐射：湿膜光泽（非 PBR Blinn）/ 湿膜 Fresnel 天光反射 / 积水 Fresnel 反射 + 宽瓣太阳镜面 /
// 涟漪波峰闪点 / 溅水亮环。只在 gWeatherActive > 0.5 时调用；各分量在 prepare 里已按 wetness / snowCover / precip
// 门控为 0 → 0 强度项精确为 0（不给干燥像素加任何东西）。
fn weatherSurfaceRadiance(normal: vec3<f32>, viewDir: vec3<f32>, worldPos: vec3<f32>) -> vec3<f32> {
  var outC = vec3<f32>(0.0);
  let liquid = 1.0 - gWeatherSnow;
  let nW = normalize(normal + gWeatherRipple);
  let skyProxy = weatherSkyProxy();
  let pbrAtten = mix(1.0, 0.35, gWeatherPbr);      // PBR 像素已由 GGX / IBL 承担大部分 → 附加项 ×0.35（保留）
  let wetGain = mix(WX_WET_GAIN_LO, WX_WET_GAIN_HI, gWeatherWet);   // 反射增益随湿度继续上升（0.70 → 1.15）
  // (1) 非 PBR（globe 地表 / legacy 图元）：湿膜 Blinn 光泽 —— 指数 mix(32, 180, wetMask)、强度 mix(0.3, 1.4, wetMask)；
  //     旧循环已有 pow(N·H, 32)·0.3·gGlobeSpecScale（地表刻意置 0），这里只补「湿后 − 旧有」增量（地表全额）。
  if (gWeatherPbr < 0.5) {
    let eWet = mix(32.0, 180.0, gWeatherWetMask);
    let kWet = mix(0.3, 1.4, gWeatherWetMask);
    var spec = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < lighting.lightCount; i++) {
      let L = normalize(-lighting.lights[i].direction.xyz);
      let H = normalize(L + viewDir);
      let ndl = max(dot(normal, L), 0.0);
      let ndhW = max(dot(nW, H), 0.0);
      let ndh0 = max(dot(normal, H), 0.0);
      let gain = pow(ndhW, eWet) * kWet - gGlobeSpecScale * pow(ndh0, 32.0) * 0.3;
      spec += max(gain, 0.0) * lighting.lights[i].color.rgb * ndl;
    }
    outC += spec * liquid;
  }
  // (2) 湿膜（非积水）天光：sheen（proxy · wetMask · 0.04）+ Fresnel 天空反射
  //     env(reflect(−V, nW)) × Fw × wetMask × (1 − puddle) × wetGain × 0.38（Fw = 0.02 + 0.98·(1 − N·V)^5）。
  //     R1 只有极弱的 skyAmb·wetMask·0.20（skyAmb = 灯色×强度×环境光 ≈ 0.065 暴雨）→ 暴雨下湿膜几乎不增亮。
  let wetFilm = gWeatherWetMask * (1.0 - gWeatherPuddle) * liquid;
  if (wetFilm > 0.0) {
    let upW = normalize(worldPos);
    let ndvF = clamp(dot(nW, viewDir), 0.0, 1.0);
    let Fw = WX_FILM_F0 + (1.0 - WX_FILM_F0) * pow(1.0 - ndvF, WX_FILM_POW);
    let envW = weatherEnvColor(reflect(-viewDir, nW), upW);
    outC += skyProxy * (gWeatherWetMask * WX_SHEEN_GAIN * liquid * pbrAtten);
    outC += envW * (Fw * wetFilm * wetGain * WX_FILM_GAIN * gWeatherFarFade * pbrAtten);
  }
  // (3) 积水：Fresnel 天光反射 env(reflect(−V, nP)) × F × puddle × wetGain × 0.70（F = 0.05 + 0.95·(1 − N·V)^4.0；波 H-R2 值，W3-R2 旧 1.05 / 0.08 + 0.92·^3.5）；
  //     太阳镜面宽瓣 pow(N·H, 220) × lightColor × N·L × puddle × 4，逐通道封顶 0.9（不白爆）。
  //     波 H-R1：反射法线带每片水洼的微倾 nP = normalize(nW + tilt × 0.20)（Fresnel 的 ndv 与反射方向都用 nP；太阳镜面项仍用 nW）；
  //     天光方向性 sunAz = 1 + 0.45 · pow(max(az, 0), 1.5)，az = 反射方向 / 太阳方位各自去 up 分量后的余弦（零向量 → 0）。
  if (gWeatherPuddle > 0.0) {
    let upW = normalize(worldPos);
    let nP = normalize(nW + gWeatherPuddleTilt * WX_PUD_TILT);
    let ndv = clamp(dot(nP, viewDir), 0.0, 1.0);
    let F = WX_PUD_F0 + (1.0 - WX_PUD_F0) * pow(1.0 - ndv, WX_PUD_POW);
    let R = reflect(-viewDir, nP);
    let env = weatherEnvColor(R, upW);
    // 天光方向性（朝太阳方位一侧更亮）：Rh / Sh = 反射方向 / 指向太阳方向减去 up 分量；长度 < 1e-6（太阳在头顶等）→ az 取 0。
    let toSun = -lighting.lights[0].direction.xyz;
    let Rh = R - upW * dot(R, upW);
    let Sh = toSun - upW * dot(toSun, upW);
    let rhLen = length(Rh);
    let shLen = length(Sh);
    var az = 0.0;
    if (rhLen > 1e-6 && shLen > 1e-6) {
      az = max(dot(Rh / rhLen, Sh / shLen), 0.0);
    }
    let sunAz = 1.0 + WX_PUD_SUN_AZ_GAIN * pow(az, WX_PUD_SUN_AZ_POW);
    outC += env * (F * gWeatherPuddle * wetGain * WX_PUD_GAIN * gWeatherFarFade * pbrAtten * sunAz);
    var sun = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < lighting.lightCount; i++) {
      let L = normalize(-lighting.lights[i].direction.xyz);
      let H = normalize(L + viewDir);
      let ndl = max(dot(normal, L), 0.0);
      let ndh = max(dot(nW, H), 0.0);
      sun += pow(ndh, WX_PUD_SUN_POW) * lighting.lights[i].color.rgb * ndl;
    }
    outC += min(sun * (gWeatherPuddle * WX_PUD_SUN_GAIN * gWeatherFarFade * pbrAtten), vec3<f32>(WX_PUD_SUN_CAP));
  }
  // (4) 涟漪波峰加性闪点：proxy × crest × 0.30（prepare 已按 只雨 / 朝上 / <140 m 近场淡出门控；crest 缺省 0）。
  if (gWeatherRippleCrest > 0.0) {
    outC += skyProxy * (gWeatherRippleCrest * WX_RIPPLE_CREST_GAIN * gWeatherFarFade * pbrAtten);
  }
  // (5) 溅水亮环（自发光加色）：(proxy × 0.34 + 灯色×强度 × 0.12) × splash（prepare 已按 只雨 / <60 m / 朝上 门控）。
  if (gWeatherSplash > 0.0) {
    outC += (skyProxy * WX_SPLASH_SKY_GAIN + lighting.lights[0].color.rgb * WX_SPLASH_SUN_GAIN) * gWeatherSplash;
  }
  return outC;
}
`;
const W3_ENV_FALLBACK = /* wgsl */`
fn weatherEnvColor(dir: vec3<f32>, upW: vec3<f32>) -> vec3<f32> {
  // 非 AP 变体（示例 144 实走这条）：proxy × mix(1.3, 1.0, smoothstep(0, 0.6, dot(dir, upW))) ——
  // 反射方向越贴地平线（掠射）越亮（阴雨天光多集中在地平带），朝上 ≥0.6 归 1.0。
  let upness = clamp(dot(dir, upW), 0.0, 1.0);
  return weatherSkyProxy() * mix(WX_ENV_HORIZON, WX_ENV_ZENITH, smoothstep(0.0, 0.6, upness));
}
`;
const W3_ENV_AP = /* wgsl */`
fn weatherEnvColor(dir: vec3<f32>, upW: vec3<f32>) -> vec3<f32> {
  // AP 变体：沿反射方向查 skyView LUT（atmAerialColor）；暴雨 / 雷暴天 LUT 会被压得很暗、晴天又可能很亮 →
  // 用环境光代理 proxy 钳幅 [proxy·0.75, proxy·2.2]（下限保暗天光积水仍可读、上限防过曝白爆）。
  let lut = atmAerialColor(dir, upW, normalize(aerialParams.sunDir));
  let proxy = weatherSkyProxy();
  let lo = max(proxy * WX_ENV_AP_LO, vec3<f32>(0.02));
  let hi = max(proxy * WX_ENV_AP_HI, lo + vec3<f32>(0.04));
  return clamp(lut, lo, hi);
}
`;
const W3_FRAGMENT_ANCHOR = `@fragment
fn fs_main(in: VSOut)`;

/** 注入 W3 辐射模块（env 色 + weatherSurfaceRadiance）。`hasSky` = 该变体已含 AP 模块（atmAerialColor 可用）。 */
function injectWeatherShade(core: string, hasSky: boolean): string {
  if (!core.includes(W3_FRAGMENT_ANCHOR) || core.includes('fn weatherSurfaceRadiance(')) {
    throw new Error('LightingShader.injectWeatherShade: FRAGMENT anchor missing or already injected');
  }
  const module = W3_PRE + (hasSky ? W3_ENV_AP : W3_ENV_FALLBACK) + W3_SHADE_COMMON;
  return core.replace(W3_FRAGMENT_ANCHOR, () => module + W3_FRAGMENT_ANCHOR);
}

/** 非 AP 变体的光照核心（CORE_SRC + W3 辐射模块，fallback env）。 */
const SHADER_CORE = injectWeatherShade(CORE_SRC, false);

// ── LDR 尾段：内嵌 Reinhard + gamma（地表像素带 !isGlobe 守卫跳过）─────────
const TAIL_LDR = /* wgsl */`
  // Tone mapping (Reinhard) — 地表像素跳过（显示色数据直通，见 fs_main isGlobe 注释）
  if (!isGlobe) {
    color = color / (color + vec3<f32>(1.0));
  }

  // Gamma correction — 地表像素跳过
  if (!isGlobe) {
    color = pow(color, vec3<f32>(1.0 / 2.2));
  }

  return vec4<f32>(color, 1.0);
}
`;

// ── HDR 尾段：线性直通（后处理 ToneMappingPass 负责映射 + gamma）────────────
const TAIL_HDR = /* wgsl */`
  // P2 HDR passthrough: tone mapping + gamma move to ToneMappingPass
  return vec4<f32>(color, 1.0);
}
`;

export const LIGHTING_SHADER = SHADER_CORE + TAIL_LDR;

export const LIGHTING_SHADER_HDR = SHADER_CORE + TAIL_HDR;

// ── W1 线性 HDR 尾段（材质与色彩改造 · 统一线性 HDR 色彩管线）──────────────────
//
// HDR 模式（postProcess.enabled 且 toneMapping !== 'none'）下场景颜色 RT 为线性值：
// legacy lit / 地表 / unlit 像素在核心里按**显示域**搬运，输出前做一次 gamma 2.2 解码
// （与 LDR 尾段 `pow(c, 1/2.2)` 编码互逆），显示编码只在 ToneMappingPass 发生一次——修地表
// 二次 gamma。仅经 selectLightingShader 的 `linear` 开关惰性选用：LDR 变体与
// `toneMapping:'none'` 的 HDR 直通变体逐字节不变。

/** 线性 HDR 尾段（无 PBR）：显示域 → 线性。 */
const TAIL_LINEAR = /* wgsl */`
  // W1 线性 HDR：显示域 → 线性（gamma 2.2 解码）；色调映射 + gamma 编码只在 ToneMappingPass 做一次
  color = pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.2));

  return vec4<f32>(color, 1.0);
}
`;

/** 线性 HDR 尾段（含 PBR 像素）：PBR 像素（shadingModel 1）已在线性域，跳过解码。 */
const TAIL_LINEAR_PBR = /* wgsl */`
  // W1 线性 HDR：显示域 → 线性（gamma 2.2 解码）；PBR 像素（shadingModel 1）已在线性域，原样输出。
  // 色调映射 + gamma 编码只在 ToneMappingPass 做一次。
  if (gShadingModel < 0.5) {
    color = pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.2));
  }

  return vec4<f32>(color, 1.0);
}
`;

/**
 * HDR 直通（`toneMapping:'none'` 调试直通）+ PBR 尾段：该模式下写入方应输出**显示域**值，
 * legacy / 地表 / unlit 像素本来就是显示域（原样直通），而 PBR 像素在线性域 → 这里对
 * PBR 像素做一次 gamma 2.2 编码到显示域（**不做**色调映射——'none' 的语义），避免偏暗。
 */
const TAIL_PASSTHROUGH_PBR = /* wgsl */`
  // toneMapping:'none' 调试直通 + PBR：PBR 像素（shadingModel 1）在线性域 → 输出前 gamma 2.2
  // 编码到显示域（不做色调映射）；legacy / 地表 / unlit 像素已是显示域，原样直通。
  if (gShadingModel >= PBR_SHADING_MODEL_ID) {
    color = pow(max(color, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  }

  return vec4<f32>(color, 1.0);
}
`;

/** unlit 早退锚点（SHADER_CORE 唯一）：unlit 像素原样输出反照率。 */
const UNLIT_RETURN_ANCHOR = `  if (dot(normal4.xyz, normal4.xyz) < 0.5) {
    return vec4<f32>(albedo, 1.0);
  }`;

/** unlit 早退（线性输出）：显示域反照率 → 线性。 */
const UNLIT_RETURN_LINEAR = `  if (dot(normal4.xyz, normal4.xyz) < 0.5) {
    return vec4<f32>(pow(max(albedo, vec3<f32>(0.0)), vec3<f32>(2.2)), 1.0);
  }`;

/** `s` 里 `needle` 的出现次数（锚点「恰好命中一次」判定）。 */
function countOccurrences(s: string, needle: string): number {
  return s.split(needle).length - 1;
}

/**
 * 把「显示域 → 线性」输出注入光照核心（材质与色彩改造 W1）：unlit 早退改为 `pow(…, 2.2)`
 * （尾段由 selectLightingShader 换成 TAIL_LINEAR / TAIL_LINEAR_PBR）。锚点必须恰好命中一次且
 * 未重复注入，否则抛错（禁止静默产出错误 shader）。只在 `hdr && linear` 时被选用——
 * LDR 变体与 HDR 直通变体文本逐字节不变。
 */
export function injectLinearOutputCore(core: string): string {
  if (countOccurrences(core, UNLIT_RETURN_ANCHOR) !== 1) {
    throw new Error('LightingShader.injectLinearOutputCore: anchors drifted or already injected — update UNLIT_RETURN_ANCHOR');
  }
  return core.replace(UNLIT_RETURN_ANCHOR, () => UNLIT_RETURN_LINEAR);
}

// ── A1 CSSM 级联阴影变体 ─────────────────────────────────────────────────────
//
// 以锚点替换把 SHADOW_RECEIVER_MODULE 注入 SHADER_CORE，形成 4 变体中的
// 带阴影 2 个（LDR / HDR 尾段复用）。无阴影的 LIGHTING_SHADER / _HDR 逐字节
// 不变 —— LightingPass 走原管线变体即零回归。

/** 光照循环锚点：唯一匹配 fs_main 中的 directional 光累加循环。 */
const LOOP_ANCHOR = `  for (var i: u32 = 0u; i < lighting.lightCount; i++) {
    color += computeDirectionalLight(lighting.lights[i], normal, viewDir, albedo);
  }`;

/**
 * 带阴影的循环：仅第 0 盏光（太阳）乘 CSSM 阴影因子。
 *
 * wave3-shadow S3：接收点改为「深度 + 像素中心射线 + 相机相对链」重建的 relEye
 * （gDepthShadow 在 SHADOW_RECEIVER_MODULE 里声明为组 1 binding 4——全仓唯一一处声明；
 * 背景 / unlit 像素已在 fs_main 更早处丢弃或返回）。两点与设计稿 S3 的代码片段不同，
 * 以本文件为准：
 *  - **矩阵下标按 WGSL 列优先**（m[列][行]）：深度线性化是 proj[14] / (depth + proj[10])、
 *    射线 y 分量除 proj[5]——与 TAAShader 近分支、SsaoShader 的 ssaoLinearizeDepth /
 *    ssaoReconstructViewPos 同式。设计稿写的 projMatrix[5][5] / projMatrix[2][3] 是行主序 /
 *    扁平下标的笔误：[5][5] 对 mat4x4 越界（着色器创建即失败），[2][3] = proj[11] = −1
 *   （算出的不是距离，级联选择全错）。
 *  - 单位：相机 projMatrix / viewMatrix 是归一化 ECEF（地球半径 = 1），relEye / viewDist
 *    也是归一化单位——与旧 worldPos 差值、接收端的级联分割阈值同单位。
 *  - **地表深度偏置（第③波第 3 轮，末版 = 闭式精确反解）**：G-Buffer 顶点着色器对开了地表深度
 *    偏置的图元（贴地面 / 原点近地的 Model / 贴地折线）把裁剪 z 朝相机挪过 max(4 个深度刻度, 1.5 米)
 *    （src/scene/groundDepthBias.ts），按它重建的接收点因此朝相机偏约 1.5 m（60 m 外；更近按
 *    δ/(1+δ/z) 递减）。G-Buffer 把**本片元实际施加**的偏置量 δ（顶点级偏置量经屏幕线性插值的
 *    varying）编码进位置纹理 w（没偏置 1.0 / 背景像素 0 / 偏置像素 0.5 + min(δ·8, 0.37)），这里按
 *    `worldS4.w < cssmGroundBiasFlagMax` 识别并用 cssmUndoGroundBias 闭式反解
 *    （1/z = 1/z' − δ/b）。前两版（距离差阈值推断、标志位 + 名义偏置量 + 以 worldPos 为真值的
 *    兜底）被真机证伪：相机 f32 与 double-single 相机差让 0.75 m 阈值在正常像素上 2–7% 误判；
 *    worldPos 的透视校正插值噪声是半米级、大三角形上名义偏置 ≠ 实际插值偏置（过补 1.29 m）。
 *    不读 worldPos 的 xyz、没有任何阈值。背景像素的 w = 0，已在 fs_main 更早处剔除；普通像素
 *    除读一次 w 外零额外计算。
 *
 * 重建块与 LOOP_SHADOW_CLOUDED 逐字相同（lightingPassDepthBinding.spec 钉住，防两处漂移）。
 */
const LOOP_SHADOWED = `  // 阴影查找用的接收点：深度 + 像素中心射线 + 相机相对链重建（相机 UBO 的 projMatrix /
  // viewMatrix / viewportSize 不含抖动，抖动只在 viewRotProj 尾段）。worldPos 纹素是 f32
  // 绝对 ECEF 坐标，量化噪声约 ±0.2–0.4 m，与最近级联的纹素同量级——旧实现拿它查阴影图，
  // 斜面上就出 acne（2026-12-09 视觉诊断；根因拆解见 wave3-shadow.md §1）。
  // 下标按 WGSL 列优先读：projMatrix[3][2] = 列主序 proj[14]、[2][2] = proj[10]、[1][1] =
  // proj[5]——深度线性化 D = proj[14] / (depth + proj[10])，与 TAAShader 近分支同式。
  // relEye / viewDist 是归一化 ECEF 单位（与旧 worldPos 差值、级联分割阈值同单位）。
  let depthS   = textureLoad(gDepthShadow, vec2<i32>(in.pos.xy), 0);
  let ndcS     = vec2<f32>(in.pos.x * 2.0 / camera.viewportSize.x - 1.0,
                           1.0 - in.pos.y * 2.0 / camera.viewportSize.y);
  let dirCam   = vec3<f32>(ndcS.x / camera.projMatrix[0][0], ndcS.y / camera.projMatrix[1][1], -1.0);
  let distS    = camera.projMatrix[3][2] / (depthS + camera.projMatrix[2][2]);
  let rotCam   = transpose(mat3x3<f32>(camera.viewMatrix[0].xyz, camera.viewMatrix[1].xyz, camera.viewMatrix[2].xyz));
  // 地表深度偏置（第③波第 3 轮末版）：G-Buffer 在位置纹理 w 里带出了本片元**实际施加**的偏置量 δ
  //（没偏置 1.0、背景 0、偏置像素 0.5 + min(δ·8, 0.37)）。这些图元的深度被朝相机挪过约 1.5 米
  //（60 m 外；更近按 δ/(1+δ/z) 递减），按它重建的接收点因此朝相机偏了同样的量——按 δ 闭式精确
  // 反解：depth' = depth − δ ⇒ 1/z = 1/z' − δ/b。不读 worldPos 的 xyz（它的透视校正插值噪声是
  // 半米级）、没有任何阈值。普通像素除读一次 w 外零额外计算。
  let worldS4    = textureLoad(gWorldPos, vec2<i32>(in.pos.xy), 0);
  var viewDepthS = distS;
  if (worldS4.w < cssmGroundBiasFlagMax) {
    viewDepthS = cssmUndoGroundBias(distS, worldS4.w, camera.nearFar.x, camera.nearFar.y);
  }
  let relEye   = rotCam * (dirCam * viewDepthS);
  let viewDist = length(relEye);
  for (var i: u32 = 0u; i < lighting.lightCount; i++) {
    var shadowFactor = 1.0;
    if (i == 0u) {
      shadowFactor = cssmShadowFactor(in.pos.xy, relEye, normal, viewDist);
    }
    color += shadowFactor * computeDirectionalLight(lighting.lights[i], normal, viewDir, albedo);
  }`;

/** fs_main 前插入锚点：阴影 uniform/采样器/辅助函数声明插入点。 */
const FRAGMENT_ANCHOR = `@fragment
fn fs_main(in: VSOut)`;

/**
 * 把 CSSM receiver 模块注入光照核心。
 * 两个锚点都必须恰好命中，否则抛错（禁止静默产出错误 shader）。
 */
export function injectShadowCore(core: string): string {
  if (!core.includes(FRAGMENT_ANCHOR) || !core.includes(LOOP_ANCHOR)) {
    throw new Error('LightingShader.injectShadowCore: SHADER_CORE anchors drifted — update LOOP_ANCHOR/FRAGMENT_ANCHOR');
  }
  return core
    .replace(FRAGMENT_ANCHOR, SHADOW_RECEIVER_MODULE + FRAGMENT_ANCHOR)
    .replace(LOOP_ANCHOR, LOOP_SHADOWED);
}

/** CSSM 阴影 + LDR 尾段（地表像素带 !isGlobe 守卫跳过 Reinhard + gamma）。 */
export const LIGHTING_SHADER_SHADOW = injectShadowCore(SHADER_CORE) + TAIL_LDR;

/** CSSM 阴影 + HDR 直通尾段（配 ToneMappingPass）。 */
export const LIGHTING_SHADER_SHADOW_HDR = injectShadowCore(SHADER_CORE) + TAIL_HDR;

// ── Track C 云影（CloudLayer 烘焙贴图，组 3）变体 ────────────────────────────
//
// injectShadowCore 同款锚点拼接：把 CLOUD_SHADOW_RECEIVER_MODULE（CloudShader.ts
// 导出，含组 3 uniform/纹理/采样器声明 + cloudShadowFactor）注入 SHADER_CORE，
// 仅第 0 盏光（太阳）再乘云影因子。四个既有导出（LIGHTING_SHADER / _HDR /
// _SHADOW / _SHADOW_HDR）逐字节不变 —— LightingPass 未接云影时走原变体，
// 零回归。与 CSSM 正交组合成 8 变体（4 旧 + 4 新）。

/** 原始光照循环注入云影：仅第 0 盏光乘 cloudShadowFactor。 */
const LOOP_CLOUDED = `  for (var i: u32 = 0u; i < lighting.lightCount; i++) {
    var shadowFactor = 1.0;
    if (i == 0u) {
      shadowFactor = cloudShadowFactor(worldPos);
    }
    color += shadowFactor * computeDirectionalLight(lighting.lights[i], normal, viewDir, albedo);
  }`;

/**
 * CSSM 阴影循环（LOOP_SHADOWED）叠加云影：两因子相乘。
 * 开头的接收点重建块（含地表深度偏置补偿）与 LOOP_SHADOWED 逐字相同（下标 / 单位 / 补偿的说明见
 * LOOP_SHADOWED 的注释；lightingPassDepthBinding.spec 钉两段一致）。云影仍读 worldPos 纹素
 * （CloudShader 契约未动）。
 */
const LOOP_SHADOW_CLOUDED = `  // 阴影查找用的接收点：深度 + 像素中心射线 + 相机相对链重建（相机 UBO 的 projMatrix /
  // viewMatrix / viewportSize 不含抖动，抖动只在 viewRotProj 尾段）。worldPos 纹素是 f32
  // 绝对 ECEF 坐标，量化噪声约 ±0.2–0.4 m，与最近级联的纹素同量级——旧实现拿它查阴影图，
  // 斜面上就出 acne（2026-12-09 视觉诊断；根因拆解见 wave3-shadow.md §1）。
  // 下标按 WGSL 列优先读：projMatrix[3][2] = 列主序 proj[14]、[2][2] = proj[10]、[1][1] =
  // proj[5]——深度线性化 D = proj[14] / (depth + proj[10])，与 TAAShader 近分支同式。
  // relEye / viewDist 是归一化 ECEF 单位（与旧 worldPos 差值、级联分割阈值同单位）。
  let depthS   = textureLoad(gDepthShadow, vec2<i32>(in.pos.xy), 0);
  let ndcS     = vec2<f32>(in.pos.x * 2.0 / camera.viewportSize.x - 1.0,
                           1.0 - in.pos.y * 2.0 / camera.viewportSize.y);
  let dirCam   = vec3<f32>(ndcS.x / camera.projMatrix[0][0], ndcS.y / camera.projMatrix[1][1], -1.0);
  let distS    = camera.projMatrix[3][2] / (depthS + camera.projMatrix[2][2]);
  let rotCam   = transpose(mat3x3<f32>(camera.viewMatrix[0].xyz, camera.viewMatrix[1].xyz, camera.viewMatrix[2].xyz));
  // 地表深度偏置（第③波第 3 轮末版）：G-Buffer 在位置纹理 w 里带出了本片元**实际施加**的偏置量 δ
  //（没偏置 1.0、背景 0、偏置像素 0.5 + min(δ·8, 0.37)）。这些图元的深度被朝相机挪过约 1.5 米
  //（60 m 外；更近按 δ/(1+δ/z) 递减），按它重建的接收点因此朝相机偏了同样的量——按 δ 闭式精确
  // 反解：depth' = depth − δ ⇒ 1/z = 1/z' − δ/b。不读 worldPos 的 xyz（它的透视校正插值噪声是
  // 半米级）、没有任何阈值。普通像素除读一次 w 外零额外计算。
  let worldS4    = textureLoad(gWorldPos, vec2<i32>(in.pos.xy), 0);
  var viewDepthS = distS;
  if (worldS4.w < cssmGroundBiasFlagMax) {
    viewDepthS = cssmUndoGroundBias(distS, worldS4.w, camera.nearFar.x, camera.nearFar.y);
  }
  let relEye   = rotCam * (dirCam * viewDepthS);
  let viewDist = length(relEye);
  for (var i: u32 = 0u; i < lighting.lightCount; i++) {
    var shadowFactor = 1.0;
    if (i == 0u) {
      shadowFactor = cssmShadowFactor(in.pos.xy, relEye, normal, viewDist)
        * cloudShadowFactor(worldPos);
    }
    color += shadowFactor * computeDirectionalLight(lighting.lights[i], normal, viewDir, albedo);
  }`;

/**
 * 把云影 receiver 模块注入光照核心（可链在 injectShadowCore 之后）。
 * 循环锚点二选一（带/不带 CSSM 阴影）必须恰好命中一个，声明锚点沿用
 * FRAGMENT_ANCHOR（注入后文本保留，可多次插入），否则抛错。
 */
export function injectCloudShadowCore(core: string): string {
  const hasPlain = core.includes(LOOP_ANCHOR);
  const hasCssm = core.includes(LOOP_SHADOWED);
  if ((!hasPlain && !hasCssm) || !core.includes(FRAGMENT_ANCHOR) || (hasPlain && hasCssm)) {
    throw new Error('LightingShader.injectCloudShadowCore: anchors drifted — update LOOP_ANCHOR/LOOP_SHADOWED/FRAGMENT_ANCHOR');
  }
  return core
    .replace(FRAGMENT_ANCHOR, CLOUD_SHADOW_RECEIVER_MODULE + FRAGMENT_ANCHOR)
    .replace(hasCssm ? LOOP_SHADOWED : LOOP_ANCHOR, hasCssm ? LOOP_SHADOW_CLOUDED : LOOP_CLOUDED);
}

/** 云影 + LDR 尾段（无 CSSM）。 */
export const LIGHTING_SHADER_CLOUD = injectCloudShadowCore(SHADER_CORE) + TAIL_LDR;

/** 云影 + HDR 直通尾段（无 CSSM）。 */
export const LIGHTING_SHADER_CLOUD_HDR = injectCloudShadowCore(SHADER_CORE) + TAIL_HDR;

/** CSSM 阴影 + 云影 + LDR 尾段。 */
export const LIGHTING_SHADER_SHADOW_CLOUD =
  injectCloudShadowCore(injectShadowCore(SHADER_CORE)) + TAIL_LDR;

/** CSSM 阴影 + 云影 + HDR 直通尾段（配 ToneMappingPass）。 */
export const LIGHTING_SHADER_SHADOW_CLOUD_HDR =
  injectCloudShadowCore(injectShadowCore(SHADER_CORE)) + TAIL_HDR;

// ── Track A 大气透视（aerial perspective，组 4）变体 ──────────────────────────
//
// injectShadowCore / injectCloudShadowCore 同款锚点拼接：把 AP_RECEIVER_MODULE
// （组 4 uniform/纹理/采样器声明 + atmAerialColor）注入并替换雾尾段。组 0-3 已被
// 相机+光照 UBO / G-Buffer / CSSM / 云影占用 → AP 落**组 4**，对 8 个既有变体
// 零影响（它们逐字节不变）。AP 与 CSSM/云影正交组合成 8 个新变体（共 16）。
//
// **T6 接线契约**（LightingPass.setAerialSource 仿 setCloudShadowSource）：
//  1. 变体：接 AP 后按 CSSM/云影状态选对应 `LIGHTING_SHADER_AP_*` 变体；
//     未接时走原 8 变体（零回归）。
//  2. 管线布局：组 3 扩展组（与云影合并——adapter maxBindGroups=4，5 组布局
//     CreatePipelineLayout 即炸，2026-09-29 真机），全 FRAGMENT 追加：
//     binding 4 uniform（AerialParams，minBindingSize 32）
//     binding 5 texture（sampleType 'float'）
//     binding 6 sampler（type 'filtering'）
//     binding 7 uniform（AtmosphereParams，minBindingSize 64）
//  3. 组 4 资源（4 个）：
//     - 0: T6 新建 32B AerialParams UBO，每帧写（布局 = AERIAL_PARAMS_STRUCT_WGSL）：
//          @0 strength（0 = 恒旧 limb haze，零回归闸）/ @4 distM（米，默认 25000）
//          / @16 sunDir（归一化 ECEF，与 AtmosphereSky.setSunDirection 同源）
//     - 1: `AtmosphereSky.skyViewTexture`（getter 身份稳定，勿逐帧重建 bind group）
//     - 2: linear/clamp sampler（T6 自建即可）
//     - 3: `AtmosphereSky.atmosphereParamsBuffer`（64B，AtmosphereSky 每帧维护）
//  4. 语义：fogAmount = 1 - exp(-dist / distM)，雾色 = atmAerialColor(-viewDir,
//     normalize(worldPos), sunDir)（视线方向天空辐射，无日月盘）。

/** AP receiver 模块：组 3 扩展段声明 + atmAerialColor（WGSL 声明先于使用，插在 fs_main 前）。 */
const AP_RECEIVER_MODULE = /* wgsl */`
${ATMO_PARAMS_STRUCT_WGSL}
${AERIAL_PARAMS_STRUCT_WGSL}
// 组 3 扩展段（与云影合并）：多数 adapter maxBindGroups=4，云影+AP 分列组 3/4
// 时 5 组管线布局真机炸 "bindGroupLayoutCount (5) is larger than the maximum
// allowed (4)"（2026-09-29）。云影占 binding 0-2，AP 占 4-7（3 空置缓冲）。
@group(3) @binding(4) var<uniform> aerialParams     : AerialParams;
@group(3) @binding(5) var atmSkyViewLUT             : texture_2d<f32>;
@group(3) @binding(6) var atmLinearClamp            : sampler;
@group(3) @binding(7) var<uniform> atmosphereParams : AtmosphereParams;
${ATMO_AERIAL_WGSL}
`;

/** 旧雾尾段锚点：SHADER_CORE 中 limb haze 计算 + 叠加，唯一匹配。 */
const HAZE_ANCHOR = `  // Atmospheric haze: slight blue tint near limb
  let earthCenter = vec3<f32>(0.0, 0.0, 0.0);
  let toSurface   = normalize(worldPos - earthCenter);
  let limbFactor  = 1.0 - abs(dot(toSurface, viewDir));
  let haze = vec3<f32>(0.1, 0.2, 0.4) * pow(limbFactor, 3.0) * 0.8;

  color = color + haze;`;

/** AP 雾尾段：保留 limb 前置计算作回退分支；strength = 0 恒走旧路径（零回归）。 */
const HAZE_APPLIED = `  // Atmospheric haze: slight blue tint near limb（AP 关闭时回退分支，零回归）
  let earthCenter = vec3<f32>(0.0, 0.0, 0.0);
  let toSurface   = normalize(worldPos - earthCenter);
  let limbFactor  = 1.0 - abs(dot(toSurface, viewDir));
  // Track A 大气透视：远物按视距混入「沿视线方向的天空辐射」（skyView LUT 同源
  // 查询，无日月盘）。黄昏地平线方向天空本就橙红 → 远山自然染橙；朝太阳看前向
  // 散射更亮 → 雾更浓。apStrength = 0 恒走旧 limb haze（零回归）。
  if (aerialParams.strength > 0.0) {
    let apDist    = length(worldPos - camera.cameraPosition.xyz);
    let fogAmount = 1.0 - exp(-apDist / max(aerialParams.distM, 1.0));
    let fogCol    = atmAerialColor(-viewDir, normalize(worldPos), normalize(aerialParams.sunDir));
    color = mix(color, fogCol, clamp(fogAmount * aerialParams.strength, 0.0, 1.0));
  } else {
    let haze = vec3<f32>(0.1, 0.2, 0.4) * pow(limbFactor, 3.0) * 0.8;
    color = color + haze;
  }`;

/**
 * 把 AP receiver 模块注入光照核心（可与 injectShadowCore / injectCloudShadowCore
 * 任意先后链式组合——三方互不改对方锚点区）。雾尾段锚点与声明锚点必须恰好
 * 命中，否则抛错（禁止静默产出错误 shader）。
 */
export function injectAPCore(core: string): string {
  if (!core.includes(FRAGMENT_ANCHOR) || !core.includes(HAZE_ANCHOR)) {
    throw new Error('LightingShader.injectAPCore: SHADER_CORE anchors drifted — update HAZE_ANCHOR/FRAGMENT_ANCHOR');
  }
  return core
    .replace(FRAGMENT_ANCHOR, AP_RECEIVER_MODULE + FRAGMENT_ANCHOR)
    .replace(HAZE_ANCHOR, HAZE_APPLIED);
}

/** AP + LDR 尾段。 */
export const LIGHTING_SHADER_AP = injectWeatherShade(injectAPCore(CORE_SRC), true) + TAIL_LDR;

/** AP + HDR 直通尾段（配 ToneMappingPass）。 */
export const LIGHTING_SHADER_AP_HDR = injectWeatherShade(injectAPCore(CORE_SRC), true) + TAIL_HDR;

/** AP + CSSM 阴影 + LDR 尾段。 */
export const LIGHTING_SHADER_AP_SHADOW =
  injectWeatherShade(injectAPCore(injectShadowCore(CORE_SRC)), true) + TAIL_LDR;

/** AP + CSSM 阴影 + HDR 直通尾段。 */
export const LIGHTING_SHADER_AP_SHADOW_HDR =
  injectWeatherShade(injectAPCore(injectShadowCore(CORE_SRC)), true) + TAIL_HDR;

/** AP + 云影 + LDR 尾段。 */
export const LIGHTING_SHADER_AP_CLOUD =
  injectWeatherShade(injectAPCore(injectCloudShadowCore(CORE_SRC)), true) + TAIL_LDR;

/** AP + 云影 + HDR 直通尾段。 */
export const LIGHTING_SHADER_AP_CLOUD_HDR =
  injectWeatherShade(injectAPCore(injectCloudShadowCore(CORE_SRC)), true) + TAIL_HDR;

/** AP + CSSM 阴影 + 云影 + LDR 尾段。 */
export const LIGHTING_SHADER_AP_SHADOW_CLOUD =
  injectWeatherShade(injectAPCore(injectCloudShadowCore(injectShadowCore(CORE_SRC))), true) + TAIL_LDR;

/** AP + CSSM 阴影 + 云影 + HDR 直通尾段（配 ToneMappingPass）。 */
export const LIGHTING_SHADER_AP_SHADOW_CLOUD_HDR =
  injectWeatherShade(injectAPCore(injectCloudShadowCore(injectShadowCore(CORE_SRC))), true) + TAIL_HDR;

// ── 高级光照变体（局部光源 + SSAO，组 3 binding 8 / 9-10）────────────────────
//
// adapter `maxBindGroups = 4`（本机实测，requestDevice 提不上去）：组 0-3 已被
// 相机+光照 UBO / GBuffer / CSSM 阴影 / 扩展组合组占满，局部光与 SSAO 只能共用
// 组 3 的空闲 binding。allocation 单一来源 = LIGHTING_GROUP3_BINDINGS（LightingPass
// 建 BGL3 时按「云影 / AP / 局部光 / SSAO 激活并集」取 entries，本文件着色器声明
// 与之一一对应）。

/** 组 3 扩展组合组的 binding 分配表（BGL3 entries 与 WGSL 声明共用）。 */
export const LIGHTING_GROUP3_BINDINGS = Object.freeze({
  /** 云影 UBO（CloudShadowParams 96B）。 */
  cloudUbo: 0,
  /** 云影烘焙纹理。 */
  cloudTex: 1,
  /** 云影 filtering 采样器。 */
  cloudSampler: 2,
  /** 大气透视 AerialParams UBO（32B）。 */
  aerialUbo: 4,
  /** skyView LUT 纹理。 */
  aerialTex: 5,
  /** AP 线性 clamp 采样器。 */
  aerialSampler: 6,
  /** AtmosphereParams UBO（64B）。 */
  aerialAtmoUbo: 7,
  /** 局部光源 UBO（LocalLightBlock，LOCAL_LIGHT_UBO_BYTES）。 */
  localLightsUbo: 8,
  /** SSAO 纹理（R = AO，G = 预览标志）。 */
  ssaoTex: 9,
  /** SSAO 线性 clamp 采样器。 */
  ssaoSampler: 10,
  /** PBR 参数 UBO（PbrParams 16 B：iblScale；材质与色彩 W1，injectPbrCore 声明）。 */
  pbrParamsUbo: 11,
});

/** PbrParams UBO 大小（1 × vec4 = 16 B；全 vec4，不受 vec2 对齐规则漂移影响）。 */
export const PBR_PARAMS_UBO_BYTES = 16;

/**
 * `selectLightingShader` 的可选第 5 参数：惰性高级变体的激活集合。
 * - `true` = 只接入局部光源（binding 8）；
 * - 对象形式可独立控制局部光 / SSAO（SSAO 激活 → binding 9/10）。
 * 两者都为 false 等价于不传：走原 16 变体。
 */
export interface LightingAdvancedOptions {
  /** 接入局部光源（点 / 聚光 / 矩形面 + 半球光）。 */
  localLights?: boolean;
  /** 接入 SSAO（AO 乘环境光项）。 */
  ssao?: boolean;
}

/** 环境光遮蔽系数（模块级）：fs_main 采样 SSAO 后写入；只开局部光时恒 1。 */
const OCCLUSION_DECL = 'var<private> gAmbientOcclusion : f32 = 1.0;';

/**
 * 局部光 receiver 模块：WGSL 计算模块（LocalLight.ts）+ 组 3 binding 8 绑定声明。
 * 首行是注释（不带前导换行）：插入逻辑统一加「模块 + 换行 + 锚点」，两个高级模块的
 * 先后顺序才与调用顺序无关（见 insertAdvancedModule）。
 */
const LOCAL_LIGHT_RECEIVER_MODULE = /* wgsl */`// ── 局部光源 + 半球环境光（组 3 binding 8）receiver ───────────────────────
${LOCAL_LIGHT_WGSL_MODULE}
@group(3) @binding(8) var<uniform> localLights : LocalLightBlock;
`;

/** SSAO receiver 模块的首行（局部光模块的插入位锚点：有它就插在它之前，保证局部光恒在 SSAO 之前）。 */
const SSAO_RECEIVER_HEAD = '// ── SSAO 环境光遮蔽（组 3 binding 9/10）';

/** SSAO receiver 模块：组 3 binding 9/10 绑定声明（AO 纹理 + 采样器）；首行即 SSAO_RECEIVER_HEAD。 */
const SSAO_RECEIVER_MODULE = /* wgsl */`${SSAO_RECEIVER_HEAD}：R = AO，G = 预览标志 ──────────────
@group(3) @binding(9) var ssaoTex     : texture_2d<f32>;
@group(3) @binding(10) var ssaoSampler : sampler;
`;

/** 地表下限块锚点（SHADER_CORE 唯一）：局部光累加插在它之前（下限只抬不降，不吞局部光贡献）。 */
const FLOOR_ANCHOR = `  if (isGlobe) {
    color = max(color, albedo * vec3<f32>(${GLOBE_AMBIENT_FLOOR}));
  }`;

/** 局部光累加 + 原地表下限块。 */
const FLOOR_LOCAL_LIGHTS = `  // ── 局部光源 + 半球环境光（组 3 binding 8）──────────────────────────────
  // 半球光项乘 gAmbientOcclusion（SSAO 只遮蔽环境光的约定）；高光乘 gGlobeSpecScale
  //（地表像素为 0：地形 / 影像是漫反射表面）。累加在下限之前——下限只抬不降。
  color += evaluateLocalLightsWGSL(worldPos, normal, viewDir, albedo, localLights, gAmbientOcclusion, gGlobeSpecScale);

${FLOOR_ANCHOR}`;

/** computeDirectionalLight 的环境光行锚点（SHADER_CORE 唯一）。 */
const AMBIENT_ANCHOR = '  let ambient = albedo * light.ambientIntensity;';

/** 环境光行乘 AO：方向光的环境分量被遮蔽，直射（diffuse + specular）不动。 */
const AMBIENT_OCCLUDED = '  let ambient = albedo * light.ambientIntensity * gAmbientOcclusion;';

/** fs_main 光照累加器声明锚点（SHADER_CORE 唯一）：SSAO 采样 + 预览早退插在它之前。 */
const VAR_COLOR_ANCHOR = '  var color = vec3<f32>(0.0);';

/** SSAO 采样 + AO 预览早退 + 原累加器声明。 */
const SSAO_SAMPLE = `  // ── SSAO（组 3 binding 9/10）───────────────────────────────────────────
  // AO 只乘环境光项（方向光 ambient + 半球光），**不衰减太阳直射**：直射光的遮挡
  // 由阴影贴图表达，屏幕空间 AO 在受光面上做暗化会出现与太阳方向无关的污渍。
  // 纹理 G 通道 = 预览标志：> 0.5 时直接输出 AO 灰度——在色调映射 / gamma 之前
  // 返回，屏幕值即 AO 原值，便于验收判读（背景已 discard、unlit 已原样返回）。
  let ssaoSample = textureSampleLevel(ssaoTex, ssaoSampler, texCoord, 0.0);
  gAmbientOcclusion = ssaoSample.r;
  if (ssaoSample.g > 0.5) {
    return vec4<f32>(vec3<f32>(ssaoSample.r), 1.0);
  }

${VAR_COLOR_ANCHOR}`;

/** 保证模块级 `gAmbientOcclusion` 声明恰好出现一次（两个注入函数任意先后链式组合）。 */
function ensureOcclusionDecl(core: string): string {
  if (core.includes(OCCLUSION_DECL)) return core;
  return core.replace(FRAGMENT_ANCHOR, () => OCCLUSION_DECL + '\n' + FRAGMENT_ANCHOR);
}

/**
 * 高级模块的固定插入位（结果与调用先后无关）：
 *  - SSAO 模块插在 `gAmbientOcclusion` 声明之前（该声明由 {@link ensureOcclusionDecl} 放在
 *    fs_main 紧前）；
 *  - 局部光模块插在 SSAO 模块首行之前（SSAO 尚未注入时同样落在 `gAmbientOcclusion` 之前）。
 * 于是无论谁先调用，最终顺序恒为「局部光模块 → SSAO 模块 → gAmbientOcclusion → fs_main」。
 * 替换文本以函数形式给出：WGSL 里的 `$` 不被 String.replace 当作替换模式。
 */
function insertAdvancedModule(core: string, module: string, anchor: string): string {
  if (!core.includes(anchor)) {
    throw new Error('LightingShader.insertAdvancedModule: advanced-module anchor missing — internal invariant broken');
  }
  return core.replace(anchor, () => module + '\n' + anchor);
}

/**
 * 把局部光源 receiver 模块注入光照核心（可与 injectShadowCore / injectCloudShadowCore /
 * injectAPCore / injectSsaoCore 任意先后链式组合——互不改对方锚点区；与 injectSsaoCore
 * 彼此可交换，结果逐字节相同）。
 * 三处改动：① 声明模块级 gAmbientOcclusion 之前插入 LocalLightBlock + 绑定 + 求值函数；
 * ② 地表下限块之前累加 `evaluateLocalLightsWGSL(...)`；③ 声明 gAmbientOcclusion（半球光项乘它）。
 * 锚点必须恰好命中且未重复注入，否则抛错（禁止静默产出错误 shader）。
 */
export function injectLocalLightCore(core: string): string {
  if (!core.includes(FRAGMENT_ANCHOR) || !core.includes(FLOOR_ANCHOR) ||
      core.includes('localLights : LocalLightBlock')) {
    throw new Error('LightingShader.injectLocalLightCore: anchors drifted or already injected — update FLOOR_ANCHOR/FRAGMENT_ANCHOR');
  }
  const withDecl = ensureOcclusionDecl(core);
  const anchor = withDecl.includes(SSAO_RECEIVER_HEAD) ? SSAO_RECEIVER_HEAD : OCCLUSION_DECL;
  return insertAdvancedModule(withDecl, LOCAL_LIGHT_RECEIVER_MODULE, anchor)
    .replace(FLOOR_ANCHOR, () => FLOOR_LOCAL_LIGHTS);
}

/**
 * 把 SSAO receiver 模块注入光照核心（可与其它注入函数任意先后链式组合；与
 * injectLocalLightCore 彼此可交换）。
 * 三处改动：① 声明 gAmbientOcclusion 之前插入组 3 binding 9/10 声明；② 方向光环境光行乘
 * gAmbientOcclusion；③ 光照累加器之前采样 AO，预览模式下直接输出灰度。
 * 锚点必须恰好命中且未重复注入，否则抛错。
 */
export function injectSsaoCore(core: string): string {
  if (!core.includes(FRAGMENT_ANCHOR) || !core.includes(VAR_COLOR_ANCHOR) ||
      !core.includes(AMBIENT_ANCHOR) || core.includes('var ssaoTex')) {
    throw new Error('LightingShader.injectSsaoCore: anchors drifted or already injected — update VAR_COLOR_ANCHOR/AMBIENT_ANCHOR/FRAGMENT_ANCHOR');
  }
  return insertAdvancedModule(ensureOcclusionDecl(core), SSAO_RECEIVER_MODULE, OCCLUSION_DECL)
    .replace(AMBIENT_ANCHOR, () => AMBIENT_OCCLUDED)
    .replace(VAR_COLOR_ANCHOR, () => SSAO_SAMPLE);
}

// ── W1 PBR 着色（材质与色彩改造）：GGX 直射分派 + IBL（组 1 binding 5/6、组 3 binding 11）─
//
// injectPbrCore 与 injectLocalLightCore / injectSsaoCore 同款锚点拼接（`selectLightingShader`
// 第 6 参最后注入；`pbr = false` 时返回原字符串，既有 16 + 48 变体逐字节不变）：
//   ① `let albedo = albedo4.rgb;` → `var`（PBR 像素在 ② 处改成线性基色）；
//   ② `if (isGlobe) { gGlobeSpecScale = 0.0; }` 之后 textureLoad material / emissive → 模块级
//      gShadingModel / gMetallic / gRoughness / gAo / gEmissiveColor（先例 gGlobeSpecScale）；
//   ③ `computeDirectionalLight` 函数头改名 `legacyDirectionalLight`（函数体逐字保留）+ 插入
//      新模块（GGX D/G/F、EnvBRDFApprox、pbrDirectLight、pbrIndirect）与同签名分派器
//      `computeDirectionalLight`（四个 LOOP_* 循环锚点零改动）；
//   ④ 地表下限块（FLOOR_ANCHOR）之前插 `color += pbrIndirect(...)`（IBL + 自发光）。
// 局部光 / SSAO 注入与 PBR 正交：SSAO 激活时 IBL 再乘 gAmbientOcclusion（AO 只乘间接光）。

/** ① 基色声明锚点（SHADER_CORE 唯一；天气地表修正已在采样后写回 albedo4，本行文本不变）。 */
const ALBEDO_ANCHOR = '  let albedo   = albedo4.rgb;';
/** ② 地表镜面开关块锚点（SHADER_CORE 唯一）。 */
const GLOBE_SPEC_ANCHOR = `  if (isGlobe) {
    gGlobeSpecScale = 0.0;
  }`;
/** ③ computeDirectionalLight 函数头锚点（SHADER_CORE 唯一，逐字）。 */
const DIRECTIONAL_FN_HEAD = `fn computeDirectionalLight(
  light    : DirectionalLight,
  normal   : vec3<f32>,
  viewDir  : vec3<f32>,
  albedo   : vec3<f32>,
) -> vec3<f32> {`;
/** ③ 改名后的函数头（函数体逐字保留 = legacyDirectionalLight）。 */
const DIRECTIONAL_LEGACY_HEAD = DIRECTIONAL_FN_HEAD.replace('fn computeDirectionalLight(', 'fn legacyDirectionalLight(');

/** ④ FLOOR_ANCHOR 之前插入：PBR 像素的间接光 + 自发光。 */
const PBR_INDIRECT_BLOCK = `  // ── PBR 间接光（IBL + 自发光；材质与色彩 W1，组 3 binding 11）：只对 PBR 像素 ──
  if (gShadingModel >= PBR_SHADING_MODEL_ID) {
    color += pbrIndirect(normal, viewDir, normalize(worldPos), albedo);
  }

`;

/** ② GLOBE_SPEC_ANCHOR 之后插入：读 material / emissive 通道，PBR 像素改写 albedo 为线性基色。 */
const PBR_MATERIAL_LOAD = `

  // ── PBR 材质通道（材质与色彩 W1；组 1 binding 5/6）：textureLoad 显式坐标（可在非一致
  // 控制流内用）。material.a = shadingModel ÷ 255（rgba8unorm）：0 = legacy、1 = PBR。
  let gbufPx = vec2<i32>(in.pos.xy);
  let material4 = textureLoad(gMaterial, gbufPx, 0);
  gShadingModel = floor(material4.a * 255.0 + 0.5);
  if (gShadingModel >= PBR_SHADING_MODEL_ID) {
    gMetallic = material4.r;
    gRoughness = material4.g;
    gAo = material4.b;
    gEmissiveColor = pbrSrgbToLinear(textureLoad(gEmissive, gbufPx, 0).rgb);
    // PBR 像素的 albedo RT 存 sRGB 编码的线性基色（8 bit 暗部精度）→ 解码回线性域
    // （用未做天气修正的原始采样 albedoRaw3；天气修正在下一分支按线性基色重做）
    albedo = pbrSrgbToLinear(albedoRaw3);
    // W3 天气地表（PBR）：湿 → roughness = mix(r, 0.12 + 0.25·r, wetMask)（wetMask 已含朝上权重 / 积雪由下一层覆盖）；
    // 积水 → 0.04（水膜低粗糙度）；雪 → 0.6。F0 积水在 pbrDirectLight / pbrIndirect 里混向 0.02；
    // 基色走 weatherLitAlbedo（湿压暗 / 雪浮雕混合 / 积水水色）。缺省全 0 不进分支，逐位零回归。
    if (weatherSurface.params.x > 0.0 || weatherSurface.params.y > 0.0) {
      gWeatherPbr = 1.0;
      let rWetP = mix(gRoughness, 0.12 + 0.25 * gRoughness, gWeatherWetMask);
      gRoughness = mix(mix(rWetP, 0.04, gWeatherPuddle), 0.6, gWeatherSnow);
      albedo = weatherLitAlbedo(albedo, normal4.xyz, worldPos4.xyz);
    }
  }`;

/**
 * 局部光累加行（`injectLocalLightCore` 注入的 FLOOR_LOCAL_LIGHTS 唯一一行）：
 * PBR 变体在需要时把它拆成 `if (gShadingModel >= PBR_SHADING_MODEL_ID) { GGX } else { 旧公式 }`
 * （else 分支逐字保留原行）。无局部光 / 非 PBR 的变体不触碰本行。
 */
const LOCAL_LIGHT_ACCUM_LINE = '  color += evaluateLocalLightsWGSL(worldPos, normal, viewDir, albedo, localLights, gAmbientOcclusion, gGlobeSpecScale);';
/** 局部光 receiver 模块存在标记（`injectLocalLightCore` 的 binding 声明，唯一一处）。 */
const LOCAL_LIGHT_DECL_MARKER = 'localLights : LocalLightBlock;';
/** PBR 像素的局部光分派文本（材质与色彩 W3 · R1；else 分支 = 旧累加行逐字）。 */
const LOCAL_LIGHT_PBR_DISPATCH = `  // PBR 像素走精确 GGX 局部光（不计半球环境光——环境光由 pbrIndirect 独家提供）；
  // 其余像素逐字走旧 Blinn-Phong 公式（材质与色彩 W3 · R1）。
  if (gShadingModel >= PBR_SHADING_MODEL_ID) {
    color += evaluateLocalLightsPbrWGSL(worldPos, normal, viewDir, albedo, localLights, gGlobeSpecScale);
  } else {
    color += evaluateLocalLightsWGSL(worldPos, normal, viewDir, albedo, localLights, gAmbientOcclusion, gGlobeSpecScale);
  }`;

/**
 * PBR 模块（组 1 binding 5/6、组 3 binding 11 声明 + GGX / IBL 函数 + 分派器）。
 * `hasSky` = 该变体已含 AP（组 3 binding 4-7 可用，`atmAerialColor` 可调）：IBL 走 6 方向
 * 天空辐照 + 反射方向天空；否则退回半球环境光（向上白体 = 旧 ambient 逐值同口径）。
 * `occluded` = SSAO 已注入（`gAmbientOcclusion` 存在）：IBL 再乘它（AO 只乘间接光）。
 * `withLocalLights` = 该变体同时含局部光模块（W3 · R1）：追加 `evaluateLocalLightsPbrWGSL`
 * （与旧 Blinn-Phong 局部光并存，像素内按 gShadingModel 分派）；false 时模块文本与 W1 逐字节相同。
 * 与 `src/math/Brdf.ts` 逐式同式（单测 / 138 页探针对账）。
 */
function buildPbrCoreModule(hasSky: boolean, occluded: boolean, withLocalLights = false): string {
  const occlusion = occluded ? ' * gAmbientOcclusion' : '';
  const localLightModule = withLocalLights ? LOCAL_LIGHT_PBR_WGSL_MODULE : '';
  const indirectFn = hasSky
    ? `fn pbrIndirect(normal: vec3<f32>, viewDir: vec3<f32>, up: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
  let nDotV = max(dot(normal, viewDir), 0.0);
  let roughness = clamp(gRoughness, 0.0, 1.0);
  let metallic = clamp(gMetallic, 0.0, 1.0);
  let f0 = mix(mix(vec3<f32>(PBR_DIELECTRIC_F0), albedo, metallic), vec3<f32>(0.02), gWeatherPuddle);
  let sunDir = normalize(aerialParams.sunDir);
  // 6 方向余弦加权辐照：天顶 + 仰角 45° 四方位 + 天底（与 src/math/Brdf.ts iblIrradiance6Tap 同式）
  let refAxis = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.x) > 0.9);
  let tAxis = normalize(cross(up, refAxis));
  let bAxis = cross(up, tAxis);
  var dirs = array<vec3<f32>, 6>(
    up,
    normalize(up + tAxis),
    normalize(up + bAxis),
    normalize(up - tAxis),
    normalize(up - bAxis),
    -up,
  );
  var irradiance = vec3<f32>(0.0);
  var sumW = 0.0;
  for (var i: i32 = 0; i < 6; i++) {
    let w = max(dot(normal, dirs[i]), 0.0);
    if (w > 0.0) {
      irradiance += w * atmAerialColor(dirs[i], up, sunDir);
      sumW += w;
    }
  }
  var avgSky = vec3<f32>(0.0);
  if (sumW > 1e-4) {
    avgSky = irradiance / sumW;
  }
  // 漫反射：kD = (1 − F_SchlickRoughness(N·V, 1, r)) · (1 − metallic)
  let kd = (1.0 - pbrFschlickRoughness(nDotV, 1.0, roughness)) * (1.0 - metallic);
  // 镜面：粗糙 → 辐照度，光滑 → 反射方向天空辐射（(1 − r)² 混合），乘 F_SchlickRoughness × EnvBRDFApprox
  let reflDir = reflect(-viewDir, normal);
  let reflRad = atmAerialColor(reflDir, up, sunDir);
  let blend = (1.0 - roughness) * (1.0 - roughness);
  let probe = mix(avgSky, reflRad, blend);
  let ab = pbrEnvBrdfApprox(roughness, nDotV);
  let ao = gAo${occlusion} * pbrParams.iblScale.x;
  let diffuse = kd * albedo * avgSky;
  let specular = vec3<f32>(
    probe.r * clamp(pbrFschlickRoughness(nDotV, f0.r, roughness) * ab.x + ab.y, 0.0, 1.0),
    probe.g * clamp(pbrFschlickRoughness(nDotV, f0.g, roughness) * ab.x + ab.y, 0.0, 1.0),
    probe.b * clamp(pbrFschlickRoughness(nDotV, f0.b, roughness) * ab.x + ab.y, 0.0, 1.0),
  );
  return (diffuse + specular) * ao + gEmissiveColor;
}`
    : `fn pbrIndirect(normal: vec3<f32>, viewDir: vec3<f32>, up: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
  let metallic = clamp(gMetallic, 0.0, 1.0);
  let hemiT = clamp(dot(normal, up) * 0.5 + 0.5, 0.0, 1.0);
  // 无 AP：半球环境光——天空 = lights[0].color × ambientIntensity，地面 = 0.5 × 天空。
  // 向上白体（albedo 1、metallic 0、ao 1、iblScale 1、N = up）恒等于 sky = 旧 ambient（白光）。
  let sky = lighting.lights[0].color.rgb * lighting.lights[0].ambientIntensity;
  let hemi = mix(sky * 0.5, sky, hemiT);
  let ao = gAo${occlusion} * pbrParams.iblScale.x;
  // 无天空探针：只有漫反射半球环境光（金属无间接反射 → 只剩自发光）
  return albedo * hemi * ((1.0 - metallic) * ao) + gEmissiveColor;
}`;
  return /* wgsl */`
// ── PBR 模块（材质与色彩 W1）：GGX 直射分派 + IBL（组 1 binding 5/6、组 3 binding 11）────────
struct PbrParams {
  iblScale : vec4<f32>,   // @0 x = iblScale（0 = 关间接光；y/z/w 预留）
}

@group(1) @binding(5) var gMaterial : texture_2d<f32>;
@group(1) @binding(6) var gEmissive : texture_2d<f32>;
@group(3) @binding(${LIGHTING_GROUP3_BINDINGS.pbrParamsUbo}) var<uniform> pbrParams : PbrParams;

const PBR_SHADING_MODEL_ID: f32 = 1.0;
const PBR_DIELECTRIC_F0: f32 = 0.04;
const PBR_MIN_ALPHA: f32 = 0.002025;      // = 0.045²（感知粗糙度下限，防方向光镜面发散）
const PBR_PI: f32 = 3.141592653589793;

// PBR 像素的材质参数（fs_main 在 ② 处从 G-Buffer material / emissive 通道读出后写模块级）
var<private> gShadingModel : f32 = 0.0;   // 0 = legacy Blinn-Phong、1 = PBR（material.a · 255）
var<private> gMetallic : f32 = 0.0;
var<private> gRoughness : f32 = 0.5;
var<private> gAo : f32 = 1.0;
var<private> gEmissiveColor : vec3<f32> = vec3<f32>(0.0);

// sRGB EOTF（与 src/math/ColorSpace.ts 同式；albedo RT 存 sRGB 编码的线性基色）
fn pbrSrgbToLinear(c: vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92;
  let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
  return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn pbrAlphaFromRoughness(r: f32) -> f32 {
  let x = clamp(r, 0.0, 1.0);
  return max(x * x, PBR_MIN_ALPHA);
}

// GGX 法线分布 D（与 Brdf.ggxD 同式）
fn pbrDggx(nDotH: f32, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  let d = nDotH * nDotH * (a2 - 1.0) + 1.0;
  return a2 / (PBR_PI * d * d);
}

// Smith 高度相关可见度项 G/(4·N·L·N·V)（Filament 形式，与 Brdf.smithG 同式）
fn pbrGsmith(nDotV: f32, nDotL: f32, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  let gv = nDotL * sqrt(nDotV * nDotV * (1.0 - a2) + a2);
  let gl = nDotV * sqrt(nDotL * nDotL * (1.0 - a2) + a2);
  return 0.5 / (gv + gl);
}

// Schlick 菲涅尔（逐通道 F0；cosθ = V·H）
fn pbrFschlick(cosTheta: f32, f0: vec3<f32>) -> vec3<f32> {
  let s = 1.0 - clamp(cosTheta, 0.0, 1.0);
  let s5 = s * s * s * s * s;
  return f0 + (vec3<f32>(1.0) - f0) * s5;
}

// 粗糙度衰减菲涅尔（UE4 Mobile F_SchlickRoughness；IBL 用，与 Brdf.fresnelSchlickRoughness 同式）
fn pbrFschlickRoughness(nDotV: f32, f0: f32, roughness: f32) -> f32 {
  let s = 1.0 - clamp(nDotV, 0.0, 1.0);
  let s5 = s * s * s * s * s;
  return f0 + (max(1.0 - roughness, f0) - f0) * s5;
}

// UE4 Mobile EnvBRDFApprox（Karis 2013）：镜面 = F0 · x + y（与 Brdf.envBrdfApprox 同式）
fn pbrEnvBrdfApprox(roughness: f32, nDotV: f32) -> vec2<f32> {
  let r = clamp(roughness, 0.0, 1.0);
  let nov = clamp(nDotV, 0.0, 1.0);
  let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
  let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
  let rv = r * c0 + c1;
  let a004 = min(rv.x * rv.x, exp2(-9.28 * nov)) * rv.x + rv.y;
  return clamp(vec2<f32>(-1.04, 1.04) * a004 + rv.zw, vec2<f32>(0.0), vec2<f32>(1.0));
}

// 方向光 GGX 直射（曝光约定 E = lightColor · π；与 Brdf.directLight 同式）
fn pbrDirectLight(
  light   : DirectionalLight,
  normal  : vec3<f32>,
  viewDir : vec3<f32>,
  albedo  : vec3<f32>,
) -> vec3<f32> {
  let lVec = normalize(-light.direction.xyz);
  let nDotL = dot(normal, lVec);
  if (nDotL <= 0.0) {
    return vec3<f32>(0.0);
  }
  let nDotV = max(dot(normal, viewDir), 0.0);
  let hRaw = lVec + viewDir;
  let hLen = length(hRaw);
  let hVec = select(normal, hRaw / max(hLen, 1e-6), hLen > 1e-6);
  let nDotH = max(dot(normal, hVec), 0.0);
  let vDotH = max(dot(viewDir, hVec), 0.0);
  let alpha = pbrAlphaFromRoughness(gRoughness);
  let f0 = mix(mix(vec3<f32>(PBR_DIELECTRIC_F0), albedo, gMetallic), vec3<f32>(0.02), gWeatherPuddle);
  let dTerm = pbrDggx(nDotH, alpha);
  let gTerm = pbrGsmith(nDotV, nDotL, alpha);
  let fTerm = pbrFschlick(vDotH, f0);
  let kD = (vec3<f32>(1.0) - fTerm) * (1.0 - gMetallic);
  let diffuse = kD * albedo / PBR_PI;
  let specular = dTerm * gTerm * fTerm;
  return (diffuse + specular) * light.color.rgb * PBR_PI * nDotL;
}

// 间接光（IBL + 自发光）：hasSky 走 6 方向天空辐照 + 反射探针，否则半球环境光
${indirectFn}

// 同签名分派器（四个 LOOP_* 循环锚点不变）：PBR 像素走 GGX，其余逐字走旧 Blinn-Phong
fn computeDirectionalLight(
  light    : DirectionalLight,
  normal   : vec3<f32>,
  viewDir  : vec3<f32>,
  albedo   : vec3<f32>,
) -> vec3<f32> {
  if (gShadingModel >= PBR_SHADING_MODEL_ID) {
    return pbrDirectLight(light, normal, viewDir, albedo);
  }
  return legacyDirectionalLight(light, normal, viewDir, albedo);
}
${localLightModule}`;
}

/** `injectPbrCore` 的可选配置。 */
export interface InjectPbrOptions {
  /** 该变体已含 AP（组 3 binding 4-7 可用）：IBL 走 `atmAerialColor`；缺省 false = 半球环境光。 */
  hasSky?: boolean;
}

/**
 * 把 PBR 材质通道读取 + GGX 分派 + IBL 注入光照核心（材质与色彩改造 W1）。
 * 五处锚点（ALBEDO_ANCHOR / GLOBE_SPEC_ANCHOR / DIRECTIONAL_FN_HEAD / FLOOR_ANCHOR 与模块
 * 头 `computeDirectionalLight` 唯一性）必须恰好命中，已注入过则抛错（禁止静默产出错误 shader）。
 * 与 injectShadowCore / injectCloudShadowCore / injectAPCore / injectLocalLightCore /
 * injectSsaoCore 任意先后链式组合（各不改对方锚点区；SSAO 先注入时 IBL 自动乘
 * gAmbientOcclusion）。
 */
export function injectPbrCore(core: string, options: InjectPbrOptions = {}): string {
  const hasSky = options.hasSky === true;
  if (
    countOccurrences(core, FRAGMENT_ANCHOR) !== 1
    || countOccurrences(core, ALBEDO_ANCHOR) !== 1
    || countOccurrences(core, GLOBE_SPEC_ANCHOR) !== 1
    || countOccurrences(core, DIRECTIONAL_FN_HEAD) !== 1
    || countOccurrences(core, FLOOR_ANCHOR) !== 1
    || core.includes('fn legacyDirectionalLight(')
  ) {
    throw new Error(
      'LightingShader.injectPbrCore: anchors drifted or already injected — update ALBEDO_ANCHOR/GLOBE_SPEC_ANCHOR/DIRECTIONAL_FN_HEAD/FLOOR_ANCHOR'
    );
  }
  const occluded = core.includes(OCCLUSION_DECL);
  const withLocalLights = core.includes(LOCAL_LIGHT_DECL_MARKER);
  if (withLocalLights && countOccurrences(core, LOCAL_LIGHT_ACCUM_LINE) !== 1) {
    throw new Error(
      'LightingShader.injectPbrCore: anchors drifted — local-light accumulation line not found exactly once (update LOCAL_LIGHT_ACCUM_LINE)'
    );
  }
  const module = buildPbrCoreModule(hasSky, occluded, withLocalLights);
  let out = core
    .replace(ALBEDO_ANCHOR, () => '  var albedo   = albedo4.rgb;')
    .replace(DIRECTIONAL_FN_HEAD, () => module + '\n' + DIRECTIONAL_LEGACY_HEAD)
    .replace(GLOBE_SPEC_ANCHOR, () => GLOBE_SPEC_ANCHOR + PBR_MATERIAL_LOAD)
    .replace(FLOOR_ANCHOR, () => PBR_INDIRECT_BLOCK + FLOOR_ANCHOR);
  if (withLocalLights) {
    out = out.replace(LOCAL_LIGHT_ACCUM_LINE, () => LOCAL_LIGHT_PBR_DISPATCH);
  }
  return out;
}

/** 4 参数原选择逻辑（16 变体，逐字节零回归；被带高级参数的入口复用）。 */
function selectBaseLightingShader(
  hdr: boolean,
  shadowReady: boolean,
  cloudReady: boolean,
  aerialReady: boolean,
): string {
  if (aerialReady) {
    if (shadowReady) {
      return cloudReady
        ? (hdr ? LIGHTING_SHADER_AP_SHADOW_CLOUD_HDR : LIGHTING_SHADER_AP_SHADOW_CLOUD)
        : (hdr ? LIGHTING_SHADER_AP_SHADOW_HDR       : LIGHTING_SHADER_AP_SHADOW);
    }
    return cloudReady
      ? (hdr ? LIGHTING_SHADER_AP_CLOUD_HDR : LIGHTING_SHADER_AP_CLOUD)
      : (hdr ? LIGHTING_SHADER_AP_HDR       : LIGHTING_SHADER_AP);
  }
  if (shadowReady) {
    return cloudReady
      ? (hdr ? LIGHTING_SHADER_SHADOW_CLOUD_HDR : LIGHTING_SHADER_SHADOW_CLOUD)
      : (hdr ? LIGHTING_SHADER_SHADOW_HDR       : LIGHTING_SHADER_SHADOW);
  }
  return cloudReady
    ? (hdr ? LIGHTING_SHADER_CLOUD_HDR : LIGHTING_SHADER_CLOUD)
    : (hdr ? LIGHTING_SHADER_HDR       : LIGHTING_SHADER);
}

/**
 * `selectLightingShader` 的可选第 6 参（材质与色彩改造 W1）：两个惰性开关。
 * - `true` 等价 `{ pbr: true }`；
 * - `linear`：HDR 场景缓冲按线性值输出（仅 hdr = true 时有意义；unlit 早退 + 尾段 pow 2.2）；
 * - `pbr`：含 PBR 像素（shadingModel 1）的 GGX 分派 + IBL（组 1 binding 5/6、组 3 binding 11）。
 * 两者都为 false 等价于不传：走原 16 + 48 变体（逐字节零回归）。
 */
export interface LightingOutputOptions {
  /** 线性 HDR 输出（`postProcess.enabled && toneMapping !== 'none'`）。 */
  linear?: boolean;
  /** 含 PBR 像素（`primitives.hasPbr && scene.pbr.enabled`）。 */
  pbr?: boolean;
}

/** 高级变体缓存：key = hdr|shadow|cloud|aerial|local|ssao|linear|pbr 八位，首次请求时构建。 */
const advancedShaderCache = new Map<string, string>();

/**
 * 变体选择单一来源（LightingPass.prepare 与单测共用）：hdr × CSSM 阴影 × 云影 × AP
 * 四开关正交组合 → 对应 shader 源串。任一未就绪开关恒走原变体（逐字节零回归——
 * 关闭 AP/CSSM/云影时管线与 T5 前完全一致）。
 *
 * 可选第 5 参 `advanced`（缺省 false）：激活局部光源 / SSAO 时，在对应原变体的核心上
 * 叠加 injectLocalLightCore / injectSsaoCore（惰性构建 + 缓存；未开启的页面永不付出
 * 成本，原 16 变体逐字节不变）。
 *
 * 可选第 6 参 `output`（缺省 undefined；材质与色彩改造 W1）：`linear`（线性 HDR 输出，
 * 仅 hdr 时生效）与 `pbr`（GGX + IBL 分派）——惰性构建 + 缓存，最后注入；都不开时返回原串。
 */
export function selectLightingShader(
  hdr: boolean,
  shadowReady: boolean,
  cloudReady: boolean,
  aerialReady: boolean,
  advanced?: boolean | LightingAdvancedOptions,
  output?: boolean | LightingOutputOptions,
): string {
  const base = selectBaseLightingShader(hdr, shadowReady, cloudReady, aerialReady);
  const advancedOpts = advanced !== undefined && advanced !== false && advanced !== true ? advanced : undefined;
  const localLights = advanced === true || (advancedOpts?.localLights ?? false);
  const ssao = advancedOpts?.ssao ?? false;
  // 第 6 参归一化：true → { pbr: true }；false / undefined → {}（两者都开 → 回原串）
  const out: LightingOutputOptions = typeof output === 'object' && output !== null ? output : { pbr: output === true };
  // 线性输出只在 HDR 下有意义（LDR 变体文本逐字节不变）
  const linear = hdr && out.linear === true;
  const pbr = out.pbr === true;
  if (!localLights && !ssao && !linear && !pbr) return base;

  const key = `${hdr ? 1 : 0}${shadowReady ? 1 : 0}${cloudReady ? 1 : 0}${aerialReady ? 1 : 0}`
    + `${localLights ? 1 : 0}${ssao ? 1 : 0}${linear ? 1 : 0}${pbr ? 1 : 0}`;
  const cached = advancedShaderCache.get(key);
  if (cached !== undefined) return cached;

  // 原变体 = 核心 + 尾段（TAIL_LDR / TAIL_HDR）；剥掉尾段拿核心，注入后接回同一尾段
  //——高级变体的基础部分与原变体逐字节相同（零漂移）。
  const legacyTail = hdr ? TAIL_HDR : TAIL_LDR;
  if (!base.endsWith(legacyTail)) {
    throw new Error('LightingShader.selectLightingShader: base variant does not end with its tail — internal invariant broken');
  }
  const core = base.slice(0, base.length - legacyTail.length);
  let injected = core;
  if (localLights) injected = injectLocalLightCore(injected);
  if (ssao) injected = injectSsaoCore(injected);
  if (linear) injected = injectLinearOutputCore(injected);
  if (pbr) injected = injectPbrCore(injected, { hasSky: aerialReady });
  // 尾段：线性 HDR（PBR 像素已在线性域 → 跳过 gamma 解码）；HDR 直通 + PBR（toneMapping:'none'
  // 调试直通）→ PBR 像素 gamma 编码到显示域；其余沿用原尾段（LDR 的 Reinhard + gamma 对 PBR 像素照常生效）
  const tail = linear
    ? (pbr ? TAIL_LINEAR_PBR : TAIL_LINEAR)
    : (hdr && pbr ? TAIL_PASSTHROUGH_PBR : legacyTail);
  const code = injected + tail;
  advancedShaderCache.set(key, code);
  return code;
}

export default LIGHTING_SHADER;

import { FULLSCREEN_VS } from './Fullscreen';

/**
 * ToneMappingPass 着色器：none / reinhard / aces 三模式 + sRGB gamma。
 *
 * ACES 拟合曲线（与 src/postprocessing/ToneMapping.ts 的 CPU 参考实现
 * 同一组系数 —— 两处必须同步修改）：
 *   f(x) = x·(1.4x + 1) / (0.7x² + 1.274x + 1)，x ≥ 0.0301
 *   f(x) = x，x < 0.0301（线性段，斜率 1 → knee 处 C0 连续）
 *   性质：f(0)=0、f(1)≈0.807、f(0.18)≈0.180（中灰）、全域单调。
 *
 * reinhard 与旧 LightingShader:136 内嵌公式一致 x/(1+x)。
 * 'none' 为调试直通（不做 gamma、不做 dither）。gamma 1/2.2 在 reinhard/aces 后叠加。
 *
 * ── 色彩域约定（F 清单包 E6，2026-12-06）──────────────────────────────────
 * 场景 RT（rgba16float）里的像素来自两个域：
 *  - 模型 / 特效 / 天空：光照核心输出的「待映射值」，按线性域交给下面的曲线 + gamma；
 *  - 地表（影像 / 地形瓦片，GBuffer 法线 w = 0.5 地表标记）：**sRGB 显示色 × 光照系数**
 *    （影像纹素不解码，LDR 路径专门为它跳过 Reinhard/gamma）。把它当线性值再 pow(1/2.2)
 *    就是重复 gamma：实测中灰 0.54 → 0.73、深灰 0.19 → 0.47，即「HDR 页地表偏亮」。
 * 旁路开关 `params.bypassGlobe`（Manager 接了地表掩膜才置 1）：地表像素直通（= LDR 尾段
 * 地表分支），其余像素照常。未接掩膜时逐像素行为与引入前一致（缺省零回归）。
 */
export const TONEMAPPING_SHADER = FULLSCREEN_VS + /* wgsl */`
struct ToneMapParams {
  mode        : u32,   // @0  0 = none, 1 = reinhard, 2 = aces
  _pad0       : u32,   // @4
  _pad1       : u32,   // @8
  _pad2       : u32,   // @12
  ditherAmount: f32,   // @16 终帧 dither 强度（±1/255 的倍率，默认 0.4；Saltline:4730 技巧）
  _pad3       : u32,   // @20
  _pad4       : u32,   // @24
  _pad5       : u32,   // @28
  exposure    : f32,   // @32 曝光系数（曲线前的线性乘子，1 = 现状）
  bypassGlobe : u32,   // @36 1 = 地表像素旁路「曲线 + gamma」（显示色直通）
  _pad6       : u32,   // @40
  _pad7       : u32,   // @44
}

@group(0) @binding(0) var srcTex  : texture_2d<f32>;
@group(0) @binding(1) var srcSamp : sampler;
@group(0) @binding(2) var<uniform> params : ToneMapParams;
// 地表掩膜 = GBuffer 法线纹理（w 通道：1.0 = lit、0.5 = 地表、0 = unlit / 背景）；
// 未接时 Manager 绑 1×1 黑占位（bypassGlobe = 0，下面不会读它）
@group(0) @binding(3) var globeMask : texture_2d<f32>;

// VSOut 由 FULLSCREEN_VS 前置声明（重复声明会使模块解析失败——真机 CDP 验证发现）

// ACES filmic 拟合（有理多项式 + 线性 knee 段）
// 参数须为 vec3<f32>（体内全按 vec3 运算；原 f32 签名致模块解析失败——真机 CDP 验证发现）
fn acesFilmic(x: vec3<f32>) -> vec3<f32> {
  let l = max(x, vec3<f32>(0.0));
  var out = l * (l * 1.4 + vec3<f32>(1.0)) / (l * l * 0.7 + l * 1.274 + vec3<f32>(1.0));
  // 线性段（x < 0.0301）：斜率 1 直通
  out = mix(l, out, step(vec3<f32>(0.0301), l));
  return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}

// hash12：dither 用像素级噪声（Saltline:4730 原式，经典 sin 大数散列）。
// 输出 [0,1) 均匀分布，两频叠加后中心化到 [-1,1)。
fn hash12(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
  let scene = textureSample(srcTex, srcSamp, in.uv).rgb;
  let c = scene * params.exposure;

  // 地表旁路：纹素直取（不过滤）——掩膜与输出同为画布尺寸；判据与 LightingShader 的
  // isGlobe 一致（0.25 < w < 0.75），地表标记 0.5 落在带内、lit 1.0 / unlit 0 在带外。
  var displayDomain = false;
  if (params.bypassGlobe == 1u) {
    let w = textureLoad(globeMask, vec2<i32>(in.pos.xy), 0).w;
    displayDomain = w > 0.25 && w < 0.75;
  }

  var mapped = c;
  // 本像素是否做了「曲线 + gamma」——只有这时输出才有新的量化 banding 需要 dither 去打散；
  // 直通（none / 地表旁路）的值源自 8 位纹理，再加噪声只会让「关后处理」与「toneMapping:
  // none」逐像素差 ±1（实测 43% 像素差 1），所以直通不做 dither。
  var curved = false;
  if (displayDomain) {
    // 显示色直通（= LDR 尾段地表分支；bgra8unorm 写入时钳位，这里显式钳到 [0, 1]）
    mapped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  } else if (params.mode == 1u) {
    // Reinhard + gamma（与旧内嵌 LDR 路径公式一致）
    mapped = pow(c / (c + vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    curved = true;
  } else if (params.mode == 2u) {
    // ACES + 饱和保持 + gamma：ACES 中高调把 chroma 洗灰（天顶蓝 B 通道
    // 123 vs 应有 200+——与 LDR 侧 AtmosphereSkyShader.atmTonemap 2026-09-29
    // "洗衣水色"同根因，HDR 链此前漏配）。tonemap 后按 luma 重标 chroma
    // ×1.2；高亮区（max 通道 >0.78，云/太阳盘）渐出提升——R/B 主导的
    // 亮云被推向品红的实锤（视觉模型 2026-09-30），中低亮度天空不受影响。
    let t = acesFilmic(c);
    let luma = dot(t, vec3<f32>(0.2126, 0.7152, 0.0722));
    let boost = 1.2 * ( 1.0 - smoothstep( 0.78, 0.95, max( t.r, max( t.g, t.b ) ) ) );
    mapped = pow(
      clamp(mix(vec3<f32>(luma), t, boost), vec3<f32>(0.0), vec3<f32>(1.0)),
      vec3<f32>(1.0 / 2.2));
    curved = true;
  }
  // mode 0：线性直通（调试用；exposure ≠ 1 时是 c × exposure）
  // 终帧 dither：两频叠加 hash 噪声 ±1/255 打散 8bit 输出量化 banding
  // （Saltline:4730 原式；像素坐标 in.pos.xy = @builtin(position)，随相机/
  //  分辨率变化逐像素重算，静态场景下噪声形态固定不闪烁——无时间项是刻意的）
  if (curved) {
    mapped += vec3<f32>(
      (hash12(in.pos.xy * 1.37 + 11.0) + hash12(in.pos.xy * 0.71 + 3.0) - 1.0)
        / 255.0 * params.ditherAmount);
  }
  return vec4<f32>(mapped, 1.0);
}
`;

/** ToneMapParams 各成员的字节偏移（与上方 WGSL struct 一致；全部标量成员，不随浏览器对齐规则变）。 */
export const TONE_PARAMS_OFFSETS = {
  mode: 0,
  ditherAmount: 16,
  exposure: 32,
  bypassGlobe: 36,
} as const;

/** ToneMapParams 的 uniform struct 大小（末成员 @44 + 4，共 48）；= 参数 UBO 的 createBuffer 大小。 */
export const TONE_PARAMS_UBO_SIZE = 48;

/** 地表标记判据（与 LightingShader / GBufferShader 的 isGlobe 同一常数：0.5 = 地表，带 (0.25, 0.75)）。 */
export const GLOBE_MASK_LO = 0.25;
export const GLOBE_MASK_HI = 0.75;

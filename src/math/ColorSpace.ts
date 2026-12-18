/**
 * ColorSpace - 色彩域转换的 CPU 镜像（材质与色彩 PBR 改造 W1）。
 *
 * 与 WGSL 逐式同式，供单测对账与 `138_pbrMaterials` 页探针的 CPU 参考：
 *  - `srgbToLinear` / `linearToSrgb`：精确 sRGB EOTF / OETF（IEC 61966-2-1 分段函数），
 *    对应 `GBufferShader.ts` 的 `GBUFFER_PBR_SHADER` 与 `LightingShader.ts` PBR 模块里的
 *    同名函数——PBR 像素的基色贴图解码、albedo / 自发光 G-Buffer 通道的编码与解码。
 *  - `gamma22ToLinear` / `linearToGamma22`：纯 gamma 2.2 互换，对应光照 pass 线性 HDR
 *    尾段 `pow(c, 2.2)`（legacy / 地表 / unlit 像素按显示域搬运，输出前解码）与
 *    ToneMappingPass 的 `pow(c, 1/2.2)` 编码。
 *
 * 纯函数、无依赖（math 为叶子层）。所有函数对 [0,1] 外的输入不钳制——调用方按需处理。
 */

/** sRGB EOTF 分段阈值（显示域）。 */
export const SRGB_EOTF_THRESHOLD = 0.04045;
/** sRGB OETF 分段阈值（线性域）。 */
export const SRGB_OETF_THRESHOLD = 0.0031308;
/** 引擎显示域 ↔ 线性域互换使用的纯 gamma 值（LDR 尾段 `pow(c, 1/2.2)` 的逆）。 */
export const DISPLAY_GAMMA = 2.2;

/**
 * sRGB 显示域 → 线性域（精确 EOTF）：
 * c ≤ 0.04045 → c / 12.92；否则 ((c + 0.055) / 1.055)^2.4。
 */
export function srgbToLinear(c: number): number {
  if (c <= SRGB_EOTF_THRESHOLD) return c / 12.92;
  return Math.pow((c + 0.055) / 1.055, 2.4);
}

/**
 * 线性域 → sRGB 显示域（精确 OETF）：
 * c ≤ 0.0031308 → c × 12.92；否则 1.055 · c^(1/2.4) − 0.055。
 */
export function linearToSrgb(c: number): number {
  if (c <= SRGB_OETF_THRESHOLD) return c * 12.92;
  return 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

/** 显示域 → 线性域（纯 gamma 2.2 解码；WGSL `pow(c, vec3(2.2))` 的 CPU 镜像）。 */
export function gamma22ToLinear(c: number): number {
  return Math.pow(c, DISPLAY_GAMMA);
}

/** 线性域 → 显示域（纯 gamma 2.2 编码；ToneMappingPass `pow(c, vec3(1/2.2))` 的 CPU 镜像）。 */
export function linearToGamma22(c: number): number {
  return Math.pow(c, 1 / DISPLAY_GAMMA);
}

/** RGB 三元组类型（逐通道向量化辅助）。 */
export type RgbTuple = readonly [number, number, number];

/** `srgbToLinear` 的逐通道版本。 */
export function srgbToLinearRgb(c: RgbTuple): [number, number, number] {
  return [srgbToLinear(c[0]), srgbToLinear(c[1]), srgbToLinear(c[2])];
}

/** `linearToSrgb` 的逐通道版本。 */
export function linearToSrgbRgb(c: RgbTuple): [number, number, number] {
  return [linearToSrgb(c[0]), linearToSrgb(c[1]), linearToSrgb(c[2])];
}

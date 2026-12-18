/**
 * Brdf - PBR 微表面 BRDF 的 CPU 镜像（材质与色彩 PBR 改造 W1）。
 *
 * 与 WGSL 逐式同式——`src/shaders/LightingShader.ts` 的 `injectPbrCore`（方向光 GGX、
 * IBL split-sum 近似）与 `src/shaders/GBufferShader.ts` 的 `fs_pbr`（material 通道打包）。
 * 用途：`tests/math/brdf.spec.ts` 的不变量验证 + `138_pbrMaterials` 页探针回读值的 CPU 参考
 * （球心 vs `directLight` 相对误差 ≤ 5%）。纯函数、无依赖（math 为叶子层）。
 *
 * 约定：
 *  - 向量 = `[x, y, z]` 元组，颜色 = `[r, g, b]` 元组；均为**线性域**（基色已做 sRGB 解码）。
 *  - `roughness` 是感知粗糙度（glTF metallicRoughness），α = roughness²（下限见 {@link PBR_MIN_ALPHA}）。
 *  - 曝光约定 **E = lightColor · π**（lightColor 已含 intensity）：白色 Lambert 正对光输出 ≈ albedo × lightColor，
 *    与旧地表曝光标定同口径（白 Lambert 正对光 = 反照率原样）。
 *  - 本文件的 "G" 是 Filament 形式的高度相关 Smith 项 `0.5 / (N·L·√((N·V)²(1−α²)+α²) + N·V·√((N·L)²(1−α²)+α²))`，
 *    即几何项 G/(4·N·L·N·V)（可见度项 V），因此 `L_o = (kD·albedo/π + D·G·F) · E · N·L` 直接成立。
 */

export type Vec3 = readonly [number, number, number];
export type Rgb = readonly [number, number, number];

/** PBR 像素在 material 通道 A 分量里的着色模型 id（0 = legacy Blinn-Phong，1 = PBR）。 */
export const PBR_SHADING_MODEL_ID = 1;
/** 非金属（电介质）的菲涅尔 F0（glTF / UE4 口径）。 */
export const PBR_DIELECTRIC_F0 = 0.04;
/**
 * 感知粗糙度下限（Filament `MIN_PERCEPTUAL_ROUGHNESS`）：α → 0 时 D 在 N·H = 1 处发散
 * （1/(π·α²)），方向光（δ 光源）下的镜面高光数值失稳；α 钉到 ≥ 0.045² 后最锐高光仍有
 * 约 2.6° 半宽。WGSL `pbrAlpha` 同式。
 */
export const PBR_MIN_PERCEPTUAL_ROUGHNESS = 0.045;
export const PBR_MIN_ALPHA = PBR_MIN_PERCEPTUAL_ROUGHNESS * PBR_MIN_PERCEPTUAL_ROUGHNESS;

const PI = Math.PI;

// ── 向量辅助（局部，不导出；调用方用 Cartesian3 时自行取 x/y/z）────────────────

function vdot(a: Vec3, b: Vec3): number { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function vcross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function vadd(a: Vec3, b: Vec3): Vec3 { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function vscale(a: Vec3, s: number): Vec3 { return [a[0] * s, a[1] * s, a[2] * s]; }
/** 零向量归一化返回零向量（不产生 NaN；WGSL 侧对应 `select` 兜底）。 */
function vnormalize(a: Vec3): Vec3 {
  const len = Math.sqrt(vdot(a, a));
  return len > 1e-12 ? [a[0] / len, a[1] / len, a[2] / len] : [0, 0, 0];
}
function vreflect(v: Vec3, n: Vec3): Vec3 { return vadd(vscale(n, -2 * vdot(n, v)), v); }
function clamp01(x: number): number { return x < 0 ? 0 : (x > 1 ? 1 : x); }
function mix(a: number, b: number, t: number): number { return a + (b - a) * t; }
function mix3(a: Rgb, b: Rgb, t: number): Rgb { return [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)]; }

// ── 微表面项 ──────────────────────────────────────────────────────────────────

/** 感知粗糙度 → GGX α（roughness²，带下限）。 */
export function pbrAlpha(roughness: number): number {
  const r = clamp01(roughness);
  return Math.max(r * r, PBR_MIN_ALPHA);
}

/**
 * GGX 法线分布项 D（Trowbridge-Reitz）：
 * D = α² / (π · ((N·H)² · (α² − 1) + 1)²)。半球积分 ∫ D · N·H dω = 1。
 */
export function ggxD(nDotH: number, alpha: number): number {
  const a2 = alpha * alpha;
  const d = nDotH * nDotH * (a2 - 1) + 1;
  return a2 / (PI * d * d);
}

/**
 * Smith 遮蔽项（单项，GGX）：G1(x) = 2x / (x + √(x²·(1−α²) + α²))。
 * 只供对账 / 反例测试（不相干形式 G1(N·L)·G1(N·V) 比高度相关形式暗）；生产路径用
 * {@link smithG}。
 */
export function smithG1(nDotX: number, alpha: number): number {
  const x = Math.max(nDotX, 0);
  return (2 * x) / (x + Math.sqrt(x * x * (1 - alpha * alpha) + alpha * alpha));
}

/**
 * 高度相关（height-correlated）Smith 遮蔽-阴影项，Filament 形式的可见度项
 * G/(4·N·L·N·V) = 0.5 / (N·L·√((N·V)²(1−α²)+α²) + N·V·√((N·L)²(1−α²)+α²))。
 * 对 (N·L, N·V) 对称（互易）。与不相干形式 G1(N·L)·G1(N·V)/(4·N·L·N·V) 相比：
 * N·L = 1 或 N·V = 1 时两式相等，两者都 < 1 时高度相关形式**严格更亮**（能量更足，Heitz 2014）。
 */
export function smithG(nDotV: number, nDotL: number, alpha: number): number {
  const a2 = alpha * alpha;
  const gv = nDotL * Math.sqrt(nDotV * nDotV * (1 - a2) + a2);
  const gl = nDotV * Math.sqrt(nDotL * nDotL * (1 - a2) + a2);
  return 0.5 / (gv + gl);
}

/** Schlick 菲涅尔（标量）：F = F0 + (1 − F0)(1 − cosθ)^5，cosθ = V·H。 */
export function fresnelSchlick(cosTheta: number, f0: number): number {
  const s = 1 - Math.min(Math.max(cosTheta, 0), 1);
  const s5 = s * s * s * s * s;
  return f0 + (1 - f0) * s5;
}

/** Schlick 菲涅尔（逐通道 F0）。 */
export function fresnelSchlickRgb(cosTheta: number, f0: Rgb): Rgb {
  return [fresnelSchlick(cosTheta, f0[0]), fresnelSchlick(cosTheta, f0[1]), fresnelSchlick(cosTheta, f0[2])];
}

/**
 * 粗糙度衰减的菲涅尔（UE4 Mobile `F_SchlickRoughness`，IBL 用）：
 * F = F0 + (max(1 − roughness, F0) − F0) · (1 − N·V)^5。
 */
export function fresnelSchlickRoughness(nDotV: number, f0: number, roughness: number): number {
  const s = 1 - Math.min(Math.max(nDotV, 0), 1);
  const s5 = s * s * s * s * s;
  return f0 + (Math.max(1 - roughness, f0) - f0) * s5;
}

/**
 * UE4 Mobile `EnvBRDFApprox`（Karis 2013）——split-sum 第二项（预积分 BRDF）的解析近似。
 * 返回 `[A, B]`：镜面 = F0 · A + B（已钳到 [0, 1]：粗糙面上 B 的原式可为 −0.002）。
 */
export function envBrdfApprox(roughness: number, nDotV: number): [number, number] {
  const r = clamp01(roughness);
  const nov = clamp01(nDotV);
  // c0 = (-1, -0.0275, -0.572, 0.022)，c1 = (1, 0.0425, 1.04, -0.04)：r.x = c0.x·r + c1.x …
  const rx = r * -1 + 1;
  const ry = r * -0.0275 + 0.0425;
  const rz = r * -0.572 + 1.04;
  const rw = r * 0.022 - 0.04;
  const a004 = Math.min(rx * rx, Math.pow(2, -9.28 * nov)) * rx + ry;
  const a = -1.04 * a004 + rz;
  const b = 1.04 * a004 + rw;
  return [clamp01(a), clamp01(b)];
}

/** 菲涅尔 F0：电介质 0.04，金属 = 线性基色。 */
export function pbrF0(albedo: Rgb, metallic: number): Rgb {
  return mix3([PBR_DIELECTRIC_F0, PBR_DIELECTRIC_F0, PBR_DIELECTRIC_F0], albedo, clamp01(metallic));
}

// ── 方向光直射（GGX）──────────────────────────────────────────────────────────

/** 方向光直射的材质参数（albedo 为**线性**基色）。 */
export interface PbrDirectParams {
  albedo: Rgb;
  metallic: number;
  roughness: number;
  /** 光色（已含 intensity；线性 RGB）。曝光约定 E = lightColor · π。 */
  lightColor: Rgb;
}

/**
 * 方向光 GGX 直射项（漫反射 + 镜面）：
 *   L_o = ((1 − F)(1 − metallic) · albedo / π + D · G · F) · (lightColor · π) · N·L
 * 其中 D = {@link ggxD}、G = {@link smithG}（高度相关可见度项）、F = {@link fresnelSchlickRgb}
 * （F0 = mix(0.04, albedo, metallic)，cosθ = V·H）。背光（N·L ≤ 0）返回 0（间接光另算）。
 * 与 WGSL `pbrDirectLight` 逐式相同。
 *
 * @param d.n 世界法线（单位）；d.v 指向相机的单位向量；d.l 指向光源的单位向量。
 */
export function directLight(p: PbrDirectParams, d: { n: Vec3; v: Vec3; l: Vec3 }): Rgb {
  const nDotL = vdot(d.n, d.l);
  if (!(nDotL > 0)) return [0, 0, 0];
  const nDotV = Math.max(vdot(d.n, d.v), 0);
  const hRaw = vadd(d.l, d.v);
  const hLen = Math.sqrt(vdot(hRaw, hRaw));
  // L ≈ −V 时半向量退化：WGSL 侧 select 兜底取 N（两边同式）
  const h = hLen > 1e-6 ? vscale(hRaw, 1 / hLen) : d.n;
  const nDotH = Math.max(vdot(d.n, h), 0);
  const vDotH = Math.max(vdot(d.v, h), 0);
  const alpha = pbrAlpha(p.roughness);
  const metallic = clamp01(p.metallic);
  const f0 = pbrF0(p.albedo, metallic);
  const D = ggxD(nDotH, alpha);
  const G = smithG(nDotV, nDotL, alpha);
  const F = fresnelSchlickRgb(vDotH, f0);
  const diffuseScale = (1 - metallic) / PI;
  const E = PI * nDotL;
  const out: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    out[c] = ((1 - F[c]) * p.albedo[c] * diffuseScale + D * G * F[c]) * p.lightColor[c] * E;
  }
  return out;
}

// ── 间接光（IBL：6 方向天空辐照 + split-sum；或半球环境光）────────────────────

/** 间接光材质参数。 */
export interface PbrIndirectParams {
  albedo: Rgb;
  metallic: number;
  roughness: number;
  /** glTF occlusion（0..1，1 = 无遮蔽）× SSAO。只乘间接光。 */
  ao?: number;
  /** 自发光（线性域；不受 ao / iblScale 影响）。 */
  emissive?: Rgb;
  /** IBL 标定系数（`scene.pbr.iblScale`；0 = 关间接光）。 */
  iblScale?: number;
}

/** hasSky（已含 AP）环境：天空辐射由 radiance(dir) 查询（WGSL = `atmAerialColor(dir, up, sunDir)`）。 */
export interface PbrIblSkyEnv {
  up: Vec3;
  sunDir: Vec3;
  radiance: (dir: Vec3) => Rgb;
}

/** 无 AP 环境：半球环境光（skyColor = lights[0].color × ambientIntensity；地面 = 0.5 × sky）。 */
export interface PbrIblAmbientEnv {
  up: Vec3;
  skyColor: Rgb;
}

/** 6 个采样方向：天顶 + 仰角 45° 四方位 + 天底（与 WGSL 同序同式）。 */
export function iblSixDirections(up: Vec3): Vec3[] {
  const ref: Vec3 = Math.abs(up[0]) > 0.9 ? [0, 1, 0] : [1, 0, 0];
  const t = vnormalize(vcross(up, ref));
  const b = vcross(up, t);
  return [
    up,
    vnormalize(vadd(up, t)),
    vnormalize(vadd(up, b)),
    vnormalize(vadd(up, vscale(t, -1))),
    vnormalize(vadd(up, vscale(b, -1))),
    vscale(up, -1),
  ];
}

/**
 * 半球平均辐亮度（≈ 辐照度 / π）：6 方向按 max(N·d, 0) 余弦加权平均。
 * 与 WGSL `pbrIrradiance6Tap` 同式（WGSL 侧把 radiance 内联为 6 次 `atmAerialColor` 调用）。
 */
export function iblIrradiance6Tap(n: Vec3, up: Vec3, radiance: (dir: Vec3) => Rgb): Rgb {
  let sumW = 0;
  const acc: [number, number, number] = [0, 0, 0];
  for (const d of iblSixDirections(up)) {
    const w = Math.max(vdot(n, d), 0);
    if (w <= 0) continue;
    const L = radiance(d);
    acc[0] += w * L[0];
    acc[1] += w * L[1];
    acc[2] += w * L[2];
    sumW += w;
  }
  if (sumW < 1e-4) return [0, 0, 0];
  return [acc[0] / sumW, acc[1] / sumW, acc[2] / sumW];
}

/**
 * hasSky 环境的间接光（WGSL `pbrIndirect` 的 `hasSky` 分支同式）：
 *  - 漫反射：kD · albedo · E_π，kD = (1 − F_SchlickRoughness(N·V, 1, r)) · (1 − metallic)；
 *  - 镜面：mix(E_π, 天空(反射方向), (1 − r)²) · (F0 · A + B)，A/B = EnvBRDFApprox；
 *  - (漫反射 + 镜面) · ao · iblScale + emissive。
 */
export function indirectLightSky(p: PbrIndirectParams, n: Vec3, v: Vec3, env: PbrIblSkyEnv): Rgb {
  const roughness = clamp01(p.roughness);
  const metallic = clamp01(p.metallic);
  const nDotV = Math.max(vdot(n, v), 0);
  const f0 = pbrF0(p.albedo, metallic);
  const irradianceOverPi = iblIrradiance6Tap(n, env.up, env.radiance);
  const kd = (1 - fresnelSchlickRoughness(nDotV, 1, roughness)) * (1 - metallic);
  const reflDir = vnormalize(vreflect(vscale(v, -1), n));
  const reflRad = env.radiance(reflDir);
  const blend = (1 - roughness) * (1 - roughness);
  const [a, b] = envBrdfApprox(roughness, nDotV);
  const ao = clamp01(p.ao ?? 1);
  const scale = ao * (p.iblScale ?? 1);
  const em = p.emissive ?? [0, 0, 0];
  const out: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const probe = mix(irradianceOverPi[c], reflRad[c], blend);
    const fr = fresnelSchlickRoughness(nDotV, f0[c], roughness);
    const spec = probe * clamp01(fr * a + b);
    const diff = kd * p.albedo[c] * irradianceOverPi[c];
    out[c] = (diff + spec) * scale + em[c];
  }
  return out;
}

/**
 * 无 AP 环境的间接光（半球环境光）：(1 − metallic)·albedo·mix(0.5·sky, sky, N·up·0.5+0.5)·ao·iblScale + emissive。
 * 向上白体（albedo = 1、metallic = 0、ao = 1、iblScale = 1、N = up）恒等于 skyColor——
 * 白时 = 旧 `albedo × ambientIntensity` 的逐值口径。
 */
export function indirectLightHemisphere(p: PbrIndirectParams, n: Vec3, env: PbrIblAmbientEnv): Rgb {
  const metallic = clamp01(p.metallic);
  const t = clamp01(vdot(n, env.up) * 0.5 + 0.5);
  const ao = clamp01(p.ao ?? 1);
  const k = (1 - metallic) * ao * (p.iblScale ?? 1);
  const em = p.emissive ?? [0, 0, 0];
  const out: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const hemi = mix(env.skyColor[c] * 0.5, env.skyColor[c], t);
    out[c] = p.albedo[c] * hemi * k + em[c];
  }
  return out;
}

// ── G-Buffer material 通道（rgba8unorm）打包 / 解包 ─────────────────────────
// R = metallic / G = roughness / B = ao / A = shadingModel id（0 = legacy Blinn-Phong，1 = PBR）。
// 清空值 (0, 0, 0, 0) 即 legacy 缺省：metallic 0、roughness 0、ao 0、id 0（AO 只在 PBR 像素被读）。
// 注：legacy 缺省语义值 = (0, 0.5, 1, 0) 见 LEGACY_MATERIAL（清空纹素的 0/0 是未写入占位，
// PBR 像素才写 material 通道——shadingModel = 0 时光照端不读其余通道）。

/** 解码后的 material 通道语义值。 */
export interface PbrMaterialValues {
  metallic: number;
  roughness: number;
  ao: number;
  /** 着色模型 id：0 = legacy Blinn-Phong，1 = PBR。 */
  shadingModel: number;
}

/** legacy 缺省材质（未走 PBR 管线的像素语义）。 */
export const LEGACY_MATERIAL: PbrMaterialValues = Object.freeze({
  metallic: 0,
  roughness: 0.5,
  ao: 1,
  shadingModel: 0,
});

/** clamp01 后量化到 8 bit：round(x · 255)。 */
export function toUnorm8(x: number): number {
  return Math.round(clamp01(x) * 255);
}

/** 打包为 rgba8unorm 的 4 个字节 `[m, r, ao, shadingModel]`（0..255）。 */
export function packMaterialRgba8(
  metallic: number,
  roughness: number,
  ao: number,
  shadingModel: number = PBR_SHADING_MODEL_ID,
): readonly [number, number, number, number] {
  return [
    toUnorm8(metallic),
    toUnorm8(roughness),
    toUnorm8(ao),
    Math.max(0, Math.min(255, Math.round(shadingModel))),
  ];
}

/** 解 rgba8unorm 的 4 个字节 `[m, r, ao, shadingModel]`（0..255）→ 语义值。 */
export function unpackMaterialRgba8(
  bytes: readonly [number, number, number, number],
): PbrMaterialValues {
  return {
    metallic: bytes[0] / 255,
    roughness: bytes[1] / 255,
    ao: bytes[2] / 255,
    shadingModel: bytes[3],
  };
}

/**
 * `fs_pbr` 写入 material RT 的浮点 vec4（rgba8unorm 量化前）：
 * `[m, r, ao, shadingModel / 255]` —— A 通道存 `id ÷ 255`，8 bit 量化后恰为 id 字节。
 */
export function encodeMaterialTexel(
  metallic: number,
  roughness: number,
  ao: number,
  shadingModel: number = PBR_SHADING_MODEL_ID,
): readonly [number, number, number, number] {
  return [
    clamp01(metallic),
    clamp01(roughness),
    clamp01(ao),
    clamp01(shadingModel / 255),
  ];
}

/** 光照端解码 material 纹素（textureLoad 读回的归一化 vec4；id = round(a · 255)）。 */
export function decodeMaterialTexel(
  texel: readonly [number, number, number, number],
): PbrMaterialValues {
  return {
    metallic: texel[0],
    roughness: texel[1],
    ao: texel[2],
    shadingModel: Math.round(texel[3] * 255),
  };
}

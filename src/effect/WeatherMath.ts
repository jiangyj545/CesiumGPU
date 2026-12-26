/**
 * WeatherMath – 雾 / 闪电 / 过渡配速纯逻辑（P2-7，对齐 weather-fog.js / weather-lightning.js；
 * W2-R8 另含云量过渡的「感知配速」：WEATHER_COVER_PACE / coverPaceWeight / coverEaseCoord / coverAtProgress；
 * W5-D1 另含雾的太阳内散射相函数 fogHenyeyGreenstein / fogDualPhase 与风平流位移 fogFlowOffsetM）。
 */
import { FOG_SCATTER_G1, FOG_SCATTER_G2, FOG_SCATTER_MIX } from '../shaders/WeatherFxShader';

/**
 * 指数距离雾因子（Cesium scene.fog 语义的归一化形式）：
 * `factor = 1 − exp(−density·dist·exp(−heightFalloff·height))`
 *
 * 高度衰减：像素海拔（米）越高雾越薄（逆温层观感）；density ∈ [0,1] 线性
 * 放大到引擎尺度（×3e-5 / 米 ≈ density=1 时 33 km 全遮蔽）。
 * 返回 [0,1)：0 = 完全清晰，→1 = 完全雾化。
 */
export function computeFogFactor(
  distanceMetres: number,
  pixelHeightMetres: number,
  density: number,
  heightFalloff: number
): number {
  const d = clamp01(density) * 3e-5;
  const f = 1 - Math.exp(-d * Math.max(0, distanceMetres) * Math.exp(-Math.max(0, heightFalloff) * pixelHeightMetres));
  return clamp01(f);
}

/**
 * 闪电包络（strike 后 t 秒）：急升（attack 线性）→ 主衰减（τ=decay）→
 * 余辉（afterglow 长尾）。峰值 = 1（调用方乘 intensity）。
 * - t < 0 → 0（未触发）
 * - t ∈ [0, attack) → t/attack
 * - t ≥ attack → 0.75·exp(−(t−attack)/decay) + 0.25·exp(−(t−attack)/afterglow)
 */
export function lightningEnvelope(
  tSinceStrike: number,
  attack = 0.02,
  decay = 0.08,
  afterglow = 0.5
): number {
  if (tSinceStrike < 0) return 0;
  if (attack <= 0) return 0;
  if (tSinceStrike < attack) return tSinceStrike / attack;
  const dt = tSinceStrike - attack;
  return 0.75 * Math.exp(-dt / decay) + 0.25 * Math.exp(-dt / afterglow);
}

/** 雾参数（FogEffect 用；构造时钳制到合法域）。 */
export interface FogParams {
  /** 0..1（0=关）。 */
  density: number;
  /** 高度衰减（1/km；0 = 不衰减）。 */
  heightFalloff: number;
  /** 雾染色（rgba，hexapod fogColor 语义）。 */
  tintColor: [number, number, number, number];
  /** 天空像素（无场景深度）的雾占比（0..1）。 */
  skyTint: number;
}

/** 闪电参数。 */
export interface LightningParams {
  /** 0..1 峰值强度。 */
  intensity: number;
  /** 闪色（hexapod flashColor 蓝白语义）。 */
  color: [number, number, number];
  /** 随机自动序列：平均间隔秒（0 = 仅手动 strike()）。 */
  meanIntervalSec: number;
  /** 双闪概率（0..1）。 */
  doubleStrikeChance: number;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** 钳制雾参数（负密度/衰减钳 0；skyTint 钳 [0,1]）。 */
export function sanitizeFogParams(p: Partial<FogParams>): FogParams {
  return {
    density: clamp01(p.density ?? 0.5),
    heightFalloff: Math.max(0, p.heightFalloff ?? 0.12),
    tintColor: p.tintColor ?? [0.78, 0.82, 0.88, 1],
    skyTint: clamp01(p.skyTint ?? 0.35),
  };
}

/** 钳制闪电参数（强度/概率钳 [0,1]；间隔钳非负）。 */
export function sanitizeLightningParams(p: Partial<LightningParams>): LightningParams {
  return {
    intensity: clamp01(p.intensity ?? 0.8),
    color: p.color ?? [0.85, 0.9, 1.0],
    meanIntervalSec: Math.max(0, p.meanIntervalSec ?? 0),
    doubleStrikeChance: clamp01(p.doubleStrikeChance ?? 0.3),
  };
}

/**
 * 能见度 → 雾消光系数的艺术系数（任务书 W1 的 0.35；「能见度距离处约 74% 雾化」）。
 * 纯观感标定，可按场景调；改动它只影响 `FogEffect.setVisibilityM` 路径（旧 density 路径不读它）。
 */
export const FOG_VISIBILITY_ART_FACTOR = 0.35;

/** 气象能见度定义里的对比度阈值常数（WMO：3.912 = ln(1/0.02)）。 */
const VISIBILITY_CONTRAST_LN = 3.912;

/**
 * 气象能见度（米）→ 体积消光系数 σ（1/米）：`σ = artFactor × 3.912 / visibilityM`。
 * 非有限 / 非正能见度回 0（无雾，安全退化）；非法 `artFactor` 回默认 0.35。
 */
export function fogExtinctionFromVisibility(
  visibilityM: number,
  artFactor: number = FOG_VISIBILITY_ART_FACTOR,
): number {
  if (typeof visibilityM !== 'number' || !Number.isFinite(visibilityM) || visibilityM <= 0) return 0;
  const art = typeof artFactor === 'number' && Number.isFinite(artFactor) && artFactor > 0
    ? artFactor : FOG_VISIBILITY_ART_FACTOR;
  return (art * VISIBILITY_CONTRAST_LN) / visibilityM;
}

/** 归一化 ECEF 位置处的局部 ENU 正交单位基（三轴均为 ECEF 分量）。 */
export interface WeatherEnuBasis {
  /** 东：`ẑ × up` 归一化（极点退化时取 +x）。 */
  east: [number, number, number];
  /** 北：`up × east`。 */
  north: [number, number, number];
  /** 天：位置归一化（球面法向 ≈ 大地法向；位置为零向量时取 +z）。 */
  up: [number, number, number];
}

/**
 * 归一化 ECEF 位置（引擎世界空间，z 为极轴）→ 局部东北天基。
 * 纯函数；`Weather` 的世界风模式与 `WeatherSystem` 的云风向换算共用这一份，保证雨雪与云同向。
 */
export function enuBasisFromNormalizedEcef(x: number, y: number, z: number): WeatherEnuBasis {
  let gx = x, gy = y, gz = z;
  const gm = Math.hypot(gx, gy, gz);
  if (!(gm > 1e-12)) { gx = 0; gy = 0; gz = 1; } else { gx /= gm; gy /= gm; gz /= gm; }
  let ex = -gy, ey = gx, ez = 0;
  const em = Math.hypot(ex, ey);
  if (!(em > 1e-12)) { ex = 1; ey = 0; ez = 0; } else { ex /= em; ey /= em; }
  return {
    east: [ex, ey, ez],
    north: [gy * ez - gz * ey, gz * ex - gx * ez, gx * ey - gy * ex],
    up: [gx, gy, gz],
  };
}

/**
 * 能见度驱动的雾（Beer-Lambert）纯函数：`factor = 1 − exp(−σ·dist)`，σ 见
 * {@link fogExtinctionFromVisibility}；`dist`（米）非正 → 0。与 `WeatherFxShader.fs_fog`
 * 的能见度分支同式（单测拿它对照单调性 / 值域）。
 */
export function computeVisibilityFogFactor(
  distanceMetres: number,
  visibilityM: number,
  artFactor: number = FOG_VISIBILITY_ART_FACTOR,
): number {
  const sigma = fogExtinctionFromVisibility(visibilityM, artFactor);
  const d = Number.isFinite(distanceMetres) ? Math.max(0, distanceMetres) : 0;
  return clamp01(1 - Math.exp(-sigma * d));
}

// ── W1-R1：天气系统（WeatherSystem）的雾标定模型（纯函数，全部可单测）──────────────────
//
// 大白话：气象「能见度」只是一个刻度，直接拿它算浓淡会让中等阴天的雾比实际观感重得多；
// 这里按检查实测标定出一条「能见度 → 消光系数 σ」的曲线（能见度低时另有一段浓雾区），
// 再把雾色压暗到屏幕显示域、给雾量封顶、按海拔让雾沉在低处。

/** 天气雾的能见度 → σ 艺术系数（R1 标定；任务书 0.10–0.13 档）。 */
export const WEATHER_FOG_ART_FACTOR = 0.13;
/**
 * σ(V) 的能见度幂指数：σ ∝ V^(EXP − 1) = V^−0.4。0.43 时雷暴（V=2000）σ 过大，远山带被 maxOpacity
 * 封顶成平色（离线仿真 farBand std 4.86 < 5.5 门槛）；0.60 时 clear 1.27e-5 / overcast 2.06e-5 /
 * rain 2.92e-5 / thunderstorm 4.21e-5（仍随能见度严格单调递减），雷暴远山 std 回升到 ~7.5。
 */
export const WEATHER_FOG_VISIBILITY_EXP = 0.60;
/** σ(V) 归一化参考能见度（米）= 晴天预设的能见度。 */
export const WEATHER_FOG_VISIBILITY_REF_M = 40000;
/**
 * 浓雾区（能见度 ≤ 500 m）σ 的起点系数：σ = MIST_START × 3.912 / V。
 * R2 实测：0.83 时雾预设 σ(300)=1.082e-2/m → 远眺/中景整片白墙（远山带 std 0.425）；0.10 时
 * σ(300)=1.30e-3/m（配合相对谷底的高度层 H=100 m 与 maxOpacity 0.84：仿真地面 97.7 介于阴 79.1 与晴 110.2，
 * 远山带 std 17.6、近处山脊 std 14.5 —— 谷底雾浓、山脊出雾的层次）。
 */
export const WEATHER_FOG_MIST_START = 0.10;
/** 浓雾区权重 smoothstep 的高 / 低能见度端点（米）：≥ 1600 m → 0，≤ 500 m → 1。 */
export const WEATHER_FOG_MIST_HI_M = 1600;
export const WEATHER_FOG_MIST_LO_M = 500;
/** 雾色从「晴空天色」切到「状态雾色」的 σ 终点对应的能见度（米）：≤ 阴（12000 m）即完全用状态雾色。 */
export const WEATHER_FOG_TINT_END_M = 12000;
/** 雾色在高湿浓雾区的额外压暗（0..1）：`kf = amb × (1 − MIST_DARK·mist)`，让雾景有可辨山脊剪影。 */
export const WEATHER_FOG_MIST_DARK = 0.62;
/** 雾层标高（米）：雾预设相对谷底参考高度（fogFloorAltM）的指数衰减尺度（谷底浓、山脊出雾）。 */
export const WEATHER_FOG_LAYER_M = 100;
/** 雷暴的雨幕高度层尺度（米）：让低处谷地被雨雾盖住、近处高脊保留地形明暗（R2 底部带 std 1.35 → ~3.5）。 */
export const WEATHER_FOG_STORM_LAYER_M = 350;
/** 雷暴高度层随闪电频率（次/分）渐入：heavyRain 0.5 → 0；thunderstorm 12 → 1。 */
export const WEATHER_FOG_STORM_LIGHTNING_LO = 0.5;
export const WEATHER_FOG_STORM_LIGHTNING_HI = 4.0;
/** 雪预设的高度衰减尺度（米）。 */
export const WEATHER_FOG_SNOW_LAYER_M = 800;
/**
 * W1-R1-R3：高度层从「均匀雾（H=0）」连续渐入到「分层雾（H 足够大）」的过渡带宽（米）。
 * 直接在 H=0 处开关分层会让 H→0+ 的 σ_local≈0（高机位下薄层几乎无雾）与 H=0 的 σ_local=σ 不等价 →
 * 过渡末段雾幕瞬间打开 / 关闭（R3 实测末秒帧差 2.33×、改目标单帧骤暗 24）。用权重
 * `w = smoothstep(0, WEATHER_FOG_LAYER_FADE_M, H)` 在 σ_uniform 与 σ_layered 间混合：H=0 → 精确均匀。
 */
export const WEATHER_FOG_LAYER_FADE_M = 30;
/** 天空雾量随仰角衰减的 e 折仰角 E0（弧度）= 10°。 */
export const WEATHER_FOG_SKY_E0_RAD = Math.PI / 18;

/** 通用 smoothstep（e0 > e1 时端点反转：x ≤ e1 → 1，x ≥ e0 → 0）。 */
function smoothstepRange(e0: number, e1: number, x: number): number {
  if (e0 === e1) return x < e0 ? 0 : 1;
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

/** 线性光 → sRGB 显示值（IEC 61966-2-1 分段传递函数）；输入钳到 [0,1]，非正 / NaN → 0。 */
export function linearToSrgb(c: number): number {
  if (!(c > 0)) return 0;
  if (c >= 1) return 1;
  return c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

/**
 * 天空像素的雾占比（能见度模式新公式）：`skyVeil × (1 − (1 − mist)·0.75·(1 − exp(−elev / E0)))`。
 * - `elevRad`：视线与大地法向的夹角（弧度）；负值（地平线以下的无几何天空）按 0 处理，上限 π/2；
 * - `mist = 0`（阴 / 雨 / 雪…）：等价于 `skyVeil × (0.25 + 0.75·exp(−elev/E0))` —— elev = 0 → `skyVeil`，
 *   elev = 90° → `skyVeil × 0.25`（头顶只剩 1/4 薄霭）；
 * - `mist = 1`（雾 / 暴雪）：仰角衰减消失 → 头顶也是 `skyVeil`（近地视角不再从头顶露出蓝天）；
 * - `skyVeil` 钳到 [0,1]；`e0Rad` 非正 / 非有限回默认 {@link WEATHER_FOG_SKY_E0_RAD}；`mist` 钳 [0,1]。
 */
export function fogSkyVeil(elevRad: number, skyVeil: number, e0Rad: number = WEATHER_FOG_SKY_E0_RAD, mist: number = 0): number {
  const v = typeof skyVeil === 'number' && Number.isFinite(skyVeil) ? clamp01(skyVeil) : 0;
  const elev = typeof elevRad === 'number' && Number.isFinite(elevRad) ? Math.min(Math.PI / 2, Math.max(0, elevRad)) : 0;
  const e0 = typeof e0Rad === 'number' && Number.isFinite(e0Rad) && e0Rad > 0 ? e0Rad : WEATHER_FOG_SKY_E0_RAD;
  const m = typeof mist === 'number' && Number.isFinite(mist) ? clamp01(mist) : 0;
  return clamp01(v * (1 - (1 - m) * 0.75 * (1 - Math.exp(-elev / e0))));
}

/**
 * 相对参考高度 `floorAltM` 的指数高度雾层「等效消光系数」（1/米）：
 * 密度剖面 `σ(h) = σ·exp(−max(h − floorAltM, 0) / H)`（参考高度及以下恒为 σ，雾沉在谷底；往上按 H 衰减）。
 * 沿视线从相机海拔 `hCamera` 到像素海拔 `hPixel` 积分后除以路径长度得到可直接乘距离的 `σ_eff`：
 * `G(h) = h ≤ floor ? h : floor + H·(1 − exp(−(h − floor)/H))`，`σ_eff = σ·(G(hPixel) − G(hCamera)) / (hPixel − hCamera)`；
 * `hPixel = hCamera` → `σ·exp(−max(hCamera − floor, 0)/H)`。
 * - `H ≤ 0`（缺省 = 关）→ 原样返回 `σ`；
 * - `floorAltM = 0` 时分层项退化为旧的「相对椭球面」绝对海拔公式；`floorAltM` 缺省 0；
 * - W1-R1-R3 连续端点：`σ_eff = lerp(σ, σ_layered, smoothstep(0, WEATHER_FOG_LAYER_FADE_M, H))` —— H=0 精确等于
 *   均匀雾，H 从 0 连续长起时分层雾平滑接管（H ≥ 30 m 即纯分层；雾 100 / 雷暴 350 / 雪 800 均在其上）。
 * 与 `WeatherFxShader.fs_fog` 能见度分支的 `layerH` 段同式（`tau = σ_eff·dist`，海拔用几何椭球高度）。
 */
export function applyHeightFalloff(sigma: number, hPixel: number, hCamera: number, heightScaleM: number, floorAltM: number = 0): number {
  if (typeof sigma !== 'number' || !Number.isFinite(sigma) || sigma <= 0) return 0;
  if (typeof heightScaleM !== 'number' || !Number.isFinite(heightScaleM) || heightScaleM <= 0) return sigma;
  if (!Number.isFinite(hPixel) || !Number.isFinite(hCamera)) return sigma;
  const H = heightScaleM;
  const F = typeof floorAltM === 'number' && Number.isFinite(floorAltM) ? floorAltM : 0;
  const dh = hPixel - hCamera;
  let s: number;
  if (Math.abs(dh) < 1) {
    s = sigma * Math.exp(-Math.max(hCamera - F, 0) / H);
  } else if (hPixel > F && hCamera > F) {
    // 两端都在参考高度之上：直接用指数差，避免 G(h)=F+H(1−e^…) 在 h/H 很大时 50−50 相消成 0（f64 / f32 同病）。
    s = (sigma * H * (Math.exp(-(hCamera - F) / H) - Math.exp(-(hPixel - F) / H))) / dh;
  } else if (hPixel <= F && hCamera <= F) {
    s = sigma; // 两端都在参考高度及以下：密度恒 1
  } else {
    // 一端在参考高度以上、一端在及以下（混合段）：直接用 G 差（至少一端贴近 F，G 量级小，无 50−50 相消问题）。
    const g = (h: number): number => (h <= F ? h : F + H * (1 - Math.exp(-(h - F) / H)));
    s = (sigma * (g(hPixel) - g(hCamera))) / dh;
  }
  if (!(s > 0)) s = 0;
  // 连续端点：H=0 → 均匀 σ；H 在 (0, FADE) 内按 smoothstep 混合；H ≥ FADE → 纯分层。
  // 用 `σ·(1−w) + s·w`（与 WGSL mix 同构）：w=1 时不会因 `σ + (s − σ)` 的相消把极小的 s（如 1e-26）吞成 0。
  const w = smoothstepRange(0, WEATHER_FOG_LAYER_FADE_M, H);
  return sigma * (1 - w) + s * w;
}

/** 一个端点雾场（W1-R1-R4）：`sigma` 消光系数（1/米），`heightM` 高度层尺度（0 = 均匀场；>0 = 分层场），
 * `floorAltM` 参考海拔。过渡不对 σ/H 做参数插值，而是对**像素雾场**按端点权重线性混合。 */
export interface FogField {
  sigma: number;
  heightM: number;
  floorAltM: number;
}
/** 带权重的端点雾场（权重之和 = 1；逐像素 `σ_local = Σ w_i·σ_field_i`，着色器同式）。 */
export interface WeightedFogField extends FogField {
  weight: number;
}

/**
 * 单个端点场在某像素的局部消光系数（1/米）—— 与 `WeatherFxShader.fogFieldSigma` 同式：
 * - `heightM ≤ 0`：均匀场，恒为 `sigma`（不存在 H→0+ 极限问题：均匀场从不进入分层公式）；
 * - `heightM > 0`：分层场 `σ(h)=σ·exp(−max(h−floor,0)/H)` 沿视线的等效 σ：
 *   两端在 floor 之上走指数差（防相消），两端在 floor 及以下 → σ，同高 → σ·exp(−max(hCam−floor,0)/H)。
 * 返回非负有限数（非有限输入按 0 / 均匀处理）。
 */
export function fogFieldSigmaAt(field: FogField, hPix: number, hCam: number): number {
  const sigma = typeof field?.sigma === 'number' && Number.isFinite(field.sigma) && field.sigma > 0 ? field.sigma : 0;
  if (sigma <= 0) return 0;
  const H = typeof field.heightM === 'number' && Number.isFinite(field.heightM) && field.heightM > 0 ? field.heightM : 0;
  if (H <= 0) return sigma;
  if (!Number.isFinite(hPix) || !Number.isFinite(hCam)) return sigma;
  const F = typeof field.floorAltM === 'number' && Number.isFinite(field.floorAltM) ? field.floorAltM : 0;
  const dh = hPix - hCam;
  let s: number;
  if (Math.abs(dh) < 1) {
    s = sigma * Math.exp(-Math.max(hCam - F, 0) / H);
  } else if (hPix > F && hCam > F) {
    s = (sigma * H * (Math.exp(-(hCam - F) / H) - Math.exp(-(hPix - F) / H))) / dh;
  } else if (hPix <= F && hCam <= F) {
    s = sigma;
  } else {
    const g = (h: number): number => (h <= F ? h : F + H * (1 - Math.exp(-(h - F) / H)));
    s = (sigma * (g(hPix) - g(hCam))) / dh;
  }
  return s > 0 ? s : 0;
}

/**
 * 端点雾场线性混合（W1-R1-R4）：`σ_local(hPix,hCam) = Σ w_i·fogFieldSigmaAt(field_i) / Σ w_i`。
 * 对三角形权重 `(1−tr, tr)` 每个像素都是 tr 的线性函数 → 过渡中逐像素 σ 单调、速率恒定，无过冲 / 无开关跳变。
 * 权重非正 / 非有限的项忽略；总权重 ≤ 0 → 0。
 */
export function blendFogFields(fields: readonly WeightedFogField[], hPix: number, hCam: number): number {
  let sum = 0, wSum = 0;
  if (!Array.isArray(fields)) return 0;
  for (const f of fields) {
    if (!f) continue;
    const w = typeof f.weight === 'number' && Number.isFinite(f.weight) && f.weight > 0 ? f.weight : 0;
    if (w <= 0) continue;
    sum += w * fogFieldSigmaAt(f, hPix, hCam);
    wSum += w;
  }
  return wSum > 0 ? sum / wSum : 0;
}

/** 浓雾区权重 0..1：能见度 ≥ 1600 m → 0，≤ 500 m → 1（中间 smoothstep）。 */
export function weatherFogMist(visibilityM: number): number {
  const v = typeof visibilityM === 'number' && Number.isFinite(visibilityM) ? visibilityM : WEATHER_FOG_MIST_HI_M;
  return smoothstepRange(WEATHER_FOG_MIST_HI_M, WEATHER_FOG_MIST_LO_M, v);
}

/**
 * 天气雾的消光系数 σ（1/米）：
 * `σ = lerp(art·(V/Vref)^EXP·3.912/V, 0.83·3.912/V, mist(V))`，`mist` 见 {@link weatherFogMist}；
 * `EXP = WEATHER_FOG_VISIBILITY_EXP = 0.60`。对所有 V > 0 严格随 V 增大而减小（能见度越低雾越浓）；
 * V 非有限 / 非正 → 0。
 */
export function weatherFogSigma(visibilityM: number, artFactor: number = WEATHER_FOG_ART_FACTOR): number {
  if (typeof visibilityM !== 'number' || !Number.isFinite(visibilityM) || visibilityM <= 0) return 0;
  const art = typeof artFactor === 'number' && Number.isFinite(artFactor) && artFactor > 0 ? artFactor : WEATHER_FOG_ART_FACTOR;
  const rel = visibilityM / WEATHER_FOG_VISIBILITY_REF_M;
  const base = (art * Math.pow(rel, WEATHER_FOG_VISIBILITY_EXP) * VISIBILITY_CONTRAST_LN) / visibilityM;
  const sigMist = (WEATHER_FOG_MIST_START * VISIBILITY_CONTRAST_LN) / visibilityM;
  const mist = weatherFogMist(visibilityM);
  return base + (sigMist - base) * mist;
}

/**
 * 雾色（线性光）的亮度系数 `kf`，两段按浓雾区权重 `mist` 平滑混合：
 * - 非浓雾区（mist = 0）：`ambientScale`（R1 仿真标定：阴 / 雨 / 雷暴的雾色 = fogColor × 天光倍率，最暗，
 *   地面亮度顺序 晴 > 阴 > 雨 > 雷暴 才成立）；
 * - 浓雾区（mist = 1：雾 / 暴雪）：`0.30 + 0.70·ambientScale`（任务书 F3 系数 —— 雾 / 暴雪应是亮灰白的湿雾
 *   而不是深灰；FogEffect 在线性 HDR 场景域混合，之后由 postProcess 统一曝光 + ACES + gamma，亮雾 + 封顶 +
 *   高度层既有剪影层次，又让雾景地面亮度介于阴与晴之间）。
 * 两段在 mist ∈ (0,1)（能见度 500–1600 m）连续过渡：`lerp(amb·(1 − MIST_DARK·mist), 0.30 + 0.70·amb, mist)`。
 */
export function weatherFogTintFactor(ambientScale: number, mist: number): number {
  const amb = typeof ambientScale === 'number' && Number.isFinite(ambientScale) ? Math.max(0, ambientScale) : 0;
  const m = typeof mist === 'number' && Number.isFinite(mist) ? clamp01(mist) : 0;
  const murky = amb * (1 - WEATHER_FOG_MIST_DARK * m);
  const bright = 0.30 + 0.70 * amb;
  return murky + (bright - murky) * m;
}

/**
 * 状态的高度衰减尺度 H（米）：浓雾区 → 雾层标高（100）；雪强 → 雪层标高（800）；
 * 雷暴（lightningPerMin 0.5→4 渐入）→ 雨幕层标高（350）。取最大者；全 0 = 关。
 */
export function weatherFogHeightLayerM(snowIntensity: number, mist: number, lightningPerMin: number = 0): number {
  const sn = typeof snowIntensity === 'number' && Number.isFinite(snowIntensity) ? snowIntensity : 0;
  const m = typeof mist === 'number' && Number.isFinite(mist) ? clamp01(mist) : 0;
  const li = typeof lightningPerMin === 'number' && Number.isFinite(lightningPerMin) ? lightningPerMin : 0;
  return Math.max(
    WEATHER_FOG_LAYER_M * m,
    WEATHER_FOG_SNOW_LAYER_M * smoothstepRange(0.2, 0.6, sn),
    WEATHER_FOG_STORM_LAYER_M * smoothstepRange(WEATHER_FOG_STORM_LIGHTNING_LO, WEATHER_FOG_STORM_LIGHTNING_HI, li),
  );
}

/**
 * 云量过渡配速（W2-R8）：w(c) = 云量 c 处「相对画面变化速率」（> 1 放慢、< 1 加快），供 {@link coverAtProgress} 用。
 * 背景（主会话 R7 过渡密采，逐 ~0.19 s 截天空带算相邻帧 MAD）：8 s 过渡里 cloudCover 线性推进时，画面变化集中在
 * 云量 0.64 → 0.90 的云盖成形带（体积云的云盖权重 `deckW` 从 0 连续升到 1、整片天空明暗翻转），稀疏积云段变化反而慢
 * —— clear → rain 相邻帧 MAD 最大 ÷ 全中位 2.64、1 s 抽样比 2.48（验收 ≤ 2）。只给云量配速（其余字段线性）：
 * 让云量在云盖成形带里走得慢、在稀疏段走得快，画面变化速率就摊平。
 * 三段：`low`（云量 < rise[0]：稀疏积云长大，加快）、`mid`（rise[1]..deckIn[0]：积云变密，保持自然配速附近）、
 * `deck`（deckIn[1]..deckOut[0]：云盖成形带，放慢到 1/deck）；带间 smoothstep（rise / deckIn / deckOut）。
 * R8b → R8c（终态）：`deck` 2.10 → 2.90 → 3.40 —— R8 实测（deck 2.10）clear → rain / clear → overcast 的「相邻帧 MAD 最大 ÷ 全中位」
 * = 1.51 / 1.59（检查方的「尖峰比」口径，验收 ≤ 1.5）压线 / 略超；R8b（deck 2.90）实测 1.39 / 1.33 / 1.39 全进线但最紧项只余 ~7%，
 * 且三组峰值都落在云盖带起点（云量 ≈ 0.66 合拢处）→ 再放慢一档到 3.40 留余量（再大收益递减：该处有约 4.7 的、与云量配速无关的底：
 * 暗度 / 雾 / 光 / 雨等线性参数的变化）。`low` / `mid` 与三条带不动。
 */
export const WEATHER_COVER_PACE = Object.freeze({
  /** 云量 < rise[0] 的配速（< 1 加快）。 */
  low: 0.55,
  /** rise[1]..deckIn[0] 的配速（积云变密）。 */
  mid: 0.90,
  /** deckIn[1]..deckOut[0] 的配速（> 1 放慢；≈ 体积云 deckW 过渡带 0.64 → 0.90 内收）。 */
  deck: 3.40,
  /** low → mid 的 smoothstep 带 [起, 止]（云量）。 */
  rise: Object.freeze([0.34, 0.44] as const),
  /** mid → deck 的 smoothstep 带。 */
  deckIn: Object.freeze([0.615, 0.665] as const),
  /** deck → mid 的 smoothstep 带。 */
  deckOut: Object.freeze([0.86, 0.895] as const),
});

/** 非有限 / 非数 → 0，并钳到 [0, 1]（云量归一）。 */
function normCover(v: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? clamp01(v) : 0;
}

/**
 * 云量 c 处的配速 w(c)（见 {@link WEATHER_COVER_PACE}）：c 先钳到 [0, 1]，非有限按 0。
 * `w(c) = low + (mid − low)·sstep(rise, c) + (deck − mid)·sstep(deckIn, c)·(1 − sstep(deckOut, c))`，恒 > 0（≥ 0.55）。
 */
export function coverPaceWeight(coverage: number): number {
  const c = normCover(coverage);
  const P = WEATHER_COVER_PACE;
  const deck = smoothstepRange(P.deckIn[0], P.deckIn[1], c) * (1 - smoothstepRange(P.deckOut[0], P.deckOut[1], c));
  return P.low + (P.mid - P.low) * smoothstepRange(P.rise[0], P.rise[1], c) + (P.deck - P.mid) * deck;
}

/** 累积表单元数（T(c) = ∫₀^c w 的节点：等宽 N 格，每格 8 子步复合 Simpson 积分）。 */
const COVER_EASE_N = 1024;
const COVER_EASE_SUB = 8;
/** 节点表：COVER_EASE_T[k] = T(k / N)（COVER_EASE_T[0] = 0，严格递增）。模块加载时预算一次。 */
const COVER_EASE_T: Float64Array = buildCoverEaseTable();

function buildCoverEaseTable(): Float64Array {
  const n = COVER_EASE_N, m = COVER_EASE_SUB;
  const h = 1 / n, hs = h / m;
  const t = new Float64Array(n + 1);
  for (let k = 0; k < n; k++) {
    let acc = 0;
    const a = k * h;
    for (let j = 0; j < m; j++) {
      const x0 = a + j * hs;
      acc += (hs / 6) * (coverPaceWeight(x0) + 4 * coverPaceWeight(x0 + hs / 2) + coverPaceWeight(x0 + hs));
    }
    t[k + 1] = t[k] + acc;
  }
  return t;
}

/**
 * 云量 → 配速坐标 T(c) = ∫₀^c w（单调递增整数；供 {@link coverAtProgress} 的逆变换用）。
 * c 先钳到 [0, 1]，非有限按 0；在 N = 1024 的累积表内线性插值。T 严格递增（w ≥ low = 0.55）。
 */
export function coverEaseCoord(coverage: number): number {
  const c = normCover(coverage);
  const x = c * COVER_EASE_N;
  const k = Math.min(COVER_EASE_N - 1, Math.floor(x));
  const t0 = COVER_EASE_T[k], t1 = COVER_EASE_T[k + 1];
  return t0 + (t1 - t0) * (x - k);
}

/** T 的反函数（表内二分 + 单元内线性插值）；输入先钳到 [T(0), T(1)]。 */
function coverFromEase(tau: number): number {
  if (tau <= COVER_EASE_T[0]) return 0;
  if (tau >= COVER_EASE_T[COVER_EASE_N]) return 1;
  let lo = 0, hi = COVER_EASE_N;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (COVER_EASE_T[mid] <= tau) lo = mid; else hi = mid;
  }
  const f = (tau - COVER_EASE_T[lo]) / (COVER_EASE_T[hi] - COVER_EASE_T[lo]);
  return (lo + f) / COVER_EASE_N;
}

/**
 * 云量按感知配速推进（W2-R8）：过渡进度 p ∈ [0, 1] 处的云量 = T⁻¹(T(from) + (T(to) − T(from))·p)。
 * 端点精确：p ≤ 0 → from（钳 0..1）、p ≥ 1 → to、from === to → from；p 非有限按 0；from / to 非有限按 0（并钳 0..1）。
 * T 严格递增 → 结果随 p 单调（from < to 时不降、from > to 时不升）、无 NaN。
 */
export function coverAtProgress(fromCover: number, toCover: number, p: number): number {
  const a = normCover(fromCover), b = normCover(toCover);
  const k = typeof p === 'number' && Number.isFinite(p) ? p : 0;
  if (k <= 0) return a;
  if (k >= 1 || a === b) return b;
  const c = coverFromEase(coverEaseCoord(a) + (coverEaseCoord(b) - coverEaseCoord(a)) * k);
  return a < b ? Math.min(b, Math.max(a, c)) : Math.max(b, Math.min(a, c));
}

// ── W5-D1：雾的太阳内散射相函数 + 风平流位移（纯函数；与 WeatherFxShader.fogHg / fogDualPhase / fogFlowMul 同式）──

/**
 * Henyey-Greenstein 相函数（1/(4π) 归一；与 `WeatherFxShader.fogHg` / 体积云 `vcHg` 同式）：
 * `HG(cosθ; g) = (1 − g²) / (4π·max(1 + g² − 2g·cosθ, 1e-4)^1.5)`。
 * - g = 0 → 恒 1/(4π)（各向同性）；g > 0 前向峰（朝太阳看更亮）、g < 0 后向峰；
 * - 对称性按 HG 定义：`HG(−cosθ; g) = HG(cosθ; −g)`（g = 0 时对 cos 偶对称）；
 * - 非有限 cosθ 按 0；cosθ 钳 [−1, 1]；g 钳到 [−0.999, 0.999]（±1 是奇异点），非有限 g 按 0。
 */
export function fogHenyeyGreenstein(cosTheta: number, g: number): number {
  const c0 = typeof cosTheta === 'number' && Number.isFinite(cosTheta) ? cosTheta : 0;
  const c = c0 < -1 ? -1 : c0 > 1 ? 1 : c0;
  const g0 = typeof g === 'number' && Number.isFinite(g) ? g : 0;
  const gg = g0 < -0.999 ? -0.999 : g0 > 0.999 ? 0.999 : g0;
  const g2 = gg * gg;
  const denom = Math.pow(Math.max(1 + g2 - 2 * gg * c, 1e-4), 1.5);
  return (1 - g2) / (4 * Math.PI * denom);
}

/**
 * 双叶 Henyey-Greenstein（雾的太阳内散射口径；与体积云 `vcDualPhase` 同式同常数）：
 * `mix(HG(cosθ, g1), HG(cosθ, g2), mix)`，缺省 g1 = {@link FOG_SCATTER_G1}（0.6）/ g2 = {@link FOG_SCATTER_G2}（−0.3）/
 * mix = {@link FOG_SCATTER_MIX}（0.25）。归一 1/(4π)（球面积分 = 1，均值 1/(4π)）；乘 {@link FOG_SCATTER_PHASE_NORM} = 4π 后
 * 各向同性 = 1、前向峰 ≈ 7.604、侧向 ≈ 0.503、后向 ≈ 0.780。mix 非有限按缺省 0.25，越界钳 [0, 1]。
 * 性质：`fogDualPhase(−cos; g1, g2, m) = fogDualPhase(cos; −g1, −g2, m)`；前向（cos = 1）> 后向（cos = −1）。
 */
export function fogDualPhase(
  cosTheta: number,
  g1: number = FOG_SCATTER_G1,
  g2: number = FOG_SCATTER_G2,
  mix: number = FOG_SCATTER_MIX,
): number {
  const m0 = typeof mix === 'number' && Number.isFinite(mix) ? mix : FOG_SCATTER_MIX;
  const m = m0 < 0 ? 0 : m0 > 1 ? 1 : m0;
  return fogHenyeyGreenstein(cosTheta, g1) * (1 - m) + fogHenyeyGreenstein(cosTheta, g2) * m;
}

/** 风平流位移（米；局部 ENU 切平面的东 / 北分量）。 */
export interface FogFlowOffsetM {
  eastM: number;
  northM: number;
}

/**
 * 风平流位移（W5-D1）：`windDirDeg` = 风吹向的方位角（真北 = 0°、顺时针：东 = 90°、南 = 180°、西 = 270°），
 * `windSpeedMs` 风速（米/秒），`timeSec` 累计时间（秒）。返回位移的东 / 北分量（米）：
 * `eastM = v·t·sin(dir)`，`northM = v·t·cos(dir)`，其中 `v·t = max(speed, 0) · max(time, 0)`。
 * - 时间单调：位移大小 = |v|·t 随 timeSec 单调不减（负时间按 0；负风速 / 非有限输入按 0）；
 *   固定风向下两分量各自单调；匀速（Δt 内位移增量恒为 v·Δt）；`timeSec = 0` / 风速 0 → `{ eastM: 0, northM: 0 }`。
 * - 与 WGSL `fogFlowMul` 配套：采样点 = 世界 ECEF 米坐标 − east·eastM − north·northM → 噪声图案以风速沿吹向平移。
 */
export function fogFlowOffsetM(windDirDeg: number, windSpeedMs: number, timeSec: number): FogFlowOffsetM {
  const dirRad = (typeof windDirDeg === 'number' && Number.isFinite(windDirDeg) ? windDirDeg : 0) * (Math.PI / 180);
  const spd = typeof windSpeedMs === 'number' && Number.isFinite(windSpeedMs) && windSpeedMs > 0 ? windSpeedMs : 0;
  const t = typeof timeSec === 'number' && Number.isFinite(timeSec) && timeSec > 0 ? timeSec : 0;
  const d = spd * t;
  return { eastM: d * Math.sin(dirRad), northM: d * Math.cos(dirRad) };
}

/**
 * PostProcessConfig - 后处理配置类型 + 纯函数校验/夹取（P2）。
 *
 * 纯逻辑无 GPU 依赖 —— bloomConfig.spec.ts 直接驱动本文件。
 * 约定：非法值（NaN / 负数 / 越界）不抛异常打崩渲染循环，而是
 * 夹取到合法域并返回告警列表（validatePostProcessConfig），调用方
 * （示例 UI / 调试面板）可据此显示"参数已重置"。
 */

export type ToneMappingMode = 'none' | 'reinhard' | 'aces';

export interface BloomParams {
  /** bloom 总开关（独立于后处理 enabled 总开关）。 */
  enabled: boolean;
  /** 亮度阈值（线性域）。高于它的像素才进入 bloom。 */
  threshold: number;
  /** soft-knee 宽度（0 = 硬阈值，1 = 最宽过渡）。 */
  knee: number;
  /** bloom 叠加强度。 */
  intensity: number;
  /** 金字塔级数，夹取到 [4, 6]。 */
  levels: number;
}

export interface LensFlareParams {
  enabled: boolean;
  intensity: number;
  /** ghost 光斑数量，夹取到 [4, 8]。 */
  ghosts: number;
  /** 镜头污渍纹理；null = 使用程序化默认 dirt。 */
  dirtTexture: GPUTexture | null;
}

/** god rays 屏幕空间光柱参数（Track G）。 */
export interface GodRaysParams {
  /** 光柱总开关（独立于后处理 enabled 总开关；默认 false 零回归）。 */
  enabled: boolean;
  /** 光柱叠加强度。 */
  intensity: number;
  /** march 每步衰减（≈0.96，越接近 1 光束越长）。 */
  decay: number;
  /** 路径长度倍率（≈0.9）。 */
  density: number;
  /** 单样本权重（≈0.45）。 */
  weight: number;
  /** HDR 亮度阈值：只把超亮像素当光源（T5 线性域下默认 1.0）。 */
  threshold: number;
  /** 光柱染色（线性 RGB，暖色默认）。 */
  tint: [number, number, number];
  /**
   * 高光软限幅系数 k（波 F-B，**可选**——缺省 / `undefined` = 0 = 关闭软限幅 = 旧直加
   * 逐位零回归；旧 `GodRaysParams` / `PostProcessConfig` 字面量不带本字段仍类型兼容）。
   * >0 时 Composite 把光束叠加项按 `g' = g / (1 + k·luma(g))` 压缩——色相与相对层次保留，
   * 亮部（白/中性灰）单通道上界 ≈ 1/k，饱和单色上界 1/(w_c·k)（w_c = Rec.709 亮度权重）。
   * 合法域 [0, 8]（sanitize 夹取；NaN / 非有限 → 0）。
   */
  softLimit?: number;
}

/** FXAA 屏幕空间抗锯齿参数（2026-12-06 接入 PostProcessManager：ToneMapping → 中间 RT → FxaaPass → swapChain）。 */
export interface FxaaParams {
  /** FXAA 总开关（独立于后处理 enabled 总开关；默认 false —— execute 链零变化零回归）。 */
  enabled: boolean;
  /** 子像素混合量 0–1（0 = 只做边缘检测不混合）。 */
  subpixMix: number;
  /** 边缘绝对阈值（luma 差，0–1）。 */
  contrastThreshold: number;
  /** 边缘相对阈值（× 局部最大 luma，0–1）。 */
  relativeThreshold: number;
}

export interface PostProcessConfig {
  /** 总开关。false 时 Scene 走旧 swapChain 直渲路径（零回归约束）。 */
  enabled: boolean;
  bloom: BloomParams;
  lensFlare: LensFlareParams;
  godRays: GodRaysParams;
  toneMapping: ToneMappingMode;
  /**
   * 曝光系数（F 清单包 E6，2026-12-06）：色调映射前的线性乘子，对全部像素生效
   * （`输出 = toneMap(场景色 × exposure)`）。1 = 现状。只对 reinhard / aces 的
   * 亮度基准有意义——它调的是「曲线输入的比例」，**修不了 gamma 域不匹配**
   * （见 {@link DEFAULT_EXPOSURE}）。可选字段：不写 = 1，老的整份配置字面量无需补它。
   */
  exposure?: number;
  /** FXAA 抗锯齿（可选字段：不写 = 缺省关闭，老的整份配置字面量无需补它）。 */
  fxaa?: FxaaParams;
}

/** levels 合法域。 */
export const BLOOM_LEVELS_MIN = 4;
export const BLOOM_LEVELS_MAX = 6;

/**
 * 曝光缺省值 1（= 现状观感，缺省路径逐像素零回归）。
 *
 * 为什么缺省不取「让地表亮度接近关后处理」的值：开 postProcess 时地表偏亮的根因是
 * 场景 RT 里地表像素是 **sRGB 显示色**（LDR 路径专门跳过 Reinhard/gamma），而
 * ToneMappingPass 把它当线性值再做一次 `pow(1/2.2)`——是 gamma 域重复编码，不是曝光
 * 偏差。实测（探针 e6-hdr，关后处理的地表灰 49/137/219）：aces 输出 121/186/220，要靠
 * 曝光把三者同时拉回原值是做不到的（深灰对上要 ≈0.14、中灰 ≈0.48、浅灰 ≈0.98）。
 * 想让地表与关后处理一致，用 `toneMapping: 'none'`（直通）或接地表旁路
 * （`PostProcessManager.setGlobeMask`），而不是曝光。
 */
export const DEFAULT_EXPOSURE = 1.0;

/** exposure 合法域（0 = 全黑；16 封顶防止 f16 中间纹理溢出成无意义的白屏）。 */
export const EXPOSURE_MIN = 0;
export const EXPOSURE_MAX = 16;

/** 默认配置（enabled=false —— 关闭时全走旧路径）。 */
export function defaultPostProcessConfig(): PostProcessConfig {
  return {
    enabled: false,
    // T5 真 HDR：场景色 rgba16float 线性域后 LDR 内容 luma ≤ 1，阈值默认
    // 提到 1.0 —— 只提取 HDR 超亮部分（HDR 高光/焦散/喷雾），LDR 内容不再误发光。
    bloom: { enabled: true, threshold: 1.0, knee: 0.5, intensity: 1.0, levels: 5 },
    lensFlare: { enabled: true, intensity: 0.8, ghosts: 5, dirtTexture: null },
    // Track G：god rays 默认关闭（enabled=false 时不执行 GodRaysPass，Composite
    // 强度传 0 —— 90 页零回归）。threshold 1.0 同 bloom：只取 HDR 超亮光源。
    // 波 F-B：softLimit 缺省 0 = 不做软限幅（旧直加逐位零回归）。
    godRays: { enabled: false, intensity: 0.6, decay: 0.96, density: 0.92, weight: 0.45, threshold: 1.0, tint: [1.0, 0.93, 0.85], softLimit: 0 },
    toneMapping: 'aces',
    exposure: DEFAULT_EXPOSURE,
    // FXAA 默认关闭：ToneMapping 直接写 swapChain（旧路径逐 pass 不变）。数值与 FxaaPass 缺省一致。
    fxaa: { enabled: false, subpixMix: 0.75, contrastThreshold: 0.06, relativeThreshold: 0.08 },
  };
}

function clampNum(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/**
 * 曝光夹取到 [EXPOSURE_MIN, EXPOSURE_MAX]；NaN / 非有限值回落缺省 1（同
 * sanitizeBloomParams 的「NaN 不穿透」约定，不就地把 NaN 写进 UBO）。返回的是数值，
 * 不改调用方对象（exposure 是标量字段，Manager 写 UBO 前调用）。
 */
export function sanitizeExposure(v: number | undefined): number {
  if (v === undefined || !Number.isFinite(v)) return DEFAULT_EXPOSURE;
  return clampNum(v, EXPOSURE_MIN, EXPOSURE_MAX);
}

/**
 * 夹取 bloom 参数到合法域（就地修改并返回）。
 * NaN 归到域下界 —— NaN 会穿透 min/max 比较，必须显式处理。
 */
export function sanitizeBloomParams(bloom: BloomParams): BloomParams {
  bloom.threshold = Number.isFinite(bloom.threshold)
    ? clampNum(bloom.threshold, 0, 4)
    : 0;
  bloom.knee = Number.isFinite(bloom.knee) ? clampNum(bloom.knee, 0, 1) : 0;
  bloom.intensity = Number.isFinite(bloom.intensity)
    ? clampNum(bloom.intensity, 0, 10)
    : 0;
  bloom.levels = Number.isFinite(bloom.levels)
    ? Math.round(clampNum(bloom.levels, BLOOM_LEVELS_MIN, BLOOM_LEVELS_MAX))
    : BLOOM_LEVELS_MIN;
  return bloom;
}

/** ghost 数量夹取到 [4, 8]。 */
export function sanitizeGhostCount(ghosts: number): number {
  return Number.isFinite(ghosts)
    ? Math.round(clampNum(ghosts, 4, 8))
    : 4;
}

/**
 * 夹取 god rays 参数到合法域（就地修改并返回）。
 * NaN 归到域下界（同 sanitizeBloomParams 约定）；tint 逐通道夹取。
 */
export function sanitizeGodRaysParams(gr: GodRaysParams): GodRaysParams {
  gr.intensity = Number.isFinite(gr.intensity) ? clampNum(gr.intensity, 0, 4) : 0;
  gr.decay = Number.isFinite(gr.decay) ? clampNum(gr.decay, 0.5, 0.999) : 0.5;
  gr.density = Number.isFinite(gr.density) ? clampNum(gr.density, 0.1, 3) : 0.1;
  gr.weight = Number.isFinite(gr.weight) ? clampNum(gr.weight, 0, 2) : 0;
  gr.threshold = Number.isFinite(gr.threshold) ? clampNum(gr.threshold, 0, 4) : 0;
  // 波 F-B：softLimit 可选——undefined / NaN / 非有限归 0（= 关闭，不给 shader 送坏值），
  // 负值夹到 0、>8 夹到 8（合法域 [0, 8]）。
  gr.softLimit = typeof gr.softLimit === 'number' && Number.isFinite(gr.softLimit)
    ? clampNum(gr.softLimit, 0, 8)
    : 0;
  for (let i = 0; i < 3; i++) {
    gr.tint[i] = Number.isFinite(gr.tint[i]) ? clampNum(gr.tint[i], 0, 4) : 0;
  }
  return gr;
}

/** FXAA 参数缺省值（sanitize 的回落值）。 */
export const FXAA_DEFAULTS: Readonly<FxaaParams> = Object.freeze({
  enabled: false, subpixMix: 0.75, contrastThreshold: 0.06, relativeThreshold: 0.08,
});

/**
 * 夹取 FXAA 参数到合法域（就地修改并返回）：三个数值字段都在 [0, 1]；NaN 归到缺省值
 * （同 sanitizeBloomParams 的「NaN 不穿透」约定）。`enabled` 只认布尔 true。
 */
export function sanitizeFxaaParams(fx: FxaaParams): FxaaParams {
  const clamp01 = (v: number, fallback: number): number => (Number.isFinite(v) ? clampNum(v, 0, 1) : fallback);
  fx.subpixMix = clamp01(fx.subpixMix, FXAA_DEFAULTS.subpixMix);
  fx.contrastThreshold = clamp01(fx.contrastThreshold, FXAA_DEFAULTS.contrastThreshold);
  fx.relativeThreshold = clamp01(fx.relativeThreshold, FXAA_DEFAULTS.relativeThreshold);
  fx.enabled = fx.enabled === true;
  return fx;
}

/**
 * 校验配置，返回告警信息列表（空数组 = 合法）。
 * 拒绝项：NaN / 负值 / levels 越界 / 未知 toneMapping / exposure 越界（写了才查）/ fxaa 数值越界（写了 fxaa 才查）。
 */
export function validatePostProcessConfig(cfg: PostProcessConfig): string[] {
  const problems: string[] = [];
  if (!Number.isFinite(cfg.bloom.threshold) || cfg.bloom.threshold < 0) {
    problems.push(`bloom.threshold 非法: ${cfg.bloom.threshold}`);
  }
  if (!Number.isFinite(cfg.bloom.knee) || cfg.bloom.knee < 0 || cfg.bloom.knee > 1) {
    problems.push(`bloom.knee 非法: ${cfg.bloom.knee}`);
  }
  if (!Number.isFinite(cfg.bloom.intensity) || cfg.bloom.intensity < 0) {
    problems.push(`bloom.intensity 非法: ${cfg.bloom.intensity}`);
  }
  if (!Number.isFinite(cfg.bloom.levels) ||
      cfg.bloom.levels < BLOOM_LEVELS_MIN || cfg.bloom.levels > BLOOM_LEVELS_MAX) {
    problems.push(
      `bloom.levels 越界: ${cfg.bloom.levels}（合法域 [${BLOOM_LEVELS_MIN}, ${BLOOM_LEVELS_MAX}]）`,
    );
  }
  if (!Number.isFinite(cfg.lensFlare.intensity) || cfg.lensFlare.intensity < 0) {
    problems.push(`lensFlare.intensity 非法: ${cfg.lensFlare.intensity}`);
  }
  if (!Number.isFinite(cfg.lensFlare.ghosts) ||
      cfg.lensFlare.ghosts < 4 || cfg.lensFlare.ghosts > 8) {
    problems.push(`lensFlare.ghosts 越界: ${cfg.lensFlare.ghosts}（合法域 [4, 8]）`);
  }
  if (!Number.isFinite(cfg.godRays.intensity) || cfg.godRays.intensity < 0) {
    problems.push(`godRays.intensity 非法: ${cfg.godRays.intensity}`);
  }
  if (!Number.isFinite(cfg.godRays.decay) ||
      cfg.godRays.decay < 0.5 || cfg.godRays.decay > 0.999) {
    problems.push(`godRays.decay 越界: ${cfg.godRays.decay}（合法域 [0.5, 0.999]）`);
  }
  if (!Number.isFinite(cfg.godRays.density) || cfg.godRays.density < 0) {
    problems.push(`godRays.density 非法: ${cfg.godRays.density}`);
  }
  if (!Number.isFinite(cfg.godRays.weight) || cfg.godRays.weight < 0) {
    problems.push(`godRays.weight 非法: ${cfg.godRays.weight}`);
  }
  if (!Number.isFinite(cfg.godRays.threshold) || cfg.godRays.threshold < 0) {
    problems.push(`godRays.threshold 非法: ${cfg.godRays.threshold}`);
  }
  // 波 F-B：softLimit 可选——undefined 视为合法（缺省 0 = 关闭）；写了才查有限性与 [0, 8]
  //（同 exposure / fxaa 的「可选字段写了才查」口径，旧字面量 validate 不再多报）。
  const softLimit = cfg.godRays.softLimit;
  if (softLimit !== undefined && (!Number.isFinite(softLimit) || softLimit < 0 || softLimit > 8)) {
    problems.push(`godRays.softLimit 越界: ${softLimit}（合法域 [0, 8]）`);
  }
  if (cfg.toneMapping !== 'none' && cfg.toneMapping !== 'reinhard' && cfg.toneMapping !== 'aces') {
    problems.push(`toneMapping 未知: ${String(cfg.toneMapping)}`);
  }
  // exposure 是可选字段（不写 = 缺省 1 合法）；写了才查有限性与 [EXPOSURE_MIN, EXPOSURE_MAX]
  if (cfg.exposure !== undefined &&
      (!Number.isFinite(cfg.exposure) || cfg.exposure < EXPOSURE_MIN || cfg.exposure > EXPOSURE_MAX)) {
    problems.push(`exposure 非法: ${cfg.exposure}（合法域 [${EXPOSURE_MIN}, ${EXPOSURE_MAX}]）`);
  }
  if (cfg.fxaa) {
    for (const key of ['subpixMix', 'contrastThreshold', 'relativeThreshold'] as const) {
      const v = cfg.fxaa[key];
      if (!Number.isFinite(v) || v < 0 || v > 1) {
        problems.push(`fxaa.${key} 非法: ${v}（合法域 [0, 1]）`);
      }
    }
  }
  return problems;
}

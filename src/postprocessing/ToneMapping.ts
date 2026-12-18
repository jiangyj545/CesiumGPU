/**
 * ToneMapping - 色调映射纯函数（P2，CPU 参考实现）。
 *
 * WGSL 对应实现见 `src/shaders/postprocess/ToneMappingShader.ts`
 * （同一组系数，两处必须同步修改）。本文件供 node 测试直接驱动
 * （acesCurve.spec.ts），不依赖 GPU。
 *
 * 曲线设计（soft-knee 有理多项式拟合，对齐 ACES filmic 的中灰响应）：
 *   f(x) = x·(A·x + B) / (x·(C·x + D) + E)，x ≥ X_LIN
 *   f(x) = x，x < X_LIN（线性段，斜率 B/E = 1 → knee 处 C0 连续）
 *
 * 已验证性质（见 tests/postprocess/acesCurve.spec.ts）：
 *   f(0) = 0；f(1) ≈ 0.807 ∈ (0.8, 1.0)；f(0.18) ≈ 0.180（感知中灰 ±10%）；
 *   全域单调递增（f′ 分子三项系数全正，无驻点）。
 */
import { DEFAULT_EXPOSURE, sanitizeExposure } from './PostProcessConfig';

/** 拟合系数（与 ToneMappingShader.ts 中 WGSL 常量保持一致）。 */
export const ACES_FIT = {
  A: 1.4,
  B: 1.0,
  C: 0.7,
  D: 1.274,
  E: 1.0,
  /** 线性段上界（此处曲线斜率 ≈ 1，与线性段无缝衔接）。 */
  X_LIN: 0.0301,
} as const;

/** sRGB gamma（显示 ODT 近似）。 */
export function applyGamma(c: number, gamma = 1 / 2.2): number {
  return Math.pow(Math.max(c, 0), gamma);
}

/**
 * ACES filmic 拟合曲线（单通道，线性域输入）。
 * 高段不回卷：>1 的输入持续变亮，由 shader 输出端 clamp 到 1
 * （"shoulder to white"的简化形态）。
 */
export function acesFilmic(x: number): number {
  if (!(x >= ACES_FIT.X_LIN)) {
    // 线性段直通；NaN 在此处被过滤（Math.max(NaN,0)=NaN 会穿透，须显式处理）
    const v = Math.max(x, 0);
    return Number.isFinite(v) ? v : 0;
  }
  const num = x * (ACES_FIT.A * x + ACES_FIT.B);
  const den = x * (ACES_FIT.C * x + ACES_FIT.D) + ACES_FIT.E;
  return num / den;
}

/** Reinhard（与旧 LightingShader :135-136 内嵌公式一致）。 */
export function reinhard(x: number): number {
  return Math.max(x, 0) / (Math.max(x, 0) + 1);
}

export type ToneMappingFn = (x: number) => number;

/** 按模式返回单通道映射函数（不含 gamma —— gamma 由调用方决定是否叠加）。 */
export function toneMapFunction(mode: 'none' | 'reinhard' | 'aces'): ToneMappingFn {
  switch (mode) {
    case 'reinhard': return reinhard;
    case 'aces':     return acesFilmic;
    case 'none':
    default:         return (x) => Math.max(x, 0);
  }
}

/**
 * ToneMappingPass 片元逻辑的 CPU 标量参考（灰像素等价；不含 dither / ACES 的 chroma 提升，
 * 灰像素的 chroma 提升是恒等）——F 清单包 E6。与 `ToneMappingShader.ts` 的 fs_main 同一约定：
 *  1. `c = 场景值 × exposure`（exposure 经 sanitizeExposure：非有限回 1、夹到 [0, 16]）；
 *  2. `displayDomain = true`（地表旁路，**已废弃**）→ `clamp(c, 0, 1)` 直通，不过曲线、不过 gamma；
 *  3. 否则 none → `c`；reinhard → `pow(c/(1+c), 1/2.2)`；aces → `pow(aces(c), 1/2.2)`。
 *
 * 色彩域口径（统一线性 HDR，2026-12-18 起）：场景值在 HDR 路径（postProcess.enabled 且
 * toneMapping !== 'none'）下已由各写入方（Lighting / Transparent / Overlay）转成**线性值**，
 * 本函数第 3 条即「线性 → 显示」的唯一一次编码；`displayDomain` 旁路保留仅为与
 * ToneMappingShader / 旧 API 兼容（缺省 `bypassGlobeSurface = false`）——对已是线性的地表值
 * 它会钳到 [0,1]、把画面压暗，故废弃（见 tests/postprocess/toneMappingDomain.spec.ts ②）。
 * `toneMapping:'none'` 为调试直通：写入方输出显示域，本函数第 3 条也不转换。
 */
export function toneMapScalar(
  mode: 'none' | 'reinhard' | 'aces',
  value: number,
  exposure: number = DEFAULT_EXPOSURE,
  displayDomain: boolean = false,
): number {
  const e = sanitizeExposure(exposure);
  const c = value * e;
  if (displayDomain) return Math.min(1, Math.max(0, c));
  if (!(c >= 0) || !Number.isFinite(c)) return 0; // 负值 / NaN → 0（WGSL 侧由 max + 输出格式钳位）
  if (mode === 'reinhard') return applyGamma(reinhard(c));
  if (mode === 'aces') return applyGamma(acesFilmic(c));
  return c;
}

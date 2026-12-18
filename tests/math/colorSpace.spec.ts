import { describe, expect, it } from 'vitest';
import {
  DISPLAY_GAMMA,
  SRGB_EOTF_THRESHOLD,
  SRGB_OETF_THRESHOLD,
  gamma22ToLinear,
  linearToGamma22,
  linearToSrgb,
  linearToSrgbRgb,
  srgbToLinear,
  srgbToLinearRgb,
} from '../../src/math/ColorSpace';

/**
 * 色彩域转换 CPU 镜像（src/math/ColorSpace.ts）——材质与色彩 PBR 改造 W1 · T1：
 *  - 精确 sRGB EOTF / OETF：往返 ≤ 1/255、锚点 0.5 → 0.2140、分段阈值连续；
 *  - 纯 gamma 2.2 互换（光照 pass 线性 HDR 尾段 `pow(c, 2.2)` 的逆）：往返 ≤ 1/255；
 *  - 与 WGSL 同式：线性 HDR 尾段 = `pow(max(c, 0), 2.2)`（见 tests/scene/colorLinearOutput.spec.ts）。
 */

describe('sRGB EOTF / OETF（精确分段）', () => {
  it('锚点：0.5 → 0.2140（EOTF），0.2140 → 0.5（OETF）', () => {
    expect(srgbToLinear(0.5)).toBeCloseTo(0.21404114, 6);
    expect(srgbToLinear(0.5)).toBeCloseTo(0.2140, 4);
    expect(linearToSrgb(srgbToLinear(0.5))).toBeCloseTo(0.5, 6);
  });

  it('端点：0 → 0、1 → 1；线性段与幂函数段在阈值处连续', () => {
    expect(srgbToLinear(0)).toBe(0);
    expect(srgbToLinear(1)).toBeCloseTo(1, 12);
    expect(linearToSrgb(0)).toBe(0);
    expect(linearToSrgb(1)).toBeCloseTo(1, 12);
    // 分段边界：两端公式在该点相等（差 ≤ 1e-7）
    const a = SRGB_EOTF_THRESHOLD / 12.92;
    const b = Math.pow((SRGB_EOTF_THRESHOLD + 0.055) / 1.055, 2.4);
    expect(Math.abs(a - b)).toBeLessThan(1e-7);
    expect(srgbToLinear(SRGB_EOTF_THRESHOLD)).toBeCloseTo(0.0031308, 6);
    expect(linearToSrgb(SRGB_OETF_THRESHOLD)).toBeCloseTo(0.04045, 6);
  });

  it('sRGB EOTF → OETF 往返 ≤ 1/255（0..255 全 8 bit 网格）', () => {
    for (let i = 0; i <= 255; i++) {
      const c = i / 255;
      expect(Math.abs(linearToSrgb(srgbToLinear(c)) - c)).toBeLessThanOrEqual(1 / 255);
    }
  });

  it('OETF → EOTF 往返 ≤ 1/255（线性域采样）', () => {
    for (let i = 0; i <= 255; i++) {
      const c = i / 255;
      expect(Math.abs(srgbToLinear(linearToSrgb(c)) - c)).toBeLessThanOrEqual(1 / 255);
    }
  });
});

describe('纯 gamma 2.2 互换（显示域 ↔ 线性域，光照线性尾段口径）', () => {
  it('DISPLAY_GAMMA = 2.2；0.5 → 0.2176，往返 ≤ 1/255', () => {
    expect(DISPLAY_GAMMA).toBe(2.2);
    expect(gamma22ToLinear(0.5)).toBeCloseTo(Math.pow(0.5, 2.2), 12);
    for (let i = 0; i <= 255; i++) {
      const c = i / 255;
      expect(Math.abs(linearToGamma22(gamma22ToLinear(c)) - c)).toBeLessThanOrEqual(1 / 255);
    }
  });

  it('与精确 sRGB 在 0.5 处差约 0.0035（显示 ↔ 线性两口径有意区分，勿混用）', () => {
    expect(Math.abs(srgbToLinear(0.5) - gamma22ToLinear(0.5))).toBeGreaterThan(1e-3);
    expect(srgbToLinear(0.5)).toBeLessThan(gamma22ToLinear(0.5));
  });
});

describe('逐通道 RGB 辅助', () => {
  it('逐通道版本与标量版本逐值一致', () => {
    const rgb = [0.1, 0.5, 0.9] as const;
    expect(srgbToLinearRgb(rgb)).toEqual([srgbToLinear(0.1), srgbToLinear(0.5), srgbToLinear(0.9)]);
    const lin = srgbToLinearRgb(rgb);
    expect(linearToSrgbRgb(lin)).toEqual([linearToSrgb(lin[0]), linearToSrgb(lin[1]), linearToSrgb(lin[2])]);
  });
});

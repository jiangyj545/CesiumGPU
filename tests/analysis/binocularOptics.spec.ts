import { describe, expect, it } from 'vitest';
import {
  APERTURE_FRACTION,
  BASE_FOV_DEG,
  apertureFovDeg,
  distanceForFieldM,
  exitPupil,
  exitPupilDiameterMm,
  fieldOfViewM,
  linearFovDeg,
  magnificationForFov,
  relativeBrightness,
  twilightFactor,
  vignetteMaskCss,
  zoomFov,
} from '../../src/analysis/BinocularOptics';

const DEG = Math.PI / 180;
const tanHalfDeg = (fovDeg: number): number => Math.tan(fovDeg * DEG * 0.5);
const rel = (a: number, b: number): number => Math.abs(a - b) / Math.max(1e-12, Math.abs(b));

describe('zoomFov — 放大后视场角（角放大率定义）', () => {
  it('手算值：基准 36°，4× → 9.2879°，8× → 4.6516°，20× → 1.8615°；基准 60° 8× → 8.2556°', () => {
    // 8×：tan(18°) = 0.324920 → /8 = 0.040615 → 2·atan = 4.6516°
    expect(zoomFov(4, 36)).toBeCloseTo(9.2879, 4);
    expect(zoomFov(8, 36)).toBeCloseTo(4.6516, 4);
    expect(zoomFov(20, 36)).toBeCloseTo(1.8615, 4);
    expect(zoomFov(8, 60)).toBeCloseTo(8.2556, 4);
    expect(zoomFov(8, BASE_FOV_DEG)).toBeCloseTo(4.6516, 4);   // 缺省基准 = 36°
  });

  it('画面中心角放大率恰好等于 M：tan(θ₀/2)/tan(θ/2) = M（4 / 8 / 20 ×，基准 6–100°）', () => {
    for (const m of [4, 8, 20]) {
      for (const base of [6, 36, 60, 100]) {
        const mag = tanHalfDeg(base) / tanHalfDeg(zoomFov(m, base));
        expect(rel(mag, m)).toBeLessThan(1e-12);
      }
    }
  });

  it('视场随倍率单调变窄；倍率极大时 M·θ → θ₀（小角极限）；小基准下与线性反比 θ₀/M 的差 < 0.1 %', () => {
    let prev = Number.POSITIVE_INFINITY;
    for (let m = 1; m <= 40; m += 0.5) {
      const fov = zoomFov(m);
      expect(fov).toBeLessThan(prev);
      prev = fov;
    }
    // 小角极限：M·θ → 2·tan(θ₀/2)（弧度）——放大后 tan(θ/2) = tan(θ₀/2)/M 精确成立
    const huge = (zoomFov(1e4) * DEG) * 1e4;
    expect(rel(huge, 2 * Math.tan(36 * DEG * 0.5))).toBeLessThan(1e-9);
    // 基准 6°（真实双筒镜视场量级）：8× 精确 0.75068° vs 线性 0.75°
    expect(rel(zoomFov(8, 6) * 8, 6)).toBeLessThan(1e-3);
    expect(zoomFov(8, 6)).toBeCloseTo(0.7507, 4);
    // 60° 基准时线性近似明显偏小：7.5° vs 8.2556°（10 %）
    expect(linearFovDeg(8, 60)).toBe(7.5);
    expect(rel(linearFovDeg(8, 60), zoomFov(8, 60))).toBeGreaterThan(0.09);
  });

  it('magnificationForFov 是 zoomFov 的逆（往返一致）', () => {
    for (const m of [4, 6, 8, 12, 20]) {
      expect(magnificationForFov(zoomFov(m), 36)).toBeCloseTo(m, 12);
      expect(zoomFov(magnificationForFov(3.3, 60), 60)).toBeCloseTo(3.3, 12);
    }
  });

  it('入参校验：倍率 ≤ 0 / NaN、视场角 ∉ (0, 180) → RangeError', () => {
    expect(() => zoomFov(0)).toThrow(RangeError);
    expect(() => zoomFov(-2)).toThrow(RangeError);
    expect(() => zoomFov(Number.NaN)).toThrow(RangeError);
    expect(() => zoomFov(8, 0)).toThrow(RangeError);
    expect(() => zoomFov(8, 180)).toThrow(RangeError);
    expect(() => magnificationForFov(Number.NaN)).toThrow(RangeError);
    expect(() => linearFovDeg(0)).toThrow(RangeError);
  });
});

describe('出瞳 / 亮度 / 黄昏系数', () => {
  it('出瞳 = 口径 / 倍率：42 mm 8× → 5.25 mm；50 mm 10× → 5.0 mm；相对亮度 = 出瞳²；黄昏系数 = √(D·M)', () => {
    expect(exitPupilDiameterMm(42, 8)).toBe(5.25);
    expect(exitPupilDiameterMm(50, 10)).toBe(5);
    expect(exitPupil).toBe(exitPupilDiameterMm);
    expect(exitPupil(42, 8)).toBe(5.25);
    expect(relativeBrightness(5.25)).toBeCloseTo(27.5625, 12);
    expect(twilightFactor(42, 8)).toBeCloseTo(18.3303, 4);
    expect(twilightFactor(8, 42)).toBeCloseTo(twilightFactor(42, 8), 12);   // D·M 对称
  });

  it('出瞳随倍率反比、随口径正比；非法口径 / 倍率 / 出瞳 → RangeError', () => {
    expect(exitPupilDiameterMm(42, 20)).toBeCloseTo(42 / 20, 12);
    expect(exitPupilDiameterMm(84, 8)).toBe(10.5);
    expect(() => exitPupilDiameterMm(0, 8)).toThrow(RangeError);
    expect(() => exitPupilDiameterMm(42, 0)).toThrow(RangeError);
    expect(() => relativeBrightness(-1)).toThrow(RangeError);
    expect(() => twilightFactor(Number.NaN, 8)).toThrow(RangeError);
  });
});

describe('fieldOfViewM — 距离 L 处的视场宽度', () => {
  it('1000 m 处：8×（4.6516°）→ 81.230 m；20× → 32.492 m（= 2000·tan(θ/2)）', () => {
    expect(fieldOfViewM(1000, zoomFov(8))).toBeCloseTo(81.230, 3);
    expect(fieldOfViewM(1000, zoomFov(20))).toBeCloseTo(32.492, 3);
    expect(fieldOfViewM(1000, zoomFov(8))).toBeCloseTo(2000 * tanHalfDeg(zoomFov(8)), 12);
  });

  it('与距离成正比；distanceForFieldM 为逆运算；0 m 处为 0；非法入参抛错', () => {
    expect(fieldOfViewM(3000, 4.6516)).toBeCloseTo(3 * fieldOfViewM(1000, 4.6516), 9);
    expect(fieldOfViewM(0, 60)).toBe(0);
    expect(distanceForFieldM(81.23, zoomFov(8))).toBeCloseTo(1000, 2);
    expect(() => fieldOfViewM(-1, 10)).toThrow(RangeError);
    expect(() => fieldOfViewM(1000, 180)).toThrow(RangeError);
    expect(() => distanceForFieldM(0, 10)).toThrow(RangeError);
  });
});

describe('apertureFovDeg — 圆形视场内的角直径', () => {
  it('比例 1 → 等于视场角；0.92 × 4.6516° → 4.2798°；始终小于视场角', () => {
    expect(apertureFovDeg(10, 1)).toBeCloseTo(10, 12);
    expect(apertureFovDeg(zoomFov(8), APERTURE_FRACTION)).toBeCloseTo(4.2798, 4);
    expect(apertureFovDeg(zoomFov(8))).toBeCloseTo(4.2798, 4);
    expect(apertureFovDeg(30, 0.5)).toBeLessThan(30);
    expect(apertureFovDeg(30, 0.5)).toBeCloseTo((2 * Math.atan(0.5 * Math.tan(15 * DEG)) * 180) / Math.PI, 12);
  });

  it('比例 ∉ (0, 1] 或视场角非法 → RangeError', () => {
    expect(() => apertureFovDeg(10, 0)).toThrow(RangeError);
    expect(() => apertureFovDeg(10, 1.2)).toThrow(RangeError);
    expect(() => apertureFovDeg(10, Number.NaN)).toThrow(RangeError);
    expect(() => apertureFovDeg(200, 0.5)).toThrow(RangeError);
  });
});

describe('vignetteMaskCss — 圆形遮罩', () => {
  it('缺省 0.92：半径 46vmin（= 直径 92 × 视口短边/100）的全视口 radial-gradient，透明在前、纯黑在后', () => {
    const css = vignetteMaskCss();
    expect(css).toContain('radial-gradient(');
    expect(css).toContain('circle 46vmin at 50% 50%');
    expect(css.indexOf('rgba(0,0,0,0)')).toBeLessThan(css.indexOf('#000'));
    expect(css).toContain('calc(100% - 1.5px)');
    expect(css.trim().endsWith(')')).toBe(true);
    expect(vignetteMaskCss(APERTURE_FRACTION)).toBe(css);
  });

  it('比例 0.5 → 25vmin；> 1 钳到 50vmin；过小钳到 2.5vmin；NaN 抛错', () => {
    expect(vignetteMaskCss(0.5)).toContain('circle 25vmin');
    expect(vignetteMaskCss(1.5)).toContain('circle 50vmin');
    expect(vignetteMaskCss(0.8)).toContain('circle 40vmin');
    expect(vignetteMaskCss(0.01)).toContain('circle 2.5vmin');
    expect(() => vignetteMaskCss(Number.NaN)).toThrow(RangeError);
  });
});

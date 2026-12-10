import { describe, it, expect } from 'vitest';
import {
  decodeAngle12,
  decodeDepth20,
  decodeExtRgb,
  decodeFixed16,
  decodeLogScale12,
  decodeNdc,
  decodeOpacity8,
  encodeAngle12,
  encodeDepth20,
  encodeExtRgb,
  encodeFixed16,
  encodeLogScale12,
  encodeNdc,
  encodeOpacity8,
} from '../../src/splats/SplatWords';

// 用例与期望值出自任务简报 task-7-brief.md（逐字照用）；算式出处为 Radix
// `src/render/projection.tsl.ts:466-546` 与 `src/core/encoding.ts:232-259`。
// 编写前已逐项对照参考算法手工验算；唯一偏离：logScale12 往返取样值简报写 0.01，
// 落在可表示范围 [2^-4, 2^12] 之外（钳位解码 2^-4 = 0.0625，相对误差 5.25 > 0.0014，
// 实测确认），按参考算法为准换成 0.1（范围内，实测误差 0.0013509，几乎顶满量化上限
// ——半码步 2^(8/4094)−1 ≈ 0.0013543，该点 log2 恰落舍入边界附近）。
describe('定点与位域编解码', () => {
  it('fixed16：范围 [-2, 2]；0 → 32768；±2 → 65535 / 0；越界钳位', () => {
    expect(encodeFixed16(0)).toBe(32768);
    expect(encodeFixed16(2)).toBe(65535);
    expect(encodeFixed16(-2)).toBe(0);
    expect(encodeFixed16(5)).toBe(65535);
    expect(Math.abs(decodeFixed16(32768))).toBeLessThan(6.2e-5);
  });
  it('ndc：低 16 位 x、高 16 位 y；往返误差 ≤ 4/65535', () => {
    const w = encodeNdc(-0.25, 0.5);
    expect(decodeNdc(w)[0]).toBeCloseTo(-0.25, 4);
    expect(decodeNdc(w)[1]).toBeCloseTo(0.5, 4);
    expect(w & 0xffff).toBe(encodeFixed16(-0.25));
    expect(w >>> 16).toBe(encodeFixed16(0.5));
    // 整字 uint32 语义（评审补）：y 码 ≥ 0x8000 时高半字置符号位，整字不得变负
    expect(encodeNdc(0, 0.5)).toBe(0x9fff8000);
    for (let i = 0; i <= 100; i++) {
      for (let j = 0; j <= 100; j++) {
        const full = encodeNdc(-2 + (4 * i) / 100, -2 + (4 * j) / 100);
        expect(Number.isInteger(full) && full >= 0 && full < 2 ** 32).toBe(true);
      }
    }
  });
  it('depth20：1 米 → 0x70000 且精确往返；100 米精确；任意深度相对误差 ≤ 3.1e-5', () => {
    expect(encodeDepth20(-1)).toBe(0x70000);
    expect(decodeDepth20(0x70000)).toBe(1);
    expect(decodeDepth20(encodeDepth20(-100))).toBe(100);
    for (const d of [0.1, 1.5, 37, 1234.5, 1e5]) {
      expect(Math.abs(decodeDepth20(encodeDepth20(-d)) - d) / d).toBeLessThanOrEqual(3.1e-5);
    }
  });
  it('angle12：周期 π（π → 0），π/2 → 2048', () => {
    expect(encodeAngle12(0)).toBe(0);
    expect(encodeAngle12(Math.PI)).toBe(0);
    expect(encodeAngle12(Math.PI / 2)).toBe(2048);
    expect(decodeAngle12(2048)).toBeCloseTo(Math.PI / 2, 12);
  });
  it('logScale12：1 → 1025；下限 → 1；上限 → 4095；往返相对误差 ≤ 0.14%', () => {
    expect(encodeLogScale12(1)).toBe(1025);
    expect(encodeLogScale12(2 ** -5)).toBe(1);
    expect(encodeLogScale12(2 ** 13)).toBe(4095);
    for (const s of [0.1, 0.3, 1, 7, 1000]) {
      expect(Math.abs(decodeLogScale12(encodeLogScale12(s)) / s - 1)).toBeLessThanOrEqual(0.0014);
    }
  });
  it('opacity8：1 → 128；0.5 → 64；极小值钳到 1', () => {
    expect(encodeOpacity8(1)).toBe(128);
    expect(decodeOpacity8(64)).toBe(0.5);
    expect(encodeOpacity8(0.001)).toBe(1);
  });
  it('共享指数 RGB：(1, 0.5, 0.25) → 0x784080ff；2 → 0x800000ff；负号保留', () => {
    expect(encodeExtRgb(1, 0.5, 0.25)).toBe(0x784080ff);
    expect(decodeExtRgb(0x784080ff)).toEqual([1, 128 / 255, 64 / 255]);
    expect(encodeExtRgb(2, 0, 0)).toBe(0x800000ff);
    expect(decodeExtRgb(encodeExtRgb(-0.5, 0.25, 0))[0]).toBeCloseTo(-0.5, 9);
  });
});
